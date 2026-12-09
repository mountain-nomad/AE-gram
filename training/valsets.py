"""End-to-end validation sets: model selection on the evaluation q-error.

A validation item is one sampled equi-width build of a synthetic column with a
fixed workload and exact truth. Per-bucket inputs (ECDF on the fine grid, so
any K is an exact subset; n_eff; n; exact quantile knots; atom stats) are
captured once through the build path (aegram.inputs.BucketInputs); evaluating
a candidate only re-encodes and swaps in the knots (same boundaries and
counts).
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from aegram import EquiWidthHistogram
from aegram.eval import ExactColumn, make_workload, q_error
from aegram.features import FINE_GRID
from aegram.inputs import PrecomputedInputs
from aegram.spline import UNIFORM_PARAMS
from training.datagen import columns

CONFIGS = [(0.003, 32), (0.003, 128), (0.03, 32), (0.03, 128), (1.0, 32), (1.0, 128)]


class _Capture:
    """Fake encoder recording its per-bucket inputs (fine-grid ECDF, n_eff, n,
    exact quantile knots, atom stats); returns uniform knots."""

    def __init__(self):
        self.rec = None

    def encode_buckets(self, inputs):
        J, u = inputs.atom_stats()
        self.rec = {"E_fine": inputs.ecdf(FINE_GRID).copy(), "n_eff": inputs.n_eff.copy(), "n": inputs.n.copy(),
                    "base": inputs.quantile_knots().copy(), "J": J.copy(), "u": u.copy()}
        return np.tile(UNIFORM_PARAMS, (len(inputs), 1))


def capture(sample, B, N):
    cap = _Capture()
    h = EquiWidthHistogram.build(sample, B, table_rows=N, shape="aegram", encoder=cap)
    return h, cap.rec


def build_items(families, seeds, N=200_000, n_queries=1000, base_seed=777, configs=CONFIGS):
    items = []
    for fam in families:
        for s in seeds:
            rng = np.random.default_rng([base_seed, s, list(columns.FAMILIES).index(fam)])
            x = columns.generate(fam, N, rng)
            ex = ExactColumn(x)
            w = make_workload(ex.sorted, ex.kind, n_queries, rng)
            truth = ex.count_batch(w["lo"], w["hi"])
            for f, B in configs:
                sample = x if f >= 1.0 else x[rng.choice(N, max(int(f * N), 50), replace=False)]
                h, rec = capture(sample, B, N)
                if h.layout != "buckets":
                    continue
                items.append({"family": fam, "seed": s, "f": f, "B": B, "sample": sample, "h": h,
                              "w": w, "truth": truth, "N": N, **rec})
    return items


def upgrade_items(items):
    """Re-capture v3 inputs (exact quantiles, atom stats) for stored items; same
    samples, boundaries, workloads and truth."""
    for it in items:
        h, rec = capture(it["sample"], it["B"], it["N"])
        assert h.B == it["h"].B and np.array_equal(h.counts, it["h"].counts)
        it.update(rec)
        it["h"] = h
        it.pop("n_raw", None)
    return items


def item_inputs(it, raw_n: bool = False) -> PrecomputedInputs:
    return PrecomputedInputs(it["E_fine"], it["n"] if raw_n else it["n_eff"], it["base"], it["J"], it["u"], it["n"])


def _aggregate(qs, families=None):
    p95 = np.array([np.percentile(q, 95) for q in qs])
    p99 = np.array([np.percentile(q, 99) for q in qs])
    allq = np.concatenate(qs)
    groups = {}
    if families is not None:
        g = np.array([columns.GROUP_OF[f] for f in families])
        groups = {f"gm_p95_{k}": float(np.exp(np.mean(np.log(p95[g == k])))) for k in columns.GROUPS if np.any(g == k)}
    return {
        **groups,
        "gm_p95": float(np.exp(np.mean(np.log(p95)))),
        "gm_p99": float(np.exp(np.mean(np.log(p99)))),
        "pooled_p50": float(np.percentile(allq, 50)),
        "pooled_p95": float(np.percentile(allq, 95)),
        "pooled_p99": float(np.percentile(allq, 99)),
        "mean_log_q": float(np.mean(np.log(allq))),
    }


def qerrors_params(items, params_fn, param_dtype="float32"):
    """``params_fn(item) -> knots [n_nonempty, 4]``; same boundaries and counts as the item."""
    out = []
    for it in items:
        h = it["h"].with_params(params_fn(it), param_dtype)
        out.append(q_error(h.estimate_batch(it["w"]["lo"], it["w"]["hi"]), it["truth"]))
    return out


def qerrors_encoder(items, enc, raw_n=False, param_dtype="float32"):
    return qerrors_params(items, lambda it: enc.encode_buckets(item_inputs(it, raw_n)), param_dtype)


def evaluate_encoder(items, enc, raw_n=False, param_dtype="float32") -> dict:
    """Aggregate q-error statistics of ``enc.encode_buckets`` on the items (overall and per family group)."""
    return _aggregate(qerrors_encoder(items, enc, raw_n, param_dtype), [it["family"] for it in items])


def evaluate_params(items, params_fn, param_dtype="float32") -> dict:
    return _aggregate(qerrors_params(items, params_fn, param_dtype))


def qerrors_hist(items, make_hist):
    out = []
    for it in items:
        h = make_hist(it)
        out.append(q_error(h.estimate_batch(it["w"]["lo"], it["w"]["hi"]), it["truth"]))
    return out


def evaluate_histograms(items, make_hist) -> dict:
    return _aggregate(qerrors_hist(items, make_hist))


def cached_items(path: Path, families, seeds, **kw):
    path = Path(path)
    if path.exists():
        return pickle.loads(path.read_bytes())
    items = build_items(families, seeds, **kw)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(items))
    return items

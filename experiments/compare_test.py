"""Final comparison on a separate test set: never used for training, model
selection, routing or kappa tuning.

    python experiments/compare_test.py --methods quantile enc:qres=runs/qres_x ... [--workers 6]

* 14 column families x seeds (10, 11), N = 200 000 rows, seeds disjoint from
  validation (base seed 2026 vs 777).
* Sampling fractions f in {0.001, 0.003, 0.01, 0.03, 0.1, 1}; one sample per
  (column, f), shared by every method and every B in {16, 64, 256}.
* One fixed workload of 1000 range queries per column with exact truth.
* Every method is a real ``EquiWidthHistogram.build`` from the same sample
  (identical boundaries and counts for all shape methods at the same B),
  timed end to end, so quantile and atom-detection costs are included.

Method names:
  ew | ew_bytes | quantile | shrink:<kappa> | directfit | directfit_full |
  enc:<label>=<run dir or .npz> | routed:<label>=<run>:<tau_j>:<m_min>:<u_min>:<n_min>
A suffix ``@u8`` stores knots as uint8 (``ew_bytes@u8`` matches the bytes of
the uint8 quantile histogram).
Per-method results are cached in results/test_v1/<method>.pkl.
"""

from __future__ import annotations

import argparse
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import common  # noqa: F401

from aegram import EquiWidthHistogram
from aegram.budget import max_buckets_for_budget
from aegram.encoder import RoutedEncoder, load_encoder
from aegram.eval import ExactColumn, make_workload, q_error
from training.datagen import columns

ROOT = Path(__file__).resolve().parents[1]
TESTSET = ROOT / "corpus" / "testset_v1.pkl"
OUT = ROOT / "results" / "test_v1"
SEEDS = (10, 11)
BASE_SEED = 2026
N = 200_000
FS = (0.001, 0.003, 0.01, 0.03, 0.1, 1.0)
BS = (16, 64, 256)
N_QUERIES = 1000


def build_testset():
    cols = []
    for fam in columns.FAMILIES:
        for s in SEEDS:
            rng = np.random.default_rng([BASE_SEED, s, list(columns.FAMILIES).index(fam)])
            x = columns.generate(fam, N, rng)
            ex = ExactColumn(x)
            w = make_workload(ex.sorted, ex.kind, N_QUERIES, rng)
            truth = ex.count_batch(w["lo"], w["hi"], w["lo_inc"], w["hi_inc"])
            samples = {f: (x if f >= 1.0 else x[rng.choice(N, max(int(f * N), 50), replace=False)]) for f in FS}
            cols.append({"family": fam, "seed": s, "x": x, "w": w, "truth": truth, "samples": samples})
    return cols


def load_testset():
    if TESTSET.exists():
        return pickle.loads(TESTSET.read_bytes())
    cols = build_testset()
    TESTSET.write_bytes(pickle.dumps(cols))
    return cols


def item_keys(cols):
    return [(ci, f, B) for ci in range(len(cols)) for f in FS for B in BS]


def _load_enc(spec):
    p = Path(spec)
    if p.suffix == ".npz":
        return load_encoder(p)
    from training.train import load_run_encoder

    return load_run_encoder(ROOT / spec)


def parse_method(name: str, N: int = N):
    """-> builder(sample, B, col, profile) -> histogram (``N`` = table rows)."""
    base, _, suffix = name.partition("@")
    pdt = {"": "float32", "u8": "uint8", "f16": "float16"}[suffix]
    if base == "ew":
        return lambda s, B, col, prof: EquiWidthHistogram.build(s, B, table_rows=N, profile=prof)
    if base == "ew_bytes":
        def b(s, B, col, prof):
            ref = EquiWidthHistogram.build(s, B, table_rows=N, shape="quantile", param_dtype=pdt)
            Bp, h = max_buckets_for_budget(lambda bb: EquiWidthHistogram.build(s, bb, table_rows=N), len(ref.to_bytes()))
            return EquiWidthHistogram.build(s, Bp, table_rows=N, profile=prof)
        return b
    if base == "quantile":
        return lambda s, B, col, prof: EquiWidthHistogram.build(s, B, table_rows=N, shape="quantile", param_dtype=pdt,
                                                                profile=prof)
    if base.startswith("shrink:"):
        kappa = float(base.split(":")[1])
        return lambda s, B, col, prof: EquiWidthHistogram.build(s, B, table_rows=N, shape="shrink", kappa=kappa,
                                                                param_dtype=pdt, profile=prof)
    if base == "directfit":
        return lambda s, B, col, prof: EquiWidthHistogram.build(s, B, table_rows=N, shape="directfit",
                                                                param_dtype=pdt, profile=prof)
    if base == "directfit_full":
        return lambda s, B, col, prof: EquiWidthHistogram.build(s, B, table_rows=N, shape="directfit",
                                                                shape_values=col["x"], param_dtype=pdt, profile=prof)
    if base.startswith("enc:"):
        enc = _load_enc(base.split("=", 1)[1])
        return lambda s, B, col, prof: EquiWidthHistogram.build(s, B, table_rows=N, shape="aegram", encoder=enc,
                                                                param_dtype=pdt, profile=prof)
    if base.startswith("routed:"):
        run, tau, mmin, umin, nmin = base.split("=", 1)[1].split(":")
        conv = lambda v: None if v == "None" else float(v)  # noqa: E731
        enc = RoutedEncoder(_load_enc(run), conv(tau), conv(umin), conv(nmin), conv(mmin) or 2)
        return lambda s, B, col, prof: EquiWidthHistogram.build(s, B, table_rows=N, shape="aegram", encoder=enc,
                                                                param_dtype=pdt, profile=prof)
    raise ValueError(name)


_COLS = None


def _init(path):
    global _COLS
    _COLS = pickle.loads(Path(path).read_bytes())


def _run_column(args):
    name, ci = args
    builder = parse_method(name)
    col = _COLS[ci]
    out = []
    for f in FS:
        s = col["samples"][f]
        for B in BS:
            prof = {}
            t0 = time.perf_counter()
            h = builder(s, B, col, prof)
            sec = time.perf_counter() - t0
            q = q_error(h.estimate_batch(col["w"]["lo"], col["w"]["hi"], col["w"]["lo_inc"], col["w"]["hi_inc"]),
                        col["truth"])
            out.append({"ci": ci, "f": f, "B": B, "B_eff": h.B, "nbytes": h.nbytes, "build_s": sec, "profile": prof,
                        "p50": float(np.percentile(q, 50)), "p95": float(np.percentile(q, 95)),
                        "p99": float(np.percentile(q, 99)), "mlq": float(np.mean(np.log(q))),
                        "q_by_type": {int(t): float(np.percentile(q[col["w"]["qtype"] == t], 95))
                                      for t in np.unique(col["w"]["qtype"])}})
    return out


def run_method(name, n_cols, workers):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (name.replace("/", "_").replace(":", "_").replace("=", "_") + ".pkl")
    if path.exists():
        return pickle.loads(path.read_bytes())
    t0 = time.time()
    with Pool(workers, initializer=_init, initargs=(str(TESTSET),)) as pool:
        res = [r for chunk in pool.map(_run_column, [(name, ci) for ci in range(n_cols)]) for r in chunk]
    path.write_bytes(pickle.dumps({"name": name, "rows": res}))
    print(f"{name}: {time.time() - t0:.0f}s", flush=True)
    return {"name": name, "rows": res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    cols = load_testset()
    for m in a.methods:
        run_method(m, len(cols), a.workers)


if __name__ == "__main__":
    main()

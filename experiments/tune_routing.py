"""Option 3: tune the rule-based router on the validation set only.

    python experiments/tune_routing.py --inner runs/res_K128_M513 [--inner runs/qres_...]

A bucket goes to the exact quantile knots when
    (J >= tau_j and J * n >= m_min)  or  u >= u_min  or  n_eff >= n_min
(each condition can be off), otherwise to the inner encoder. The grid is
searched exhaustively on validation gm_p95 (per-histogram p95, geometric mean
over histograms); results go to results/routing_<inner>.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

import common  # noqa: F401
from report import gm, per_item_stats

from aegram.encoder import RoutedEncoder
from aegram.eval import q_error
from training import valsets
from training.train import load_run_encoder
from valset_eval import load_items

ROOT = Path(__file__).resolve().parents[1]

TAU_J = [None, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8]
M_MIN = [2, 4, 8]
U_MIN = [None, 1 / 256, 1 / 64, 1 / 16, 1 / 4]
N_MIN = [None, 300.0, 3e3, 3e4, 1e6]


def rule_grid():
    atom = [(None, 2)] + [(t, m) for t in TAU_J if t is not None for m in M_MIN]
    return [dict(tau_j=t, m_min=m, u_min=u, n_min=n) for (t, m), u, n in itertools.product(atom, U_MIN, N_MIN)]


def prepare(items, enc):
    pre = []
    for it in items:
        inp = valsets.item_inputs(it)
        pre.append({"inp": inp, "inner": enc.encode_buckets(inp), "q": inp.quantile_knots()})
    return pre


def evaluate_rule(items, pre, rule):
    router = RoutedEncoder(None, **rule)
    qs, frac = [], []
    for it, p in zip(items, pre):
        m = router.route_mask(p["inp"])
        P = np.where(m[:, None], p["q"], p["inner"])
        h = it["h"].with_params(P)
        qs.append(q_error(h.estimate_batch(it["w"]["lo"], it["w"]["hi"]), it["truth"]))
        frac.append(m.mean())
    st = per_item_stats(qs)
    return {"gm_p95": gm(st["p95"]), "gm_p99": gm(st["p99"]), "gm_p50": gm(st["p50"]),
            "routed_frac": float(np.mean(frac))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inner", nargs="+", required=True)
    a = ap.parse_args()
    items = load_items()
    for run in a.inner:
        enc = load_run_encoder(ROOT / run)
        t0 = time.time()
        pre = prepare(items, enc)
        res = []
        for rule in rule_grid():
            res.append({**rule, **evaluate_rule(items, pre, rule)})
        res.sort(key=lambda r: (r["gm_p95"], r["gm_p99"]))
        none = next(r for r in res if all(r[k] is None for k in ("tau_j", "u_min", "n_min")))
        allq = evaluate_rule(items, pre, dict(n_min=0.0))
        out = {"inner": run, "n_rules": len(res), "best": res[0], "inner_only": none, "all_quantile": allq,
               "top": res[:25], "seconds": time.time() - t0}
        path = ROOT / "results" / f"routing_{Path(run).name}.json"
        path.write_text(json.dumps(out, indent=1))
        print(f"{run}: {len(res)} rules in {time.time() - t0:.0f}s; inner only {none['gm_p95']:.4f}, "
              f"all quantile {allq['gm_p95']:.4f}")
        for r in res[:10]:
            print(f"  tau_j={r['tau_j']} m_min={r['m_min']} u_min={r['u_min']} n_min={r['n_min']} "
                  f"gm_p95={r['gm_p95']:.4f} gm_p99={r['gm_p99']:.3f} routed={r['routed_frac']:.3f}")


if __name__ == "__main__":
    main()

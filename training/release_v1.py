"""Freeze the v1 release encoders (bundled in src/aegram/weights).

    python -m training.release_v1

Exports, from runs selected on validation set v3 (see docs/RESULTS.md and
results/test_v1_preregistration.md):

* ``aegram-v1``            quantile-residual encoder runs/qresR_K32_a1_r0.03, no routing (primary)
* ``aegram-v1-routed``     the same frozen weights (shared .npz) + atom routing tau_j = 0.5, m_min = 2
* ``aegram-exp-free-k128`` the earlier free encoder runs/res_K128_M513 (experimental ablation baseline)

Each manifest records validation metrics re-measured from the exported NumPy
weights (float32 and uint8 knots), the test-set summary of the matching
pre-registered method, scope, precision support and provenance. Nothing here
selects or tunes anything.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

from aegram.encoder import load_encoder
from training import valsets
from training.datagen.columns import GROUP_OF
from training.export import export

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "src" / "aegram" / "weights"
RUN_V1 = "runs/qresR_K32_a1_r0.03"
RUN_FREE = "runs/res_K128_M513"
ROUTING_V1 = {"tau_j": 0.5, "m_min": 2, "u_min": None, "n_min": None}

SCOPE = (
    "Pretrained on synthetic data only. Validation set v3 and test set v1 use the same 14 synthetic distribution "
    "families as training (unseen seeds and samples): the reported results demonstrate in-distribution "
    "generalization, not generalization to unseen distribution families or to real-world datasets."
)
PRECISION = {
    "supported": ["float32", "float16", "uint8"],
    "note": "knots are stored at the histogram's param_dtype; the encoder itself runs in float64. uint8 is the "
            "memory-efficient candidate (4 shape bytes per non-empty bucket vs 8 for float16 and 16 for float32; "
            "small accuracy cost on test v1).",
}
OBJECTIVE = (
    "Training objective (denoising: targets are population CDFs of the bucket): grid hybrid loss "
    "(L1 on the 129-point target grid + 0.3 * Huber log-ratio surrogate on grid ranges) + data-anchored terms "
    "(16 population values per bucket, inclusive/exclusive shares, one-sided and pairwise ranges; weight 1) "
    "+ 0.03 * L1 correction penalty (x-corrections weighted by 1 + 10 J). Epoch selected on the validation "
    "end-to-end q-error (gm_p95) behind the router tau_j = 0.5, m_min = 2. Differs from the DirectFit baseline, "
    "which minimizes the grid hybrid objective per bucket against the sample (or full-data) ECDF, without "
    "data anchors, population targets or a correction penalty."
)

RELEASES = [
    {
        "name": "aegram-v1", "run": RUN_V1, "routing": None, "weights_from": None, "status": "release (primary)",
        "test": {"float32": "enc:qres=runs/qresR_K32_a1_r0.03", "uint8": "enc:qres=runs/qresR_K32_a1_r0.03@u8"},
        "description": "Quantile-residual encoder (Option 2): exact sample quantile knots corrected by "
                       "make_valid(q + tanh(MLP)); no routing.",
    },
    {
        "name": "aegram-v1-routed", "run": RUN_V1, "routing": ROUTING_V1, "weights_from": "aegram-v1",
        "status": "release (alternative configuration of the same frozen weights)",
        "test": {"float32": "routed:qres=runs/qresR_K32_a1_r0.03:0.5:2:None:None",
                 "uint8": "routed:qres=runs/qresR_K32_a1_r0.03:0.5:2:None:None@u8"},
        "description": "aegram-v1 weights behind atom routing: buckets with J >= 0.5 and J*n >= 2 keep the exact "
                       "quantile knots. Rule tuned on validation for the free K128 encoder "
                       "(results/routing_res_K128_M513.json) and used as the selection router while training "
                       "aegram-v1; re-tuning on validation for aegram-v1 itself selected no routing "
                       "(results/routing_qresR_K32_a1_r0.03.json). More stable across training seeds, slightly "
                       "less accurate for the selected seed.",
    },
    {
        "name": "aegram-exp-free-k128", "run": RUN_FREE, "routing": None, "weights_from": None,
        "status": "experimental ablation baseline (not for deployment)",
        "test": {"float32": "enc:free128=runs/res_K128_M513"},
        "description": "Earlier free encoder (softmax-gap head, K = 128, grid-only objective, no anchors). Fails "
                       "on atomic distributions; kept for ablations. Routed version on test: see docs/RESULTS.md.",
    },
]


def _gm(x):
    return float(np.exp(np.mean(np.log(x))))


def test_summary(method: str) -> dict | None:
    from compare_test import OUT as TEST_OUT, load_testset  # experiments/ is on sys.path (see main)

    path = TEST_OUT / (method.replace("/", "_").replace(":", "_").replace("=", "_") + ".pkl")
    if not path.exists():
        return None
    rows = pickle.loads(path.read_bytes())["rows"]
    cols = load_testset()
    p95 = np.array([r["p95"] for r in rows])
    grp = np.array([GROUP_OF[cols[r["ci"]]["family"]] for r in rows])
    return {"gm_p95": _gm(p95), "gm_p99": _gm(np.array([r["p99"] for r in rows])),
            **{f"gm_p95_{g}": _gm(p95[grp == g]) for g in ("smooth", "atomic", "intlike")},
            "n_histograms": len(rows), "mean_bytes": float(np.mean([r["nbytes"] for r in rows]))}


def main():
    import argparse
    import sys

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    out = Path(ap.parse_args().out)
    sys.path.insert(0, str(ROOT / "experiments"))
    items = valsets.cached_items(ROOT / "corpus" / "valset_v3.pkl", None, None)
    for rel in RELEASES:
        path = export(ROOT / rel["run"], rel["name"], out, routing=rel["routing"], weights_from=rel["weights_from"])
        enc = load_encoder(path)
        man = json.loads(path.read_text())
        val = {pdt: valsets.evaluate_encoder(items, enc, param_dtype=pdt) for pdt in ("float32", "uint8")}
        man.update({
            "description": rel["description"],
            "status": rel["status"],
            "scope": SCOPE,
            "precision": PRECISION,
            "training_objective": OBJECTIVE if rel["run"] == RUN_V1 else
            "Grid hybrid loss only (L1 + 0.3 * range surrogate on a 513-point target grid), population targets; "
            "epoch selected on validation gm_p95 without routing.",
            "selection": {
                "validation_set": "corpus/valset_v3.pkl (168 histograms, seeds 0-1, base seed 777)",
                "validation_v3_measured": val,
                "protocol": "results/test_v1_preregistration.md",
            },
            "test_v1": {pdt: test_summary(m) for pdt, m in rel["test"].items()},
            "results": "docs/RESULTS.md",
        })
        path.write_text(json.dumps(man, indent=1))
        load_encoder(path)
        print(f"{rel['name']}: val gm_p95 float32={val['float32']['gm_p95']:.4f} uint8={val['uint8']['gm_p95']:.4f}; "
              f"test={man['test_v1']['float32']['gm_p95'] if man['test_v1']['float32'] else None}")


if __name__ == "__main__":
    main()

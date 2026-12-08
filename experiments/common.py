"""Shared helpers for experiment scripts (run from the repo root)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # make `training` importable

from aegram.eval import ExactColumn, make_workload, q_error  # noqa: E402
from training.datagen import columns  # noqa: E402

RESULTS = ROOT / "results"


def synthetic_columns(families, seeds, N, base_seed=1000):
    """Yield (family, seed, values)."""
    for fam in families:
        for s in seeds:
            rng = np.random.default_rng([base_seed, s, list(columns.FAMILIES).index(fam)])
            yield fam, s, columns.generate(fam, N, rng)


def workload_for(exact: ExactColumn, n: int, seed: int):
    return make_workload(exact.sorted, exact.kind, n, np.random.default_rng(seed))


def qerrors(h, w, truth):
    return q_error(h.estimate_batch(w["lo"], w["hi"], w["lo_inc"], w["hi_inc"]), truth)


def pct(q, p):
    return float(np.percentile(q, p))


def save_json(obj, name):
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(obj, indent=1, default=float))
    return path

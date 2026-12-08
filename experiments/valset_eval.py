"""Evaluate shape producers on the validation set v3 (model selection / tuning only).

    python experiments/valset_eval.py [--methods ...] [--runs runs/a runs/b ...]

Per-item q-error statistics are cached in results/valset_v3_stats.pkl, so
methods can be added incrementally. All methods share each item's sample,
boundaries and counts; only the four knots per bucket differ.
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np

import common  # noqa: F401  (sys.path)
from report import GROUP_OF, per_item_stats, table

from aegram import fitting
from aegram.features import DENSE_GRID, FINE_GRID
from aegram.spline import UNIFORM_PARAMS
from training import valsets
from training.train import load_run_encoder

ROOT = Path(__file__).resolve().parents[1]
VALSET = ROOT / "corpus" / "valset_v3.pkl"
CACHE = ROOT / "results" / "valset_v3_stats.pkl"
DENSE_IDX = np.rint(DENSE_GRID * 512).astype(int)


def load_items():
    return pickle.loads(VALSET.read_bytes())


def meta_of(items):
    return [{"family": it["family"], "group": GROUP_OF[it["family"]], "f": it["f"], "B": it["B"]} for it in items]


def rows_of(it):
    c = it["h"].counts
    return c[c > 0].astype(np.float64)


def baseline_fns():
    fns = {
        "ew": lambda it: np.tile(UNIFORM_PARAMS, (len(it["n"]), 1)),
        "quantile_grid": lambda it: fitting.quantile_params(it["E_fine"], FINE_GRID),  # 1/512-grid reference
        "quantile": lambda it: it["base"],
        "directfit": lambda it: fitting.directfit_params(it["E_fine"][:, DENSE_IDX], rows_of(it)),
    }
    for kappa in (0.1, 0.3, 1.0, 3.0):
        fns[f"shrink_k{kappa:g}"] = (lambda k: lambda it: fitting.shrink_params(it["base"], it["n_eff"], k))(kappa)
    return fns


def evaluate_method(items, fn, param_dtype="float32"):
    return per_item_stats(valsets.qerrors_params(items, fn, param_dtype))


def load_cache():
    return pickle.loads(CACHE.read_bytes()) if CACHE.exists() else {}


def save_cache(stats):
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_bytes(pickle.dumps(stats))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--show", nargs="*", default=None)
    a = ap.parse_args()
    items = load_items()
    meta = meta_of(items)
    stats = load_cache()
    fns = baseline_fns()
    todo = {m: fns[m] for m in (a.methods if a.methods is not None else fns)}
    for r in a.runs:
        enc = load_run_encoder(ROOT / r)
        todo[f"enc:{Path(r).name}"] = (lambda e: lambda it: e.encode_buckets(valsets.item_inputs(it)))(enc)
    for name, fn in todo.items():
        if name in stats and not a.force:
            continue
        t0 = time.time()
        stats[name] = evaluate_method(items, fn)
        save_cache(stats)
        print(f"{name}: {time.time() - t0:.0f}s", flush=True)
    show = a.show or list(stats)
    for by in (None, "group", "f"):
        print(table(stats, meta, "p95", by, show))
        print()
    print(table(stats, meta, "p99", "group", show))


if __name__ == "__main__":
    main()

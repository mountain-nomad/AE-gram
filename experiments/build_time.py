"""Build-time measurement (CPU, single thread): median of repeated builds with
a per-phase breakdown (sort, bucketize, ECDF, quantiles, atom detection,
shape producer, store).

    python experiments/build_time.py --methods ew quantile enc:...=runs/... [--repeats 7]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

import common  # noqa: F401,E402
from compare_test import parse_method  # noqa: E402
from training.datagen import columns  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
N = 1_000_000
COLS = {"normal": 3, "spiky": 1, "lattice": 5, "zipf_int": 1, "sorted_keys": 2}  # family -> seed
FS = (0.01, 0.1, 1.0)
BS = (64, 256)
PHASES = ("sort", "bucketize", "ecdf", "quantiles", "atoms", "encode", "store")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--out", default="build_time.json")
    a = ap.parse_args()
    data = {}
    for fam, seed in COLS.items():
        rng = np.random.default_rng([4242, seed, list(columns.FAMILIES).index(fam)])
        x = columns.generate(fam, N, rng)
        data[fam] = {f: (x if f >= 1 else x[rng.choice(N, int(f * N), replace=False)]) for f in FS}
        print(fam, x.dtype, flush=True)
    rows = []
    for name in a.methods:
        build = parse_method(name, N)
        reps = max(1, a.repeats // 3) if "directfit" in name else a.repeats
        for fam in COLS:
            for f in FS:
                for B in BS:
                    s = data[fam][f]
                    build(s, B, None, {})  # warm-up
                    tot, profs = [], []
                    for _ in range(reps):
                        prof = {}
                        t0 = time.perf_counter()
                        h = build(s, B, None, prof)
                        tot.append(time.perf_counter() - t0)
                        profs.append(prof)
                    rows.append({"method": name, "family": fam, "f": f, "n_sample": len(s), "B": B,
                                 "n_nonempty": int((h.counts > 0).sum()), "ms": 1e3 * float(np.median(tot)),
                                 "phases_ms": {k: 1e3 * float(np.median([p.get(k, 0.0) for p in profs]))
                                               for k in PHASES}})
        print(f"{name} done", flush=True)
    (ROOT / "results" / a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

"""Synthetic pretraining corpus: seeded, appendable shards of bucket examples.

Each example is one non-empty equi-width bucket:
  ecdf_f  [513]      sample ECDF at features.FINE_GRID (j/512); encoder inputs for any
                     K in {32,64,128,256} are exact subsets (midpoints); plain-AE target
  target_f [513]     population CDF of the bucket at FINE_GRID (denoising target)
  n       sample rows in the bucket
  f       global sampling fraction (1 = full data)
  rows    population rows in the bucket (scale of the range surrogate)
  src     0 = source A (bucketed synthetic column), 1 = source B (direct shape)
  fam     family index (columns.FAMILIES or shapes.SHAPES order)
  base    [4] exact sample quantile knots (aegram.inputs.BucketInputs), float64   (v3)
  J       largest share of one exact value in the bucket sample                   (v3)
  u       normalized width of one value's unit (1/w integer columns, 0 float)     (v3)
  a_tlo, a_thi, a_flo, a_fhi  [A]  data anchors (v4): A population values of the bucket
          drawn uniformly over rows (so atoms are drawn in proportion to their mass, like
          query constants taken from the data). For a value v: a_tlo / a_thi = normalized
          start / end of v (equal for float columns; [v, v+1) for integers), a_flo = share
          of bucket rows < v, a_fhi = share <= v. Drawn from a separate RNG stream, so the
          other fields are identical to v3.
All per-bucket quantities are computed by aegram.inputs, the code used at build time.

Usage:
  python -m training.datagen.corpus --out corpus/main --n 100000 --seed 1 [--exclude heavy_tail ...]
Shards are named by (seed, shard index); re-running with a larger --n appends shards.
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from aegram.domain import FloatDomain, IntDomain, column_kind
from aegram.features import FINE_GRID
from aegram.inputs import BucketInputs
from training.datagen import columns, shapes

SHARD_SIZE = 5000
MAX_BUCKETS_PER_COLUMN = 48
N_ANCHORS = 16


def _anchors(arng, dom, p, ppos, pst, pen, buckets):
    """Data anchors for ``buckets`` from the sorted population ``p`` (see module doc)."""
    st = pst[buckets].astype(np.int64)
    rows = (pen - pst)[buckets].astype(np.int64)
    idx = st[:, None] + np.floor(arng.random((len(buckets), N_ANCHORS)) * rows[:, None]).astype(np.int64)
    idx = np.minimum(idx, (st + rows - 1)[:, None])
    vals = p[idx]
    lt = np.searchsorted(p, vals.ravel(), side="left").reshape(idx.shape) - st[:, None]
    le = np.searchsorted(p, vals.ravel(), side="right").reshape(idx.shape) - st[:, None]
    b = np.repeat(buckets, N_ANCHORS)
    t, unit = dom.in_bucket_pos(p, idx.ravel(), b)
    t = np.broadcast_to(t, b.shape).reshape(idx.shape)
    unit = np.broadcast_to(unit, b.shape).reshape(idx.shape)
    return {"a_tlo": t, "a_thi": np.minimum(t + unit, 1.0),
            "a_flo": lt / rows[:, None], "a_fhi": le / rows[:, None]}


def _logu(rng, a, b):
    return float(np.exp(rng.uniform(np.log(a), np.log(b))))


def _from_column(rng, fams, arng):
    fam = fams[rng.integers(len(fams))]
    N = int(_logu(rng, 1e4, 1e6))
    x = columns.generate(fam, N, rng)
    if rng.random() < 0.2:
        f, sample = 1.0, x
    else:
        f = _logu(rng, 1e-3, 0.3)
        S = max(int(round(f * N)), 50)
        if S >= N:
            f, sample = 1.0, x
        else:
            sample = x[rng.choice(N, S, replace=False)]
            f = S / N
    kind = column_kind(sample)
    s = np.sort(sample)
    if s[0] == s[-1]:
        return None
    B = int(_logu(rng, 8, 512))
    dom = FloatDomain(s[0], s[-1], B) if kind == "float" else IntDomain(int(s[0]), int(s[-1]), B, kind)
    pos, st, en = dom.bucket_ranges(s)
    ne = np.flatnonzero(en > st)
    if len(ne) > MAX_BUCKETS_PER_COLUMN:
        ne = np.sort(rng.choice(ne, MAX_BUCKETS_PER_COLUMN, replace=False))
    p = np.sort(x)
    if kind == "float":
        p = p[(p >= dom.lo) & (p <= dom.hi)]
    else:
        nd = np.int64 if kind == "int64" else np.uint64
        p = p[(p >= np.array(dom.lo, dtype=nd)) & (p <= np.array(dom.hi, dtype=nd))]
    ppos, pst, pen = dom.bucket_ranges(p)
    inp = BucketInputs(dom, s, pos, st, en, ne)
    J, u = inp.atom_stats()
    anc = _anchors(arng, dom, p, ppos, pst, pen, ne)
    return {
        **anc,
        "ecdf_f": inp.ecdf(FINE_GRID),
        "target_f": dom.ecdf_on_grid(ppos, pst, pen, ne, FINE_GRID),
        "n": (en - st)[ne].astype(np.float64),
        "f": np.full(len(ne), f),
        "rows": (pen - pst)[ne].astype(np.float64),
        "src": np.zeros(len(ne), np.int8),
        "fam": np.full(len(ne), list(columns.FAMILIES).index(fam), np.int8),
        "base": inp.quantile_knots(),
        "J": J,
        "u": u,
    }


def _ecdf_sorted(s, grid):
    return np.searchsorted(s, grid, side="right") / len(s)


def _from_shape(rng, shape_names, arng):
    sh = shape_names[rng.integers(len(shape_names))]
    rows = int(_logu(rng, 5, 1e6))
    P = min(rows, 20000)
    pop = np.sort(shapes.generate(sh, P, rng))
    if rng.random() < 0.2:
        sample, f = pop, 1.0
    else:
        f0 = _logu(rng, 1e-3, 1.0)
        n = int(np.clip(round(f0 * rows), 1, P))
        sample = np.sort(rng.choice(pop, n, replace=False))
        f = min(n / rows, 1.0) if n < P or rows > P else 1.0
    dom = FloatDomain(0.0, 1.0, 1)
    pos, st, en = dom.bucket_ranges(sample)
    inp = BucketInputs(dom, sample, pos, st, en, np.array([0]))
    J, u = inp.atom_stats()
    ppos, pst, pen = dom.bucket_ranges(pop)
    anc = _anchors(arng, dom, pop, ppos, pst, pen, np.array([0]))
    return {
        **anc,
        "ecdf_f": inp.ecdf(FINE_GRID),
        "target_f": _ecdf_sorted(pop, FINE_GRID)[None],
        "n": np.array([float(len(sample))]),
        "f": np.array([f]),
        "rows": np.array([float(rows)]),
        "src": np.ones(1, np.int8),
        "fam": np.array([list(shapes.SHAPES).index(sh)], np.int8),
        "base": inp.quantile_knots(),
        "J": J,
        "u": u,
    }


def make_shard(args):
    out_dir, seed, shard, n_examples, exclude = args
    rng = np.random.default_rng([seed, shard])
    arng = np.random.default_rng([seed, shard, 99])  # anchors: separate stream (v3 fields unchanged)
    fams = columns.train_families(exclude)
    drop = {s for e in exclude for s in shapes.HELDOUT_SHAPE_MAP.get(e, ())}
    shape_names = [s for s in shapes.SHAPES if s not in drop]
    parts, got_a, got_b = [], 0, 0
    half = n_examples // 2
    while got_a < half:
        d = _from_column(rng, fams, arng)
        if d is None:
            continue
        take = min(len(d["n"]), half - got_a)
        parts.append({k: v[:take] for k, v in d.items()})
        got_a += take
    while got_b < n_examples - half:
        parts.append(_from_shape(rng, shape_names, arng))
        got_b += 1
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    for k in ("ecdf_f", "target_f"):
        data[k] = data[k].astype(np.float32)
    for k in ("n", "f", "rows", "base", "u"):
        data[k] = data[k].astype(np.float64)
    data["J"] = data["J"].astype(np.float32)
    for k in ("a_tlo", "a_thi", "a_flo", "a_fhi"):
        data[k] = data[k].astype(np.float64)
    path = Path(out_dir) / f"shard_s{seed}_{shard:04d}.npz"
    np.savez(path, **data)
    return str(path)


def generate(out_dir, n, seed, exclude=(), workers=6):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_shards = int(np.ceil(n / SHARD_SIZE))
    todo = [(str(out), seed, i, SHARD_SIZE, tuple(exclude)) for i in range(n_shards)
            if not (out / f"shard_s{seed}_{i:04d}.npz").exists()]
    t0 = time.time()
    with Pool(workers) as pool:
        for i, p in enumerate(pool.imap_unordered(make_shard, todo)):
            print(f"  {p} ({i + 1}/{len(todo)}, {time.time() - t0:.0f}s)", flush=True)
    meta = {"seed": seed, "n_shards": n_shards, "shard_size": SHARD_SIZE, "exclude": list(exclude),
            "families": columns.train_families(exclude)}
    (out / f"meta_s{seed}.json").write_text(json.dumps(meta, indent=1))


def load(out_dir, max_examples=None, seed=None):
    files = sorted(Path(out_dir).glob(f"shard_s{seed}_*.npz" if seed is not None else "shard_*.npz"))
    parts, total = [], 0
    for f in files:
        with np.load(f) as z:
            parts.append({k: z[k] for k in z.files})
        total += len(parts[-1]["n"])
        if max_examples and total >= max_examples:
            break
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if max_examples:
        data = {k: v[:max_examples] for k, v in data.items()}
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    generate(a.out, a.n, a.seed, a.exclude, a.workers)


if __name__ == "__main__":
    main()

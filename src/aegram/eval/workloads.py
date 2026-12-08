"""Range-query workload generation in the column's native dtype.

Query types (default mix):
  data2    two random data values as inclusive bounds          30%
  uniform2 two uniform points of the domain                    20%
  narrow   data value + width 10**U(-6, -1) of the domain       30%
  le       x <= c  (c a data value)                            10%
  ge       x >= c                                              10%
Integer bounds are generated in uint64 offset space, so int64/uint64 columns
of any span are exact.
"""

from __future__ import annotations

import numpy as np

from ..domain import U64

DEFAULT_MIX = {"data2": 0.3, "uniform2": 0.2, "narrow": 0.3, "le": 0.1, "ge": 0.1}
QTYPES = list(DEFAULT_MIX)


def make_workload(sorted_vals: np.ndarray, kind: str, n: int, rng: np.random.Generator, mix=None) -> dict:
    mix = mix or DEFAULT_MIX
    p = np.array([mix.get(k, 0.0) for k in QTYPES])
    qt = rng.choice(len(QTYPES), size=n, p=p / p.sum())
    v = sorted_vals
    if len(v) == 0:
        raise ValueError("empty column")
    if kind == "float":
        return _float_workload(v, qt, rng)
    return _int_workload(v, kind, qt, rng)


def _float_workload(v, qt, rng):
    n = len(qt)
    lo_v, hi_v = float(v[0]), float(v[-1])
    span = max(hi_v - lo_v, 1e-300)
    a = v[rng.integers(0, len(v), n)].astype(np.float64)
    b = v[rng.integers(0, len(v), n)].astype(np.float64)
    u1 = rng.uniform(lo_v, hi_v, n)
    u2 = rng.uniform(lo_v, hi_v, n)
    width = span * 10.0 ** rng.uniform(-6, -1, n)
    lo = np.select([qt == 0, qt == 1, qt == 2, qt == 3, qt == 4],
                   [np.minimum(a, b), np.minimum(u1, u2), a - 0.5 * width, np.full(n, -np.inf), a])
    hi = np.select([qt == 0, qt == 1, qt == 2, qt == 3, qt == 4],
                   [np.maximum(a, b), np.maximum(u1, u2), a + 0.5 * width, a, np.full(n, np.inf)])
    return {"lo": lo, "hi": hi, "lo_inc": np.ones(n, bool), "hi_inc": np.ones(n, bool), "qtype": qt}


def _int_workload(v, kind, qt, rng):
    n = len(qt)
    nd = np.int64 if kind == "int64" else np.uint64
    lo_py, hi_py = int(v[0]), int(v[-1])
    lo_u = np.uint64(lo_py % U64)
    span_m1 = hi_py - lo_py  # fits uint64
    off_all = v.astype(np.uint64) - lo_u
    a = off_all[rng.integers(0, len(v), n)]
    b = off_all[rng.integers(0, len(v), n)]
    u1 = rng.integers(0, span_m1, size=n, dtype=np.uint64, endpoint=True)
    u2 = rng.integers(0, span_m1, size=n, dtype=np.uint64, endpoint=True)
    frac = 10.0 ** rng.uniform(-6, -1, n)
    width = np.floor(np.minimum(frac * float(span_m1), float(span_m1))).astype(np.uint64)
    half = width // np.uint64(2)
    smax = np.full(n, span_m1, dtype=np.uint64)
    nar_lo = np.where(a >= half, a - half, np.zeros(n, dtype=np.uint64))
    room = smax - a
    nar_hi = a + np.minimum(half, room)
    lo_off = np.select([qt == 0, qt == 1, qt == 2, qt == 3, qt == 4],
                       [np.minimum(a, b), np.minimum(u1, u2), nar_lo, np.zeros(n, np.uint64), a])
    hi_off = np.select([qt == 0, qt == 1, qt == 2, qt == 3, qt == 4],
                       [np.maximum(a, b), np.maximum(u1, u2), nar_hi, a, smax])
    lo = (lo_off.astype(np.uint64) + lo_u).view(np.uint64)
    hi = (hi_off.astype(np.uint64) + lo_u).view(np.uint64)
    if kind == "int64":
        lo, hi = lo.view(np.int64), hi.view(np.int64)
    return {"lo": lo.astype(nd), "hi": hi.astype(nd), "lo_inc": np.ones(n, bool), "hi_inc": np.ones(n, bool), "qtype": qt}

"""Equi-width bucket domains with exact handling of int64 / uint64 columns.

Two domain types share one interface:

* :class:`FloatDomain` - float64 columns. B buckets of width ``w = (hi - lo) / B``.
  Position ``pos = clip((v - lo) / w, 0, B)``; bucket ``min(floor(pos), B - 1)``.
  Range predicates use continuous semantics (inclusive/exclusive bounds are
  indistinguishable in the estimate).

* :class:`IntDomain` - integer columns (int64 or uint64, dates as int64).
  The domain is the half-open integer range ``[lo, hi + 1)``; each value ``v``
  owns the unit interval ``[v, v + 1)``. ``span = hi - lo + 1`` is a Python int
  (up to 2**64). Bucket boundaries (as offsets from ``lo``) are
  ``o_i = floor(i * span / B)``, computed exactly with Python ints.
  Values are never cast to float before bucketing; offsets ``v - lo`` are
  computed in uint64 wrap-around arithmetic (exact because ``v >= lo``).
  Only an offset *within one bucket* is converted to float64.

Common interface used by the histograms::

    pos, starts, ends = dom.bucket_ranges(sorted_values)
    F = dom.ecdf_on_grid(pos, starts, ends, buckets, grid)   # [len(buckets), len(grid)]
    state, bucket, t = dom.locate(values, inc)                 # query points

``locate`` returns ``state`` 0 (below the domain: cumulative mass 0),
1 (inside: mass = prefix[bucket] + count[bucket] * F(t)), 2 (above: total).
For integer domains ``inc = 0`` asks for the mass of values ``< v`` and
``inc = 1`` for values ``<= v``.
"""

from __future__ import annotations

import numpy as np

U64 = 2**64


def column_kind(values: np.ndarray) -> str:
    """Map an array dtype to 'float', 'int64' or 'uint64'."""
    dt = np.asarray(values).dtype
    if dt.kind == "f":
        return "float"
    if dt.kind == "b":
        return "int64"
    if dt.kind == "i":
        return "int64"
    if dt.kind == "u":
        return "uint64" if dt.itemsize == 8 else "int64"
    if dt.kind == "M":
        return "int64"
    raise TypeError(f"unsupported column dtype {dt} (numeric, bool and datetime64 only)")


def to_native(values, kind: str) -> np.ndarray:
    """Convert a column to its native computation dtype without precision loss."""
    a = np.asarray(values)
    if kind == "float":
        return a.astype(np.float64, copy=False)
    if a.dtype.kind == "M":
        return a.view(np.int64)
    if kind == "int64":
        return a.astype(np.int64, copy=False)
    return a.astype(np.uint64, copy=False)


class FloatDomain:
    kind = "float"

    def __init__(self, lo: float, hi: float, n_buckets: int):
        lo, hi = float(lo), float(hi)
        if not (np.isfinite(lo) and np.isfinite(hi)):
            raise ValueError("domain bounds must be finite")
        if not hi > lo:
            raise ValueError("FloatDomain needs hi > lo (constant columns use the point-mass path)")
        B = int(n_buckets)
        if B < 1:
            raise ValueError("n_buckets must be >= 1")
        w = (hi - lo) / B
        if not (np.isfinite(w) and w > 0.0):
            raise ValueError("domain width overflows float64")
        self.lo, self.hi, self.B, self.w = lo, hi, B, w

    # ---- build ------------------------------------------------------------
    def pos(self, v) -> np.ndarray:
        return np.clip((np.asarray(v, dtype=np.float64) - self.lo) / self.w, 0.0, float(self.B))

    def bucket_ranges(self, sorted_vals: np.ndarray):
        pos = self.pos(sorted_vals)
        starts = np.searchsorted(pos, np.arange(self.B, dtype=np.float64), side="left")
        ends = np.append(starts[1:], len(pos))
        return pos, starts, ends

    def ecdf_on_grid(self, pos, starts, ends, buckets, grid) -> np.ndarray:
        buckets = np.asarray(buckets, dtype=np.int64)
        keys = buckets[:, None].astype(np.float64) + np.asarray(grid)[None, :]
        cnt = np.searchsorted(pos, keys.ravel(), side="right").reshape(keys.shape)
        n = (ends - starts)[buckets].astype(np.float64)
        F = (cnt - starts[buckets][:, None]) / n[:, None]
        return np.clip(F, 0.0, 1.0)

    def in_bucket_pos(self, sorted_vals, idx, b):
        """Normalized position in its bucket of element ``idx`` (in bucket ``b``)
        and the normalized width of one value's unit (0: point values)."""
        t = np.clip(self.pos(np.asarray(sorted_vals)[idx]) - b, 0.0, 1.0)
        return t, np.zeros(t.shape)

    # ---- query ------------------------------------------------------------
    def locate(self, x, inc=None):
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        if np.any(np.isnan(x)):
            raise ValueError("query bounds must not be NaN")
        state = np.where(x < self.lo, 0, np.where(x >= self.hi, 2, 1)).astype(np.int8)
        pos = np.clip((x - self.lo) / self.w, 0.0, float(self.B))
        b = np.minimum(np.floor(pos), self.B - 1).astype(np.int64)
        t = np.clip(pos - b, 0.0, 1.0)
        return state, b, t

    def header_bounds(self):
        return self.lo, self.hi


class IntDomain:
    def __init__(self, lo: int, hi: int, n_buckets: int, kind: str):
        if kind not in ("int64", "uint64"):
            raise ValueError(kind)
        lo, hi = int(lo), int(hi)
        if hi <= lo:
            raise ValueError("IntDomain needs hi > lo (constant columns use the point-mass path)")
        self.kind = kind
        self.np_dtype = np.int64 if kind == "int64" else np.uint64
        self.lo, self.hi = lo, hi
        self.span = hi - lo + 1  # Python int, up to 2**64
        B = min(int(n_buckets), self.span)
        if B < 1:
            raise ValueError("n_buckets must be >= 1")
        self.B = B
        bounds = [(i * self.span) // B for i in range(B + 1)]  # exact
        self.edges = np.array(bounds[:-1], dtype=np.uint64)  # offsets of bucket starts
        self.widths = np.array([bounds[i + 1] - bounds[i] for i in range(B)], dtype=np.float64)
        self.lo_u = np.uint64(lo % U64)
        self._lo_native = np.array([lo], dtype=self.np_dtype)
        self._hi_native = np.array([hi], dtype=self.np_dtype)

    # ---- helpers ----------------------------------------------------------
    def offsets(self, v) -> np.ndarray:
        """uint64 offsets ``v - lo`` for in-domain values (exact)."""
        a = np.atleast_1d(np.asarray(v, dtype=self.np_dtype))
        return a.astype(np.uint64) - self.lo_u  # array arithmetic wraps mod 2**64

    def bucket_of_offset(self, off: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.edges, off, side="right").astype(np.int64) - 1

    # ---- build ------------------------------------------------------------
    def bucket_ranges(self, sorted_vals: np.ndarray):
        off = self.offsets(sorted_vals)
        starts = np.searchsorted(off, self.edges, side="left")
        ends = np.append(starts[1:], len(off))
        b = self.bucket_of_offset(off)
        rel = (off - self.edges[b]).astype(np.float64)
        pos = b.astype(np.float64) + rel / self.widths[b]
        return pos, starts, ends

    def ecdf_on_grid(self, pos, starts, ends, buckets, grid) -> np.ndarray:
        buckets = np.asarray(buckets, dtype=np.int64)
        w = self.widths[buckets][:, None]
        X = np.asarray(grid)[None, :] * w
        k = np.floor(X)
        frac = X - k
        keys = buckets[:, None].astype(np.float64) + k / w
        lt = np.searchsorted(pos, keys.ravel(), side="left").reshape(keys.shape)
        le = np.searchsorted(pos, keys.ravel(), side="right").reshape(keys.shape)
        n = (ends - starts)[buckets].astype(np.float64)
        F = (lt - starts[buckets][:, None] + frac * (le - lt)) / n[:, None]
        return np.clip(F, 0.0, 1.0)

    def in_bucket_pos(self, sorted_vals, idx, b):
        """Normalized start of the unit ``[v, v + 1)`` of element ``idx`` (in
        bucket ``b``), from exact uint64 offsets, and the unit's normalized
        width ``1 / w_b``."""
        off = self.offsets(np.asarray(sorted_vals)[idx])
        w = self.widths[b]
        rel = (off - self.edges[b]).astype(np.float64)
        return rel / w, 1.0 / w

    # ---- query ------------------------------------------------------------
    def locate(self, v, inc):
        """``inc`` = 0: mass of values < v; 1: mass of values <= v."""
        v = np.atleast_1d(np.asarray(v, dtype=self.np_dtype))
        inc = np.broadcast_to(np.asarray(inc, dtype=np.int64), v.shape)
        lo, hi = self._lo_native, self._hi_native
        below = np.where(inc == 1, v < lo, v <= lo)
        above = np.where(inc == 1, v >= hi, v > hi)
        state = np.where(below, 0, np.where(above, 2, 1)).astype(np.int8)
        inside = state == 1
        b = np.zeros(v.shape, dtype=np.int64)
        t = np.zeros(v.shape, dtype=np.float64)
        if np.any(inside):
            off = self.offsets(v[inside])
            bi = self.bucket_of_offset(off)
            rel = (off - self.edges[bi]).astype(np.float64)
            b[inside] = bi
            t[inside] = np.clip((rel + inc[inside]) / self.widths[bi], 0.0, 1.0)
        return state, b, t

    def header_bounds(self):
        return self.lo, self.hi

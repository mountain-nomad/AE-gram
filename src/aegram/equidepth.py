"""Equi-depth histogram: external comparison baseline (uniform spread per bucket).

Bucket starts are the sample values at ranks ``floor(j * n / B)`` (deduplicated),
so heavy duplicates produce fewer, wider buckets. Each bucket stores its start
value (8 bytes, native dtype) and a float32 count; the column max is in the
header. Same NULL, integer and serialization conventions as
:class:`aegram.EquiWidthHistogram`.
"""

from __future__ import annotations

import struct

import numpy as np

from .domain import U64
from .equiwidth import (
    _KIND, _KIND_INV, _LAYOUT, _LAYOUT_INV, _as_native, _normalize_bound, _pack_scalar,
    _unpack_scalar, split_nulls, to_native,
)

MAGIC = b"AEGD"
VERSION = 1
HEADER = struct.Struct("<4sBBBI8s8sddd")  # 51 bytes


class _EdgeDomain:
    """Explicit bucket starts; last bucket ends at hi (float: closed; int: hi + 1)."""

    def __init__(self, kind, starts_native: np.ndarray, hi):
        self.kind = kind
        self.B = len(starts_native)
        self.starts = starts_native
        if kind == "float":
            self.lo, self.hi = float(starts_native[0]), float(hi)
            ends = np.append(starts_native[1:].astype(np.float64), self.hi)
            self.widths = ends - starts_native.astype(np.float64)
        else:
            self.np_dtype = np.int64 if kind == "int64" else np.uint64
            self.lo, self.hi = int(starts_native[0]), int(hi)
            self.lo_u = np.uint64(self.lo % U64)
            self.off = starts_native.astype(np.uint64) - self.lo_u
            span = self.hi - self.lo + 1
            offs = [int(o) for o in self.off] + [span]
            self.widths = np.array([offs[i + 1] - offs[i] for i in range(self.B)], dtype=np.float64)
            self._lo_n = np.array([self.lo], dtype=self.np_dtype)
            self._hi_n = np.array([self.hi], dtype=self.np_dtype)

    def locate(self, x, inc):
        if self.kind == "float":
            x = np.atleast_1d(np.asarray(x, dtype=np.float64))
            state = np.where(x < self.lo, 0, np.where(x >= self.hi, 2, 1)).astype(np.int8)
            b = np.clip(np.searchsorted(self.starts, x, side="right") - 1, 0, self.B - 1)
            w = self.widths[b]
            with np.errstate(invalid="ignore", divide="ignore"):
                t = np.where(w > 0, (x - self.starts[b]) / w, 1.0)
            return state, b, np.clip(t, 0.0, 1.0)
        v = np.atleast_1d(np.asarray(x, dtype=self.np_dtype))
        inc = np.broadcast_to(np.asarray(inc, dtype=np.int64), v.shape)
        below = np.where(inc == 1, v < self._lo_n, v <= self._lo_n)
        above = np.where(inc == 1, v >= self._hi_n, v > self._hi_n)
        state = np.where(below, 0, np.where(above, 2, 1)).astype(np.int8)
        b = np.zeros(v.shape, dtype=np.int64)
        t = np.zeros(v.shape)
        m = state == 1
        if np.any(m):
            off = v[m].astype(np.uint64) - self.lo_u
            bi = np.searchsorted(self.off, off, side="right").astype(np.int64) - 1
            rel = (off - self.off[bi]).astype(np.float64)
            b[m] = bi
            t[m] = np.clip((rel + inc[m]) / self.widths[bi], 0.0, 1.0)
        return state, b, t


class EquiDepthHistogram:
    @classmethod
    def build(cls, values, n_buckets: int, *, table_rows=None, null_count: int = 0) -> "EquiDepthHistogram":
        kind, v, sample_rows = split_nulls(values, null_count)
        N = float(sample_rows if table_rows is None else table_rows)
        n = len(v)
        h = cls.__new__(cls)
        h.kind, h.table_rows = kind, N
        h.n_nonnull = N * n / sample_rows if sample_rows > 0 else 0.0
        h.null_rows = N - h.n_nonnull
        if n == 0:
            h.layout, h.const_value, h.B = "empty", None, 0
            return h
        if v[0] == v[-1]:
            h.layout, h.const_value, h.B = "const", v[0].item(), 0
            return h
        B = max(1, min(int(n_buckets), n))
        starts = np.unique(v[(np.arange(B) * n) // B])
        idx = np.searchsorted(v, starts, side="left")
        counts = np.diff(np.append(idx, n)).astype(np.float64) * (h.n_nonnull / n)
        h._init(starts, v[-1], counts.astype(np.float32))
        return h

    def _init(self, starts, hi, counts32):
        self.layout = "buckets"
        self.const_value = None
        self.domain = _EdgeDomain(self.kind, starts, hi)
        self.B = self.domain.B
        self.counts = counts32
        self.prefix = np.concatenate([[0.0], np.cumsum(counts32.astype(np.float64))])
        self.total = float(self.prefix[-1])

    def _cum(self, x, inc):
        state, b, t = self.domain.locate(x, inc)
        val = self.prefix[b] + self.counts[b].astype(np.float64) * t
        return np.where(state == 0, 0.0, np.where(state == 2, self.total, val))

    def estimate(self, lo=None, hi=None, lo_inclusive=True, hi_inclusive=True) -> float:
        lo, lo_inc, e1 = _normalize_bound(lo, lo_inclusive, self.kind, lower=True)
        hi, hi_inc, e2 = _normalize_bound(hi, hi_inclusive, self.kind, lower=False)
        if e1 or e2 or self.layout == "empty":
            return 0.0
        if self.layout == "const":
            c = self.const_value
            ok = (lo is None or (c >= lo if lo_inc else c > lo)) and (hi is None or (c <= hi if hi_inc else c < hi))
            return self.n_nonnull if ok else 0.0
        c_hi = self.total if hi is None else float(self._cum(_as_native(hi, self.kind), 1 if hi_inc else 0)[0])
        c_lo = 0.0 if lo is None else float(self._cum(_as_native(lo, self.kind), 0 if lo_inc else 1)[0])
        return max(c_hi - c_lo, 0.0)

    def estimate_batch(self, los, his, lo_inclusive=True, hi_inclusive=True) -> np.ndarray:
        los, his = np.atleast_1d(np.asarray(los)), np.atleast_1d(np.asarray(his))
        if self.layout == "empty":
            return np.zeros(np.broadcast(los, his).shape)
        lo_inc = np.broadcast_to(np.asarray(lo_inclusive, dtype=bool), los.shape)
        hi_inc = np.broadcast_to(np.asarray(hi_inclusive, dtype=bool), his.shape)
        lo_n, hi_n = to_native(los, self.kind), to_native(his, self.kind)
        if self.layout == "const":
            c = self.const_value
            ok = np.where(lo_inc, lo_n <= c, lo_n < c) & np.where(hi_inc, hi_n >= c, hi_n > c)
            return np.where(ok, self.n_nonnull, 0.0)
        c_hi = self._cum(hi_n, hi_inc.astype(np.int64))
        c_lo = self._cum(lo_n, (~lo_inc).astype(np.int64))
        return np.maximum(c_hi - c_lo, 0.0)

    def to_bytes(self) -> bytes:
        if self.layout == "buckets":
            lo_b = _pack_scalar(self.domain.lo, self.kind)
            hi_b = _pack_scalar(self.domain.hi, self.kind)
        elif self.layout == "const":
            lo_b = hi_b = _pack_scalar(self.const_value, self.kind)
        else:
            lo_b = hi_b = b"\x00" * 8
        head = HEADER.pack(MAGIC, VERSION, _KIND[self.kind], _LAYOUT[self.layout], self.B, lo_b, hi_b,
                           self.table_rows, self.null_rows, self.n_nonnull)
        if self.layout != "buckets":
            return head
        sdt = {"float": "<f8", "int64": "<i8", "uint64": "<u8"}[self.kind]
        return head + self.domain.starts.astype(sdt).tobytes() + self.counts.astype("<f4").tobytes()

    @classmethod
    def from_bytes(cls, data: bytes) -> "EquiDepthHistogram":
        magic, ver, kind_c, layout_c, B, lo_b, hi_b, N, null_rows, n_nn = HEADER.unpack_from(data, 0)
        if magic != MAGIC or ver != VERSION:
            raise ValueError("not an AE-gram equi-depth histogram")
        h = cls.__new__(cls)
        h.kind, h.table_rows, h.null_rows, h.n_nonnull = _KIND_INV[kind_c], N, null_rows, n_nn
        h.layout = _LAYOUT_INV[layout_c]
        h.B = B
        if h.layout != "buckets":
            h.const_value = _unpack_scalar(lo_b, h.kind) if h.layout == "const" else None
            return h
        sdt = {"float": "<f8", "int64": "<i8", "uint64": "<u8"}[h.kind]
        off = HEADER.size
        starts = np.frombuffer(data, dtype=sdt, count=B, offset=off).astype(sdt[1:])
        counts = np.frombuffer(data, dtype="<f4", count=B, offset=off + 8 * B).astype(np.float32)
        if off + 12 * B != len(data):
            raise ValueError("trailing or missing bytes")
        h._init(starts, _unpack_scalar(hi_b, h.kind), counts)
        return h

    @property
    def nbytes(self) -> int:
        return HEADER.size + (12 * self.B if self.layout == "buckets" else 0)

    def __repr__(self) -> str:
        return f"EquiDepthHistogram(kind={self.kind}, layout={self.layout}, B={self.B}, nbytes={self.nbytes})"

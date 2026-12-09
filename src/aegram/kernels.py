"""Numba estimation kernels shared by all histogram methods (latency benchmarks).

Optional dependency: ``pip install aegram[fast]``. Semantics are identical to
the NumPy paths (``EquiWidthHistogram.estimate_batch``); tests check parity.

Integer columns are handled in *biased uint64* space: int64 values are mapped
by ``v ^ 2**63`` (order preserving), so one uint64 code path covers int64 and
uint64 without mixed-sign arithmetic (which Numba/NumPy promote to float64).
Equi-width integer lookup is O(1): a float64 guess followed by an exact +/-1
correction against the uint64 bucket edges.
"""

from __future__ import annotations

import numpy as np

try:
    import numba as nb

    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False

_BIAS = np.uint64(1 << 63)


def to_biased_u64(values, kind: str) -> np.ndarray:
    a = np.asarray(values)
    if kind == "int64":
        return a.astype(np.int64).view(np.uint64) ^ _BIAS
    return a.astype(np.uint64)


if HAVE_NUMBA:

    @nb.njit(cache=True, inline="always")
    def _pl(t, x1, y1, x2, y2):
        if t <= 0.0:
            return 0.0
        if t >= 1.0:
            return 1.0
        if t < x1:
            f = y1 * (t / x1)
            return min(max(f, 0.0), y1)
        if t < x2:
            f = y1 + (y2 - y1) * ((t - x1) / (x2 - x1))
            return min(max(f, y1), y2)
        f = y2 + (1.0 - y2) * ((t - x2) / (1.0 - x2))
        return min(max(f, y2), 1.0)

    @nb.njit(cache=True)
    def _ew_float_cum(x, lo, hi, w, B, prefix, counts, slot, params, has_params, total):
        if x < lo:
            return 0.0
        if x >= hi:
            return total
        pos = (x - lo) / w
        if pos > B:
            pos = float(B)
        i = int(np.floor(pos))
        if i > B - 1:
            i = B - 1
        t = pos - i
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        if has_params:
            k = slot[i]
            F = _pl(t, params[k, 0], params[k, 1], params[k, 2], params[k, 3])
        else:
            F = t
        return prefix[i] + counts[i] * F

    @nb.njit(cache=True)
    def ew_float_batch(los, his, lo, hi, w, B, prefix, counts, slot, params, has_params, total):
        out = np.empty(len(los))
        for q in range(len(los)):
            c_hi = _ew_float_cum(his[q], lo, hi, w, B, prefix, counts, slot, params, has_params, total)
            c_lo = _ew_float_cum(los[q], lo, hi, w, B, prefix, counts, slot, params, has_params, total)
            d = c_hi - c_lo
            out[q] = d if d > 0.0 else 0.0
        return out

    @nb.njit(cache=True)
    def _ew_int_cum(vb, inc, lo_b, hi_b, edges, widths, B, span_f, prefix, counts, slot, params, has_params, total):
        if inc == 1:
            if vb < lo_b:
                return 0.0
            if vb >= hi_b:
                return total
        else:
            if vb <= lo_b:
                return 0.0
            if vb > hi_b:
                return total
        off = vb - lo_b
        i = int(float(off) / span_f * B)
        if i < 0:
            i = 0
        if i > B - 1:
            i = B - 1
        while i > 0 and off < edges[i]:
            i -= 1
        while i + 1 < B and off >= edges[i + 1]:
            i += 1
        t = (float(off - edges[i]) + inc) / widths[i]
        if t > 1.0:
            t = 1.0
        if has_params:
            k = slot[i]
            F = _pl(t, params[k, 0], params[k, 1], params[k, 2], params[k, 3])
        else:
            F = t
        return prefix[i] + counts[i] * F

    @nb.njit(cache=True)
    def ew_int_batch(los_b, his_b, lo_inc, hi_inc, lo_b, hi_b, edges, widths, B, span_f,
                     prefix, counts, slot, params, has_params, total):
        out = np.empty(len(los_b))
        for q in range(len(los_b)):
            inc_hi = 1 if hi_inc[q] else 0
            inc_lo = 0 if lo_inc[q] else 1
            c_hi = _ew_int_cum(his_b[q], inc_hi, lo_b, hi_b, edges, widths, B, span_f, prefix, counts, slot, params, has_params, total)
            c_lo = _ew_int_cum(los_b[q], inc_lo, lo_b, hi_b, edges, widths, B, span_f, prefix, counts, slot, params, has_params, total)
            d = c_hi - c_lo
            out[q] = d if d > 0.0 else 0.0
        return out

    @nb.njit(cache=True)
    def _ed_float_cum(x, starts, widths, lo, hi, prefix, counts, total):
        if x < lo:
            return 0.0
        if x >= hi:
            return total
        i = np.searchsorted(starts, x, side="right") - 1
        w = widths[i]
        t = (x - starts[i]) / w if w > 0.0 else 1.0
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        return prefix[i] + counts[i] * t

    @nb.njit(cache=True)
    def ed_float_batch(los, his, starts, widths, lo, hi, prefix, counts, total):
        out = np.empty(len(los))
        for q in range(len(los)):
            d = _ed_float_cum(his[q], starts, widths, lo, hi, prefix, counts, total) - \
                _ed_float_cum(los[q], starts, widths, lo, hi, prefix, counts, total)
            out[q] = d if d > 0.0 else 0.0
        return out

    @nb.njit(cache=True)
    def _ed_int_cum(vb, inc, lo_b, hi_b, offs, widths, prefix, counts, total):
        if inc == 1:
            if vb < lo_b:
                return 0.0
            if vb >= hi_b:
                return total
        else:
            if vb <= lo_b:
                return 0.0
            if vb > hi_b:
                return total
        off = vb - lo_b
        i = np.searchsorted(offs, off, side="right") - 1
        t = (float(off - offs[i]) + inc) / widths[i]
        if t > 1.0:
            t = 1.0
        return prefix[i] + counts[i] * t

    @nb.njit(cache=True)
    def ed_int_batch(los_b, his_b, lo_inc, hi_inc, lo_b, hi_b, offs, widths, prefix, counts, total):
        out = np.empty(len(los_b))
        for q in range(len(los_b)):
            inc_hi = 1 if hi_inc[q] else 0
            inc_lo = 0 if lo_inc[q] else 1
            d = _ed_int_cum(his_b[q], inc_hi, lo_b, hi_b, offs, widths, prefix, counts, total) - \
                _ed_int_cum(los_b[q], inc_lo, lo_b, hi_b, offs, widths, prefix, counts, total)
            out[q] = d if d > 0.0 else 0.0
        return out


class FastEstimator:
    """Pre-packed kernel arguments for one histogram (EW or ED, buckets layout)."""

    def __init__(self, h):
        if not HAVE_NUMBA:
            raise ImportError("numba is not installed (pip install aegram[fast])")
        if h.layout != "buckets":
            raise ValueError("FastEstimator supports bucket layouts; use h.estimate_batch for const/empty")
        from .equidepth import EquiDepthHistogram

        self.h = h
        self.kind = h.kind
        self.is_ed = isinstance(h, EquiDepthHistogram)
        self.prefix = np.ascontiguousarray(h.prefix, dtype=np.float64)
        self.counts = np.ascontiguousarray(h.counts, dtype=np.float64)
        self.total = float(h.total)
        d = h.domain
        if self.is_ed:
            self.widths = np.ascontiguousarray(d.widths)
            if self.kind == "float":
                self.starts = np.ascontiguousarray(d.starts.astype(np.float64))
            else:
                self.offs = np.ascontiguousarray(d.off.astype(np.uint64))
        else:
            has = getattr(h, "params", None) is not None
            self.has_params = has
            self.params = np.ascontiguousarray(h.params if has else np.zeros((1, 4)))
            self.slot = np.ascontiguousarray((h.slot if has else np.zeros(h.B)).astype(np.int64))
            if self.kind != "float":
                self.edges = np.ascontiguousarray(d.edges)
                self.widths = np.ascontiguousarray(d.widths)
                self.span_f = float(d.span)
        if self.kind != "float":
            self.lo_b = to_biased_u64(np.array([d.lo]), self.kind)[0]
            self.hi_b = to_biased_u64(np.array([d.hi]), self.kind)[0]

    def estimate_batch(self, los, his, lo_inclusive=True, hi_inclusive=True) -> np.ndarray:
        n = len(los)
        if self.kind == "float":
            los = np.ascontiguousarray(los, dtype=np.float64)
            his = np.ascontiguousarray(his, dtype=np.float64)
            if self.is_ed:
                d = self.h.domain
                return ed_float_batch(los, his, self.starts, self.widths, d.lo, d.hi, self.prefix, self.counts, self.total)
            d = self.h.domain
            return ew_float_batch(los, his, d.lo, d.hi, d.w, d.B, self.prefix, self.counts, self.slot,
                                  self.params, self.has_params, self.total)
        lob = np.ascontiguousarray(to_biased_u64(los, self.kind))
        hib = np.ascontiguousarray(to_biased_u64(his, self.kind))
        li = np.ascontiguousarray(np.broadcast_to(np.asarray(lo_inclusive, dtype=np.bool_), (n,)))
        hi = np.ascontiguousarray(np.broadcast_to(np.asarray(hi_inclusive, dtype=np.bool_), (n,)))
        if self.is_ed:
            return ed_int_batch(lob, hib, li, hi, self.lo_b, self.hi_b, self.offs, self.widths, self.prefix, self.counts, self.total)
        return ew_int_batch(lob, hib, li, hi, self.lo_b, self.hi_b, self.edges, self.widths, self.h.domain.B, self.span_f,
                            self.prefix, self.counts, self.slot, self.params, self.has_params, self.total)

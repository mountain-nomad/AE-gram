"""Equi-width histogram with optional per-bucket piecewise-linear CDF shapes.

``shape="none"`` is the classical equi-width histogram (uniform spread inside
each bucket). ``shape="aegram"`` stores four encoder-produced knots per
non-empty bucket. ``"quantile"``, ``"shrink"`` and ``"directfit"`` are
non-neural baselines that store the same four knots.

Semantics
---------
* ``table_rows`` (N) counts all rows including NULLs. Estimates only ever count
  non-null rows: range predicates never match NULL.
* Float columns: continuous semantics, so inclusive and exclusive bounds give
  the same estimate. NaN in the input is NULL; +/-inf raises.
* Integer columns (int64 / uint64 / bool / datetime64 as int64): value ``v``
  owns ``[v, v + 1)``; inclusive/exclusive bounds are honored exactly.
  Non-integer float bounds on an integer column are rounded inward
  (``x >= 3.5`` is ``x >= 4``; ``x <= 3.5`` is ``x <= 3``).
* A column with one distinct non-null value is a point mass (no buckets).

Serialized layout (little endian): 53-byte header, ``B`` float32 counts, then
the packed knots of buckets with ``count > 0`` in bucket order (none for
``shape="none"``). See docs/FORMAT.md.
"""

from __future__ import annotations

import math
import struct
import time

import numpy as np

from . import features as feat
from . import fitting
from .domain import FloatDomain, IntDomain, column_kind, to_native
from .inputs import BucketInputs
from .spline import UNIFORM_PARAMS, check_valid, dequantize, itemsize, pl_cdf, quantize

MAGIC = b"AEGW"
VERSION = 1
HEADER = struct.Struct("<4sBBBBBI8s8sddd")  # 53 bytes
SHAPES = ("none", "aegram", "quantile", "shrink", "directfit")
_KIND = {"float": 1, "int64": 2, "uint64": 3}
_KIND_INV = {v: k for k, v in _KIND.items()}
_LAYOUT = {"buckets": 0, "const": 1, "empty": 2}
_LAYOUT_INV = {v: k for k, v in _LAYOUT.items()}
_PDT = {None: 0, "float32": 1, "float16": 2, "uint8": 3}
_PDT_INV = {v: k for k, v in _PDT.items()}
_SHAPE = {s: i for i, s in enumerate(SHAPES)}
_SHAPE_INV = {v: k for k, v in _SHAPE.items()}
_INT_LIMITS = {"int64": (-(2**63), 2**63 - 1), "uint64": (0, 2**64 - 1)}


def _pack_scalar(v, kind: str) -> bytes:
    if kind == "float":
        return struct.pack("<d", float(v))
    if kind == "int64":
        return struct.pack("<q", int(v))
    return struct.pack("<Q", int(v))


def _unpack_scalar(b: bytes, kind: str):
    if kind == "float":
        return struct.unpack("<d", b)[0]
    if kind == "int64":
        return struct.unpack("<q", b)[0]
    return struct.unpack("<Q", b)[0]


def split_nulls(values, null_count: int = 0):
    """Return (kind, sorted non-null native values, sample rows incl. NULLs)."""
    a = np.asarray(values)
    kind = column_kind(a)
    v = to_native(a, kind)
    if kind == "float":
        if np.any(np.isinf(v)):
            raise ValueError("+/-inf values are not supported; map them to NULL or finite values")
        nn = v[~np.isnan(v)]
    else:
        nn = v
    sample_rows = int(len(v)) + int(null_count)
    return kind, np.sort(nn, kind="stable"), sample_rows


class EquiWidthHistogram:
    # ------------------------------------------------------------------ build
    @classmethod
    def build(
        cls,
        values,
        n_buckets: int,
        *,
        table_rows: float | None = None,
        null_count: int = 0,
        shape: str | None = None,
        encoder=None,
        param_dtype: str = "float32",
        sample_fraction: float | None = None,
        kappa: float = fitting.DEFAULT_KAPPA,
        lam: float = fitting.DEFAULT_LAMBDA,
        raw_n: bool = False,
        shape_values=None,
        count_values=None,
        profile: dict | None = None,
    ) -> "EquiWidthHistogram":
        """Build from a sample (or the full column).

        values         sample of the column (NaN = NULL for float columns)
        n_buckets      number of equi-width buckets B
        table_rows     N, total rows of the table incl. NULLs (default: sample rows)
        null_count     NULL rows of the sample not present in ``values``
        shape          'none' | 'aegram' | 'quantile' | 'shrink' | 'directfit'
                       (default: 'aegram' if ``encoder`` is given, else 'none')
        encoder        frozen encoder (``aegram.load_encoder()``); loaded if None
        param_dtype    'float32' | 'float16' | 'uint8'
        sample_fraction  f used for n_eff; default sample rows / table rows
        raw_n          ablation: feed raw n instead of n_eff to the encoder
        shape_values   optional values (e.g. the full column) used to estimate
                       bucket shapes inside the same boundaries (n_eff = max)
        count_values   optional values (e.g. the full column) used for exact
                       bucket counts inside the same boundaries
        profile        optional dict, filled with wall-clock seconds per build
                       phase: 'sort', 'bucketize', 'ecdf', 'quantiles', 'atoms',
                       'encode' (shape producer itself), 'store'
        """
        _t = time.perf_counter()
        if shape is None:
            shape = "aegram" if encoder is not None else "none"
        if shape not in SHAPES:
            raise ValueError(f"shape must be one of {SHAPES}")
        kind, v, sample_rows = split_nulls(values, null_count)
        _t = _lap(profile, "sort", _t)
        N = float(sample_rows if table_rows is None else table_rows)
        if sample_rows > 0 and N < sample_rows:
            raise ValueError("table_rows must be >= the number of sample rows")
        f = sample_fraction if sample_fraction is not None else (sample_rows / N if N > 0 else 1.0)
        f = float(min(max(f, 1e-12), 1.0))
        n_nn = len(v)
        N_nn = N * n_nn / sample_rows if sample_rows > 0 else 0.0

        h = cls.__new__(cls)
        h.kind, h.shape, h.table_rows = kind, shape, N
        h.param_dtype = None if shape == "none" else param_dtype
        h.sample_fraction = f
        if n_nn == 0:
            h._init_special("empty", None, 0.0)
            return h
        if v[0] == v[-1]:
            h._init_special("const", v[0].item(), N_nn)
            return h
        dom = FloatDomain(v[0], v[-1], n_buckets) if kind == "float" else IntDomain(int(v[0]), int(v[-1]), n_buckets, kind)
        pos, starts, ends = dom.bucket_ranges(v)
        n_i = (ends - starts).astype(np.float64)
        sv = v

        if count_values is not None:
            cv = _in_domain_sorted(count_values, dom, kind)
            _, cs, ce = dom.bucket_ranges(cv)
            counts = (ce - cs).astype(np.float64)
            N_nn = float(counts.sum())
        else:
            counts = n_i * (N_nn / n_nn)
        _t = _lap(profile, "bucketize", _t)

        if shape != "none":
            if shape_values is not None:
                sv = _in_domain_sorted(shape_values, dom, kind)
                s_pos, s_starts, s_ends = dom.bucket_ranges(sv)
                s_n = (s_ends - s_starts).astype(np.float64)
                s_f = 1.0
            else:
                s_pos, s_starts, s_ends, s_n, s_f = pos, starts, ends, n_i, f
            packed = np.flatnonzero(counts > 0)
            P = np.tile(UNIFORM_PARAMS, (len(packed), 1))
            has = s_n[packed] > 0
            bk = packed[has]
            if len(bk):
                n_eff = s_n[bk] if raw_n else feat.effective_n(s_n[bk], s_f)
                inp = BucketInputs(dom, sv, s_pos, s_starts, s_ends, bk, n_eff)
                P[has] = _shape_params(shape, inp, counts[bk], encoder, kappa, lam)
                if profile is not None:
                    spent = time.perf_counter() - _t
                    for key, sec in inp.timings.items():
                        profile[key] = profile.get(key, 0.0) + sec
                    profile["encode"] = profile.get("encode", 0.0) + spent - sum(inp.timings.values())
                    _t = time.perf_counter()
            h._stored = quantize(P, param_dtype)
        h._init_buckets(dom, counts.astype(np.float32), N_nn)
        _lap(profile, "store", _t)
        return h

    # -------------------------------------------------------------- internals
    def _init_special(self, layout: str, value, n_nonnull: float):
        self.layout = layout
        self.const_value = value
        self.n_nonnull = float(n_nonnull)
        self.domain = None
        self.B = 0
        self.counts = np.zeros(0, dtype=np.float32)
        if not hasattr(self, "_stored"):
            self._stored = None
        self.null_rows = max(self.table_rows - self.n_nonnull, 0.0) if layout != "empty" else self.table_rows

    def _init_buckets(self, dom, counts32: np.ndarray, n_nonnull: float):
        self.layout = "buckets"
        self.domain = dom
        self.B = dom.B
        self.counts = counts32
        self.n_nonnull = float(n_nonnull)
        self.null_rows = max(self.table_rows - self.n_nonnull, 0.0)
        self.const_value = None
        c64 = counts32.astype(np.float64)
        self.prefix = np.concatenate([[0.0], np.cumsum(c64)])
        self.total = float(self.prefix[-1])
        nonempty = counts32 > 0
        n_ne = int(nonempty.sum())
        if self.shape == "none":
            self._stored = None
            self.params = None
            self.slot = None
            return
        if self._stored is None or self._stored.shape[0] != n_ne:
            raise ValueError("packed params do not match the number of non-empty buckets")
        check_valid(self._stored, self.param_dtype)
        # in-memory: packed knots + one uniform row as the sentinel for empty buckets
        self.params = np.vstack([dequantize(self._stored, self.param_dtype), UNIFORM_PARAMS[None, :]])
        slot_dtype = np.uint16 if self.B <= 65535 else np.int32
        slot = np.full(self.B, n_ne, dtype=np.int64)
        slot[nonempty] = np.arange(n_ne)
        self.slot = slot.astype(slot_dtype)

    # -------------------------------------------------------------- estimate
    def _cum(self, x, inc) -> np.ndarray:
        state, b, t = self.domain.locate(x, inc)
        if self.params is None:
            F = t
        else:
            F = pl_cdf(t, self.params[self.slot[b]])
        val = self.prefix[b] + self.counts[b].astype(np.float64) * F
        return np.where(state == 0, 0.0, np.where(state == 2, self.total, val))

    def estimate(self, lo=None, hi=None, lo_inclusive: bool = True, hi_inclusive: bool = True) -> float:
        """Estimated number of (non-null) rows with ``lo <(=) x <(=) hi``.

        ``None`` means unbounded. Bounds may be Python numbers of any size.
        """
        lo, lo_inc, lo_empty = _normalize_bound(lo, lo_inclusive, self.kind, lower=True)
        hi, hi_inc, hi_empty = _normalize_bound(hi, hi_inclusive, self.kind, lower=False)
        if lo_empty or hi_empty:
            return 0.0
        if self.layout == "empty":
            return 0.0
        if self.layout == "const":
            c = self.const_value
            ok_lo = lo is None or (c >= lo if lo_inc else c > lo)
            ok_hi = hi is None or (c <= hi if hi_inc else c < hi)
            return self.n_nonnull if (ok_lo and ok_hi) else 0.0
        c_hi = self.total if hi is None else float(self._cum(_as_native(hi, self.kind), 1 if hi_inc else 0)[0])
        c_lo = 0.0 if lo is None else float(self._cum(_as_native(lo, self.kind), 0 if lo_inc else 1)[0])
        return max(c_hi - c_lo, 0.0)

    def estimate_batch(self, los, his, lo_inclusive=True, hi_inclusive=True) -> np.ndarray:
        """Vectorized estimate. ``los``/``his`` must be arrays in the column's
        native dtype (float64 / int64 / uint64); use dtype min/max for open ends."""
        los = np.atleast_1d(np.asarray(los))
        his = np.atleast_1d(np.asarray(his))
        if self.layout == "empty":
            return np.zeros(np.broadcast(los, his).shape)
        lo_inc = np.broadcast_to(np.asarray(lo_inclusive, dtype=bool), los.shape)
        hi_inc = np.broadcast_to(np.asarray(hi_inclusive, dtype=bool), his.shape)
        if self.layout == "const":
            c = self.const_value
            lo_n = to_native(los, self.kind)
            hi_n = to_native(his, self.kind)
            ok = np.where(lo_inc, lo_n <= c, lo_n < c) & np.where(hi_inc, hi_n >= c, hi_n > c)
            return np.where(ok, self.n_nonnull, 0.0)
        lo_n = to_native(los, self.kind)
        hi_n = to_native(his, self.kind)
        c_hi = self._cum(hi_n, hi_inc.astype(np.int64))
        c_lo = self._cum(lo_n, (~lo_inc).astype(np.int64))
        return np.maximum(c_hi - c_lo, 0.0)

    def selectivity(self, *args, **kw) -> float:
        return self.estimate(*args, **kw) / self.table_rows if self.table_rows > 0 else 0.0

    # --------------------------------------------------------- serialization
    def to_bytes(self) -> bytes:
        if self.layout == "buckets":
            lo_b = _pack_scalar(self.domain.lo, self.kind)
            hi_b = _pack_scalar(self.domain.hi, self.kind)
        elif self.layout == "const":
            lo_b = hi_b = _pack_scalar(self.const_value, self.kind)
        else:
            lo_b = hi_b = b"\x00" * 8
        head = HEADER.pack(
            MAGIC, VERSION, _KIND[self.kind], _LAYOUT[self.layout], _PDT[self.param_dtype],
            _SHAPE[self.shape], self.B, lo_b, hi_b, self.table_rows, self.null_rows, self.n_nonnull,
        )
        parts = [head]
        if self.layout == "buckets":
            parts.append(self.counts.astype("<f4").tobytes())
            if self._stored is not None:
                st = self._stored
                parts.append(st.astype(st.dtype.newbyteorder("<")).tobytes())
        return b"".join(parts)

    @classmethod
    def from_bytes(cls, data: bytes) -> "EquiWidthHistogram":
        magic, ver, kind_c, layout_c, pdt_c, shape_c, B, lo_b, hi_b, N, null_rows, n_nn = HEADER.unpack_from(data, 0)
        if magic != MAGIC or ver != VERSION:
            raise ValueError("not an AE-gram equi-width histogram (bad magic/version)")
        h = cls.__new__(cls)
        h.kind = _KIND_INV[kind_c]
        h.shape = _SHAPE_INV[shape_c]
        h.param_dtype = _PDT_INV[pdt_c]
        h.table_rows = N
        h.sample_fraction = float("nan")
        h._stored = None
        layout = _LAYOUT_INV[layout_c]
        if layout != "buckets":
            value = _unpack_scalar(lo_b, h.kind) if layout == "const" else None
            h._init_special(layout, value, n_nn)
            h.null_rows = null_rows
            return h
        lo, hi = _unpack_scalar(lo_b, h.kind), _unpack_scalar(hi_b, h.kind)
        dom = FloatDomain(lo, hi, B) if h.kind == "float" else IntDomain(lo, hi, B, h.kind)
        if dom.B != B:
            raise ValueError("stored bucket count inconsistent with the integer domain")
        off = HEADER.size
        counts = np.frombuffer(data, dtype="<f4", count=B, offset=off).astype(np.float32)
        off += 4 * B
        if h.shape != "none":
            n_ne = int((counts > 0).sum())
            dt = {"float32": "<f4", "float16": "<f2", "uint8": "u1"}[h.param_dtype]
            h._stored = np.frombuffer(data, dtype=dt, count=4 * n_ne, offset=off).reshape(n_ne, 4).copy()
            off += 4 * n_ne * itemsize(h.param_dtype)
        if off != len(data):
            raise ValueError(f"trailing or missing bytes: parsed {off}, got {len(data)}")
        h._init_buckets(dom, counts, n_nn)
        h.null_rows = null_rows
        return h

    @property
    def nbytes(self) -> int:
        """Serialized size in bytes (what equal-memory comparisons use)."""
        n = HEADER.size
        if self.layout == "buckets":
            n += 4 * self.B
            if self._stored is not None:
                n += self._stored.size * self._stored.itemsize
        return n

    @property
    def memory_nbytes(self) -> int:
        """In-memory footprint incl. prefix sums, decoded knots and the slot index."""
        n = self.nbytes
        if self.layout == "buckets":
            n += self.prefix.nbytes
            if isinstance(self.domain, IntDomain):
                n += self.domain.edges.nbytes + self.domain.widths.nbytes
            if self.params is not None:
                n += self.params.nbytes + self.slot.nbytes
        return n

    def with_params(self, params64: np.ndarray, param_dtype: str = "float32", shape: str = "aegram") -> "EquiWidthHistogram":
        """Copy with new knots for the non-empty buckets (same boundaries and counts)."""
        if self.layout != "buckets":
            return self
        h = EquiWidthHistogram.__new__(EquiWidthHistogram)
        h.kind, h.table_rows, h.sample_fraction = self.kind, self.table_rows, self.sample_fraction
        h.shape, h.param_dtype = shape, param_dtype
        h._stored = quantize(np.asarray(params64, dtype=np.float64), param_dtype)
        h._init_buckets(self.domain, self.counts, self.n_nonnull)
        return h

    @property
    def n_nonempty(self) -> int:
        return int((self.counts > 0).sum())

    def shape_params(self) -> np.ndarray | None:
        """Decoded knots ``[n_nonempty, 4]`` in bucket order (None for classical)."""
        return None if self.params is None else self.params[:-1].copy()

    def __repr__(self) -> str:
        return (f"EquiWidthHistogram(kind={self.kind}, layout={self.layout}, B={self.B}, shape={self.shape}, "
                f"param_dtype={self.param_dtype}, nbytes={self.nbytes})")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _lap(profile, key, t0):
    t1 = time.perf_counter()
    if profile is not None:
        profile[key] = profile.get(key, 0.0) + t1 - t0
    return t1


def _shape_params(shape, inp: BucketInputs, rows, encoder, kappa, lam):
    if shape == "aegram":
        if encoder is None:
            from .encoder import load_encoder

            encoder = load_encoder()
        if hasattr(encoder, "encode_buckets"):
            return encoder.encode_buckets(inp)
        grid = getattr(encoder, "grid", feat.GRID)  # minimal duck-typed encoders
        return encoder.encode_ecdf(inp.ecdf(grid), inp.n_eff)
    if shape == "quantile":
        return inp.quantile_knots()
    if shape == "shrink":
        return fitting.shrink_params(inp.quantile_knots(), inp.n_eff, kappa)
    if shape == "directfit":
        return fitting.directfit_params(inp.ecdf(feat.DENSE_GRID), rows, lam)
    raise ValueError(shape)


def _in_domain_sorted(values, dom, kind):
    k2, v, _ = split_nulls(values)
    if k2 != kind:
        raise TypeError(f"auxiliary values have kind {k2}, histogram kind is {kind}")
    if kind == "float":
        m = (v >= dom.lo) & (v <= dom.hi)
    else:
        nd = np.int64 if kind == "int64" else np.uint64
        m = (v >= np.array(dom.lo, dtype=nd)) & (v <= np.array(dom.hi, dtype=nd))
    return v[m]


def _normalize_bound(b, inclusive: bool, kind: str, lower: bool):
    """Return (bound or None, inclusive, predicate_is_empty) for the scalar API."""
    if b is None:
        return None, inclusive, False
    if kind == "float":
        b = float(b)
        if math.isnan(b):
            raise ValueError("bound must not be NaN")
        if math.isinf(b):
            if (lower and b < 0) or (not lower and b > 0):
                return None, inclusive, False
            return None, inclusive, True  # x >= +inf or x <= -inf on finite data: empty
        return b, inclusive, False
    # integer columns: exact Python-int handling
    if isinstance(b, (float, np.floating)):
        if math.isnan(b):
            raise ValueError("bound must not be NaN")
        if math.isinf(b):
            if (lower and b < 0) or (not lower and b > 0):
                return None, inclusive, False
            return None, inclusive, True
        if b != math.floor(b):
            b = math.ceil(b) if lower else math.floor(b)
            inclusive = True
        b = int(b)
    b = int(b)
    lo_lim, hi_lim = _INT_LIMITS[kind]
    if lower:
        if b < lo_lim or (b == lo_lim and inclusive):
            return None, True, False
        if b > hi_lim or (b == hi_lim and not inclusive):
            return None, True, True
    else:
        if b > hi_lim or (b == hi_lim and inclusive):
            return None, True, False
        if b < lo_lim or (b == lo_lim and not inclusive):
            return None, True, True
    return b, inclusive, False


def _as_native(b, kind):
    if kind == "float":
        return np.array([b], dtype=np.float64)
    return np.array([b], dtype=np.int64 if kind == "int64" else np.uint64)

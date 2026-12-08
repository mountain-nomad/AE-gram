"""Fixed piecewise-linear intra-bucket CDF: decoder, quantization, validation.

A bucket shape is ``p = [x1, y1, x2, y2]``. Together with the fixed end points
(0, 0) and (1, 1) the knots define a continuous, monotone, 3-segment
piecewise-linear CDF on the normalized bucket domain [0, 1].

Invariants (enforced by every producer and re-checked on load):

* x-gaps ``x1``, ``x2 - x1`` and ``1 - x2`` are all strictly positive and at
  least the guarantee of the storage precision (see ``MIN_X_GAP``);
* ``0 <= y1 <= y2 <= 1`` (flat segments are allowed: they encode gaps in
  the data);
* all values are finite.

Because every x-gap is strictly positive, the decoder never divides by zero and
needs no epsilon. ``pl_cdf`` returns exactly 0 for ``t <= 0`` and exactly 1 for
``t >= 1``.
"""

from __future__ import annotations

import numpy as np

#: Minimum x-gap produced by the encoder head and by all spline fitters.
#: Chosen as the uint8 code spacing so uint8 codes stay strictly ordered.
MIN_KNOT_GAP = 1.0 / 255.0

#: Parameters of the uniform (classical equi-width) bucket.
UNIFORM_PARAMS = np.array([1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0])

PARAM_DTYPES = ("float32", "float16", "uint8")

#: Guaranteed minimum x-gap after storing at each precision. Rounding a knot
#: moves it by at most half an ulp of [0.5, 1), so a gap can shrink by at most
#: one ulp. uint8 is checked exactly on integer codes (gap >= 1 code = 1/255).
MIN_X_GAP = {
    "float64": MIN_KNOT_GAP - 2.0**-40,  # in-memory float64 (encoder arithmetic)
    "float32": MIN_KNOT_GAP - 2.0**-23,
    "float16": MIN_KNOT_GAP - 2.0**-11,
    "uint8": 1.0 / 255.0,
}

_NP_DTYPE = {"float32": np.float32, "float16": np.float16, "uint8": np.uint8}


def itemsize(param_dtype: str) -> int:
    return np.dtype(_NP_DTYPE[param_dtype]).itemsize


# --------------------------------------------------------------------------
# decoder
# --------------------------------------------------------------------------
def pl_cdf(t, params) -> np.ndarray:
    """Evaluate the piecewise-linear CDF (query form).

    ``t`` and ``params[..., :]`` broadcast together. Exact 0 for ``t <= 0``,
    exact 1 for ``t >= 1``; each segment's value is clamped into its own
    [y_{j-1}, y_j] range so the result is monotone in floating point too.
    """
    t = np.asarray(t, dtype=np.float64)
    p = np.asarray(params, dtype=np.float64)
    x1, y1, x2, y2 = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = y1 * (t / x1)
        f2 = y1 + (y2 - y1) * ((t - x1) / (x2 - x1))
        f3 = y2 + (1.0 - y2) * ((t - x2) / (1.0 - x2))
    f1 = np.minimum(np.maximum(f1, 0.0), y1)
    f2 = np.minimum(np.maximum(f2, y1), y2)
    f3 = np.minimum(np.maximum(f3, y2), 1.0)
    out = np.where(t < x1, f1, np.where(t < x2, f2, f3))
    out = np.where(t <= 0.0, 0.0, np.where(t >= 1.0, 1.0, out))
    return out


def pl_cdf_sum_form(t, params) -> np.ndarray:
    """Branch-free training form ``sum_j dy_j * clamp((t - X_{j-1}) / dx_j, 0, 1)``.

    Mathematically identical to :func:`pl_cdf`; used to test parity with the
    torch decoder. Not used at query time (it does not guarantee F(1) == 1
    exactly in floating point).
    """
    t = np.asarray(t, dtype=np.float64)
    p = np.asarray(params, dtype=np.float64)
    x1, y1, x2, y2 = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    dx = (x1, x2 - x1, 1.0 - x2)
    dy = (y1, y2 - y1, 1.0 - y2)
    start = (0.0, x1, x2)
    out = 0.0
    for j in range(3):
        out = out + dy[j] * np.clip((t - start[j]) / dx[j], 0.0, 1.0)
    return out


# --------------------------------------------------------------------------
# construction helpers
# --------------------------------------------------------------------------
def params_from_gaps(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Cumulative knots from per-segment gaps (``dx``, ``dy`` of shape [..., 3])."""
    dx = np.asarray(dx, dtype=np.float64)
    dy = np.asarray(dy, dtype=np.float64)
    out = np.empty(dx.shape[:-1] + (4,), dtype=np.float64)
    y1 = np.clip(dy[..., 0], 0.0, 1.0)
    out[..., 0] = dx[..., 0]
    out[..., 1] = y1
    out[..., 2] = dx[..., 0] + dx[..., 1]
    # softmax gaps may sum to 1 + ulp: clamp so 0 <= y1 <= y2 <= 1 holds exactly
    out[..., 3] = np.clip(dy[..., 0] + dy[..., 1], y1, 1.0)
    return out


def make_valid(params: np.ndarray, min_gap: float = MIN_KNOT_GAP) -> np.ndarray:
    """Project arbitrary knots onto the valid set (non-neural fitters, residual head).

    1. If the interior x-gap is below ``min_gap``, both x knots move apart
       symmetrically around their midpoint (the Euclidean projection onto
       ``x2 - x1 >= min_gap``). When both knots fall on one atom (tied values),
       the steep segment is centered on it rather than starting at it.
    2. x knots are clipped so every gap is >= ``min_gap``; y knots are clipped
       to [0, 1] and ordered.

    Valid knots are returned unchanged (bit for bit): step 1 only fires for
    gaps below ``min_gap * (1 - 1e-9)``. The free encoder head produces valid
    knots by construction and never needs this.
    """
    p = np.array(params, dtype=np.float64, copy=True)
    x1, x2 = p[..., 0], p[..., 2]
    short = (x2 - x1) < min_gap * (1.0 - 1e-9)
    if np.any(short):
        mid = 0.5 * (x1 + x2)
        x1 = np.where(short, mid - 0.5 * min_gap, x1)
        x2 = np.where(short, mid + 0.5 * min_gap, x2)
    x1 = np.clip(x1, min_gap, 1.0 - 2.0 * min_gap)
    x2 = np.clip(x2, x1 + min_gap, 1.0 - min_gap)
    y1 = np.clip(p[..., 1], 0.0, 1.0)
    y2 = np.clip(p[..., 3], 0.0, 1.0)
    y2 = np.maximum(y2, y1)
    p[..., 0], p[..., 1], p[..., 2], p[..., 3] = x1, y1, x2, y2
    return p


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------
def check_valid(stored: np.ndarray, param_dtype: str) -> None:
    """Raise ``ValueError`` unless ``stored`` satisfies the invariants for its precision.

    ``stored`` is the array as stored (uint8 codes, float16, float32) or the
    in-memory float64 array (``param_dtype='float64'``). Never repairs.
    """
    a = np.asarray(stored)
    if a.ndim != 2 or a.shape[1] != 4:
        raise ValueError(f"shape params must have shape (n, 4), got {a.shape}")
    if a.shape[0] == 0:
        return
    if param_dtype == "uint8":
        if a.dtype != np.uint8:
            raise ValueError(f"uint8 params expected, got {a.dtype}")
        q = a.astype(np.int64)
        ok = (q[:, 0] >= 1) & (q[:, 2] > q[:, 0]) & (q[:, 2] <= 254) & (q[:, 3] >= q[:, 1])
        if not np.all(ok):
            bad = int(np.flatnonzero(~ok)[0])
            raise ValueError(f"invalid uint8 knot codes at row {bad}: {a[bad].tolist()}")
        return
    if param_dtype not in MIN_X_GAP:
        raise ValueError(f"unknown param dtype {param_dtype!r}")
    p = a.astype(np.float64)
    if not np.all(np.isfinite(p)):
        raise ValueError("shape params contain non-finite values")
    g = MIN_X_GAP[param_dtype]
    x1, y1, x2, y2 = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    gaps = np.stack([x1, x2 - x1, 1.0 - x2], axis=1)
    ok = np.all(gaps > 0.0, axis=1) & np.all(gaps >= g, axis=1)
    ok &= (y1 >= 0.0) & (y2 >= y1) & (y2 <= 1.0)
    if not np.all(ok):
        bad = int(np.flatnonzero(~ok)[0])
        raise ValueError(
            f"invalid {param_dtype} knots at row {bad}: {p[bad].tolist()} "
            f"(x-gaps must be > 0 and >= {g:.6g}; need 0 <= y1 <= y2 <= 1)"
        )


# --------------------------------------------------------------------------
# quantization
# --------------------------------------------------------------------------
def _f16_strict(x1: np.ndarray, x2: np.ndarray):
    """Post-cast guard: keep 0 < x1 < x2 < 1 strictly in float16."""
    zero, one = np.float16(0.0), np.float16(1.0)
    x1 = np.where(x1 <= zero, np.nextafter(zero, one), x1).astype(np.float16)
    x2 = np.where(x2 <= x1, np.nextafter(x1, one), x2).astype(np.float16)
    x2 = np.where(x2 >= one, np.nextafter(one, zero), x2).astype(np.float16)
    return x1, x2


def quantize(params: np.ndarray, param_dtype: str) -> np.ndarray:
    """Store float64 knots at ``param_dtype`` while keeping x strictly ordered.

    * uint8: ``q = floor(255 x + 0.5)`` (round-half-up; NumPy's ``rint`` is
      half-to-even and would break ``q(x + 1/255) = q(x) + 1``), then a
      deterministic clamp ``qx1 in [1, 253]``, ``qx2 in [qx1 + 1, 254]``.
      y codes are rounded the same way and kept ordered (non-strict).
    * float16 / float32: round-to-nearest cast, then a strictness guard.

    The result always passes :func:`check_valid` for its precision.
    """
    p = np.asarray(params, dtype=np.float64)
    check_valid(p, "float64")
    if param_dtype == "uint8":
        q = np.floor(255.0 * p + 0.5)
        q = np.clip(q, 0, 255).astype(np.int64)
        qx1 = np.clip(q[:, 0], 1, 253)
        qx2 = np.clip(np.maximum(q[:, 2], qx1 + 1), None, 254)
        qy1 = q[:, 1]
        qy2 = np.maximum(q[:, 3], qy1)
        out = np.stack([qx1, qy1, qx2, qy2], axis=1).astype(np.uint8)
    elif param_dtype == "float16":
        h = p.astype(np.float16)
        x1, x2 = _f16_strict(h[:, 0], h[:, 2])
        y1 = h[:, 1]
        y2 = np.maximum(h[:, 3], y1)
        out = np.stack([x1, y1, x2, y2], axis=1).astype(np.float16)
    elif param_dtype == "float32":
        s = p.astype(np.float32)
        x1, x2 = s[:, 0], s[:, 2]
        x1 = np.where(x1 <= 0, np.nextafter(np.float32(0), np.float32(1)), x1)
        x2 = np.where(x2 <= x1, np.nextafter(x1, np.float32(1)), x2)
        x2 = np.where(x2 >= 1, np.nextafter(np.float32(1), np.float32(0)), x2)
        y1 = s[:, 1]
        y2 = np.maximum(s[:, 3], y1)
        out = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)
    else:
        raise ValueError(f"param_dtype must be one of {PARAM_DTYPES}, got {param_dtype!r}")
    check_valid(out, param_dtype)
    return out


def dequantize(stored: np.ndarray, param_dtype: str) -> np.ndarray:
    """Stored knots -> float64 knots used by the decoder."""
    a = np.asarray(stored)
    if param_dtype == "uint8":
        return a.astype(np.float64) / 255.0
    return a.astype(np.float64)

"""Non-neural constructions of the same 4-parameter spline (baselines).

* :func:`quantile_params` - knots at the bucket's 1/3 and 2/3 quantiles
  (closed form; equivalent to splitting each bucket into 3 equi-depth
  sub-buckets with uniform spread).
* :func:`shrink_params` - quantile knots shrunk toward uniform with weight
  ``n_eff / (n_eff + kappa)``: a classical statistical denoiser with one
  constant tuned offline. Fits the same no-per-bucket-fitting lifecycle as the
  encoder.
* :func:`directfit_params` - per-bucket optimization of the hybrid objective
  used to train the encoder (grid search over knot pairs with closed-form y,
  then pattern-search refinement). This is iterative per-bucket fitting and is
  a *baseline*, not part of the AE-gram lifecycle.

All functions return valid float64 knots (see :mod:`aegram.spline`).
"""

from __future__ import annotations

import numpy as np

from .features import DENSE_GRID
from .spline import MIN_KNOT_GAP, UNIFORM_PARAMS, check_valid, make_valid, pl_cdf

#: Grid used to invert the ECDF for quantile knots (resolution 1/1024 of a bucket).
FIT_GRID = np.linspace(0.0, 1.0, 1025)

#: Shrinkage constant; tuned on the synthetic corpus (see docs/RESULTS.md).
DEFAULT_KAPPA = 10.0
#: Weight of the range term in the hybrid objective (matches the release model).
DEFAULT_LAMBDA = 0.3
HUBER_DELTA = 1.0


# --------------------------------------------------------------------------
# quantile + shrink
# --------------------------------------------------------------------------
def _invert(F: np.ndarray, grid: np.ndarray, level: float) -> np.ndarray:
    hit = F >= level - 1e-12
    j = np.where(hit.any(axis=1), hit.argmax(axis=1), F.shape[1] - 1)
    j = np.maximum(j, 1)
    rows = np.arange(F.shape[0])
    f0, f1 = F[rows, j - 1], F[rows, j]
    u0, u1 = grid[j - 1], grid[j]
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(f1 > f0, (level - f0) / (f1 - f0), 1.0)
    frac = np.clip(frac, 0.0, 1.0)
    x = u0 + frac * (u1 - u0)
    return np.where(F[:, 0] >= level - 1e-12, 0.0, x)


def quantile_params(ecdf_fine: np.ndarray, grid: np.ndarray = FIT_GRID) -> np.ndarray:
    """Knots ``(q(1/3), 1/3), (q(2/3), 2/3)`` from an ECDF evaluated on ``grid``."""
    F = np.asarray(ecdf_fine, dtype=np.float64)
    x1 = _invert(F, grid, 1.0 / 3.0)
    x2 = _invert(F, grid, 2.0 / 3.0)
    p = np.stack([x1, np.full_like(x1, 1.0 / 3.0), x2, np.full_like(x2, 2.0 / 3.0)], axis=1)
    return make_valid(p)


def shrink_params(q_params: np.ndarray, n_eff: np.ndarray, kappa: float = DEFAULT_KAPPA) -> np.ndarray:
    lam = np.asarray(n_eff, dtype=np.float64) / (np.asarray(n_eff, dtype=np.float64) + kappa)
    p = lam[:, None] * q_params + (1.0 - lam[:, None]) * UNIFORM_PARAMS[None, :]
    check_valid(p, "float64")
    return p


# --------------------------------------------------------------------------
# hybrid objective (numpy twin of the training loss, deterministic ranges)
# --------------------------------------------------------------------------
def _range_pairs(m: int) -> tuple[np.ndarray, np.ndarray]:
    a_list, b_list = [], []
    w = 1
    while w < m:
        for a in range(0, m - w, 4):
            a_list.append(a)
            b_list.append(a + w)
        w *= 2
    return np.array(a_list), np.array(b_list)


_RA, _RB = _range_pairs(len(DENSE_GRID))


def huber(x: np.ndarray, delta: float = HUBER_DELTA) -> np.ndarray:
    ax = np.abs(x)
    return np.where(ax <= delta, 0.5 * ax**2, delta * (ax - 0.5 * delta))


def hybrid_objective(F: np.ndarray, T: np.ndarray, rows: np.ndarray, lam: float = DEFAULT_LAMBDA) -> np.ndarray:
    """Hybrid objective for predicted CDFs ``F`` vs targets ``T`` on DENSE_GRID.

    ``F`` may have extra leading candidate axes: shape ``[..., M]`` broadcast
    against ``T`` ``[nb, 1..., M]``; ``rows`` (bucket row counts) broadcasts
    like ``T[..., 0]``. Returns objective with the leading shape of ``F``.
    """
    l1 = np.mean(np.abs(F - T), axis=-1)
    if lam == 0.0:
        return l1
    r = np.asarray(rows, dtype=np.float64)[..., None]

    def s(mh, mt):
        return np.log((r * np.clip(mh, 0, None) + 1.0) / (r * np.clip(mt, 0, None) + 1.0))

    left = huber(s(F, T)).mean(axis=-1)
    right = huber(s(1.0 - F, 1.0 - T)).mean(axis=-1)
    two = huber(s(F[..., _RB] - F[..., _RA], T[..., _RB] - T[..., _RA])).mean(axis=-1)
    return l1 + lam * (left + right + two) / 3.0


# --------------------------------------------------------------------------
# direct fit
# --------------------------------------------------------------------------
def _candidate_pairs(levels: int = 64):
    xs = np.arange(1, levels) / levels
    i, j = np.triu_indices(len(xs), k=1)
    return xs[i], xs[j]


_CX1, _CX2 = _candidate_pairs()


def _basis(x1: np.ndarray, x2: np.ndarray, u: np.ndarray):
    x1 = x1[:, None]
    x2 = x2[:, None]
    u = u[None, :]
    h1 = np.where(u <= x1, u / x1, np.where(u <= x2, (x2 - u) / (x2 - x1), 0.0))
    h2 = np.where(u <= x1, 0.0, np.where(u <= x2, (u - x1) / (x2 - x1), (1.0 - u) / (1.0 - x2)))
    h3 = np.where(u <= x2, 0.0, (u - x2) / (1.0 - x2))
    return h1, h2, h3


_H1, _H2, _H3 = _basis(_CX1, _CX2, DENSE_GRID)
_A11 = (_H1 * _H1).sum(1)
_A12 = (_H1 * _H2).sum(1)
_A22 = (_H2 * _H2).sum(1)
_DET = _A11 * _A22 - _A12**2


def directfit_params(
    ecdf_dense: np.ndarray,
    rows: np.ndarray,
    lam: float = DEFAULT_LAMBDA,
    n_candidates: int = 4,
    chunk: int = 32,
) -> np.ndarray:
    """Per-bucket minimization of the hybrid objective against ``ecdf_dense``.

    ``ecdf_dense``: ``[nb, len(DENSE_GRID)]`` target CDF values;
    ``rows``: row count per bucket (scale of the range surrogate).
    """
    T = np.asarray(ecdf_dense, dtype=np.float64)
    rows = np.asarray(rows, dtype=np.float64)
    nb = T.shape[0]
    out = np.empty((nb, 4))
    for s0 in range(0, nb, chunk):
        Tc = T[s0 : s0 + chunk]
        rc = rows[s0 : s0 + chunk]
        # stage 1: closed-form least squares in y for every candidate x pair
        R = Tc[:, None, :] - _H3[None, :, :]
        r1 = np.einsum("bpm,pm->bp", R, _H1)
        r2 = np.einsum("bpm,pm->bp", R, _H2)
        y1 = (_A22 * r1 - _A12 * r2) / _DET
        y2 = (_A11 * r2 - _A12 * r1) / _DET
        y1, y2 = np.clip(y1, 0, 1), np.clip(y2, 0, 1)
        bad = y1 > y2
        mid = 0.5 * (y1 + y2)
        y1, y2 = np.where(bad, mid, y1), np.where(bad, mid, y2)
        F = y1[..., None] * _H1[None] + y2[..., None] * _H2[None] + _H3[None]
        l1 = np.mean(np.abs(F - Tc[:, None, :]), axis=-1)
        top = np.argsort(l1, axis=1)[:, :n_candidates]
        rr = np.arange(len(Tc))[:, None]
        cand = np.stack(
            [_CX1[top], y1[rr, top], _CX2[top], y2[rr, top]], axis=-1
        )  # [b, c, 4]
        cand = make_valid(cand)
        # stage 2: pick the best candidate under the hybrid objective
        Fc = pl_cdf(DENSE_GRID[None, None, :], cand[..., None, :])
        obj = hybrid_objective(Fc, Tc[:, None, :], rc[:, None], lam)
        best = cand[np.arange(len(Tc)), obj.argmin(axis=1)]
        out[s0 : s0 + chunk] = _refine(best, Tc, rc, lam)
    check_valid(out, "float64")
    return out


_MOVES = np.array(
    [[1, 0, 0, 0], [-1, 0, 0, 0], [0, 1, 0, 0], [0, -1, 0, 0],
     [0, 0, 1, 0], [0, 0, -1, 0], [0, 0, 0, 1], [0, 0, 0, -1]],
    dtype=np.float64,
)


def _refine(p: np.ndarray, T: np.ndarray, rows: np.ndarray, lam: float, n_halvings: int = 10) -> np.ndarray:
    """Vectorized pattern search; every trial point is projected to validity."""
    p = make_valid(p)
    cur = hybrid_objective(pl_cdf(DENSE_GRID[None, :], p[:, None, :]), T, rows, lam)
    step = np.array([1 / 64, 1 / 16, 1 / 64, 1 / 16])
    for _ in range(n_halvings):
        for _rep in range(3):
            trials = make_valid(p[:, None, :] + _MOVES[None, :, :] * step[None, None, :])
            Ft = pl_cdf(DENSE_GRID[None, None, :], trials[..., None, :])
            obj = hybrid_objective(Ft, T[:, None, :], rows[:, None], lam)
            k = obj.argmin(axis=1)
            best = obj[np.arange(len(p)), k]
            improve = best < cur - 1e-15
            if not improve.any():
                break
            p = np.where(improve[:, None], trials[np.arange(len(p)), k], p)
            cur = np.where(improve, best, cur)
        step = step / 2
    return make_valid(p, MIN_KNOT_GAP)

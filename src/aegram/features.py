"""Encoder input features. Single source of truth for build time and training.

Per non-empty bucket the encoder sees:

* the right-continuous empirical CDF of the bucket's sample evaluated at the
  ``K`` cell midpoints ``g_k = (k + 0.5) / K`` of the normalized bucket domain,
  fed as residuals ``F_hat(g_k) - g_k`` (a uniform bucket is the zero vector).
  ``K`` is a property of the trained encoder (recorded in its manifest);
* two reliability features derived from the effective sample size
  ``n_eff = n / (1 - f)`` (finite-population correction; ``f`` is the global
  sampling fraction). A full-data build uses ``n_eff = N_EFF_MAX``: the ECDF
  is exact.
"""

from __future__ import annotations

import numpy as np

#: Default number of ECDF points (the encoder's manifest may specify another K).
K = 32
N_EFF_MAX = 1.0e6

#: Dense grid used for direct fitting and validation.
DENSE_M = 129
DENSE_GRID = np.linspace(0.0, 1.0, DENSE_M)

#: Fine grid (j / 512) on which the corpus stores CDFs. Midpoints for every
#: K in {32, 64, 128, 256} are exact subsets of it.
FINE_M = 513
FINE_GRID = np.linspace(0.0, 1.0, FINE_M)


def midpoint_grid(k: int) -> np.ndarray:
    return (np.arange(k, dtype=np.float64) + 0.5) / k


def fine_index_of_midpoints(k: int) -> np.ndarray:
    """Indices into FINE_GRID of the K midpoints (requires 512 % (2K) == 0)."""
    if 512 % (2 * k):
        raise ValueError(f"K={k} midpoints are not on the fine grid")
    step = 512 // k
    return np.arange(k) * step + step // 2


GRID = midpoint_grid(K)


def n_features(k: int = K) -> int:
    return k + 2


N_FEATURES = n_features(K)


def effective_n(n, sample_fraction: float) -> np.ndarray:
    """Finite-population-corrected effective sample size, clipped to [1, N_EFF_MAX]."""
    n = np.asarray(n, dtype=np.float64)
    if sample_fraction >= 1.0:
        return np.full(n.shape, N_EFF_MAX)
    if sample_fraction <= 0.0:
        raise ValueError("sample_fraction must be in (0, 1]")
    return np.clip(n / (1.0 - sample_fraction), 1.0, N_EFF_MAX)


def encoder_features(ecdf_grid: np.ndarray, n_eff: np.ndarray, dtype=np.float64) -> np.ndarray:
    """Build the ``[m, K + 2]`` feature matrix from ECDF values at the K midpoints."""
    e = np.asarray(ecdf_grid, dtype=np.float64)
    if e.ndim != 2:
        raise ValueError(f"ecdf_grid must be 2D (m, K), got {e.shape}")
    k = e.shape[1]
    ne = np.clip(np.asarray(n_eff, dtype=np.float64), 1.0, N_EFF_MAX)
    X = np.empty((e.shape[0], k + 2), dtype=dtype)
    X[:, :k] = e - midpoint_grid(k)
    X[:, k] = np.log(ne) / np.log(N_EFF_MAX)
    X[:, k + 1] = 1.0 / np.sqrt(ne)
    return X


def feature_spec(k: int = K) -> dict:
    """Machine-readable description stored in the weights manifest."""
    return {
        "K": k,
        "grid": "midpoints (k+0.5)/K, k=0..K-1",
        "ecdf": "right-continuous; integer columns spread each value uniformly over [v, v+1)",
        "inputs": "[F_hat(g_k) - g_k for k in 0..K-1] + [log(n_eff)/log(N_EFF_MAX), 1/sqrt(n_eff)]",
        "n_eff": "n / (1 - f), f = sample rows / table rows; f >= 1 -> N_EFF_MAX; clipped to [1, N_EFF_MAX]",
        "N_EFF_MAX": N_EFF_MAX,
        "n_features": k + 2,
    }


# ---------------------------------------------------------------------------
# quantile-residual encoder features
# ---------------------------------------------------------------------------
def n_residual_features(k: int = K, atoms: bool = True) -> int:
    return k + 2 + 5 + (3 if atoms else 0)


def residual_features(ecdf_grid, n_eff, base, J=None, u=None, n=None, dtype=np.float64) -> np.ndarray:
    """Features of the quantile-residual encoder.

    ``[encoder_features (K + 2)] + [x1 - 1/3, x2 - 2/3] + [log(dx_j) / log(MIN_KNOT_GAP), j = 0..2]``
    ``+ [J, log1p(255 u) / log(256), log(J n) / log(N_EFF_MAX)]`` (atom features, optional;
    ``J n`` is the multiplicity of the most frequent value, >= 2 means a real tie).
    ``base`` are the exact quantile knots the encoder corrects.
    """
    from .spline import MIN_KNOT_GAP

    base = np.asarray(base, dtype=np.float64)
    X0 = encoder_features(ecdf_grid, n_eff, np.float64)
    k = X0.shape[1] - 2
    atoms = J is not None
    X = np.empty((X0.shape[0], n_residual_features(k, atoms)), dtype=dtype)
    X[:, : k + 2] = X0
    x1, x2 = base[:, 0], base[:, 2]
    X[:, k + 2] = x1 - 1.0 / 3.0
    X[:, k + 3] = x2 - 2.0 / 3.0
    gaps = np.stack([x1, x2 - x1, 1.0 - x2], axis=1)
    X[:, k + 4 : k + 7] = np.log(np.maximum(gaps, 1e-12)) / np.log(MIN_KNOT_GAP)
    if atoms:
        X[:, k + 7] = np.asarray(J, dtype=np.float64)
        X[:, k + 8] = np.log1p(255.0 * np.asarray(u, dtype=np.float64)) / np.log(256.0)
        mult = np.maximum(np.asarray(J, dtype=np.float64) * np.asarray(n, dtype=np.float64), 1.0)
        X[:, k + 9] = np.minimum(np.log(mult) / np.log(N_EFF_MAX), 1.0)
    return X


def residual_feature_spec(k: int = K, atoms: bool = True) -> dict:
    spec = feature_spec(k)
    spec.update({
        "type": "quantile_residual",
        "base": "exact sample quantile knots make_valid([q(1/3), 1/3, q(2/3), 2/3]) (aegram.inputs)",
        "inputs": spec["inputs"] + " + [x1 - 1/3, x2 - 2/3] + [log(dx_j)/log(MIN_KNOT_GAP), j=0..2]"
        + (" + [J, log1p(255 u)/log(256), min(log(J n)/log(N_EFF_MAX), 1)]" if atoms else ""),
        "atoms": "J = max share of one exact value in the bucket sample; u = 1/w (int) or 0 (float); "
        "n = raw sample rows in the bucket" if atoms else None,
        "n_features": n_residual_features(k, atoms),
    })
    return spec

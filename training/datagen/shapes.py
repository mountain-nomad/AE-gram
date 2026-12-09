"""Intra-bucket shape families on [0, 1] (source B of the corpus).

Each generator returns ``P`` points in [0, 1] drawn from a random shape.
"""

from __future__ import annotations

import numpy as np

from aegram.spline import MIN_KNOT_GAP


def _logu(rng, a, b, size=None):
    return np.exp(rng.uniform(np.log(a), np.log(b), size))


def s_uniform(P, rng):
    return rng.uniform(0, 1, P)


def s_beta(P, rng):
    return rng.beta(_logu(rng, 0.2, 5), _logu(rng, 0.2, 5), P)


def s_beta_mix(P, rng):
    k = rng.integers(2, 5)
    w = rng.dirichlet(np.ones(k))
    a, b = _logu(rng, 0.3, 20, k), _logu(rng, 0.3, 20, k)
    c = rng.choice(k, P, p=w)
    return rng.beta(a[c], b[c])


def s_trunc_normal(P, rng):
    # inverse-CDF sampling (no rejection loop: a mean far outside [0, 1] with a
    # tiny sd would otherwise almost never accept a point)
    from scipy.stats import truncnorm

    mu, sd = rng.uniform(-0.2, 1.2), _logu(rng, 0.02, 1.0)
    a, b = (0.0 - mu) / sd, (1.0 - mu) / sd
    return truncnorm.rvs(a, b, loc=mu, scale=sd, size=P, random_state=rng)


def s_trunc_exp(P, rng):
    lam = _logu(rng, 0.5, 30) * rng.choice([-1, 1])
    u = rng.uniform(0, 1, P)
    x = -np.log1p(-u * (1 - np.exp(-abs(lam)))) / abs(lam)
    return x if lam > 0 else 1 - x


def s_piecewise(P, rng):
    if rng.random() < 0.3:  # exactly in the 3-segment class
        x1 = rng.uniform(MIN_KNOT_GAP, 1 - 2 * MIN_KNOT_GAP)
        x2 = rng.uniform(x1 + MIN_KNOT_GAP, 1 - MIN_KNOT_GAP)
        edges = np.array([0, x1, x2, 1.0])
        mass = rng.dirichlet(np.full(3, 0.7))
    else:
        k = rng.integers(2, 9)
        edges = np.concatenate([[0.0], np.sort(rng.uniform(0, 1, k - 1)), [1.0]])
        mass = rng.dirichlet(np.full(k, 0.7))
    c = rng.choice(len(mass), P, p=mass)
    return rng.uniform(edges[c], edges[c + 1])


def s_gaps(P, rng):
    k = rng.integers(1, 5)
    e = np.sort(rng.uniform(0, 1, 2 * k))
    a, b = e[0::2], e[1::2]
    w = (b - a) * rng.dirichlet(np.ones(k))
    c = rng.choice(k, P, p=w / w.sum())
    return rng.uniform(a[c], b[c])


def s_atoms(P, rng):
    k = rng.integers(1, 4)
    pos = rng.uniform(0, 1, k)
    if rng.random() < 0.3:
        pos[0] = 0.0  # atom at the bucket's lower edge
    w_atoms = rng.uniform(0.1, 0.95)
    w = rng.dirichlet(np.ones(k)) * w_atoms
    c = rng.choice(k + 1, P, p=np.append(w, 1 - w_atoms))
    bg = rng.uniform(0, 1, P)
    return np.where(c < k, pos[np.minimum(c, k - 1)], bg)


def s_lattice(P, rng):
    L = rng.integers(2, 51)
    vals = (np.arange(L) + rng.uniform(0, 1)) / L
    w = rng.dirichlet(np.full(L, rng.uniform(0.3, 3)))
    return vals[rng.choice(L, P, p=w)]


SHAPES = {
    "uniform": s_uniform, "beta": s_beta, "beta_mix": s_beta_mix, "trunc_normal": s_trunc_normal,
    "trunc_exp": s_trunc_exp, "piecewise": s_piecewise, "gaps": s_gaps, "atoms": s_atoms, "lattice": s_lattice,
}
#: shape families removed when a column family is held out
HELDOUT_SHAPE_MAP = {"spiky": ("atoms",)}


def generate(shape: str, P: int, rng) -> np.ndarray:
    return np.clip(SHAPES[shape](int(P), rng), 0.0, 1.0)

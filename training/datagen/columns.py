"""Synthetic whole-column generators (source A of the corpus; synthetic experiments).

Each family returns a 1D array: float64 for continuous families, int64 for
integer families (discrete semantics). Parameters are drawn at random per call.

Held-out families (excluded from leave-family-out models):
``heavy_tail``, ``spiky``, ``periodic_dates``.
"""

from __future__ import annotations

import numpy as np

HELDOUT = ("heavy_tail", "spiky", "periodic_dates")


def _logu(rng, a, b, size=None):
    return np.exp(rng.uniform(np.log(a), np.log(b), size))


def _affine(x, rng):
    scale = _logu(rng, 1e-2, 1e4)
    shift = rng.uniform(-1e4, 1e4)
    return x * scale + shift


def uniform(N, rng):
    return _affine(rng.uniform(0, 1, N), rng)


def normal(N, rng):
    return _affine(rng.normal(0, 1, N), rng)


def lognormal(N, rng):
    return _affine(rng.lognormal(0, rng.uniform(0.3, 2.0), N), rng)


def exponential(N, rng):
    return _affine(rng.exponential(1.0, N), rng)


def gmm(N, rng):
    k = rng.integers(2, 11)
    w = rng.dirichlet(np.full(k, 0.7))
    mu = rng.uniform(0, 1, k)
    sd = _logu(rng, 3e-3, 0.2, k)
    comp = rng.choice(k, N, p=w)
    return _affine(rng.normal(mu[comp], sd[comp]), rng)


def uniform_gaps(N, rng):
    k = rng.integers(2, 9)
    edges = np.sort(rng.uniform(0, 1, 2 * k))
    a, b = edges[0::2], edges[1::2]
    w = rng.dirichlet(np.ones(k)) * (b - a)
    w /= w.sum()
    comp = rng.choice(k, N, p=w)
    return _affine(rng.uniform(a[comp], b[comp]), rng)


def piecewise(N, rng):
    k = rng.integers(3, 21)
    edges = np.concatenate([[0.0], np.sort(rng.uniform(0, 1, k - 1)), [1.0]])
    dens = rng.lognormal(0, 1.5, k)
    mass = dens * np.diff(edges)
    comp = rng.choice(k, N, p=mass / mass.sum())
    return _affine(rng.uniform(edges[comp], edges[comp + 1]), rng)


def zipf_int(N, rng):
    a = rng.uniform(1.1, 3.0)
    x = rng.zipf(a, N).astype(np.int64)
    x = np.minimum(x, 10**9)
    if rng.random() < 0.5:  # permute ranks over a spread-out integer domain
        uniq = np.unique(x)
        dom = rng.choice(10 * len(uniq) + 10, len(uniq), replace=False)
        x = dom[np.searchsorted(uniq, x)].astype(np.int64)
    return x + rng.integers(-1000, 1000)


def int_rounded(N, rng):
    scale = _logu(rng, 1.0, 1e5)
    base = rng.normal(0, 1, N) if rng.random() < 0.5 else rng.lognormal(0, rng.uniform(0.3, 1.5), N)
    return np.round(base * scale).astype(np.int64)


def lattice(N, rng):
    L = rng.integers(3, 201)
    w = rng.dirichlet(np.full(L, rng.uniform(0.2, 2.0)))
    vals = np.sort(rng.choice(10 * L, L, replace=False)).astype(np.int64)
    x = vals[rng.choice(L, N, p=w)]
    if rng.random() < 0.5:
        return x.astype(np.float64) * _logu(rng, 1e-2, 1e2)
    return x


def sorted_keys(N, rng):
    gaps = np.where(rng.random(N) < 0.9, rng.geometric(rng.uniform(0.05, 0.9), N),
                    rng.lognormal(rng.uniform(2, 8), 1.5, N).astype(np.int64) + 1)
    return (np.cumsum(gaps) + rng.integers(0, 10**12)).astype(np.int64)


def heavy_tail(N, rng):
    if rng.random() < 0.5:
        x = rng.pareto(rng.uniform(0.5, 3.0), N) + 1.0
        x = np.minimum(x, 1e12)
    else:  # bounded power law on [1, 1e6]
        a = rng.uniform(0.2, 1.8)
        u = rng.uniform(0, 1, N)
        x = (1 + u * (1e6 ** (1 - a) - 1)) ** (1 / (1 - a)) if abs(a - 1) > 1e-6 else 1e6**u
    return _affine(x, rng)


def spiky(N, rng):
    k = rng.integers(3, 31)
    spike_mass = rng.uniform(0.2, 0.9)
    centers = rng.uniform(0, 1, k)
    w = rng.dirichlet(np.ones(k))
    is_spike = rng.random(N) < spike_mass
    comp = rng.choice(k, N, p=w)
    tight = rng.random(k) < 0.5
    width = np.where(tight, _logu(rng, 1e-6, 1e-3, k), 0.0)
    x = np.where(is_spike, centers[comp] + width[comp] * rng.normal(0, 1, N), rng.uniform(0, 1, N))
    return _affine(x, rng)


def periodic_dates(N, rng):
    years = rng.integers(1, 21)
    days = np.arange(int(365.25 * years))
    t = days / 365.25
    dow = days % 7
    weekly = np.where(dow >= 5, rng.uniform(0.1, 0.6), 1.0)
    season = 1 + rng.uniform(0, 0.8) * np.sin(2 * np.pi * (t + rng.uniform(0, 1)))
    trend = np.exp(rng.uniform(-1, 1) * t / max(years, 1))
    p = weekly * season * trend
    x = rng.choice(days, N, p=p / p.sum()).astype(np.int64)
    return x + rng.integers(0, 20000)  # epoch-day offset


FAMILIES = {
    "uniform": uniform, "normal": normal, "lognormal": lognormal, "exponential": exponential,
    "gmm": gmm, "uniform_gaps": uniform_gaps, "piecewise": piecewise, "zipf_int": zipf_int,
    "int_rounded": int_rounded, "lattice": lattice, "sorted_keys": sorted_keys,
    "heavy_tail": heavy_tail, "spiky": spiky, "periodic_dates": periodic_dates,
}


#: Family groups used in every breakdown (smooth / atomic / integer-like).
GROUPS = {
    "smooth": ("uniform", "normal", "lognormal", "exponential", "gmm", "piecewise", "uniform_gaps", "heavy_tail"),
    "atomic": ("zipf_int", "lattice", "spiky"),
    "intlike": ("int_rounded", "periodic_dates", "sorted_keys"),
}
GROUP_OF = {f: g for g, fams in GROUPS.items() for f in fams}


def generate(family: str, N: int, rng: np.random.Generator) -> np.ndarray:
    return FAMILIES[family](int(N), rng)


def train_families(exclude=()):
    return [f for f in FAMILIES if f not in exclude]

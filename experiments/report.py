"""Aggregation of per-histogram q-errors into breakdown tables."""

from __future__ import annotations

import numpy as np

import common  # noqa: F401,E402

from training.datagen.columns import GROUP_OF, GROUPS  # noqa: E402,F401


def per_item_stats(qs):
    """List of q-error arrays -> dict of per-item arrays (p50, p95, p99, mean log q)."""
    return {
        "p50": np.array([np.percentile(q, 50) for q in qs]),
        "p95": np.array([np.percentile(q, 95) for q in qs]),
        "p99": np.array([np.percentile(q, 99) for q in qs]),
        "mlq": np.array([np.mean(np.log(q)) for q in qs]),
    }


def gm(x):
    return float(np.exp(np.mean(np.log(x))))


def table(stats: dict, meta: list, key: str = "p95", by: str | None = None, methods=None, fmt="{:8.3f}"):
    """Geometric mean of per-item ``key`` per method, optionally split by a meta field.

    ``stats[method]`` = per_item_stats; ``meta[i]`` = dict with family/f/B/group.
    """
    methods = methods or list(stats)
    if by is None:
        cats = ["all"]
        sel = {"all": np.ones(len(meta), bool)}
    else:
        vals = [m[by] for m in meta]
        cats = sorted(set(vals), key=lambda v: (str(type(v)), v))
        sel = {c: np.array([v == c for v in vals]) for c in cats}
    w = max(12, max(len(m) for m in methods) + 1)
    lines = [f"{'gm_' + key + (' by ' + by if by else ''):<{w}}" + "".join(f"{str(c)[:10]:>11}" for c in cats)]
    lines.append(f"{'(n items)':<{w}}" + "".join(f"{int(sel[c].sum()):>11}" for c in cats))
    for m in methods:
        row = f"{m:<{w}}"
        for c in cats:
            row += "   " + fmt.format(gm(stats[m][key][sel[c]]))
        lines.append(row)
    return "\n".join(lines)


def paired(stats: dict, a: str, b: str, key: str = "p95", n_boot: int = 2000, seed: int = 0, mask=None,
           clusters=None):
    """Paired comparison of per-item ``key`` (a vs b): gm ratio a/b with bootstrap 95% CI,
    Wilcoxon p-value, win/tie/loss counts. With ``clusters`` (one id per item) the
    log-ratios are first averaged within each cluster (e.g. column) and the test
    runs over clusters."""
    from scipy.stats import wilcoxon

    x, y = np.log(stats[a][key]), np.log(stats[b][key])
    if mask is not None:
        x, y = x[mask], y[mask]
        clusters = None if clusters is None else np.asarray(clusters)[mask]
    d = x - y
    if clusters is not None:
        cl = np.asarray(clusters)
        d = np.array([d[cl == c].mean() for c in np.unique(cl)])
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    try:
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = 1.0
    return {"ratio": float(np.exp(d.mean())), "ci": (float(np.exp(lo)), float(np.exp(hi))), "p": p,
            "win": int((d < -1e-12).sum()), "tie": int((np.abs(d) <= 1e-12).sum()), "loss": int((d > 1e-12).sum())}

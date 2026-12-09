"""Training loss: CDF reconstruction + range log-ratio surrogate.

    L = mean |F_hat(u) - F*(u)|  over DENSE_GRID
      + lam * mean Huber( log((rows * m_hat + 1) / (rows * m* + 1)) )

``m`` are masses of random ranges inside the bucket: 1/3 left-anchored
``[0, b]`` (end bucket of a multi-bucket query), 1/3 right-anchored ``[a, 1]``,
1/3 two-sided with log-uniform width of 1..128 grid steps (queries inside one
bucket; narrowest = 1/128 of the bucket, the target grid resolution).

Data-anchored terms (corpus v4, ``anchor_loss``): A population values per
bucket drawn uniformly over rows, like query constants taken from the data.
For value v with normalized start/end ``t_lo <= t_hi`` and true shares
``F_lo`` (< v) and ``F_hi`` (<= v): left-anchored inclusive ``[0, v]``
(``F(t_hi)`` vs ``F_hi``), right-anchored inclusive ``[v, 1]``
(``1 - F(t_lo)`` vs ``1 - F_lo``) and every pair ``[v_i, v_j]``
(``F(t_hi_j) - F(t_lo_i)`` vs ``F_hi_j - F_lo_i``), plus an L1 term at the
anchors. Grid points almost never coincide with atoms, so without these terms
the loss cannot see where a steep segment sits relative to an atom, while
queries with data-valued bounds evaluate exactly there.

The surrogate is NOT the evaluation q-error. Evaluation clamps counts at one
row, ``q = max(e,1)/max(t,1)`` over whole queries; the surrogate adds one row
to both sides (smooth, defined at zero) and scores one bucket's partial range.
For any e, t >= 0: ``| |surrogate| - log q | <= log 2``. Model selection and
early stopping use the evaluation q-error, never this loss.
"""

from __future__ import annotations

import math

import torch


def huber(x: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    ax = x.abs()
    return torch.where(ax <= delta, 0.5 * ax * ax, delta * (ax - 0.5 * delta))


def sample_ranges(b: int, M: int, R: int, gen: torch.Generator):
    """Return (kind [b,R] in {0 left,1 right,2 two}, a [b,R], c [b,R]) grid indices."""
    kind = torch.randint(0, 3, (b, R), generator=gen)
    logw = torch.rand(b, R, generator=gen) * math.log(M - 1)
    w = torch.exp(logw).round().long().clamp(1, M - 1)
    a = (torch.rand(b, R, generator=gen) * (M - w)).floor().long().clamp(0, M - 1)
    c = (a + w).clamp(max=M - 1)
    j = torch.randint(1, M, (b, R), generator=gen)  # one-sided endpoint
    a = torch.where(kind == 0, torch.zeros_like(a), torch.where(kind == 1, j - 1, a))
    c = torch.where(kind == 0, j, torch.where(kind == 1, torch.full_like(c, M - 1), c))
    return kind, a, c


def range_masses(F: torch.Tensor, a: torch.Tensor, c: torch.Tensor, kind: torch.Tensor):
    """Mass of [u_a, u_c]; left-anchored ranges include the mass at u = 0."""
    Fa = torch.gather(F, 1, a)
    Fc = torch.gather(F, 1, c)
    Fa = torch.where(kind == 0, torch.zeros_like(Fa), Fa)
    return Fc - Fa


def hybrid_loss(F_pred, T, rows, lam: float, gen: torch.Generator, R: int = 32):
    l1 = (F_pred - T).abs().mean(dim=1)
    if lam == 0.0:
        return l1.mean(), l1.mean().detach(), torch.zeros(())
    b, M = T.shape
    kind, a, c = sample_ranges(b, M, R, gen)
    mh = range_masses(F_pred, a, c, kind).clamp(min=0.0)
    mt = range_masses(T, a, c, kind).clamp(min=0.0)
    r = rows[:, None]
    s = torch.log((r * mh + 1.0) / (r * mt + 1.0))
    lr = huber(s).mean(dim=1)
    loss = (l1 + lam * lr).mean()
    return loss, l1.mean().detach(), lr.mean().detach()


def anchor_loss(Flo, Fhi, Tlo, Thi, rows, lam: float):
    """Data-anchored hybrid loss. ``Flo/Fhi`` predicted CDF at anchor starts/ends,
    ``Tlo/Thi`` true shares (< v, <= v), all [b, A]; ``rows`` [b]. Returns (loss, l1, range)."""
    l1 = 0.5 * ((Fhi - Thi).abs() + (Flo - Tlo).abs()).mean(dim=1)
    if lam == 0.0:
        return l1.mean(), l1.mean().detach(), torch.zeros(())
    r = rows[:, None]

    def s(mh, mt):
        return torch.log((r * mh.clamp(min=0.0) + 1.0) / (r * mt.clamp(min=0.0) + 1.0))

    left = huber(s(Fhi, Thi)).mean(dim=1)
    right = huber(s(1.0 - Flo, 1.0 - Tlo)).mean(dim=1)
    # pairs [v_i, v_j] with v_i <= v_j (ordered by anchor start)
    est = Fhi[:, None, :] - Flo[:, :, None]  # [b, i, j]
    tru = Thi[:, None, :] - Tlo[:, :, None]
    ok = (Tlo[:, :, None] <= Tlo[:, None, :]).float()
    rr = rows[:, None, None]
    sp = torch.log((rr * est.clamp(min=0.0) + 1.0) / (rr * tru.clamp(min=0.0) + 1.0))
    pair = (huber(sp) * ok).sum(dim=(1, 2)) / ok.sum(dim=(1, 2)).clamp(min=1.0)
    lr = (left + right + pair) / 3.0
    return (l1 + lam * lr).mean(), l1.mean().detach(), lr.mean().detach()

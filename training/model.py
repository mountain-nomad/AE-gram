"""Torch twin of the NumPy encoder (training only) and the branch-free decoder."""

from __future__ import annotations

import math

import torch
from torch import nn

from aegram.features import K as DEFAULT_K, n_features, n_residual_features
from aegram.spline import MIN_KNOT_GAP


class GELUTanh(nn.Module):
    def forward(self, x):
        return nn.functional.gelu(x, approximate="tanh")


class EncoderNet(nn.Module):
    def __init__(self, hidden=(128, 128), k: int = DEFAULT_K):
        super().__init__()
        self.k = int(k)
        dims = [n_features(self.k), *hidden]
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), GELUTanh()]
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(dims[-1], 6)
        nn.init.zeros_(self.head.weight)  # untrained model == uniform buckets
        nn.init.zeros_(self.head.bias)
        self.hidden = tuple(hidden)

    def forward(self, X):
        """Return (params [b,4], dx [b,3], dy [b,3])."""
        out = self.head(self.body(X))
        dx = MIN_KNOT_GAP + (1.0 - 3.0 * MIN_KNOT_GAP) * torch.softmax(out[:, 0:3], dim=1)
        dy = torch.softmax(out[:, 3:6], dim=1)
        x1 = dx[:, 0]
        x2 = dx[:, 0] + dx[:, 1]
        y1 = dy[:, 0].clamp(0.0, 1.0)
        y2 = torch.minimum(torch.maximum(dy[:, 0] + dy[:, 1], y1), torch.ones_like(y1))
        return torch.stack([x1, y1, x2, y2], dim=1), dx, dy


def make_valid_torch(p: torch.Tensor, d: float = MIN_KNOT_GAP) -> torch.Tensor:
    """Torch twin of ``aegram.spline.make_valid`` (symmetric separation, then clips)."""
    one = torch.ones_like(p[:, 0])
    x1, x2 = p[:, 0], p[:, 2]
    short = (x2 - x1) < d * (1.0 - 1e-9)
    mid = 0.5 * (x1 + x2)
    x1 = torch.where(short, mid - 0.5 * d, x1)
    x2 = torch.where(short, mid + 0.5 * d, x2)
    x1 = torch.minimum(torch.maximum(x1, one * d), one * (1.0 - 2.0 * d))
    x2 = torch.minimum(torch.maximum(x2, x1 + d), one * (1.0 - d))
    y1 = p[:, 1].clamp(0.0, 1.0)
    y2 = torch.maximum(p[:, 3].clamp(0.0, 1.0), y1)
    return torch.stack([x1, y1, x2, y2], dim=1)


def gaps(p: torch.Tensor):
    x1, y1, x2, y2 = p.unbind(1)
    dx = torch.stack([x1, x2 - x1, 1.0 - x2], dim=1)
    dy = torch.stack([y1, y2 - y1, 1.0 - y2], dim=1)
    return dx, dy


class QResNet(nn.Module):
    """Quantile-residual encoder: ``knots = make_valid(base + tanh(head(body(X))))``.

    The head is zero-initialized, so the untrained model returns the exact
    quantile knots ``base``.
    """

    def __init__(self, hidden=(128, 128), k: int = DEFAULT_K, atoms: bool = True):
        super().__init__()
        self.k, self.atoms = int(k), bool(atoms)
        dims = [n_residual_features(self.k, self.atoms), *hidden]
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), GELUTanh()]
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(dims[-1], 4)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.hidden = tuple(hidden)

    def forward(self, X, base):
        """Return (params [b,4], dx [b,3], dy [b,3], delta [b,4])."""
        delta = torch.tanh(self.head(self.body(X)))
        p = make_valid_torch(base + delta)
        dx, dy = gaps(p)
        return p, dx, dy, delta


def correction_penalty(delta: torch.Tensor, J: torch.Tensor, gamma: float) -> torch.Tensor:
    """L1 size of the corrections; x moves cost ``1 + gamma * J`` (keeps localized atoms in place)."""
    wx = 1.0 + gamma * J
    return ((delta[:, 0].abs() + delta[:, 2].abs()) * wx + delta[:, 1].abs() + delta[:, 3].abs()).mean()


def decode_sum_form(t: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    """F(t) = sum_j dy_j * clamp((t - X_{j-1}) / dx_j, 0, 1); t [M], dx/dy [b,3] -> [b, M]."""
    starts = torch.cumsum(torch.cat([torch.zeros_like(dx[:, :1]), dx[:, :2]], dim=1), dim=1)  # 0, x1, x2
    r = (t[None, None, :] - starts[:, :, None]) / dx[:, :, None]
    return (dy[:, :, None] * r.clamp(0.0, 1.0)).sum(dim=1)


def decode_points(t: torch.Tensor, dx: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    """Sum-form decoder at per-example points: t [b, A], dx/dy [b, 3] -> [b, A]."""
    starts = torch.cumsum(torch.cat([torch.zeros_like(dx[:, :1]), dx[:, :2]], dim=1), dim=1)
    r = (t[:, None, :] - starts[:, :, None]) / dx[:, :, None]
    return (dy[:, :, None] * r.clamp(0.0, 1.0)).sum(dim=1)


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def to_numpy_weights(model) -> dict:
    """State dict -> {'W0','b0',...} with W as [in, out] (NumPy encoder layout)."""
    lins = [m for m in model.body if isinstance(m, nn.Linear)] + [model.head]
    out = {}
    for i, lin in enumerate(lins):
        out[f"W{i}"] = lin.weight.detach().double().numpy().T.copy()
        out[f"b{i}"] = lin.bias.detach().double().numpy().copy()
    return out


SQRT_2_OVER_PI = math.sqrt(2 / math.pi)

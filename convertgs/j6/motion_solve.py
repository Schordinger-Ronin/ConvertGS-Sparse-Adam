"""Trust-region helpers for normalized contributions and projective gains."""

import torch

OPTIONS = {"edge": (0.002, 0.48, 0.55, 1.50, 0.30, 0.55)}


def inner(x, y):
    return (x * y).sum(-1)


def mul(A, y):
    return (A @ y.unsqueeze(-1)).squeeze(-1)


def clip(v, r):
    return v * ((r / v.norm(dim=-1, keepdim=True).clamp_min(1.0e-10)).clamp_max(1.0))


def scalar(curvature, linear):
    return (1.0 - linear / curvature).clamp(
        1.0 / (1.6**2), 1.0 / (0.4**2)
    ).rsqrt() - 1.0


def metric(q, h, Q):
    A, B, H, _, _ = Q
    return mul(H, q) + mul(B.transpose(1, 2), h), (A @ h.reshape(-1, 4, 3)).reshape(
        -1, 12
    ) + mul(B, q)


def transport(q, h):
    a = (1.0 + q[:, :1]).reciprocal()
    return torch.cat([q[:, :1] * a, q[:, 1:] * a.square()], 1), h * a.square()

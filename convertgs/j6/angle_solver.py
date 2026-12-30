"""20-variable perspective solver with three angular degrees of freedom.
Eliminate the twelve color terms first, then the six position and angle terms.
"""

import torch
from .motion_solve import inner, mul, metric, transport, scalar, clip, OPTIONS

CONF = OPTIONS["edge"]
REG = {"easy": (0.001, 0.60), "medium": (0.004, 0.45), "strong": (0.012, 0.35)}


def assemble(sys, extra):
    G, L, f, W, m, nv = sys
    E, x, z, y = extra
    # With less than 5 distinct contributing views freeze the angular degrees of freedom.
    active = (nv >= 5).to(m.dtype)
    E = E * active[:, None, None]
    z = z * active[:, None, None]
    return (
        G,
        torch.cat((L, E), 2),
        torch.cat((f, x * active[:, None]), 1),
        torch.cat(
            (
                torch.cat((W, z.transpose(1, 2)), 2),
                torch.cat((z, y * active[:, None, None]), 2),
            ),
            1,
        ),
        m,
        nv,
    )


def prepare(sys, reg):
    G, L, f, W, m, nv = sys
    w = (nv >= 5).to(m.dtype)
    mask = torch.stack((torch.ones_like(w), w, w, w), 1)
    n = len(w)
    A = G * mask[:, None] * mask[:, :, None] + torch.diag_embed(
        0.02 * m[:, None] + G.new_tensor([0.2, 2.8, 2.8, 2.8])
    )
    L = L * mask[:, :, None]
    b = L[:, :, :3]
    B0 = L[:, :, 3:].reshape(n, 4, 8, 3)
    # Original unit-area pivot. No cross terms are dropped from the 8-channel correction.
    P = torch.eye(8, dtype=m.dtype, device=m.device)
    P[0, 1] = -2.0
    B = (B0.transpose(-1, -2).reshape(-1, 8) @ P).view(n, 4, 24)
    f = f @ P
    H = P.T @ (W @ P) + torch.diag_embed(
        (1.0 + m[:, None])
        * G.new_tensor([0.005, 0.006, *([CONF[0]] * 3), *([reg] * 3)])
    )
    chol, info = torch.linalg.cholesky_ex(A, check_errors=False)
    X = torch.cholesky_solve(torch.cat([b, B], 2), chol)
    b = b.reshape(n, 12)
    y = X[:, :, :3].reshape(n, 12)
    T = X[:, :, 3:].reshape(n, 12, 8)
    B = B.view(n, 12, 8)
    K = H - B.transpose(1, 2) @ T
    K = 0.5 * (K + K.transpose(1, 2))
    l = f - mul(B.transpose(1, 2), y)
    V = inner(b, y)
    U, status = torch.linalg.cholesky_ex(K[:, 2:, 2:], check_errors=False)
    R = torch.cholesky_solve(torch.cat([l[:, 2:, None], K[:, 2:, :2]], 2), U)
    Y = R[:, :, 0]
    Z = R[:, :, 1:]
    K2 = K[:, :2, :2] - K[:, :2, 2:] @ Z
    l2 = l[:, :2] - mul(K[:, :2, 2:], Y)
    return (K2, l2, V + inner(l[:, 2:], Y), y, T, Y, Z), (A, B, H, b, f), info + status


def solve(sub, radius, rad=0.21):
    K2, l2, V, y, T, Y, Z = sub
    H = K2[:, 0, 0].clamp_min(1e-10)
    K = K2[:, 0, 1]
    F = K2[:, 1, 1].clamp_min(1e-10)
    a, z = l2.unbind(1)
    d0 = scalar(
        (H - K.square() / F).clamp_min(1.0e-10),
        2.0 * (a - z * K / F) + V + z.square() / F,
    )
    r0 = (z - K * d0 / (1.0 + d0)) / F
    r = r0.clamp(-rad, rad)
    d1 = scalar(H, 2.0 * (a - K * r) + V + r * (2.0 * z - F * r))
    d = torch.where(r0.abs() > rad, d1, d0)
    s = 1.0 + d
    shift = Y - mul(Z, torch.stack([d / s, r], 1))
    shift = torch.cat((clip(shift[:, :3], CONF[1]), clip(shift[:, 3:], radius)), 1)
    q = torch.cat([d[:, None], (s * r)[:, None], s[:, None] * shift], 1)
    h = s[:, None] * y - mul(T, q)
    return q, h


def update(sys, pars, prev, offset):
    reg, radius = pars
    sub, Q, info = prepare(sys, reg)
    q, h = solve(sub, radius)
    d = q[:, 0]
    lim = h.new_tensor([0.29] * 3 + [0.14] * 9)
    vol = (h.abs() / lim).amax(1) - d
    t = vol.clamp_min(1.0).reciprocal()
    rate = torch.ones_like(d)
    if prev is not None:
        pq, ph, prev_rate = prev
        v, w = transport(pq, ph)
        u, r = metric(v, w, Q)
        den = inner(u, v) + inner(r, w)
        frac = t * (inner(u, q) + inner(r, h)) / den.clamp_min(1.0e-11)
        slope = prev_rate.clamp_min(1.0e-6).reciprocal() - frac
        rate = torch.where(
            (den > 1.0e-11) & (prev_rate > 1.0e-6),
            slope.clamp(1.0 / 2.7, 1.0 / 0.55).reciprocal(),
            1.0,
        )
    step = torch.maximum(
        rate.reciprocal(), t * torch.maximum(vol, d.abs() / 0.60)
    ).reciprocal()
    q = q * (t * step)[:, None]
    h = h * (t * step)[:, None]
    s = 1.0 + q[:, :1]
    dh = (q[:, 1:2] / s).clamp(-0.21, 0.21)
    dh = (dh + offset[:, :1]).clamp(-0.35, 0.35) - offset[:, :1]
    du = clip(q[:, 2:5] / s, CONF[1])
    du = clip(du + offset[:, 1:4], 1.0) - offset[:, 1:4]
    da = clip(q[:, 5:] / s, (1.2 - offset[:, 4:]).clamp(0.0, radius))
    q = torch.cat([q[:, :1], s * dh, s * du, s * da], 1)
    good = (
        (info == 0)
        & torch.isfinite(q).all(1)
        & torch.isfinite(h).all(1)
        & torch.isfinite(step)
    )
    return (
        torch.where(good[:, None], q, 0.0),
        torch.where(good[:, None], h, 0.0),
        torch.where(good, step, 0.0),
        good,
    )

"""Accumulate angular cross terms from the same 39 per-camera WSR moments."""

import triton
import triton.language as tl
from functools import lru_cache
import torch
from . import angle_operator as op


@triton.jit
def _basis(x, y, z, t):
    # Real SH terms times t**3, with (x,y,z)=t*u.
    xx = x * x
    yy = y * y
    zz = z * z
    return (
        0.28209479177387814 * t * t * t,
        -0.4886025119029199 * y * t * t,
        0.4886025119029199 * z * t * t,
        -0.4886025119029199 * x * t * t,
        1.0925484305920792 * x * y * t,
        -1.0925484305920792 * y * z * t,
        0.31539156525252005 * (2.0 * zz - xx - yy) * t,
        -1.0925484305920792 * x * z * t,
        0.5462742152960396 * (xx - yy) * t,
        -0.5900435899266435 * y * (3.0 * xx - yy),
        2.890611442640554 * x * y * z,
        -0.4570457994644658 * y * (4.0 * zz - xx - yy),
        0.3731763325901154 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
        -0.4570457994644658 * x * (4.0 * zz - xx - yy),
        1.445305721320277 * z * (xx - yy),
        -0.5900435899266435 * x * (xx - 3.0 * yy),
    )


@triton.jit
def _transport(buf, old, para, xyz, n, BLOCK: tl.constexpr):
    j = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    nx = tl.load(para + i, mask, 0.0)
    ny = tl.load(para + n + i, mask, 0.0)
    nz = tl.load(para + 2 * n + i, mask, 0.0)
    b = tl.load(para + 3 * n + i, mask, 0.0)
    h = tl.load(para + 4 * n + i, mask, 0.0)
    x = tl.load(xyz + 3 * j)
    y = tl.load(xyz + 3 * j + 1)
    z = tl.load(xyz + 3 * j + 2)
    prod = nx * x + ny * y + nz * z
    t = 1.0 + h + b * prod
    v = h * prod + b
    rot = _basis(x + v * nx, y + v * ny, z + v * nz, t)
    const = _basis(x, y, z, 1.0)
    val = tl.full((BLOCK,), 0.0, tl.float32)
    for k in tl.static_range(16):
        val += (rot[k] - const[k]) * tl.load(old + k * n + i, mask, 0.0)
    tl.store(buf + j * n + i, val, mask)


@triton.jit
def _acc(dst, X, M, U, ctr, coef, scale, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = tl.load(M + i, i < n, 0.0)
    hit = (i < n) & (m > 0.0)
    dx = tl.load(X + 3 * i, hit, 0.0) - tl.load(ctr)
    dy = tl.load(X + 3 * i + 1, hit, 0.0) - tl.load(ctr + 1)
    dz = tl.load(X + 3 * i + 2, hit, 0.0) - tl.load(ctr + 2)
    dist = tl.rsqrt(tl.maximum(1.0e-24, dx * dx + dy * dy + dz * dz))
    x = dx * dist
    y = dy * dist
    z = dz * dist
    b = _basis(x, y, z, 1.0)
    p = (tl.full((BLOCK,), 1.0, tl.float32), -y, z, -x)
    val = tl.full((BLOCK,), 0.0, tl.float32)
    u = tl.full((BLOCK,), 0.0, tl.float32)
    v = tl.full((BLOCK,), 0.0, tl.float32)
    w = tl.full((BLOCK,), 0.0, tl.float32)
    for j in tl.static_range(16):
        val += tl.load(coef + j * n + i, hit, 0.0) * b[j]
        u += tl.load(coef + (16 + j) * n + i, hit, 0.0) * b[j]
        v += tl.load(coef + (32 + j) * n + i, hit, 0.0) * b[j]
        w += tl.load(coef + (48 + j) * n + i, hit, 0.0) * b[j]
    amp = 1.0 / tl.maximum(1.0e-6, tl.maximum(val, tl.load(scale + i, hit, 0.0)))
    amp = tl.minimum(amp, 2.5 * tl.rsqrt(tl.maximum(1.0e-20, u * u + v * v + w * w)))
    t = (amp * u, amp * v, amp * w)
    for a in tl.static_range(3):
        k = dst + (36 + a) * n + i
        tl.store(
            k, tl.load(k, hit, 0.0) + tl.load(U + 39 * i + 19, hit, 0.0) * t[a], hit
        )
        for c in tl.static_range(3):
            h = tl.load(U + 39 * i + 4 + c, hit, 0.0) * t[a]
            for d in tl.static_range(4):
                k = dst + (d * 9 + 3 * a + c) * n + i
                tl.store(k, tl.load(k, hit, 0.0) + p[d] * h, hit)
        for j in tl.static_range(5):
            k = dst + (39 + 5 * a + j) * n + i
            tl.store(
                k,
                tl.load(k, hit, 0.0)
                + t[a] * tl.load(U + 39 * i + 24 + j * (j + 1) // 2, hit, 0.0),
                hit,
            )
        for r in tl.static_range(a + 1):
            k = dst + (54 + a * (a + 1) // 2 + r) * n + i
            tl.store(
                k,
                tl.load(k, hit, 0.0) + t[a] * t[r] * tl.load(U + 39 * i + 24, hit, 0.0),
                hit,
            )


@lru_cache(None)
def constants(mode, device):
    u, Y = op.nodes()
    return tuple(
        torch.as_tensor(m.copy(), device=device, dtype=torch.float32).contiguous()
        for m in (op.generator(mode), u, Y.T)
    )


def coeff(w, mode):
    a = w.reshape(-1, 16)
    matrix = constants(mode, a.device)[0]
    C = torch.cat([a, a @ matrix], dim=1).T.contiguous()
    return C, (0.1 / (4.0 * op.np.pi) ** 0.5 * a.norm(dim=1)).contiguous()


def transport(coef, a, mode):
    assert coef.is_contiguous() and coef.shape == (64, len(a)) and a.shape[1] == 3
    w = coef[:16]
    n = len(a)
    if mode == "boost":
        _, nodes, M = constants(mode, a.device)
        mag = a.norm(dim=-1, keepdim=True)
        r = mag / 3
        y = torch.cat(
            [a / mag.clamp_min(1e-20), torch.sinh(r), 2 * torch.sinh(r * 0.5).square()],
            1,
        ).T.contiguous()
        v = w.new_empty((24, n))
        _transport[(triton.cdiv(n, 128), 24)](v, w, y, nodes, n, BLOCK=128)
        diff = M @ v
    elif mode in ("tangent", "product", "null"):
        diff = sum(
            coef[16 + j * 16 : 32 + j * 16] * a[:, j].unsqueeze(0) for j in range(3)
        )
    else:
        raise ValueError(mode)
    return (w + diff).T.contiguous().view(-1, 16, 1)


def add(dst, x, m, u, c, C, S):
    n = len(m)
    assert all(
        z.is_contiguous() and z.is_cuda and z.dtype == torch.float32
        for z in (dst, x, m, u, c, C, S)
    )
    assert dst.shape == (60, n) and u.shape == (n, 39) and C.shape == (64, n)
    _acc[(triton.cdiv(n, 128),)](dst, x, m, u, c, C, S, n, BLOCK=128)


def expand(extra):
    n = extra.shape[1]
    G = extra[:36].T.contiguous().view(n, 4, 9)
    f = extra[36:39].T
    cross = extra[39:54].T.contiguous().view(n, 3, 5)
    h = extra[[54, 55, 57, 55, 56, 58, 57, 58, 59]].T.contiguous().view(n, 3, 3)
    return G, f, cross, h

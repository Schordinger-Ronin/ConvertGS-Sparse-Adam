"""Accumulate 104 sufficient statistics per point in a single Triton kernel."""

import torch
import triton
import triton.language as tl
from .resp import quat_to_rotmat


@triton.jit
def _sum104(dst, x, m, f, ctr, n, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    w = tl.load(m + idx, idx < n, 0.0)
    use = (idx < n) & (w > 0.0)
    dx = tl.load(x + idx * 3, use, 0.0) - tl.load(ctr)
    dy = tl.load(x + idx * 3 + 1, use, 0.0) - tl.load(ctr + 1)
    dz = tl.load(x + idx * 3 + 2, use, 0.0) - tl.load(ctr + 2)
    r = tl.rsqrt(tl.maximum(1.0e-24, dx * dx + dy * dy + dz * dz))
    v = (tl.full((BLOCK,), 1.0, tl.float32), -dy * r, dz * r, -dx * r)
    a = tl.load(f + idx * 39, use, 0.0)
    for i in tl.static_range(4):
        for j in tl.static_range(i + 1):
            p = dst + ((i * (i + 1)) // 2 + j) * n + idx
            tl.store(p, tl.load(p, use, 0.0) + v[i] * v[j] * a, use)
    for k in tl.static_range(18):
        t = tl.load(f + idx * 39 + k + 1, use, 0.0)
        for j in tl.static_range(4):
            p = dst + (10 + 18 * j + k) * n + idx
            tl.store(p, tl.load(p, use, 0.0) + t * v[j], use)
    for k in tl.static_range(20):
        p = dst + (82 + k) * n + idx
        tl.store(
            p, tl.load(p, use, 0.0) + tl.load(f + idx * 39 + 19 + k, use, 0.0), use
        )
    p = dst + 102 * n + idx
    tl.store(p, tl.load(p, use, 0.0) + w, use)
    p = dst + 103 * n + idx
    tl.store(p, tl.load(p, use, 0.0) + (w > 0.05).to(tl.float32), use)


def blank(x):
    return x.new_zeros((104, len(x)))


def add(acc, x, p, u, ctr):
    assert (
        x.ndim == 2
        and x.shape[1] == 3
        and u.shape == (len(x), 39)
        and p.shape == (len(x),)
    )
    assert all(
        t.is_cuda and t.is_contiguous() and t.dtype == torch.float32
        for t in (x, p, u, ctr, acc)
    )
    _sum104[(triton.cdiv(len(x), 128),)](
        acc, x, p, u, ctr, len(x), BLOCK=128, num_warps=4
    )


def unpack(acc):
    n = acc.shape[1]

    def sym(start, d):
        idx = torch.tensor(
            [
                start + max(i, j) * (max(i, j) + 1) // 2 + min(i, j)
                for i in range(d)
                for j in range(d)
            ],
            device=acc.device,
        )
        return acc.index_select(0, idx).T.contiguous().view(n, d, d)

    return (
        sym(0, 4),
        acc[10:82].T.contiguous().view(n, 4, 18),
        acc[82:87].T.contiguous(),
        sym(87, 5),
        acc[102],
        acc[103],
    )


def frames(g):
    return (quat_to_rotmat(g["quats"]) * g["scales"].exp()[:, None, :]).contiguous()

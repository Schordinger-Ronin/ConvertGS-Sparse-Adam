"""Sampling schedule shared by full-image and sparse-grid runs."""

import math
import random

import torch
from torch.nn import functional as F


def resolve_lr(n_cams):
    """Camera-count multiplier: 1.65 at 28, capped at 2.0 from 144."""
    if n_cams < 1:
        raise ValueError("At least one training view is required")
    power = math.log(1.65 / 2.0) / math.log(28.0 / 144.0)
    return 2.0 * min(1.0, (n_cams / 144.0) ** power)


def wide_baseline_fps_order(cam_structs: list, total_steps: int, seed_offset: int = 0) -> list[int]:
    """6D-FPS wide-baseline Pass 0 + deterministic per-pass random permutation on Pass 1+."""

    m = len(cam_structs)
    if m <= 1:
        return [0] * total_steps

    centers = torch.tensor(
        [[float(c.center[0]), float(c.center[1]), float(c.center[2])] for c in cam_structs],
        dtype=torch.float32,
    )
    dirs = torch.tensor(
        [[float(c.R[8]), float(c.R[9]), float(c.R[10])] for c in cam_structs],
        dtype=torch.float32,
    )
    dirs = F.normalize(dirs, dim=1)
    diam = float((centers.amax(dim=0) - centers.amin(dim=0)).norm().clamp_min(1e-5).item())
    c_norm = centers / diam

    dist_pos = torch.cdist(c_norm, c_norm, p=2.0).square()
    dist_ang = (1.0 - (dirs @ dirs.T).clamp(-1.0, 1.0)).square()
    dist6d = dist_pos + 0.35 * dist_ang

    med = c_norm.median(dim=0).values
    start = int(((c_norm - med).square().sum(dim=1).argmin().item() + seed_offset) % m)

    order: list[int] = [start]
    min_d = dist6d[start].clone()
    min_d[start] = -1.0
    for _ in range(m - 1):
        nxt = int(min_d.argmax().item())
        order.append(nxt)
        min_d = torch.minimum(min_d, dist6d[nxt])
        min_d[nxt] = -1.0

    # Pass 0 traverses greedy 6D-FPS wide baselines; Pass 1+ shuffles deterministically to avoid periodic limit cycles.
    seq: list[int] = []
    pass_idx = 0
    while len(seq) < total_steps:
        if pass_idx == 0:
            seq.extend(order)
        else:
            p = order[:]
            random.Random(20261211 + seed_offset * 97 + pass_idx * 1009).shuffle(p)
            if seq and p[0] == seq[-1] and len(p) > 1:
                p[0], p[-1] = p[-1], p[0]
            seq.extend(p)
        pass_idx += 1
    return seq[:total_steps]


def stream_indices(order, len_cams, z, seed=0):
    """A shuffled pixel phase per visit. Each camera advances independently."""
    rng = random.Random(1926627 + seed)
    perm = list(range(z * z))
    rng.shuffle(perm)
    init = [rng.randrange(z * z) for _ in range(len_cams)]
    calls = [0] * len_cams
    for i in order:
        idx = perm[(calls[i] + init[i]) % (z * z)]
        calls[i] += 1
        yield i, idx % z, idx // z

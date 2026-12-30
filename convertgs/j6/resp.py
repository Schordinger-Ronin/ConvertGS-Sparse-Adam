"""Camera and model packing shared between J6 and R69.

Cam/Par match geom.h and measure.cu byte for byte. A job covers up to 512
pixels of one splat; the queue grows independently of the retained point count.
"""

import os
import ctypes as ct
import numpy as np
import torch
from torch.nn import functional as nnf


def quat_to_rotmat(quats: torch.Tensor) -> torch.Tensor:
    q = nnf.normalize(quats, dim=-1, eps=1e-8)
    r, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - r * z),
            2 * (x * z + r * y),
            2 * (x * y + r * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - r * x),
            2 * (x * z - r * y),
            2 * (y * z + r * x),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    ).reshape(-1, 3, 3)


def pose(c):
    r = np.asarray(c["c2w"], np.float32)[:3, :].copy()
    rot = (r[:, :3] * np.array([1, -1, -1], dtype=np.float32)).T
    v = np.c_[rot, -rot @ r[:, 3]]
    out = np.zeros(19, np.float32)
    out[:12] = v.ravel()
    out[12:15] = r[:, 3]
    K = np.asarray(c["intrinsics"])
    out[15:17] = K[0, 0], K[1, 1]
    out.view(np.int32)[17:] = c["width"], c["height"]
    if not np.allclose(K[:2, 2], [c["width"] / 2, c["height"] / 2]):
        raise ValueError("WSR requires centered intrinsics")
    return out


P, I, F = ct.c_void_p, ct.c_int, ct.c_float


class Cam(ct.Structure):
    _fields_ = [
        ("R", F * 12),
        ("center", F * 3),
        ("fx", F),
        ("fy", F),
        ("w", I),
        ("h", I),
    ]


class Par(ct.Structure):
    _fields_ = [
        (k, F) for k in ["sigma", "bg", "edge", "robust", "curvature", "exposure"]
    ]


def pcams(cams):
    return [Cam.from_buffer_copy(pose(c)) for c in cams]


def pack(g):
    x = g["means"]
    n = len(x)
    L = quat_to_rotmat(g["quats"]).transpose(1, 2) * g["scales"].exp().unsqueeze(-1)
    geo = torch.cat([x, L.reshape(n, 9), g["opacities"].sigmoid()], 1).contiguous()
    sh = torch.cat(
        [torch.cat([g["features_dc"], g["features_rest"]], 1), g["weight_sh"]], 2
    ).contiguous()
    assert (
        geo.shape == (n, 13)
        and sh.shape == (n, 16, 4)
        and x.is_cuda
        and geo.dtype == sh.dtype == torch.float32
    )
    return geo, sh


class Workspace:
    def __init__(self, n, cams, cap=0):
        self.n = n
        self.cap = max(n * 4, cap, int(os.environ.get("WSR_QUEUE_RESERVE", "16000000")))
        if not 1 <= self.cap < 2**31:
            raise ValueError("Invalid raster job queue size")
        k = max(c.w * c.h for c in cams)

        def alloc(*dims, dtype=torch.float32):
            return torch.empty(dims, device="cuda", dtype=dtype)

        self.items = alloc(n, 128, dtype=torch.uint8)
        self.jobs = alloc(self.cap, 2, dtype=torch.int32)
        self.count = alloc(2, dtype=torch.int32).zero_()
        self.img = alloc(k, 4)

    def data(self, g, edge=0.65, robust=0.25, curve=0.5):
        assert self.n == len(g["means"])
        self.geo, self.sh = pack(g)
        self.par = Par(
            float(g["sigma"]), float(g["weight_background"]), edge, robust, curve, 0.0
        )

    def check(self):
        num, err = self.count.tolist()
        if err or not 0 <= num <= self.cap:
            raise RuntimeError(
                f"WSR job capacity exceeded ({self.cap}). Increase WSR_QUEUE_RESERVE."
            )
        return num

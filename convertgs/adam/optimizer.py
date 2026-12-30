"""Deterministic camera and pixel schedules for visible-only WSR Adam.

Tensor storage is owned by PyTorch. The kernels borrow device pointers until
all queued operations on the current CUDA stream have completed.
"""

import ctypes as ct
import math
import os
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F

from ..j6.resp import Cam, I, P, Par, Workspace, pcams
from .sampling import resolve_lr, stream_indices, wide_baseline_fps_order

DEFAULT = (0.008, 0.003, 0.0015, 0.014, 0.004, 0.00055, 0.0016, 0.0016)


class Tune(ct.Structure):
    """Field order must match the C struct in sparse42.cuh."""

    _fields_ = [
        (key, ct.c_float)
        for key in [
            "xy",
            "scale",
            "rot",
            "opacity",
            "dc",
            "rest",
            "weight",
            "wrest",
            "l1",
            "l2",
            "ssim",
            "charb",
            "b1",
            "b2",
            "eps",
            "decay",
        ]
    ]


class Buffer(ct.Structure):
    _fields_ = [
        (key, P)
        for key in [
            "geo",
            "sh",
            "items",
            "jobs",
            "count",
            "raw",
            "state",
            "shstate",
            "units",
            "grad",
            "output",
            "shout",
        ]
    ]


def ptr(t):
    return None if t is None else t.data_ptr()


def rates(scale, decay=0.0):
    """Geometry, color SH and direction SH step sizes, then loss and Adam constants."""
    return Tune(*[scale * x for x in DEFAULT], 0.24, 1.0, 0.08, 0.003, 0.85, 0.977, 0.00012, decay)


def prefetch(ims):
    return [img.cuda(non_blocking=True) for img in ims]


def validate(g, cs, ims, k, stride, seed):
    """Check array dimensions before giving raw pointers to CUDA."""
    if type(k) is not int or k <= 0 or type(seed) is not int:
        raise ValueError("Expected positive integer steps and an integer seed")
    if type(stride) is not int or stride not in (1, 2, 3):
        raise ValueError("stride must be 1, 2 or 3")
    x = g["means"]
    n = len(x)
    if not x.is_cuda or not 2 <= n < 2**25:
        raise ValueError("Expected a CUDA WSR point set within 32-bit indexing limits")
    shapes = {
        "means": (n, 3),
        "scales": (n, 3),
        "quats": (n, 4),
        "opacities": (n, 1),
        "features_dc": (n, 1, 3),
        "features_rest": (n, 15, 3),
        "weight_sh": (n, 16, 1),
        "weight_background": (1,),
        "sigma": (1,),
    }
    for name, shape in shapes.items():
        t = g[name]
        if t.shape != shape or t.dtype != torch.float32 or t.device != x.device:
            raise ValueError(f"Expected {name} {shape} float32 on {x.device}")
    if not cs or len(ims) != len(cs):
        raise ValueError("Provide one training image for each training camera")
    for i, (c, img) in enumerate(zip(cs, ims, strict=True)):
        w, h = c["width"], c["height"]
        if min(w, h) < stride or 15 * w * h + 255 >= 2**31:
            raise ValueError(f"Camera {i} resolution is incompatible with the sampled CUDA grid")
        if tuple(c.get("background", (0, 0, 0))) != (0, 0, 0):
            raise ValueError("Only black backgrounds are supported")
        if img.shape != (3, h, w) or img.dtype != torch.float16 or not img.is_contiguous():
            raise ValueError(f"Expected contiguous half RGB [3,{h},{w}] for camera {i}")
        if img.device.type != "cpu" and img.device != x.device:
            raise ValueError("Images must be on CPU or the same GPU as the model")


@lru_cache(maxsize=1)
def kernel():
    path = Path(__file__).resolve().parent / "_build" / "tiles9.so"
    if not path.is_file():
        raise RuntimeError("Build first with python -m convertgs.adam.build")
    fn = ct.CDLL(str(path)).grid9
    fn.argtypes = [P, I, Cam, Par, Tune, Buffer] + [P] * 8 + [I] * 4
    fn.restype = I
    return fn


def unit(g):
    # Frozen reference units. Cap the largest axes at four times the sampled
    # median radius and adapt the weight step to each point's direction DC.
    mx = g["scales"].amax(dim=1).clamp(-12.0, 5.0).exp()
    cap = float(mx[:: max(1, len(mx) // 65536)].median().item()) * 4
    return torch.stack(
        [mx.clamp(max=cap), g["weight_sh"][:, 0, 0].abs().clamp(0.15, 15.0)], 1
    ).contiguous()


class State:
    """Fresh buffers for a single trajectory, including per-point Adam clocks."""

    def __init__(self, g, cams):
        self.g = g
        self.x = x = g["means"]
        self.n = n = len(x)
        self.v = pcams(cams)
        # The coefficient kernel indexes 16 jobs per queue slot. Reject
        # unsupported capacities before allocating the queue on the device.
        capacity = max(n * 4, int(os.environ.get("WSR_QUEUE_RESERVE", "16000000")))
        if capacity >= (2**31 - 4096 * 128) // 16:
            raise ValueError("Model or WSR_QUEUE_RESERVE too large for the 16-coefficient launch")
        self.w = w = Workspace(n, self.v)
        w.data(g)
        if not (0 < w.par.sigma < math.inf and 0 < w.par.bg < math.inf):
            raise ValueError("Expected a finite positive WSR depth scale and background weight")
        # Raw42 packs xyz, three log scales, opacity logit, counter and wxyz.
        # torch.cat gives the kernels private mutable copies, including w.sh.
        self.raw = torch.cat(
            [x, g["scales"], g["opacities"], x.new_zeros(n, 1), F.normalize(g["quats"], dim=1)], 1
        ).contiguous()
        self.sm = x.new_zeros(n, 24)
        self.cm = x.new_zeros(n, 16, 8)
        self.units = unit(g)
        self.grad = x.new_empty(n, 10)
        pixels = max(c.w * c.h for c in self.v)
        self.rgb = x.new_empty(pixels * 3)
        self.temp = x.new_empty(pixels * 15)
        self.part = x.new_empty(pixels * 9)
        w.error = x.new_empty(pixels, 4)
        self.compact = x.new_empty(pixels * 3, dtype=torch.float16)
        self.buf = Buffer(
            *map(
                ptr,
                [
                    w.geo,
                    w.sh,
                    w.items,
                    w.jobs,
                    w.count,
                    self.raw,
                    self.sm,
                    self.cm,
                    self.units,
                    self.grad,
                    None,
                    None,
                ],
            )
        )
        self.stream = torch.cuda.current_stream().cuda_stream

    def get(self):
        # Detach slices from the larger packed buffers so subsequent budget
        # attempts release all temporary state. Scene globals stay unchanged.
        a, sh = self.raw, self.w.sh
        return dict(
            self.g,
            means=a[:, :3].clone().contiguous(),
            scales=a[:, 3:6].clone().contiguous(),
            opacities=a[:, 6:7].clone().contiguous(),
            quats=F.normalize(a[:, 8:12], dim=1).contiguous(),
            features_dc=sh[:, :1, :3].clone().contiguous(),
            features_rest=sh[:, 1:, :3].clone().contiguous(),
            weight_sh=sh[:, :, 3:4].clone().contiguous(),
        )


@torch.no_grad()
def evolve(g, cs, ims, k, stride=2, seed=0):
    """Return a new raw WSR dictionary after k training-camera visits.

    Use CPU pinned float16 CHW photos for the matched-time protocol. Uploads,
    optimizer initialization and scheduling are part of this call. The caller
    is responsible for synchronizing at both ends of a timing interval.
    """
    validate(g, cs, ims, k, stride, seed)
    with torch.cuda.device(g["means"].device), torch.autocast("cuda", enabled=False):
        run = kernel()
        state = State(g, cs)
        w = state.w
        # Unit gains for all groups. The pure Adam baseline has no learned controller.
        gain = state.x.new_ones(state.n, 10)
        order = wide_baseline_fps_order(state.v, k, seed_offset=seed)
        base = resolve_lr(len(cs))
        images = prefetch(ims)
        visits = stream_indices(order, len(cs), stride, seed)
        for j, (i, u, v) in enumerate(visits):
            frac = j / max(1, k - 1)
            scale = 0.16 + 0.84 * (0.5 * (1 + math.cos(math.pi * frac)))
            tune = rates(base * scale, decay=frac)
            rc = run(
                state.stream,
                state.n,
                state.v[i],
                w.par,
                tune,
                state.buf,
                ptr(w.img),
                ptr(images[i]),
                ptr(state.rgb),
                ptr(state.temp),
                ptr(state.part),
                ptr(w.error),
                ptr(gain),
                ptr(state.compact),
                w.cap,
                stride,
                u,
                v,
            )
            if rc:
                raise RuntimeError(f"WSR CUDA error {rc} on step {j + 1}")
        w.check()
        return state.get()

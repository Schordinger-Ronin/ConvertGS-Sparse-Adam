"""Port of the ConvertGS Wide baseline with constant gains.

Each camera visit issues the original WSR scatter followed by a full-image
adjoint and two visible-only Adam updates. Both CUDA entry points are compiled
into wide.so, so neither the Stage 1 teacher nor the sampled optimizer needs to
be built in order to run this control on an existing WSR model.
"""

import ctypes as ct
from functools import lru_cache
import math
from pathlib import Path

import torch

from ..adam.optimizer import Buffer, State, Tune, prefetch, ptr, rates, validate
from ..adam.sampling import resolve_lr, wide_baseline_fps_order
from ..j6.resp import Cam, I, P, Par


@lru_cache(maxsize=1)
def kernel():
    path = Path(__file__).resolve().parent / "_build" / "wide.so"
    if not path.is_file():
        raise RuntimeError("Build first with python -m convertgs.full.build")
    lib = ct.CDLL(str(path))
    lib.measure.argtypes = [P, I, I, Cam, Par, P, P, P, P, P, I, P, P, P]
    lib.measure.restype = I
    lib.modulated_step75.argtypes = [P, I, Cam, Par, Tune, Buffer] + [P] * 7
    lib.modulated_step75.restype = I
    return lib


@torch.no_grad()
def evolve(g, cs, ims, k, seed=0):
    """Use training views only. Time from before this call until CUDA synchronizes."""
    validate(g, cs, ims, k, stride=1, seed=seed)
    with torch.cuda.device(g["means"].device), torch.autocast("cuda", enabled=False):
        lib = kernel()
        # The recorded full-image control uploaded all targets once per run.
        images = prefetch(ims)
        state = State(g, cs)
        w = state.w
        gain = state.x.new_ones(state.n, 10)
        order = wide_baseline_fps_order(state.v, k, seed_offset=seed)
        base = resolve_lr(len(cs))
        for j, i in enumerate(order):
            scale = 0.16 + 0.84 * 0.5 * (1.0 + math.cos(math.pi * j / max(1, k - 1)))
            tune = rates(base * scale)
            c = state.v[i]
            # Mode zero accumulates weighted RGB and the denominator without
            # auxiliary statistics. The subsequent kernel normalizes the image.
            rc = lib.measure(
                state.stream,
                0,
                state.n,
                c,
                w.par,
                ptr(w.geo),
                ptr(w.sh),
                ptr(w.items),
                ptr(w.jobs),
                ptr(w.count),
                w.cap,
                ptr(w.img),
                None,
                None,
            )
            if rc:
                raise RuntimeError(f"Full-image WSR render error {rc} on step {j + 1}")
            rc = lib.modulated_step75(
                state.stream,
                state.n,
                c,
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
            )
            if rc:
                raise RuntimeError(f"Full-image WSR update error {rc} on step {j + 1}")
        w.check()
        return state.get()

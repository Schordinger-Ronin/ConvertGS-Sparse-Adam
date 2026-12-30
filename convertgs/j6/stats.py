"""WSR sweeps and leave-one-out sensitivity using a shared GPU work queue."""

import ctypes as ct
import torch
from pathlib import Path
from .resp import Workspace, pcams, Cam, Par, P, I

try:
    lib = ct.CDLL(str(Path(__file__).parent / "_build" / "native20.so"))
except OSError as exc:
    raise RuntimeError(
        "Cannot load J6 CUDA sweeps. Run python -m convertgs.j6.build"
    ) from exc
lib.measure.argtypes = [P, I, I, Cam, Par, P, P, P, P, P, I, P, P, P]
lib.measure.restype = I


class Sweep:
    def __init__(self, g, vs):
        self.v = pcams(vs)
        self.n = n = len(g["means"])
        self.x = x = g["means"]
        assert all(
            tuple(c.get("background", (0.0, 0.0, 0.0))) == (0.0, 0.0, 0.0) for c in vs
        )
        if "weight_sh" not in g:
            w = x.new_zeros(n, 16, 1)
            w[:, 0] = 1.0 / 0.28209479177387814
            g = dict(g, weight_sh=w)
        self.w = Workspace(n, self.v)
        self.w.data(g)

    def run(self, j, mode, dst=None, y=None):
        c = self.v[j]
        w = self.w
        if y is not None:
            y = y.to(device="cuda", dtype=torch.float16, non_blocking=True).contiguous()
            assert y.shape == (3, c.h, c.w)
        assert mode < 3 or y is not None
        if dst is not None:
            assert (
                dst.numel() == self.n * [0, 1, 3, 4, 14][mode]
                and dst.dtype == torch.float32
                and dst.is_contiguous()
                and dst.is_cuda
            )
        else:
            assert mode == 0
        ptr = lambda a: a.data_ptr() if a is not None else None
        rc = lib.measure(
            torch.cuda.current_stream().cuda_stream,
            mode,
            self.n,
            c,
            w.par,
            ptr(w.geo),
            ptr(w.sh),
            ptr(w.items),
            ptr(w.jobs),
            ptr(w.count),
            w.cap,
            ptr(w.img),
            ptr(y),
            ptr(dst),
        )
        if rc:
            raise RuntimeError(str(rc))
        return w.img[: c.h * c.w].reshape(c.h, c.w, 4)

    def check(self):
        self.w.check()


def deletion(g, vs, targets=None):
    """Column 1 contains the exact isolated raw RGB mean-square change."""
    w = Sweep(g, vs)
    x = w.x
    out = x.new_zeros(w.n, 3)
    for W, H in sorted({(c.w, c.h) for c in w.v}):
        rec = x.new_zeros(w.n, 3)
        for j, c in enumerate(w.v):
            if c.w == W and c.h == H:
                w.run(j, 2, rec, None if targets is None else targets[j])
        w.check()
        out.add_(rec, alpha=1.0 / (3 * len(vs) * W * H))
    assert torch.isfinite(out).all() and bool((out[:, 1] >= 0).all())
    return out

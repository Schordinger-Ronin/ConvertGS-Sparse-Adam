"""Four J6 calibration sweeps, with the same predictor shared by R69.

The local model spans 12 color terms, a common gain, log scale, three local
displacements and three directional-weight corrections. Rotation is fixed.
"""

from pathlib import Path
import ctypes as ct
import numpy as np
import torch
from . import motion_acc as base
from . import angle_cuda as gpu
from . import angle_solver as solve
from .motion_solve import mul
from .stats import Sweep, Cam, P, I, lib

C0 = 0.28209479177387814
C1 = 0.4886025119029199
window = ct.CDLL(str(Path(__file__).parent / "_build" / "window.so"))
window.lift.argtypes = [P, I, I, P, P, ct.c_float, ct.c_float, I, P, P, P]
window.lift.restype = I


def window_lift(rgb, gt, alpha, robust, local):
    """Two 11x11 separable window reductions and their adjoint on the active stream."""
    _, height, width = rgb.shape
    if not (
        rgb.shape == gt.shape == (3, height, width)
        and rgb.is_cuda
        and rgb.device == gt.device
        and rgb.is_contiguous()
        and gt.is_contiguous()
        and rgb.dtype == gt.dtype == torch.float32
        and 0 < height * width < 2**27
    ):
        raise ValueError("Expected matching float32 CUDA RGB tensors in CHW format")
    scratch = rgb.new_empty((2, height, width, 4))
    residual = rgb.new_empty((height, width, 4))
    curvature = rgb.new_empty((height, width))
    rc = window.lift(
        torch.cuda.current_stream().cuda_stream,
        width,
        height,
        rgb.data_ptr(),
        gt.data_ptr(),
        alpha,
        robust,
        local,
        scratch.data_ptr(),
        residual.data_ptr(),
        curvature.data_ptr(),
    )
    if rc:
        raise RuntimeError(f"Local contrast CUDA error {rc}")
    return residual, curvature


lib.collect20.argtypes = [P, Cam, P, P, P, P, P, P, P, ct.c_float, ct.c_float, P, P]
lib.collect20.restype = I


def controls(cs, x):
    return torch.as_tensor(
        np.stack([np.asarray(c["c2w"])[:3, 3] for c in cs]),
        device=x.device,
        dtype=x.dtype,
    ).contiguous()


def sample(w, j, axes, y, alpha=5.0, mix=0.75):
    cc = w.v[j]
    state = w.w
    p = w.run(j, 0)
    wb = state.par.bg
    rgb = (p[:, :, :3] / (p[:, :, 3:] + wb)).permute(2, 0, 1).contiguous()
    gt = y.to(device="cuda", dtype=torch.float32, non_blocking=True).contiguous()
    assert gt.shape == rgb.shape == (3, cc.h, cc.w)
    grad, h = window_lift(rgb, gt, alpha, 0.30, True)
    m = w.x.new_zeros(w.n)
    data = w.x.new_zeros(w.n, 39)
    assert axes.is_contiguous() and axes.shape == (w.n, 3, 3)
    code = lib.collect20(
        torch.cuda.current_stream().cuda_stream,
        cc,
        state.items.data_ptr(),
        state.jobs.data_ptr(),
        state.count.data_ptr(),
        state.img.data_ptr(),
        grad.data_ptr(),
        h.data_ptr(),
        axes.data_ptr(),
        wb,
        mix,
        m.data_ptr(),
        data.data_ptr(),
    )
    if code:
        raise RuntimeError(str(code))
    return m, data


@torch.no_grad()
def analytic20(g, cs, ys, steps, alpha=5.0, mix=0.75, observe=None):
    mode = "product"
    level = "medium"
    assert mode in ("boost", "tangent", "product", "null")
    assert len(cs) == len(ys) > 0
    assert not torch.backends.cuda.matmul.allow_tf32
    cfg = solve.CONF
    x = g["means"]
    ctr = torch.as_tensor(
        np.stack([np.asarray(c["c2w"])[:3, 3] for c in cs]),
        device=x.device,
        dtype=x.dtype,
    ).contiguous()
    axes = base.frames(g)
    z = g
    memo = None
    offset = x.new_zeros(len(x), 5)
    rows = []
    for idx in range(steps):
        acc = base.blank(x)
        ext = x.new_zeros(60, len(x))
        weight, scale = gpu.coeff(z["weight_sh"], mode)
        w = Sweep(z, cs)
        for j in range(len(cs)):
            m, u = sample(w, j, axes, ys[j], alpha, mix)
            base.add(acc, z["means"], m, u, ctr[j])
            gpu.add(ext, z["means"], m, u, ctr[j], weight, scale)
        w.check()
        del w, m, u
        blocks = []
        for start in range(0, len(x), 131072):
            sl = slice(start, start + 131072)
            old = tuple(p[sl] for p in memo) if memo is not None else None
            system = solve.assemble(base.unpack(acc[:, sl]), gpu.expand(ext[:, sl]))
            blocks.append(solve.update(system, solve.REG[level], old, offset[sl]))
            del system
        q, h, step, ok = [torch.cat(a) for a in zip(*blocks)]
        del acc, ext, blocks
        memo = q, h, step
        s = 1.0 + q[:, 0]
        shift = (h / s[:, None]).view(-1, 4, 3)
        dr = q[:, 1:] / s[:, None]
        rad = dr[:, 0]
        a = dr[:, 4:]
        norm = a.norm(dim=1)
        offset = offset + torch.cat([dr[:, :4], norm[:, None]], 1)
        # Projected area scales quadratically in radius. Remove this factor
        # from the directional gain so the gain tracks total integrated mass.
        gain = s * torch.exp(-2.0 * rad)
        mv = dr[:, 1:4].norm(dim=1)
        rot = gpu.transport(weight, a, mode)
        diff = (rot - z["weight_sh"]).flatten(1).norm(dim=1) / z["weight_sh"].flatten(
            1
        ).norm(dim=1).clamp_min(1.0e-7)
        rows.append(
            torch.stack(
                [
                    (~ok).float().sum(),
                    q[:, 0].abs().max(),
                    shift[:, :1].abs().max(),
                    shift[:, 1:].abs().max(),
                    offset[:, 0].abs().max(),
                    rad.abs().max(),
                    mv.max(),
                    offset[:, 1:4].norm(dim=1).max(),
                    norm.mean(),
                    norm.max(),
                    offset[:, 4].max(),
                    diff.mean(),
                    diff.max(),
                    (norm > 1e-5).float().mean(),
                    (~torch.isfinite(rot)).float().sum(),
                ]
            )
        )
        rest = z["features_rest"].clone()
        rest[:, :3] += shift[:, 1:] / C1
        z = {
            **z,
            "scales": (g["scales"] + offset[:, 0:1]).contiguous(),
            "means": (x + mul(axes, offset[:, 1:4])).contiguous(),
            "features_rest": rest.contiguous(),
            "features_dc": (z["features_dc"] + shift[:, :1] / C0).contiguous(),
            "weight_sh": (rot * gain[:, None, None]).contiguous(),
        }
        del weight, scale, rot
        if observe is not None:
            observe(idx + 1, z)
    data = torch.stack(rows).tolist()
    for row in data:
        (
            status,
            amp,
            dc,
            sh1,
            r,
            step,
            move,
            dis,
            avg,
            peak,
            total,
            err,
            errmax,
            fraction,
            bad,
        ) = row
        assert (
            status == bad == 0 and amp <= 0.60001 and dc <= 0.29001 and sh1 <= 0.14001
        ), row
        assert (
            r <= 0.35001
            and step <= 0.21001
            and move <= cfg[1] + 1e-5
            and dis <= 1.00001
        ), row
        assert (
            peak <= solve.REG[level][1] + 1e-5
            and total <= 1.20001
            and np.isfinite(row).all()
        ), row
    return z

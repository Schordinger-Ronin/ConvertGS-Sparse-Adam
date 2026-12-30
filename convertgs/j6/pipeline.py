"""J6 conversion from a trained SH3 alpha-composited model to compact WSR.

Only training cameras enter this module. The point count can decrease once,
after directional fitting. No optimizer state or test photos are needed.
"""

from concurrent.futures import ThreadPoolExecutor
import torch

from ..io import load_image
from . import visibility as vis
from .dynamic_refine import analytic20
from .ordered import render_alpha
from .stats import Sweep, deletion


def _fit_and_prune(src, cameras, fit_ids, score_ids, budget):
    """Match per-camera mass before ranking points by WSR removal error."""
    n = len(src["means"])
    score_views = [cameras[i] for i in score_ids]
    fit_views = [cameras[i] for i in fit_ids]
    initial = vis.global_fit(src, score_views, cameras)
    # The two FPS subsets are nested. Keep the mass tables in CPU RAM so
    # the full 16-dimensional GPU solves can run in 32,768-point chunks.
    row_of = {idx: row for row, idx in enumerate(fit_ids)}
    score_rows = [row_of[idx] for idx in score_ids]
    teacher = {}
    ordered = torch.empty((len(fit_ids), n), dtype=torch.float32, device="cpu")
    unit = torch.empty_like(ordered)
    for row, idx in enumerate(fit_ids):
        rgb, mass = render_alpha(src, cameras[idx])
        ordered[row].copy_(mass * 1e6, non_blocking=True)
        if idx in score_ids:
            teacher[idx] = rgb.clamp(0, 1).half().contiguous()
    del rgb, mass
    sweep = Sweep(initial, fit_views)
    buf = src["means"].new_empty(n)
    for row, cam in enumerate(fit_views):
        sweep.run(row, 1, buf.zero_())
        per_million = 1e6 / (cam["width"] * cam["height"])
        unit[row].copy_(buf * per_million, non_blocking=True)
    sweep.check()
    torch.cuda.synchronize(src["means"].device)
    del sweep, buf
    fitted, _ = vis.fit(initial, fit_views, ordered, unit)
    del unit
    if n > budget:
        # Rank by the change to normalized RGB when the point leaves BOTH
        # numerator and denominator. Keep the source ordering in the PLY.
        score = deletion(fitted, score_views)[:, 1].contiguous()
        ids = torch.topk(score, budget, sorted=False).indices.sort().values
        model = vis.crop(fitted, ids)
        index = ids.cpu()
        retained = torch.stack(
            [ordered[row].index_select(0, index) for row in score_rows]
        )
        del score, ids
    else:
        model = fitted
        retained = ordered[score_rows]
    del fitted, ordered
    # Re-balance directional mass and opacity before moving any centers.
    return vis.scale_cal(model, score_views, retained), [teacher[i] for i in score_ids]


def _photo(cam):
    return load_image(cam).to(dtype=torch.float16).contiguous().pin_memory()


@torch.no_grad()
def convert(src, cameras, budget=1_000_000):
    cameras = list(cameras)
    n = len(src["means"])
    if not cameras or n < 2 or not isinstance(budget, int) or budget < 2:
        raise ValueError(
            "Need training cameras, at least two Gaussians and a budget >= 2"
        )
    shapes = dict(
        means=(n, 3),
        quats=(n, 4),
        scales=(n, 3),
        features_dc=(n, 1, 3),
        features_rest=(n, 15, 3),
        opacities=(n, 1),
    )
    dev = src["means"].device
    if dev.type != "cuda" or set(src) != set(shapes):
        raise ValueError("J6 requires an ordered SH3 model with six CUDA tensor fields")
    for key, shape in shapes.items():
        tensor = src[key]
        if (
            tensor.shape != shape
            or tensor.dtype != torch.float32
            or tensor.device != dev
        ):
            raise ValueError(f"Expected float32 {key} {shape} on {dev}")
    if any(
        tuple(c.get("background", (0.0, 0.0, 0.0))) != (0.0, 0.0, 0.0) for c in cameras
    ):
        raise ValueError("J6 uses a black background")
    # Use independent caps, never repeat cameras to pad a small dataset.
    fit_ids = vis.select_6d_fps_cameras(cameras, 60)
    score_ids = vis.select_6d_fps_cameras(cameras, 36)
    teachers = set(score_ids)
    real_ids = [k for k in vis.select_6d_fps_cameras(cameras, 144) if k not in teachers]
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.cuda.device(dev), torch.autocast("cuda", enabled=False):
            model, targets = _fit_and_prune(src, cameras, fit_ids, score_ids, budget)
            # Only the additional poses use real photographs. When <=36
            # cameras exist, calibration uses ordered teacher images alone.
            if real_ids:
                with ThreadPoolExecutor(max_workers=min(8, len(real_ids))) as pool:
                    targets.extend(pool.map(_photo, [cameras[i] for i in real_ids]))
            selected = [cameras[i] for i in score_ids + real_ids]
            out = analytic20(model, selected, targets, steps=4)
            if not torch.stack([torch.isfinite(t).all() for t in out.values()]).all():
                raise FloatingPointError("J6 produced non-finite parameters")
            return out
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32

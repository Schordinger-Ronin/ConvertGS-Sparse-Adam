"""Depth-sorted teacher. Only its RGB and accumulated visibility leave this module."""

from functools import lru_cache
import importlib.util
from pathlib import Path
import torch
from torch.nn import functional as F


@lru_cache(maxsize=1)
def _native():
    name = "convertgs_j6_alpha"
    file = Path(__file__).resolve().parent / "_build" / (name + ".so")
    if not file.is_file():
        raise RuntimeError(
            "J6 CUDA extensions missing. Run python -m convertgs.j6.build"
        )
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _camera(c2w, intrinsics, width, height, device):
    """Return the transposed world-to-camera and world-to-clip matrices expected by CUDA."""
    if width < 1 or height < 1:
        raise ValueError("Image width and height must be positive")
    K = torch.as_tensor(intrinsics, dtype=torch.float32, device="cpu")
    if K.shape != (3, 3) or not torch.isfinite(K).all():
        raise ValueError("Expected finite 3x3 pinhole intrinsics")
    fx, fy = float(K[0, 0]), float(K[1, 1])
    if fx <= 0 or fy <= 0 or abs(float(K[0, 1])) > 1e-6 or abs(float(K[1, 0])) > 1e-6:
        raise ValueError("WSR CUDA requires positive focal lengths with zero skew")
    pose = torch.as_tensor(c2w, device=device, dtype=torch.float32)
    if pose.shape != (4, 4):
        raise ValueError("Expected a Blender camera-to-world matrix of shape [4,4]")
    rotation = (pose[:3, :3] * pose.new_tensor([1.0, -1.0, -1.0])).T
    center = pose[:3, 3].contiguous()
    view = torch.eye(4, dtype=torch.float32, device=device)
    view[:3, :3] = rotation
    view[:3, 3] = -(rotation @ center)
    near, far = 0.01, 100.0
    projection = pose.new_zeros(4, 4)
    projection[0, 0] = 2 * fx / width
    projection[1, 1] = 2 * fy / height
    projection[0, 2] = 2 * float(K[0, 2]) / width - 1
    projection[1, 2] = 2 * float(K[1, 2]) / height - 1
    projection[2, 2] = far / (far - near)
    projection[2, 3] = -(far * near) / (far - near)
    projection[3, 2] = 1
    return (
        center,
        view.T.contiguous(),
        (projection @ view).T.contiguous(),
        width / (2 * fx),
        height / (2 * fy),
    )


def _field(camera, name):
    return camera[name] if isinstance(camera, dict) else getattr(camera, name)


def _inputs(gs, camera):
    means = gs["means"].detach().float().contiguous()
    if means.device.type != "cuda":
        raise ValueError("Scoring needs CUDA Gaussian tensors")
    w, h = int(_field(camera, "width")), int(_field(camera, "height"))
    # Match render_wsr's explicit fp32 geometry even if a caller uses AMP.
    with torch.autocast("cuda", enabled=False):
        center, view, projection, tanx, tany = _camera(
            _field(camera, "c2w"), _field(camera, "intrinsics"), w, h, means.device
        )
    sh = (
        torch.cat((gs["features_dc"], gs["features_rest"]), dim=1)
        .detach()
        .float()
        .contiguous()
    )
    if sh.shape != (len(means), 16, 3):
        raise ValueError("Expected degree-3 color SH")
    return dict(
        means=means,
        center=center,
        view=view,
        projection=projection,
        tanx=tanx,
        tany=tany,
        width=w,
        height=h,
        sh=sh,
        scales=gs["scales"].detach().float().exp().contiguous(),
        quats=F.normalize(gs["quats"].detach().float(), dim=-1).contiguous(),
    )


def render_alpha(gs, camera, background=None):
    """Return RGB and each point's accepted alpha times transmittance per pixel."""
    p = _inputs(gs, camera)
    opacity = gs["opacities"].detach().float().sigmoid().contiguous()
    empty = p["means"].new_empty(0)
    bg = p["means"].new_tensor(
        background if background is not None else [0.0, 0.0, 0.0]
    )
    mode = 3 if background is not None else 0  # white-background probe needs RGB only
    image, _, scores = _native().forward(
        bg,
        p["means"],
        empty,
        opacity,
        p["scales"],
        p["quats"],
        p["view"],
        p["projection"],
        p["tanx"],
        p["tany"],
        p["height"],
        p["width"],
        p["sh"],
        p["center"],
        mode,
        empty,
        empty,
        empty,
        0.0,
    )
    return image, scores / (p["width"] * p["height"])

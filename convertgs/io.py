"""Raw Graphdeco/WSR parameters, without opacity sigmoid or scale exponentiation."""
from pathlib import Path
import math
import os
import tempfile

import numpy as np
import torch
from PIL import Image
from plyfile import PlyData, PlyElement


def _series(prefix, size):
    return [f"{prefix}_{i}" for i in range(size)]


XYZ = ["x", "y", "z"]
DC = _series("f_dc", 3)
REST = _series("f_rest", 45)
SCALE = _series("scale", 3)
ROT = _series("rot", 4)
DIRECTION = ["f_do_0", *_series("f_ro", 15)]
FIELDS = [*XYZ, "nx", "ny", "nz", *DC, *REST, "opacity", *DIRECTION, *SCALE, *ROT, "info"]


def load_image(camera):
    """Training RGB on CPU, CHW. Composite transparency before resampling."""
    with Image.open(camera["image_path"]) as im:
        if im.size != tuple(camera.get("native_size", im.size)):
            raise ValueError(f"Image dimensions changed: {camera['name']}")
        if "A" in im.getbands() or "transparency" in im.info:
            rgba = im.convert("RGBA")
            rgb = Image.new("RGB", rgba.size, (0, 0, 0))
            rgb.paste(rgba, mask=rgba.getchannel("A"))
        else:
            rgb = im.convert("RGB")
        size = (camera["width"], camera["height"])
        if rgb.size != size:
            rgb = rgb.resize(size, Image.Resampling.BICUBIC)
        array = np.array(rgb, dtype=np.uint8, copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).contiguous().float().div_(255)


def load_ply(path, device="cpu"):
    """Auto-detect 3DGS (SH 0..3) or LiYukeee WSR (SH3) by property name.

    Plain XYZ/RGB clouds lack the learned covariance, opacity and radiance.
    Reject incomplete WSR data instead of silently resetting its visibility.
    """
    data = PlyData.read(str(path))
    if "vertex" not in data:
        raise ValueError("Missing PLY vertex element")
    vertex = data["vertex"].data
    n = len(vertex)
    names = set(vertex.dtype.names)
    wsr = bool(names.intersection(DIRECTION + ["info"]))
    required = {*XYZ, *DC, *SCALE, *ROT, "opacity"}
    if wsr:
        required.update([*DIRECTION, *REST, "info"])
    if required - names:
        raise ValueError("Expected a Gaussian PLY, missing " + ", ".join(sorted(required - names)))
    if n < 2:
        raise ValueError("Need at least two points to store both WSR globals")
    rest = {k for k in names if k.startswith("f_rest_")}
    if len(rest) not in (0, 9, 24, 45) or rest != set(REST[:len(rest)]):
        raise ValueError("Expected contiguous RGB SH coefficients of degree 0, 1, 2 or 3")
    if any(k.startswith(("f_do_", "f_ro_", "scale_", "rot_", "f_dc_"))
           and k not in FIELDS for k in names):
        raise ValueError("Unsupported Gaussian property layout")

    def values(fields):
        a = np.stack([vertex[k] for k in fields], axis=1).astype(np.float32, copy=False)
        if a.shape != (n, len(fields)) or not np.isfinite(a).all():
            raise ValueError(f"Invalid/non-finite {fields[0]} property")
        return torch.from_numpy(a).to(device)

    # PLY stores RGB bands channel-major. The kernels use [point, SH, channel].
    if rest:
        bands = values(REST[:len(rest)]).reshape(n, 3, -1).transpose(1, 2).contiguous()
        if bands.size(1) < 15:
            bands = torch.nn.functional.pad(bands, (0, 0, 0, 15 - bands.size(1)))
    else:
        bands = torch.zeros((n, 15, 3), device=device, dtype=torch.float32)
    g = dict(means=values(XYZ), features_dc=values(DC).unsqueeze(1), features_rest=bands,
             opacities=values(["opacity"]), scales=values(SCALE), quats=values(ROT))
    if (g["quats"].norm(dim=1) == 0).any():
        raise ValueError("Invalid zero quaternion")
    if wsr:
        info = np.array(vertex["info"][:2], dtype=np.float32)
        if info.shape != (2,) or not np.isfinite(info).all() or (info <= 0).any():
            raise ValueError("Expected finite, positive w_B and sigma in info[0:2]")
        g.update(weight_sh=values(DIRECTION).unsqueeze(-1),
                 weight_background=torch.tensor(info[:1], device=device),
                 sigma=torch.tensor(info[1:], device=device))
    return g


def load_wsr_ply(path, device="cpu"):
    g = load_ply(path, device)
    if "weight_sh" not in g:
        raise ValueError(f"Expected a WSR PLY: {path}")
    return g


def initialize(g, sigma, background_weight=0.02):
    """PLY-only baseline. It has no camera information for visibility fitting."""
    if "weight_sh" in g:
        raise ValueError("Input already contains WSR weights")
    if not all(math.isfinite(v) and v > 0 for v in (sigma, background_weight)):
        raise ValueError("sigma and background weight must be finite and positive")
    weights = g["means"].new_zeros((len(g["means"]), 16, 1))
    # Only the DC component is active. Y_00 * sqrt(4 pi) equals one.
    weights[:, 0] = math.sqrt(4 * math.pi)
    return dict(g, weight_sh=weights, sigma=weights.new_tensor([sigma]),
                weight_background=weights.new_tensor([background_weight]))


def save_wsr_ply(path, g):
    """Write little-endian 79-float WSR. Never overwrite a model, even on races."""
    path = Path(path)
    n = len(g["means"])
    if n < 2:
        raise ValueError("Two rows are required for the global parameters")
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = np.zeros(n, dtype=[(k, "<f4") for k in FIELDS])

    def array(key, *shape):
        a = g[key].detach().to(device="cpu", dtype=torch.float32).numpy()
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"Invalid tensor {key}: {a.shape}, expected {shape}")
        return a

    def put(fields, a):
        for i, k in enumerate(fields):
            rows[k] = a[:, i]

    put(XYZ, array("means", n, 3))
    put(DC, array("features_dc", n, 1, 3)[:, 0])
    put(REST, array("features_rest", n, 15, 3).transpose(0, 2, 1).reshape(n, 45))
    put(["opacity"], array("opacities", n, 1))
    put(DIRECTION, array("weight_sh", n, 16, 1)[:, :, 0])
    put(SCALE, array("scales", n, 3))
    q = array("quats", n, 4)
    if (np.linalg.norm(q, axis=1) == 0).any():
        raise ValueError("Refusing to save zero quaternions")
    put(ROT, q)
    for i, key in enumerate(("weight_background", "sigma")):
        value = array(key, 1)[0]
        if value <= 0:
            raise ValueError(f"Invalid {key}")
        rows["info"][i] = value

    # Hard-link only after the complete temporary file is closed. The target
    # must be on the same filesystem, which is why the temp lives beside it.
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as f:
            temp = Path(f.name)
            PlyData([PlyElement.describe(rows, "vertex")], text=False, byte_order="<").write(f)
        os.link(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)

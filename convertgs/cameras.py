"""Load undistorted COLMAP cameras. Read image data only from the allowlist."""
import json
import os
from pathlib import Path
import struct

import numpy as np
from PIL import Image


def _read(file, layout):
    fmt = struct.Struct("<" + layout)
    block = file.read(fmt.size)
    if len(block) != fmt.size:
        raise ValueError("Truncated COLMAP record")
    return fmt.unpack(block)


def _binary(directory):
    intrinsics, poses = {}, []
    with (directory / "cameras.bin").open("rb") as f:
        for _ in range(_read(f, "Q")[0]):
            k, model, w, h = _read(f, "iiQQ")
            if model not in (0, 1):
                raise ValueError("Undistort cameras first. Expected SIMPLE_PINHOLE or PINHOLE")
            intrinsics[k] = (w, h, _read(f, "ddd" if model == 0 else "dddd"))
    with (directory / "images.bin").open("rb") as f:
        end = os.fstat(f.fileno()).st_size
        for _ in range(_read(f, "Q")[0]):
            _, *values, k = _read(f, "i7di")
            name = bytearray()
            while True:
                b = f.read(1)
                if b == b"\0":
                    break
                if not b or len(name) >= 65535:
                    raise ValueError("Invalid COLMAP image name")
                name += b
            # Skip 2D observations (two doubles and an int64 per observation).
            skip = 24 * _read(f, "Q")[0]
            if skip > end - f.tell():
                raise ValueError("Truncated COLMAP observations")
            f.seek(skip, os.SEEK_CUR)
            poses.append((name.decode("utf-8"), k, values))
    return intrinsics, poses


def _text(directory):
    intrinsics, poses = {}, []
    for line in (directory / "cameras.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        k, model, w, h, *params = line.split()
        if len(params) != {"SIMPLE_PINHOLE": 3, "PINHOLE": 4}.get(model):
            raise ValueError("Undistort cameras first. Expected SIMPLE_PINHOLE or PINHOLE")
        intrinsics[int(k)] = (int(w), int(h), list(map(float, params)))
    with (directory / "images.txt").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.strip().split(maxsplit=9)
            if len(fields) != 10:
                raise ValueError("Malformed COLMAP image record")
            poses.append((fields[9], int(fields[8]), list(map(float, fields[1:8]))))
            next(f, None)  # The second row may be empty.
    return intrinsics, poses


def _pose(values):
    q = np.array(values[:4], dtype=np.float64)
    if not np.isfinite(values).all() or np.linalg.norm(q) < 1e-12:
        raise ValueError("Invalid camera pose")
    w, x, y, z = q / np.linalg.norm(q)
    rot = np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*z*x + 2*w*y],
        [2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
        [2*z*x - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y],
    ])
    # COLMAP stores world-to-camera in OpenCV coordinates. Both kernels
    # consume a Blender camera-to-world matrix, looking along local -Z.
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = rot.T @ np.diag([1., -1., -1.])
    c2w[:3, 3] = -(rot.T @ np.asarray(values[4:]))
    return c2w


def _roles(poses, split, holdout):
    by_name = {name: (idx, vals) for name, idx, vals in poses}
    if not by_name or len(by_name) != len(poses):
        raise ValueError("Missing or duplicate COLMAP image names")
    if split is None:
        if holdout < 2:
            raise ValueError("holdout must be >= 2. Use split.json for a custom split")
        names = sorted(by_name, key=lambda k: (Path(k).name.split(".")[0], k))
        split = dict(train=[k for i, k in enumerate(names) if i % holdout], test=names[::holdout])
    elif not isinstance(split, dict):
        split = json.loads(Path(split).read_text(encoding="utf-8"))
    short = {}
    for name in by_name:
        short.setdefault(Path(name).name, []).append(name)
    seen, chosen = set(), []
    for key in ("train", "test", "query"):
        names = split.get(key, [])
        if not isinstance(names, list):
            raise ValueError(f"Expected a list for {key}")
        for name in names:
            if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError(f"Unsafe {key} filename")
            matches = [name] if name in by_name else short.get(name, [])
            if len(matches) != 1:
                raise ValueError(f"Missing or ambiguous COLMAP pose for {name}")
            canonical = matches[0]
            if canonical in seen:
                raise ValueError(f"Repeated image or overlapping split: {canonical}")
            seen.add(canonical)
            if key == "train":
                chosen.append((name, *by_name[canonical]))
    if not chosen:
        raise ValueError("No training views. Supply a valid split.json")
    return chosen


def load_cameras(scene, split=None, *, holdout=8, max_width=1600, image_dir="images"):
    """Return training cameras in allowlist order. Never load held-out pixels."""
    scene = Path(scene)
    for directory in (scene / "sparse/0", scene / "sparse"):
        if all((directory / f"{key}.bin").is_file() for key in ("images", "cameras")):
            intrinsics, poses = _binary(directory)
            break
        if all((directory / f"{key}.txt").is_file() for key in ("images", "cameras")):
            intrinsics, poses = _text(directory)
            break
    else:
        raise FileNotFoundError("Expected COLMAP cameras and images (.bin or .txt) under sparse/0 or sparse")
    if max_width < 1:
        raise ValueError("max_width must be positive")
    if split is None and (scene / "split.json").exists():
        split = scene / "split.json"
    train = _roles(poses, split, holdout)
    image_root = (scene / image_dir).resolve(strict=True)
    seen = set()
    cameras = []
    for name, idx, values in train:
        p = (image_root / name).resolve(strict=True)
        if not p.is_relative_to(image_root) or p in seen:
            raise ValueError(f"Invalid or aliased image path: {name}")
        seen.add(p)
        with Image.open(p) as im:
            iw, ih = im.size
        if idx not in intrinsics:
            raise ValueError(f"Missing intrinsic camera {idx}")
        cw, ch, params = intrinsics[idx]
        fx, fy = params[:2] if len(params) == 4 else (params[0], params[0])
        if min(iw, ih, cw, ch, fx, fy) <= 0 or not np.isfinite(params).all():
            raise ValueError(f"Invalid camera calibration: {name}")
        # Preserve the benchmark's two-stage float32 scaling and centered
        # projection. The reported numbers do not use the COLMAP offsets.
        K = np.array([[fx*iw/cw, 0, iw/2], [0, fy*ih/ch, ih/2], [0, 0, 1]], dtype=np.float32)
        scale = max(1., iw / max_width)
        w, h = max(1, int(iw/scale)), max(1, int(ih/scale))
        K[0] *= w / iw
        K[1] *= h / ih
        K[0, 2], K[1, 2] = w/2, h/2
        c2w = _pose(values)
        cameras.append(dict(name=name, image_path=str(p), native_size=(iw, ih),
                            c2w=c2w, center=c2w[:3, 3].copy(), intrinsics=K,
                            width=w, height=h, background=(0., 0., 0.),
                            gt_resample=Image.Resampling.BICUBIC))
    return cameras

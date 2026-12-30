"""ConvertGS sparse Adam. Accept a WSR PLY or run J6 on an ordered 3DGS PLY."""
import argparse
import json
import math
from pathlib import Path
import sys
import time


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="79-field WSR PLY or ordered Graphdeco PLY")
    p.add_argument("--scene", type=Path, required=True, help="COLMAP scene with images and sparse/0")
    p.add_argument("--output", type=Path, required=True, help="New WSR PLY path")
    p.add_argument("--split", type=Path, help="Training allowlist. Fall back to SCENE/split.json, then every 8th held out")
    p.add_argument("--images", default="images", help="Image subdirectory relative to scene")
    p.add_argument("--holdout", type=int, default=8)
    p.add_argument("--max-width", type=int, default=1600)
    p.add_argument("--budget", type=int, default=1_000_000, help="J6 upper bound, ordered inputs only")
    p.add_argument("--save-j6", type=Path, help="Optional intermediate WSR PLY for an ordered input")
    p.add_argument("--method", choices=("sparse", "full"), default="sparse")
    p.add_argument("--seed", type=int, default=0, help="Training-camera traversal and sample offsets")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--steps", type=int, help="Fixed update count, default 3584")
    mode.add_argument("--seconds", type=float, help="Target synchronized compute time, not a wall-clock cap")
    mode.add_argument("--match-r69", type=Path, help="Trusted ConvertGS-J6-R69 checkout for live time matching")
    p.add_argument("--repeat-three", action="store_true", help="Fixed steps only. Time three runs and export the last")
    args = p.parse_args(argv)
    args.report = args.output.with_suffix(".timing.json")
    if args.seconds is not None and not 0 < args.seconds < math.inf:
        p.error("--seconds must be finite and positive")
    if args.steps is not None and args.steps < 1:
        p.error("--steps must be positive")
    if args.seconds is None and args.match_r69 is None:
        args.steps = args.steps or 3584
    elif args.repeat_three:
        p.error("Matching already repeats each candidate three times")
    outputs = [args.output] + ([args.save_j6] if args.save_j6 else [])
    if (any(v.suffix.lower() != ".ply" for v in outputs)
            or len({v.resolve() for v in outputs}) != len(outputs)):
        p.error("Provide distinct .ply destinations")
    for path in outputs + [args.report]:
        if path.exists() or path.is_symlink() or path.resolve() == args.input.resolve():
            p.error(f"Refusing to overwrite {path}")
    return args


def run(args):
    # The wall clock includes imports, preparation, any search and the selected
    # PLY write. Each individual compute timer has CUDA synchronization at both ends.
    start = time.perf_counter()
    import torch
    from convertgs.io import load_ply, load_image, save_wsr_ply
    from convertgs.cameras import load_cameras
    from convertgs.bench import Runner, now, r69_time

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA PyTorch and an NVIDIA GPU are required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(20261211)
    report = dict(method=args.method, seed=args.seed, gpu=torch.cuda.get_device_name(),
                  torch_version=str(torch.__version__), pixel_stride=2 if args.method == "sparse" else 1)
    t = now()
    g = load_ply(args.input, "cuda")
    cameras = load_cameras(args.scene, args.split, holdout=args.holdout,
                           max_width=args.max_width, image_dir=args.images)
    report.update(input_points=len(g["means"]), feedback_views=len(cameras),
                  input_and_cameras_s=now() - t)
    print(f"Loaded {len(g['means']):,} Gaussians and {len(cameras)} training cameras", flush=True)
    if "weight_sh" not in g:
        from convertgs.j6 import convert
        t = now()
        print("Ordered PLY detected. Running J6 once", flush=True)
        g = convert(g, cameras, args.budget)
        report["j6_s"] = now() - t
        if args.save_j6:
            t = now()
            save_wsr_ply(args.save_j6, g)
            report["j6_export_s"] = now() - t
    elif args.save_j6:
        raise ValueError("WSR input already represents the refinement start. Omit --save-j6")

    t = now()
    images = [load_image(c).half().contiguous().pin_memory() for c in cameras]
    report["prepare_images_s"] = now() - t
    if args.method == "sparse":
        from convertgs.adam import evolve
    else:
        from convertgs.full import evolve

    def fresh(k):
        # Construct a fresh optimizer on g, including fresh Adam counters.
        return evolve(g, cameras, images, k, seed=args.seed)

    runner = Runner(g, fresh, args.method)
    if args.steps is not None:
        details, result = runner.fixed(args.steps, args.repeat_three)
    else:
        target = args.seconds
        if args.match_r69 is not None:
            print("Measuring frozen R69. Its predictions do not initialize Adam.", flush=True)
            report["r69"] = r69_time(args.match_r69, g, cameras, images)
            target = report["r69"]["seconds"]
        print(f"Target {target:.4f} s per run. Pilots and complete restarts cost extra.", flush=True)
        details, result = runner.matched(target)
        if not details["matched"]:
            print("WARNING: no run within 1%. Exporting the closest measured attempt.", flush=True)

    report.update(details)
    t = now()
    save_wsr_ply(args.output, result)
    report.update(export_s=now() - t, output_points=len(result["means"]),
                  total_wall_s=time.perf_counter() - start)
    with args.report.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    print(f"Selected {details['steps']} updates, compute {details['compute_s']:.4f} s, "
          f"total through PLY export {report['total_wall_s']:.3f} s")
    print(f"Model: {args.output}\nTiming log: {args.report}")
    return report


def main(argv=None):
    try:
        return run(arguments(argv))
    except (ValueError, OSError, FloatingPointError) as exc:
        sys.exit(f"ConvertGS: {exc}")


if __name__ == "__main__":
    main()

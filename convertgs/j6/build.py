"""Build in place with python -m convertgs.j6.build on the deployment GPU."""

import os
from pathlib import Path
import subprocess

import torch
from torch.utils.cpp_extension import CUDA_HOME, load


HERE = Path(__file__).resolve().parent


def main():
    if not CUDA_HOME or not torch.cuda.is_available():
        raise RuntimeError(
            "J6 requires CUDA PyTorch, an NVIDIA GPU and the CUDA toolkit (nvcc)."
        )
    build = HERE / "_build"
    build.mkdir(exist_ok=True)
    source = HERE / "alpha_score"
    glm = os.environ.get("GLM_INCLUDE_DIR")
    if glm and not (Path(glm) / "glm/glm.hpp").is_file():
        raise FileNotFoundError(
            "GLM_INCLUDE_DIR should point to a directory containing glm/glm.hpp"
        )
    major, minor = torch.cuda.get_device_capability()
    compiler = ["-ccbin", os.environ["CXX"]] if "CXX" in os.environ else []
    # The teacher uses ATen to allocate variable-length sorted tile queues.
    # Compile only for the selected GPU. Limit peak RAM on workstations.
    os.environ.setdefault("MAX_JOBS", "2")
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
    load(
        name="convertgs_j6_alpha",
        build_directory=str(build),
        sources=[
            str(source / name)
            for name in (
                "cuda_rasterizer/rasterizer_impl.cu",
                "cuda_rasterizer/forward.cu",
                "rasterize_points.cu",
                "ext.cpp",
            )
        ],
        extra_include_paths=[str(Path(glm).resolve())] if glm else [],
        extra_cuda_cflags=["-O3", *compiler],
        extra_cflags=["-O3"],
        verbose=True,
    )
    # Native WSR and the local-contrast reduction have a C ABI. Keep the
    # original fast-math mode for the WSR sweeps only.
    for name, flags in (("native20", ["--use_fast_math"]), ("window", [])):
        subprocess.run(
            [
                str(Path(CUDA_HOME) / "bin/nvcc"),
                *compiler,
                "-std=c++17",
                f"-arch=sm_{major}{minor}",
                "-O3",
                *flags,
                "-Xcompiler",
                "-fPIC",
                "-shared",
                str(HERE / f"{name}.cu"),
                "-o",
                str(build / f"{name}.so"),
            ],
            check=True,
        )
    print(f"J6 extensions built for sm_{major}{minor}", flush=True)


if __name__ == "__main__":
    main()

"""Compile the historical full-resolution WSR control as a single CUDA library."""

import os
from pathlib import Path
import subprocess

import torch
from torch.utils.cpp_extension import CUDA_HOME

HERE = Path(__file__).resolve().parent


def main():
    if not CUDA_HOME or not torch.cuda.is_available():
        raise RuntimeError("Require a CUDA GPU, CUDA-enabled PyTorch and nvcc")
    major, minor = torch.cuda.get_device_capability()
    compiler = ["-ccbin", os.environ["CXX"]] if "CXX" in os.environ else []
    out = HERE / "_build"
    out.mkdir(exist_ok=True)
    target = out / "wide.so"
    part = out / f"wide.{os.getpid()}.part"
    try:
        subprocess.run(
            [
                str(Path(CUDA_HOME) / "bin" / "nvcc"),
                *compiler,
                "-std=c++17",
                f"-arch=sm_{major}{minor}",
                "-O3",
                "--use_fast_math",
                "-Xcompiler",
                "-fPIC",
                "-shared",
                str(HERE / "wide.cu"),
                "-o",
                str(part),
            ],
            check=True,
        )
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    print(f"Built full-resolution Adam for sm_{major}{minor}", flush=True)


if __name__ == "__main__":
    main()

"""CUDA timing harness. Every call receives the original scene and training images."""
from pathlib import Path
import time

import torch
import convertgs
from . import timing


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def verify(output, source):
    if output.keys() != source.keys():
        raise ValueError("Expected all WSR fields")
    for name, t in output.items():
        if t.shape != source[name].shape or not torch.isfinite(t).all():
            raise ValueError(f"Invalid output field: {name}")
    for key in ("sigma", "weight_background"):
        if not torch.equal(source[key], output[key]):
            raise ValueError(f"Global {key} changed")


class Runner:
    """A synchronized one-run timer with an immutable input and excluded D2H."""
    def __init__(self, source, run, name):
        self.source, self.run, self.name = source, run, name

    @torch.no_grad()
    def once(self, steps):
        versions = {k: x._version for k, x in self.source.items()}
        torch.cuda.reset_peak_memory_stats()
        start = now()
        y = self.run(steps)
        # R69 already checks all its predictions before returning. Avoid
        # billing it for a second validation inside the timed region.
        if self.name != "R69":
            verify(y, self.source)
        elapsed = now() - start
        if self.name == "R69":
            verify(y, self.source)
        if versions != {k: x._version for k, x in self.source.items()}:
            raise RuntimeError("An update modified the shared input")
        print(f"{self.name:8} {steps:6d}  {elapsed:.4f} s", flush=True)
        return dict(steps=steps, seconds=elapsed,
                    peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30), y

    def repeat(self, steps, count=3, keep_last=False):
        runs, results = [], []
        for _ in range(count):
            row, result = self.once(steps)
            start = now()
            # A CPU copy protects each candidate from the next restart and
            # is timed separately, as in the paired 15-scene measurements.
            results.append({k: t.to(device="cpu", copy=True) for k, t in result.items()})
            row["d2h_s"] = now() - start
            runs.append(row)
            del result
        mid = timing.median_index(runs)
        output = len(runs) - 1 if keep_last else mid
        return dict(steps=steps, runs=runs, index=mid, output_index=output,
                    seconds=runs[mid]["seconds"]), results[output]

    def fixed(self, steps, replicate):
        # The historical fixed-step study scored the last output but reported
        # the median duration. A single run is sufficient for deployment.
        if replicate:
            self.once(min(steps, 48 if self.name == "full" else 28))
        group, model = self.repeat(steps, count=3 if replicate else 1, keep_last=replicate)
        return dict(steps=steps, compute_s=group["seconds"], group=group), model

    def matched(self, target):
        self.once(32)  # Warm-up excluded from the two pilot durations.
        pilots = [self.once(n)[0] for n in timing.PILOT_STEPS]
        return timing.match(target, self.repeat, pilots)


@torch.no_grad()
def r69_time(root, g, cameras, images):
    """Load an optional *trusted* sibling checkout to measure the reference.

    J6 and the IO helpers are shared with this repo. No R69 output is ever
    used as Adam's starting point. Its checkpoint stays frozen.
    """
    package = Path(root).resolve() / "convertgs"
    if not (package / "r69/pipeline.py").is_file():
        raise ValueError("--match-r69 expects the root of the ConvertGS-J6-R69 checkout")
    if str(package) not in convertgs.__path__:
        convertgs.__path__.append(str(package))
    from convertgs.r69.pipeline import load_models, predict
    models = load_models(package.parent / "weights")
    runner = Runner(g, lambda _: predict(models, g, cameras, images), "R69")
    runner.once(5)  # Exclude cold kernels and initialization from reference time.
    group, snapshot = runner.repeat(5)
    del snapshot
    return group

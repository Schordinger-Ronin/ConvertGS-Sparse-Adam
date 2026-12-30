# Full-image WSR Adam control

This package ports the ConvertGS **Wide** optimizer from the original
`sparse42.cu` and `cks_v7.cu` experiments. The reported **Full** control uses
Wide with training images prefetched to the device at the start of each run.
Both arms update only Gaussians with nonzero active support. Full processes
every pixel of the selected camera. The sampled arm processes one phase of a
2 × 2 grid per visit, advancing each camera independently.

## Run on a Stage 1 WSR PLY

From the repository root, run `python -m convertgs.full.build`. This compiles
the CUDA forward and update kernels into a single library for the current GPU.
The optimizer reuses the repository's camera packing, CUDA headers, Adam state
and learning rates. A pretrained network and a compiled Stage 1 teacher are
unnecessary.

```python
from convertgs.cameras import load_cameras
from convertgs.io import load_image, load_wsr_ply, save_wsr_ply
from convertgs.full import evolve

cams = load_cameras("scene", split="scene/split.json", max_width=1600)
photos = [load_image(c).half().contiguous().pin_memory() for c in cams]
source = load_wsr_ply("stage1.ply", device="cuda")
result = evolve(source, cams, photos, 3584, seed=0)
save_wsr_ply("full_3584.ply", result)
```

The split must match the source reconstruction and benchmark. Only training
cameras and their contiguous RGB images in [0, 1] enter the optimizer. All
images are copied to the GPU once per call. Budget memory for the target
images (six bytes per pixel) in addition to model and optimizer buffers.

## What counts as a step

A step selects one camera, renders the complete normalized WSR image,
differentiates the photometric and SSIM losses, then updates geometry,
opacity, color SH and direction SH. The ten per-Gaussian gains in the
historical CUDA kernel are all one. Point count, depth scale and background
weight remain fixed. The first camera traversal uses farthest-point sampling
over camera centers and view directions. Later traversals shuffle that order
with the same seed schedule as sampled Adam.

| Classic 15, per-scene means | Camera visits | PSNR (dB) | SSIM | LPIPS ↓ | Compute (s) |
|---|---:|---:|---:|---:|---:|
| Full, equal step count | 3,584 | 26.8988 | 0.8308 | 0.2759 | 18.1401 |
| Sampled, 2 × 2 | 3,584 | 26.8964 | 0.8290 | 0.2781 | 8.9058 |

These archived runs start independently from the same Stage 1 model. At equal
step count the full-image mean is higher by 0.0025 dB and 0.0018 SSIM.
The [per-scene table](../../results/) reports both arms for all 15 scenes.

Each reported scene time is the median of three synchronized runs after
warm-up, including image upload and optimizer setup. PSNR and SSIM were evaluated
on the last output. LPIPS (VGG v0.1) was measured in a separate single replay
per method and scene on the same 481 held-out images. See the
[paired per-view scores](../../results/lpips3584_views.csv). These times exclude Stage 1, disk I/O, calibration trials
and held-out scoring. The archived comparison did not record end-to-end
times. Camera visits do not give an equal-step count for a feed-forward KNN.

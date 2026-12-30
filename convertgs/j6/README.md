# J6 · Ordered 3DGS to weighted sum rendering

The [conversion entry point](pipeline.py) consumes one model and its **training** cameras. The input geometry, camera positions and image scale must agree. The kernels expect centered pinholes, OpenGL camera-to-world matrices, black background, and positions in the same units as the 3DGS source. The near-plane cutoff is 0.2 scene units. Keep the original 3DGS coordinate frame.

## How the conversion works

1. **Choose training views.** Farthest-point sampling uses a normalized camera center and a 0.75-weighted viewing axis. The nested subsets have at most 36, 60 and 144 cameras. Every subset is capped by the number of available training views. No held-out images are needed.
2. **Match background transmittance.** [visibility.py](visibility.py) sets the depth range to 1.35 times the larger of the maximum point and camera distances from the mean training camera center. On up to six views, a black ordered model on white yields the transmittance. The closest of eight background weights is selected by mean squared error at stride four.
3. **Fit all directional weights.** On up to 60 views, [ordered.py](ordered.py) measures each Gaussian's accepted alpha times transmittance. The WSR kernel measures the normalized contribution of the same Gaussian under unit directional weights. The damped ratio of these masses supplies a target for regularized least squares on 16 real SH coefficients. Higher SH bands activate at 4, 8 and 13 supported observations. A Gaussian with no support keeps its unit initialization.
4. **Prune once.** Let $q_i$ denote the unnormalized weight of point $i$ at one pixel, $c_i$ its color, $D$ the sum of all weights including the background, and $I$ the normalized RGB. Removing just point $i$ changes the image by

   $$I_{-i}-I=\frac{q_i}{D-q_i}(I-c_i).$$

   [measure.cu](measure.cu) accumulates the squared RGB change on the 36-view subset. The kernel floors the remaining denominator at the background weight for round-off safety. The highest scores survive and retain their source ordering. Simultaneous deletions interact, so this ranking estimates individual sensitivity only. If the input fits the budget, all points survive.
5. **Restore mass.** Two damped gain corrections on directional SH and one bounded opacity adjustment compensate for the change in normalization.
6. **Calibrate.** [dynamic_refine.py](dynamic_refine.py) performs four sweeps. The first 36 target images are ordered renders. Additional cameras in the 144-view set contribute up to 108 real training images. If only 36 or fewer cameras are supplied, every target is an ordered render. [native20.cu](native20.cu) collects local moments and [angle_solver.py](angle_solver.py) solves for 12 low-order RGB terms, gain, isotropic log-scale change, three local displacements and three directional corrections per point. Rotation stays fixed. Stage 2 reuses a single measurement pass to form proposals.

The complete procedure uses forward rendering and small linear systems. Point counts are bounded by the input size and the requested budget. CUDA atomics can lead to small floating-point variations across runs.

## Implementation details

Build with `python -m convertgs.j6.build` from the repository root. Supply `GLM_INCLUDE_DIR` if GLM headers are outside the compiler search path. This variable points to the directory **containing** `glm/glm.hpp`. The ordered renderer includes [Graphdeco-derived sources and license](alpha_score/README.md). The WSR sweeps compile as a separate CUDA library. Rebuild after changing PyTorch, CUDA or GPU architecture.

The two float32 visibility tables use up to 480 bytes of host RAM per input Gaussian. The retained teacher images cost six bytes per pixel per view on the GPU. If an unusually large projected footprint exceeds the WSR job queue, increase `WSR_QUEUE_RESERVE` subject to available GPU memory. Each reserved job uses eight bytes. The default capacity is the larger of 16 million and four times the number of input points.

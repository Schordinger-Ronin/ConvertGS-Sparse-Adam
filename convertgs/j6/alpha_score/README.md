## Ordered 3DGS contribution renderer

Forward-only extension derived from the Graphdeco differentiable Gaussian
rasterizer, commit [59f5f77](https://github.com/graphdeco-inria/diff-gaussian-rasterization/tree/59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d).
The code in this directory is distributed under the included
[non-commercial research license](LICENSE.md). See the original source
notices for attribution. GLM headers are an external dependency.

The ConvertGS changes compute per-point, front-to-back transmittance times
opacity integrated over the image using the same footprint and early stop as
the ordered renderer. RGB-only mode skips score atomics. Other benchmark modes
in the extension are unused by J6. Sorting only occurs in this offline teacher
pass. The WSR render and calibration passes use the separate `measure.cu`.

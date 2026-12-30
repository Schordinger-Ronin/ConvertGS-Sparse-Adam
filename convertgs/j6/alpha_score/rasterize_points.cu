/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */
/*
 * Derived from Graphdeco 3D Gaussian Splatting rasterize_points.cu.
 * Copyright (C) 2023, Inria. Research / non-commercial license: LICENSE.md.
 * Conversion benchmark additions: strict input boundary and forward-only scores.
 */
#include "rasterize_points.h"
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <functional>
#include <limits>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include "cuda_rasterizer/config.h"
#include "cuda_rasterizer/rasterizer.h"

namespace {
void check(const torch::Tensor& t, const torch::Tensor& means, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be CUDA");
    TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be float32");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.device() == means.device(), name, " is on another CUDA device");
}
std::function<char*(size_t)> buffer(torch::Tensor& t) {
    return [&t](size_t n) {
        t.resize_({static_cast<int64_t>(n)});
        return reinterpret_cast<char*>(t.data_ptr());
    };
}
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> score_forward(
 const torch::Tensor& background, const torch::Tensor& means,
 const torch::Tensor& colors, const torch::Tensor& opacity,
 const torch::Tensor& scales, const torch::Tensor& rotations,
 const torch::Tensor& view, const torch::Tensor& projection,
 double tanx, double tany, int64_t height, int64_t width,
 const torch::Tensor& sh, const torch::Tensor& center,
 int score_mode, const torch::Tensor& reference,
 const torch::Tensor& denominator, const torch::Tensor& target, double background_weight) {
    TORCH_CHECK(means.is_cuda(), "means must be CUDA");
    c10::cuda::CUDAGuard guard(means.device());
    check(means, means, "means");
    TORCH_CHECK(means.dim() == 2 && means.size(1) == 3, "means must be [N,3]");
    const int64_t count = means.size(0);
    TORCH_CHECK(count <= std::numeric_limits<int>::max(), "Too many Gaussians");
    TORCH_CHECK(width > 0 && height > 0 && width <= 16384 && height <= 16384,
                "Invalid scoring image size");
    TORCH_CHECK(std::isfinite(tanx) && std::isfinite(tany) && tanx > 0 && tany > 0,
                "Invalid FOV");
    check(background, means, "background"); check(colors, means, "colors");
    check(opacity, means, "opacity"); check(scales, means, "scales");
    check(rotations, means, "rotations"); check(view, means, "view");
    check(projection, means, "projection"); check(sh, means, "sh");
    check(center, means, "center");
    TORCH_CHECK(background.numel() == 3 && center.numel() == 3, "RGB background and XYZ center required");
    TORCH_CHECK(view.sizes() == torch::IntArrayRef({4,4}) && projection.sizes() == torch::IntArrayRef({4,4}),
                "Matrices must be [4,4]");
    TORCH_CHECK(opacity.numel() == count, "opacity must have N values");
    TORCH_CHECK(scales.sizes() == torch::IntArrayRef({count,3}), "scales must be [N,3]");
    TORCH_CHECK(rotations.sizes() == torch::IntArrayRef({count,4}), "rotations must be [N,4]");
    const bool precomputed = colors.numel() != 0;
    if (precomputed) {
        TORCH_CHECK(colors.sizes() == torch::IntArrayRef({count,3}), "colors must be [N,3]");
    } else {
        TORCH_CHECK(sh.sizes() == torch::IntArrayRef({count,16,3}), "SH3 coefficients must be [N,16,3]");
    }
    TORCH_CHECK(score_mode >= 0 && score_mode <= 4, "Invalid scoring mode");
    const bool removal = score_mode == 4;
    const bool has_reference = score_mode == 1 || removal;
    TORCH_CHECK(!removal || (std::isfinite(background_weight) && background_weight > 0.f),
                "WSR removal needs a positive finite background weight");
    if (has_reference) {
        check(reference, means, "reference"); check(denominator, means, "denominator");
        check(target, means, "target");
        TORCH_CHECK(reference.sizes() == torch::IntArrayRef({3,height,width}), "reference must be [3,H,W]");
        TORCH_CHECK(target.sizes() == reference.sizes(), "target must be [3,H,W]");
        TORCH_CHECK(denominator.numel() == height * width, "denominator must have H*W values");
    }
    auto image = torch::zeros({3,height,width}, means.options());
    auto scores = removal ? torch::zeros({2, count}, means.options()) :
                            torch::zeros({score_mode == 3 ? int64_t{0} : count}, means.options());
    auto radii = torch::zeros({count}, means.options().dtype(torch::kInt32));
    if (count == 0) {
        image.copy_(background.reshape({3,1,1}).expand({3,height,width}));
        return std::make_tuple(image, radii, scores);
    }
    auto opts = means.options().dtype(torch::kUInt8);
    auto geometry = torch::empty({0},opts), bins = torch::empty({0},opts), pixels = torch::empty({0},opts);
    auto stream = c10::cuda::getCurrentCUDAStream(means.get_device()).stream();
    CudaRasterizer::Rasterizer::forward(buffer(geometry), buffer(bins), buffer(pixels),
        static_cast<int>(count), 3, 16, background.data_ptr<float>(),
        static_cast<int>(width), static_cast<int>(height), means.data_ptr<float>(),
        precomputed ? nullptr : sh.data_ptr<float>(),
        precomputed ? colors.data_ptr<float>() : nullptr,
        opacity.data_ptr<float>(), scales.data_ptr<float>(), 1.f, rotations.data_ptr<float>(),
        nullptr, view.data_ptr<float>(), projection.data_ptr<float>(), center.data_ptr<float>(),
        static_cast<float>(tanx), static_cast<float>(tany), false, image.data_ptr<float>(),
        radii.data_ptr<int>(), false, score_mode, scores.data_ptr<float>(),
        removal ? scores.data_ptr<float>() + count : nullptr, static_cast<float>(background_weight),
        has_reference ? reference.data_ptr<float>() : nullptr,
        has_reference ? denominator.data_ptr<float>() : nullptr,
        has_reference ? target.data_ptr<float>() : nullptr, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(image, radii, scores);
}

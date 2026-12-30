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

#pragma once
#include <torch/extension.h>
#include <tuple>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> score_forward(
 const torch::Tensor& background, const torch::Tensor& means,
 const torch::Tensor& colors, const torch::Tensor& opacity,
 const torch::Tensor& scales, const torch::Tensor& rotations,
 const torch::Tensor& view, const torch::Tensor& projection,
 double tanx, double tany, int64_t height, int64_t width,
 const torch::Tensor& sh, const torch::Tensor& center,
 int score_mode, const torch::Tensor& reference,
 const torch::Tensor& denominator, const torch::Tensor& target, double background_weight);

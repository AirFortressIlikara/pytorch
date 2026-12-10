// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>

#include <ATen/ATen.h>
#include <ATen/native/lggpu/LggpuKernelHooks.h>

#include <tuple>

namespace at::native {

std::tuple<Tensor, Tensor, Tensor> native_layer_norm_lggpu(
    const Tensor& input,
    IntArrayRef normalized_shape,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    double eps) {
  if (auto result =
          lggpu::TryLayerNorm(input, normalized_shape, weight, bias, eps)) {
    return *result;
  }
  std::optional<Tensor> weight_cpu;
  std::optional<Tensor> bias_cpu;
  if (weight.has_value() && weight->defined()) {
    weight_cpu = weight->to(at::kCPU);
  }
  if (bias.has_value() && bias->defined()) {
    bias_cpu = bias->to(at::kCPU);
  }
  auto result = at::native_layer_norm(
      input.to(at::kCPU), normalized_shape, weight_cpu, bias_cpu, eps);
  return {
      std::get<0>(result).to(input.device()),
      std::get<1>(result).to(input.device()),
      std::get<2>(result).to(input.device())};
}

std::tuple<Tensor, Tensor, Tensor> native_group_norm_lggpu(
    const Tensor& input,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    int64_t N,
    int64_t C,
    int64_t HxW,
    int64_t group,
    double eps) {
  if (auto result =
          lggpu::TryGroupNorm(input, weight, bias, N, C, HxW, group, eps)) {
    return *result;
  }
  std::optional<Tensor> weight_cpu;
  std::optional<Tensor> bias_cpu;
  if (weight.has_value() && weight->defined()) {
    weight_cpu = weight->to(at::kCPU);
  }
  if (bias.has_value() && bias->defined()) {
    bias_cpu = bias->to(at::kCPU);
  }
  auto result = at::native_group_norm(
      input.to(at::kCPU), weight_cpu, bias_cpu, N, C, HxW, group, eps);
  return {
      std::get<0>(result).to(input.device()),
      std::get<1>(result).to(input.device()),
      std::get<2>(result).to(input.device())};
}

} // namespace at::native

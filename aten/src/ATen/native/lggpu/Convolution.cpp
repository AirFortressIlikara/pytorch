// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>

#include <ATen/ATen.h>
#include <ATen/native/lggpu/LggpuKernelHooks.h>

namespace at::native {

Tensor convolution_overrideable_lggpu(
    const Tensor& input,
    const Tensor& weight,
    const std::optional<Tensor>& bias,
    IntArrayRef stride,
    IntArrayRef padding,
    IntArrayRef dilation,
    bool transposed,
    IntArrayRef output_padding,
    int64_t groups) {
  if (auto result = lggpu::TryConvolution(
          input,
          weight,
          bias,
          stride,
          padding,
          dilation,
          transposed,
          output_padding,
          groups)) {
    return *result;
  }
  std::optional<Tensor> bias_cpu;
  if (bias.has_value() && bias->defined()) {
    bias_cpu = bias->to(at::kCPU);
  }
  return at::convolution(
             input.to(at::kCPU),
             weight.to(at::kCPU),
             bias_cpu,
             stride,
             padding,
             dilation,
             transposed,
             output_padding,
             groups)
      .to(input.device());
}

} // namespace at::native

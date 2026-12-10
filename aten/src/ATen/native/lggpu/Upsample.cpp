// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>

#include <ATen/ATen.h>
#include <ATen/native/lggpu/LggpuKernelHooks.h>

namespace at::native {

Tensor upsample_nearest2d_lggpu(
    const Tensor& input,
    IntArrayRef output_size,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  if (auto result = lggpu::TryUpsampleNearest2d(
          input, output_size, scales_h, scales_w, nullptr)) {
    return *result;
  }
  return at::upsample_nearest2d(
             input.to(at::kCPU), output_size, scales_h, scales_w)
      .to(input.device());
}

Tensor& upsample_nearest2d_out_lggpu(
    const Tensor& input,
    IntArrayRef output_size,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    Tensor& out) {
  if (auto result = lggpu::TryUpsampleNearest2d(
          input, output_size, scales_h, scales_w, &out)) {
    return *result;
  }
  out.copy_(at::upsample_nearest2d(
      input.to(at::kCPU), output_size, scales_h, scales_w));
  return out;
}

} // namespace at::native

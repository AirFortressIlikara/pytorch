// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>

#include <ATen/ATen.h>
#include <ATen/native/lggpu/LggpuKernelHooks.h>

namespace at::native {

Tensor mm_lggpu(const Tensor& self, const Tensor& mat2) {
  if (auto result = lggpu::TryMm(0, self, mat2)) {
    return *result;
  }
  return at::mm(self.to(at::kCPU), mat2.to(at::kCPU)).to(self.device());
}

Tensor addmm_lggpu(
    const Tensor& self,
    const Tensor& mat1,
    const Tensor& mat2,
    const Scalar& beta,
    const Scalar& alpha) {
  if (auto result = lggpu::TryAddmm(self, mat1, mat2, beta, alpha)) {
    return *result;
  }
  return at::addmm(
             self.to(at::kCPU),
             mat1.to(at::kCPU),
             mat2.to(at::kCPU),
             beta,
             alpha)
      .to(self.device());
}

Tensor int_mm_lggpu(const Tensor& self, const Tensor& mat2) {
  if (auto result = lggpu::TryMm(1, self, mat2)) {
    return *result;
  }
  return at::_int_mm(self.to(at::kCPU), mat2.to(at::kCPU)).to(self.device());
}

Tensor weight_int8pack_mm_lggpu(
    const Tensor& self,
    const Tensor& mat2,
    const Tensor& scales) {
  if (auto result = lggpu::TryWeightInt8PackMm(self, mat2, scales)) {
    return *result;
  }
  return at::_weight_int8pack_mm(
             self.to(at::kCPU), mat2.to(at::kCPU), scales.to(at::kCPU))
      .to(self.device());
}

} // namespace at::native

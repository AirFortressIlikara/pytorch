// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>

#include <ATen/ATen.h>
#include <ATen/native/lggpu/LggpuKernelHooks.h>

namespace at::native {

namespace {
Tensor binary_fallback(
    const Tensor& self,
    const Tensor& other,
    const Scalar& alpha,
    bool is_sub) {
  const auto dst_dev = self.is_lggpu() ? self.device() : other.device();
  if (is_sub) {
    return at::sub(self.to(at::kCPU), other.to(at::kCPU), alpha).to(dst_dev);
  }
  return at::add(self.to(at::kCPU), other.to(at::kCPU), alpha).to(dst_dev);
}
} // namespace

Tensor add_lggpu(const Tensor& self, const Tensor& other, const Scalar& alpha) {
  if (auto result = lggpu::TryDeviceBinary(0, self, other, alpha)) {
    return *result;
  }
  return binary_fallback(self, other, alpha, false);
}

Tensor mul_lggpu(const Tensor& self, const Tensor& other) {
  if (auto result = lggpu::TryDeviceBinary(1, self, other, Scalar(1.0))) {
    return *result;
  }
  const auto dst_dev = self.is_lggpu() ? self.device() : other.device();
  return at::mul(self.to(at::kCPU), other.to(at::kCPU)).to(dst_dev);
}

Tensor sub_lggpu(const Tensor& self, const Tensor& other, const Scalar& alpha) {
  if (auto result = lggpu::TryDeviceBinary(3, self, other, alpha)) {
    return *result;
  }
  return binary_fallback(self, other, alpha, true);
}

} // namespace at::native

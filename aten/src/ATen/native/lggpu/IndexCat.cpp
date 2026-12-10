// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>

#include <ATen/ATen.h>
#include <ATen/native/lggpu/LggpuKernelHooks.h>

#include <vector>

namespace at::native {

Tensor index_select_lggpu(
    const Tensor& self,
    int64_t dim,
    const Tensor& index) {
  if (auto result = lggpu::TryIndexSelect(self, dim, index)) {
    return *result;
  }
  return at::index_select(self.to(at::kCPU), dim, index.to(at::kCPU))
      .to(self.device());
}

Tensor& index_copy_inplace_lggpu(
    Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& source) {
  if (auto result = lggpu::TryIndexCopy(self, dim, index, source)) {
    return *result;
  }
  Tensor tmp = self.to(at::kCPU);
  Tensor indexed =
      at::index_copy(tmp, dim, index.to(at::kCPU), source.to(at::kCPU));
  self.copy_(indexed);
  return self;
}

Tensor& index_add_inplace_lggpu(
    Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& source,
    const Scalar& alpha) {
  if (auto result =
          lggpu::TryIndexAddInplace(self, dim, index, source, alpha)) {
    return *result;
  }
  Tensor tmp = self.to(at::kCPU);
  Tensor indexed =
      at::index_add(tmp, dim, index.to(at::kCPU), source.to(at::kCPU), alpha);
  self.copy_(indexed);
  return self;
}

Tensor& index_add_out_lggpu(
    const Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& source,
    const Scalar& alpha,
    Tensor& out) {
  if (auto result =
          lggpu::TryIndexAddOut(self, dim, index, source, alpha, out)) {
    return *result;
  }
  out.copy_(at::index_add(
      self.to(at::kCPU), dim, index.to(at::kCPU), source.to(at::kCPU), alpha));
  return out;
}

Tensor cat_lggpu(const ITensorListRef& tensors, int64_t dim) {
  if (auto result = lggpu::TryCat(tensors, dim)) {
    return *result;
  }
  TORCH_CHECK(!tensors.empty(), "cat expects at least one tensor");
  std::vector<Tensor> cpu_tensors;
  cpu_tensors.reserve(tensors.size());
  for (const Tensor& tensor : tensors) {
    cpu_tensors.push_back(tensor.to(at::kCPU));
  }
  return at::cat(cpu_tensors, dim).to(tensors.front().device());
}

} // namespace at::native

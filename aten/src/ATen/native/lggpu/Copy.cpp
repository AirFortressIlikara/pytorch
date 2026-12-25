// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>

#include <ATen/ATen.h>
#include <ATen/native/Copy.h>
#include <c10/lggpu/LggpuRuntime.h>

#include <cstdint>
#include <cstring>

namespace at::native {

Tensor _copy_from_lggpu(
    const Tensor& self,
    const Tensor& dst,
    bool non_blocking) {
  TORCH_CHECK(self.defined(), "lggpu: source tensor is not defined");
  TORCH_CHECK(dst.defined(), "lggpu: destination tensor is not defined");
  // UMA: the copy reads and writes host mappings, so an in-flight dispatch
  // would race it.
  c10::lggpu::SyncBeforeHostRead();
  if (self.device() == dst.device()) {
    // Fast parallel copy for contiguous-inner float32 views (e.g. attention
    // [B, S, H, D] <-> [B, H, S, D] transpose(1, 2).contiguous()), which would
    // otherwise fall into at::native::copy_'s slower single-thread path.
    if (self.scalar_type() == at::kFloat && dst.scalar_type() == at::kFloat &&
        dst.is_contiguous() && dst.sizes().equals(self.sizes()) &&
        self.dim() == 4 && self.stride(-1) == 1 && dst.numel() >= 16384) {
      const int64_t d0 = self.size(0), d1 = self.size(1), d2 = self.size(2),
                    d3 = self.size(3);
      const int64_t st0 = self.stride(0), st1 = self.stride(1),
                    st2 = self.stride(2);
      const float* sp = self.data_ptr<float>();
      float* dp = dst.data_ptr<float>();
      const size_t row_bytes = static_cast<size_t>(d3) * sizeof(float);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
      for (int64_t i0 = 0; i0 < d0; ++i0) {
        for (int64_t i1 = 0; i1 < d1; ++i1) {
          const float* s_slice = sp + i0 * st0 + i1 * st1;
          float* d_slice = dp + (i0 * d1 + i1) * d2 * d3;
          for (int64_t i2 = 0; i2 < d2; ++i2) {
            std::memcpy(d_slice + i2 * d3, s_slice + i2 * st2, row_bytes);
          }
        }
      }
      return dst;
    }
    at::Tensor dst_cpu = at::from_blob(
        dst.data_ptr(),
        dst.sizes(),
        dst.strides(),
        dst.options().device(at::kCPU));
    const at::Tensor self_cpu = at::from_blob(
        self.data_ptr(),
        self.sizes(),
        self.strides(),
        self.options().device(at::kCPU));
    at::native::copy_(dst_cpu, self_cpu, non_blocking);
  } else if (self.is_cpu()) {
    at::Tensor dst_cpu = at::from_blob(
        dst.data_ptr(),
        dst.sizes(),
        dst.strides(),
        dst.options().device(at::kCPU));
    at::native::copy_(dst_cpu, self, non_blocking);
  } else {
    const at::Tensor self_cpu = at::from_blob(
        self.data_ptr(),
        self.sizes(),
        self.strides(),
        self.options().device(at::kCPU));
    at::native::copy_(const_cast<Tensor&>(dst), self_cpu, non_blocking);
  }
  return dst;
}

} // namespace at::native

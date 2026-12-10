// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>

#include <ATen/ATen.h>
#include <ATen/NativeFunctions.h>
#include <ATen/native/Copy.h>
#include <ATen/native/Resize.h>
#include <ATen/ops/_local_scalar_dense_cpu_dispatch.h>
#include <ATen/ops/as_strided_cpu_dispatch.h>
#include <ATen/ops/set_cpu_dispatch.h>
#include <c10/lggpu/LggpuRuntime.h>

namespace at::native {

Tensor as_strided_lggpu(
    const Tensor& self,
    IntArrayRef size,
    IntArrayRef stride,
    std::optional<int64_t> storage_offset) {
  return at::cpu::as_strided_symint(
      self,
      c10::fromIntArrayRefSlow(size),
      c10::fromIntArrayRefSlow(stride),
      storage_offset.has_value() ? std::optional<SymInt>(*storage_offset)
                                 : std::nullopt);
}

const Tensor& resize_lggpu_(
    const Tensor& self,
    IntArrayRef size,
    std::optional<MemoryFormat> memory_format) {
  return at::native::resize_(self, size, memory_format);
}

Tensor _reshape_alias_lggpu(
    const Tensor& self,
    IntArrayRef size,
    IntArrayRef stride) {
  return at::native::_reshape_alias(self, size, stride);
}

Tensor _copy_from_and_resize_lggpu(const Tensor& self, const Tensor& dst) {
  at::native::resize_(dst, self.sizes(), std::nullopt);
  return at::native::copy_(const_cast<Tensor&>(dst), self, false);
}

Tensor& set_source_Storage_lggpu_(Tensor& self, Storage source) {
  return at::cpu::set_(self, source);
}

Tensor& set_storage_lggpu_(
    Tensor& self,
    Storage storage,
    int64_t storage_offset,
    IntArrayRef size,
    IntArrayRef stride) {
  return at::cpu::set_(self, storage, storage_offset, size, stride);
}

Tensor& set_tensor_lggpu_(Tensor& self, const Tensor& source) {
  return at::native::set_tensor_(self, source);
}

Tensor view_lggpu(const Tensor& self, IntArrayRef size) {
  return at::native::view(self, size);
}

bool _has_compatible_shallow_copy_type_lggpu(
    const Tensor& self,
    const Tensor& from) {
  return true;
}

Scalar _local_scalar_dense_lggpu(const Tensor& self) {
  c10::lggpu::SyncBeforeHostRead();
  return at::cpu::_local_scalar_dense(self);
}

} // namespace at::native

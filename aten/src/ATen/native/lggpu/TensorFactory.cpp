// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>

#include <ATen/ATen.h>
#include <ATen/EmptyTensor.h>
#include <ATen/native/TensorFactories.h>

namespace at::native {

Tensor empty_lggpu(
    IntArrayRef size,
    std::optional<ScalarType> dtype_opt,
    std::optional<Layout> layout_opt,
    std::optional<Device> device_opt,
    std::optional<bool> pin_memory_opt,
    std::optional<c10::MemoryFormat> memory_format_opt) {
  const auto device = c10::device_or_default(device_opt);
  const auto dtype = c10::dtype_or_default(dtype_opt);
  TORCH_CHECK(device.is_lggpu(), "expected a lggpu device, got ", device);
  TORCH_CHECK(
      c10::layout_or_default(layout_opt) == c10::Layout::Strided,
      "lggpu: non-strided layouts are not supported");
  TORCH_CHECK(
      !c10::pinned_memory_or_default(pin_memory_opt),
      "lggpu: pinned memory is CPU-only");
  check_size_nonnegative(size);

  constexpr c10::DispatchKeySet lggpu_dks(c10::DispatchKey::LGGPU);
  Tensor result = at::detail::empty_generic(
      size, at::GetAllocator(at::kLGGPU), lggpu_dks, dtype, memory_format_opt);
  if (at::globalContext().deterministicAlgorithms() &&
      at::globalContext().deterministicFillUninitializedMemory()) [[unlikely]] {
    fill_empty_deterministic_(result);
  }
  return result;
}

Tensor empty_strided_lggpu(
    IntArrayRef size,
    IntArrayRef stride,
    std::optional<ScalarType> dtype_opt,
    std::optional<Layout> layout_opt,
    std::optional<Device> device_opt,
    std::optional<bool> pin_memory_opt) {
  const auto device = c10::device_or_default(device_opt);
  const auto dtype = c10::dtype_or_default(dtype_opt);
  TORCH_CHECK(device.is_lggpu(), "expected a lggpu device, got ", device);
  TORCH_CHECK(
      c10::layout_or_default(layout_opt) == c10::Layout::Strided,
      "lggpu: non-strided layouts are not supported");
  TORCH_CHECK(
      !c10::pinned_memory_or_default(pin_memory_opt),
      "lggpu: pinned memory is CPU-only");
  check_size_nonnegative(size);

  constexpr c10::DispatchKeySet lggpu_dks(c10::DispatchKey::LGGPU);
  Tensor result = at::detail::empty_strided_generic(
      size, stride, at::GetAllocator(at::kLGGPU), lggpu_dks, dtype);
  if (at::globalContext().deterministicAlgorithms() &&
      at::globalContext().deterministicFillUninitializedMemory()) [[unlikely]] {
    fill_empty_deterministic_(result);
  }
  return result;
}

} // namespace at::native

// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
#include <ATen/native/lggpu/LggpuKernelLibrary.h>
#include <lggpu_rt_image.h>

#include <cstddef>
#include <cstring>

namespace at::native::lggpu {

static_assert(
    sizeof(LggpuKernelEntry) == sizeof(lggpu_rt_embedded_entry),
    "LggpuKernelEntry layout drifted from lggpu_rt_embedded_entry");
static_assert(
    offsetof(LggpuKernelEntry, name) == offsetof(lggpu_rt_embedded_entry, name) &&
        offsetof(LggpuKernelEntry, data) == offsetof(lggpu_rt_embedded_entry, data) &&
        offsetof(LggpuKernelEntry, size) == offsetof(lggpu_rt_embedded_entry, size),
    "LggpuKernelEntry fields drifted from lggpu_rt_embedded_entry");

size_t LggpuKernelCount() {
  size_t count = 0;
  LggpuEmbeddedKernelTable(&count);
  return count;
}

const LggpuKernelEntry* FindLggpuKernel(const std::string& name) {
  size_t count = 0;
  const LggpuKernelEntry* table = LggpuEmbeddedKernelTable(&count);
  const lggpu_rt_embedded_entry* hit = lggpu_rt_find_embedded_entry(
      reinterpret_cast<const lggpu_rt_embedded_entry*>(table),
      count,
      name.c_str());
  return reinterpret_cast<const LggpuKernelEntry*>(hit);
}

bool HasLggpuKernel(const std::string& name) {
  return FindLggpuKernel(name) != nullptr;
}

extern "C" const unsigned char* LggpuFindEmbeddedKernelC(
    const char* name,
    size_t* size) {
  if (size != nullptr) {
    *size = 0;
  }
  if (name == nullptr) {
    return nullptr;
  }
  const LggpuKernelEntry* entry = FindLggpuKernel(name);
  if (entry == nullptr) {
    return nullptr;
  }
  if (size != nullptr) {
    *size = entry->size;
  }
  return entry->data;
}

} // namespace at::native::lggpu

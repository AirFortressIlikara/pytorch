// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
#include <ATen/native/lggpu/LggpuKernelLibrary.h>

#include <algorithm>
#include <cstring>

namespace at::native::lggpu {

namespace {

int compareNames(const char* lhs, const char* rhs) {
  return std::strcmp(lhs, rhs);
}

} // namespace

size_t LggpuKernelCount() {
  size_t count = 0;
  LggpuEmbeddedKernelTable(&count);
  return count;
}

const LggpuKernelEntry* FindLggpuKernel(const std::string& name) {
  size_t count = 0;
  const LggpuKernelEntry* table = LggpuEmbeddedKernelTable(&count);
  const LggpuKernelEntry* end = table + count;
  const LggpuKernelEntry* it = std::lower_bound(
      table,
      end,
      name,
      [](const LggpuKernelEntry& entry, const std::string& key) {
        return compareNames(entry.name, key.c_str()) < 0;
      });
  if (it == end || name != it->name) {
    return nullptr;
  }
  return it;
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

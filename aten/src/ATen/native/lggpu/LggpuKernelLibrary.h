// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
//
// Access to the LG200 kernel images that cmake/Lggpu.cmake embeds into ATen.
//
// The images themselves live in a generated translation unit
// (LggpuKernelLibraryData.cpp, produced by scripts/write_lggpu_headers.py from
// the .lgb files); this header is the only API the runtime needs. Nothing here
// touches the filesystem, so a static link cannot lose the images the way a
// kernel directory next to the library can.
#pragma once

#include <c10/macros/Export.h>

#include <cstddef>
#include <string>

namespace at::native::lggpu {

// One embedded kernel image. `data` points into the generated translation unit
// and stays valid for the lifetime of the process.
struct LggpuKernelEntry {
  const char* name;
  const unsigned char* data;
  size_t size;
};

// The table is sorted by name; these are the only three symbols the generated
// file defines. They are TORCH_API so c10/lggpu (which may end up in its own
// library) and the host-side tests can reach them.
TORCH_API const LggpuKernelEntry* LggpuEmbeddedKernelTable(size_t* count);
TORCH_API const char* LggpuEmbeddedManifest();
TORCH_API const char* LggpuEmbeddedPayloadFingerprint();

// Number of embedded images.
TORCH_API size_t LggpuKernelCount();

// Binary search over the sorted table; nullptr when the name is not embedded.
TORCH_API const LggpuKernelEntry* FindLggpuKernel(const std::string& name);

// Convenience wrapper: true when FindLggpuKernel() would return an entry.
TORCH_API bool HasLggpuKernel(const std::string& name);

// C linkage so a consumer that only has a declaration (the kernel-image loader
// in lggpu_core.cpp, or a host-side test) can reach the table without the C++
// name mangling. Returns nullptr when the name is not embedded; *size is 0 in
// that case.
extern "C" TORCH_API const unsigned char* LggpuFindEmbeddedKernelC(
    const char* name,
    size_t* size);

} // namespace at::native::lggpu

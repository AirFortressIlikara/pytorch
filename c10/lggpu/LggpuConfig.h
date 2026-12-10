// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
#pragma once

#include <c10/macros/Export.h>

namespace c10::lggpu {

// Every environment knob the LG200 backend reads, resolved once in one place.
// Field initializers are defined in LggpuConfig.cpp so the dispatch headers do
// not pull in <cstdlib> or evaluate getenv inline.
struct C10_API LggpuConfig {
  LggpuConfig();

  // Kernel images and paths.
  const char* kernel_dir;
  const char* home;
  const char* mm_image;
  const char* w8_image;
  const char* ew_add_image;
  const char* gf32_img;
  const char* gemv_image;
  const char* gemv_kernel;

  // Allocator / BO pool.
  long free_mb;
  bool bo_disabled;
  bool bo_trace;
  bool vram_trace;
  bool gemv_vram;
  long vram_chunk_mb;
  long pack_cap_mb;
  long g32_cap_mb;

  // Submission.
  bool async;
  bool async_ring;
  long slot;
  unsigned long long code_va;
  bool trace_slot;
  bool defer;

  // Dispatch shape.
  long lds;
  long gf32_lds;
  bool sm_zero;
  bool gf32_sm_zero;
  bool no_patch;
  unsigned long priv;
  bool has_priv;
  bool no_kdepth;
  bool prefill_mma;
  bool f32_epi;
  bool mma_no_outlier_guard;
  long q4_outlier_pct;
  bool q4_b_cache;
  long q4_b_cache_mb;
  long q4_col_repair;
  bool conv_mma;
  bool no_gpu_conv;
  bool dx_mma;

  // Diagnostics.
  bool prof;
  bool gemv_prof;
  bool gemv_trace;
  bool fallback_trace;
  bool selftest_ew;
  bool selftest_gf32;

  // A/B knobs.
  bool ew_all_waves;
  bool ew_allow_v4;
  bool no_alias;
  bool gf32_force;
  bool gf32_enable;
  int gemv_force;
  bool gemv_u4;
  long gemv_cols;
  bool gemv_npad;
  long gemv_waves;
  bool fgemm_arg;
  bool fgemm_gid;
  bool fgemm_w8;
};

C10_API const LggpuConfig& GetLggpuConfig();

} // namespace c10::lggpu

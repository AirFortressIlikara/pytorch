// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>

#include <c10/lggpu/LggpuConfig.h>

#include <cstdlib>
#include <mutex>

namespace c10::lggpu {
namespace {

const char* Env(const char* name) {
  return std::getenv(name);
}

bool EnvFirstIs(const char* name, char c) {
  const char* v = Env(name);
  return v != nullptr && v[0] == c;
}

bool EnvPresent(const char* name) {
  return Env(name) != nullptr;
}

bool EnvSetNotZero(const char* name) {
  const char* v = Env(name);
  return v != nullptr && v[0] != '0';
}

bool EnvOn(const char* name) {
  const char* v = Env(name);
  return v != nullptr && v[0] != '\0' && v[0] != '0';
}

long EnvLong(const char* name, long dflt = 0) {
  const char* v = Env(name);
  return v != nullptr ? std::strtol(v, nullptr, 0) : dflt;
}

unsigned long EnvUL(const char* name, unsigned long dflt = 0) {
  const char* v = Env(name);
  return v != nullptr ? std::strtoul(v, nullptr, 0) : dflt;
}

unsigned long long EnvULL(const char* name) {
  const char* v = Env(name);
  return v != nullptr ? std::strtoull(v, nullptr, 0) : 0ull;
}

int EnvTri(const char* name) {
  const char* v = Env(name);
  if (v == nullptr)
    return -1;
  if (v[0] == '0')
    return 0;
  if (v[0] == '1')
    return 1;
  return -1;
}

} // namespace

LggpuConfig::LggpuConfig()
    : kernel_dir(Env("LGGPU_KERNEL_DIR")),
      home(Env("HOME")),
      mm_image(Env("LGGPU_MM_IMAGE")),
      w8_image(Env("LGGPU_W8_IMAGE")),
      ew_add_image(Env("LGGPU_EW_ADD_IMAGE")),
      gf32_img(Env("LGGPU_GF32_IMG")),
      gemv_image(Env("LGGPU_TORCH_GEMV_IMAGE")),
      gemv_kernel(Env("LGGPU_TORCH_GEMV_KERNEL")),
      free_mb(EnvLong("LGGPU_TORCH_FREE_MB")),
      bo_disabled(EnvFirstIs("LGGPU_TORCH_BO", '0')),
      bo_trace(EnvPresent("LGGPU_TORCH_BO_TRACE")),
      vram_trace(EnvPresent("LGGPU_TORCH_VRAM_TRACE")),
      gemv_vram(!EnvFirstIs("LGGPU_TORCH_GEMV_VRAM", '0')),
      vram_chunk_mb(EnvLong("LGGPU_TORCH_VRAM_CHUNK_MB")),
      pack_cap_mb(EnvLong("LGGPU_TORCH_PACK_CAP_MB")),
      g32_cap_mb(EnvLong("LGGPU_TORCH_G32_CAP_MB")),
      async(EnvFirstIs("LGGPU_TORCH_ASYNC", '1')),
      async_ring(!EnvFirstIs("LGGPU_TORCH_ASYNC_RING", '0')),
      slot(EnvLong("LGGPU_TORCH_SLOT", -1)),
      code_va(EnvULL("LGGPU_TORCH_CODE_VA")),
      trace_slot(EnvPresent("LGGPU_TORCH_TRACE_SLOT")),
      defer(EnvPresent("LGGPU_TORCH_DEFER")),
      lds(EnvLong("LGGPU_TORCH_LDS")),
      gf32_lds(EnvLong("LGGPU_GF32_LDS")),
      sm_zero(EnvPresent("LGGPU_TORCH_SM_ZERO")),
      gf32_sm_zero(EnvPresent("LGGPU_GF32_SM_ZERO")),
      no_patch(EnvPresent("LGGPU_TORCH_NO_PATCH")),
      priv(EnvUL("LGGPU_TORCH_PRIV")),
      has_priv(EnvPresent("LGGPU_TORCH_PRIV")),
      no_kdepth(EnvOn("LGGPU_TORCH_GEMM32_NO_KDEPTH")),
      prefill_mma(EnvLong("LGGPU_TORCH_PREFILL_MMA", 1) != 0),
      f32_epi(EnvLong("LGGPU_TORCH_F32_EPI", 1) != 0),
      mma_no_outlier_guard(EnvPresent("LGGPU_TORCH_MMA_NO_OUTLIER_GUARD")),
      q4_outlier_pct(EnvLong("LGGPU_TORCH_Q4_OUTLIER_PCT", 50)),
      q4_b_cache(!EnvFirstIs("LGGPU_TORCH_Q4_B_CACHE", '0')),
      q4_b_cache_mb(EnvLong("LGGPU_TORCH_Q4_BCACHE_MB", 256)),
      q4_col_repair(EnvLong("LGGPU_TORCH_Q4_COL_REPAIR", 0)),
      conv_mma(EnvFirstIs("LGGPU_TORCH_CONV_MMA", '1')),
      no_gpu_conv(EnvPresent("LGGPU_TORCH_NO_GPU_CONV")),
      dx_mma(!EnvFirstIs("LGGPU_TORCH_DX_MMA", '0')),
      prof(EnvPresent("LGGPU_TORCH_PROF")),
      gemv_prof(EnvPresent("LGGPU_TORCH_GEMV_PROF")),
      gemv_trace(EnvPresent("LGGPU_TORCH_GEMV_TRACE")),
      fallback_trace(EnvOn("LGGPU_FALLBACK_TRACE")),
      selftest_ew(EnvPresent("LGGPU_EW_SELFTEST")),
      selftest_gf32(EnvPresent("LGGPU_GF32_SELFTEST")),
      ew_all_waves(EnvPresent("LGGPU_EW_ALL_WAVES")),
      ew_allow_v4(EnvPresent("LGGPU_EW_ALLOW_V4")),
      no_alias(EnvSetNotZero("LGGPU_TORCH_NO_ALIAS")),
      gf32_force(EnvPresent("LGGPU_GF32_FORCE")),
      gf32_enable(EnvPresent("LGGPU_GF32_ENABLE")),
      gemv_force(EnvTri("LGGPU_TORCH_GEMV")),
      gemv_u4(!EnvFirstIs("LGGPU_TORCH_GEMV_U4", '0')),
      gemv_cols(EnvLong("LGGPU_TORCH_GEMV_COLS")),
      gemv_npad(EnvSetNotZero("LGGPU_TORCH_GEMV_NPAD")),
      gemv_waves(EnvLong("LGGPU_TORCH_GEMV_WAVES")),
      fgemm_arg(EnvPresent("LGGPU_TORCH_FGEMM_ARG")),
      fgemm_gid(EnvPresent("LGGPU_TORCH_FGEMM_GID")),
      fgemm_w8(EnvPresent("LGGPU_TORCH_FGEMM_W8")) {}

const LggpuConfig& GetLggpuConfig() {
  static const LggpuConfig cfg;
  return cfg;
}

} // namespace c10::lggpu

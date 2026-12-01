// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// Shared state, types and declarations for the LG200 torch_lggpu backend.
//
// The backend is split into one TU per family (lggpu_core/ew/mm/prefill/gemv/
// gemv13/bindings/fused.cpp).  They share the pools, image caches and arenas
// declared here; the definition of each global lives in exactly one TU.
//
// Split out of lggpu_backend.cpp on 2026-11-30; only declarations and type
// definitions moved, no logic changed.
//
// Concurrency: single-threaded by contract.  The launcher's shared argument
// page (g_karg_slot), the image/pack caches and the ~20 function-local static
// scratch vectors on the dispatch path are unsynchronised, and the operator
// entries do not take lggpu_kcd_launch_acquire/release.  Concurrent operator
// calls silently corrupt each other instead of failing; see README
// "Concurrency" for the supported model and the way out.
#ifndef LGGPU_TORCH_BACKEND_H
#define LGGPU_TORCH_BACKEND_H

// SPDX-License-Identifier: MIT
// LG200 PyTorch device backend, G1 milestone.
//
// The "OpenReg shape" minimal PrivateUse1 backend, adapted from PyTorch's
// in-tree reference implementation
// (test/cpp_extensions/open_registration_extension/torch_openreg, BSD-3-Clause,
// Copyright (c) Meta Platforms, Inc. and affiliates) and reduced to what G1
// needs: device guard, allocator, 13 minimal aten ops, global CPU fallback.
//
// LG200 specifics:
//   * The device is UMA: the GPU window and host memory are the same physical
//     address space (GTT), so a host allocation is a legal device allocation
//     and device->host "copy" is a memcpy.  That is why the allocator below is
//     aligned malloc and why _copy_from can wrap device pointers as CPU
//     tensors.
//   * A later milestone replaces malloc with the KCD BO pool; the op set and
//     the dispatch keys do not change when that happens.
#include <ATen/ATen.h>
#include <ATen/EmptyTensor.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <ATen/native/CPUFallback.h>
#include <ATen/native/Copy.h>
#include <ATen/native/Resize.h>
#include <ATen/native/TensorShape.h>
#include <ATen/ops/_local_scalar_dense_cpu_dispatch.h>
#include <ATen/ops/as_strided_cpu_dispatch.h>
#include <ATen/ops/set_cpu_dispatch.h>

#include <c10/core/Allocator.h>
#include <c10/core/DeviceCapability.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/util/Exception.h>

#include <torch/extension.h>
#include <torch/library.h>

#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" {
// Cleanroom KCD layer (MIT, loonggpu-slop).  Only the BO half is used here:
// allocate a GTT BO, get a GPU VA plus a CPU mapping (UMA), free it again.
// No queue is created and nothing is submitted, so the hang surface of this
// milestone is limited to ACQUIRE_VM (which the layer already retries).
#include "lggpu_kcd.h"
#include "lggpu_kcd_launch.h"

// Hot LSX + OpenMP UMA host kernels (csrc/lggpu_uma_ops.cpp).
void lggpu_uma_rms_norm_f32(
    const float* xp,
    const float* wp,
    float* yp,
    int64_t rows,
    int64_t d,
    double eps);
void lggpu_uma_layer_norm_f32(
    const float* xp,
    const float* wp,
    const float* bp,
    float* yp,
    int64_t rows,
    int64_t d,
    double eps);
void lggpu_uma_gelu_f32(const float* xp, float* yp, int64_t n, int tanh_approx);
void lggpu_uma_transpose_f32(
    const float* src,
    float* dst,
    int64_t rows,
    int64_t cols);
void lggpu_uma_swiglu_f32(
    const float* gp,
    const float* up,
    float* yp,
    int64_t n);
void lggpu_uma_swiglu_split_f32(
    const float* gu,
    float* yp,
    int64_t rows,
    int64_t inter);
void lggpu_uma_rope_f32(
    const float* qp,
    const float* cp,
    const float* sp,
    float* yp,
    int64_t q_rows,
    int64_t c_rows,
    int64_t d);
void lggpu_uma_gqa_attention_f32(
    const float* q,
    const float* k,
    const float* v,
    float* out,
    int64_t B,
    int64_t Hq,
    int64_t Hkv,
    int64_t S,
    int64_t T,
    int64_t T_stride,
    int64_t D,
    float scale,
    int causal);
void lggpu_uma_gqa_attention_f16kv_f32(
    const float* q,
    const uint16_t* k,
    const uint16_t* v,
    float* out,
    int64_t B,
    int64_t Hq,
    int64_t Hkv,
    int64_t S,
    int64_t T,
    int64_t T_stride,
    int64_t D,
    float scale,
    int causal);
void lggpu_uma_w4a32_mm_f32(
    const float* xp,
    const uint8_t* wp,
    const float* sp,
    float* yp,
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t group_size);
void lggpu_uma_dequant_tp_i8_f32(
    const int8_t* w,
    const float* scale,
    float* b_dst,
    int64_t k_src,
    int64_t k_off,
    int64_t kc,
    int64_t n_off,
    int64_t nc);
void lggpu_uma_dequant_tp_i4_f32(
    const uint8_t* w_packed,
    const float* scales,
    float* b_dst,
    int64_t k_src,
    int64_t group_size,
    int64_t k_off,
    int64_t kc,
    int64_t n_off,
    int64_t nc);
void lggpu_uma_quant_rowwise_f32_i8(
    const float* x,
    int8_t* q_out,
    float* a_scale,
    int64_t m,
    int64_t k);
void lggpu_uma_pack_a_i8(
    const int8_t* a,
    int64_t m_real,
    int64_t m_pad,
    int64_t k_src,
    int64_t k_off,
    int64_t kc,
    int kb_stride,
    int32_t* packed);
void lggpu_uma_pack_b_nk_i8(
    const int8_t* w_nk,
    int64_t n_off,
    int64_t nc_real,
    int64_t nc_pad,
    int64_t k_src,
    int64_t k_off,
    int64_t kc,
    int kb_stride,
    int32_t* packed);
void lggpu_uma_dequant_c_i32_f32(
    const int32_t* acc,
    const float* a_scale,
    const float* w_scale,
    float* out,
    int64_t m,
    int64_t n_total,
    int64_t n_off,
    int64_t nc);
void lggpu_uma_quant_rowwise_slice_f32_i8(
    const float* x,
    int8_t* q_out,
    float* a_scale,
    int64_t m,
    int64_t k_src,
    int64_t k_off,
    int64_t kc);
void lggpu_uma_pack_b_nk_i4_to_i8(
    const uint8_t* w_packed,
    const float* scales,
    int64_t group_size,
    int64_t n_off,
    int64_t nc_real,
    int64_t nc_pad,
    int64_t k_src,
    int64_t k_off,
    int64_t kc,
    int kb_stride,
    int32_t* packed,
    float* w_chunk_scale);
void lggpu_uma_dequant_c_i32_f32_acc(
    const int32_t* c_dev,
    int64_t c_stride,
    const float* a_scale,
    const float* w_scale,
    float* out,
    int64_t m,
    int64_t n_total,
    int64_t n_off,
    int64_t nc,
    int accumulate);
void lggpu_uma_silu_f32(const float* xp, float* yp, int64_t n);
void lggpu_uma_im2col_2d_f32(
    const float* in,
    float* col,
    int64_t ic,
    int64_t H,
    int64_t W,
    int64_t kh,
    int64_t kw,
    int64_t sh,
    int64_t sw,
    int64_t ph,
    int64_t pw,
    int64_t oh,
    int64_t ow,
    int64_t row_start,
    int64_t row_count);
void lggpu_uma_im2col_1d_f32(
    const float* in,
    float* col,
    int64_t ic,
    int64_t L,
    int64_t kl,
    int64_t sl,
    int64_t pl,
    int64_t ol,
    int64_t row_start,
    int64_t row_count);
void lggpu_uma_col_to_nchw_bias_f32(
    const float* gemm_out,
    const float* bias,
    float* out,
    int64_t oc,
    int64_t ohw,
    int64_t row_start,
    int64_t row_count);
void lggpu_uma_native_layer_norm_f32(
    const float* xp,
    const float* wp,
    const float* bp,
    float* yp,
    float* mean_out,
    float* rstd_out,
    int64_t rows,
    int64_t d,
    double eps);
void lggpu_uma_native_group_norm_f32(
    const float* xp,
    const float* wp,
    const float* bp,
    float* yp,
    float* mean_out,
    float* rstd_out,
    int64_t N,
    int64_t C,
    int64_t HxW,
    int64_t G,
    double eps);
void lggpu_uma_upsample_nearest2d_f32(
    const float* src,
    float* dst,
    int64_t N,
    int64_t C,
    int64_t IH,
    int64_t IW,
    int64_t OH,
    int64_t OW);
void lggpu_uma_im2col_2d_dil_f32(
    const float* in,
    float* col,
    int64_t ic,
    int64_t H,
    int64_t W,
    int64_t kh,
    int64_t kw,
    int64_t sh,
    int64_t sw,
    int64_t ph,
    int64_t pw,
    int64_t dh,
    int64_t dw,
    int64_t oh,
    int64_t ow,
    int64_t row_start,
    int64_t row_count);
void lggpu_uma_im2col_1d_dil_f32(
    const float* in,
    float* col,
    int64_t ic,
    int64_t L,
    int64_t kl,
    int64_t sl,
    int64_t pl,
    int64_t dl,
    int64_t ol,
    int64_t row_start,
    int64_t row_count);
void lggpu_uma_col2im_1d_f32(
    const float* col,
    const float* bias,
    float* out,
    int64_t oc,
    int64_t ol,
    int64_t il,
    int64_t kl,
    int64_t sl,
    int64_t pl,
    int64_t dl,
    int64_t row_start,
    int64_t row_count,
    int init_out);
void lggpu_uma_col2im_2d_f32(
    const float* col,
    const float* bias,
    float* out,
    int64_t oc,
    int64_t oh,
    int64_t ow,
    int64_t ih,
    int64_t iw,
    int64_t kh,
    int64_t kw,
    int64_t sh,
    int64_t sw,
    int64_t ph,
    int64_t pw,
    int64_t dh,
    int64_t dw,
    int64_t row_start,
    int64_t row_count,
    int init_out);
void lggpu_uma_depthwise_conv2d_f32(
    const float* in,
    const float* w,
    const float* bias,
    float* out,
    int64_t N,
    int64_t IC,
    int64_t mult,
    int64_t H,
    int64_t W,
    int64_t KH,
    int64_t KW,
    int64_t sh,
    int64_t sw,
    int64_t ph,
    int64_t pw,
    int64_t dh,
    int64_t dw,
    int64_t OH,
    int64_t OW);
void lggpu_uma_depthwise_conv1d_f32(
    const float* in,
    const float* w,
    const float* bias,
    float* out,
    int64_t N,
    int64_t IC,
    int64_t mult,
    int64_t L,
    int64_t KL,
    int64_t sl,
    int64_t pl,
    int64_t dl,
    int64_t OL);
void lggpu_uma_w4a32_dx_f32(
    const float* dy,
    const uint8_t* wp,
    const float* sp,
    float* dx,
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t group_size);
void lggpu_uma_w8a32_dx_f32(
    const float* dy,
    const int8_t* wp,
    const float* sp,
    float* dx,
    int64_t m,
    int64_t n,
    int64_t k);
void lggpu_uma_pack_b_kn_i4_to_i8(
    const uint8_t* w_packed,
    const float* scales,
    int64_t group_size,
    int64_t col_off,
    int64_t nc_real,
    int64_t nc_pad,
    int64_t k_src,
    int64_t row_off,
    int64_t kc,
    int kb_stride,
    int32_t* packed,
    float* w_chunk_scale);
void lggpu_uma_pack_b_kn_i8(
    const int8_t* w_i8,
    int64_t col_off,
    int64_t nc_real,
    int64_t nc_pad,
    int64_t k_src,
    int64_t row_off,
    int64_t kc,
    int kb_stride,
    int32_t* packed);
void lggpu_uma_quant_rowwise_scaled_slice_f32_i8(
    const float* dy,
    const float* w_scale,
    int8_t* q_out,
    float* a_scale,
    int64_t m,
    int64_t n_src,
    int64_t n_off,
    int64_t nc);
}

namespace at::native::lggpu {
// ----------------------------------------------------------------
// configuration

// ----------------------------------------------------------------
// configuration Every environment knob this backend reads, resolved once, in
// one place.
//
// Why this exists: the 93 std::getenv calls it replaces were scattered over
// every dispatch path (13 for one knob alone), so nothing could list the
// switches, check a value, or convert it once -- and each call is a linear scan
// of `environ` on paths measured in tens of microseconds
// (work/torch-lg200-code-review-20261130.md section 2.3).  Reading at first use
// keeps the old "the environment is decided before the first op" behaviour, and
// every field names its variable so the set is enumerable from one screen.
inline const char* Env(const char* name) {
  return std::getenv(name);
}

// Absent -> false; present -> the first byte is `c` (an empty value is not
// `c`).
inline bool EnvFirstIs(const char* name, char c) {
  const char* v = Env(name);
  return v != nullptr && v[0] == c;
}

inline bool EnvPresent(const char* name) {
  return Env(name) != nullptr;
}

// Present and explicitly not zero.  This is the convention behind `LGGPU_...=0`
// disables a default-on feature.
inline bool EnvSetNotZero(const char* name) {
  const char* v = Env(name);
  return v != nullptr && v[0] != '0';
}

// Present, non-empty, and not zero -- the stricter form some knobs use to tell
// "the user asked for this" from "the variable happened to exist".
inline bool EnvOn(const char* name) {
  const char* v = Env(name);
  return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline long EnvLong(const char* name, long dflt = 0) {
  const char* v = Env(name);
  return v != nullptr ? std::strtol(v, nullptr, 0) : dflt;
}

inline unsigned long EnvUL(const char* name, unsigned long dflt = 0) {
  const char* v = Env(name);
  return v != nullptr ? std::strtoul(v, nullptr, 0) : dflt;
}

inline unsigned long long EnvULL(const char* name) {
  const char* v = Env(name);
  return v != nullptr ? std::strtoull(v, nullptr, 0) : 0ull;
}

// Three-state force switch: 0 when the value starts with '0', 1 when it starts
// with '1', -1 (decide from the model) otherwise.  Callers keep their own
// thresholds for the -1 case.
inline int EnvTri(const char* name) {
  const char* v = Env(name);
  if (v == nullptr)
    return -1;
  if (v[0] == '0')
    return 0;
  if (v[0] == '1')
    return 1;
  return -1;
}

struct LggpuConfig {
  LggpuConfig() = default;

  // Kernel images and paths.
  const char* kernel_dir = Env("LGGPU_KERNEL_DIR"); // image directory override
  const char* mm_image = Env("LGGPU_MM_IMAGE");
  const char* w8_image = Env("LGGPU_W8_IMAGE");
  const char* ew_add_image = Env("LGGPU_EW_ADD_IMAGE");
  const char* gf32_img = Env("LGGPU_GF32_IMG");
  const char* gemv_image = Env("LGGPU_TORCH_GEMV_IMAGE");
  const char* gemv_kernel =
      Env("LGGPU_TORCH_GEMV_KERNEL"); // "v6" keeps the old GEMV shape

  // Allocator / BO pool.
  long free_mb = EnvLong("LGGPU_TORCH_FREE_MB"); // >0 caps the retained list
  bool bo_disabled = EnvFirstIs("LGGPU_TORCH_BO", '0');
  bool bo_trace = EnvPresent("LGGPU_TORCH_BO_TRACE");
  bool vram_trace = EnvPresent("LGGPU_TORCH_VRAM_TRACE");
  bool gemv_vram = !EnvFirstIs("LGGPU_TORCH_GEMV_VRAM", '0'); // on unless =0
  long vram_chunk_mb = EnvLong("LGGPU_TORCH_VRAM_CHUNK_MB");
  long pack_cap_mb = EnvLong("LGGPU_TORCH_PACK_CAP_MB");

  // Submission.
  bool async = EnvFirstIs("LGGPU_TORCH_ASYNC", '1');
  bool async_ring = !EnvFirstIs("LGGPU_TORCH_ASYNC_RING", '0'); // on unless =0
  long slot = EnvLong("LGGPU_TORCH_SLOT", -1); // -1 = leave the slot alone
  unsigned long long code_va = EnvULL("LGGPU_TORCH_CODE_VA");
  bool trace_slot = EnvPresent("LGGPU_TORCH_TRACE_SLOT");
  bool defer = EnvPresent("LGGPU_TORCH_DEFER");

  // Dispatch shape.
  long lds = EnvLong("LGGPU_TORCH_LDS"); // >0 overrides the declaration
  long gf32_lds = EnvLong("LGGPU_GF32_LDS");
  bool sm_zero =
      EnvPresent("LGGPU_TORCH_SM_ZERO"); // =1 keeps the 128 KiB memset
  bool gf32_sm_zero = EnvPresent("LGGPU_GF32_SM_ZERO");
  bool no_patch = EnvPresent("LGGPU_TORCH_NO_PATCH");
  unsigned long priv = EnvUL("LGGPU_TORCH_PRIV");
  bool has_priv = EnvPresent("LGGPU_TORCH_PRIV");
  bool no_kdepth = EnvOn("LGGPU_TORCH_GEMM32_NO_KDEPTH");
  bool prefill_mma = EnvOn("LGGPU_TORCH_PREFILL_MMA");
  bool mma_no_outlier_guard = EnvPresent("LGGPU_TORCH_MMA_NO_OUTLIER_GUARD");
  bool conv_mma = EnvFirstIs("LGGPU_TORCH_CONV_MMA", '1');
  bool no_gpu_conv = EnvPresent("LGGPU_TORCH_NO_GPU_CONV");
  bool dx_mma = !EnvFirstIs("LGGPU_TORCH_DX_MMA", '0'); // on unless =0

  // Diagnostics.
  bool prof = EnvPresent("LGGPU_TORCH_PROF");
  bool gemv_prof = EnvPresent("LGGPU_TORCH_GEMV_PROF");
  bool gemv_trace = EnvPresent("LGGPU_TORCH_GEMV_TRACE");
  bool fallback_trace = EnvOn("LGGPU_FALLBACK_TRACE");
  bool selftest_ew = EnvPresent("LGGPU_EW_SELFTEST");
  bool selftest_gf32 = EnvPresent("LGGPU_GF32_SELFTEST");

  // A/B knobs.
  bool ew_all_waves = EnvPresent("LGGPU_EW_ALL_WAVES");
  bool ew_allow_v4 = EnvPresent("LGGPU_EW_ALLOW_V4");
  bool no_alias = EnvSetNotZero("LGGPU_TORCH_NO_ALIAS");
  bool gf32_force = EnvPresent("LGGPU_GF32_FORCE");
  bool gf32_enable = EnvPresent("LGGPU_GF32_ENABLE");
  int gemv_force = EnvTri("LGGPU_TORCH_GEMV"); // -1 unset, 0 off, 1 on
  bool gemv_u4 = !EnvFirstIs("LGGPU_TORCH_GEMV_U4", '0'); // on unless =0
  long gemv_cols = EnvLong("LGGPU_TORCH_GEMV_COLS");
  bool gemv_npad = EnvSetNotZero("LGGPU_TORCH_GEMV_NPAD");
  long gemv_waves = EnvLong("LGGPU_TORCH_GEMV_WAVES");
  bool fgemm_arg = EnvPresent("LGGPU_TORCH_FGEMM_ARG");
  bool fgemm_gid = EnvPresent("LGGPU_TORCH_FGEMM_GID");
  bool fgemm_w8 = EnvPresent("LGGPU_TORCH_FGEMM_W8");
};

inline const LggpuConfig& Cfg() {
  static const LggpuConfig cfg;
  return cfg;
}

// Every dispatch in this file writes the same "one wave of 32 lanes" geometry
// before launch.  The C struct has no initialisers, so a missed assignment is a
// silently wrong shape; this makes the common shape the default and leaves only
// the per-kernel grid[0] to be set
// (work/torch-lg200-code-review-20261130.md section 2.2).
struct LaunchSpec : lggpu_kcd_launch_spec {
  LaunchSpec() : lggpu_kcd_launch_spec{} {
    grid[1] = 1;
    grid[2] = 1;
    wg[0] = 32;
    wg[1] = 1;
    wg[2] = 1;
  }
};

// Releases the KCD ring slot on scope exit: drain the dispatch armed last, then
// put the shared argument page back on slot 0 for the next caller.  The 12
// hand-written copies of this sequence on `return false` paths were 12 chances
// to leak a slot or leave slot 1 selected; a guard makes every exit use one
// code path (work/torch-lg200-code-review-20261130.md section 2.2).  It holds
// references because `has_prev`/`prev_slot` change as the loop alternates
// slots.
class SlotRelease {
 public:
  SlotRelease(bool dbl, const bool& has_prev, const int& prev_slot)
      : dbl_(dbl), has_prev_(has_prev), prev_slot_(prev_slot) {}
  ~SlotRelease() {
    if (dbl_ && has_prev_)
      lggpu_kcd_launch_wait_slot(static_cast<unsigned>(prev_slot_));
    lggpu_kcd_launch_set_slot(0);
  }
  SlotRelease(const SlotRelease&) = delete;
  SlotRelease& operator=(const SlotRelease&) = delete;

 private:
  const bool dbl_;
  const bool& has_prev_;
  const int& prev_slot_;
};

// ---------------------------------------------------------------- shared
// constants
constexpr uint32_t kEwWorkgroup = 32; // matches the image's max-items field
constexpr uint32_t kEwLds = 512; // smallest value the working paths use
constexpr uint32_t kGF32MaxClaim = 4096;
constexpr int64_t kMmK = 64; // must match #define K in kernels/mm_i8.cl
constexpr size_t kGemv7PackCap = 2048ull << 20;

// The launcher reads a 100-byte geometry record at the end of the kernarg page
// (kernarg_bytes - 100): 48 = item count (u64), 56/64 = 1, 72 = group count,
// 76/80 = 1, 84 = 1 | (groups << 8), 88 = work-group width, 92/96 = 1.  Twelve
// dispatch paths used to write these ten words by hand; keep the encoding here.
inline void WriteGemm32Record(
    uint8_t* base,
    uint32_t rec,
    uint64_t items,
    uint32_t groups,
    uint32_t wg) {
  auto u32 = [&](uint32_t off, uint32_t v) {
    std::memcpy(base + rec + off, &v, 4);
  };
  auto u64 = [&](uint32_t off, uint64_t v) {
    std::memcpy(base + rec + off, &v, 8);
  };
  u64(48, items);
  u64(56, 1);
  u64(64, 1);
  u32(72, groups);
  u32(76, 1);
  u32(80, 1);
  u32(84, 1u | ((groups & 0xffffu) << 8));
  u32(88, wg);
  u32(92, 1);
  u32(96, 1);
}

// ---------------------------------------------------------------- shared state
struct BoCtx {
  uint64_t handle = 0;
  uint64_t va = 0;
  uint64_t size = 0;
  void* cpu = nullptr;
  bool vram_suballoc = false;
};
struct KcdPool {
  std::mutex mu;
  bool tried = false;
  bool ok = false;
  int drm_fd = -1;
  lggpu_kcd_device* dev = nullptr; // the launcher's device, NOT a second one
  uint64_t next_va =
      0x900000000ull; // 36 GiB: above the launcher's fixed windows
  std::string why;
  std::vector<BoCtx*> g_free; // freed BOs kept for reuse (see alloc/free_ctx)
  // VA windows of BOs too large to keep in g_free (which stops at 64 MiB).
  // Without this, every such BO hands its memory back to the driver but LOSES
  // its address, and next_va only moves forward: measured with pool_state(),
  // one 233 MB allocation advanced it 0x900000000 -> 0x90e900000 and a second
  // one to 0x91d200000, i.e. 233 MB of address space burned per use (G7-perf.md
  // 43).  A decoder frees 27-233 MB BOs constantly, which is how the pool
  // walked to 42 GB before an allocation failed with ENOMEM (42.1).  Keeping
  // the windows lets the same address be handed out again.
  std::vector<std::pair<uint64_t, uint64_t>> va_free; // (va, size), first fit
  size_t g_free_bytes = 0; // retained VA in g_free (see FreeListBudget)

  // Byte budget for g_free.  Never set => SIZE_MAX => current behaviour
  // exactly. LGGPU_TORCH_FREE_MB=64 makes the pool hand memory back to the
  // driver once the retained set exceeds 64 MiB, which is the prerequisite for
  // a small pack cap to actually relieve pressure (G7-perf.md 36).
  static size_t FreeListBudget() {
    static const size_t cached = [] {
      const long mb = Cfg().free_mb;
      if (mb > 0) {
        fprintf(stderr, "lggpu: free-list budget set to %ld MiB\n", mb);
        return static_cast<size_t>(mb) << 20;
      }
      return SIZE_MAX;
    }();
    return cached;
  }

  static constexpr uint64_t kAlign =
      0x4000ull; // driver requires 16 KiB alignment

  bool init_locked() {
    if (tried)
      return ok;
    tried = true;
    if (Cfg().bo_disabled) {
      why = "LGGPU_TORCH_BO=0";
      return false;
    }
    drm_fd = open("/dev/dri/renderD128", O_RDWR);
    if (drm_fd < 0) {
      why = "open(/dev/dri/renderD128) failed";
      return false;
    }
    if (lggpu_kcd_launch_prepare(drm_fd) != 0) {
      // Buffers must be allocated through the same device the queue resolves
      // (lggpu_kcd_internal.h EnsureBo: a second lggpu_kcd_device initialises
      // but its buffers are not the ones the CP sees, and the kernel writes
      // nowhere), so take the launcher's device instead of making our own.
      // Do NOT close the kfd on the failure path: loonggpu_vm_fini can block
      // forever there.  Leaking one fd for the lifetime of the process is the
      // cheap side of that trade.
      why = "lggpu_kcd_launch_prepare failed (no VM)";
      return false;
    }
    dev = lggpu_kcd_launch_device();
    if (dev == nullptr) {
      why = "lggpu_kcd_launch_device() returned null";
      return false;
    }
    ok = true;
    fprintf(
        stderr,
        "lggpu: KCD pool up (gpu_id=%u gpuvm_base=0x%llx)\n",
        dev->gpu_id,
        (unsigned long long)dev->gpuvm_base);
    return true;
  }

  BoCtx* alloc(size_t n) {
    std::lock_guard<std::mutex> lock(mu);
    if (!init_locked())
      return nullptr;
    if (n == 0)
      n = 1;
    const uint64_t size = (uint64_t(n) + kAlign - 1) & ~(kAlign - 1);
    // Reuse a freed BO of adequate size.  Each fresh BO costs ioctls on
    // /dev/kcd, and interleaving those with dispatches is one of the remaining
    // suspects for the ~100 ms per-dispatch stall, so the cache is also the
    // experiment: if ops get fast when the allocator stops issuing ioctls, the
    // allocator was the trigger.
    for (size_t i = 0; i < g_free.size(); ++i) {
      if (g_free[i]->size >= size) {
        BoCtx* reuse = g_free[i];
        g_free.erase(g_free.begin() + i);
        g_free_bytes -= reuse->size;
        std::memset(reuse->cpu, 0, static_cast<size_t>(size));
        return reuse;
      }
    }
    // Re-use a freed VA window before walking the bump pointer forward.  First
    // fit is enough: the sizes that recur in a decoder are a handful of shapes,
    // so an exact or slightly larger window is almost always available.
    // Consuming the whole window wastes the remainder, which is cheaper than
    // losing the address entirely.
    for (size_t i = 0; i < va_free.size(); ++i) {
      if (va_free[i].second >= size) {
        const uint64_t va = va_free[i].first;
        const uint64_t win = va_free[i].second;
        va_free.erase(va_free.begin() + static_cast<long>(i));
        int vrc = 0;
        for (int attempt = 0; attempt < 2; ++attempt) {
          lggpu_kcd_bo vbo{};
          vrc = lggpu_kcd_alloc_gtt(dev, &vbo, va, size);
          if (vrc == 0) {
            std::memset(vbo.cpu, 0, static_cast<size_t>(size));
            auto* vctx = new BoCtx{vbo.alloc_handle, vbo.gpu_va, size, vbo.cpu};
            if (Cfg().bo_trace) {
              fprintf(
                  stderr,
                  "lggpu: TORCH_BO va=0x%llx size=%llu (recycled window)\n",
                  (unsigned long long)vctx->va,
                  (unsigned long long)vctx->size);
            }
            return vctx;
          }
          break;
        }
        (void)vrc;
        (void)win;
        break; // window is unusable; fall through to the bump pointer
      }
    }
    int last_rc = 0;
    for (int attempt = 0; attempt < 2; ++attempt) {
      lggpu_kcd_bo bo{};
      uint64_t va = (next_va + kAlign - 1) & ~(kAlign - 1);
      last_rc = lggpu_kcd_alloc_gtt(dev, &bo, va, size);
      if (last_rc != 0) {
        // A VA can be taken (another client of this VM); skip a window and
        // retry.
        next_va = va + size + (64ull << 20);
        continue;
      }
      next_va = va + size;
      std::memset(bo.cpu, 0, size);
      auto* ctx = new BoCtx{bo.alloc_handle, bo.gpu_va, size, bo.cpu};
      if (Cfg().bo_trace) {
        fprintf(
            stderr,
            "lggpu: TORCH_BO va=0x%llx size=%llu handle=%llu cpu=%p\n",
            (unsigned long long)ctx->va,
            (unsigned long long)ctx->size,
            (unsigned long long)ctx->handle,
            ctx->cpu);
      }
      return ctx;
    }
    // The driver refused both windows and we were throwing the return code
    // away, so a failed allocation could not be told apart from "out of VA" or
    // "out of GTT".  Say it once per process with the rc: that is what answers
    // "why did the 233 MB lm_head pack not fit" (G7-perf.md 42).
    // alloc_ceiling.py shows the pool is happy to hand out 3584 MB in 128 MB
    // steps, so this is not a simple size ceiling.
    static size_t g_alloc_fail = 0;
    ++g_alloc_fail;
    if (g_alloc_fail == 1) {
      fprintf(
          stderr,
          "lggpu: TORCH_BO alloc failed size=%llu rc=%d at va=0x%llx "
          "(first failure; further ones are silent)\n",
          (unsigned long long)size,
          last_rc,
          (unsigned long long)next_va);
    }
    return nullptr;
  }

  void free_ctx(BoCtx* ctx) {
    if (!ctx)
      return;
    std::lock_guard<std::mutex> lock(mu);
    // Keep small buffers for reuse (see alloc); the cap bounds the retained VA.
    // Cached up to 64 MiB: a fresh KCD BO costs ioctls that stall the queue for
    // ~100 ms, and a 1024x1024 int32 output is 4 MiB -- with the old 1 MiB cap
    // every such op paid that stall again (measured: the op took 277 ms while
    // clear+pack+dispatch inside it totalled 7.4 ms).
    if (dev != nullptr && g_free.size() < 64 && ctx->size <= (64u << 20)) {
      g_free.push_back(ctx);
      g_free_bytes += ctx->size;
      // BYTE BUDGET.  Without one this list retains up to 64 x 64 MiB of VA
      // inside the process, so a pack-cache eviction (g_pool.free_ctx) only
      // MOVES the memory: G7-perf.md 35.2 measured that dropping
      // LGGPU_TORCH_PACK_CAP_MB from 1536 to 1024 changed neither the repack
      // count nor the peak RSS, and below 512 it cost 2.8x. With a budget the
      // oldest entries are really returned to the driver, which is what makes a
      // smaller pack cap able to give RAM back.  Default: no budget
      // (unchanged).
      while (g_free_bytes > FreeListBudget() && g_free.size() > 1) {
        BoCtx* victim = g_free.front(); /* oldest first: back() kept the newest */
        g_free.erase(g_free.begin());
        g_free_bytes -= victim->size;
        lggpu_kcd_bo vbo{};
        vbo.alloc_handle = victim->handle;
        vbo.gpu_va = victim->va;
        vbo.size = victim->size;
        vbo.cpu = victim->cpu;
        lggpu_kcd_free_unmap(dev, &vbo);
        // Same as the path below: the windows are reusable even though the
        // memory is gone, and dropping them here walked next_va out of range.
        if (va_free.size() < 256)
          va_free.emplace_back(victim->va, victim->size);
        delete victim;
      }
      return;
    }
    lggpu_kcd_bo bo{};
    bo.alloc_handle = ctx->handle;
    bo.gpu_va = ctx->va;
    bo.size = ctx->size;
    bo.cpu = ctx->cpu;
    if (dev)
      lggpu_kcd_free_unmap(dev, &bo);
    // Keep the address (not the memory) so the next allocation of this size
    // does not advance next_va.  Bounded: a model touches a handful of sizes,
    // and unbounded growth here would be its own leak.
    if (va_free.size() < 256)
      va_free.emplace_back(ctx->va, ctx->size);
    delete ctx;
  }

  // Read-only introspection for the VA question (G7-perf.md 43).  next_va only
  // ever moves forward, and anything above the 64 MiB reuse limit is freed to
  // the driver without its window being recorded anywhere, so this is the
  // number that shows the pool walking out of usable VA rather than running out
  // of memory.
  uint64_t next_va_snapshot() {
    std::lock_guard<std::mutex> lock(mu);
    return next_va;
  }
  size_t free_entries() {
    std::lock_guard<std::mutex> lock(mu);
    return g_free.size();
  }
  size_t free_bytes() {
    std::lock_guard<std::mutex> lock(mu);
    return g_free_bytes;
  }

  lggpu_kcd_device* ensure_dev() {
    std::lock_guard<std::mutex> lock(mu);
    return init_locked() ? dev : nullptr;
  }
};
extern KcdPool g_pool;
void InvalidateGemv7PacksForBo(const BoCtx* bo);
void InvalidateConvI8CacheForRange(uintptr_t lo, uintptr_t hi);
struct VramWeightPool {
  struct Chunk {
    lggpu_kcd_bo bo{};
    size_t used = 0;
  };
  std::mutex mu;
  std::vector<Chunk> chunks;
  std::vector<BoCtx*> free_slices;
  uint64_t next_va = 0xD00000000ull;
  size_t chunk_bytes_total = 0;
  size_t used_bytes_total = 0;
  bool exhausted = false;

  static constexpr uint64_t kVaEnd = 0xF00000000ull;
  static constexpr uint64_t kVaStep = 256ull << 20; // 256 MiB VRAM alignment
  static constexpr size_t kSubAlign = 4096; // page + 128 B cache-line aligned

  static bool Enabled() {
    return Cfg().gemv_vram;
  }

  static size_t ChunkBytes() {
    static const size_t cached = [] {
      const long mb = Cfg().vram_chunk_mb;
      return (mb >= 16 && mb <= 256) ? (static_cast<size_t>(mb) << 20)
                                     : (256ull << 20);
    }();
    return cached;
  }

  BoCtx* alloc(size_t n) {
    if (!Enabled() || n == 0)
      return nullptr;
    const size_t size = (n + kSubAlign - 1) & ~(kSubAlign - 1);
    const size_t kChunk = ChunkBytes();
    if (size > kChunk)
      return nullptr;

    std::lock_guard<std::mutex> lock(mu);
    // 1. Reuse an evicted VRAM sub-slice of matching or larger size (first
    // fit).
    for (size_t i = 0; i < free_slices.size(); ++i) {
      if (free_slices[i]->size >= size) {
        BoCtx* reuse = free_slices[i];
        free_slices.erase(free_slices.begin() + static_cast<long>(i));
        used_bytes_total += reuse->size;
        return reuse;
      }
    }
    // 2. First-fit across already-open VRAM chunks so small layer weights pack
    //    into leftover space instead of burning extra 256 MiB chunks.
    for (Chunk& c : chunks) {
      if (c.used + size <= c.bo.size) {
        auto* ctx = new BoCtx{};
        ctx->handle = 0;
        ctx->va = c.bo.gpu_va + c.used;
        ctx->size = size;
        ctx->cpu = static_cast<uint8_t*>(c.bo.cpu) + c.used;
        ctx->vram_suballoc = true;
        c.used += size;
        used_bytes_total += size;
        return ctx;
      }
    }
    if (exhausted)
      return nullptr;

    // 3. Open a new 256 MiB-aligned VRAM chunk.  Do NOT memset: VRAM host write
    //    is ~0.7 GB/s and PackGemv7 overwrites every byte of the weight.
    lggpu_kcd_device* dev = g_pool.ensure_dev();
    if (dev == nullptr)
      return nullptr;
    const bool trace = Cfg().vram_trace || Cfg().bo_trace;

    // Try kChunk first; if the remaining BIOS VRAM is smaller than kChunk but
    // still fits this weight, try halving down to 64 MiB.  The floor is capped
    // by kChunk: with LGGPU_TORCH_VRAM_CHUNK_MB=16/32 every candidate was below
    // 64 MiB, so nothing was ever attempted, last_rc kept its -ENOMEM seed and
    // the pool marked itself exhausted on the first allocation.
    const size_t floor_chunk = kChunk < (64ull << 20) ? kChunk : (64ull << 20);
    size_t try_sizes[3] = {kChunk, kChunk / 2, kChunk / 4};
    int last_rc = -ENOMEM;
    while (next_va + kVaStep <= kVaEnd) {
      const uint64_t va = next_va;
      next_va += kVaStep;
      for (size_t want_chunk : try_sizes) {
        if (want_chunk < size || want_chunk < floor_chunk)
          continue;
        lggpu_kcd_bo bo{};
        last_rc = lggpu_kcd_alloc_vram(dev, &bo, va, want_chunk);
        if (last_rc == 0) {
          if (trace) {
            fprintf(
                stderr,
                "lggpu: VRAM_CHUNK va=0x%llx size=%zu MiB chunks=%zu\n",
                (unsigned long long)bo.gpu_va,
                want_chunk >> 20,
                chunks.size() + 1);
          }
          chunks.push_back(Chunk{bo, size});
          chunk_bytes_total += want_chunk;
          used_bytes_total += size;
          auto* ctx = new BoCtx{};
          ctx->handle = 0;
          ctx->va = bo.gpu_va;
          ctx->size = size;
          ctx->cpu = bo.cpu;
          ctx->vram_suballoc = true;
          return ctx;
        }
        // Only retry smaller chunk size on ENOMEM; on EINVAL/EEXIST skip this
        // VA slot.
        if (last_rc != -ENOMEM)
          break;
      }
      if (last_rc == -ENOMEM) {
        exhausted = true;
        if (trace) {
          fprintf(
              stderr,
              "lggpu: VRAM_POOL exhausted at %zu MiB (%zu chunks, want=%zu B, rc=%d); "
              "remaining packs fall back to GTT\n",
              chunk_bytes_total >> 20,
              chunks.size(),
              size,
              last_rc);
        }
        break;
      }
    }
    return nullptr;
  }

  void free_slice(BoCtx* ctx) {
    if (!ctx)
      return;
    std::lock_guard<std::mutex> lock(mu);
    if (used_bytes_total >= ctx->size)
      used_bytes_total -= ctx->size;
    free_slices.push_back(ctx);
  }

  std::tuple<uint64_t, uint64_t, uint64_t> state() {
    std::lock_guard<std::mutex> lock(mu);
    return {
        static_cast<uint64_t>(chunk_bytes_total),
        static_cast<uint64_t>(used_bytes_total),
        static_cast<uint64_t>(chunks.size())};
  }
};
extern VramWeightPool g_vram_pool;
// Wait for everything the host may not have seen yet: deferred elementwise
// bitmaps, then the dispatch armed on the current slot.  Exported to Python as
// torch.ops.torch_lggpu.synchronize and called by the device guard below.
// Defined in lggpu_core.cpp.  Declared ahead of the allocator because the BO
// deleter has to drain before a freed BO can be handed to the next allocation.
void lggpu_torch_synchronize();
// Gate for host-side UMA access (reading or writing a BO's CPU mapping, or
// wrapping it as a CPU tensor): waits only when async or deferred mode can have
// left a dispatch in flight, so default runs pay one cached bool.
inline void LggpuSyncBeforeHostRead() {
  if (Cfg().defer || Cfg().async || lggpu_kcd_async_mode())
    lggpu_torch_synchronize();
}
// Declared ahead of the allocator: the fallback deleter drops its version stamp.
void ForgetWeightVersion(const void* p);
// Narrower gate for a dying BO: under async the queue only has to be drained if
// some still-armed dispatch actually names this allocation, which is what its
// argument pages answer.  Deferred elementwise bitmaps arm no slot of their own,
// so they keep the unconditional drain.
inline bool LggpuBoFreeNeedsDrain(const BoCtx* bo) {
  if (bo == nullptr)
    return false;
  if (Cfg().defer)
    return true;
  if (!(Cfg().async || lggpu_kcd_async_mode()))
    return false;
  const uint64_t va = bo->va, cpu = reinterpret_cast<uint64_t>(bo->cpu);
  const uint64_t n = static_cast<uint64_t>(bo->size);
  return lggpu_kcd_launch_bo_in_flight(va, va + n) != 0 ||
      lggpu_kcd_launch_bo_in_flight(cpu, cpu + n) != 0;
}
struct LggpuAllocator final : c10::Allocator {
  c10::DataPtr allocate(size_t n) override {
    const c10::Device dev_pe(c10::DeviceType::PrivateUse1, 0);
    if (BoCtx* ctx = g_pool.alloc(n)) {
      return {ctx->cpu, ctx, &LggpuAllocator::bo_deleter, dev_pe};
    }
    void* p = nullptr;
    if (n > 0) {
      if (posix_memalign(&p, 64, n) != 0) {
        TORCH_CHECK(false, "lggpu: posix_memalign(", n, ") failed");
      }
      std::memset(p, 0, n);
    }
    // The context is the allocation itself: c10's UniqueVoidPtr only calls a
    // deleter when the context is non-null, so the null context this used to
    // return leaked every fallback allocation (LGGPU_TORCH_BO=0, or a KCD BO
    // that ran out).  The context is no longer how a BO is recognised --
    // BoOf() matches on the deleter.
    return {p, p, &LggpuAllocator::deleter, dev_pe};
  }
  void copy_data(void* dest, const void* src, size_t count) const override {
    std::memcpy(dest, src, count);
  }
  static void deleter(void* p) {
    // A fallback allocation is never a cache source (the device paths gate on
    // BoOf), but its address can still be in the version table; drop the entry
    // or the table grows with every transient host tensor.
    ForgetWeightVersion(p);
    std::free(p);
  }
  static void bo_deleter(void* ctx) {
    BoCtx* bo = static_cast<BoCtx*>(ctx);
    // Under async/deferred mode a dispatch that writes this BO may still be
    // queued; returning it to the pool would let the next allocation claim the
    // same VA while the old kernel is still running (the MoE pack UAF).  Drain
    // only when a still-armed dispatch names this allocation.  Measured
    // 2026-12-01: the unconditional drain was NOT expensive when the ring is
    // empty (13.4 us per free either way), so this narrows a correctness-relevant
    // wait rather than buying throughput; the 265 ms figure from the early probe
    // was a genuinely needed drain, not serialisation.
    if (LggpuBoFreeNeedsDrain(bo))
      lggpu_torch_synchronize();
    InvalidateGemv7PacksForBo(bo);
    g_pool.free_ctx(bo);
  }
};
extern LggpuAllocator g_allocator;
// The one correct way to ask "is this tensor BO-backed": the context alone does
// not answer it (a raw fallback allocation carries its own pointer there so the
// deleter can run), the deleter does.
inline const BoCtx* BoOf(const at::Tensor& t) {
  return t.storage().data_ptr().cast_context<const BoCtx>(
      &LggpuAllocator::bo_deleter);
}
// Version counter of a tensor, for the caches that key on an address: it is the
// only thing that changes when a weight is rewritten without moving.
inline uint32_t LggpuTensorVersion(const at::Tensor& t) {
  return t.unsafeGetTensorImpl()->version_counter().current_version();
}
struct LggpuGuardImpl final : c10::impl::DeviceGuardImplInterface {
  static constexpr c10::DeviceType static_type = c10::DeviceType::PrivateUse1;

  c10::DeviceType type() const override {
    return static_type;
  }

  c10::Device exchangeDevice(c10::Device d) const override {
    TORCH_CHECK(d.is_privateuseone(), "Expected a PrivateUse1 device, got ", d);
    TORCH_CHECK(d.index() == 0, "LG200 has exactly one device (index 0)");
    return c10::Device(static_type, 0);
  }
  c10::Device getDevice() const override {
    return c10::Device(static_type, 0);
  }
  void setDevice(c10::Device d) const override {
    TORCH_CHECK(
        d.is_privateuseone() && d.index() == 0,
        "LG200 has exactly one device (index 0)");
  }
  void uncheckedSetDevice(c10::Device) const noexcept override {}

  c10::Stream getStream(c10::Device) const noexcept override {
    return c10::Stream(c10::Stream::DEFAULT, c10::Device(static_type, 0));
  }
  c10::Stream getNewStream(c10::Device d, int) const override {
    return getStream(d);
  }
  c10::Stream getDefaultStream(c10::Device d) const override {
    return getStream(d);
  }
  c10::Stream exchangeStream(c10::Stream s) const noexcept override {
    return s;
  }
  c10::DeviceIndex deviceCount() const noexcept override {
    return 1;
  }
  c10::DeviceCapability getDeviceCapability(c10::Device) const override {
    return c10::DeviceCapability();
  }
  void synchronizeStream(const c10::Stream&) const override {
    lggpu_torch_synchronize();
  }
};
struct LggpuHooksInterface final : public ::at::PrivateUse1HooksInterface {
  void init() const override {}
  // Without this the base default calls FAIL_PRIVATEUSE1HOOKS_FUNC, so every
  // resize_ that has to grow a storage threw "not implemented".  Same contract
  // as resize_bytes_cpu (aten/src/ATen/native/Resize.cpp:93): refuse a
  // non-resizable storage, preserve the smaller of old/new, and take the new
  // size into the storage.  resize_bytes_nocuda does NOT do the set_nbytes for
  // PrivateUse1 -- the CPU branch does it inside resize_bytes_cpu -- so a hook
  // that only swaps the DataPtr leaves storage.nbytes() at the old value and
  // every later "is this storage big enough" check reads it as too small.
  void resizePrivateUse1Bytes(
      const c10::Storage& storage,
      size_t newsize) const override {
    TORCH_CHECK(
        storage.resizable(), "Trying to resize storage that is not resizable");
    c10::DataPtr dptr = g_allocator.allocate(newsize);
    TORCH_CHECK(
        dptr.get() != nullptr || newsize == 0,
        "lggpu: could not grow a private-use1 storage to ",
        newsize,
        " bytes");
    if (newsize > 0 && storage.data() != nullptr) {
      // The old contents sit in a host mapping a dispatch may still be writing;
      // read it only after the queue is drained.
      LggpuSyncBeforeHostRead();
      std::memcpy(dptr.get(), storage.data(), std::min(newsize, storage.nbytes()));
    }
    storage.set_data_ptr_noswap(std::move(dptr));
    storage.set_nbytes(newsize);
  }
  bool hasPrimaryContext(::c10::DeviceIndex) const override {
    return true;
  }
  bool isBuilt() const override {
    return true;
  }
  bool isAvailable() const override {
    return true;
  }
  ::c10::DeviceIndex deviceCount() const override {
    return 1;
  }
  void setCurrentDevice(::c10::DeviceIndex d) const override {
    TORCH_CHECK(d == 0, "LG200 has exactly one device (index 0)");
  }
  ::c10::DeviceIndex getCurrentDevice() const override {
    return 0;
  }
  ::c10::DeviceIndex exchangeDevice(::c10::DeviceIndex d) const override {
    TORCH_CHECK(d == 0, "LG200 has exactly one device (index 0)");
    return 0;
  }
  ::c10::DeviceIndex maybeExchangeDevice(::c10::DeviceIndex) const override {
    return 0;
  }
};
struct EwImage {
  bool loaded = false;
  uint32_t version = 0;
  uint32_t arg_count = 0;
  uint32_t patch_count = 0;
  uint32_t kernarg_bytes = 0;
  uint32_t sgpr = 0;
  uint32_t vgpr = 0;
  uint32_t insn_bytes = 0;
  uint32_t code_start_word = 0;
  uint64_t code_va = 0;
  BoCtx* code_bo = nullptr;
  // The header (arg records and patch records) stays on the host: the code BO
  // holds instructions only, so reading records out of it would read code
  // bytes.
  std::vector<uint32_t> header;
};
struct EwImageSlot {
  std::string path;
  EwImage img;
};
extern std::vector<EwImageSlot> g_ew_images;
struct MmImage {
  bool loaded = false;
  uint32_t version = 0;
  uint32_t arg_count = 0;
  uint32_t kernarg_bytes = 0;
  uint32_t sgpr = 0;
  uint32_t vgpr = 0;
  uint32_t code_start_word = 0;
  uint32_t insn_bytes = 0;
  uint64_t code_va = 0;
  BoCtx* code_bo = nullptr;
  BoCtx* slot_code_bo[LGGPU_KCD_RING_SLOTS] = {};
  std::vector<uint8_t> raw_bytes;
  std::vector<uint32_t> header;
};
extern MmImage g_mm;
extern MmImage g_w8;
struct Fp32TpEntry {
  const float* src = nullptr;
  int64_t k = 0, n = 0;
  std::vector<float> data;
  uint64_t stamp = 0;
};
struct Fp32TpCache {
  std::vector<Fp32TpEntry> entries;
  size_t total_bytes = 0;
  uint64_t clock = 0;
  static constexpr size_t kCapBytes = 256ull << 20;

  const float* get(const float* bp, int64_t k, int64_t n) {
    for (auto& e : entries) {
      if (e.src == bp && e.k == k && e.n == n) {
        e.stamp = ++clock;
        return e.data.data();
      }
    }
    const size_t want =
        static_cast<size_t>(k) * static_cast<size_t>(n) * sizeof(float);
    while (!entries.empty() && total_bytes + want > kCapBytes) {
      size_t lru = 0;
      for (size_t i = 1; i < entries.size(); ++i) {
        if (entries[i].stamp < entries[lru].stamp)
          lru = i;
      }
      total_bytes -= entries[lru].data.size() * sizeof(float);
      entries.erase(entries.begin() + static_cast<long>(lru));
    }
    Fp32TpEntry ent;
    ent.src = bp;
    ent.k = k;
    ent.n = n;
    ent.data.resize(static_cast<size_t>(k) * static_cast<size_t>(n));
    lggpu_uma_transpose_f32(bp, ent.data.data(), n, k);
    ent.stamp = ++clock;
    total_bytes += want;
    entries.push_back(std::move(ent));
    return entries.back().data.data();
  }

  void invalidate_range(uintptr_t lo, uintptr_t hi) {
    for (size_t i = 0; i < entries.size();) {
      const uintptr_t p = reinterpret_cast<uintptr_t>(entries[i].src);
      if (p >= lo && p < hi) {
        total_bytes -= entries[i].data.size() * sizeof(float);
        entries.erase(entries.begin() + static_cast<long>(i));
      } else {
        ++i;
      }
    }
  }
};
extern Fp32TpCache g_fp32_tp_cache;
struct Gemm32Geom {
  uint32_t rows_real = 0, cols = 0, blocks = 0, gmagic = 0, gshift = 0;
  uint32_t groups = 0, items = 0, grid = 0, waves = 1;
};
struct Gemm32Arena {
  MmImage image;
  BoCtx* a[2] = {nullptr, nullptr};
  BoCtx* b[2] = {nullptr, nullptr};
  BoCtx* c[2] = {nullptr, nullptr};
  BoCtx* tickets[2] = {nullptr, nullptr};
  size_t a_bytes[2] = {0, 0}, b_bytes[2] = {0, 0}, c_bytes[2] = {0, 0},
         t_bytes[2] = {0, 0};
};
extern Gemm32Arena g_g32;
struct Gemm32BPackEntry {
  const int8_t* w = nullptr;
  int64_t n_off = 0, nc_real = 0, nc_pad = 0, k_src = 0, k_off = 0, kc = 0;
  int kb_stride = 112;
  BoCtx* bo = nullptr;
  size_t bytes = 0;
  uint64_t stamp = 0;
};
struct Gemm32BPackCache {
  std::vector<Gemm32BPackEntry> entries;
  size_t total_bytes = 0;
  uint64_t clock = 0;
  static constexpr size_t kCapBytes = 256ull << 20;

  BoCtx* get(
      const int8_t* w,
      int64_t n_off,
      int64_t nc_real,
      int64_t nc_pad,
      int64_t k_src,
      int64_t k_off,
      int64_t kc,
      int kb_stride) {
    for (auto& e : entries) {
      if (e.w == w && e.n_off == n_off && e.nc_real == nc_real &&
          e.nc_pad == nc_pad && e.k_src == k_src && e.k_off == k_off &&
          e.kc == kc && e.kb_stride == kb_stride) {
        e.stamp = ++clock;
        return e.bo;
      }
    }
    const size_t want = static_cast<size_t>(nc_pad / 32) * kb_stride * 128 * 4;
    while (!entries.empty() && total_bytes + want > kCapBytes) {
      size_t lru = 0;
      for (size_t i = 1; i < entries.size(); ++i) {
        if (entries[i].stamp < entries[lru].stamp)
          lru = i;
      }
      total_bytes -= entries[lru].bytes;
      g_pool.free_ctx(entries[lru].bo);
      entries.erase(entries.begin() + static_cast<long>(lru));
    }
    BoCtx* bo = g_pool.alloc(want);
    if (bo == nullptr)
      return nullptr;
    lggpu_uma_pack_b_nk_i8(
        w,
        n_off,
        nc_real,
        nc_pad,
        k_src,
        k_off,
        kc,
        kb_stride,
        static_cast<int32_t*>(bo->cpu));
    entries.push_back(Gemm32BPackEntry{
        w,
        n_off,
        nc_real,
        nc_pad,
        k_src,
        k_off,
        kc,
        kb_stride,
        bo,
        want,
        ++clock});
    total_bytes += want;
    return bo;
  }

  void invalidate_range(uintptr_t lo, uintptr_t hi) {
    for (size_t i = 0; i < entries.size();) {
      const uintptr_t p = reinterpret_cast<uintptr_t>(entries[i].w);
      if (p >= lo && p < hi) {
        total_bytes -= entries[i].bytes;
        g_pool.free_ctx(entries[i].bo);
        entries.erase(entries.begin() + static_cast<long>(i));
      } else {
        ++i;
      }
    }
  }
};
extern Gemm32BPackCache g_gemm32_b_cache;
struct FGemm32Arena {
  std::unordered_map<std::string, MmImage> images;
  BoCtx* a = nullptr;
  BoCtx* b = nullptr;
  BoCtx* c = nullptr;
  BoCtx* tickets = nullptr;
  size_t a_bytes = 0, b_bytes = 0, c_bytes = 0, t_bytes = 0;
};
extern FGemm32Arena g_f32;
struct GemvArena {
  MmImage image;
  BoCtx* w = nullptr;
  BoCtx* x = nullptr;
  BoCtx* s = nullptr;
  BoCtx* y = nullptr;
  // Ticket page for v4: each work-group claims its row segment from a counter
  // cell, so the page must be zeroed before every dispatch (a stale page makes
  // the claims start above the segment count and no group does any work).
  BoCtx* tickets = nullptr;
  size_t t_bytes = 0;
  size_t w_bytes = 0, x_bytes = 0, s_bytes = 0, y_bytes = 0;
  int64_t k = 0;
  // Identity of the resident weight tensor, so a decode loop (same weights
  // every token) does not re-upload them.
  const int8_t* last_w = nullptr;
  int64_t last_n = 0, last_k = 0;
};
extern GemvArena g_gemv;
struct Gemv7Pack {
  const int8_t* w = nullptr;
  int64_t n = 0, k = 0, np = 0, k_tier = 0;
  bool u4 = false;
  BoCtx* bo = nullptr;
  size_t bytes = 0;
  uint64_t stamp = 0;
};
struct Gemv13Pack {
  const uint8_t* w = nullptr;
  const float* s = nullptr;
  int64_t n = 0, k = 0, np = 0, k_tier = 0;
  BoCtx* w_bo = nullptr;
  BoCtx* s_bo = nullptr;
  size_t w_bytes = 0;
  size_t s_bytes = 0;
  uint64_t stamp = 0;
};
struct Gemv7Image {
  std::string path;
  MmImage img;
};
struct Gemv7Arena {
  BoCtx* x = nullptr;
  BoCtx* s = nullptr;
  BoCtx* y = nullptr;
  BoCtx* cnt = nullptr;
  size_t x_bytes = 0, s_bytes = 0, y_bytes = 0, cnt_bytes = 0;
  std::vector<Gemv7Image> images;
  std::vector<Gemv7Pack> packs;
  std::vector<Gemv13Pack> packs_q4;
  std::unordered_map<const uint8_t*, size_t> packs_q4_idx;
  size_t pack_bytes =
      0; // GTT-backed pack cache bytes (counts toward GTT/host wall)
  size_t vram_pack_bytes =
      0; // VRAM-backed pack cache bytes (lives in BIOS 2 GB VRAM)
  uint64_t pack_clock = 0;
};
extern Gemv7Arena g_gemv7;
struct FallbackStat {
  uint64_t calls = 0;
  double total_us = 0.0;
  std::string sample_shape;
};
struct FallbackProfiler {
  std::mutex mu;
  std::unordered_map<std::string, FallbackStat> stats;
  bool env_enabled = false;
  bool runtime_enabled = false;

  FallbackProfiler() {
    if (Cfg().fallback_trace) {
      env_enabled = true;
    }
  }
  bool enabled() const {
    return env_enabled || runtime_enabled;
  }
  void record(const std::string& name, double us, const std::string& shape) {
    std::lock_guard<std::mutex> lk(mu);
    auto& st = stats[name];
    st.calls += 1;
    st.total_us += us;
    if (st.sample_shape.empty() && !shape.empty())
      st.sample_shape = shape;
  }
  ~FallbackProfiler() {
    if (!env_enabled || stats.empty())
      return;
    std::vector<std::pair<std::string, FallbackStat>> rows(
        stats.begin(), stats.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
      return a.second.total_us > b.second.total_us;
    });
    double grand = 0.0;
    for (const auto& r : rows)
      grand += r.second.total_us;
    fprintf(
        stderr,
        "\n=== LGGPU_FALLBACK_TRACE (total=%.1f ms, unique_ops=%zu) ===\n",
        grand * 1e-3,
        rows.size());
    const size_t lim = std::min<size_t>(rows.size(), 25);
    for (size_t i = 0; i < lim; ++i) {
      const auto& [op, st] = rows[i];
      fprintf(
          stderr,
          "  %2zu. %-42s  calls=%5llu  total=%8.2f ms (%4.1f%%)  sample=%s\n",
          i + 1,
          op.c_str(),
          (unsigned long long)st.calls,
          st.total_us * 1e-3,
          grand > 0.0 ? (100.0 * st.total_us / grand) : 0.0,
          st.sample_shape.c_str());
    }
  }
};
extern FallbackProfiler g_fb_prof;
struct ConvI8Entry {
  const float* w_src = nullptr;
  int64_t oc = 0;
  int64_t k = 0;
  bool transposed = false;
  std::vector<int8_t> w_i8;
  std::vector<float> w_sc;
  uint64_t last_use = 0;
};
struct ConvI8WeightCache {
  std::mutex mu;
  std::vector<ConvI8Entry> entries;
  size_t total_bytes = 0;
  uint64_t clock = 0;
  static constexpr size_t kMaxBytes = 128ull << 20;

  void drop_entry(size_t idx) {
    const auto& e = entries[idx];
    if (!e.w_i8.empty()) {
      const uintptr_t lo = reinterpret_cast<uintptr_t>(e.w_i8.data());
      g_gemm32_b_cache.invalidate_range(lo, lo + e.w_i8.size());
    }
    total_bytes -= e.w_i8.size() + e.w_sc.size() * sizeof(float);
    entries.erase(entries.begin() + static_cast<long>(idx));
  }

  void invalidate_range(uintptr_t lo, uintptr_t hi) {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < entries.size();) {
      const uintptr_t p = reinterpret_cast<uintptr_t>(entries[i].w_src);
      if (p >= lo && p < hi) {
        drop_entry(i);
      } else {
        ++i;
      }
    }
  }

  void make_room(size_t need) {
    while (!entries.empty() && total_bytes + need > kMaxBytes) {
      size_t victim = 0;
      for (size_t i = 1; i < entries.size(); ++i) {
        if (entries[i].last_use < entries[victim].last_use)
          victim = i;
      }
      drop_entry(victim);
    }
  }

  const ConvI8Entry* get_or_quantize(
      const float* w_src,
      int64_t oc,
      int64_t k) {
    std::lock_guard<std::mutex> lk(mu);
    ++clock;
    for (auto& e : entries) {
      if (e.w_src == w_src && e.oc == oc && e.k == k && !e.transposed) {
        e.last_use = clock;
        return &e;
      }
    }
    const size_t need = static_cast<size_t>(oc) * static_cast<size_t>(k) +
        static_cast<size_t>(oc) * sizeof(float);
    make_room(need);
    ConvI8Entry e;
    e.w_src = w_src;
    e.oc = oc;
    e.k = k;
    e.transposed = false;
    e.w_i8.resize(static_cast<size_t>(oc) * static_cast<size_t>(k));
    e.w_sc.resize(static_cast<size_t>(oc));
    e.last_use = clock;
    lggpu_uma_quant_rowwise_f32_i8(w_src, e.w_i8.data(), e.w_sc.data(), oc, k);
    total_bytes += need;
    entries.push_back(std::move(e));
    return &entries.back();
  }

  const ConvI8Entry* get_or_quantize_transposed(
      const float* w_src,
      int64_t ic,
      int64_t n_out) {
    std::lock_guard<std::mutex> lk(mu);
    ++clock;
    for (auto& e : entries) {
      if (e.w_src == w_src && e.oc == n_out && e.k == ic && e.transposed) {
        e.last_use = clock;
        return &e;
      }
    }
    const size_t need = static_cast<size_t>(n_out) * static_cast<size_t>(ic) +
        static_cast<size_t>(n_out) * sizeof(float);
    make_room(need);
    std::vector<float> w_nk(
        static_cast<size_t>(n_out) * static_cast<size_t>(ic));
    lggpu_uma_transpose_f32(w_src, w_nk.data(), ic, n_out);
    ConvI8Entry e;
    e.w_src = w_src;
    e.oc = n_out;
    e.k = ic;
    e.transposed = true;
    e.w_i8.resize(static_cast<size_t>(n_out) * static_cast<size_t>(ic));
    e.w_sc.resize(static_cast<size_t>(n_out));
    e.last_use = clock;
    lggpu_uma_quant_rowwise_f32_i8(
        w_nk.data(), e.w_i8.data(), e.w_sc.data(), n_out, ic);
    total_bytes += need;
    entries.push_back(std::move(e));
    return &entries.back();
  }
};
extern ConvI8WeightCache g_conv_i8_cache;
extern std::vector<std::pair<BoCtx*, int64_t>> g_pending;
extern std::unordered_map<const void*, BoCtx> g_inplace;

// ---------------------------------------------------------------- declarations
void RebuildPacksQ4Idx();
const char* Env(const char* name);
bool EnvPresent(const char* name);
const std::string& lggpu_kernel_dir();
std::string lggpu_kernel_path(const char* filename);
void InvalidateGemv7PacksForBo(const BoCtx* bo);
// Tell the address-keyed weight caches that a weight may have been rewritten in
// place; they drop their entries for this address when the version moved.
void NoteWeightVersion(const void* p, uint32_t ver);
void InvalidateConvI8CacheForRange(uintptr_t lo, uintptr_t hi);
void ensure_registered();
bool async_submit_mode();
int launch_submit_or_run(const lggpu_kcd_launch_spec* spec);
bool async_ring_enabled();
at::Tensor empty_memory_format(
    c10::IntArrayRef size,
    std::optional<c10::ScalarType> dtype_opt,
    std::optional<c10::Layout> layout_opt,
    std::optional<c10::Device> device_opt,
    std::optional<bool> pin_memory_opt,
    std::optional<c10::MemoryFormat> memory_format_opt);
at::Tensor empty_strided(
    c10::IntArrayRef size,
    c10::IntArrayRef stride,
    std::optional<c10::ScalarType> dtype_opt,
    std::optional<c10::Layout> layout_opt,
    std::optional<c10::Device> device_opt,
    std::optional<bool> pin_memory_opt);
at::Tensor as_strided(
    const at::Tensor& self,
    c10::SymIntArrayRef size,
    c10::SymIntArrayRef stride,
    std::optional<c10::SymInt> storage_offset);
const at::Tensor& resize_(
    const at::Tensor& self,
    c10::SymIntArrayRef size,
    std::optional<at::MemoryFormat> memory_format);
at::Tensor _reshape_alias(
    const at::Tensor& self,
    c10::SymIntArrayRef size,
    c10::SymIntArrayRef stride);
at::Tensor _copy_from(
    const at::Tensor& self,
    const at::Tensor& dst,
    bool non_blocking);
at::Tensor _copy_from_and_resize(const at::Tensor& self, const at::Tensor& dst);
at::Tensor cpu_alias(const at::Tensor& t);
at::Scalar _local_scalar_dense(const at::Tensor& self);
bool _has_compatible_shallow_copy_type(const at::Tensor&, const at::Tensor&);
at::Tensor& set_source_Tensor_(at::Tensor& self, const at::Tensor& source);
at::Tensor& set_source_Storage_(at::Tensor& self, at::Storage source);
at::Tensor& set_source_Storage_storage_offset_(
    at::Tensor& self,
    at::Storage storage,
    int64_t storage_offset,
    c10::IntArrayRef size,
    c10::IntArrayRef stride);
at::Tensor view(const at::Tensor& self, c10::SymIntArrayRef size);
bool LoadEwImage(EwImage& img, const char* path);
const EwImage* EwImageFor(const char* path);
bool LaunchEw(
    const EwImage& img,
    uint64_t a_va,
    uint64_t b_va,
    uint64_t out_va,
    uint32_t items);
int device_flush();
at::Tensor ew_binary(int op, const at::Tensor& self, const at::Tensor& other);
at::Tensor add_tensor(
    const at::Tensor& self,
    const at::Tensor& other,
    const at::Scalar& alpha);
at::Tensor mul_tensor(const at::Tensor& self, const at::Tensor& other);
at::Tensor sub_tensor(
    const at::Tensor& self,
    const at::Tensor& other,
    const at::Scalar& alpha);
at::Tensor relu_tensor(const at::Tensor& self);
at::Tensor cat_tensor(const at::ITensorListRef& tensors, int64_t dim);
bool LaunchGemvF32B(
    const EwImage& img,
    uint64_t w_va,
    uint64_t x_va,
    uint64_t out_va,
    uint64_t meta_va,
    uint32_t ncol,
    uint32_t klen,
    uint32_t nclaim);
at::Tensor bmm_tensor(const at::Tensor& self, const at::Tensor& mat2);
at::Tensor index_select_tensor(
    const at::Tensor& self,
    int64_t dim,
    const at::Tensor& index);
bool LoadMmFrom(const char* path, MmImage& img);
BoCtx* MmImageSlotBo(const MmImage& img_in, unsigned slot);
bool LaunchMmImage(
    MmImage& img,
    const uint64_t* vas,
    uint32_t nvas,
    int64_t items);
bool LoadMm();
bool LaunchMm(
    int64_t m,
    int64_t n,
    uint64_t a_va,
    uint64_t b_va,
    uint64_t c_va);
bool LoadW8();
bool LaunchW8(
    int64_t m,
    int64_t n,
    uint64_t a_va,
    uint64_t w_va,
    uint64_t c_va,
    uint64_t s_va);
bool LaunchGemm32(
    int64_t m,
    int64_t n,
    int64_t k,
    const int8_t* a,
    const int8_t* b,
    int32_t* c);
bool LaunchGemm32Prefill(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a_f32,
    const int8_t* w_nk,
    const float* w_scale,
    float* out_f32);
bool prefill_mma_enabled();
bool LaunchFGemm32(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a,
    const float* b,
    float* c,
    int64_t lda);
bool LaunchGemv7BatchAsync(
    int64_t m,
    int64_t n,
    int64_t k,
    const int8_t* w_base,
    const float* a_base,
    const float* s_base,
    float* o_base);
bool device_preferred_fp32_gemm(int64_t m, int64_t k, int64_t n);
bool LaunchGemv1(
    int64_t n,
    int64_t k,
    const int8_t* w,
    const float* x,
    const float* scale,
    float* y);
bool LaunchGemv7(
    int64_t n,
    int64_t k,
    const int8_t* w,
    const float* x,
    const float* scale,
    float* y);
bool device_preferred_gemv1(int64_t n, int64_t k);
at::Tensor mm_tensor(const at::Tensor& self, const at::Tensor& mat2);
at::Tensor addmm_tensor(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const at::Scalar& beta,
    const at::Scalar& alpha);
at::Tensor weight_int8pack_mm_tensor(
    const at::Tensor& self,
    const at::Tensor& mat2,
    const at::Tensor& scales);
bool device_preferred_int8_gemm(int64_t m, int64_t k, int64_t n);
at::Tensor int_mm_tensor(const at::Tensor& self, const at::Tensor& mat2);
bool gemm32_geom(int64_t m, int64_t k, int64_t n, Gemm32Geom* g);
void pack_a(
    const int8_t* a,
    int k_src,
    int kb_stride,
    int kb_count,
    int32_t* packed,
    int tr_end);
void pack_b(
    const int8_t* b,
    int n,
    int kb_stride,
    int kb_count,
    int32_t* packed,
    int tc_end);
bool Ensure(Gemm32Arena& g, BoCtx** bo, size_t* have, size_t want);
int PickGemm32Kb(int64_t kc);
MmImage* Gemm32ImageFor(int* io_kb);
void set_prefill_mma_enabled(bool enabled);
bool LaunchGemm32PrefillQ4(
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t group_size,
    const float* a_f32,
    const uint8_t* w_packed,
    const float* w_scales,
    float* out_f32);
bool LaunchGemm32DxQ4(
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t group_size,
    const float* dy_f32,
    const uint8_t* w_packed,
    const float* w_scales,
    float* dx_f32);
bool LaunchGemm32DxI8(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* dy_f32,
    const int8_t* w_i8,
    const float* w_scale,
    float* dx_f32);
bool EnsureF(FGemm32Arena& g, BoCtx** bo, size_t* have, size_t want);
bool EnsureG(GemvArena& g, BoCtx** bo, size_t* have, size_t want);
size_t Gemv7PackCap();
size_t gemv7_pack_bytes();
std::tuple<uint64_t, uint64_t, uint64_t, uint64_t> vram_state();
std::tuple<uint64_t, uint64_t, uint64_t> pool_state();
const MmImage* Gemv7ImageFor(const char* path);
void PackGemv7(
    const int8_t* w,
    int64_t n,
    int64_t np,
    int64_t k,
    int64_t k_tier,
    uint8_t* dst);
void PackGemv7U4(
    const int8_t* w,
    int64_t n,
    int64_t np,
    int64_t k,
    int64_t k_tier,
    uint8_t* dst);
BoCtx* Gemv7Packed(
    const int8_t* w,
    int64_t n,
    int64_t k,
    int64_t np,
    int64_t k_tier,
    bool u4,
    bool* hit);
bool EnsureG7(BoCtx** bo, size_t* have, size_t want);
bool Gemv7SlotGeometry(
    int64_t n,
    int64_t k,
    bool use_u4,
    int64_t* out_ktier,
    int64_t* out_npad);
bool LaunchGemv7Slot(
    unsigned ring_slot,
    bool submit_only,
    bool reuse_ws,
    bool skip_ensure,
    size_t x_off_bytes,
    size_t y_off_bytes,
    size_t cnt_off_bytes,
    int64_t n,
    int64_t k,
    const int8_t* w,
    const float* x,
    const float* scale,
    float* y);
void PackGemv13Q4(
    const uint8_t* w,
    const float* s,
    int64_t n,
    int64_t np,
    int64_t k,
    int64_t k_tier,
    uint8_t* w_dst,
    float* s_dst);
const Gemv13Pack* Gemv13Packed(
    const uint8_t* w,
    const float* s,
    int64_t n,
    int64_t k,
    int64_t np,
    int64_t k_tier,
    bool* hit);
bool device_preferred_gemv_q4(int64_t n, int64_t k);
void PrepareGemv13XTo(int64_t k, int64_t k_tier, const float* x, float* x_dev);
bool Gemv13SlotGeometry(
    int64_t n,
    int64_t k,
    int64_t* out_ktier,
    int64_t* out_npad);
bool LaunchGemv13Q4Slot(
    unsigned ring_slot,
    bool submit_only,
    bool reuse_x,
    bool skip_ensure,
    size_t x_off_bytes,
    size_t y_off_bytes,
    size_t cnt_off_bytes,
    int64_t n,
    int64_t k,
    const uint8_t* w,
    const float* x,
    const float* s,
    float* y);
bool LaunchGemv13Q4Core(
    int64_t n,
    int64_t k,
    const uint8_t* w,
    const float* x,
    const float* s,
    float* y,
    bool reuse_x);
bool LaunchGemv13Q4(
    int64_t n,
    int64_t k,
    const uint8_t* w,
    const float* x,
    const float* s,
    float* y);
std::string format_tensor_shape(const at::Tensor& t);
at::Tensor convolution_overrideable_tensor(
    const at::Tensor& input,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    at::IntArrayRef stride,
    at::IntArrayRef padding,
    at::IntArrayRef dilation,
    bool transposed,
    at::IntArrayRef output_padding,
    int64_t groups);
void cpu_fallback(const c10::OperatorHandle& op, torch::jit::Stack* stack);
std::string probe_kernel(const std::string& path, int64_t items, int64_t lds);
void pack_in_place_tensor(const ::at::Tensor& w);
::at::Tensor rms_norm_fused(
    const ::at::Tensor& x_in,
    const ::at::Tensor& w_in,
    double eps);
::at::Tensor layer_norm_fused(
    const ::at::Tensor& x_in,
    const std::optional<::at::Tensor>& w_in,
    const std::optional<::at::Tensor>& b_in,
    double eps);
::at::Tensor gelu_fused(const ::at::Tensor& x_in, bool approximate_tanh);
::at::Tensor swiglu_fused(
    const ::at::Tensor& gate_in,
    const ::at::Tensor& up_in);
::at::Tensor rope_fused(
    const ::at::Tensor& q_in,
    const ::at::Tensor& cos_in,
    const ::at::Tensor& sin_in);
::at::Tensor gqa_attention_fused(
    const ::at::Tensor& q_in,
    const ::at::Tensor& k_in,
    const ::at::Tensor& v_in,
    std::optional<double> scale,
    const std::optional<::at::Tensor>& attn_mask,
    const std::optional<::at::Tensor>& bool_mask,
    bool is_causal);
::at::Tensor scaled_dot_product_attention_tensor(
    const ::at::Tensor& query,
    const ::at::Tensor& key,
    const ::at::Tensor& value,
    const std::optional<::at::Tensor>& attn_mask,
    double dropout_p,
    bool is_causal,
    std::optional<double> scale,
    bool enable_gqa);
::at::Tensor weight_int4pack_mm_fused(
    const ::at::Tensor& x_in,
    const ::at::Tensor& w_in,
    const ::at::Tensor& s_in,
    int64_t group_size);
::at::Tensor conv2d_int8pack_fused(
    const ::at::Tensor& x_in,
    const ::at::Tensor& w_in,
    const ::at::Tensor& s_in,
    const std::optional<::at::Tensor>& bias_in,
    int64_t sh,
    int64_t sw,
    int64_t ph,
    int64_t pw);
void SelectTopKSoftmaxRow(
    const float* row,
    int64_t E,
    int64_t top_k,
    bool softmax_before_topk,
    bool norm_topk_prob,
    int64_t* out_idx,
    float* out_w);
std::tuple<::at::Tensor, ::at::Tensor> moe_topk_softmax_fused(
    const ::at::Tensor& logits_in,
    int64_t top_k,
    bool softmax_before_topk,
    bool norm_topk_prob);
::at::Tensor moe_w4_decode_fused(
    const ::at::Tensor& x_in,
    const ::at::Tensor& logits_in,
    ::at::TensorList in_w,
    ::at::TensorList in_s,
    ::at::TensorList out_w,
    ::at::TensorList out_s,
    int64_t top_k,
    int64_t group_size,
    bool softmax_before_topk,
    bool norm_topk_prob);
::at::Tensor weight_int4pack_dx_fused(
    const ::at::Tensor& grad_out_in,
    const ::at::Tensor& w_packed_in,
    const ::at::Tensor& scales_in,
    int64_t group_size);
::at::Tensor weight_int8pack_dx_fused(
    const ::at::Tensor& grad_out_in,
    const ::at::Tensor& w_i8_in,
    const ::at::Tensor& scale_in);

} // namespace at::native::lggpu

#endif

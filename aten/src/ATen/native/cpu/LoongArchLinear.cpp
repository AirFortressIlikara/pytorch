// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// Host linear-algebra entry points for ATen: the w4a32/w8a32
// matrix-multiply and data-gradient kernels the backend runs on the 8 LA364E
// cores when the shape never reaches a .lgb image.
//
// Moved out of lggpu/csrc/lggpu_uma_ops.cpp on 2026-12-04 with the exported
// prefix changed from lggpu_uma_ to lsx_.
#include <ATen/native/cpu/LoongArchMath.h>
#include <ATen/native/cpu/LoongArchOps.h>
#include <ATen/native/cpu/LoongArchVec.h>
#if defined(__loongarch_asx)
#include <lasxintrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(CPU_CAPABILITY_LSX) || defined(CPU_CAPABILITY_LASX)
namespace at::native {
namespace {

inline bool allow_int8_mm_omp() {
#ifdef _OPENMP
  return !omp_in_parallel();
#else
  return false;
#endif
}

inline const int8_t* pack_int8_a_if_needed(
    const void* a,
    int64_t m,
    int64_t k,
    int64_t lda_0,
    int64_t lda_1,
    int64_t& a_row_stride,
    std::vector<int8_t>& buf) {
  const auto* a_ptr = reinterpret_cast<const int8_t*>(a);
  if (lda_1 == 1) {
    a_row_stride = lda_0;
    return a_ptr;
  }
  buf.resize(static_cast<size_t>(m) * static_cast<size_t>(k));
#ifdef _OPENMP
#pragma omp parallel for schedule( \
        static) if (allow_int8_mm_omp() && m * k >= 4096)
#endif
  for (int64_t r = 0; r < m; ++r) {
    const int8_t* src = a_ptr + r * lda_0;
    int8_t* dst = buf.data() + r * k;
    for (int64_t j = 0; j < k; ++j) {
      dst[j] = src[j * lda_1];
    }
  }
  a_row_stride = k;
  return buf.data();
}

inline const int8_t* pack_int8_b_if_needed(
    const int8_t* b,
    int64_t n,
    int64_t k,
    int64_t ldb_0,
    int64_t ldb_1,
    int64_t& b_col_stride,
    std::vector<int8_t>& buf) {
  if (ldb_0 == 1) {
    b_col_stride = ldb_1;
    return b;
  }
  buf.resize(static_cast<size_t>(n) * static_cast<size_t>(k));
  if (ldb_1 == 1) {
    constexpr int64_t kTile = 32;
    const int64_t kb_cnt = (k + kTile - 1) / kTile;
    const int64_t nb_cnt = (n + kTile - 1) / kTile;
    const int64_t total_blocks = kb_cnt * nb_cnt;
#ifdef _OPENMP
#pragma omp parallel for schedule( \
        static) if (allow_int8_mm_omp() && n * k >= 4096)
#endif
    for (int64_t blk = 0; blk < total_blocks; ++blk) {
      const int64_t nb = (blk / kb_cnt) * kTile;
      const int64_t kb = (blk % kb_cnt) * kTile;
      const int64_t n_end = std::min(n, nb + kTile);
      const int64_t k_end = std::min(k, kb + kTile);
      int8_t tile[kTile][kTile];
      for (int64_t j = kb; j < k_end; ++j) {
        const int8_t* src = b + j * ldb_0 + nb;
        for (int64_t col = 0; col < n_end - nb; ++col) {
          tile[col][j - kb] = src[col];
        }
      }
      for (int64_t col = nb; col < n_end; ++col) {
        std::memcpy(
            buf.data() + col * k + kb,
            tile[col - nb],
            static_cast<size_t>(k_end - kb));
      }
    }
  } else {
#ifdef _OPENMP
#pragma omp parallel for schedule( \
        static) if (allow_int8_mm_omp() && n * k >= 4096)
#endif
    for (int64_t col = 0; col < n; ++col) {
      const int8_t* src = b + col * ldb_1;
      int8_t* dst = buf.data() + col * k;
      for (int64_t j = 0; j < k; ++j) {
        dst[j] = src[j * ldb_0];
      }
    }
  }
  b_col_stride = k;
  return buf.data();
}

template <bool is_uint8>
inline int32_t load_a_scalar(const int8_t* p, int64_t idx) {
  if constexpr (is_uint8) {
    return static_cast<int32_t>(static_cast<uint8_t>(p[idx]));
  } else {
    return static_cast<int32_t>(p[idx]);
  }
}

} // namespace
} // namespace at::native
#endif

#if defined(CPU_CAPABILITY_LSX)
namespace at::native {

void lsx_w4a32_mm_f32(
    const float* __restrict__ xp,
    const uint8_t* __restrict__ wp,
    const float* __restrict__ sp,
    float* __restrict__ yp,
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t group_size) {
  static constexpr float kNibFlt[16] = {
      0.f,
      1.f,
      2.f,
      3.f,
      4.f,
      5.f,
      6.f,
      7.f,
      -8.f,
      -7.f,
      -6.f,
      -5.f,
      -4.f,
      -3.f,
      -2.f,
      -1.f};
  const int64_t k_bytes = k / 2;
  const int64_t n_groups = k / group_size;
  const int64_t g_bytes = group_size / 2;
  const int64_t total = m * n;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total >= 256)
#endif
  for (int64_t idx = 0; idx < total; ++idx) {
    const int64_t r = idx / n;
    const int64_t c = idx % n;
    const float* xr = xp + r * k;
    const uint8_t* wr = wp + c * k_bytes;
    const float* sr = sp + c * n_groups;
    float acc = 0.0f;
    for (int64_t g = 0; g < n_groups; ++g) {
      const float* xg = xr + g * group_size;
      const uint8_t* wg = wr + g * g_bytes;
      v4f vacc0 = {0.f, 0.f, 0.f, 0.f};
      v4f vacc1 = {0.f, 0.f, 0.f, 0.f};
      int64_t bi = 0;
      for (; bi + 4 <= g_bytes; bi += 4) {
        const uint8_t b0 = wg[bi + 0];
        const uint8_t b1 = wg[bi + 1];
        const uint8_t b2 = wg[bi + 2];
        const uint8_t b3 = wg[bi + 3];
        const v4f w0 = {
            kNibFlt[b0 & 0xf],
            kNibFlt[b0 >> 4],
            kNibFlt[b1 & 0xf],
            kNibFlt[b1 >> 4]};
        const v4f w1 = {
            kNibFlt[b2 & 0xf],
            kNibFlt[b2 >> 4],
            kNibFlt[b3 & 0xf],
            kNibFlt[b3 >> 4]};
        vacc0 += w0 * load_u4(xg + bi * 2);
        vacc1 += w1 * load_u4(xg + bi * 2 + 4);
      }
      float gsum = hsum4(vacc0 + vacc1);
      for (; bi < g_bytes; ++bi) {
        const uint8_t b = wg[bi];
        gsum +=
            kNibFlt[b & 0xf] * xg[bi * 2] + kNibFlt[b >> 4] * xg[bi * 2 + 1];
      }
      acc += gsum * sr[g];
    }
    yp[idx] = acc;
  }
}

void lsx_w4a32_dx_f32(
    const float* __restrict__ dy,
    const uint8_t* __restrict__ wp,
    const float* __restrict__ sp,
    float* __restrict__ dx,
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t group_size) {
  // Magic static: initialised exactly once, thread-safe, and fully visible to
  // every reader.  The old `static bool nib_init` let a second thread see the
  // flag before the tables were written (no happens-before) and decode zeros.
  struct NibTables {
    float lo[256];
    float hi[256];
  };
  static const NibTables k_nib = [] {
    NibTables t{};
    for (int b = 0; b < 256; ++b) {
      t.lo[b] = static_cast<float>(
          static_cast<int8_t>(static_cast<uint8_t>(b << 4)) >> 4);
      t.hi[b] = static_cast<float>(static_cast<int8_t>(b) >> 4);
    }
    return t;
  }();
  const int64_t k_bytes = k / 2;
  const int64_t n_groups = k / group_size;
  const int64_t g_bytes = group_size / 2;
  const int64_t gs4 = group_size & ~3ll;
  constexpr int64_t kMb = 32;
  const int64_t m_blocks = (m + kMb - 1) / kMb;
  const int64_t total_tasks = m_blocks * n_groups;
#ifdef _OPENMP
#pragma omp parallel if (total_tasks >= 4 && n >= 64)
#endif
  {
    std::vector<float> acc(static_cast<size_t>(kMb * group_size));
    std::vector<float> w_deq(static_cast<size_t>(group_size));
    float dy_s[kMb];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t task = 0; task < total_tasks; ++task) {
      const int64_t mb = task / n_groups;
      const int64_t g = task % n_groups;
      const int64_t r0 = mb * kMb;
      const int64_t m_len = std::min(kMb, m - r0);
      std::memset(
          acc.data(),
          0,
          static_cast<size_t>(m_len * group_size) * sizeof(float));
      for (int64_t i = 0; i < n; ++i) {
        const float sc = sp[i * n_groups + g];
        bool any_nz = false;
        for (int64_t r = 0; r < m_len; ++r) {
          const float v = dy[(r0 + r) * n + i] * sc;
          dy_s[r] = v;
          if (v != 0.0f)
            any_nz = true;
        }
        if (!any_nz)
          continue;
        const uint8_t* wg = wp + i * k_bytes + g * g_bytes;
        int64_t bi = 0;
        for (; bi + 8 <= g_bytes; bi += 8) {
          uint64_t w8;
          std::memcpy(&w8, wg + bi, 8);
          float* dst = w_deq.data() + bi * 2;
          for (int k8 = 0; k8 < 8; ++k8) {
            const uint8_t b = static_cast<uint8_t>((w8 >> (k8 * 8)) & 0xffu);
            dst[k8 * 2] = k_nib.lo[b];
            dst[k8 * 2 + 1] = k_nib.hi[b];
          }
        }
        for (; bi < g_bytes; ++bi) {
          const uint8_t b = wg[bi];
          w_deq[static_cast<size_t>(bi * 2)] = k_nib.lo[b];
          w_deq[static_cast<size_t>(bi * 2 + 1)] = k_nib.hi[b];
        }
        for (int64_t r = 0; r < m_len; ++r) {
          const float ds = dy_s[r];
          if (ds == 0.0f)
            continue;
          const v4f dsv = {ds, ds, ds, ds};
          float* ar = acc.data() + r * group_size;
          for (int64_t j = 0; j < gs4; j += 4) {
            store_u4(ar + j, load_u4(ar + j) + dsv * load_u4(w_deq.data() + j));
          }
          for (int64_t j = gs4; j < group_size; ++j) {
            ar[j] += ds * w_deq[static_cast<size_t>(j)];
          }
        }
      }
      const int64_t k0 = g * group_size;
      for (int64_t r = 0; r < m_len; ++r) {
        std::memcpy(
            dx + (r0 + r) * k + k0,
            acc.data() + r * group_size,
            static_cast<size_t>(group_size) * sizeof(float));
      }
    }
  }
}

void lsx_w8a32_dx_f32(
    const float* __restrict__ dy,
    const int8_t* __restrict__ wp,
    const float* __restrict__ sp,
    float* __restrict__ dx,
    int64_t m,
    int64_t n,
    int64_t k) {
  constexpr int64_t kBlock = 128;
  constexpr int64_t kMb = 16;
  const int64_t k_blocks = (k + kBlock - 1) / kBlock;
  const int64_t m_blocks = (m + kMb - 1) / kMb;
  const int64_t total_tasks = m_blocks * k_blocks;
#ifdef _OPENMP
#pragma omp parallel if (total_tasks >= 4 && n >= 64)
#endif
  {
    std::vector<float> acc(static_cast<size_t>(kMb * kBlock));
    std::vector<float> w_deq(static_cast<size_t>(kBlock));
    float dy_s[kMb];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t task = 0; task < total_tasks; ++task) {
      const int64_t mb = task / k_blocks;
      const int64_t kb = task % k_blocks;
      const int64_t r0 = mb * kMb;
      const int64_t m_len = std::min(kMb, m - r0);
      const int64_t k0 = kb * kBlock;
      const int64_t k_len = std::min(kBlock, k - k0);
      const int64_t k4 = k_len & ~3ll;
      std::memset(
          acc.data(), 0, static_cast<size_t>(m_len * k_len) * sizeof(float));
      for (int64_t i = 0; i < n; ++i) {
        const float sc = sp[i];
        for (int64_t r = 0; r < m_len; ++r) {
          dy_s[r] = dy[(r0 + r) * n + i] * sc;
        }
        const int8_t* wk = wp + i * k + k0;
        for (int64_t j = 0; j < k_len; ++j)
          w_deq[static_cast<size_t>(j)] = static_cast<float>(wk[j]);
        for (int64_t r = 0; r < m_len; ++r) {
          const float ds = dy_s[r];
          const v4f dsv = {ds, ds, ds, ds};
          float* ar = acc.data() + r * k_len;
          for (int64_t j = 0; j < k4; j += 4) {
            store_u4(ar + j, load_u4(ar + j) + dsv * load_u4(w_deq.data() + j));
          }
          for (int64_t j = k4; j < k_len; ++j) {
            ar[j] += ds * w_deq[static_cast<size_t>(j)];
          }
        }
      }
      for (int64_t r = 0; r < m_len; ++r) {
        std::memcpy(
            dx + (r0 + r) * k + k0,
            acc.data() + r * k_len,
            static_cast<size_t>(k_len) * sizeof(float));
      }
    }
  }
}

void lsx_w8a32_mm_f32(
    const float* __restrict__ xp,
    const int8_t* __restrict__ wp,
    const float* __restrict__ sp,
    float* __restrict__ yp,
    int64_t m,
    int64_t n,
    int64_t k) {
  const int64_t n4 = n / 4;
  const int64_t total_tiles = m * n4;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m * n >= 256)
#endif
  for (int64_t tile = 0; tile < total_tiles; ++tile) {
    const int64_t r = tile / n4;
    const int64_t c0 = (tile % n4) * 4;
    const float* xr = xp + r * k;
    const int8_t* wr0 = wp + (c0 + 0) * k;
    const int8_t* wr1 = wp + (c0 + 1) * k;
    const int8_t* wr2 = wp + (c0 + 2) * k;
    const int8_t* wr3 = wp + (c0 + 3) * k;
    __m128 acc0 = (__m128)(v4f{0.f, 0.f, 0.f, 0.f});
    __m128 acc1 = acc0;
    __m128 acc2 = acc0;
    __m128 acc3 = acc0;
    int64_t j = 0;
    for (; j + 16 <= k; j += 16) {
      const __m128 x0 = (__m128)__lsx_vld(xr + j, 0);
      const __m128 x1 = (__m128)__lsx_vld(xr + j, 16);
      const __m128 x2 = (__m128)__lsx_vld(xr + j, 32);
      const __m128 x3 = (__m128)__lsx_vld(xr + j, 48);
      auto dot16 = [&](const int8_t* wr, __m128 acc) -> __m128 {
        const __m128i b = __lsx_vld(wr + j, 0);
        const __m128i lo_h = __lsx_vsllwil_h_b(b, 0);
        const __m128i hi_h = __lsx_vexth_h_b(b);
        const __m128 f0 = (__m128)__lsx_vffint_s_w(__lsx_vsllwil_w_h(lo_h, 0));
        const __m128 f1 = (__m128)__lsx_vffint_s_w(__lsx_vexth_w_h(lo_h));
        const __m128 f2 = (__m128)__lsx_vffint_s_w(__lsx_vsllwil_w_h(hi_h, 0));
        const __m128 f3 = (__m128)__lsx_vffint_s_w(__lsx_vexth_w_h(hi_h));
        acc = __lsx_vfmadd_s(f0, x0, acc);
        acc = __lsx_vfmadd_s(f1, x1, acc);
        acc = __lsx_vfmadd_s(f2, x2, acc);
        acc = __lsx_vfmadd_s(f3, x3, acc);
        return acc;
      };
      acc0 = dot16(wr0, acc0);
      acc1 = dot16(wr1, acc1);
      acc2 = dot16(wr2, acc2);
      acc3 = dot16(wr3, acc3);
    }
    float s0 = hsum4(reinterpret_cast<v4f>(acc0));
    float s1 = hsum4(reinterpret_cast<v4f>(acc1));
    float s2 = hsum4(reinterpret_cast<v4f>(acc2));
    float s3 = hsum4(reinterpret_cast<v4f>(acc3));
    for (; j < k; ++j) {
      const float xj = xr[j];
      s0 += static_cast<float>(wr0[j]) * xj;
      s1 += static_cast<float>(wr1[j]) * xj;
      s2 += static_cast<float>(wr2[j]) * xj;
      s3 += static_cast<float>(wr3[j]) * xj;
    }
    float* yr = yp + r * n + c0;
    yr[0] = s0 * sp[c0 + 0];
    yr[1] = s1 * sp[c0 + 1];
    yr[2] = s2 * sp[c0 + 2];
    yr[3] = s3 * sp[c0 + 3];
  }
  const int64_t rem_start = n4 * 4;
  for (int64_t r = 0; r < m; ++r) {
    const float* xr = xp + r * k;
    for (int64_t c = rem_start; c < n; ++c) {
      const int8_t* wr = wp + c * k;
      float s = 0.0f;
      for (int64_t j = 0; j < k; ++j)
        s += static_cast<float>(wr[j]) * xr[j];
      yp[r * n + c] = s * sp[c];
    }
  }
}

namespace {

inline int32_t lsx_hsum4_i32(__m128i v) {
  alignas(16) int32_t tmp[4];
  __lsx_vst(v, tmp, 0);
  return (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
}

template <bool is_uint8>
inline void lsx_unpack_a16(__m128i va, __m128i& lo, __m128i& hi) {
  if constexpr (is_uint8) {
    lo = __lsx_vsllwil_hu_bu(va, 0);
    hi = __lsx_vexth_hu_bu(va);
  } else {
    lo = __lsx_vsllwil_h_b(va, 0);
    hi = __lsx_vexth_h_b(va);
  }
}

template <bool is_uint8>
inline void lsx_madd_i16(
    __m128i& acc_ev,
    __m128i& acc_od,
    __m128i a_lo,
    __m128i a_hi,
    __m128i b_lo,
    __m128i b_hi) {
  if constexpr (is_uint8) {
    acc_ev = __lsx_vmaddwev_w_hu_h(acc_ev, a_lo, b_lo);
    acc_od = __lsx_vmaddwod_w_hu_h(acc_od, a_lo, b_lo);
    acc_ev = __lsx_vmaddwev_w_hu_h(acc_ev, a_hi, b_hi);
    acc_od = __lsx_vmaddwod_w_hu_h(acc_od, a_hi, b_hi);
  } else {
    acc_ev = __lsx_vmaddwev_w_h(acc_ev, a_lo, b_lo);
    acc_od = __lsx_vmaddwod_w_h(acc_od, a_lo, b_lo);
    acc_ev = __lsx_vmaddwev_w_h(acc_ev, a_hi, b_hi);
    acc_od = __lsx_vmaddwod_w_h(acc_od, a_hi, b_hi);
  }
}

template <bool is_uint8>
void lsx_int8_mm_impl(
    const int8_t* __restrict__ ap,
    int64_t a_stride,
    const int8_t* __restrict__ bp,
    int64_t b_stride,
    int32_t* __restrict__ cp,
    int64_t ldc,
    int64_t m,
    int64_t n,
    int64_t k) {
  const int64_t m2 = (m / 2) * 2;
  const int64_t n2 = (n / 2) * 2;
  const int64_t tiles_m2 = m / 2;
  const int64_t tiles_n2 = n / 2;
  const int64_t total_tiles = tiles_m2 * tiles_n2;
#ifdef _OPENMP
#pragma omp parallel for schedule( \
        static) if (allow_int8_mm_omp() && m * n * k >= 32768)
#endif
  for (int64_t tile = 0; tile < total_tiles; ++tile) {
    const int64_t r0 = (tile / tiles_n2) * 2;
    const int64_t c0 = (tile % tiles_n2) * 2;
    const int8_t* ar0 = ap + (r0 + 0) * a_stride;
    const int8_t* ar1 = ap + (r0 + 1) * a_stride;
    const int8_t* br0 = bp + (c0 + 0) * b_stride;
    const int8_t* br1 = bp + (c0 + 1) * b_stride;
    __m128i zero = __lsx_vldi(0);
    __m128i ev00 = zero, od00 = zero, ev01 = zero, od01 = zero;
    __m128i ev10 = zero, od10 = zero, ev11 = zero, od11 = zero;
    int64_t j = 0;
    for (; j + 16 <= k; j += 16) {
      __m128i a0_lo, a0_hi, a1_lo, a1_hi;
      lsx_unpack_a16<is_uint8>(__lsx_vld(ar0 + j, 0), a0_lo, a0_hi);
      lsx_unpack_a16<is_uint8>(__lsx_vld(ar1 + j, 0), a1_lo, a1_hi);
      const __m128i vb0 = __lsx_vld(br0 + j, 0);
      const __m128i b0_lo = __lsx_vsllwil_h_b(vb0, 0);
      const __m128i b0_hi = __lsx_vexth_h_b(vb0);
      lsx_madd_i16<is_uint8>(ev00, od00, a0_lo, a0_hi, b0_lo, b0_hi);
      lsx_madd_i16<is_uint8>(ev10, od10, a1_lo, a1_hi, b0_lo, b0_hi);
      const __m128i vb1 = __lsx_vld(br1 + j, 0);
      const __m128i b1_lo = __lsx_vsllwil_h_b(vb1, 0);
      const __m128i b1_hi = __lsx_vexth_h_b(vb1);
      lsx_madd_i16<is_uint8>(ev01, od01, a0_lo, a0_hi, b1_lo, b1_hi);
      lsx_madd_i16<is_uint8>(ev11, od11, a1_lo, a1_hi, b1_lo, b1_hi);
    }
    int32_t s00 = lsx_hsum4_i32(__lsx_vadd_w(ev00, od00));
    int32_t s01 = lsx_hsum4_i32(__lsx_vadd_w(ev01, od01));
    int32_t s10 = lsx_hsum4_i32(__lsx_vadd_w(ev10, od10));
    int32_t s11 = lsx_hsum4_i32(__lsx_vadd_w(ev11, od11));
    for (; j < k; ++j) {
      const int32_t x0 = load_a_scalar<is_uint8>(ar0, j);
      const int32_t x1 = load_a_scalar<is_uint8>(ar1, j);
      const int32_t w0 = static_cast<int32_t>(br0[j]);
      const int32_t w1 = static_cast<int32_t>(br1[j]);
      s00 += x0 * w0;
      s01 += x0 * w1;
      s10 += x1 * w0;
      s11 += x1 * w1;
    }
    cp[(r0 + 0) * ldc + c0 + 0] = s00;
    cp[(r0 + 0) * ldc + c0 + 1] = s01;
    cp[(r0 + 1) * ldc + c0 + 0] = s10;
    cp[(r0 + 1) * ldc + c0 + 1] = s11;
  }
  auto dot1x1 = [&](int64_t r, int64_t col) {
    const int8_t* ar = ap + r * a_stride;
    const int8_t* br = bp + col * b_stride;
    __m128i ev = __lsx_vldi(0), od = __lsx_vldi(0);
    int64_t j = 0;
    for (; j + 16 <= k; j += 16) {
      __m128i a_lo, a_hi;
      lsx_unpack_a16<is_uint8>(__lsx_vld(ar + j, 0), a_lo, a_hi);
      const __m128i vb = __lsx_vld(br + j, 0);
      lsx_madd_i16<is_uint8>(
          ev, od, a_lo, a_hi, __lsx_vsllwil_h_b(vb, 0), __lsx_vexth_h_b(vb));
    }
    int32_t s = lsx_hsum4_i32(__lsx_vadd_w(ev, od));
    for (; j < k; ++j) {
      s += load_a_scalar<is_uint8>(ar, j) * static_cast<int32_t>(br[j]);
    }
    cp[r * ldc + col] = s;
  };
  if (m2 < m) {
#ifdef _OPENMP
#pragma omp parallel for schedule( \
        static) if (allow_int8_mm_omp() && n * k >= 32768)
#endif
    for (int64_t col = 0; col < n2; ++col) {
      dot1x1(m2, col);
    }
  }
  if (n2 < n) {
    for (int64_t r = 0; r < m; ++r) {
      dot1x1(r, n2);
    }
  }
}

} // namespace

void lsx_int8_mm_i32(
    bool is_uint8,
    int64_t m,
    int64_t n,
    int64_t k,
    const void* a,
    int64_t lda_0,
    int64_t lda_1,
    const int8_t* b,
    int64_t ldb_0,
    int64_t ldb_1,
    int32_t* c,
    int64_t ldc) {
  std::vector<int8_t> a_buf, b_buf;
  int64_t a_stride = 0, b_stride = 0;
  const int8_t* ap =
      pack_int8_a_if_needed(a, m, k, lda_0, lda_1, a_stride, a_buf);
  const int8_t* bp =
      pack_int8_b_if_needed(b, n, k, ldb_0, ldb_1, b_stride, b_buf);
  if (is_uint8) {
    lsx_int8_mm_impl<true>(ap, a_stride, bp, b_stride, c, ldc, m, n, k);
  } else {
    lsx_int8_mm_impl<false>(ap, a_stride, bp, b_stride, c, ldc, m, n, k);
  }
}

} // namespace at::native

#elif defined(CPU_CAPABILITY_LASX)
namespace at::native {

void lasx_w4a32_mm_f32(
    const float* __restrict__ xp,
    const uint8_t* __restrict__ wp,
    const float* __restrict__ sp,
    float* __restrict__ yp,
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t group_size) {
  static constexpr float kNibFlt[16] = {
      0.f,
      1.f,
      2.f,
      3.f,
      4.f,
      5.f,
      6.f,
      7.f,
      -8.f,
      -7.f,
      -6.f,
      -5.f,
      -4.f,
      -3.f,
      -2.f,
      -1.f};
  const int64_t k_bytes = k / 2;
  const int64_t n_groups = k / group_size;
  const int64_t g_bytes = group_size / 2;
  const int64_t total = m * n;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total >= 256)
#endif
  for (int64_t idx = 0; idx < total; ++idx) {
    const int64_t r = idx / n;
    const int64_t c = idx % n;
    const float* xr = xp + r * k;
    const uint8_t* wr = wp + c * k_bytes;
    const float* sr = sp + c * n_groups;
    float acc = 0.0f;
    for (int64_t g = 0; g < n_groups; ++g) {
      const float* xg = xr + g * group_size;
      const uint8_t* wg = wr + g * g_bytes;
      v8f vacc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      int64_t bi = 0;
      for (; bi + 4 <= g_bytes; bi += 4) {
        const uint8_t b0 = wg[bi + 0];
        const uint8_t b1 = wg[bi + 1];
        const uint8_t b2 = wg[bi + 2];
        const uint8_t b3 = wg[bi + 3];
        const v8f wv = {
            kNibFlt[b0 & 0xf],
            kNibFlt[b0 >> 4],
            kNibFlt[b1 & 0xf],
            kNibFlt[b1 >> 4],
            kNibFlt[b2 & 0xf],
            kNibFlt[b2 >> 4],
            kNibFlt[b3 & 0xf],
            kNibFlt[b3 >> 4]};
        vacc += wv * load_u8(xg + bi * 2);
      }
      float gsum = hsum8(vacc);
      for (; bi < g_bytes; ++bi) {
        const uint8_t b = wg[bi];
        gsum +=
            kNibFlt[b & 0xf] * xg[bi * 2] + kNibFlt[b >> 4] * xg[bi * 2 + 1];
      }
      acc += gsum * sr[g];
    }
    yp[idx] = acc;
  }
}

void lasx_w4a32_dx_f32(
    const float* __restrict__ dy,
    const uint8_t* __restrict__ wp,
    const float* __restrict__ sp,
    float* __restrict__ dx,
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t group_size) {
  struct NibTables {
    float lo[256];
    float hi[256];
  };
  static const NibTables k_nib = [] {
    NibTables t{};
    for (int b = 0; b < 256; ++b) {
      t.lo[b] = static_cast<float>(
          static_cast<int8_t>(static_cast<uint8_t>(b << 4)) >> 4);
      t.hi[b] = static_cast<float>(static_cast<int8_t>(b) >> 4);
    }
    return t;
  }();
  const int64_t k_bytes = k / 2;
  const int64_t n_groups = k / group_size;
  const int64_t g_bytes = group_size / 2;
  const int64_t gs8 = group_size & ~7ll;
  constexpr int64_t kMb = 32;
  const int64_t m_blocks = (m + kMb - 1) / kMb;
  const int64_t total_tasks = m_blocks * n_groups;
#ifdef _OPENMP
#pragma omp parallel if (total_tasks >= 4 && n >= 64)
#endif
  {
    std::vector<float> acc(static_cast<size_t>(kMb * group_size));
    std::vector<float> w_deq(static_cast<size_t>(group_size));
    float dy_s[kMb];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t task = 0; task < total_tasks; ++task) {
      const int64_t mb = task / n_groups;
      const int64_t g = task % n_groups;
      const int64_t r0 = mb * kMb;
      const int64_t m_len = std::min(kMb, m - r0);
      std::memset(
          acc.data(),
          0,
          static_cast<size_t>(m_len * group_size) * sizeof(float));
      for (int64_t i = 0; i < n; ++i) {
        const float sc = sp[i * n_groups + g];
        bool any_nz = false;
        for (int64_t r = 0; r < m_len; ++r) {
          const float v = dy[(r0 + r) * n + i] * sc;
          dy_s[r] = v;
          if (v != 0.0f)
            any_nz = true;
        }
        if (!any_nz)
          continue;
        const uint8_t* wg = wp + i * k_bytes + g * g_bytes;
        int64_t bi = 0;
        for (; bi + 8 <= g_bytes; bi += 8) {
          uint64_t w8;
          std::memcpy(&w8, wg + bi, 8);
          float* dst = w_deq.data() + bi * 2;
          for (int k8 = 0; k8 < 8; ++k8) {
            const uint8_t b = static_cast<uint8_t>((w8 >> (k8 * 8)) & 0xffu);
            dst[k8 * 2] = k_nib.lo[b];
            dst[k8 * 2 + 1] = k_nib.hi[b];
          }
        }
        for (; bi < g_bytes; ++bi) {
          const uint8_t b = wg[bi];
          w_deq[static_cast<size_t>(bi * 2)] = k_nib.lo[b];
          w_deq[static_cast<size_t>(bi * 2 + 1)] = k_nib.hi[b];
        }
        for (int64_t r = 0; r < m_len; ++r) {
          const float ds = dy_s[r];
          if (ds == 0.0f)
            continue;
          const v8f dsv = {ds, ds, ds, ds, ds, ds, ds, ds};
          float* ar = acc.data() + r * group_size;
          for (int64_t j = 0; j < gs8; j += 8) {
            store_u8(ar + j, load_u8(ar + j) + dsv * load_u8(w_deq.data() + j));
          }
          for (int64_t j = gs8; j < group_size; ++j) {
            ar[j] += ds * w_deq[static_cast<size_t>(j)];
          }
        }
      }
      const int64_t k0 = g * group_size;
      for (int64_t r = 0; r < m_len; ++r) {
        std::memcpy(
            dx + (r0 + r) * k + k0,
            acc.data() + r * group_size,
            static_cast<size_t>(group_size) * sizeof(float));
      }
    }
  }
}

void lasx_w8a32_dx_f32(
    const float* __restrict__ dy,
    const int8_t* __restrict__ wp,
    const float* __restrict__ sp,
    float* __restrict__ dx,
    int64_t m,
    int64_t n,
    int64_t k) {
  constexpr int64_t kBlock = 128;
  constexpr int64_t kMb = 16;
  const int64_t k_blocks = (k + kBlock - 1) / kBlock;
  const int64_t m_blocks = (m + kMb - 1) / kMb;
  const int64_t total_tasks = m_blocks * k_blocks;
#ifdef _OPENMP
#pragma omp parallel if (total_tasks >= 4 && n >= 64)
#endif
  {
    std::vector<float> acc(static_cast<size_t>(kMb * kBlock));
    std::vector<float> w_deq(static_cast<size_t>(kBlock));
    float dy_s[kMb];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t task = 0; task < total_tasks; ++task) {
      const int64_t mb = task / k_blocks;
      const int64_t kb = task % k_blocks;
      const int64_t r0 = mb * kMb;
      const int64_t m_len = std::min(kMb, m - r0);
      const int64_t k0 = kb * kBlock;
      const int64_t k_len = std::min(kBlock, k - k0);
      const int64_t k8 = k_len & ~7ll;
      std::memset(
          acc.data(), 0, static_cast<size_t>(m_len * k_len) * sizeof(float));
      for (int64_t i = 0; i < n; ++i) {
        const float sc = sp[i];
        for (int64_t r = 0; r < m_len; ++r) {
          dy_s[r] = dy[(r0 + r) * n + i] * sc;
        }
        const int8_t* wk = wp + i * k + k0;
        for (int64_t j = 0; j < k_len; ++j)
          w_deq[static_cast<size_t>(j)] = static_cast<float>(wk[j]);
        for (int64_t r = 0; r < m_len; ++r) {
          const float ds = dy_s[r];
          const v8f dsv = {ds, ds, ds, ds, ds, ds, ds, ds};
          float* ar = acc.data() + r * k_len;
          for (int64_t j = 0; j < k8; j += 8) {
            store_u8(ar + j, load_u8(ar + j) + dsv * load_u8(w_deq.data() + j));
          }
          for (int64_t j = k8; j < k_len; ++j) {
            ar[j] += ds * w_deq[static_cast<size_t>(j)];
          }
        }
      }
      for (int64_t r = 0; r < m_len; ++r) {
        std::memcpy(
            dx + (r0 + r) * k + k0,
            acc.data() + r * k_len,
            static_cast<size_t>(k_len) * sizeof(float));
      }
    }
  }
}

namespace {
inline float lasx_hsum8(__m256 v) {
  alignas(32) float tmp[8];
  __lasx_xvst((__m256i)v, tmp, 0);
  return ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) +
      ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
}
inline void lasx_load_x32(
    const float* xr,
    __m256& x0,
    __m256& x1,
    __m256& x2,
    __m256& x3) {
  const __m256i xa = __lasx_xvld(xr, 0);
  const __m256i xb = __lasx_xvld(xr, 32);
  const __m256i xc = __lasx_xvld(xr, 64);
  const __m256i xd = __lasx_xvld(xr, 96);
  // LASX xvsllwil/xvexth widen per 128-bit lane; reorder x once per 32
  // elements to match [0..3,16..19], [4..7,20..23], [8..11,24..27],
  // [12..15,28..31].
  x0 = (__m256)__lasx_xvpermi_q(xc, xa, 0x20);
  x1 = (__m256)__lasx_xvpermi_q(xc, xa, 0x31);
  x2 = (__m256)__lasx_xvpermi_q(xd, xb, 0x20);
  x3 = (__m256)__lasx_xvpermi_q(xd, xb, 0x31);
}

inline __m256 lasx_dot32_i8(
    const int8_t* wr,
    __m256 x0,
    __m256 x1,
    __m256 x2,
    __m256 x3,
    __m256 acc) {
  const __m256i b = __lasx_xvld(wr, 0);
  const __m256i lo_h = __lasx_xvsllwil_h_b(b, 0);
  const __m256i hi_h = __lasx_xvexth_h_b(b);
  const __m256 f0 = (__m256)__lasx_xvffint_s_w(__lasx_xvsllwil_w_h(lo_h, 0));
  const __m256 f1 = (__m256)__lasx_xvffint_s_w(__lasx_xvexth_w_h(lo_h));
  const __m256 f2 = (__m256)__lasx_xvffint_s_w(__lasx_xvsllwil_w_h(hi_h, 0));
  const __m256 f3 = (__m256)__lasx_xvffint_s_w(__lasx_xvexth_w_h(hi_h));
  acc = __lasx_xvfmadd_s(f0, x0, acc);
  acc = __lasx_xvfmadd_s(f1, x1, acc);
  acc = __lasx_xvfmadd_s(f2, x2, acc);
  acc = __lasx_xvfmadd_s(f3, x3, acc);
  return acc;
}

void lasx_w8a32_rows_1x4(
    const float* __restrict__ xp,
    const int8_t* __restrict__ wp,
    const float* __restrict__ sp,
    float* __restrict__ yp,
    int64_t r_start,
    int64_t r_end,
    int64_t n,
    int64_t k) {
  const int64_t rows = r_end - r_start;
  if (rows <= 0) {
    return;
  }
  const int64_t n4 = n / 4;
  const int64_t total_tiles = rows * n4;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rows * n >= 256)
#endif
  for (int64_t tile = 0; tile < total_tiles; ++tile) {
    const int64_t r = r_start + tile / n4;
    const int64_t c0 = (tile % n4) * 4;
    const float* xr = xp + r * k;
    const int8_t* wr0 = wp + (c0 + 0) * k;
    const int8_t* wr1 = wp + (c0 + 1) * k;
    const int8_t* wr2 = wp + (c0 + 2) * k;
    const int8_t* wr3 = wp + (c0 + 3) * k;
    __m256 acc0 = (__m256)__lasx_xvldi(0);
    __m256 acc1 = acc0;
    __m256 acc2 = acc0;
    __m256 acc3 = acc0;
    int64_t j = 0;
    for (; j + 32 <= k; j += 32) {
      __m256 x0, x1, x2, x3;
      lasx_load_x32(xr + j, x0, x1, x2, x3);
      acc0 = lasx_dot32_i8(wr0 + j, x0, x1, x2, x3, acc0);
      acc1 = lasx_dot32_i8(wr1 + j, x0, x1, x2, x3, acc1);
      acc2 = lasx_dot32_i8(wr2 + j, x0, x1, x2, x3, acc2);
      acc3 = lasx_dot32_i8(wr3 + j, x0, x1, x2, x3, acc3);
    }
    float s0 = lasx_hsum8(acc0);
    float s1 = lasx_hsum8(acc1);
    float s2 = lasx_hsum8(acc2);
    float s3 = lasx_hsum8(acc3);
    for (; j < k; ++j) {
      const float xj = xr[j];
      s0 += static_cast<float>(wr0[j]) * xj;
      s1 += static_cast<float>(wr1[j]) * xj;
      s2 += static_cast<float>(wr2[j]) * xj;
      s3 += static_cast<float>(wr3[j]) * xj;
    }
    float* yr = yp + r * n + c0;
    yr[0] = s0 * sp[c0 + 0];
    yr[1] = s1 * sp[c0 + 1];
    yr[2] = s2 * sp[c0 + 2];
    yr[3] = s3 * sp[c0 + 3];
  }
  const int64_t rem_start = n4 * 4;
  for (int64_t r = r_start; r < r_end; ++r) {
    const float* xr = xp + r * k;
    for (int64_t c = rem_start; c < n; ++c) {
      const int8_t* wr = wp + c * k;
      float s = 0.0f;
      for (int64_t j = 0; j < k; ++j) {
        s += static_cast<float>(wr[j]) * xr[j];
      }
      yp[r * n + c] = s * sp[c];
    }
  }
}
} // namespace

void lasx_w8a32_mm_f32(
    const float* __restrict__ xp,
    const int8_t* __restrict__ wp,
    const float* __restrict__ sp,
    float* __restrict__ yp,
    int64_t m,
    int64_t n,
    int64_t k) {
  if (m < 4 || n < 2) {
    lasx_w8a32_rows_1x4(xp, wp, sp, yp, 0, m, n, k);
    return;
  }
  const int64_t m4 = m & ~3ll;
  const int64_t n2 = n & ~1ll;
  const int64_t n_pairs = n2 / 2;
  const int64_t m_blocks = m4 / 4;
  const int64_t total_tiles = m_blocks * n_pairs;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m4 * n2 >= 256)
#endif
  for (int64_t tile = 0; tile < total_tiles; ++tile) {
    const int64_t r0 = (tile / n_pairs) * 4;
    const int64_t c0 = (tile % n_pairs) * 2;
    const float* xr0 = xp + (r0 + 0) * k;
    const float* xr1 = xp + (r0 + 1) * k;
    const float* xr2 = xp + (r0 + 2) * k;
    const float* xr3 = xp + (r0 + 3) * k;
    const int8_t* wr0 = wp + (c0 + 0) * k;
    const int8_t* wr1 = wp + (c0 + 1) * k;
    __m256 a00 = (__m256)__lasx_xvldi(0), a01 = a00;
    __m256 a10 = a00, a11 = a00;
    __m256 a20 = a00, a21 = a00;
    __m256 a30 = a00, a31 = a00;
    int64_t j = 0;
    for (; j + 32 <= k; j += 32) {
      __m256 x00, x01, x02, x03;
      __m256 x10, x11, x12, x13;
      __m256 x20, x21, x22, x23;
      __m256 x30, x31, x32, x33;
      lasx_load_x32(xr0 + j, x00, x01, x02, x03);
      lasx_load_x32(xr1 + j, x10, x11, x12, x13);
      lasx_load_x32(xr2 + j, x20, x21, x22, x23);
      lasx_load_x32(xr3 + j, x30, x31, x32, x33);
      auto accum_col = [&](const int8_t* wr,
                           __m256& c_r0,
                           __m256& c_r1,
                           __m256& c_r2,
                           __m256& c_r3) {
        const __m256i b = __lasx_xvld(wr + j, 0);
        const __m256i lo_h = __lasx_xvsllwil_h_b(b, 0);
        const __m256i hi_h = __lasx_xvexth_h_b(b);
        const __m256 f0 =
            (__m256)__lasx_xvffint_s_w(__lasx_xvsllwil_w_h(lo_h, 0));
        const __m256 f1 = (__m256)__lasx_xvffint_s_w(__lasx_xvexth_w_h(lo_h));
        c_r0 = __lasx_xvfmadd_s(f0, x00, c_r0);
        c_r1 = __lasx_xvfmadd_s(f0, x10, c_r1);
        c_r2 = __lasx_xvfmadd_s(f0, x20, c_r2);
        c_r3 = __lasx_xvfmadd_s(f0, x30, c_r3);
        c_r0 = __lasx_xvfmadd_s(f1, x01, c_r0);
        c_r1 = __lasx_xvfmadd_s(f1, x11, c_r1);
        c_r2 = __lasx_xvfmadd_s(f1, x21, c_r2);
        c_r3 = __lasx_xvfmadd_s(f1, x31, c_r3);
        const __m256 f2 =
            (__m256)__lasx_xvffint_s_w(__lasx_xvsllwil_w_h(hi_h, 0));
        const __m256 f3 = (__m256)__lasx_xvffint_s_w(__lasx_xvexth_w_h(hi_h));
        c_r0 = __lasx_xvfmadd_s(f2, x02, c_r0);
        c_r1 = __lasx_xvfmadd_s(f2, x12, c_r1);
        c_r2 = __lasx_xvfmadd_s(f2, x22, c_r2);
        c_r3 = __lasx_xvfmadd_s(f2, x32, c_r3);
        c_r0 = __lasx_xvfmadd_s(f3, x03, c_r0);
        c_r1 = __lasx_xvfmadd_s(f3, x13, c_r1);
        c_r2 = __lasx_xvfmadd_s(f3, x23, c_r2);
        c_r3 = __lasx_xvfmadd_s(f3, x33, c_r3);
      };
      accum_col(wr0, a00, a10, a20, a30);
      accum_col(wr1, a01, a11, a21, a31);
    }
    float s00 = lasx_hsum8(a00), s01 = lasx_hsum8(a01);
    float s10 = lasx_hsum8(a10), s11 = lasx_hsum8(a11);
    float s20 = lasx_hsum8(a20), s21 = lasx_hsum8(a21);
    float s30 = lasx_hsum8(a30), s31 = lasx_hsum8(a31);
    for (; j < k; ++j) {
      const float w0j = static_cast<float>(wr0[j]);
      const float w1j = static_cast<float>(wr1[j]);
      const float x0j = xr0[j], x1j = xr1[j], x2j = xr2[j], x3j = xr3[j];
      s00 += w0j * x0j;
      s01 += w1j * x0j;
      s10 += w0j * x1j;
      s11 += w1j * x1j;
      s20 += w0j * x2j;
      s21 += w1j * x2j;
      s30 += w0j * x3j;
      s31 += w1j * x3j;
    }
    const float sc0 = sp[c0 + 0], sc1 = sp[c0 + 1];
    yp[(r0 + 0) * n + c0 + 0] = s00 * sc0;
    yp[(r0 + 0) * n + c0 + 1] = s01 * sc1;
    yp[(r0 + 1) * n + c0 + 0] = s10 * sc0;
    yp[(r0 + 1) * n + c0 + 1] = s11 * sc1;
    yp[(r0 + 2) * n + c0 + 0] = s20 * sc0;
    yp[(r0 + 2) * n + c0 + 1] = s21 * sc1;
    yp[(r0 + 3) * n + c0 + 0] = s30 * sc0;
    yp[(r0 + 3) * n + c0 + 1] = s31 * sc1;
  }
  if (n2 < n) {
    for (int64_t r = 0; r < m4; ++r) {
      const float* xr = xp + r * k;
      const int8_t* wr = wp + n2 * k;
      float s = 0.0f;
      for (int64_t j = 0; j < k; ++j) {
        s += static_cast<float>(wr[j]) * xr[j];
      }
      yp[r * n + n2] = s * sp[n2];
    }
  }
  if (m4 < m) {
    lasx_w8a32_rows_1x4(xp, wp, sp, yp, m4, m, n, k);
  }
}

namespace {

inline int32_t lasx_hsum8_i32(__m256i v) {
  alignas(32) int32_t tmp[8];
  __lasx_xvst(v, tmp, 0);
  return ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) +
      ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
}

template <bool is_uint8>
inline void lasx_unpack_a32(__m256i va, __m256i& lo, __m256i& hi) {
  if constexpr (is_uint8) {
    lo = __lasx_xvsllwil_hu_bu(va, 0);
    hi = __lasx_xvexth_hu_bu(va);
  } else {
    lo = __lasx_xvsllwil_h_b(va, 0);
    hi = __lasx_xvexth_h_b(va);
  }
}

template <bool is_uint8>
inline void lasx_madd_i16(
    __m256i& acc_ev,
    __m256i& acc_od,
    __m256i a_lo,
    __m256i a_hi,
    __m256i b_lo,
    __m256i b_hi) {
  if constexpr (is_uint8) {
    acc_ev = __lasx_xvmaddwev_w_hu_h(acc_ev, a_lo, b_lo);
    acc_od = __lasx_xvmaddwod_w_hu_h(acc_od, a_lo, b_lo);
    acc_ev = __lasx_xvmaddwev_w_hu_h(acc_ev, a_hi, b_hi);
    acc_od = __lasx_xvmaddwod_w_hu_h(acc_od, a_hi, b_hi);
  } else {
    acc_ev = __lasx_xvmaddwev_w_h(acc_ev, a_lo, b_lo);
    acc_od = __lasx_xvmaddwod_w_h(acc_od, a_lo, b_lo);
    acc_ev = __lasx_xvmaddwev_w_h(acc_ev, a_hi, b_hi);
    acc_od = __lasx_xvmaddwod_w_h(acc_od, a_hi, b_hi);
  }
}

template <bool is_uint8>
void lasx_int8_mm_impl(
    const int8_t* __restrict__ ap,
    int64_t a_stride,
    const int8_t* __restrict__ bp,
    int64_t b_stride,
    int32_t* __restrict__ cp,
    int64_t ldc,
    int64_t m,
    int64_t n,
    int64_t k) {
  const int64_t m2 = (m / 2) * 2;
  const int64_t n4 = (n / 4) * 4;
  const int64_t tiles_m2 = m / 2;
  const int64_t tiles_n4 = n / 4;
  const int64_t total_tiles = tiles_m2 * tiles_n4;
#ifdef _OPENMP
#pragma omp parallel for schedule( \
        static) if (allow_int8_mm_omp() && m * n * k >= 32768)
#endif
  for (int64_t tile = 0; tile < total_tiles; ++tile) {
    const int64_t r0 = (tile / tiles_n4) * 2;
    const int64_t c0 = (tile % tiles_n4) * 4;
    const int8_t* ar0 = ap + (r0 + 0) * a_stride;
    const int8_t* ar1 = ap + (r0 + 1) * a_stride;
    const int8_t* br0 = bp + (c0 + 0) * b_stride;
    const int8_t* br1 = bp + (c0 + 1) * b_stride;
    const int8_t* br2 = bp + (c0 + 2) * b_stride;
    const int8_t* br3 = bp + (c0 + 3) * b_stride;
    __m256i zero = __lasx_xvldi(0);
    __m256i ev00 = zero, od00 = zero, ev01 = zero, od01 = zero;
    __m256i ev02 = zero, od02 = zero, ev03 = zero, od03 = zero;
    __m256i ev10 = zero, od10 = zero, ev11 = zero, od11 = zero;
    __m256i ev12 = zero, od12 = zero, ev13 = zero, od13 = zero;
    int64_t j = 0;
    for (; j + 32 <= k; j += 32) {
      __m256i a0_lo, a0_hi, a1_lo, a1_hi;
      lasx_unpack_a32<is_uint8>(__lasx_xvld(ar0 + j, 0), a0_lo, a0_hi);
      lasx_unpack_a32<is_uint8>(__lasx_xvld(ar1 + j, 0), a1_lo, a1_hi);
      auto accum_col = [&](const int8_t* br,
                           __m256i& e0,
                           __m256i& o0,
                           __m256i& e1,
                           __m256i& o1) {
        const __m256i vb = __lasx_xvld(br + j, 0);
        const __m256i b_lo = __lasx_xvsllwil_h_b(vb, 0);
        const __m256i b_hi = __lasx_xvexth_h_b(vb);
        lasx_madd_i16<is_uint8>(e0, o0, a0_lo, a0_hi, b_lo, b_hi);
        lasx_madd_i16<is_uint8>(e1, o1, a1_lo, a1_hi, b_lo, b_hi);
      };
      accum_col(br0, ev00, od00, ev10, od10);
      accum_col(br1, ev01, od01, ev11, od11);
      accum_col(br2, ev02, od02, ev12, od12);
      accum_col(br3, ev03, od03, ev13, od13);
    }
    int32_t s00 = lasx_hsum8_i32(__lasx_xvadd_w(ev00, od00));
    int32_t s01 = lasx_hsum8_i32(__lasx_xvadd_w(ev01, od01));
    int32_t s02 = lasx_hsum8_i32(__lasx_xvadd_w(ev02, od02));
    int32_t s03 = lasx_hsum8_i32(__lasx_xvadd_w(ev03, od03));
    int32_t s10 = lasx_hsum8_i32(__lasx_xvadd_w(ev10, od10));
    int32_t s11 = lasx_hsum8_i32(__lasx_xvadd_w(ev11, od11));
    int32_t s12 = lasx_hsum8_i32(__lasx_xvadd_w(ev12, od12));
    int32_t s13 = lasx_hsum8_i32(__lasx_xvadd_w(ev13, od13));
    for (; j < k; ++j) {
      const int32_t x0 = load_a_scalar<is_uint8>(ar0, j);
      const int32_t x1 = load_a_scalar<is_uint8>(ar1, j);
      const int32_t w0 = static_cast<int32_t>(br0[j]);
      const int32_t w1 = static_cast<int32_t>(br1[j]);
      const int32_t w2 = static_cast<int32_t>(br2[j]);
      const int32_t w3 = static_cast<int32_t>(br3[j]);
      s00 += x0 * w0;
      s01 += x0 * w1;
      s02 += x0 * w2;
      s03 += x0 * w3;
      s10 += x1 * w0;
      s11 += x1 * w1;
      s12 += x1 * w2;
      s13 += x1 * w3;
    }
    cp[(r0 + 0) * ldc + c0 + 0] = s00;
    cp[(r0 + 0) * ldc + c0 + 1] = s01;
    cp[(r0 + 0) * ldc + c0 + 2] = s02;
    cp[(r0 + 0) * ldc + c0 + 3] = s03;
    cp[(r0 + 1) * ldc + c0 + 0] = s10;
    cp[(r0 + 1) * ldc + c0 + 1] = s11;
    cp[(r0 + 1) * ldc + c0 + 2] = s12;
    cp[(r0 + 1) * ldc + c0 + 3] = s13;
  }
  auto dot1x1 = [&](int64_t r, int64_t col) {
    const int8_t* ar = ap + r * a_stride;
    const int8_t* br = bp + col * b_stride;
    __m256i ev = __lasx_xvldi(0), od = __lasx_xvldi(0);
    int64_t j = 0;
    for (; j + 32 <= k; j += 32) {
      __m256i a_lo, a_hi;
      lasx_unpack_a32<is_uint8>(__lasx_xvld(ar + j, 0), a_lo, a_hi);
      const __m256i vb = __lasx_xvld(br + j, 0);
      lasx_madd_i16<is_uint8>(
          ev,
          od,
          a_lo,
          a_hi,
          __lasx_xvsllwil_h_b(vb, 0),
          __lasx_xvexth_h_b(vb));
    }
    int32_t s = lasx_hsum8_i32(__lasx_xvadd_w(ev, od));
    for (; j < k; ++j) {
      s += load_a_scalar<is_uint8>(ar, j) * static_cast<int32_t>(br[j]);
    }
    cp[r * ldc + col] = s;
  };
  if (m2 < m) {
#ifdef _OPENMP
#pragma omp parallel for schedule( \
        static) if (allow_int8_mm_omp() && n * k >= 32768)
#endif
    for (int64_t col = 0; col < n4; ++col) {
      dot1x1(m2, col);
    }
  }
  for (int64_t col = n4; col < n; ++col) {
    for (int64_t r = 0; r < m; ++r) {
      dot1x1(r, col);
    }
  }
}

} // namespace

void lasx_int8_mm_i32(
    bool is_uint8,
    int64_t m,
    int64_t n,
    int64_t k,
    const void* a,
    int64_t lda_0,
    int64_t lda_1,
    const int8_t* b,
    int64_t ldb_0,
    int64_t ldb_1,
    int32_t* c,
    int64_t ldc) {
  std::vector<int8_t> a_buf, b_buf;
  int64_t a_stride = 0, b_stride = 0;
  const int8_t* ap =
      pack_int8_a_if_needed(a, m, k, lda_0, lda_1, a_stride, a_buf);
  const int8_t* bp =
      pack_int8_b_if_needed(b, n, k, ldb_0, ldb_1, b_stride, b_buf);
  if (is_uint8) {
    lasx_int8_mm_impl<true>(ap, a_stride, bp, b_stride, c, ldc, m, n, k);
  } else {
    lasx_int8_mm_impl<false>(ap, a_stride, bp, b_stride, c, ldc, m, n, k);
  }
}

} // namespace at::native

#endif // defined(CPU_CAPABILITY_LSX) || defined(CPU_CAPABILITY_LASX)

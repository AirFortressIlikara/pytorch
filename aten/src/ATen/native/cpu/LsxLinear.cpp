// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// Host linear-algebra entry points for ATen: the w4a32/w8a32
// matrix-multiply and data-gradient kernels the backend runs on the 8 LA364E
// cores when the shape never reaches a .lgb image.
//
// Moved out of lggpu/csrc/lggpu_uma_ops.cpp on 2026-12-04.  The exported
// prefix (lggpu_uma_ -> lsx_) is the only identifier change; a later
// clang-format pass re-wrapped lines, so scripts/check_split.py compares the
// code with whitespace and comments folded.
#include <ATen/native/cpu/LsxMath.h>
#include <ATen/native/cpu/LsxOps.h>
#include <ATen/native/cpu/LsxVec.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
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

} // namespace at::native

#endif // defined(CPU_CAPABILITY_LSX)

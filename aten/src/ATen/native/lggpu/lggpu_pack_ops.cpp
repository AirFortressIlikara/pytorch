// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// Pack, quantise and dequantise kernels for lggpu.
//
// These are the host-side halves of the .lgb data contracts: the row-wise int8
// quantiser, the A/B packers whose byte layout the gemm32/gemv_i4/gemv_i8
// images dereference, and the accumulator dequantisers.  They deliberately stay
// inside the backend (and keep the lggpu_uma_ prefix) because their layouts are
// pinned to specific kernel images; the generic host maths lives in ATen.
//
// Moved verbatim out of lggpu_uma_ops.cpp on 2026-12-04; no logic, comment or
// formatting change.
#include <lsxintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <ATen/native/cpu/LsxVec.h>

namespace {

using at::native::hsum4;
using at::native::load_u4;
using at::native::store_u4;
using at::native::v4f;
using at::native::v4i;

inline float lsx_quant_row_f32_i8(
    const float* __restrict__ xr,
    int8_t* __restrict__ qr,
    int64_t k) {
  constexpr v4i kAbsMask = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
  v4f vmax0 = {0.f, 0.f, 0.f, 0.f};
  v4f vmax1 = {0.f, 0.f, 0.f, 0.f};
  int64_t j = 0;
  for (; j + 8 <= k; j += 8) {
    v4f v0, v1;
    std::memcpy(&v0, xr + j, sizeof(v4f));
    std::memcpy(&v1, xr + j + 4, sizeof(v4f));
    const v4f a0 = reinterpret_cast<v4f>(reinterpret_cast<v4i>(v0) & kAbsMask);
    const v4f a1 = reinterpret_cast<v4f>(reinterpret_cast<v4i>(v1) & kAbsMask);
    vmax0 = reinterpret_cast<v4f>(__lsx_vfmax_s(
        reinterpret_cast<__m128>(vmax0), reinterpret_cast<__m128>(a0)));
    vmax1 = reinterpret_cast<v4f>(__lsx_vfmax_s(
        reinterpret_cast<__m128>(vmax1), reinterpret_cast<__m128>(a1)));
  }
  const v4f vm = reinterpret_cast<v4f>(__lsx_vfmax_s(
      reinterpret_cast<__m128>(vmax0), reinterpret_cast<__m128>(vmax1)));
  float amax = std::max(std::max(vm[0], vm[1]), std::max(vm[2], vm[3]));
  for (; j < k; ++j) {
    const float v = std::fabs(xr[j]);
    if (v > amax)
      amax = v;
  }
  const float sc = (amax > 1e-8f ? amax : 1e-8f) / 127.0f;
  const float inv = 1.0f / sc;
  const v4f inv_v = {inv, inv, inv, inv};
  constexpr v4i kMin127 = {-127, -127, -127, -127};
  constexpr v4i kMax127 = {127, 127, 127, 127};
  int64_t qj = 0;
  for (; qj + 16 <= k; qj += 16) {
    auto q4 = [&](int64_t off) -> __m128i {
      v4f v;
      std::memcpy(&v, xr + off, sizeof(v4f));
      const __m128i qi = __lsx_vftint_w_s(reinterpret_cast<__m128>(v * inv_v));
      return __lsx_vmax_w(
          reinterpret_cast<__m128i>(kMin127),
          __lsx_vmin_w(reinterpret_cast<__m128i>(kMax127), qi));
    };
    const __m128i i0 = q4(qj + 0);
    const __m128i i1 = q4(qj + 4);
    const __m128i i2 = q4(qj + 8);
    const __m128i i3 = q4(qj + 12);
    const __m128i h0 = __lsx_vpickev_h(i1, i0);
    const __m128i h1 = __lsx_vpickev_h(i3, i2);
    const __m128i b = __lsx_vpickev_b(h1, h0);
    __lsx_vst(b, qr + qj, 0);
  }
  for (; qj < k; ++qj) {
    int v = static_cast<int>(std::lrintf(xr[qj] * inv));
    if (v > 127)
      v = 127;
    else if (v < -127)
      v = -127;
    qr[qj] = static_cast<int8_t>(v);
  }
  return sc;
}

} // namespace

extern "C" {

void lggpu_uma_dequant_tp_i8_f32(
    const int8_t* __restrict__ w,
    const float* __restrict__ scale,
    float* __restrict__ b_dst,
    int64_t k_src,
    int64_t k_off,
    int64_t kc,
    int64_t n_off,
    int64_t nc) {
  constexpr int64_t kBlk = 32;
  const int64_t n_tiles = (nc + kBlk - 1) / kBlk;
  const int64_t k_tiles = (kc + kBlk - 1) / kBlk;
  const int64_t total_tiles = n_tiles * k_tiles;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total_tiles >= 8)
#endif
  for (int64_t t = 0; t < total_tiles; ++t) {
    const int64_t nt = t / k_tiles;
    const int64_t kt = t % k_tiles;
    const int64_t c0 = nt * kBlk;
    const int64_t k0 = kt * kBlk;
    const int64_t c1 = std::min(c0 + kBlk, nc);
    const int64_t k1 = std::min(k0 + kBlk, kc);
    for (int64_t c = c0; c < c1; ++c) {
      const int8_t* wr = w + (n_off + c) * k_src + k_off;
      const float sc = scale[n_off + c];
      for (int64_t ki = k0; ki < k1; ++ki) {
        b_dst[ki * nc + c] = static_cast<float>(wr[ki]) * sc;
      }
    }
  }
}

void lggpu_uma_dequant_tp_i4_f32(
    const uint8_t* __restrict__ w_packed,
    const float* __restrict__ scales,
    float* __restrict__ b_dst,
    int64_t k_src,
    int64_t group_size,
    int64_t k_off,
    int64_t kc,
    int64_t n_off,
    int64_t nc) {
  const int64_t k_bytes = k_src / 2;
  const int64_t n_groups = k_src / group_size;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nc >= 64)
#endif
  for (int64_t c = 0; c < nc; ++c) {
    const uint8_t* wr = w_packed + (n_off + c) * k_bytes;
    const float* sr = scales + (n_off + c) * n_groups;
    for (int64_t ki = 0; ki < kc; ki += 2) {
      const int64_t kg = k_off + ki;
      const float sc = sr[kg / group_size];
      const uint8_t b = wr[kg / 2];
      const int8_t q0 = static_cast<int8_t>(static_cast<uint8_t>(b << 4)) >> 4;
      const int8_t q1 = static_cast<int8_t>(b) >> 4;
      b_dst[ki * nc + c] = static_cast<float>(q0) * sc;
      if (ki + 1 < kc) {
        b_dst[(ki + 1) * nc + c] = static_cast<float>(q1) * sc;
      }
    }
  }
}

void lggpu_uma_quant_rowwise_f32_i8(
    const float* __restrict__ x,
    int8_t* __restrict__ q_out,
    float* __restrict__ a_scale,
    int64_t m,
    int64_t k) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m >= 8)
#endif
  for (int64_t r = 0; r < m; ++r) {
    a_scale[r] = lsx_quant_row_f32_i8(x + r * k, q_out + r * k, k);
  }
}

void lggpu_uma_pack_a_i8(
    const int8_t* __restrict__ a,
    int64_t m_real,
    int64_t m_pad,
    int64_t k_src,
    int64_t k_off,
    int64_t kc,
    int kb_stride,
    int32_t* __restrict__ packed) {
  const int kb_count = static_cast<int>((kc + 15) / 16);
  const int tr_end = static_cast<int>(m_pad / 32);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (tr_end >= 4)
#endif
  for (int tr = 0; tr < tr_end; ++tr) {
    for (int kb = 0; kb < kb_count; ++kb) {
      int32_t* out = packed + (static_cast<size_t>(tr) * kb_stride + kb) * 128;
      const int col = kb * 16;
      const int rem_k = static_cast<int>(kc) - col;
      for (int g = 0; g < 8; ++g) {
        const int row0 = tr * 32 + 4 * g;
        int32_t group[16];
        for (int j = 0; j < 4; ++j) {
          const int row = row0 + j;
          uint64_t p0 = 0, p1 = 0;
          if (row < m_real && rem_k > 0) {
            const int8_t* src =
                a + static_cast<size_t>(row) * k_src + k_off + col;
            if (rem_k >= 16) {
              std::memcpy(&p0, src, 8);
              std::memcpy(&p1, src + 8, 8);
            } else {
              uint8_t tmp[16] = {0};
              std::memcpy(tmp, src, static_cast<size_t>(rem_k));
              std::memcpy(&p0, tmp, 8);
              std::memcpy(&p1, tmp + 8, 8);
            }
          }
          group[0 * 4 + j] = static_cast<int32_t>(static_cast<uint32_t>(p0));
          group[1 * 4 + j] =
              static_cast<int32_t>(static_cast<uint32_t>(p0 >> 32));
          group[2 * 4 + j] = static_cast<int32_t>(static_cast<uint32_t>(p1));
          group[3 * 4 + j] =
              static_cast<int32_t>(static_cast<uint32_t>(p1 >> 32));
        }
        std::memcpy(out + 16 * g, group, sizeof group);
      }
    }
    if (kb_count < kb_stride) {
      int32_t* tail =
          packed + (static_cast<size_t>(tr) * kb_stride + kb_count) * 128;
      std::memset(
          tail,
          0,
          static_cast<size_t>(kb_stride - kb_count) * 128 * sizeof(int32_t));
    }
  }
}

void lggpu_uma_pack_b_nk_i8(
    const int8_t* __restrict__ w_nk,
    int64_t n_off,
    int64_t nc_real,
    int64_t nc_pad,
    int64_t k_src,
    int64_t k_off,
    int64_t kc,
    int kb_stride,
    int32_t* __restrict__ packed) {
  const int kb_count = static_cast<int>((kc + 15) / 16);
  const int tc_end = static_cast<int>(nc_pad / 32);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (tc_end >= 4)
#endif
  for (int tc = 0; tc < tc_end; ++tc) {
    for (int kb = 0; kb < kb_count; ++kb) {
      int32_t* out = packed + (static_cast<size_t>(tc) * kb_stride + kb) * 128;
      for (int lane = 0; lane < 32; ++lane) {
        const int k_rel = kb * 16 + 4 * (lane & 3);
        const int col0 = tc * 32 + 4 * (lane >> 2);
        const int rem_k = static_cast<int>(kc) - k_rel;
        for (int j = 0; j < 4; ++j) {
          const int col = col0 + j;
          uint32_t word = 0;
          if (col < nc_real && rem_k > 0) {
            const int8_t* src =
                w_nk + static_cast<size_t>(n_off + col) * k_src + k_off + k_rel;
            if (rem_k >= 4) {
              std::memcpy(&word, src, 4);
            } else {
              std::memcpy(&word, src, static_cast<size_t>(rem_k));
            }
          }
          out[lane * 4 + j] = static_cast<int32_t>(word);
        }
      }
    }
    if (kb_count < kb_stride) {
      int32_t* tail =
          packed + (static_cast<size_t>(tc) * kb_stride + kb_count) * 128;
      std::memset(
          tail,
          0,
          static_cast<size_t>(kb_stride - kb_count) * 128 * sizeof(int32_t));
    }
  }
}

void lggpu_uma_dequant_c_i32_f32(
    const int32_t* __restrict__ acc,
    const float* __restrict__ a_scale,
    const float* __restrict__ w_scale,
    float* __restrict__ out,
    int64_t m,
    int64_t n_total,
    int64_t n_off,
    int64_t nc) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m >= 8)
#endif
  for (int64_t r = 0; r < m; ++r) {
    const int32_t* ar = acc + r * nc;
    float* yr = out + r * n_total + n_off;
    const float as = a_scale[r];
    const float* ws = w_scale + n_off;
    for (int64_t c = 0; c < nc; ++c) {
      yr[c] = static_cast<float>(ar[c]) * as * ws[c];
    }
  }
}

void lggpu_uma_quant_rowwise_slice_f32_i8(
    const float* __restrict__ x,
    int8_t* __restrict__ q_out,
    float* __restrict__ a_scale,
    int64_t m,
    int64_t k_src,
    int64_t k_off,
    int64_t kc) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m >= 8)
#endif
  for (int64_t r = 0; r < m; ++r) {
    a_scale[r] =
        lsx_quant_row_f32_i8(x + r * k_src + k_off, q_out + r * kc, kc);
  }
}

void lggpu_uma_pack_b_nk_i4_to_i8(
    const uint8_t* __restrict__ w_packed,
    const float* __restrict__ scales,
    int64_t group_size,
    int64_t n_off,
    int64_t nc_real,
    int64_t nc_pad,
    int64_t k_src,
    int64_t k_off,
    int64_t kc,
    int kb_stride,
    int32_t* __restrict__ packed,
    float* __restrict__ w_chunk_scale) {
  const int kb_count = static_cast<int>((kc + 15) / 16);
  const int tc_end = static_cast<int>(nc_pad / 32);
  const int64_t k_bytes = k_src / 2;
  const int64_t n_groups = k_src / group_size;
  const int64_t g_start = k_off / group_size;
  const int64_t g_end = (k_off + kc - 1) / group_size;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (tc_end >= 4)
#endif
  for (int tc = 0; tc < tc_end; ++tc) {
    float inv_w_sc[32];
    const uint8_t* wr32[32];
    uint8_t lut[32][16];
    const int col_base = tc * 32;
    for (int cl = 0; cl < 32; ++cl) {
      const int col = col_base + cl;
      if (col < nc_real) {
        wr32[cl] = w_packed + static_cast<size_t>(n_off + col) * k_bytes;
        const float* sr = scales + static_cast<size_t>(n_off + col) * n_groups;
        float s_max = 0.0f;
        for (int64_t g = g_start; g <= g_end; ++g) {
          const float sv = std::fabs(sr[g]);
          if (sv > s_max)
            s_max = sv;
        }
        const float w_sc = (s_max > 1e-12f) ? (8.0f * s_max / 127.0f) : 1e-12f;
        w_chunk_scale[col] = w_sc;
        inv_w_sc[cl] = (s_max > 1e-12f) ? (1.0f / w_sc) : 0.0f;
      } else {
        wr32[cl] = nullptr;
        inv_w_sc[cl] = 0.0f;
      }
    }

    int64_t prev_g = -1;
    for (int kb = 0; kb < kb_count; ++kb) {
      const int64_t cur_g =
          (k_off + static_cast<int64_t>(kb) * 16) / group_size;
      if (cur_g != prev_g) {
        prev_g = cur_g;
        for (int cl = 0; cl < 32; ++cl) {
          const int col = col_base + cl;
          if (col < nc_real) {
            const float sr_g =
                scales[static_cast<size_t>(n_off + col) * n_groups + cur_g];
            const float mult = sr_g * inv_w_sc[cl];
            uint8_t* L = lut[cl];
            for (int u = 0; u < 16; ++u) {
              const int q = (u < 8) ? u : (u - 16);
              int v =
                  static_cast<int>(std::lrintf(static_cast<float>(q) * mult));
              if (v > 127)
                v = 127;
              else if (v < -127)
                v = -127;
              L[u] = static_cast<uint8_t>(static_cast<int8_t>(v));
            }
          }
        }
      }
      int32_t* out = packed + (static_cast<size_t>(tc) * kb_stride + kb) * 128;
      for (int lane = 0; lane < 32; ++lane) {
        const int k_rel = kb * 16 + 4 * (lane & 3);
        const int cl0 = 4 * (lane >> 2);
        const int rem_k = static_cast<int>(kc) - k_rel;
        const int64_t byte_off = (k_off + k_rel) / 2;
        for (int j = 0; j < 4; ++j) {
          const int cl = cl0 + j;
          uint32_t word = 0;
          if (wr32[cl] != nullptr && rem_k > 0) {
            const uint8_t* wr = wr32[cl] + byte_off;
            const uint8_t* L = lut[cl];
            const uint8_t b0 = wr[0];
            // kc is even (weight_int4pack_mm requires an even group_size and a
            // k that is a multiple of it) and k_rel is a multiple of 4, so
            // rem_k is even today.  Write each nibble only when its element is
            // inside kc anyway: rem_k == 3 must keep the third element, and
            // rem_k == 1 must not pick up the neighbour's high nibble.
            word = static_cast<uint32_t>(L[b0 & 0x0fu]);
            if (rem_k >= 2)
              word |= static_cast<uint32_t>(L[b0 >> 4]) << 8;
            if (rem_k >= 3) {
              const uint8_t b1 = wr[1];
              word |= static_cast<uint32_t>(L[b1 & 0x0fu]) << 16;
              if (rem_k >= 4)
                word |= static_cast<uint32_t>(L[b1 >> 4]) << 24;
            }
          }
          out[lane * 4 + j] = static_cast<int32_t>(word);
        }
      }
    }
    if (kb_count < kb_stride) {
      int32_t* tail =
          packed + (static_cast<size_t>(tc) * kb_stride + kb_count) * 128;
      std::memset(
          tail,
          0,
          static_cast<size_t>(kb_stride - kb_count) * 128 * sizeof(int32_t));
    }
  }
}

void lggpu_uma_w4_column_f32(
    const uint8_t* __restrict__ w_packed,
    const float* __restrict__ scales,
    int64_t n,
    int64_t k_src,
    int64_t group_size,
    int64_t k_col,
    float* __restrict__ out) {
  // Low nibble is the even k, high nibble the odd one (see Int4Linear).
  const int64_t k_bytes = k_src / 2;
  const int64_t n_groups = k_src / group_size;
  const int64_t g = k_col / group_size;
  const bool high = (k_col & 1) != 0;
  const size_t byte_off = static_cast<size_t>(k_col / 2);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 1024)
#endif
  for (int64_t r = 0; r < n; ++r) {
    const uint8_t b = w_packed[static_cast<size_t>(r) * k_bytes + byte_off];
    const int q = high ? (b >> 4) : (b & 0x0f);
    const int sv = (q > 7) ? (q - 16) : q;
    out[r] =
        static_cast<float>(sv) * scales[static_cast<size_t>(r) * n_groups + g];
  }
}

void lggpu_uma_dequant_c_i32_f32_acc(
    const int32_t* __restrict__ c_dev,
    int64_t c_stride,
    const float* __restrict__ a_scale,
    const float* __restrict__ w_scale,
    float* __restrict__ out,
    int64_t m,
    int64_t n_total,
    int64_t n_off,
    int64_t nc,
    int accumulate) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m >= 8)
#endif
  for (int64_t r = 0; r < m; ++r) {
    const int32_t* cr = c_dev + r * c_stride;
    float* yr = out + r * n_total + n_off;
    const float as = a_scale[r];
    if (accumulate) {
      for (int64_t c = 0; c < nc; ++c) {
        yr[c] += static_cast<float>(cr[c]) * as * w_scale[c];
      }
    } else {
      for (int64_t c = 0; c < nc; ++c) {
        yr[c] = static_cast<float>(cr[c]) * as * w_scale[c];
      }
    }
  }
}

void lggpu_uma_col_to_nchw_bias_f32(
    const float* __restrict__ gemm_out,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t oc,
    int64_t ohw,
    int64_t row_start,
    int64_t row_count) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (oc >= 16 && row_count >= 16)
#endif
  for (int64_t c = 0; c < oc; ++c) {
    const float b = (bias != nullptr) ? bias[c] : 0.0f;
    for (int64_t r = 0; r < row_count; ++r) {
      const int64_t gidx = row_start + r;
      const int64_t n = gidx / ohw;
      const int64_t sp = gidx % ohw;
      out[(n * oc + c) * ohw + sp] = gemm_out[r * oc + c] + b;
    }
  }
}

void lggpu_uma_pack_b_kn_i4_to_i8(
    const uint8_t* __restrict__ w_packed,
    const float* __restrict__ scales,
    int64_t group_size,
    int64_t col_off,
    int64_t nc_real,
    int64_t nc_pad,
    int64_t k_src,
    int64_t row_off,
    int64_t kc,
    int kb_stride,
    int32_t* __restrict__ packed,
    float* __restrict__ w_chunk_scale) {
  const int kb_count = static_cast<int>((kc + 15) / 16);
  const int tc_end = static_cast<int>(nc_pad / 32);
  const int64_t k_bytes = k_src / 2;
  const int64_t n_groups = k_src / group_size;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (tc_end >= 4)
#endif
  for (int tc = 0; tc < tc_end; ++tc) {
    const int col_base_local = tc * 32;
    const int64_t col_base = col_off + col_base_local;
    const int64_t g = col_base / group_size;
    float s_max = 0.0f;
    if (col_base_local < nc_real) {
      for (int64_t rr = 0; rr < kc; ++rr) {
        const float sv = std::fabs(scales[(row_off + rr) * n_groups + g]);
        if (sv > s_max)
          s_max = sv;
      }
    }
    const float w_sc = (s_max > 1e-12f) ? (8.0f * s_max / 127.0f) : 1e-12f;
    const float inv_w_sc = (s_max > 1e-12f) ? (1.0f / w_sc) : 0.0f;
    const int col_lim =
        std::min<int>(32, static_cast<int>(nc_real) - col_base_local);
    for (int cl = 0; cl < col_lim; ++cl) {
      w_chunk_scale[col_base_local + cl] = w_sc;
    }

    uint8_t tile[16][32];
    const int64_t byte_off = col_base / 2;
    for (int kb = 0; kb < kb_count; ++kb) {
      for (int rr = 0; rr < 16; ++rr) {
        const int64_t r_rel = static_cast<int64_t>(kb) * 16 + rr;
        if (r_rel < kc && col_lim > 0) {
          const float mult =
              scales[(row_off + r_rel) * n_groups + g] * inv_w_sc;
          uint8_t lut[16];
          for (int u = 0; u < 16; ++u) {
            const int q = (u < 8) ? u : (u - 16);
            int v = static_cast<int>(std::lrintf(static_cast<float>(q) * mult));
            if (v > 127)
              v = 127;
            else if (v < -127)
              v = -127;
            lut[u] = static_cast<uint8_t>(static_cast<int8_t>(v));
          }
          const uint8_t* wr = w_packed + (row_off + r_rel) * k_bytes + byte_off;
          if (col_lim == 32) {
            uint64_t w0, w1;
            std::memcpy(&w0, wr, 8);
            std::memcpy(&w1, wr + 8, 8);
            for (int k8 = 0; k8 < 8; ++k8) {
              const uint8_t b0 = static_cast<uint8_t>((w0 >> (k8 * 8)) & 0xffu);
              tile[rr][k8 * 2] = lut[b0 & 0x0fu];
              tile[rr][k8 * 2 + 1] = lut[b0 >> 4];
              const uint8_t b1 = static_cast<uint8_t>((w1 >> (k8 * 8)) & 0xffu);
              tile[rr][16 + k8 * 2] = lut[b1 & 0x0fu];
              tile[rr][16 + k8 * 2 + 1] = lut[b1 >> 4];
            }
          } else {
            for (int cc = 0; cc < 32; ++cc) {
              if (cc < col_lim) {
                const uint8_t b = wr[cc >> 1];
                const int u = (cc & 1) ? (b >> 4) : (b & 0x0fu);
                tile[rr][cc] = lut[u];
              } else {
                tile[rr][cc] = 0;
              }
            }
          }
        } else {
          std::memset(tile[rr], 0, 32);
        }
      }
      int32_t* out = packed + (static_cast<size_t>(tc) * kb_stride + kb) * 128;
      for (int lane = 0; lane < 32; ++lane) {
        const int rr0 = 4 * (lane & 3);
        const int cc0 = 4 * (lane >> 2);
        for (int j = 0; j < 4; ++j) {
          const int cc = cc0 + j;
          const uint32_t word = static_cast<uint32_t>(tile[rr0][cc]) |
              (static_cast<uint32_t>(tile[rr0 + 1][cc]) << 8) |
              (static_cast<uint32_t>(tile[rr0 + 2][cc]) << 16) |
              (static_cast<uint32_t>(tile[rr0 + 3][cc]) << 24);
          out[lane * 4 + j] = static_cast<int32_t>(word);
        }
      }
    }
    if (kb_count < kb_stride) {
      int32_t* tail =
          packed + (static_cast<size_t>(tc) * kb_stride + kb_count) * 128;
      std::memset(
          tail,
          0,
          static_cast<size_t>(kb_stride - kb_count) * 128 * sizeof(int32_t));
    }
  }
}

void lggpu_uma_pack_b_kn_i8(
    const int8_t* __restrict__ w_i8,
    int64_t col_off,
    int64_t nc_real,
    int64_t nc_pad,
    int64_t k_src,
    int64_t row_off,
    int64_t kc,
    int kb_stride,
    int32_t* __restrict__ packed) {
  const int kb_count = static_cast<int>((kc + 15) / 16);
  const int tc_end = static_cast<int>(nc_pad / 32);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (tc_end >= 4)
#endif
  for (int tc = 0; tc < tc_end; ++tc) {
    const int col_base_local = tc * 32;
    const int64_t col_base = col_off + col_base_local;
    const int col_lim =
        std::min<int>(32, static_cast<int>(nc_real) - col_base_local);
    uint8_t tile[16][32];
    for (int kb = 0; kb < kb_count; ++kb) {
      for (int rr = 0; rr < 16; ++rr) {
        const int64_t r_rel = static_cast<int64_t>(kb) * 16 + rr;
        if (r_rel < kc && col_lim > 0) {
          const uint8_t* wr = reinterpret_cast<const uint8_t*>(
              w_i8 + (row_off + r_rel) * k_src + col_base);
          if (col_lim == 32) {
            std::memcpy(tile[rr], wr, 32);
          } else {
            std::memcpy(tile[rr], wr, static_cast<size_t>(col_lim));
            std::memset(
                tile[rr] + col_lim, 0, static_cast<size_t>(32 - col_lim));
          }
        } else {
          std::memset(tile[rr], 0, 32);
        }
      }
      int32_t* out = packed + (static_cast<size_t>(tc) * kb_stride + kb) * 128;
      for (int lane = 0; lane < 32; ++lane) {
        const int rr0 = 4 * (lane & 3);
        const int cc0 = 4 * (lane >> 2);
        for (int j = 0; j < 4; ++j) {
          const int cc = cc0 + j;
          const uint32_t word = static_cast<uint32_t>(tile[rr0][cc]) |
              (static_cast<uint32_t>(tile[rr0 + 1][cc]) << 8) |
              (static_cast<uint32_t>(tile[rr0 + 2][cc]) << 16) |
              (static_cast<uint32_t>(tile[rr0 + 3][cc]) << 24);
          out[lane * 4 + j] = static_cast<int32_t>(word);
        }
      }
    }
    if (kb_count < kb_stride) {
      int32_t* tail =
          packed + (static_cast<size_t>(tc) * kb_stride + kb_count) * 128;
      std::memset(
          tail,
          0,
          static_cast<size_t>(kb_stride - kb_count) * 128 * sizeof(int32_t));
    }
  }
}

void lggpu_uma_quant_rowwise_scaled_slice_f32_i8(
    const float* __restrict__ dy,
    const float* __restrict__ w_scale,
    int8_t* __restrict__ q_out,
    float* __restrict__ a_scale,
    int64_t m,
    int64_t n_src,
    int64_t n_off,
    int64_t nc) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m >= 8)
#endif
  for (int64_t r = 0; r < m; ++r) {
    const float* xr = dy + r * n_src + n_off;
    const float* ws = w_scale + n_off;
    int8_t* qr = q_out + r * nc;
    float amax = 0.0f;
    for (int64_t j = 0; j < nc; ++j) {
      const float v = std::fabs(xr[j] * ws[j]);
      if (v > amax)
        amax = v;
    }
    const float sc = (amax > 1e-8f ? amax : 1e-8f) / 127.0f;
    const float inv = 1.0f / sc;
    a_scale[r] = sc;
    for (int64_t j = 0; j < nc; ++j) {
      int v = static_cast<int>(std::lrintf((xr[j] * ws[j]) * inv));
      if (v > 127)
        v = 127;
      else if (v < -127)
        v = -127;
      qr[j] = static_cast<int8_t>(v);
    }
  }
}

void lggpu_uma_prepare_gemv13_x(
    int64_t k,
    int64_t k_tier,
    const float* __restrict__ x,
    float* __restrict__ x_dev) {
  const v4f kOddScale = {1.0f, 0.0625f, 1.0f, 0.0625f};
  const int64_t groups_real = k / 128;
  const int64_t groups_tier = k_tier / 128;
  float* x_sums = x_dev + k_tier;
  for (int64_t grp = 0; grp < groups_real; ++grp) {
    const float* xg = x + grp * 128;
    float* xd = x_dev + grp * 128;
    v4f s0 = {0.f, 0.f, 0.f, 0.f};
    v4f s1 = {0.f, 0.f, 0.f, 0.f};
    for (int64_t j = 0; j < 128; j += 8) {
      const v4f v0 = load_u4(xg + j);
      const v4f v1 = load_u4(xg + j + 4);
      s0 += v0;
      s1 += v1;
      store_u4(xd + j, v0 * kOddScale);
      store_u4(xd + j + 4, v1 * kOddScale);
    }
    x_sums[grp] = -8.0f * hsum4(s0 + s1);
  }
  if (k_tier > k) {
    std::memset(x_dev + k, 0, static_cast<size_t>(k_tier - k) * 4u);
  }
  for (int64_t grp = groups_real; grp < groups_tier; ++grp)
    x_sums[grp] = 0.0f;
}

void lggpu_uma_im2col_quant_2d_dil_i8(
    const float* __restrict__ in,
    int8_t* __restrict__ q_out,
    float* __restrict__ a_scale,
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
    int64_t row_count) {
  const int64_t k_total = ic * kh * kw;
  const int64_t hw = H * W;
  const int64_t ohw = oh * ow;
  const int64_t khw = kh * kw;
  if (kh == 1 && kw == 1 && sh == 1 && sw == 1 && ph == 0 && pw == 0 &&
      dh == 1 && dw == 1) {
#ifdef _OPENMP
#pragma omp parallel if (row_count >= 16)
#endif
    {
      std::vector<float> row_buf(static_cast<size_t>(k_total));
      float* rb = row_buf.data();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int64_t r = 0; r < row_count; ++r) {
        const int64_t gidx = row_start + r;
        const int64_t n = gidx / ohw;
        const int64_t sp = gidx % ohw;
        const float* in_n = in + n * ic * hw + sp;
        for (int64_t c = 0; c < ic; ++c) {
          rb[c] = in_n[c * hw];
        }
        a_scale[r] = lsx_quant_row_f32_i8(rb, q_out + r * k_total, k_total);
      }
    }
    return;
  }
#ifdef _OPENMP
#pragma omp parallel if (row_count >= 16)
#endif
  {
    std::vector<float> row_buf(static_cast<size_t>(k_total));
    float* rb = row_buf.data();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t r = 0; r < row_count; ++r) {
      const int64_t gidx = row_start + r;
      const int64_t n = gidx / ohw;
      const int64_t sp = gidx % ohw;
      const int64_t oy = sp / ow;
      const int64_t ox = sp % ow;
      const int64_t iy0 = oy * sh - ph;
      const int64_t ix0 = ox * sw - pw;
      const int64_t max_iy = iy0 + (kh - 1) * dh;
      const int64_t max_ix = ix0 + (kw - 1) * dw;
      const float* in_n = in + n * ic * hw;
      if (dh == 1 && dw == 1 && iy0 >= 0 && iy0 + kh <= H && ix0 >= 0 &&
          ix0 + kw <= W) {
        if (kw == 3) {
          for (int64_t c = 0; c < ic; ++c) {
            const float* inc = in_n + c * hw;
            float* dc = rb + c * khw;
            for (int64_t fy = 0; fy < kh; ++fy) {
              const float* src_row = inc + (iy0 + fy) * W + ix0;
              dc[fy * 3 + 0] = src_row[0];
              dc[fy * 3 + 1] = src_row[1];
              dc[fy * 3 + 2] = src_row[2];
            }
          }
        } else {
          for (int64_t c = 0; c < ic; ++c) {
            const float* inc = in_n + c * hw;
            float* dc = rb + c * khw;
            for (int64_t fy = 0; fy < kh; ++fy) {
              std::memcpy(
                  dc + fy * kw,
                  inc + (iy0 + fy) * W + ix0,
                  static_cast<size_t>(kw) * sizeof(float));
            }
          }
        }
      } else if (iy0 >= 0 && max_iy < H && ix0 >= 0 && max_ix < W) {
        for (int64_t c = 0; c < ic; ++c) {
          const float* inc = in_n + c * hw;
          float* dc = rb + c * khw;
          for (int64_t fy = 0; fy < kh; ++fy) {
            const float* src_row = inc + (iy0 + fy * dh) * W + ix0;
            for (int64_t fx = 0; fx < kw; ++fx) {
              dc[fy * kw + fx] = src_row[fx * dw];
            }
          }
        }
      } else {
        for (int64_t c = 0; c < ic; ++c) {
          const float* inc = in_n + c * hw;
          float* dc = rb + c * khw;
          for (int64_t fy = 0; fy < kh; ++fy) {
            const int64_t iy = iy0 + fy * dh;
            if (iy < 0 || iy >= H) {
              std::memset(
                  dc + fy * kw, 0, static_cast<size_t>(kw) * sizeof(float));
            } else {
              const float* src_row = inc + iy * W;
              for (int64_t fx = 0; fx < kw; ++fx) {
                const int64_t ix = ix0 + fx * dw;
                dc[fy * kw + fx] = (ix >= 0 && ix < W) ? src_row[ix] : 0.0f;
              }
            }
          }
        }
      }
      a_scale[r] = lsx_quant_row_f32_i8(rb, q_out + r * k_total, k_total);
    }
  }
}

void lggpu_uma_add_i32_strided(
    int32_t* __restrict__ acc,
    const int32_t* __restrict__ c_dev,
    int64_t m,
    int64_t nc_real,
    int64_t c_stride) {
  const int64_t c4 = nc_real & ~3ll;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m * nc_real >= 8192)
#endif
  for (int64_t r = 0; r < m; ++r) {
    int32_t* ar = acc + r * nc_real;
    const int32_t* cr = c_dev + r * c_stride;
    for (int64_t c = 0; c < c4; c += 4) {
      v4i va, vc;
      std::memcpy(&va, ar + c, sizeof(v4i));
      std::memcpy(&vc, cr + c, sizeof(v4i));
      va += vc;
      std::memcpy(ar + c, &va, sizeof(v4i));
    }
    for (int64_t c = c4; c < nc_real; ++c)
      ar[c] += cr[c];
  }
}

void lggpu_uma_dequant_c_i32_to_nchw_bias_f32(
    const int32_t* __restrict__ acc,
    const int32_t* __restrict__ c_dev,
    int64_t c_stride,
    const float* __restrict__ a_scale,
    const float* __restrict__ w_scale,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t oc,
    int64_t ohw,
    int64_t row_start,
    int64_t row_count,
    int add_acc) {
  // Tile spatial rows into blocks of 64 to keep NCHW scatter writes sequential
  // within each output channel without materializing an intermediate [M, OC]
  // float buffer.
  constexpr int64_t kRBlk = 64;
  constexpr int64_t kCBlk = 16;
  const int64_t r_tiles = (row_count + kRBlk - 1) / kRBlk;
#ifdef _OPENMP
#pragma omp parallel if (row_count * oc >= 4096)
#endif
  {
    float tile_buf[kCBlk * kRBlk];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t rt = 0; rt < r_tiles; ++rt) {
      const int64_t r0 = rt * kRBlk;
      const int64_t rlen = std::min(kRBlk, row_count - r0);
      const int64_t g0 = row_start + r0;
      const bool single_n = ((g0 / ohw) == ((g0 + rlen - 1) / ohw));
      const int64_t n0 = g0 / ohw;
      const int64_t sp0 = g0 % ohw;
      for (int64_t c0 = 0; c0 < oc; c0 += kCBlk) {
        const int64_t clen = std::min(kCBlk, oc - c0);
        for (int64_t rr = 0; rr < rlen; ++rr) {
          const int64_t r = r0 + rr;
          const float as = a_scale[r];
          const int32_t* cr = c_dev + r * c_stride + c0;
          if (add_acc && acc != nullptr) {
            const int32_t* ar = acc + r * oc + c0;
            for (int64_t cc = 0; cc < clen; ++cc) {
              const float b = (bias != nullptr) ? bias[c0 + cc] : 0.0f;
              tile_buf[cc * kRBlk + rr] =
                  static_cast<float>(ar[cc] + cr[cc]) * as * w_scale[c0 + cc] +
                  b;
            }
          } else {
            for (int64_t cc = 0; cc < clen; ++cc) {
              const float b = (bias != nullptr) ? bias[c0 + cc] : 0.0f;
              tile_buf[cc * kRBlk + rr] =
                  static_cast<float>(cr[cc]) * as * w_scale[c0 + cc] + b;
            }
          }
        }
        if (single_n) {
          for (int64_t cc = 0; cc < clen; ++cc) {
            std::memcpy(
                out + (n0 * oc + c0 + cc) * ohw + sp0,
                tile_buf + cc * kRBlk,
                static_cast<size_t>(rlen) * sizeof(float));
          }
        } else {
          for (int64_t cc = 0; cc < clen; ++cc) {
            const float* src = tile_buf + cc * kRBlk;
            for (int64_t rr = 0; rr < rlen; ++rr) {
              const int64_t gidx = g0 + rr;
              const int64_t nn = gidx / ohw;
              const int64_t sp = gidx % ohw;
              out[(nn * oc + c0 + cc) * ohw + sp] = src[rr];
            }
          }
        }
      }
    }
  }
}

void lggpu_uma_f32_to_nchw_f32(
    const float* __restrict__ src,
    float* __restrict__ out,
    int64_t c_stride,
    int64_t oc,
    int64_t ohw,
    int64_t row_start,
    int64_t row_count) {
  constexpr int64_t kRBlk = 64;
  constexpr int64_t kCBlk = 16;
  const int64_t r_tiles = (row_count + kRBlk - 1) / kRBlk;
#ifdef _OPENMP
#pragma omp parallel if (row_count * oc >= 4096)
#endif
  {
    float tile_buf[kCBlk * kRBlk];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t rt = 0; rt < r_tiles; ++rt) {
      const int64_t r0 = rt * kRBlk;
      const int64_t rlen = std::min(kRBlk, row_count - r0);
      const int64_t g0 = row_start + r0;
      const bool single_n = ((g0 / ohw) == ((g0 + rlen - 1) / ohw));
      const int64_t n0 = g0 / ohw;
      const int64_t sp0 = g0 % ohw;
      for (int64_t c0 = 0; c0 < oc; c0 += kCBlk) {
        const int64_t clen = std::min(kCBlk, oc - c0);
        for (int64_t rr = 0; rr < rlen; ++rr) {
          const float* sr = src + (r0 + rr) * c_stride + c0;
          for (int64_t cc = 0; cc < clen; ++cc) {
            tile_buf[cc * kRBlk + rr] = sr[cc];
          }
        }
        if (single_n) {
          for (int64_t cc = 0; cc < clen; ++cc) {
            std::memcpy(
                out + (n0 * oc + c0 + cc) * ohw + sp0,
                tile_buf + cc * kRBlk,
                static_cast<size_t>(rlen) * sizeof(float));
          }
        } else {
          for (int64_t cc = 0; cc < clen; ++cc) {
            const float* sb = tile_buf + cc * kRBlk;
            for (int64_t rr = 0; rr < rlen; ++rr) {
              const int64_t gidx = g0 + rr;
              const int64_t nn = gidx / ohw;
              const int64_t sp = gidx % ohw;
              out[(nn * oc + c0 + cc) * ohw + sp] = sb[rr];
            }
          }
        }
      }
    }
  }
}

} // extern "C"

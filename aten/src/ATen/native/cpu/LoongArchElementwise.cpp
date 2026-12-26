// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// Elementwise, transpose, nearest-neighbour upsample and full-sum kernels for
// the LSX CPU path. All of them take raw host pointers: no tensor, no device,
// no allocation.
//
// Moved out of lggpu/csrc/lggpu_uma_ops.cpp on 2026-12-04 with the exported
// prefix changed from lggpu_uma_ to lsx_.
#include <ATen/ATen.h>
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

#if defined(CPU_CAPABILITY_LSX)
namespace at::native {

void lsx_transpose_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int64_t rows,
    int64_t cols) {
  // src is [rows, cols], dst is [cols, rows]; 32x32 cache-blocked OpenMP
  // transpose.
  constexpr int64_t kB = 32;
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (rows * cols >= 65536)
#endif
  for (int64_t r0 = 0; r0 < rows; r0 += kB) {
    for (int64_t c0 = 0; c0 < cols; c0 += kB) {
      const int64_t r1 = std::min(r0 + kB, rows);
      const int64_t c1 = std::min(c0 + kB, cols);
      for (int64_t r = r0; r < r1; ++r) {
        const float* sr = src + r * cols;
        for (int64_t c = c0; c < c1; ++c) {
          dst[c * rows + r] = sr[c];
        }
      }
    }
  }
}

void lsx_upsample_nearest2d_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int64_t N,
    int64_t C,
    int64_t IH,
    int64_t IW,
    int64_t OH,
    int64_t OW) {
  const int64_t NC = N * C;
  const int64_t in_plane = IH * IW;
  const int64_t out_plane = OH * OW;
  if (OH == 2 * IH && OW == 2 * IW) {
#ifdef _OPENMP
#pragma omp parallel if (NC >= 4 && out_plane >= 256)
#endif
    {
      std::vector<float> in_row(static_cast<size_t>(IW));
      std::vector<float> out_row(static_cast<size_t>(OW));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int64_t nc = 0; nc < NC; ++nc) {
        const float* sp = src + nc * in_plane;
        float* dp = dst + nc * out_plane;
        for (int64_t ih = 0; ih < IH; ++ih) {
          std::memcpy(
              in_row.data(),
              sp + ih * IW,
              static_cast<size_t>(IW) * sizeof(float));
          for (int64_t iw = 0; iw < IW; ++iw) {
            const float v = in_row[static_cast<size_t>(iw)];
            out_row[static_cast<size_t>(iw * 2)] = v;
            out_row[static_cast<size_t>(iw * 2 + 1)] = v;
          }
          const size_t row_bytes = static_cast<size_t>(OW) * sizeof(float);
          std::memcpy(dp + (2 * ih) * OW, out_row.data(), row_bytes);
          std::memcpy(dp + (2 * ih + 1) * OW, out_row.data(), row_bytes);
        }
      }
    }
    return;
  }
  std::vector<int64_t> ix_map(static_cast<size_t>(OW));
  for (int64_t ow = 0; ow < OW; ++ow) {
    ix_map[static_cast<size_t>(ow)] = std::min(IW - 1, (ow * IW) / OW);
  }
#ifdef _OPENMP
#pragma omp parallel if (NC >= 4 && out_plane >= 256)
#endif
  {
    std::vector<float> out_row(static_cast<size_t>(OW));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t nc = 0; nc < NC; ++nc) {
      const float* sp = src + nc * in_plane;
      float* dp = dst + nc * out_plane;
      for (int64_t oh = 0; oh < OH; ++oh) {
        const int64_t iy = std::min(IH - 1, (oh * IH) / OH);
        const float* srow = sp + iy * IW;
        for (int64_t ow = 0; ow < OW; ++ow) {
          out_row[static_cast<size_t>(ow)] =
              srow[ix_map[static_cast<size_t>(ow)]];
        }
        std::memcpy(
            dp + oh * OW,
            out_row.data(),
            static_cast<size_t>(OW) * sizeof(float));
      }
    }
  }
}

void lsx_ew_f32(
    int op,
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ o,
    int64_t n) {
  const int64_t n4 = n & ~3ll;
  if (op == 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n4; i += 4) {
      store_u4(o + i, load_u4(a + i) + load_u4(b + i));
    }
    for (int64_t i = n4; i < n; ++i)
      o[i] = a[i] + b[i];
  } else if (op == 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n4; i += 4) {
      store_u4(o + i, load_u4(a + i) * load_u4(b + i));
    }
    for (int64_t i = n4; i < n; ++i)
      o[i] = a[i] * b[i];
  } else if (op == 3) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n4; i += 4) {
      store_u4(o + i, load_u4(a + i) - load_u4(b + i));
    }
    for (int64_t i = n4; i < n; ++i)
      o[i] = a[i] - b[i];
  }
}

float lsx_sum_f32(const float* __restrict__ x, int64_t n) {
  v4f s0 = {0.f, 0.f, 0.f, 0.f};
  v4f s1 = {0.f, 0.f, 0.f, 0.f};
  int64_t i = 0;
  for (; i + 8 <= n; i += 8) {
    s0 += load_u4(x + i);
    s1 += load_u4(x + i + 4);
  }
  float sum = hsum4(s0 + s1);
  for (; i < n; ++i)
    sum += x[i];
  return sum;
}

void lsx_add_inplace_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int64_t n) {
  const int64_t n4 = n & ~3ll;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
  for (int64_t i = 0; i < n4; i += 4) {
    store_u4(dst + i, load_u4(dst + i) + load_u4(src + i));
  }
  for (int64_t i = n4; i < n; ++i)
    dst[i] += src[i];
}

void lsx_add_bias_rows_strided_inplace_f32(
    float* __restrict__ out,
    int64_t out_stride,
    const float* __restrict__ bias,
    int64_t m,
    int64_t n) {
  if (bias == nullptr || m <= 0 || n <= 0)
    return;
  const int64_t n4 = n & ~3ll;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m * n >= 16384)
#endif
  for (int64_t r = 0; r < m; ++r) {
    float* dst = out + r * out_stride;
    for (int64_t c = 0; c < n4; c += 4) {
      store_u4(dst + c, load_u4(dst + c) + load_u4(bias + c));
    }
    for (int64_t c = n4; c < n; ++c) {
      dst[c] += bias[c];
    }
  }
}

void lsx_ew_broadcast_f32(
    int op,
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ o,
    int64_t outer,
    int64_t mid,
    int64_t inner) {
  const int64_t total_om = outer * mid;
  const int64_t inner4 = inner & ~3ll;
  if (inner == 1) {
    const int64_t m4 = mid & ~3ll;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total_om >= 4096)
#endif
    for (int64_t r = 0; r < outer; ++r) {
      const float* ar = a + r * mid;
      float* orow = o + r * mid;
      if (op == 0) {
        for (int64_t c = 0; c < m4; c += 4)
          store_u4(orow + c, load_u4(ar + c) + load_u4(b + c));
        for (int64_t c = m4; c < mid; ++c)
          orow[c] = ar[c] + b[c];
      } else if (op == 1) {
        for (int64_t c = 0; c < m4; c += 4)
          store_u4(orow + c, load_u4(ar + c) * load_u4(b + c));
        for (int64_t c = m4; c < mid; ++c)
          orow[c] = ar[c] * b[c];
      } else if (op == 3) {
        for (int64_t c = 0; c < m4; c += 4)
          store_u4(orow + c, load_u4(ar + c) - load_u4(b + c));
        for (int64_t c = m4; c < mid; ++c)
          orow[c] = ar[c] - b[c];
      }
    }
    return;
  }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total_om * inner >= 16384)
#endif
  for (int64_t idx = 0; idx < total_om; ++idx) {
    const int64_t m = idx % mid;
    const float bv = b[m];
    const v4f b4 = {bv, bv, bv, bv};
    const float* ar = a + idx * inner;
    float* orow = o + idx * inner;
    if (op == 0) {
      for (int64_t i = 0; i < inner4; i += 4)
        store_u4(orow + i, load_u4(ar + i) + b4);
      for (int64_t i = inner4; i < inner; ++i)
        orow[i] = ar[i] + bv;
    } else if (op == 1) {
      for (int64_t i = 0; i < inner4; i += 4)
        store_u4(orow + i, load_u4(ar + i) * b4);
      for (int64_t i = inner4; i < inner; ++i)
        orow[i] = ar[i] * bv;
    } else if (op == 3) {
      for (int64_t i = 0; i < inner4; i += 4)
        store_u4(orow + i, load_u4(ar + i) - b4);
      for (int64_t i = inner4; i < inner; ++i)
        orow[i] = ar[i] - bv;
    }
  }
}

void lsx_ew_strided2d_f32(
    int op,
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ o,
    int64_t rows,
    int64_t cols,
    int64_t stride_a,
    int64_t stride_b) {
  const int64_t c4 = cols & ~3ll;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rows * cols >= 8192)
#endif
  for (int64_t r = 0; r < rows; ++r) {
    const float* ar = a + r * stride_a;
    const float* br = b + r * stride_b;
    float* orow = o + r * cols;
    if (op == 0) {
      for (int64_t c = 0; c < c4; c += 4)
        store_u4(orow + c, load_u4(ar + c) + load_u4(br + c));
      for (int64_t c = c4; c < cols; ++c)
        orow[c] = ar[c] + br[c];
    } else if (op == 1) {
      for (int64_t c = 0; c < c4; c += 4)
        store_u4(orow + c, load_u4(ar + c) * load_u4(br + c));
      for (int64_t c = c4; c < cols; ++c)
        orow[c] = ar[c] * br[c];
    } else if (op == 3) {
      for (int64_t c = 0; c < c4; c += 4)
        store_u4(orow + c, load_u4(ar + c) - load_u4(br + c));
      for (int64_t c = c4; c < cols; ++c)
        orow[c] = ar[c] - br[c];
    }
  }
}

void lsx_ew_scalar_f32(
    int op,
    const float* a,
    float b,
    float* o,
    int64_t n) {
  const int64_t n4 = n & ~3ll;
  const v4f b4 = {b, b, b, b};
  if (op == 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n4; i += 4) {
      store_u4(o + i, load_u4(a + i) + b4);
    }
    for (int64_t i = n4; i < n; ++i)
      o[i] = a[i] + b;
  } else if (op == 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n4; i += 4) {
      store_u4(o + i, load_u4(a + i) * b4);
    }
    for (int64_t i = n4; i < n; ++i)
      o[i] = a[i] * b;
  } else if (op == 3) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n4; i += 4) {
      store_u4(o + i, load_u4(a + i) - b4);
    }
    for (int64_t i = n4; i < n; ++i)
      o[i] = a[i] - b;
  } else if (op == 4) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n4; i += 4) {
      store_u4(o + i, load_u4(a + i) / b4);
    }
    for (int64_t i = n4; i < n; ++i)
      o[i] = a[i] / b;
  }
}

void lsx_bmm_m1_f32(
    int64_t B,
    int64_t K,
    int64_t N,
    const float* __restrict__ a,
    int64_t a_sb,
    int64_t a_sk,
    const float* __restrict__ b,
    int64_t b_sb,
    int64_t b_sk,
    int64_t b_sn,
    float* __restrict__ out,
    int64_t o_sb,
    int64_t o_sn) {
  if (B <= 0 || K <= 0 || N <= 0)
    return;
  if (a_sk == 1 && b_sk == 1) {
    // Q @ K^T form: b[b, :, j] is contiguous along K for each j.
    const int64_t k4 = K & ~3ll;
    const int64_t k8 = K & ~7ll;
    const int64_t total = B * N;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total * K >= 16384)
#endif
    for (int64_t idx = 0; idx < total; ++idx) {
      const int64_t batch = idx / N;
      const int64_t j = idx % N;
      const float* ap = a + batch * a_sb;
      const float* bp = b + batch * b_sb + j * b_sn;
      v4f s0 = {0.f, 0.f, 0.f, 0.f};
      v4f s1 = {0.f, 0.f, 0.f, 0.f};
      int64_t k = 0;
      for (; k < k8; k += 8) {
        s0 += load_u4(ap + k) * load_u4(bp + k);
        s1 += load_u4(ap + k + 4) * load_u4(bp + k + 4);
      }
      for (; k < k4; k += 4) {
        s0 += load_u4(ap + k) * load_u4(bp + k);
      }
      float acc = hsum4(s0 + s1);
      for (; k < K; ++k) {
        acc += ap[k] * bp[k];
      }
      out[batch * o_sb + j * o_sn] = acc;
    }
    return;
  }
  if (b_sn == 1 && o_sn == 1) {
    // P @ V form: b[b, k, :] and out[b, :] are contiguous along N.
    const int64_t n4 = N & ~3ll;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (B >= 2 && B * K * N >= 16384)
#endif
    for (int64_t batch = 0; batch < B; ++batch) {
      const float* ap = a + batch * a_sb;
      const float* bp = b + batch * b_sb;
      float* op = out + batch * o_sb;
      for (int64_t j = 0; j < n4; j += 4) {
        store_u4(op + j, v4f{0.f, 0.f, 0.f, 0.f});
      }
      for (int64_t j = n4; j < N; ++j) {
        op[j] = 0.f;
      }
      int64_t k = 0;
      for (; k + 4 <= K; k += 4) {
        const float a0 = ap[k * a_sk];
        const float a1 = ap[(k + 1) * a_sk];
        const float a2 = ap[(k + 2) * a_sk];
        const float a3 = ap[(k + 3) * a_sk];
        const v4f v0 = {a0, a0, a0, a0};
        const v4f v1 = {a1, a1, a1, a1};
        const v4f v2 = {a2, a2, a2, a2};
        const v4f v3 = {a3, a3, a3, a3};
        const float* r0 = bp + k * b_sk;
        const float* r1 = bp + (k + 1) * b_sk;
        const float* r2 = bp + (k + 2) * b_sk;
        const float* r3 = bp + (k + 3) * b_sk;
        for (int64_t j = 0; j < n4; j += 4) {
          v4f acc = load_u4(op + j);
          acc += v0 * load_u4(r0 + j);
          acc += v1 * load_u4(r1 + j);
          acc += v2 * load_u4(r2 + j);
          acc += v3 * load_u4(r3 + j);
          store_u4(op + j, acc);
        }
        for (int64_t j = n4; j < N; ++j) {
          op[j] += a0 * r0[j] + a1 * r1[j] + a2 * r2[j] + a3 * r3[j];
        }
      }
      for (; k < K; ++k) {
        const float ak = ap[k * a_sk];
        const v4f vk = {ak, ak, ak, ak};
        const float* rk = bp + k * b_sk;
        for (int64_t j = 0; j < n4; j += 4) {
          store_u4(op + j, load_u4(op + j) + vk * load_u4(rk + j));
        }
        for (int64_t j = n4; j < N; ++j) {
          op[j] += ak * rk[j];
        }
      }
    }
  }
}

} // namespace at::native
#elif defined(CPU_CAPABILITY_LASX)
namespace at::native {

void lasx_transpose_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int64_t rows,
    int64_t cols) {
  constexpr int64_t kB = 32;
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (rows * cols >= 65536)
#endif
  for (int64_t r0 = 0; r0 < rows; r0 += kB) {
    for (int64_t c0 = 0; c0 < cols; c0 += kB) {
      const int64_t r1 = std::min(r0 + kB, rows);
      const int64_t c1 = std::min(c0 + kB, cols);
      for (int64_t r = r0; r < r1; ++r) {
        const float* sr = src + r * cols;
        for (int64_t c = c0; c < c1; ++c) {
          dst[c * rows + r] = sr[c];
        }
      }
    }
  }
}

void lasx_ew_f32(
    int op,
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ o,
    int64_t n) {
  const int64_t n8 = n & ~7ll;
  if (op == 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n8; i += 8) {
      store_u8(o + i, load_u8(a + i) + load_u8(b + i));
    }
    for (int64_t i = n8; i < n; ++i)
      o[i] = a[i] + b[i];
  } else if (op == 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n8; i += 8) {
      store_u8(o + i, load_u8(a + i) * load_u8(b + i));
    }
    for (int64_t i = n8; i < n; ++i)
      o[i] = a[i] * b[i];
  } else if (op == 3) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n8; i += 8) {
      store_u8(o + i, load_u8(a + i) - load_u8(b + i));
    }
    for (int64_t i = n8; i < n; ++i)
      o[i] = a[i] - b[i];
  }
}

float lasx_sum_f32(const float* __restrict__ x, int64_t n) {
  v8f s0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  v8f s1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  int64_t i = 0;
  for (; i + 16 <= n; i += 16) {
    s0 += load_u8(x + i);
    s1 += load_u8(x + i + 8);
  }
  for (; i + 8 <= n; i += 8) {
    s0 += load_u8(x + i);
  }
  float sum = hsum8(s0 + s1);
  for (; i < n; ++i)
    sum += x[i];
  return sum;
}

void lasx_add_inplace_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int64_t n) {
  const int64_t n8 = n & ~7ll;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
  for (int64_t i = 0; i < n8; i += 8) {
    store_u8(dst + i, load_u8(dst + i) + load_u8(src + i));
  }
  for (int64_t i = n8; i < n; ++i)
    dst[i] += src[i];
}

void lasx_add_bias_rows_strided_inplace_f32(
    float* __restrict__ out,
    int64_t out_stride,
    const float* __restrict__ bias,
    int64_t m,
    int64_t n) {
  if (bias == nullptr || m <= 0 || n <= 0)
    return;
  const int64_t n8 = n & ~7ll;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (m * n >= 16384)
#endif
  for (int64_t r = 0; r < m; ++r) {
    float* dst = out + r * out_stride;
    for (int64_t c = 0; c < n8; c += 8) {
      store_u8(dst + c, load_u8(dst + c) + load_u8(bias + c));
    }
    for (int64_t c = n8; c < n; ++c) {
      dst[c] += bias[c];
    }
  }
}

void lasx_ew_broadcast_f32(
    int op,
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ o,
    int64_t outer,
    int64_t mid,
    int64_t inner) {
  const int64_t total_om = outer * mid;
  const int64_t inner8 = inner & ~7ll;
  if (inner == 1) {
    const int64_t m8 = mid & ~7ll;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total_om >= 4096)
#endif
    for (int64_t r = 0; r < outer; ++r) {
      const float* ar = a + r * mid;
      float* orow = o + r * mid;
      if (op == 0) {
        for (int64_t c = 0; c < m8; c += 8)
          store_u8(orow + c, load_u8(ar + c) + load_u8(b + c));
        for (int64_t c = m8; c < mid; ++c)
          orow[c] = ar[c] + b[c];
      } else if (op == 1) {
        for (int64_t c = 0; c < m8; c += 8)
          store_u8(orow + c, load_u8(ar + c) * load_u8(b + c));
        for (int64_t c = m8; c < mid; ++c)
          orow[c] = ar[c] * b[c];
      } else if (op == 3) {
        for (int64_t c = 0; c < m8; c += 8)
          store_u8(orow + c, load_u8(ar + c) - load_u8(b + c));
        for (int64_t c = m8; c < mid; ++c)
          orow[c] = ar[c] - b[c];
      }
    }
    return;
  }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total_om * inner >= 16384)
#endif
  for (int64_t idx = 0; idx < total_om; ++idx) {
    const int64_t m = idx % mid;
    const float bv = b[m];
    const v8f b8 = {bv, bv, bv, bv, bv, bv, bv, bv};
    const float* ar = a + idx * inner;
    float* orow = o + idx * inner;
    if (op == 0) {
      for (int64_t i = 0; i < inner8; i += 8)
        store_u8(orow + i, load_u8(ar + i) + b8);
      for (int64_t i = inner8; i < inner; ++i)
        orow[i] = ar[i] + bv;
    } else if (op == 1) {
      for (int64_t i = 0; i < inner8; i += 8)
        store_u8(orow + i, load_u8(ar + i) * b8);
      for (int64_t i = inner8; i < inner; ++i)
        orow[i] = ar[i] * bv;
    } else if (op == 3) {
      for (int64_t i = 0; i < inner8; i += 8)
        store_u8(orow + i, load_u8(ar + i) - b8);
      for (int64_t i = inner8; i < inner; ++i)
        orow[i] = ar[i] - bv;
    }
  }
}

void lasx_ew_strided2d_f32(
    int op,
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ o,
    int64_t rows,
    int64_t cols,
    int64_t stride_a,
    int64_t stride_b) {
  const int64_t c8 = cols & ~7ll;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rows * cols >= 8192)
#endif
  for (int64_t r = 0; r < rows; ++r) {
    const float* ar = a + r * stride_a;
    const float* br = b + r * stride_b;
    float* orow = o + r * cols;
    if (op == 0) {
      for (int64_t c = 0; c < c8; c += 8)
        store_u8(orow + c, load_u8(ar + c) + load_u8(br + c));
      for (int64_t c = c8; c < cols; ++c)
        orow[c] = ar[c] + br[c];
    } else if (op == 1) {
      for (int64_t c = 0; c < c8; c += 8)
        store_u8(orow + c, load_u8(ar + c) * load_u8(br + c));
      for (int64_t c = c8; c < cols; ++c)
        orow[c] = ar[c] * br[c];
    } else if (op == 3) {
      for (int64_t c = 0; c < c8; c += 8)
        store_u8(orow + c, load_u8(ar + c) - load_u8(br + c));
      for (int64_t c = c8; c < cols; ++c)
        orow[c] = ar[c] - br[c];
    }
  }
}

void lasx_ew_scalar_f32(
    int op,
    const float* a,
    float b,
    float* o,
    int64_t n) {
  const int64_t n8 = n & ~7ll;
  const v8f b8 = {b, b, b, b, b, b, b, b};
  if (op == 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n8; i += 8) {
      store_u8(o + i, load_u8(a + i) + b8);
    }
    for (int64_t i = n8; i < n; ++i)
      o[i] = a[i] + b;
  } else if (op == 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n8; i += 8) {
      store_u8(o + i, load_u8(a + i) * b8);
    }
    for (int64_t i = n8; i < n; ++i)
      o[i] = a[i] * b;
  } else if (op == 3) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n8; i += 8) {
      store_u8(o + i, load_u8(a + i) - b8);
    }
    for (int64_t i = n8; i < n; ++i)
      o[i] = a[i] - b;
  } else if (op == 4) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (int64_t i = 0; i < n8; i += 8) {
      store_u8(o + i, load_u8(a + i) / b8);
    }
    for (int64_t i = n8; i < n; ++i)
      o[i] = a[i] / b;
  }
}

void lasx_bmm_m1_f32(
    int64_t B,
    int64_t K,
    int64_t N,
    const float* __restrict__ a,
    int64_t a_sb,
    int64_t a_sk,
    const float* __restrict__ b,
    int64_t b_sb,
    int64_t b_sk,
    int64_t b_sn,
    float* __restrict__ out,
    int64_t o_sb,
    int64_t o_sn) {
  if (B <= 0 || K <= 0 || N <= 0)
    return;
  if (a_sk == 1 && b_sk == 1) {
    const int64_t k8 = K & ~7ll;
    const int64_t k16 = K & ~15ll;
    const int64_t total = B * N;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total * K >= 16384)
#endif
    for (int64_t idx = 0; idx < total; ++idx) {
      const int64_t batch = idx / N;
      const int64_t j = idx % N;
      const float* ap = a + batch * a_sb;
      const float* bp = b + batch * b_sb + j * b_sn;
      v8f s0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      v8f s1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      int64_t k = 0;
      for (; k < k16; k += 16) {
        s0 += load_u8(ap + k) * load_u8(bp + k);
        s1 += load_u8(ap + k + 8) * load_u8(bp + k + 8);
      }
      for (; k < k8; k += 8) {
        s0 += load_u8(ap + k) * load_u8(bp + k);
      }
      float acc = hsum8(s0 + s1);
      for (; k < K; ++k) {
        acc += ap[k] * bp[k];
      }
      out[batch * o_sb + j * o_sn] = acc;
    }
    return;
  }
  if (b_sn == 1 && o_sn == 1) {
    const int64_t n8 = N & ~7ll;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (B >= 2 && B * K * N >= 16384)
#endif
    for (int64_t batch = 0; batch < B; ++batch) {
      const float* ap = a + batch * a_sb;
      const float* bp = b + batch * b_sb;
      float* op = out + batch * o_sb;
      for (int64_t j = 0; j < n8; j += 8) {
        store_u8(op + j, v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
      }
      for (int64_t j = n8; j < N; ++j) {
        op[j] = 0.f;
      }
      int64_t k = 0;
      for (; k + 4 <= K; k += 4) {
        const float a0 = ap[k * a_sk];
        const float a1 = ap[(k + 1) * a_sk];
        const float a2 = ap[(k + 2) * a_sk];
        const float a3 = ap[(k + 3) * a_sk];
        const v8f v0 = {a0, a0, a0, a0, a0, a0, a0, a0};
        const v8f v1 = {a1, a1, a1, a1, a1, a1, a1, a1};
        const v8f v2 = {a2, a2, a2, a2, a2, a2, a2, a2};
        const v8f v3 = {a3, a3, a3, a3, a3, a3, a3, a3};
        const float* r0 = bp + k * b_sk;
        const float* r1 = bp + (k + 1) * b_sk;
        const float* r2 = bp + (k + 2) * b_sk;
        const float* r3 = bp + (k + 3) * b_sk;
        for (int64_t j = 0; j < n8; j += 8) {
          v8f acc = load_u8(op + j);
          acc += v0 * load_u8(r0 + j);
          acc += v1 * load_u8(r1 + j);
          acc += v2 * load_u8(r2 + j);
          acc += v3 * load_u8(r3 + j);
          store_u8(op + j, acc);
        }
        for (int64_t j = n8; j < N; ++j) {
          op[j] += a0 * r0[j] + a1 * r1[j] + a2 * r2[j] + a3 * r3[j];
        }
      }
      for (; k < K; ++k) {
        const float ak = ap[k * a_sk];
        const v8f vk = {ak, ak, ak, ak, ak, ak, ak, ak};
        const float* rk = bp + k * b_sk;
        for (int64_t j = 0; j < n8; j += 8) {
          store_u8(op + j, load_u8(op + j) + vk * load_u8(rk + j));
        }
        for (int64_t j = n8; j < N; ++j) {
          op[j] += ak * rk[j];
        }
      }
    }
  }
}

void lasx_upsample_nearest2d_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int64_t N,
    int64_t C,
    int64_t IH,
    int64_t IW,
    int64_t OH,
    int64_t OW) {
  const int64_t NC = N * C;
  const int64_t in_plane = IH * IW;
  const int64_t out_plane = OH * OW;
  if (OH == IH && OW == IW) {
    if (src != dst) {
      std::memcpy(dst, src, static_cast<size_t>(NC * in_plane) * sizeof(float));
    }
    return;
  }
  if (OH == 2 * IH && OW == 2 * IW) {
    const int64_t iw8 = IW & ~7ll;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (NC >= 4 && out_plane >= 256)
#endif
    for (int64_t nc = 0; nc < NC; ++nc) {
      const float* sp = src + nc * in_plane;
      float* dp = dst + nc * out_plane;
      for (int64_t ih = 0; ih < IH; ++ih) {
        const float* srow = sp + ih * IW;
        float* d0 = dp + (2 * ih) * OW;
        float* d1 = dp + (2 * ih + 1) * OW;
        int64_t iw = 0;
        for (; iw < iw8; iw += 8) {
          const __m256i v = __lasx_xvld(srow + iw, 0);
          const __m256i lo = __lasx_xvilvl_w(v, v);
          const __m256i hi = __lasx_xvilvh_w(v, v);
          const __m256i out0 = __lasx_xvpermi_q(hi, lo, 0x20);
          const __m256i out1 = __lasx_xvpermi_q(hi, lo, 0x31);
          __lasx_xvst(out0, d0 + iw * 2, 0);
          __lasx_xvst(out1, d0 + iw * 2, 32);
          __lasx_xvst(out0, d1 + iw * 2, 0);
          __lasx_xvst(out1, d1 + iw * 2, 32);
        }
        for (; iw < IW; ++iw) {
          const float v = srow[iw];
          d0[iw * 2] = v;
          d0[iw * 2 + 1] = v;
          d1[iw * 2] = v;
          d1[iw * 2 + 1] = v;
        }
      }
    }
    return;
  }
  std::vector<int64_t> ix_map(static_cast<size_t>(OW));
  for (int64_t ow = 0; ow < OW; ++ow) {
    ix_map[static_cast<size_t>(ow)] = std::min(IW - 1, (ow * IW) / OW);
  }
#ifdef _OPENMP
#pragma omp parallel if (NC >= 4 && out_plane >= 256)
#endif
  {
    std::vector<float> out_row(static_cast<size_t>(OW));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t nc = 0; nc < NC; ++nc) {
      const float* sp = src + nc * in_plane;
      float* dp = dst + nc * out_plane;
      for (int64_t oh = 0; oh < OH; ++oh) {
        const int64_t iy = std::min(IH - 1, (oh * IH) / OH);
        const float* srow = sp + iy * IW;
        for (int64_t ow = 0; ow < OW; ++ow) {
          out_row[static_cast<size_t>(ow)] =
              srow[ix_map[static_cast<size_t>(ow)]];
        }
        std::memcpy(
            dp + oh * OW,
            out_row.data(),
            static_cast<size_t>(OW) * sizeof(float));
      }
    }
  }
}

} // namespace at::native
#endif // defined(CPU_CAPABILITY_LSX) || defined(CPU_CAPABILITY_LASX)

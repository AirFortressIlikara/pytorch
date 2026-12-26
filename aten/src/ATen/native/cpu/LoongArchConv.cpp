// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// Convolution and layout kernels for ATen: im2col (plain and dilated),
// col2im, depthwise 1D/2D and the generic 2D convolution, all on host pointers.
//
// Moved out of the original Torch LG200 host implementation on 2026-12-04
// with the exported prefix changed to lsx_.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "LoongArchOps.h"
#include "LoongArchVec.h"

#if defined(CPU_CAPABILITY_LSX)

namespace at::native {

void lsx_im2col_2d_f32(
    const float* __restrict__ in,
    float* __restrict__ col,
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
    int64_t row_count) {
  const int64_t k_total = ic * kh * kw;
  const int64_t hw = H * W;
  const int64_t ohw = oh * ow;
  if (kh == 1 && kw == 1 && sh == 1 && sw == 1 && ph == 0 && pw == 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (row_count >= 16)
#endif
    for (int64_t r = 0; r < row_count; ++r) {
      const int64_t gidx = row_start + r;
      const int64_t n = gidx / ohw;
      const int64_t sp = gidx % ohw;
      const float* in_n = in + n * ic * hw + sp;
      float* dst = col + r * k_total;
      for (int64_t c = 0; c < ic; ++c) {
        dst[c] = in_n[c * hw];
      }
    }
    return;
  }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (row_count >= 16)
#endif
  for (int64_t r = 0; r < row_count; ++r) {
    const int64_t gidx = row_start + r;
    const int64_t n = gidx / ohw;
    const int64_t sp = gidx % ohw;
    const int64_t oy = sp / ow;
    const int64_t ox = sp % ow;
    const int64_t iy0 = oy * sh - ph;
    const int64_t ix0 = ox * sw - pw;
    const float* in_n = in + n * ic * hw;
    float* dst = col + r * k_total;
    if (iy0 >= 0 && iy0 + kh <= H && ix0 >= 0 && ix0 + kw <= W) {
      for (int64_t c = 0; c < ic; ++c) {
        const float* inc = in_n + c * hw;
        float* dc = dst + c * kh * kw;
        for (int64_t fy = 0; fy < kh; ++fy) {
          const float* src_row = inc + (iy0 + fy) * W + ix0;
          for (int64_t fx = 0; fx < kw; ++fx) {
            dc[fy * kw + fx] = src_row[fx];
          }
        }
      }
    } else {
      for (int64_t c = 0; c < ic; ++c) {
        const float* inc = in_n + c * hw;
        float* dc = dst + c * kh * kw;
        for (int64_t fy = 0; fy < kh; ++fy) {
          const int64_t iy = iy0 + fy;
          if (iy < 0 || iy >= H) {
            std::memset(
                dc + fy * kw, 0, static_cast<size_t>(kw) * sizeof(float));
          } else {
            const float* src_row = inc + iy * W;
            for (int64_t fx = 0; fx < kw; ++fx) {
              const int64_t ix = ix0 + fx;
              dc[fy * kw + fx] = (ix >= 0 && ix < W) ? src_row[ix] : 0.0f;
            }
          }
        }
      }
    }
  }
}

void lsx_im2col_1d_f32(
    const float* __restrict__ in,
    float* __restrict__ col,
    int64_t ic,
    int64_t L,
    int64_t kl,
    int64_t sl,
    int64_t pl,
    int64_t ol,
    int64_t row_start,
    int64_t row_count) {
  const int64_t k_total = ic * kl;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (row_count >= 16)
#endif
  for (int64_t r = 0; r < row_count; ++r) {
    const int64_t gidx = row_start + r;
    const int64_t n = gidx / ol;
    const int64_t ox = gidx % ol;
    const int64_t ix0 = ox * sl - pl;
    const float* in_n = in + n * ic * L;
    float* dst = col + r * k_total;
    if (ix0 >= 0 && ix0 + kl <= L) {
      for (int64_t c = 0; c < ic; ++c) {
        const float* src = in_n + c * L + ix0;
        float* dc = dst + c * kl;
        for (int64_t fx = 0; fx < kl; ++fx)
          dc[fx] = src[fx];
      }
    } else {
      for (int64_t c = 0; c < ic; ++c) {
        const float* src = in_n + c * L;
        float* dc = dst + c * kl;
        for (int64_t fx = 0; fx < kl; ++fx) {
          const int64_t ix = ix0 + fx;
          dc[fx] = (ix >= 0 && ix < L) ? src[ix] : 0.0f;
        }
      }
    }
  }
}

void lsx_im2col_2d_dil_f32(
    const float* __restrict__ in,
    float* __restrict__ col,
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
  if (dh == 1 && dw == 1) {
    lsx_im2col_2d_f32(
        in,
        col,
        ic,
        H,
        W,
        kh,
        kw,
        sh,
        sw,
        ph,
        pw,
        oh,
        ow,
        row_start,
        row_count);
    return;
  }
  const int64_t k_total = ic * kh * kw;
  const int64_t hw = H * W;
  const int64_t ohw = oh * ow;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (row_count >= 16)
#endif
  for (int64_t r = 0; r < row_count; ++r) {
    const int64_t gidx = row_start + r;
    const int64_t n = gidx / ohw;
    const int64_t sp = gidx % ohw;
    const int64_t oy = sp / ow;
    const int64_t ox = sp % ow;
    const int64_t iy0 = oy * sh - ph;
    const int64_t ix0 = ox * sw - pw;
    const float* in_n = in + n * ic * hw;
    float* dst = col + r * k_total;
    for (int64_t c = 0; c < ic; ++c) {
      const float* inc = in_n + c * hw;
      float* dc = dst + c * kh * kw;
      for (int64_t fy = 0; fy < kh; ++fy) {
        const int64_t iy = iy0 + fy * dh;
        if (iy < 0 || iy >= H) {
          std::memset(dc + fy * kw, 0, static_cast<size_t>(kw) * sizeof(float));
        } else {
          const float* srow = inc + iy * W;
          for (int64_t fx = 0; fx < kw; ++fx) {
            const int64_t ix = ix0 + fx * dw;
            dc[fy * kw + fx] = (ix >= 0 && ix < W) ? srow[ix] : 0.0f;
          }
        }
      }
    }
  }
}

void lsx_im2col_1d_dil_f32(
    const float* __restrict__ in,
    float* __restrict__ col,
    int64_t ic,
    int64_t L,
    int64_t kl,
    int64_t sl,
    int64_t pl,
    int64_t dl,
    int64_t ol,
    int64_t row_start,
    int64_t row_count) {
  if (dl == 1) {
    lsx_im2col_1d_f32(in, col, ic, L, kl, sl, pl, ol, row_start, row_count);
    return;
  }
  const int64_t k_total = ic * kl;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (row_count >= 16)
#endif
  for (int64_t r = 0; r < row_count; ++r) {
    const int64_t gidx = row_start + r;
    const int64_t n = gidx / ol;
    const int64_t ox = gidx % ol;
    const int64_t ix0 = ox * sl - pl;
    const float* in_n = in + n * ic * L;
    float* dst = col + r * k_total;
    for (int64_t c = 0; c < ic; ++c) {
      const float* src = in_n + c * L;
      float* dc = dst + c * kl;
      for (int64_t fx = 0; fx < kl; ++fx) {
        const int64_t ix = ix0 + fx * dl;
        dc[fx] = (ix >= 0 && ix < L) ? src[ix] : 0.0f;
      }
    }
  }
}

void lsx_col2im_1d_f32(
    const float* __restrict__ col,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t oc,
    int64_t ol,
    int64_t il,
    int64_t kl,
    int64_t sl,
    int64_t pl,
    int64_t dl,
    int64_t row_start,
    int64_t row_count,
    int init_out) {
  const int64_t col_stride = oc * kl;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (oc >= 8)
#endif
  for (int64_t c = 0; c < oc; ++c) {
    const int64_t n0 = row_start / il;
    const int64_t n1 = (row_start + row_count - 1) / il;
    if (init_out) {
      const float b = (bias != nullptr) ? bias[c] : 0.0f;
      for (int64_t n = n0; n <= n1; ++n) {
        float* dst = out + (n * oc + c) * ol;
        if (b == 0.0f) {
          std::memset(dst, 0, static_cast<size_t>(ol) * sizeof(float));
        } else {
          for (int64_t x = 0; x < ol; ++x)
            dst[x] = b;
        }
      }
    }
    for (int64_t r = 0; r < row_count; ++r) {
      const int64_t gidx = row_start + r;
      const int64_t n = gidx / il;
      const int64_t ix = gidx % il;
      const float* crow = col + r * col_stride + c * kl;
      float* dst = out + (n * oc + c) * ol;
      const int64_t base = ix * sl - pl;
      for (int64_t fx = 0; fx < kl; ++fx) {
        const int64_t ox = base + fx * dl;
        if (ox >= 0 && ox < ol)
          dst[ox] += crow[fx];
      }
    }
  }
}

void lsx_col2im_2d_f32(
    const float* __restrict__ col,
    const float* __restrict__ bias,
    float* __restrict__ out,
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
    int init_out) {
  const int64_t ihw = ih * iw;
  const int64_t ohw = oh * ow;
  const int64_t ksp = kh * kw;
  const int64_t col_stride = oc * ksp;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (oc >= 8)
#endif
  for (int64_t c = 0; c < oc; ++c) {
    const int64_t n0 = row_start / ihw;
    const int64_t n1 = (row_start + row_count - 1) / ihw;
    if (init_out) {
      const float b = (bias != nullptr) ? bias[c] : 0.0f;
      for (int64_t n = n0; n <= n1; ++n) {
        float* dst = out + (n * oc + c) * ohw;
        if (b == 0.0f) {
          std::memset(dst, 0, static_cast<size_t>(ohw) * sizeof(float));
        } else {
          for (int64_t s = 0; s < ohw; ++s)
            dst[s] = b;
        }
      }
    }
    for (int64_t r = 0; r < row_count; ++r) {
      const int64_t gidx = row_start + r;
      const int64_t n = gidx / ihw;
      const int64_t sp = gidx % ihw;
      const int64_t iy = sp / iw;
      const int64_t ix = sp % iw;
      const float* crow = col + r * col_stride + c * ksp;
      float* dst = out + (n * oc + c) * ohw;
      const int64_t oy0 = iy * sh - ph;
      const int64_t ox0 = ix * sw - pw;
      for (int64_t fy = 0; fy < kh; ++fy) {
        const int64_t oy = oy0 + fy * dh;
        if (oy < 0 || oy >= oh)
          continue;
        float* drow = dst + oy * ow;
        for (int64_t fx = 0; fx < kw; ++fx) {
          const int64_t ox = ox0 + fx * dw;
          if (ox >= 0 && ox < ow)
            drow[ox] += crow[fy * kw + fx];
        }
      }
    }
  }
}

void lsx_depthwise_conv2d_f32(
    const float* __restrict__ in,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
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
    int64_t OW) {
  const int64_t OC = IC * mult;
  const int64_t total = N * OC;
  const int64_t hw = H * W;
  const int64_t ohw = OH * OW;
  const int64_t ksp = KH * KW;
#ifdef _OPENMP
#pragma omp parallel if (total >= 8 && ohw >= 64)
#endif
  {
    std::vector<float> o_row(static_cast<size_t>(OW));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t idx = 0; idx < total; ++idx) {
      const int64_t n = idx / OC;
      const int64_t oc = idx % OC;
      const int64_t ic = oc / mult;
      const float* inc = in + (n * IC + ic) * hw;
      const float* wc = w + oc * ksp;
      const float bval = (bias != nullptr) ? bias[oc] : 0.0f;
      float* outc = out + (n * OC + oc) * ohw;
      for (int64_t oy = 0; oy < OH; ++oy) {
        std::fill(o_row.begin(), o_row.end(), bval);
        const int64_t iy0 = oy * sh - ph;
        for (int64_t fy = 0; fy < KH; ++fy) {
          const int64_t iy = iy0 + fy * dh;
          if (iy < 0 || iy >= H)
            continue;
          const float* srow = inc + iy * W;
          const float* wrow = wc + fy * KW;
          for (int64_t fx = 0; fx < KW; ++fx) {
            const float wv = wrow[fx];
            const int64_t xoff = fx * dw - pw;
            for (int64_t ox = 0; ox < OW; ++ox) {
              const int64_t ix = ox * sw + xoff;
              if (ix >= 0 && ix < W)
                o_row[static_cast<size_t>(ox)] += srow[ix] * wv;
            }
          }
        }
        std::memcpy(
            outc + oy * OW,
            o_row.data(),
            static_cast<size_t>(OW) * sizeof(float));
      }
    }
  }
}

void lsx_depthwise_conv1d_f32(
    const float* __restrict__ in,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t N,
    int64_t IC,
    int64_t mult,
    int64_t L,
    int64_t KL,
    int64_t sl,
    int64_t pl,
    int64_t dl,
    int64_t OL) {
  const int64_t OC = IC * mult;
  const int64_t total = N * OC;
#ifdef _OPENMP
#pragma omp parallel if (total >= 8 && OL >= 32)
#endif
  {
    std::vector<float> o_buf(static_cast<size_t>(OL));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t idx = 0; idx < total; ++idx) {
      const int64_t n = idx / OC;
      const int64_t oc = idx % OC;
      const int64_t ic = oc / mult;
      const float* inc = in + (n * IC + ic) * L;
      const float* wc = w + oc * KL;
      const float bval = (bias != nullptr) ? bias[oc] : 0.0f;
      std::fill(o_buf.begin(), o_buf.end(), bval);
      for (int64_t fx = 0; fx < KL; ++fx) {
        const float wv = wc[fx];
        const int64_t xoff = fx * dl - pl;
        for (int64_t ox = 0; ox < OL; ++ox) {
          const int64_t ix = ox * sl + xoff;
          if (ix >= 0 && ix < L)
            o_buf[static_cast<size_t>(ox)] += inc[ix] * wv;
        }
      }
      std::memcpy(
          out + (n * OC + oc) * OL,
          o_buf.data(),
          static_cast<size_t>(OL) * sizeof(float));
    }
  }
}

void lsx_conv2d_f32(
    const float* __restrict__ in,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t N,
    int64_t IC,
    int64_t OC,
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
    int64_t OW) {
  const int64_t khw = KH * KW;
  const int64_t ic_khw = IC * khw;
  const int64_t hw = H * W;
  constexpr int64_t kOcBlk = 8;
  const int64_t oc_blocks = (OC + kOcBlk - 1) / kOcBlk;
  const int64_t total_rows = N * OH;
  const int64_t total_tasks = total_rows * oc_blocks;
  const int64_t ow4 = OW & ~3ll;

  if (sw == 1 && dw == 1) {
    const int64_t pad_w = OW + KW + 4;
#ifdef _OPENMP
#pragma omp parallel if (total_tasks >= 4)
#endif
    {
      std::vector<float> in_buf(static_cast<size_t>(pad_w), 0.0f);
      std::vector<float> acc_buf(static_cast<size_t>(kOcBlk * OW));
      float* ib = in_buf.data();
      float* ab = acc_buf.data();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int64_t task = 0; task < total_tasks; ++task) {
        const int64_t row_idx = task / oc_blocks;
        const int64_t ocb = task % oc_blocks;
        const int64_t n = row_idx / OH;
        const int64_t oh = row_idx % OH;
        const int64_t oc0 = ocb * kOcBlk;
        const int64_t nc = std::min(kOcBlk, OC - oc0);
        const int64_t iy0 = oh * sh - ph;
        for (int64_t cc = 0; cc < nc; ++cc) {
          const float bv = (bias != nullptr) ? bias[oc0 + cc] : 0.0f;
          const v4f b4 = {bv, bv, bv, bv};
          float* ac = ab + cc * OW;
          for (int64_t ox = 0; ox < ow4; ox += 4)
            store_u4(ac + ox, b4);
          for (int64_t ox = ow4; ox < OW; ++ox)
            ac[ox] = bv;
        }
        const int64_t u_start = std::max<int64_t>(0, pw);
        const int64_t ix_start = u_start - pw;
        const int64_t ix_end = std::min<int64_t>(W, (OW + KW - 1) - pw);
        const int64_t copy_len = ix_end - ix_start;
        for (int64_t ic = 0; ic < IC; ++ic) {
          const float* inc = in + (n * IC + ic) * hw;
          for (int64_t fy = 0; fy < KH; ++fy) {
            const int64_t iy = iy0 + fy * dh;
            if (iy < 0 || iy >= H)
              continue;
            const float* src_row = inc + iy * W;
            std::memset(ib, 0, static_cast<size_t>(pad_w) * sizeof(float));
            if (copy_len > 0) {
              std::memcpy(
                  ib + u_start,
                  src_row + ix_start,
                  static_cast<size_t>(copy_len) * sizeof(float));
            }
            if (KW == 3 && nc <= 4) {
              for (int64_t ox = 0; ox < ow4; ox += 4) {
                const v4f v0 = load_u4(ib + ox + 0);
                const v4f v1 = load_u4(ib + ox + 1);
                const v4f v2 = load_u4(ib + ox + 2);
                for (int64_t cc = 0; cc < nc; ++cc) {
                  const float* wc = w + (oc0 + cc) * ic_khw + ic * khw + fy * 3;
                  const float w0 = wc[0], w1 = wc[1], w2 = wc[2];
                  const v4f wv0 = {w0, w0, w0, w0};
                  const v4f wv1 = {w1, w1, w1, w1};
                  const v4f wv2 = {w2, w2, w2, w2};
                  float* ac = ab + cc * OW;
                  v4f cur = load_u4(ac + ox);
                  cur += wv0 * v0 + wv1 * v1 + wv2 * v2;
                  store_u4(ac + ox, cur);
                }
              }
              for (int64_t ox = ow4; ox < OW; ++ox) {
                const float v0 = ib[ox + 0], v1 = ib[ox + 1], v2 = ib[ox + 2];
                for (int64_t cc = 0; cc < nc; ++cc) {
                  const float* wc = w + (oc0 + cc) * ic_khw + ic * khw + fy * 3;
                  ab[cc * OW + ox] += wc[0] * v0 + wc[1] * v1 + wc[2] * v2;
                }
              }
            } else {
              for (int64_t cc = 0; cc < nc; ++cc) {
                const float* wc = w + (oc0 + cc) * ic_khw + ic * khw + fy * KW;
                float* ac = ab + cc * OW;
                for (int64_t fx = 0; fx < KW; ++fx) {
                  const float wf = wc[fx];
                  if (wf == 0.0f)
                    continue;
                  const v4f wv = {wf, wf, wf, wf};
                  for (int64_t ox = 0; ox < ow4; ox += 4) {
                    store_u4(
                        ac + ox, load_u4(ac + ox) + wv * load_u4(ib + ox + fx));
                  }
                  for (int64_t ox = ow4; ox < OW; ++ox) {
                    ac[ox] += wf * ib[ox + fx];
                  }
                }
              }
            }
          }
        }
        for (int64_t cc = 0; cc < nc; ++cc) {
          std::memcpy(
              out + ((n * OC + oc0 + cc) * OH + oh) * OW,
              ab + cc * OW,
              static_cast<size_t>(OW) * sizeof(float));
        }
      }
    }
    return;
  }

#ifdef _OPENMP
#pragma omp parallel if (total_tasks >= 4)
#endif
  {
    std::vector<float> acc_buf(static_cast<size_t>(kOcBlk * OW));
    float* ab = acc_buf.data();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t task = 0; task < total_tasks; ++task) {
      const int64_t row_idx = task / oc_blocks;
      const int64_t ocb = task % oc_blocks;
      const int64_t n = row_idx / OH;
      const int64_t oh = row_idx % OH;
      const int64_t oc0 = ocb * kOcBlk;
      const int64_t nc = std::min(kOcBlk, OC - oc0);
      const int64_t iy0 = oh * sh - ph;
      for (int64_t cc = 0; cc < nc; ++cc) {
        const float bv = (bias != nullptr) ? bias[oc0 + cc] : 0.0f;
        for (int64_t ox = 0; ox < OW; ++ox)
          ab[cc * OW + ox] = bv;
      }
      for (int64_t ic = 0; ic < IC; ++ic) {
        const float* inc = in + (n * IC + ic) * hw;
        for (int64_t fy = 0; fy < KH; ++fy) {
          const int64_t iy = iy0 + fy * dh;
          if (iy < 0 || iy >= H)
            continue;
          const float* src_row = inc + iy * W;
          for (int64_t fx = 0; fx < KW; ++fx) {
            const int64_t ix0 = fx * dw - pw;
            for (int64_t ox = 0; ox < OW; ++ox) {
              const int64_t ix = ox * sw + ix0;
              if (ix < 0 || ix >= W)
                continue;
              const float iv = src_row[ix];
              for (int64_t cc = 0; cc < nc; ++cc) {
                ab[cc * OW + ox] +=
                    w[(oc0 + cc) * ic_khw + ic * khw + fy * KW + fx] * iv;
              }
            }
          }
        }
      }
      for (int64_t cc = 0; cc < nc; ++cc) {
        std::memcpy(
            out + ((n * OC + oc0 + cc) * OH + oh) * OW,
            ab + cc * OW,
            static_cast<size_t>(OW) * sizeof(float));
      }
    }
  }
}

} // namespace at::native

#elif defined(CPU_CAPABILITY_LASX)

namespace at::native {

void lasx_im2col_2d_f32(
    const float* __restrict__ in,
    float* __restrict__ col,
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
    int64_t row_count) {
  const int64_t k_total = ic * kh * kw;
  const int64_t hw = H * W;
  const int64_t ohw = oh * ow;
  if (kh == 1 && kw == 1 && sh == 1 && sw == 1 && ph == 0 && pw == 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (row_count >= 16)
#endif
    for (int64_t r = 0; r < row_count; ++r) {
      const int64_t gidx = row_start + r;
      const int64_t n = gidx / ohw;
      const int64_t sp = gidx % ohw;
      const float* in_n = in + n * ic * hw + sp;
      float* dst = col + r * k_total;
      for (int64_t c = 0; c < ic; ++c) {
        dst[c] = in_n[c * hw];
      }
    }
    return;
  }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (row_count >= 16)
#endif
  for (int64_t r = 0; r < row_count; ++r) {
    const int64_t gidx = row_start + r;
    const int64_t n = gidx / ohw;
    const int64_t sp = gidx % ohw;
    const int64_t oy = sp / ow;
    const int64_t ox = sp % ow;
    const int64_t iy0 = oy * sh - ph;
    const int64_t ix0 = ox * sw - pw;
    const float* in_n = in + n * ic * hw;
    float* dst = col + r * k_total;
    if (iy0 >= 0 && iy0 + kh <= H && ix0 >= 0 && ix0 + kw <= W) {
      for (int64_t c = 0; c < ic; ++c) {
        const float* inc = in_n + c * hw;
        float* dc = dst + c * kh * kw;
        for (int64_t fy = 0; fy < kh; ++fy) {
          const float* src_row = inc + (iy0 + fy) * W + ix0;
          for (int64_t fx = 0; fx < kw; ++fx) {
            dc[fy * kw + fx] = src_row[fx];
          }
        }
      }
    } else {
      for (int64_t c = 0; c < ic; ++c) {
        const float* inc = in_n + c * hw;
        float* dc = dst + c * kh * kw;
        for (int64_t fy = 0; fy < kh; ++fy) {
          const int64_t iy = iy0 + fy;
          if (iy < 0 || iy >= H) {
            std::memset(
                dc + fy * kw, 0, static_cast<size_t>(kw) * sizeof(float));
          } else {
            const float* src_row = inc + iy * W;
            for (int64_t fx = 0; fx < kw; ++fx) {
              const int64_t ix = ix0 + fx;
              dc[fy * kw + fx] = (ix >= 0 && ix < W) ? src_row[ix] : 0.0f;
            }
          }
        }
      }
    }
  }
}

void lasx_im2col_1d_f32(
    const float* __restrict__ in,
    float* __restrict__ col,
    int64_t ic,
    int64_t L,
    int64_t kl,
    int64_t sl,
    int64_t pl,
    int64_t ol,
    int64_t row_start,
    int64_t row_count) {
  const int64_t k_total = ic * kl;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (row_count >= 16)
#endif
  for (int64_t r = 0; r < row_count; ++r) {
    const int64_t gidx = row_start + r;
    const int64_t n = gidx / ol;
    const int64_t ox = gidx % ol;
    const int64_t ix0 = ox * sl - pl;
    const float* in_n = in + n * ic * L;
    float* dst = col + r * k_total;
    if (ix0 >= 0 && ix0 + kl <= L) {
      for (int64_t c = 0; c < ic; ++c) {
        const float* src = in_n + c * L + ix0;
        float* dc = dst + c * kl;
        for (int64_t fx = 0; fx < kl; ++fx)
          dc[fx] = src[fx];
      }
    } else {
      for (int64_t c = 0; c < ic; ++c) {
        const float* src = in_n + c * L;
        float* dc = dst + c * kl;
        for (int64_t fx = 0; fx < kl; ++fx) {
          const int64_t ix = ix0 + fx;
          dc[fx] = (ix >= 0 && ix < L) ? src[ix] : 0.0f;
        }
      }
    }
  }
}

void lasx_im2col_2d_dil_f32(
    const float* __restrict__ in,
    float* __restrict__ col,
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
  if (dh == 1 && dw == 1) {
    lasx_im2col_2d_f32(
        in, col, ic, H, W, kh, kw, sh, sw, ph, pw, oh, ow, row_start, row_count);
    return;
  }
  const int64_t k_total = ic * kh * kw;
  const int64_t hw = H * W;
  const int64_t ohw = oh * ow;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (row_count >= 16)
#endif
  for (int64_t r = 0; r < row_count; ++r) {
    const int64_t gidx = row_start + r;
    const int64_t n = gidx / ohw;
    const int64_t sp = gidx % ohw;
    const int64_t oy = sp / ow;
    const int64_t ox = sp % ow;
    const int64_t iy0 = oy * sh - ph;
    const int64_t ix0 = ox * sw - pw;
    const float* in_n = in + n * ic * hw;
    float* dst = col + r * k_total;
    for (int64_t c = 0; c < ic; ++c) {
      const float* inc = in_n + c * hw;
      float* dc = dst + c * kh * kw;
      for (int64_t fy = 0; fy < kh; ++fy) {
        const int64_t iy = iy0 + fy * dh;
        if (iy < 0 || iy >= H) {
          std::memset(dc + fy * kw, 0, static_cast<size_t>(kw) * sizeof(float));
        } else {
          const float* srow = inc + iy * W;
          for (int64_t fx = 0; fx < kw; ++fx) {
            const int64_t ix = ix0 + fx * dw;
            dc[fy * kw + fx] = (ix >= 0 && ix < W) ? srow[ix] : 0.0f;
          }
        }
      }
    }
  }
}

void lasx_im2col_1d_dil_f32(
    const float* __restrict__ in,
    float* __restrict__ col,
    int64_t ic,
    int64_t L,
    int64_t kl,
    int64_t sl,
    int64_t pl,
    int64_t dl,
    int64_t ol,
    int64_t row_start,
    int64_t row_count) {
  if (dl == 1) {
    lasx_im2col_1d_f32(in, col, ic, L, kl, sl, pl, ol, row_start, row_count);
    return;
  }
  const int64_t k_total = ic * kl;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (row_count >= 16)
#endif
  for (int64_t r = 0; r < row_count; ++r) {
    const int64_t gidx = row_start + r;
    const int64_t n = gidx / ol;
    const int64_t ox = gidx % ol;
    const int64_t ix0 = ox * sl - pl;
    const float* in_n = in + n * ic * L;
    float* dst = col + r * k_total;
    for (int64_t c = 0; c < ic; ++c) {
      const float* src = in_n + c * L;
      float* dc = dst + c * kl;
      for (int64_t fx = 0; fx < kl; ++fx) {
        const int64_t ix = ix0 + fx * dl;
        dc[fx] = (ix >= 0 && ix < L) ? src[ix] : 0.0f;
      }
    }
  }
}

void lasx_col2im_1d_f32(
    const float* __restrict__ col,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t oc,
    int64_t ol,
    int64_t il,
    int64_t kl,
    int64_t sl,
    int64_t pl,
    int64_t dl,
    int64_t row_start,
    int64_t row_count,
    int init_out) {
  const int64_t col_stride = oc * kl;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (oc >= 8)
#endif
  for (int64_t c = 0; c < oc; ++c) {
    const int64_t n0 = row_start / il;
    const int64_t n1 = (row_start + row_count - 1) / il;
    if (init_out) {
      const float b = (bias != nullptr) ? bias[c] : 0.0f;
      for (int64_t n = n0; n <= n1; ++n) {
        float* dst = out + (n * oc + c) * ol;
        if (b == 0.0f) {
          std::memset(dst, 0, static_cast<size_t>(ol) * sizeof(float));
        } else {
          for (int64_t x = 0; x < ol; ++x)
            dst[x] = b;
        }
      }
    }
    for (int64_t r = 0; r < row_count; ++r) {
      const int64_t gidx = row_start + r;
      const int64_t n = gidx / il;
      const int64_t ix = gidx % il;
      const float* crow = col + r * col_stride + c * kl;
      float* dst = out + (n * oc + c) * ol;
      const int64_t base = ix * sl - pl;
      for (int64_t fx = 0; fx < kl; ++fx) {
        const int64_t ox = base + fx * dl;
        if (ox >= 0 && ox < ol)
          dst[ox] += crow[fx];
      }
    }
  }
}

void lasx_col2im_2d_f32(
    const float* __restrict__ col,
    const float* __restrict__ bias,
    float* __restrict__ out,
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
    int init_out) {
  const int64_t ihw = ih * iw;
  const int64_t ohw = oh * ow;
  const int64_t ksp = kh * kw;
  const int64_t col_stride = oc * ksp;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (oc >= 8)
#endif
  for (int64_t c = 0; c < oc; ++c) {
    const int64_t n0 = row_start / ihw;
    const int64_t n1 = (row_start + row_count - 1) / ihw;
    if (init_out) {
      const float b = (bias != nullptr) ? bias[c] : 0.0f;
      for (int64_t n = n0; n <= n1; ++n) {
        float* dst = out + (n * oc + c) * ohw;
        if (b == 0.0f) {
          std::memset(dst, 0, static_cast<size_t>(ohw) * sizeof(float));
        } else {
          for (int64_t s = 0; s < ohw; ++s)
            dst[s] = b;
        }
      }
    }
    for (int64_t r = 0; r < row_count; ++r) {
      const int64_t gidx = row_start + r;
      const int64_t n = gidx / ihw;
      const int64_t sp = gidx % ihw;
      const int64_t iy = sp / iw;
      const int64_t ix = sp % iw;
      const float* crow = col + r * col_stride + c * ksp;
      float* dst = out + (n * oc + c) * ohw;
      const int64_t oy0 = iy * sh - ph;
      const int64_t ox0 = ix * sw - pw;
      for (int64_t fy = 0; fy < kh; ++fy) {
        const int64_t oy = oy0 + fy * dh;
        if (oy < 0 || oy >= oh)
          continue;
        float* drow = dst + oy * ow;
        for (int64_t fx = 0; fx < kw; ++fx) {
          const int64_t ox = ox0 + fx * dw;
          if (ox >= 0 && ox < ow)
            drow[ox] += crow[fy * kw + fx];
        }
      }
    }
  }
}

void lasx_depthwise_conv2d_f32(
    const float* __restrict__ in,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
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
    int64_t OW) {
  const int64_t OC = IC * mult;
  const int64_t total = N * OC;
  const int64_t hw = H * W;
  const int64_t ohw = OH * OW;
  const int64_t ksp = KH * KW;
#ifdef _OPENMP
#pragma omp parallel if (total >= 8 && ohw >= 64)
#endif
  {
    std::vector<float> o_row(static_cast<size_t>(OW));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t idx = 0; idx < total; ++idx) {
      const int64_t n = idx / OC;
      const int64_t oc = idx % OC;
      const int64_t ic = oc / mult;
      const float* inc = in + (n * IC + ic) * hw;
      const float* wc = w + oc * ksp;
      const float bval = (bias != nullptr) ? bias[oc] : 0.0f;
      float* outc = out + (n * OC + oc) * ohw;
      for (int64_t oy = 0; oy < OH; ++oy) {
        std::fill(o_row.begin(), o_row.end(), bval);
        const int64_t iy0 = oy * sh - ph;
        for (int64_t fy = 0; fy < KH; ++fy) {
          const int64_t iy = iy0 + fy * dh;
          if (iy < 0 || iy >= H)
            continue;
          const float* srow = inc + iy * W;
          const float* wrow = wc + fy * KW;
          for (int64_t fx = 0; fx < KW; ++fx) {
            const float wv = wrow[fx];
            const int64_t xoff = fx * dw - pw;
            for (int64_t ox = 0; ox < OW; ++ox) {
              const int64_t ix = ox * sw + xoff;
              if (ix >= 0 && ix < W)
                o_row[static_cast<size_t>(ox)] += srow[ix] * wv;
            }
          }
        }
        std::memcpy(
            outc + oy * OW,
            o_row.data(),
            static_cast<size_t>(OW) * sizeof(float));
      }
    }
  }
}

void lasx_depthwise_conv1d_f32(
    const float* __restrict__ in,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t N,
    int64_t IC,
    int64_t mult,
    int64_t L,
    int64_t KL,
    int64_t sl,
    int64_t pl,
    int64_t dl,
    int64_t OL) {
  const int64_t OC = IC * mult;
  const int64_t total = N * OC;
#ifdef _OPENMP
#pragma omp parallel if (total >= 8 && OL >= 32)
#endif
  {
    std::vector<float> o_buf(static_cast<size_t>(OL));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t idx = 0; idx < total; ++idx) {
      const int64_t n = idx / OC;
      const int64_t oc = idx % OC;
      const int64_t ic = oc / mult;
      const float* inc = in + (n * IC + ic) * L;
      const float* wc = w + oc * KL;
      const float bval = (bias != nullptr) ? bias[oc] : 0.0f;
      std::fill(o_buf.begin(), o_buf.end(), bval);
      for (int64_t fx = 0; fx < KL; ++fx) {
        const float wv = wc[fx];
        const int64_t xoff = fx * dl - pl;
        for (int64_t ox = 0; ox < OL; ++ox) {
          const int64_t ix = ox * sl + xoff;
          if (ix >= 0 && ix < L)
            o_buf[static_cast<size_t>(ox)] += inc[ix] * wv;
        }
      }
      std::memcpy(
          out + (n * OC + oc) * OL,
          o_buf.data(),
          static_cast<size_t>(OL) * sizeof(float));
    }
  }
}

void lasx_conv2d_f32(
    const float* __restrict__ in,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int64_t N,
    int64_t IC,
    int64_t OC,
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
    int64_t OW) {
  const int64_t khw = KH * KW;
  const int64_t ic_khw = IC * khw;
  const int64_t hw = H * W;
  constexpr int64_t kOcBlk = 8;
  const int64_t oc_blocks = (OC + kOcBlk - 1) / kOcBlk;
  const int64_t total_rows = N * OH;
  const int64_t total_tasks = total_rows * oc_blocks;
  const int64_t ow8 = OW & ~7ll;

  if (sw == 1 && dw == 1) {
    const int64_t pad_w = OW + KW + 8;
#ifdef _OPENMP
#pragma omp parallel if (total_tasks >= 4)
#endif
    {
      std::vector<float> in_buf(static_cast<size_t>(pad_w), 0.0f);
      std::vector<float> acc_buf(static_cast<size_t>(kOcBlk * OW));
      float* ib = in_buf.data();
      float* ab = acc_buf.data();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int64_t task = 0; task < total_tasks; ++task) {
        const int64_t row_idx = task / oc_blocks;
        const int64_t ocb = task % oc_blocks;
        const int64_t n = row_idx / OH;
        const int64_t oh = row_idx % OH;
        const int64_t oc0 = ocb * kOcBlk;
        const int64_t nc = std::min(kOcBlk, OC - oc0);
        const int64_t iy0 = oh * sh - ph;
        for (int64_t cc = 0; cc < nc; ++cc) {
          const float bv = (bias != nullptr) ? bias[oc0 + cc] : 0.0f;
          const v8f b8 = {bv, bv, bv, bv, bv, bv, bv, bv};
          float* ac = ab + cc * OW;
          for (int64_t ox = 0; ox < ow8; ox += 8)
            store_u8(ac + ox, b8);
          for (int64_t ox = ow8; ox < OW; ++ox)
            ac[ox] = bv;
        }
        const int64_t u_start = std::max<int64_t>(0, pw);
        const int64_t ix_start = u_start - pw;
        const int64_t ix_end = std::min<int64_t>(W, (OW + KW - 1) - pw);
        const int64_t copy_len = ix_end - ix_start;
        for (int64_t ic = 0; ic < IC; ++ic) {
          const float* inc = in + (n * IC + ic) * hw;
          for (int64_t fy = 0; fy < KH; ++fy) {
            const int64_t iy = iy0 + fy * dh;
            if (iy < 0 || iy >= H)
              continue;
            const float* src_row = inc + iy * W;
            std::memset(ib, 0, static_cast<size_t>(pad_w) * sizeof(float));
            if (copy_len > 0) {
              std::memcpy(
                  ib + u_start,
                  src_row + ix_start,
                  static_cast<size_t>(copy_len) * sizeof(float));
            }
            if (KW == 3 && nc <= 4) {
              for (int64_t ox = 0; ox < ow8; ox += 8) {
                const v8f v0 = load_u8(ib + ox + 0);
                const v8f v1 = load_u8(ib + ox + 1);
                const v8f v2 = load_u8(ib + ox + 2);
                for (int64_t cc = 0; cc < nc; ++cc) {
                  const float* wc = w + (oc0 + cc) * ic_khw + ic * khw + fy * 3;
                  const float w0 = wc[0], w1 = wc[1], w2 = wc[2];
                  const v8f wv0 = {w0, w0, w0, w0, w0, w0, w0, w0};
                  const v8f wv1 = {w1, w1, w1, w1, w1, w1, w1, w1};
                  const v8f wv2 = {w2, w2, w2, w2, w2, w2, w2, w2};
                  float* ac = ab + cc * OW;
                  v8f cur = load_u8(ac + ox);
                  cur += wv0 * v0 + wv1 * v1 + wv2 * v2;
                  store_u8(ac + ox, cur);
                }
              }
              for (int64_t ox = ow8; ox < OW; ++ox) {
                const float v0 = ib[ox + 0], v1 = ib[ox + 1], v2 = ib[ox + 2];
                for (int64_t cc = 0; cc < nc; ++cc) {
                  const float* wc = w + (oc0 + cc) * ic_khw + ic * khw + fy * 3;
                  ab[cc * OW + ox] += wc[0] * v0 + wc[1] * v1 + wc[2] * v2;
                }
              }
            } else {
              for (int64_t cc = 0; cc < nc; ++cc) {
                const float* wc = w + (oc0 + cc) * ic_khw + ic * khw + fy * KW;
                float* ac = ab + cc * OW;
                for (int64_t fx = 0; fx < KW; ++fx) {
                  const float wf = wc[fx];
                  if (wf == 0.0f)
                    continue;
                  const v8f wv = {wf, wf, wf, wf, wf, wf, wf, wf};
                  for (int64_t ox = 0; ox < ow8; ox += 8) {
                    store_u8(
                        ac + ox, load_u8(ac + ox) + wv * load_u8(ib + ox + fx));
                  }
                  for (int64_t ox = ow8; ox < OW; ++ox) {
                    ac[ox] += wf * ib[ox + fx];
                  }
                }
              }
            }
          }
        }
        for (int64_t cc = 0; cc < nc; ++cc) {
          std::memcpy(
              out + ((n * OC + oc0 + cc) * OH + oh) * OW,
              ab + cc * OW,
              static_cast<size_t>(OW) * sizeof(float));
        }
      }
    }
    return;
  }

#ifdef _OPENMP
#pragma omp parallel if (total_tasks >= 4)
#endif
  {
    std::vector<float> acc_buf(static_cast<size_t>(kOcBlk * OW));
    float* ab = acc_buf.data();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t task = 0; task < total_tasks; ++task) {
      const int64_t row_idx = task / oc_blocks;
      const int64_t ocb = task % oc_blocks;
      const int64_t n = row_idx / OH;
      const int64_t oh = row_idx % OH;
      const int64_t oc0 = ocb * kOcBlk;
      const int64_t nc = std::min(kOcBlk, OC - oc0);
      const int64_t iy0 = oh * sh - ph;
      for (int64_t cc = 0; cc < nc; ++cc) {
        const float bv = (bias != nullptr) ? bias[oc0 + cc] : 0.0f;
        for (int64_t ox = 0; ox < OW; ++ox)
          ab[cc * OW + ox] = bv;
      }
      for (int64_t ic = 0; ic < IC; ++ic) {
        const float* inc = in + (n * IC + ic) * hw;
        for (int64_t fy = 0; fy < KH; ++fy) {
          const int64_t iy = iy0 + fy * dh;
          if (iy < 0 || iy >= H)
            continue;
          const float* src_row = inc + iy * W;
          for (int64_t fx = 0; fx < KW; ++fx) {
            const int64_t ix0 = fx * dw - pw;
            for (int64_t ox = 0; ox < OW; ++ox) {
              const int64_t ix = ox * sw + ix0;
              if (ix < 0 || ix >= W)
                continue;
              const float iv = src_row[ix];
              for (int64_t cc = 0; cc < nc; ++cc) {
                ab[cc * OW + ox] +=
                    w[(oc0 + cc) * ic_khw + ic * khw + fy * KW + fx] * iv;
              }
            }
          }
        }
      }
      for (int64_t cc = 0; cc < nc; ++cc) {
        std::memcpy(
            out + ((n * OC + oc0 + cc) * OH + oh) * OW,
            ab + cc * OW,
            static_cast<size_t>(OW) * sizeof(float));
      }
    }
  }
}

} // namespace at::native

#endif // defined(CPU_CAPABILITY_LSX) || defined(CPU_CAPABILITY_LASX)

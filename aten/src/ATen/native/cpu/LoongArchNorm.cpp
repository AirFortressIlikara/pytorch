// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// Normalisation kernels for LSX: RMSNorm, LayerNorm, native LayerNorm
// (mean/rstd out) and native GroupNorm, all LSX + OpenMP over host pointers.
//
// Moved out of lggpu/csrc/lggpu_uma_ops.cpp on 2026-12-04 with the exported
// prefix changed from lggpu_uma_ to lsx_.
#include <ATen/ATen.h>
#include <ATen/native/cpu/LoongArchOps.h>
#include <ATen/native/cpu/LoongArchVec.h>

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

void lsx_rms_norm_f32(
    const float* __restrict__ xp,
    const float* __restrict__ wp,
    float* __restrict__ yp,
    int64_t rows,
    int64_t d,
    double eps) {
  const int64_t d4 = d & ~3ll;
#ifdef _OPENMP
#pragma omp parallel if (rows >= 4)
#endif
  {
    std::vector<float> row_buf(static_cast<size_t>(d));
    float* rb = row_buf.data();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t r = 0; r < rows; ++r) {
      const float* xr = xp + r * d;
      float* yr = yp + r * d;
      // Stage one row in cached host RAM (single GTT read) + LSX
      // sum-of-squares.
      std::memcpy(rb, xr, static_cast<size_t>(d) * sizeof(float));
      double sum_sq = 0.0;
      for (int64_t j = 0; j < d; ++j) {
        const double v = static_cast<double>(rb[j]);
        sum_sq += v * v;
      }
      const float inv = static_cast<float>(
          1.0 / std::sqrt(sum_sq / static_cast<double>(d) + eps));
      const v4f iv = {inv, inv, inv, inv};
      for (int64_t j = 0; j < d4; j += 4) {
        store_u4(yr + j, load_u4(wp + j) * (load_u4(rb + j) * iv));
      }
      for (int64_t j = d4; j < d; ++j) {
        yr[j] = wp[j] * (rb[j] * inv);
      }
    }
  }
}

void lsx_layer_norm_f32(
    const float* __restrict__ xp,
    const float* __restrict__ wp,
    const float* __restrict__ bp,
    float* __restrict__ yp,
    int64_t rows,
    int64_t d,
    double eps) {
  const int64_t d4 = d & ~3ll;
  // Stage weight & bias into cached RAM once when reused across many rows
  // (ViT/BERT).
  std::vector<float> w_buf, b_buf;
  const float* w_use = wp;
  const float* b_use = bp;
  if (rows >= 4) {
    if (wp != nullptr) {
      w_buf.assign(wp, wp + d);
      w_use = w_buf.data();
    }
    if (bp != nullptr) {
      b_buf.assign(bp, bp + d);
      b_use = b_buf.data();
    }
  }
#ifdef _OPENMP
#pragma omp parallel if (rows >= 4)
#endif
  {
    std::vector<float> row_buf(static_cast<size_t>(d));
    float* rb = row_buf.data();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t r = 0; r < rows; ++r) {
      const float* xr = xp + r * d;
      float* yr = yp + r * d;
      std::memcpy(rb, xr, static_cast<size_t>(d) * sizeof(float));
      double sum = 0.0;
      for (int64_t j = 0; j < d; ++j)
        sum += static_cast<double>(rb[j]);
      const double mean_d = sum / static_cast<double>(d);
      double var_sum = 0.0;
      for (int64_t j = 0; j < d; ++j) {
        const double diff = static_cast<double>(rb[j]) - mean_d;
        var_sum += diff * diff;
      }
      const float mean = static_cast<float>(mean_d);
      const float inv = static_cast<float>(
          1.0 / std::sqrt(var_sum / static_cast<double>(d) + eps));
      const v4f mv = {mean, mean, mean, mean};
      const v4f iv = {inv, inv, inv, inv};
      if (w_use != nullptr && b_use != nullptr) {
        for (int64_t j = 0; j < d4; j += 4) {
          store_u4(
              yr + j,
              ((load_u4(rb + j) - mv) * iv) * load_u4(w_use + j) +
                  load_u4(b_use + j));
        }
        for (int64_t j = d4; j < d; ++j)
          yr[j] = ((rb[j] - mean) * inv) * w_use[j] + b_use[j];
      } else if (w_use != nullptr) {
        for (int64_t j = 0; j < d4; j += 4) {
          store_u4(yr + j, ((load_u4(rb + j) - mv) * iv) * load_u4(w_use + j));
        }
        for (int64_t j = d4; j < d; ++j)
          yr[j] = ((rb[j] - mean) * inv) * w_use[j];
      } else if (b_use != nullptr) {
        for (int64_t j = 0; j < d4; j += 4) {
          store_u4(yr + j, ((load_u4(rb + j) - mv) * iv) + load_u4(b_use + j));
        }
        for (int64_t j = d4; j < d; ++j)
          yr[j] = ((rb[j] - mean) * inv) + b_use[j];
      } else {
        for (int64_t j = 0; j < d4; j += 4) {
          store_u4(yr + j, (load_u4(rb + j) - mv) * iv);
        }
        for (int64_t j = d4; j < d; ++j)
          yr[j] = (rb[j] - mean) * inv;
      }
    }
  }
}

void lsx_native_layer_norm_f32(
    const float* __restrict__ xp,
    const float* __restrict__ wp,
    const float* __restrict__ bp,
    float* __restrict__ yp,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int64_t rows,
    int64_t d,
    double eps) {
  const int64_t d4 = d & ~3ll;
  std::vector<float> w_buf, b_buf;
  const float* w_use = wp;
  const float* b_use = bp;
  if (rows >= 4) {
    if (wp != nullptr) {
      w_buf.assign(wp, wp + d);
      w_use = w_buf.data();
    }
    if (bp != nullptr) {
      b_buf.assign(bp, bp + d);
      b_use = b_buf.data();
    }
  }
#ifdef _OPENMP
#pragma omp parallel if (rows >= 4)
#endif
  {
    std::vector<float> row_buf(static_cast<size_t>(d));
    float* rb = row_buf.data();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t r = 0; r < rows; ++r) {
      const float* xr = xp + r * d;
      float* yr = yp + r * d;
      std::memcpy(rb, xr, static_cast<size_t>(d) * sizeof(float));
      double sum = 0.0;
      for (int64_t j = 0; j < d; ++j)
        sum += static_cast<double>(rb[j]);
      const double mean_d = sum / static_cast<double>(d);
      double var_sum = 0.0;
      for (int64_t j = 0; j < d; ++j) {
        const double diff = static_cast<double>(rb[j]) - mean_d;
        var_sum += diff * diff;
      }
      const float mean = static_cast<float>(mean_d);
      const float inv = static_cast<float>(
          1.0 / std::sqrt(var_sum / static_cast<double>(d) + eps));
      mean_out[r] = mean;
      rstd_out[r] = inv;
      const v4f mv = {mean, mean, mean, mean};
      const v4f iv = {inv, inv, inv, inv};
      if (w_use != nullptr && b_use != nullptr) {
        for (int64_t j = 0; j < d4; j += 4) {
          store_u4(
              yr + j,
              ((load_u4(rb + j) - mv) * iv) * load_u4(w_use + j) +
                  load_u4(b_use + j));
        }
        for (int64_t j = d4; j < d; ++j)
          yr[j] = ((rb[j] - mean) * inv) * w_use[j] + b_use[j];
      } else if (w_use != nullptr) {
        for (int64_t j = 0; j < d4; j += 4) {
          store_u4(yr + j, ((load_u4(rb + j) - mv) * iv) * load_u4(w_use + j));
        }
        for (int64_t j = d4; j < d; ++j)
          yr[j] = ((rb[j] - mean) * inv) * w_use[j];
      } else if (b_use != nullptr) {
        for (int64_t j = 0; j < d4; j += 4) {
          store_u4(yr + j, ((load_u4(rb + j) - mv) * iv) + load_u4(b_use + j));
        }
        for (int64_t j = d4; j < d; ++j)
          yr[j] = ((rb[j] - mean) * inv) + b_use[j];
      } else {
        for (int64_t j = 0; j < d4; j += 4) {
          store_u4(yr + j, (load_u4(rb + j) - mv) * iv);
        }
        for (int64_t j = d4; j < d; ++j)
          yr[j] = (rb[j] - mean) * inv;
      }
    }
  }
}

void lsx_native_group_norm_f32(
    const float* __restrict__ xp,
    const float* __restrict__ wp,
    const float* __restrict__ bp,
    float* __restrict__ yp,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int64_t N,
    int64_t C,
    int64_t HxW,
    int64_t G,
    double eps) {
  const int64_t cpg = C / G;
  const int64_t group_elems = cpg * HxW;
  const int64_t hw4 = HxW & ~3ll;
  const int64_t total_g = N * G;
  const bool stage_group = (group_elems <= (2ll << 20));
  auto lsx_sum_sq =
      [](const float* p, int64_t len, double& sum_d, double& sq_d) {
        int64_t j = 0;
        while (j < len) {
          const int64_t chunk_end = std::min(len, j + 1024);
          const int64_t chunk_len = chunk_end - j;
          const int64_t c8 = chunk_len & ~7ll;
          v4f s0 = {0.f, 0.f, 0.f, 0.f}, s1 = {0.f, 0.f, 0.f, 0.f};
          v4f q0 = {0.f, 0.f, 0.f, 0.f}, q1 = {0.f, 0.f, 0.f, 0.f};
          int64_t k = 0;
          for (; k < c8; k += 8) {
            const v4f v0 = load_u4(p + j + k);
            const v4f v1 = load_u4(p + j + k + 4);
            s0 += v0;
            s1 += v1;
            q0 += v0 * v0;
            q1 += v1 * v1;
          }
          sum_d += static_cast<double>(hsum4(s0 + s1));
          sq_d += static_cast<double>(hsum4(q0 + q1));
          for (; k < chunk_len; ++k) {
            const double v = static_cast<double>(p[j + k]);
            sum_d += v;
            sq_d += v * v;
          }
          j = chunk_end;
        }
      };
#ifdef _OPENMP
#pragma omp parallel if (total_g >= 4 && group_elems >= 256)
#endif
  {
    std::vector<float> buf(
        static_cast<size_t>(stage_group ? group_elems : HxW));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t ng = 0; ng < total_g; ++ng) {
      const int64_t n = ng / G;
      const int64_t g = ng % G;
      const int64_t c0 = g * cpg;
      const float* xg = xp + (n * C + c0) * HxW;
      float* yg = yp + (n * C + c0) * HxW;
      double sum = 0.0;
      double sum_sq = 0.0;
      if (stage_group) {
        std::memcpy(
            buf.data(), xg, static_cast<size_t>(group_elems) * sizeof(float));
        lsx_sum_sq(buf.data(), group_elems, sum, sum_sq);
      } else {
        for (int64_t cc = 0; cc < cpg; ++cc) {
          std::memcpy(
              buf.data(),
              xg + cc * HxW,
              static_cast<size_t>(HxW) * sizeof(float));
          lsx_sum_sq(buf.data(), HxW, sum, sum_sq);
        }
      }
      const double mean_d = sum / static_cast<double>(group_elems);
      const double var_d = std::max(
          0.0, sum_sq / static_cast<double>(group_elems) - mean_d * mean_d);
      const float mean = static_cast<float>(mean_d);
      const float rstd = static_cast<float>(1.0 / std::sqrt(var_d + eps));
      mean_out[ng] = mean;
      rstd_out[ng] = rstd;
      for (int64_t cc = 0; cc < cpg; ++cc) {
        const int64_t c = c0 + cc;
        const float wv = (wp != nullptr) ? wp[c] : 1.0f;
        const float bv = (bp != nullptr) ? bp[c] : 0.0f;
        const float sc = rstd * wv;
        const float sh = -mean * sc + bv;
        const v4f sv = {sc, sc, sc, sc};
        const v4f bv4 = {sh, sh, sh, sh};
        float* ych = yg + cc * HxW;
        const float* cb = buf.data() + (stage_group ? cc * HxW : 0);
        if (!stage_group) {
          std::memcpy(
              buf.data(),
              xg + cc * HxW,
              static_cast<size_t>(HxW) * sizeof(float));
        }
        for (int64_t j = 0; j < hw4; j += 4) {
          store_u4(ych + j, load_u4(cb + j) * sv + bv4);
        }
        for (int64_t j = hw4; j < HxW; ++j) {
          ych[j] = cb[j] * sc + sh;
        }
      }
    }
  }
}

} // namespace at::native
#elif defined(CPU_CAPABILITY_LASX)
namespace at::native {

void lasx_rms_norm_f32(
    const float* __restrict__ xp,
    const float* __restrict__ wp,
    float* __restrict__ yp,
    int64_t rows,
    int64_t d,
    double eps) {
  const int64_t d8 = d & ~7ll;
#ifdef _OPENMP
#pragma omp parallel if (rows >= 4)
#endif
  {
    std::vector<float> row_buf(static_cast<size_t>(d));
    float* rb = row_buf.data();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t r = 0; r < rows; ++r) {
      const float* xr = xp + r * d;
      float* yr = yp + r * d;
      std::memcpy(rb, xr, static_cast<size_t>(d) * sizeof(float));
      double sum_sq = 0.0;
      for (int64_t j = 0; j < d; ++j) {
        const double v = static_cast<double>(rb[j]);
        sum_sq += v * v;
      }
      const float inv = static_cast<float>(
          1.0 / std::sqrt(sum_sq / static_cast<double>(d) + eps));
      const v8f iv = {inv, inv, inv, inv, inv, inv, inv, inv};
      for (int64_t j = 0; j < d8; j += 8) {
        store_u8(yr + j, load_u8(wp + j) * (load_u8(rb + j) * iv));
      }
      for (int64_t j = d8; j < d; ++j) {
        yr[j] = wp[j] * (rb[j] * inv);
      }
    }
  }
}

void lasx_layer_norm_f32(
    const float* __restrict__ xp,
    const float* __restrict__ wp,
    const float* __restrict__ bp,
    float* __restrict__ yp,
    int64_t rows,
    int64_t d,
    double eps) {
  const int64_t d8 = d & ~7ll;
  std::vector<float> w_buf, b_buf;
  const float* w_use = wp;
  const float* b_use = bp;
  if (rows >= 4) {
    if (wp != nullptr) {
      w_buf.assign(wp, wp + d);
      w_use = w_buf.data();
    }
    if (bp != nullptr) {
      b_buf.assign(bp, bp + d);
      b_use = b_buf.data();
    }
  }
#ifdef _OPENMP
#pragma omp parallel if (rows >= 4)
#endif
  {
    std::vector<float> row_buf(static_cast<size_t>(d));
    float* rb = row_buf.data();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t r = 0; r < rows; ++r) {
      const float* xr = xp + r * d;
      float* yr = yp + r * d;
      std::memcpy(rb, xr, static_cast<size_t>(d) * sizeof(float));
      double sum = 0.0;
      for (int64_t j = 0; j < d; ++j)
        sum += static_cast<double>(rb[j]);
      const double mean_d = sum / static_cast<double>(d);
      double var_sum = 0.0;
      for (int64_t j = 0; j < d; ++j) {
        const double diff = static_cast<double>(rb[j]) - mean_d;
        var_sum += diff * diff;
      }
      const float mean = static_cast<float>(mean_d);
      const float inv = static_cast<float>(
          1.0 / std::sqrt(var_sum / static_cast<double>(d) + eps));
      const v8f mv = {mean, mean, mean, mean, mean, mean, mean, mean};
      const v8f iv = {inv, inv, inv, inv, inv, inv, inv, inv};
      if (w_use != nullptr && b_use != nullptr) {
        for (int64_t j = 0; j < d8; j += 8) {
          store_u8(
              yr + j,
              ((load_u8(rb + j) - mv) * iv) * load_u8(w_use + j) +
                  load_u8(b_use + j));
        }
        for (int64_t j = d8; j < d; ++j)
          yr[j] = ((rb[j] - mean) * inv) * w_use[j] + b_use[j];
      } else if (w_use != nullptr) {
        for (int64_t j = 0; j < d8; j += 8) {
          store_u8(yr + j, ((load_u8(rb + j) - mv) * iv) * load_u8(w_use + j));
        }
        for (int64_t j = d8; j < d; ++j)
          yr[j] = ((rb[j] - mean) * inv) * w_use[j];
      } else if (b_use != nullptr) {
        for (int64_t j = 0; j < d8; j += 8) {
          store_u8(yr + j, ((load_u8(rb + j) - mv) * iv) + load_u8(b_use + j));
        }
        for (int64_t j = d8; j < d; ++j)
          yr[j] = ((rb[j] - mean) * inv) + b_use[j];
      } else {
        for (int64_t j = 0; j < d8; j += 8) {
          store_u8(yr + j, (load_u8(rb + j) - mv) * iv);
        }
        for (int64_t j = d8; j < d; ++j)
          yr[j] = (rb[j] - mean) * inv;
      }
    }
  }
}

void lasx_native_layer_norm_f32(
    const float* __restrict__ xp,
    const float* __restrict__ wp,
    const float* __restrict__ bp,
    float* __restrict__ yp,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int64_t rows,
    int64_t d,
    double eps) {
  const int64_t d8 = d & ~7ll;
  std::vector<float> w_buf, b_buf;
  const float* w_use = wp;
  const float* b_use = bp;
  if (rows >= 4) {
    if (wp != nullptr) {
      w_buf.assign(wp, wp + d);
      w_use = w_buf.data();
    }
    if (bp != nullptr) {
      b_buf.assign(bp, bp + d);
      b_use = b_buf.data();
    }
  }
#ifdef _OPENMP
#pragma omp parallel if (rows >= 4)
#endif
  {
    std::vector<float> row_buf(static_cast<size_t>(d));
    float* rb = row_buf.data();
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t r = 0; r < rows; ++r) {
      const float* xr = xp + r * d;
      float* yr = yp + r * d;
      std::memcpy(rb, xr, static_cast<size_t>(d) * sizeof(float));
      double sum = 0.0;
      for (int64_t j = 0; j < d; ++j)
        sum += static_cast<double>(rb[j]);
      const double mean_d = sum / static_cast<double>(d);
      double var_sum = 0.0;
      for (int64_t j = 0; j < d; ++j) {
        const double diff = static_cast<double>(rb[j]) - mean_d;
        var_sum += diff * diff;
      }
      const float mean = static_cast<float>(mean_d);
      const float inv = static_cast<float>(
          1.0 / std::sqrt(var_sum / static_cast<double>(d) + eps));
      mean_out[r] = mean;
      rstd_out[r] = inv;
      const v8f mv = {mean, mean, mean, mean, mean, mean, mean, mean};
      const v8f iv = {inv, inv, inv, inv, inv, inv, inv, inv};
      if (w_use != nullptr && b_use != nullptr) {
        for (int64_t j = 0; j < d8; j += 8) {
          store_u8(
              yr + j,
              ((load_u8(rb + j) - mv) * iv) * load_u8(w_use + j) +
                  load_u8(b_use + j));
        }
        for (int64_t j = d8; j < d; ++j)
          yr[j] = ((rb[j] - mean) * inv) * w_use[j] + b_use[j];
      } else if (w_use != nullptr) {
        for (int64_t j = 0; j < d8; j += 8) {
          store_u8(yr + j, ((load_u8(rb + j) - mv) * iv) * load_u8(w_use + j));
        }
        for (int64_t j = d8; j < d; ++j)
          yr[j] = ((rb[j] - mean) * inv) * w_use[j];
      } else if (b_use != nullptr) {
        for (int64_t j = 0; j < d8; j += 8) {
          store_u8(yr + j, ((load_u8(rb + j) - mv) * iv) + load_u8(b_use + j));
        }
        for (int64_t j = d8; j < d; ++j)
          yr[j] = ((rb[j] - mean) * inv) + b_use[j];
      } else {
        for (int64_t j = 0; j < d8; j += 8) {
          store_u8(yr + j, (load_u8(rb + j) - mv) * iv);
        }
        for (int64_t j = d8; j < d; ++j)
          yr[j] = (rb[j] - mean) * inv;
      }
    }
  }
}

void lasx_native_group_norm_f32(
    const float* __restrict__ xp,
    const float* __restrict__ wp,
    const float* __restrict__ bp,
    float* __restrict__ yp,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int64_t N,
    int64_t C,
    int64_t HxW,
    int64_t G,
    double eps) {
  const int64_t cpg = C / G;
  const int64_t group_elems = cpg * HxW;
  const int64_t hw8 = HxW & ~7ll;
  const int64_t total_g = N * G;
  const bool stage_group = (group_elems <= (2ll << 20));
  auto lasx_sum_sq =
      [](const float* p, int64_t len, double& sum_d, double& sq_d) {
        int64_t j = 0;
        while (j < len) {
          const int64_t chunk_end = std::min(len, j + 1024);
          const int64_t chunk_len = chunk_end - j;
          const int64_t c16 = chunk_len & ~15ll;
          v8f s0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          v8f s1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          v8f q0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          v8f q1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
          int64_t k = 0;
          for (; k < c16; k += 16) {
            const v8f v0 = load_u8(p + j + k);
            const v8f v1 = load_u8(p + j + k + 8);
            s0 += v0;
            s1 += v1;
            q0 += v0 * v0;
            q1 += v1 * v1;
          }
          sum_d += static_cast<double>(hsum8(s0 + s1));
          sq_d += static_cast<double>(hsum8(q0 + q1));
          for (; k < chunk_len; ++k) {
            const double v = static_cast<double>(p[j + k]);
            sum_d += v;
            sq_d += v * v;
          }
          j = chunk_end;
        }
      };
#ifdef _OPENMP
#pragma omp parallel if (total_g >= 4 && group_elems >= 256)
#endif
  {
    std::vector<float> buf(
        static_cast<size_t>(stage_group ? group_elems : HxW));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int64_t ng = 0; ng < total_g; ++ng) {
      const int64_t n = ng / G;
      const int64_t g = ng % G;
      const int64_t c0 = g * cpg;
      const float* xg = xp + (n * C + c0) * HxW;
      float* yg = yp + (n * C + c0) * HxW;
      double sum = 0.0;
      double sum_sq = 0.0;
      if (stage_group) {
        std::memcpy(
            buf.data(), xg, static_cast<size_t>(group_elems) * sizeof(float));
        lasx_sum_sq(buf.data(), group_elems, sum, sum_sq);
      } else {
        for (int64_t cc = 0; cc < cpg; ++cc) {
          std::memcpy(
              buf.data(),
              xg + cc * HxW,
              static_cast<size_t>(HxW) * sizeof(float));
          lasx_sum_sq(buf.data(), HxW, sum, sum_sq);
        }
      }
      const double mean_d = sum / static_cast<double>(group_elems);
      const double var_d = std::max(
          0.0, sum_sq / static_cast<double>(group_elems) - mean_d * mean_d);
      const float mean = static_cast<float>(mean_d);
      const float rstd = static_cast<float>(1.0 / std::sqrt(var_d + eps));
      mean_out[ng] = mean;
      rstd_out[ng] = rstd;
      for (int64_t cc = 0; cc < cpg; ++cc) {
        const int64_t c = c0 + cc;
        const float wv = (wp != nullptr) ? wp[c] : 1.0f;
        const float bv = (bp != nullptr) ? bp[c] : 0.0f;
        const float sc = rstd * wv;
        const float sh = -mean * sc + bv;
        const v8f sv = {sc, sc, sc, sc, sc, sc, sc, sc};
        const v8f bv8 = {sh, sh, sh, sh, sh, sh, sh, sh};
        float* ych = yg + cc * HxW;
        const float* cb = buf.data() + (stage_group ? cc * HxW : 0);
        if (!stage_group) {
          std::memcpy(
              buf.data(),
              xg + cc * HxW,
              static_cast<size_t>(HxW) * sizeof(float));
        }
        for (int64_t j = 0; j < hw8; j += 8) {
          store_u8(ych + j, load_u8(cb + j) * sv + bv8);
        }
        for (int64_t j = hw8; j < HxW; ++j) {
          ych[j] = cb[j] * sc + sh;
        }
      }
    }
  }
}

} // namespace at::native
#endif // defined(CPU_CAPABILITY_LSX) || defined(CPU_CAPABILITY_LASX)

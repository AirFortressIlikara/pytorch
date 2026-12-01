// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// Fused UMA host kernels for torch_lggpu (G9/G10).
//
// Compiled separately with `-O3 -mlsx -fopenmp -fno-math-errno` so the hot
// loops emit 128-bit LoongArch LSX SIMD FMA (`vfmadd.s`) and scale across all 8
// cores of the 2K3000 without slowing down the main ATen translation unit
// build.
//
// Pure C ABI: operates directly on UMA pointers (GTT BO host mappings or CPU
// tensors) with zero GPU dispatches and zero extra copies.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using v4f = float __attribute__((vector_size(16)));

inline float hsum4(v4f v) {
  return (v[0] + v[1]) + (v[2] + v[3]);
}

inline v4f load_u4(const float* p) {
  v4f v;
  std::memcpy(&v, p, sizeof(v4f));
  return v;
}

inline void store_u4(float* p, v4f v) {
  std::memcpy(p, &v, sizeof(v4f));
}

// Compute a single (b, h_kv, q_pos) attention block over [t0, t1) for all G
// query heads sharing this KV head, using FlashAttention-2 style 32-token
// online softmax. Each K row and each V row is read ONCE from (potentially
// uncached GTT) memory and broadcast across all G query heads in L1 cache / LSX
// registers.
void gqa_chunk_f32(
    const float* __restrict__ q_base, // [G, D], pre-scaled by `scale`
    const float* __restrict__ k_base, // [T, D]
    const float* __restrict__ v_base, // [T, D]
    int64_t G,
    int64_t D,
    int64_t t0,
    int64_t t1,
    float* __restrict__ out_m, // [G]
    float* __restrict__ out_l, // [G]
    float* __restrict__ out_acc) { // [G, D]
  constexpr int64_t kBt = 32;
  const float neg_inf = -std::numeric_limits<float>::infinity();
  for (int64_t g = 0; g < G; ++g) {
    out_m[g] = neg_inf;
    out_l[g] = 0.0f;
  }
  std::memset(out_acc, 0, static_cast<size_t>(G * D) * sizeof(float));

  // Small stack buffers for typical G<=16, fallback to vector for huge G.
  float scores_stack[16 * kBt];
  float probs_stack[16 * kBt];
  std::vector<float> scores_heap, probs_heap;
  float* scores = scores_stack;
  float* probs = probs_stack;
  if (G > 16) {
    scores_heap.resize(static_cast<size_t>(G * kBt));
    probs_heap.resize(static_cast<size_t>(G * kBt));
    scores = scores_heap.data();
    probs = probs_heap.data();
  }

  const int64_t d4 = D & ~3ll;

  for (int64_t tb = t0; tb < t1; tb += kBt) {
    const int64_t blen = std::min(kBt, t1 - tb);

    // 1. Q @ K^T for this 32-token tile: load each K row ONCE for all G heads.
    if (G == 6 && d4 == D) {
      // Specialized hot path for Qwen2.5-1.5B (G=6, D%4==0): keeps all 6 dot
      // accumulators in LSX registers while streaming each K vector once.
      const float* q0 = q_base + 0 * D;
      const float* q1 = q_base + 1 * D;
      const float* q2 = q_base + 2 * D;
      const float* q3 = q_base + 3 * D;
      const float* q4 = q_base + 4 * D;
      const float* q5 = q_base + 5 * D;
      for (int64_t j = 0; j < blen; ++j) {
        const float* kr = k_base + (tb + j) * D;
        v4f s0 = {0, 0, 0, 0}, s1 = {0, 0, 0, 0}, s2 = {0, 0, 0, 0};
        v4f s3 = {0, 0, 0, 0}, s4 = {0, 0, 0, 0}, s5 = {0, 0, 0, 0};
        for (int64_t d = 0; d < D; d += 4) {
          const v4f kv = load_u4(kr + d);
          s0 += load_u4(q0 + d) * kv;
          s1 += load_u4(q1 + d) * kv;
          s2 += load_u4(q2 + d) * kv;
          s3 += load_u4(q3 + d) * kv;
          s4 += load_u4(q4 + d) * kv;
          s5 += load_u4(q5 + d) * kv;
        }
        scores[0 * kBt + j] = hsum4(s0);
        scores[1 * kBt + j] = hsum4(s1);
        scores[2 * kBt + j] = hsum4(s2);
        scores[3 * kBt + j] = hsum4(s3);
        scores[4 * kBt + j] = hsum4(s4);
        scores[5 * kBt + j] = hsum4(s5);
      }
    } else {
      for (int64_t j = 0; j < blen; ++j) {
        const float* kr = k_base + (tb + j) * D;
        for (int64_t g = 0; g < G; ++g) {
          const float* qr = q_base + g * D;
          v4f sv = {0, 0, 0, 0};
          for (int64_t d = 0; d < d4; d += 4) {
            sv += load_u4(qr + d) * load_u4(kr + d);
          }
          float s = hsum4(sv);
          for (int64_t d = d4; d < D; ++d)
            s += qr[d] * kr[d];
          scores[g * kBt + j] = s;
        }
      }
    }

    // 2. Online softmax update (once per 32-token tile per Q head).
    for (int64_t g = 0; g < G; ++g) {
      const float* sg = scores + g * kBt;
      float* pg = probs + g * kBt;
      float bmax = sg[0];
      for (int64_t j = 1; j < blen; ++j) {
        if (sg[j] > bmax)
          bmax = sg[j];
      }
      const float old_m = out_m[g];
      const float new_m = (old_m > bmax) ? old_m : bmax;
      const float alpha = (old_m == neg_inf) ? 0.0f : std::exp(old_m - new_m);
      float bsum = 0.0f;
      for (int64_t j = 0; j < blen; ++j) {
        const float p = std::exp(sg[j] - new_m);
        pg[j] = p;
        bsum += p;
      }
      out_l[g] = out_l[g] * alpha + bsum;
      out_m[g] = new_m;
      if (alpha != 1.0f && old_m != neg_inf) {
        float* ag = out_acc + g * D;
        const v4f av = {alpha, alpha, alpha, alpha};
        for (int64_t d = 0; d < d4; d += 4) {
          store_u4(ag + d, load_u4(ag + d) * av);
        }
        for (int64_t d = d4; d < D; ++d)
          ag[d] *= alpha;
      }
    }

    // 3. P @ V accumulation: load each V row ONCE for all G heads.
    if (G == 6 && d4 == D) {
      float* a0 = out_acc + 0 * D;
      float* a1 = out_acc + 1 * D;
      float* a2 = out_acc + 2 * D;
      float* a3 = out_acc + 3 * D;
      float* a4 = out_acc + 4 * D;
      float* a5 = out_acc + 5 * D;
      for (int64_t j = 0; j < blen; ++j) {
        const float* vr = v_base + (tb + j) * D;
        const float p0 = probs[0 * kBt + j], p1 = probs[1 * kBt + j],
                    p2 = probs[2 * kBt + j];
        const float p3 = probs[3 * kBt + j], p4 = probs[4 * kBt + j],
                    p5 = probs[5 * kBt + j];
        const v4f pv0 = {p0, p0, p0, p0}, pv1 = {p1, p1, p1, p1},
                  pv2 = {p2, p2, p2, p2};
        const v4f pv3 = {p3, p3, p3, p3}, pv4 = {p4, p4, p4, p4},
                  pv5 = {p5, p5, p5, p5};
        for (int64_t d = 0; d < D; d += 4) {
          const v4f vv = load_u4(vr + d);
          store_u4(a0 + d, load_u4(a0 + d) + pv0 * vv);
          store_u4(a1 + d, load_u4(a1 + d) + pv1 * vv);
          store_u4(a2 + d, load_u4(a2 + d) + pv2 * vv);
          store_u4(a3 + d, load_u4(a3 + d) + pv3 * vv);
          store_u4(a4 + d, load_u4(a4 + d) + pv4 * vv);
          store_u4(a5 + d, load_u4(a5 + d) + pv5 * vv);
        }
      }
    } else {
      for (int64_t j = 0; j < blen; ++j) {
        const float* vr = v_base + (tb + j) * D;
        for (int64_t g = 0; g < G; ++g) {
          const float p = probs[g * kBt + j];
          const v4f pv = {p, p, p, p};
          float* ag = out_acc + g * D;
          for (int64_t d = 0; d < d4; d += 4) {
            store_u4(ag + d, load_u4(ag + d) + pv * load_u4(vr + d));
          }
          for (int64_t d = d4; d < D; ++d)
            ag[d] += p * vr[d];
        }
      }
    }
  }
}

} // namespace

extern "C" {

void lggpu_uma_rms_norm_f32(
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

void lggpu_uma_layer_norm_f32(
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

void lggpu_uma_gelu_f32(
    const float* __restrict__ xp,
    float* __restrict__ yp,
    int64_t n,
    int tanh_approx) {
  if (tanh_approx) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 2048)
#endif
    for (int64_t i = 0; i < n; ++i) {
      const float x = xp[i];
      const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
      yp[i] = 0.5f * x * (1.0f + std::tanh(inner));
    }
  } else {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 2048)
#endif
    for (int64_t i = 0; i < n; ++i) {
      const float x = xp[i];
      yp[i] = 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
    }
  }
}

void lggpu_uma_transpose_f32(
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

void lggpu_uma_swiglu_f32(
    const float* __restrict__ gp,
    const float* __restrict__ up,
    float* __restrict__ yp,
    int64_t n) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 4096)
#endif
  for (int64_t i = 0; i < n; ++i) {
    const float g = gp[i];
    const float sig = 1.0f / (1.0f + std::exp(-g));
    yp[i] = (g * sig) * up[i];
  }
}

void lggpu_uma_swiglu_split_f32(
    const float* __restrict__ gu,
    float* __restrict__ yp,
    int64_t rows,
    int64_t inter) {
  const int64_t total = rows * inter;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total >= 4096)
#endif
  for (int64_t idx = 0; idx < total; ++idx) {
    const int64_t r = idx / inter;
    const int64_t c = idx % inter;
    const float* row = gu + r * (2 * inter);
    const float g = row[c];
    const float u = row[inter + c];
    const float sig = 1.0f / (1.0f + std::exp(-g));
    yp[idx] = (g * sig) * u;
  }
}

void lggpu_uma_rope_f32(
    const float* __restrict__ qp,
    const float* __restrict__ cp,
    const float* __restrict__ sp,
    float* __restrict__ yp,
    int64_t q_rows,
    int64_t c_rows,
    int64_t d) {
  const int64_t half = d / 2;
  const int64_t h4 = half & ~3ll;
  if (c_rows == 1) {
    std::vector<float> cb(static_cast<size_t>(d)), sb(static_cast<size_t>(d));
    std::memcpy(cb.data(), cp, static_cast<size_t>(d) * sizeof(float));
    std::memcpy(sb.data(), sp, static_cast<size_t>(d) * sizeof(float));
    const float* c0 = cb.data();
    const float* s0 = sb.data();
    for (int64_t r = 0; r < q_rows; ++r) {
      const float* qr = qp + r * d;
      float* yr = yp + r * d;
      for (int64_t j = 0; j < h4; j += 4) {
        const v4f q0 = load_u4(qr + j);
        const v4f q1 = load_u4(qr + j + half);
        store_u4(yr + j, q0 * load_u4(c0 + j) - q1 * load_u4(s0 + j));
        store_u4(
            yr + j + half,
            q1 * load_u4(c0 + j + half) + q0 * load_u4(s0 + j + half));
      }
      for (int64_t j = h4; j < half; ++j) {
        const float q0 = qr[j], q1 = qr[j + half];
        yr[j] = q0 * c0[j] - q1 * s0[j];
        yr[j + half] = q1 * c0[j + half] + q0 * s0[j + half];
      }
    }
    return;
  }
  for (int64_t r = 0; r < q_rows; ++r) {
    const float* qr = qp + r * d;
    const float* cr = cp + r * d;
    const float* sr = sp + r * d;
    float* yr = yp + r * d;
    for (int64_t j = 0; j < h4; j += 4) {
      const v4f q0 = load_u4(qr + j);
      const v4f q1 = load_u4(qr + j + half);
      store_u4(yr + j, q0 * load_u4(cr + j) - q1 * load_u4(sr + j));
      store_u4(
          yr + j + half,
          q1 * load_u4(cr + j + half) + q0 * load_u4(sr + j + half));
    }
    for (int64_t j = h4; j < half; ++j) {
      const float q0 = qr[j], q1 = qr[j + half];
      yr[j] = q0 * cr[j] - q1 * sr[j];
      yr[j + half] = q1 * cr[j + half] + q0 * sr[j + half];
    }
  }
}

void lggpu_uma_gqa_attention_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int64_t B,
    int64_t Hq,
    int64_t Hkv,
    int64_t S,
    int64_t T,
    int64_t T_stride,
    int64_t D,
    float scale,
    int causal) {
  const int64_t G = Hq / Hkv;
  if (T <= 0 || B <= 0 || Hq <= 0 || S <= 0 || D <= 0)
    return;
  if (T_stride < T)
    T_stride = T;

  // Fast FlashDecoding path: S == 1 (decode).  Split T across all 8 cores when
  // T > 64.
  if (S == 1) {
    int64_t nchunks = 1;
#ifdef _OPENMP
    const int nthreads = omp_get_max_threads();
    if (T > 64 && nthreads > 1) {
      const int64_t want =
          std::max<int64_t>(1, nthreads / std::max<int64_t>(1, B * Hkv));
      const int64_t max_c = std::max<int64_t>(1, (T + 63) / 64);
      nchunks = std::min(want, max_c);
    }
#endif
    // Pre-scale all queries into cached host RAM (B * Hq * D floats; 6 KB
    // for 1.5B).
    std::vector<float> q_scaled(static_cast<size_t>(B * Hq * D));
    const int64_t qn = B * Hq * D;
    const int64_t qn4 = qn & ~3ll;
    const v4f sv = {scale, scale, scale, scale};
    for (int64_t i = 0; i < qn4; i += 4)
      store_u4(q_scaled.data() + i, load_u4(q + i) * sv);
    for (int64_t i = qn4; i < qn; ++i)
      q_scaled[static_cast<size_t>(i)] = q[i] * scale;

    if (nchunks == 1) {
      std::vector<float> m_buf(static_cast<size_t>(B * Hkv * G));
      std::vector<float> l_buf(static_cast<size_t>(B * Hkv * G));
      std::vector<float> acc_buf(static_cast<size_t>(B * Hkv * G * D));
      const int64_t total_kv = B * Hkv;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total_kv > 1 && T > 64)
#endif
      for (int64_t bh = 0; bh < total_kv; ++bh) {
        const int64_t b = bh / Hkv;
        const int64_t h = bh % Hkv;
        const float* qb = q_scaled.data() + ((b * Hq + h * G) * D);
        const float* kb = k + ((b * Hkv + h) * T_stride * D);
        const float* vb = v + ((b * Hkv + h) * T_stride * D);
        float* mb = m_buf.data() + bh * G;
        float* lb = l_buf.data() + bh * G;
        float* ab = acc_buf.data() + bh * G * D;
        gqa_chunk_f32(qb, kb, vb, G, D, 0, T, mb, lb, ab);
        for (int64_t g = 0; g < G; ++g) {
          const float inv_l = 1.0f / lb[g];
          const v4f iv = {inv_l, inv_l, inv_l, inv_l};
          const float* ag = ab + g * D;
          float* ob = out + ((b * Hq + h * G + g) * D);
          const int64_t d4 = D & ~3ll;
          for (int64_t d = 0; d < d4; d += 4)
            store_u4(ob + d, load_u4(ag + d) * iv);
          for (int64_t d = d4; d < D; ++d)
            ob[d] = ag[d] * inv_l;
        }
      }
      return;
    }

    // Multi-chunk FlashDecoding across (B * Hkv * nchunks) tasks.
    const int64_t ntasks = B * Hkv * nchunks;
    std::vector<float> m_all(static_cast<size_t>(ntasks * G));
    std::vector<float> l_all(static_cast<size_t>(ntasks * G));
    std::vector<float> acc_all(static_cast<size_t>(ntasks * G * D));
    const int64_t chunk_len = (T + nchunks - 1) / nchunks;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t task = 0; task < ntasks; ++task) {
      const int64_t bh = task / nchunks;
      const int64_t c = task % nchunks;
      const int64_t b = bh / Hkv;
      const int64_t h = bh % Hkv;
      const int64_t t0 = c * chunk_len;
      const int64_t t1 = std::min(T, t0 + chunk_len);
      if (t0 >= t1) {
        for (int64_t g = 0; g < G; ++g) {
          m_all[static_cast<size_t>(task * G + g)] =
              -std::numeric_limits<float>::infinity();
          l_all[static_cast<size_t>(task * G + g)] = 0.0f;
        }
        std::memset(
            acc_all.data() + task * G * D,
            0,
            static_cast<size_t>(G * D) * sizeof(float));
        continue;
      }
      const float* qb = q_scaled.data() + ((b * Hq + h * G) * D);
      const float* kb = k + ((b * Hkv + h) * T_stride * D);
      const float* vb = v + ((b * Hkv + h) * T_stride * D);
      gqa_chunk_f32(
          qb,
          kb,
          vb,
          G,
          D,
          t0,
          t1,
          m_all.data() + task * G,
          l_all.data() + task * G,
          acc_all.data() + task * G * D);
    }

    // Merge chunk partial reductions into out [B, Hq, 1, D].
    const int64_t d4 = D & ~3ll;
    std::vector<float> merge_buf(static_cast<size_t>(D));
    for (int64_t b = 0; b < B; ++b) {
      for (int64_t h = 0; h < Hkv; ++h) {
        const int64_t bh = b * Hkv + h;
        for (int64_t g = 0; g < G; ++g) {
          float gmax = -std::numeric_limits<float>::infinity();
          for (int64_t c = 0; c < nchunks; ++c) {
            const float mc =
                m_all[static_cast<size_t>((bh * nchunks + c) * G + g)];
            if (mc > gmax)
              gmax = mc;
          }
          float lsum = 0.0f;
          std::memset(
              merge_buf.data(), 0, static_cast<size_t>(D) * sizeof(float));
          for (int64_t c = 0; c < nchunks; ++c) {
            const int64_t task = bh * nchunks + c;
            const float lc = l_all[static_cast<size_t>(task * G + g)];
            if (lc == 0.0f)
              continue;
            const float w =
                std::exp(m_all[static_cast<size_t>(task * G + g)] - gmax);
            lsum += lc * w;
            const v4f wv = {w, w, w, w};
            const float* ac = acc_all.data() + (task * G + g) * D;
            for (int64_t d = 0; d < d4; d += 4) {
              store_u4(
                  merge_buf.data() + d,
                  load_u4(merge_buf.data() + d) + load_u4(ac + d) * wv);
            }
            for (int64_t d = d4; d < D; ++d)
              merge_buf[static_cast<size_t>(d)] += ac[d] * w;
          }
          const float inv_l = 1.0f / lsum;
          const v4f iv = {inv_l, inv_l, inv_l, inv_l};
          float* ob = out + ((b * Hq + h * G + g) * D);
          for (int64_t d = 0; d < d4; d += 4) {
            store_u4(ob + d, load_u4(merge_buf.data() + d) * iv);
          }
          for (int64_t d = d4; d < D; ++d)
            ob[d] = merge_buf[static_cast<size_t>(d)] * inv_l;
        }
      }
    }
    return;
  }

  // General S > 1 path (prefill / encoder bidirectional or causal attention).
  const int64_t d4 = D & ~3ll;
  if (!causal && S >= 6) {
    // Non-causal full attention (e.g. Whisper / ViT / BERT encoders): tile 6
    // consecutive query rows per task to hit gqa_chunk_f32's G==6
    // register-tiled LSX kernel (6x less K/V traffic and zero heap alloc for
    // D<=256).
    const int64_t ntiles_s = (S + 5) / 6;
    const int64_t total_tiles = B * Hq * ntiles_s;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 2) if (total_tiles >= 4)
#endif
    for (int64_t idx = 0; idx < total_tiles; ++idx) {
      const int64_t st = idx % ntiles_s;
      const int64_t tmp = idx / ntiles_s;
      const int64_t hq = tmp % Hq;
      const int64_t b = tmp / Hq;
      const int64_t hkv = hq / G;
      const int64_t s0 = st * 6;
      const int64_t rows = std::min<int64_t>(6, S - s0);
      const float* qr0 = q + ((b * Hq + hq) * S + s0) * D;
      const float* kb = k + (b * Hkv + hkv) * T_stride * D;
      const float* vb = v + (b * Hkv + hkv) * T_stride * D;
      float* ob0 = out + ((b * Hq + hq) * S + s0) * D;
      float q_stack[6 * 256];
      float acc_stack[6 * 256];
      std::vector<float> q_heap, acc_heap;
      float* qbuf = q_stack;
      float* acc = acc_stack;
      if (D > 256) {
        q_heap.resize(static_cast<size_t>(rows * D));
        acc_heap.resize(static_cast<size_t>(rows * D));
        qbuf = q_heap.data();
        acc = acc_heap.data();
      }
      const int64_t nq = rows * D;
      const int64_t nq4 = nq & ~3ll;
      const v4f sv = {scale, scale, scale, scale};
      for (int64_t i = 0; i < nq4; i += 4)
        store_u4(qbuf + i, load_u4(qr0 + i) * sv);
      for (int64_t i = nq4; i < nq; ++i)
        qbuf[i] = qr0[i] * scale;
      float m[6], l[6];
      gqa_chunk_f32(qbuf, kb, vb, rows, D, 0, T, m, l, acc);
      for (int64_t r = 0; r < rows; ++r) {
        const float inv_l = (l[r] > 0.0f) ? (1.0f / l[r]) : 0.0f;
        const v4f iv = {inv_l, inv_l, inv_l, inv_l};
        const float* ar = acc + r * D;
        float* ob = ob0 + r * D;
        for (int64_t d = 0; d < d4; d += 4)
          store_u4(ob + d, load_u4(ar + d) * iv);
        for (int64_t d = d4; d < D; ++d)
          ob[d] = ar[d] * inv_l;
      }
    }
    return;
  }

  const int64_t total_q = B * Hq * S;
  const int64_t offset = T - S;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (total_q >= 4)
#endif
  for (int64_t idx = 0; idx < total_q; ++idx) {
    const int64_t s = idx % S;
    const int64_t tmp = idx / S;
    const int64_t hq = tmp % Hq;
    const int64_t b = tmp / Hq;
    const int64_t hkv = hq / G;
    const float* qr = q + ((b * Hq + hq) * S + s) * D;
    const float* kb = k + (b * Hkv + hkv) * T_stride * D;
    const float* vb = v + (b * Hkv + hkv) * T_stride * D;
    float* ob = out + ((b * Hq + hq) * S + s) * D;
    std::vector<float> qbuf(static_cast<size_t>(D));
    for (int64_t d = 0; d < D; ++d)
      qbuf[static_cast<size_t>(d)] = qr[d] * scale;
    float m = -std::numeric_limits<float>::infinity();
    float l = 0.0f;
    std::vector<float> acc(static_cast<size_t>(D), 0.0f);
    const int64_t t_end = causal ? std::min<int64_t>(T, offset + s + 1) : T;
    if (t_end > 0) {
      gqa_chunk_f32(qbuf.data(), kb, vb, 1, D, 0, t_end, &m, &l, acc.data());
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const v4f iv = {inv_l, inv_l, inv_l, inv_l};
    for (int64_t d = 0; d < d4; d += 4)
      store_u4(ob + d, load_u4(acc.data() + d) * iv);
    for (int64_t d = d4; d < D; ++d)
      ob[d] = acc[static_cast<size_t>(d)] * inv_l;
  }
}

namespace {

using v4u = uint32_t __attribute__((vector_size(16)));

static inline v4f load_f16_4_to_f32(const uint16_t* p) {
  const v4u h = {p[0], p[1], p[2], p[3]};
  const v4u sign = (h & 0x8000u) << 16;
  const v4u em = h & 0x7fffu;
  // Normal IEEE-754 fp16 (exp >= 1 => em >= 0x0400): exact exponent bias +112;
  // subnormals (< 6.1e-5) flush to +/-0.0f with zero memory lookup and zero
  // branches.  Exponents 0x7c00/0x7c01..0x7fff are inf/NaN and must not go
  // through the bias arithmetic: it turned them into finite garbage.
  const v4u is_inf = (em == 0x7c00u);
  const v4u is_nan = (em > 0x7c00u);
  const v4u is_norm = (em >= 0x0400u) & (em < 0x7c00u);
  const v4u finite = sign | (((em << 13) + 0x38000000u) & is_norm);
  const v4u bits = (finite & ~(is_inf | is_nan)) |
      ((sign | 0x7f800000u) & is_inf) | ((sign | 0x7fc00000u) & is_nan);
  v4f f;
  std::memcpy(&f, &bits, 16);
  return f;
}

static inline float load_f16_1_to_f32(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  const uint32_t em = static_cast<uint32_t>(h & 0x7fffu);
  uint32_t bits;
  if (em == 0x7c00u) {
    bits = sign | 0x7f800000u; // inf
  } else if (em > 0x7c00u) {
    bits = sign | 0x7fc00000u; // NaN (quiet)
  } else if (em >= 0x0400u) {
    bits = sign | ((em << 13) + 0x38000000u);
  } else {
    bits = sign; // subnormal -> +/-0
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

static inline void gqa_chunk_f16kv_f32(
    const float* __restrict__ q_base,
    const uint16_t* __restrict__ k_base,
    const uint16_t* __restrict__ v_base,
    int64_t G,
    int64_t D,
    int64_t t0,
    int64_t t1,
    float* __restrict__ out_m,
    float* __restrict__ out_l,
    float* __restrict__ out_acc) {
  const float neg_inf = -std::numeric_limits<float>::infinity();
  for (int64_t g = 0; g < G; ++g) {
    out_m[g] = neg_inf;
    out_l[g] = 0.0f;
  }
  std::memset(out_acc, 0, static_cast<size_t>(G * D) * sizeof(float));

  constexpr int64_t kBt = 32;
  float scores_stack[16 * kBt];
  float probs_stack[16 * kBt];
  std::vector<float> scores_heap, probs_heap;
  float* scores = scores_stack;
  float* probs = probs_stack;
  if (G > 16) {
    scores_heap.resize(static_cast<size_t>(G * kBt));
    probs_heap.resize(static_cast<size_t>(G * kBt));
    scores = scores_heap.data();
    probs = probs_heap.data();
  }

  const int64_t d4 = D & ~3ll;
  for (int64_t tb = t0; tb < t1; tb += kBt) {
    const int64_t blen = std::min(kBt, t1 - tb);

    // 1. Q @ K^T: decode fp16 K directly into LSX registers ONCE for all G
    // heads (no LUT!).
    if (d4 == D && G == 6) {
      const float* q0 = q_base + 0 * D;
      const float* q1 = q_base + 1 * D;
      const float* q2 = q_base + 2 * D;
      const float* q3 = q_base + 3 * D;
      const float* q4 = q_base + 4 * D;
      const float* q5 = q_base + 5 * D;
      for (int64_t j = 0; j < blen; ++j) {
        const uint16_t* kr = k_base + (tb + j) * D;
        v4f s0 = {0, 0, 0, 0}, s1 = {0, 0, 0, 0}, s2 = {0, 0, 0, 0};
        v4f s3 = {0, 0, 0, 0}, s4 = {0, 0, 0, 0}, s5 = {0, 0, 0, 0};
        for (int64_t d = 0; d < D; d += 4) {
          const v4f kv = load_f16_4_to_f32(kr + d);
          s0 += load_u4(q0 + d) * kv;
          s1 += load_u4(q1 + d) * kv;
          s2 += load_u4(q2 + d) * kv;
          s3 += load_u4(q3 + d) * kv;
          s4 += load_u4(q4 + d) * kv;
          s5 += load_u4(q5 + d) * kv;
        }
        scores[0 * kBt + j] = hsum4(s0);
        scores[1 * kBt + j] = hsum4(s1);
        scores[2 * kBt + j] = hsum4(s2);
        scores[3 * kBt + j] = hsum4(s3);
        scores[4 * kBt + j] = hsum4(s4);
        scores[5 * kBt + j] = hsum4(s5);
      }
    } else if (d4 == D && G == 4) {
      const float* q0 = q_base + 0 * D;
      const float* q1 = q_base + 1 * D;
      const float* q2 = q_base + 2 * D;
      const float* q3 = q_base + 3 * D;
      for (int64_t j = 0; j < blen; ++j) {
        const uint16_t* kr = k_base + (tb + j) * D;
        v4f s0 = {0, 0, 0, 0}, s1 = {0, 0, 0, 0}, s2 = {0, 0, 0, 0},
            s3 = {0, 0, 0, 0};
        for (int64_t d = 0; d < D; d += 4) {
          const v4f kv = load_f16_4_to_f32(kr + d);
          s0 += load_u4(q0 + d) * kv;
          s1 += load_u4(q1 + d) * kv;
          s2 += load_u4(q2 + d) * kv;
          s3 += load_u4(q3 + d) * kv;
        }
        scores[0 * kBt + j] = hsum4(s0);
        scores[1 * kBt + j] = hsum4(s1);
        scores[2 * kBt + j] = hsum4(s2);
        scores[3 * kBt + j] = hsum4(s3);
      }
    } else if (d4 == D && G == 3) {
      const float* q0 = q_base + 0 * D;
      const float* q1 = q_base + 1 * D;
      const float* q2 = q_base + 2 * D;
      for (int64_t j = 0; j < blen; ++j) {
        const uint16_t* kr = k_base + (tb + j) * D;
        v4f s0 = {0, 0, 0, 0}, s1 = {0, 0, 0, 0}, s2 = {0, 0, 0, 0};
        for (int64_t d = 0; d < D; d += 4) {
          const v4f kv = load_f16_4_to_f32(kr + d);
          s0 += load_u4(q0 + d) * kv;
          s1 += load_u4(q1 + d) * kv;
          s2 += load_u4(q2 + d) * kv;
        }
        scores[0 * kBt + j] = hsum4(s0);
        scores[1 * kBt + j] = hsum4(s1);
        scores[2 * kBt + j] = hsum4(s2);
      }
    } else if (d4 == D && G == 2) {
      const float* q0 = q_base + 0 * D;
      const float* q1 = q_base + 1 * D;
      for (int64_t j = 0; j < blen; ++j) {
        const uint16_t* kr = k_base + (tb + j) * D;
        v4f s0 = {0, 0, 0, 0}, s1 = {0, 0, 0, 0};
        for (int64_t d = 0; d < D; d += 4) {
          const v4f kv = load_f16_4_to_f32(kr + d);
          s0 += load_u4(q0 + d) * kv;
          s1 += load_u4(q1 + d) * kv;
        }
        scores[0 * kBt + j] = hsum4(s0);
        scores[1 * kBt + j] = hsum4(s1);
      }
    } else {
      float row_stack[256];
      std::vector<float> row_heap;
      float* row_f = row_stack;
      if (D > 256) {
        row_heap.resize(static_cast<size_t>(D));
        row_f = row_heap.data();
      }
      for (int64_t j = 0; j < blen; ++j) {
        const uint16_t* kr16 = k_base + (tb + j) * D;
        for (int64_t d = 0; d < d4; d += 4)
          store_u4(row_f + d, load_f16_4_to_f32(kr16 + d));
        for (int64_t d = d4; d < D; ++d)
          row_f[d] = load_f16_1_to_f32(kr16[d]);
        for (int64_t g = 0; g < G; ++g) {
          const float* qr = q_base + g * D;
          v4f sv = {0, 0, 0, 0};
          for (int64_t d = 0; d < d4; d += 4)
            sv += load_u4(qr + d) * load_u4(row_f + d);
          float s = hsum4(sv);
          for (int64_t d = d4; d < D; ++d)
            s += qr[d] * row_f[d];
          scores[g * kBt + j] = s;
        }
      }
    }

    // 2. Online softmax update.
    for (int64_t g = 0; g < G; ++g) {
      const float* sg = scores + g * kBt;
      float* pg = probs + g * kBt;
      float bmax = sg[0];
      for (int64_t j = 1; j < blen; ++j) {
        if (sg[j] > bmax)
          bmax = sg[j];
      }
      const float old_m = out_m[g];
      const float new_m = (old_m > bmax) ? old_m : bmax;
      const float alpha = (old_m == neg_inf) ? 0.0f : std::exp(old_m - new_m);
      float bsum = 0.0f;
      for (int64_t j = 0; j < blen; ++j) {
        const float p = std::exp(sg[j] - new_m);
        pg[j] = p;
        bsum += p;
      }
      out_l[g] = out_l[g] * alpha + bsum;
      out_m[g] = new_m;
      if (alpha != 1.0f && old_m != neg_inf) {
        float* ag = out_acc + g * D;
        const v4f av = {alpha, alpha, alpha, alpha};
        for (int64_t d = 0; d < d4; d += 4)
          store_u4(ag + d, load_u4(ag + d) * av);
        for (int64_t d = d4; d < D; ++d)
          ag[d] *= alpha;
      }
    }

    // 3. P @ V accumulation: decode fp16 V directly into LSX registers ONCE for
    // all G heads.
    if (d4 == D && G == 6) {
      float* a0 = out_acc + 0 * D;
      float* a1 = out_acc + 1 * D;
      float* a2 = out_acc + 2 * D;
      float* a3 = out_acc + 3 * D;
      float* a4 = out_acc + 4 * D;
      float* a5 = out_acc + 5 * D;
      for (int64_t j = 0; j < blen; ++j) {
        const uint16_t* vr = v_base + (tb + j) * D;
        const float p0s = probs[0 * kBt + j], p1s = probs[1 * kBt + j];
        const float p2s = probs[2 * kBt + j], p3s = probs[3 * kBt + j];
        const float p4s = probs[4 * kBt + j], p5s = probs[5 * kBt + j];
        const v4f p0 = {p0s, p0s, p0s, p0s}, p1 = {p1s, p1s, p1s, p1s};
        const v4f p2 = {p2s, p2s, p2s, p2s}, p3 = {p3s, p3s, p3s, p3s};
        const v4f p4 = {p4s, p4s, p4s, p4s}, p5 = {p5s, p5s, p5s, p5s};
        for (int64_t d = 0; d < D; d += 4) {
          const v4f vv = load_f16_4_to_f32(vr + d);
          store_u4(a0 + d, load_u4(a0 + d) + vv * p0);
          store_u4(a1 + d, load_u4(a1 + d) + vv * p1);
          store_u4(a2 + d, load_u4(a2 + d) + vv * p2);
          store_u4(a3 + d, load_u4(a3 + d) + vv * p3);
          store_u4(a4 + d, load_u4(a4 + d) + vv * p4);
          store_u4(a5 + d, load_u4(a5 + d) + vv * p5);
        }
      }
    } else if (d4 == D && G == 4) {
      float* a0 = out_acc + 0 * D;
      float* a1 = out_acc + 1 * D;
      float* a2 = out_acc + 2 * D;
      float* a3 = out_acc + 3 * D;
      for (int64_t j = 0; j < blen; ++j) {
        const uint16_t* vr = v_base + (tb + j) * D;
        const float p0s = probs[0 * kBt + j], p1s = probs[1 * kBt + j];
        const float p2s = probs[2 * kBt + j], p3s = probs[3 * kBt + j];
        const v4f p0 = {p0s, p0s, p0s, p0s}, p1 = {p1s, p1s, p1s, p1s};
        const v4f p2 = {p2s, p2s, p2s, p2s}, p3 = {p3s, p3s, p3s, p3s};
        for (int64_t d = 0; d < D; d += 4) {
          const v4f vv = load_f16_4_to_f32(vr + d);
          store_u4(a0 + d, load_u4(a0 + d) + vv * p0);
          store_u4(a1 + d, load_u4(a1 + d) + vv * p1);
          store_u4(a2 + d, load_u4(a2 + d) + vv * p2);
          store_u4(a3 + d, load_u4(a3 + d) + vv * p3);
        }
      }
    } else if (d4 == D && G == 3) {
      float* a0 = out_acc + 0 * D;
      float* a1 = out_acc + 1 * D;
      float* a2 = out_acc + 2 * D;
      for (int64_t j = 0; j < blen; ++j) {
        const uint16_t* vr = v_base + (tb + j) * D;
        const float p0s = probs[0 * kBt + j], p1s = probs[1 * kBt + j],
                    p2s = probs[2 * kBt + j];
        const v4f p0 = {p0s, p0s, p0s, p0s}, p1 = {p1s, p1s, p1s, p1s},
                  p2 = {p2s, p2s, p2s, p2s};
        for (int64_t d = 0; d < D; d += 4) {
          const v4f vv = load_f16_4_to_f32(vr + d);
          store_u4(a0 + d, load_u4(a0 + d) + vv * p0);
          store_u4(a1 + d, load_u4(a1 + d) + vv * p1);
          store_u4(a2 + d, load_u4(a2 + d) + vv * p2);
        }
      }
    } else if (d4 == D && G == 2) {
      float* a0 = out_acc + 0 * D;
      float* a1 = out_acc + 1 * D;
      for (int64_t j = 0; j < blen; ++j) {
        const uint16_t* vr = v_base + (tb + j) * D;
        const float p0s = probs[0 * kBt + j], p1s = probs[1 * kBt + j];
        const v4f p0 = {p0s, p0s, p0s, p0s}, p1 = {p1s, p1s, p1s, p1s};
        for (int64_t d = 0; d < D; d += 4) {
          const v4f vv = load_f16_4_to_f32(vr + d);
          store_u4(a0 + d, load_u4(a0 + d) + vv * p0);
          store_u4(a1 + d, load_u4(a1 + d) + vv * p1);
        }
      }
    } else {
      float row_stack[256];
      std::vector<float> row_heap;
      float* row_f = row_stack;
      if (D > 256) {
        row_heap.resize(static_cast<size_t>(D));
        row_f = row_heap.data();
      }
      for (int64_t j = 0; j < blen; ++j) {
        const uint16_t* vr16 = v_base + (tb + j) * D;
        for (int64_t d = 0; d < d4; d += 4)
          store_u4(row_f + d, load_f16_4_to_f32(vr16 + d));
        for (int64_t d = d4; d < D; ++d)
          row_f[d] = load_f16_1_to_f32(vr16[d]);
        for (int64_t g = 0; g < G; ++g) {
          const float p = probs[g * kBt + j];
          const v4f pv = {p, p, p, p};
          float* ag = out_acc + g * D;
          for (int64_t d = 0; d < d4; d += 4)
            store_u4(ag + d, load_u4(ag + d) + load_u4(row_f + d) * pv);
          for (int64_t d = d4; d < D; ++d)
            ag[d] += row_f[d] * p;
        }
      }
    }
  }
}

} // namespace

void lggpu_uma_gqa_attention_f16kv_f32(
    const float* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    float* __restrict__ out,
    int64_t B,
    int64_t Hq,
    int64_t Hkv,
    int64_t S,
    int64_t T,
    int64_t T_stride,
    int64_t D,
    float scale,
    int causal) {
  const int64_t G = Hq / Hkv;
  if (T <= 0 || B <= 0 || Hq <= 0 || S <= 0 || D <= 0)
    return;
  if (T_stride < T)
    T_stride = T;

  if (S == 1) {
    int64_t nchunks = 1;
#ifdef _OPENMP
    const int nthreads = omp_get_max_threads();
    if (T > 64 && nthreads > 1) {
      const int64_t want =
          std::max<int64_t>(1, nthreads / std::max<int64_t>(1, B * Hkv));
      const int64_t max_c = std::max<int64_t>(1, (T + 63) / 64);
      nchunks = std::min(want, max_c);
    }
#endif
    std::vector<float> q_scaled(static_cast<size_t>(B * Hq * D));
    const int64_t qn = B * Hq * D;
    const int64_t qn4 = qn & ~3ll;
    const v4f sv = {scale, scale, scale, scale};
    for (int64_t i = 0; i < qn4; i += 4)
      store_u4(q_scaled.data() + i, load_u4(q + i) * sv);
    for (int64_t i = qn4; i < qn; ++i)
      q_scaled[static_cast<size_t>(i)] = q[i] * scale;

    if (nchunks == 1) {
      std::vector<float> m_buf(static_cast<size_t>(B * Hkv * G));
      std::vector<float> l_buf(static_cast<size_t>(B * Hkv * G));
      std::vector<float> acc_buf(static_cast<size_t>(B * Hkv * G * D));
      const int64_t total_kv = B * Hkv;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total_kv > 1 && T > 64)
#endif
      for (int64_t bh = 0; bh < total_kv; ++bh) {
        const int64_t b = bh / Hkv;
        const int64_t h = bh % Hkv;
        const float* qb = q_scaled.data() + ((b * Hq + h * G) * D);
        const uint16_t* kb = k + ((b * Hkv + h) * T_stride * D);
        const uint16_t* vb = v + ((b * Hkv + h) * T_stride * D);
        float* mb = m_buf.data() + bh * G;
        float* lb = l_buf.data() + bh * G;
        float* ab = acc_buf.data() + bh * G * D;
        gqa_chunk_f16kv_f32(qb, kb, vb, G, D, 0, T, mb, lb, ab);
        const int64_t d4 = D & ~3ll;
        for (int64_t g = 0; g < G; ++g) {
          const float inv_l = 1.0f / lb[g];
          const v4f iv = {inv_l, inv_l, inv_l, inv_l};
          const float* ag = ab + g * D;
          float* ob = out + ((b * Hq + h * G + g) * D);
          for (int64_t d = 0; d < d4; d += 4)
            store_u4(ob + d, load_u4(ag + d) * iv);
          for (int64_t d = d4; d < D; ++d)
            ob[d] = ag[d] * inv_l;
        }
      }
      return;
    }

    const int64_t ntasks = B * Hkv * nchunks;
    std::vector<float> m_all(static_cast<size_t>(ntasks * G));
    std::vector<float> l_all(static_cast<size_t>(ntasks * G));
    std::vector<float> acc_all(static_cast<size_t>(ntasks * G * D));
    const int64_t chunk_len = (T + nchunks - 1) / nchunks;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t task = 0; task < ntasks; ++task) {
      const int64_t bh = task / nchunks;
      const int64_t c = task % nchunks;
      const int64_t b = bh / Hkv;
      const int64_t h = bh % Hkv;
      const int64_t t0 = c * chunk_len;
      const int64_t t1 = std::min(T, t0 + chunk_len);
      if (t0 >= t1) {
        for (int64_t g = 0; g < G; ++g) {
          m_all[static_cast<size_t>(task * G + g)] =
              -std::numeric_limits<float>::infinity();
          l_all[static_cast<size_t>(task * G + g)] = 0.0f;
        }
        std::memset(
            acc_all.data() + task * G * D,
            0,
            static_cast<size_t>(G * D) * sizeof(float));
        continue;
      }
      const float* qb = q_scaled.data() + ((b * Hq + h * G) * D);
      const uint16_t* kb = k + ((b * Hkv + h) * T_stride * D);
      const uint16_t* vb = v + ((b * Hkv + h) * T_stride * D);
      gqa_chunk_f16kv_f32(
          qb,
          kb,
          vb,
          G,
          D,
          t0,
          t1,
          m_all.data() + task * G,
          l_all.data() + task * G,
          acc_all.data() + task * G * D);
    }
    const int64_t d4 = D & ~3ll;
    std::vector<float> merge_buf(static_cast<size_t>(D));
    for (int64_t b = 0; b < B; ++b) {
      for (int64_t h = 0; h < Hkv; ++h) {
        const int64_t bh = b * Hkv + h;
        for (int64_t g = 0; g < G; ++g) {
          float gmax = -std::numeric_limits<float>::infinity();
          for (int64_t c = 0; c < nchunks; ++c) {
            const float mc =
                m_all[static_cast<size_t>((bh * nchunks + c) * G + g)];
            if (mc > gmax)
              gmax = mc;
          }
          float lsum = 0.0f;
          std::memset(
              merge_buf.data(), 0, static_cast<size_t>(D) * sizeof(float));
          for (int64_t c = 0; c < nchunks; ++c) {
            const int64_t task = bh * nchunks + c;
            const float lc = l_all[static_cast<size_t>(task * G + g)];
            if (lc == 0.0f)
              continue;
            const float w =
                std::exp(m_all[static_cast<size_t>(task * G + g)] - gmax);
            lsum += lc * w;
            const v4f wv = {w, w, w, w};
            const float* ac = acc_all.data() + (task * G + g) * D;
            for (int64_t d = 0; d < d4; d += 4) {
              store_u4(
                  merge_buf.data() + d,
                  load_u4(merge_buf.data() + d) + load_u4(ac + d) * wv);
            }
            for (int64_t d = d4; d < D; ++d)
              merge_buf[static_cast<size_t>(d)] += ac[d] * w;
          }
          const float inv_l = 1.0f / lsum;
          const v4f iv = {inv_l, inv_l, inv_l, inv_l};
          float* ob = out + ((b * Hq + h * G + g) * D);
          for (int64_t d = 0; d < d4; d += 4)
            store_u4(ob + d, load_u4(merge_buf.data() + d) * iv);
          for (int64_t d = d4; d < D; ++d)
            ob[d] = merge_buf[static_cast<size_t>(d)] * inv_l;
        }
      }
    }
    return;
  }

  const int64_t total_q = B * Hq * S;
  const int64_t d4 = D & ~3ll;
  const int64_t offset = T - S;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) if (total_q >= 4)
#endif
  for (int64_t idx = 0; idx < total_q; ++idx) {
    const int64_t s = idx % S;
    const int64_t tmp = idx / S;
    const int64_t hq = tmp % Hq;
    const int64_t b = tmp / Hq;
    const int64_t hkv = hq / G;
    const float* qr = q + ((b * Hq + hq) * S + s) * D;
    const uint16_t* kb = k + (b * Hkv + hkv) * T_stride * D;
    const uint16_t* vb = v + (b * Hkv + hkv) * T_stride * D;
    float* ob = out + ((b * Hq + hq) * S + s) * D;
    std::vector<float> qbuf(static_cast<size_t>(D));
    for (int64_t d = 0; d < D; ++d)
      qbuf[static_cast<size_t>(d)] = qr[d] * scale;
    float m = -std::numeric_limits<float>::infinity();
    float l = 0.0f;
    std::vector<float> acc(static_cast<size_t>(D), 0.0f);
    const int64_t t_end = causal ? std::min<int64_t>(T, offset + s + 1) : T;
    if (t_end > 0) {
      gqa_chunk_f16kv_f32(
          qbuf.data(), kb, vb, 1, D, 0, t_end, &m, &l, acc.data());
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const v4f iv = {inv_l, inv_l, inv_l, inv_l};
    for (int64_t d = 0; d < d4; d += 4)
      store_u4(ob + d, load_u4(acc.data() + d) * iv);
    for (int64_t d = d4; d < D; ++d)
      ob[d] = acc[static_cast<size_t>(d)] * inv_l;
  }
}

void lggpu_uma_w4a32_mm_f32(
    const float* __restrict__ xp,
    const uint8_t* __restrict__ wp,
    const float* __restrict__ sp,
    float* __restrict__ yp,
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t group_size) {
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
      float gsum = 0.0f;
      for (int64_t bi = 0; bi < g_bytes; ++bi) {
        const uint8_t b = wg[bi];
        const int8_t q0 =
            static_cast<int8_t>(static_cast<uint8_t>(b << 4)) >> 4;
        const int8_t q1 = static_cast<int8_t>(b) >> 4;
        gsum += static_cast<float>(q0) * xg[bi * 2] +
            static_cast<float>(q1) * xg[bi * 2 + 1];
      }
      acc += gsum * sr[g];
    }
    yp[idx] = acc;
  }
}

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
    const float* xr = x + r * k;
    int8_t* qr = q_out + r * k;
    float amax = 0.0f;
    for (int64_t j = 0; j < k; ++j) {
      const float v = std::fabs(xr[j]);
      if (v > amax)
        amax = v;
    }
    const float sc = (amax > 1e-8f ? amax : 1e-8f) / 127.0f;
    const float inv = 1.0f / sc;
    a_scale[r] = sc;
    for (int64_t j = 0; j < k; ++j) {
      const float s = xr[j] * inv;
      int v = static_cast<int>(std::lrintf(s));
      if (v > 127)
        v = 127;
      else if (v < -127)
        v = -127;
      qr[j] = static_cast<int8_t>(v);
    }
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
    const float* xr = x + r * k_src + k_off;
    int8_t* qr = q_out + r * kc;
    float amax = 0.0f;
    for (int64_t j = 0; j < kc; ++j) {
      const float v = std::fabs(xr[j]);
      if (v > amax)
        amax = v;
    }
    const float sc = (amax > 1e-8f ? amax : 1e-8f) / 127.0f;
    const float inv = 1.0f / sc;
    a_scale[r] = sc;
    for (int64_t j = 0; j < kc; ++j) {
      const float s = xr[j] * inv;
      int v = static_cast<int>(std::lrintf(s));
      if (v > 127)
        v = 127;
      else if (v < -127)
        v = -127;
      qr[j] = static_cast<int8_t>(v);
    }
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

void lggpu_uma_silu_f32(
    const float* __restrict__ xp,
    float* __restrict__ yp,
    int64_t n) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 4096)
#endif
  for (int64_t i = 0; i < n; ++i) {
    const float x = xp[i];
    yp[i] = x / (1.0f + std::exp(-x));
  }
}

void lggpu_uma_im2col_2d_f32(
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

void lggpu_uma_im2col_1d_f32(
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

void lggpu_uma_native_layer_norm_f32(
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

void lggpu_uma_native_group_norm_f32(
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
#ifdef _OPENMP
#pragma omp parallel if (total_g >= 4 && group_elems >= 256)
#endif
  {
    std::vector<float> ch_buf(static_cast<size_t>(HxW));
    float* cb = ch_buf.data();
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
      for (int64_t cc = 0; cc < cpg; ++cc) {
        std::memcpy(
            cb, xg + cc * HxW, static_cast<size_t>(HxW) * sizeof(float));
        double c_sum = 0.0, c_sq = 0.0;
        for (int64_t j = 0; j < HxW; ++j) {
          const double v = static_cast<double>(cb[j]);
          c_sum += v;
          c_sq += v * v;
        }
        sum += c_sum;
        sum_sq += c_sq;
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
        const float* xch = xg + cc * HxW;
        float* ych = yg + cc * HxW;
        std::memcpy(cb, xch, static_cast<size_t>(HxW) * sizeof(float));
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

void lggpu_uma_upsample_nearest2d_f32(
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

void lggpu_uma_im2col_2d_dil_f32(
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
    lggpu_uma_im2col_2d_f32(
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

void lggpu_uma_im2col_1d_dil_f32(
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
    lggpu_uma_im2col_1d_f32(
        in, col, ic, L, kl, sl, pl, ol, row_start, row_count);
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

void lggpu_uma_col2im_1d_f32(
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

void lggpu_uma_col2im_2d_f32(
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

void lggpu_uma_depthwise_conv2d_f32(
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

void lggpu_uma_depthwise_conv1d_f32(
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

void lggpu_uma_w4a32_dx_f32(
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

void lggpu_uma_w8a32_dx_f32(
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

} // extern "C"

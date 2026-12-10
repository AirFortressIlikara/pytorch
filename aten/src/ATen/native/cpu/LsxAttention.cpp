// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// Attention kernels for ATen host helpers: RoPE and the two GQA attention entry
// points (fp32 KV cache and fp16 KV cache).
//
// Moved out of lggpu/csrc/lggpu_uma_ops.cpp on 2026-12-04.  The exported
// prefix (lggpu_uma_ -> lsx_) is the only identifier change; a later
// clang-format pass re-wrapped lines, so scripts/check_split.py compares the
// code with whitespace and comments folded.  The FlashAttention-2 style
// 32-token online
// softmax block readers are unchanged, including the f16 load-and-broadcast
// helpers that flush subnormals on purpose.
#if defined(CPU_CAPABILITY_LSX)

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

#include <ATen/native/cpu/LsxMath.h>
#include <ATen/native/cpu/LsxOps.h>
#include <ATen/native/cpu/LsxVec.h>

namespace at::native {

namespace {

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
      // Specialized hot path for Qwen2.5-1.5B & SD tiled attention (G=6,
      // D%4==0): process 2 K rows at a time to halve Q loads across L1.
      const float* q0 = q_base + 0 * D;
      const float* q1 = q_base + 1 * D;
      const float* q2 = q_base + 2 * D;
      const float* q3 = q_base + 3 * D;
      const float* q4 = q_base + 4 * D;
      const float* q5 = q_base + 5 * D;
      int64_t j = 0;
      for (; j + 1 < blen; j += 2) {
        const float* kr0 = k_base + (tb + j) * D;
        const float* kr1 = kr0 + D;
        v4f a0 = {0, 0, 0, 0}, a1 = {0, 0, 0, 0}, a2 = {0, 0, 0, 0};
        v4f a3 = {0, 0, 0, 0}, a4 = {0, 0, 0, 0}, a5 = {0, 0, 0, 0};
        v4f b0 = {0, 0, 0, 0}, b1 = {0, 0, 0, 0}, b2 = {0, 0, 0, 0};
        v4f b3 = {0, 0, 0, 0}, b4 = {0, 0, 0, 0}, b5 = {0, 0, 0, 0};
        for (int64_t d = 0; d < D; d += 4) {
          const v4f kv0 = load_u4(kr0 + d);
          const v4f kv1 = load_u4(kr1 + d);
          const v4f vq0 = load_u4(q0 + d);
          const v4f vq1 = load_u4(q1 + d);
          const v4f vq2 = load_u4(q2 + d);
          const v4f vq3 = load_u4(q3 + d);
          const v4f vq4 = load_u4(q4 + d);
          const v4f vq5 = load_u4(q5 + d);
          a0 += vq0 * kv0;
          b0 += vq0 * kv1;
          a1 += vq1 * kv0;
          b1 += vq1 * kv1;
          a2 += vq2 * kv0;
          b2 += vq2 * kv1;
          a3 += vq3 * kv0;
          b3 += vq3 * kv1;
          a4 += vq4 * kv0;
          b4 += vq4 * kv1;
          a5 += vq5 * kv0;
          b5 += vq5 * kv1;
        }
        scores[0 * kBt + j] = hsum4(a0);
        scores[0 * kBt + j + 1] = hsum4(b0);
        scores[1 * kBt + j] = hsum4(a1);
        scores[1 * kBt + j + 1] = hsum4(b1);
        scores[2 * kBt + j] = hsum4(a2);
        scores[2 * kBt + j + 1] = hsum4(b2);
        scores[3 * kBt + j] = hsum4(a3);
        scores[3 * kBt + j + 1] = hsum4(b3);
        scores[4 * kBt + j] = hsum4(a4);
        scores[4 * kBt + j + 1] = hsum4(b4);
        scores[5 * kBt + j] = hsum4(a5);
        scores[5 * kBt + j + 1] = hsum4(b5);
      }
      for (; j < blen; ++j) {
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

    // 2. Online softmax update (once per 32-token tile per Q head, LSX
    // fast_vexp4).
    for (int64_t g = 0; g < G; ++g) {
      const float* sg = scores + g * kBt;
      float* pg = probs + g * kBt;
      float bmax = sg[0];
      if (blen >= 4) {
        v4f mv = load_u4(sg);
        for (int64_t j = 4; j + 4 <= blen; j += 4) {
          mv = reinterpret_cast<v4f>(__lsx_vfmax_s(
              reinterpret_cast<__m128>(mv),
              reinterpret_cast<__m128>(load_u4(sg + j))));
        }
        bmax = std::max(std::max(mv[0], mv[1]), std::max(mv[2], mv[3]));
        for (int64_t j = (blen & ~3ll); j < blen; ++j) {
          if (sg[j] > bmax)
            bmax = sg[j];
        }
      } else {
        for (int64_t j = 1; j < blen; ++j) {
          if (sg[j] > bmax)
            bmax = sg[j];
        }
      }
      const float old_m = out_m[g];
      const float new_m = (old_m > bmax) ? old_m : bmax;
      const float alpha = (old_m == neg_inf) ? 0.0f : std::exp(old_m - new_m);
      const v4f nmv = {new_m, new_m, new_m, new_m};
      v4f sum_v = {0.f, 0.f, 0.f, 0.f};
      int64_t j = 0;
      for (; j + 4 <= blen; j += 4) {
        const v4f pv = fast_vexp4(load_u4(sg + j) - nmv);
        store_u4(pg + j, pv);
        sum_v += pv;
      }
      float bsum = hsum4(sum_v);
      for (; j < blen; ++j) {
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

    // 3. P @ V accumulation: load 2 V rows at a time to halve out_acc store
    // traffic.
    if (G == 6 && d4 == D) {
      float* a0 = out_acc + 0 * D;
      float* a1 = out_acc + 1 * D;
      float* a2 = out_acc + 2 * D;
      float* a3 = out_acc + 3 * D;
      float* a4 = out_acc + 4 * D;
      float* a5 = out_acc + 5 * D;
      int64_t j = 0;
      for (; j + 1 < blen; j += 2) {
        const float* vr0 = v_base + (tb + j) * D;
        const float* vr1 = vr0 + D;
        const v4f p0a = {
            probs[0 * kBt + j],
            probs[0 * kBt + j],
            probs[0 * kBt + j],
            probs[0 * kBt + j]};
        const v4f p1a = {
            probs[1 * kBt + j],
            probs[1 * kBt + j],
            probs[1 * kBt + j],
            probs[1 * kBt + j]};
        const v4f p2a = {
            probs[2 * kBt + j],
            probs[2 * kBt + j],
            probs[2 * kBt + j],
            probs[2 * kBt + j]};
        const v4f p3a = {
            probs[3 * kBt + j],
            probs[3 * kBt + j],
            probs[3 * kBt + j],
            probs[3 * kBt + j]};
        const v4f p4a = {
            probs[4 * kBt + j],
            probs[4 * kBt + j],
            probs[4 * kBt + j],
            probs[4 * kBt + j]};
        const v4f p5a = {
            probs[5 * kBt + j],
            probs[5 * kBt + j],
            probs[5 * kBt + j],
            probs[5 * kBt + j]};
        const v4f p0b = {
            probs[0 * kBt + j + 1],
            probs[0 * kBt + j + 1],
            probs[0 * kBt + j + 1],
            probs[0 * kBt + j + 1]};
        const v4f p1b = {
            probs[1 * kBt + j + 1],
            probs[1 * kBt + j + 1],
            probs[1 * kBt + j + 1],
            probs[1 * kBt + j + 1]};
        const v4f p2b = {
            probs[2 * kBt + j + 1],
            probs[2 * kBt + j + 1],
            probs[2 * kBt + j + 1],
            probs[2 * kBt + j + 1]};
        const v4f p3b = {
            probs[3 * kBt + j + 1],
            probs[3 * kBt + j + 1],
            probs[3 * kBt + j + 1],
            probs[3 * kBt + j + 1]};
        const v4f p4b = {
            probs[4 * kBt + j + 1],
            probs[4 * kBt + j + 1],
            probs[4 * kBt + j + 1],
            probs[4 * kBt + j + 1]};
        const v4f p5b = {
            probs[5 * kBt + j + 1],
            probs[5 * kBt + j + 1],
            probs[5 * kBt + j + 1],
            probs[5 * kBt + j + 1]};
        for (int64_t d = 0; d < D; d += 4) {
          const v4f vv0 = load_u4(vr0 + d);
          const v4f vv1 = load_u4(vr1 + d);
          store_u4(a0 + d, load_u4(a0 + d) + p0a * vv0 + p0b * vv1);
          store_u4(a1 + d, load_u4(a1 + d) + p1a * vv0 + p1b * vv1);
          store_u4(a2 + d, load_u4(a2 + d) + p2a * vv0 + p2b * vv1);
          store_u4(a3 + d, load_u4(a3 + d) + p3a * vv0 + p3b * vv1);
          store_u4(a4 + d, load_u4(a4 + d) + p4a * vv0 + p4b * vv1);
          store_u4(a5 + d, load_u4(a5 + d) + p5a * vv0 + p5b * vv1);
        }
      }
      for (; j < blen; ++j) {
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

void lsx_rope_f32(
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

void lsx_gqa_attention_f32(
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
    float q_stack[256];
    float acc_stack[256];
    std::vector<float> q_heap, acc_heap;
    float* qbuf = q_stack;
    float* acc = acc_stack;
    if (D > 256) {
      q_heap.resize(static_cast<size_t>(D));
      acc_heap.resize(static_cast<size_t>(D));
      qbuf = q_heap.data();
      acc = acc_heap.data();
    }
    const v4f sv = {scale, scale, scale, scale};
    for (int64_t d = 0; d < d4; d += 4)
      store_u4(qbuf + d, load_u4(qr + d) * sv);
    for (int64_t d = d4; d < D; ++d)
      qbuf[d] = qr[d] * scale;
    float m = -std::numeric_limits<float>::infinity();
    float l = 0.0f;
    std::memset(acc, 0, static_cast<size_t>(D) * sizeof(float));
    const int64_t t_end = causal ? std::min<int64_t>(T, offset + s + 1) : T;
    if (t_end > 0) {
      gqa_chunk_f32(qbuf, kb, vb, 1, D, 0, t_end, &m, &l, acc);
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const v4f iv = {inv_l, inv_l, inv_l, inv_l};
    for (int64_t d = 0; d < d4; d += 4)
      store_u4(ob + d, load_u4(acc + d) * iv);
    for (int64_t d = d4; d < D; ++d)
      ob[d] = acc[d] * inv_l;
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

void lsx_gqa_attention_f16kv_f32(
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

} // namespace at::native

#endif // defined(CPU_CAPABILITY_LSX)

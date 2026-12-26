// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// Activation and gating kernels for ATen native CPU LSX: the 13-way act
// dispatcher (contiguous and 2D-strided), SiLU/GELU entry points and the two
// SwiGLU variants.
//
// The chunk sizes (16384 / 4096 / 2048) are tuning constants measured on the
// 2K3000, not defaults: do not "clean them up".
#include <ATen/native/cpu/LoongArchMath.h>
#include <ATen/native/cpu/LoongArchOps.h>
#include <ATen/native/cpu/LoongArchVec.h>

#include <cmath>
#include <cstdint>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(CPU_CAPABILITY_LSX)
namespace at::native {
namespace {

// Unified LSX/OpenMP unary activation templates for contiguous and 2D-strided
// tensors.
struct ActRelu {
  v4f vec(v4f x) const {
    constexpr v4f kZero = {0.f, 0.f, 0.f, 0.f};
    return vselect4((x > kZero) | (x != x), x, kZero);
  }
  float scalar(float x) const {
    return (x != x) ? x : (x > 0.0f ? x : 0.0f);
  }
};

struct ActSilu {
  v4f vec(v4f x) const {
    constexpr v4f kOne = {1.f, 1.f, 1.f, 1.f};
    constexpr v4f kZero = {0.f, 0.f, 0.f, 0.f};
    constexpr v4f kCut = {-88.f, -88.f, -88.f, -88.f};
    const v4f res = x / (kOne + fast_vexp4(-x));
    return vselect4(x != x, x, vselect4(x <= kCut, kZero, res));
  }
  float scalar(float x) const {
    return (x != x) ? x : (x <= -88.0f ? 0.0f : x / (1.0f + std::exp(-x)));
  }
};

struct ActGeluExact {
  v4f vec(v4f x) const {
    constexpr v4f kHalf = {0.5f, 0.5f, 0.5f, 0.5f};
    constexpr v4f kOne = {1.f, 1.f, 1.f, 1.f};
    constexpr v4f kZero = {0.f, 0.f, 0.f, 0.f};
    constexpr v4f kCut = {-14.f, -14.f, -14.f, -14.f};
    constexpr v4f kInvSqrt2 = {
        0.7071067811865475f,
        0.7071067811865475f,
        0.7071067811865475f,
        0.7071067811865475f};
    const v4f res = kHalf * x * (kOne + fast_verf4(x * kInvSqrt2));
    return vselect4(x != x, x, vselect4(x <= kCut, kZero, res));
  }
  float scalar(float x) const {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return (x != x)
        ? x
        : (x <= -14.0f ? 0.0f : 0.5f * x * (1.0f + std::erff(x * kInvSqrt2)));
  }
};

struct ActGeluTanh {
  v4f vec(v4f x) const {
    constexpr v4f kHalf = {0.5f, 0.5f, 0.5f, 0.5f};
    constexpr v4f kOne = {1.f, 1.f, 1.f, 1.f};
    constexpr v4f kZero = {0.f, 0.f, 0.f, 0.f};
    constexpr v4f kCut = {-14.f, -14.f, -14.f, -14.f};
    constexpr v4f kSqrt2OverPi = {
        0.7978845608028654f,
        0.7978845608028654f,
        0.7978845608028654f,
        0.7978845608028654f};
    constexpr v4f kCoeff = {0.044715f, 0.044715f, 0.044715f, 0.044715f};
    const v4f inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
    const v4f res = kHalf * x * (kOne + fast_vtanh4(inner));
    return vselect4(x != x, x, vselect4(x <= kCut, kZero, res));
  }
  float scalar(float x) const {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    if (x != x)
      return x;
    if (x <= -14.0f)
      return 0.0f;
    const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
  }
};

struct ActSigmoid {
  v4f vec(v4f x) const {
    constexpr v4f kOne = {1.f, 1.f, 1.f, 1.f};
    const v4f res = kOne / (kOne + fast_vexp4(-x));
    return vselect4(x != x, x, res);
  }
  float scalar(float x) const {
    return (x != x) ? x : 1.0f / (1.0f + std::exp(-x));
  }
};

struct ActTanh {
  v4f vec(v4f x) const {
    return fast_vtanh4(x);
  }
  float scalar(float x) const {
    return std::tanh(x);
  }
};

struct ActLeakyRelu {
  v4f sv;
  float s;
  explicit ActLeakyRelu(float slope)
      : sv{slope, slope, slope, slope}, s(slope) {}
  v4f vec(v4f x) const {
    constexpr v4f kZero = {0.f, 0.f, 0.f, 0.f};
    return vselect4((x > kZero) | (x != x), x, x * sv);
  }
  float scalar(float x) const {
    return (x != x) ? x : (x > 0.0f ? x : x * s);
  }
};

struct ActHardtanh {
  v4f lov, hiv;
  float lo, hi;
  ActHardtanh(float lo_v, float hi_v)
      : lov{lo_v, lo_v, lo_v, lo_v},
        hiv{hi_v, hi_v, hi_v, hi_v},
        lo(lo_v),
        hi(hi_v) {}
  v4f vec(v4f x) const {
    return vselect4(x > hiv, hiv, vselect4(x < lov, lov, x));
  }
  float scalar(float x) const {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
  }
};

struct ActHardswish {
  v4f vec(v4f x) const {
    constexpr v4f kZero = {0.f, 0.f, 0.f, 0.f};
    constexpr v4f kThree = {3.f, 3.f, 3.f, 3.f};
    constexpr v4f kNegThree = {-3.f, -3.f, -3.f, -3.f};
    constexpr v4f kSix = {6.f, 6.f, 6.f, 6.f};
    const v4f mid = x * (x + kThree) / kSix;
    return vselect4(x <= kNegThree, kZero, vselect4(x >= kThree, x, mid));
  }
  float scalar(float x) const {
    return (x <= -3.0f) ? 0.0f : ((x >= 3.0f) ? x : x * (x + 3.0f) / 6.0f);
  }
};

struct ActHardsigmoid {
  v4f vec(v4f x) const {
    constexpr v4f kZero = {0.f, 0.f, 0.f, 0.f};
    constexpr v4f kThree = {3.f, 3.f, 3.f, 3.f};
    constexpr v4f kSix = {6.f, 6.f, 6.f, 6.f};
    const v4f y = x + kThree;
    const v4f cl = vselect4(y > kSix, kSix, vselect4(y < kZero, kZero, y));
    return cl / kSix;
  }
  float scalar(float x) const {
    if (x != x)
      return x;
    const float y = x + 3.0f;
    return (y <= 0.0f ? 0.0f : (y >= 6.0f ? 6.0f : y)) / 6.0f;
  }
};

struct ActElu {
  v4f sa, is;
  float alpha, scale, input_scale;
  ActElu(float a, float sc, float isc)
      : sa{sc * a, sc * a, sc * a, sc * a},
        is{isc, isc, isc, isc},
        alpha(a),
        scale(sc),
        input_scale(isc) {}
  v4f vec(v4f x) const {
    constexpr v4f kZero = {0.f, 0.f, 0.f, 0.f};
    constexpr v4f kOne = {1.f, 1.f, 1.f, 1.f};
    const v4f scv = {scale, scale, scale, scale};
    const v4f neg = sa * (fast_vexp4(x * is) - kOne);
    return vselect4(x != x, x, vselect4(x > kZero, scv * x, neg));
  }
  float scalar(float x) const {
    if (x != x)
      return x;
    return (x > 0.0f) ? (scale * x)
                      : (scale * alpha * (std::exp(x * input_scale) - 1.0f));
  }
};

struct ActSoftplus {
  v4f bv, tv;
  float beta, threshold;
  ActSoftplus(float b, float thr)
      : bv{b, b, b, b}, tv{thr, thr, thr, thr}, beta(b), threshold(thr) {}
  v4f vec(v4f x) const {
    constexpr v4f kOne = {1.f, 1.f, 1.f, 1.f};
    const v4f bx = x * bv;
    const v4f sp = fast_vlog4(kOne + fast_vexp4(bx)) / bv;
    return vselect4(x != x, x, vselect4(bx > tv, x, sp));
  }
  float scalar(float x) const {
    if (x != x)
      return x;
    const float bx = x * beta;
    return (bx > threshold) ? x : (std::log1p(std::exp(bx)) / beta);
  }
};

struct ActMish {
  v4f vec(v4f x) const {
    constexpr v4f kZero = {0.f, 0.f, 0.f, 0.f};
    constexpr v4f kOne = {1.f, 1.f, 1.f, 1.f};
    constexpr v4f kTwenty = {20.f, 20.f, 20.f, 20.f};
    constexpr v4f kCut = {-88.f, -88.f, -88.f, -88.f};
    const v4f sp = vselect4(x > kTwenty, x, fast_vlog4(kOne + fast_vexp4(x)));
    const v4f res = x * fast_vtanh4(sp);
    return vselect4(x != x, x, vselect4(x <= kCut, kZero, res));
  }
  float scalar(float x) const {
    if (x != x)
      return x;
    if (x <= -88.0f)
      return 0.0f;
    const float sp = (x > 20.0f) ? x : std::log1p(std::exp(x));
    return x * std::tanh(sp);
  }
};

template <typename Fn>
void run_act_contig(
    const Fn& fn,
    const float* __restrict__ xp,
    float* __restrict__ yp,
    int64_t n,
    int64_t omp_min) {
  const int64_t n4 = n & ~3ll;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= omp_min)
#endif
  for (int64_t i = 0; i < n4; i += 4) {
    store_u4(yp + i, fn.vec(load_u4(xp + i)));
  }
  for (int64_t i = n4; i < n; ++i) {
    yp[i] = fn.scalar(xp[i]);
  }
}

template <typename Fn>
void run_act_strided2d(
    const Fn& fn,
    const float* __restrict__ xp,
    float* __restrict__ yp,
    int64_t rows,
    int64_t cols,
    int64_t in_stride,
    int64_t out_stride,
    int64_t omp_min) {
  const int64_t total = rows * cols;
  const int64_t c4 = cols & ~3ll;
  if (rows == 1) {
    run_act_contig(fn, xp, yp, cols, omp_min);
    return;
  }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total >= omp_min)
#endif
  for (int64_t r = 0; r < rows; ++r) {
    const float* xr = xp + r * in_stride;
    float* yr = yp + r * out_stride;
    for (int64_t c = 0; c < c4; c += 4) {
      store_u4(yr + c, fn.vec(load_u4(xr + c)));
    }
    for (int64_t c = c4; c < cols; ++c) {
      yr[c] = fn.scalar(xr[c]);
    }
  }
}

template <typename Runner>
void dispatch_act_fn(int op, float p0, float p1, float p2, Runner&& runner) {
  switch (op) {
    case 0:
      runner(ActRelu{}, 16384);
      break;
    case 1:
      runner(ActSilu{}, 4096);
      break;
    case 2:
      runner(ActGeluExact{}, 2048);
      break;
    case 3:
      runner(ActGeluTanh{}, 2048);
      break;
    case 4:
      runner(ActSigmoid{}, 4096);
      break;
    case 5:
      runner(ActTanh{}, 4096);
      break;
    case 6:
      runner(ActLeakyRelu(p0), 16384);
      break;
    case 7:
      runner(ActHardtanh(p0, p1), 16384);
      break;
    case 8:
      runner(ActHardswish{}, 16384);
      break;
    case 9:
      runner(ActHardsigmoid{}, 16384);
      break;
    case 10:
      runner(ActElu(p0, p1, p2), 4096);
      break;
    case 11:
      runner(ActMish{}, 2048);
      break;
    case 12:
      runner(ActSoftplus(p0, p1), 4096);
      break;
    default:
      break;
  }
}

} // namespace

void lsx_act_f32(
    int op,
    float p0,
    float p1,
    float p2,
    const float* __restrict__ xp,
    float* __restrict__ yp,
    int64_t n) {
  dispatch_act_fn(op, p0, p1, p2, [&](const auto& fn, int64_t omp_min) {
    run_act_contig(fn, xp, yp, n, omp_min);
  });
}

void lsx_act_strided2d_f32(
    int op,
    float p0,
    float p1,
    float p2,
    const float* __restrict__ xp,
    float* __restrict__ yp,
    int64_t rows,
    int64_t cols,
    int64_t in_stride,
    int64_t out_stride) {
  dispatch_act_fn(op, p0, p1, p2, [&](const auto& fn, int64_t omp_min) {
    run_act_strided2d(fn, xp, yp, rows, cols, in_stride, out_stride, omp_min);
  });
}

void lsx_gelu_f32(
    const float* __restrict__ xp,
    float* __restrict__ yp,
    int64_t n,
    int tanh_approx) {
  lsx_act_f32(tanh_approx ? 3 : 2, 0.f, 0.f, 0.f, xp, yp, n);
}

void lsx_swiglu_f32(
    const float* __restrict__ gp,
    const float* __restrict__ up,
    float* __restrict__ yp,
    int64_t n) {
  const int64_t n4 = n & ~3ll;
  const ActSilu silu;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 4096)
#endif
  for (int64_t i = 0; i < n4; i += 4) {
    store_u4(yp + i, silu.vec(load_u4(gp + i)) * load_u4(up + i));
  }
  for (int64_t i = n4; i < n; ++i) {
    yp[i] = silu.scalar(gp[i]) * up[i];
  }
}

void lsx_swiglu_split_f32(
    const float* __restrict__ gu,
    float* __restrict__ yp,
    int64_t rows,
    int64_t inter) {
  const ActSilu silu;
  const int64_t c4 = inter & ~3ll;
  if (rows == 1) {
    const int64_t n_vec = c4 / 4;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (inter >= 4096)
#endif
    for (int64_t vi = 0; vi < n_vec; ++vi) {
      const int64_t c = vi * 4;
      store_u4(yp + c, silu.vec(load_u4(gu + c)) * load_u4(gu + inter + c));
    }
    for (int64_t c = c4; c < inter; ++c) {
      yp[c] = silu.scalar(gu[c]) * gu[inter + c];
    }
    return;
  }
  const int64_t total = rows * inter;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total >= 4096)
#endif
  for (int64_t r = 0; r < rows; ++r) {
    const float* row = gu + r * (2 * inter);
    float* yr = yp + r * inter;
    for (int64_t c = 0; c < c4; c += 4) {
      store_u4(yr + c, silu.vec(load_u4(row + c)) * load_u4(row + inter + c));
    }
    for (int64_t c = c4; c < inter; ++c) {
      yr[c] = silu.scalar(row[c]) * row[inter + c];
    }
  }
}

void lsx_silu_f32(
    const float* __restrict__ xp,
    float* __restrict__ yp,
    int64_t n) {
  lsx_act_f32(1, 0.f, 0.f, 0.f, xp, yp, n);
}

void lsx_gelu_strided2d_f32(
    const float* __restrict__ xp,
    float* __restrict__ yp,
    int64_t rows,
    int64_t cols,
    int64_t row_stride,
    int tanh_approx) {
  lsx_act_strided2d_f32(
      tanh_approx ? 3 : 2, 0.f, 0.f, 0.f, xp, yp, rows, cols, row_stride, cols);
}

} // namespace at::native
#elif defined(CPU_CAPABILITY_LASX)
namespace at::native {
namespace {

inline v8f splat8(float v) {
  return v8f{v, v, v, v, v, v, v, v};
}

struct ActRelu8 {
  v8f vec(v8f x) const {
    const v8f kZero = splat8(0.f);
    return vselect8((x > kZero) | (x != x), x, kZero);
  }
  float scalar(float x) const {
    return (x != x) ? x : (x > 0.0f ? x : 0.0f);
  }
};

struct ActSilu8 {
  v8f vec(v8f x) const {
    const v8f kOne = splat8(1.f);
    const v8f kZero = splat8(0.f);
    const v8f kCut = splat8(-88.f);
    const v8f res = x / (kOne + fast_vexp8(-x));
    return vselect8(x != x, x, vselect8(x <= kCut, kZero, res));
  }
  float scalar(float x) const {
    return (x != x) ? x : (x <= -88.0f ? 0.0f : x / (1.0f + std::exp(-x)));
  }
};

struct ActGeluExact8 {
  v8f vec(v8f x) const {
    const v8f kHalf = splat8(0.5f);
    const v8f kOne = splat8(1.f);
    const v8f kZero = splat8(0.f);
    const v8f kCut = splat8(-14.f);
    const v8f kInvSqrt2 = splat8(0.7071067811865475f);
    const v8f res = kHalf * x * (kOne + fast_verf8(x * kInvSqrt2));
    return vselect8(x != x, x, vselect8(x <= kCut, kZero, res));
  }
  float scalar(float x) const {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return (x != x)
        ? x
        : (x <= -14.0f ? 0.0f : 0.5f * x * (1.0f + std::erff(x * kInvSqrt2)));
  }
};

struct ActGeluTanh8 {
  v8f vec(v8f x) const {
    const v8f kHalf = splat8(0.5f);
    const v8f kOne = splat8(1.f);
    const v8f kZero = splat8(0.f);
    const v8f kCut = splat8(-14.f);
    const v8f kSqrt2OverPi = splat8(0.7978845608028654f);
    const v8f kCoeff = splat8(0.044715f);
    const v8f inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
    const v8f res = kHalf * x * (kOne + fast_vtanh8(inner));
    return vselect8(x != x, x, vselect8(x <= kCut, kZero, res));
  }
  float scalar(float x) const {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    if (x != x)
      return x;
    if (x <= -14.0f)
      return 0.0f;
    const float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
  }
};

struct ActSigmoid8 {
  v8f vec(v8f x) const {
    const v8f kOne = splat8(1.f);
    const v8f res = kOne / (kOne + fast_vexp8(-x));
    return vselect8(x != x, x, res);
  }
  float scalar(float x) const {
    return (x != x) ? x : 1.0f / (1.0f + std::exp(-x));
  }
};

struct ActTanh8 {
  v8f vec(v8f x) const {
    return fast_vtanh8(x);
  }
  float scalar(float x) const {
    return std::tanh(x);
  }
};

struct ActLeakyRelu8 {
  v8f sv;
  float s;
  explicit ActLeakyRelu8(float slope) : sv(splat8(slope)), s(slope) {}
  v8f vec(v8f x) const {
    const v8f kZero = splat8(0.f);
    return vselect8((x > kZero) | (x != x), x, x * sv);
  }
  float scalar(float x) const {
    return (x != x) ? x : (x > 0.0f ? x : x * s);
  }
};

struct ActHardtanh8 {
  v8f lov, hiv;
  float lo, hi;
  ActHardtanh8(float lo_v, float hi_v)
      : lov(splat8(lo_v)), hiv(splat8(hi_v)), lo(lo_v), hi(hi_v) {}
  v8f vec(v8f x) const {
    return vselect8(x > hiv, hiv, vselect8(x < lov, lov, x));
  }
  float scalar(float x) const {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
  }
};

struct ActHardswish8 {
  v8f vec(v8f x) const {
    const v8f kZero = splat8(0.f);
    const v8f kThree = splat8(3.f);
    const v8f kNegThree = splat8(-3.f);
    const v8f kSix = splat8(6.f);
    const v8f mid = x * (x + kThree) / kSix;
    return vselect8(x <= kNegThree, kZero, vselect8(x >= kThree, x, mid));
  }
  float scalar(float x) const {
    return (x <= -3.0f) ? 0.0f : ((x >= 3.0f) ? x : x * (x + 3.0f) / 6.0f);
  }
};

struct ActHardsigmoid8 {
  v8f vec(v8f x) const {
    const v8f kZero = splat8(0.f);
    const v8f kThree = splat8(3.f);
    const v8f kSix = splat8(6.f);
    const v8f y = x + kThree;
    const v8f cl = vselect8(y > kSix, kSix, vselect8(y < kZero, kZero, y));
    return cl / kSix;
  }
  float scalar(float x) const {
    if (x != x)
      return x;
    const float y = x + 3.0f;
    return (y <= 0.0f ? 0.0f : (y >= 6.0f ? 6.0f : y)) / 6.0f;
  }
};

struct ActElu8 {
  v8f sa, is;
  float alpha, scale, input_scale;
  ActElu8(float a, float sc, float isc)
      : sa(splat8(sc * a)),
        is(splat8(isc)),
        alpha(a),
        scale(sc),
        input_scale(isc) {}
  v8f vec(v8f x) const {
    const v8f kZero = splat8(0.f);
    const v8f kOne = splat8(1.f);
    const v8f scv = splat8(scale);
    const v8f neg = sa * (fast_vexp8(x * is) - kOne);
    return vselect8(x != x, x, vselect8(x > kZero, scv * x, neg));
  }
  float scalar(float x) const {
    if (x != x)
      return x;
    return (x > 0.0f) ? (scale * x)
                      : (scale * alpha * (std::exp(x * input_scale) - 1.0f));
  }
};

struct ActSoftplus8 {
  v8f bv, tv;
  float beta, threshold;
  ActSoftplus8(float b, float thr)
      : bv(splat8(b)), tv(splat8(thr)), beta(b), threshold(thr) {}
  v8f vec(v8f x) const {
    const v8f kOne = splat8(1.f);
    const v8f bx = x * bv;
    const v8f sp = fast_vlog8(kOne + fast_vexp8(bx)) / bv;
    return vselect8(x != x, x, vselect8(bx > tv, x, sp));
  }
  float scalar(float x) const {
    if (x != x)
      return x;
    const float bx = x * beta;
    return (bx > threshold) ? x : (std::log1p(std::exp(bx)) / beta);
  }
};

struct ActMish8 {
  v8f vec(v8f x) const {
    const v8f kZero = splat8(0.f);
    const v8f kOne = splat8(1.f);
    const v8f kTwenty = splat8(20.f);
    const v8f kCut = splat8(-88.f);
    const v8f sp = vselect8(x > kTwenty, x, fast_vlog8(kOne + fast_vexp8(x)));
    const v8f res = x * fast_vtanh8(sp);
    return vselect8(x != x, x, vselect8(x <= kCut, kZero, res));
  }
  float scalar(float x) const {
    if (x != x)
      return x;
    if (x <= -88.0f)
      return 0.0f;
    const float sp = (x > 20.0f) ? x : std::log1p(std::exp(x));
    return x * std::tanh(sp);
  }
};

template <typename Fn>
void run_act_contig8(
    const Fn& fn,
    const float* __restrict__ xp,
    float* __restrict__ yp,
    int64_t n,
    int64_t omp_min) {
  const int64_t n8 = n & ~7ll;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= omp_min)
#endif
  for (int64_t i = 0; i < n8; i += 8) {
    store_u8(yp + i, fn.vec(load_u8(xp + i)));
  }
  for (int64_t i = n8; i < n; ++i) {
    yp[i] = fn.scalar(xp[i]);
  }
}

template <typename Fn>
void run_act_strided2d8(
    const Fn& fn,
    const float* __restrict__ xp,
    float* __restrict__ yp,
    int64_t rows,
    int64_t cols,
    int64_t in_stride,
    int64_t out_stride,
    int64_t omp_min) {
  const int64_t total = rows * cols;
  const int64_t c8 = cols & ~7ll;
  if (rows == 1) {
    run_act_contig8(fn, xp, yp, cols, omp_min);
    return;
  }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total >= omp_min)
#endif
  for (int64_t r = 0; r < rows; ++r) {
    const float* xr = xp + r * in_stride;
    float* yr = yp + r * out_stride;
    for (int64_t c = 0; c < c8; c += 8) {
      store_u8(yr + c, fn.vec(load_u8(xr + c)));
    }
    for (int64_t c = c8; c < cols; ++c) {
      yr[c] = fn.scalar(xr[c]);
    }
  }
}

template <typename Runner>
void dispatch_act_fn8(int op, float p0, float p1, float p2, Runner&& runner) {
  switch (op) {
    case 0:
      runner(ActRelu8{}, 16384);
      break;
    case 1:
      runner(ActSilu8{}, 4096);
      break;
    case 2:
      runner(ActGeluExact8{}, 2048);
      break;
    case 3:
      runner(ActGeluTanh8{}, 2048);
      break;
    case 4:
      runner(ActSigmoid8{}, 4096);
      break;
    case 5:
      runner(ActTanh8{}, 4096);
      break;
    case 6:
      runner(ActLeakyRelu8(p0), 16384);
      break;
    case 7:
      runner(ActHardtanh8(p0, p1), 16384);
      break;
    case 8:
      runner(ActHardswish8{}, 16384);
      break;
    case 9:
      runner(ActHardsigmoid8{}, 16384);
      break;
    case 10:
      runner(ActElu8(p0, p1, p2), 4096);
      break;
    case 11:
      runner(ActMish8{}, 2048);
      break;
    case 12:
      runner(ActSoftplus8(p0, p1), 4096);
      break;
    default:
      break;
  }
}

} // namespace

void lasx_act_f32(
    int op,
    float p0,
    float p1,
    float p2,
    const float* __restrict__ xp,
    float* __restrict__ yp,
    int64_t n) {
  dispatch_act_fn8(op, p0, p1, p2, [&](const auto& fn, int64_t omp_min) {
    run_act_contig8(fn, xp, yp, n, omp_min);
  });
}

void lasx_act_strided2d_f32(
    int op,
    float p0,
    float p1,
    float p2,
    const float* __restrict__ xp,
    float* __restrict__ yp,
    int64_t rows,
    int64_t cols,
    int64_t in_stride,
    int64_t out_stride) {
  dispatch_act_fn8(op, p0, p1, p2, [&](const auto& fn, int64_t omp_min) {
    run_act_strided2d8(fn, xp, yp, rows, cols, in_stride, out_stride, omp_min);
  });
}

void lasx_gelu_f32(
    const float* __restrict__ xp,
    float* __restrict__ yp,
    int64_t n,
    int tanh_approx) {
  lasx_act_f32(tanh_approx ? 3 : 2, 0.f, 0.f, 0.f, xp, yp, n);
}

void lasx_swiglu_f32(
    const float* __restrict__ gp,
    const float* __restrict__ up,
    float* __restrict__ yp,
    int64_t n) {
  const int64_t n8 = n & ~7ll;
  const ActSilu8 silu;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 4096)
#endif
  for (int64_t i = 0; i < n8; i += 8) {
    store_u8(yp + i, silu.vec(load_u8(gp + i)) * load_u8(up + i));
  }
  for (int64_t i = n8; i < n; ++i) {
    yp[i] = silu.scalar(gp[i]) * up[i];
  }
}

void lasx_swiglu_split_f32(
    const float* __restrict__ gu,
    float* __restrict__ yp,
    int64_t rows,
    int64_t inter) {
  const ActSilu8 silu;
  const int64_t c8 = inter & ~7ll;
  if (rows == 1) {
    const int64_t n_vec = c8 / 8;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (inter >= 4096)
#endif
    for (int64_t vi = 0; vi < n_vec; ++vi) {
      const int64_t c = vi * 8;
      store_u8(yp + c, silu.vec(load_u8(gu + c)) * load_u8(gu + inter + c));
    }
    for (int64_t c = c8; c < inter; ++c) {
      yp[c] = silu.scalar(gu[c]) * gu[inter + c];
    }
    return;
  }
  const int64_t total = rows * inter;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (total >= 4096)
#endif
  for (int64_t r = 0; r < rows; ++r) {
    const float* row = gu + r * (2 * inter);
    float* yr = yp + r * inter;
    for (int64_t c = 0; c < c8; c += 8) {
      store_u8(yr + c, silu.vec(load_u8(row + c)) * load_u8(row + inter + c));
    }
    for (int64_t c = c8; c < inter; ++c) {
      yr[c] = silu.scalar(row[c]) * row[inter + c];
    }
  }
}

void lasx_silu_f32(
    const float* __restrict__ xp,
    float* __restrict__ yp,
    int64_t n) {
  lasx_act_f32(1, 0.f, 0.f, 0.f, xp, yp, n);
}

void lasx_gelu_strided2d_f32(
    const float* __restrict__ xp,
    float* __restrict__ yp,
    int64_t rows,
    int64_t cols,
    int64_t row_stride,
    int tanh_approx) {
  lasx_act_strided2d_f32(
      tanh_approx ? 3 : 2, 0.f, 0.f, 0.f, xp, yp, rows, cols, row_stride, cols);
}

} // namespace at::native
#endif // defined(CPU_CAPABILITY_LSX) || defined(CPU_CAPABILITY_LASX)

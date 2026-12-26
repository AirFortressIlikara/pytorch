// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
//
// Vector transcendental approximations (exp, tanh, erf, log) used by host
// activation, gating and attention kernels. Polynomial constants and
// clamp/inf handling are unchanged from the original implementation.
#ifndef ATEN_NATIVE_CPU_LOONGARCH_MATH_H
#define ATEN_NATIVE_CPU_LOONGARCH_MATH_H

#include "LoongArchVec.h"

#if defined(CPU_CAPABILITY_LSX)
#include <lsxintrin.h>
#include <cmath>
#include <cstdint>

namespace at::native {

inline v4f fast_vexp4(v4f x) {
  constexpr v4f kMax = {88.37626266f, 88.37626266f, 88.37626266f, 88.37626266f};
  constexpr v4f kMin = {
      -87.33654475f, -87.33654475f, -87.33654475f, -87.33654475f};
  constexpr v4f kLog2e = {
      1.44269504089f, 1.44269504089f, 1.44269504089f, 1.44269504089f};
  constexpr v4f kLn2Hi = {
      0.693359375f, 0.693359375f, 0.693359375f, 0.693359375f};
  constexpr v4f kLn2Lo = {
      -2.12194440e-4f, -2.12194440e-4f, -2.12194440e-4f, -2.12194440e-4f};
  constexpr v4f kC6 = {
      1.3888889e-3f, 1.3888889e-3f, 1.3888889e-3f, 1.3888889e-3f};
  constexpr v4f kC5 = {
      8.3333338e-3f, 8.3333338e-3f, 8.3333338e-3f, 8.3333338e-3f};
  constexpr v4f kC4 = {
      4.1666668e-2f, 4.1666668e-2f, 4.1666668e-2f, 4.1666668e-2f};
  constexpr v4f kC3 = {0.16666667f, 0.16666667f, 0.16666667f, 0.16666667f};
  constexpr v4f kC2 = {0.5f, 0.5f, 0.5f, 0.5f};
  constexpr v4f kOne = {1.0f, 1.0f, 1.0f, 1.0f};
  constexpr v4i kBias = {127, 127, 127, 127};
  const v4i keep = (x > kMin);
  const v4f xc = reinterpret_cast<v4f>(__lsx_vfmax_s(
      reinterpret_cast<__m128>(kMin),
      __lsx_vfmin_s(
          reinterpret_cast<__m128>(kMax), reinterpret_cast<__m128>(x))));
  const v4f fx = reinterpret_cast<v4f>(
      __lsx_vfrintrne_s(reinterpret_cast<__m128>(xc * kLog2e)));
  const v4f r = (xc - fx * kLn2Hi) - fx * kLn2Lo;
  const v4f poly =
      ((((kC6 * r + kC5) * r + kC4) * r + kC3) * r + kC2) * (r * r) + r + kOne;
  const v4i n =
      reinterpret_cast<v4i>(__lsx_vftint_w_s(reinterpret_cast<__m128>(fx)));
  const v4i pow2i = reinterpret_cast<v4i>(
      __lsx_vslli_w(reinterpret_cast<__m128i>(n + kBias), 23));
  const v4f res = poly * reinterpret_cast<v4f>(pow2i);
  return reinterpret_cast<v4f>(reinterpret_cast<v4i>(res) & keep);
}

inline v4f vselect4(v4i mask, v4f t, v4f f) {
  return reinterpret_cast<v4f>(
      (mask & reinterpret_cast<v4i>(t)) | ((~mask) & reinterpret_cast<v4i>(f)));
}

inline v4f vabs4(v4f x) {
  constexpr v4i kAbsMask = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
  return reinterpret_cast<v4f>(reinterpret_cast<v4i>(x) & kAbsMask);
}

inline v4f vcopysign4(v4f mag, v4f sgn) {
  constexpr v4i kSignMask = {
      int32_t(0x80000000u),
      int32_t(0x80000000u),
      int32_t(0x80000000u),
      int32_t(0x80000000u)};
  return reinterpret_cast<v4f>(
      (reinterpret_cast<v4i>(sgn) & kSignMask) |
      (reinterpret_cast<v4i>(mag) & (~kSignMask)));
}

inline v4f fast_vtanh4(v4f x) {
  constexpr v4f kOne = {1.0f, 1.0f, 1.0f, 1.0f};
  constexpr v4f kTwo = {2.0f, 2.0f, 2.0f, 2.0f};
  constexpr v4f kCut = {0.75f, 0.75f, 0.75f, 0.75f};
  constexpr v4f kP1 = {105.0f, 105.0f, 105.0f, 105.0f};
  constexpr v4f kP0 = {945.0f, 945.0f, 945.0f, 945.0f};
  constexpr v4f kQ2 = {15.0f, 15.0f, 15.0f, 15.0f};
  constexpr v4f kQ1 = {420.0f, 420.0f, 420.0f, 420.0f};
  const v4f ax = vabs4(x);
  const v4f x2 = ax * ax;
  const v4f pade =
      (ax * ((x2 + kP1) * x2 + kP0)) / ((kQ2 * x2 + kQ1) * x2 + kP0);
  const v4f e = fast_vexp4((-kTwo) * ax);
  const v4f exp_form = (kOne - e) / (kOne + e);
  const v4f res = vselect4(ax < kCut, pade, exp_form);
  return vselect4(x != x, x, vcopysign4(res, x));
}

inline v4f fast_verf4(v4f x) {
  constexpr v4f kOne = {1.0f, 1.0f, 1.0f, 1.0f};
  constexpr v4f kP = {0.3275911f, 0.3275911f, 0.3275911f, 0.3275911f};
  constexpr v4f kA5 = {1.061405429f, 1.061405429f, 1.061405429f, 1.061405429f};
  constexpr v4f kA4 = {
      -1.453152027f, -1.453152027f, -1.453152027f, -1.453152027f};
  constexpr v4f kA3 = {1.421413741f, 1.421413741f, 1.421413741f, 1.421413741f};
  constexpr v4f kA2 = {
      -0.284496736f, -0.284496736f, -0.284496736f, -0.284496736f};
  constexpr v4f kA1 = {0.254829592f, 0.254829592f, 0.254829592f, 0.254829592f};
  const v4f z = vabs4(x);
  const v4f t = kOne / (kOne + kP * z);
  const v4f poly = ((((kA5 * t + kA4) * t + kA3) * t + kA2) * t + kA1) * t;
  const v4f res = kOne - poly * fast_vexp4((-z) * z);
  return vselect4(x != x, x, vcopysign4(res, x));
}

inline v4f fast_vlog4(v4f x) {
  // Valid for positive finite floats >= 1.0f (used for log1p(exp(u))).
  constexpr v4i kBias = {127, 127, 127, 127};
  constexpr v4i kMantMask = {0x007fffff, 0x007fffff, 0x007fffff, 0x007fffff};
  constexpr v4i kOneBits = {0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000};
  constexpr v4i kOneI = {1, 1, 1, 1};
  constexpr v4f kSqrt2 = {
      1.41421356237f, 1.41421356237f, 1.41421356237f, 1.41421356237f};
  constexpr v4f kHalf = {0.5f, 0.5f, 0.5f, 0.5f};
  constexpr v4f kOne = {1.0f, 1.0f, 1.0f, 1.0f};
  constexpr v4f kTwo = {2.0f, 2.0f, 2.0f, 2.0f};
  constexpr v4f kLn2 = {
      0.69314718056f, 0.69314718056f, 0.69314718056f, 0.69314718056f};
  constexpr v4f kL9 = {1.0f / 9.0f, 1.0f / 9.0f, 1.0f / 9.0f, 1.0f / 9.0f};
  constexpr v4f kL7 = {1.0f / 7.0f, 1.0f / 7.0f, 1.0f / 7.0f, 1.0f / 7.0f};
  constexpr v4f kL5 = {1.0f / 5.0f, 1.0f / 5.0f, 1.0f / 5.0f, 1.0f / 5.0f};
  constexpr v4f kL3 = {1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f};
  const v4i xi = reinterpret_cast<v4i>(x);
  const v4i e0 = (xi >> 23) - kBias;
  const v4f m0 = reinterpret_cast<v4f>((xi & kMantMask) | kOneBits);
  const v4i adj = (m0 > kSqrt2);
  const v4f m = vselect4(adj, m0 * kHalf, m0);
  const v4i e = e0 + (adj & kOneI);
  const v4f f = m - kOne;
  const v4f u = f / (kTwo + f);
  const v4f u2 = u * u;
  const v4f poly = (((kL9 * u2 + kL7) * u2 + kL5) * u2 + kL3) * u2 + kOne;
  const v4f ln_m = kTwo * u * poly;
  const v4f ef =
      reinterpret_cast<v4f>(__lsx_vffint_s_w(reinterpret_cast<__m128i>(e)));
  return ef * kLn2 + ln_m;
}

} // namespace at::native
#endif // defined(CPU_CAPABILITY_LSX)

#if defined(CPU_CAPABILITY_LASX)
#include <lasxintrin.h>
#include <cmath>
#include <cstdint>

namespace at::native {

inline v8f fast_vexp8(v8f x) {
  constexpr v8f kMax = {
      88.37626266f,
      88.37626266f,
      88.37626266f,
      88.37626266f,
      88.37626266f,
      88.37626266f,
      88.37626266f,
      88.37626266f};
  constexpr v8f kMin = {
      -87.33654475f,
      -87.33654475f,
      -87.33654475f,
      -87.33654475f,
      -87.33654475f,
      -87.33654475f,
      -87.33654475f,
      -87.33654475f};
  constexpr v8f kLog2e = {
      1.44269504089f,
      1.44269504089f,
      1.44269504089f,
      1.44269504089f,
      1.44269504089f,
      1.44269504089f,
      1.44269504089f,
      1.44269504089f};
  constexpr v8f kLn2Hi = {
      0.693359375f,
      0.693359375f,
      0.693359375f,
      0.693359375f,
      0.693359375f,
      0.693359375f,
      0.693359375f,
      0.693359375f};
  constexpr v8f kLn2Lo = {
      -2.12194440e-4f,
      -2.12194440e-4f,
      -2.12194440e-4f,
      -2.12194440e-4f,
      -2.12194440e-4f,
      -2.12194440e-4f,
      -2.12194440e-4f,
      -2.12194440e-4f};
  constexpr v8f kC6 = {
      1.3888889e-3f,
      1.3888889e-3f,
      1.3888889e-3f,
      1.3888889e-3f,
      1.3888889e-3f,
      1.3888889e-3f,
      1.3888889e-3f,
      1.3888889e-3f};
  constexpr v8f kC5 = {
      8.3333338e-3f,
      8.3333338e-3f,
      8.3333338e-3f,
      8.3333338e-3f,
      8.3333338e-3f,
      8.3333338e-3f,
      8.3333338e-3f,
      8.3333338e-3f};
  constexpr v8f kC4 = {
      4.1666668e-2f,
      4.1666668e-2f,
      4.1666668e-2f,
      4.1666668e-2f,
      4.1666668e-2f,
      4.1666668e-2f,
      4.1666668e-2f,
      4.1666668e-2f};
  constexpr v8f kC3 = {
      0.16666667f,
      0.16666667f,
      0.16666667f,
      0.16666667f,
      0.16666667f,
      0.16666667f,
      0.16666667f,
      0.16666667f};
  constexpr v8f kC2 = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
  constexpr v8f kOne = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  constexpr v8i kBias = {127, 127, 127, 127, 127, 127, 127, 127};
  const v8i keep = (x > kMin);
  const v8f xc = reinterpret_cast<v8f>(__lasx_xvfmax_s(
      reinterpret_cast<__m256>(kMin),
      __lasx_xvfmin_s(
          reinterpret_cast<__m256>(kMax), reinterpret_cast<__m256>(x))));
  const v8f fx = reinterpret_cast<v8f>(
      __lasx_xvfrintrne_s(reinterpret_cast<__m256>(xc * kLog2e)));
  const v8f r = (xc - fx * kLn2Hi) - fx * kLn2Lo;
  const v8f poly =
      ((((kC6 * r + kC5) * r + kC4) * r + kC3) * r + kC2) * (r * r) + r + kOne;
  const v8i n =
      reinterpret_cast<v8i>(__lasx_xvftint_w_s(reinterpret_cast<__m256>(fx)));
  const v8i pow2i = reinterpret_cast<v8i>(
      __lasx_xvslli_w(reinterpret_cast<__m256i>(n + kBias), 23));
  const v8f res = poly * reinterpret_cast<v8f>(pow2i);
  return reinterpret_cast<v8f>(reinterpret_cast<v8i>(res) & keep);
}

inline v8f vselect8(v8i mask, v8f t, v8f f) {
  return reinterpret_cast<v8f>(
      (mask & reinterpret_cast<v8i>(t)) | ((~mask) & reinterpret_cast<v8i>(f)));
}

inline v8f vabs8(v8f x) {
  constexpr v8i kAbsMask = {
      0x7fffffff,
      0x7fffffff,
      0x7fffffff,
      0x7fffffff,
      0x7fffffff,
      0x7fffffff,
      0x7fffffff,
      0x7fffffff};
  return reinterpret_cast<v8f>(reinterpret_cast<v8i>(x) & kAbsMask);
}

inline v8f vcopysign8(v8f mag, v8f sgn) {
  constexpr v8i kSignMask = {
      int32_t(0x80000000u),
      int32_t(0x80000000u),
      int32_t(0x80000000u),
      int32_t(0x80000000u),
      int32_t(0x80000000u),
      int32_t(0x80000000u),
      int32_t(0x80000000u),
      int32_t(0x80000000u)};
  return reinterpret_cast<v8f>(
      (reinterpret_cast<v8i>(sgn) & kSignMask) |
      (reinterpret_cast<v8i>(mag) & (~kSignMask)));
}

inline v8f fast_vtanh8(v8f x) {
  constexpr v8f kOne = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  constexpr v8f kTwo = {2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f};
  constexpr v8f kCut = {0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f};
  constexpr v8f kP1 = {
      105.0f, 105.0f, 105.0f, 105.0f, 105.0f, 105.0f, 105.0f, 105.0f};
  constexpr v8f kP0 = {
      945.0f, 945.0f, 945.0f, 945.0f, 945.0f, 945.0f, 945.0f, 945.0f};
  constexpr v8f kQ2 = {15.0f, 15.0f, 15.0f, 15.0f, 15.0f, 15.0f, 15.0f, 15.0f};
  constexpr v8f kQ1 = {
      420.0f, 420.0f, 420.0f, 420.0f, 420.0f, 420.0f, 420.0f, 420.0f};
  const v8f ax = vabs8(x);
  const v8f x2 = ax * ax;
  const v8f pade =
      (ax * ((x2 + kP1) * x2 + kP0)) / ((kQ2 * x2 + kQ1) * x2 + kP0);
  const v8f e = fast_vexp8((-kTwo) * ax);
  const v8f exp_form = (kOne - e) / (kOne + e);
  const v8f res = vselect8(ax < kCut, pade, exp_form);
  return vselect8(x != x, x, vcopysign8(res, x));
}

inline v8f fast_verf8(v8f x) {
  constexpr v8f kOne = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  constexpr v8f kP = {
      0.3275911f,
      0.3275911f,
      0.3275911f,
      0.3275911f,
      0.3275911f,
      0.3275911f,
      0.3275911f,
      0.3275911f};
  constexpr v8f kA5 = {
      1.061405429f,
      1.061405429f,
      1.061405429f,
      1.061405429f,
      1.061405429f,
      1.061405429f,
      1.061405429f,
      1.061405429f};
  constexpr v8f kA4 = {
      -1.453152027f,
      -1.453152027f,
      -1.453152027f,
      -1.453152027f,
      -1.453152027f,
      -1.453152027f,
      -1.453152027f,
      -1.453152027f};
  constexpr v8f kA3 = {
      1.421413741f,
      1.421413741f,
      1.421413741f,
      1.421413741f,
      1.421413741f,
      1.421413741f,
      1.421413741f,
      1.421413741f};
  constexpr v8f kA2 = {
      -0.284496736f,
      -0.284496736f,
      -0.284496736f,
      -0.284496736f,
      -0.284496736f,
      -0.284496736f,
      -0.284496736f,
      -0.284496736f};
  constexpr v8f kA1 = {
      0.254829592f,
      0.254829592f,
      0.254829592f,
      0.254829592f,
      0.254829592f,
      0.254829592f,
      0.254829592f,
      0.254829592f};
  const v8f z = vabs8(x);
  const v8f t = kOne / (kOne + kP * z);
  const v8f poly = ((((kA5 * t + kA4) * t + kA3) * t + kA2) * t + kA1) * t;
  const v8f res = kOne - poly * fast_vexp8((-z) * z);
  return vselect8(x != x, x, vcopysign8(res, x));
}

inline v8f fast_vlog8(v8f x) {
  // Valid for positive finite floats >= 1.0f (used for log1p(exp(u))).
  constexpr v8i kBias = {127, 127, 127, 127, 127, 127, 127, 127};
  constexpr v8i kMantMask = {
      0x007fffff,
      0x007fffff,
      0x007fffff,
      0x007fffff,
      0x007fffff,
      0x007fffff,
      0x007fffff,
      0x007fffff};
  constexpr v8i kOneBits = {
      0x3f800000,
      0x3f800000,
      0x3f800000,
      0x3f800000,
      0x3f800000,
      0x3f800000,
      0x3f800000,
      0x3f800000};
  constexpr v8i kOneI = {1, 1, 1, 1, 1, 1, 1, 1};
  constexpr v8f kSqrt2 = {
      1.41421356237f,
      1.41421356237f,
      1.41421356237f,
      1.41421356237f,
      1.41421356237f,
      1.41421356237f,
      1.41421356237f,
      1.41421356237f};
  constexpr v8f kHalf = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
  constexpr v8f kOne = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  constexpr v8f kTwo = {2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f};
  constexpr v8f kLn2 = {
      0.69314718056f,
      0.69314718056f,
      0.69314718056f,
      0.69314718056f,
      0.69314718056f,
      0.69314718056f,
      0.69314718056f,
      0.69314718056f};
  constexpr v8f kL9 = {
      1.0f / 9.0f,
      1.0f / 9.0f,
      1.0f / 9.0f,
      1.0f / 9.0f,
      1.0f / 9.0f,
      1.0f / 9.0f,
      1.0f / 9.0f,
      1.0f / 9.0f};
  constexpr v8f kL7 = {
      1.0f / 7.0f,
      1.0f / 7.0f,
      1.0f / 7.0f,
      1.0f / 7.0f,
      1.0f / 7.0f,
      1.0f / 7.0f,
      1.0f / 7.0f,
      1.0f / 7.0f};
  constexpr v8f kL5 = {
      1.0f / 5.0f,
      1.0f / 5.0f,
      1.0f / 5.0f,
      1.0f / 5.0f,
      1.0f / 5.0f,
      1.0f / 5.0f,
      1.0f / 5.0f,
      1.0f / 5.0f};
  constexpr v8f kL3 = {
      1.0f / 3.0f,
      1.0f / 3.0f,
      1.0f / 3.0f,
      1.0f / 3.0f,
      1.0f / 3.0f,
      1.0f / 3.0f,
      1.0f / 3.0f,
      1.0f / 3.0f};
  const v8i xi = reinterpret_cast<v8i>(x);
  const v8i e0 = (xi >> 23) - kBias;
  const v8f m0 = reinterpret_cast<v8f>((xi & kMantMask) | kOneBits);
  const v8i adj = (m0 > kSqrt2);
  const v8f m = vselect8(adj, m0 * kHalf, m0);
  const v8i e = e0 + (adj & kOneI);
  const v8f f = m - kOne;
  const v8f u = f / (kTwo + f);
  const v8f u2 = u * u;
  const v8f poly = (((kL9 * u2 + kL7) * u2 + kL5) * u2 + kL3) * u2 + kOne;
  const v8f ln_m = kTwo * u * poly;
  const v8f ef =
      reinterpret_cast<v8f>(__lasx_xvffint_s_w(reinterpret_cast<__m256i>(e)));
  return ef * kLn2 + ln_m;
}

} // namespace at::native
#endif // defined(CPU_CAPABILITY_LASX)

#endif // ATEN_NATIVE_CPU_LOONGARCH_MATH_H

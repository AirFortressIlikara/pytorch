#pragma once

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/intrinsics.h>
#include <ATen/cpu/vec/vec128/lsx/vec128_double_lsx.h>
#include <ATen/cpu/vec/vec_base.h>
#include <c10/util/irange.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

C10_DIAGNOSTIC_PUSH_AND_IGNORED_IF_DEFINED("-Wswitch-default")

// Stage 1 of the LoongArch LSX port (design doc sec 4.1 item 6): there is no
// LoongArch SLEEF build yet, so every SLEEF-compatible elementwise helper
// below takes the non-SLEEF branch and evaluates std:: math lane by lane
// through map()/map2().  The losing USE_SLEEF argument is never expanded, so
// the Sleef_* identifiers do not have to exist.  #ifndef keeps a later SLEEF
// build from redefining the macro.
#ifndef USE_SLEEF
#define USE_SLEEF(sleef_code, non_sleef_code) non_sleef_code
#endif

#if defined(CPU_CAPABILITY_LSX)

namespace at::vec {
// See Note [CPU_CAPABILITY namespace]
inline namespace CPU_CAPABILITY {

// LSX has one 128-bit register: 4 lanes of float.  GCC's vector operators on
// it lower to vfadd.s / vfsub.s / vfmul.s / vfdiv.s / vfcmp.*, so it is also
// the internal representation of Vectorized<float>.
using vec_t = __m128;

inline vec_t lsx_splat(float val) {
  return vec_t{val, val, val, val};
}

// vbitsel.v returns mask ? b : a, which is also the order blendv() uses.
inline vec_t lsx_bitsel(vec_t a, vec_t b, __m128i mask) {
  return (vec_t)__lsx_vbitsel_v((__m128i)a, (__m128i)b, mask);
}

inline __m128i lsx_mask_from_bits(const uint32_t (&bits)[4]) {
  __m128i mask;
  std::memcpy(&mask, bits, sizeof(mask));
  return mask;
}

// Clear the sign bit; abs() and the |x| test in vexpq_f32_u20() need it.
inline vec_t lsx_clear_sign(vec_t v) {
  return (vec_t)__lsx_vbitclri_w((__m128i)v, 31);
}

// LSX vector loads require 16-byte alignment, so loadu()/store() check the
// pointer before taking the vld/vst fast path.
inline bool lsx_is_aligned(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15) == 0;
}

template <>
struct is_vec_specialized_for<float> : std::bool_constant<true> {};

template <>
class Vectorized<float> {
 private:
  vec_t values;

 public:
  using value_type = float;
  using size_type = int;
  static constexpr size_type size() {
    return 4;
  }
  Vectorized() {
    values = (vec_t)__lsx_vldi(0);
  }
  Vectorized(vec_t v) : values(v) {}
  Vectorized(float val) : values(lsx_splat(val)) {}
  Vectorized(float val0, float val1, float val2, float val3)
      : values{val0, val1, val2, val3} {}
  Vectorized(float (&arr)[4]) : Vectorized(arr[0], arr[1], arr[2], arr[3]) {}
  operator vec_t() const {
    return values;
  }
  template <int64_t mask>
  static Vectorized<float> blend(
      const Vectorized<float>& a,
      const Vectorized<float>& b) {
    // Bit i of the compile-time mask selects lane i of b over a.
    constexpr uint32_t bits[4] = {
        (mask & 0x01) ? 0xFFFFFFFFu : 0u,
        (mask & 0x02) ? 0xFFFFFFFFu : 0u,
        (mask & 0x04) ? 0xFFFFFFFFu : 0u,
        (mask & 0x08) ? 0xFFFFFFFFu : 0u};
    return Vectorized<float>(
        lsx_bitsel(a.values, b.values, lsx_mask_from_bits(bits)));
  }
  static Vectorized<float> blendv(
      const Vectorized<float>& a,
      const Vectorized<float>& b,
      const Vectorized<float>& mask) {
    // NB: each mask lane must be all-ones or all-zeros, as with NEON's vbslq;
    // the vector predicates produced by vec_base satisfy that.
    return Vectorized<float>(
        lsx_bitsel(a.values, b.values, (__m128i)mask.values));
  }
  template <typename step_t>
  static Vectorized<float> arange(
      float base = 0.f,
      step_t step = static_cast<step_t>(1)) {
    const Vectorized<float> base_vec(base);
    const Vectorized<float> step_vec(step);
    const Vectorized<float> step_sizes(0, 1, 2, 3);
    return fmadd(step_sizes, step_vec, base_vec);
  }
  static Vectorized<float> set(
      const Vectorized<float>& a,
      const Vectorized<float>& b,
      int64_t count = size()) {
    switch (count) {
      case 0:
        return a;
      case 1: {
        constexpr uint32_t bits[4] = {0xFFFFFFFFu, 0u, 0u, 0u};
        return Vectorized<float>(
            lsx_bitsel(a.values, b.values, lsx_mask_from_bits(bits)));
      }
      case 2: {
        constexpr uint32_t bits[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0u, 0u};
        return Vectorized<float>(
            lsx_bitsel(a.values, b.values, lsx_mask_from_bits(bits)));
      }
      case 3: {
        constexpr uint32_t bits[4] = {
            0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u};
        return Vectorized<float>(
            lsx_bitsel(a.values, b.values, lsx_mask_from_bits(bits)));
      }
    }
    return b;
  }
  static Vectorized<float> loadu(const void* ptr, int64_t count = size()) {
    // LSX has no unaligned vector load, so only the aligned full-width case can
    // use vld; partial or unaligned loads stage through an aligned buffer.
    // Keeping the fast path branch-free would need an alignment guarantee the
    // callers do not give, but the branch always resolves the same way in a
    // contiguous loop and costs far less than the staging copy did (measured:
    // 17 instructions per 4 lanes before, 6 after).
    if (count == size() && lsx_is_aligned(ptr)) {
      Vectorized<float> vec;
      vec.values = (vec_t)__lsx_vld(ptr, 0);
      return vec;
    }
    const int64_t n = std::clamp<int64_t>(count, 0, size());
    __at_align__ float tmp[size()] = {};
    std::memcpy(tmp, ptr, n * sizeof(float));
    Vectorized<float> vec;
    vec.values = (vec_t)__lsx_vld(tmp, 0);
    return vec;
  }
  void store(void* ptr, int64_t count = size()) const {
    if (count == size() && lsx_is_aligned(ptr)) {
      __lsx_vst((__m128i)values, ptr, 0);
      return;
    }
    const int64_t n = std::clamp<int64_t>(count, 0, size());
    __at_align__ float tmp[size()];
    __lsx_vst((__m128i)values, tmp, 0);
    std::memcpy(ptr, tmp, n * sizeof(float));
  }
  // Very slow implementation of indexing.
  // Only required because vec256_qint refers to this.
  float operator[](int idx) const {
    __at_align__ float tmp[size()];
    store(tmp);
    return tmp[idx];
  }
  float operator[](int idx) {
    __at_align__ float tmp[size()];
    store(tmp);
    return tmp[idx];
  }
  int zero_mask() const {
    // One bit per lane, set when the lane is +0.0 or -0.0.
    const vec_t zero = lsx_splat(0.0f);
    __m128i is_zero = (__m128i)(values == zero);
    __at_align__ int32_t bits[size()];
    std::memcpy(bits, &is_zero, sizeof(bits));
    return (bits[0] & 1) | ((bits[1] & 1) << 1) | ((bits[2] & 1) << 2) |
        ((bits[3] & 1) << 3);
  }
  float reduce_max() const {
    // Same fold as the generic vec_base template: the accumulator keeps a NaN,
    // and a NaN in the next lane wins because no comparison against it holds.
    __at_align__ float tmp[size()];
    store(tmp);
    float max_val = tmp[0];
    for (const auto i : c10::irange(1, size())) {
      max_val = (_isnan(max_val) || max_val > tmp[i]) ? max_val : tmp[i];
    }
    return max_val;
  }
  Vectorized<float> isnan() const {
    // NaN compares not-equal to itself, so this is a per-lane 0 / all-ones.
    return Vectorized<float>((vec_t)(values != values));
  }
  bool has_inf_nan() const {
    __at_align__ float tmp[size()];
    store(tmp);
    for (const auto i : c10::irange(size())) {
      if (_isnan(tmp[i]) || _isinf(tmp[i])) {
        return true;
      }
    }
    return false;
  }
  Vectorized<float> map(float (*const f)(float)) const {
    __at_align__ float tmp[size()];
    store(tmp);
    for (const auto i : c10::irange(size())) {
      tmp[i] = f(tmp[i]);
    }
    return loadu(tmp);
  }
  Vectorized<float> map2(
      const Vectorized<float>& second,
      float (*const f)(float, float)) const {
    __at_align__ float tmp[size()];
    __at_align__ float tmp_second[size()];
    store(tmp);
    second.store(tmp_second);
    for (const auto i : c10::irange(size())) {
      tmp[i] = f(tmp[i], tmp_second[i]);
    }
    return loadu(tmp);
  }
  Vectorized<float> abs() const {
    return Vectorized<float>(lsx_clear_sign(values));
  }
  Vectorized<float> angle() const {
    auto zero = Vectorized<float>(0);
    auto pi = Vectorized<float>(c10::pi<float>);
    auto tmp = blendv(zero, pi, *this < zero);
    return blendv(tmp, *this, isnan());
  }
  Vectorized<float> real() const {
    return *this;
  }
  Vectorized<float> imag() const {
    return Vectorized<float>(0.f);
  }
  Vectorized<float> conj() const {
    return *this;
  }
#define DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(      \
    name, sleef_name)                                                        \
  Vectorized<float> name() const {                                           \
    return USE_SLEEF(Vectorized<float>(sleef_name(values)), map(std::name)); \
  }

#define DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(name)      \
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME( \
      name, Sleef_##name##f4_u10)

  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(acos)
  // The scalar libm keeps precision that a float-intermediate polynomial
  // would lose above 2^7, so acosh/sinh/cosh stay on the libm path in the
  // NEON port too.
  Vectorized<float> acosh() const {
    return map(std::acosh);
  }
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(asin)
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(asinh)
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(atan)
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(atanh)

#define DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME( \
    name, sleef_name)                                                    \
  Vectorized<float> name(const Vectorized<float>& arg) const {           \
    return USE_SLEEF(                                                    \
        Vectorized<float>(sleef_name(values, arg.values)),               \
        map2(arg, std::name));                                           \
  }

#define DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC(name)      \
  DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME( \
      name, Sleef_##name##f4_u10)

  DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC(atan2)
  DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(
      copysign,
      Sleef_copysignf4)
  Vectorized<float> erf() const;
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(
      erfc,
      Sleef_erfcf4_u15)
  Vectorized<float> erfinv() const {
    return map(calc_erfinv);
  }
  // exp() and every kernel written in terms of it (sigmoid, silu, softmax,
  // gelu's tanh form, ...) go through the vector polynomial below instead of
  // the scalar libm map.  It is the Arm Optimized Routines 5-term version, 2
  // ULP; the |x| > 87.3 and NaN lanes fall back to std::exp inside it.  The old
  // map(std::exp) path measured 0.67x the scalar capability because it staged
  // the vector through the stack and called libm four times.
  Vectorized<float> exp() const {
    return vexpq_f32_u20();
  }
  Vectorized<float> exp2() const {
    return vexp2q_f32();
  }
  Vectorized<float> expm1() const {
    return vexpm1q_f32();
  }
  inline Vectorized<float> vexp2q_f32() const {
    const vec_t special_bound = lsx_splat(125.0f);
    const __m128i special = (__m128i)((lsx_clear_sign(values) > special_bound) |
                                      (values != values));
    __at_align__ int32_t any_special[4];
    std::memcpy(any_special, &special, sizeof(any_special));
    if ((any_special[0] | any_special[1] | any_special[2] | any_special[3]) !=
        0) {
      return map(std::exp2);
    }

    constexpr float ln2_hi = 0x1.62e4p-1f;
    constexpr float ln2_lo = 0x1.7f7d1cp-20f;
    constexpr float c0 = 0x1.0e4020p-7f;
    constexpr float c1 = 0x1.573e2ep-5f;
    constexpr float c2 = 0x1.555e66p-3f;
    constexpr float c3 = 0x1.fffdb6p-2f;
    constexpr float c4 = 0x1.ffffecp-1f;

    const vec_t n = __lsx_vfrintrne_s(values);
    const vec_t r0 = values - n;
    const vec_t r =
        (vec_t)__lsx_vfmadd_s(r0, lsx_splat(ln2_hi), r0 * lsx_splat(ln2_lo));
    const __m128i e = __lsx_vslli_w(__lsx_vftintrz_w_s(n), 23);
    const vec_t scale = (vec_t)__lsx_vadd_w(e, __lsx_vreplgr2vr_w(0x3f800000));

    const vec_t r2 = r * r;
    const vec_t p0 = (vec_t)__lsx_vfmadd_s(r, lsx_splat(c0), lsx_splat(c1));
    vec_t q = (vec_t)__lsx_vfmadd_s(r, lsx_splat(c2), lsx_splat(c3));
    q = (vec_t)__lsx_vfmadd_s(p0, r2, q);
    const vec_t pp = r * lsx_splat(c4);
    const vec_t poly = (vec_t)__lsx_vfmadd_s(q, r2, pp);

    return Vectorized<float>((vec_t)__lsx_vfmadd_s(poly, scale, scale));
  }
  inline Vectorized<float> vexpm1q_f32() const {
    const vec_t special_hi = lsx_splat(0x1.5d5e2ap+6f);
    const __m128i special =
        (__m128i)((values > special_hi) | (values != values));
    __at_align__ int32_t any_special[4];
    std::memcpy(any_special, &special, sizeof(any_special));
    if ((any_special[0] | any_special[1] | any_special[2] | any_special[3]) !=
        0) {
      return map(std::expm1);
    }

    // Clamp below -20 to avoid vexpq_f32_u20 scalar fallback on -inf/large
    // negatives (expm1(x) == -1.0f in float32 for all x <= -18.0f).
    const vec_t clamped = __lsx_vfmax_s(values, lsx_splat(-20.0f));
    const vec_t y_large =
        Vectorized<float>(clamped).vexpq_f32_u20().values - lsx_splat(1.0f);

    constexpr float t8 = 1.0f / 40320.0f;
    constexpr float t7 = 1.0f / 5040.0f;
    constexpr float t6 = 1.0f / 720.0f;
    constexpr float t5 = 1.0f / 120.0f;
    constexpr float t4 = 1.0f / 24.0f;
    constexpr float t3 = 1.0f / 6.0f;
    constexpr float t2 = 0.5f;
    vec_t p = (vec_t)__lsx_vfmadd_s(values, lsx_splat(t8), lsx_splat(t7));
    p = (vec_t)__lsx_vfmadd_s(values, p, lsx_splat(t6));
    p = (vec_t)__lsx_vfmadd_s(values, p, lsx_splat(t5));
    p = (vec_t)__lsx_vfmadd_s(values, p, lsx_splat(t4));
    p = (vec_t)__lsx_vfmadd_s(values, p, lsx_splat(t3));
    p = (vec_t)__lsx_vfmadd_s(values, p, lsx_splat(t2));
    const vec_t y_small = (vec_t)__lsx_vfmadd_s(values * values, p, values);

    const __m128i small_mask =
        (__m128i)(lsx_clear_sign(values) <= lsx_splat(0.5f));
    const __m128i zero_mask = (__m128i)(values == lsx_splat(0.0f));
    const vec_t blended = lsx_bitsel(y_large, y_small, small_mask);
    return Vectorized<float>(lsx_bitsel(blended, values, zero_mask));
  }
  // exp(x) from the Arm Optimized Routines polynomial, as in the NEON port.
  // The only ISA difference is the tie rule of n = round(x / ln2): LSX has
  // FRINTRNE but no round-half-away, which cannot change the result because
  // |r| <= ln2/2 under either rule.
  inline Vectorized<float> vexpq_f32_u20() const {
    // |x| > 87.3 is where the range reduction stops being exact, and NaN has
    // no polynomial value either; both take the libm path.
    const vec_t special_bound = lsx_splat(0x1.5d5e2ap+6f);
    const __m128i special = (__m128i)((lsx_clear_sign(values) > special_bound) |
                                      (values != values));
    __at_align__ int32_t any_special[4];
    std::memcpy(any_special, &special, sizeof(any_special));
    if ((any_special[0] | any_special[1] | any_special[2] | any_special[3]) !=
        0) {
      return map(std::exp);
    }

    const vec_t inv_ln2 = lsx_splat(0x1.715476p+0f);
    constexpr float ln2_hi = 0x1.62e4p-1f;
    constexpr float ln2_lo = 0x1.7f7d1cp-20f;
    constexpr float c0 = 0x1.0e4020p-7f;
    constexpr float c1 = 0x1.573e2ep-5f;
    constexpr float c2 = 0x1.555e66p-3f;
    constexpr float c3 = 0x1.fffdb6p-2f;
    constexpr float c4 = 0x1.ffffecp-1f;

    // exp(x) = 2^n (1 + poly(r)), x = n*ln2 + r, |r| <= ln2/2.
    const vec_t n = __lsx_vfrintrne_s(values * inv_ln2);
    vec_t r = (vec_t)__lsx_vfnmsub_s(n, lsx_splat(ln2_hi), values);
    r = (vec_t)__lsx_vfnmsub_s(n, lsx_splat(ln2_lo), r);
    const __m128i e = __lsx_vslli_w(__lsx_vftintrz_w_s(n), 23);
    const vec_t scale = (vec_t)__lsx_vadd_w(e, __lsx_vreplgr2vr_w(0x3f800000));

    const vec_t r2 = r * r;
    const vec_t p0 = (vec_t)__lsx_vfmadd_s(r, lsx_splat(c0), lsx_splat(c1));
    vec_t q = (vec_t)__lsx_vfmadd_s(r, lsx_splat(c2), lsx_splat(c3));
    q = (vec_t)__lsx_vfmadd_s(p0, r2, q);
    const vec_t pp = r * lsx_splat(c4);
    const vec_t poly = (vec_t)__lsx_vfmadd_s(q, r2, pp);

    return Vectorized<float>((vec_t)__lsx_vfmadd_s(poly, scale, scale));
  }
  Vectorized<float> exp_u20() const {
    return vexpq_f32_u20();
  }
  Vectorized<float> fexp_u20() const {
    // Fast exponential for outputs that are downcast to FP16 / BF16 (e.g.
    // attention softmax): 3rd degree polynomial, no hi/lo ln2 split, clamped
    // to 0 / +inf outside [-0x1.5ebb82p+6, 0x1.61814ap+6].  Same constants as
    // the NEON port; n only needs to be an integer, so FRINTRNE is fine.
    const vec_t lower_bound = lsx_splat(-0x1.5ebb82p+6f);
    const vec_t upper_bound = lsx_splat(0x1.61814ap+6f);
    const vec_t inv_ln2 = lsx_splat(0x1.715476p+0f);
    constexpr float ln2 = 0x1.62e43p-1f;
    constexpr float c2 = 0x1.5592ecp-3f;
    const vec_t c3 = lsx_splat(0x1.017d34p-1f);
    const __m128i lt_lower = (__m128i)(values < lower_bound);
    const __m128i gt_upper = (__m128i)(values > upper_bound);

    // n = round(x / ln2), r = x - n*ln2, exp(x) = 2^n * (1 + r +
    // r^2*(c3+c2*r)).
    const vec_t n = __lsx_vfrintrne_s(values * inv_ln2);
    const vec_t r = (vec_t)__lsx_vfnmsub_s(n, lsx_splat(ln2), values);
    const __m128i e = __lsx_vslli_w(__lsx_vftintrz_w_s(n), 23);

    const vec_t r2 = r * r;
    const vec_t q = (vec_t)__lsx_vfmadd_s(r, lsx_splat(c2), c3);
    const vec_t s = r + lsx_splat(1.0f);
    const vec_t p = (vec_t)__lsx_vfmadd_s(q, r2, s);

    // 2^n * p, then clamp the out-of-range lanes.  NaN lanes fall out of the
    // polynomial as garbage, so they are put back from the input.
    vec_t y = (vec_t)__lsx_vadd_w((__m128i)p, e);
    y = lsx_bitsel(y, lsx_splat(0.0f), lt_lower);
    y = lsx_bitsel(y, lsx_splat(INFINITY), gt_upper);
    y = lsx_bitsel(y, values, (__m128i)(values != values));
    return Vectorized<float>(y);
  }
  DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(
      fmod,
      Sleef_fmodf4)
  DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(
      hypot,
      Sleef_hypotf4_u05)
  Vectorized<float> i0() const {
    return map(calc_i0);
  }
  Vectorized<float> i0e() const {
    return map(calc_i0e);
  }
  Vectorized<float> digamma() const {
    return map(calc_digamma);
  }
  Vectorized<float> igamma(const Vectorized<float>& x) const {
    return map2(x, calc_igamma);
  }
  Vectorized<float> igammac(const Vectorized<float>& x) const {
    return map2(x, calc_igammac);
  }
  static inline bool has_log_special(vec_t x) {
    const __m128i adj = __lsx_vsub_w(
        (__m128i)x, __lsx_vreplgr2vr_w(static_cast<int>(0x00800000)));
    const __m128i special =
        __lsx_vsle_wu(__lsx_vreplgr2vr_w(static_cast<int>(0x7f000000)), adj);
    __at_align__ uint64_t any[2];
    std::memcpy(any, &special, sizeof(any));
    return (any[0] | any[1]) != 0;
  }

  static inline void vlog_parts_f32(vec_t x, vec_t& k, vec_t& r, vec_t& tail) {
    const __m128i off = __lsx_vreplgr2vr_w(static_cast<int>(0x3f2aaaab));
    const __m128i raw_s = __lsx_vsub_w((__m128i)x, off);
    const __m128i ki = __lsx_vsrai_w(raw_s, 23);
    const __m128i m_bits = __lsx_vadd_w(
        __lsx_vand_v(raw_s, __lsx_vreplgr2vr_w(static_cast<int>(0x007fffff))),
        off);
    k = __lsx_vffint_s_w(ki);
    r = (vec_t)m_bits - lsx_splat(1.0f);
    const vec_t u = (vec_t)__lsx_vfdiv_s(r, r + lsx_splat(2.0f));
    const vec_t u2 = u * u;
    vec_t p = (vec_t)__lsx_vfmadd_s(
        u2, lsx_splat(1.0f / 9.0f), lsx_splat(1.0f / 7.0f));
    p = (vec_t)__lsx_vfmadd_s(p, u2, lsx_splat(1.0f / 5.0f));
    p = (vec_t)__lsx_vfmadd_s(p, u2, lsx_splat(1.0f / 3.0f));
    const vec_t two_u3_p = (lsx_splat(2.0f) * u) * (u2 * p);
    tail = (vec_t)__lsx_vfnmsub_s(r, u, two_u3_p);
  }

  inline Vectorized<float> vlogq_f32() const {
    if (has_log_special(values)) {
      return map(std::log);
    }
    vec_t k, r, tail;
    vlog_parts_f32(values, k, r, tail);
    constexpr float kLn2Hi = 0x1.62e0000000000p-1f;
    constexpr float kLn2Lo = 0x1.0bfbe80000000p-15f;
    const vec_t ln_r = (vec_t)__lsx_vfmadd_s(k, lsx_splat(kLn2Lo), tail) + r;
    return Vectorized<float>((vec_t)__lsx_vfmadd_s(k, lsx_splat(kLn2Hi), ln_r));
  }

  inline Vectorized<float> vlog2q_f32() const {
    if (has_log_special(values)) {
      return map(std::log2);
    }
    vec_t k, r, tail;
    vlog_parts_f32(values, k, r, tail);
    constexpr float kInvLn2Hi = 0x1.7140000000000p+0f;
    constexpr float kInvLn2Lo = 0x1.47652c0000000p-12f;
    constexpr float kInvLn2 = 0x1.7154760000000p+0f;
    const vec_t hi = (vec_t)__lsx_vfmadd_s(r, lsx_splat(kInvLn2Hi), k);
    const vec_t lo = (vec_t)__lsx_vfmadd_s(
        r, lsx_splat(kInvLn2Lo), tail * lsx_splat(kInvLn2));
    return Vectorized<float>(hi + lo);
  }

  inline Vectorized<float> vlog10q_f32() const {
    if (has_log_special(values)) {
      return map(std::log10);
    }
    vec_t k, r, tail;
    vlog_parts_f32(values, k, r, tail);
    constexpr float kLg2Hi = 0x1.3440000000000p-2f;
    constexpr float kLg2Lo = 0x1.3509f80000000p-18f;
    constexpr float kInvLn10Hi = 0x1.bca0000000000p-2f;
    constexpr float kInvLn10Lo = 0x1.7b15260000000p-14f;
    constexpr float kInvLn10 = 0x1.bcb7b20000000p-2f;
    const vec_t lo_m = (vec_t)__lsx_vfmadd_s(
        r, lsx_splat(kInvLn10Lo), tail * lsx_splat(kInvLn10));
    const vec_t mant = (vec_t)__lsx_vfmadd_s(r, lsx_splat(kInvLn10Hi), lo_m);
    const vec_t lo = (vec_t)__lsx_vfmadd_s(k, lsx_splat(kLg2Lo), mant);
    return Vectorized<float>((vec_t)__lsx_vfmadd_s(k, lsx_splat(kLg2Hi), lo));
  }

  inline Vectorized<float> vlog1pq_f32() const {
    const __m128i special =
        (__m128i)((values <= lsx_splat(-0.99f)) | (values != values) |
                  (values >= lsx_splat(1e37f)));
    __at_align__ uint64_t any[2];
    std::memcpy(any, &special, sizeof(any));
    if ((any[0] | any[1]) != 0) {
      return map(std::log1p);
    }
    const vec_t one = lsx_splat(1.0f);
    const vec_t u = one + values;
    const vec_t c = lsx_bitsel(
        (one - u) + values, (values - u) + one, (__m128i)(values >= one));
    const vec_t log_u = (vec_t)Vectorized<float>(u).vlogq_f32();
    return Vectorized<float>(log_u + (vec_t)__lsx_vfdiv_s(c, u));
  }

  inline Vectorized<float> vsincos_f32(bool is_cos) const {
    const __m128i special =
        (__m128i)((lsx_clear_sign(values) > lsx_splat(8192.0f)) |
                  (values != values));
    __at_align__ uint64_t any[2];
    std::memcpy(any, &special, sizeof(any));
    if ((any[0] | any[1]) != 0) {
      return is_cos ? map(std::cos) : map(std::sin);
    }
    constexpr float kInvPi2 = 0.63661977236758134308f;
    constexpr float kPi2_0 = 0x1.9200000000000p+0f;
    constexpr float kPi2_1 = 0x1.fb40000000000p-12f;
    constexpr float kPi2_2 = 0x1.4442d20000000p-24f;
    const vec_t n = __lsx_vfrintrne_s(values * lsx_splat(kInvPi2));
    const __m128i qi =
        __lsx_vadd_w(__lsx_vftintrz_w_s(n), __lsx_vreplgr2vr_w(is_cos ? 1 : 0));
    vec_t r = (vec_t)__lsx_vfnmsub_s(n, lsx_splat(kPi2_0), values);
    r = (vec_t)__lsx_vfnmsub_s(n, lsx_splat(kPi2_1), r);
    r = (vec_t)__lsx_vfnmsub_s(n, lsx_splat(kPi2_2), r);
    const vec_t r2 = r * r;
    vec_t sp = (vec_t)__lsx_vfmadd_s(
        r2, lsx_splat(-1.9515295891e-4f), lsx_splat(8.3321608736e-3f));
    sp = (vec_t)__lsx_vfmadd_s(sp, r2, lsx_splat(-1.6666654611e-1f));
    const vec_t s = (vec_t)__lsx_vfmadd_s(r * r2, sp, r);
    vec_t cp = (vec_t)__lsx_vfmadd_s(
        r2,
        lsx_splat(2.443315711809948e-5f),
        lsx_splat(-1.388731625493765e-3f));
    cp = (vec_t)__lsx_vfmadd_s(cp, r2, lsx_splat(4.166664568298827e-2f));
    const vec_t c_base =
        (vec_t)__lsx_vfnmsub_s(r2, lsx_splat(0.5f), lsx_splat(1.0f));
    const vec_t c = (vec_t)__lsx_vfmadd_s(r2 * r2, cp, c_base);
    const __m128i use_cos = __lsx_vsrai_w(__lsx_vslli_w(qi, 31), 31);
    const vec_t selected = lsx_bitsel(s, c, use_cos);
    const __m128i sign_flip =
        __lsx_vslli_w(__lsx_vand_v(qi, __lsx_vreplgr2vr_w(2)), 30);
    return Vectorized<float>((vec_t)__lsx_vxor_v((__m128i)selected, sign_flip));
  }

  Vectorized<float> log() const {
    return USE_SLEEF(Vectorized<float>(Sleef_logf4_u10(values)), vlogq_f32());
  }
  Vectorized<float> log10() const {
    return USE_SLEEF(
        Vectorized<float>(Sleef_log10f4_u10(values)), vlog10q_f32());
  }
  Vectorized<float> log1p() const {
    return USE_SLEEF(
        Vectorized<float>(Sleef_log1pf4_u10(values)), vlog1pq_f32());
  }
  Vectorized<float> log2() const {
    return USE_SLEEF(Vectorized<float>(Sleef_log2f4_u10(values)), vlog2q_f32());
  }
  DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(
      nextafter,
      Sleef_nextafterf4)
  Vectorized<float> frac() const;
  Vectorized<float> sin() const {
    return USE_SLEEF(
        Vectorized<float>(Sleef_sinf4_u35(values)), vsincos_f32(false));
  }
  Vectorized<float> sinh() const {
    return map(std::sinh);
  }
  Vectorized<float> cos() const {
    return USE_SLEEF(
        Vectorized<float>(Sleef_cosf4_u35(values)), vsincos_f32(true));
  }
  Vectorized<float> cosh() const {
    return map(std::cosh);
  }
  // FRINTRP / FRINTRM are exact IEEE ceil / floor (special values included).
  Vectorized<float> ceil() const {
    return Vectorized<float>(__lsx_vfrintrp_s(values));
  }
  Vectorized<float> floor() const {
    return Vectorized<float>(__lsx_vfrintrm_s(values));
  }
  Vectorized<float> neg() const {
    return Vectorized<float>((vec_t)__lsx_vbitrevi_w((__m128i)values, 31));
  }
  Vectorized<float> round() const {
    // FRINTRNE is round-half-to-even, which is what std::nearbyint (and thus
    // the NEON port's round_impl) does.
    return Vectorized<float>(__lsx_vfrintrne_s(values));
  }
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(tan)
  Vectorized<float> tanh() const;
  Vectorized<float> trunc() const {
    return Vectorized<float>(__lsx_vfrintrz_s(values));
  }
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(lgamma)
  Vectorized<float> sqrt() const {
    return Vectorized<float>(__lsx_vfsqrt_s(values));
  }
  Vectorized<float> reciprocal() const {
    return Vectorized<float>((vec_t)__lsx_vfdiv_s(lsx_splat(1.0f), values));
  }
  Vectorized<float> rsqrt() const {
    return this->sqrt().reciprocal();
  }
  Vectorized<float> pow(const Vectorized<float>& b) const {
    const vec_t zero = lsx_splat(0.0f);
    const vec_t flt_max = lsx_splat(3.402823466e+38f);
    const __m128i special =
        (__m128i)((values <= zero) | (values > flt_max) | (values != values) |
                  (lsx_clear_sign(b.values) > lsx_splat(1e30f)) |
                  (b.values != b.values));
    __at_align__ uint64_t any_special[2];
    std::memcpy(any_special, &special, sizeof(any_special));
    if ((any_special[0] | any_special[1]) != 0) {
      return map2(b, std::pow);
    }

    const __m128d log_lo = Vectorized<double>(__lsx_vfcvtl_d_s(values))
                               .vlogq_f64_raw<true>()
                               .operator __m128d();
    const __m128d log_hi = Vectorized<double>(__lsx_vfcvth_d_s(values))
                               .vlogq_f64_raw<true>()
                               .operator __m128d();
    const __m128d t_lo = __lsx_vfcvtl_d_s(b.values) * log_lo;
    const __m128d t_hi = __lsx_vfcvth_d_s(b.values) * log_hi;

    const __m128d bound = lsx_double_splat(125.0);
    const __m128i ov =
        (__m128i)(((__m128d)__lsx_vbitclri_d((__m128i)t_lo, 63) > bound) |
                  ((__m128d)__lsx_vbitclri_d((__m128i)t_hi, 63) > bound));
    std::memcpy(any_special, &ov, sizeof(any_special));
    if ((any_special[0] | any_special[1]) != 0) {
      return map2(b, std::pow);
    }

    const __m128d r_lo = Vectorized<double>(t_lo).vexp2q_f64_raw();
    const __m128d r_hi = Vectorized<double>(t_hi).vexp2q_f64_raw();
    return Vectorized<float>(__lsx_vfcvt_s_d(r_hi, r_lo));
  }
  Vectorized<float> operator==(const Vectorized<float>& other) const {
    return Vectorized<float>((vec_t)(values == other.values));
  }

  Vectorized<float> operator!=(const Vectorized<float>& other) const {
    return Vectorized<float>((vec_t)(values != other.values));
  }

  Vectorized<float> operator<(const Vectorized<float>& other) const {
    return Vectorized<float>((vec_t)(values < other.values));
  }

  Vectorized<float> operator<=(const Vectorized<float>& other) const {
    return Vectorized<float>((vec_t)(values <= other.values));
  }

  Vectorized<float> operator>(const Vectorized<float>& other) const {
    return Vectorized<float>((vec_t)(values > other.values));
  }

  Vectorized<float> operator>=(const Vectorized<float>& other) const {
    return Vectorized<float>((vec_t)(values >= other.values));
  }

  Vectorized<float> eq(const Vectorized<float>& other) const;
  Vectorized<float> ne(const Vectorized<float>& other) const;
  Vectorized<float> gt(const Vectorized<float>& other) const;
  Vectorized<float> ge(const Vectorized<float>& other) const;
  Vectorized<float> lt(const Vectorized<float>& other) const;
  Vectorized<float> le(const Vectorized<float>& other) const;
};

template <>
Vectorized<float> inline operator+(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return Vectorized<float>((vec_t)a + (vec_t)b);
}

template <>
Vectorized<float> inline operator-(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return Vectorized<float>((vec_t)a - (vec_t)b);
}

template <>
Vectorized<float> inline operator*(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return Vectorized<float>((vec_t)a * (vec_t)b);
}

template <>
Vectorized<float> inline operator/(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return Vectorized<float>((vec_t)a / (vec_t)b);
}

// frac. Implement this here so we can use subtraction.
inline Vectorized<float> Vectorized<float>::frac() const {
  return *this - this->trunc();
}

// Implements the IEEE 754 201X `maximum` operation, which propagates NaN if
// either input is a NaN.  VFMAX.S is IEEE maxNum, so NaN lanes are patched
// back in with a bit select to match torch.maximum.
template <>
Vectorized<float> inline maximum(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  const vec_t av = a;
  const vec_t bv = b;
  vec_t out = lsx_bitsel(bv, av, (__m128i)(av > bv));
  out = lsx_bitsel(out, av, (__m128i)(av != av));
  return Vectorized<float>(out);
}

// Implements the IEEE 754 201X `minimum` operation, which propagates NaN if
// either input is a NaN.
template <>
Vectorized<float> inline minimum(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  const vec_t av = a;
  const vec_t bv = b;
  vec_t out = lsx_bitsel(bv, av, (__m128i)(av < bv));
  out = lsx_bitsel(out, av, (__m128i)(av != av));
  return Vectorized<float>(out);
}

template <>
Vectorized<float> inline clamp(
    const Vectorized<float>& a,
    const Vectorized<float>& min,
    const Vectorized<float>& max) {
  return minimum(max, maximum(min, a));
}

template <>
Vectorized<float> inline clamp_max(
    const Vectorized<float>& a,
    const Vectorized<float>& max) {
  return minimum(max, a);
}

template <>
Vectorized<float> inline clamp_min(
    const Vectorized<float>& a,
    const Vectorized<float>& min) {
  return maximum(min, a);
}

template <>
Vectorized<float> inline operator&(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return Vectorized<float>(
      (vec_t)__lsx_vand_v((__m128i)(vec_t)a, (__m128i)(vec_t)b));
}

template <>
Vectorized<float> inline operator|(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return Vectorized<float>(
      (vec_t)__lsx_vor_v((__m128i)(vec_t)a, (__m128i)(vec_t)b));
}

template <>
Vectorized<float> inline operator^(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return Vectorized<float>(
      (vec_t)__lsx_vxor_v((__m128i)(vec_t)a, (__m128i)(vec_t)b));
}

inline Vectorized<float> Vectorized<float>::eq(
    const Vectorized<float>& other) const {
  return (*this == other) & Vectorized<float>(1.0f);
}

inline Vectorized<float> Vectorized<float>::ne(
    const Vectorized<float>& other) const {
  return (*this != other) & Vectorized<float>(1.0f);
}

inline Vectorized<float> Vectorized<float>::gt(
    const Vectorized<float>& other) const {
  return (*this > other) & Vectorized<float>(1.0f);
}

inline Vectorized<float> Vectorized<float>::ge(
    const Vectorized<float>& other) const {
  return (*this >= other) & Vectorized<float>(1.0f);
}

inline Vectorized<float> Vectorized<float>::lt(
    const Vectorized<float>& other) const {
  return (*this < other) & Vectorized<float>(1.0f);
}

inline Vectorized<float> Vectorized<float>::le(
    const Vectorized<float>& other) const {
  return (*this <= other) & Vectorized<float>(1.0f);
}

// The LoongArch instruction order is vd = vj*vk [-+] va, so the four names
// pair up crosswise: vfmadd = a*b + c, vfmsub = a*b - c, vfnmsub = c - a*b,
// vfnmadd = -(a*b + c).
template <>
Vectorized<float> inline fmadd(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return Vectorized<float>((vec_t)__lsx_vfmadd_s((vec_t)a, (vec_t)b, (vec_t)c));
}

template <>
Vectorized<float> inline fnmadd(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return Vectorized<float>(
      (vec_t)__lsx_vfnmsub_s((vec_t)a, (vec_t)b, (vec_t)c));
}

template <>
Vectorized<float> inline fmsub(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return Vectorized<float>((vec_t)__lsx_vfmsub_s((vec_t)a, (vec_t)b, (vec_t)c));
}

template <>
Vectorized<float> inline fnmsub(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return Vectorized<float>(
      (vec_t)__lsx_vfnmadd_s((vec_t)a, (vec_t)b, (vec_t)c));
}

inline Vectorized<float> Vectorized<float>::tanh() const {
  const Vectorized<float> one(1.0f);
  const Vectorized<float> two(2.0f);
  const auto ax = abs();
  const auto x2 = ax * ax;
  const auto pade = (ax * ((x2 + 105.0f) * x2 + 945.0f)) /
      ((15.0f * x2 + 420.0f) * x2 + 945.0f);
  const auto e = (-two * ax).exp();
  const auto exp_form = (one - e) / (one + e);
  auto result = Vectorized<float>::blendv(exp_form, pade, ax < 0.75f);
  result = Vectorized<float>::blendv(result, *this, isnan());
  const __m128i sign_mask = __lsx_vreplgr2vr_w(0x80000000);
  const __m128i sign = __lsx_vand_v((__m128i)(vec_t) * this, sign_mask);
  const __m128i magnitude =
      __lsx_vand_v((__m128i)(vec_t)result, __lsx_vreplgr2vr_w(0x7fffffff));
  return Vectorized<float>((vec_t)__lsx_vor_v(magnitude, sign));
}

inline Vectorized<float> Vectorized<float>::erf() const {
  // Polynomial approximation of erf, same coefficients as the NEON port.  The
  // exp(-x*x) term goes through vexpq_f32_u20(), whose range reduction is
  // exact for |x*x| <= 87.3 and falls back to libm above that.
  const Vectorized<float> neg_zero_vec(-0.f);
  const Vectorized<float> one_vec(1.0f);
  const Vectorized<float> p(0.3275911f);
  const Vectorized<float> p1(0.254829592f);
  const Vectorized<float> p2(-0.284496736f);
  const Vectorized<float> p3(1.421413741f);
  const Vectorized<float> p4(-1.453152027f);
  const Vectorized<float> p5(1.061405429f);
  // sign(x)
  auto sign_mask = neg_zero_vec & *this;
  auto abs_vec = this->abs();
  // t = 1 / (p * abs(x) + 1)
  auto tmp0 = fmadd(p, abs_vec, one_vec);
  auto t = one_vec / tmp0;
  // r = p5 * t ^ 4 + p4 * t ^ 3 + p3 * t ^ 2 + p2 * t + p1
  auto tmp1 = fmadd(p5, t, p4);
  auto tmp2 = fmadd(tmp1, t, p3);
  auto tmp3 = fmadd(tmp2, t, p2);
  auto r = fmadd(tmp3, t, p1);
  // - exp(- x * x)
  auto pow_2 = (*this) * (*this);
  auto neg_pow_2 = pow_2 ^ neg_zero_vec;
  auto tmp4 = neg_pow_2.vexpq_f32_u20();
  auto tmp5 = tmp4 ^ neg_zero_vec;
  // erf(x) = sign(x) * (1 - r * t * exp(- x * x))
  auto tmp6 = t * tmp5;
  auto tmp7 = fmadd(tmp6, r, one_vec);
  return tmp7 ^ sign_mask;
}
#undef DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC
#undef DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC

} // namespace CPU_CAPABILITY
} // namespace at::vec

#endif // defined(CPU_CAPABILITY_LSX)

C10_DIAGNOSTIC_POP()

#pragma once

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/intrinsics.h>
#include <ATen/cpu/vec/vec_base.h>
#include <c10/util/irange.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

C10_DIAGNOSTIC_PUSH_AND_IGNORED_IF_DEFINED("-Wswitch-default")

#ifndef USE_SLEEF
#define USE_SLEEF(sleef_code, non_sleef_code) non_sleef_code
#endif

#if defined(CPU_CAPABILITY_LASX)

namespace at::vec {
// See Note [CPU_CAPABILITY namespace]
inline namespace CPU_CAPABILITY {

using vec_t = __m256;

inline vec_t lasx_splat(float val) {
  return vec_t{val, val, val, val, val, val, val, val};
}

// xvbitsel.v returns mask ? b : a, which matches blendv() order.
inline vec_t lasx_bitsel(vec_t a, vec_t b, __m256i mask) {
  return (vec_t)__lasx_xvbitsel_v((__m256i)a, (__m256i)b, mask);
}

inline __m256i lasx_mask_from_bits(const uint32_t (&bits)[8]) {
  __m256i mask;
  std::memcpy(&mask, bits, sizeof(mask));
  return mask;
}

inline vec_t lasx_clear_sign(vec_t v) {
  return (vec_t)__lasx_xvbitclri_w((__m256i)v, 31);
}

inline bool lasx_is_aligned(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 31) == 0;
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
    return 8;
  }
  Vectorized() {
    values = (vec_t)__lasx_xvldi(0);
  }
  Vectorized(vec_t v) : values(v) {}
  Vectorized(float val) : values(lasx_splat(val)) {}
  Vectorized(
      float val0,
      float val1,
      float val2,
      float val3,
      float val4,
      float val5,
      float val6,
      float val7)
      : values{val0, val1, val2, val3, val4, val5, val6, val7} {}
  Vectorized(const float (&arr)[8])
      : Vectorized(
            arr[0],
            arr[1],
            arr[2],
            arr[3],
            arr[4],
            arr[5],
            arr[6],
            arr[7]) {}
  operator vec_t() const {
    return values;
  }
  template <int64_t mask>
  static Vectorized<float> blend(
      const Vectorized<float>& a,
      const Vectorized<float>& b) {
    constexpr uint32_t bits[8] = {
        (mask & 0x01) ? 0xFFFFFFFFu : 0u,
        (mask & 0x02) ? 0xFFFFFFFFu : 0u,
        (mask & 0x04) ? 0xFFFFFFFFu : 0u,
        (mask & 0x08) ? 0xFFFFFFFFu : 0u,
        (mask & 0x10) ? 0xFFFFFFFFu : 0u,
        (mask & 0x20) ? 0xFFFFFFFFu : 0u,
        (mask & 0x40) ? 0xFFFFFFFFu : 0u,
        (mask & 0x80) ? 0xFFFFFFFFu : 0u};
    return Vectorized<float>(
        lasx_bitsel(a.values, b.values, lasx_mask_from_bits(bits)));
  }
  static Vectorized<float> blendv(
      const Vectorized<float>& a,
      const Vectorized<float>& b,
      const Vectorized<float>& mask) {
    return Vectorized<float>(
        lasx_bitsel(a.values, b.values, (__m256i)mask.values));
  }
  template <typename step_t>
  static Vectorized<float> arange(
      float base = 0.f,
      step_t step = static_cast<step_t>(1)) {
    const Vectorized<float> base_vec(base);
    const Vectorized<float> step_vec(static_cast<float>(step));
    const Vectorized<float> step_sizes(0, 1, 2, 3, 4, 5, 6, 7);
    return fmadd(step_sizes, step_vec, base_vec);
  }
  static Vectorized<float> set(
      const Vectorized<float>& a,
      const Vectorized<float>& b,
      int64_t count = size()) {
    switch (count) {
      case 0:
        return a;
      case 1:
        return blend<0x01>(a, b);
      case 2:
        return blend<0x03>(a, b);
      case 3:
        return blend<0x07>(a, b);
      case 4:
        return blend<0x0F>(a, b);
      case 5:
        return blend<0x1F>(a, b);
      case 6:
        return blend<0x3F>(a, b);
      case 7:
        return blend<0x7F>(a, b);
    }
    return count < 0 ? a : b;
  }
  static Vectorized<float> loadu(const void* ptr, int64_t count = size()) {
    if (count == size() && lasx_is_aligned(ptr)) {
      Vectorized<float> vec;
      vec.values = (vec_t)__lasx_xvld(ptr, 0);
      return vec;
    }
    const int64_t n = std::clamp<int64_t>(count, 0, size());
    __at_align__ float tmp[size()] = {};
    if (n != 0) {
      std::memcpy(tmp, ptr, static_cast<size_t>(n) * sizeof(float));
    }
    Vectorized<float> vec;
    vec.values = (vec_t)__lasx_xvld(tmp, 0);
    return vec;
  }
  void store(void* ptr, int64_t count = size()) const {
    if (count == size() && lasx_is_aligned(ptr)) {
      __lasx_xvst((__m256i)values, ptr, 0);
      return;
    }
    const int64_t n = std::clamp<int64_t>(count, 0, size());
    __at_align__ float tmp[size()];
    __lasx_xvst((__m256i)values, tmp, 0);
    if (n != 0) {
      std::memcpy(ptr, tmp, static_cast<size_t>(n) * sizeof(float));
    }
  }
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
    const vec_t zero = lasx_splat(0.0f);
    __m256i is_zero = (__m256i)(values == zero);
    __at_align__ int32_t bits[size()];
    std::memcpy(bits, &is_zero, sizeof(bits));
    int mask = 0;
    for (const auto i : c10::irange(size())) {
      mask |= (bits[i] & 1) << i;
    }
    return mask;
  }
  float reduce_max() const {
    __at_align__ float tmp[size()];
    store(tmp);
    float max_val = tmp[0];
    for (const auto i : c10::irange(1, size())) {
      max_val = (_isnan(max_val) || max_val > tmp[i]) ? max_val : tmp[i];
    }
    return max_val;
  }
  Vectorized<float> isnan() const {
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
  Vectorized<float> or_nan_if(const Vectorized<float>& mask) const {
    return Vectorized<float>(
        (vec_t)__lasx_xvor_v((__m256i)values, (__m256i)mask.values));
  }
  Vectorized<float> abs() const {
    return Vectorized<float>(lasx_clear_sign(values));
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
      name, Sleef_##name##f8_u10)

  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(acos)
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
      name, Sleef_##name##f8_u10)

  DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC(atan2)
  DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(
      copysign,
      Sleef_copysignf8)
  Vectorized<float> erf() const;
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(
      erfc,
      Sleef_erfcf8_u15)
  Vectorized<float> erfinv() const {
    return map(calc_erfinv);
  }
  Vectorized<float> exp() const {
    return vexpq_f32_u20();
  }
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(exp2)
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(expm1)
  inline Vectorized<float> vexpq_f32_u20() const {
    const vec_t special_bound = lasx_splat(0x1.5d5e2ap+6f);
    const __m256i special =
        (__m256i)((lasx_clear_sign(values) > special_bound) |
                  (values != values));
    __at_align__ uint64_t any_special[4];
    std::memcpy(any_special, &special, sizeof(any_special));
    if ((any_special[0] | any_special[1] | any_special[2] | any_special[3]) !=
        0) {
      return map(std::exp);
    }

    const vec_t inv_ln2 = lasx_splat(0x1.715476p+0f);
    constexpr float ln2_hi = 0x1.62e4p-1f;
    constexpr float ln2_lo = 0x1.7f7d1cp-20f;
    constexpr float c0 = 0x1.0e4020p-7f;
    constexpr float c1 = 0x1.573e2ep-5f;
    constexpr float c2 = 0x1.555e66p-3f;
    constexpr float c3 = 0x1.fffdb6p-2f;
    constexpr float c4 = 0x1.ffffecp-1f;

    const vec_t n = __lasx_xvfrintrne_s(values * inv_ln2);
    vec_t r = (vec_t)__lasx_xvfnmsub_s(n, lasx_splat(ln2_hi), values);
    r = (vec_t)__lasx_xvfnmsub_s(n, lasx_splat(ln2_lo), r);
    const __m256i e = __lasx_xvslli_w(__lasx_xvftintrz_w_s(n), 23);
    const vec_t scale =
        (vec_t)__lasx_xvadd_w(e, __lasx_xvreplgr2vr_w(0x3f800000));

    const vec_t r2 = r * r;
    const vec_t p0 = (vec_t)__lasx_xvfmadd_s(r, lasx_splat(c0), lasx_splat(c1));
    vec_t q = (vec_t)__lasx_xvfmadd_s(r, lasx_splat(c2), lasx_splat(c3));
    q = (vec_t)__lasx_xvfmadd_s(p0, r2, q);
    const vec_t pp = r * lasx_splat(c4);
    const vec_t poly = (vec_t)__lasx_xvfmadd_s(q, r2, pp);

    return Vectorized<float>((vec_t)__lasx_xvfmadd_s(poly, scale, scale));
  }
  Vectorized<float> exp_u20() const {
    return vexpq_f32_u20();
  }
  Vectorized<float> fexp_u20() const {
    const vec_t lower_bound = lasx_splat(-0x1.5ebb82p+6f);
    const vec_t upper_bound = lasx_splat(0x1.61814ap+6f);
    const vec_t inv_ln2 = lasx_splat(0x1.715476p+0f);
    constexpr float ln2 = 0x1.62e43p-1f;
    constexpr float c2 = 0x1.5592ecp-3f;
    const vec_t c3 = lasx_splat(0x1.017d34p-1f);
    const __m256i lt_lower = (__m256i)(values < lower_bound);
    const __m256i gt_upper = (__m256i)(values > upper_bound);

    const vec_t n = __lasx_xvfrintrne_s(values * inv_ln2);
    const vec_t r = (vec_t)__lasx_xvfnmsub_s(n, lasx_splat(ln2), values);
    const __m256i e = __lasx_xvslli_w(__lasx_xvftintrz_w_s(n), 23);

    const vec_t r2 = r * r;
    const vec_t q = (vec_t)__lasx_xvfmadd_s(r, lasx_splat(c2), c3);
    const vec_t s = r + lasx_splat(1.0f);
    const vec_t p = (vec_t)__lasx_xvfmadd_s(q, r2, s);

    vec_t y = (vec_t)__lasx_xvadd_w((__m256i)p, e);
    y = lasx_bitsel(y, lasx_splat(0.0f), lt_lower);
    y = lasx_bitsel(y, lasx_splat(INFINITY), gt_upper);
    y = lasx_bitsel(y, values, (__m256i)(values != values));
    return Vectorized<float>(y);
  }
  DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(
      fmod,
      Sleef_fmodf8)
  DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(
      hypot,
      Sleef_hypotf8_u05)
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
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(log)
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(log10)
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(log1p)
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(log2)
  DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(
      nextafter,
      Sleef_nextafterf8)
  Vectorized<float> frac() const;
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(
      sin,
      Sleef_sinf8_u35)
  Vectorized<float> sinh() const {
    return map(std::sinh);
  }
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME(
      cos,
      Sleef_cosf8_u35)
  Vectorized<float> cosh() const {
    return map(std::cosh);
  }
  Vectorized<float> ceil() const {
    return Vectorized<float>(__lasx_xvfrintrp_s(values));
  }
  Vectorized<float> floor() const {
    return Vectorized<float>(__lasx_xvfrintrm_s(values));
  }
  Vectorized<float> neg() const {
    return Vectorized<float>((vec_t)__lasx_xvbitrevi_w((__m256i)values, 31));
  }
  Vectorized<float> round() const {
    return Vectorized<float>(__lasx_xvfrintrne_s(values));
  }
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(tan)
  Vectorized<float> tanh() const;
  Vectorized<float> trunc() const {
    return Vectorized<float>(__lasx_xvfrintrz_s(values));
  }
  DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC(lgamma)
  Vectorized<float> sqrt() const {
    return Vectorized<float>(__lasx_xvfsqrt_s(values));
  }
  Vectorized<float> reciprocal() const {
    return Vectorized<float>((vec_t)__lasx_xvfdiv_s(lasx_splat(1.0f), values));
  }
  Vectorized<float> rsqrt() const {
    return this->sqrt().reciprocal();
  }
  DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC(pow)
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

inline Vectorized<float> Vectorized<float>::frac() const {
  return *this - this->trunc();
}

template <>
Vectorized<float> inline maximum(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  const vec_t av = a;
  const vec_t bv = b;
  vec_t out = lasx_bitsel(bv, av, (__m256i)(av > bv));
  out = lasx_bitsel(out, av, (__m256i)(av != av));
  return Vectorized<float>(out);
}

template <>
Vectorized<float> inline minimum(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  const vec_t av = a;
  const vec_t bv = b;
  vec_t out = lasx_bitsel(bv, av, (__m256i)(av < bv));
  out = lasx_bitsel(out, av, (__m256i)(av != av));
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
      (vec_t)__lasx_xvand_v((__m256i)(vec_t)a, (__m256i)(vec_t)b));
}

template <>
Vectorized<float> inline operator|(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return Vectorized<float>(
      (vec_t)__lasx_xvor_v((__m256i)(vec_t)a, (__m256i)(vec_t)b));
}

template <>
Vectorized<float> inline operator^(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  return Vectorized<float>(
      (vec_t)__lasx_xvxor_v((__m256i)(vec_t)a, (__m256i)(vec_t)b));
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

template <>
Vectorized<float> inline fmadd(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return Vectorized<float>(
      (vec_t)__lasx_xvfmadd_s((vec_t)a, (vec_t)b, (vec_t)c));
}

template <>
Vectorized<float> inline fnmadd(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return Vectorized<float>(
      (vec_t)__lasx_xvfnmsub_s((vec_t)a, (vec_t)b, (vec_t)c));
}

template <>
Vectorized<float> inline fmsub(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return Vectorized<float>(
      (vec_t)__lasx_xvfmsub_s((vec_t)a, (vec_t)b, (vec_t)c));
}

template <>
Vectorized<float> inline fnmsub(
    const Vectorized<float>& a,
    const Vectorized<float>& b,
    const Vectorized<float>& c) {
  return Vectorized<float>(
      (vec_t)__lasx_xvfnmadd_s((vec_t)a, (vec_t)b, (vec_t)c));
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
  const __m256i sign_mask = __lasx_xvreplgr2vr_w(0x80000000);
  const __m256i sign = __lasx_xvand_v((__m256i)(vec_t) * this, sign_mask);
  const __m256i magnitude =
      __lasx_xvand_v((__m256i)(vec_t)result, __lasx_xvreplgr2vr_w(0x7fffffff));
  return Vectorized<float>((vec_t)__lasx_xvor_v(magnitude, sign));
}

inline Vectorized<float> Vectorized<float>::erf() const {
  const Vectorized<float> neg_zero_vec(-0.f);
  const Vectorized<float> one_vec(1.0f);
  const Vectorized<float> p(0.3275911f);
  const Vectorized<float> p1(0.254829592f);
  const Vectorized<float> p2(-0.284496736f);
  const Vectorized<float> p3(1.421413741f);
  const Vectorized<float> p4(-1.453152027f);
  const Vectorized<float> p5(1.061405429f);
  auto sign_mask = neg_zero_vec & *this;
  auto abs_vec = this->abs();
  auto tmp0 = fmadd(p, abs_vec, one_vec);
  auto t = one_vec / tmp0;
  auto tmp1 = fmadd(p5, t, p4);
  auto tmp2 = fmadd(tmp1, t, p3);
  auto tmp3 = fmadd(tmp2, t, p2);
  auto r = fmadd(tmp3, t, p1);
  auto pow_2 = (*this) * (*this);
  auto neg_pow_2 = pow_2 ^ neg_zero_vec;
  auto tmp4 = neg_pow_2.vexpq_f32_u20();
  auto tmp5 = tmp4 ^ neg_zero_vec;
  auto tmp6 = t * tmp5;
  auto tmp7 = fmadd(tmp6, r, one_vec);
  return tmp7 ^ sign_mask;
}

#undef DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC
#undef DEFINE_SLEEF_COMPATIBLE_BINARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME
#undef DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC
#undef DEFINE_SLEEF_COMPATIBLE_UNARY_ELEMENTWISE_FUNC_WITH_SLEEF_NAME

} // namespace CPU_CAPABILITY
} // namespace at::vec

#endif // defined(CPU_CAPABILITY_LASX)

C10_DIAGNOSTIC_POP()

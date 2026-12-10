#pragma once

// Shared code for LSX BFloat16 and Float16 vectors.

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/intrinsics.h>
#include <ATen/cpu/vec/vec128/lsx/vec128_float_lsx.h>
#include <ATen/cpu/vec/vec_base.h>
#include <c10/util/irange.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(CPU_CAPABILITY_LSX)

namespace at::vec {
// See Note [CPU_CAPABILITY namespace]
inline namespace CPU_CAPABILITY {

inline __m128i lsx_loadu_16(const void* ptr, int64_t count = 8) {
  if (count == 8 && lsx_is_aligned(ptr)) {
    return __lsx_vld(ptr, 0);
  }
  const int64_t n = std::clamp<int64_t>(count, 0, 8);
  __at_align__ uint16_t tmp[8] = {};
  if (n != 0) {
    std::memcpy(tmp, ptr, n * sizeof(uint16_t));
  }
  return __lsx_vld(tmp, 0);
}

inline void lsx_storeu_16(__m128i values, void* ptr, int64_t count = 8) {
  if (count == 8 && lsx_is_aligned(ptr)) {
    __lsx_vst(values, ptr, 0);
    return;
  }
  const int64_t n = std::clamp<int64_t>(count, 0, 8);
  __at_align__ uint16_t tmp[8];
  __lsx_vst(values, tmp, 0);
  if (n != 0) {
    std::memcpy(ptr, tmp, n * sizeof(uint16_t));
  }
}

inline __m128i lsx_splat_16(uint16_t bits) {
  return __lsx_vreplgr2vr_h(static_cast<int>(bits));
}

inline __m128i lsx_bitsel_16(__m128i a, __m128i b, __m128i mask) {
  return __lsx_vbitsel_v(a, b, mask);
}

inline __m128i lsx_mask_from_bits_16(const uint16_t (&bits)[8]) {
  __m128i mask;
  std::memcpy(&mask, bits, sizeof(mask));
  return mask;
}

// Keep the low 16 bits of each 32-bit lane, first from a and then from b.
inline __m128i lsx_pack_low_u16(__m128i a, __m128i b) {
  __at_align__ uint32_t a_lanes[4];
  __at_align__ uint32_t b_lanes[4];
  __at_align__ uint16_t out[8];
  __lsx_vst(a, a_lanes, 0);
  __lsx_vst(b, b_lanes, 0);
  for (const auto i : c10::irange(4)) {
    out[i] = static_cast<uint16_t>(a_lanes[i]);
    out[4 + i] = static_cast<uint16_t>(b_lanes[i]);
  }
  return __lsx_vld(out, 0);
}

// Shared implementation between Vectorized<c10::Half> and
// Vectorized<c10::BFloat16>. Uses CRTP to allow derived class customization.
template <typename ValueT, typename Derived>
struct Vectorized16 {
 protected:
  __m128i values;

 public:
  using value_type = ValueT;
  using size_type = int;
  static constexpr size_type size() {
    static_assert(sizeof(__m128i) == 8 * sizeof(value_type));
    return 8;
  }

  Vectorized16() : values(__lsx_vldi(0)) {}
  Vectorized16(__m128i v) : values(v) {}

  operator __m128i() const {
    return values;
  }

  template <int64_t mask>
  static Derived blend(const Derived& a, const Derived& b) {
    constexpr uint16_t bits[8] = {
        (mask & 0x01) ? 0xFFFF : 0,
        (mask & 0x02) ? 0xFFFF : 0,
        (mask & 0x04) ? 0xFFFF : 0,
        (mask & 0x08) ? 0xFFFF : 0,
        (mask & 0x10) ? 0xFFFF : 0,
        (mask & 0x20) ? 0xFFFF : 0,
        (mask & 0x40) ? 0xFFFF : 0,
        (mask & 0x80) ? 0xFFFF : 0};
    Derived vec;
    vec.values = lsx_bitsel_16(a.values, b.values, lsx_mask_from_bits_16(bits));
    return vec;
  }

  static Derived blendv(
      const Derived& a,
      const Derived& b,
      const Derived& mask) {
    // Each mask lane must be all-zero or all-one, as produced by comparisons.
    Derived vec;
    vec.values = lsx_bitsel_16(a.values, b.values, mask.values);
    return vec;
  }

  template <typename step_t>
  static Derived arange(
      value_type base = 0,
      step_t step = static_cast<step_t>(1)) {
    const Derived base_vec(base);
    const Derived step_vec(step);
    const Derived step_sizes(
        value_type(0),
        value_type(1),
        value_type(2),
        value_type(3),
        value_type(4),
        value_type(5),
        value_type(6),
        value_type(7));
    return fmadd(step_sizes, step_vec, base_vec);
  }

  static Derived set(
      const Derived& a,
      const Derived& b,
      int64_t count = size()) {
    const int64_t n = std::clamp<int64_t>(count, 0, size());
    if (n == 0) {
      return a;
    }
    if (n == size()) {
      return b;
    }
    uint16_t bits[8] = {};
    for (int64_t i = 0; i < n; ++i) {
      bits[i] = 0xFFFF;
    }
    Derived vec;
    vec.values = lsx_bitsel_16(a.values, b.values, lsx_mask_from_bits_16(bits));
    return vec;
  }

  static Derived loadu(const void* ptr, int64_t count = size()) {
    return Derived(lsx_loadu_16(ptr, count));
  }

  void store(void* ptr, int64_t count = size()) const {
    lsx_storeu_16(values, ptr, count);
  }

  // Very slow implementation of indexing.
  // Only required because vec256_qint refers to this.
  value_type operator[](int idx) const {
    __at_align__ value_type tmp[size()];
    static_cast<const Derived*>(this)->store(tmp);
    return tmp[idx];
  }

  int zero_mask() const {
    __at_align__ value_type tmp[size()];
    static_cast<const Derived*>(this)->store(tmp);
    int mask = 0;
    for (const auto i : c10::irange(size())) {
      if ((tmp[i].x & 0x7FFF) == 0) {
        mask |= (1 << i);
      }
    }
    return mask;
  }

  Derived map(value_type (*const f)(value_type)) const {
    __at_align__ value_type tmp[size()];
    static_cast<const Derived*>(this)->store(tmp);
    for (const auto i : c10::irange(size())) {
      tmp[i] = f(tmp[i]);
    }
    return Derived::loadu(tmp);
  }

  Derived map2(
      const Derived& second,
      value_type (*const f)(value_type, value_type)) const {
    __at_align__ value_type tmp_first[size()];
    __at_align__ value_type tmp_second[size()];
    static_cast<const Derived*>(this)->store(tmp_first);
    second.store(tmp_second);
    for (const auto i : c10::irange(size())) {
      tmp_first[i] = f(tmp_first[i], tmp_second[i]);
    }
    return Derived::loadu(tmp_first);
  }

  Derived isnan() const {
    __at_align__ value_type tmp[size()];
    __at_align__ uint16_t res[size()];
    static_cast<const Derived*>(this)->store(tmp);
    for (const auto i : c10::irange(size())) {
      res[i] = (tmp[i].x & 0x7FFF) > 0x7C00 ? 0xFFFF : 0;
    }
    return Derived::loadu(res);
  }

  bool has_inf_nan() const {
    __at_align__ value_type tmp[size()];
    static_cast<const Derived*>(this)->store(tmp);
    for (const auto i : c10::irange(size())) {
      if ((tmp[i].x & 0x7FFF) >= 0x7C00) {
        return true;
      }
    }
    return false;
  }

  Derived abs() const {
    return Derived(__lsx_vbitclri_h(values, 15));
  }

  Derived neg() const {
    return Derived(__lsx_vbitrevi_h(values, 15));
  }

  Derived angle() const {
    auto zero = Derived(0);
    auto pi = Derived(c10::pi<value_type>);
    auto tmp = Derived::blendv(
        zero, pi, pi.copysign(*static_cast<const Derived*>(this)) < zero);
    return Derived::blendv(
        tmp,
        *static_cast<const Derived*>(this),
        static_cast<const Derived*>(this)->isnan());
  }
  Derived real() const {
    return *static_cast<const Derived*>(this);
  }
  Derived imag() const {
    return Derived(0);
  }
  Derived conj() const {
    return *static_cast<const Derived*>(this);
  }

  // Sleef does not support FP16/BF16, so many math functions are applied by
  // converting to FP32, applying the math function, and then converting back.
  Derived acos() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::acos);
  }
  Derived acosh() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::acosh);
  }
  Derived asin() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::asin);
  }
  Derived asinh() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::asinh);
  }
  Derived atan() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::atan);
  }
  Derived atanh() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::atanh);
  }
  Derived atan2(const Derived& exp) const {
    return static_cast<const Derived*>(this)->map2_with_vec_float_method(
        exp, &Vectorized<float>::atan2);
  }
  Derived copysign(const Derived& sign) const {
    return static_cast<const Derived*>(this)->map2_with_vec_float_method(
        sign, &Vectorized<float>::copysign);
  }
  Derived erf() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::erf);
  }
  Derived erfc() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::erfc);
  }
  Derived erfinv() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::erfinv);
  }
  Derived exp() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::exp);
  }
  Derived exp2() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::exp2);
  }
  Derived expm1() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::expm1);
  }
  Derived exp_u20() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::exp_u20);
  }
  Derived fexp_u20() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::exp_u20);
  }
  Derived fmod(const Derived& q) const {
    // This function is questionable with a conversion, so we use map2.
    return map2(q, std::fmod);
  }
  Derived hypot(const Derived& b) const {
    return static_cast<const Derived*>(this)->map2_with_vec_float_method(
        b, &Vectorized<float>::hypot);
  }
  Derived i0() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::i0);
  }
  Derived i0e() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::i0e);
  }
  Derived digamma() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::digamma);
  }
  Derived igamma(const Derived& x) const {
    return static_cast<const Derived*>(this)->map2_with_vec_float_method(
        x, &Vectorized<float>::igamma);
  }
  Derived igammac(const Derived& x) const {
    return static_cast<const Derived*>(this)->map2_with_vec_float_method(
        x, &Vectorized<float>::igammac);
  }
  Derived log() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::log);
  }
  Derived log10() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::log10);
  }
  Derived log1p() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::log1p);
  }
  Derived log2() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::log2);
  }
  Derived nextafter(const Derived& b) const {
    // This function does not make sense with conversion, so we use map2.
    return map2(b, std::nextafter);
  }
  Derived sin() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::sin);
  }
  Derived sinh() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::sinh);
  }
  Derived cos() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::cos);
  }
  Derived cosh() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::cosh);
  }
  Derived ceil() const {
    return map(at::native::ceil_impl);
  }
  Derived floor() const {
    return map(at::native::floor_impl);
  }
  Derived round() const {
    return map(at::native::round_impl);
  }
  Derived tan() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::tan);
  }
  Derived tanh() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::tanh);
  }
  Derived lgamma() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::lgamma);
  }
  Derived rsqrt() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::rsqrt);
  }
  Derived pow(const Derived& exp) const {
    return static_cast<const Derived*>(this)->map2_with_vec_float_method(
        exp, &Vectorized<float>::pow);
  }
  Derived trunc() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::trunc);
  }
  Derived sqrt() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::sqrt);
  }
  Derived reciprocal() const {
    return static_cast<const Derived*>(this)->map_with_vec_float_method(
        &Vectorized<float>::reciprocal);
  }
};

} // namespace CPU_CAPABILITY
} // namespace at::vec

#endif // defined(CPU_CAPABILITY_LSX)

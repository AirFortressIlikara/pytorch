#pragma once

// Shared code for LASX BFloat16 and Float16 vectors.

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/intrinsics.h>
#include <ATen/cpu/vec/vec256/lasx/vec256_float_lasx.h>
#include <ATen/cpu/vec/vec_base.h>
#include <c10/util/irange.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(CPU_CAPABILITY_LASX)

namespace at::vec {
// See Note [CPU_CAPABILITY namespace]
inline namespace CPU_CAPABILITY {

inline __m256i lasx_loadu_16(const void* ptr, int64_t count = 16) {
  if (count == 16 && lasx_is_aligned(ptr)) {
    return __lasx_xvld(ptr, 0);
  }
  const int64_t n = std::clamp<int64_t>(count, 0, 16);
  __at_align__ uint16_t tmp[16] = {};
  if (n != 0) {
    std::memcpy(tmp, ptr, static_cast<size_t>(n) * sizeof(uint16_t));
  }
  return __lasx_xvld(tmp, 0);
}

inline void lasx_storeu_16(__m256i values, void* ptr, int64_t count = 16) {
  if (count == 16 && lasx_is_aligned(ptr)) {
    __lasx_xvst(values, ptr, 0);
    return;
  }
  const int64_t n = std::clamp<int64_t>(count, 0, 16);
  __at_align__ uint16_t tmp[16];
  __lasx_xvst(values, tmp, 0);
  if (n != 0) {
    std::memcpy(ptr, tmp, static_cast<size_t>(n) * sizeof(uint16_t));
  }
}

inline __m256i lasx_splat_16(uint16_t bits) {
  return __lasx_xvreplgr2vr_h(static_cast<int>(bits));
}

inline __m256i lasx_bitsel_16(__m256i a, __m256i b, __m256i mask) {
  return __lasx_xvbitsel_v(a, b, mask);
}

inline __m256i lasx_mask_from_bits_16(const uint16_t (&bits)[16]) {
  __m256i mask;
  std::memcpy(&mask, bits, sizeof(mask));
  return mask;
}

// Keep the low 16 bits of each 32-bit lane, first all 8 from a and then all 8
// from b. xvpickev_h packs in-lane ([a_lo, b_lo | a_hi, b_hi]), and
// xvpermi_d(0xD8) reorders the four 64-bit chunks into [a_lo, a_hi | b_lo,
// b_hi].
inline __m256i lasx_pack_low_u16(__m256i a, __m256i b) {
  return __lasx_xvpermi_d(__lasx_xvpickev_h(b, a), 0xD8);
}

template <typename ValueT, typename Derived>
struct Vectorized16 {
 protected:
  __m256i values;

 public:
  using value_type = ValueT;
  using size_type = int;
  static constexpr size_type size() {
    static_assert(sizeof(__m256i) == 16 * sizeof(value_type));
    return 16;
  }

  Vectorized16() : values(__lasx_xvldi(0)) {}
  Vectorized16(__m256i v) : values(v) {}

  operator __m256i() const {
    return values;
  }

  template <int64_t mask>
  static Derived blend(const Derived& a, const Derived& b) {
    uint16_t bits[16];
    for (const auto i : c10::irange(16)) {
      bits[i] = (mask & (int64_t(1) << i)) ? 0xFFFF : 0;
    }
    Derived vec;
    vec.values =
        lasx_bitsel_16(a.values, b.values, lasx_mask_from_bits_16(bits));
    return vec;
  }

  static Derived blendv(
      const Derived& a,
      const Derived& b,
      const Derived& mask) {
    Derived vec;
    vec.values = lasx_bitsel_16(a.values, b.values, mask.values);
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
        value_type(7),
        value_type(8),
        value_type(9),
        value_type(10),
        value_type(11),
        value_type(12),
        value_type(13),
        value_type(14),
        value_type(15));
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
    uint16_t bits[16] = {};
    for (int64_t i = 0; i < n; ++i) {
      bits[i] = 0xFFFF;
    }
    Derived vec;
    vec.values =
        lasx_bitsel_16(a.values, b.values, lasx_mask_from_bits_16(bits));
    return vec;
  }

  static Derived loadu(const void* ptr, int64_t count = size()) {
    return Derived(lasx_loadu_16(ptr, count));
  }

  void store(void* ptr, int64_t count = size()) const {
    lasx_storeu_16(values, ptr, count);
  }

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
    return Derived(__lasx_xvbitclri_h(values, 15));
  }

  Derived neg() const {
    return Derived(__lasx_xvbitrevi_h(values, 15));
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

#endif // defined(CPU_CAPABILITY_LASX)

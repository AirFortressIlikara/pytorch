#pragma once

// LSX implementation of Vectorized<c10::Half>.

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/intrinsics.h>
#include <ATen/cpu/vec/vec128/lsx/vec128_reduced_precision_common_lsx.h>
#include <ATen/cpu/vec/vec_base.h>
#include <c10/util/Half.h>
#include <c10/util/irange.h>

#include <tuple>

#if defined(CPU_CAPABILITY_LSX)

namespace at::vec {
// See Note [CPU_CAPABILITY namespace]
inline namespace CPU_CAPABILITY {

template <>
struct is_vec_specialized_for<c10::Half> : std::bool_constant<true> {};

template <>
class Vectorized<c10::Half>
    : public Vectorized16<c10::Half, Vectorized<c10::Half>> {
  using Base = Vectorized16<c10::Half, Vectorized<c10::Half>>;
  friend Base;

 private:
  Vectorized<c10::Half> map_with_vec_float_method(
      Vectorized<float> (Vectorized<float>::*m)() const) const {
    const Vectorized<float> low(__lsx_vfcvtl_s_h(values));
    const Vectorized<float> high(__lsx_vfcvth_s_h(values));
    const Vectorized<float> result_low = (low.*m)();
    const Vectorized<float> result_high = (high.*m)();
    // vfcvt.h.s takes the high four result lanes from its first source and
    // the low four result lanes from its second source.
    return Vectorized<c10::Half>(
        __lsx_vfcvt_h_s((vec_t)result_high, (vec_t)result_low));
  }

  Vectorized<c10::Half> map2_with_vec_float_method(
      const Vectorized<c10::Half>& second,
      Vectorized<float> (Vectorized<float>::*m)(const Vectorized<float>&)
          const) const {
    const Vectorized<float> low(__lsx_vfcvtl_s_h(values));
    const Vectorized<float> high(__lsx_vfcvth_s_h(values));
    const Vectorized<float> second_low(__lsx_vfcvtl_s_h(second.values));
    const Vectorized<float> second_high(__lsx_vfcvth_s_h(second.values));
    const Vectorized<float> result_low = (low.*m)(second_low);
    const Vectorized<float> result_high = (high.*m)(second_high);
    return Vectorized<c10::Half>(
        __lsx_vfcvt_h_s((vec_t)result_high, (vec_t)result_low));
  }

  Vectorized<c10::Half> map2_bitmask_with_vec_float_method(
      const Vectorized<c10::Half>& second,
      Vectorized<float> (Vectorized<float>::*m)(const Vectorized<float>&)
          const) const {
    const Vectorized<float> low(__lsx_vfcvtl_s_h(values));
    const Vectorized<float> high(__lsx_vfcvth_s_h(values));
    const Vectorized<float> second_low(__lsx_vfcvtl_s_h(second.values));
    const Vectorized<float> second_high(__lsx_vfcvth_s_h(second.values));
    const Vectorized<float> result_low = (low.*m)(second_low);
    const Vectorized<float> result_high = (high.*m)(second_high);
    // Narrow the comparison bitmasks as bits. Numeric conversion would turn
    // the all-ones true lanes into NaNs.
    return Vectorized<c10::Half>(lsx_pack_low_u16(
        (__m128i)(vec_t)result_low, (__m128i)(vec_t)result_high));
  }

 public:
  using Base::Base;

  Vectorized() = default;
  Vectorized(c10::Half val) : Base(lsx_splat_16(val.x)) {}
  Vectorized(float val) : Vectorized(c10::Half(val)) {}
  Vectorized(
      value_type val0,
      value_type val1,
      value_type val2,
      value_type val3,
      value_type val4,
      value_type val5,
      value_type val6,
      value_type val7)
      : Base() {
    const uint16_t tmp[8] = {
        val0.x, val1.x, val2.x, val3.x, val4.x, val5.x, val6.x, val7.x};
    values = lsx_loadu_16(tmp);
  }
  Vectorized(value_type (&arr)[8]) : Base(lsx_loadu_16(arr)) {}

  Vectorized<c10::Half> frac() const;

  Vectorized<c10::Half> operator==(const Vectorized<c10::Half>& other) const {
    return map2_bitmask_with_vec_float_method(
        other, &Vectorized<float>::operator==);
  }
  Vectorized<c10::Half> operator!=(const Vectorized<c10::Half>& other) const {
    return map2_bitmask_with_vec_float_method(
        other, &Vectorized<float>::operator!=);
  }
  Vectorized<c10::Half> operator<(const Vectorized<c10::Half>& other) const {
    return map2_bitmask_with_vec_float_method(
        other, &Vectorized<float>::operator<);
  }
  Vectorized<c10::Half> operator<=(const Vectorized<c10::Half>& other) const {
    return map2_bitmask_with_vec_float_method(
        other, &Vectorized<float>::operator<=);
  }
  Vectorized<c10::Half> operator>(const Vectorized<c10::Half>& other) const {
    return map2_bitmask_with_vec_float_method(
        other, &Vectorized<float>::operator>);
  }
  Vectorized<c10::Half> operator>=(const Vectorized<c10::Half>& other) const {
    return map2_bitmask_with_vec_float_method(
        other, &Vectorized<float>::operator>=);
  }

  Vectorized<c10::Half> eq(const Vectorized<c10::Half>& other) const;
  Vectorized<c10::Half> ne(const Vectorized<c10::Half>& other) const;
  Vectorized<c10::Half> gt(const Vectorized<c10::Half>& other) const;
  Vectorized<c10::Half> ge(const Vectorized<c10::Half>& other) const;
  Vectorized<c10::Half> lt(const Vectorized<c10::Half>& other) const;
  Vectorized<c10::Half> le(const Vectorized<c10::Half>& other) const;
};

inline std::tuple<Vectorized<float>, Vectorized<float>> convert_half_float(
    const Vectorized<c10::Half>& a) {
  static_assert(Vectorized<c10::Half>::size() == 2 * Vectorized<float>::size());
  const __m128i x = a;
  return {
      Vectorized<float>(__lsx_vfcvtl_s_h(x)),
      Vectorized<float>(__lsx_vfcvth_s_h(x))};
}

inline Vectorized<c10::Half> convert_float_half(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  static_assert(Vectorized<c10::Half>::size() == 2 * Vectorized<float>::size());
  return Vectorized<c10::Half>(__lsx_vfcvt_h_s((vec_t)b, (vec_t)a));
}

template <typename Op>
Vectorized<c10::Half> binary_operator_via_float(
    Op op,
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  const auto [a_float_low, a_float_high] = convert_half_float(a);
  const auto [b_float_low, b_float_high] = convert_half_float(b);
  return convert_float_half(
      op(a_float_low, b_float_low), op(a_float_high, b_float_high));
}

template <typename Op>
Vectorized<c10::Half> ternary_operator_via_float(
    Op op,
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b,
    const Vectorized<c10::Half>& c) {
  const auto [a_float_low, a_float_high] = convert_half_float(a);
  const auto [b_float_low, b_float_high] = convert_half_float(b);
  const auto [c_float_low, c_float_high] = convert_half_float(c);
  return convert_float_half(
      op(a_float_low, b_float_low, c_float_low),
      op(a_float_high, b_float_high, c_float_high));
}

template <>
Vectorized<c10::Half> inline operator+(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  return binary_operator_via_float(std::plus<Vectorized<float>>(), a, b);
}

template <>
Vectorized<c10::Half> inline operator-(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  return binary_operator_via_float(std::minus<Vectorized<float>>(), a, b);
}

template <>
Vectorized<c10::Half> inline operator*(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  return binary_operator_via_float(std::multiplies<Vectorized<float>>(), a, b);
}

template <>
Vectorized<c10::Half> inline operator/(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  return binary_operator_via_float(std::divides<Vectorized<float>>(), a, b);
}

// frac. Implement this here so we can use subtraction.
inline Vectorized<c10::Half> Vectorized<c10::Half>::frac() const {
  return *this - this->trunc();
}

// Implements the IEEE 754 201X maximum operation, which propagates NaN.
template <>
Vectorized<c10::Half> inline maximum(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  return binary_operator_via_float(
      static_cast<Vectorized<float> (*)(
          const Vectorized<float>&, const Vectorized<float>&)>(&maximum),
      a,
      b);
}

// Implements the IEEE 754 201X minimum operation, which propagates NaN.
template <>
Vectorized<c10::Half> inline minimum(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  return binary_operator_via_float(
      static_cast<Vectorized<float> (*)(
          const Vectorized<float>&, const Vectorized<float>&)>(&minimum),
      a,
      b);
}

template <>
Vectorized<c10::Half> inline clamp(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& min,
    const Vectorized<c10::Half>& max) {
  return minimum(max, maximum(min, a));
}

template <>
Vectorized<c10::Half> inline clamp_max(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& max) {
  return minimum(max, a);
}

template <>
Vectorized<c10::Half> inline clamp_min(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& min) {
  return maximum(min, a);
}

template <>
Vectorized<c10::Half> inline operator&(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  return Vectorized<c10::Half>(__lsx_vand_v((__m128i)a, (__m128i)b));
}

template <>
Vectorized<c10::Half> inline operator|(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  return Vectorized<c10::Half>(__lsx_vor_v((__m128i)a, (__m128i)b));
}

template <>
Vectorized<c10::Half> inline operator^(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  return Vectorized<c10::Half>(__lsx_vxor_v((__m128i)a, (__m128i)b));
}

inline Vectorized<c10::Half> Vectorized<c10::Half>::eq(
    const Vectorized<c10::Half>& other) const {
  return (*this == other) & Vectorized<c10::Half>(c10::Half(1));
}

inline Vectorized<c10::Half> Vectorized<c10::Half>::ne(
    const Vectorized<c10::Half>& other) const {
  return (*this != other) & Vectorized<c10::Half>(c10::Half(1));
}

inline Vectorized<c10::Half> Vectorized<c10::Half>::gt(
    const Vectorized<c10::Half>& other) const {
  return (*this > other) & Vectorized<c10::Half>(c10::Half(1));
}

inline Vectorized<c10::Half> Vectorized<c10::Half>::ge(
    const Vectorized<c10::Half>& other) const {
  return (*this >= other) & Vectorized<c10::Half>(c10::Half(1));
}

inline Vectorized<c10::Half> Vectorized<c10::Half>::lt(
    const Vectorized<c10::Half>& other) const {
  return (*this < other) & Vectorized<c10::Half>(c10::Half(1));
}

inline Vectorized<c10::Half> Vectorized<c10::Half>::le(
    const Vectorized<c10::Half>& other) const {
  return (*this <= other) & Vectorized<c10::Half>(c10::Half(1));
}

template <>
Vectorized<c10::Half> inline fmadd(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b,
    const Vectorized<c10::Half>& c) {
  return ternary_operator_via_float(
      static_cast<Vectorized<float> (*)(
          const Vectorized<float>&,
          const Vectorized<float>&,
          const Vectorized<float>&)>(&fmadd),
      a,
      b,
      c);
}

template <>
Vectorized<c10::Half> inline fnmadd(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b,
    const Vectorized<c10::Half>& c) {
  return ternary_operator_via_float(
      static_cast<Vectorized<float> (*)(
          const Vectorized<float>&,
          const Vectorized<float>&,
          const Vectorized<float>&)>(&fnmadd),
      a,
      b,
      c);
}

template <>
Vectorized<c10::Half> inline fmsub(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b,
    const Vectorized<c10::Half>& c) {
  return ternary_operator_via_float(
      static_cast<Vectorized<float> (*)(
          const Vectorized<float>&,
          const Vectorized<float>&,
          const Vectorized<float>&)>(&fmsub),
      a,
      b,
      c);
}

template <>
Vectorized<c10::Half> inline fnmsub(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b,
    const Vectorized<c10::Half>& c) {
  return ternary_operator_via_float(
      static_cast<Vectorized<float> (*)(
          const Vectorized<float>&,
          const Vectorized<float>&,
          const Vectorized<float>&)>(&fnmsub),
      a,
      b,
      c);
}

inline void load_fp32_from_fp16(const c10::Half* data, Vectorized<float>& out) {
  const auto converted =
      convert_half_float(Vectorized<c10::Half>::loadu(data, 4));
  out = std::get<0>(converted);
}

inline void load_fp32_from_fp16(
    const c10::Half* data,
    Vectorized<float>& out1,
    Vectorized<float>& out2) {
  const auto [low, high] =
      convert_half_float(Vectorized<c10::Half>::loadu(data));
  out1 = low;
  out2 = high;
}

} // namespace CPU_CAPABILITY
} // namespace at::vec

#endif // defined(CPU_CAPABILITY_LSX)

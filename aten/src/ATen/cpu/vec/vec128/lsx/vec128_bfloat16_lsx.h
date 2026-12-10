#pragma once

// LSX implementation of Vectorized<c10::BFloat16>.

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/intrinsics.h>
#include <ATen/cpu/vec/vec128/lsx/vec128_reduced_precision_common_lsx.h>
#include <ATen/cpu/vec/vec_base.h>
#include <c10/util/BFloat16.h>
#include <c10/util/irange.h>

#include <tuple>

#if defined(CPU_CAPABILITY_LSX)

namespace at::vec {
// See Note [CPU_CAPABILITY namespace]
inline namespace CPU_CAPABILITY {

inline vec_t lsx_bfloat16_low_to_float(__m128i values) {
  __at_align__ uint16_t lanes[8];
  __at_align__ float out[4];
  __lsx_vst(values, lanes, 0);
  for (const auto i : c10::irange(4)) {
    const uint32_t bits = static_cast<uint32_t>(lanes[i]) << 16;
    std::memcpy(&out[i], &bits, sizeof(bits));
  }
  return (vec_t)__lsx_vld(out, 0);
}

inline vec_t lsx_bfloat16_high_to_float(__m128i values) {
  __at_align__ uint16_t lanes[8];
  __at_align__ float out[4];
  __lsx_vst(values, lanes, 0);
  for (const auto i : c10::irange(4)) {
    const uint32_t bits = static_cast<uint32_t>(lanes[4 + i]) << 16;
    std::memcpy(&out[i], &bits, sizeof(bits));
  }
  return (vec_t)__lsx_vld(out, 0);
}

inline __m128i lsx_float_to_bfloat16(vec_t values) {
  const __m128i bits = (__m128i)values;
  const __m128i round_bit =
      __lsx_vand_v(__lsx_vsrli_w(bits, 16), __lsx_vreplgr2vr_w(1));
  const __m128i bias = __lsx_vadd_w(round_bit, __lsx_vreplgr2vr_w(0x7FFF));
  const __m128i rounded = __lsx_vsrli_w(__lsx_vadd_w(bits, bias), 16);
  const __m128i abs_bits = __lsx_vand_v(bits, __lsx_vreplgr2vr_w(0x7FFFFFFF));
  const __m128i nan_mask =
      __lsx_vslt_wu(__lsx_vreplgr2vr_w(0x7F800000), abs_bits);
  // Match c10::BFloat16(float): every NaN becomes the canonical quiet NaN.
  return lsx_bitsel_16(rounded, __lsx_vreplgr2vr_w(0x00007FC0), nan_mask);
}

template <>
struct is_vec_specialized_for<c10::BFloat16> : std::bool_constant<true> {};

template <>
class Vectorized<c10::BFloat16>
    : public Vectorized16<c10::BFloat16, Vectorized<c10::BFloat16>> {
  using Base = Vectorized16<c10::BFloat16, Vectorized<c10::BFloat16>>;
  friend Base;

 private:
  Vectorized<c10::BFloat16> map_with_vec_float_method(
      Vectorized<float> (Vectorized<float>::*m)() const) const {
    const Vectorized<float> low(lsx_bfloat16_low_to_float(values));
    const Vectorized<float> high(lsx_bfloat16_high_to_float(values));
    const Vectorized<float> result_low = (low.*m)();
    const Vectorized<float> result_high = (high.*m)();
    return Vectorized<c10::BFloat16>(lsx_pack_low_u16(
        lsx_float_to_bfloat16(result_low), lsx_float_to_bfloat16(result_high)));
  }

  Vectorized<c10::BFloat16> map2_with_vec_float_method(
      const Vectorized<c10::BFloat16>& second,
      Vectorized<float> (Vectorized<float>::*m)(const Vectorized<float>&)
          const) const {
    const Vectorized<float> low(lsx_bfloat16_low_to_float(values));
    const Vectorized<float> high(lsx_bfloat16_high_to_float(values));
    const Vectorized<float> second_low(
        lsx_bfloat16_low_to_float(second.values));
    const Vectorized<float> second_high(
        lsx_bfloat16_high_to_float(second.values));
    const Vectorized<float> result_low = (low.*m)(second_low);
    const Vectorized<float> result_high = (high.*m)(second_high);
    return Vectorized<c10::BFloat16>(lsx_pack_low_u16(
        lsx_float_to_bfloat16(result_low), lsx_float_to_bfloat16(result_high)));
  }

  Vectorized<c10::BFloat16> map2_bitmask_with_vec_float_method(
      const Vectorized<c10::BFloat16>& second,
      Vectorized<float> (Vectorized<float>::*m)(const Vectorized<float>&)
          const) const {
    const Vectorized<float> low(lsx_bfloat16_low_to_float(values));
    const Vectorized<float> high(lsx_bfloat16_high_to_float(values));
    const Vectorized<float> second_low(
        lsx_bfloat16_low_to_float(second.values));
    const Vectorized<float> second_high(
        lsx_bfloat16_high_to_float(second.values));
    const Vectorized<float> result_low = (low.*m)(second_low);
    const Vectorized<float> result_high = (high.*m)(second_high);
    // Narrow comparison bitmasks as bits, not as floating-point values.
    return Vectorized<c10::BFloat16>(lsx_pack_low_u16(
        (__m128i)(vec_t)result_low, (__m128i)(vec_t)result_high));
  }

 public:
  using Base::Base;

  Vectorized() = default;
  Vectorized(c10::BFloat16 val) : Base(lsx_splat_16(val.x)) {}
  Vectorized(float val) : Vectorized(c10::BFloat16(val)) {}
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

  Vectorized<c10::BFloat16> frac() const;

  Vectorized<c10::BFloat16> operator==(
      const Vectorized<c10::BFloat16>& other) const {
    return map2_bitmask_with_vec_float_method(
        other, &Vectorized<float>::operator==);
  }
  Vectorized<c10::BFloat16> operator!=(
      const Vectorized<c10::BFloat16>& other) const {
    return map2_bitmask_with_vec_float_method(
        other, &Vectorized<float>::operator!=);
  }
  Vectorized<c10::BFloat16> operator<(
      const Vectorized<c10::BFloat16>& other) const {
    return map2_bitmask_with_vec_float_method(
        other, &Vectorized<float>::operator<);
  }
  Vectorized<c10::BFloat16> operator<=(
      const Vectorized<c10::BFloat16>& other) const {
    return map2_bitmask_with_vec_float_method(
        other, &Vectorized<float>::operator<=);
  }
  Vectorized<c10::BFloat16> operator>(
      const Vectorized<c10::BFloat16>& other) const {
    return map2_bitmask_with_vec_float_method(
        other, &Vectorized<float>::operator>);
  }
  Vectorized<c10::BFloat16> operator>=(
      const Vectorized<c10::BFloat16>& other) const {
    return map2_bitmask_with_vec_float_method(
        other, &Vectorized<float>::operator>=);
  }

  Vectorized<c10::BFloat16> eq(const Vectorized<c10::BFloat16>& other) const;
  Vectorized<c10::BFloat16> ne(const Vectorized<c10::BFloat16>& other) const;
  Vectorized<c10::BFloat16> gt(const Vectorized<c10::BFloat16>& other) const;
  Vectorized<c10::BFloat16> ge(const Vectorized<c10::BFloat16>& other) const;
  Vectorized<c10::BFloat16> lt(const Vectorized<c10::BFloat16>& other) const;
  Vectorized<c10::BFloat16> le(const Vectorized<c10::BFloat16>& other) const;
};

inline std::tuple<Vectorized<float>, Vectorized<float>> convert_bfloat16_float(
    const Vectorized<c10::BFloat16>& a) {
  static_assert(
      Vectorized<c10::BFloat16>::size() == 2 * Vectorized<float>::size());
  const __m128i x = a;
  return {
      Vectorized<float>(lsx_bfloat16_low_to_float(x)),
      Vectorized<float>(lsx_bfloat16_high_to_float(x))};
}

inline Vectorized<c10::BFloat16> convert_float_bfloat16(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  static_assert(
      Vectorized<c10::BFloat16>::size() == 2 * Vectorized<float>::size());
  return Vectorized<c10::BFloat16>(
      lsx_pack_low_u16(lsx_float_to_bfloat16(a), lsx_float_to_bfloat16(b)));
}

template <typename Op>
Vectorized<c10::BFloat16> binary_operator_via_float(
    Op op,
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  const auto [a_float_low, a_float_high] = convert_bfloat16_float(a);
  const auto [b_float_low, b_float_high] = convert_bfloat16_float(b);
  return convert_float_bfloat16(
      op(a_float_low, b_float_low), op(a_float_high, b_float_high));
}

template <typename Op>
Vectorized<c10::BFloat16> ternary_operator_via_float(
    Op op,
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b,
    const Vectorized<c10::BFloat16>& c) {
  const auto [a_float_low, a_float_high] = convert_bfloat16_float(a);
  const auto [b_float_low, b_float_high] = convert_bfloat16_float(b);
  const auto [c_float_low, c_float_high] = convert_bfloat16_float(c);
  return convert_float_bfloat16(
      op(a_float_low, b_float_low, c_float_low),
      op(a_float_high, b_float_high, c_float_high));
}

template <>
Vectorized<c10::BFloat16> inline operator+(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  return binary_operator_via_float(std::plus<Vectorized<float>>(), a, b);
}

template <>
Vectorized<c10::BFloat16> inline operator-(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  return binary_operator_via_float(std::minus<Vectorized<float>>(), a, b);
}

template <>
Vectorized<c10::BFloat16> inline operator*(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  return binary_operator_via_float(std::multiplies<Vectorized<float>>(), a, b);
}

template <>
Vectorized<c10::BFloat16> inline operator/(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  return binary_operator_via_float(std::divides<Vectorized<float>>(), a, b);
}

// frac. Implement this here so we can use subtraction.
inline Vectorized<c10::BFloat16> Vectorized<c10::BFloat16>::frac() const {
  return *this - this->trunc();
}

// Implements the IEEE 754 201X maximum operation, which propagates NaN.
template <>
Vectorized<c10::BFloat16> inline maximum(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  return binary_operator_via_float(
      static_cast<Vectorized<float> (*)(
          const Vectorized<float>&, const Vectorized<float>&)>(&maximum),
      a,
      b);
}

// Implements the IEEE 754 201X minimum operation, which propagates NaN.
template <>
Vectorized<c10::BFloat16> inline minimum(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  return binary_operator_via_float(
      static_cast<Vectorized<float> (*)(
          const Vectorized<float>&, const Vectorized<float>&)>(&minimum),
      a,
      b);
}

template <>
Vectorized<c10::BFloat16> inline clamp(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& min,
    const Vectorized<c10::BFloat16>& max) {
  return minimum(max, maximum(min, a));
}

template <>
Vectorized<c10::BFloat16> inline clamp_max(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& max) {
  return minimum(max, a);
}

template <>
Vectorized<c10::BFloat16> inline clamp_min(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& min) {
  return maximum(min, a);
}

template <>
Vectorized<c10::BFloat16> inline operator&(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  return Vectorized<c10::BFloat16>(__lsx_vand_v((__m128i)a, (__m128i)b));
}

template <>
Vectorized<c10::BFloat16> inline operator|(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  return Vectorized<c10::BFloat16>(__lsx_vor_v((__m128i)a, (__m128i)b));
}

template <>
Vectorized<c10::BFloat16> inline operator^(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  return Vectorized<c10::BFloat16>(__lsx_vxor_v((__m128i)a, (__m128i)b));
}

inline Vectorized<c10::BFloat16> Vectorized<c10::BFloat16>::eq(
    const Vectorized<c10::BFloat16>& other) const {
  return (*this == other) & Vectorized<c10::BFloat16>(c10::BFloat16(1));
}

inline Vectorized<c10::BFloat16> Vectorized<c10::BFloat16>::ne(
    const Vectorized<c10::BFloat16>& other) const {
  return (*this != other) & Vectorized<c10::BFloat16>(c10::BFloat16(1));
}

inline Vectorized<c10::BFloat16> Vectorized<c10::BFloat16>::gt(
    const Vectorized<c10::BFloat16>& other) const {
  return (*this > other) & Vectorized<c10::BFloat16>(c10::BFloat16(1));
}

inline Vectorized<c10::BFloat16> Vectorized<c10::BFloat16>::ge(
    const Vectorized<c10::BFloat16>& other) const {
  return (*this >= other) & Vectorized<c10::BFloat16>(c10::BFloat16(1));
}

inline Vectorized<c10::BFloat16> Vectorized<c10::BFloat16>::lt(
    const Vectorized<c10::BFloat16>& other) const {
  return (*this < other) & Vectorized<c10::BFloat16>(c10::BFloat16(1));
}

inline Vectorized<c10::BFloat16> Vectorized<c10::BFloat16>::le(
    const Vectorized<c10::BFloat16>& other) const {
  return (*this <= other) & Vectorized<c10::BFloat16>(c10::BFloat16(1));
}

template <>
Vectorized<c10::BFloat16> inline fmadd(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b,
    const Vectorized<c10::BFloat16>& c) {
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
Vectorized<c10::BFloat16> inline fnmadd(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b,
    const Vectorized<c10::BFloat16>& c) {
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
Vectorized<c10::BFloat16> inline fmsub(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b,
    const Vectorized<c10::BFloat16>& c) {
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
Vectorized<c10::BFloat16> inline fnmsub(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b,
    const Vectorized<c10::BFloat16>& c) {
  return ternary_operator_via_float(
      static_cast<Vectorized<float> (*)(
          const Vectorized<float>&,
          const Vectorized<float>&,
          const Vectorized<float>&)>(&fnmsub),
      a,
      b,
      c);
}

inline void load_fp32_from_bf16(
    const c10::BFloat16* data,
    Vectorized<float>& out) {
  const auto converted =
      convert_bfloat16_float(Vectorized<c10::BFloat16>::loadu(data, 4));
  out = std::get<0>(converted);
}

inline void load_fp32_from_bf16(
    const c10::BFloat16* data,
    Vectorized<float>& out1,
    Vectorized<float>& out2) {
  const auto [low, high] =
      convert_bfloat16_float(Vectorized<c10::BFloat16>::loadu(data));
  out1 = low;
  out2 = high;
}

} // namespace CPU_CAPABILITY
} // namespace at::vec

#endif // defined(CPU_CAPABILITY_LSX)

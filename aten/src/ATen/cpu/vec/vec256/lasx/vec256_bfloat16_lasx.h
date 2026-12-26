#pragma once

// LASX implementation of Vectorized<c10::BFloat16>.

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/intrinsics.h>
#include <ATen/cpu/vec/vec256/lasx/vec256_reduced_precision_common_lasx.h>
#include <ATen/cpu/vec/vec_base.h>
#include <c10/util/BFloat16.h>
#include <c10/util/irange.h>

#include <tuple>

#if defined(CPU_CAPABILITY_LASX)

namespace at::vec {
// See Note [CPU_CAPABILITY namespace]
inline namespace CPU_CAPABILITY {

inline std::pair<Vectorized<float>, Vectorized<float>> lasx_bfloat16_to_float(
    __m256i values) {
  const __m256i vp = __lasx_xvpermi_d(values, 0xD8);
  const __m256i zero = __lasx_xvldi(0);
  return {
      Vectorized<float>((vec_t)__lasx_xvilvl_h(vp, zero)),
      Vectorized<float>((vec_t)__lasx_xvilvh_h(vp, zero))};
}

inline __m256i lasx_float_to_bfloat16(vec_t values) {
  const __m256i bits = (__m256i)values;
  const __m256i round_bit =
      __lasx_xvand_v(__lasx_xvsrli_w(bits, 16), __lasx_xvreplgr2vr_w(1));
  const __m256i bias = __lasx_xvadd_w(round_bit, __lasx_xvreplgr2vr_w(0x7FFF));
  const __m256i rounded = __lasx_xvsrli_w(__lasx_xvadd_w(bits, bias), 16);
  const __m256i abs_bits =
      __lasx_xvand_v(bits, __lasx_xvreplgr2vr_w(0x7FFFFFFF));
  const __m256i nan_mask =
      __lasx_xvslt_wu(__lasx_xvreplgr2vr_w(0x7F800000), abs_bits);
  // Match c10::BFloat16(float): every NaN becomes the canonical quiet NaN.
  return lasx_bitsel_16(rounded, __lasx_xvreplgr2vr_w(0x00007FC0), nan_mask);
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
    const auto [low_f, high_f] = lasx_bfloat16_to_float(values);
    const Vectorized<float> result_low = (Vectorized<float>(low_f).*m)();
    const Vectorized<float> result_high = (Vectorized<float>(high_f).*m)();
    return Vectorized<c10::BFloat16>(lasx_pack_low_u16(
        lasx_float_to_bfloat16((vec_t)result_low),
        lasx_float_to_bfloat16((vec_t)result_high)));
  }

  Vectorized<c10::BFloat16> map2_with_vec_float_method(
      const Vectorized<c10::BFloat16>& second,
      Vectorized<float> (Vectorized<float>::*m)(const Vectorized<float>&)
          const) const {
    const auto [low_f, high_f] = lasx_bfloat16_to_float(values);
    const auto [sec_low_f, sec_high_f] = lasx_bfloat16_to_float(second.values);
    const Vectorized<float> result_low =
        (Vectorized<float>(low_f).*m)(Vectorized<float>(sec_low_f));
    const Vectorized<float> result_high =
        (Vectorized<float>(high_f).*m)(Vectorized<float>(sec_high_f));
    return Vectorized<c10::BFloat16>(lasx_pack_low_u16(
        lasx_float_to_bfloat16((vec_t)result_low),
        lasx_float_to_bfloat16((vec_t)result_high)));
  }

  Vectorized<c10::BFloat16> map2_bitmask_with_vec_float_method(
      const Vectorized<c10::BFloat16>& second,
      Vectorized<float> (Vectorized<float>::*m)(const Vectorized<float>&)
          const) const {
    const auto [low_f, high_f] = lasx_bfloat16_to_float(values);
    const auto [sec_low_f, sec_high_f] = lasx_bfloat16_to_float(second.values);
    const Vectorized<float> result_low =
        (Vectorized<float>(low_f).*m)(Vectorized<float>(sec_low_f));
    const Vectorized<float> result_high =
        (Vectorized<float>(high_f).*m)(Vectorized<float>(sec_high_f));
    return Vectorized<c10::BFloat16>(lasx_pack_low_u16(
        (__m256i)(vec_t)result_low, (__m256i)(vec_t)result_high));
  }

 public:
  using Base::Base;

  Vectorized() = default;
  Vectorized(c10::BFloat16 val) : Base(lasx_splat_16(val.x)) {}
  Vectorized(float val) : Vectorized(c10::BFloat16(val)) {}
  template <
      typename... Args,
      typename = std::enable_if_t<(sizeof...(Args) == size())>>
  Vectorized(Args... vals) : Base() {
    const uint16_t tmp[16] = {c10::BFloat16(vals).x...};
    values = lasx_loadu_16(tmp);
  }
  Vectorized(value_type (&arr)[16]) : Base(lasx_loadu_16(arr)) {}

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
  const auto [low, high] = lasx_bfloat16_to_float(a);
  return {Vectorized<float>(low), Vectorized<float>(high)};
}

inline Vectorized<c10::BFloat16> convert_float_bfloat16(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  static_assert(
      Vectorized<c10::BFloat16>::size() == 2 * Vectorized<float>::size());
  return Vectorized<c10::BFloat16>(lasx_pack_low_u16(
      lasx_float_to_bfloat16((vec_t)a), lasx_float_to_bfloat16((vec_t)b)));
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

inline Vectorized<c10::BFloat16> Vectorized<c10::BFloat16>::frac() const {
  return *this - this->trunc();
}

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
  return Vectorized<c10::BFloat16>(__lasx_xvand_v((__m256i)a, (__m256i)b));
}

template <>
Vectorized<c10::BFloat16> inline operator|(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  return Vectorized<c10::BFloat16>(__lasx_xvor_v((__m256i)a, (__m256i)b));
}

template <>
Vectorized<c10::BFloat16> inline operator^(
    const Vectorized<c10::BFloat16>& a,
    const Vectorized<c10::BFloat16>& b) {
  return Vectorized<c10::BFloat16>(__lasx_xvxor_v((__m256i)a, (__m256i)b));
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
  const auto converted = convert_bfloat16_float(
      Vectorized<c10::BFloat16>::loadu(data, Vectorized<float>::size()));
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

#endif // defined(CPU_CAPABILITY_LASX)

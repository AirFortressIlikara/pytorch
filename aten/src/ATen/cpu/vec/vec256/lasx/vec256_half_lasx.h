#pragma once

// LASX implementation of Vectorized<c10::Half>.

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/intrinsics.h>
#include <ATen/cpu/vec/vec256/lasx/vec256_reduced_precision_common_lasx.h>
#include <ATen/cpu/vec/vec_base.h>
#include <c10/util/Half.h>
#include <c10/util/irange.h>

#include <tuple>

#if defined(CPU_CAPABILITY_LASX)

namespace at::vec {
// See Note [CPU_CAPABILITY namespace]
inline namespace CPU_CAPABILITY {

inline std::pair<Vectorized<float>, Vectorized<float>> lasx_half_to_float(
    __m256i x) {
  // xvfcvtl.s.h / xvfcvth.s.h operate per 128-bit half; pre-permuting the
  // 64-bit chunks with 0xD8 puts lanes 0..7 in the low halves and 8..15 in the
  // high halves of the two 128-bit lanes.
  const __m256i vp = __lasx_xvpermi_d(x, 0xD8);
  return {
      Vectorized<float>(__lasx_xvfcvtl_s_h(vp)),
      Vectorized<float>(__lasx_xvfcvth_s_h(vp))};
}

inline __m256i lasx_float_to_half(__m256 low, __m256 high) {
  return __lasx_xvpermi_d(__lasx_xvfcvt_h_s(high, low), 0xD8);
}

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
    const auto [low_f, high_f] = lasx_half_to_float(values);
    const Vectorized<float> result_low = (Vectorized<float>(low_f).*m)();
    const Vectorized<float> result_high = (Vectorized<float>(high_f).*m)();
    return Vectorized<c10::Half>(
        lasx_float_to_half((vec_t)result_low, (vec_t)result_high));
  }

  Vectorized<c10::Half> map2_with_vec_float_method(
      const Vectorized<c10::Half>& second,
      Vectorized<float> (Vectorized<float>::*m)(const Vectorized<float>&)
          const) const {
    const auto [low_f, high_f] = lasx_half_to_float(values);
    const auto [sec_low_f, sec_high_f] = lasx_half_to_float(second.values);
    const Vectorized<float> result_low =
        (Vectorized<float>(low_f).*m)(Vectorized<float>(sec_low_f));
    const Vectorized<float> result_high =
        (Vectorized<float>(high_f).*m)(Vectorized<float>(sec_high_f));
    return Vectorized<c10::Half>(
        lasx_float_to_half((vec_t)result_low, (vec_t)result_high));
  }

  Vectorized<c10::Half> map2_bitmask_with_vec_float_method(
      const Vectorized<c10::Half>& second,
      Vectorized<float> (Vectorized<float>::*m)(const Vectorized<float>&)
          const) const {
    const auto [low_f, high_f] = lasx_half_to_float(values);
    const auto [sec_low_f, sec_high_f] = lasx_half_to_float(second.values);
    const Vectorized<float> result_low =
        (Vectorized<float>(low_f).*m)(Vectorized<float>(sec_low_f));
    const Vectorized<float> result_high =
        (Vectorized<float>(high_f).*m)(Vectorized<float>(sec_high_f));
    return Vectorized<c10::Half>(lasx_pack_low_u16(
        (__m256i)(vec_t)result_low, (__m256i)(vec_t)result_high));
  }

 public:
  using Base::Base;

  Vectorized() = default;
  Vectorized(c10::Half val) : Base(lasx_splat_16(val.x)) {}
  Vectorized(float val) : Vectorized(c10::Half(val)) {}
  template <
      typename... Args,
      typename = std::enable_if_t<(sizeof...(Args) == size())>>
  Vectorized(Args... vals) : Base() {
    const uint16_t tmp[16] = {c10::Half(vals).x...};
    values = lasx_loadu_16(tmp);
  }
  Vectorized(value_type (&arr)[16]) : Base(lasx_loadu_16(arr)) {}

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
  const auto [low, high] = lasx_half_to_float(a);
  return {Vectorized<float>(low), Vectorized<float>(high)};
}

inline Vectorized<c10::Half> convert_float_half(
    const Vectorized<float>& a,
    const Vectorized<float>& b) {
  static_assert(Vectorized<c10::Half>::size() == 2 * Vectorized<float>::size());
  return Vectorized<c10::Half>(lasx_float_to_half((vec_t)a, (vec_t)b));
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

inline Vectorized<c10::Half> Vectorized<c10::Half>::frac() const {
  return *this - this->trunc();
}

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
  return Vectorized<c10::Half>(__lasx_xvand_v((__m256i)a, (__m256i)b));
}

template <>
Vectorized<c10::Half> inline operator|(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  return Vectorized<c10::Half>(__lasx_xvor_v((__m256i)a, (__m256i)b));
}

template <>
Vectorized<c10::Half> inline operator^(
    const Vectorized<c10::Half>& a,
    const Vectorized<c10::Half>& b) {
  return Vectorized<c10::Half>(__lasx_xvxor_v((__m256i)a, (__m256i)b));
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
  const auto converted = convert_half_float(
      Vectorized<c10::Half>::loadu(data, Vectorized<float>::size()));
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

#endif // defined(CPU_CAPABILITY_LASX)

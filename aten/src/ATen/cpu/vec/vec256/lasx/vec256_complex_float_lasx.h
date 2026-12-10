#pragma once

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/intrinsics.h>
#include <ATen/cpu/vec/vec256/lasx/vec256_float_lasx.h>
#include <ATen/cpu/vec/vec_base.h>
#include <c10/util/complex.h>
#include <c10/util/irange.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(CPU_CAPABILITY_LASX)

namespace at::vec {
// See Note [CPU_CAPABILITY namespace]
inline namespace CPU_CAPABILITY {

template <>
struct is_vec_specialized_for<c10::complex<float>> : std::bool_constant<true> {
};

template <>
class Vectorized<c10::complex<float>> {
 private:
  Vectorized<float> values;

 public:
  using value_type = c10::complex<float>;
  using inner_type = Vectorized<float>;
  using size_type = int;

  static constexpr size_type size() {
    return 4;
  }

  Vectorized() = default;
  Vectorized(vec_t v) : values(v) {}
  Vectorized(value_type val)
      : values(
            val.real(),
            val.imag(),
            val.real(),
            val.imag(),
            val.real(),
            val.imag(),
            val.real(),
            val.imag()) {}
  Vectorized(value_type val0, value_type val1, value_type val2, value_type val3)
      : values(
            val0.real(),
            val0.imag(),
            val1.real(),
            val1.imag(),
            val2.real(),
            val2.imag(),
            val3.real(),
            val3.imag()) {}
  Vectorized(const value_type (&arr)[4])
      : Vectorized(arr[0], arr[1], arr[2], arr[3]) {}

  operator vec_t() const {
    return values;
  }

  const inner_type& vec() const {
    return values;
  }

  const inner_type& data() const {
    return values;
  }

  static inner_type swap_components(const inner_type& v) {
    // xvshuf4i.w shuffles within each 128-bit lane: [0,1,2,3]->[1,0,3,2].
    return inner_type((vec_t)__lasx_xvshuf4i_w((__m256i)(vec_t)v, 0xB1));
  }

  template <int64_t mask>
  static Vectorized<value_type> blend(
      const Vectorized<value_type>& a,
      const Vectorized<value_type>& b) {
    static_assert(mask >= 0 && mask < 16, "Unexpected mask value");
    constexpr uint32_t inner_mask = ((mask & 0x1) ? 0x03u : 0x00u) |
        ((mask & 0x2) ? 0x0Cu : 0x00u) | ((mask & 0x4) ? 0x30u : 0x00u) |
        ((mask & 0x8) ? 0xC0u : 0x00u);
    return Vectorized<value_type>(
        inner_type::template blend<inner_mask>(a.values, b.values));
  }

  static Vectorized<value_type> blendv(
      const Vectorized<value_type>& a,
      const Vectorized<value_type>& b,
      const Vectorized<value_type>& mask) {
    const auto inner_mask = mask.values | swap_components(mask.values);
    return Vectorized<value_type>(
        inner_type::blendv(a.values, b.values, inner_mask));
  }

  template <typename step_t>
  static Vectorized<value_type> arange(
      value_type base = 0.,
      step_t step = static_cast<step_t>(1)) {
    return Vectorized<value_type>(
        base,
        base + step,
        base + value_type(2) * step,
        base + value_type(3) * step);
  }

  static Vectorized<value_type> set(
      const Vectorized<value_type>& a,
      const Vectorized<value_type>& b,
      int64_t count = size()) {
    switch (count) {
      case 0:
        return a;
      case 1:
        return blend<0x1>(a, b);
      case 2:
        return blend<0x3>(a, b);
      case 3:
        return blend<0x7>(a, b);
    }
    return count < 0 ? a : b;
  }

  static Vectorized<value_type> loadu(const void* ptr, int64_t count = size()) {
    const int64_t n = std::clamp<int64_t>(count, 0, size());
    if (n == 0) {
      return Vectorized<value_type>();
    }
    return Vectorized<value_type>(inner_type::loadu(ptr, 2 * n));
  }

  void store(void* ptr, int64_t count = size()) const {
    const int64_t n = std::clamp<int64_t>(count, 0, size());
    if (n != 0) {
      values.store(ptr, 2 * n);
    }
  }

  const value_type& operator[](int idx) const = delete;
  value_type& operator[](int idx) = delete;

  Vectorized<value_type> map(value_type (*const f)(const value_type&)) const {
    __at_align__ value_type tmp[size()];
    store(tmp);
    for (const auto i : c10::irange(size())) {
      tmp[i] = f(tmp[i]);
    }
    return loadu(tmp);
  }

  Vectorized<value_type> map2(
      const Vectorized<value_type>& second,
      value_type (*const f)(const value_type&, const value_type&)) const {
    __at_align__ value_type tmp[size()];
    __at_align__ value_type tmp_second[size()];
    store(tmp);
    second.store(tmp_second);
    for (const auto i : c10::irange(size())) {
      tmp[i] = f(tmp[i], tmp_second[i]);
    }
    return loadu(tmp);
  }

  inner_type abs_2_() const {
    const auto squared = values * values;
    return squared + swap_components(squared);
  }

  inner_type abs_() const {
    __at_align__ value_type tmp[size()];
    store(tmp);
    const float abs0 = std::abs(tmp[0]);
    const float abs1 = std::abs(tmp[1]);
    const float abs2 = std::abs(tmp[2]);
    const float abs3 = std::abs(tmp[3]);
    return inner_type(abs0, abs0, abs1, abs1, abs2, abs2, abs3, abs3);
  }

  Vectorized<value_type> abs() const {
    return map([](const value_type& x) { return value_type(std::abs(x)); });
  }

  Vectorized<value_type> angle() const {
    return map([](const value_type& x) { return value_type(std::arg(x)); });
  }

  Vectorized<value_type> sgn() const {
    return map([](const value_type& x) { return at::native::sgn_impl(x); });
  }

  inner_type real_() const {
    return Vectorized<float>::blend<0xAA>(values, Vectorized<float>(0.0f));
  }

  Vectorized<value_type> real() const {
    return Vectorized<value_type>(real_());
  }

  inner_type imag_() const {
    return Vectorized<float>::blend<0xAA>(
        swap_components(values), Vectorized<float>(0.0f));
  }

  Vectorized<value_type> imag() const {
    return Vectorized<value_type>(imag_());
  }

  inner_type conj_() const {
    return values ^
        inner_type(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
  }

  Vectorized<value_type> conj() const {
    return Vectorized<value_type>(conj_());
  }

  Vectorized<value_type> log() const;
  Vectorized<value_type> log2() const;
  Vectorized<value_type> log10() const;

  Vectorized<value_type> log1p() const {
    return map(std::log1p);
  }

  Vectorized<value_type> asin() const {
    return map(std::asin);
  }

  Vectorized<value_type> acos() const {
    return map(std::acos);
  }

  Vectorized<value_type> atan() const {
    return map(std::atan);
  }

  Vectorized<value_type> atanh() const {
    return map(std::atanh);
  }

  Vectorized<value_type> exp() const {
    return map(std::exp);
  }

  Vectorized<value_type> exp2() const;

  Vectorized<value_type> expm1() const {
    return map(std::expm1);
  }

  Vectorized<value_type> exp_u20() const {
    return exp();
  }

  Vectorized<value_type> fexp_u20() const {
    return exp();
  }

  Vectorized<value_type> sin() const {
    return map(std::sin);
  }

  Vectorized<value_type> sinh() const {
    return map(std::sinh);
  }

  Vectorized<value_type> cos() const {
    return map(std::cos);
  }

  Vectorized<value_type> cosh() const {
    return map(std::cosh);
  }

  Vectorized<value_type> tan() const {
    return map(std::tan);
  }

  Vectorized<value_type> tanh() const {
    return map(std::tanh);
  }

  Vectorized<value_type> ceil() const {
    return Vectorized<value_type>(values.ceil());
  }

  Vectorized<value_type> floor() const {
    return Vectorized<value_type>(values.floor());
  }

  Vectorized<value_type> neg() const {
    return Vectorized<value_type>(values.neg());
  }

  Vectorized<value_type> round() const {
    return Vectorized<value_type>(values.round());
  }

  Vectorized<value_type> trunc() const {
    return Vectorized<value_type>(values.trunc());
  }

  Vectorized<value_type> frac() const {
    return Vectorized<value_type>(values - values.trunc());
  }

  Vectorized<value_type> sqrt() const {
    return map(std::sqrt);
  }

  Vectorized<value_type> reciprocal() const {
    return map([](const value_type& x) { return value_type(1) / x; });
  }

  Vectorized<value_type> rsqrt() const {
    return sqrt().reciprocal();
  }

  Vectorized<value_type> pow(const Vectorized<value_type>& exp) const {
    return map2(exp, std::pow);
  }

  Vectorized<value_type> operator==(const Vectorized<value_type>& other) const {
    return Vectorized<value_type>(values == other.values);
  }

  Vectorized<value_type> operator!=(const Vectorized<value_type>& other) const {
    return Vectorized<value_type>(values != other.values);
  }

  Vectorized<value_type> operator<(
      const Vectorized<value_type>& /*other*/) const {
    TORCH_CHECK(false, "not supported for complex numbers");
  }

  Vectorized<value_type> operator<=(
      const Vectorized<value_type>& /*other*/) const {
    TORCH_CHECK(false, "not supported for complex numbers");
  }

  Vectorized<value_type> operator>(
      const Vectorized<value_type>& /*other*/) const {
    TORCH_CHECK(false, "not supported for complex numbers");
  }

  Vectorized<value_type> operator>=(
      const Vectorized<value_type>& /*other*/) const {
    TORCH_CHECK(false, "not supported for complex numbers");
  }

  Vectorized<value_type> eq(const Vectorized<value_type>& other) const;
  Vectorized<value_type> ne(const Vectorized<value_type>& other) const;

  int zero_mask() const {
    const int cm = values.zero_mask();
    return (((cm & 0x03) == 0x03) ? 0x1 : 0) |
        (((cm & 0x0C) == 0x0C) ? 0x2 : 0) | (((cm & 0x30) == 0x30) ? 0x4 : 0) |
        (((cm & 0xC0) == 0xC0) ? 0x8 : 0);
  }

  Vectorized<value_type> isnan() const {
    const auto component_mask = values.isnan();
    return Vectorized<value_type>(
        component_mask | swap_components(component_mask));
  }

  bool has_inf_nan() const {
    __at_align__ value_type tmp[size()];
    store(tmp);
    for (const auto i : c10::irange(size())) {
      if (_isnan(tmp[i].real()) || _isnan(tmp[i].imag()) ||
          _isinf(tmp[i].real()) || _isinf(tmp[i].imag())) {
        return true;
      }
    }
    return false;
  }

  Vectorized<value_type> or_nan_if(const Vectorized<value_type>& mask) const {
    const auto component_mask = mask.values | swap_components(mask.values);
    return Vectorized<value_type>(values | component_mask);
  }

  value_type reduce_add() const {
    __at_align__ value_type tmp[size()];
    store(tmp);
    return (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
  }

  value_type reduce_max() const {
    __at_align__ value_type tmp[size()];
    store(tmp);
    value_type result = tmp[0];
    for (const auto i : c10::irange(1, size())) {
      const bool result_nan = _isnan(result.real()) || _isnan(result.imag());
      result =
          (result_nan || std::abs(result) > std::abs(tmp[i])) ? result : tmp[i];
    }
    return result;
  }
};

template <>
Vectorized<c10::complex<float>> inline operator+(
    const Vectorized<c10::complex<float>>& a,
    const Vectorized<c10::complex<float>>& b) {
  return Vectorized<c10::complex<float>>(a.vec() + b.vec());
}

template <>
Vectorized<c10::complex<float>> inline operator-(
    const Vectorized<c10::complex<float>>& a,
    const Vectorized<c10::complex<float>>& b) {
  return Vectorized<c10::complex<float>>(a.vec() - b.vec());
}

template <>
Vectorized<c10::complex<float>> inline operator*(
    const Vectorized<c10::complex<float>>& a,
    const Vectorized<c10::complex<float>>& b) {
  const auto ac_bd = a.vec() * b.vec();
  const auto d_c = Vectorized<c10::complex<float>>::swap_components(b.vec()) ^
      Vectorized<float>(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
  const auto ad_bc = a.vec() * d_c;
  const auto real =
      ac_bd - Vectorized<c10::complex<float>>::swap_components(ac_bd);
  const auto imag =
      ad_bc - Vectorized<c10::complex<float>>::swap_components(ad_bc);
  return Vectorized<c10::complex<float>>(Vectorized<float>::blend<0xAA>(
      real, Vectorized<c10::complex<float>>::swap_components(imag)));
}

template <>
Vectorized<c10::complex<float>> inline operator/(
    const Vectorized<c10::complex<float>>& a,
    const Vectorized<c10::complex<float>>& b) {
  __at_align__ c10::complex<float>
      tmp_a[Vectorized<c10::complex<float>>::size()];
  __at_align__ c10::complex<float>
      tmp_b[Vectorized<c10::complex<float>>::size()];
  __at_align__ c10::complex<float> out[Vectorized<c10::complex<float>>::size()];
  a.store(tmp_a);
  b.store(tmp_b);
  for (const auto i : c10::irange(Vectorized<c10::complex<float>>::size())) {
    out[i] = tmp_a[i] / tmp_b[i];
  }
  return Vectorized<c10::complex<float>>::loadu(out);
}

template <>
Vectorized<c10::complex<float>> inline operator&(
    const Vectorized<c10::complex<float>>& a,
    const Vectorized<c10::complex<float>>& b) {
  return Vectorized<c10::complex<float>>(a.vec() & b.vec());
}

template <>
Vectorized<c10::complex<float>> inline operator|(
    const Vectorized<c10::complex<float>>& a,
    const Vectorized<c10::complex<float>>& b) {
  return Vectorized<c10::complex<float>>(a.vec() | b.vec());
}

template <>
Vectorized<c10::complex<float>> inline operator^(
    const Vectorized<c10::complex<float>>& a,
    const Vectorized<c10::complex<float>>& b) {
  return Vectorized<c10::complex<float>>(a.vec() ^ b.vec());
}

inline Vectorized<c10::complex<float>> Vectorized<c10::complex<float>>::log()
    const {
  return map(std::log);
}

inline Vectorized<c10::complex<float>> Vectorized<c10::complex<float>>::log2()
    const {
  return log() / Vectorized<c10::complex<float>>(c10::ln_2<float>);
}

inline Vectorized<c10::complex<float>> Vectorized<c10::complex<float>>::log10()
    const {
  return map(std::log10);
}

inline Vectorized<c10::complex<float>> Vectorized<c10::complex<float>>::exp2()
    const {
  return (*this * Vectorized<c10::complex<float>>(c10::ln_2<float>)).exp();
}

inline Vectorized<c10::complex<float>> Vectorized<c10::complex<float>>::eq(
    const Vectorized<c10::complex<float>>& other) const {
  const auto eq = *this == other;
  return (eq.real() & eq.imag()) & Vectorized<c10::complex<float>>(1.0f);
}

inline Vectorized<c10::complex<float>> Vectorized<c10::complex<float>>::ne(
    const Vectorized<c10::complex<float>>& other) const {
  const auto ne = *this != other;
  return (ne.real() | ne.imag()) & Vectorized<c10::complex<float>>(1.0f);
}

template <>
Vectorized<c10::complex<float>> inline maximum(
    const Vectorized<c10::complex<float>>& a,
    const Vectorized<c10::complex<float>>& b) {
  __at_align__ c10::complex<float>
      tmp_a[Vectorized<c10::complex<float>>::size()];
  __at_align__ c10::complex<float>
      tmp_b[Vectorized<c10::complex<float>>::size()];
  __at_align__ c10::complex<float> out[Vectorized<c10::complex<float>>::size()];
  a.store(tmp_a);
  b.store(tmp_b);
  for (const auto i : c10::irange(Vectorized<c10::complex<float>>::size())) {
    out[i] = (std::abs(tmp_a[i]) > std::abs(tmp_b[i])) ? tmp_a[i] : tmp_b[i];
    if (_isnan(tmp_a[i].real()) || _isnan(tmp_a[i].imag())) {
      out[i] = tmp_a[i];
    }
  }
  return Vectorized<c10::complex<float>>::loadu(out);
}

template <>
Vectorized<c10::complex<float>> inline minimum(
    const Vectorized<c10::complex<float>>& a,
    const Vectorized<c10::complex<float>>& b) {
  __at_align__ c10::complex<float>
      tmp_a[Vectorized<c10::complex<float>>::size()];
  __at_align__ c10::complex<float>
      tmp_b[Vectorized<c10::complex<float>>::size()];
  __at_align__ c10::complex<float> out[Vectorized<c10::complex<float>>::size()];
  a.store(tmp_a);
  b.store(tmp_b);
  for (const auto i : c10::irange(Vectorized<c10::complex<float>>::size())) {
    out[i] = (std::abs(tmp_a[i]) < std::abs(tmp_b[i])) ? tmp_a[i] : tmp_b[i];
    if (_isnan(tmp_a[i].real()) || _isnan(tmp_a[i].imag())) {
      out[i] = tmp_a[i];
    }
  }
  return Vectorized<c10::complex<float>>::loadu(out);
}

} // namespace CPU_CAPABILITY
} // namespace at::vec

#endif // defined(CPU_CAPABILITY_LASX)

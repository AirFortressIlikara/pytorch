#pragma once

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/intrinsics.h>
#include <ATen/cpu/vec/vec_base.h>
#include <c10/macros/Macros.h>
#include <c10/util/irange.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(CPU_CAPABILITY_LASX)

namespace at::vec {
// See Note [CPU_CAPABILITY namespace]
inline namespace CPU_CAPABILITY {

inline __m256d lasx_double_splat(double val) {
  return __m256d{val, val, val, val};
}

inline __m256d lasx_double_bitsel(__m256d a, __m256d b, __m256i mask) {
  return (__m256d)__lasx_xvbitsel_v((__m256i)a, (__m256i)b, mask);
}

inline __m256i lasx_double_mask_from_bits(const uint64_t (&bits)[4]) {
  __m256i mask;
  std::memcpy(&mask, bits, sizeof(mask));
  return mask;
}

inline bool lasx_double_is_aligned(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 31) == 0;
}

template <>
struct is_vec_specialized_for<double> : std::bool_constant<true> {};

template <>
class Vectorized<double> {
 private:
  __m256d values;

 public:
  using value_type = double;
  using size_type = int;
  static constexpr size_type size() {
    return 4;
  }
  Vectorized() {
    values = (__m256d)__lasx_xvldi(0);
  }
  Vectorized(__m256d v) : values(v) {}
  Vectorized(double val) : values(lasx_double_splat(val)) {}
  template <
      typename... Args,
      typename = std::enable_if_t<(sizeof...(Args) == size())>>
  Vectorized(Args... vals) {
    __at_align__ double buffer[size()] = {static_cast<double>(vals)...};
    values = (__m256d)__lasx_xvld(buffer, 0);
  }
  Vectorized(const double (&arr)[4])
      : Vectorized(arr[0], arr[1], arr[2], arr[3]) {}
  operator __m256d() const {
    return values;
  }
  template <int64_t mask>
  static Vectorized<double> blend(
      const Vectorized<double>& a,
      const Vectorized<double>& b) {
    constexpr uint64_t bits[4] = {
        (mask & 0x01) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL,
        (mask & 0x02) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL,
        (mask & 0x04) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL,
        (mask & 0x08) ? 0xFFFFFFFFFFFFFFFFULL : 0ULL};
    return Vectorized<double>(lasx_double_bitsel(
        a.values, b.values, lasx_double_mask_from_bits(bits)));
  }
  static Vectorized<double> blendv(
      const Vectorized<double>& a,
      const Vectorized<double>& b,
      const Vectorized<double>& mask) {
    return Vectorized<double>(
        lasx_double_bitsel(a.values, b.values, (__m256i)mask.values));
  }
  template <typename step_t>
  static Vectorized<double> arange(
      double base = 0.,
      step_t step = static_cast<step_t>(1)) {
    const double s = static_cast<double>(step);
    return {base, base + s, base + 2 * s, base + 3 * s};
  }
  static Vectorized<double> set(
      const Vectorized<double>& a,
      const Vectorized<double>& b,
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
  static Vectorized<double> loadu(const void* ptr, int64_t count = size()) {
    const int64_t n = std::clamp<int64_t>(count, 0, size());
    if (n == size() && lasx_double_is_aligned(ptr)) {
      return Vectorized<double>((__m256d)__lasx_xvld(ptr, 0));
    }
    __at_align__ double tmp[size()] = {};
    if (n != 0) {
      std::memcpy(tmp, ptr, static_cast<size_t>(n) * sizeof(double));
    }
    return Vectorized<double>((__m256d)__lasx_xvld(tmp, 0));
  }
  void store(void* ptr, int64_t count = size()) const {
    const int64_t n = std::clamp<int64_t>(count, 0, size());
    if (n == size() && lasx_double_is_aligned(ptr)) {
      __lasx_xvst((__m256i)values, ptr, 0);
      return;
    }
    __at_align__ double tmp[size()];
    __lasx_xvst((__m256i)values, tmp, 0);
    if (n != 0) {
      std::memcpy(ptr, tmp, static_cast<size_t>(n) * sizeof(double));
    }
  }
  const double& operator[](int idx) const = delete;
  double& operator[](int idx) = delete;
  int64_t zero_mask() const {
    const __m256d zero = lasx_double_splat(0.0);
    const __m256i is_zero = __lasx_xvfcmp_ceq_d(values, zero);
    __at_align__ uint64_t bits[size()];
    std::memcpy(bits, &is_zero, sizeof(bits));
    return static_cast<int64_t>(
        (bits[0] & 1) | ((bits[1] & 1) << 1) | ((bits[2] & 1) << 2) |
        ((bits[3] & 1) << 3));
  }
  Vectorized<double> isnan() const {
    return Vectorized<double>((__m256d)__lasx_xvfcmp_cune_d(values, values));
  }
  bool has_inf_nan() const {
    __at_align__ double tmp[size()];
    store(tmp);
    for (const auto i : c10::irange(size())) {
      if (_isnan(tmp[i]) || _isinf(tmp[i])) {
        return true;
      }
    }
    return false;
  }
  Vectorized<double> map(double (*f)(double)) const {
    __at_align__ double tmp[size()];
    store(tmp);
    for (const auto i : c10::irange(size())) {
      tmp[i] = f(tmp[i]);
    }
    return loadu(tmp);
  }
  Vectorized<double> map2(
      const Vectorized<double>& second,
      double (*const f)(double, double)) const {
    __at_align__ double tmp[size()];
    __at_align__ double tmp_second[size()];
    store(tmp);
    second.store(tmp_second);
    for (const auto i : c10::irange(size())) {
      tmp[i] = f(tmp[i], tmp_second[i]);
    }
    return loadu(tmp);
  }
  Vectorized<double> or_nan_if(const Vectorized<double>& mask) const {
    return Vectorized<double>(
        (__m256d)__lasx_xvor_v((__m256i)values, (__m256i)mask.values));
  }
  Vectorized<double> abs() const {
    return Vectorized<double>((__m256d)__lasx_xvbitclri_d((__m256i)values, 63));
  }
  Vectorized<double> angle() const {
    const auto zero = Vectorized<double>(0.0);
    const auto pi = Vectorized<double>(c10::pi<double>);
    const auto negative =
        Vectorized<double>((__m256d)__lasx_xvmskltz_d((__m256i)values));
    const auto tmp = blendv(zero, pi, negative);
    return blendv(tmp, *this, isnan());
  }
  Vectorized<double> real() const {
    return *this;
  }
  Vectorized<double> imag() const {
    return Vectorized<double>(0.0);
  }
  Vectorized<double> conj() const {
    return *this;
  }
  Vectorized<double> acos() const {
    return map(std::acos);
  }
  Vectorized<double> acosh() const {
    return map(std::acosh);
  }
  Vectorized<double> asin() const {
    return map(std::asin);
  }
  Vectorized<double> asinh() const {
    return map(std::asinh);
  }
  Vectorized<double> atan() const {
    return map(std::atan);
  }
  Vectorized<double> atanh() const {
    return map(std::atanh);
  }
  Vectorized<double> atan2(const Vectorized<double>& b) const {
    return map2(b, std::atan2);
  }
  Vectorized<double> copysign(const Vectorized<double>& sign) const {
    return map2(sign, std::copysign);
  }
  Vectorized<double> erf() const {
    return map(std::erf);
  }
  Vectorized<double> erfc() const {
    return map(std::erfc);
  }
  Vectorized<double> exp() const {
    return vexpq_f64();
  }
  Vectorized<double> exp2() const {
    return vexp2q_f64();
  }
  inline Vectorized<double> vexpq_f64() const {
    const __m256d abs_v = (__m256d)__lasx_xvbitclri_d((__m256i)values, 63);
    const __m256i special =
        (__m256i)((abs_v > lasx_double_splat(708.0)) | (values != values));
    __at_align__ uint64_t any_special[4];
    std::memcpy(any_special, &special, sizeof(any_special));
    if ((any_special[0] | any_special[1] | any_special[2] | any_special[3]) !=
        0) {
      return map(std::exp);
    }
    constexpr double inv_ln2 = 1.4426950408889634;
    constexpr double ln2_hi = 0.6931471803691238;
    constexpr double ln2_lo = 1.9082149292705877e-10;
    const __m256d n = __lasx_xvfrintrne_d(values * lasx_double_splat(inv_ln2));
    __m256d r =
        (__m256d)__lasx_xvfnmsub_d(n, lasx_double_splat(ln2_hi), values);
    r = (__m256d)__lasx_xvfnmsub_d(n, lasx_double_splat(ln2_lo), r);
    return vexpq_f64_poly(n, r);
  }
  inline Vectorized<double> vexp2q_f64() const {
    const __m256d abs_v = (__m256d)__lasx_xvbitclri_d((__m256i)values, 63);
    const __m256i special =
        (__m256i)((abs_v > lasx_double_splat(1020.0)) | (values != values));
    __at_align__ uint64_t any_special[4];
    std::memcpy(any_special, &special, sizeof(any_special));
    if ((any_special[0] | any_special[1] | any_special[2] | any_special[3]) !=
        0) {
      return map(std::exp2);
    }
    return vexp2q_f64_raw();
  }
  inline Vectorized<double> vexp2q_f64_raw() const {
    const __m256d n = __lasx_xvfrintrne_d(values);
    const __m256d r = (values - n) * lasx_double_splat(0.6931471805599453);
    return vexpq_f64_poly(n, r);
  }
  static inline Vectorized<double> vexpq_f64_poly(__m256d n, __m256d r) {
    const __m256i e = __lasx_xvslli_d(__lasx_xvftintrz_l_d(n), 52);
    const __m256d scale =
        (__m256d)__lasx_xvadd_d(e, __lasx_xvreplgr2vr_d(0x3ff0000000000000LL));
    __m256d p = (__m256d)__lasx_xvfmadd_d(
        r,
        lasx_double_splat(1.0 / 6227020800.0),
        lasx_double_splat(1.0 / 479001600.0));
    p = (__m256d)__lasx_xvfmadd_d(r, p, lasx_double_splat(1.0 / 39916800.0));
    p = (__m256d)__lasx_xvfmadd_d(r, p, lasx_double_splat(1.0 / 3628800.0));
    p = (__m256d)__lasx_xvfmadd_d(r, p, lasx_double_splat(1.0 / 362880.0));
    p = (__m256d)__lasx_xvfmadd_d(r, p, lasx_double_splat(1.0 / 40320.0));
    p = (__m256d)__lasx_xvfmadd_d(r, p, lasx_double_splat(1.0 / 5040.0));
    p = (__m256d)__lasx_xvfmadd_d(r, p, lasx_double_splat(1.0 / 720.0));
    p = (__m256d)__lasx_xvfmadd_d(r, p, lasx_double_splat(1.0 / 120.0));
    p = (__m256d)__lasx_xvfmadd_d(r, p, lasx_double_splat(1.0 / 24.0));
    p = (__m256d)__lasx_xvfmadd_d(r, p, lasx_double_splat(1.0 / 6.0));
    p = (__m256d)__lasx_xvfmadd_d(r, p, lasx_double_splat(0.5));
    const __m256d poly = (__m256d)__lasx_xvfmadd_d(r * r, p, r);
    return Vectorized<double>((__m256d)__lasx_xvfmadd_d(poly, scale, scale));
  }
  Vectorized<double> expm1() const {
    return map(std::expm1);
  }
  Vectorized<double> fmod(const Vectorized<double>& q) const {
    return map2(q, std::fmod);
  }
  Vectorized<double> hypot(const Vectorized<double>& b) const {
    return map2(b, std::hypot);
  }
  Vectorized<double> i0() const {
    return map(calc_i0);
  }
  Vectorized<double> nextafter(const Vectorized<double>& b) const {
    return map2(b, std::nextafter);
  }
  Vectorized<double> log() const {
    return vlogq_f64<false>();
  }
  Vectorized<double> log2() const {
    return vlogq_f64<true>();
  }
  template <bool is_log2>
  inline Vectorized<double> vlogq_f64() const {
    const __m256i special =
        (__m256i)((values < lasx_double_splat(0x1p-1022)) |
                  (values > lasx_double_splat(0x1.fffffffffffffp+1023)) |
                  (values != values));
    __at_align__ uint64_t any_special[4];
    std::memcpy(any_special, &special, sizeof(any_special));
    if ((any_special[0] | any_special[1] | any_special[2] | any_special[3]) !=
        0) {
      return is_log2 ? map(std::log2) : map(std::log);
    }
    return vlogq_f64_raw<is_log2>();
  }
  template <bool is_log2>
  inline Vectorized<double> vlogq_f64_raw() const {
    const __m256i mant_mask = __lasx_xvreplgr2vr_d(0x000fffffffffffffLL);
    const __m256i one_bits = __lasx_xvreplgr2vr_d(0x3ff0000000000000LL);
    __m256d m = (__m256d)__lasx_xvor_v(
        __lasx_xvand_v((__m256i)values, mant_mask), one_bits);
    __m256d k = __lasx_xvffint_d_l(__lasx_xvsub_d(
        __lasx_xvsrli_d((__m256i)values, 52), __lasx_xvreplgr2vr_d(1023)));
    const __m256i gt_sqrt2 =
        (__m256i)(m > lasx_double_splat(1.4142135623730951));
    m = lasx_double_bitsel(m, m * lasx_double_splat(0.5), gt_sqrt2);
    k = lasx_double_bitsel(k, k + lasx_double_splat(1.0), gt_sqrt2);

    const __m256d one = lasx_double_splat(1.0);
    const __m256d f = (m - one) / (m + one);
    const __m256d u = f * f;
    __m256d p = (__m256d)__lasx_xvfmadd_d(
        u, lasx_double_splat(1.0 / 19.0), lasx_double_splat(1.0 / 17.0));
    p = (__m256d)__lasx_xvfmadd_d(u, p, lasx_double_splat(1.0 / 15.0));
    p = (__m256d)__lasx_xvfmadd_d(u, p, lasx_double_splat(1.0 / 13.0));
    p = (__m256d)__lasx_xvfmadd_d(u, p, lasx_double_splat(1.0 / 11.0));
    p = (__m256d)__lasx_xvfmadd_d(u, p, lasx_double_splat(1.0 / 9.0));
    p = (__m256d)__lasx_xvfmadd_d(u, p, lasx_double_splat(1.0 / 7.0));
    p = (__m256d)__lasx_xvfmadd_d(u, p, lasx_double_splat(1.0 / 5.0));
    p = (__m256d)__lasx_xvfmadd_d(u, p, lasx_double_splat(1.0 / 3.0));
    const __m256d two_f = f + f;
    const __m256d log_m = (__m256d)__lasx_xvfmadd_d(u * p, two_f, two_f);
    if constexpr (is_log2) {
      return Vectorized<double>((__m256d)__lasx_xvfmadd_d(
          log_m, lasx_double_splat(1.4426950408889634), k));
    } else {
      constexpr double ln2_hi = 0.6931471803691238;
      constexpr double ln2_lo = 1.9082149292705877e-10;
      const __m256d lo =
          (__m256d)__lasx_xvfmadd_d(k, lasx_double_splat(ln2_lo), log_m);
      return Vectorized<double>(
          (__m256d)__lasx_xvfmadd_d(k, lasx_double_splat(ln2_hi), lo));
    }
  }
  Vectorized<double> log10() const {
    return map(std::log10);
  }
  Vectorized<double> log1p() const {
    return map(std::log1p);
  }
  Vectorized<double> frac() const;
  Vectorized<double> sin() const {
    return map(std::sin);
  }
  Vectorized<double> sinh() const {
    return map(std::sinh);
  }
  Vectorized<double> cos() const {
    return map(std::cos);
  }
  Vectorized<double> cosh() const {
    return map(std::cosh);
  }
  Vectorized<double> pow(const Vectorized<double>& b) const {
    return map2(b, std::pow);
  }
  Vectorized<double> tan() const {
    return map(std::tan);
  }
  Vectorized<double> tanh() const {
    return map(std::tanh);
  }
  Vectorized<double> lgamma() const {
    return map(std::lgamma);
  }
  Vectorized<double> erfinv() const {
    return map(calc_erfinv);
  }
  Vectorized<double> exp_u20() const {
    return exp();
  }
  Vectorized<double> fexp_u20() const {
    return exp();
  }
  Vectorized<double> i0e() const {
    return map(calc_i0e);
  }
  Vectorized<double> digamma() const {
    return map(calc_digamma);
  }
  Vectorized<double> igamma(const Vectorized<double>& x) const {
    return map2(x, calc_igamma);
  }
  Vectorized<double> igammac(const Vectorized<double>& x) const {
    return map2(x, calc_igammac);
  }
  Vectorized<double> ceil() const {
    return Vectorized<double>(__lasx_xvfrintrp_d(values));
  }
  Vectorized<double> floor() const {
    return Vectorized<double>(__lasx_xvfrintrm_d(values));
  }
  Vectorized<double> neg() const {
    return Vectorized<double>((__m256d)__lasx_xvbitrevi_d((__m256i)values, 63));
  }
  Vectorized<double> round() const {
    return Vectorized<double>(__lasx_xvfrintrne_d(values));
  }
  Vectorized<double> trunc() const {
    return Vectorized<double>(__lasx_xvfrintrz_d(values));
  }
  Vectorized<double> sqrt() const {
    return Vectorized<double>(__lasx_xvfsqrt_d(values));
  }
  Vectorized<double> reciprocal() const {
    return Vectorized<double>(__lasx_xvfdiv_d(lasx_double_splat(1.0), values));
  }
  Vectorized<double> rsqrt() const {
    return sqrt().reciprocal();
  }
  double reduce_add() const {
    __at_align__ double tmp[size()];
    store(tmp);
    return (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
  }
  double reduce_max() const {
    __at_align__ double tmp[size()];
    store(tmp);
    double max_val = tmp[0];
    for (const auto i : c10::irange(1, size())) {
      max_val = (_isnan(max_val) || max_val > tmp[i]) ? max_val : tmp[i];
    }
    return max_val;
  }
  Vectorized<double> operator==(const Vectorized<double>& other) const {
    return Vectorized<double>(
        (__m256d)__lasx_xvfcmp_ceq_d(values, other.values));
  }
  Vectorized<double> operator!=(const Vectorized<double>& other) const {
    return Vectorized<double>(
        (__m256d)__lasx_xvfcmp_cune_d(values, other.values));
  }
  Vectorized<double> operator<(const Vectorized<double>& other) const {
    return Vectorized<double>(
        (__m256d)__lasx_xvfcmp_clt_d(values, other.values));
  }
  Vectorized<double> operator<=(const Vectorized<double>& other) const {
    return Vectorized<double>(
        (__m256d)__lasx_xvfcmp_cle_d(values, other.values));
  }
  Vectorized<double> operator>(const Vectorized<double>& other) const {
    return Vectorized<double>(
        (__m256d)__lasx_xvfcmp_clt_d(other.values, values));
  }
  Vectorized<double> operator>=(const Vectorized<double>& other) const {
    return Vectorized<double>(
        (__m256d)__lasx_xvfcmp_cle_d(other.values, values));
  }
  Vectorized<double> eq(const Vectorized<double>& other) const;
  Vectorized<double> ne(const Vectorized<double>& other) const;
  Vectorized<double> gt(const Vectorized<double>& other) const;
  Vectorized<double> ge(const Vectorized<double>& other) const;
  Vectorized<double> lt(const Vectorized<double>& other) const;
  Vectorized<double> le(const Vectorized<double>& other) const;
};

template <>
Vectorized<double> inline operator+(
    const Vectorized<double>& a,
    const Vectorized<double>& b) {
  return Vectorized<double>(__lasx_xvfadd_d(a, b));
}

template <>
Vectorized<double> inline operator-(
    const Vectorized<double>& a,
    const Vectorized<double>& b) {
  return Vectorized<double>(__lasx_xvfsub_d(a, b));
}

template <>
Vectorized<double> inline operator*(
    const Vectorized<double>& a,
    const Vectorized<double>& b) {
  return Vectorized<double>(__lasx_xvfmul_d(a, b));
}

template <>
Vectorized<double> inline operator/(
    const Vectorized<double>& a,
    const Vectorized<double>& b) {
  return Vectorized<double>(__lasx_xvfdiv_d(a, b));
}

inline Vectorized<double> Vectorized<double>::frac() const {
  return *this - this->trunc();
}

template <>
Vectorized<double> inline maximum(
    const Vectorized<double>& a,
    const Vectorized<double>& b) {
  const __m256d av = a;
  const __m256d bv = b;
  __m256d out = lasx_double_bitsel(bv, av, __lasx_xvfcmp_clt_d(bv, av));
  out = lasx_double_bitsel(out, av, __lasx_xvfcmp_cune_d(av, av));
  return Vectorized<double>(out);
}

template <>
Vectorized<double> inline minimum(
    const Vectorized<double>& a,
    const Vectorized<double>& b) {
  const __m256d av = a;
  const __m256d bv = b;
  __m256d out = lasx_double_bitsel(bv, av, __lasx_xvfcmp_clt_d(av, bv));
  out = lasx_double_bitsel(out, av, __lasx_xvfcmp_cune_d(av, av));
  return Vectorized<double>(out);
}

template <>
Vectorized<double> inline clamp(
    const Vectorized<double>& a,
    const Vectorized<double>& min,
    const Vectorized<double>& max) {
  return minimum(max, maximum(min, a));
}

template <>
Vectorized<double> inline clamp_max(
    const Vectorized<double>& a,
    const Vectorized<double>& max) {
  return minimum(max, a);
}

template <>
Vectorized<double> inline clamp_min(
    const Vectorized<double>& a,
    const Vectorized<double>& min) {
  return maximum(min, a);
}

template <>
Vectorized<double> inline operator&(
    const Vectorized<double>& a,
    const Vectorized<double>& b) {
  return Vectorized<double>(
      (__m256d)__lasx_xvand_v((__m256i)(__m256d)a, (__m256i)(__m256d)b));
}

template <>
Vectorized<double> inline operator|(
    const Vectorized<double>& a,
    const Vectorized<double>& b) {
  return Vectorized<double>(
      (__m256d)__lasx_xvor_v((__m256i)(__m256d)a, (__m256i)(__m256d)b));
}

template <>
Vectorized<double> inline operator^(
    const Vectorized<double>& a,
    const Vectorized<double>& b) {
  return Vectorized<double>(
      (__m256d)__lasx_xvxor_v((__m256i)(__m256d)a, (__m256i)(__m256d)b));
}

inline Vectorized<double> Vectorized<double>::eq(
    const Vectorized<double>& other) const {
  return (*this == other) & Vectorized<double>(1.0);
}

inline Vectorized<double> Vectorized<double>::ne(
    const Vectorized<double>& other) const {
  return (*this != other) & Vectorized<double>(1.0);
}

inline Vectorized<double> Vectorized<double>::gt(
    const Vectorized<double>& other) const {
  return (*this > other) & Vectorized<double>(1.0);
}

inline Vectorized<double> Vectorized<double>::ge(
    const Vectorized<double>& other) const {
  return (*this >= other) & Vectorized<double>(1.0);
}

inline Vectorized<double> Vectorized<double>::lt(
    const Vectorized<double>& other) const {
  return (*this < other) & Vectorized<double>(1.0);
}

inline Vectorized<double> Vectorized<double>::le(
    const Vectorized<double>& other) const {
  return (*this <= other) & Vectorized<double>(1.0);
}

template <>
Vectorized<double> inline fmadd(
    const Vectorized<double>& a,
    const Vectorized<double>& b,
    const Vectorized<double>& c) {
  return Vectorized<double>(__lasx_xvfmadd_d(a, b, c));
}

template <>
Vectorized<double> inline fnmadd(
    const Vectorized<double>& a,
    const Vectorized<double>& b,
    const Vectorized<double>& c) {
  return Vectorized<double>(__lasx_xvfnmsub_d(a, b, c));
}

template <>
Vectorized<double> inline fmsub(
    const Vectorized<double>& a,
    const Vectorized<double>& b,
    const Vectorized<double>& c) {
  return Vectorized<double>(__lasx_xvfmsub_d(a, b, c));
}

template <>
Vectorized<double> inline fnmsub(
    const Vectorized<double>& a,
    const Vectorized<double>& b,
    const Vectorized<double>& c) {
  return Vectorized<double>(__lasx_xvfnmadd_d(a, b, c));
}

} // namespace CPU_CAPABILITY
} // namespace at::vec

#endif // defined(CPU_CAPABILITY_LASX)

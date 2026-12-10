#pragma once

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/intrinsics.h>
#include <ATen/cpu/vec/vec256/lasx/vec256_float_lasx.h>
#include <ATen/cpu/vec/vec256/lasx/vec256_int_lasx.h>
#include <ATen/cpu/vec/vec256/lasx/vec256_uint_lasx.h>
#include <ATen/cpu/vec/vec_base.h>
#include <ATen/native/quantized/AffineQuantizerBase.h>
#include <c10/util/irange.h>
#include <c10/util/qint32.h>
#include <c10/util/qint8.h>
#include <c10/util/quint8.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#if defined(CPU_CAPABILITY_LASX)

namespace at::vec {
// See Note [CPU_CAPABILITY namespace]
inline namespace CPU_CAPABILITY {

template <
    typename T,
    typename float_vec_return_type_,
    typename int_vec_return_type_,
    int size_>
struct VectorizedQuantizedConverter {
  using value_type = typename T::underlying;
  using inner_type = Vectorized<value_type>;
  using size_type = int;
  using float_vec_return_type = float_vec_return_type_;
  using int_vec_return_type = int_vec_return_type_;

  static constexpr size_type size() {
    return size_;
  }

  static constexpr int float_num_vecs() {
    return size_ / Vectorized<float>::size();
  }

  static constexpr int int_num_vecs() {
    return size_ / Vectorized<int32_t>::size();
  }

 private:
  inner_type values;

 public:
  VectorizedQuantizedConverter() = default;
  VectorizedQuantizedConverter(T val) : values(val.val_) {}
  VectorizedQuantizedConverter(value_type val) : values(val) {}
  VectorizedQuantizedConverter(inner_type val) : values(val) {}
  VectorizedQuantizedConverter(__m256i val) : values(val) {}

  operator __m256i() const {
    return values;
  }

  const inner_type& vec() const {
    return values;
  }

  const inner_type& data() const {
    return values;
  }

  static Vectorized<T> loadu(const void* ptr, int64_t count = size()) {
    return Vectorized<T>(inner_type::loadu(ptr, count));
  }

  void store(void* ptr, int64_t count = size()) const {
    values.store(ptr, count);
  }

  value_type operator[](int idx) const {
    __at_align__ value_type tmp[size()];
    store(tmp);
    return tmp[idx];
  }

  template <int64_t mask>
  static Vectorized<T> blend(const Vectorized<T>& a, const Vectorized<T>& b) {
    value_type lane_mask[size()];
    for (const auto i : c10::irange(size())) {
      lane_mask[i] = (mask & (int64_t(1) << i)) ? static_cast<value_type>(-1)
                                                : static_cast<value_type>(0);
    }
    __m256i mask_vec;
    std::memcpy(&mask_vec, lane_mask, sizeof(mask_vec));
    return Vectorized<T>(__lasx_xvbitsel_v(a.values, b.values, mask_vec));
  }

  static Vectorized<T> blendv(
      const Vectorized<T>& a,
      const Vectorized<T>& b,
      const Vectorized<T>& mask) {
    return Vectorized<T>(inner_type::blendv(a.values, b.values, mask.values));
  }

  template <typename step_t>
  static Vectorized<T> arange(
      value_type base = 0,
      step_t step = static_cast<step_t>(1)) {
    return Vectorized<T>(inner_type::arange(base, step));
  }

  static Vectorized<T> set(
      const Vectorized<T>& a,
      const Vectorized<T>& b,
      int64_t count = size()) {
    const int64_t n = std::clamp<int64_t>(count, 0, size());
    if (n == 0) {
      return a;
    }
    if (n == size()) {
      return b;
    }
    value_type lane_mask[size()];
    for (const auto i : c10::irange(size())) {
      lane_mask[i] =
          i < n ? static_cast<value_type>(-1) : static_cast<value_type>(0);
    }
    __m256i mask_vec;
    std::memcpy(&mask_vec, lane_mask, sizeof(mask_vec));
    return Vectorized<T>(__lasx_xvbitsel_v(a.values, b.values, mask_vec));
  }

  Vectorized<T> abs() const {
    return Vectorized<T>(values.abs());
  }

  Vectorized<T> neg() const {
    return Vectorized<T>(values.neg());
  }

  Vectorized<T> real() const {
    return *this;
  }

  Vectorized<T> imag() const {
    return Vectorized<T>(value_type(0));
  }

  Vectorized<T> conj() const {
    return *this;
  }

  value_type reduce_add() const {
    return values.reduce_add();
  }

  value_type reduce_max() const {
    return values.reduce_max();
  }

  int zero_mask() const {
    return values.zero_mask();
  }

  Vectorized<T> operator==(const Vectorized<T>& other) const {
    return Vectorized<T>(values == other.values);
  }

  Vectorized<T> operator!=(const Vectorized<T>& other) const {
    return Vectorized<T>(values != other.values);
  }

  Vectorized<T> operator<(const Vectorized<T>& other) const {
    return Vectorized<T>(values < other.values);
  }

  Vectorized<T> operator<=(const Vectorized<T>& other) const {
    return Vectorized<T>(values <= other.values);
  }

  Vectorized<T> operator>(const Vectorized<T>& other) const {
    return Vectorized<T>(values > other.values);
  }

  Vectorized<T> operator>=(const Vectorized<T>& other) const {
    return Vectorized<T>(values >= other.values);
  }

  Vectorized<T> eq(const Vectorized<T>& other) const {
    return Vectorized<T>(values.eq(other.values));
  }

  Vectorized<T> ne(const Vectorized<T>& other) const {
    return Vectorized<T>(values.ne(other.values));
  }

  Vectorized<T> gt(const Vectorized<T>& other) const {
    return Vectorized<T>(values.gt(other.values));
  }

  Vectorized<T> ge(const Vectorized<T>& other) const {
    return Vectorized<T>(values.ge(other.values));
  }

  Vectorized<T> lt(const Vectorized<T>& other) const {
    return Vectorized<T>(values.lt(other.values));
  }

  Vectorized<T> le(const Vectorized<T>& other) const {
    return Vectorized<T>(values.le(other.values));
  }

  Vectorized<T> maximum(const Vectorized<T>& other) const {
    return Vectorized<T>(at::vec::maximum(values, other.values));
  }

  Vectorized<T> minimum(const Vectorized<T>& other) const {
    return Vectorized<T>(at::vec::minimum(values, other.values));
  }

  Vectorized<T> clamp_min(const Vectorized<T>& min) const {
    return Vectorized<T>(at::vec::clamp_min(values, min.values));
  }

  Vectorized<T> clamp_max(const Vectorized<T>& max) const {
    return Vectorized<T>(at::vec::clamp_max(values, max.values));
  }

  Vectorized<T> relu(const Vectorized<T>& zero_point) const {
    return maximum(zero_point);
  }

  Vectorized<T> relu6(
      const Vectorized<T>& zero_point,
      const Vectorized<T>& q_six) const {
    return minimum(q_six).maximum(zero_point).minimum(q_six);
  }

 private:
  template <int chunk>
  static Vectorized<int32_t> widen_to_int_chunk(const inner_type& v) {
    if constexpr (sizeof(value_type) == sizeof(int32_t)) {
      return Vectorized<int32_t>((__m256i)v);
    } else {
      __at_align__ value_type lanes[size()];
      __at_align__ int32_t out[Vectorized<int32_t>::size()];
      v.store(lanes);
      for (const auto j : c10::irange(Vectorized<int32_t>::size())) {
        out[j] = static_cast<int32_t>(
            lanes[chunk * Vectorized<int32_t>::size() + j]);
      }
      return Vectorized<int32_t>::loadu(out);
    }
  }

  static Vectorized<int32_t> widen_to_int_chunk(
      const inner_type& v,
      int chunk) {
    switch (chunk) {
      case 0:
        return widen_to_int_chunk<0>(v);
      case 1:
        return widen_to_int_chunk<1>(v);
      case 2:
        return widen_to_int_chunk<2>(v);
      default:
        return widen_to_int_chunk<3>(v);
    }
  }

  static Vectorized<float> to_float_chunk(const inner_type& v, int chunk) {
    return Vectorized<float>(__lasx_xvffint_s_w(widen_to_int_chunk(v, chunk)));
  }

  static Vectorized<T> from_int_chunks(
      const std::array<Vectorized<int32_t>, 4>& chunks) {
    if constexpr (sizeof(value_type) == sizeof(int32_t)) {
      return Vectorized<T>(chunks[0]);
    } else {
      constexpr int chunk_sz = Vectorized<int32_t>::size();
      __at_align__ int32_t tmp[chunk_sz];
      __at_align__ value_type out[size()];
      for (const auto i : c10::irange(4)) {
        chunks[i].store(tmp);
        for (const auto j : c10::irange(chunk_sz)) {
          out[chunk_sz * i + j] = static_cast<value_type>(tmp[j]);
        }
      }
      return Vectorized<T>(inner_type::loadu(out));
    }
  }

 public:
  float_vec_return_type dequantize(
      Vectorized<float> scale,
      Vectorized<float> zero_point,
      Vectorized<float> /*scale_zp_premul*/) const {
    float_vec_return_type rv;
    for (const auto i : c10::irange(float_num_vecs())) {
      rv[i] = (to_float_chunk(values, i) - zero_point) * scale;
    }
    return rv;
  }

  float_vec_return_type dequantize(
      Vectorized<float> scale,
      Vectorized<float> zero_point) const {
    float_vec_return_type rv;
    const auto zero_point_int =
        Vectorized<int32_t>(__lasx_xvftintrz_w_s(zero_point));
    for (const auto i : c10::irange(float_num_vecs())) {
      const auto centered = widen_to_int_chunk(values, i) - zero_point_int;
      rv[i] = Vectorized<float>(__lasx_xvffint_s_w(centered)) * scale;
    }
    return rv;
  }

  static Vectorized<T> quantize(
      const float_vec_return_type& rhs,
      float scale,
      int32_t zero_point,
      float inverse_scale) {
    if constexpr (sizeof(value_type) == sizeof(int32_t)) {
      std::array<value_type, size()> qvals;
      std::array<float, size()> float_vals;
      rhs[0].store(float_vals.data());
      at::native::quantize_vec<T, /*precision=*/32>(
          scale,
          zero_point,
          float_vals.data(),
          reinterpret_cast<T*>(qvals.data()),
          qvals.size());
      return Vectorized<T>(inner_type::loadu(qvals.data()));
    } else {
      constexpr int chunk_sz = Vectorized<float>::size();
      constexpr auto min_val = std::numeric_limits<value_type>::min();
      constexpr auto max_val = std::numeric_limits<value_type>::max();
      const Vectorized<float> inv_scale(inverse_scale);
      const Vectorized<float> zp(static_cast<float>(zero_point));
      const Vectorized<float> min_vec(static_cast<float>(min_val));
      const Vectorized<float> max_vec(static_cast<float>(max_val));
      std::array<Vectorized<int32_t>, 4> chunks;
      __at_align__ int32_t tmp[chunk_sz];
      __at_align__ value_type out[size()];
      for (const auto i : c10::irange(4)) {
        const auto scaled = rhs[i] * inv_scale;
        const auto rounded = Vectorized<float>(__lasx_xvfrintrne_s(scaled));
        const auto shifted = at::vec::clamp(rounded + zp, min_vec, max_vec);
        chunks[i] = Vectorized<int32_t>(__lasx_xvftintrz_w_s(shifted));
        chunks[i].store(tmp);
        for (const auto j : c10::irange(chunk_sz)) {
          out[chunk_sz * i + j] = static_cast<value_type>(tmp[j]);
        }
      }
      return Vectorized<T>(inner_type::loadu(out));
    }
  }

  int_vec_return_type widening_subtract(const Vectorized<T>& b) const {
    int_vec_return_type rv;
    for (const auto i : c10::irange(int_num_vecs())) {
      rv[i] = Vectorized<c10::qint32>(
          widen_to_int_chunk(values, i) - widen_to_int_chunk(b.values, i));
    }
    return rv;
  }

  static Vectorized<T> requantize_from_int(
      const int_vec_return_type& inp,
      float multiplier,
      int32_t zero_point) {
    constexpr auto min_val = std::numeric_limits<value_type>::min();
    constexpr auto max_val = std::numeric_limits<value_type>::max();
    const Vectorized<float> mult(multiplier);
    const Vectorized<float> zp(static_cast<float>(zero_point));
    std::array<Vectorized<int32_t>, 4> chunks;
    for (const auto i : c10::irange(int_num_vecs())) {
      const auto value =
          Vectorized<float>(__lasx_xvffint_s_w((__m256i)inp[i].vec()));
      auto rounded = Vectorized<float>(__lasx_xvfrintrne_s(value * mult)) + zp;
      if constexpr (sizeof(value_type) != sizeof(int32_t)) {
        rounded = at::vec::clamp(
            rounded,
            Vectorized<float>(static_cast<float>(min_val)),
            Vectorized<float>(static_cast<float>(max_val)));
      }
      chunks[i] = Vectorized<int32_t>(__lasx_xvftintrz_w_s(rounded));
    }
    return from_int_chunks(chunks);
  }
};

template <>
struct is_vec_specialized_for<c10::qint32> : std::bool_constant<true> {};

template <>
struct Vectorized<c10::qint32> : public VectorizedQuantizedConverter<
                                     c10::qint32,
                                     std::array<Vectorized<float>, 1>,
                                     std::array<Vectorized<c10::qint32>, 1>,
                                     Vectorized<int32_t>::size()> {
  using VectorizedQuantizedConverter<
      c10::qint32,
      std::array<Vectorized<float>, 1>,
      std::array<Vectorized<c10::qint32>, 1>,
      Vectorized<int32_t>::size()>::VectorizedQuantizedConverter;
  Vectorized() = default;
};

template <>
struct is_vec_specialized_for<c10::qint8> : std::bool_constant<true> {};

template <>
struct Vectorized<c10::qint8> : public VectorizedQuantizedConverter<
                                    c10::qint8,
                                    std::array<Vectorized<float>, 4>,
                                    std::array<Vectorized<c10::qint32>, 4>,
                                    4 * Vectorized<float>::size()> {
  using VectorizedQuantizedConverter<
      c10::qint8,
      std::array<Vectorized<float>, 4>,
      std::array<Vectorized<c10::qint32>, 4>,
      4 * Vectorized<float>::size()>::VectorizedQuantizedConverter;
  Vectorized() = default;
};

template <>
struct is_vec_specialized_for<c10::quint8> : std::bool_constant<true> {};

template <>
struct Vectorized<c10::quint8> : public VectorizedQuantizedConverter<
                                     c10::quint8,
                                     std::array<Vectorized<float>, 4>,
                                     std::array<Vectorized<c10::qint32>, 4>,
                                     4 * Vectorized<float>::size()> {
  using VectorizedQuantizedConverter<
      c10::quint8,
      std::array<Vectorized<float>, 4>,
      std::array<Vectorized<c10::qint32>, 4>,
      4 * Vectorized<float>::size()>::VectorizedQuantizedConverter;
  Vectorized() = default;
};

#define LASX_QINT_VECTOR_OPERATORS(type)                        \
  template <>                                                   \
  Vectorized<type> inline operator+(                            \
      const Vectorized<type>& a, const Vectorized<type>& b) {   \
    return Vectorized<type>(a.vec() + b.vec());                 \
  }                                                             \
  template <>                                                   \
  Vectorized<type> inline operator-(                            \
      const Vectorized<type>& a, const Vectorized<type>& b) {   \
    return Vectorized<type>(a.vec() - b.vec());                 \
  }                                                             \
  template <>                                                   \
  Vectorized<type> inline operator*(                            \
      const Vectorized<type>& a, const Vectorized<type>& b) {   \
    return Vectorized<type>(a.vec() * b.vec());                 \
  }                                                             \
  template <>                                                   \
  Vectorized<type> inline operator/(                            \
      const Vectorized<type>& a, const Vectorized<type>& b) {   \
    return Vectorized<type>(a.vec() / b.vec());                 \
  }                                                             \
  template <>                                                   \
  Vectorized<type> inline operator%(                            \
      const Vectorized<type>& a, const Vectorized<type>& b) {   \
    return Vectorized<type>(a.vec() % b.vec());                 \
  }                                                             \
  template <>                                                   \
  Vectorized<type> inline operator&(                            \
      const Vectorized<type>& a, const Vectorized<type>& b) {   \
    return Vectorized<type>(a.vec() & b.vec());                 \
  }                                                             \
  template <>                                                   \
  Vectorized<type> inline operator|(                            \
      const Vectorized<type>& a, const Vectorized<type>& b) {   \
    return Vectorized<type>(a.vec() | b.vec());                 \
  }                                                             \
  template <>                                                   \
  Vectorized<type> inline operator^(                            \
      const Vectorized<type>& a, const Vectorized<type>& b) {   \
    return Vectorized<type>(a.vec() ^ b.vec());                 \
  }                                                             \
  template <>                                                   \
  Vectorized<type> inline maximum(                              \
      const Vectorized<type>& a, const Vectorized<type>& b) {   \
    return a.maximum(b);                                        \
  }                                                             \
  template <>                                                   \
  Vectorized<type> inline minimum(                              \
      const Vectorized<type>& a, const Vectorized<type>& b) {   \
    return a.minimum(b);                                        \
  }                                                             \
  template <>                                                   \
  Vectorized<type> inline clamp_min(                            \
      const Vectorized<type>& a, const Vectorized<type>& min) { \
    return a.clamp_min(min);                                    \
  }                                                             \
  template <>                                                   \
  Vectorized<type> inline clamp_max(                            \
      const Vectorized<type>& a, const Vectorized<type>& max) { \
    return a.clamp_max(max);                                    \
  }                                                             \
  template <>                                                   \
  Vectorized<type> inline clamp(                                \
      const Vectorized<type>& a,                                \
      const Vectorized<type>& min,                              \
      const Vectorized<type>& max) {                            \
    return clamp_max(clamp_min(a, min), max);                   \
  }

LASX_QINT_VECTOR_OPERATORS(c10::qint32)
LASX_QINT_VECTOR_OPERATORS(c10::qint8)
LASX_QINT_VECTOR_OPERATORS(c10::quint8)

#undef LASX_QINT_VECTOR_OPERATORS

} // namespace CPU_CAPABILITY
} // namespace at::vec

#endif // defined(CPU_CAPABILITY_LASX)

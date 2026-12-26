#pragma once

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/intrinsics.h>
#include <ATen/cpu/vec/vec_base.h>
#include <c10/macros/Macros.h>
#include <c10/util/irange.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(CPU_CAPABILITY_LASX)

namespace at::vec {
// See Note [CPU_CAPABILITY namespace]
inline namespace CPU_CAPABILITY {

#define VEC_INT_LASX_TEMPLATE(vl, bit, suffix)                                 \
  template <>                                                                  \
  struct is_vec_specialized_for<int##bit##_t> : std::bool_constant<true> {};   \
                                                                               \
  template <>                                                                  \
  class Vectorized<int##bit##_t> {                                             \
   private:                                                                    \
    __m256i values;                                                            \
                                                                               \
   public:                                                                     \
    using value_type = int##bit##_t;                                           \
    using size_type = int;                                                     \
    static constexpr size_type size() {                                        \
      return vl;                                                               \
    }                                                                          \
    Vectorized() : values(__lasx_xvldi(0)) {}                                  \
    Vectorized(__m256i v) : values(v) {}                                       \
    Vectorized(value_type val) : values(__lasx_xvreplgr2vr_##suffix(val)) {}   \
    template <                                                                 \
        typename... Args,                                                      \
        typename = std::enable_if_t<(sizeof...(Args) == size())>>              \
    Vectorized(Args... vals) {                                                 \
      __at_align__ value_type buffer[size()] = {                               \
          static_cast<value_type>(vals)...};                                   \
      values = __lasx_xvld(buffer, 0);                                         \
    }                                                                          \
    Vectorized(const value_type (&arr)[vl]) {                                  \
      __at_align__ value_type buffer[vl];                                      \
      std::memcpy(buffer, arr, sizeof(buffer));                                \
      values = __lasx_xvld(buffer, 0);                                         \
    }                                                                          \
    operator __m256i() const {                                                 \
      return values;                                                           \
    }                                                                          \
    static Vectorized<value_type> loadu(                                       \
        const void* ptr,                                                       \
        int64_t count = size());                                               \
    void store(void* ptr, int64_t count = size()) const;                       \
    template <int64_t mask>                                                    \
    static Vectorized<value_type> blend(                                       \
        const Vectorized<value_type>& a,                                       \
        const Vectorized<value_type>& b) {                                     \
      value_type lane_mask[size()];                                            \
      for (const auto i : c10::irange(size())) {                               \
        lane_mask[i] = (mask & (int64_t(1) << i))                              \
            ? static_cast<value_type>(-1)                                      \
            : static_cast<value_type>(0);                                      \
      }                                                                        \
      __m256i mask_vec;                                                        \
      std::memcpy(&mask_vec, lane_mask, sizeof(mask_vec));                     \
      return Vectorized<value_type>(                                           \
          __lasx_xvbitsel_v(a.values, b.values, mask_vec));                    \
    }                                                                          \
    static Vectorized<value_type> blendv(                                      \
        const Vectorized<value_type>& a,                                       \
        const Vectorized<value_type>& b,                                       \
        const Vectorized<value_type>& mask) {                                  \
      return Vectorized<value_type>(                                           \
          __lasx_xvbitsel_v(a.values, b.values, mask.values));                 \
    }                                                                          \
    template <typename step_t>                                                 \
    static Vectorized<value_type> arange(                                      \
        value_type base = 0,                                                   \
        step_t step = static_cast<step_t>(1));                                 \
    static Vectorized<value_type> set(                                         \
        const Vectorized<value_type>& a,                                       \
        const Vectorized<value_type>& b,                                       \
        int64_t count = size());                                               \
    const value_type& operator[](int idx) const = delete;                      \
    value_type& operator[](int idx) = delete;                                  \
    Vectorized<value_type> abs() const {                                       \
      const __m256i negative = __lasx_xvslt_##suffix(values, __lasx_xvldi(0)); \
      return Vectorized<value_type>(                                           \
          __lasx_xvbitsel_v(values, __lasx_xvneg_##suffix(values), negative)); \
    }                                                                          \
    Vectorized<value_type> real() const {                                      \
      return *this;                                                            \
    }                                                                          \
    Vectorized<value_type> imag() const {                                      \
      return Vectorized<value_type>(0);                                        \
    }                                                                          \
    Vectorized<value_type> conj() const {                                      \
      return *this;                                                            \
    }                                                                          \
    Vectorized<value_type> neg() const {                                       \
      return Vectorized<value_type>(__lasx_xvneg_##suffix(values));            \
    }                                                                          \
    value_type reduce_add() const;                                             \
    value_type reduce_max() const;                                             \
    int zero_mask() const {                                                    \
      const __m256i mask = __lasx_xvseq_##suffix(values, __lasx_xvldi(0));     \
      __at_align__ value_type lanes[size()];                                   \
      __lasx_xvst(mask, lanes, 0);                                             \
      int result = 0;                                                          \
      for (const auto i : c10::irange(size())) {                               \
        if (lanes[i] & 1) {                                                    \
          result |= 1 << i;                                                    \
        }                                                                      \
      }                                                                        \
      return result;                                                           \
    }                                                                          \
    Vectorized<value_type> operator==(                                         \
        const Vectorized<value_type>& other) const {                           \
      return Vectorized<value_type>(                                           \
          __lasx_xvseq_##suffix(values, other.values));                        \
    }                                                                          \
    Vectorized<value_type> operator!=(                                         \
        const Vectorized<value_type>& other) const;                            \
    Vectorized<value_type> operator<(                                          \
        const Vectorized<value_type>& other) const {                           \
      return Vectorized<value_type>(                                           \
          __lasx_xvslt_##suffix(values, other.values));                        \
    }                                                                          \
    Vectorized<value_type> operator<=(                                         \
        const Vectorized<value_type>& other) const {                           \
      return Vectorized<value_type>(                                           \
          __lasx_xvsle_##suffix(values, other.values));                        \
    }                                                                          \
    Vectorized<value_type> operator>(                                          \
        const Vectorized<value_type>& other) const {                           \
      return Vectorized<value_type>(                                           \
          __lasx_xvslt_##suffix(other.values, values));                        \
    }                                                                          \
    Vectorized<value_type> operator>=(                                         \
        const Vectorized<value_type>& other) const {                           \
      return Vectorized<value_type>(                                           \
          __lasx_xvsle_##suffix(other.values, values));                        \
    }                                                                          \
    Vectorized<value_type> eq(const Vectorized<value_type>& other) const;      \
    Vectorized<value_type> ne(const Vectorized<value_type>& other) const;      \
    Vectorized<value_type> gt(const Vectorized<value_type>& other) const;      \
    Vectorized<value_type> ge(const Vectorized<value_type>& other) const;      \
    Vectorized<value_type> lt(const Vectorized<value_type>& other) const;      \
    Vectorized<value_type> le(const Vectorized<value_type>& other) const;      \
  };                                                                           \
                                                                               \
  template <>                                                                  \
  inline Vectorized<int##bit##_t> operator+(                                   \
      const Vectorized<int##bit##_t>& a, const Vectorized<int##bit##_t>& b) {  \
    return Vectorized<int##bit##_t>(__lasx_xvadd_##suffix(a, b));              \
  }                                                                            \
  template <>                                                                  \
  inline Vectorized<int##bit##_t> operator-(                                   \
      const Vectorized<int##bit##_t>& a, const Vectorized<int##bit##_t>& b) {  \
    return Vectorized<int##bit##_t>(__lasx_xvsub_##suffix(a, b));              \
  }                                                                            \
  template <>                                                                  \
  inline Vectorized<int##bit##_t> operator*(                                   \
      const Vectorized<int##bit##_t>& a, const Vectorized<int##bit##_t>& b) {  \
    return Vectorized<int##bit##_t>(__lasx_xvmul_##suffix(a, b));              \
  }                                                                            \
  template <>                                                                  \
  inline Vectorized<int##bit##_t> operator/(                                   \
      const Vectorized<int##bit##_t>& a, const Vectorized<int##bit##_t>& b) {  \
    return Vectorized<int##bit##_t>(__lasx_xvdiv_##suffix(a, b));              \
  }                                                                            \
  template <>                                                                  \
  inline Vectorized<int##bit##_t> operator%(                                   \
      const Vectorized<int##bit##_t>& a, const Vectorized<int##bit##_t>& b) {  \
    return Vectorized<int##bit##_t>(__lasx_xvmod_##suffix(a, b));              \
  }                                                                            \
  template <>                                                                  \
  inline Vectorized<int##bit##_t> operator&(                                   \
      const Vectorized<int##bit##_t>& a, const Vectorized<int##bit##_t>& b) {  \
    return Vectorized<int##bit##_t>(__lasx_xvand_v(a, b));                     \
  }                                                                            \
  template <>                                                                  \
  inline Vectorized<int##bit##_t> operator|(                                   \
      const Vectorized<int##bit##_t>& a, const Vectorized<int##bit##_t>& b) {  \
    return Vectorized<int##bit##_t>(__lasx_xvor_v(a, b));                      \
  }                                                                            \
  template <>                                                                  \
  inline Vectorized<int##bit##_t> operator^(                                   \
      const Vectorized<int##bit##_t>& a, const Vectorized<int##bit##_t>& b) {  \
    return Vectorized<int##bit##_t>(__lasx_xvxor_v(a, b));                     \
  }                                                                            \
  template <>                                                                  \
  inline Vectorized<int##bit##_t> operator~(                                   \
      const Vectorized<int##bit##_t>& a) {                                     \
    return Vectorized<int##bit##_t>(__lasx_xvnor_v(a, a));                     \
  }                                                                            \
  template <>                                                                  \
  inline Vectorized<int##bit##_t> operator<<(                                  \
      const Vectorized<int##bit##_t>& a, const Vectorized<int##bit##_t>& b) {  \
    constexpr int bits = sizeof(int##bit##_t) * 8;                             \
    const __m256i bound = __lasx_xvreplgr2vr_##suffix(bits - 1);               \
    const __m256i invalid_bound = __lasx_xvreplgr2vr_##suffix(bits);           \
    const __m256i count = __lasx_xvmin_##suffix##u(b, bound);                  \
    const __m256i invalid = __lasx_xvslt_##suffix##u(invalid_bound, b);        \
    const __m256i shifted = __lasx_xvsll_##suffix(a, count);                   \
    return Vectorized<int##bit##_t>(                                           \
        __lasx_xvbitsel_v(shifted, __lasx_xvldi(0), invalid));                 \
  }                                                                            \
  template <>                                                                  \
  inline Vectorized<int##bit##_t> operator>>(                                  \
      const Vectorized<int##bit##_t>& a, const Vectorized<int##bit##_t>& b) {  \
    constexpr int bits = sizeof(int##bit##_t) * 8;                             \
    const __m256i bound = __lasx_xvreplgr2vr_##suffix(bits - 1);               \
    const __m256i count = __lasx_xvmin_##suffix##u(b, bound);                  \
    const __m256i invalid = __lasx_xvslt_##suffix##u(bound, b);                \
    const __m256i shifted = __lasx_xvsra_##suffix(a, count);                   \
    const __m256i sign =                                                       \
        __lasx_xvsrai_##suffix(static_cast<__m256i>(a), bits - 1);             \
    return Vectorized<int##bit##_t>(                                           \
        __lasx_xvbitsel_v(shifted, sign, invalid));                            \
  }                                                                            \
  inline Vectorized<int##bit##_t> Vectorized<int##bit##_t>::loadu(             \
      const void* ptr, int64_t count) {                                        \
    if (count == size() && (reinterpret_cast<uintptr_t>(ptr) & 31) == 0) {     \
      return Vectorized<int##bit##_t>(__lasx_xvld(ptr, 0));                    \
    }                                                                          \
    const int64_t n = std::clamp<int64_t>(count, 0, size());                   \
    __at_align__ value_type buffer[size()] = {};                               \
    if (n != 0) {                                                              \
      std::memcpy(buffer, ptr, static_cast<size_t>(n) * sizeof(value_type));   \
    }                                                                          \
    return Vectorized<int##bit##_t>(__lasx_xvld(buffer, 0));                   \
  }                                                                            \
  inline void Vectorized<int##bit##_t>::store(void* ptr, int64_t count)        \
      const {                                                                  \
    if (count == size() && (reinterpret_cast<uintptr_t>(ptr) & 31) == 0) {     \
      __lasx_xvst(values, ptr, 0);                                             \
      return;                                                                  \
    }                                                                          \
    const int64_t n = std::clamp<int64_t>(count, 0, size());                   \
    __at_align__ value_type buffer[size()];                                    \
    __lasx_xvst(values, buffer, 0);                                            \
    if (n != 0) {                                                              \
      std::memcpy(ptr, buffer, static_cast<size_t>(n) * sizeof(value_type));   \
    }                                                                          \
  }                                                                            \
  inline Vectorized<int##bit##_t> Vectorized<int##bit##_t>::set(               \
      const Vectorized<int##bit##_t>& a,                                       \
      const Vectorized<int##bit##_t>& b,                                       \
      int64_t count) {                                                         \
    if (count <= 0) {                                                          \
      return a;                                                                \
    }                                                                          \
    if (count >= size()) {                                                     \
      return b;                                                                \
    }                                                                          \
    value_type lane_mask[size()];                                              \
    for (const auto i : c10::irange(size())) {                                 \
      lane_mask[i] = i < count ? static_cast<value_type>(-1)                   \
                               : static_cast<value_type>(0);                   \
    }                                                                          \
    __m256i mask_vec;                                                          \
    std::memcpy(&mask_vec, lane_mask, sizeof(mask_vec));                       \
    return Vectorized<int##bit##_t>(                                           \
        __lasx_xvbitsel_v(a.values, b.values, mask_vec));                      \
  }                                                                            \
  inline int##bit##_t Vectorized<int##bit##_t>::reduce_add() const {           \
    __at_align__ value_type buffer[size()];                                    \
    store(buffer);                                                             \
    std::make_unsigned_t<value_type> sum = 0;                                  \
    for (const auto i : c10::irange(size())) {                                 \
      sum += static_cast<std::make_unsigned_t<value_type>>(buffer[i]);         \
    }                                                                          \
    return c10::bit_cast<value_type>(sum);                                     \
  }                                                                            \
  inline int##bit##_t Vectorized<int##bit##_t>::reduce_max() const {           \
    __at_align__ value_type buffer[size()];                                    \
    store(buffer);                                                             \
    value_type result = buffer[0];                                             \
    for (const auto i : c10::irange(1, size())) {                              \
      result = std::max(result, buffer[i]);                                    \
    }                                                                          \
    return result;                                                             \
  }                                                                            \
  template <typename step_t>                                                   \
  inline Vectorized<int##bit##_t> Vectorized<int##bit##_t>::arange(            \
      int##bit##_t base, step_t step) {                                        \
    const Vectorized<int##bit##_t> base_vec(base);                             \
    const Vectorized<int##bit##_t> step_vec(static_cast<int##bit##_t>(step));  \
    __at_align__ int##bit##_t step_sizes[size()];                              \
    for (const auto i : c10::irange(size())) {                                 \
      step_sizes[i] = static_cast<int##bit##_t>(i);                            \
    }                                                                          \
    return base_vec + Vectorized<int##bit##_t>(step_sizes) * step_vec;         \
  }                                                                            \
  inline Vectorized<int##bit##_t> Vectorized<int##bit##_t>::operator!=(        \
      const Vectorized<int##bit##_t>& other) const {                           \
    return ~(*this == other);                                                  \
  }                                                                            \
  inline Vectorized<int##bit##_t> Vectorized<int##bit##_t>::eq(                \
      const Vectorized<int##bit##_t>& other) const {                           \
    return (*this == other) & Vectorized<int##bit##_t>(1);                     \
  }                                                                            \
  inline Vectorized<int##bit##_t> Vectorized<int##bit##_t>::ne(                \
      const Vectorized<int##bit##_t>& other) const {                           \
    return (*this != other) & Vectorized<int##bit##_t>(1);                     \
  }                                                                            \
  inline Vectorized<int##bit##_t> Vectorized<int##bit##_t>::gt(                \
      const Vectorized<int##bit##_t>& other) const {                           \
    return (*this > other) & Vectorized<int##bit##_t>(1);                      \
  }                                                                            \
  inline Vectorized<int##bit##_t> Vectorized<int##bit##_t>::ge(                \
      const Vectorized<int##bit##_t>& other) const {                           \
    return (*this >= other) & Vectorized<int##bit##_t>(1);                     \
  }                                                                            \
  inline Vectorized<int##bit##_t> Vectorized<int##bit##_t>::lt(                \
      const Vectorized<int##bit##_t>& other) const {                           \
    return (*this < other) & Vectorized<int##bit##_t>(1);                      \
  }                                                                            \
  inline Vectorized<int##bit##_t> Vectorized<int##bit##_t>::le(                \
      const Vectorized<int##bit##_t>& other) const {                           \
    return (*this <= other) & Vectorized<int##bit##_t>(1);                     \
  }                                                                            \
  template <>                                                                  \
  inline Vectorized<int##bit##_t> minimum(                                     \
      const Vectorized<int##bit##_t>& a, const Vectorized<int##bit##_t>& b) {  \
    return Vectorized<int##bit##_t>(__lasx_xvmin_##suffix(a, b));              \
  }                                                                            \
  template <>                                                                  \
  inline Vectorized<int##bit##_t> maximum(                                     \
      const Vectorized<int##bit##_t>& a, const Vectorized<int##bit##_t>& b) {  \
    return Vectorized<int##bit##_t>(__lasx_xvmax_##suffix(a, b));              \
  }                                                                            \
  template <>                                                                  \
  inline Vectorized<int##bit##_t> clamp(                                       \
      const Vectorized<int##bit##_t>& a,                                       \
      const Vectorized<int##bit##_t>& min,                                     \
      const Vectorized<int##bit##_t>& max) {                                   \
    return minimum(max, maximum(min, a));                                      \
  }                                                                            \
  template <>                                                                  \
  inline Vectorized<int##bit##_t> clamp_max(                                   \
      const Vectorized<int##bit##_t>& a,                                       \
      const Vectorized<int##bit##_t>& max) {                                   \
    return minimum(max, a);                                                    \
  }                                                                            \
  template <>                                                                  \
  inline Vectorized<int##bit##_t> clamp_min(                                   \
      const Vectorized<int##bit##_t>& a,                                       \
      const Vectorized<int##bit##_t>& min) {                                   \
    return maximum(min, a);                                                    \
  }

VEC_INT_LASX_TEMPLATE(4, 64, d)
VEC_INT_LASX_TEMPLATE(8, 32, w)
VEC_INT_LASX_TEMPLATE(16, 16, h)
VEC_INT_LASX_TEMPLATE(32, 8, b)

#undef VEC_INT_LASX_TEMPLATE

} // namespace CPU_CAPABILITY
} // namespace at::vec

#endif // defined(CPU_CAPABILITY_LASX)

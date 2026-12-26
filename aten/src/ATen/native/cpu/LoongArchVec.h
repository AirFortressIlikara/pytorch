// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
//
// Shared 128-bit LSX primitives for host kernels.
#ifndef ATEN_NATIVE_CPU_LOONGARCH_VEC_H
#define ATEN_NATIVE_CPU_LOONGARCH_VEC_H

#if defined(__loongarch_sx)
#include <lsxintrin.h>
#include <cstdint>
#include <cstring>

namespace at::native {

using v4f = float __attribute__((vector_size(16)));
using v4i = int32_t __attribute__((vector_size(16)));

inline float hsum4(v4f v) {
  return (v[0] + v[1]) + (v[2] + v[3]);
}

inline v4f load_u4(const float* p) {
  v4f v;
  std::memcpy(&v, p, sizeof(v4f));
  return v;
}

inline void store_u4(float* p, v4f v) {
  std::memcpy(p, &v, sizeof(v4f));
}

} // namespace at::native
#endif // defined(__loongarch_sx)

#if defined(__loongarch_asx)
#include <lasxintrin.h>
#include <cstdint>
#include <cstring>

namespace at::native {

using v8f = float __attribute__((vector_size(32)));
using v8i = int32_t __attribute__((vector_size(32)));

inline float hsum8(v8f v) {
  return ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
}

inline v8f load_u8(const float* p) {
  v8f v;
  std::memcpy(&v, p, sizeof(v8f));
  return v;
}

inline void store_u8(float* p, v8f v) {
  std::memcpy(p, &v, sizeof(v8f));
}

} // namespace at::native
#endif // defined(__loongarch_asx)

#endif // ATEN_NATIVE_CPU_LOONGARCH_VEC_H

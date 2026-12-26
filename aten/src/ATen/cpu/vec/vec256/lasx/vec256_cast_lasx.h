#pragma once

#include <ATen/cpu/vec/intrinsics.h>
#include <ATen/cpu/vec/vec256/lasx/vec256_bfloat16_lasx.h>
#include <ATen/cpu/vec/vec256/lasx/vec256_complex_double_lasx.h>
#include <ATen/cpu/vec/vec256/lasx/vec256_complex_float_lasx.h>
#include <ATen/cpu/vec/vec256/lasx/vec256_double_lasx.h>
#include <ATen/cpu/vec/vec256/lasx/vec256_float_lasx.h>
#include <ATen/cpu/vec/vec256/lasx/vec256_int_lasx.h>
#include <ATen/cpu/vec/vec256/lasx/vec256_qint_lasx.h>
#include <ATen/cpu/vec/vec256/lasx/vec256_uint_lasx.h>
#include <ATen/cpu/vec/vec_base.h>
#include <ATen/cpu/vec/vec_convert.h>

#if !defined(C10_MOBILE)
#include <ATen/cpu/vec/vec256/lasx/vec256_half_lasx.h>
#endif

namespace at::vec {
// See Note [CPU_CAPABILITY namespace]
inline namespace CPU_CAPABILITY {
#if defined(CPU_CAPABILITY_LASX)

// Numeric conversion uses the generic VecConvert lane loop and c10::convert.
// CastImpl remains the generic bit-preserving path.

#endif // defined(CPU_CAPABILITY_LASX)
} // namespace CPU_CAPABILITY
} // namespace at::vec

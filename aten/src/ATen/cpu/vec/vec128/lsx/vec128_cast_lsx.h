#pragma once

#include <ATen/cpu/vec/intrinsics.h>
#include <ATen/cpu/vec/vec128/lsx/vec128_bfloat16_lsx.h>
#include <ATen/cpu/vec/vec128/lsx/vec128_complex_double_lsx.h>
#include <ATen/cpu/vec/vec128/lsx/vec128_complex_float_lsx.h>
#include <ATen/cpu/vec/vec128/lsx/vec128_double_lsx.h>
#include <ATen/cpu/vec/vec128/lsx/vec128_float_lsx.h>
#include <ATen/cpu/vec/vec128/lsx/vec128_int_lsx.h>
#include <ATen/cpu/vec/vec128/lsx/vec128_qint_lsx.h>
#include <ATen/cpu/vec/vec128/lsx/vec128_uint_lsx.h>
#include <ATen/cpu/vec/vec_base.h>
#include <ATen/cpu/vec/vec_convert.h>

#if !defined(C10_MOBILE)
#include <ATen/cpu/vec/vec128/lsx/vec128_half_lsx.h>
#endif

namespace at::vec {
// See Note [CPU_CAPABILITY namespace]
inline namespace CPU_CAPABILITY {
#if defined(CPU_CAPABILITY_LSX)

// Numeric conversion uses the generic VecConvert lane loop and c10::convert.
// This preserves c10's float-to-uint8 narrowing, saturation and NaN behavior,
// and zero-fills destination lanes beyond the common vector length. CastImpl
// remains the generic bit-preserving path; do not replace it with a numeric
// conversion here.

#endif // defined(CPU_CAPABILITY_LSX)
} // namespace CPU_CAPABILITY
} // namespace at::vec

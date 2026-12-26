#pragma once

#include <ATen/core/Tensor.h>
#include <ATen/Parallel.h>
#include <ATen/native/cpu/LoongArchOps.h>

#include <optional>

#if defined(CPU_CAPABILITY_LASX) || defined(CPU_CAPABILITY_LSX)
namespace at::native {

inline bool maybe_upsample_nearest2d_loongarch(
    const Tensor& output,
    const Tensor& input,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  if (input.scalar_type() != ScalarType::Float || input.dim() != 4 ||
      !input.is_contiguous() || !output.is_contiguous() ||
      at::in_parallel_region()) {
    return false;
  }
  const int64_t N = input.size(0);
  const int64_t C = input.size(1);
  const int64_t IH = input.size(2);
  const int64_t IW = input.size(3);
  const int64_t OH = output.size(2);
  const int64_t OW = output.size(3);
  const bool identity = OH == IH && OW == IW;
  const bool exact2x = OH == 2 * IH && OW == 2 * IW;
  const auto scale_matches =
      [](std::optional<double> scale, int64_t in, int64_t out) {
        return !scale.has_value() ||
            *scale == static_cast<double>(out) / static_cast<double>(in);
      };
  if (!(identity || exact2x) || !scale_matches(scales_h, IH, OH) ||
      !scale_matches(scales_w, IW, OW)) {
    return false;
  }
#if defined(CPU_CAPABILITY_LASX)
  lasx_upsample_nearest2d_f32(
#else
  lsx_upsample_nearest2d_f32(
#endif
      input.data_ptr<float>(),
      output.data_ptr<float>(),
      N,
      C,
      IH,
      IW,
      OH,
      OW);
  return true;
}

} // namespace at::native
#endif // defined(CPU_CAPABILITY_LASX) || defined(CPU_CAPABILITY_LSX)

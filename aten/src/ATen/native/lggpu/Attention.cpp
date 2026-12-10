// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>

#include <ATen/ATen.h>
#include <ATen/native/lggpu/LggpuKernelHooks.h>

namespace at::native {

Tensor scaled_dot_product_attention_lggpu(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const std::optional<Tensor>& attn_mask,
    double dropout_p,
    bool is_causal,
    std::optional<double> scale,
    bool enable_gqa) {
  if (auto result = lggpu::TrySdpa(
          query,
          key,
          value,
          attn_mask,
          dropout_p,
          is_causal,
          scale,
          enable_gqa)) {
    return *result;
  }
  std::optional<Tensor> mask_cpu;
  if (attn_mask.has_value() && attn_mask->defined()) {
    mask_cpu = attn_mask->to(at::kCPU);
  }
  return at::scaled_dot_product_attention(
             query.to(at::kCPU),
             key.to(at::kCPU),
             value.to(at::kCPU),
             mask_cpu,
             dropout_p,
             is_causal,
             scale,
             enable_gqa)
      .to(query.device());
}

} // namespace at::native

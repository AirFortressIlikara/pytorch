// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>

#include <ATen/ATen.h>
#include <ATen/native/lggpu/LggpuKernelHooks.h>
#include <ATen/ops/scaled_dot_product_attention_native.h>
#include <c10/lggpu/LggpuRuntime.h>

namespace at::native {

Tensor& softmax_out_lggpu(
    const Tensor& self,
    int64_t dim,
    bool half_to_float,
    Tensor& out) {
  const auto out_dtype = half_to_float ? at::kFloat : self.scalar_type();
  if (!self.is_lggpu() || !out.is_lggpu()) {
    Tensor tmp = at::_softmax(self.to(at::kCPU), dim, half_to_float);
    out.resize_(tmp.sizes()).copy_(tmp);
    return out;
  }
  out.resize_(self.sizes());
  if (out.numel() == 0) {
    return out;
  }
  c10::lggpu::SyncBeforeHostRead();
  Tensor cpu_self = at::from_blob(
      const_cast<void*>(self.data_ptr()),
      self.sizes(),
      self.strides(),
      at::TensorOptions().dtype(self.dtype()).device(at::kCPU));
  Tensor cpu_out = at::from_blob(
      out.data_ptr(),
      out.sizes(),
      out.strides(),
      at::TensorOptions().dtype(out_dtype).device(at::kCPU));
  at::_softmax_out(cpu_out, cpu_self, dim, half_to_float);
  return out;
}

Tensor softmax_lggpu(const Tensor& self, int64_t dim, bool half_to_float) {
  const auto out_dtype = half_to_float ? at::kFloat : self.scalar_type();
  Tensor out = at::empty(self.sizes(), self.options().dtype(out_dtype));
  return softmax_out_lggpu(self, dim, half_to_float, out);
}

Tensor scaled_dot_product_attention_lggpu(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const std::optional<Tensor>& attn_mask,
    double dropout_p,
    bool is_causal,
    std::optional<double> scale,
    bool enable_gqa) {
  auto is_unbacked = [](const Tensor& t) {
    return t.is_fake() || t.is_meta() ||
        t.key_set().has(c10::DispatchKey::Python) ||
        (t.numel() > 0 && (!t.has_storage() || t.storage().data() == nullptr));
  };
  if (is_unbacked(query) || is_unbacked(key) || is_unbacked(value) ||
      (attn_mask.has_value() && attn_mask->defined() &&
       is_unbacked(*attn_mask))) {
    return at::native::scaled_dot_product_attention(
        query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa);
  }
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

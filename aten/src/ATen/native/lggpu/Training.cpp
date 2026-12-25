// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>

#include <ATen/ATen.h>
#include <ATen/native/lggpu/lggpu_backend.h>

#include "lggpu_blas.h"

#include <cmath>
#include <tuple>
#include <vector>

namespace at::native {

std::tuple<Tensor, Tensor, Tensor> native_layer_norm_backward_lggpu(
    const Tensor& grad_out,
    const Tensor& input,
    IntArrayRef normalized_shape,
    const Tensor& mean,
    const Tensor& rstd,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    std::array<bool, 3> output_mask) {
  if (input.scalar_type() == at::kFloat && grad_out.scalar_type() == at::kFloat &&
      input.is_contiguous() && grad_out.is_contiguous() && rstd.is_contiguous() &&
      rstd.scalar_type() == at::kFloat) {
    int64_t cols = 1;
    for (int64_t d : normalized_shape) cols *= d;
    if (cols > 0 && (input.numel() % cols) == 0) {
      const int64_t rows = input.numel() / cols;
      const bool has_w = weight.has_value() && weight->defined();
      const bool w_ok = !has_w ||
          (weight->scalar_type() == at::kFloat && weight->is_contiguous() &&
           weight->numel() == cols);
      if (rows > 0 && w_ok && rstd.numel() == rows) {
        lggpu::LggpuSyncBeforeHostRead();
        // Recover effective eps per row? lggpu_layernorm_backward_f32 uses exact eps;
        // infer eps only when needed or use standard 1e-5f fallback check via CPU if rstd differs.
        const float* x_ptr = input.data_ptr<float>();
        const float* dy_ptr = grad_out.data_ptr<float>();
        const float* w_ptr = has_w ? weight->data_ptr<float>() : nullptr;
        const float* rstd_ptr = rstd.data_ptr<float>();

        // Derive mean variance-matched eps from row 0 (exact for uniform eps across rows).
        const float inv_cols = 1.0f / static_cast<float>(cols);
        double m0 = 0.0, v0 = 0.0;
        for (int64_t c = 0; c < cols; ++c) m0 += static_cast<double>(x_ptr[c]);
        m0 *= static_cast<double>(inv_cols);
        for (int64_t c = 0; c < cols; ++c) {
          const double d = static_cast<double>(x_ptr[c]) - m0;
          v0 += d * d;
        }
        v0 *= static_cast<double>(inv_cols);
        const double inv0 = static_cast<double>(rstd_ptr[0]);
        const float eff_eps = (inv0 > 0.0)
            ? static_cast<float>(std::max(0.0, 1.0 / (inv0 * inv0) - v0))
            : 1e-5f;

        Tensor dX = at::empty_like(input);
        Tensor dW = output_mask[1]
            ? at::zeros(normalized_shape, input.options())
            : Tensor();
        Tensor dB = output_mask[2]
            ? at::zeros(normalized_shape, input.options())
            : Tensor();
        if (lggpu_layernorm_backward_f32(
                dX.data_ptr<float>(),
                output_mask[1] ? dW.data_ptr<float>() : nullptr,
                output_mask[2] ? dB.data_ptr<float>() : nullptr,
                dy_ptr, x_ptr, w_ptr, rows, cols, eff_eps)) {
          return {
              output_mask[0] ? dX : Tensor(),
              output_mask[1] ? dW : Tensor(),
              output_mask[2] ? dB : Tensor()};
        }
      }
    }
  }

  std::optional<Tensor> w_cpu, b_cpu;
  if (weight.has_value() && weight->defined()) w_cpu = weight->to(at::kCPU);
  if (bias.has_value() && bias->defined()) b_cpu = bias->to(at::kCPU);
  auto res = at::native_layer_norm_backward(
      grad_out.to(at::kCPU), input.to(at::kCPU), normalized_shape,
      mean.to(at::kCPU), rstd.to(at::kCPU), w_cpu, b_cpu, output_mask);
  return {
      output_mask[0] ? std::get<0>(res).to(input.device()) : Tensor(),
      output_mask[1] ? std::get<1>(res).to(input.device()) : Tensor(),
      output_mask[2] ? std::get<2>(res).to(input.device()) : Tensor()};
}

void _fused_adamw_lggpu_(
    TensorList params,
    TensorList grads,
    TensorList exp_avgs,
    TensorList exp_avg_sqs,
    TensorList max_exp_avg_sqs,
    TensorList state_steps,
    const double lr,
    const double beta1,
    const double beta2,
    const double weight_decay,
    const double eps,
    const bool amsgrad,
    const bool maximize,
    const std::optional<Tensor>& grad_scale,
    const std::optional<Tensor>& found_inf) {
  const bool fast_ok = !amsgrad && !maximize &&
      !(grad_scale.has_value() && grad_scale->defined()) &&
      !(found_inf.has_value() && found_inf->defined());
  if (fast_ok) {
    lggpu::LggpuSyncBeforeHostRead();
    const size_t n_tensors = params.size();
    bool all_handled = true;
    for (size_t i = 0; i < n_tensors; ++i) {
      if (params[i].scalar_type() != at::kFloat ||
          grads[i].scalar_type() != at::kFloat ||
          exp_avgs[i].scalar_type() != at::kFloat ||
          exp_avg_sqs[i].scalar_type() != at::kFloat ||
          !params[i].is_contiguous() || !grads[i].is_contiguous() ||
          !exp_avgs[i].is_contiguous() || !exp_avg_sqs[i].is_contiguous()) {
        all_handled = false;
        break;
      }
      int64_t step = 0;
      const Tensor& st = state_steps[i];
      if (st.scalar_type() == at::kFloat) {
        step = static_cast<int64_t>(st.item<float>());
      } else if (st.scalar_type() == at::kLong) {
        step = st.item<int64_t>();
      } else if (st.scalar_type() == at::kInt) {
        step = static_cast<int64_t>(st.item<int32_t>());
      } else {
        all_handled = false;
        break;
      }
      if (!lggpu_adamw_step_f32(
              params[i].data_ptr<float>(),
              exp_avgs[i].data_ptr<float>(),
              exp_avg_sqs[i].data_ptr<float>(),
              grads[i].data_ptr<float>(),
              params[i].numel(),
              static_cast<float>(lr),
              static_cast<float>(beta1),
              static_cast<float>(beta2),
              static_cast<float>(eps),
              static_cast<float>(weight_decay),
              step)) {
        all_handled = false;
        break;
      }
    }
    if (all_handled) return;
  }
  TORCH_CHECK(false, "_fused_adamw_lggpu_: unsupported dtype/layout/options");
}

void _fused_sgd_lggpu_(
    TensorList params,
    TensorList grads,
    TensorList momentum_buffer_list,
    const double weight_decay,
    const double momentum,
    const double lr,
    const double dampening,
    const bool nesterov,
    const bool maximize,
    const bool is_first_step,
    const std::optional<Tensor>& grad_scale,
    const std::optional<Tensor>& found_inf) {
  TORCH_CHECK(!maximize && !(grad_scale.has_value() && grad_scale->defined()) &&
                  !(found_inf.has_value() && found_inf->defined()),
              "_fused_sgd_lggpu_: unsupported maximize/grad_scale/found_inf options");
  lggpu::LggpuSyncBeforeHostRead();
  const size_t n_tensors = params.size();
  for (size_t i = 0; i < n_tensors; ++i) {
    TORCH_CHECK(params[i].scalar_type() == at::kFloat &&
                    grads[i].scalar_type() == at::kFloat &&
                    params[i].is_contiguous() && grads[i].is_contiguous(),
                "_fused_sgd_lggpu_: requires contiguous FP32 tensors");
    float* buf_ptr = nullptr;
    if (momentum != 0.0) {
      TORCH_CHECK(i < momentum_buffer_list.size() &&
                      momentum_buffer_list[i].defined() &&
                      momentum_buffer_list[i].scalar_type() == at::kFloat &&
                      momentum_buffer_list[i].is_contiguous(),
                  "_fused_sgd_lggpu_: invalid momentum buffer");
      if (is_first_step) {
        // First step: zero buffer so lggpu_sgd_step_f32 writes g into buf (when dampening==0).
        momentum_buffer_list[i].zero_();
      }
      buf_ptr = momentum_buffer_list[i].data_ptr<float>();
    }
    const bool ok = lggpu_sgd_step_f32(
        params[i].data_ptr<float>(),
        buf_ptr,
        grads[i].data_ptr<float>(),
        params[i].numel(),
        static_cast<float>(lr),
        static_cast<float>(momentum),
        static_cast<float>(is_first_step ? 0.0 : dampening),
        static_cast<float>(weight_decay),
        nesterov);
    TORCH_CHECK(ok, "_fused_sgd_lggpu_: lggpu_sgd_step_f32 failed");
  }
}

Tensor embedding_dense_backward_lggpu(
    const Tensor& grad_output,
    const Tensor& indices,
    int64_t num_weights,
    int64_t padding_idx,
    bool scale_grad_by_freq) {
  if (grad_output.scalar_type() == at::kFloat && grad_output.is_contiguous() &&
      grad_output.dim() >= 2 && padding_idx < 0 && !scale_grad_by_freq &&
      (indices.scalar_type() == at::kLong || indices.scalar_type() == at::kInt) &&
      indices.is_contiguous() && num_weights > 0) {
    const int64_t dim = grad_output.size(-1);
    const int64_t seq_len = indices.numel();
    if (dim > 0 && grad_output.numel() == seq_len * dim) {
      lggpu::LggpuSyncBeforeHostRead();
      std::vector<int32_t> ids32;
      const int32_t* ids_ptr = nullptr;
      if (indices.scalar_type() == at::kInt) {
        ids_ptr = indices.data_ptr<int32_t>();
      } else {
        ids32.resize(static_cast<size_t>(seq_len));
        const int64_t* p64 = indices.data_ptr<int64_t>();
        bool range_ok = true;
        for (int64_t i = 0; i < seq_len; ++i) {
          if (p64[i] < 0 || p64[i] >= num_weights) {
            range_ok = false;
            break;
          }
          ids32[static_cast<size_t>(i)] = static_cast<int32_t>(p64[i]);
        }
        if (range_ok) ids_ptr = ids32.data();
      }
      if (ids_ptr != nullptr) {
        Tensor dtable = at::zeros({num_weights, dim}, grad_output.options());
        if (lggpu_embedding_backward_f32(
                dtable.data_ptr<float>(),
                grad_output.data_ptr<float>(),
                ids_ptr, seq_len, num_weights, dim)) {
          return dtable;
        }
      }
    }
  }
  return at::embedding_dense_backward(
      grad_output.to(at::kCPU), indices.to(at::kCPU), num_weights, padding_idx,
      scale_grad_by_freq)
      .to(grad_output.device());
}

Tensor native_dropout_backward_lggpu(
    const Tensor& grad_output,
    const Tensor& mask,
    double scale) {
  if (grad_output.scalar_type() == at::kFloat && grad_output.is_contiguous() &&
      mask.is_contiguous() && mask.numel() == grad_output.numel() &&
      scale >= 1.0 && (mask.scalar_type() == at::kBool || mask.scalar_type() == at::kFloat)) {
    lggpu::LggpuSyncBeforeHostRead();
    const int64_t n = grad_output.numel();
    std::vector<float> mask_f32;
    const float* m_ptr = nullptr;
    if (mask.scalar_type() == at::kFloat) {
      m_ptr = mask.data_ptr<float>();
    } else {
      mask_f32.resize(static_cast<size_t>(n));
      const bool* mb = mask.data_ptr<bool>();
      for (int64_t i = 0; i < n; ++i) mask_f32[static_cast<size_t>(i)] = mb[i] ? 1.0f : 0.0f;
      m_ptr = mask_f32.data();
    }
    const float p = (scale > 1.0) ? static_cast<float>(1.0 - 1.0 / scale) : 0.0f;
    Tensor dx = at::empty_like(grad_output);
    if (lggpu_dropout_backward_f32(
            dx.data_ptr<float>(), grad_output.data_ptr<float>(), m_ptr, n, p)) {
      return dx;
    }
  }
  return at::native_dropout_backward(
      grad_output.to(at::kCPU), mask.to(at::kCPU), scale)
      .to(grad_output.device());
}

} // namespace at::native

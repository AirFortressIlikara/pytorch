// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// LG200 lggpu backend: bindings.
// Split out of lggpu_backend.cpp on 2026-11-30; shared state and
// declarations are in lggpu_backend.h.
#include <ATen/native/lggpu/lggpu_backend.h>

namespace at::lggpu {

::at::Tensor& index_copy_inplace(
    ::at::Tensor& self,
    int64_t dim,
    const ::at::Tensor& index,
    const ::at::Tensor& source) {
  dim = ::at::maybe_wrap_dim(dim, self.dim());
  if (self.is_contiguous() && source.scalar_type() == self.scalar_type() &&
      index.dim() <= 1 &&
      (index.scalar_type() == ::at::kLong ||
       index.scalar_type() == ::at::kInt) &&
      self.dim() == source.dim()) {
    const ::at::Tensor src_c = source.is_alias_of(self)
        ? source.clone()
        : (source.is_contiguous() ? source : source.contiguous());
    at::native::lggpu::LggpuSyncBeforeHostRead();
    const ::at::Tensor idx_c =
        index.is_contiguous() ? index : index.contiguous();
    const int64_t n_idx = idx_c.numel();
    bool shape_ok = (src_c.size(dim) == n_idx);
    int64_t outer = 1, inner = 1;
    for (int64_t d = 0; d < self.dim() && shape_ok; ++d) {
      if (d == dim)
        continue;
      if (src_c.size(d) != self.size(d)) {
        shape_ok = false;
        break;
      }
      if (d < dim)
        outer *= self.size(d);
      else
        inner *= self.size(d);
    }
    if (shape_ok) {
      const int64_t dim_size = self.size(dim);
      const size_t slice_bytes =
          static_cast<size_t>(inner) * self.element_size();
      uint8_t* dst_base = static_cast<uint8_t*>(self.data_ptr());
      const uint8_t* src_base = static_cast<const uint8_t*>(src_c.data_ptr());
      const bool is_i64 = (idx_c.scalar_type() == ::at::kLong);
      const int64_t* p64 = is_i64 ? idx_c.data_ptr<int64_t>() : nullptr;
      const int32_t* p32 = is_i64 ? nullptr : idx_c.data_ptr<int32_t>();
      for (int64_t i = 0; i < n_idx; ++i) {
        int64_t pos = is_i64 ? p64[i] : static_cast<int64_t>(p32[i]);
        if (pos < 0)
          pos += dim_size;
        TORCH_CHECK(
            pos >= 0 && pos < dim_size, "index_copy_: index out of range");
        for (int64_t o = 0; o < outer; ++o) {
          std::memcpy(
              dst_base +
                  (static_cast<size_t>(o * dim_size + pos)) * slice_bytes,
              src_base + (static_cast<size_t>(o * n_idx + i)) * slice_bytes,
              slice_bytes);
        }
      }
      return self;
    }
  }
  ::at::Tensor tmp = self.to(::at::kCPU);
  tmp.index_copy_(dim, index.to(::at::kCPU), source.to(::at::kCPU));
  self.copy_(tmp);
  return self;
}

::at::Tensor& index_add_inplace(
    ::at::Tensor& self,
    int64_t dim,
    const ::at::Tensor& index,
    const ::at::Tensor& source,
    const ::at::Scalar& alpha) {
  dim = ::at::maybe_wrap_dim(dim, self.dim());
  if (self.is_lggpu() && self.is_contiguous() &&
      self.scalar_type() == ::at::kFloat &&
      source.scalar_type() == ::at::kFloat && index.dim() <= 1 &&
      (index.scalar_type() == ::at::kLong ||
       index.scalar_type() == ::at::kInt)) {
    const ::at::Tensor idx_c =
        index.is_contiguous() ? index : index.contiguous();
    const ::at::Tensor src_c = source.is_alias_of(self)
        ? source.clone()
        : (source.is_contiguous() ? source : source.contiguous());
    at::native::lggpu::LggpuSyncBeforeHostRead();
    const int64_t n_idx = idx_c.numel();
    bool shape_ok = (src_c.dim() == self.dim() && src_c.size(dim) == n_idx);
    int64_t outer = 1, inner = 1;
    for (int64_t d = 0; d < self.dim() && shape_ok; ++d) {
      if (d == dim)
        continue;
      if (src_c.size(d) != self.size(d)) {
        shape_ok = false;
      } else if (d < dim) {
        outer *= self.size(d);
      } else {
        inner *= self.size(d);
      }
    }
    if (shape_ok) {
      const float a_val = alpha.to<float>();
      const int64_t dim_size = self.size(dim);
      float* dst_base = self.data_ptr<float>();
      const float* src_base = src_c.data_ptr<float>();
      const bool is_i64 = (idx_c.scalar_type() == ::at::kLong);
      const int64_t* p64 = is_i64 ? idx_c.data_ptr<int64_t>() : nullptr;
      const int32_t* p32 = is_i64 ? nullptr : idx_c.data_ptr<int32_t>();
      for (int64_t i = 0; i < n_idx; ++i) {
        int64_t pos = is_i64 ? p64[i] : static_cast<int64_t>(p32[i]);
        if (pos < 0)
          pos += dim_size;
        TORCH_CHECK(
            pos >= 0 && pos < dim_size, "index_add_: index out of range");
        for (int64_t o = 0; o < outer; ++o) {
          float* dst = dst_base + (o * dim_size + pos) * inner;
          const float* src = src_base + (o * n_idx + i) * inner;
          if (a_val == 1.0f) {
            for (int64_t k = 0; k < inner; ++k)
              dst[k] += src[k];
          } else {
            for (int64_t k = 0; k < inner; ++k)
              dst[k] += a_val * src[k];
          }
        }
      }
      return self;
    }
  }
  ::at::Tensor tmp = self.to(::at::kCPU);
  tmp.index_add_(dim, index.to(::at::kCPU), source.to(::at::kCPU), alpha);
  self.copy_(tmp);
  return self;
}

::at::Tensor& index_add_out(
    const ::at::Tensor& self,
    int64_t dim,
    const ::at::Tensor& index,
    const ::at::Tensor& source,
    const ::at::Scalar& alpha,
    ::at::Tensor& out) {
  out.resize_(self.sizes());
  out.copy_(self);
  return index_add_inplace(out, dim, index, source, alpha);
}

// Check whether a tensor is 2D row-strided (innermost dim contiguous,
// outer dims contiguous over the row stride) so narrow/chunk slices run
// without copying.
static bool is_row_strided_2d(const ::at::Tensor& t) {
  if (t.dim() < 2 || t.stride(-1) != 1 || t.stride(-2) < t.size(-1) ||
      t.numel() <= 0) {
    return false;
  }
  for (int64_t d = 0; d < t.dim() - 2; ++d) {
    if (t.stride(d) != t.size(d + 1) * t.stride(d + 1)) {
      return false;
    }
  }
  return true;
}

template <typename CpuFn>
::at::Tensor uma_unary_tensor(
    int op,
    float p0,
    float p1,
    float p2,
    const ::at::Tensor& self,
    CpuFn&& cpu_fn) {
  if (self.is_lggpu() && self.scalar_type() == ::at::kFloat) {
    if (self.numel() == 0) {
      return ::at::empty_like(self);
    }
    if (!self.is_contiguous() && is_row_strided_2d(self)) {
      ::at::Tensor out = ::at::empty(self.sizes(), self.options());
      const int64_t cols = self.size(-1);
      const int64_t rows = self.numel() / cols;
      at::native::lggpu::LggpuSyncBeforeHostRead();
      at::native::lsx_act_strided2d_f32(
          op,
          p0,
          p1,
          p2,
          self.data_ptr<float>(),
          out.data_ptr<float>(),
          rows,
          cols,
          self.stride(-2),
          cols);
      return out;
    }
    const ::at::Tensor x = self.is_contiguous() ? self : self.contiguous();
    ::at::Tensor out = ::at::empty_like(x);
    at::native::lggpu::LggpuSyncBeforeHostRead();
    at::native::lsx_act_f32(
        op, p0, p1, p2, x.data_ptr<float>(), out.data_ptr<float>(), x.numel());
    return out;
  }
  return cpu_fn(self.to(::at::kCPU)).to(self.device());
}

template <typename CpuInplaceFn>
::at::Tensor& uma_unary_inplace(
    int op,
    float p0,
    float p1,
    float p2,
    ::at::Tensor& self,
    CpuInplaceFn&& cpu_fn) {
  if (self.is_lggpu() && self.scalar_type() == ::at::kFloat) {
    if (self.numel() == 0) {
      return self;
    }
    if (self.is_contiguous()) {
      at::native::lggpu::LggpuSyncBeforeHostRead();
      float* p = self.data_ptr<float>();
      at::native::lsx_act_f32(op, p0, p1, p2, p, p, self.numel());
      return self;
    }
    if (is_row_strided_2d(self)) {
      const int64_t cols = self.size(-1);
      const int64_t rows = self.numel() / cols;
      const int64_t st = self.stride(-2);
      at::native::lggpu::LggpuSyncBeforeHostRead();
      float* p = self.data_ptr<float>();
      at::native::lsx_act_strided2d_f32(
          op, p0, p1, p2, p, p, rows, cols, st, st);
      return self;
    }
  }
  ::at::Tensor tmp = self.to(::at::kCPU);
  cpu_fn(tmp);
  self.copy_(tmp);
  return self;
}

template <typename CpuOutFn>
::at::Tensor& uma_unary_out(
    int op,
    float p0,
    float p1,
    float p2,
    const ::at::Tensor& self,
    ::at::Tensor& out,
    CpuOutFn&& cpu_fn) {
  out.resize_(self.sizes());
  if (self.is_lggpu() && out.is_lggpu() && self.scalar_type() == ::at::kFloat &&
      out.scalar_type() == ::at::kFloat && out.is_contiguous()) {
    if (self.numel() == 0) {
      return out;
    }
    const bool safe_alias = !out.is_alias_of(self) ||
        (self.is_contiguous() && out.data_ptr() == self.data_ptr());
    if (safe_alias) {
      if (!self.is_contiguous() && is_row_strided_2d(self)) {
        const int64_t cols = self.size(-1);
        const int64_t rows = self.numel() / cols;
        at::native::lggpu::LggpuSyncBeforeHostRead();
        at::native::lsx_act_strided2d_f32(
            op,
            p0,
            p1,
            p2,
            self.data_ptr<float>(),
            out.data_ptr<float>(),
            rows,
            cols,
            self.stride(-2),
            cols);
        return out;
      }
      const ::at::Tensor x = self.is_contiguous() ? self : self.contiguous();
      at::native::lggpu::LggpuSyncBeforeHostRead();
      at::native::lsx_act_f32(
          op,
          p0,
          p1,
          p2,
          x.data_ptr<float>(),
          out.data_ptr<float>(),
          x.numel());
      return out;
    }
  }
  out.copy_(cpu_fn(self.to(::at::kCPU)));
  return out;
}

::at::Tensor relu_uma_tensor(const ::at::Tensor& self) {
  if (at::native::lggpu::Cfg().ew_add_image != nullptr &&
      at::native::lggpu::Cfg().ew_add_image[0] != '\0') {
    return at::native::lggpu::relu_tensor(self);
  }
  return uma_unary_tensor(0, 0.f, 0.f, 0.f, self, [](const ::at::Tensor& c) {
    return ::at::relu(c);
  });
}

::at::Tensor& relu_inplace_tensor(::at::Tensor& self) {
  return uma_unary_inplace(
      0, 0.f, 0.f, 0.f, self, [](::at::Tensor& c) { c.relu_(); });
}

::at::Tensor& relu_out_tensor(const ::at::Tensor& self, ::at::Tensor& out) {
  return uma_unary_out(0, 0.f, 0.f, 0.f, self, out, [](const ::at::Tensor& c) {
    return ::at::relu(c);
  });
}

::at::Tensor silu_tensor(const ::at::Tensor& self) {
  return uma_unary_tensor(1, 0.f, 0.f, 0.f, self, [](const ::at::Tensor& c) {
    return ::at::silu(c);
  });
}

::at::Tensor& silu_inplace_tensor(::at::Tensor& self) {
  return uma_unary_inplace(
      1, 0.f, 0.f, 0.f, self, [](::at::Tensor& c) { ::at::silu_(c); });
}

::at::Tensor& silu_out_tensor(const ::at::Tensor& self, ::at::Tensor& out) {
  return uma_unary_out(1, 0.f, 0.f, 0.f, self, out, [](const ::at::Tensor& c) {
    return ::at::silu(c);
  });
}

::at::Tensor gelu_aten_tensor(
    const ::at::Tensor& self,
    std::string_view approximate) {
  const int op = (approximate == "tanh") ? 3 : 2;
  return uma_unary_tensor(op, 0.f, 0.f, 0.f, self, [&](const ::at::Tensor& c) {
    return ::at::gelu(c, approximate);
  });
}

::at::Tensor& gelu_inplace_tensor(
    ::at::Tensor& self,
    std::string_view approximate) {
  const int op = (approximate == "tanh") ? 3 : 2;
  return uma_unary_inplace(op, 0.f, 0.f, 0.f, self, [&](::at::Tensor& c) {
    ::at::gelu_(c, approximate);
  });
}

::at::Tensor& gelu_aten_out(
    const ::at::Tensor& self,
    std::string_view approximate,
    ::at::Tensor& out) {
  const int op = (approximate == "tanh") ? 3 : 2;
  return uma_unary_out(
      op, 0.f, 0.f, 0.f, self, out, [&](const ::at::Tensor& c) {
        return ::at::gelu(c, approximate);
      });
}

::at::Tensor sigmoid_tensor(const ::at::Tensor& self) {
  return uma_unary_tensor(4, 0.f, 0.f, 0.f, self, [](const ::at::Tensor& c) {
    return ::at::sigmoid(c);
  });
}

::at::Tensor& sigmoid_inplace_tensor(::at::Tensor& self) {
  return uma_unary_inplace(
      4, 0.f, 0.f, 0.f, self, [](::at::Tensor& c) { c.sigmoid_(); });
}

::at::Tensor& sigmoid_out_tensor(const ::at::Tensor& self, ::at::Tensor& out) {
  return uma_unary_out(4, 0.f, 0.f, 0.f, self, out, [](const ::at::Tensor& c) {
    return ::at::sigmoid(c);
  });
}

::at::Tensor tanh_tensor(const ::at::Tensor& self) {
  return uma_unary_tensor(5, 0.f, 0.f, 0.f, self, [](const ::at::Tensor& c) {
    return ::at::tanh(c);
  });
}

::at::Tensor& tanh_inplace_tensor(::at::Tensor& self) {
  return uma_unary_inplace(
      5, 0.f, 0.f, 0.f, self, [](::at::Tensor& c) { c.tanh_(); });
}

::at::Tensor& tanh_out_tensor(const ::at::Tensor& self, ::at::Tensor& out) {
  return uma_unary_out(5, 0.f, 0.f, 0.f, self, out, [](const ::at::Tensor& c) {
    return ::at::tanh(c);
  });
}

::at::Tensor leaky_relu_tensor(
    const ::at::Tensor& self,
    const ::at::Scalar& negative_slope) {
  const float slope = negative_slope.to<float>();
  return uma_unary_tensor(6, slope, 0.f, 0.f, self, [&](const ::at::Tensor& c) {
    return ::at::leaky_relu(c, negative_slope);
  });
}

::at::Tensor& leaky_relu_inplace_tensor(
    ::at::Tensor& self,
    const ::at::Scalar& negative_slope) {
  const float slope = negative_slope.to<float>();
  return uma_unary_inplace(6, slope, 0.f, 0.f, self, [&](::at::Tensor& c) {
    ::at::leaky_relu_(c, negative_slope);
  });
}

::at::Tensor& leaky_relu_out_tensor(
    const ::at::Tensor& self,
    const ::at::Scalar& negative_slope,
    ::at::Tensor& out) {
  const float slope = negative_slope.to<float>();
  return uma_unary_out(
      6, slope, 0.f, 0.f, self, out, [&](const ::at::Tensor& c) {
        return ::at::leaky_relu(c, negative_slope);
      });
}

::at::Tensor hardtanh_tensor(
    const ::at::Tensor& self,
    const ::at::Scalar& min_val,
    const ::at::Scalar& max_val) {
  const float lo = min_val.to<float>();
  const float hi = max_val.to<float>();
  return uma_unary_tensor(7, lo, hi, 0.f, self, [&](const ::at::Tensor& c) {
    return ::at::hardtanh(c, min_val, max_val);
  });
}

::at::Tensor& hardtanh_inplace_tensor(
    ::at::Tensor& self,
    const ::at::Scalar& min_val,
    const ::at::Scalar& max_val) {
  const float lo = min_val.to<float>();
  const float hi = max_val.to<float>();
  return uma_unary_inplace(7, lo, hi, 0.f, self, [&](::at::Tensor& c) {
    ::at::hardtanh_(c, min_val, max_val);
  });
}

::at::Tensor& hardtanh_out_tensor(
    const ::at::Tensor& self,
    const ::at::Scalar& min_val,
    const ::at::Scalar& max_val,
    ::at::Tensor& out) {
  const float lo = min_val.to<float>();
  const float hi = max_val.to<float>();
  return uma_unary_out(7, lo, hi, 0.f, self, out, [&](const ::at::Tensor& c) {
    return ::at::hardtanh(c, min_val, max_val);
  });
}

::at::Tensor hardswish_tensor(const ::at::Tensor& self) {
  return uma_unary_tensor(8, 0.f, 0.f, 0.f, self, [](const ::at::Tensor& c) {
    return ::at::hardswish(c);
  });
}

::at::Tensor& hardswish_inplace_tensor(::at::Tensor& self) {
  return uma_unary_inplace(
      8, 0.f, 0.f, 0.f, self, [](::at::Tensor& c) { ::at::hardswish_(c); });
}

::at::Tensor& hardswish_out_tensor(
    const ::at::Tensor& self,
    ::at::Tensor& out) {
  return uma_unary_out(8, 0.f, 0.f, 0.f, self, out, [](const ::at::Tensor& c) {
    return ::at::hardswish(c);
  });
}

::at::Tensor hardsigmoid_tensor(const ::at::Tensor& self) {
  return uma_unary_tensor(9, 0.f, 0.f, 0.f, self, [](const ::at::Tensor& c) {
    return ::at::hardsigmoid(c);
  });
}

::at::Tensor& hardsigmoid_inplace_tensor(::at::Tensor& self) {
  return uma_unary_inplace(
      9, 0.f, 0.f, 0.f, self, [](::at::Tensor& c) { ::at::hardsigmoid_(c); });
}

::at::Tensor& hardsigmoid_out_tensor(
    const ::at::Tensor& self,
    ::at::Tensor& out) {
  return uma_unary_out(9, 0.f, 0.f, 0.f, self, out, [](const ::at::Tensor& c) {
    return ::at::hardsigmoid(c);
  });
}

::at::Tensor elu_tensor(
    const ::at::Tensor& self,
    const ::at::Scalar& alpha,
    const ::at::Scalar& scale,
    const ::at::Scalar& input_scale) {
  const float a = alpha.to<float>();
  const float sc = scale.to<float>();
  const float isc = input_scale.to<float>();
  return uma_unary_tensor(10, a, sc, isc, self, [&](const ::at::Tensor& c) {
    return ::at::elu(c, alpha, scale, input_scale);
  });
}

::at::Tensor& elu_inplace_tensor(
    ::at::Tensor& self,
    const ::at::Scalar& alpha,
    const ::at::Scalar& scale,
    const ::at::Scalar& input_scale) {
  const float a = alpha.to<float>();
  const float sc = scale.to<float>();
  const float isc = input_scale.to<float>();
  return uma_unary_inplace(10, a, sc, isc, self, [&](::at::Tensor& c) {
    ::at::elu_(c, alpha, scale, input_scale);
  });
}

::at::Tensor& elu_out_tensor(
    const ::at::Tensor& self,
    const ::at::Scalar& alpha,
    const ::at::Scalar& scale,
    const ::at::Scalar& input_scale,
    ::at::Tensor& out) {
  const float a = alpha.to<float>();
  const float sc = scale.to<float>();
  const float isc = input_scale.to<float>();
  return uma_unary_out(10, a, sc, isc, self, out, [&](const ::at::Tensor& c) {
    return ::at::elu(c, alpha, scale, input_scale);
  });
}

::at::Tensor selu_tensor(const ::at::Tensor& self) {
  constexpr float kSeluAlpha = 1.6732632423543772848170429916717f;
  constexpr float kSeluScale = 1.0507009873554804934193349852946f;
  return uma_unary_tensor(
      10, kSeluAlpha, kSeluScale, 1.0f, self, [](const ::at::Tensor& c) {
        return ::at::selu(c);
      });
}

::at::Tensor& selu_inplace_tensor(::at::Tensor& self) {
  constexpr float kSeluAlpha = 1.6732632423543772848170429916717f;
  constexpr float kSeluScale = 1.0507009873554804934193349852946f;
  return uma_unary_inplace(
      10, kSeluAlpha, kSeluScale, 1.0f, self, [](::at::Tensor& c) {
        ::at::selu_(c);
      });
}

::at::Tensor mish_tensor(const ::at::Tensor& self) {
  return uma_unary_tensor(11, 0.f, 0.f, 0.f, self, [](const ::at::Tensor& c) {
    return ::at::mish(c);
  });
}

::at::Tensor& mish_inplace_tensor(::at::Tensor& self) {
  return uma_unary_inplace(
      11, 0.f, 0.f, 0.f, self, [](::at::Tensor& c) { ::at::mish_(c); });
}

::at::Tensor& mish_out_tensor(const ::at::Tensor& self, ::at::Tensor& out) {
  return uma_unary_out(11, 0.f, 0.f, 0.f, self, out, [](const ::at::Tensor& c) {
    return ::at::mish(c);
  });
}

::at::Tensor softplus_tensor(
    const ::at::Tensor& self,
    const ::at::Scalar& beta,
    const ::at::Scalar& threshold) {
  const float b = beta.to<float>();
  const float thr = threshold.to<float>();
  return uma_unary_tensor(12, b, thr, 0.f, self, [&](const ::at::Tensor& c) {
    return ::at::softplus(c, beta, threshold);
  });
}

::at::Tensor& softplus_out_tensor(
    const ::at::Tensor& self,
    const ::at::Scalar& beta,
    const ::at::Scalar& threshold,
    ::at::Tensor& out) {
  const float b = beta.to<float>();
  const float thr = threshold.to<float>();
  return uma_unary_out(12, b, thr, 0.f, self, out, [&](const ::at::Tensor& c) {
    return ::at::softplus(c, beta, threshold);
  });
}

std::tuple<::at::Tensor, ::at::Tensor, ::at::Tensor> native_layer_norm_tensor(
    const ::at::Tensor& input,
    ::at::IntArrayRef normalized_shape,
    const std::optional<::at::Tensor>& weight,
    const std::optional<::at::Tensor>& bias,
    double eps) {
  if (input.is_lggpu() && input.scalar_type() == ::at::kFloat &&
      !normalized_shape.empty() &&
      input.dim() >= static_cast<int64_t>(normalized_shape.size()) &&
      input.numel() > 0) {
    const int64_t norm_ndim = static_cast<int64_t>(normalized_shape.size());
    const int64_t axis = input.dim() - norm_ndim;
    bool shape_ok = true;
    int64_t d = 1;
    for (int64_t i = 0; i < norm_ndim; ++i) {
      if (input.size(axis + i) != normalized_shape[static_cast<size_t>(i)])
        shape_ok = false;
      d *= normalized_shape[static_cast<size_t>(i)];
    }
    const bool w_ok = !weight.has_value() || !weight->defined() ||
        (weight->is_lggpu() && weight->scalar_type() == ::at::kFloat &&
         weight->numel() == d);
    const bool b_ok = !bias.has_value() || !bias->defined() ||
        (bias->is_lggpu() && bias->scalar_type() == ::at::kFloat &&
         bias->numel() == d);
    if (shape_ok && d > 0 && w_ok && b_ok) {
      const ::at::Tensor x = input.is_contiguous() ? input : input.contiguous();
      ::at::Tensor w_c, b_c;
      const float* wp = nullptr;
      const float* bp = nullptr;
      if (weight.has_value() && weight->defined()) {
        w_c = weight->is_contiguous() ? *weight : weight->contiguous();
        wp = w_c.data_ptr<float>();
      }
      if (bias.has_value() && bias->defined()) {
        b_c = bias->is_contiguous() ? *bias : bias->contiguous();
        bp = b_c.data_ptr<float>();
      }
      std::vector<int64_t> stat_shape(
          input.sizes().begin(), input.sizes().begin() + axis);
      for (int64_t i = 0; i < norm_ndim; ++i)
        stat_shape.push_back(1);
      ::at::Tensor out = at::native::lggpu::empty_memory_format(
          x.sizes(),
          ::at::kFloat,
          ::c10::Layout::Strided,
          x.device(),
          false,
          std::nullopt);
      ::at::Tensor mean = at::native::lggpu::empty_memory_format(
          stat_shape,
          ::at::kFloat,
          ::c10::Layout::Strided,
          x.device(),
          false,
          std::nullopt);
      ::at::Tensor rstd = at::native::lggpu::empty_memory_format(
          stat_shape,
          ::at::kFloat,
          ::c10::Layout::Strided,
          x.device(),
          false,
          std::nullopt);
      const int64_t rows = x.numel() / d;
      at::native::lggpu::LggpuSyncBeforeHostRead();
      at::native::lsx_native_layer_norm_f32(
          x.data_ptr<float>(),
          wp,
          bp,
          out.data_ptr<float>(),
          mean.data_ptr<float>(),
          rstd.data_ptr<float>(),
          rows,
          d,
          eps);
      return std::make_tuple(out, mean, rstd);
    }
  }
  std::optional<::at::Tensor> w_cpu = std::nullopt, b_cpu = std::nullopt;
  if (weight.has_value() && weight->defined())
    w_cpu = weight->to(::at::kCPU);
  if (bias.has_value() && bias->defined())
    b_cpu = bias->to(::at::kCPU);
  auto res = ::at::native_layer_norm(
      input.to(::at::kCPU), normalized_shape, w_cpu, b_cpu, eps);
  return std::make_tuple(
      std::get<0>(res).to(input.device()),
      std::get<1>(res).to(input.device()),
      std::get<2>(res).to(input.device()));
}

std::tuple<::at::Tensor, ::at::Tensor, ::at::Tensor> native_group_norm_tensor(
    const ::at::Tensor& input,
    const std::optional<::at::Tensor>& weight,
    const std::optional<::at::Tensor>& bias,
    int64_t N,
    int64_t C,
    int64_t HxW,
    int64_t group,
    double eps) {
  if (input.is_lggpu() && input.scalar_type() == ::at::kFloat && N > 0 &&
      C > 0 && HxW > 0 && group > 0 && (C % group) == 0 &&
      input.numel() == N * C * HxW) {
    const bool w_ok = !weight.has_value() || !weight->defined() ||
        (weight->is_lggpu() && weight->scalar_type() == ::at::kFloat &&
         weight->numel() == C);
    const bool b_ok = !bias.has_value() || !bias->defined() ||
        (bias->is_lggpu() && bias->scalar_type() == ::at::kFloat &&
         bias->numel() == C);
    if (w_ok && b_ok) {
      const ::at::Tensor x = input.is_contiguous() ? input : input.contiguous();
      ::at::Tensor w_c, b_c;
      const float* wp = nullptr;
      const float* bp = nullptr;
      if (weight.has_value() && weight->defined()) {
        w_c = weight->is_contiguous() ? *weight : weight->contiguous();
        wp = w_c.data_ptr<float>();
      }
      if (bias.has_value() && bias->defined()) {
        b_c = bias->is_contiguous() ? *bias : bias->contiguous();
        bp = b_c.data_ptr<float>();
      }
      ::at::Tensor out = at::native::lggpu::empty_memory_format(
          x.sizes(),
          ::at::kFloat,
          ::c10::Layout::Strided,
          x.device(),
          false,
          std::nullopt);
      ::at::Tensor mean = at::native::lggpu::empty_memory_format(
          {N, group},
          ::at::kFloat,
          ::c10::Layout::Strided,
          x.device(),
          false,
          std::nullopt);
      ::at::Tensor rstd = at::native::lggpu::empty_memory_format(
          {N, group},
          ::at::kFloat,
          ::c10::Layout::Strided,
          x.device(),
          false,
          std::nullopt);
      at::native::lggpu::LggpuSyncBeforeHostRead();
      at::native::lsx_native_group_norm_f32(
          x.data_ptr<float>(),
          wp,
          bp,
          out.data_ptr<float>(),
          mean.data_ptr<float>(),
          rstd.data_ptr<float>(),
          N,
          C,
          HxW,
          group,
          eps);
      return std::make_tuple(out, mean, rstd);
    }
  }
  std::optional<::at::Tensor> w_cpu = std::nullopt, b_cpu = std::nullopt;
  if (weight.has_value() && weight->defined())
    w_cpu = weight->to(::at::kCPU);
  if (bias.has_value() && bias->defined())
    b_cpu = bias->to(::at::kCPU);
  auto res = ::at::native_group_norm(
      input.to(::at::kCPU), w_cpu, b_cpu, N, C, HxW, group, eps);
  return std::make_tuple(
      std::get<0>(res).to(input.device()),
      std::get<1>(res).to(input.device()),
      std::get<2>(res).to(input.device()));
}

::at::Tensor& upsample_nearest2d_out_tensor(
    const ::at::Tensor& self,
    ::at::IntArrayRef output_size,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    ::at::Tensor& out) {
  TORCH_CHECK(
      output_size.size() == 2 && self.dim() == 4,
      "upsample_nearest2d: expected 4D input and 2D output_size");
  const int64_t N = self.size(0), C = self.size(1), IH = self.size(2),
                IW = self.size(3);
  const int64_t OH = output_size[0], OW = output_size[1];
  out.resize_({N, C, OH, OW});
  const bool exact_scale_ok =
      (!scales_h.has_value() ||
       *scales_h == static_cast<double>(OH) / static_cast<double>(IH)) &&
      (!scales_w.has_value() ||
       *scales_w == static_cast<double>(OW) / static_cast<double>(IW));
  if (self.is_lggpu() && out.is_lggpu() && self.scalar_type() == ::at::kFloat &&
      out.scalar_type() == ::at::kFloat && out.is_contiguous() &&
      exact_scale_ok && N > 0 && C > 0 && IH > 0 && IW > 0 && OH > 0 &&
      OW > 0) {
    const ::at::Tensor x = self.is_contiguous() ? self : self.contiguous();
    at::native::lggpu::LggpuSyncBeforeHostRead();
    at::native::lsx_upsample_nearest2d_f32(
        x.data_ptr<float>(), out.data_ptr<float>(), N, C, IH, IW, OH, OW);
    return out;
  }
  out.copy_(::at::upsample_nearest2d(
      self.to(::at::kCPU), output_size, scales_h, scales_w));
  return out;
}

::at::Tensor upsample_nearest2d_tensor(
    const ::at::Tensor& self,
    ::at::IntArrayRef output_size,
    std::optional<double> scales_h,
    std::optional<double> scales_w) {
  TORCH_CHECK(
      output_size.size() == 2 && self.dim() == 4,
      "upsample_nearest2d: expected 4D input and 2D output_size");
  ::at::Tensor out = self.is_lggpu()
      ? at::native::lggpu::empty_memory_format(
            {self.size(0), self.size(1), output_size[0], output_size[1]},
            self.scalar_type(),
            ::c10::Layout::Strided,
            self.device(),
            false,
            std::nullopt)
      : ::at::empty(
            {self.size(0), self.size(1), output_size[0], output_size[1]},
            self.options());
  return upsample_nearest2d_out_tensor(
      self, output_size, scales_h, scales_w, out);
}

TORCH_LIBRARY_IMPL(aten, LGGPU, m) {
  // torchgen does not emit the autogen relu.out registration for LGGPU yet.
  m.impl("relu.out", at::lggpu::relu_out_tensor);

  // m.impl("bmm", ...) is deliberately ABSENT (refuted, G7-perf.md 27).
  // Attempted three times on 2026-11-26; the measurements that close it:
  //
  //   12x1x128 @ 12x128x256    predicted 0.5 ms, measured 16.7-17.9 ms, rel=1.0
  //   any shape, any wave count   a FIXED ~16.5 ms per dispatch (1 wave = 16.8
  //   ms) 1 batch (1 wave)            rel=0 (correct) 4 batches (4 waves)
  //   batches 0 and 2 correct, 1 and 3 never written
  //
  // and it makes no difference whether the work index comes from the ticket or
  // from get_group_id(0), whether the K loop bound is runtime `klen` or a
  // literal KMAX with an early break, or whether the shared scratch is zeroed
  // before the dispatch.  So the fault is in the kernel body itself, not in the
  // wiring: the packet verifies (LGGPU_GF32_SELFTEST) and one wave is exact.
  // vgpr=127 -- the register ceiling -- is the leading suspect and the fixed
  // per-dispatch cost is consistent with spill traffic; the next attempt must
  // start by getting vgpr well under the ceiling (fewer pointer args, CL=1, no
  // `meta` indirection) instead of adding features.
  //
  // What the attempt DID leave behind, worth reusing: the ticket's claims are
  // not dense in this configuration (a 4-wave dispatch produced claims 0, 2, 4,
  // 6), so a kernel that maps claim -> (batch, strip) must not assume 0..n-1;
  // and a batched GEMV needs a work index that is dense by construction, which
  // has to be PROVEN from a debug kernel before it is used. m.impl("bmm", ...)
  // is deliberately ABSENT as of 2026-11-26.  The kernel and its launcher are
  // kept above as the record of a REFUTED attempt (G7-perf.md 26):
  // gemv_f32_b_tk.lgb compiles and the packet verifies (LGGPU_GF32_SELFTEST),
  // but on 12x1x128 @ 12x128x256 -- 1.5 MB of weights, a cost-model prediction
  // of 0.5 ms -- it returned rel=1.0 (garbage) and took 16.7-17.9 ms per
  // dispatch, i.e. ~30x slower than the cpu_fallback it was meant to replace
  // (1.3 ms), and slow for BOTH loop-bound forms (runtime `klen` and a literal
  // KMAX with an early break).  vgpr=127 is the leading suspect: the register
  // file is full, so this kernel is very likely spilling.  Its first dispatch
  // also wedged the GPU (completion timeout -> GPU-VM-HELD -> sysrq reset),
  // which is why nothing here is registered until it can be shown correct on
  // the smallest shape first.

  // Always register bmm: experimental gemv_f32_b stays opt-in behind
  // LGGPU_GF32_ENABLE=1, while default bmm runs zero-copy UMA at::bmm_out
  // directly into the output BO instead of round-tripping through .to(kCPU).
  m.impl("bmm", at::native::lggpu::bmm_tensor);

  // m.impl("clone", ...) is deliberately ABSENT.  It looked like the fix for
  // repeat_kv's six-copy materialisation, and measuring said otherwise: clone
  // has a CompositeExplicitAutograd decomposition (empty_like + copy_) which
  // already reaches our registered _copy_from, so the copy was ALREADY at
  // the 3.4 GB/s host rate before this round.  Registering a LGGPU kernel
  // instead made the memory_format=None case 2.8x slower (3.367 -> 9.398 ms
  // per 12.6 MB) because that kernel answered the request from its own host
  // fallback.  Reverted, and recorded in G7-perf.md 24.2: an unregistered op is
  // not the same thing as a slow one -- check the composite path before writing
  // a kernel.
}

// The catch-all DispatchKey::LGGPU fallback is registered by
// aten/src/ATen/lggpu/LggpuFallback.cpp inside libtorch_cpu; registering a
// second one here would fail at load time.

// The opt-in ownership transfer, as a custom op so it needs no pybind11 type
// caster. Called from Python as torch.ops.lggpu.pack_in_place_(weight);
// nothing dispatches to it unless a caller asks, so the default path keeps user
// tensors read-only.
TORCH_LIBRARY(lggpu, m) {
  m.def("pack_in_place_(Tensor(a!) weight, Tensor? scales=None) -> ()");
  m.def(
      "weight_int4pack_mm(Tensor x, Tensor w_packed, Tensor scales, int group_size=128) -> Tensor");
  m.def(
      "weight_int4pack_mm_bias(Tensor x, Tensor w_packed, Tensor scales, Tensor? bias=None, int group_size=128) -> Tensor");
  m.def(
      "conv2d_int8pack(Tensor x, Tensor w_i8, Tensor w_scale, Tensor? bias, int sh, int sw, int ph, int pw) -> Tensor");
  m.def("rms_norm(Tensor x, Tensor w, float eps) -> Tensor");
  m.def("layer_norm(Tensor x, Tensor? w, Tensor? b, float eps) -> Tensor");
  m.def("gelu(Tensor x, bool approximate_tanh=False) -> Tensor");
  m.def("swiglu(Tensor gate, Tensor up) -> Tensor");
  m.def("rope(Tensor q, Tensor cos, Tensor sin) -> Tensor");
  m.def(
      "gqa_attention(Tensor q, Tensor k, Tensor v, float? scale=None, Tensor? attn_mask=None, Tensor? bool_mask=None, bool is_causal=False) -> Tensor");
  m.def(
      "gated_delta_net(Tensor qkvz, Tensor ba, Tensor conv_w, Tensor dt_bias, Tensor ssm_a, Tensor ssm_norm_w, Tensor(a!) conv_state, Tensor(b!) ssm_state, int n_k_heads, float eps=1e-6) -> Tensor");
  m.def(
      "moe_topk_softmax(Tensor logits, int top_k, bool softmax_before_topk=False, bool norm_topk_prob=True) -> (Tensor, Tensor)");
  m.def(
      "moe_w4_decode(Tensor x, Tensor router_logits, Tensor[] in_w, Tensor[] in_s, Tensor[] out_w, Tensor[] out_s, int top_k, int group_size=128, bool softmax_before_topk=False, bool norm_topk_prob=True) -> Tensor");
  m.def(
      "weight_int4pack_dx(Tensor grad_out, Tensor w_packed, Tensor scales, int group_size=128) -> Tensor");
  m.def(
      "weight_int8pack_dx(Tensor grad_out, Tensor w_i8, Tensor scale) -> Tensor");
  m.def(
      "weight_int8pack_mm_cpu(Tensor x, Tensor w_i8, Tensor scale) -> Tensor");
  m.def(
      "weight_int8pack_mm_bias(Tensor x, Tensor w_i8, Tensor scale, Tensor? bias=None) -> Tensor");
  // No tensor arguments, so this is a catch-all kernel rather than a
  // dispatch-key one.  torch.lggpu.synchronize() and the device guard's
  // synchronizeStream both land here; it is a no-op unless async or deferred
  // mode left work in flight.
  m.def("synchronize() -> ()", []() {
    at::native::lggpu::lggpu_torch_synchronize();
  });
}
TORCH_LIBRARY_IMPL(lggpu, LGGPU, m) {
  m.impl("pack_in_place_", at::native::lggpu::pack_in_place_tensor);
  m.impl("weight_int4pack_mm", at::native::lggpu::weight_int4pack_mm_fused);
  m.impl(
      "weight_int4pack_mm_bias",
      at::native::lggpu::weight_int4pack_mm_bias_fused);
  m.impl("conv2d_int8pack", at::native::lggpu::conv2d_int8pack_fused);
  m.impl("rms_norm", at::native::lggpu::rms_norm_fused);
  m.impl("layer_norm", at::native::lggpu::layer_norm_fused);
  m.impl("gelu", at::native::lggpu::gelu_fused);
  m.impl("swiglu", at::native::lggpu::swiglu_fused);
  m.impl("rope", at::native::lggpu::rope_fused);
  m.impl("gqa_attention", at::native::lggpu::gqa_attention_fused);
  m.impl("gated_delta_net", at::native::lggpu::gated_delta_net_fused);
  m.impl("moe_topk_softmax", at::native::lggpu::moe_topk_softmax_fused);
  m.impl("moe_w4_decode", at::native::lggpu::moe_w4_decode_fused);
  m.impl("weight_int4pack_dx", at::native::lggpu::weight_int4pack_dx_fused);
  m.impl("weight_int8pack_dx", at::native::lggpu::weight_int8pack_dx_fused);
  m.impl(
      "weight_int8pack_mm_cpu",
      at::native::lggpu::weight_int8pack_mm_cpu_fused);
  m.impl(
      "weight_int8pack_mm_bias",
      at::native::lggpu::weight_int8pack_mm_bias_tensor);
}
TORCH_LIBRARY_IMPL(lggpu, CPU, m) {
  m.impl("weight_int4pack_mm", at::native::lggpu::weight_int4pack_mm_fused);
  m.impl(
      "weight_int4pack_mm_bias",
      at::native::lggpu::weight_int4pack_mm_bias_fused);
  m.impl("conv2d_int8pack", at::native::lggpu::conv2d_int8pack_fused);
  m.impl("rms_norm", at::native::lggpu::rms_norm_fused);
  m.impl("layer_norm", at::native::lggpu::layer_norm_fused);
  m.impl("gelu", at::native::lggpu::gelu_fused);
  m.impl("swiglu", at::native::lggpu::swiglu_fused);
  m.impl("rope", at::native::lggpu::rope_fused);
  m.impl("gqa_attention", at::native::lggpu::gqa_attention_fused);
  m.impl("gated_delta_net", at::native::lggpu::gated_delta_net_fused);
  m.impl("moe_topk_softmax", at::native::lggpu::moe_topk_softmax_fused);
  m.impl("moe_w4_decode", at::native::lggpu::moe_w4_decode_fused);
  m.impl("weight_int4pack_dx", at::native::lggpu::weight_int4pack_dx_fused);
  m.impl("weight_int8pack_dx", at::native::lggpu::weight_int8pack_dx_fused);
  m.impl(
      "weight_int8pack_mm_cpu",
      at::native::lggpu::weight_int8pack_mm_cpu_fused);
  m.impl(
      "weight_int8pack_mm_bias",
      at::native::lggpu::weight_int8pack_mm_bias_tensor);
}
TORCH_LIBRARY_IMPL(lggpu, Meta, m) {
  m.impl(
      "weight_int4pack_mm",
      [](const ::at::Tensor& x,
         const ::at::Tensor& w,
         const ::at::Tensor&,
         int64_t) { return ::at::empty({x.size(0), w.size(0)}, x.options()); });
  m.impl(
      "weight_int4pack_mm_bias",
      [](const ::at::Tensor& x,
         const ::at::Tensor& w,
         const ::at::Tensor&,
         const std::optional<::at::Tensor>&,
         int64_t) { return ::at::empty({x.size(0), w.size(0)}, x.options()); });
  m.impl("rms_norm", [](const ::at::Tensor& x, const ::at::Tensor&, double) {
    return ::at::empty_like(x);
  });
  m.impl(
      "layer_norm",
      [](const ::at::Tensor& x,
         const std::optional<::at::Tensor>&,
         const std::optional<::at::Tensor>&,
         double) { return ::at::empty_like(x); });
  m.impl(
      "gelu", [](const ::at::Tensor& x, bool) { return ::at::empty_like(x); });
  m.impl("swiglu", [](const ::at::Tensor& gate, const ::at::Tensor&) {
    return ::at::empty_like(gate);
  });
  m.impl(
      "rope",
      [](const ::at::Tensor& q, const ::at::Tensor&, const ::at::Tensor&) {
        return ::at::empty_like(q);
      });
  m.impl(
      "gqa_attention",
      [](const ::at::Tensor& q,
         const ::at::Tensor&,
         const ::at::Tensor&,
         std::optional<double>,
         const std::optional<::at::Tensor>&,
         const std::optional<::at::Tensor>&,
         bool) { return ::at::empty_like(q); });
  m.impl(
      "gated_delta_net",
      [](const ::at::Tensor& qkvz,
         const ::at::Tensor&,
         const ::at::Tensor&,
         const ::at::Tensor& dt_bias,
         const ::at::Tensor&,
         const ::at::Tensor& ssm_norm_w,
         const ::at::Tensor&,
         const ::at::Tensor&,
         int64_t,
         double) {
        return ::at::empty(
            {qkvz.size(0), qkvz.size(1), dt_bias.size(0) * ssm_norm_w.size(0)},
            qkvz.options());
      });
  m.impl(
      "moe_topk_softmax",
      [](const ::at::Tensor& logits, int64_t top_k, bool, bool) {
        auto idx = ::at::empty(
            {logits.size(0), top_k}, logits.options().dtype(::at::kLong));
        auto w = ::at::empty(
            {logits.size(0), top_k}, logits.options().dtype(::at::kFloat));
        return std::make_tuple(idx, w);
      });
  m.impl(
      "moe_w4_decode",
      [](const ::at::Tensor& x,
         const ::at::Tensor&,
         ::at::TensorList,
         ::at::TensorList,
         ::at::TensorList,
         ::at::TensorList,
         int64_t,
         int64_t,
         bool,
         bool) { return ::at::empty_like(x); });
  m.impl(
      "weight_int4pack_dx",
      [](const ::at::Tensor& dy,
         const ::at::Tensor& w,
         const ::at::Tensor&,
         int64_t) {
        return ::at::empty({dy.size(0), w.size(1) * 2}, dy.options());
      });
  m.impl(
      "weight_int8pack_dx",
      [](const ::at::Tensor& dy, const ::at::Tensor& w, const ::at::Tensor&) {
        return ::at::empty({dy.size(0), w.size(1)}, dy.options());
      });
  m.impl(
      "weight_int8pack_mm_bias",
      [](const ::at::Tensor& x,
         const ::at::Tensor& w,
         const ::at::Tensor&,
         const std::optional<::at::Tensor>&) {
        return ::at::empty({x.size(0), w.size(0)}, x.options());
      });
}

} // namespace at::lggpu

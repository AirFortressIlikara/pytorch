// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>

#include <ATen/ATen.h>
#include <ATen/native/cpu/LoongArchOps.h>
#include <ATen/native/lggpu/LggpuKernelHooks.h>
#include <c10/lggpu/LggpuRuntime.h>

#include <string_view>

namespace at::native {
namespace {

// lsx_act_f32 / lsx_act_strided2d_f32 live in the CPU_CAPABILITY_LSX
// translation units, which cmake drops when USE_CPU_VECTORIZATION=0 or when the
// target has no LSX; cmake/Codegen.cmake adds HAVE_LSX_CPU_DEFINITION under
// exactly the condition that builds them.  With the constant false the fast
// paths below fold away and every op takes the ATen CPU fallback, so a non-LSX
// build still links.
constexpr bool kHaveLsx =
#if defined(HAVE_LSX_CPU_DEFINITION)
    true;
#else
    false;
#endif

bool is_row_strided_2d(const Tensor& t) {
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
Tensor uma_unary_tensor(
    int op,
    float p0,
    float p1,
    float p2,
    const Tensor& self,
    CpuFn&& cpu_fn) {
  if constexpr (kHaveLsx)
    if (self.is_lggpu() && self.scalar_type() == at::kFloat) {
      if (self.numel() == 0) {
        return at::empty_like(self);
      }
      if (!self.is_contiguous() && is_row_strided_2d(self)) {
        Tensor out = at::empty(self.sizes(), self.options());
        const int64_t cols = self.size(-1);
        const int64_t rows = self.numel() / cols;
        c10::lggpu::SyncBeforeHostRead();
        lsx_act_strided2d_f32(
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
      const Tensor x = self.is_contiguous() ? self : self.contiguous();
      Tensor out = at::empty_like(x);
      c10::lggpu::SyncBeforeHostRead();
      lsx_act_f32(
          op,
          p0,
          p1,
          p2,
          x.data_ptr<float>(),
          out.data_ptr<float>(),
          x.numel());
      return out;
    }
  return cpu_fn(self.to(at::kCPU)).to(self.device());
}

template <typename CpuInplaceFn>
Tensor& uma_unary_inplace(
    int op,
    float p0,
    float p1,
    float p2,
    Tensor& self,
    CpuInplaceFn&& cpu_fn) {
  if constexpr (kHaveLsx)
    if (self.is_lggpu() && self.scalar_type() == at::kFloat) {
      if (self.numel() == 0) {
        return self;
      }
      if (self.is_contiguous()) {
        c10::lggpu::SyncBeforeHostRead();
        float* p = self.data_ptr<float>();
        lsx_act_f32(op, p0, p1, p2, p, p, self.numel());
        return self;
      }
      if (is_row_strided_2d(self)) {
        const int64_t cols = self.size(-1);
        const int64_t rows = self.numel() / cols;
        const int64_t st = self.stride(-2);
        c10::lggpu::SyncBeforeHostRead();
        float* p = self.data_ptr<float>();
        lsx_act_strided2d_f32(op, p0, p1, p2, p, p, rows, cols, st, st);
        return self;
      }
    }
  Tensor tmp = self.to(at::kCPU);
  cpu_fn(tmp);
  self.copy_(tmp);
  return self;
}

template <typename CpuOutFn>
Tensor& uma_unary_out(
    int op,
    float p0,
    float p1,
    float p2,
    const Tensor& self,
    Tensor& out,
    CpuOutFn&& cpu_fn) {
  out.resize_(self.sizes());
  if constexpr (kHaveLsx)
    if (self.is_lggpu() && out.is_lggpu() && self.scalar_type() == at::kFloat &&
        out.scalar_type() == at::kFloat && out.is_contiguous()) {
      if (self.numel() == 0) {
        return out;
      }
      const bool safe_alias = !out.is_alias_of(self) ||
          (self.is_contiguous() && out.data_ptr() == self.data_ptr());
      if (safe_alias) {
        if (!self.is_contiguous() && is_row_strided_2d(self)) {
          const int64_t cols = self.size(-1);
          const int64_t rows = self.numel() / cols;
          c10::lggpu::SyncBeforeHostRead();
          lsx_act_strided2d_f32(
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
        const Tensor x = self.is_contiguous() ? self : self.contiguous();
        c10::lggpu::SyncBeforeHostRead();
        lsx_act_f32(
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
  out.copy_(cpu_fn(self.to(at::kCPU)));
  return out;
}

} // namespace

Tensor leaky_relu_lggpu(const Tensor& self, const Scalar& negative_slope) {
  const float slope = negative_slope.to<float>();
  if constexpr (kHaveLsx)
    if (self.is_lggpu() && self.scalar_type() == at::kFloat) {
      if (self.numel() == 0) {
        return at::empty_like(self);
      }
      if (!self.is_contiguous() && is_row_strided_2d(self)) {
        Tensor out = at::empty(self.sizes(), self.options());
        const int64_t cols = self.size(-1);
        const int64_t rows = self.numel() / cols;
        c10::lggpu::SyncBeforeHostRead();
        lsx_act_strided2d_f32(
            6,
            slope,
            0.f,
            0.f,
            self.data_ptr<float>(),
            out.data_ptr<float>(),
            rows,
            cols,
            self.stride(-2),
            cols);
        return out;
      }
      const Tensor x = self.is_contiguous() ? self : self.contiguous();
      Tensor out = at::empty_like(x);
      c10::lggpu::SyncBeforeHostRead();
      lsx_act_f32(
          6,
          slope,
          0.f,
          0.f,
          x.data_ptr<float>(),
          out.data_ptr<float>(),
          x.numel());
      return out;
    }
  return at::leaky_relu(self.to(at::kCPU), negative_slope).to(self.device());
}

Tensor& leaky_relu_inplace_lggpu(Tensor& self, const Scalar& negative_slope) {
  const float slope = negative_slope.to<float>();
  if constexpr (kHaveLsx)
    if (self.is_lggpu() && self.scalar_type() == at::kFloat) {
      if (self.numel() == 0) {
        return self;
      }
      if (self.is_contiguous()) {
        c10::lggpu::SyncBeforeHostRead();
        float* p = self.data_ptr<float>();
        lsx_act_f32(6, slope, 0.f, 0.f, p, p, self.numel());
        return self;
      }
      if (is_row_strided_2d(self)) {
        const int64_t cols = self.size(-1);
        const int64_t rows = self.numel() / cols;
        const int64_t st = self.stride(-2);
        c10::lggpu::SyncBeforeHostRead();
        float* p = self.data_ptr<float>();
        lsx_act_strided2d_f32(6, slope, 0.f, 0.f, p, p, rows, cols, st, st);
        return self;
      }
    }
  Tensor tmp = self.to(at::kCPU);
  at::leaky_relu_(tmp, negative_slope);
  self.copy_(tmp);
  return self;
}

Tensor& leaky_relu_out_lggpu(
    const Tensor& self,
    const Scalar& negative_slope,
    Tensor& out) {
  const float slope = negative_slope.to<float>();
  out.resize_(self.sizes());
  if constexpr (kHaveLsx)
    if (self.is_lggpu() && out.is_lggpu() && self.scalar_type() == at::kFloat &&
        out.scalar_type() == at::kFloat && out.is_contiguous()) {
      if (self.numel() == 0) {
        return out;
      }
      const bool safe_alias = !out.is_alias_of(self) ||
          (self.is_contiguous() && out.data_ptr() == self.data_ptr());
      if (safe_alias) {
        if (!self.is_contiguous() && is_row_strided_2d(self)) {
          const int64_t cols = self.size(-1);
          const int64_t rows = self.numel() / cols;
          c10::lggpu::SyncBeforeHostRead();
          lsx_act_strided2d_f32(
              6,
              slope,
              0.f,
              0.f,
              self.data_ptr<float>(),
              out.data_ptr<float>(),
              rows,
              cols,
              self.stride(-2),
              cols);
          return out;
        }
        const Tensor x = self.is_contiguous() ? self : self.contiguous();
        c10::lggpu::SyncBeforeHostRead();
        lsx_act_f32(
            6,
            slope,
            0.f,
            0.f,
            x.data_ptr<float>(),
            out.data_ptr<float>(),
            x.numel());
        return out;
      }
    }
  out.copy_(at::leaky_relu(self.to(at::kCPU), negative_slope));
  return out;
}

Tensor silu_lggpu(const Tensor& self) {
  return uma_unary_tensor(
      1, 0.f, 0.f, 0.f, self, [](const Tensor& c) { return at::silu(c); });
}

Tensor& silu_inplace_lggpu(Tensor& self) {
  return uma_unary_inplace(
      1, 0.f, 0.f, 0.f, self, [](Tensor& c) { at::silu_(c); });
}

Tensor& silu_out_lggpu(const Tensor& self, Tensor& out) {
  return uma_unary_out(
      1, 0.f, 0.f, 0.f, self, out, [](const Tensor& c) { return at::silu(c); });
}

Tensor sigmoid_lggpu(const Tensor& self) {
  return uma_unary_tensor(
      4, 0.f, 0.f, 0.f, self, [](const Tensor& c) { return at::sigmoid(c); });
}

Tensor& sigmoid_inplace_lggpu(Tensor& self) {
  return uma_unary_inplace(
      4, 0.f, 0.f, 0.f, self, [](Tensor& c) { at::sigmoid_(c); });
}

Tensor& sigmoid_out_lggpu(const Tensor& self, Tensor& out) {
  return uma_unary_out(4, 0.f, 0.f, 0.f, self, out, [](const Tensor& c) {
    return at::sigmoid(c);
  });
}

Tensor tanh_lggpu(const Tensor& self) {
  return uma_unary_tensor(
      5, 0.f, 0.f, 0.f, self, [](const Tensor& c) { return at::tanh(c); });
}

Tensor& tanh_inplace_lggpu(Tensor& self) {
  return uma_unary_inplace(
      5, 0.f, 0.f, 0.f, self, [](Tensor& c) { at::tanh_(c); });
}

Tensor& tanh_out_lggpu(const Tensor& self, Tensor& out) {
  return uma_unary_out(
      5, 0.f, 0.f, 0.f, self, out, [](const Tensor& c) { return at::tanh(c); });
}

Tensor hardtanh_lggpu(
    const Tensor& self,
    const Scalar& min_val,
    const Scalar& max_val) {
  const float lo = min_val.to<float>();
  const float hi = max_val.to<float>();
  return uma_unary_tensor(7, lo, hi, 0.f, self, [&](const Tensor& c) {
    return at::hardtanh(c, min_val, max_val);
  });
}

Tensor& hardtanh_inplace_lggpu(
    Tensor& self,
    const Scalar& min_val,
    const Scalar& max_val) {
  const float lo = min_val.to<float>();
  const float hi = max_val.to<float>();
  return uma_unary_inplace(7, lo, hi, 0.f, self, [&](Tensor& c) {
    at::hardtanh_(c, min_val, max_val);
  });
}

Tensor& hardtanh_out_lggpu(
    const Tensor& self,
    const Scalar& min_val,
    const Scalar& max_val,
    Tensor& out) {
  const float lo = min_val.to<float>();
  const float hi = max_val.to<float>();
  return uma_unary_out(7, lo, hi, 0.f, self, out, [&](const Tensor& c) {
    return at::hardtanh(c, min_val, max_val);
  });
}

Tensor hardswish_lggpu(const Tensor& self) {
  return uma_unary_tensor(
      8, 0.f, 0.f, 0.f, self, [](const Tensor& c) { return at::hardswish(c); });
}

Tensor& hardswish_inplace_lggpu(Tensor& self) {
  return uma_unary_inplace(
      8, 0.f, 0.f, 0.f, self, [](Tensor& c) { at::hardswish_(c); });
}

Tensor& hardswish_out_lggpu(const Tensor& self, Tensor& out) {
  return uma_unary_out(8, 0.f, 0.f, 0.f, self, out, [](const Tensor& c) {
    return at::hardswish(c);
  });
}

Tensor hardsigmoid_lggpu(const Tensor& self) {
  return uma_unary_tensor(9, 0.f, 0.f, 0.f, self, [](const Tensor& c) {
    return at::hardsigmoid(c);
  });
}

Tensor& hardsigmoid_inplace_lggpu(Tensor& self) {
  return uma_unary_inplace(
      9, 0.f, 0.f, 0.f, self, [](Tensor& c) { at::hardsigmoid_(c); });
}

Tensor& hardsigmoid_out_lggpu(const Tensor& self, Tensor& out) {
  return uma_unary_out(9, 0.f, 0.f, 0.f, self, out, [](const Tensor& c) {
    return at::hardsigmoid(c);
  });
}

Tensor elu_lggpu(
    const Tensor& self,
    const Scalar& alpha,
    const Scalar& scale,
    const Scalar& input_scale) {
  const float a = alpha.to<float>();
  const float sc = scale.to<float>();
  const float isc = input_scale.to<float>();
  return uma_unary_tensor(10, a, sc, isc, self, [&](const Tensor& c) {
    return at::elu(c, alpha, scale, input_scale);
  });
}

Tensor& elu_inplace_lggpu(
    Tensor& self,
    const Scalar& alpha,
    const Scalar& scale,
    const Scalar& input_scale) {
  const float a = alpha.to<float>();
  const float sc = scale.to<float>();
  const float isc = input_scale.to<float>();
  return uma_unary_inplace(10, a, sc, isc, self, [&](Tensor& c) {
    at::elu_(c, alpha, scale, input_scale);
  });
}

Tensor& elu_out_lggpu(
    const Tensor& self,
    const Scalar& alpha,
    const Scalar& scale,
    const Scalar& input_scale,
    Tensor& out) {
  const float a = alpha.to<float>();
  const float sc = scale.to<float>();
  const float isc = input_scale.to<float>();
  return uma_unary_out(10, a, sc, isc, self, out, [&](const Tensor& c) {
    return at::elu(c, alpha, scale, input_scale);
  });
}

Tensor mish_lggpu(const Tensor& self) {
  return uma_unary_tensor(
      11, 0.f, 0.f, 0.f, self, [](const Tensor& c) { return at::mish(c); });
}

Tensor& mish_inplace_lggpu(Tensor& self) {
  return uma_unary_inplace(
      11, 0.f, 0.f, 0.f, self, [](Tensor& c) { at::mish_(c); });
}

Tensor& mish_out_lggpu(const Tensor& self, Tensor& out) {
  return uma_unary_out(11, 0.f, 0.f, 0.f, self, out, [](const Tensor& c) {
    return at::mish(c);
  });
}

Tensor softplus_lggpu(
    const Tensor& self,
    const Scalar& beta,
    const Scalar& threshold) {
  const float b = beta.to<float>();
  const float thr = threshold.to<float>();
  return uma_unary_tensor(12, b, thr, 0.f, self, [&](const Tensor& c) {
    return at::softplus(c, beta, threshold);
  });
}

Tensor& softplus_out_lggpu(
    const Tensor& self,
    const Scalar& beta,
    const Scalar& threshold,
    Tensor& out) {
  const float b = beta.to<float>();
  const float thr = threshold.to<float>();
  return uma_unary_out(12, b, thr, 0.f, self, out, [&](const Tensor& c) {
    return at::softplus(c, beta, threshold);
  });
}

Tensor relu_lggpu(const Tensor& self) {
  if (auto device_result = lggpu::TryDeviceRelu(self)) {
    return *device_result;
  }
  return uma_unary_tensor(
      0, 0.f, 0.f, 0.f, self, [](const Tensor& c) { return at::relu(c); });
}

Tensor& relu_inplace_lggpu(Tensor& self) {
  return uma_unary_inplace(
      0, 0.f, 0.f, 0.f, self, [](Tensor& c) { at::relu_(c); });
}

Tensor selu_lggpu(const Tensor& self) {
  constexpr float kSeluAlpha = 1.6732632423543772848170429916717f;
  constexpr float kSeluScale = 1.0507009873554804934193349852946f;
  return uma_unary_tensor(
      10, kSeluAlpha, kSeluScale, 1.0f, self, [](const Tensor& c) {
        return at::selu(c);
      });
}

Tensor& selu_inplace_lggpu(Tensor& self) {
  constexpr float kSeluAlpha = 1.6732632423543772848170429916717f;
  constexpr float kSeluScale = 1.0507009873554804934193349852946f;
  return uma_unary_inplace(
      10, kSeluAlpha, kSeluScale, 1.0f, self, [](Tensor& c) { at::selu_(c); });
}

Tensor gelu_lggpu(const Tensor& self, std::string_view approximate) {
  const int op = approximate == "tanh" ? 3 : 2;
  return uma_unary_tensor(op, 0.f, 0.f, 0.f, self, [&](const Tensor& c) {
    return at::gelu(c, approximate);
  });
}

Tensor& gelu_inplace_lggpu(Tensor& self, std::string_view approximate) {
  const int op = approximate == "tanh" ? 3 : 2;
  return uma_unary_inplace(
      op, 0.f, 0.f, 0.f, self, [&](Tensor& c) { at::gelu_(c, approximate); });
}

Tensor& gelu_out_lggpu(
    const Tensor& self,
    std::string_view approximate,
    Tensor& out) {
  const int op = approximate == "tanh" ? 3 : 2;
  return uma_unary_out(op, 0.f, 0.f, 0.f, self, out, [&](const Tensor& c) {
    return at::gelu(c, approximate);
  });
}

} // namespace at::native

// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>

#include <ATen/ATen.h>
#include <ATen/ExpandUtils.h>
#include <ATen/ScalarOps.h>
#include <ATen/native/cpu/LoongArchOps.h>
#include <ATen/native/lggpu/LggpuKernelHooks.h>
#include <c10/lggpu/LggpuRuntime.h>

namespace at::native {

namespace {
constexpr bool kBinaryHaveLsx =
#if defined(HAVE_LSX_CPU_DEFINITION)
    true;
#else
    false;
#endif

Tensor uma_cpu_view(const Tensor& t) {
  if (!t.is_lggpu()) {
    return t;
  }
  return at::from_blob(
      const_cast<void*>(t.data_ptr()),
      t.sizes(),
      t.strides(),
      at::TensorOptions().dtype(t.dtype()).device(at::kCPU));
}

bool try_read_scalar_f32(const Tensor& t, float* val) {
  if (t.dim() != 0 || t.numel() != 1) {
    return false;
  }
  if (!t.is_cpu() && !t.is_lggpu()) {
    return false;
  }
  switch (t.scalar_type()) {
    case at::kFloat:
      *val = *t.data_ptr<float>();
      return true;
    case at::kDouble:
      *val = static_cast<float>(*t.data_ptr<double>());
      return true;
    case at::kLong:
      *val = static_cast<float>(*t.data_ptr<int64_t>());
      return true;
    case at::kInt:
      *val = static_cast<float>(*t.data_ptr<int32_t>());
      return true;
    default:
      return false;
  }
}

bool can_uma_binary_out(
    const Tensor& self,
    const Tensor& other,
    const Tensor& out) {
  return out.is_lggpu() && (self.is_lggpu() || self.device().is_cpu()) &&
      (other.is_lggpu() || other.device().is_cpu());
}

Tensor alloc_binary_out(
    const Tensor& self,
    const Tensor& other,
    ScalarType res_type) {
  const auto dev = self.is_lggpu() ? self.device() : other.device();
  const auto opts =
      (self.is_lggpu() ? self.options() : other.options())
          .dtype(res_type)
          .device(dev);
  return at::empty(at::infer_size(self.sizes(), other.sizes()), opts);
}

Tensor& binary_out_uma(
    int op,
    const Tensor& self,
    const Tensor& other,
    const Scalar& alpha,
    Tensor& out) {
  if (!can_uma_binary_out(self, other, out)) {
    Tensor tmp;
    if (op == 0) {
      tmp = at::add(self.to(at::kCPU), other.to(at::kCPU), alpha);
    } else if (op == 1) {
      tmp = at::mul(self.to(at::kCPU), other.to(at::kCPU));
    } else if (op == 3) {
      tmp = at::sub(self.to(at::kCPU), other.to(at::kCPU), alpha);
    } else {
      tmp = at::div(self.to(at::kCPU), other.to(at::kCPU));
    }
    out.resize_(tmp.sizes()).copy_(tmp);
    return out;
  }
  const auto out_sizes = at::infer_size(self.sizes(), other.sizes());
  out.resize_(out_sizes);
  if (out.numel() == 0) {
    return out;
  }
  c10::lggpu::SyncBeforeHostRead();
  if constexpr (kBinaryHaveLsx) {
    if (self.is_lggpu() && self.scalar_type() == at::kFloat &&
        out.scalar_type() == at::kFloat && self.is_contiguous() &&
        out.is_contiguous() && alpha.toDouble() == 1.0) {
      if (other.is_lggpu() && other.scalar_type() == at::kFloat &&
          other.is_contiguous() && self.sizes().equals(other.sizes()) &&
          (op == 0 || op == 1 || op == 3) &&
          out.data_ptr<float>() != self.data_ptr<float>() &&
          out.data_ptr<float>() != other.data_ptr<float>()) {
        lsx_ew_f32(
            op,
            self.data_ptr<float>(),
            other.data_ptr<float>(),
            out.data_ptr<float>(),
            out.numel());
        return out;
      }
      float s = 0.0f;
      if (self.sizes().equals(out.sizes()) && try_read_scalar_f32(other, &s)) {
        lsx_ew_scalar_f32(
            op, self.data_ptr<float>(), s, out.data_ptr<float>(), out.numel());
        return out;
      }
    }
  }
  Tensor cpu_out = uma_cpu_view(out);
  if (op == 0) {
    at::add_out(cpu_out, uma_cpu_view(self), uma_cpu_view(other), alpha);
  } else if (op == 1) {
    at::mul_out(cpu_out, uma_cpu_view(self), uma_cpu_view(other));
  } else if (op == 3) {
    at::sub_out(cpu_out, uma_cpu_view(self), uma_cpu_view(other), alpha);
  } else {
    at::div_out(cpu_out, uma_cpu_view(self), uma_cpu_view(other));
  }
  return out;
}

Tensor binary_scalar_uma(
    int op,
    const Tensor& self,
    const Scalar& other,
    const Scalar& alpha,
    bool div_promote) {
  auto res_type = at::result_type(self, other);
  if (div_promote && c10::isIntegralType(res_type, /*includeBool=*/true)) {
    res_type = at::kFloat;
  }
  Tensor out = at::empty(self.sizes(), self.options().dtype(res_type));
  if (out.numel() == 0) {
    return out;
  }
  if (!self.is_lggpu()) {
    Tensor tmp;
    if (op == 0) {
      tmp = at::add(self.to(at::kCPU), other, alpha);
    } else if (op == 1) {
      tmp = at::mul(self.to(at::kCPU), other);
    } else if (op == 3) {
      tmp = at::sub(self.to(at::kCPU), other, alpha);
    } else {
      tmp = at::div(self.to(at::kCPU), other);
    }
    out.copy_(tmp);
    return out;
  }
  c10::lggpu::SyncBeforeHostRead();
  if constexpr (kBinaryHaveLsx) {
    if (self.scalar_type() == at::kFloat && out.scalar_type() == at::kFloat &&
        self.is_contiguous() && out.is_contiguous() &&
        (other.isFloatingPoint() || other.isIntegral(false)) &&
        (alpha.isFloatingPoint() || alpha.isIntegral(false))) {
      const float rhs = (op == 0 || op == 3)
          ? static_cast<float>(other.toDouble() * alpha.toDouble())
          : static_cast<float>(other.toDouble());
      lsx_ew_scalar_f32(
          op, self.data_ptr<float>(), rhs, out.data_ptr<float>(), out.numel());
      return out;
    }
  }
  Tensor cpu_out = uma_cpu_view(out);
  Tensor s_t = at::native::wrapped_scalar_tensor(other);
  if (op == 0) {
    at::add_out(cpu_out, uma_cpu_view(self), s_t, alpha);
  } else if (op == 1) {
    at::mul_out(cpu_out, uma_cpu_view(self), s_t);
  } else if (op == 3) {
    at::sub_out(cpu_out, uma_cpu_view(self), s_t, alpha);
  } else {
    at::div_out(cpu_out, uma_cpu_view(self), s_t);
  }
  return out;
}
} // namespace

Tensor add_lggpu(const Tensor& self, const Tensor& other, const Scalar& alpha) {
  if (auto result = lggpu::TryDeviceBinary(0, self, other, alpha)) {
    return *result;
  }
  Tensor out = alloc_binary_out(self, other, at::result_type(self, other));
  return binary_out_uma(0, self, other, alpha, out);
}

Tensor add_scalar_lggpu(
    const Tensor& self,
    const Scalar& other,
    const Scalar& alpha) {
  return binary_scalar_uma(0, self, other, alpha, false);
}

Tensor& add_out_lggpu(
    const Tensor& self,
    const Tensor& other,
    const Scalar& alpha,
    Tensor& out) {
  return binary_out_uma(0, self, other, alpha, out);
}

Tensor mul_lggpu(const Tensor& self, const Tensor& other) {
  if (auto result = lggpu::TryDeviceBinary(1, self, other, Scalar(1.0))) {
    return *result;
  }
  Tensor out = alloc_binary_out(self, other, at::result_type(self, other));
  return binary_out_uma(1, self, other, Scalar(1.0), out);
}

Tensor mul_scalar_lggpu(const Tensor& self, const Scalar& other) {
  return binary_scalar_uma(1, self, other, Scalar(1.0), false);
}

Tensor& mul_out_lggpu(const Tensor& self, const Tensor& other, Tensor& out) {
  return binary_out_uma(1, self, other, Scalar(1.0), out);
}

Tensor sub_lggpu(const Tensor& self, const Tensor& other, const Scalar& alpha) {
  if (auto result = lggpu::TryDeviceBinary(3, self, other, alpha)) {
    return *result;
  }
  Tensor out = alloc_binary_out(self, other, at::result_type(self, other));
  return binary_out_uma(3, self, other, alpha, out);
}

Tensor sub_scalar_lggpu(
    const Tensor& self,
    const Scalar& other,
    const Scalar& alpha) {
  return binary_scalar_uma(3, self, other, alpha, false);
}

Tensor& sub_out_lggpu(
    const Tensor& self,
    const Tensor& other,
    const Scalar& alpha,
    Tensor& out) {
  return binary_out_uma(3, self, other, alpha, out);
}

Tensor& div_out_lggpu(const Tensor& self, const Tensor& other, Tensor& out) {
  return binary_out_uma(4, self, other, Scalar(1.0), out);
}

Tensor div_lggpu(const Tensor& self, const Tensor& other) {
  auto res_type = at::result_type(self, other);
  if (c10::isIntegralType(res_type, /*includeBool=*/true)) {
    res_type = at::kFloat;
  }
  Tensor out = alloc_binary_out(self, other, res_type);
  return div_out_lggpu(self, other, out);
}

Tensor div_scalar_lggpu(const Tensor& self, const Scalar& other) {
  return binary_scalar_uma(4, self, other, Scalar(1.0), true);
}

} // namespace at::native

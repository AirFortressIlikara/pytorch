// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
#include <ATen/lggpu/LggpuFallback.h>

#include <ATen/native/CPUFallback.h>
#include <c10/lggpu/LggpuConfig.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

namespace at::native::lggpu {

FallbackProfiler::FallbackProfiler() {
  if (c10::lggpu::GetLggpuConfig().fallback_trace) {
    env_enabled = true;
  }
}

void FallbackProfiler::record(
    const std::string& name,
    double us,
    const std::string& shape) {
  std::lock_guard<std::mutex> lk(mu);
  auto& st = stats[name];
  st.calls += 1;
  st.total_us += us;
  if (st.sample_shape.empty() && !shape.empty())
    st.sample_shape = shape;
}

FallbackProfiler::~FallbackProfiler() {
  if (!env_enabled || stats.empty())
    return;
  std::vector<std::pair<std::string, FallbackStat>> rows(
      stats.begin(), stats.end());
  std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
    return a.second.total_us > b.second.total_us;
  });
  double grand = 0.0;
  for (const auto& r : rows)
    grand += r.second.total_us;
  fprintf(
      stderr,
      "\n=== LGGPU_FALLBACK_TRACE (total=%.1f ms, unique_ops=%zu) ===\n",
      grand * 1e-3,
      rows.size());
  const size_t lim = std::min<size_t>(rows.size(), 25);
  for (size_t i = 0; i < lim; ++i) {
    const auto& [op, st] = rows[i];
    fprintf(
        stderr,
        "  %2zu. %-42s  calls=%5llu  total=%8.2f ms (%4.1f%%)  sample=%s\n",
        i + 1,
        op.c_str(),
        (unsigned long long)st.calls,
        st.total_us * 1e-3,
        grand > 0.0 ? (100.0 * st.total_us / grand) : 0.0,
        st.sample_shape.c_str());
  }
}

FallbackProfiler g_fb_prof;

std::string format_tensor_shape(const at::Tensor& t) {
  std::string s = "[";
  for (int64_t i = 0; i < t.dim(); ++i) {
    if (i > 0)
      s += "x";
    s += std::to_string(t.size(i));
  }
  s += "]:";
  s += c10::toString(t.scalar_type());
  return s;
}

void cpu_fallback(const c10::OperatorHandle& op, torch::jit::Stack* stack) {
  if (!g_fb_prof.enabled()) {
    at::native::cpu_fallback(op, stack);
    return;
  }
  std::string shp;
  const size_t nargs = op.schema().arguments().size();
  if (stack->size() >= nargs) {
    const size_t base = stack->size() - nargs;
    for (size_t i = 0; i < nargs; ++i) {
      if ((*stack)[base + i].isTensor()) {
        const at::Tensor& t = (*stack)[base + i].toTensor();
        if (t.defined()) {
          shp = format_tensor_shape(t);
          break;
        }
      }
    }
  }
  const auto t0 = std::chrono::steady_clock::now();
  at::native::cpu_fallback(op, stack);
  const double us = std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
  const auto& on = op.operator_name();
  std::string key =
      on.overload_name.empty() ? on.name : (on.name + "." + on.overload_name);
  g_fb_prof.record(key, us, shp);
}

} // namespace at::native::lggpu

// The catch-all fallback for DispatchKey::LGGPU.  Registered here rather than
// in the extension so a libtorch_cpu built with USE_LGGPU=ON owns it; the
// extension must therefore NOT register a second one.
TORCH_LIBRARY_IMPL(_, LGGPU, m) {
  m.fallback(torch::CppFunction::makeFromBoxedFunction<
             &at::native::lggpu::cpu_fallback>());
}

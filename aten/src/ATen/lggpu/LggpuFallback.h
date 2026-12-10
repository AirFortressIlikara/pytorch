// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
//
// The LGGPU catch-all CPU fallback and the profiler that makes its cost
// visible.  Moved out of the lggpu extension so libtorch_cpu built with
// USE_LGGPU=ON owns the DispatchKey::LGGPU fallback itself.
#pragma once

#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/library.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>

namespace at::native::lggpu {

// One row of the profiler: call count, wall-clock microseconds and the first
// input shape seen, so a PyTorch / HuggingFace model immediately reveals its
// real CPU-fallback bottlenecks.  Enabled by LGGPU_FALLBACK_TRACE=1 or
// lggpu.set_fallback_trace(True).
struct FallbackStat {
  uint64_t calls = 0;
  double total_us = 0.0;
  std::string sample_shape;
};

// TORCH_API on the class, not just on g_fb_prof: the extension calls
// record() through the global, and libtorch_cpu is compiled with
// -fvisibility=hidden, so an unexported member would link fine here and then
// fail at import time with an undefined symbol.
struct TORCH_API FallbackProfiler {
  std::mutex mu;
  std::unordered_map<std::string, FallbackStat> stats;
  bool env_enabled = false;
  bool runtime_enabled = false;

  FallbackProfiler();
  ~FallbackProfiler();

  bool enabled() const {
    return env_enabled || runtime_enabled;
  }
  void record(const std::string& name, double us, const std::string& shape);
};

// TORCH_API on all three: the backend extension (built outside CMake, links
// libtorch_cpu) calls format_tensor_shape and reads g_fb_prof, and libtorch_cpu
// is compiled with -fvisibility=hidden, so an unexported definition would link
// fine here and then fail at import time with an undefined symbol.
extern TORCH_API FallbackProfiler g_fb_prof;

TORCH_API std::string format_tensor_shape(const at::Tensor& t);

// Everything the backend does not implement is copied to CPU, run there and
// copied back.  Correct but slow -- which is why the hot-op set exists.
TORCH_API void cpu_fallback(
    const c10::OperatorHandle& op,
    torch::jit::Stack* stack);

} // namespace at::native::lggpu

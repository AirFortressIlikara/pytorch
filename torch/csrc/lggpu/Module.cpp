// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// The Python bindings for the LG200 device, exposed as torch._C._lggpu.
// The aten dispatcher registrations (TORCH_LIBRARY / TORCH_LIBRARY_IMPL) live
// in ATen/native/lggpu/lggpu_bindings.cpp, and the operators themselves in the
// family TUs (core/ew/mm/prefill/gemv/gemv13/fused).
#include <ATen/native/lggpu/lggpu_backend.h>
#include <torch/csrc/lggpu/Module.h>
#include <torch/extension.h>

namespace torch::lggpu {

void initLggpuBindings(PyObject* module) {
  at::native::lggpu::ensure_registered();
  py::module parent = py::reinterpret_borrow<py::module>(module);
  py::module m = parent.def_submodule("_lggpu", "LG200 device bindings");
  m.def("device_count", [] { return c10::lggpu::deviceCount(); });
  m.def(
      "is_available",
      [] { return c10::lggpu::isAvailable(); },
      "True once the KCD VM is up, i.e. once a dispatch can reach the GPU; "
      "False means the allocator fell back to host memory");
  m.def(
      "device_properties",
      [] {
        const c10::lggpu::LggpuDeviceProp p = c10::lggpu::getDeviceProperties();
        py::dict d;
        d["name"] = p.name;
        d["gpu_id"] = p.gpu_id;
        d["gpuvm_base"] = p.gpuvm_base;
        d["drm_fd"] = p.drm_fd;
        d["active_queues"] = p.active_queues;
        d["unified_memory"] = p.unified_memory;
        return d;
      },
      "what the KCD layer reports about the single LG200 device");
  // torch.Stream's pybind caster lives in libtorch_python, which this
  // cross-build does not resolve, so the stream comes back as the raw
  // (stream_id, device_index, device_type) triple torch.Stream accepts.
  m.def(
      "current_stream",
      [] {
        const c10::Stream s(
            c10::Stream::DEFAULT, c10::Device(c10::DeviceType::LGGPU, 0));
        return std::make_tuple(
            static_cast<int64_t>(s.id()),
            static_cast<int64_t>(s.device_index()),
            static_cast<int64_t>(s.device_type()));
      },
      "(stream_id, device_index, device_type) of the single LGGPU stream");
  m.def(
      "kernel_dir",
      [] { return at::native::lggpu::lggpu_kernel_dir(); },
      "resolved directory holding LG200 .lgb kernel images");
  m.def(
      "set_fallback_trace",
      [](bool en) { at::native::lggpu::g_fb_prof.runtime_enabled = en; },
      "enable/disable runtime cpu_fallback op profiler");
  m.def(
      "reset_fallback_stats",
      [] {
        std::lock_guard<std::mutex> lk(at::native::lggpu::g_fb_prof.mu);
        at::native::lggpu::g_fb_prof.stats.clear();
      },
      "clear collected cpu_fallback profiler counters");
  m.def(
      "fallback_stats",
      [] {
        std::lock_guard<std::mutex> lk(at::native::lggpu::g_fb_prof.mu);
        std::vector<std::tuple<std::string, uint64_t, double, std::string>> out;
        out.reserve(at::native::lggpu::g_fb_prof.stats.size());
        for (const auto& [op, st] : at::native::lggpu::g_fb_prof.stats) {
          out.emplace_back(op, st.calls, st.total_us * 1e-3, st.sample_shape);
        }
        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
          return std::get<2>(a) > std::get<2>(b);
        });
        return out;
      },
      "return sorted list of (op_name, calls, total_ms, sample_shape)");
  // Bytes currently retained by the GEMV pack cache.  G7-perf.md 39.2: the
  // probe's device-footprint assertion only counts Python tensors, and the pack
  // cache holds a SECOND copy of the weights that goes through Gemv7Packed --
  // invisible from Python, which is why "the footprint is 1699 MiB yet lm_head
  // is still slow" could not be explained.  This makes the missing term
  // readable, so the footprint can be predicted and the pad ladder of 38.2
  // redone with the complete number.  Read-only: it changes no allocation
  // behaviour.
  m.def(
      "pack_bytes",
      [] { return at::native::lggpu::gemv7_pack_bytes(); },
      "bytes retained by the GEMV pack cache (second copy of the packed weights)");
  // pack_in_place_ is registered as a custom op (see TORCH_LIBRARY(lggpu,
  // ...) in lggpu_bindings.cpp) rather than bound here: binding a function that
  // takes at::Tensor needs the pybind11 type caster from libtorch_python, which
  // this cross-build does not resolve (undefined symbol
  // type_caster<at::Tensor>::load at import time).
  m.def(
      "pool_state",
      [] { return at::native::lggpu::pool_state(); },
      "VA walk / free-list state: (next_va, free entries, free bytes)");
  m.def(
      "gtt_bytes",
      [] {
        return static_cast<uint64_t>(
            at::native::lggpu::g_pool.driver_gtt_bytes());
      },
      "total GTT bytes currently mapped with KCD");
  m.def(
      "kcd_live",
      [] { return at::native::lggpu::g_pool.is_live(); },
      "return True when KCD BO allocation is active (False = malloc CPU fallback)");
  m.def(
      "vram_state",
      [] { return at::native::lggpu::vram_state(); },
      "VRAM weight pool state: (chunk bytes, used bytes, chunk count, vram pack bytes)");
  m.def(
      "set_prefill_mma",
      [](bool en) { at::native::lggpu::set_prefill_mma_enabled(en); },
      "enable/disable W8A8 INT8 MMA (gemm32_1024.lgb) for Int8Linear prefill (m>=32)");
  m.def(
      "get_prefill_mma",
      [] { return at::native::lggpu::prefill_mma_enabled(); },
      "return whether W8A8 INT8 MMA prefill is enabled");
  m.def(
      "probe_kernel",
      &at::native::lggpu::probe_kernel,
      "dispatch one image and report retirement",
      pybind11::arg("path"),
      pybind11::arg("items") = 1024,
      pybind11::arg("lds") = 512);
  // Collects the dispatches made while LGGPU_TORCH_ASYNC=1 was effective.
  m.def(
      "device_sync",
      [] { return lggpu_kcd_launch_wait(); },
      "wait for the most recent device dispatch (async mode)");
  // Collects the bitmaps kept by LGGPU_TORCH_DEFER=1 (batched probe).
  m.def(
      "device_flush",
      [] { return at::native::lggpu::device_flush(); },
      "wait for every deferred completion bitmap; returns the number that timed out");
  // Completion on the word the GPU actually writes.  The launcher's own wait
  // polls word 0, which is written ~100 ms after the dispatch (measured:
  // +80 us once, then +99 377 us), while words 4..7 carry the GPU's end-record
  // timestamps and change within microseconds.  These two calls let the caller
  // snapshot a word before submitting and wait for it to differ afterwards,
  // without touching the launcher.
  m.def(
      "device_capture",
      [](int64_t word) {
        // lggpu_kcd_launch_completion() already offsets by
        // LGGPU_KCD_FENCE_WORD, so `word` here is informational and must not be
        // added again.
        (void)word;
        volatile uint64_t* w = nullptr;
        uint64_t before = 0;
        int64_t armed = 0;
        uint64_t seq = 0;
        if (!lggpu_kcd_launch_completion(&w, &before, &armed, &seq))
          return uint64_t{0};
        return *w;
      },
      pybind11::arg("word") = 4);
  m.def(
      "device_wait_word",
      [](uint64_t before, int64_t word, int64_t timeout_ms) {
        (void)word;
        volatile uint64_t* w = nullptr;
        uint64_t b = 0;
        int64_t armed = 0;
        uint64_t seq = 0;
        if (!lggpu_kcd_launch_completion(&w, &b, &armed, &seq))
          return -1;
        volatile uint64_t* target = w;
        const int64_t deadline =
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count() +
            timeout_ms * 1000000ll;
        while (*target == before) {
          const int64_t now =
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now().time_since_epoch())
                  .count();
          if (now >= deadline)
            return -2;
        }
        return 0;
      },
      pybind11::arg("before"),
      pybind11::arg("word") = 4,
      pybind11::arg("timeout_ms") = 2000);
}

} // namespace torch::lggpu

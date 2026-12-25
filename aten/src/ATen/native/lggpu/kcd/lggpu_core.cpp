// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// LG200 lggpu backend: core_setup.
// Split out of lggpu_backend.cpp on 2026-11-30; shared state and
// declarations are in lggpu_backend.h.
#include <ATen/native/lggpu/lggpu_backend.h>

#include <c10/lggpu/LggpuRuntime.h>
#include <lggpu_rt_cache.h>
#include <lggpu_rt_host.h>
#include <lggpu_rt_image.h>

#include <ATen/native/lggpu/LggpuKernelHooks.h>
#include <ATen/native/lggpu/LggpuKernelLibrary.h>
#include <ATen/ops/scaled_dot_product_attention_native.h>
#include <c10/core/GradMode.h>
#include <torch/library.h>

#include <set>

namespace at::native::lggpu {

// ---------------------------------------------------------------- device guard

// Resolve LG200 kernel image directory dynamically so the wheel works from ANY
// site-packages / venv path on any machine without hardcoded paths:
//   1. $LGGPU_KERNEL_DIR (explicit user override)
//   2. <dir of _C.so>/kernels (bundled inside wheel:
//   site-packages/lggpu/kernels/)
//   3. <dir of _C.so>/../kernels (workspace layout: pkg/lggpu/_C.so ->
//   pkg/kernels/)
//   4. $HOME/pkg/kernels (dev layout fallback)
const std::string& lggpu_kernel_dir() {
  static const std::string dir = []() -> std::string {
    if (Cfg().kernel_dir != nullptr && Cfg().kernel_dir[0] != '\0') {
      return Cfg().kernel_dir;
    }
    char mod_dir[4096];
    if (lggpu_rt_host_module_dir(
            reinterpret_cast<const void*>(&lggpu_kernel_dir),
            mod_dir,
            sizeof(mod_dir))) {
      const std::string base(mod_dir);
      const std::string bundled = base + "/kernels";
      if (access((bundled + "/gemm32_1024.lgb").c_str(), R_OK) == 0)
        return bundled;
      const std::string sibling = base + "/../kernels";
      if (access((sibling + "/gemm32_1024.lgb").c_str(), R_OK) == 0)
        return sibling;
    }
    if (const char* home = Cfg().home; home != nullptr && home[0] != '\0') {
      return std::string(home) + "/pkg/kernels";
    }
    return "/usr/local/share/lggpu/kernels";
  }();
  return dir;
}

std::string lggpu_kernel_path(const char* filename) {
  return lggpu_kernel_dir() + "/" + filename;
}

// ---------------------------------------------------------------- image bytes
// Resolve an image by name. libtorch_cpu carries every image embedded (see
// cmake/Lggpu.cmake), so the embedded table answers by default and no kernel
// directory has to exist at all. An explicit override is read from disk first
// so a single image can be hot-swapped on the board without rebuilding; the
// embedded copy is the fallback when the override is not readable.
//
// Two kinds of override, and they differ in what a miss means:
//   * LGGPU_KERNEL_DIR names a directory, and a directory legitimately holds
//     only some of the 165 images, so a miss is normal and silent. This is also
//     how the gate proves the payload is self-contained: it runs with
//     LGGPU_KERNEL_DIR pointed at a path that does not exist.
//   * LGGPU_*_IMAGE names one specific file the caller wants, so a miss is a
//     mistake worth one line on stderr.
namespace {

bool names_a_requested_image(const char* name_or_path) {
  const std::string wanted(name_or_path);
  const char* const overrides[] = {
      Cfg().mm_image,
      Cfg().w8_image,
      Cfg().ew_add_image,
      Cfg().gf32_img,
      Cfg().gemv_image};
  for (const char* image : overrides) {
    if (image != nullptr && image[0] != '\0' && wanted == image) {
      return true;
    }
  }
  return false;
}

void* alloc_img_vec(void* ctx, size_t bytes) {
  auto* out = static_cast<std::vector<uint8_t>*>(ctx);
  out->resize(bytes);
  return out->data();
}

// One line per distinct missing image, not per dispatch: a missing override is
// reported on every load otherwise, and the dispatch path measures tens of
// microseconds.
void warn_once_missing_image(const std::string& name) {
  static std::mutex mutex;
  static std::set<std::string> warned;
  std::lock_guard<std::mutex> lock(mutex);
  if (warned.insert(name).second) {
    std::fprintf(
        stderr,
        "lggpu: override image %s is not readable; using the embedded copy\n",
        name.c_str());
  }
}

} // namespace

const char* lggpu_kernel_source() {
  return LggpuKernelCount() != 0 ? "embedded-or-file" : "file";
}

bool lggpu_read_kernel_image(
    const char* name_or_path,
    std::vector<uint8_t>* out,
    std::string* source) {
  out->clear();
  const bool requested = names_a_requested_image(name_or_path);
  const bool has_dir =
      Cfg().kernel_dir != nullptr && Cfg().kernel_dir[0] != '\0';
  size_t count = 0;
  const auto* table = reinterpret_cast<const lggpu_rt_embedded_entry*>(
      LggpuEmbeddedKernelTable(&count));
  size_t got = 0;
  const lggpu_rt_image_source src = lggpu_rt_resolve_image(
      name_or_path,
      nullptr,
      table,
      count,
      nullptr,
      requested || has_dir,
      0,
      &alloc_img_vec,
      out,
      &got);
  if (requested && src != LGGPU_RT_IMAGE_SRC_FILE) {
    warn_once_missing_image(name_or_path);
  }
  if (src == LGGPU_RT_IMAGE_SRC_NONE) {
    out->clear();
    return false;
  }
  if (source != nullptr) {
    *source = (src == LGGPU_RT_IMAGE_SRC_EMBEDDED) ? "embedded" : "file";
  }
  return true;
}

// ---------------------------------------------------------------- allocator
// Two backings, selected by LGGPU_TORCH_BO (default "1"):
//   KCD GTT BO  -- real device memory: the kernel owns the pages, we get a GPU
//                  VA and a CPU mapping through the render node (UMA), so the
//                  same bytes are visible to both sides.  This is the path a
//                  future kernel will read.
//   malloc      -- fallback when /dev/kcd cannot give us a VM (another process
//                  may hold it); still UMA-correct on this device.

// The pools, the allocator and the client allocation accounting are defined in
// c10/lggpu/alloc/LggpuCachingAllocator.cpp and registered from c10; this file
// only installs the drain handler and the two cache-invalidation hooks.

// Bitmaps kept by the deferred (batched) submit mode: submit N ops, then
// collect them all with _C.device_flush().  Used to measure whether the ~100 ms
// start-up latency of a dispatch is per dispatch or per batch.
std::vector<std::pair<BoCtx*, int64_t>> g_pending;

void InvalidateConvI8CacheForRange(uintptr_t lo, uintptr_t hi);

namespace {
std::optional<at::Tensor> device_relu_handler(const at::Tensor& self) {
  if (Cfg().ew_add_image != nullptr && Cfg().ew_add_image[0] != '\0') {
    return relu_tensor(self);
  }
  return std::nullopt;
}

std::optional<at::Tensor> device_binary_handler(
    int op,
    const at::Tensor& self,
    const at::Tensor& other,
    const at::Scalar& alpha) {
  return try_binary_tensor(op, self, other, alpha);
}

std::optional<at::Tensor> device_upsample_handler(
    const at::Tensor& input,
    at::IntArrayRef output_size,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    at::Tensor* out) {
  if (out != nullptr) {
    return at::lggpu::upsample_nearest2d_out_tensor(
        input, output_size, scales_h, scales_w, *out);
  }
  return at::lggpu::upsample_nearest2d_tensor(
      input, output_size, scales_h, scales_w);
}

std::optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>>
device_layer_norm_handler(
    const at::Tensor& input,
    at::IntArrayRef normalized_shape,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias,
    double eps) {
  return at::lggpu::native_layer_norm_tensor(
      input, normalized_shape, weight, bias, eps);
}

std::optional<std::tuple<at::Tensor, at::Tensor, at::Tensor>>
device_group_norm_handler(
    const at::Tensor& input,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias,
    int64_t N,
    int64_t C,
    int64_t HxW,
    int64_t group,
    double eps) {
  return at::lggpu::native_group_norm_tensor(
      input, weight, bias, N, C, HxW, group, eps);
}

std::optional<at::Tensor> device_mm_handler(
    int op,
    const at::Tensor& self,
    const at::Tensor& mat2) {
  if (op == 0) {
    return mm_tensor(self, mat2);
  }
  if (op == 1) {
    return int_mm_tensor(self, mat2);
  }
  return std::nullopt;
}

std::optional<at::Tensor> device_addmm_handler(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const at::Scalar& beta,
    const at::Scalar& alpha) {
  return addmm_tensor(self, mat1, mat2, beta, alpha);
}

std::optional<at::Tensor> device_weight_int8pack_mm_handler(
    const at::Tensor& self,
    const at::Tensor& mat2,
    const at::Tensor& scales) {
  return weight_int8pack_mm_tensor(self, mat2, scales);
}

std::optional<at::Tensor> device_index_select_handler(
    const at::Tensor& self,
    int64_t dim,
    const at::Tensor& index) {
  return index_select_tensor(self, dim, index);
}

std::optional<at::Tensor> device_index_copy_handler(
    at::Tensor& self,
    int64_t dim,
    const at::Tensor& index,
    const at::Tensor& source) {
  return at::lggpu::index_copy_inplace(self, dim, index, source);
}

std::optional<at::Tensor> device_index_add_inplace_handler(
    at::Tensor& self,
    int64_t dim,
    const at::Tensor& index,
    const at::Tensor& source,
    const at::Scalar& alpha) {
  return at::lggpu::index_add_inplace(self, dim, index, source, alpha);
}

std::optional<at::Tensor> device_index_add_out_handler(
    const at::Tensor& self,
    int64_t dim,
    const at::Tensor& index,
    const at::Tensor& source,
    const at::Scalar& alpha,
    at::Tensor& out) {
  return at::lggpu::index_add_out(self, dim, index, source, alpha, out);
}

std::optional<at::Tensor> device_cat_handler(
    at::ITensorListRef tensors,
    int64_t dim) {
  return cat_tensor(tensors, dim);
}

std::optional<at::Tensor> device_convolution_handler(
    const at::Tensor& input,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    at::IntArrayRef stride,
    at::IntArrayRef padding,
    at::IntArrayRef dilation,
    bool transposed,
    at::IntArrayRef output_padding,
    int64_t groups) {
  return convolution_overrideable_tensor(
      input,
      weight,
      bias,
      stride,
      padding,
      dilation,
      transposed,
      output_padding,
      groups);
}

std::optional<at::Tensor> device_sdpa_handler(
    const at::Tensor& query,
    const at::Tensor& key,
    const at::Tensor& value,
    const std::optional<at::Tensor>& attn_mask,
    double dropout_p,
    bool is_causal,
    std::optional<double> scale,
    bool enable_gqa) {
  return scaled_dot_product_attention_tensor(
      query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa);
}
} // namespace

void ensure_registered() {
  static std::once_flag once;
  std::call_once(once, [] {
    // The allocator is registered by c10 when libc10 loads.  What is left for
    // this extension is the drain handler and the two callbacks into its
    // address-keyed caches, which the allocator invokes when a buffer dies.
    lggpu_rt_cache_register(&InvalidateGemv7PacksForRange, nullptr);
    lggpu_rt_cache_register(&ForgetWeightVersionRange, nullptr);
    c10::lggpu::SetSyncBeforeHostReadHandler(&lggpu_torch_synchronize);
    // The device guard is registered by c10 itself, so it answers before this
    // extension loads; without a handler its drains would silently no-op.
    c10::lggpu::SetDeviceSynchronizeHandler(&lggpu_torch_synchronize);
    SetDeviceReluHandler(&device_relu_handler);
    SetDeviceBinaryHandler(&device_binary_handler);
    SetUpsampleNearest2dHandler(&device_upsample_handler);
    SetLayerNormHandler(&device_layer_norm_handler);
    SetGroupNormHandler(&device_group_norm_handler);
    SetMmHandler(&device_mm_handler);
    SetAddmmHandler(&device_addmm_handler);
    SetWeightInt8PackMmHandler(&device_weight_int8pack_mm_handler);
    SetIndexSelectHandler(&device_index_select_handler);
    SetIndexCopyHandler(&device_index_copy_handler);
    SetIndexAddInplaceHandler(&device_index_add_inplace_handler);
    SetIndexAddOutHandler(&device_index_add_out_handler);
    SetCatHandler(&device_cat_handler);
    SetConvolutionHandler(&device_convolution_handler);
    SetSdpaHandler(&device_sdpa_handler);
    if (!::at::isLGGPUHooksRegistered()) {
      ::at::RegisterLGGPUHooksInterface(new LggpuHooksInterface());
    }
  });
}

namespace {
bool is_fake_or_unbacked_tensor(const ::at::Tensor& t) {
  return t.is_fake() || t.is_meta() ||
      t.key_set().has(c10::DispatchKey::Python) ||
      (t.numel() > 0 && (!t.has_storage() || t.storage().data() == nullptr));
}

::at::Tensor scaled_dot_product_attention_autograd_lggpu(
    const ::at::Tensor& query,
    const ::at::Tensor& key,
    const ::at::Tensor& value,
    const std::optional<::at::Tensor>& attn_mask,
    double dropout_p,
    bool is_causal,
    std::optional<double> scale,
    bool enable_gqa) {
  const bool is_fake_or_meta = is_fake_or_unbacked_tensor(query) ||
      is_fake_or_unbacked_tensor(key) || is_fake_or_unbacked_tensor(value) ||
      (attn_mask.has_value() && attn_mask->defined() &&
       is_fake_or_unbacked_tensor(*attn_mask));
  const bool needs_grad = c10::GradMode::is_enabled() &&
      (query.requires_grad() || key.requires_grad() || value.requires_grad() ||
       (attn_mask.has_value() && attn_mask->defined() &&
        attn_mask->requires_grad()));
  if (!is_fake_or_meta && !needs_grad) {
    return scaled_dot_product_attention_tensor(
        query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa);
  }
  return ::at::native::scaled_dot_product_attention(
      query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa);
}
} // namespace

TORCH_LIBRARY_IMPL(aten, AutogradLGGPU, m) {
  m.impl(
      "scaled_dot_product_attention",
      TORCH_FN(scaled_dot_product_attention_autograd_lggpu));
}

// The native empty/empty_strided factories now live in ATen and are registered
// by torchgen. They call GetAllocator(kLGGPU) directly, so the allocator and
// hooks must already exist when the extension finishes loading.
namespace {
const bool g_lggpu_registered = [] {
  ensure_registered();
  return true;
}();
} // namespace

// LGGPU_TORCH_ASYNC=1 makes device ops submit without waiting; the caller then
// collects with _C.device_sync().  This exists to answer one question with a
// measurement: is the ~100 ms floor paid per *wait* (ring drain) or per
// submit?  If it is per wait, N submits + one wait must cost about one drain.
bool async_submit_mode() {
  return Cfg().async;
}

void lggpu_torch_synchronize() {
  /* Deferred elementwise bitmaps first: those dispatches never armed a slot of
   * their own, so the launch wait below cannot cover them. */
  const int pending = device_flush();
  TORCH_CHECK(
      pending == 0,
      "lggpu: ",
      pending,
      " deferred dispatch(es) did not complete");
  C10_LGGPU_CHECK(lggpu_kcd_launch_sync(), "synchronize");
}

int launch_submit_or_run(const lggpu_kcd_launch_spec* spec) {
  // Which kernarg slot the launch uses.  ABI 5 images are compiled against the
  // address of slot 0 and are patched per slot; ABI 6 images read the page out
  // of s6:s7, so one unpatched image serves all eight.  This override exists so
  // that property can be measured from torch on a slot other than zero.
  const long slot = Cfg().slot;
  if (slot >= 0 && slot < LGGPU_KCD_RING_SLOTS)
    lggpu_kcd_launch_set_slot(static_cast<unsigned>(slot));
  return async_submit_mode() ? lggpu_kcd_launch_submit(spec)
                             : lggpu_kcd_launch_run(spec);
}

bool async_ring_enabled() {
  return Cfg().async_ring;
}

// ---------------------------------------------------------------- minimal ops

} // namespace at::native::lggpu

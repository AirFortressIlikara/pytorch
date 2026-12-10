// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>

#include <ATen/native/lggpu/LggpuKernelHooks.h>

#include <mutex>

namespace at::native::lggpu {
namespace {
DeviceReluHandler relu_handler = nullptr;
std::mutex relu_handler_mutex;
DeviceBinaryHandler binary_handler = nullptr;
std::mutex binary_handler_mutex;
UpsampleNearest2dHandler upsample_handler = nullptr;
std::mutex upsample_handler_mutex;
LayerNormHandler layer_norm_handler = nullptr;
std::mutex layer_norm_handler_mutex;
GroupNormHandler group_norm_handler = nullptr;
std::mutex group_norm_handler_mutex;
MmHandler mm_handler = nullptr;
std::mutex mm_handler_mutex;
AddmmHandler addmm_handler = nullptr;
std::mutex addmm_handler_mutex;
WeightInt8PackMmHandler weight_int8pack_mm_handler = nullptr;
std::mutex weight_int8pack_mm_handler_mutex;
IndexSelectHandler index_select_handler = nullptr;
std::mutex index_select_handler_mutex;
IndexCopyHandler index_copy_handler = nullptr;
std::mutex index_copy_handler_mutex;
IndexAddInplaceHandler index_add_inplace_handler = nullptr;
std::mutex index_add_inplace_handler_mutex;
IndexAddOutHandler index_add_out_handler = nullptr;
std::mutex index_add_out_handler_mutex;
CatHandler cat_handler = nullptr;
std::mutex cat_handler_mutex;
ConvolutionHandler convolution_handler = nullptr;
std::mutex convolution_handler_mutex;
SdpaHandler sdpa_handler = nullptr;
std::mutex sdpa_handler_mutex;
} // namespace

void SetDeviceReluHandler(DeviceReluHandler handler) {
  std::lock_guard<std::mutex> lock(relu_handler_mutex);
  relu_handler = handler;
}

std::optional<Tensor> TryDeviceRelu(const Tensor& self) {
  DeviceReluHandler handler = nullptr;
  {
    std::lock_guard<std::mutex> lock(relu_handler_mutex);
    handler = relu_handler;
  }
  return handler != nullptr ? handler(self) : std::nullopt;
}

void SetDeviceBinaryHandler(DeviceBinaryHandler handler) {
  std::lock_guard<std::mutex> lock(binary_handler_mutex);
  binary_handler = handler;
}

std::optional<Tensor> TryDeviceBinary(
    int op,
    const Tensor& self,
    const Tensor& other,
    const Scalar& alpha) {
  DeviceBinaryHandler handler = nullptr;
  {
    std::lock_guard<std::mutex> lock(binary_handler_mutex);
    handler = binary_handler;
  }
  return handler != nullptr ? handler(op, self, other, alpha) : std::nullopt;
}

void SetUpsampleNearest2dHandler(UpsampleNearest2dHandler handler) {
  std::lock_guard<std::mutex> lock(upsample_handler_mutex);
  upsample_handler = handler;
}

std::optional<Tensor> TryUpsampleNearest2d(
    const Tensor& input,
    IntArrayRef output_size,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    Tensor* out) {
  UpsampleNearest2dHandler handler = nullptr;
  {
    std::lock_guard<std::mutex> lock(upsample_handler_mutex);
    handler = upsample_handler;
  }
  return handler != nullptr
      ? handler(input, output_size, scales_h, scales_w, out)
      : std::nullopt;
}

void SetLayerNormHandler(LayerNormHandler handler) {
  std::lock_guard<std::mutex> lock(layer_norm_handler_mutex);
  layer_norm_handler = handler;
}

std::optional<std::tuple<Tensor, Tensor, Tensor>> TryLayerNorm(
    const Tensor& input,
    IntArrayRef normalized_shape,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    double eps) {
  LayerNormHandler handler = nullptr;
  {
    std::lock_guard<std::mutex> lock(layer_norm_handler_mutex);
    handler = layer_norm_handler;
  }
  return handler != nullptr
      ? handler(input, normalized_shape, weight, bias, eps)
      : std::nullopt;
}

void SetGroupNormHandler(GroupNormHandler handler) {
  std::lock_guard<std::mutex> lock(group_norm_handler_mutex);
  group_norm_handler = handler;
}

std::optional<std::tuple<Tensor, Tensor, Tensor>> TryGroupNorm(
    const Tensor& input,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    int64_t N,
    int64_t C,
    int64_t HxW,
    int64_t group,
    double eps) {
  GroupNormHandler handler = nullptr;
  {
    std::lock_guard<std::mutex> lock(group_norm_handler_mutex);
    handler = group_norm_handler;
  }
  return handler != nullptr
      ? handler(input, weight, bias, N, C, HxW, group, eps)
      : std::nullopt;
}

void SetMmHandler(MmHandler handler) {
  std::lock_guard<std::mutex> lock(mm_handler_mutex);
  mm_handler = handler;
}

std::optional<Tensor> TryMm(int op, const Tensor& self, const Tensor& mat2) {
  MmHandler handler = nullptr;
  {
    std::lock_guard<std::mutex> lock(mm_handler_mutex);
    handler = mm_handler;
  }
  return handler != nullptr ? handler(op, self, mat2) : std::nullopt;
}

void SetAddmmHandler(AddmmHandler handler) {
  std::lock_guard<std::mutex> lock(addmm_handler_mutex);
  addmm_handler = handler;
}

std::optional<Tensor> TryAddmm(
    const Tensor& self,
    const Tensor& mat1,
    const Tensor& mat2,
    const Scalar& beta,
    const Scalar& alpha) {
  AddmmHandler handler = nullptr;
  {
    std::lock_guard<std::mutex> lock(addmm_handler_mutex);
    handler = addmm_handler;
  }
  return handler != nullptr ? handler(self, mat1, mat2, beta, alpha)
                            : std::nullopt;
}

void SetWeightInt8PackMmHandler(WeightInt8PackMmHandler handler) {
  std::lock_guard<std::mutex> lock(weight_int8pack_mm_handler_mutex);
  weight_int8pack_mm_handler = handler;
}

std::optional<Tensor> TryWeightInt8PackMm(
    const Tensor& self,
    const Tensor& mat2,
    const Tensor& scales) {
  WeightInt8PackMmHandler handler = nullptr;
  {
    std::lock_guard<std::mutex> lock(weight_int8pack_mm_handler_mutex);
    handler = weight_int8pack_mm_handler;
  }
  return handler != nullptr ? handler(self, mat2, scales) : std::nullopt;
}

void SetIndexSelectHandler(IndexSelectHandler handler) {
  std::lock_guard<std::mutex> lock(index_select_handler_mutex);
  index_select_handler = handler;
}

std::optional<Tensor> TryIndexSelect(
    const Tensor& self,
    int64_t dim,
    const Tensor& index) {
  IndexSelectHandler handler = nullptr;
  {
    std::lock_guard<std::mutex> lock(index_select_handler_mutex);
    handler = index_select_handler;
  }
  return handler != nullptr ? handler(self, dim, index) : std::nullopt;
}

void SetIndexCopyHandler(IndexCopyHandler handler) {
  std::lock_guard<std::mutex> lock(index_copy_handler_mutex);
  index_copy_handler = handler;
}

std::optional<Tensor> TryIndexCopy(
    Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& source) {
  IndexCopyHandler handler = nullptr;
  {
    std::lock_guard<std::mutex> lock(index_copy_handler_mutex);
    handler = index_copy_handler;
  }
  return handler != nullptr ? handler(self, dim, index, source) : std::nullopt;
}

void SetIndexAddInplaceHandler(IndexAddInplaceHandler handler) {
  std::lock_guard<std::mutex> lock(index_add_inplace_handler_mutex);
  index_add_inplace_handler = handler;
}

std::optional<Tensor> TryIndexAddInplace(
    Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& source,
    const Scalar& alpha) {
  IndexAddInplaceHandler handler = nullptr;
  {
    std::lock_guard<std::mutex> lock(index_add_inplace_handler_mutex);
    handler = index_add_inplace_handler;
  }
  return handler != nullptr ? handler(self, dim, index, source, alpha)
                            : std::nullopt;
}

void SetIndexAddOutHandler(IndexAddOutHandler handler) {
  std::lock_guard<std::mutex> lock(index_add_out_handler_mutex);
  index_add_out_handler = handler;
}

std::optional<Tensor> TryIndexAddOut(
    const Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& source,
    const Scalar& alpha,
    Tensor& out) {
  IndexAddOutHandler handler = nullptr;
  {
    std::lock_guard<std::mutex> lock(index_add_out_handler_mutex);
    handler = index_add_out_handler;
  }
  return handler != nullptr ? handler(self, dim, index, source, alpha, out)
                            : std::nullopt;
}

void SetCatHandler(CatHandler handler) {
  std::lock_guard<std::mutex> lock(cat_handler_mutex);
  cat_handler = handler;
}

std::optional<Tensor> TryCat(ITensorListRef tensors, int64_t dim) {
  CatHandler handler = nullptr;
  {
    std::lock_guard<std::mutex> lock(cat_handler_mutex);
    handler = cat_handler;
  }
  return handler != nullptr ? handler(tensors, dim) : std::nullopt;
}

void SetConvolutionHandler(ConvolutionHandler handler) {
  std::lock_guard<std::mutex> lock(convolution_handler_mutex);
  convolution_handler = handler;
}

std::optional<Tensor> TryConvolution(
    const Tensor& input,
    const Tensor& weight,
    const std::optional<Tensor>& bias,
    IntArrayRef stride,
    IntArrayRef padding,
    IntArrayRef dilation,
    bool transposed,
    IntArrayRef output_padding,
    int64_t groups) {
  ConvolutionHandler handler = nullptr;
  {
    std::lock_guard<std::mutex> lock(convolution_handler_mutex);
    handler = convolution_handler;
  }
  return handler != nullptr ? handler(
                                  input,
                                  weight,
                                  bias,
                                  stride,
                                  padding,
                                  dilation,
                                  transposed,
                                  output_padding,
                                  groups)
                            : std::nullopt;
}

void SetSdpaHandler(SdpaHandler handler) {
  std::lock_guard<std::mutex> lock(sdpa_handler_mutex);
  sdpa_handler = handler;
}

std::optional<Tensor> TrySdpa(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const std::optional<Tensor>& attn_mask,
    double dropout_p,
    bool is_causal,
    std::optional<double> scale,
    bool enable_gqa) {
  SdpaHandler handler = nullptr;
  {
    std::lock_guard<std::mutex> lock(sdpa_handler_mutex);
    handler = sdpa_handler;
  }
  return handler != nullptr ? handler(
                                  query,
                                  key,
                                  value,
                                  attn_mask,
                                  dropout_p,
                                  is_causal,
                                  scale,
                                  enable_gqa)
                            : std::nullopt;
}

} // namespace at::native::lggpu

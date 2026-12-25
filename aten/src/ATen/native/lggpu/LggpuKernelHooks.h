// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
#pragma once

#include <ATen/ATen.h>

#include <optional>
#include <tuple>

namespace at::native::lggpu {

// Optional device-image override for relu. The extension installs this handler
// when it loads; an empty handler means the ATen UMA implementation is used.
using DeviceReluHandler = std::optional<Tensor> (*)(const Tensor&);

TORCH_API void SetDeviceReluHandler(DeviceReluHandler handler);
TORCH_API std::optional<Tensor> TryDeviceRelu(const Tensor& self);

// Optional device-image override for add/mul/sub. Op ids match the LGGPU kernel
// table: 0 add, 1 mul, 3 sub.
using DeviceBinaryHandler = std::optional<Tensor> (*)(
    int op,
    const Tensor& self,
    const Tensor& other,
    const Scalar& alpha);

TORCH_API void SetDeviceBinaryHandler(DeviceBinaryHandler handler);
TORCH_API std::optional<Tensor> TryDeviceBinary(
    int op,
    const Tensor& self,
    const Tensor& other,
    const Scalar& alpha);

// Optional upsample override. When out is null the handler returns a new
// tensor; otherwise it fills and returns out.
using UpsampleNearest2dHandler = std::optional<Tensor> (*)(
    const Tensor& input,
    at::IntArrayRef output_size,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    Tensor* out);

TORCH_API void SetUpsampleNearest2dHandler(UpsampleNearest2dHandler handler);
TORCH_API std::optional<Tensor> TryUpsampleNearest2d(
    const Tensor& input,
    at::IntArrayRef output_size,
    std::optional<double> scales_h,
    std::optional<double> scales_w,
    Tensor* out);

using LayerNormHandler = std::optional<std::tuple<Tensor, Tensor, Tensor>> (*)(
    const Tensor& input,
    at::IntArrayRef normalized_shape,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    double eps);

TORCH_API void SetLayerNormHandler(LayerNormHandler handler);
TORCH_API std::optional<std::tuple<Tensor, Tensor, Tensor>> TryLayerNorm(
    const Tensor& input,
    at::IntArrayRef normalized_shape,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    double eps);

using GroupNormHandler = std::optional<std::tuple<Tensor, Tensor, Tensor>> (*)(
    const Tensor& input,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    int64_t N,
    int64_t C,
    int64_t HxW,
    int64_t group,
    double eps);

TORCH_API void SetGroupNormHandler(GroupNormHandler handler);
TORCH_API std::optional<std::tuple<Tensor, Tensor, Tensor>> TryGroupNorm(
    const Tensor& input,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    int64_t N,
    int64_t C,
    int64_t HxW,
    int64_t group,
    double eps);

using MmHandler =
    std::optional<Tensor> (*)(int op, const Tensor& self, const Tensor& mat2);

TORCH_API void SetMmHandler(MmHandler handler);
TORCH_API std::optional<Tensor> TryMm(
    int op,
    const Tensor& self,
    const Tensor& mat2);

using AddmmHandler = std::optional<Tensor> (*)(
    const Tensor& self,
    const Tensor& mat1,
    const Tensor& mat2,
    const Scalar& beta,
    const Scalar& alpha);

TORCH_API void SetAddmmHandler(AddmmHandler handler);
TORCH_API std::optional<Tensor> TryAddmm(
    const Tensor& self,
    const Tensor& mat1,
    const Tensor& mat2,
    const Scalar& beta,
    const Scalar& alpha);

using WeightInt8PackMmHandler = std::optional<Tensor> (*)(
    const Tensor& self,
    const Tensor& mat2,
    const Tensor& scales);

TORCH_API void SetWeightInt8PackMmHandler(WeightInt8PackMmHandler handler);
TORCH_API std::optional<Tensor> TryWeightInt8PackMm(
    const Tensor& self,
    const Tensor& mat2,
    const Tensor& scales);

using IndexSelectHandler = std::optional<Tensor> (*)(
    const Tensor& self,
    int64_t dim,
    const Tensor& index);

TORCH_API void SetIndexSelectHandler(IndexSelectHandler handler);
TORCH_API std::optional<Tensor> TryIndexSelect(
    const Tensor& self,
    int64_t dim,
    const Tensor& index);

using IndexCopyHandler = std::optional<Tensor> (*)(
    Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& source);

TORCH_API void SetIndexCopyHandler(IndexCopyHandler handler);
TORCH_API std::optional<Tensor> TryIndexCopy(
    Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& source);

using IndexAddInplaceHandler = std::optional<Tensor> (*)(
    Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& source,
    const Scalar& alpha);

TORCH_API void SetIndexAddInplaceHandler(IndexAddInplaceHandler handler);
TORCH_API std::optional<Tensor> TryIndexAddInplace(
    Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& source,
    const Scalar& alpha);

using IndexAddOutHandler = std::optional<Tensor> (*)(
    const Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& source,
    const Scalar& alpha,
    Tensor& out);

TORCH_API void SetIndexAddOutHandler(IndexAddOutHandler handler);
TORCH_API std::optional<Tensor> TryIndexAddOut(
    const Tensor& self,
    int64_t dim,
    const Tensor& index,
    const Tensor& source,
    const Scalar& alpha,
    Tensor& out);

using CatHandler =
    std::optional<Tensor> (*)(at::ITensorListRef tensors, int64_t dim);

TORCH_API void SetCatHandler(CatHandler handler);
TORCH_API std::optional<Tensor> TryCat(at::ITensorListRef tensors, int64_t dim);

using ConvolutionHandler = std::optional<Tensor> (*)(
    const Tensor& input,
    const Tensor& weight,
    const std::optional<Tensor>& bias,
    at::IntArrayRef stride,
    at::IntArrayRef padding,
    at::IntArrayRef dilation,
    bool transposed,
    at::IntArrayRef output_padding,
    int64_t groups);

TORCH_API void SetConvolutionHandler(ConvolutionHandler handler);
TORCH_API std::optional<Tensor> TryConvolution(
    const Tensor& input,
    const Tensor& weight,
    const std::optional<Tensor>& bias,
    at::IntArrayRef stride,
    at::IntArrayRef padding,
    at::IntArrayRef dilation,
    bool transposed,
    at::IntArrayRef output_padding,
    int64_t groups);

using SdpaHandler = std::optional<Tensor> (*)(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const std::optional<Tensor>& attn_mask,
    double dropout_p,
    bool is_causal,
    std::optional<double> scale,
    bool enable_gqa);

TORCH_API void SetSdpaHandler(SdpaHandler handler);
TORCH_API std::optional<Tensor> TrySdpa(
    const Tensor& query,
    const Tensor& key,
    const Tensor& value,
    const std::optional<Tensor>& attn_mask,
    double dropout_p,
    bool is_causal,
    std::optional<double> scale,
    bool enable_gqa);

} // namespace at::native::lggpu

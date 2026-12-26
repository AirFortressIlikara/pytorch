// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
//
// Host LSX helpers exposed through the ATen native namespace. Declarations stay
// visible to all callers; the implementations select the LSX path only when
// CPU_CAPABILITY_LSX is defined.
#ifndef ATEN_NATIVE_CPU_LOONGARCH_OPS_H
#define ATEN_NATIVE_CPU_LOONGARCH_OPS_H

#include <c10/macros/Export.h>

#include <cstdint>

namespace at::native {

// ----------------------------------------------------------------
// normalisation

// Row-wise RMS normalisation, y[r][j] = x[r][j] * inv * w[j] with
// inv = 1/sqrt(mean(x[r]^2) + eps).
TORCH_API void lsx_rms_norm_f32(
    const float* xp,
    const float* wp,
    float* yp,
    int64_t rows,
    int64_t d,
    double eps);

// Row-wise LayerNorm with weight and bias.
TORCH_API void lsx_layer_norm_f32(
    const float* xp,
    const float* wp,
    const float* bp,
    float* yp,
    int64_t rows,
    int64_t d,
    double eps);

// LayerNorm that also returns the per-row mean and reciprocal standard
// deviation, which is what the backward pass needs.
TORCH_API void lsx_native_layer_norm_f32(
    const float* xp,
    const float* wp,
    const float* bp,
    float* yp,
    float* mean_out,
    float* rstd_out,
    int64_t rows,
    int64_t d,
    double eps);

// GroupNorm over [N, C, HxW] with G groups, plus the per-(N, G) statistics.
TORCH_API void lsx_native_group_norm_f32(
    const float* xp,
    const float* wp,
    const float* bp,
    float* yp,
    float* mean_out,
    float* rstd_out,
    int64_t N,
    int64_t C,
    int64_t HxW,
    int64_t G,
    double eps);

TORCH_API void lasx_rms_norm_f32(
    const float* xp,
    const float* wp,
    float* yp,
    int64_t rows,
    int64_t d,
    double eps);

TORCH_API void lasx_layer_norm_f32(
    const float* xp,
    const float* wp,
    const float* bp,
    float* yp,
    int64_t rows,
    int64_t d,
    double eps);

TORCH_API void lasx_native_layer_norm_f32(
    const float* xp,
    const float* wp,
    const float* bp,
    float* yp,
    float* mean_out,
    float* rstd_out,
    int64_t rows,
    int64_t d,
    double eps);

TORCH_API void lasx_native_group_norm_f32(
    const float* xp,
    const float* wp,
    const float* bp,
    float* yp,
    float* mean_out,
    float* rstd_out,
    int64_t N,
    int64_t C,
    int64_t HxW,
    int64_t G,
    double eps);

// --------------------------------------------------------------- activations

// GELU in one shot; tanh_approx selects the tanh approximation over erf.
TORCH_API void lsx_gelu_f32(
    const float* xp,
    float* yp,
    int64_t n,
    int tanh_approx);

// The 13-way activation dispatcher (op index and three float parameters match
// the fused kernels' op table): contiguous and 2D-strided variants.
TORCH_API void lsx_act_f32(
    int op,
    float p0,
    float p1,
    float p2,
    const float* xp,
    float* yp,
    int64_t n);

TORCH_API void lsx_act_strided2d_f32(
    int op,
    float p0,
    float p1,
    float p2,
    const float* xp,
    float* yp,
    int64_t rows,
    int64_t cols,
    int64_t in_stride,
    int64_t out_stride);

TORCH_API void lsx_gelu_strided2d_f32(
    const float* xp,
    float* yp,
    int64_t rows,
    int64_t cols,
    int64_t row_stride,
    int tanh_approx);

TORCH_API void lsx_silu_f32(const float* xp, float* yp, int64_t n);

// SwiGLU over already-interleaved [n, 2] halves: y[i] = silu(g[i]) * u[i].
TORCH_API void lsx_swiglu_f32(
    const float* gp,
    const float* up,
    float* yp,
    int64_t n);

// SwiGLU where gate and up are interleaved along each row of [rows, 2*inter].
TORCH_API void lsx_swiglu_split_f32(
    const float* gu,
    float* yp,
    int64_t rows,
    int64_t inter);

TORCH_API void lasx_gelu_f32(
    const float* xp,
    float* yp,
    int64_t n,
    int tanh_approx);

TORCH_API void lasx_act_f32(
    int op,
    float p0,
    float p1,
    float p2,
    const float* xp,
    float* yp,
    int64_t n);

TORCH_API void lasx_act_strided2d_f32(
    int op,
    float p0,
    float p1,
    float p2,
    const float* xp,
    float* yp,
    int64_t rows,
    int64_t cols,
    int64_t in_stride,
    int64_t out_stride);

TORCH_API void lasx_gelu_strided2d_f32(
    const float* xp,
    float* yp,
    int64_t rows,
    int64_t cols,
    int64_t row_stride,
    int tanh_approx);

TORCH_API void lasx_silu_f32(const float* xp, float* yp, int64_t n);

TORCH_API void lasx_swiglu_f32(
    const float* gp,
    const float* up,
    float* yp,
    int64_t n);

TORCH_API void lasx_swiglu_split_f32(
    const float* gu,
    float* yp,
    int64_t rows,
    int64_t inter);

// ----------------------------------------------------------------- attention

// Rotary position embedding for q_rows queries against c_rows cos/sin rows.
TORCH_API void lsx_rope_f32(
    const float* qp,
    const float* cp,
    const float* sp,
    float* yp,
    int64_t q_rows,
    int64_t c_rows,
    int64_t d);

// Grouped-query attention with an fp32 KV cache; causal masks the tail.
TORCH_API void lsx_gqa_attention_f32(
    const float* q,
    const float* k,
    const float* v,
    float* out,
    int64_t B,
    int64_t Hq,
    int64_t Hkv,
    int64_t S,
    int64_t T,
    int64_t T_stride,
    int64_t D,
    float scale,
    int causal);

// The same attention with an fp16 KV cache (value promotion to fp32).
TORCH_API void lsx_gqa_attention_f16kv_f32(
    const float* q,
    const uint16_t* k,
    const uint16_t* v,
    float* out,
    int64_t B,
    int64_t Hq,
    int64_t Hkv,
    int64_t S,
    int64_t T,
    int64_t T_stride,
    int64_t D,
    float scale,
    int causal);

// Fused causal conv1d+silu, L2-normalized GatedDeltaNet recurrence, and gated
// RMSNorm (conv_state [B, conv_dim, K-1] and ssm_state [B, Hv, D, D] are
// updated in place).
TORCH_API void lsx_gated_delta_net_f32(
    const float* qkvz,
    const float* ba,
    const float* conv_w,
    const float* dt_bias,
    const float* ssm_a,
    const float* ssm_norm_w,
    float* conv_state,
    float* ssm_state,
    float* out,
    int64_t B,
    int64_t S,
    int64_t Hk,
    int64_t Hv,
    int64_t D,
    int64_t K,
    float eps);

TORCH_API void lasx_rope_f32(
    const float* qp,
    const float* cp,
    const float* sp,
    float* yp,
    int64_t q_rows,
    int64_t c_rows,
    int64_t d);

TORCH_API void lasx_gqa_attention_f32(
    const float* q,
    const float* k,
    const float* v,
    float* out,
    int64_t B,
    int64_t Hq,
    int64_t Hkv,
    int64_t S,
    int64_t T,
    int64_t T_stride,
    int64_t D,
    float scale,
    int causal);

TORCH_API void lasx_gqa_attention_f16kv_f32(
    const float* q,
    const uint16_t* k,
    const uint16_t* v,
    float* out,
    int64_t B,
    int64_t Hq,
    int64_t Hkv,
    int64_t S,
    int64_t T,
    int64_t T_stride,
    int64_t D,
    float scale,
    int causal);

TORCH_API void lasx_gated_delta_net_f32(
    const float* qkvz,
    const float* ba,
    const float* conv_w,
    const float* dt_bias,
    const float* ssm_a,
    const float* ssm_norm_w,
    float* conv_state,
    float* ssm_state,
    float* out,
    int64_t B,
    int64_t S,
    int64_t Hk,
    int64_t Hv,
    int64_t D,
    int64_t K,
    float eps);

// ------------------------------------------------------------ elementwise ops

// Binary op table shared with the backend (add/sub/mul/... by index).
TORCH_API void lsx_ew_f32(
    int op,
    const float* a,
    const float* b,
    float* o,
    int64_t n);

// Same op table with numpy-style broadcast over [outer, mid, inner].
TORCH_API void lsx_ew_broadcast_f32(
    int op,
    const float* a,
    const float* b,
    float* o,
    int64_t outer,
    int64_t mid,
    int64_t inner);

// Same op table (plus op=4 div) with a scalar operand; `a` and `o` may alias.
TORCH_API void lsx_ew_scalar_f32(
    int op,
    const float* a,
    float b,
    float* o,
    int64_t n);

// Contiguous/strided [B, 1, K] @ [B, K, N] OpenMP+LSX batched GEMV.
TORCH_API void lsx_bmm_m1_f32(
    int64_t B,
    int64_t K,
    int64_t N,
    const float* a,
    int64_t a_sb,
    int64_t a_sk,
    const float* b,
    int64_t b_sb,
    int64_t b_sk,
    int64_t b_sn,
    float* out,
    int64_t o_sb,
    int64_t o_sn);

// Same op table over two 2D inputs with independent row strides.
TORCH_API void lsx_ew_strided2d_f32(
    int op,
    const float* a,
    const float* b,
    float* o,
    int64_t rows,
    int64_t cols,
    int64_t stride_a,
    int64_t stride_b);

TORCH_API void lsx_transpose_f32(
    const float* src,
    float* dst,
    int64_t rows,
    int64_t cols);

TORCH_API void lsx_upsample_nearest2d_f32(
    const float* src,
    float* dst,
    int64_t N,
    int64_t C,
    int64_t IH,
    int64_t IW,
    int64_t OH,
    int64_t OW);

TORCH_API void lasx_upsample_nearest2d_f32(
    const float* src,
    float* dst,
    int64_t N,
    int64_t C,
    int64_t IH,
    int64_t IW,
    int64_t OH,
    int64_t OW);

TORCH_API void lasx_ew_f32(
    int op,
    const float* a,
    const float* b,
    float* o,
    int64_t n);

TORCH_API void lasx_ew_broadcast_f32(
    int op,
    const float* a,
    const float* b,
    float* o,
    int64_t outer,
    int64_t mid,
    int64_t inner);

TORCH_API void lasx_ew_scalar_f32(
    int op,
    const float* a,
    float b,
    float* o,
    int64_t n);

TORCH_API void lasx_bmm_m1_f32(
    int64_t B,
    int64_t K,
    int64_t N,
    const float* a,
    int64_t a_sb,
    int64_t a_sk,
    const float* b,
    int64_t b_sb,
    int64_t b_sk,
    int64_t b_sn,
    float* out,
    int64_t o_sb,
    int64_t o_sn);

TORCH_API void lasx_ew_strided2d_f32(
    int op,
    const float* a,
    const float* b,
    float* o,
    int64_t rows,
    int64_t cols,
    int64_t stride_a,
    int64_t stride_b);

TORCH_API void lasx_transpose_f32(
    const float* src,
    float* dst,
    int64_t rows,
    int64_t cols);

TORCH_API float lasx_sum_f32(const float* x, int64_t n);

TORCH_API void lasx_add_inplace_f32(float* dst, const float* src, int64_t n);

TORCH_API void lasx_add_bias_rows_strided_inplace_f32(
    float* out,
    int64_t out_stride,
    const float* bias,
    int64_t m,
    int64_t n);

// Full sum of the buffer. Used as the int8 GEMV's activation-scale probe,
// which is why it is a plain float return instead of an out pointer.
TORCH_API float lsx_sum_f32(const float* x, int64_t n);

// In-place vector addition: dst[i] += src[i] (non-aliasing dst/src).
TORCH_API void lsx_add_inplace_f32(float* dst, const float* src, int64_t n);

// In-place row-broadcast bias addition: out[r * out_stride + c] += bias[c].
TORCH_API void lsx_add_bias_rows_strided_inplace_f32(
    float* out,
    int64_t out_stride,
    const float* bias,
    int64_t m,
    int64_t n);

// -------------------------------------------------------------- host linear
// ops

// w4a32 matrix multiply: x[m,k] times int4 weights, dequantised per row with
// group_size scaling.
TORCH_API void lasx_w4a32_mm_f32(
    const float* xp,
    const uint8_t* wp,
    const float* sp,
    float* yp,
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t group_size);

TORCH_API void lasx_w4a32_dx_f32(
    const float* dy,
    const uint8_t* wp,
    const float* sp,
    float* dx,
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t group_size);

TORCH_API void lasx_w8a32_dx_f32(
    const float* dy,
    const int8_t* wp,
    const float* sp,
    float* dx,
    int64_t m,
    int64_t n,
    int64_t k);

TORCH_API void lsx_w4a32_mm_f32(
    const float* xp,
    const uint8_t* wp,
    const float* sp,
    float* yp,
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t group_size);

TORCH_API void lsx_w8a32_mm_f32(
    const float* xp,
    const int8_t* wp,
    const float* sp,
    float* yp,
    int64_t m,
    int64_t n,
    int64_t k);

TORCH_API void lasx_w8a32_mm_f32(
    const float* xp,
    const int8_t* wp,
    const float* sp,
    float* yp,
    int64_t m,
    int64_t n,
    int64_t k);

TORCH_API void lsx_int8_mm_i32(
    bool is_uint8,
    int64_t m,
    int64_t n,
    int64_t k,
    const void* a,
    int64_t lda_0,
    int64_t lda_1,
    const int8_t* b,
    int64_t ldb_0,
    int64_t ldb_1,
    int32_t* c,
    int64_t ldc);

TORCH_API void lasx_int8_mm_i32(
    bool is_uint8,
    int64_t m,
    int64_t n,
    int64_t k,
    const void* a,
    int64_t lda_0,
    int64_t lda_1,
    const int8_t* b,
    int64_t ldb_0,
    int64_t ldb_1,
    int32_t* c,
    int64_t ldc);

// Data gradients of the two quantised linears above.
TORCH_API void lsx_w4a32_dx_f32(
    const float* dy,
    const uint8_t* wp,
    const float* sp,
    float* dx,
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t group_size);

TORCH_API void lsx_w8a32_dx_f32(
    const float* dy,
    const int8_t* wp,
    const float* sp,
    float* dx,
    int64_t m,
    int64_t n,
    int64_t k);

// -------------------------------------------------------- convolution / layout

TORCH_API void lsx_im2col_2d_f32(
    const float* in,
    float* col,
    int64_t ic,
    int64_t H,
    int64_t W,
    int64_t kh,
    int64_t kw,
    int64_t sh,
    int64_t sw,
    int64_t ph,
    int64_t pw,
    int64_t oh,
    int64_t ow,
    int64_t row_start,
    int64_t row_count);

TORCH_API void lsx_im2col_1d_f32(
    const float* in,
    float* col,
    int64_t ic,
    int64_t L,
    int64_t kl,
    int64_t sl,
    int64_t pl,
    int64_t ol,
    int64_t row_start,
    int64_t row_count);

TORCH_API void lsx_im2col_2d_dil_f32(
    const float* in,
    float* col,
    int64_t ic,
    int64_t H,
    int64_t W,
    int64_t kh,
    int64_t kw,
    int64_t sh,
    int64_t sw,
    int64_t ph,
    int64_t pw,
    int64_t dh,
    int64_t dw,
    int64_t oh,
    int64_t ow,
    int64_t row_start,
    int64_t row_count);

TORCH_API void lsx_im2col_1d_dil_f32(
    const float* in,
    float* col,
    int64_t ic,
    int64_t L,
    int64_t kl,
    int64_t sl,
    int64_t pl,
    int64_t dl,
    int64_t ol,
    int64_t row_start,
    int64_t row_count);

TORCH_API void lsx_col2im_1d_f32(
    const float* col,
    const float* bias,
    float* out,
    int64_t oc,
    int64_t ol,
    int64_t il,
    int64_t kl,
    int64_t sl,
    int64_t pl,
    int64_t dl,
    int64_t row_start,
    int64_t row_count,
    int init_out);

TORCH_API void lsx_col2im_2d_f32(
    const float* col,
    const float* bias,
    float* out,
    int64_t oc,
    int64_t oh,
    int64_t ow,
    int64_t ih,
    int64_t iw,
    int64_t kh,
    int64_t kw,
    int64_t sh,
    int64_t sw,
    int64_t ph,
    int64_t pw,
    int64_t dh,
    int64_t dw,
    int64_t row_start,
    int64_t row_count,
    int init_out);

// Depthwise convolution; mult is the channel multiplier and every stride,
// pad and dilation is explicit (no -1 sentinels).
TORCH_API void lsx_depthwise_conv2d_f32(
    const float* in,
    const float* w,
    const float* bias,
    float* out,
    int64_t N,
    int64_t IC,
    int64_t mult,
    int64_t H,
    int64_t W,
    int64_t KH,
    int64_t KW,
    int64_t sh,
    int64_t sw,
    int64_t ph,
    int64_t pw,
    int64_t dh,
    int64_t dw,
    int64_t OH,
    int64_t OW);

TORCH_API void lsx_depthwise_conv1d_f32(
    const float* in,
    const float* w,
    const float* bias,
    float* out,
    int64_t N,
    int64_t IC,
    int64_t mult,
    int64_t L,
    int64_t KL,
    int64_t sl,
    int64_t pl,
    int64_t dl,
    int64_t OL);

// Generic NCHW convolution (no groups: the grouped cases are routed through
// the im2col/col2im pair by the caller).
TORCH_API void lsx_conv2d_f32(
    const float* in,
    const float* w,
    const float* bias,
    float* out,
    int64_t N,
    int64_t IC,
    int64_t OC,
    int64_t H,
    int64_t W,
    int64_t KH,
    int64_t KW,
    int64_t sh,
    int64_t sw,
    int64_t ph,
    int64_t pw,
    int64_t dh,
    int64_t dw,
    int64_t OH,
    int64_t OW);

TORCH_API void lasx_im2col_2d_f32(
    const float* in,
    float* col,
    int64_t ic,
    int64_t H,
    int64_t W,
    int64_t kh,
    int64_t kw,
    int64_t sh,
    int64_t sw,
    int64_t ph,
    int64_t pw,
    int64_t oh,
    int64_t ow,
    int64_t row_start,
    int64_t row_count);

TORCH_API void lasx_im2col_1d_f32(
    const float* in,
    float* col,
    int64_t ic,
    int64_t L,
    int64_t kl,
    int64_t sl,
    int64_t pl,
    int64_t ol,
    int64_t row_start,
    int64_t row_count);

TORCH_API void lasx_im2col_2d_dil_f32(
    const float* in,
    float* col,
    int64_t ic,
    int64_t H,
    int64_t W,
    int64_t kh,
    int64_t kw,
    int64_t sh,
    int64_t sw,
    int64_t ph,
    int64_t pw,
    int64_t dh,
    int64_t dw,
    int64_t oh,
    int64_t ow,
    int64_t row_start,
    int64_t row_count);

TORCH_API void lasx_im2col_1d_dil_f32(
    const float* in,
    float* col,
    int64_t ic,
    int64_t L,
    int64_t kl,
    int64_t sl,
    int64_t pl,
    int64_t dl,
    int64_t ol,
    int64_t row_start,
    int64_t row_count);

TORCH_API void lasx_col2im_1d_f32(
    const float* col,
    const float* bias,
    float* out,
    int64_t oc,
    int64_t ol,
    int64_t il,
    int64_t kl,
    int64_t sl,
    int64_t pl,
    int64_t dl,
    int64_t row_start,
    int64_t row_count,
    int init_out);

TORCH_API void lasx_col2im_2d_f32(
    const float* col,
    const float* bias,
    float* out,
    int64_t oc,
    int64_t oh,
    int64_t ow,
    int64_t ih,
    int64_t iw,
    int64_t kh,
    int64_t kw,
    int64_t sh,
    int64_t sw,
    int64_t ph,
    int64_t pw,
    int64_t dh,
    int64_t dw,
    int64_t row_start,
    int64_t row_count,
    int init_out);

TORCH_API void lasx_depthwise_conv2d_f32(
    const float* in,
    const float* w,
    const float* bias,
    float* out,
    int64_t N,
    int64_t IC,
    int64_t mult,
    int64_t H,
    int64_t W,
    int64_t KH,
    int64_t KW,
    int64_t sh,
    int64_t sw,
    int64_t ph,
    int64_t pw,
    int64_t dh,
    int64_t dw,
    int64_t OH,
    int64_t OW);

TORCH_API void lasx_depthwise_conv1d_f32(
    const float* in,
    const float* w,
    const float* bias,
    float* out,
    int64_t N,
    int64_t IC,
    int64_t mult,
    int64_t L,
    int64_t KL,
    int64_t sl,
    int64_t pl,
    int64_t dl,
    int64_t OL);

TORCH_API void lasx_conv2d_f32(
    const float* in,
    const float* w,
    const float* bias,
    float* out,
    int64_t N,
    int64_t IC,
    int64_t OC,
    int64_t H,
    int64_t W,
    int64_t KH,
    int64_t KW,
    int64_t sh,
    int64_t sw,
    int64_t ph,
    int64_t pw,
    int64_t dh,
    int64_t dw,
    int64_t OH,
    int64_t OW);

} // namespace at::native

#endif // ATEN_NATIVE_CPU_LOONGARCH_OPS_H

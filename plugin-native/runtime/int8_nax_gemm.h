#ifndef METALJAX_PLUGIN_NATIVE_RUNTIME_INT8_NAX_GEMM_H_
#define METALJAX_PLUGIN_NATIVE_RUNTIME_INT8_NAX_GEMM_H_

#include <optional>

#include "mlx/mlx.h"

namespace metaljax {

// Strictly opt-in research spike flag (default OFF / METALJAX_INT8_LINEAR=0).
bool Int8LinearEnabled();

// Returns true when Metal 4 / MPP INT8 NAX GEMM is available on the current GPU
// (delegates to Metal4NaxAvailable()).
bool Int8NaxSupported();

struct QuantizedWeightInt8 {
  // [N, K] int8 when transposed == true (preferred NT layout with contiguous K),
  // or [K, N] int8 when transposed == false.
  mlx::core::array w_q;
  // Per-output-channel symmetric scales [N] float32: max(|w[:, n]|) / 127.0f.
  mlx::core::array w_scale;
  bool transposed = true;
};

struct QuantizedActInt8 {
  // [M, K] int8 quantized activations (symmetric, clamped to [-127, 127]).
  mlx::core::array x_q;
  // Per-row symmetric scales [M] float32: max(|x[m, :]|) / 127.0f.
  mlx::core::array x_scale;
};

// Offline/cached per-output-channel symmetric INT8 weight quantization.
// Input w: [K, N] (bf16, fp16, or f32).
// If transpose_for_nt == true (default), stores w_q as [N, K] so Int8NaxGemm
// executes with transpose_right=true and contiguous K rows.
QuantizedWeightInt8 QuantizeWeightsPerChannelInt8(
    const mlx::core::array& w, bool transpose_for_nt = true);

// Fast per-row dynamic symmetric INT8 activation quantization using vectorized
// bf16x4 / f16x4 / float4 simdgroup reductions (single-pass in registers for
// K in {64, 128, 256, 384, 512}).
// Input x: [M, K] (bf16, fp16, or f32).
QuantizedActInt8 QuantizeActPerRowInt8(const mlx::core::array& x);

// Metal 4 MPP INT8 x INT8 -> INT32 GEMM with fused dequantization epilogue:
//   out[m, n] = bf16(optional_relu(float(acc[m, n]) * x_scale[m] * w_scale[n] + bias[n]))
// Inputs:
//   x_q:         [M, K] int8
//   x_scale:     [M] float32
//   w_q:         [N, K] int8 if w_transposed == true, else [K, N] int8
//   w_scale:     [N] float32
//   bias_bf16:   optional [N] bias (cast to bfloat16 if needed)
// Returns:       [M, N] bfloat16
// Supports tile selection via METALJAX_INT8_TILE=auto|dyn_64x64|dyn_64x32|
// dyn_128x64|k64_64x64|k32_64x64|k64_128x64.
mlx::core::array Int8NaxGemm(
    const mlx::core::array& x_q,
    const mlx::core::array& x_scale,
    const mlx::core::array& w_q,
    const mlx::core::array& w_scale,
    const std::optional<mlx::core::array>& bias_bf16 = std::nullopt,
    bool apply_relu = false,
    bool w_transposed = true);

// Hot path for frozen weights: quantizes x dynamically per row and invokes
// Int8NaxGemm with cached w_quant.
mlx::core::array Int8NaxLinearPreQuant(
    const mlx::core::array& x_bf16,
    const QuantizedWeightInt8& w_quant,
    const std::optional<mlx::core::array>& bias_bf16 = std::nullopt,
    bool apply_relu = false);

// High-level convenience entrypoint: quantizes x per row and w per output
// channel (transposed NT) on the fly, then executes Int8NaxGemm.
mlx::core::array Int8NaxLinear(
    const mlx::core::array& x_bf16,
    const mlx::core::array& w_bf16,
    const std::optional<mlx::core::array>& bias_bf16 = std::nullopt,
    bool apply_relu = false);

// Rank-polymorphic pre-quantized linear for frozen weights:
//   x: [..., K] (bf16/fp16/f32), w_i8: [N, K] int8, w_scale: [N] fp32,
//   bias: optional [N] (bf16/fp16/f32). Returns [..., N] bfloat16.
mlx::core::array Int8NaxLinearPreQuantNd(
    const mlx::core::array& x,
    const mlx::core::array& w_i8,
    const mlx::core::array& w_scale,
    const std::optional<mlx::core::array>& bias = std::nullopt,
    bool apply_relu = false);

// Rank-polymorphic INT8-input linear (zero activation quantization pass;
// chains directly after fused LayerNorm+quant):
//   x_i8: [..., K] int8, x_scale: [...] fp32, w_i8: [N, K] int8,
//   w_scale: [N] fp32, bias: optional [N] (bf16/fp16/f32).
//   Returns [..., N] bfloat16.
mlx::core::array Int8NaxGemmNd(
    const mlx::core::array& x_i8,
    const mlx::core::array& x_scale,
    const mlx::core::array& w_i8,
    const mlx::core::array& w_scale,
    const std::optional<mlx::core::array>& bias = std::nullopt,
    bool apply_relu = false,
    bool w_transposed = true);

// Native batched W8A8 INT8 NAX GEMM (3D grid.z = B):
//   a: [B, M, K] (or [B, K, M] if trans_a),
//   b: [B, K, N] (or [B, N, K] if trans_b).
// Quantizes A and B dynamically along the reduction axis (keeping scales
// outside the reduction dimension) and runs a single 3D-grid MPP i8xi8->i32
// GEMM with fused scale dequantization to [B, M, N] bfloat16.
mlx::core::array Int8NaxBmm(
    const mlx::core::array& a,
    const mlx::core::array& b,
    bool trans_a = false,
    bool trans_b = false);

// Raw Metal 4 MPP matmul2d<int8_t, int8_t -> int32_t> benchmark entrypoint
// with zero dequantization or bias epilogue.
// Inputs:
//   a_i8: [M, K] int8
//   b_i8: [N, K] int8 if trans_b == true, else [K, N] int8
// Returns: [M, N] int32
mlx::core::array Int8NaxMatmulRaw(
    const mlx::core::array& a_i8,
    const mlx::core::array& b_i8,
    bool trans_b = false);

}  // namespace metaljax

#endif  // METALJAX_PLUGIN_NATIVE_RUNTIME_INT8_NAX_GEMM_H_

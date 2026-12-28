#pragma once

#include <vector>

#include "mlx/mlx.h"

namespace metaljax {

// Runtime availability probe for native Metal Flash IPA
// (advertises kCapFbc10FlashIpa = 0x10000 in metaljax_fbc_kernels_abi).
// Stubbed false in M3-ABI base until M3-3 lands.
bool FlashIpaAvailable();

// Native Metal Flash Invariant Point Attention forward pass (IEEE-FP32 math,
// MLX_ENABLE_TF32=0).
// inputs (10 arrays, supporting [N,...] or [B,N,...]):
//   q_scalar, k_scalar, v_scalar, q_point, k_point, v_point,
//   pair_act (bf16 or fp32), pair_bias, mask_2d, point_weights
// Returns (4 arrays, all fp32): {out_scalar, out_point, out_pair, lse}.
std::vector<mlx::core::array> FlashIpaForward(
    const std::vector<mlx::core::array>& inputs,
    int num_heads,
    int c_scalar,
    int num_qk_points,
    int num_v_points,
    float w_c,
    float w_l);

// Native Metal Flash Invariant Point Attention backward pass (IEEE-FP32 math).
// inputs (14 arrays):
//   d_out_scalar, d_out_point, d_out_pair,
//   q_scalar, k_scalar, v_scalar, q_point, k_point, v_point,
//   pair_act, pair_bias, mask_2d, point_weights, lse
// Returns (9 arrays, matching exact input dtypes):
//   {d_q_scalar, d_k_scalar, d_v_scalar, d_q_point, d_k_point, d_v_point,
//    d_pair_act, d_pair_bias, d_point_weights}.
std::vector<mlx::core::array> FlashIpaBackward(
    const std::vector<mlx::core::array>& inputs,
    int num_heads,
    int c_scalar,
    int num_qk_points,
    int num_v_points,
    float w_c,
    float w_l);

// Runtime availability probe for raw-BF16 Flash IPA with fused IEEE-FP32
// pair_layer_norm (advertises kCapFbc11FlashIpaFusedLn = 0x100000 in
// metaljax_fbc_kernels_abi). Stubbed false in M4-ABI base until M4-4 lands.
bool FlashIpaFusedLnAvailable();

// Native Metal Flash IPA forward pass reading raw BF16 pair activations and
// fusing IEEE-FP32 pair_layer_norm stats/affine inside the kernel.
// inputs (14 arrays, supporting [N,...] or [B,N,...]):
//   (0) q_scalar, (1) k_scalar, (2) v_scalar,
//   (3) q_point, (4) k_point, (5) v_point,
//   (6) raw_pair_bf16, (7) pair_ln_mean, (8) pair_ln_rstd,
//   (9) pair_ln_scale, (10) pair_ln_offset,
//   (11) pair_bias, (12) mask_2d, (13) point_weights
// Returns (4 arrays, all fp32): {out_scalar, out_point, out_pair, lse}.
std::vector<mlx::core::array> FlashIpaFusedLnForward(
    const std::vector<mlx::core::array>& inputs,
    int num_heads,
    int c_scalar,
    int num_qk_points,
    int num_v_points,
    float w_c,
    float w_l);

// Native Metal Flash IPA backward pass with fused IEEE-FP32 pair_layer_norm.
// inputs (18 arrays):
//   (0) d_out_scalar, (1) d_out_point, (2) d_out_pair,
//   (3) q_scalar, (4) k_scalar, (5) v_scalar,
//   (6) q_point, (7) k_point, (8) v_point,
//   (9) raw_pair_bf16, (10) pair_ln_mean, (11) pair_ln_rstd,
//   (12) pair_ln_scale, (13) pair_ln_offset,
//   (14) pair_bias, (15) mask_2d, (16) point_weights, (17) lse
// Returns (11 arrays, matching exact input dtypes):
//   {d_q_scalar, d_k_scalar, d_v_scalar, d_q_point, d_k_point, d_v_point,
//    d_raw_pair_bf16, d_pair_ln_scale, d_pair_ln_offset, d_pair_bias,
//    d_point_weights}.
// d_pair_ln_scale and d_pair_ln_offset are FP32 [C_z] or [B, C_z] matching
// input pair_ln_scale and pair_ln_offset.
std::vector<mlx::core::array> FlashIpaFusedLnBackward(
    const std::vector<mlx::core::array>& inputs,
    int num_heads,
    int c_scalar,
    int num_qk_points,
    int num_v_points,
    float w_c,
    float w_l);

// Runtime availability probe for fused IEEE-FP32 pair_layer_norm stats +
// attention_2d bias projection (advertises kCapFbc12IpaPairLnBias = 0x400000
// in metaljax_fbc_kernels_abi). Stubbed false at M5-ABI base until M5-4 lands.
bool FlashIpaPairLnBiasAvailable();

// Exact IEEE-FP32 pair_layer_norm (mean, rstd) + Linear(bias_2d) forward pass.
// Computes:
//   mean, rstd = exact_fp32_ln_stats(raw_pair_bf16, eps)  ([..., N, N, 1] f32)
//   y = (raw_pair_f32 - mean) * rstd * scale + offset
//   bias_2d = y @ w_bias + b_bias                         ([..., N, N, H] f32)
// inputs (5 arrays, supporting [N, N, C_z] or [B, N, N, C_z]):
//   (0) raw_pair_bf16  [..., N, N, C_z] bf16
//   (1) scale          [C_z] or [B, C_z] f32
//   (2) offset         [C_z] or [B, C_z] f32
//   (3) w_bias         [C_z, H] or [B, C_z, H] f32
//   (4) b_bias         [H] or [B, H] f32
// Returns (3 arrays, all f32):
//   {mean [..., N, N, 1], rstd [..., N, N, 1], bias_2d [..., N, N, H]}.
std::vector<mlx::core::array> FlashIpaPairLnBiasForward(
    const std::vector<mlx::core::array>& inputs,
    float eps = 1e-5f);

// Exact IEEE-FP32 pair_layer_norm + Linear(bias_2d) backward pass.
// `mean` and `rstd` are stop-gradient outputs in folding_multimer.py /
// folding.py (no d_mean / d_rstd inputs); `d_raw_pair_bf16` includes the full
// LayerNorm backward gradient through mean and rstd. `b_bias` is not needed
// for backward; `offset` is required for d_w_bias.
// inputs (7 arrays):
//   (0) raw_pair_bf16  [..., N, N, C_z] bf16
//   (1) scale          [C_z] or [B, C_z] f32
//   (2) offset         [C_z] or [B, C_z] f32
//   (3) w_bias         [C_z, H] or [B, C_z, H] f32
//   (4) mean           [..., N, N, 1] f32
//   (5) rstd           [..., N, N, 1] f32
//   (6) d_bias_2d      [..., N, N, H] f32
// Returns (5 arrays, matching input shapes/dtypes; d_b_bias matches b_bias):
//   {d_raw_pair_bf16, d_scale, d_offset, d_w_bias, d_b_bias}.
std::vector<mlx::core::array> FlashIpaPairLnBiasBackward(
    const std::vector<mlx::core::array>& inputs,
    float eps = 1e-5f);

}  // namespace metaljax

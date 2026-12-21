#ifndef METALJAX_EVO_POST_OP_H_
#define METALJAX_EVO_POST_OP_H_

#include <cstdint>
#include <vector>

#include "mlx/mlx.h"

namespace metaljax {

// Fused Evoformer post-op kernels (portable Apple Silicon Metal MSL, bf16/f32
// activations and bf16/f32 channel parameters; supports arbitrary rank >= 1,
// including [N1, N2, C] and T-batched [T, N1, N2, C]).
//
// Dropout broadcast modes (matching AF2 modules.py apply_dropout on [..., N1, N2, C]):
//   bcast_mode == 0: elementwise mask [B, N1, N2, C]
//   bcast_mode == 1: broadcast along axis -2 (mask [B, N1, 1, C], AF2 broadcast_dim=1 / per_column)
//   bcast_mode == 2: broadcast along axis -3 (mask [B, 1, N2, C], AF2 broadcast_dim=0 / per_row)
//
// rng_key: uint32 with shape [2] (shared across leading batch B) or [B, 2]
// (independent per batch slot b, with per-slot local mask counter).
// Inline Threefry2x32-20 matches threefry.cc; drop_rate <= 0.0f skips Threefry completely.

// Forward: y = residual + apply_drop(x + (has_bias ? bias : 0))
// xs = {residual [..., C], x [..., C], bias [C] (ignored if !has_bias),
//       rng_key [2] or [B, 2] uint32, optional drop_rate [1] f32}
// Returns: {y [..., C]}
std::vector<mlx::core::array> FusedDropResAddForward(
    const std::vector<mlx::core::array>& xs,
    float drop_rate,
    int bcast_mode,
    bool has_bias);

// Backward: dx = dy * drop_scale (replays exact inline Threefry2x32-20 mask)
// xs = {dy [..., C], rng_key [2] or [B, 2] uint32, optional drop_rate [1] f32}
// Returns: {dx [..., C]}
std::vector<mlx::core::array> FusedDropResAddBackward(
    const std::vector<mlx::core::array>& xs,
    float drop_rate,
    int bcast_mode);

// Forward:
//   g = sigmoid(gate + (has_gate_bias ? gate_bias : 0))
//   h = (x + (has_bias ? bias : 0)) * g
//   y = residual + apply_drop(h)
// xs = {residual [..., C], x [..., C], bias [C], gate [..., C], gate_bias [C],
//       rng_key [2] or [B, 2] uint32, optional drop_rate [1] f32}
// Returns: {y [..., C]}
std::vector<mlx::core::array> FusedGateDropResAddForward(
    const std::vector<mlx::core::array>& xs,
    float drop_rate,
    int bcast_mode,
    bool has_bias,
    bool has_gate_bias = true);

// Backward:
//   dh = dy * drop_scale
//   g = sigmoid(gate + (has_gate_bias ? gate_bias : 0))
//   dx = dh * g
//   dgate = dh * (x + (has_bias ? bias : 0)) * g * (1 - g)
// xs = {dy [..., C], x [..., C], bias [C], gate [..., C], gate_bias [C],
//       rng_key [2] or [B, 2] uint32, optional drop_rate [1] f32}
// Returns: {dx [..., C], dgate [..., C]}
std::vector<mlx::core::array> FusedGateDropResAddBackward(
    const std::vector<mlx::core::array>& xs,
    float drop_rate,
    int bcast_mode,
    bool has_bias,
    bool has_gate_bias = true);

// Fused residual add + Haiku two-pass FP32 LayerNorm forward:
//   res_out = residual + delta
//   ln_out = haiku_ln(res_out, gamma, beta, eps)
// xs = {residual [..., C], delta [..., C], gamma [C], beta [C], optional eps [1] f32}
// Returns: {res_out [..., C], ln_out [..., C]}
std::vector<mlx::core::array> FusedResLnForward(
    const std::vector<mlx::core::array>& xs,
    float eps = 1e-5f);

// Fused residual add + Haiku LayerNorm backward (frozen-weight d_in only):
//   d_in = d_res_out + haiku_ln_bwd_dx(d_ln_out, res_out, gamma, eps)
// xs = {d_res_out [..., C], d_ln_out [..., C], res_out [..., C], gamma [C], optional eps [1] f32}
// Returns: {d_in [..., C]}
std::vector<mlx::core::array> FusedResLnBackward(
    const std::vector<mlx::core::array>& xs,
    float eps = 1e-5f);

// Fused Haiku two-pass FP32 LayerNorm + symmetric per-row INT8 quantization:
//   y = haiku_ln(x, gamma, beta, eps)
//   amax = max(|y_i|), row_bad = any(!isfinite(y_i)) || !isfinite(mean) || !isfinite(rstd)
//   scale = row_bad ? NAN : ((amax > 0) ? (amax / 127.0f) : 1.0f)
//   x_i8 = row_bad ? 0 : int8(rint(clamp(y_i / scale, -127.0f, 127.0f)))
//   invalid_flag = uint32[1](any(isnan(row_scale)))
// xs = {x [..., C], gamma [C], beta [C], optional eps [1] f32}
// Returns: {x_i8 [..., C] int8, row_scale [...] fp32, invalid_flag [1] uint32}
std::vector<mlx::core::array> HaikuLnQuantI8Forward(
    const std::vector<mlx::core::array>& xs,
    float eps = 1e-5f);

// Fused dropout + optional bias + residual add + Haiku two-pass FP32 LayerNorm (fbc7.2.2):
//   res_out = round_to_act_dtype(residual + apply_drop(x + (has_bias ? bias : 0)))
//   ln_out  = haiku_ln(float(res_out), gamma, beta, eps)
// xs = {residual [..., C], x [..., C], bias [C] (ignored if !has_bias),
//       gamma [C], beta [C], rng_key [2] or [B, 2] uint32,
//       drop_rate [1] f32, eps [1] f32}
// Returns: {res_out [..., C], ln_out [..., C]}
std::vector<mlx::core::array> FusedDropResAddLnForward(
    const std::vector<mlx::core::array>& xs,
    int bcast_mode,
    bool has_bias);

// Backward:
//   d_total    = d_res_out + haiku_ln_bwd_dx(d_ln_out, res_out, gamma, eps)
//   d_residual = Ta(d_total)
//   dx         = Ta(d_total * drop_scale)
// xs = {d_res_out [..., C], d_ln_out [..., C], res_out [..., C], gamma [C],
//       rng_key [2] or [B, 2] uint32, drop_rate [1] f32, eps [1] f32}
// Returns: {d_residual [..., C], dx [..., C]}
std::vector<mlx::core::array> FusedDropResAddLnBackward(
    const std::vector<mlx::core::array>& xs,
    int bcast_mode);

// Fused gate + optional biases + dropout + residual add + Haiku two-pass FP32 LayerNorm:
//   g       = sigmoid(gate + (has_gate_bias ? gate_bias : 0))
//   h       = (x + (has_bias ? bias : 0)) * g
//   res_out = round_to_act_dtype(residual + apply_drop(h))
//   ln_out  = haiku_ln(float(res_out), gamma, beta, eps)
// xs = {residual [..., C], x [..., C], bias [C], gate [..., C], gate_bias [C],
//       gamma [C], beta [C], rng_key [2] or [B, 2] uint32,
//       drop_rate [1] f32, eps [1] f32}
// Returns: {res_out [..., C], ln_out [..., C]}
std::vector<mlx::core::array> FusedGateDropResAddLnForward(
    const std::vector<mlx::core::array>& xs,
    int bcast_mode,
    bool has_bias,
    bool has_gate_bias = true);

// Backward:
//   d_total    = d_res_out + haiku_ln_bwd_dx(d_ln_out, res_out, gamma, eps)
//   d_residual = Ta(d_total)
//   dh         = d_total * drop_scale
//   g          = sigmoid(gate + (has_gate_bias ? gate_bias : 0))
//   dx         = Ta(dh * g)
//   dgate      = Ta(dh * (x + (has_bias ? bias : 0)) * g * (1 - g))
// xs = {d_res_out [..., C], d_ln_out [..., C], res_out [..., C], x [..., C],
//       bias [C], gate [..., C], gate_bias [C], gamma [C],
//       rng_key [2] or [B, 2] uint32, drop_rate [1] f32, eps [1] f32}
// Returns: {d_residual [..., C], dx [..., C], dgate [..., C]}
std::vector<mlx::core::array> FusedGateDropResAddLnBackward(
    const std::vector<mlx::core::array>& xs,
    int bcast_mode,
    bool has_bias,
    bool has_gate_bias = true);

}  // namespace metaljax

#endif  // METALJAX_EVO_POST_OP_H_

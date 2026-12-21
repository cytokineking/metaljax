#ifndef METALJAX_PAIR_TRANSITION_H_
#define METALJAX_PAIR_TRANSITION_H_

#include <vector>
#include <mlx/mlx.h>

namespace metaljax {

// Fused PairTransition Forward (arbitrary leading dims [..., C], e.g. [T, N, N, C]):
//   h_pre = x @ w1 + b1
//   h     = relu(h_pre)          (also emits packed 1-bit uint32 relu_mask)
//   out   = h @ w2 + b2          (+ x when add_residual=true)
//
// On M5+ Metal 4 NAX with BF16 inputs and C%64==0, H%64==0, M>=16:
// - When METALJAX_PAIR_TRANS_FUSED=1 (default) and C in {64, 128}, runs a
//   single-kernel SRAM/tile-fused fc1 -> ReLU -> fc2 with zero [M, H] DRAM
//   allocation/traffic (and skips relu_mask writes when need_mask=false).
// - Otherwise (or when METALJAX_PAIR_TRANS_FUSED=0), uses two-pass 64x64x64
//   MPP matmul2d kernels (METALJAX_PAIR_TRANS_NAX=1 default).
//
// xs = {x [..., C], w1 [C, H], b1 [H], w2 [H, C], b2 [C]}
// Returns: {out [..., C] (same dtype as x), relu_mask [..., (H+31)/32] uint32}
std::vector<mlx::core::array> PairTransitionForward(
    const std::vector<mlx::core::array>& xs,
    bool add_residual = false,
    bool need_mask = true);

// Fused PairTransition Backward (arbitrary leading dims [..., C]):
//   dh = (dy @ w2^T) * unpack(relu_mask)
//   dx = dh @ w1^T                         (+ dy when add_residual=true)
//
// When need_weight_grads=false (frozen AF2 weights), uses the single-kernel
// SRAM/tile-fused backward fast path on M5+ (C in {64, 128}, H%64==0, M>=16,
// METALJAX_PAIR_TRANS_FUSED=1) with zero [M, H] dh DRAM traffic, skipping
// dw1/db1/dw2/db2 completely and returning lazy zeros for weight grads.
// When need_weight_grads=true, keeps the two-pass NAX path untouched.
//
// xs = {x [..., C], w1 [C, H], b1 [H], w2 [H, C], b2 [C],
//       relu_mask [..., (H+31)/32] uint32, dy [..., C]}
// Returns: {dx [..., C], dw1 [C, H], db1 [H], dw2 [H, C], db2 [C]}
std::vector<mlx::core::array> PairTransitionBackward(
    const std::vector<mlx::core::array>& xs,
    bool need_weight_grads = false,
    bool add_residual = false);

// True SRAM/tile-fused W8A8 INT8 NAX PairTransition Forward:
//   Quantizes X[64, C] on-chip in threadgroup SRAM, computes fc1 in INT8 NAX,
//   dequantizes + bias + ReLU (+ optional 1-bit mask), group-64 per-row
//   quantizes h[64, 64] in SRAM, computes fc2 in INT8 NAX, accumulates FP32.
//
// xs = {x [..., C] bf16, w1_i8 [H, C] int8, s1 [H] fp32, b1 [H] bf16,
//       w2_i8 [C, H] int8, s2 [C] fp32, b2 [C] bf16}
// Returns: {y [..., C] bf16, mask_bits [..., (H+31)/32] uint32}
std::vector<mlx::core::array> PairTransitionInt8Forward(
    const std::vector<mlx::core::array>& xs,
    bool need_mask = true);

// True SRAM/tile-fused W8A8 INT8 NAX PairTransition Backward (frozen weights):
//   Quantizes dY[64, C] on-chip in SRAM, computes dh = (dY @ W2t^T) * mask,
//   group-64 per-row quantizes dh[64, 64] in SRAM, accumulates dX = dh @ W1t^T.
//
// xs = {dy [..., C] bf16, mask_bits [..., (H+31)/32] uint32,
//       w2t_i8 [H, C] int8, s2t [H] fp32, w1t_i8 [C, H] int8, s1t [C] fp32}
// Returns: {dx [..., C] bf16}
std::vector<mlx::core::array> PairTransitionInt8Backward(
    const std::vector<mlx::core::array>& xs);

}  // namespace metaljax

#endif  // METALJAX_PAIR_TRANSITION_H_

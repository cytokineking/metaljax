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

// Runtime availability probe for fused PairTransition + residual add
// (advertises kCapFbc8PairTransAddRes = 0x2000 in metaljax_fbc_kernels_abi).
// Stubbed false in M2-0 until M2-1b lands.
bool PairTransitionAddResAvailable();

// Fused PairTransition + external residual add forward:
//   out = residual + relu(x_normed @ w1 + b1) @ w2 + b2
// xs = {x_normed [..., C], w1 [C, H], b1 [H], w2 [H, C], b2 [C],
//       residual [..., C]}
// Returns: {out [..., C], relu_mask [..., (H+31)/32] uint32}
std::vector<mlx::core::array> PairTransitionAddResForward(
    const std::vector<mlx::core::array>& xs,
    bool need_mask = true);

// Backward (d_residual == dy identically in Python VJP, so no extra copy):
// xs = {dy [..., C], x_normed [..., C], w1 [C, H], w2 [H, C],
//       relu_mask [..., (H+31)/32] uint32}
// Returns: {dx_normed [..., C]} when !emit_weight_grad_slots, or
//          {dx_normed [..., C], dw1 [C, H], db1 [H], dw2 [H, C], db2 [C]}
//          when emit_weight_grad_slots (lazy zeros when !need_weight_grads).
std::vector<mlx::core::array> PairTransitionAddResBackward(
    const std::vector<mlx::core::array>& xs,
    bool need_weight_grads = false,
    bool emit_weight_grad_slots = false);

// Zero-slice slab-direct C=128 PairTransition + external residual add (no mask)
// for Evoformer forward (`evo_trunk_fwd.cc:3193`):
//   out = residual + relu(x @ w1 + b1) @ w2 + b2
// where w1 [128, H], b1 [H], w2 [H, 128], b2 [128] live inside `bf16_slab` at
// element offsets `off_w1`, `off_b1`, `off_w2`, `off_b2`.
// Dispatches static tensor_inline Metal 4 MPP matmul2d (relaxed_precision=false,
// zero compiler_barrier) on M5+ NAX when METALJAX_M9_PAIR_TRANS_V2!=0, and
// falls back cleanly to PairTransitionAddResForward when disabled or gen < 17.
mlx::core::array PairTransitionAddResC128FromSlab(
    const mlx::core::array& x,
    const mlx::core::array& bf16_slab,
    const mlx::core::array& residual,
    int64_t off_w1,
    int64_t off_b1,
    int64_t off_w2,
    int64_t off_b2,
    int H);

}  // namespace metaljax

#endif  // METALJAX_PAIR_TRANSITION_H_

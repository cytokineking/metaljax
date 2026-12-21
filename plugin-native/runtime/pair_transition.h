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
// On M5+ Metal 4 NAX with BF16 inputs and C%64==0, H%64==0, M>=16
// (METALJAX_PAIR_TRANS_NAX=1 default), uses custom 64x64x64 MPP matmul2d
// kernels with fused bias+ReLU+1-bit mask pack and fused bias(+residual).
//
// xs = {x [..., C], w1 [C, H], b1 [H], w2 [H, C], b2 [C]}
// Returns: {out [..., C] (same dtype as x), relu_mask [..., (H+31)/32] uint32}
std::vector<mlx::core::array> PairTransitionForward(
    const std::vector<mlx::core::array>& xs, bool add_residual = false);

// Fused PairTransition Backward (arbitrary leading dims [..., C]):
//   dh = (dy @ w2^T) * unpack(relu_mask)   (fused NAX epilogue on M5+)
//   dx = dh @ w1^T                         (+ dy when add_residual=true)
//
// When need_weight_grads=false (frozen AF2 weights), skips dw1/db1/dw2/db2
// completely and never reads x, b1, or b2 (returns lazy zeros for weight grads).
//
// xs = {x [..., C], w1 [C, H], b1 [H], w2 [H, C], b2 [C],
//       relu_mask [..., (H+31)/32] uint32, dy [..., C]}
// Returns: {dx [..., C], dw1 [C, H], db1 [H], dw2 [H, C], db2 [C]}
std::vector<mlx::core::array> PairTransitionBackward(
    const std::vector<mlx::core::array>& xs,
    bool need_weight_grads = false,
    bool add_residual = false);

}  // namespace metaljax

#endif  // METALJAX_PAIR_TRANSITION_H_

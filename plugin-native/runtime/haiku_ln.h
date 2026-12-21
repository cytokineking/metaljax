#ifndef METALJAX_HAIKU_LN_H_
#define METALJAX_HAIKU_LN_H_

#include <vector>
#include <mlx/mlx.h>

namespace metaljax {

// Supports arbitrary leading batch dims >= 2D (e.g. [T, N, N, C], [T, S, N, C])
// with shared [C] scale/offset.
// Forward: xs = {x [..., C] (bf16/f32), scale [C] (f32/bf16),
//                offset [C] (f32/bf16), eps [1] (f32)}
// Returns: {y [..., C] (same dtype as x), stats [..., 2] (f32: mean, rstd)}
std::vector<mlx::core::array> HaikuLayerNormForward(
    const std::vector<mlx::core::array>& xs);

// When need_param_grads=false (frozen weights), executes only the fast dx kernel
// (bwd_v4 / bwd_wide) with zero partial-buffer allocations.
// Backward: xs = {x [..., C], scale [C], stats [..., 2], dy [..., C]}
// Returns: {dx [..., C], dscale [C] (f32), doffset [C] (f32)}
std::vector<mlx::core::array> HaikuLayerNormBackward(
    const std::vector<mlx::core::array>& xs, bool need_param_grads);

}  // namespace metaljax

#endif  // METALJAX_HAIKU_LN_H_

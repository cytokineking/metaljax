#ifndef METALJAX_HAIKU_LN_H_
#define METALJAX_HAIKU_LN_H_

#include <vector>
#include <mlx/mlx.h>

namespace metaljax {

// Forward: xs = {x [..., C] (bf16/f32), scale [C] (f32/bf16),
//                offset [C] (f32/bf16), eps [1] (f32)}
// Returns: {y [..., C] (same dtype as x), stats [..., 2] (f32: mean, rstd)}
std::vector<mlx::core::array> HaikuLayerNormForward(
    const std::vector<mlx::core::array>& xs);

// Backward: xs = {x [..., C], scale [C], stats [..., 2], dy [..., C]}
// Returns: {dx [..., C], dscale [C] (f32), doffset [C] (f32)}
std::vector<mlx::core::array> HaikuLayerNormBackward(
    const std::vector<mlx::core::array>& xs, bool need_param_grads);

}  // namespace metaljax

#endif  // METALJAX_HAIKU_LN_H_

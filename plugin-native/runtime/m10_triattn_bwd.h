#pragma once

#include <vector>

#include "mlx/mlx.h"

namespace metaljax {

// Wave M10-1 MPP Flash Triangle Attention backward entrypoints.
// Input/output conventions match FlashTriAttnQkvFusedGateBackward
// (is_prepped=false, 9 inputs -> 5 outputs) and
// FlashTriAttnQkvFusedGateBackwardPrepped (is_prepped=true, 8 inputs -> 2 outputs)
// in flash_tri_attn.h.
bool M10TriAttnBwdSupportsShape(int T,
                                int B,
                                int N,
                                int H,
                                int D,
                                bool has_mask,
                                bool has_bias,
                                bool is_prepped);

std::vector<mlx::core::array> FlashTriAttnM10Backward(
    const std::vector<mlx::core::array>& inputs,
    int num_heads,
    int head_dim,
    float scale,
    bool is_prepped);

}  // namespace metaljax

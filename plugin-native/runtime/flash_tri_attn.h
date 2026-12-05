#ifndef METALJAX_PLUGIN_NATIVE_RUNTIME_FLASH_TRI_ATTN_H_
#define METALJAX_PLUGIN_NATIVE_RUNTIME_FLASH_TRI_ATTN_H_

#include <vector>

#include "mlx/mlx.h"

namespace metaljax {

// Native M5 NAX Flash Triangle Attention (D == 32, BF16 Q/K/V/mask/bias).
// Inputs (fwd): Q[B,N,H,32], K[B,N,H,32], V[B,N,H,32], mask[Bm,1,1,N], bias[H,N,N]
// Outputs (fwd): Y[B,N,H,32] (bf16), L[B,H,N] (f32, base-2 logsumexp)
std::vector<mlx::core::array> FlashTriAttnForward(
    const std::vector<mlx::core::array>& xs);

// Inputs (bwd): Q, K, V, Y, L, G, mask, bias
// Outputs (bwd): dQ[B,N,H,32], dK[B,N,H,32], dV[B,N,H,32], dBias[H,N,N] (all bf16)
std::vector<mlx::core::array> FlashTriAttnBackward(
    const std::vector<mlx::core::array>& xs);

}  // namespace metaljax

#endif  // METALJAX_PLUGIN_NATIVE_RUNTIME_FLASH_TRI_ATTN_H_

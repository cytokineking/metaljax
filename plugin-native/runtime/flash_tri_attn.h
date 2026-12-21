#ifndef METALJAX_PLUGIN_NATIVE_RUNTIME_FLASH_TRI_ATTN_H_
#define METALJAX_PLUGIN_NATIVE_RUNTIME_FLASH_TRI_ATTN_H_

#include <vector>

#include "mlx/mlx.h"

namespace metaljax {

// Runtime check for Metal 4 / NAX (macOS 26.2+ on non-phone M5+ / g17+ GPU,
// honoring MLX_METAL_GPU_ARCH overrides).
bool Metal4NaxAvailable();

// Runtime check for portable Apple7+ (M1-M5 / g13+) simdgroup_matrix Flash
// Triangle Attention (uses simdgroup_half8x8 on M1/M2 g13-g14 and
// simdgroup_bfloat8x8 on M3+ g15+, honoring MLX_METAL_GPU_ARCH overrides).
bool SimdgroupFlashAvailable();

// Returns true when deterministic O(N^2) FP32 dBslab Flash backward is enabled
// (default ON; false only when overridden via METALJAX_FLASH_DB_MODE=cubic or
// METALJAX_FLASH_DB_O_N2=0 with DB_MODE unset).
bool FlashDbSlabEnabled();

// Flash Triangle Attention (D == 16 or 32, BF16/FP16 Q/K/V/mask/bias; outputs
// match declared input dtypes).
// Dispatches to Metal 4 NAX on M5+ or portable simdgroup_matrix on M1-M4
// (forceable on M5 via METALJAX_FORCE_SIMDGROUP_FLASH=1).
// Inputs (fwd): Q[B,N,H,D], K[B,N,H,D], V[B,N,H,D], mask[Bm,1,1,N], bias[H,N,N]
// Outputs (fwd): Y[B,N,H,D] (bf16), L[B,H,N,2] (f32: {row_m (natural units), inv_row_sum})
std::vector<mlx::core::array> FlashTriAttnForward(
    const std::vector<mlx::core::array>& xs);

// Inputs (bwd): Q, K, V, Y, L[B,H,N,2], G, mask, bias
// Outputs (bwd): dQ[B,N,H,D], dK[B,N,H,D], dV[B,N,H,D], dBias[H,N,N] (all bf16)
std::vector<mlx::core::array> FlashTriAttnBackward(
    const std::vector<mlx::core::array>& xs);

// Fused QKVG + Sigmoid-Gate Flash Triangle Attention (D == 16 or 32, BF16).
// Consumes packed QKVG[B,N,4,H,D] from a single [M,C]@[C,4*H*D] GEMM with
// zero slicing, fuses Y_gated = attn_out * sigmoid(gate + gb) in-register.
// Inputs (fwd): QKVG[B,N,4,H,D], gb[H,D], mask[Bm,1,1,N], bias[H,N,N]
// Outputs (fwd): Y_gated[B,N,H,D] (bf16), L[B,H,N,2] (f32: {row_m (natural units), inv_row_sum})
std::vector<mlx::core::array> FlashTriAttnQkvgForward(
    const std::vector<mlx::core::array>& xs);

// Inputs (bwd): QKVG, gb, Y_gated, L[B,H,N,2], G_out, mask, bias
// Outputs (bwd): dQKVG[B,N,4,H,D] (bf16), dBias[H,N,N] (bf16)
std::vector<mlx::core::array> FlashTriAttnQkvgBackward(
    const std::vector<mlx::core::array>& xs);

}  // namespace metaljax

#endif  // METALJAX_PLUGIN_NATIVE_RUNTIME_FLASH_TRI_ATTN_H_

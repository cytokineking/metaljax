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

// Returns true when fused direct-pack4 QKVG backward (single combined dq+dkv
// launch writing dQKVG[0/3] and dQKVG[1/2] directly, eliminating GetPack4Kernel)
// is enabled. Explicit METALJAX_FLASH_DIRECT_PACK4=0|1 always overrides; unset /
// auto enables it for N <= 320 (2-arg overload) or returns true (0-arg ABI helper).
bool FlashDirectPack4Enabled();
bool FlashDirectPack4Enabled(int N, int T);

// Returns true when Wave 5 M5 NAX D=32 Flash optimizations (log2-domain softmax,
// mode::multiply first K-half / optional single-call K=32 tensor matmul2d,
// vectorized drow / fused drow prologue, dq w8) are enabled. Default ON;
// METALJAX_FLASH_V5_NAX=0 reverts cleanly to fbc7.1 kernels for A/B benchmarking.
bool FlashV5NaxEnabled();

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

// Outer-batched (T >= 1 independent trajectories) Flash Triangle Attention.
// Each trajectory t has its own mask[t] and bias[t] (broadcastable from 1) and
// strictly accumulates its own dBslab[t, S, H, N, N] -> dBias[t, H, N, N] with
// zero cross-trajectory mixing. When T == 1, delegates to the unbatched entrypoints.
//
// Inputs (fwd): Q[T,B,N,H,D], K[T,B,N,H,D], V[T,B,N,H,D],
//               mask[Tm,Bm,1,1,N] (or [Bm,1,1,N]), bias[Tb,H,N,N] (Tb in {1,T})
// Outputs (fwd): Y[T,B,N,H,D], L[T,B,H,N,2] (f32: {row_m, inv_row_sum})
std::vector<mlx::core::array> FlashTriAttnBatchedForward(
    const std::vector<mlx::core::array>& xs);

// Inputs (bwd): Q, K, V, Y, L[T,B,H,N,2], G, mask, bias
// Outputs (bwd): dQ[T,B,N,H,D], dK[T,B,N,H,D], dV[T,B,N,H,D], dBias[T,H,N,N]
std::vector<mlx::core::array> FlashTriAttnBatchedBackward(
    const std::vector<mlx::core::array>& xs);

// Inputs (fwd): QKVG[T,B,N,4,H,D], gb[Tg,H,D] (or [H,D]),
//               mask[Tm,Bm,1,1,N] (or [Bm,1,1,N]), bias[Tb,H,N,N] (Tb in {1,T})
// Outputs (fwd): Y_gated[T,B,N,H,D], L[T,B,H,N,2] (f32: {row_m, inv_row_sum})
std::vector<mlx::core::array> FlashTriAttnQkvgBatchedForward(
    const std::vector<mlx::core::array>& xs);

// Inputs (bwd): QKVG, gb, Y_gated, L[T,B,H,N,2], G_out, mask, bias
// Outputs (bwd): dQKVG[T,B,N,4,H,D], dBias[T,H,N,N]
std::vector<mlx::core::array> FlashTriAttnQkvgBatchedBackward(
    const std::vector<mlx::core::array>& xs);

}  // namespace metaljax

#endif  // METALJAX_PLUGIN_NATIVE_RUNTIME_FLASH_TRI_ATTN_H_

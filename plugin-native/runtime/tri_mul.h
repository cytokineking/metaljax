#ifndef METALJAX_TRI_MUL_H_
#define METALJAX_TRI_MUL_H_

#include <vector>
#include <mlx/mlx.h>

namespace metaljax {

// Forward: xs = {proj [N, N, 2C] bf16, gate [N, N, 2C] bf16, mask [N, N] bf16/f32}
// Returns: {Y [N, N, C] bf16, At [C, N, N] bf16, Bt [C, N, N] bf16}
std::vector<mlx::core::array> TriMulCoreForward(
    const std::vector<mlx::core::array>& xs, bool incoming);

// Backward: xs = {proj [N, N, 2C], gate [N, N, 2C], mask [N, N],
//                 At [C, N, N], Bt [C, N, N], dY [N, N, C]}
// Returns: {dproj [N, N, 2C] bf16, dgate [N, N, 2C] bf16}
std::vector<mlx::core::array> TriMulCoreBackward(
    const std::vector<mlx::core::array>& xs, bool incoming);

// Zero-copy PG4 Forward: xs = {pg [N, N, 4C] bf16, bias [4C] bf16, mask [N, N]}
// Returns: {Y [N, N, C] bf16, At [C, N, N] bf16, Bt [C, N, N] bf16}
std::vector<mlx::core::array> TriMulPg4Forward(
    const std::vector<mlx::core::array>& xs, bool incoming);

// Zero-copy PG4 Backward: xs = {pg [N, N, 4C], bias [4C], mask [N, N],
//                               At [C, N, N], Bt [C, N, N], dY [N, N, C]}
// Returns: {dpg [N, N, 4C] bf16}
std::vector<mlx::core::array> TriMulPg4Backward(
    const std::vector<mlx::core::array>& xs, bool incoming);

// Native T-batched PG4 Forward (dispatches T==1 through TriMulPg4Forward).
// xs = {pg [T, N, N, 4C] bf16, bias [4C] bf16,
//       mask [T, N, N, 1] | [T, N, N] | [1, N, N, 1] | [1, N, N] | [N, N]}
// Returns: {Y [T, N, N, C] bf16, At [T*C, N, N] bf16, Bt [T*C, N, N] bf16}
std::vector<mlx::core::array> TriMulPg4BatchedForward(
    const std::vector<mlx::core::array>& xs, bool incoming);

// Native T-batched PG4 Backward (dispatches T==1 through TriMulPg4Backward).
// xs = {pg [T, N, N, 4C], bias [4C], mask (batched or broadcast),
//       At [T*C, N, N] (or [T, C, N, N]), Bt [T*C, N, N] (or [T, C, N, N]),
//       dY [T, N, N, C]}
// Returns: {dpg [T, N, N, 4C] bf16}
std::vector<mlx::core::array> TriMulPg4BatchedBackward(
    const std::vector<mlx::core::array>& xs, bool incoming);

// Fused PG4 TriMul + Output Transpose + Center LayerNorm Forward.
// Accepts 3D pg [N, N, 4C] (T=1) or 4D pg [T, N, N, 4C].
// Controlled by METALJAX_TRIMUL_FUSED_LN (default 1; 0 runs unfused fallback).
// xs = {pg, bias [4C], mask, ln_scale [C], ln_offset [C], eps [1]}
// Returns: {Y_ln [..., N, N, C] bf16, At [T*C, N, N] bf16, Bt [T*C, N, N] bf16,
//           Yt [T*C, N, N] bf16, ln_stats [..., N, N, 2] f32 (mean, rstd)}
std::vector<mlx::core::array> TriMulPg4LnForward(
    const std::vector<mlx::core::array>& xs, bool incoming);

// Fused Center LayerNorm Backward (dX only, frozen weights) + Transpose + PG4 TriMul Backward.
// Accepts 3D pg [N, N, 4C] (T=1) or 4D pg [T, N, N, 4C].
// xs = {pg, bias [4C], mask, At [T*C, N, N], Bt [T*C, N, N], Yt [T*C, N, N],
//       ln_stats [..., N, N, 2] f32, ln_scale [C], dY_ln [..., N, N, C]}
// Returns: {dpg [..., N, N, 4C] bf16}
std::vector<mlx::core::array> TriMulPg4LnBackward(
    const std::vector<mlx::core::array>& xs, bool incoming);

// Runtime availability probe for TriMul v2 (fused PG4 + TriMul + CenterLN,
// supporting C in {64, 128}, batched [T,N,N,C] & unbatched [N,N,C], and nosave).
// Advertises kCapFbc8TriMulV2 = 0x1000 in metaljax_fbc_kernels_abi.
// Stubbed false in M2-0 until M2-2 lands.
bool TriMulV2Available();

// TriMul v2 Forward:
// xs = {normed [..., N, N, C_in], mask, w_pg4 [C_in, 4*C], b_pg4 [4*C],
//       ln_scale [C], ln_offset [C]} (C in {64, 128}).
// Returns: {y_ln [..., N, N, C]} when nosave=true, or
//          {y_ln, at [T*C, N, N], bt [T*C, N, N], yt [T*C, N, N],
//           ln_stats [..., N, N, 2] f32} when nosave=false.
std::vector<mlx::core::array> TriMulV2Forward(
    const std::vector<mlx::core::array>& xs,
    bool incoming,
    bool has_b_pg4 = true,
    bool has_ln_offset = true,
    float eps = 1e-5f,
    bool nosave = false);

// TriMul v2 Backward (d_normed only; matches tri_mul_pg4_ln_bwd convention):
// xs = {dy_ln [..., N, N, C], normed [..., N, N, C_in], mask,
//       w_pg4 [C_in, 4*C], b_pg4 [4*C], at, bt, yt, ln_scale [C],
//       ln_stats [..., N, N, 2] f32}
// Returns: {d_normed [..., N, N, C_in]}
std::vector<mlx::core::array> TriMulV2Backward(
    const std::vector<mlx::core::array>& xs,
    bool incoming,
    bool has_b_pg4 = true,
    float eps = 1e-5f);

}  // namespace metaljax

#endif  // METALJAX_TRI_MUL_H_

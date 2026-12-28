#pragma once

#include <vector>

#include "ipa_metal.h"
#include "mlx/mlx.h"

namespace metaljax {

// ============================================================================
// Wave M5 (fbc12) frozen internal hook interfaces.
//
// File ownership boundaries:
//   - M5-1: m4_trimul_post.cc, tri_mul.cc (fuse_yt_transpose forward)
//   - M5-2: (reserve per Wave M5 plan)
//   - M5-3: m5_triattn_post.cc (fused NAX TriAttn out/post-op fwd/bwd)
//   - M5-4: ipa_metal.cc (exact IEEE-FP32 pair LN + attention_2d bias)
//   - M5-5: (ariax-formers integration / wiring)
// ============================================================================

// ----------------------------------------------------------------------------
// 1. Fused TriMul V2 Center-LN skip + Yt-transpose forward
//    (owned by M5-1: tri_mul.cc, m4_trimul_post.cc)
// ----------------------------------------------------------------------------

// Runtime probe for fused TriMulV2OutPostForwardEx(fuse_yt_transpose=true).
// Stubbed false at M5-ABI base; lit true by M5-1.
bool TriMulOutPostFuseYtFwdAvailable();

// Same inputs as TriMulV2Forward:
//   {normed [..., N, N, C_in], mask, w_pg4 [C_in, 4*C], b_pg4 [4*C],
//    c_ln_s [C] f32, c_ln_o [C] f32}
// When skip_y_ln=true (with nosave=false or true), returns 5 arrays:
//   {Yt_or_dummy, At [T*C, N, N] bf16, Bt [T*C, N, N] bf16,
//    Yt [T*C, N, N] bf16, ln_stats [..., N, N, 2] f32}
//   (outputs[0] is dummy/Yt — do not consume as y_ln; outputs[3] is Yt;
//    outputs[4] is ln_stats matching TriMulV2Forward shape).
// When skip_y_ln=false, delegates directly to TriMulV2Forward.
// Note: when skip_y_ln=true && nosave=true (T0/val/rec0/T1/T2), outputs[4] is
// an empty {0} f32 tensor so TriMulV2OutPostForwardEx computes inline TG stats.
std::vector<mlx::core::array> TriMulV2ForwardV3(
    const std::vector<mlx::core::array>& inputs,
    bool incoming,
    bool has_b_pg4,
    bool has_ln_offset,
    float eps,
    bool nosave,
    bool skip_y_ln);

// Extended TriMul out/gate + post-op forward with optional fused Yt transpose
// and Center LayerNorm recompute.
// When fuse_yt_transpose=false: identical to TriMulV2OutPostForward.
// When fuse_yt_transpose=true: inputs[1] is Yt [T*C, N, N] bf16 (instead of
// y_ln), mask_u8_or_rng_key MUST be present (dummy ok when drop_rate <= 0),
// and 3 extra trailing inputs are appended AFTER mask_u8_or_rng_key:
//   c_ln_s [C] f32, c_ln_o [C] f32, c_ln_stats [..., N, N, 2] f32.
// Full positional order (fuse_yt_transpose=true):
//   pair_in, yt, tm_ln, w_o, b_o, w_go, b_go, next_ln_s, next_ln_o,
//   [feat_2d_w if write_proj4],
//   mask_u8_or_rng_key,
//   c_ln_s, c_ln_o, c_ln_stats
// Returns:
//   {pair_out, [next_ln_out if has_next_ln], [proj4_out if write_proj4]}
std::vector<mlx::core::array> TriMulV2OutPostForwardEx(
    const std::vector<mlx::core::array>& inputs,
    bool has_next_ln,
    bool write_proj4,
    bool use_precomputed_mask,
    bool fuse_yt_transpose,
    float drop_rate,
    float eps);

// ----------------------------------------------------------------------------
// 2. Fused NAX TriAttn Out-Proj + Post-Op (modes 2 & 3)
//    (owned by M5-3: m5_triattn_post.cc)
// ----------------------------------------------------------------------------

// Runtime probe for fused NAX TriAttn out-proj + post-op kernels (advertises
// kCapFbc12TriAttnOutPost = 0x200000 in metaljax_fbc_kernels_abi).
// Stubbed false at M5-ABI base; lit true by M5-3.
bool TriAttnOutPostAvailable();

// Verified contract against PairPostOp (evo_trunk_fwd.cc:615-783, 2808-2884)
// and PairPostOpBwd (evo_trunk_bwd.cc:450-590, 1366-1465), C == 128:
//
// mode == 2 (ta_start post -> ta_end inputs; transpose OUT + proj4):
//   - attn_out:   row-major [..., N, N, 128] bf16 (tas_attn; out_pre = attn_out @ w_o)
//   - w_o, b_o:   ta_start_w_o [128, 128] bf16, ta_start_b_o [128] f32
//   - valid_mask: pair_row_valid [N] or [T, N] bf16; indexed by row i:
//                 x = rv[t_m, i] * bf16(attn_out[t, i, j] @ w_o) + b_o
//   - dropout:    row-broadcast (bcast_mode=2, axis j, kEvoSlotTaStart = 7);
//                 mask_u8 [N, 128] or [T, N, 128] uint8, or Threefry2x32-20
//                 key [2] or [T, 2] uint32 with ctr = j * 128 + col;
//                 inv_keep = 1 / bf16(1 - drop_rate)
//   - pair_out:   bf16(pair_in + drop(x)) (row-major [..., N, N, 128] bf16)
//   - next_ln:    ta_end_ln_s [128] f32, ta_end_ln_o [128] f32; writes
//                 TRANSPOSED next_ln_t[t, j, i, c] = bf16(LN(pair_out[t, i, j]))
//   - proj4:      feat_2d_w = ta_end_feat_2d_w [128, 4] bf16; writes
//                 TRANSPOSED proj4_t[t, h, j, i] = bf16(dot(ln[t, i, j], feat_2d_w[:, h]))
//                 with shape [T, 4, N, N] (4D input) or [4, N, N] (3D input) bf16.
//
// mode == 3 (ta_end post -> pair_trans inputs; transpose IN, no proj4):
//   - attn_out:   TRANSPOSED [..., N, N, 128] bf16 (tae_attn_t, indexed as (j, i);
//                 out_pre_t[t, j, i] = tae_attn_t[t, j, i] @ w_o)
//   - w_o, b_o:   ta_end_w_o [128, 128] bf16, ta_end_b_o [128] f32
//   - valid_mask: pair_col_valid [N] or [T, N] bf16; indexed by col j:
//                 x = rv[t_m, j] * bf16(attn_out_t[t, j, i] @ w_o) + b_o
//   - dropout:    col-broadcast (bcast_mode=1, axis i, kEvoSlotTaEnd = 8);
//                 mask_u8 [N, 128] or [T, N, 128] uint8, or Threefry2x32-20
//                 key [2] or [T, 2] uint32 with ctr = i * 128 + col
//   - pair_out:   bf16(pair_in + drop(x)) (row-major [..., N, N, 128] bf16)
//   - next_ln:    pair_trans_ln_s [128] f32, pair_trans_ln_o [128] f32; writes
//                 row-major pt_ln[t, i, j, c] = bf16(LN(pair_out[t, i, j]))
//   - feat_2d_w:  unused (pass empty {0} or dummy bf16).
//
// Forward inputs (9 arrays):
//   (0) pair_in [..., N, N, 128] bf16
//   (1) attn_out [..., N, N, 128] bf16 (row-major mode 2; transposed mode 3)
//   (2) w_o [128, 128] bf16
//   (3) b_o [128] f32
//   (4) valid_mask [N] or [T, N] bf16 (row_valid mode 2; col_valid mode 3)
//   (5) next_ln_s [128] f32
//   (6) next_ln_o [128] f32
//   (7) feat_2d_w [128, 4] bf16 (mode 2; empty {0} / dummy for mode 3)
//   (8) mask_u8_or_rng_key (uint8 [N, 128] / [T, N, 128] or uint32 [2] / [T, 2])
// Forward outputs:
//   mode == 2: {pair_out [..., N, N, 128], next_ln_t [..., N, N, 128], proj4_t [..., 4, N, N]}
//   mode == 3: {pair_out [..., N, N, 128], pt_ln [..., N, N, 128]}
std::vector<mlx::core::array> TriAttnOutPostForward(
    const std::vector<mlx::core::array>& inputs,
    int mode,  // 2 = ta_start post (transpose out + proj4), 3 = ta_end post (transpose in, no proj4)
    bool use_precomputed_mask,
    float drop_rate,
    float eps);

// Backward inputs (9 arrays; trunk weights are frozen, matching PairPostOpBwd):
//   (0) d_pair_out [..., N, N, 128] bf16
//   (1) d_next_ln [..., N, N, 128] bf16 (transposed d_tae_ln_t mode 2; row-major d_pt_ln mode 3)
//   (2) d_proj4 [..., 4, N, N] bf16 (transposed d_tae_bias_t mode 2; empty {0} / dummy mode 3)
//   (3) pair_post [..., N, N, 128] bf16 (post-residual: pair_after_tas mode 2; pair_after_tae mode 3)
//   (4) valid_mask [N] or [T, N] bf16 (pair_row_valid mode 2; pair_col_valid mode 3)
//   (5) w_o [128, 128] bf16
//   (6) next_ln_s [128] f32 (ta_end_ln_s mode 2; pair_trans_ln_s mode 3)
//   (7) feat_2d_w [128, 4] bf16 (ta_end_feat_2d_w mode 2; empty {0} / dummy mode 3)
//   (8) mask_u8_or_rng_key (uint8 [N, 128] / [T, N, 128] or uint32 [2] / [T, 2])
// Backward math:
//   mode == 2: d_tot[i, j] = d_next_ln[j, i] + d_proj4[:, j, i] @ feat_2d_w^T;
//              d_pv = d_pair_out + HaikuLNBwdDx(pair_post, d_tot, next_ln_s, eps);
//              d_out_pre[i, j] = rv[i] * d_pv[i, j] * ds[j];
//              d_attn_out[i, j] = bf16(d_out_pre[i, j]) @ w_o^T  (row-major).
//   mode == 3: d_pv = d_pair_out + HaikuLNBwdDx(pair_post, d_next_ln, next_ln_s, eps);
//              d_out_pre_t[j, i] = rv[j] * d_pv[i, j] * ds[i];
//              d_attn_out[j, i] = bf16(d_out_pre_t[j, i]) @ w_o^T  (transposed).
// Backward outputs (2 arrays):
//   {d_pair_in [..., N, N, 128] bf16, d_attn_out [..., N, N, 128] bf16}
std::vector<mlx::core::array> TriAttnOutPostBackward(
    const std::vector<mlx::core::array>& inputs,
    int mode,
    bool use_precomputed_mask,
    float drop_rate,
    float eps);

// ----------------------------------------------------------------------------
// 3. Exact IEEE-FP32 Flash-IPA pair_layer_norm + attention_2d bias projection
//    (owned by M5-4: ipa_metal.cc; declarations also in ipa_metal.h)
// ----------------------------------------------------------------------------
// bool FlashIpaPairLnBiasAvailable();
// std::vector<mlx::core::array> FlashIpaPairLnBiasForward(
//     const std::vector<mlx::core::array>& inputs,
//     float eps = 1e-5f);
// std::vector<mlx::core::array> FlashIpaPairLnBiasBackward(
//     const std::vector<mlx::core::array>& inputs,
//     float eps = 1e-5f);

}  // namespace metaljax

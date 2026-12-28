#pragma once

#include <cstdint>
#include <vector>

#include "mlx/mlx.h"

namespace metaljax {

// ============================================================================
// Wave M6 frozen internal hook interfaces.
//
// File ownership boundaries:
//   - M6-1: m4_tape_policy.cc (T2.5_YT tape tier planning / policy)
//   - M6-2: tri_mul.cc, m4_trimul_post.cc (TriMul v3 static, T2.5_YT A/B
//           rebuild, T3_TM skip_y_ln stats-only helper)
//   - M6-3: flash_tri_attn.cc (multi-warp TriAttnMW fwd/bwd)
//   - M6-6: evo_trunk_msa_bwd.cc (fused S<=2 MSACol2 / S<=4 MSARow / opm_fold)
// ============================================================================

// Wave M6 capability bit constants for metaljax_fbc_kernels_abi().
// Verified unused in plugin-native/metal/metal_client.cc (bits 0..22 minus
// reserved bit 10 equal 0x7ffbff). All 4 bits remain OFF (0) until their
// corresponding runtime probe is lit by its worker / integration branch.
constexpr uint32_t kCapT25YtTape = 1u << 23;       // 0x800000u   (M6-1)
constexpr uint32_t kCapTriMulV3Static = 1u << 24;  // 0x1000000u  (M6-2)
constexpr uint32_t kCapTriAttnMW = 1u << 25;       // 0x2000000u  (M6-3)
constexpr uint32_t kCapMsaS2Fused = 1u << 26;      // 0x4000000u  (M6-6)

// ----------------------------------------------------------------------------
// 1. T2.5_YT tape tier (owned by M6-1: m4_tape_policy.cc)
// ----------------------------------------------------------------------------

// Reserved tier ID shared by M6-1 and M6-2 for T2.5_YT (saves Yt + ln_stats
// while rebuilding At/Bt on backward replay).
// NOTE: EvoTapeTier lives in evo_trunk_tape.h (not m4_tape_policy.h) with
//   kT0 = 0, kT1 = 1, kT2 = 2, kT3Tm = 3, kT4 = 4, kAuto = 255.
// Do NOT renumber existing values 0..4 or 255; add kT25Yt = 5 there when M6-1
// updates evo_trunk_fwd.cc / evo_trunk_bwd.cc / m4_tape_policy.cc bounds.
constexpr uint8_t kEvoTapeTierT25Yt = 5;

// Runtime probe for T2.5_YT tape tier support (drives kCapT25YtTape =
// 0x800000). Stubbed false at M6-ABI base; lit true by M6-1.
bool T25YtTapeAvailable();

// ----------------------------------------------------------------------------
// 2. TriMul v3 static, T2.5_YT A/B rebuild & T3_TM skip_y_ln stats-only
//    (owned by M6-2: tri_mul.cc, m4_trimul_post.cc)
// ----------------------------------------------------------------------------
// Existing declarations (not duplicated here):
//   - TriMulV2Forward / TriMulV2Backward           (tri_mul.h)
//   - TriMulV2OutPostForward / Backward            (m4_hooks.h)
//   - TriMulV2ForwardV3 / TriMulV2OutPostForwardEx (m5_hooks.h)

// Runtime probe for TriMul v3 static / T2.5_YT rebuild / stats-only helpers
// (drives kCapTriMulV3Static = 0x1000000). Stubbed false at M6-ABI base;
// lit true by M6-2.
bool TriMulV3StaticAvailable();

// Rebuilds transposed At [T*C, N, N] and Bt [T*C, N, N] bf16 factors for
// T2.5_YT backward replay when Yt and ln_stats are already retained on tape.
// inputs: {normed [..., N, N, C_in] bf16, mask, w_pg4 [C_in, 4*C] bf16,
//          b_pg4 [4*C] bf16 (optional when has_b_pg4=false)}
// Returns: {At [T*C, N, N] bf16, Bt [T*C, N, N] bf16}.
std::vector<mlx::core::array> TriMulV2RebuildAB(
    const std::vector<mlx::core::array>& inputs,
    bool incoming,
    bool has_b_pg4 = true);

// Computes Center LayerNorm stats {mean, rstd} f32 directly from transposed
// Yt [T*C, N, N] bf16 without materializing Y_ln (T3_TM skip_y_ln stats-only).
// Returns: [T, N, N, 2] f32 if batched_4d else [N, N, 2] f32.
mlx::core::array TriMulV2YtLnStats(
    const mlx::core::array& yt,
    int T,
    int N,
    bool batched_4d,
    float eps = 1e-5f);

// ----------------------------------------------------------------------------
// 3. Multi-warp Flash Triangle Attention fwd/bwd
//    (owned by M6-3: flash_tri_attn.cc)
// ----------------------------------------------------------------------------
// Existing declarations (not duplicated here):
//   - FlashTriAttnKvOnlyForward / FlashTriAttnQkvFusedGateBackward
//     (flash_tri_attn.h)

// Runtime probe for multi-warp Flash Triangle Attention kernels (drives
// kCapTriAttnMW = 0x2000000). Stubbed false at M6-ABI base; lit true by M6-3.
bool TriAttnMWAvailable();

// Env-toggle helper (METALJAX_TRIATTN_MW=0|1). Guaranteed false when
// TriAttnMWAvailable() is false.
bool TriAttnMWEnabled();

// Multi-warp Flash Triangle Attention forward entry point (matching
// FlashTriAttnKvOnlyForward positional ABI:
//   inputs = {normed, kv, w_q, w_g, gb, mask_bias, pair_bias}).
// Returns {out} if !save_lse else {out, lse}.
std::vector<mlx::core::array> FlashTriAttnMWForward(
    const std::vector<mlx::core::array>& inputs,
    int num_heads,
    int head_dim,
    float scale,
    bool save_lse);

// Multi-warp Flash Triangle Attention backward entry point (matching
// FlashTriAttnQkvFusedGateBackward positional ABI:
//   inputs = {d_out, normed, qkv, w_g, gb, mask_bias, pair_bias, out, lse}).
// Returns {d_normed_g, d_qkv, d_pair_bias, d_w_g, d_gb}.
std::vector<mlx::core::array> FlashTriAttnMWBackward(
    const std::vector<mlx::core::array>& inputs,
    int num_heads,
    int head_dim,
    float scale,
    bool need_w_grads);

// ----------------------------------------------------------------------------
// 4. Fused S<=2 MSACol2 / S<=4 MSARow / opm_fold backward
//    (owned by M6-6: evo_trunk_msa_bwd.cc)
// ----------------------------------------------------------------------------

// Runtime probe for fused S<=2 MSACol2 / S<=4 MSARow / opm_fold kernels
// (drives kCapMsaS2Fused = 0x4000000). Stubbed false at M6-ABI base;
// lit true by M6-6.
bool MsaS2FusedAvailable();

// Fused S<=2 MSA Column attention backward entry point.
// inputs: caller-defined exact checkpoint bundle documented by M6-6 in
// evo_trunk_msa_bwd.cc.
std::vector<mlx::core::array> RunMsaCol2FusedBackward(
    const std::vector<mlx::core::array>& inputs,
    int T,
    int S,
    int N,
    bool mask_batched);

// Fused S<=4 MSA Row attention backward entry point.
// inputs: caller-defined exact checkpoint bundle documented by M6-6 in
// evo_trunk_msa_bwd.cc.
std::vector<mlx::core::array> RunMsaRowS4FusedBackward(
    const std::vector<mlx::core::array>& inputs,
    int T,
    int S,
    int N,
    bool mask_batched,
    float drop_rate);

// Fused OPM fold backward entry point.
// inputs: caller-defined exact checkpoint bundle documented by M6-6 in
// evo_trunk_msa_bwd.cc.
mlx::core::array RunOpmFoldBackward(
    const std::vector<mlx::core::array>& inputs,
    int T,
    int S,
    int N,
    bool inv_norm_batched);

}  // namespace metaljax

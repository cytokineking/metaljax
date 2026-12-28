#pragma once

#include <cstdint>
#include <vector>

#include "evo_trunk_tape.h"
#include "mlx/mlx.h"

namespace metaljax {

// ============================================================================
// Wave M4 (fbc11) frozen internal hook interfaces.
//
// File ownership boundaries:
//   - M4-1: m4_dropout.cc, evo_trunk_fwd.cc, evo_trunk_bwd.cc,
//           evo_trunk_msa_bwd.cc
//   - M4-2: m4_tape_policy.cc, evo_trunk_metal.cc
//   - M4-3: m4_trimul_post.cc, tri_mul.cc
//   - M4-4: ipa_metal.cc (fused-LN raw-BF16 Flash-IPA)
// ============================================================================

// ----------------------------------------------------------------------------
// 1. Compact exact broadcast pair dropout masks (owned by M4-1: m4_dropout.cc)
// ----------------------------------------------------------------------------

// Runtime probe for compact exact pair dropout mask generation.
bool EvoTrunkM4DropoutAvailable();

// Generates compact uint8 [T, 4, N, 128] keep masks for the 4 pair sites:
//   site 0: tm_out   (kEvoSlotTmOut = 5)
//   site 1: tm_in    (kEvoSlotTmIn = 6)
//   site 2: ta_start (kEvoSlotTaStart = 7)
//   site 3: ta_end   (kEvoSlotTaEnd = 8)
// Matches exact JAX 0.11.2 Threefry2x32-20 counter order and `u < keep_rate`
// (240 KiB/block at N=480). `rng_b` is the per-block uint32 key slice
// ([10, 2] unbatched or [T, 10, 2] batched).
mlx::core::array GenerateBlockPairKeepMasks(int T,
                                            int N,
                                            const mlx::core::array& rng_b,
                                            float drop_rate_pair,
                                            bool use_dropout);

// Wave M7-2 indexed keep-mask generators (implemented in m4_dropout.cc).
// Counters use orig_idx_i32[compact_idx] so PRNG matches uncompacted execution.
mlx::core::array GenerateBlockPairKeepMasksIndexed(
    int T,
    int N_eff,
    const mlx::core::array& rng_b,
    float drop_rate_pair,
    bool use_dropout,
    const mlx::core::array& orig_idx_i32);

mlx::core::array GenerateBlockMsaRowKeepMaskIndexed(
    int T,
    int N_eff,
    const mlx::core::array& rng_msa_row,
    float drop_rate_msa,
    bool use_dropout,
    const mlx::core::array& orig_idx_i32);

// ----------------------------------------------------------------------------
// 2. Governor-aware trunk tape policy (owned by M4-2: m4_tape_policy.cc)
// ----------------------------------------------------------------------------

struct EvoTrunkBudgetPlan {
  std::vector<EvoTapeTier> tiers;
  uint64_t effective_target_bytes = 0;
  uint64_t pressure_sync_bytes = 0;
  uint64_t planned_tape_bytes = 0;
  int eval_every_fwd = 1;
  int eval_every_bwd = 1;
};

// Runtime probe for governor-aware trunk tape policy (drives
// kCapFbc11GovernorTrunk = 0x40000 in metaljax_fbc_kernels_abi).
bool EvoTrunkM4TapePolicyAvailable();

// Combined M4 trunk capability probe (advertises kCapFbc11GovernorTrunk =
// 0x40000; delegates to EvoTrunkM4TapePolicyAvailable()).
bool EvoTrunkM4Available();

// Returns true when unused multimer pair_in must be retained on tape.
bool ShouldSavePairIn(bool opm_first, EvoTapeTier tier);

// Computes per-block tape tiers, effective memory target, dynamic pressure-sync
// threshold, and fwd/bwd eval cadences. When prune_t4_ln is true, M4-2 may
// prune redundant T4 LayerNorm inputs from the budget estimate/plan.
EvoTrunkBudgetPlan PlanEvoTrunkBudgeted(int num_blocks,
                                        int T,
                                        int S,
                                        int N,
                                        EvoTapeTier requested,
                                        bool pair_only,
                                        bool prune_t4_ln,
                                        bool opm_first = false);

// Resolves the dynamic pressure-sync byte threshold for the current host
// memory state given a precomputed budget plan.
uint64_t ResolveDynamicPressureSyncBytes(const EvoTrunkBudgetPlan& plan);

// Returns true when process footprint >= pressure_sync_bytes or the runtime
// memory governor (g_gov / governor_sample) reports active pressure.
bool IsGovernorUnderMemoryPressure(uint64_t pressure_sync_bytes);

// ----------------------------------------------------------------------------
// 3. Fused TriMul Out/Gate + Post-Op (owned by M4-3: m4_trimul_post.cc)
// ----------------------------------------------------------------------------

// Runtime probe for fused TriMul out/gate + post-op kernels (advertises
// kCapFbc11TriMulOutPost = 0x80000 in metaljax_fbc_kernels_abi).
bool TriMulOutPostAvailable();

// Fused TriMul out/gate projections + bias + sigmoid + dropout + residual add
// (+ optional next LayerNorm + optional feat_2d projection).
// Matches evo_trunk_fwd.cc RunPairPost mode 0 (!write_proj4) and mode 1
// (write_proj4).
//
// inputs (exact positional order):
//   pair_in, y_ln, tm_ln, w_o, b_o, w_go, b_go, next_ln_s, next_ln_o,
//   [feat_2d_w if write_proj4],
//   [mask_u8_or_rng_key]
// When use_precomputed_mask is true, mask_u8_or_rng_key is a compact uint8
// broadcast keep mask; otherwise it is a uint32 Threefry2x32-20 key.
//
// Returns:
//   {pair_out, [next_ln_out if has_next_ln], [proj4_out if write_proj4]}
std::vector<mlx::core::array> TriMulV2OutPostForward(
    const std::vector<mlx::core::array>& inputs,
    bool has_next_ln,
    bool write_proj4,
    bool use_precomputed_mask,
    float drop_rate,
    float eps);

// Backward pass for fused TriMul out/gate + post-op.
//
// inputs (exact positional order):
//   d_pair_out, d_next_ln_out, d_proj4_opt, pair_in, y_or_yt, tm_ln,
//   w_o, b_o, w_go, b_go, next_ln_s, next_ln_o, feat_2d_w_opt,
//   mask_u8_or_rng_key,
//   [center_ln_s, center_ln_o, center_ln_stats if fuse_yt_transpose]
// When fuse_yt_transpose is true, y_or_yt is transposed Yt [T*C, N, N] and
// the kernel fuses the Center LayerNorm + transpose forward recompute;
// otherwise y_or_yt is Y_ln [..., N, N, C].
// `incoming` selects outgoing (false) vs incoming (true) TriMul layout.
//
// Returns:
//   {d_pair_in, d_y_ln_or_yt, d_tm_ln_from_gate}
std::vector<mlx::core::array> TriMulV2OutPostBackward(
    const std::vector<mlx::core::array>& inputs,
    bool incoming,
    bool fuse_yt_transpose,
    bool use_precomputed_mask,
    float drop_rate,
    float eps);

}  // namespace metaljax

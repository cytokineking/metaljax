#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "evo_trunk_tape.h"
#include "mlx/mlx.h"

namespace metaljax {

struct M7T0TrunkScratch;

// Shared AF2-Multimer v3 Evoformer trunk slab ABI constants (must match
// bindcraft/_metal_trunk.py and evo_trunk_metal.cc).
constexpr int64_t kEvoTrunkCm = 256;
constexpr int64_t kEvoTrunkCz = 128;
constexpr int64_t kEvoTrunkCopm = 32;
constexpr int64_t kEvoTrunkHmsa = 8;
constexpr int64_t kEvoTrunkDmsa = 32;
constexpr int64_t kEvoTrunkHtri = 4;
constexpr int64_t kEvoTrunkDtri = 32;
constexpr int64_t kEvoTrunkHmt = 1024;
constexpr int64_t kEvoTrunkHpt = 512;

constexpr int64_t EvoTrunkAlign128(int64_t n) { return ((n + 127) / 128) * 128; }
constexpr int64_t EvoTrunkAlign64(int64_t n) { return ((n + 63) / 64) * 64; }

struct EvoBf16BlockOffsets {
  int64_t opm_w_lr = 0;            // [256, 64]
  int64_t opm_out_w_ecf = 0;       // [32, 4096]
  int64_t msa_row_feat_2d_w = 0;   // [128, 8]
  int64_t msa_row_w_qkvg = 0;      // [256, 1024] (q pre-scaled by bf16(32^-0.5))
  int64_t msa_row_w_o = 0;         // [256, 256]
  int64_t msa_row_gb = 0;          // [256]
  int64_t msa_col_w_qkvg = 0;      // [256, 1024] (q UNSCALED for exact S=2 f32 scale)
  int64_t msa_col_w_o = 0;         // [256, 256]
  int64_t msa_col_gb = 0;          // [256]
  int64_t msa_trans_w1 = 0;        // [256, 1024]
  int64_t msa_trans_b1 = 0;        // [1024]
  int64_t msa_trans_w2 = 0;        // [1024, 256]
  int64_t msa_trans_b2 = 0;        // [256]
  int64_t tm_out_w_pg4 = 0;        // [128, 512]
  int64_t tm_out_b_pg4 = 0;        // [512]
  int64_t tm_out_w_o = 0;          // [128, 128]
  int64_t tm_out_w_go = 0;         // [128, 128]
  int64_t tm_in_w_pg4 = 0;         // [128, 512]
  int64_t tm_in_b_pg4 = 0;         // [512]
  int64_t tm_in_w_o = 0;           // [128, 128]
  int64_t tm_in_w_go = 0;          // [128, 128]
  int64_t ta_start_feat_2d_w = 0;  // [128, 4]
  int64_t ta_start_w_qkvg = 0;     // [128, 512] (q pre-scaled)
  int64_t ta_start_w_o = 0;        // [128, 128]
  int64_t ta_start_gb = 0;         // [128]
  int64_t ta_end_feat_2d_w = 0;    // [128, 4]
  int64_t ta_end_w_qkvg = 0;       // [128, 512] (q pre-scaled)
  int64_t ta_end_w_o = 0;          // [128, 128]
  int64_t ta_end_gb = 0;           // [128]
  int64_t pair_trans_w1 = 0;       // [128, 512]
  int64_t pair_trans_b1 = 0;       // [512]
  int64_t pair_trans_w2 = 0;       // [512, 128]
  int64_t pair_trans_b2 = 0;       // [128]
  int64_t stride = 0;
};

constexpr EvoBf16BlockOffsets MakeEvoBf16Offsets() {
  EvoBf16BlockOffsets o{};
  int64_t c = 0;
  auto take = [&](int64_t n) {
    int64_t r = c;
    c += EvoTrunkAlign128(n);
    return r;
  };
  o.opm_w_lr = take(kEvoTrunkCm * 2 * kEvoTrunkCopm);
  o.opm_out_w_ecf = take(kEvoTrunkCopm * kEvoTrunkCopm * kEvoTrunkCz);
  o.msa_row_feat_2d_w = take(kEvoTrunkCz * kEvoTrunkHmsa);
  o.msa_row_w_qkvg = take(kEvoTrunkCm * 4 * kEvoTrunkHmsa * kEvoTrunkDmsa);
  o.msa_row_w_o = take(kEvoTrunkCm * kEvoTrunkCm);
  o.msa_row_gb = take(kEvoTrunkCm);
  o.msa_col_w_qkvg = take(kEvoTrunkCm * 4 * kEvoTrunkHmsa * kEvoTrunkDmsa);
  o.msa_col_w_o = take(kEvoTrunkCm * kEvoTrunkCm);
  o.msa_col_gb = take(kEvoTrunkCm);
  o.msa_trans_w1 = take(kEvoTrunkCm * kEvoTrunkHmt);
  o.msa_trans_b1 = take(kEvoTrunkHmt);
  o.msa_trans_w2 = take(kEvoTrunkHmt * kEvoTrunkCm);
  o.msa_trans_b2 = take(kEvoTrunkCm);
  o.tm_out_w_pg4 = take(kEvoTrunkCz * 4 * kEvoTrunkCz);
  o.tm_out_b_pg4 = take(4 * kEvoTrunkCz);
  o.tm_out_w_o = take(kEvoTrunkCz * kEvoTrunkCz);
  o.tm_out_w_go = take(kEvoTrunkCz * kEvoTrunkCz);
  o.tm_in_w_pg4 = take(kEvoTrunkCz * 4 * kEvoTrunkCz);
  o.tm_in_b_pg4 = take(4 * kEvoTrunkCz);
  o.tm_in_w_o = take(kEvoTrunkCz * kEvoTrunkCz);
  o.tm_in_w_go = take(kEvoTrunkCz * kEvoTrunkCz);
  o.ta_start_feat_2d_w = take(kEvoTrunkCz * kEvoTrunkHtri);
  o.ta_start_w_qkvg = take(kEvoTrunkCz * 4 * kEvoTrunkHtri * kEvoTrunkDtri);
  o.ta_start_w_o = take(kEvoTrunkCz * kEvoTrunkCz);
  o.ta_start_gb = take(kEvoTrunkCz);
  o.ta_end_feat_2d_w = take(kEvoTrunkCz * kEvoTrunkHtri);
  o.ta_end_w_qkvg = take(kEvoTrunkCz * 4 * kEvoTrunkHtri * kEvoTrunkDtri);
  o.ta_end_w_o = take(kEvoTrunkCz * kEvoTrunkCz);
  o.ta_end_gb = take(kEvoTrunkCz);
  o.pair_trans_w1 = take(kEvoTrunkCz * kEvoTrunkHpt);
  o.pair_trans_b1 = take(kEvoTrunkHpt);
  o.pair_trans_w2 = take(kEvoTrunkHpt * kEvoTrunkCz);
  o.pair_trans_b2 = take(kEvoTrunkCz);
  o.stride = c;
  return o;
}

constexpr EvoBf16BlockOffsets kEvoBf16Off = MakeEvoBf16Offsets();
static_assert(kEvoBf16Off.stride == 1824384, "BF16 slab stride mismatch");

struct EvoF32BlockOffsets {
  int64_t opm_ln_s = 0;         // [256]
  int64_t opm_ln_o = 0;         // [256]
  int64_t opm_b_lr = 0;         // [64]
  int64_t opm_b_out = 0;        // [128]
  int64_t msa_row_qln_s = 0;    // [256]
  int64_t msa_row_qln_o = 0;    // [256]
  int64_t msa_row_zln_s = 0;    // [128]
  int64_t msa_row_zln_o = 0;    // [128]
  int64_t msa_row_b_o = 0;      // [256]
  int64_t msa_col_qln_s = 0;    // [256]
  int64_t msa_col_qln_o = 0;    // [256]
  int64_t msa_col_b_o = 0;      // [256]
  int64_t msa_trans_ln_s = 0;   // [256]
  int64_t msa_trans_ln_o = 0;   // [256]
  int64_t tm_out_in_ln_s = 0;   // [128]
  int64_t tm_out_in_ln_o = 0;   // [128]
  int64_t tm_out_c_ln_s = 0;    // [128]
  int64_t tm_out_c_ln_o = 0;    // [128]
  int64_t tm_out_b_o = 0;       // [128]
  int64_t tm_out_b_go = 0;      // [128]
  int64_t tm_in_in_ln_s = 0;    // [128]
  int64_t tm_in_in_ln_o = 0;    // [128]
  int64_t tm_in_c_ln_s = 0;     // [128]
  int64_t tm_in_c_ln_o = 0;     // [128]
  int64_t tm_in_b_o = 0;        // [128]
  int64_t tm_in_b_go = 0;       // [128]
  int64_t ta_start_ln_s = 0;    // [128]
  int64_t ta_start_ln_o = 0;    // [128]
  int64_t ta_start_b_o = 0;     // [128]
  int64_t ta_end_ln_s = 0;      // [128]
  int64_t ta_end_ln_o = 0;      // [128]
  int64_t ta_end_b_o = 0;       // [128]
  int64_t pair_trans_ln_s = 0;  // [128]
  int64_t pair_trans_ln_o = 0;  // [128]
  int64_t stride = 0;
};

constexpr EvoF32BlockOffsets MakeEvoF32Offsets() {
  EvoF32BlockOffsets o{};
  int64_t c = 0;
  auto take = [&](int64_t n) {
    int64_t r = c;
    c += EvoTrunkAlign64(n);
    return r;
  };
  o.opm_ln_s = take(kEvoTrunkCm);
  o.opm_ln_o = take(kEvoTrunkCm);
  o.opm_b_lr = take(2 * kEvoTrunkCopm);
  o.opm_b_out = take(kEvoTrunkCz);
  o.msa_row_qln_s = take(kEvoTrunkCm);
  o.msa_row_qln_o = take(kEvoTrunkCm);
  o.msa_row_zln_s = take(kEvoTrunkCz);
  o.msa_row_zln_o = take(kEvoTrunkCz);
  o.msa_row_b_o = take(kEvoTrunkCm);
  o.msa_col_qln_s = take(kEvoTrunkCm);
  o.msa_col_qln_o = take(kEvoTrunkCm);
  o.msa_col_b_o = take(kEvoTrunkCm);
  o.msa_trans_ln_s = take(kEvoTrunkCm);
  o.msa_trans_ln_o = take(kEvoTrunkCm);
  o.tm_out_in_ln_s = take(kEvoTrunkCz);
  o.tm_out_in_ln_o = take(kEvoTrunkCz);
  o.tm_out_c_ln_s = take(kEvoTrunkCz);
  o.tm_out_c_ln_o = take(kEvoTrunkCz);
  o.tm_out_b_o = take(kEvoTrunkCz);
  o.tm_out_b_go = take(kEvoTrunkCz);
  o.tm_in_in_ln_s = take(kEvoTrunkCz);
  o.tm_in_in_ln_o = take(kEvoTrunkCz);
  o.tm_in_c_ln_s = take(kEvoTrunkCz);
  o.tm_in_c_ln_o = take(kEvoTrunkCz);
  o.tm_in_b_o = take(kEvoTrunkCz);
  o.tm_in_b_go = take(kEvoTrunkCz);
  o.ta_start_ln_s = take(kEvoTrunkCz);
  o.ta_start_ln_o = take(kEvoTrunkCz);
  o.ta_start_b_o = take(kEvoTrunkCz);
  o.ta_end_ln_s = take(kEvoTrunkCz);
  o.ta_end_ln_o = take(kEvoTrunkCz);
  o.ta_end_b_o = take(kEvoTrunkCz);
  o.pair_trans_ln_s = take(kEvoTrunkCz);
  o.pair_trans_ln_o = take(kEvoTrunkCz);
  o.stride = c;
  return o;
}

constexpr EvoF32BlockOffsets kEvoF32Off = MakeEvoF32Offsets();
static_assert(kEvoF32Off.stride == 5568, "F32 slab stride mismatch");

// RNG slot mapping in rng_keys[..., num_blocks, 10, 2] (AF2-Multimer opm_first=True).
constexpr int64_t kEvoSlotMsaRow = 2;
constexpr int64_t kEvoSlotTmOut = 5;
constexpr int64_t kEvoSlotTmIn = 6;
constexpr int64_t kEvoSlotTaStart = 7;
constexpr int64_t kEvoSlotTaEnd = 8;

// Runtime availability probe for the native Metal Evoformer trunk T0 forward
// spike (advertises kCapFbc9NativeTrunk = 0x4000 in metaljax_fbc_kernels_abi).
bool EvoTrunkT0Available();

// Native Metal Evoformer trunk T0 forward pass (multi-block forward spike).
// xs = {msa_act, pair_act, msa_mask, pair_mask, bf16_weight_slab,
//       f32_weight_slab, rng_keys}
// Returns: {msa_out, pair_out} (matching msa_act and pair_act shapes/dtypes).
std::vector<mlx::core::array> EvoTrunkT0Forward(
    const std::vector<mlx::core::array>& xs,
    int64_t num_blocks,
    float dropout_rate_msa,
    float dropout_rate_pair,
    bool use_dropout,
    float eps);

// Extended T0 forward overload supporting optional 8th input use_dropout_u8
// plus pair_only / opm_first flags without breaking existing 6-arg callers.
std::vector<mlx::core::array> EvoTrunkT0Forward(
    const std::vector<mlx::core::array>& xs,
    int64_t num_blocks,
    float dropout_rate_msa,
    float dropout_rate_pair,
    bool use_dropout,
    float eps,
    bool pair_only,
    bool opm_first);

// Runtime availability probe for the native Metal differentiable Evoformer
// trunk (advertises kCapFbc10EvoTrunkGrad = 0x8000 in metaljax_fbc_kernels_abi).
// Stubbed false in M3-ABI base until M3-1/M3-2 land.
bool EvoTrunkGradAvailable();

// Differentiable native Metal Evoformer trunk forward pass.
// xs (8 arrays, supporting unbatched [S,N,256]/[N,N,128] and T-batched
// [T,S,N,256]/[T,N,N,128]):
//   {msa, pair, msa_mask, pair_mask, bf16_slab, f32_slab, rng_keys,
//    use_dropout_u8}
// Shared unbatched slabs [B, stride]; rng_keys [B,10,2] or [T,B,10,2];
// dynamic device scalar use_dropout_u8 [1] (or scalar).
// Returns (3 arrays): {msa_out, pair_out, tape_token_u64x2 [2] uint64}.
std::vector<mlx::core::array> EvoTrunkGradForward(
    const std::vector<mlx::core::array>& xs,
    int64_t num_blocks,
    int requested_tier,
    bool pair_only,
    bool opm_first,
    bool consume_once,
    float dropout_rate_msa,
    float dropout_rate_pair,
    float eps);

// Differentiable native Metal Evoformer trunk backward pass.
// xs (9 arrays):
//   {d_msa_out, d_pair_out, msa_mask, pair_mask, bf16_slab, f32_slab,
//    rng_keys, use_dropout_u8, tape_token_u64x2}
// Returns (2 arrays): {d_msa_in, d_pair_in}.
std::vector<mlx::core::array> EvoTrunkGradBackward(
    const std::vector<mlx::core::array>& xs,
    int64_t num_blocks,
    bool pair_only,
    bool opm_first,
    float dropout_rate_msa,
    float dropout_rate_pair,
    float eps);

// Explicitly release a registered trunk tape entry (optional cleanup hook).
// Returns: {dummy_u8} (shape [1], uint8).
std::vector<mlx::core::array> EvoTrunkReleaseTape(
    const mlx::core::array& tape_token);

// Per-block context shared across M3-1 (evo_trunk_fwd.cc) and M3-2
// (evo_trunk_bwd.cc, evo_trunk_msa_bwd.cc) with zero header edits.
struct EvoTrunkBlockContext {
  int64_t block_idx = 0;
  int64_t T = 1;
  int64_t S = 0;
  int64_t N = 0;
  bool batched = false;
  bool pair_only = false;
  bool opm_first = true;
  bool use_dropout = false;
  float eff_dr_msa = 0.0f;
  float eff_dr_pair = 0.0f;
  float eps = 1e-5f;
  int64_t bf16_block_base = 0;
  int64_t f32_block_base = 0;
  std::optional<mlx::core::array> bf16_slab;
  std::optional<mlx::core::array> f32_slab;
  std::optional<mlx::core::array> rng_b;
  std::optional<mlx::core::array> eps_arr;
  std::optional<mlx::core::array> opm_inv_norm;
  std::optional<mlx::core::array> safe_msa_row_bias;
  std::optional<mlx::core::array> msa_row_valid;
  std::optional<mlx::core::array> safe_pair_row_bias;
  std::optional<mlx::core::array> pair_row_valid;
  std::optional<mlx::core::array> safe_pair_col_bias;
  std::optional<mlx::core::array> pair_col_valid;
  std::optional<mlx::core::array> msa_col_raw_bias;
  std::optional<mlx::core::array> msa_mask_s2_sanitized;
  std::optional<mlx::core::array> orig_idx;
};

// Implemented by M3-1 in evo_trunk_fwd.cc.
void RunEvoBlockForward(const EvoTrunkBlockContext& ctx,
                        mlx::core::array& msa,
                        mlx::core::array& pair,
                        const mlx::core::array& msa_mask,
                        const mlx::core::array& pair_mask,
                        EvoTapeTier save_tier,
                        EvoTrunkBlockTape* tape_out);

// M7-INT extended forward entry supporting M7T0TrunkScratch reuse and
// cross-block monomer PairTrans+AddRes+LN+proj8 epilogue chaining.
void RunEvoBlockForwardWithM7(
    const EvoTrunkBlockContext& ctx,
    mlx::core::array& msa,
    mlx::core::array& pair,
    const mlx::core::array& msa_mask,
    const mlx::core::array& pair_mask,
    EvoTapeTier save_tier,
    EvoTrunkBlockTape* tape_out,
    const M7T0TrunkScratch* m7_scratch,
    std::optional<mlx::core::array>* precomputed_msa_row_bias_io,
    int64_t next_bf16_block_base,
    int64_t next_f32_block_base);

// Implemented by M3-2 in evo_trunk_bwd.cc.
void RunEvoBlockPairBackward(const EvoTrunkBlockContext& ctx,
                             const EvoTrunkBlockTape& tape,
                             const mlx::core::array& pair_mask,
                             mlx::core::array& d_pair,
                             mlx::core::array& d_msa_row_bias_out);

// Implemented by M3-2 in evo_trunk_msa_bwd.cc.
void RunEvoBlockMsaOpmBackward(const EvoTrunkBlockContext& ctx,
                               const EvoTrunkBlockTape& tape,
                               const mlx::core::array& msa_mask,
                               const mlx::core::array& d_msa_row_bias,
                               mlx::core::array& d_msa,
                               mlx::core::array& d_pair);

}  // namespace metaljax

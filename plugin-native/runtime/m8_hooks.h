#pragma once

#include <cstdint>
#include <vector>

#include "m7_hooks.h"
#include "mlx/mlx.h"

namespace metaljax {

// ============================================================================
// Wave M8 (fbc15) frozen internal hook interfaces.
//
// Strictly file-disjoint ownership boundaries:
//   - M8-1: m8_rng_pack.cc, runtime.cc, memory.cc
//           (tape-aware flush_bound, active-mem async_keep1, dynamic
//            auto-governor + XNU reap poll, native 1-dispatch
//            metal_pack_evo_rng_keys)
//   - M8-2: flash_tri_attn.cc
//           (4H-coop KvOnly Fwd BQ=32 N>=160 + TriAttn-MW Bwd v2
//            R_W=8, R_B=2, QT=1, S=2/1 + QkvFg small-N swizzle)
//   - M8-3: tri_mul.cc, m4_trimul_post.cc, m5_triattn_post.cc
//           (TriMul v3-Bwd static-MPP + zero-stats Yt + fused OutPostBwd->dYt
//            + fused + d_from_gate + m5_triattn_post V3)
//   - M8-4: m8_triattn_prep.cc (+ pair_in multimer tape diet & Mode-1
//            direct-tape LowerCache hydration)
// ============================================================================

// Wave M8 64-bit capability bit constants for metaljax_fbc_kernels_abi_v2().
// At M8-ABI base (atop fbc14 54b64d4), bits 34..37 remain OFF until lit by
// their track probes, so caps_v2 remains 0x2dffffbff.
constexpr uint64_t kCapM8PoolRng = (1ULL << 34);       // 0x0400000000ULL (M8-1)
constexpr uint64_t kCapM8TriAttnV2 = (1ULL << 35);     // 0x0800000000ULL (M8-2)
constexpr uint64_t kCapM8TriMulPostV3 = (1ULL << 36);  // 0x1000000000ULL (M8-3)
constexpr uint64_t kCapM8PrepTape = (1ULL << 37);      // 0x2000000000ULL (M8-4)

// ----------------------------------------------------------------------------
// 1. Pool / Auto-Governor / Native RNG Key Packing
//    (owned by M8-1: m8_rng_pack.cc, runtime.cc, memory.cc)
// ----------------------------------------------------------------------------

// Runtime probe for M8-1 (drives kCapM8PoolRng = 1ULL << 34).
// Defined in m8_rng_pack.cc; stubbed false at M8-ABI base.
bool M8PoolRngAvailable();

// Tracks peak externally-retained live bytes (e.g. Evoformer tape / arena)
// so flush_bound and async_keep1 can account for them. Stubbed in runtime.cc.
void RecordExternalLivePeak(uint64_t bytes);

// Recomputes dynamic auto-governor memory budget / pressure thresholds
// (e.g. polling XNU reclaim pressure). Stubbed in memory.cc.
void RefreshAutoGovernorBudget();

// Native 1-dispatch Evoformer RNG key packer (opcode kPackEvoRngKeys /
// target metaljax_pack_evo_rng_keys). Produces packed keys for
// (num_blocks, num_subkeys_per_block) and optionally writes the next RNG key
// to carry_out when non-null. Defined in m8_rng_pack.cc.
mlx::core::array PackEvoRngKeysMetal(const mlx::core::array& key,
                                     int num_blocks,
                                     int num_subkeys_per_block,
                                     mlx::core::array* carry_out);

// ----------------------------------------------------------------------------
// 2. 4H-Coop KvOnly Fwd & TriAttn-MW Bwd v2
//    (owned by M8-2: flash_tri_attn.cc)
// ----------------------------------------------------------------------------

// Runtime probe for M8-2 (drives kCapM8TriAttnV2 = 1ULL << 35).
// Defined in flash_tri_attn.cc; stubbed false at M8-ABI base.
bool M8TriAttnV2Available();

// Returns true when the 4H-cooperative KV-only Flash TriAttn forward path
// is eligible for (T, N, H, D). Defined in flash_tri_attn.cc.
bool TriAttnKvOnlyCoopEligible(int T, int N, int H, int D);

// 4H-cooperative KV-only Flash TriAttn forward bridge matching
// FlashTriAttnKvOnlyForward positional ABI:
//   inputs = {normed, kv, w_q, w_g, gb, mask_bias, pair_bias}
// Returns {out} if !save_lse else {out, lse}.
std::vector<mlx::core::array> FlashTriAttnKvOnlyCoopForward(
    const std::vector<mlx::core::array>& inputs,
    int num_heads,
    int head_dim,
    float scale,
    bool save_lse);

// ----------------------------------------------------------------------------
// 3. TriMul v3-Bwd static-MPP + fused OutPostBwd->dYt + fused + d_from_gate
//    (owned by M8-3: tri_mul.cc, m4_trimul_post.cc, m5_triattn_post.cc)
// ----------------------------------------------------------------------------

// Runtime probe for M8-3 (drives kCapM8TriMulPostV3 = 1ULL << 36).
// Defined in tri_mul.cc; stubbed false at M8-ABI base.
bool M8TriMulPostV3Available();

// TriMul v2 forward with skip_y_ln=true AND suppressed tm_v2_yt_ln_stats
// (returns {dummy, At_or_dummy, Bt_or_dummy, Yt, empty {0} f32 stats} for
// both nosave=false and nosave=true). Defined in tri_mul.cc.
std::vector<mlx::core::array> TriMulV2ForwardV3ZeroStats(
    const std::vector<mlx::core::array>& inputs,
    bool incoming,
    bool has_b_pg4,
    bool has_ln_offset,
    float eps,
    bool nosave);

struct TriMulV2OutPostBwdResult {
  mlx::core::array d_pair_in;
  mlx::core::array d_yt;
  mlx::core::array d_tm_ln_from_gate;
};

// Fused TriMul v2 out/gate + post-op backward emitting transposed d_yt
// directly (zero intermediate y_ln / d_y_ln). Positional inputs match
// TriMulV2OutPostBackward(..., fuse_yt_transpose=true, ...).
// Defined in m4_trimul_post.cc.
TriMulV2OutPostBwdResult RunTriMulV2OutPostBackwardFusedDYt(
    const std::vector<mlx::core::array>& inputs,
    bool incoming,
    bool use_precomputed_mask,
    float drop_rate,
    float eps);

// Fused TriMul v3 backward (static-MPP, zero-stats Yt optional) adding
// d_from_gate into d_normed in-kernel. Positional inputs match
// TriMulV2Backward; set input_is_dyt=true when inputs[0] is pre-transposed
// dYt [T*C, N, N] (e.g. from RunTriMulV2OutPostBackwardFusedDYt), or false
// when inputs[0] is row-major dy_ln [..., N, N, C]. Defined in tri_mul.cc.
mlx::core::array RunTriMulV2BackwardV3FusedAdd(
    const std::vector<mlx::core::array>& inputs,
    const mlx::core::array& d_from_gate,
    bool incoming,
    bool has_b_pg4 = true,
    float eps = 1e-5f,
    bool input_is_dyt = false);

// ----------------------------------------------------------------------------
// 4. TriAttn Bwd Prep & Multimer Tape Diet / LowerCache Mode-1 Hydration
//    (owned by M8-4: m8_triattn_prep.cc)
// ----------------------------------------------------------------------------

// Runtime probe for M8-4 (drives kCapM8PrepTape = 1ULL << 37).
// Defined in m8_triattn_prep.cc; stubbed false at M8-ABI base.
bool M8PrepTapeAvailable();

// Fused d_normed = d_normed_g + d_qkv @ (trans_w ? w_qkv^T : w_qkv) for C=128.
// Defined in m8_triattn_prep.cc.
mlx::core::array RunDQkvAddNormedC128(const mlx::core::array& d_qkv,
                                      const mlx::core::array& w_qkv,
                                      const mlx::core::array& d_normed_g,
                                      bool trans_w);

struct TriAttnBwdPrepResult {
  mlx::core::array qkv;
  mlx::core::array bias;
  mlx::core::array bias_t;
  mlx::core::array g_attn;
  mlx::core::array l_eff_d;
  mlx::core::array d_normed_g;
};

// Fused LN + proj4 + QkvFg backward prep bundle.
// Defined in m8_triattn_prep.cc.
TriAttnBwdPrepResult RunLnProj4QkvFgBwdPrep(
    const std::vector<mlx::core::array>& inputs,
    int num_heads,
    int head_dim,
    float scale,
    float eps);

}  // namespace metaljax

#include "evo_trunk_metal.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

#include "flash_tri_attn.h"
#include "m4_hooks.h"
#include "m5_hooks.h"
#include "m7_hooks.h"
#include "m8_hooks.h"
#include "m9_hooks.h"
#include "m10_hooks.h"
#include "mlx/mlx.h"
#include "program.h"

namespace metaljax {
namespace {

namespace mx = mlx::core;

bool ReadUseDropoutU8(const mx::array& flag, float dr_msa, float dr_pair) {
  if (dr_msa <= 0.0f && dr_pair <= 0.0f) return false;
  mx::array f = mx::contiguous(flag);
  f.eval();
  if (f.size() != 1) {
    throw std::invalid_argument(
        "EvoTrunkT0Forward: use_dropout_u8 must have exactly 1 element");
  }
  if (f.dtype() == mx::bool_) return f.data<bool>()[0];
  if (f.dtype() == mx::uint8) return f.data<uint8_t>()[0] != 0;
  if (f.dtype() == mx::int8) return f.data<int8_t>()[0] != 0;
  mx::array u = mx::contiguous(mx::astype(f, mx::uint8));
  u.eval();
  return u.data<uint8_t>()[0] != 0;
}

std::pair<mx::array, mx::array> BuildSafeMaskBias(const mx::array& mask_f32,
                                                  int Tm, int B, int N,
                                                  bool batched) {
  mx::array m = batched ? mx::reshape(mask_f32, {Tm, B, N})
                        : mx::reshape(mask_f32, {B, N});
  mx::array valid = mx::greater(m, mx::array(0.5f, mx::float32));
  mx::array raw_bias = mx::multiply(
      mx::array(1.0e9f, mx::float32),
      mx::subtract(m, mx::array(1.0f, mx::float32)));
  mx::array has_valid = mx::any(valid, /*axis=*/-1, /*keepdims=*/true);
  mx::array col_idx = batched ? mx::reshape(mx::arange(N, mx::int32), {1, 1, N})
                              : mx::reshape(mx::arange(N, mx::int32), {1, N});
  mx::array fallback = mx::where(
      mx::equal(col_idx, mx::array(0, mx::int32)),
      mx::array(0.0f, mx::float32), mx::array(-1.0e9f, mx::float32));
  mx::array safe_bias = mx::where(has_valid, raw_bias, fallback);
  if (batched) {
    return {mx::reshape(mx::astype(safe_bias, mx::bfloat16), {Tm, B, 1, 1, N}),
            mx::reshape(mx::astype(has_valid, mx::bfloat16), {Tm, B})};
  }
  return {mx::reshape(mx::astype(safe_bias, mx::bfloat16), {B, 1, 1, N}),
          mx::reshape(mx::astype(has_valid, mx::bfloat16), {B})};
}

struct VariantKey {
  uint64_t hi = 0;
  uint64_t lo = 0;
  bool operator==(const VariantKey& o) const noexcept {
    return hi == o.hi && lo == o.lo;
  }
};

struct VariantKeyHash {
  size_t operator()(const VariantKey& k) const noexcept {
    uint64_t h = k.hi ^ (k.lo + 0x9e3779b97f4a7c15ULL + (k.hi << 6) + (k.hi >> 2));
    return std::hash<uint64_t>{}(h);
  }
};

uint64_t EncodeShapeSelectors(int T, int N) {
  const uint64_t un = static_cast<uint64_t>(std::max(N, 0));
  const uint64_t ut = static_cast<uint64_t>(std::max(T, 0));
  const uint64_t M = ut * un * un;
  uint64_t lo = (un & 0xFFFFFu);
  lo |= (ut & 0xFFFFFu) << 20;
  lo |= (M & 31ULL) << 40;
  lo |= static_cast<uint64_t>(N <= 160 ? 1 : 0) << 45;
  lo |= static_cast<uint64_t>(N < 256 ? 1 : 0) << 46;
  lo |= static_cast<uint64_t>(N <= 544 ? 1 : 0) << 47;
  lo |= static_cast<uint64_t>(N <= 704 ? 1 : 0) << 48;
  lo |= static_cast<uint64_t>(N < 704 ? 1 : 0) << 49;
  lo |= static_cast<uint64_t>((N & 31) == 0 ? 1 : 0) << 50;
  lo |= static_cast<uint64_t>((M & 15) == 0 ? 1 : 0) << 51;
  lo |= static_cast<uint64_t>((M & 31) == 0 ? 1 : 0) << 52;
  return lo;
}

std::mutex g_proven_mu;
std::unordered_set<VariantKey, VariantKeyHash> g_proven_variants;

bool IsVariantProven(const VariantKey& key) {
  std::lock_guard<std::mutex> lock(g_proven_mu);
  return g_proven_variants.count(key) != 0;
}

void MarkVariantProven(const VariantKey& key) {
  std::lock_guard<std::mutex> lock(g_proven_mu);
  g_proven_variants.insert(key);
}

VariantKey MakeT0VariantKey(int T, int S, int N, bool batched, bool pair_only,
                            bool opm_first, bool dr_msa, bool dr_pair,
                            bool use_nax_pt, bool mask_batched,
                            bool rng_batched, bool used_monomer_epilogue,
                            bool desync_enabled) {
  const uint64_t s_mode =
      pair_only ? 3ull : (S == 1 ? 0ull : (S == 2 ? 1ull : 2ull));
  const uint64_t tm_regime = (N < 256) ? 0ull : ((N < 704) ? 1ull : 2ull);
  const bool m_align32 =
      ((static_cast<uint64_t>(T) * static_cast<uint64_t>(N) *
        static_cast<uint64_t>(N)) %
       32ULL) == 0ULL;
  uint64_t k = s_mode;
  k |= static_cast<uint64_t>((N & 7) == 0 ? 1 : 0) << 2;
  k |= static_cast<uint64_t>(((N * N) & 63) == 0 ? 1 : 0) << 3;
  k |= static_cast<uint64_t>(use_nax_pt ? 1 : 0) << 4;
  k |= static_cast<uint64_t>(dr_msa ? 1 : 0) << 5;
  k |= static_cast<uint64_t>(dr_pair ? 1 : 0) << 6;
  k |= static_cast<uint64_t>(batched ? 1 : 0) << 7;
  k |= static_cast<uint64_t>(pair_only ? 1 : 0) << 8;
  k |= static_cast<uint64_t>(opm_first ? 1 : 0) << 9;
  k |= static_cast<uint64_t>(mask_batched ? 1 : 0) << 10;
  k |= static_cast<uint64_t>(rng_batched ? 1 : 0) << 11;
  k |= static_cast<uint64_t>((N & 31) == 0 ? 1 : 0) << 12;
  k |= tm_regime << 13;
  k |= static_cast<uint64_t>(m_align32 ? 1 : 0) << 15;
  k |= static_cast<uint64_t>(used_monomer_epilogue ? 1 : 0) << 16;
  k |= static_cast<uint64_t>(M9PairTransMppV2Available() ? 1 : 0) << 17;
  k |= static_cast<uint64_t>(M8TriAttnV2Available() ? 1 : 0) << 18;
  k |= static_cast<uint64_t>(M8TriMulPostV3Available() ? 1 : 0) << 19;
  k |= static_cast<uint64_t>(TriMulOutPostAvailable() ? 1 : 0) << 20;
  k |= static_cast<uint64_t>(TriAttnOutPostAvailable() ? 1 : 0) << 21;
  k |= static_cast<uint64_t>(desync_enabled ? 1 : 0) << 22;
  k |= static_cast<uint64_t>(M10SlimTapeEnvEnabled() ? 1 : 0) << 23;
  return VariantKey{k, EncodeShapeSelectors(T, N)};
}

std::optional<mx::array> MakeOrigIdxIfNonIdentity(
    const NRealCompactionPlan& plan) {
  if (!plan.active || static_cast<int>(plan.real_indices.size()) != plan.N_pad) {
    return std::nullopt;
  }
  bool identity = true;
  for (int i = 0; i < plan.N_pad; ++i) {
    if (plan.real_indices[static_cast<size_t>(i)] != i) {
      identity = false;
      break;
    }
  }
  if (identity) return std::nullopt;
  return mx::array(plan.real_indices.data(), mx::Shape{plan.N_pad}, mx::int32);
}

bool UseM7MonomerEpilogueEnv() {
  const char* s = std::getenv("METALJAX_M7_MONOMER_EPILOGUE");
  return (!s || std::strcmp(s, "0") != 0) && M7MonomerEpilogueAvailable();
}

}  // namespace

bool EvoTrunkT0Available() { return Metal4NaxAvailable(); }

std::vector<mx::array> EvoTrunkT0Forward(
    const std::vector<mx::array>& xs,
    int64_t num_blocks,
    float dropout_rate_msa,
    float dropout_rate_pair,
    bool use_dropout,
    float eps) {
  return EvoTrunkT0Forward(xs, num_blocks, dropout_rate_msa, dropout_rate_pair,
                           use_dropout, eps, /*pair_only=*/false,
                           /*opm_first=*/true);
}

std::vector<mx::array> EvoTrunkT0Forward(
    const std::vector<mx::array>& xs,
    int64_t num_blocks,
    float dropout_rate_msa,
    float dropout_rate_pair,
    bool use_dropout,
    float eps,
    bool pair_only,
    bool opm_first) {
  if (xs.size() != 7 && xs.size() != 8) {
    throw std::invalid_argument(
        "EvoTrunkT0Forward: expected 7 or 8 inputs");
  }
  const mx::Dtype orig_msa_dt = xs[0].dtype();
  const mx::Dtype orig_pair_dt = xs[1].dtype();
  const mx::Dtype orig_msa_mask_dt = xs[2].dtype();

  mx::array msa_act = xs[0].dtype() == mx::bfloat16
                          ? mx::contiguous(xs[0])
                          : mx::contiguous(mx::astype(xs[0], mx::bfloat16));
  if ((static_cast<size_t>(msa_act.offset()) & 7u) != 0) {
    msa_act = fresh_copy(msa_act);
  }
  mx::array pair_act = xs[1].dtype() == mx::bfloat16
                           ? mx::contiguous(xs[1])
                           : mx::contiguous(mx::astype(xs[1], mx::bfloat16));
  if ((static_cast<size_t>(pair_act.offset()) & 7u) != 0) {
    pair_act = fresh_copy(pair_act);
  }
  mx::array msa_mask_in = mx::contiguous(xs[2]);
  mx::array pair_mask_f32 = xs[3].dtype() == mx::float32
                                ? mx::contiguous(xs[3])
                                : mx::contiguous(mx::astype(xs[3], mx::float32));
  mx::array bf16_slab = mx::contiguous(xs[4]);
  if ((static_cast<size_t>(bf16_slab.offset()) & 7u) != 0) {
    bf16_slab = fresh_copy(bf16_slab);
  }
  mx::array f32_slab = mx::contiguous(xs[5]);
  if ((static_cast<size_t>(f32_slab.offset()) & 15u) != 0) {
    f32_slab = fresh_copy(f32_slab);
  }
  mx::array rng_keys = mx::contiguous(xs[6]);

  const bool batched = (msa_act.ndim() == 4);
  if ((!batched && msa_act.ndim() != 3) || pair_act.ndim() != msa_act.ndim()) {
    throw std::invalid_argument(
        "EvoTrunkT0Forward: msa/pair must both be 3D or 4D");
  }
  const int lead = batched ? 1 : 0;
  const int T = batched ? msa_act.shape(0) : 1;
  const int S = msa_act.shape(lead + 0);
  int N = msa_act.shape(lead + 1);
  if (msa_act.shape(lead + 2) != kEvoTrunkCm ||
      (batched && pair_act.shape(0) != T) ||
      pair_act.shape(lead + 0) != N || pair_act.shape(lead + 1) != N ||
      pair_act.shape(lead + 2) != kEvoTrunkCz) {
    throw std::invalid_argument(
        "EvoTrunkT0Forward: expected AF2 dims c_m=256, c_z=128");
  }
  if (bf16_slab.dtype() != mx::bfloat16 || f32_slab.dtype() != mx::float32 ||
      rng_keys.dtype() != mx::uint32) {
    throw std::invalid_argument("EvoTrunkT0Forward: slab/rng dtype mismatch");
  }

  int Tm_msa = 1;
  mx::array msa_mask_f32 =
      msa_mask_in.dtype() == mx::float32
          ? msa_mask_in
          : mx::astype(msa_mask_in, mx::float32);
  if (batched) {
    if (msa_mask_f32.ndim() == 2 && msa_mask_f32.shape(0) == S &&
        msa_mask_f32.shape(1) == N) {
      msa_mask_f32 = mx::reshape(msa_mask_f32, {1, S, N});
      Tm_msa = 1;
    } else if (msa_mask_f32.ndim() == 3 &&
               (msa_mask_f32.shape(0) == 1 || msa_mask_f32.shape(0) == T) &&
               msa_mask_f32.shape(1) == S && msa_mask_f32.shape(2) == N) {
      Tm_msa = msa_mask_f32.shape(0);
    } else {
      throw std::invalid_argument("EvoTrunkT0Forward: msa_mask shape mismatch");
    }
  } else if (msa_mask_f32.ndim() != 2 || msa_mask_f32.shape(0) != S ||
             msa_mask_f32.shape(1) != N) {
    throw std::invalid_argument("EvoTrunkT0Forward: msa_mask shape mismatch");
  }

  int Tm_pair = 1;
  if (batched) {
    if (pair_mask_f32.ndim() == 2 && pair_mask_f32.shape(0) == N &&
        pair_mask_f32.shape(1) == N) {
      pair_mask_f32 = mx::reshape(pair_mask_f32, {1, N, N});
      Tm_pair = 1;
    } else if (pair_mask_f32.ndim() == 3 &&
               (pair_mask_f32.shape(0) == 1 || pair_mask_f32.shape(0) == T) &&
               pair_mask_f32.shape(1) == N && pair_mask_f32.shape(2) == N) {
      Tm_pair = pair_mask_f32.shape(0);
    } else {
      throw std::invalid_argument("EvoTrunkT0Forward: pair_mask shape mismatch");
    }
  } else if (pair_mask_f32.ndim() != 2 || pair_mask_f32.shape(0) != N ||
             pair_mask_f32.shape(1) != N) {
    throw std::invalid_argument("EvoTrunkT0Forward: pair_mask shape mismatch");
  }

  const bool rng_4d = (rng_keys.ndim() == 4);
  if ((!rng_4d && rng_keys.ndim() != 3) ||
      rng_keys.shape(rng_4d ? 1 : 0) < num_blocks ||
      rng_keys.shape(rng_4d ? 2 : 1) != 10 ||
      rng_keys.shape(rng_4d ? 3 : 2) != 2 ||
      (rng_4d && rng_keys.shape(0) != 1 && rng_keys.shape(0) != T)) {
    throw std::invalid_argument(
        "EvoTrunkT0Forward: rng_keys must be [B,10,2] or [T,B,10,2]");
  }
  const bool rng_batched = (batched && rng_4d && rng_keys.shape(0) > 1);

  if (num_blocks <= 0 || N == 0 || (!pair_only && S == 0)) {
    return {orig_msa_dt == mx::bfloat16 ? msa_act : mx::astype(msa_act, orig_msa_dt),
            orig_pair_dt == mx::bfloat16 ? pair_act : mx::astype(pair_act, orig_pair_dt)};
  }
  if (bf16_slab.size() < static_cast<size_t>(num_blocks * kEvoBf16Off.stride) ||
      f32_slab.size() < static_cast<size_t>(num_blocks * kEvoF32Off.stride)) {
    throw std::invalid_argument("EvoTrunkT0Forward: weight slab too small");
  }

  const bool eff_use_dropout =
      (xs.size() == 8)
          ? ReadUseDropoutU8(xs[7], dropout_rate_msa, dropout_rate_pair)
          : use_dropout;
  const float eff_dr_msa = eff_use_dropout ? dropout_rate_msa : 0.0f;
  const float eff_dr_pair = eff_use_dropout ? dropout_rate_pair : 0.0f;

  // Wave M7-2: analyze N_real compaction (default ON unless METALJAX_NREAL_COMPACT=0).
  const int N_full = N;
  mx::array msa_full_ref = msa_act;
  mx::array pair_full_ref = pair_act;
  NRealCompactionPlan compact_plan =
      AnalyzeNRealCompaction(pair_mask_f32, T, N_full);
  if (compact_plan.active && !pair_only) {
    if (!ValidateMsaMaskForCompaction(msa_mask_f32, compact_plan)) {
      compact_plan.active = false;
    }
  }
  std::optional<mx::array> orig_idx_opt;
  if (compact_plan.active) {
    if (pair_only) {
      mx::array dummy_msa_1 =
          batched ? mx::zeros({T, 1, N_full, kEvoTrunkCm}, mx::bfloat16)
                  : mx::zeros({1, N_full, kEvoTrunkCm}, mx::bfloat16);
      mx::array dummy_mm_1 =
          batched ? mx::zeros({1, 1, N_full}, mx::float32)
                  : mx::zeros({1, N_full}, mx::float32);
      auto gathered = GatherNRealInputs(
          {dummy_msa_1, pair_act, dummy_mm_1, pair_mask_f32}, compact_plan);
      pair_act = gathered[1];
      pair_mask_f32 = gathered[3];
    } else {
      auto gathered = GatherNRealInputs(
          {msa_act, pair_act, msa_mask_f32, pair_mask_f32}, compact_plan);
      msa_act = gathered[0];
      pair_act = gathered[1];
      msa_mask_f32 = gathered[2];
      pair_mask_f32 = gathered[3];
    }
    N = compact_plan.N_pad;
    orig_idx_opt = MakeOrigIdxIfNonIdentity(compact_plan);
  }

  const EvoTrunkBudgetPlan budget_plan = PlanEvoTrunkBudgeted(
      static_cast<int>(num_blocks), T, S, N, EvoTapeTier::kT0, pair_only,
      /*prune_t4_ln=*/false, opm_first);
  const uint64_t pressure_sync_bytes =
      ResolveDynamicPressureSyncBytes(budget_plan);
  const bool desync_enabled = M10DeSyncEnvEnabled();
  const int eval_every = budget_plan.eval_every_fwd;
  const bool use_nax_pt = Metal4NaxAvailable() && (T * N * N >= 16);

  bf16_slab = mx::reshape(bf16_slab, {static_cast<mx::ShapeElem>(bf16_slab.size())});
  f32_slab = mx::reshape(f32_slab, {static_cast<mx::ShapeElem>(f32_slab.size())});

  mx::array eps_arr = mx::reshape(mx::array(eps, mx::float32), {1});
  M7T0TrunkScratch m7_scratch = BuildT0TrunkScratch(
      pair_only ? mx::zeros({1}, orig_msa_mask_dt) : msa_mask_f32,
      pair_mask_f32, bf16_slab, f32_slab, num_blocks, batched, T, S, N,
      pair_only, opm_first);
  const mx::array& msa_mask_for_blk = m7_scratch.arrays[7];
  const mx::array& pair_mask_bf16 = m7_scratch.arrays[8];

  EvoTrunkBlockContext ctx;
  ctx.T = T;
  ctx.S = S;
  ctx.N = N;
  ctx.batched = batched;
  ctx.pair_only = pair_only;
  ctx.opm_first = opm_first;
  ctx.use_dropout = eff_use_dropout;
  ctx.eff_dr_msa = eff_dr_msa;
  ctx.eff_dr_pair = eff_dr_pair;
  ctx.eps = eps;
  ctx.bf16_slab = bf16_slab;
  ctx.f32_slab = f32_slab;
  ctx.eps_arr = eps_arr;
  ctx.orig_idx = orig_idx_opt;

  auto [safe_pair_row_bias, pair_row_valid] =
      BuildSafeMaskBias(pair_mask_f32, Tm_pair, N, N, batched);
  mx::array pair_mask_t = batched ? mx::swapaxes(pair_mask_f32, 1, 2)
                                  : mx::transpose(pair_mask_f32);
  auto [safe_pair_col_bias, pair_col_valid] =
      BuildSafeMaskBias(pair_mask_t, Tm_pair, N, N, batched);
  ctx.safe_pair_row_bias = safe_pair_row_bias;
  ctx.pair_row_valid = pair_row_valid;
  ctx.safe_pair_col_bias = safe_pair_col_bias;
  ctx.pair_col_valid = pair_col_valid;

  if (!pair_only) {
    mx::array opm_norm =
        batched ? mx::matmul(mx::swapaxes(msa_mask_f32, 1, 2), msa_mask_f32)
                : mx::matmul(mx::transpose(msa_mask_f32), msa_mask_f32);
    ctx.opm_inv_norm = mx::divide(
        mx::array(1.0f, mx::float32),
        mx::add(opm_norm, mx::array(1.0e-3f, mx::float32)));
    auto [safe_msa_row_bias, msa_row_valid] =
        BuildSafeMaskBias(msa_mask_f32, Tm_msa, S, N, batched);
    ctx.safe_msa_row_bias = safe_msa_row_bias;
    ctx.msa_row_valid = msa_row_valid;
    if (S > 2) {
      mx::array m_t = batched ? mx::swapaxes(msa_mask_f32, 1, 2)
                              : mx::transpose(msa_mask_f32);
      mx::array raw = mx::astype(
          mx::multiply(mx::array(1.0e9f, mx::float32),
                       mx::subtract(m_t, mx::array(1.0f, mx::float32))),
          mx::bfloat16);
      ctx.msa_col_raw_bias = batched ? mx::reshape(raw, {Tm_msa, N, 1, 1, S})
                                     : mx::reshape(raw, {N, 1, 1, S});
    } else if (S == 2) {
      ctx.msa_mask_s2_sanitized =
          mx::greater(msa_mask_f32, mx::array(0.5f, mx::float32));
    }
  }

  const bool any_mask_batched = (Tm_msa > 1) || (Tm_pair > 1);
  std::vector<mx::array> prev_eval;
  std::optional<mx::array> precomputed_msa_row_bias;
  const bool chain_monomer_epilogue =
      !opm_first && !pair_only && UseM7MonomerEpilogueEnv();

  auto cur_handles = [&]() -> std::vector<mx::array> {
    if (pair_only) return {pair_act};
    if (precomputed_msa_row_bias.has_value()) {
      return {msa_act, pair_act, *precomputed_msa_row_bias};
    }
    return {msa_act, pair_act};
  };

  for (int64_t b = 0; b < num_blocks; ++b) {
    ctx.block_idx = b;
    ctx.bf16_block_base = b * kEvoBf16Off.stride;
    ctx.f32_block_base = b * kEvoF32Off.stride;
    if (rng_4d) {
      const int rt = rng_keys.shape(0);
      ctx.rng_b = mx::contiguous(mx::reshape(
          mx::slice(rng_keys, {0, static_cast<int>(b), 0, 0},
                    {rt, static_cast<int>(b + 1), 10, 2}),
          {rt, 10, 2}));
    } else {
      ctx.rng_b = mx::contiguous(mx::reshape(
          mx::slice(rng_keys, {static_cast<int>(b), 0, 0},
                    {static_cast<int>(b + 1), 10, 2}),
          {10, 2}));
    }

    const int64_t next_b_bf16 =
        (chain_monomer_epilogue && (b + 1 < num_blocks))
            ? ((b + 1) * kEvoBf16Off.stride)
            : -1;
    const int64_t next_b_f32 =
        (chain_monomer_epilogue && (b + 1 < num_blocks))
            ? ((b + 1) * kEvoF32Off.stride)
            : -1;
    RunEvoBlockForwardWithM7(
        ctx, msa_act, pair_act, msa_mask_for_blk, pair_mask_bf16,
        EvoTapeTier::kT0, /*tape_out=*/nullptr, &m7_scratch,
        chain_monomer_epilogue ? &precomputed_msa_row_bias : nullptr,
        next_b_bf16, next_b_f32);
    ctx.rng_b.reset();

    const bool used_monomer_epilogue =
        (next_b_bf16 >= 0 && next_b_f32 >= 0 && use_nax_pt &&
         UseM7MonomerEpilogueEnv());
    const VariantKey variant_key = MakeT0VariantKey(
        T, S, N, batched, pair_only, opm_first, eff_dr_msa > 0.0f,
        eff_dr_pair > 0.0f, use_nax_pt, any_mask_batched, rng_batched,
        used_monomer_epilogue, desync_enabled);
    if (!IsVariantProven(variant_key)) {
      if (!prev_eval.empty()) {
        mx::eval(prev_eval);
        prev_eval.clear();
      }
      mx::eval(cur_handles());
      MarkVariantProven(variant_key);
    } else if (eval_every > 0 && (((b + 1) % eval_every == 0) || (b + 1 == num_blocks))) {
      // True keep=1 async window: settle the previous chunk before submitting
      // the next so intermediate Metal buffers never pile up across blocks or
      // unrolled recycles.
      if (!prev_eval.empty()) {
        mx::eval(prev_eval);
        prev_eval.clear();
      }
      auto handles = cur_handles();
      const bool sync_final = (!desync_enabled && (b + 1 == num_blocks));
      if (sync_final || IsGovernorUnderMemoryPressure(pressure_sync_bytes)) {
        mx::eval(handles);
      } else {
        loop_submit(handles);
        if (b + 1 < num_blocks) prev_eval = std::move(handles);
      }
    }
  }
  if (!prev_eval.empty()) {
    mx::eval(prev_eval);
    prev_eval.clear();
  }

  if (compact_plan.active) {
    if (pair_only) {
      pair_act = ScatterNRealOutputs({pair_act}, {pair_full_ref}, compact_plan)[0];
    } else {
      auto scattered = ScatterNRealOutputs(
          {msa_act, pair_act}, {msa_full_ref, pair_full_ref}, compact_plan);
      msa_act = scattered[0];
      pair_act = scattered[1];
    }
  }

  if (orig_msa_dt != mx::bfloat16) msa_act = mx::astype(msa_act, orig_msa_dt);
  if (orig_pair_dt != mx::bfloat16) pair_act = mx::astype(pair_act, orig_pair_dt);
  return {msa_act, pair_act};
}

bool M10DeSyncAndSlimTapeAvailable() {
  return M10DeSyncEnvEnabled() || M10SlimTapeEnvEnabled();
}

}  // namespace metaljax

#include "m4_hooks.h"
#include "m5_hooks.h"
#include "m6_hooks.h"
#include "m8_hooks.h"
#include "m9_hooks.h"
#include "m10_hooks.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#include "program.h"

namespace metaljax {

int64_t CurrentGovBudget();
int64_t CurrentFlushFootprintBytes();

namespace {

constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
constexpr uint64_t kDefaultTargetPhysBytes = 62ULL * kGiB;
constexpr uint64_t kHighMemMaxTargetPhysBytes = 62ULL * kGiB;
constexpr uint64_t kUnlockedMaxTargetPhysBytes = 76ULL * kGiB;
constexpr uint64_t kMaxSkuCap128GiBBytes = 64ULL * kGiB;
constexpr uint64_t kSku128GiBBytes = 128ULL * kGiB;
constexpr uint64_t kUnlockMinMemBytes = 96ULL * kGiB;
constexpr uint64_t kUnlockMinFlushFootprintBytes = 68ULL * kGiB;
constexpr int64_t kRawFreeEmergencyBytes = 256LL * 1024LL * 1024LL;
constexpr uint64_t kMaxTargetPhysGiB = 1024ULL;
constexpr EvoTapeTier kTierT25Yt = static_cast<EvoTapeTier>(kEvoTapeTierT25Yt);
constexpr uint64_t kMinHeadroomBytes = 4ULL * kGiB;
constexpr uint64_t kMinHeadroomFloorBytes = 1ULL * kGiB;
constexpr uint64_t kMinBaseTransientReserveBytes = 2ULL * kGiB;
constexpr uint64_t kBaseTransientReserveBytes = 8ULL * kGiB;
constexpr uint64_t kPressureClampBytes = 24ULL * kGiB;
constexpr uint64_t kPressureSyncMarginBytes = 2ULL * kGiB;
constexpr uint64_t kTransientBytesPerPairElem = 2048ULL;
constexpr int kPressureLevelWarning = 2;
constexpr int kExtraMsaMaxBlocks = 8;
constexpr int kExtraMsaCapMinN = 640;
constexpr int kMaxReclaimPolls = 25;
constexpr int kReclaimPollMs = 200;
constexpr int64_t kMinReclaimDropBytes = 64LL * 1024LL * 1024LL;

inline uint64_t SaturatingAdd(uint64_t a, uint64_t b) {
  return (a > std::numeric_limits<uint64_t>::max() - b)
             ? std::numeric_limits<uint64_t>::max()
             : (a + b);
}

inline uint64_t SaturatingSub(uint64_t a, uint64_t b) {
  return (a > b) ? (a - b) : 0ULL;
}

inline uint64_t SaturatingMul(uint64_t a, uint64_t b) {
  if (a == 0ULL || b == 0ULL) return 0ULL;
  return (a > std::numeric_limits<uint64_t>::max() / b)
             ? std::numeric_limits<uint64_t>::max()
             : (a * b);
}

inline uint64_t MulPct(uint64_t v, uint64_t pct) {
  return SaturatingAdd(SaturatingMul(v / 100ULL, pct),
                       SaturatingMul(v % 100ULL, pct) / 100ULL);
}

uint64_t ComputeSafeSkuCapBytes(uint64_t mem) {
  // Smooth RAM-proportional ceiling across 16-512 GiB Apple Silicon Macs:
  //   - <= 128 GiB: min(0.60 * mem, 64 GiB) — keeps 16-64 GiB SKUs at 60%
  //     while capping 96-128 GiB SKUs at the empirical 64 GiB M5 Max
  //     wired-memory knee (above ~68-70 GiB, gpu_busy_ms climbed +114..+593 ms).
  //   - > 128 GiB (192-512 GiB): 0.55 * mem.
  if (mem <= kSku128GiBBytes) {
    return std::min(MulPct(mem, 60ULL), kMaxSkuCap128GiBBytes);
  }
  return MulPct(mem, 55ULL);
}

const char* TierLabel(EvoTapeTier tier) {
  switch (tier) {
    case EvoTapeTier::kT0: return "T0";
    case EvoTapeTier::kT1: return "T1";
    case EvoTapeTier::kT2: return "T2";
    case EvoTapeTier::kT3Tm: return "T3_TM";
    case EvoTapeTier::kT4: return "T4";
    case kTierT25Yt: return "T2.5_YT";
    default: return "AUTO";
  }
}

bool AllowOversubscribe() {
  const char* s = std::getenv("METALJAX_ALLOW_OVERSUBSCRIBE");
  return s != nullptr && (std::strcmp(s, "1") == 0 ||
                          std::strcmp(s, "true") == 0 ||
                          std::strcmp(s, "TRUE") == 0);
}

int ParseEnvEvalEvery(const char* name, int fallback) {
  const char* s = std::getenv(name);
  if (!s || !*s) return fallback;
  char* end = nullptr;
  long v = std::strtol(s, &end, 10);
  if (end == s || *end != '\0' || v < 0 ||
      v > static_cast<long>(std::numeric_limits<int>::max())) {
    return fallback;
  }
  return static_cast<int>(v);
}

int DefaultEvalEveryForN(int N) {
  return (N <= 256) ? 4 : ((N < 480) ? 2 : 1);
}

int DefaultEvalEveryFwd(int N) {
  return ParseEnvEvalEvery("METALJAX_EVO_TRUNK_EVAL_EVERY",
                           DefaultEvalEveryForN(N));
}

int DefaultEvalEveryBwd(int N) {
  const char* s = std::getenv("METALJAX_EVO_TRUNK_BWD_EVAL_EVERY");
  if (s && *s) {
    return ParseEnvEvalEvery("METALJAX_EVO_TRUNK_BWD_EVAL_EVERY",
                             DefaultEvalEveryForN(N));
  }
  return DefaultEvalEveryFwd(N);
}

bool AllowAutoT4() {
  const char* s = std::getenv("METALJAX_EVO_TRUNK_ALLOW_AUTO_T4");
  return s != nullptr && std::strcmp(s, "1") == 0;
}

bool AllowT25Yt() {
  const char* s = std::getenv("METALJAX_ENABLE_T25_YT");
  return !s || std::strcmp(s, "0") != 0;
}

bool M6FlushUnlockEnabled() {
  const char* s = std::getenv("TC2_METAL_M6_FLUSH_UNLOCK");
  if (!s || !*s) return true;
  return !(std::strcmp(s, "0") == 0 || std::strcmp(s, "false") == 0 ||
           std::strcmp(s, "FALSE") == 0 || std::strcmp(s, "off") == 0 ||
           std::strcmp(s, "OFF") == 0 || std::strcmp(s, "no") == 0 ||
           std::strcmp(s, "NO") == 0);
}

bool DropPairInEnabled() {
  const char* s = std::getenv("METALJAX_M8_DROP_PAIR_IN");
  return s == nullptr || std::strcmp(s, "0") != 0;
}

bool ZeroStatsYtEnabled(int N) {
  const char* dyt = std::getenv("METALJAX_M8_FUSE_DYT");
  const char* fyt = std::getenv("METALJAX_FUSE_YT_FWD");
  const char* post = std::getenv("METALJAX_TRIMUL_OUT_POST");
  const char* v2 = std::getenv("METALJAX_TRIMUL_V2");
  return N >= 64 && M8TriMulPostV3Available() && TriMulOutPostAvailable() &&
         TriMulOutPostFuseYtFwdAvailable() &&
         (v2 == nullptr || std::strcmp(v2, "0") != 0) &&
         (dyt == nullptr || std::strcmp(dyt, "0") != 0) &&
         (fyt == nullptr || std::strcmp(fyt, "0") != 0) &&
         (post == nullptr || std::strcmp(post, "0") != 0);
}

bool SlimTapeTaEnabled() {
  const char* ta_post = std::getenv("METALJAX_TRIATTN_OUT_POST");
  return M10SlimTapeEnvEnabled() && TriAttnOutPostAvailable() &&
         (ta_post == nullptr || std::strcmp(ta_post, "0") != 0);
}

bool SlimTapeTmEnabled() {
  const char* tm_post = std::getenv("METALJAX_TRIMUL_OUT_POST");
  const char* fyt = std::getenv("METALJAX_FUSE_YT_FWD");
  return SlimTapeTaEnabled() && TriMulOutPostAvailable() &&
         TriMulOutPostFuseYtFwdAvailable() &&
         (tm_post == nullptr || std::strcmp(tm_post, "0") != 0) &&
         (fyt == nullptr || std::strcmp(fyt, "0") != 0);
}

int TierRank(EvoTapeTier tier) { return EvoTapeTierRank(tier); }

int64_t OtherClaimedBytes(const MemSample& ms);

uint64_t ResolveDefaultTargetPhysBytes(const MemSample* sample_opt) {
  const int64_t mem_raw = machine_memory();
  if (mem_raw <= 0) return kDefaultTargetPhysBytes;
  const uint64_t mem = static_cast<uint64_t>(mem_raw);
  // Base proportional 55% of hw.memsize capped at 62 GiB (36 GiB -> 19.8 GiB,
  // 64 GiB -> 35.2 GiB, 96 GiB -> 52.8 GiB).
  const uint64_t pct55 = SaturatingMul(mem / 20ULL, 11ULL);
  const uint64_t base_target = std::min(pct55, kHighMemMaxTargetPhysBytes);
  const bool telemetry_valid =
      (sample_opt != nullptr && sample_opt->footprint >= 0 &&
       sample_opt->claimed >= 0);
  const int64_t cur_budget = CurrentGovBudget();

  if (M9UniversalGovEnvEnabled()) {
    if (!M6FlushUnlockEnabled()) return base_target;
    const uint64_t safe_sku_cap = ComputeSafeSkuCapBytes(mem);
    if (telemetry_valid && sample_opt->pressure >= kPressureLevelWarning) {
      return std::min(base_target, safe_sku_cap);
    }
    // Single-source-of-truth smooth RAM-proportional policy (no binary 68 GiB
    // flush_fp cliff and no 0.84/0.92 double-discount):
    //   target = min(0.90 * B_proc, 0.88 * ram_avail, safe_sku_cap)
    const uint64_t budget_avail =
        (g_gov.on && cur_budget > 0) ? static_cast<uint64_t>(cur_budget) : mem;
    uint64_t target = std::min(MulPct(budget_avail, 90ULL), safe_sku_cap);
    if (telemetry_valid) {
      const uint64_t other = static_cast<uint64_t>(
          std::max<int64_t>(0, OtherClaimedBytes(*sample_opt)));
      const uint64_t ram_avail = SaturatingSub(mem, other);
      target = std::min(target, MulPct(ram_avail, 88ULL));
    }
    return target;
  }

  uint64_t target = base_target;
  // Legacy smooth bounded unlock curve (METALJAX_M9_UNIVERSAL_GOV=0 fallback).
  const int64_t cur_flush_fp = CurrentFlushFootprintBytes();
  if (M6FlushUnlockEnabled() && mem >= kUnlockMinMemBytes && telemetry_valid &&
      sample_opt->pressure < kPressureLevelWarning &&
      cur_flush_fp >= static_cast<int64_t>(kUnlockMinFlushFootprintBytes)) {
    const uint64_t budget_avail =
        (g_gov.on && cur_budget > 0) ? static_cast<uint64_t>(cur_budget) : mem;
    const uint64_t other = static_cast<uint64_t>(
        std::max<int64_t>(0, OtherClaimedBytes(*sample_opt)));
    const uint64_t ram_avail = SaturatingSub(mem, other);
    const uint64_t flush_fp = static_cast<uint64_t>(cur_flush_fp);
    const uint64_t cap_by_budget = SaturatingMul(budget_avail / 100ULL, 84ULL);
    const uint64_t cap_by_ram = SaturatingMul(ram_avail / 100ULL, 84ULL);
    const uint64_t cap_by_flush = SaturatingMul(flush_fp / 100ULL, 92ULL);
    const uint64_t unlocked = std::min(
        kUnlockedMaxTargetPhysBytes,
        std::min(cap_by_budget, std::min(cap_by_ram, cap_by_flush)));
    target = std::max(target, std::min(unlocked, kUnlockedMaxTargetPhysBytes));
  }
  return target;
}

uint64_t ResolveBaseTargetPhysBytes(const MemSample* sample_opt) {
  const uint64_t default_bytes = ResolveDefaultTargetPhysBytes(sample_opt);
  const char* s = std::getenv("METALJAX_EVO_TRUNK_TARGET_GIB");
  if (!s || !*s) return default_bytes;
  char* end = nullptr;
  const double gib = std::strtod(s, &end);
  if (end == s || *end != '\0' || !std::isfinite(gib) || gib <= 0.0) {
    return default_bytes;
  }
  const double clamped_gib =
      std::min(gib, static_cast<double>(kMaxTargetPhysGiB));
  return static_cast<uint64_t>(clamped_gib * static_cast<double>(kGiB));
}

int64_t OtherClaimedBytes(const MemSample& ms) {
  if (ms.claimed < 0 || ms.footprint < 0) return 0;
  return (ms.claimed > ms.footprint) ? (ms.claimed - ms.footprint) : 0;
}

uint64_t EstimateBlockTapeBytesWithPruning(int T,
                                           int S,
                                           int N,
                                           EvoTapeTier tier,
                                           bool pair_only,
                                           bool prune_t4_ln,
                                           bool opm_first = false,
                                           bool force_full_pair = false) {
  if (tier == EvoTapeTier::kT0 || T <= 0 || N <= 0) return 0ULL;
  const int safe_S = std::max(S, 1);
  const uint64_t M = SaturatingMul(
      SaturatingMul(static_cast<uint64_t>(T), static_cast<uint64_t>(N)),
      static_cast<uint64_t>(N));
  const uint64_t SN = SaturatingMul(
      SaturatingMul(static_cast<uint64_t>(T), static_cast<uint64_t>(safe_S)),
      static_cast<uint64_t>(N));
  const uint64_t pair_bf16 = SaturatingMul(M, 256ULL);             // 128 * 2B
  const uint64_t msa_bf16 = pair_only ? 0ULL : SaturatingMul(SN, 512ULL);

  // T1: block inputs. When opm_first && tier >= T2 and METALJAX_M8_DROP_PAIR_IN
  // != "0", unused pair_in (-256*M bytes/block) is omitted.
  const bool save_pair_in =
      !DropPairInEnabled() ||
      !(opm_first && TierRank(tier) >= TierRank(EvoTapeTier::kT2));
  uint64_t bytes = SaturatingAdd(save_pair_in ? pair_bf16 : 0ULL, msa_bf16);
  if (tier == EvoTapeTier::kT1) return bytes;

  // T2: 5 pair boundaries + 2*(ta_out + ta_lse) + pt_relu_mask_u32 + MSA track.
  // Slim-Tape (T1.5_TA) omits pair_after_tas, pair_after_tae, and msa_row_bias
  // for tiers < T4 (reconstructed deterministically via TriAttnOutPostForward
  // mode=2/3 and RunProj8Fwd during backward).
  const bool slim_ta =
      !force_full_pair && SlimTapeTaEnabled() && (tier != EvoTapeTier::kT4);
  const bool slim_tm =
      !force_full_pair && SlimTapeTmEnabled() &&
      (tier == kTierT25Yt || tier == EvoTapeTier::kT3Tm);
  const uint64_t t2_pair_slots =
      slim_tm ? 3ULL : (slim_ta ? 5ULL : 7ULL);
  bytes = SaturatingAdd(bytes, SaturatingMul(pair_bf16, t2_pair_slots));
  bytes = SaturatingAdd(bytes, SaturatingMul(M, 64ULL));  // ta_start/end LSE
  bytes = SaturatingAdd(bytes, SaturatingMul(M, 64ULL));  // pt_relu_mask_u32
  if (!pair_only) {
    bytes = SaturatingAdd(bytes, SaturatingMul(msa_bf16, 12ULL));
    bytes = SaturatingAdd(bytes, SaturatingMul(SN, 64ULL));   // msa_row_lse
    if (!slim_ta) {
      bytes = SaturatingAdd(bytes, SaturatingMul(M, 16ULL));  // msa_row_bias
    }
    bytes = SaturatingAdd(bytes, SaturatingMul(SN, 128ULL));  // msa_trans_h
    bytes = SaturatingAdd(bytes, SaturatingMul(SN, 128ULL));  // opm_lr
  }
  if (tier == EvoTapeTier::kT2) return bytes;

  // T2.5_YT (T2.5_slim when slim_tm): 2 * (Yt[, ln_stats]) — retains cubic
  // contraction while rebuilding At/Bt on backward replay. Under slim_tm,
  // pair_after_tmo/pair_after_tmi (2*pair_bf16) were omitted above so
  // T2.5_slim swaps them byte-neutrally for tmo_yt/tmi_yt (5.50P @ ZeroStats).
  bytes = SaturatingAdd(bytes, SaturatingMul(pair_bf16, 2ULL));
  if (!ZeroStatsYtEnabled(N)) {
    bytes = SaturatingAdd(bytes, SaturatingMul(M, 16ULL));
  }
  if (tier == kTierT25Yt) return bytes;

  // T3_TM: adds 2 * (At, Bt) = 4 * pair_bf16 on top of T2.5_YT.
  bytes = SaturatingAdd(bytes, SaturatingMul(pair_bf16, 4ULL));
  if (tier == EvoTapeTier::kT3Tm) return bytes;

  // T4: 2 * (ta_qkvg + ta_bias) + 5 ln_in (or 2 ln_in when prune_t4_ln prunes
  // ta_start_ln_in, ta_end_ln_in, and pt_ln_in).
  const uint64_t ln_in_count = prune_t4_ln ? 2ULL : 5ULL;
  bytes = SaturatingAdd(bytes, SaturatingMul(pair_bf16, 8ULL + ln_in_count));
  bytes = SaturatingAdd(bytes, SaturatingMul(M, 16ULL));
  return bytes;
}

uint64_t SumPlannedTapeBytes(const std::vector<EvoTapeTier>& tiers,
                             int T,
                             int S,
                             int N,
                             bool pair_only,
                             bool prune_t4_ln,
                             bool opm_first,
                             bool force_full_pair = false) {
  uint64_t total = 0ULL;
  for (EvoTapeTier t : tiers) {
    total = SaturatingAdd(
        total,
        EstimateBlockTapeBytesWithPruning(T, S, N, t, pair_only, prune_t4_ln,
                                          opm_first, force_full_pair));
  }
  return total;
}

uint64_t ParseEnvReserveBytes(const char* name, uint64_t fallback) {
  const char* s = std::getenv(name);
  if (!s || !*s) return fallback;
  char* end = nullptr;
  const long long mb = std::strtoll(s, &end, 10);
  if (end == s || *end != '\0' || mb < 0) return fallback;
  constexpr uint64_t kMaxReserveMb = kMaxTargetPhysGiB * 1024ULL;
  const uint64_t clamped_mb =
      std::min(static_cast<uint64_t>(mb), kMaxReserveMb);
  return clamped_mb << 20;
}

uint64_t ComputeBaseTransientReserveBytes(uint64_t effective_target_bytes) {
  // Proportional base transient reserve: 25% of effective target clamped to
  // [2 GiB, 8 GiB] so 16-48 GiB Macs are not over-demoted to all-T1 while
  // >= 64 GiB Macs keep the exact unchanged 8 GiB base reserve.
  const uint64_t default_base = std::clamp(
      effective_target_bytes / 4ULL,
      kMinBaseTransientReserveBytes,
      kBaseTransientReserveBytes);
  return ParseEnvReserveBytes("METALJAX_EVO_TRUNK_BASE_RESERVE_MB",
                              default_base);
}

uint64_t ComputeMinHeadroomBytes(uint64_t effective_target_bytes) {
  if (effective_target_bytes >= 32ULL * kGiB) {
    return kMinHeadroomBytes;
  }
  return std::max(kMinHeadroomFloorBytes,
                  std::min(kMinHeadroomBytes, effective_target_bytes / 4ULL));
}

uint64_t ComputeTransientReserveBytes(int T, int N,
                                      uint64_t effective_target_bytes) {
  const uint64_t base_reserve =
      ComputeBaseTransientReserveBytes(effective_target_bytes);
  if (T <= 0 || N <= 0) return base_reserve;
  const uint64_t M = SaturatingMul(
      SaturatingMul(static_cast<uint64_t>(T), static_cast<uint64_t>(N)),
      static_cast<uint64_t>(N));
  return SaturatingAdd(base_reserve,
                       SaturatingMul(M, kTransientBytesPerPairElem));
}

uint64_t ComputeTransientReserveBytes(int T, int N) {
  return ComputeTransientReserveBytes(T, N,
                                      ResolveBaseTargetPhysBytes(nullptr));
}

uint64_t ReadCurrentLiveFootprint(const MemSample* sample_opt) {
  uint64_t phys = 0ULL;
  if (sample_opt != nullptr && sample_opt->footprint >= 0) {
    phys = static_cast<uint64_t>(sample_opt->footprint);
  } else {
    const int64_t foot = ri_phys_footprint_now();
    phys = (foot > 0) ? static_cast<uint64_t>(foot) : 0ULL;
  }
  // Discount idle recyclable MLX buffer pool memory (matching memory.cc) so
  // warm steps 2..N do not mistake retained tape pool capacity for live usage
  // and demote T3_TM/T4 back down to T1. Raw physical footprint remains used in
  // ClampToSysCeiling and IsGovernorUnderMemoryPressure for pageout safety.
  const uint64_t mlx_cache =
      static_cast<uint64_t>(mlx::core::get_cache_memory());
  return SaturatingSub(phys, mlx_cache);
}

uint64_t ClampToSysCeiling(uint64_t cap, const MemSample& ms) {
  if (!g_gov.on || g_gov.sys_ceiling <= 0 || ms.claimed < 0 ||
      ms.footprint < 0) {
    return cap;
  }
  const int64_t other_claimed =
      (ms.claimed > ms.footprint) ? (ms.claimed - ms.footprint) : 0;
  const uint64_t sys_cap =
      (other_claimed < g_gov.sys_ceiling)
          ? static_cast<uint64_t>(g_gov.sys_ceiling - other_claimed)
          : 0ULL;
  return std::min(cap, sys_cap);
}

uint64_t ClampLimitWithMargin(uint64_t limit) {
  return (limit > kPressureSyncMarginBytes)
             ? (limit - kPressureSyncMarginBytes)
             : ((limit > 1ULL) ? (limit / 2ULL) : limit);
}

uint64_t ComputePsyncMargin(uint64_t limit) {
  if (limit == 0ULL) return 0ULL;
  const uint64_t m = std::clamp(MulPct(limit, 2ULL), 256ULL << 20, 1ULL * kGiB);
  return std::min(m, std::max<uint64_t>(1ULL, limit / 2ULL));
}

uint64_t ComputePressureSyncCeiling(const MemSample* sample_opt) {
  uint64_t ceiling = std::numeric_limits<uint64_t>::max();
  const int64_t cur_flush_fp = CurrentFlushFootprintBytes();
  if (cur_flush_fp > 0) {
    const uint64_t fp = static_cast<uint64_t>(cur_flush_fp);
    ceiling = std::min(ceiling, SaturatingSub(fp, ComputePsyncMargin(fp)));
  }
  const int64_t cur_budget = CurrentGovBudget();
  if (g_gov.on && cur_budget > 0) {
    const uint64_t bp = static_cast<uint64_t>(cur_budget);
    ceiling = std::min(ceiling, SaturatingSub(bp, ComputePsyncMargin(bp)));
  }
  if (g_gov.on && sample_opt != nullptr && g_gov.sys_ceiling > 0 &&
      sample_opt->claimed >= 0 && sample_opt->footprint >= 0) {
    const uint64_t sys_cap =
        ClampToSysCeiling(std::numeric_limits<uint64_t>::max(), *sample_opt);
    ceiling = std::min(ceiling,
                       SaturatingSub(sys_cap, ComputePsyncMargin(sys_cap)));
  }
  return ceiling;
}

uint64_t ComputeTargetPsyncGap(uint64_t psync_ceiling) {
  if (psync_ceiling == 0ULL) return 0ULL;
  const uint64_t gap =
      std::clamp(MulPct(psync_ceiling, 2ULL), 128ULL << 20, 1ULL * kGiB);
  return std::min(gap, std::max<uint64_t>(1ULL, psync_ceiling / 2ULL));
}

uint64_t ComputeHardAdmitLimit(const MemSample* sample_opt) {
  uint64_t limit = std::numeric_limits<uint64_t>::max();
  const int64_t mem_raw = machine_memory();
  const uint64_t mem = (mem_raw > 0) ? static_cast<uint64_t>(mem_raw) : 0ULL;

  const int64_t cur_flush_fp = CurrentFlushFootprintBytes();
  if (cur_flush_fp > 0) {
    limit = std::min(limit, static_cast<uint64_t>(cur_flush_fp));
  }
  const int64_t cur_budget = CurrentGovBudget();
  if (g_gov.on && cur_budget > 0) {
    limit = std::min(limit, static_cast<uint64_t>(cur_budget));
  }
  if (sample_opt != nullptr && sample_opt->footprint >= 0 &&
      sample_opt->claimed >= 0) {
    if (mem > 0ULL) {
      const uint64_t other = static_cast<uint64_t>(
          std::max<int64_t>(0, OtherClaimedBytes(*sample_opt)));
      limit = std::min(limit, SaturatingSub(mem, other));
    }
    if (g_gov.on && g_gov.sys_ceiling > 0) {
      limit = ClampToSysCeiling(limit, *sample_opt);
    }
    if (sample_opt->pressure >= kPressureLevelWarning) {
      const uint64_t p_cap =
          (mem > 0ULL) ? std::min(kPressureClampBytes, MulPct(mem, 45ULL))
                       : kPressureClampBytes;
      limit = std::min(limit, p_cap);
    }
  }
  if (limit == std::numeric_limits<uint64_t>::max()) {
    limit = (mem > 0ULL) ? ComputeSafeSkuCapBytes(mem)
                         : kDefaultTargetPhysBytes;
  }
  return limit;
}

uint64_t ComputePressureSyncBytes(uint64_t effective_target_bytes,
                                  const MemSample* sample_opt) {
  if (!M9UniversalGovEnvEnabled()) {
    // Legacy fallback (METALJAX_M9_UNIVERSAL_GOV=0).
    uint64_t sync_bytes = ClampLimitWithMargin(effective_target_bytes);
    const int64_t cur_budget = CurrentGovBudget();
    if (g_gov.on && cur_budget > 0) {
      sync_bytes = std::min(
          sync_bytes,
          ClampLimitWithMargin(static_cast<uint64_t>(cur_budget)));
    }
    if (g_gov.on && sample_opt != nullptr && g_gov.sys_ceiling > 0 &&
        sample_opt->claimed >= 0 && sample_opt->footprint >= 0) {
      const uint64_t sys_cap =
          ClampToSysCeiling(std::numeric_limits<uint64_t>::max(), *sample_opt);
      sync_bytes = std::min(sync_bytes, ClampLimitWithMargin(sys_cap));
    }
    return sync_bytes;
  }

  // M9-1: Place psync strictly ABOVE effective_target so planned tape never
  // falsely stalls async_eval keep=1, while clamping to the pre-derived hard
  // psync ceiling (strictly below flush_fp, B_proc, and sys_cap).
  const uint64_t psync_ceiling = ComputePressureSyncCeiling(sample_opt);
  const int64_t cur_budget_i64 = CurrentGovBudget();
  const uint64_t b_proc = (g_gov.on && cur_budget_i64 > 0)
                              ? static_cast<uint64_t>(cur_budget_i64)
                              : effective_target_bytes;
  const uint64_t add_margin =
      std::clamp(MulPct(b_proc, 4ULL), 512ULL << 20, kPressureSyncMarginBytes);
  uint64_t sync_bytes = SaturatingAdd(effective_target_bytes, add_margin);
  if (g_gov.on && cur_budget_i64 > 0) {
    sync_bytes = std::max(
        sync_bytes, MulPct(static_cast<uint64_t>(cur_budget_i64), 93ULL));
  }
  return std::min(sync_bytes, psync_ceiling);
}

}  // namespace

bool EvoTrunkM4TapePolicyAvailable() { return true; }

bool EvoTrunkM4Available() { return EvoTrunkM4TapePolicyAvailable(); }

bool T25YtTapeAvailable() { return true; }

bool ShouldSavePairIn(bool opm_first, EvoTapeTier tier) {
  if (!DropPairInEnabled()) return true;
  return !(opm_first && TierRank(tier) >= TierRank(EvoTapeTier::kT2));
}

uint64_t EstimateEvoBlockTapeBytes(int T,
                                   int S,
                                   int N,
                                   EvoTapeTier tier,
                                   bool pair_only,
                                   bool prune_t4_ln,
                                   bool opm_first) {
  return EstimateBlockTapeBytesWithPruning(T, S, N, tier, pair_only,
                                           prune_t4_ln, opm_first);
}

uint64_t ComputeEvoTransientReserveBytesForTarget(
    int T, int N, uint64_t effective_target_bytes) {
  return ComputeTransientReserveBytes(T, N, effective_target_bytes);
}

uint64_t ComputeEvoMinHeadroomBytesForTarget(uint64_t effective_target_bytes) {
  return ComputeMinHeadroomBytes(effective_target_bytes);
}

EvoTrunkBudgetPlan PlanEvoTrunkBudgeted(int num_blocks,
                                        int T,
                                        int S,
                                        int N,
                                        EvoTapeTier requested,
                                        bool pair_only,
                                        bool prune_t4_ln,
                                        bool opm_first) {
  // M8-1: refresh dynamic auto-governor budget before planning (no-op unless
  // METALJAX_MEM_BUDGET_AUTO=1).
  RefreshAutoGovernorBudget();

  EvoTrunkBudgetPlan plan;
  plan.eval_every_fwd = DefaultEvalEveryFwd(N);
  plan.eval_every_bwd = DefaultEvalEveryBwd(N);

  MemSample ms{};
  const bool have_sample = g_gov.on;
  if (have_sample) {
    ms = governor_sample(/*force=*/true);
  }

  // Start from env-overridable RAM-scaled base cap, then apply strict governor
  // clamps so live + planned_tape + headroom stays under CurrentGovBudget() and
  // sys_ceiling.
  uint64_t cap = ResolveBaseTargetPhysBytes(have_sample ? &ms : nullptr);
  const int64_t entry_budget = CurrentGovBudget();
  if (g_gov.on && entry_budget > 0) {
    cap = std::min(cap, static_cast<uint64_t>(entry_budget));
  }
  // M8-1 derivative-aware XNU VM reap poll (up to 5.0 s, 25 x 200 ms):
  // after a large sibling Metal process exits, macOS returns wired pages
  // from ms.claimed asynchronously. Poll ONLY while ClampToSysCeiling is
  // below target AND sys_claimed dropped by >= 64 MiB in the last 200 ms;
  // exit immediately in 1 poll if pressure is steady or rises.
  bool polled_reclaim = false;
  if (have_sample && requested == EvoTapeTier::kAuto && num_blocks > 0 &&
      T > 0 && N > 0 && ms.pressure < kPressureLevelWarning &&
      g_gov.sys_ceiling > 0 && ms.claimed >= 0 && ms.footprint >= 0 &&
      ClampToSysCeiling(cap, ms) < cap &&
      ms.claimed >= kMinReclaimDropBytes) {
    int64_t prev_claimed = ms.claimed;
    for (int poll = 0; poll < kMaxReclaimPolls; ++poll) {
      std::this_thread::sleep_for(std::chrono::milliseconds(kReclaimPollMs));
      polled_reclaim = true;
      const MemSample next = governor_sample(/*force=*/true);
      const int max_pressure = std::max(ms.pressure, next.pressure);
      if (next.claimed < 0 || next.footprint < 0) {
        ms.pressure = max_pressure;
        break;
      }
      ms = next;
      ms.pressure = max_pressure;
      if (ms.pressure >= kPressureLevelWarning) break;
      cap = ResolveBaseTargetPhysBytes(&ms);
      const int64_t poll_budget = CurrentGovBudget();
      if (g_gov.on && poll_budget > 0) {
        cap = std::min(cap, static_cast<uint64_t>(poll_budget));
      }
      if (ClampToSysCeiling(cap, ms) >= cap) break;
      const int64_t drop =
          (prev_claimed > ms.claimed) ? (prev_claimed - ms.claimed) : 0;
      if (drop < kMinReclaimDropBytes) break;
      prev_claimed = ms.claimed;
    }
  }
  if (polled_reclaim) {
    RefreshAutoGovernorBudget();
  }
  const uint64_t live = ReadCurrentLiveFootprint(have_sample ? &ms : nullptr);
  if (have_sample) {
    cap = ResolveBaseTargetPhysBytes(&ms);
    const int64_t post_budget = CurrentGovBudget();
    if (g_gov.on && post_budget > 0) {
      cap = std::min(cap, static_cast<uint64_t>(post_budget));
    }
    cap = ClampToSysCeiling(cap, ms);
    if (ms.pressure >= kPressureLevelWarning) {
      const int64_t mem_raw = machine_memory();
      const uint64_t mem_cap =
          (M9UniversalGovEnvEnabled() && mem_raw > 0)
              ? std::min(kPressureClampBytes,
                         MulPct(static_cast<uint64_t>(mem_raw), 45ULL))
              : kPressureClampBytes;
      cap = std::min(cap, mem_cap);
    }
  }
  if (M9UniversalGovEnvEnabled()) {
    // Derive psync ceiling first so effective_target < psync < flush_fp < B_proc
    // holds unconditionally even on tight 4-6 GiB budgets or low sys_ceiling.
    const uint64_t psync_ceiling =
        ComputePressureSyncCeiling(have_sample ? &ms : nullptr);
    if (psync_ceiling == 0ULL) {
      cap = 0ULL;
    } else if (psync_ceiling < std::numeric_limits<uint64_t>::max()) {
      const uint64_t gap = ComputeTargetPsyncGap(psync_ceiling);
      cap = std::min(cap, SaturatingSub(psync_ceiling, gap));
    }
  }
  plan.effective_target_bytes = cap;
  const uint64_t min_reserve =
      ComputeMinHeadroomBytes(plan.effective_target_bytes);
  const uint64_t mandatory_pair_transient =
      (T > 0 && N > 0)
          ? SaturatingMul(
                SaturatingMul(
                    SaturatingMul(static_cast<uint64_t>(T),
                                  static_cast<uint64_t>(N)),
                    static_cast<uint64_t>(N)),
                kTransientBytesPerPairElem)
          : 0ULL;
  const uint64_t admit_reserve =
      SaturatingAdd(min_reserve, mandatory_pair_transient);
  const uint64_t transient_reserve =
      ComputeTransientReserveBytes(T, N, plan.effective_target_bytes);
  const uint64_t headroom =
      std::max(min_reserve, transient_reserve);

  auto admit_or_fail_closed = [&](uint64_t tape_bytes, const char* label) {
    if (!g_gov.on || !M9UniversalGovEnvEnabled() || tape_bytes == 0ULL) return;
    const uint64_t hard_admit_limit =
        ComputeHardAdmitLimit(have_sample ? &ms : nullptr);
    const uint64_t min_required =
        SaturatingAdd(SaturatingAdd(live, tape_bytes), admit_reserve);
    if (min_required > hard_admit_limit && !AllowOversubscribe()) {
      char buf[640];
      std::snprintf(
          buf, sizeof(buf),
          "metaljax out of memory: %s EvoTrunk tape (%.2f GiB) + live "
          "footprint (%.2f GiB) + min reserve (%.2f GiB) + mandatory transient "
          "(%.2f GiB) = %.2f GiB exceeds safe budget limit %.2f GiB (B=%d T=%d "
          "S=%d N=%d pair_only=%d press=%d). Reduce sequence length/batch size, "
          "use a lower tape tier, close competing apps, raise "
          "METALJAX_MEM_BUDGET_MB, or set METALJAX_ALLOW_OVERSUBSCRIBE=1 to "
          "bypass.",
          label,
          static_cast<double>(tape_bytes) / static_cast<double>(kGiB),
          static_cast<double>(live) / static_cast<double>(kGiB),
          static_cast<double>(min_reserve) / static_cast<double>(kGiB),
          static_cast<double>(mandatory_pair_transient) /
              static_cast<double>(kGiB),
          static_cast<double>(min_required) / static_cast<double>(kGiB),
          static_cast<double>(hard_admit_limit) / static_cast<double>(kGiB),
          num_blocks, T, S, N, pair_only ? 1 : 0,
          have_sample ? ms.pressure : 1);
      std::fprintf(stderr, "[MetalTapePlanner] ERROR: %s\n", buf);
      throw std::runtime_error(buf);
    }
  };

  if (num_blocks <= 0) {
    plan.planned_tape_bytes = 0ULL;
    plan.pressure_sync_bytes = ComputePressureSyncBytes(
        plan.effective_target_bytes, have_sample ? &ms : nullptr);
    return plan;
  }

  const size_t nb_sz = static_cast<size_t>(num_blocks);
  if (requested != EvoTapeTier::kAuto) {
    plan.tiers.assign(nb_sz, requested);
    plan.planned_tape_bytes = SumPlannedTapeBytes(
        plan.tiers, T, S, N, pair_only, prune_t4_ln, opm_first);
    if (requested != EvoTapeTier::kT0 && plan.planned_tape_bytes > 0ULL) {
      admit_or_fail_closed(plan.planned_tape_bytes, TierLabel(requested));
    }
    if (plan.planned_tape_bytes > 0ULL) {
      RecordExternalLivePeak(plan.planned_tape_bytes);
    }
    plan.pressure_sync_bytes = ComputePressureSyncBytes(
        plan.effective_target_bytes, have_sample ? &ms : nullptr);
    return plan;
  }

  if (T <= 0 || N <= 0) {
    plan.tiers.assign(nb_sz, EvoTapeTier::kT1);
    plan.planned_tape_bytes = 0ULL;
    plan.pressure_sync_bytes = ComputePressureSyncBytes(
        plan.effective_target_bytes, have_sample ? &ms : nullptr);
    return plan;
  }

  const uint64_t nb = static_cast<uint64_t>(num_blocks);
  const uint64_t available =
      SaturatingSub(SaturatingSub(plan.effective_target_bytes, live), headroom);
  const uint64_t t1_per_blk = EstimateBlockTapeBytesWithPruning(
      T, S, N, EvoTapeTier::kT1, pair_only, prune_t4_ln, opm_first);
  const uint64_t t1_total = SaturatingMul(nb, t1_per_blk);

  admit_or_fail_closed(t1_total, "minimum T1");

  auto warn_t1_over_budget = [&]() {
    if (t1_total > available) {
      std::fprintf(
          stderr,
          "[MetalTapePlanner] WARNING: T1 minimum tape (%.2f GiB) + live "
          "footprint (%.2f GiB) + headroom (%.2f GiB) exceeds effective target "
          "%.2f GiB (B=%d T=%d S=%d N=%d pair_only=%d press=%d); keeping T1\n",
          static_cast<double>(t1_total) / static_cast<double>(kGiB),
          static_cast<double>(live) / static_cast<double>(kGiB),
          static_cast<double>(headroom) / static_cast<double>(kGiB),
          static_cast<double>(plan.effective_target_bytes) /
              static_cast<double>(kGiB),
          num_blocks, T, S, N, pair_only ? 1 : 0, have_sample ? ms.pressure : 1);
    }
  };

  // Active kernel memory pressure (warning/critical) or >= 1152 full-width
  // proteins: drop directly to uniform T1 for strict pageouts_delta == 0 safety.
  if ((have_sample && ms.pressure >= kPressureLevelWarning) ||
      (!pair_only && N >= 1152)) {
    warn_t1_over_budget();
    plan.tiers.assign(nb_sz, EvoTapeTier::kT1);
    plan.planned_tape_bytes = t1_total;
    plan.pressure_sync_bytes = ComputePressureSyncBytes(
        plan.effective_target_bytes, have_sample ? &ms : nullptr);
    return plan;
  }

  // T2.5_YT sits between T3_TM and T2 (default-ON in fbc13; opt-out via
  // METALJAX_ENABLE_T25_YT=0). Under M10 Slim-Tape with ZeroStatsYt, T2.5_slim
  // has the exact same footprint as slim T2 (5.50P) while eliminating cubic
  // TriMul replay, so omit kT2 from the ladder so upgrades go straight to
  // T2.5_slim (and Extra4 can use T2.5_slim without extra bytes).
  const bool use_t25_yt = AllowT25Yt();
  const bool slim_t25_dominates =
      use_t25_yt && SlimTapeTmEnabled() && ZeroStatsYtEnabled(N);
  EvoTapeTier ladder_buf[5];
  int ladder_len = 0;
  ladder_buf[ladder_len++] = EvoTapeTier::kT4;
  ladder_buf[ladder_len++] = EvoTapeTier::kT3Tm;
  if (use_t25_yt) ladder_buf[ladder_len++] = kTierT25Yt;
  if (!slim_t25_dominates) ladder_buf[ladder_len++] = EvoTapeTier::kT2;
  ladder_buf[ladder_len++] = EvoTapeTier::kT1;

  uint64_t per_blk[5] = {};
  for (int i = 0; i < ladder_len; ++i) {
    per_blk[i] = EstimateBlockTapeBytesWithPruning(
        T, S, N, ladder_buf[i], pair_only, prune_t4_ln, opm_first);
  }

  // Empirical M5 Max win: T3_TM beats T4 on latency and RAM at N=192 and N=480,
  // so AUTO caps at T3_TM unless METALJAX_EVO_TRUNK_ALLOW_AUTO_T4=1.
  EvoTapeTier max_tier = AllowAutoT4() ? EvoTapeTier::kT4 : EvoTapeTier::kT3Tm;
  // Cap 4-block ExtraMSA for N >= 640 so it does not steal T3_TM tape from the
  // 48 main Evoformer blocks that run afterwards. With T2.5_slim dominating
  // slim T2 at equal bytes (and smaller than legacy T2), Extra4 may use
  // T2.5_slim safely.
  if (num_blocks <= kExtraMsaMaxBlocks && N >= kExtraMsaCapMinN) {
    const EvoTapeTier extra_cap =
        slim_t25_dominates ? kTierT25Yt : EvoTapeTier::kT2;
    if (TierRank(max_tier) > TierRank(extra_cap)) {
      max_tier = extra_cap;
    }
  }
  int start_idx = 1;
  for (int i = 0; i < ladder_len; ++i) {
    if (ladder_buf[i] == max_tier) {
      start_idx = i;
      break;
    }
  }

  bool chose_full_pair = false;
  if (SaturatingMul(nb, per_blk[start_idx]) <= available) {
    plan.tiers.assign(nb_sz, ladder_buf[start_idx]);
    // Adaptive Slim-Tape: when full (non-slim) T3_TM/T4 fits every block in
    // the available budget (e.g. small_179/medium_457 on 128 GiB Macs), retain
    // full pair_after_* checkpoints to avoid linear post-op replay overhead.
    if (SlimTapeTaEnabled() &&
        (ladder_buf[start_idx] == EvoTapeTier::kT3Tm ||
         ladder_buf[start_idx] == EvoTapeTier::kT4)) {
      const uint64_t full_per_blk = EstimateBlockTapeBytesWithPruning(
          T, S, N, ladder_buf[start_idx], pair_only, prune_t4_ln, opm_first,
          /*force_full_pair=*/true);
      if (SaturatingMul(nb, full_per_blk) <= available) {
        chose_full_pair = true;
      }
    }
  } else if (t1_total >= available) {
    warn_t1_over_budget();
    plan.tiers.assign(nb_sz, EvoTapeTier::kT1);
  } else {
    plan.tiers.assign(nb_sz, EvoTapeTier::kT1);
    for (int i = start_idx + 1; i < ladder_len; ++i) {
      const uint64_t base_total = SaturatingMul(nb, per_blk[i]);
      if (base_total <= available) {
        plan.tiers.assign(nb_sz, ladder_buf[i]);
        const uint64_t delta =
            (per_blk[i - 1] > per_blk[i]) ? (per_blk[i - 1] - per_blk[i]) : 1ULL;
        const uint64_t upgrade_cnt =
            std::min(nb, (available - base_total) / delta);
        // LIFO upgrade: upgrade the last blocks first so backward frees the
        // heaviest buffers immediately, lowering peak memory monotonically.
        for (uint64_t k = 0ULL; k < upgrade_cnt; ++k) {
          plan.tiers[static_cast<size_t>(nb - 1ULL - k)] = ladder_buf[i - 1];
        }
        break;
      }
    }

    // M9-1: Residual packing pass. If leftover budget cannot afford another
    // primary step (e.g. T1->T2 ~1.01 GiB) but CAN afford cheaper upgrades on
    // already-promoted blocks (e.g. T2->T2.5_YT ~0.31 GiB), pack them LIFO
    // with strict monotonic accounting and zero overshoot.
    if (M9UniversalGovEnvEnabled()) {
      uint64_t used = SumPlannedTapeBytes(plan.tiers, T, S, N, pair_only,
                                          prune_t4_ln, opm_first);
      for (int j = ladder_len - 2; j > start_idx && used < available; --j) {
        if (per_blk[j - 1] <= per_blk[j]) continue;
        const uint64_t delta = per_blk[j - 1] - per_blk[j];
        if (available - used < delta) continue;
        for (uint64_t k = 0ULL; k < nb && (available - used) >= delta; ++k) {
          const size_t idx = static_cast<size_t>(nb - 1ULL - k);
          if (plan.tiers[idx] == ladder_buf[j]) {
            plan.tiers[idx] = ladder_buf[j - 1];
            used = SaturatingAdd(used, delta);
          }
        }
      }
    }
  }

  plan.planned_tape_bytes = SumPlannedTapeBytes(
      plan.tiers, T, S, N, pair_only, prune_t4_ln, opm_first, chose_full_pair);
  if (plan.planned_tape_bytes > 0ULL) {
    RecordExternalLivePeak(plan.planned_tape_bytes);
  }
  plan.pressure_sync_bytes = ComputePressureSyncBytes(
      plan.effective_target_bytes, have_sample ? &ms : nullptr);
  return plan;
}

bool IsEvoTrunkPlanFullPairTape(const std::vector<EvoTapeTier>& tiers,
                                uint64_t planned_tape_bytes,
                                int T,
                                int S,
                                int N,
                                bool pair_only,
                                bool prune_t4_ln,
                                bool opm_first) {
  if (!SlimTapeTaEnabled() || tiers.empty()) return false;
  const uint64_t slim_bytes = SumPlannedTapeBytes(
      tiers, T, S, N, pair_only, prune_t4_ln, opm_first, /*force_full_pair=*/false);
  const uint64_t full_bytes = SumPlannedTapeBytes(
      tiers, T, S, N, pair_only, prune_t4_ln, opm_first, /*force_full_pair=*/true);
  return full_bytes > slim_bytes && planned_tape_bytes >= full_bytes;
}

uint64_t ResolveDynamicPressureSyncBytes(const EvoTrunkBudgetPlan& plan) {
  MemSample ms{};
  const bool have_sample = g_gov.on;
  if (have_sample) {
    ms = governor_sample(/*force=*/false);
  }
  return ComputePressureSyncBytes(plan.effective_target_bytes,
                                  have_sample ? &ms : nullptr);
}

bool IsGovernorUnderMemoryPressure(uint64_t pressure_sync_bytes) {
  const int64_t fresh_foot_raw = ri_phys_footprint_now();
  const uint64_t fresh_foot =
      (fresh_foot_raw > 0) ? static_cast<uint64_t>(fresh_foot_raw) : 0ULL;
  const int64_t cur_budget = CurrentGovBudget();

  if (M9UniversalGovEnvEnabled()) {
    if (fresh_foot_raw > 0) {
      // Check fresh undiscounted footprint directly against hard process
      // budget and flush ceiling so idle MLX cache can never conceal a newly
      // crossed hard limit during the 20 ms sample interval.
      if (g_gov.on && cur_budget > 0 &&
          fresh_foot >= static_cast<uint64_t>(cur_budget)) {
        return true;
      }
      const int64_t cur_flush_fp = CurrentFlushFootprintBytes();
      if (cur_flush_fp > 0 &&
          fresh_foot >= MulPct(static_cast<uint64_t>(cur_flush_fp), 96ULL)) {
        return true;
      }
      const uint64_t mlx_cache =
          static_cast<uint64_t>(mlx::core::get_cache_memory());
      const uint64_t live_foot = SaturatingSub(fresh_foot, mlx_cache);
      if (pressure_sync_bytes > 0ULL && live_foot >= pressure_sync_bytes) {
        return true;
      }
    }
  } else if (pressure_sync_bytes > 0ULL) {
    if (fresh_foot_raw > 0 && fresh_foot >= pressure_sync_bytes) {
      return true;
    }
  }
  if (!g_gov.on) return false;
  const MemSample s = governor_sample(/*force=*/false);
  if (s.pressure >= kPressureLevelWarning) return true;
  if (g_gov.free_floor > 0) {
    const int64_t raw_emergency =
        std::min<int64_t>(kRawFreeEmergencyBytes, g_gov.free_floor / 8);
    if (s.free < raw_emergency) return true;
    const int64_t reclaimable =
        (s.file > 0 ? s.file / 2 : 0) + (s.purgeable > 0 ? s.purgeable / 2 : 0);
    const int64_t eff_free = (s.free > 0 ? s.free : 0) + reclaimable;
    if (eff_free < g_gov.free_floor / 4) return true;
  }
  if (g_gov.sys_ceiling > 0) {
    if (s.claimed >= g_gov.sys_ceiling) return true;
    if (M9UniversalGovEnvEnabled() && fresh_foot_raw > 0 && s.claimed >= 0 &&
        s.footprint >= 0) {
      const uint64_t other_claimed = static_cast<uint64_t>(
          std::max<int64_t>(0, OtherClaimedBytes(s)));
      if (SaturatingAdd(other_claimed, fresh_foot) >=
          static_cast<uint64_t>(g_gov.sys_ceiling)) {
        return true;
      }
    }
  }
  if (cur_budget > 0 && s.footprint > 0 && s.footprint >= cur_budget) {
    return true;
  }
  return false;
}

bool M9UniversalGovAvailable() { return M9UniversalGovEnvEnabled(); }

}  // namespace metaljax

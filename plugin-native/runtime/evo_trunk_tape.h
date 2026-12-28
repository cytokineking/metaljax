#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "m7_hooks.h"
#include "mlx/mlx.h"

namespace metaljax {

enum class EvoTapeTier : uint8_t {
  kT0 = 0,
  kT1 = 1,
  kT2 = 2,
  kT3Tm = 3,
  kT4 = 4,
  kT25Yt = 5,
  kAuto = 255,
};

// Monotonic retention-depth ordering (kT25Yt=5 sits strictly between kT2 and
// kT3Tm so ordered comparisons never misclassify kT25Yt above kT3Tm/kT4).
inline constexpr int EvoTapeTierRank(EvoTapeTier t) noexcept {
  switch (t) {
    case EvoTapeTier::kT0: return 0;
    case EvoTapeTier::kT1: return 1;
    case EvoTapeTier::kT2: return 2;
    case EvoTapeTier::kT25Yt: return 3;
    case EvoTapeTier::kT3Tm: return 4;
    case EvoTapeTier::kT4: return 5;
    default: return -1;
  }
}

inline constexpr bool IsValidExplicitEvoTapeTier(uint8_t raw) noexcept {
  return raw <= static_cast<uint8_t>(EvoTapeTier::kT25Yt);
}

inline uint64_t EvoTapeArrayNbytes(const std::optional<mlx::core::array>& a) {
  return a.has_value() ? static_cast<uint64_t>(a->nbytes()) : 0ULL;
}

// Per-block zero-copy tape storage. Keeping tensors per block avoids
// flat 48-block stacking copies and keeps individual buffers < INT32_MAX elems.
struct EvoTrunkBlockTape {
  EvoTapeTier tier = EvoTapeTier::kT0;
  uint64_t approx_bytes = 0;
  bool keep_full_pair_tape = false;

  // T1: block inputs.
  std::optional<mlx::core::array> msa_in;
  std::optional<mlx::core::array> pair_in;

  // T2: pair checkpoints + triangle attention outputs/LSE + PT ReLU mask.
  std::optional<mlx::core::array> pair_after_opm;
  std::optional<mlx::core::array> pair_after_tmo;
  std::optional<mlx::core::array> pair_after_tmi;
  std::optional<mlx::core::array> pair_after_tas;
  std::optional<mlx::core::array> pair_after_tae;
  std::optional<mlx::core::array> ta_start_out;
  std::optional<mlx::core::array> ta_start_lse;
  std::optional<mlx::core::array> ta_end_out;
  std::optional<mlx::core::array> ta_end_lse;
  std::optional<mlx::core::array> pt_relu_mask_u32;

  // T2: MSA & OPM track.
  std::optional<mlx::core::array> msa_after_row;
  std::optional<mlx::core::array> msa_after_col;
  std::optional<mlx::core::array> msa_row_out;
  std::optional<mlx::core::array> msa_row_lse;
  std::optional<mlx::core::array> msa_row_qkvg;
  std::optional<mlx::core::array> msa_row_bias;
  std::optional<mlx::core::array> msa_col_qkvg;
  std::optional<mlx::core::array> msa_trans_h;
  std::optional<mlx::core::array> opm_ln_msa;
  std::optional<mlx::core::array> opm_lr;

  // T3_TM: TriangleMultiplication intermediates.
  std::optional<mlx::core::array> tmo_at;
  std::optional<mlx::core::array> tmo_bt;
  std::optional<mlx::core::array> tmo_yt;
  std::optional<mlx::core::array> tmo_ln_stats;
  std::optional<mlx::core::array> tmi_at;
  std::optional<mlx::core::array> tmi_bt;
  std::optional<mlx::core::array> tmi_yt;
  std::optional<mlx::core::array> tmi_ln_stats;

  // T4: full activation & LayerNorm input retention.
  std::optional<mlx::core::array> ta_start_qkvg;
  std::optional<mlx::core::array> ta_start_bias;
  std::optional<mlx::core::array> ta_end_qkvg;
  std::optional<mlx::core::array> ta_end_bias;
  std::optional<mlx::core::array> tmo_ln_in;
  std::optional<mlx::core::array> tmi_ln_in;
  std::optional<mlx::core::array> ta_start_ln_in;
  std::optional<mlx::core::array> ta_end_ln_in;
  std::optional<mlx::core::array> pt_ln_in;

  uint64_t ComputeBytes() const {
    uint64_t total = 0;
    total += EvoTapeArrayNbytes(msa_in);
    total += EvoTapeArrayNbytes(pair_in);
    total += EvoTapeArrayNbytes(pair_after_opm);
    total += EvoTapeArrayNbytes(pair_after_tmo);
    total += EvoTapeArrayNbytes(pair_after_tmi);
    total += EvoTapeArrayNbytes(pair_after_tas);
    total += EvoTapeArrayNbytes(pair_after_tae);
    total += EvoTapeArrayNbytes(ta_start_out);
    total += EvoTapeArrayNbytes(ta_start_lse);
    total += EvoTapeArrayNbytes(ta_end_out);
    total += EvoTapeArrayNbytes(ta_end_lse);
    total += EvoTapeArrayNbytes(pt_relu_mask_u32);
    total += EvoTapeArrayNbytes(msa_after_row);
    total += EvoTapeArrayNbytes(msa_after_col);
    total += EvoTapeArrayNbytes(msa_row_out);
    total += EvoTapeArrayNbytes(msa_row_lse);
    total += EvoTapeArrayNbytes(msa_row_qkvg);
    total += EvoTapeArrayNbytes(msa_row_bias);
    total += EvoTapeArrayNbytes(msa_col_qkvg);
    total += EvoTapeArrayNbytes(msa_trans_h);
    total += EvoTapeArrayNbytes(opm_ln_msa);
    total += EvoTapeArrayNbytes(opm_lr);
    total += EvoTapeArrayNbytes(tmo_at);
    total += EvoTapeArrayNbytes(tmo_bt);
    total += EvoTapeArrayNbytes(tmo_yt);
    total += EvoTapeArrayNbytes(tmo_ln_stats);
    total += EvoTapeArrayNbytes(tmi_at);
    total += EvoTapeArrayNbytes(tmi_bt);
    total += EvoTapeArrayNbytes(tmi_yt);
    total += EvoTapeArrayNbytes(tmi_ln_stats);
    total += EvoTapeArrayNbytes(ta_start_qkvg);
    total += EvoTapeArrayNbytes(ta_start_bias);
    total += EvoTapeArrayNbytes(ta_end_qkvg);
    total += EvoTapeArrayNbytes(ta_end_bias);
    total += EvoTapeArrayNbytes(tmo_ln_in);
    total += EvoTapeArrayNbytes(tmi_ln_in);
    total += EvoTapeArrayNbytes(ta_start_ln_in);
    total += EvoTapeArrayNbytes(ta_end_ln_in);
    total += EvoTapeArrayNbytes(pt_ln_in);
    return total;
  }

  void Clear() {
    msa_in.reset();
    pair_in.reset();
    pair_after_opm.reset();
    pair_after_tmo.reset();
    pair_after_tmi.reset();
    pair_after_tas.reset();
    pair_after_tae.reset();
    ta_start_out.reset();
    ta_start_lse.reset();
    ta_end_out.reset();
    ta_end_lse.reset();
    pt_relu_mask_u32.reset();
    msa_after_row.reset();
    msa_after_col.reset();
    msa_row_out.reset();
    msa_row_lse.reset();
    msa_row_qkvg.reset();
    msa_row_bias.reset();
    msa_col_qkvg.reset();
    msa_trans_h.reset();
    opm_ln_msa.reset();
    opm_lr.reset();
    tmo_at.reset();
    tmo_bt.reset();
    tmo_yt.reset();
    tmo_ln_stats.reset();
    tmi_at.reset();
    tmi_bt.reset();
    tmi_yt.reset();
    tmi_ln_stats.reset();
    ta_start_qkvg.reset();
    ta_start_bias.reset();
    ta_end_qkvg.reset();
    ta_end_bias.reset();
    tmo_ln_in.reset();
    tmi_ln_in.reset();
    ta_start_ln_in.reset();
    ta_end_ln_in.reset();
    pt_ln_in.reset();
    tier = EvoTapeTier::kT0;
    approx_bytes = 0;
    keep_full_pair_tape = false;
  }
};

struct EvoTrunkTapeEntry {
  uint64_t tape_id = 0;
  uint64_t epoch = 0;
  uint64_t exec_scope_id = 0;
  int num_blocks = 0;
  bool pair_only = false;
  bool opm_first = true;
  bool consume_once = true;
  std::vector<EvoTrunkBlockTape> blocks;
  uint64_t total_bytes = 0;
  NRealCompactionPlan compact_plan;
  std::optional<mlx::core::array> compact_orig_idx;
};

class EvoTrunkTapeStore {
 public:
  static constexpr size_t kMaxRetainedNonConsume = 2;

  uint64_t BeginExecScope() noexcept;
  void EndExecScope(uint64_t scope_id) noexcept;
  uint64_t CurrentExecScope() const noexcept;
  bool HasLiveConsumeOnceTapes() const noexcept {
    return live_consume_once_count_.load(std::memory_order_acquire) != 0;
  }

  std::pair<uint64_t, uint64_t> Register(EvoTrunkTapeEntry&& entry);
  std::shared_ptr<EvoTrunkTapeEntry> Acquire(uint64_t tape_id, uint64_t epoch);
  void ReleaseBlock(const std::shared_ptr<EvoTrunkTapeEntry>& entry,
                    int block_idx);
  void Release(uint64_t tape_id, uint64_t epoch);
  uint64_t TotalTrackedBytes() const;

 private:
  mutable std::mutex mu_;
  std::atomic<uint64_t> next_tape_id_{1};
  std::atomic<uint64_t> next_epoch_{1};
  std::atomic<uint64_t> next_scope_id_{1};
  std::atomic<size_t> live_consume_once_count_{0};
  uint64_t total_tracked_bytes_ = 0;
  std::unordered_map<uint64_t, std::shared_ptr<EvoTrunkTapeEntry>> entries_;
  std::deque<uint64_t> non_consume_lru_;
};

EvoTrunkTapeStore& GlobalEvoTrunkTapeStore();

// RAII execution-scope guard used by Program::run so unconsumed
// consume_once=true tapes created during an execution are always reaped on
// normal exit or exception.
struct EvoTrunkTapeExecScope {
  uint64_t scope_id;
  EvoTrunkTapeExecScope() noexcept
      : scope_id(GlobalEvoTrunkTapeStore().BeginExecScope()) {}
  ~EvoTrunkTapeExecScope() noexcept {
    GlobalEvoTrunkTapeStore().EndExecScope(scope_id);
  }
  EvoTrunkTapeExecScope(const EvoTrunkTapeExecScope&) = delete;
  EvoTrunkTapeExecScope& operator=(const EvoTrunkTapeExecScope&) = delete;
};

std::vector<EvoTapeTier> PlanEvoTrunkTiers(
    int num_blocks,
    int T,
    int S,
    int N,
    EvoTapeTier requested,
    bool pair_only,
    uint64_t target_phys_bytes = 62ULL * 1024 * 1024 * 1024);

// Returns true when M10 Slim-Tape was bypassed because full (non-slim) T3_TM/T4
// fits all blocks within the available memory budget.
bool IsEvoTrunkPlanFullPairTape(const std::vector<EvoTapeTier>& tiers,
                                uint64_t planned_tape_bytes,
                                int T,
                                int S,
                                int N,
                                bool pair_only,
                                bool prune_t4_ln,
                                bool opm_first);

}  // namespace metaljax

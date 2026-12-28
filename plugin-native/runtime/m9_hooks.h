#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "m8_hooks.h"

namespace metaljax {

// ============================================================================
// Wave M9 (fbc16) frozen internal hook interfaces & capability reservations.
//
// Strictly file-disjoint ownership boundaries:
//   - M9-1: m4_tape_policy.cc, memory.cc, runtime.cc
//           (universal RAM-proportional governor, smooth unlock, zero-thrash
//            flush_bound, residual T2->T2.5_YT, low-RAM admission control,
//            read-independent peak decay)
//   - M9-2: flash_tri_attn.cc
//           (KvOnlyCoopFwd zero-copy strided w_q_ld/w_g_ld + M1/M2 exact
//            BF16->FP32 fallback + relaxed_precision=false; dkv SRAM dropped)
//   - M9-3: pair_transition.cc
//           (static tensor_inline MPP PairTransition v2 Fwd+Bwd, zero
//            compiler_barrier)
//   - M9-4: m7_nreal_compact.cc, template_pair_stack.cc
//           (budget-aware TemplatePairStack TriMul tape + NReal compaction
//            cache/fast-path)
// ============================================================================

// Wave M9 64-bit capability bit constants for metaljax_fbc_kernels_abi_v2().
// Bits 38..41 remain OFF at M9-ABI base until each worker flips its probe.
constexpr uint64_t kCapM9UniversalGov = (1ULL << 38);             // 0x04000000000ULL (M9-1)
constexpr uint64_t kCapM9TriAttnStridedAndDkvSram = (1ULL << 39); // 0x08000000000ULL (M9-2)
constexpr uint64_t kCapM9PairTransMppV2 = (1ULL << 40);           // 0x10000000000ULL (M9-3)
constexpr uint64_t kCapM9CompactAndTplBudget = (1ULL << 41);      // 0x20000000000ULL (M9-4)

// Env-flag helpers (default ON; explicit "0" disables).
inline bool M9EnvDefaultOn(const char* name) {
  const char* s = std::getenv(name);
  return !s || std::strcmp(s, "0") != 0;
}

inline bool M9UniversalGovEnvEnabled() {
  return M9EnvDefaultOn("METALJAX_M9_UNIVERSAL_GOV");
}

inline bool M9TriAttnStridedDkvEnvEnabled() {
  return M9EnvDefaultOn("METALJAX_M9_TRIATTN_V2");
}

inline bool M9PairTransMppV2EnvEnabled() {
  return M9EnvDefaultOn("METALJAX_M9_PAIR_TRANS_V2");
}

inline bool M9CompactTplBudgetEnvEnabled() {
  return M9EnvDefaultOn("METALJAX_M9_COMPACT_TPL");
}

// Runtime probes wired into metaljax_fbc_kernels_abi_v2() in metal_client.cc.
// Each probe is stubbed false at M9-ABI base inside its owning worker file so
// M9-1..M9-4 never need to touch metal_client.cc.
bool M9UniversalGovAvailable();             // m4_tape_policy.cc (M9-1)
bool M9TriAttnStridedAndDkvSramAvailable(); // flash_tri_attn.cc (M9-2)
bool M9PairTransMppV2Available();           // pair_transition.cc (M9-3)
bool M9CompactAndTplBudgetAvailable();      // m7_nreal_compact.cc (M9-4)

}  // namespace metaljax

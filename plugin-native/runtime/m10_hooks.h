#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "m9_hooks.h"

namespace metaljax {

// ============================================================================
// Wave M10 (fbc17) frozen internal hook interfaces & capability reservations.
//
// Strictly file-disjoint ownership boundaries:
//   - M10-1: m10_triattn_bwd.{h,cc}
//            (MPP static tensor_inline Flash TriAttn backward)
//   - M10-2: flash_tri_attn.cc
//            (exact MPP KvOnlyCoopFwd)
//   - M10-3: tri_mul.cc
//            (SLC-tuned MPP TriMul)
//   - M10-4: m7_monomer_epilogue.cc
//            (v4 MPP monomer epilogue / post-ops)
//   - M10-5: evo_trunk_metal.cc
//            (de-synced trunk launch & slim tape)
// ============================================================================

// Wave M10 64-bit capability bit constants for metaljax_fbc_kernels_abi_v2().
// Bits 42..46 remain OFF at M10-ABI base until each worker flips its probe.
constexpr uint64_t kCapM10TriAttnBwdMpp = (1ULL << 42);      // 0x040000000000ULL (M10-1)
constexpr uint64_t kCapM10KvCoopExactMpp = (1ULL << 43);     // 0x080000000000ULL (M10-2)
constexpr uint64_t kCapM10TriMulSlcMpp = (1ULL << 44);       // 0x100000000000ULL (M10-3)
constexpr uint64_t kCapM10PostOpsV4Mpp = (1ULL << 45);       // 0x200000000000ULL (M10-4)
constexpr uint64_t kCapM10DeSyncAndSlimTape = (1ULL << 46);  // 0x400000000000ULL (M10-5)

// Env-flag helpers (default ON; explicit "0" disables).
inline bool M10TriAttnBwdMppEnvEnabled() {
  return M9EnvDefaultOn("METALJAX_M10_TRIATTN_BWD_MPP");
}

inline bool M10KvCoopExactMppEnvEnabled() {
  return M9EnvDefaultOn("METALJAX_M10_KVCOOP_EXACT_MPP");
}

inline bool M10TriMulSlcMppEnvEnabled() {
  return M9EnvDefaultOn("METALJAX_M10_TRIMUL_SLC_MPP");
}

inline bool M10PostOpsV4MppEnvEnabled() {
  return M9EnvDefaultOn("METALJAX_M10_POSTOPS_V4");
}

inline bool M10DeSyncEnvEnabled() {
  return M9EnvDefaultOn("METALJAX_M10_DESYNC");
}

inline bool M10SlimTapeEnvEnabled() {
  return M9EnvDefaultOn("METALJAX_M10_SLIM_TAPE");
}

// Runtime probes wired into metaljax_fbc_kernels_abi_v2() in metal_client.cc.
// Each probe is stubbed false at M10-ABI base inside its owning track file so
// M10-1..M10-5 never need to touch metal_client.cc or BUILD.
bool M10TriAttnBwdMppAvailable();     // m10_triattn_bwd.cc     (M10-1)
bool M10KvCoopExactMppAvailable();    // flash_tri_attn.cc      (M10-2)
bool M10TriMulSlcMppAvailable();      // tri_mul.cc             (M10-3)
bool M10PostOpsV4MppAvailable();      // m7_monomer_epilogue.cc (M10-4)
bool M10DeSyncAndSlimTapeAvailable(); // evo_trunk_metal.cc     (M10-5)

}  // namespace metaljax

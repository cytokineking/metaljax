#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "mlx/mlx.h"
#include "struct_module_metal.h"
#include "template_pair_stack.h"

namespace metaljax {

// ============================================================================
// Wave M7 (fbc14) frozen internal hook interfaces.
//
// Strictly file-disjoint ownership boundaries:
//   - M7-1: m7_monomer_epilogue.cc (fused PairTrans+AddRes+LN+proj8 + T0 scratch)
//   - M7-2: m7_nreal_compact.cc (N_real compaction analysis / gather / scatter)
//   - M7-3a: struct_module_metal.{h,cc} (fused StructureModule loop fwd/bwd)
//   - M7-3b: template_pair_stack.{h,cc} (fused TemplatePairStack fwd/bwd)
//   - M7-4: m7_direct_encoder.cc, m7_tape_arena.cc, m7_shader_cache.cc,
//           metal/metal_lowercache.{h,cc} (direct encoder, tape arena,
//           shader cache, lowering cache)
// ============================================================================

// Wave M7 64-bit capability bit constants for metaljax_fbc_kernels_abi()
// (bits 27..31) and metaljax_fbc_kernels_abi_v2() (bits 32..33).
// At M7-ABI base, bits 0..26 minus reserved bit 10 equal 0x07fffbff and
// kCapAbiV2Ext (bit 31) is ON -> caps == 0x87fffbff, caps_v2 == 0x87fffbff.
// Feature bits 27..30 and 32..33 remain OFF until lit by their track probes.
constexpr uint64_t kCapM7MonomerEpilogue = 1u << 27;  // 0x08000000ULL  (M7-1)
constexpr uint64_t kCapM7NRealCompact = 1u << 28;     // 0x10000000ULL  (M7-2)
constexpr uint64_t kCapM7StructModule = 1u << 29;     // 0x20000000ULL  (M7-3a)
constexpr uint64_t kCapM7TemplateStack = 1u << 30;    // 0x40000000ULL  (M7-3b)
constexpr uint64_t kCapAbiV2Ext = 1u << 31;           // 0x80000000ULL  (abi_v2 exported)
constexpr uint64_t kCapM7DirectArena = 1ULL << 32;    // 0x100000000ULL (M7-4)
constexpr uint64_t kCapM7LowerCache = 1ULL << 33;     // 0x200000000ULL (M7-4)

// ----------------------------------------------------------------------------
// 1. Monomer epilogue & T0 trunk scratch (owned by M7-1: m7_monomer_epilogue.cc)
// ----------------------------------------------------------------------------

// Runtime probe for M7-1 fused monomer epilogue / T0 scratch kernels
// (drives kCapM7MonomerEpilogue = 1u << 27). Stubbed false at M7-ABI base.
bool M7MonomerEpilogueAvailable();

// Fused PairTransition + residual add + optional next-block LayerNorm +
// optional 8-head MSA row bias projection (C_z = 128).
// Returns:
//   - {pair_out} when !emit_next_ln && !write_proj8
//   - {pair_out, next_ln} when emit_next_ln && !write_proj8
//   - {pair_out, next_ln, proj8} when write_proj8 (implies emit_next_ln)
std::vector<mlx::core::array> RunPairTransAddResLnProj8C128(
    bool batched,
    int T,
    int N,
    const mlx::core::array& pt_ln,
    const mlx::core::array& bf16_slab,
    const mlx::core::array& f32_slab,
    const mlx::core::array& pair_in,
    int64_t b_bf16,
    int64_t b_f32,
    int64_t next_b_bf16,
    int64_t next_b_f32,
    bool emit_next_ln,
    bool write_proj8,
    float eps);

// Opaque T0 trunk scratch bundle populated by BuildT0TrunkScratch().
struct M7T0TrunkScratch {
  std::vector<mlx::core::array> arrays;
  int64_t num_blocks = 0;
  int64_t T = 1;
  int64_t S = 0;
  int64_t N = 0;
  bool pair_only = false;
  bool opm_first = true;
};

// Precomputes loop-invariant T0 trunk scratch tensors for monomer/batched replay.
M7T0TrunkScratch BuildT0TrunkScratch(
    const mlx::core::array& msa_mask,
    const mlx::core::array& pair_mask,
    const mlx::core::array& bf16_slab,
    const mlx::core::array& f32_slab,
    int64_t num_blocks,
    bool batched,
    int T,
    int S,
    int N,
    bool pair_only,
    bool opm_first);

// ----------------------------------------------------------------------------
// 2. N_real sequence compaction (owned by M7-2: m7_nreal_compact.cc)
// ----------------------------------------------------------------------------

// Runtime probe for M7-2 N_real compaction (drives kCapM7NRealCompact =
// 1u << 28). Stubbed false at M7-ABI base.
bool M7NRealCompactAvailable();

// Env-toggle helper (guaranteed false when M7NRealCompactAvailable() is false).
bool M7NRealCompactEnabled();

struct NRealCompactionPlan {
  bool active = false;
  int T = 1;
  int N_full = 0;
  int N_real = 0;
  int N_pad = 0;
  std::vector<int32_t> real_indices;
};

NRealCompactionPlan AnalyzeNRealCompaction(
    const mlx::core::array& pair_mask,
    int T,
    int N_full);

bool ValidateMsaMaskForCompaction(
    const mlx::core::array& msa_mask,
    const NRealCompactionPlan& plan);

std::vector<mlx::core::array> GatherNRealInputs(
    const std::vector<mlx::core::array>& inputs,
    const NRealCompactionPlan& plan);

std::vector<mlx::core::array> ScatterNRealOutputs(
    const std::vector<mlx::core::array>& compact_outputs,
    const std::vector<mlx::core::array>& full_shapes_ref,
    const NRealCompactionPlan& plan);

// ----------------------------------------------------------------------------
// 3. Fused StructureModule loop (owned by M7-3a: struct_module_metal.{h,cc})
//    StructModuleAttrs, M7StructModuleAvailable(), StructModuleLoopForward(),
//    and StructModuleLoopBackward() are declared in struct_module_metal.h.
// ----------------------------------------------------------------------------

// ----------------------------------------------------------------------------
// 4. Fused TemplatePairStack (owned by M7-3b: template_pair_stack.{h,cc})
//    TemplateStackAttrs, M7TemplateStackAvailable(), TemplatePairStackForward(),
//    and TemplatePairStackBackward() are declared in template_pair_stack.h.
// ----------------------------------------------------------------------------

// ----------------------------------------------------------------------------
// 5. Direct encoder, tape arena, shader cache, lowering cache
//    (owned by M7-4: m7_direct_encoder.cc, m7_tape_arena.cc,
//     m7_shader_cache.cc, metal/metal_lowercache.{h,cc})
// ----------------------------------------------------------------------------

// Runtime probe for M7-4 direct encoder support (internal helper).
bool M7DirectEncoderAvailable();

// Runtime probe for M7-4 direct encoder + tape arena (drives
// kCapM7DirectArena = 1ULL << 32 in metaljax_fbc_kernels_abi_v2()).
// Stubbed false at M7-ABI base.
bool M7DirectArenaAvailable();

// Runtime probe for M7-4 lowering cache (drives
// kCapM7LowerCache = 1ULL << 33 in metaljax_fbc_kernels_abi_v2()).
// Defined in metal/metal_lowercache.cc; stubbed false at M7-ABI base.
bool M7LowerCacheAvailable();

// Persistent/in-memory compiled shader binary cache hooks (m7_shader_cache.cc).
bool M7ShaderCacheLookup(const std::string& key,
                         std::vector<uint8_t>* out_blob);
bool M7ShaderCacheStore(const std::string& key,
                        const std::vector<uint8_t>& blob);

}  // namespace metaljax

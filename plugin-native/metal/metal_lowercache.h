#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "metal/metal_lowering.h"
#include "mlx/mlx.h"
#include "runtime/m7_hooks.h"

namespace metaljax {

// Owned by M7-4 (metal/metal_lowercache.{h,cc}).
// M7LowerCacheAvailable() is declared in runtime/m7_hooks.h and remains false
// on this standalone branch until M7-INT wires metal_executable.h and
// metal_client.cc::LoadSerializedExecutable.

constexpr uint32_t kLowerCacheMagic = 0x434C4A4Du;  // "MJLC" little-endian
constexpr uint32_t kLowerCacheFormatVersion = 1;

// Explicit, ABI-independent snapshot of a Program entry / tree for zero-MLIR
// tape serialization and round-trip testing without modifying frozen program.h.
struct SerializableEntry {
  int32_t op = 0;
  std::vector<int32_t> ins;
  std::vector<int32_t> outs;
  std::vector<int64_t> attrs;
  std::vector<double> fattrs;
  std::optional<mlx::core::array> payload;  // kConstant only
  int64_t regrid = -1;
  std::vector<int32_t> drops;
  std::vector<std::shared_ptr<struct SerializableProgram>> regions;
  int64_t bytes = 0;
  bool has_msl = false;
  bool has_host = false;
};

struct SerializableProgram {
  int32_t num_slots = 0;
  int32_t num_args = 0;
  std::vector<SerializableEntry> ops;
  std::vector<int32_t> outputs;
  std::vector<int32_t> copies;
  bool compile = false;
  std::vector<int32_t> anchors;
  int64_t max_repeat = 1;
};

struct DeserializedLoweredCache {
  LoweredProgram lowered;
  std::string name;
  std::optional<SerializableProgram> tape;
  bool has_tape = false;
  bool has_stablehlo = false;
};

// Fingerprint of the lowering cache ABI (format version + opcode table + dtype
// table + optional plugin caps_v2 mask).
uint64_t ComputeLowerCacheAbiTag(uint64_t caps_v2 = 0);

// Full recursive tape serializer/deserializer (Mode 1, zero-MLIR).
// Declines with UnimplementedError if any entry has has_host / kHostCall or
// has_msl (process-local pointers / generated runtime plans).
absl::StatusOr<std::string> SerializeTapeProgram(
    const SerializableProgram& prog, uint64_t caps_v2 = 0);
absl::StatusOr<SerializableProgram> DeserializeTapeProgram(
    absl::string_view serialized, uint64_t expected_caps_v2 = 0);

// Converts a deserialized SerializableProgram back into a runnable Program.
absl::StatusOr<std::shared_ptr<Program>> BuildProgramFromSerializable(
    const SerializableProgram& prog);

// Snapshots a live Program into a SerializableProgram (fails with
// UnimplementedError if any entry holds kHostCall/HostFn or kMslScan/MslPlan).
absl::StatusOr<SerializableProgram> SnapshotProgramToSerializable(
    const Program& prog);

// Mode-1 serializer for an already-fused SerializableProgram (sets
// kFlagHasTape | kFlagTapeIsFused so cache loads bypass LowerModuleFused).
absl::StatusOr<std::string> SerializeMetalExecutableMode1Fused(
    const LoweredProgram& lowered,
    absl::string_view name,
    uint64_t caps_v2,
    const SerializableProgram& fused_tape);

// Complete LoweredProgram serializer ("MJLC" + metadata + ValueSpecs + optional
// Mode 1 tape tree + Mode 2 StableHLO MLIR bytecode + SHA-256 footer).
// Declines with UnimplementedError if:
//   - lowered.packs is non-empty (process-local packed weight buffers),
//   - optional tape contains kHostCall / has_host / has_msl, or
//   - neither tape nor lowered.stablehlo bytecode is present.
absl::StatusOr<std::string> SerializeMetalExecutableImpl(
    const LoweredProgram& lowered,
    absl::string_view name,
    uint64_t caps_v2 = 0,
    const SerializableProgram* optional_tape = nullptr);

// Validates magic, format version, abi_tag, bounds, and SHA-256 footer,
// returning InvalidArgumentError on any corruption/truncation/mismatch and
// UnimplementedError on non-serializable entries.
absl::StatusOr<DeserializedLoweredCache> DeserializeMetalExecutableImpl(
    absl::string_view serialized,
    uint64_t expected_caps_v2 = 0);

// Ready-to-wire implementation for MetalClient::LoadSerializedExecutable().
// `rebuild_from_stablehlo` is invoked only in Mode 2 (when the archive carries
// StableHLO bytecode rather than a Mode 1 tape tree), allowing metal_lowercache
// to remain free of XLA pjrt/mlir_to_hlo dependencies.
using RebuildFromStablehloFn =
    std::function<absl::StatusOr<LoweredProgram>(absl::string_view)>;

absl::StatusOr<DeserializedLoweredCache> LoadSerializedExecutableImpl(
    absl::string_view serialized,
    uint64_t expected_caps_v2,
    const RebuildFromStablehloFn& rebuild_from_stablehlo);

}  // namespace metaljax

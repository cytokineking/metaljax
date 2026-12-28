/* metaljax: fully-native PJRT plugin for Apple-silicon GPUs (Stage 2).

Licensed under the Apache License, Version 2.0.
==============================================================================*/

#include "metal/metal_executable.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "metal/metal_buffer.h"
#include "metal/metal_lowercache.h"
#include "metal/metal_names.h"
#include "metal/metal_recognize.h"
#include "metal/metal_stream.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Visitors.h"
#include "mlx/mlx.h"
#include "program.h"
#include "xla/hlo/translate/stablehlo.h"
#include "xla/layout_util.h"
#include "xla/pjrt/mlir_to_hlo.h"
#include "xla/pjrt/pjrt_layout.h"
#include "xla/pjrt/utils.h"
#include "xla/shape_util.h"
#include "xla/tsl/platform/statusor.h"

namespace metaljax {

bool ConsumeHydratedMode1Tape(const std::shared_ptr<const Program>& prog);
using StablehloValidatorFn = absl::Status (*)(absl::string_view);
void RegisterStablehloValidatorForLowerCache(StablehloValidatorFn fn);
absl::StatusOr<std::string> SerializeMetalExecutableMode2AllowHostLinalg(
    const LoweredProgram& lowered, absl::string_view name, uint64_t caps_v2);

namespace {

std::atomic<int64_t> g_lower_module_fused_calls{0};

const bool kLowerCacheTrace = [] {
  const char* v = std::getenv("METALJAX_LOWERCACHE_TRACE");
  return v != nullptr && std::strcmp(v, "1") == 0;
}();

namespace mx = mlx::core;

bool SameShape(const mx::array& a, const ValueSpec& spec) {
  if (a.shape().size() != spec.dims.size()) return false;
  for (size_t i = 0; i < spec.dims.size(); i++)
    if (static_cast<int64_t>(a.shape()[i]) != spec.dims[i]) return false;
  return true;
}

std::string ShapeString(const mx::array& a) {
  std::string s = "[";
  for (size_t i = 0; i < a.shape().size(); i++)
    absl::StrAppend(&s, i ? "," : "", a.shape()[i]);
  return absl::StrCat(s, "]");
}

// METALJAX_DEBUG=1 reports what one execute spent of the runtime's cadences.
// The counters are the executor's own (native/program.h `g_stats`), so this
// is the only window a process with no interpreter in it has on them -- and
// the loop counters are what say the flush discipline a long loop depends on
// really engaged.  Process-wide and unsynchronized, like the counters
// themselves: with two executes in flight the delta below attributes some of
// the other one's work, which is a diagnostic's business and not a run's.
const bool kDebug = [] {
  const char* v = std::getenv("METALJAX_DEBUG");
  return v != nullptr && std::string(v) == "1";
}();

// METALJAX_TIMING=1 (dev-only diagnosis): per-execute phase report on
// stderr -- where one PJRT execute's wall time went, split into argument
// wrap, tape selection, the tape walk (itself split into graph building vs
// blocking at sync points, via the g_stats wait counters), the final eval,
// the contiguity fixups and the result wrap.  The decode-floor probe this
// was built for is notes/row10 phase 2.
const bool kTiming = [] {
  const char* v = std::getenv("METALJAX_TIMING");
  return v != nullptr && std::string(v) == "1";
}();

// METALJAX_VERIFY_COMPILE=1 compares the two paths; =dump also prints the
// arguments and both answers of whatever diverged.
const char* const kVerifyCompileEnv = std::getenv("METALJAX_VERIFY_COMPILE");
const bool kVerifyCompile = kVerifyCompileEnv != nullptr;
const bool kVerifyDump =
    kVerifyCompile && std::string(kVerifyCompileEnv) == "dump";

std::string StatsDelta(const Stats& before, const Stats& after) {
  return absl::StrFormat(
      // `trim` is how many hard flushes trimmed MLX's pool back to
      // `METALJAX_FLUSH_CLEAR_MB` -- the excess only, where this used to
      // read `clear` and dump the whole pool (P25).
      "flushes=%d(+trim %d) loop_flushes=%d(+clear %d) ingest=%dMB(+clear %d) "
      "limit_retries=%d "
      "serial_loops=%d pipelined_loops=%d pipelined_steps=%d"
      "(+ahead %d, declined %d) "
      "compiles=%d compiled_calls=%d unrolls=%d drops=%d/%d "
      "spec=%d/%d(+folds %d, declined %d)",
      after.flushes - before.flushes,
      after.cache_trims - before.cache_trims,
      after.loop_flushes - before.loop_flushes,
      after.loop_clears - before.loop_clears,
      // Not this execute's work -- transfers happen BETWEEN executes -- but
      // the delta says how much a load moved since the last program ran,
      // which is the only place a flight log can read it.
      (after.ingest_bytes - before.ingest_bytes) >> 20,
      after.ingest_clears - before.ingest_clears,
      after.limit_retries - before.limit_retries,
      after.serial_loops - before.serial_loops,
      after.pipelined_loops - before.pipelined_loops,
      after.pipelined_steps - before.pipelined_steps,
      // B4: how many of those steps were submitted before the previous
      // condition was read, and how many the governor (or a failed
      // submission) held back.
      after.ahead_steps - before.ahead_steps,
      after.ahead_declines - before.ahead_declines,
      // P5: the compiled path is otherwise invisible in a process with no
      // interpreter -- `compiles` counts traces BUILT, `compiled_calls`
      // replays (main, a while body, one chunk), and `drops` the two ways a
      // compiled path retires (compile_drops / chunk_drops).
      after.compiles - before.compiles,
      after.compiled_calls - before.compiled_calls,
      after.unrolls - before.unrolls,
      after.compile_drops - before.compile_drops,
      after.chunk_drops - before.chunk_drops,
      // P49 (METALJAX_LOOP_SPECIALIZE=1): position-specialized body traces
      // BUILT, replays of one, dynamic slice/update starts they resolved on
      // the host, and loops that asked and were declined.
      after.spec_variants - before.spec_variants,
      after.spec_calls - before.spec_calls,
      after.spec_folds - before.spec_folds,
      after.spec_declines - before.spec_declines);
}

}  // namespace

MetalLoadedExecutable::MetalLoadedExecutable(
    xla::PjRtClient* client, xla::PjRtDevice* device,
    xla::PjRtMemorySpace* memory_space, LoweredProgram lowered,
    xla::CompileOptions options, std::string name, uint64_t caps_v2)
    : client_(client),
      device_(device),
      memory_space_(memory_space),
      lowered_(std::make_shared<const LoweredProgram>(std::move(lowered))),
      name_(std::move(name)),
      executable_(std::make_unique<MetalExecutable>(lowered_,
                                                    std::move(options), name_,
                                                    caps_v2)),
      device_assignment_(/*replica_count=*/1, /*computation_count=*/1) {
  // The space a result annotated `mhlo.memory_kind = "pinned_host"` is handed
  // back on.  Same unified pool as `memory_space_`, so this is which SPACE the
  // buffer names and nothing else; if the client has no such space the result
  // stays where every other one goes.
  absl::StatusOr<xla::PjRtMemorySpace*> host =
      device->memory_space_by_kind(kHostMemoryKind);
  host_memory_space_ = host.ok() ? *host : memory_space;
  device_assignment_(0, 0) = device->id();
  logical_ids_.push_back(LogicalDeviceIds{/*replica=*/0, /*partition=*/0});
  devices_.push_back(device);
  // Mode-1 zero-MLIR direct-tape hydration: when LoadSerializedExecutableImpl()
  // already built lowered_->program from kFlagHasTape, skip re-running
  // ParseMlirModuleString + LowerModuleFused on first Execute() while keeping
  // stablehlo (if present) available for GetHloModules().
  if (ConsumeHydratedMode1Tape(lowered_->program)) {
    fuse_done_ = true;
    if (kLowerCacheTrace) {
      std::fprintf(stderr,
                   "[metal-lowercache] skip_lower_module_fused name=%s\n",
                   name_.c_str());
      std::fflush(stderr);
    }
  }
}

const std::shared_ptr<const LoweredProgram>& MetalLoadedExecutable::Tape(
    const std::vector<mx::array>& inputs) const {
  std::lock_guard<std::mutex> lock(fuse_mu_);
  if (fused_ != nullptr) {
    // The pack is a pure function of the buffers its reconstruction read: a
    // call that hands over the same arrays reuses it, and one that does not
    // has to repack (Stage 1 qmm.py `_Pack.matches`).
    // Identity is the descriptor's address AND the buffer behind it: the
    // address alone is recyclable (metal_lowering.h `pack_arg_data`), so
    // the buffer the pack was built from must still be alive and must be
    // the buffer this call hands over.
    // Every key is checked (not just the first miss) so a miss can be
    // attributed: one confined to the projection packs' own weights costs
    // those packs, not the tape.
    bool same = true;
    bool proj_only = true;
    int missed = -1;
    for (size_t i = 0; i < fused_->pack_args.size(); i++) {
      const int a = fused_->pack_args[i];
      bool ok = a < static_cast<int>(inputs.size()) &&
                inputs[a].id() == fused_->pack_arg_ids[i];
      if (ok && i < fused_->pack_arg_raw.size() &&
          fused_->pack_arg_raw[i] != nullptr) {
        std::shared_ptr<mx::array::Data> live = fused_->pack_arg_data[i].lock();
        const std::shared_ptr<mx::array::Data>& now =
            inputs[a].data_shared_ptr();
        ok = live != nullptr && live.get() == fused_->pack_arg_raw[i] &&
             now != nullptr && now.get() == fused_->pack_arg_raw[i];
      }
      if (ok) continue;
      same = false;
      if (missed < 0) missed = a;
      if (!std::binary_search(fused_->proj_only_args.begin(),
                              fused_->proj_only_args.end(), a))
        proj_only = false;
    }
    if (same) return fused_;
    fused_ = nullptr;
    if (proj_only && !proj_off_) {
      // Only projection-pack weights changed (B6).  A bounded number of
      // repacks, then the tape is re-lowered WITHOUT the projection packs:
      // every other recognizer stays, and there is no key left to miss.
      if (++proj_repacks_ > kMaxProjRepacks) {
        proj_off_ = true;
        if (kDebug) {
          std::fprintf(stderr,
                       "[metaljax-native] %s: the projection packs' weights "
                       "changed %d times (argument %d): re-lowering without "
                       "them, the other recognizers stay\n",
                       name_.c_str(), proj_repacks_, missed);
          std::fflush(stderr);
        }
      } else if (kDebug) {
        std::fprintf(stderr,
                     "[metaljax-native] %s: the projection packs' weights "
                     "changed (argument %d): repacking (%d of %d)\n",
                     name_.c_str(), missed, proj_repacks_, kMaxProjRepacks);
        std::fflush(stderr);
      }
    } else if (++repacks_ > kMaxRepacks) {
      // Weights being trained, or a "scale" that is really per-call data.
      if (kDebug) {
        std::fprintf(stderr,
                     "[metaljax-native] %s: the packed weights changed %d "
                     "times (argument %d): the fused tape is retired\n",
                     name_.c_str(), repacks_, missed);
        std::fflush(stderr);
      }
      fuse_done_ = true;
      return lowered_;
    }
  } else if (fuse_done_) {
    return lowered_;
  }
  fuse_done_ = true;
  if (!RecognizeEnabled() || lowered_->stablehlo.empty()) return lowered_;
  // The module the compile was handed is long gone (it belongs to that call),
  // so the program is re-read from the bytecode this executable kept.  The
  // context lives only as long as the lowering: a tape holds no MLIR.
  mlir::MLIRContext context;
  absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> module =
      xla::ParseMlirModuleString(lowered_->stablehlo, context);
  if (!module.ok()) return lowered_;
  absl::StatusOr<LoweredProgram> fused;
  try {
    g_lower_module_fused_calls.fetch_add(1, std::memory_order_relaxed);
    if (kLowerCacheTrace) {
      std::fprintf(stderr,
                   "[metal-lowercache] invoke_lower_module_fused name=%s\n",
                   name_.c_str());
      std::fflush(stderr);
    }
    fused = LowerModuleFused(**module, inputs, /*proj_packs=*/!proj_off_);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[metaljax-native] %s: recognizers failed (%s)\n",
                 name_.c_str(), e.what());
    std::fflush(stderr);
    return lowered_;
  }
  if (!fused.ok()) {
    if (kDebug && !absl::IsNotFound(fused.status())) {
      std::fprintf(stderr, "[metaljax-native] %s: no fused tape (%s)\n",
                   name_.c_str(),
                   std::string(fused.status().message()).c_str());
      std::fflush(stderr);
    }
    return lowered_;
  }
  // The fused tape must present the same boundary as the plain one: it is the
  // SAME program, and jax has already been told what this executable takes and
  // returns.  A disagreement would be a lowering bug, and handing back the
  // plain tape is the safe half of it.
  if (fused->parameters.size() != lowered_->parameters.size() ||
      fused->results.size() != lowered_->results.size())
    return lowered_;
  fused->stablehlo = lowered_->stablehlo;
  if (kDebug) {
    std::fprintf(stderr,
                 "[metaljax-native] %s: %lld fused quantized matmul(s), "
                 "%lld gathered expert dispatch(es), %lld ragged "
                 "dispatch(es) (%lld decode), %lld stacked dot(s) (%lld "
                 "in packs), %lld "
                 "fused attention(s), %lld gated delta step(s), %lld rope "
                 "view(s), %lld projection pack(s), %zu packed arrays\n",
                 name_.c_str(), static_cast<long long>(fused->num_qmm),
                 static_cast<long long>(fused->num_moe),
                 static_cast<long long>(fused->num_ragged),
                 static_cast<long long>(fused->num_ragged_decode),
                 static_cast<long long>(fused->num_stacked),
                 static_cast<long long>(fused->num_stacked_pack),
                 static_cast<long long>(fused->num_sdpa),
                 static_cast<long long>(fused->num_gdn),
                 static_cast<long long>(fused->num_rope),
                 static_cast<long long>(fused->num_proj), fused->packs.size());
    std::fflush(stderr);
  }
  fused_ = std::make_shared<const LoweredProgram>(std::move(*fused));
  fuse_done_ = false;
  return fused_;
}

absl::StatusOr<std::vector<std::unique_ptr<xla::PjRtBuffer>>>
MetalLoadedExecutable::RunOnce(
    absl::Span<xla::PjRtBuffer* const> argument_handles,
    const xla::ExecuteOptions& options) const {
  if (deleted_) {
    return absl::FailedPreconditionError(
        "metaljax-native: the executable has been deleted.");
  }
  if (argument_handles.size() != lowered_->parameters.size()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "metaljax-native: %s takes %d arguments, got %d", name_,
        lowered_->parameters.size(), argument_handles.size()));
  }
  const int64_t t_entry = kTiming ? timing_now_ns() : 0;
  BindThread();
  std::unique_lock<std::recursive_mutex> submission = SubmissionLock();
  const int64_t t_lock = kTiming ? timing_now_ns() : 0;

  // The governor's look at the machine before a program is entered (the
  // no-panic contract, runtime/memory.cc).  Sampled, so a decode loop paying
  // it once per token pays a compare; what it catches is the process that is
  // ALREADY past a hard line -- refusing to start is the difference between
  // an error and a program that allocates its way into a wedge with no sync
  // point in reach.  `want` is 0 because a tape's peak is not knowable here:
  // its flushes carry the check from then on.
  try {
    governor_admit(0, MemWhere::kExecute);
  } catch (const std::exception& e) {
    return absl::ResourceExhaustedError(e.what());
  }

  // XLA's donation contract is per CALL, not only per buffer: a caller that
  // hands the same buffer to a donated and to a plain position has asked for
  // an argument to be both consumed and read.  Every PjRtClient refuses that
  // (`f(donate(a), a)`), and this plugin used to accept it and delete the
  // buffer out from under the second use.  XLA's own bookkeeping is called
  // here, so the three messages are word for word the ones jax users see on
  // cpu/cuda/tpu.
  absl::flat_hash_map<const void*, std::pair<bool, int>> donation_clashes;
  donation_clashes.reserve(argument_handles.size());
  const absl::flat_hash_set<int> donated(lowered_->donated_parameters.begin(),
                                         lowered_->donated_parameters.end());

  std::vector<mx::array> inputs;
  inputs.reserve(argument_handles.size());
  for (size_t i = 0; i < argument_handles.size(); i++) {
    xla::PjRtBuffer* handle = argument_handles[i];
    if (handle == nullptr || handle->client() != client_) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "metaljax-native: argument %d is not a buffer of this client", i));
    }
    // Safe without RTTI: this client hands out nothing but MetalBuffers, and
    // the client identity above is what says the buffer came from here.
    const auto* buffer = static_cast<const MetalBuffer*>(handle);
    if (!buffer->array().has_value()) {
      return absl::FailedPreconditionError(absl::StrFormat(
          "metaljax-native: argument %d has been deleted", i));
    }
    const mx::array& a = *buffer->array();
    const ValueSpec& spec = lowered_->parameters[i];
    if (a.dtype() != spec.dtype || !SameShape(a, spec)) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "metaljax-native: argument %d is %s, the program expects %s", i,
          ShapeString(a), xla::ShapeUtil::HumanString(spec.shape())));
    }
    const bool must_donate =
        donated.contains(static_cast<int>(i)) &&
        !options.non_donatable_input_indices.contains(static_cast<int>(i));
    RETURN_IF_ERROR(xla::TestBufferDonationClashes(
        handle, donation_clashes, must_donate, static_cast<int>(i),
        /*replica=*/0, /*partition=*/0));
    inputs.push_back(a);
  }

  const int64_t t_args = kTiming ? timing_now_ns() : 0;

  // Which tape runs, and the packed weights it takes after the caller's own
  // arguments (P17).  The packs are INPUTS rather than constants: mx::compile
  // bakes a captured constant by value, and a repack would then never be seen.
  const std::shared_ptr<const LoweredProgram>& tape = Tape(inputs);
  for (const mx::array& pack : tape->packs) inputs.push_back(pack);
  const int64_t t_tape = kTiming ? timing_now_ns() : 0;
  int64_t t_run = 0, t_eval = 0, t_contig = 0;

  std::vector<mx::array> outs;
  const Stats before = g_stats;
  // The vendored MLX's dispatch accounting for the same window (debug only:
  // the snapshot is a handful of atomic loads, and nothing reads it
  // otherwise).
  const mx::metal::DispatchStats dispatch_before =
      (kDebug || kTiming) ? mx::metal::dispatch_stats()
                          : mx::metal::DispatchStats{};
  try {
    const std::vector<mx::array> kept =
        kVerifyCompile ? inputs : std::vector<mx::array>{};
    outs = tape->program->run(std::move(inputs));
    if (kTiming) t_run = timing_now_ns();
    // The half of the no-alias contract only a CALL can decide: an output the
    // lowering left uncopied because every argument it aliases is donated has
    // to be copied after all when this call takes the donation back
    // (`non_donatable_input_indices`).  Nothing to walk on the usual path --
    // jax passes the set empty, and a program that donates nothing has no
    // exemptions at all.
    if (!options.non_donatable_input_indices.empty()) {
      for (const auto& ex : tape->donated_output_aliases) {
        bool retracted = false;
        for (int a : ex.second)
          if (options.non_donatable_input_indices.contains(a)) {
            retracted = true;
            break;
          }
        if (retracted && ex.first >= 0 &&
            static_cast<size_t>(ex.first) < outs.size())
          outs[ex.first] = fresh_copy(outs[ex.first]);
      }
    }
    // P2 executes SYNCHRONOUSLY: correctness before pipelining.  Settling
    // here is what makes every buffer this returns honestly ready, and it is
    // the one thing to revisit first when the plugin is measured -- the Stage
    // 1 engine hands out lazy arrays and submits with async_eval instead.
    mx::eval(outs);
    if (kTiming) t_eval = timing_now_ns();
    // ...and MATERIALIZED.  A tape's output can be an MLX VIEW whose buffer is
    // smaller than the array says it is -- the plain case is a broadcast, which
    // comes back as 110 elements over a buffer of ONE (`strides=[0,0]`,
    // `data_size=1`).  That is fine inside MLX, which reads the strides, and it
    // is not fine as a PJRT buffer: this thing is handed to jax, kept, and
    // passed back as the ARGUMENT of the next executable, where its consumer
    // may be a kernel that reads it as dense memory.  `mx::scatter` under
    // `mx::compile` is one such consumer, and it silently dropped updates
    // (metaljax's tracked-open sparse `spdot_general` pair: the failure needed
    // one earlier program in the process to put such a buffer in jax's hands,
    // so it looked positional rather than structural).  `unsafe_buffer_pointer`
    // has the same stake -- P12 kept a settled view for it because a
    // re-gathered broadcast handed out a new address every call.
    //
    // The flags are only meaningful AFTER the eval above (M5c's `to_host`
    // reads them in the same order), and only the offenders pay.  It must be
    // `mx::contiguous` and not `fresh_copy`: the select `fresh_copy` builds
    // keeps the broadcast's strides, so it de-aliases (which is its job in
    // `Program::run`) without ever widening the buffer -- measured, the
    // `data_size` comes back 1.  `contiguous` is a pure re-layout, so bits
    // move unchanged and -0 and NaN payloads survive it.
    bool refreshed = false;
    for (mx::array& a : outs) {
      if (a.data_size() != a.size() || !a.flags().row_contiguous) {
        a = mx::contiguous(a);
        refreshed = true;
      }
    }
    if (refreshed) mx::eval(outs);
    if (kTiming) t_contig = timing_now_ns();
    // METALJAX_VERIFY_COMPILE=1: run the tape a SECOND time op by op and
    // compare.  The compiled path is the only place this plugin can be right
    // in one mode and wrong in the other, and a divergence is silent by
    // construction -- so the diagnostic that finds it lives here, next to the
    // one call that has both paths in reach.  Off by default and never taken
    // by a normal run; the sparse `spdot_general` pair was found with it.
    if (kVerifyCompile) {
      std::vector<mx::array> eager = tape->program->interpret(kept, false);
      mx::eval(eager);
      for (size_t j = 0; j < outs.size() && j < eager.size(); j++) {
        if (outs[j].shape() != eager[j].shape()) continue;
        mx::array d = mx::sum(mx::astype(
            mx::not_equal(mx::astype(outs[j], mx::float32),
                          mx::astype(eager[j], mx::float32)), mx::int32));
        mx::eval(d);
        if (d.item<int>() != 0) {
          std::fprintf(stderr,
                       "[metaljax-native] VERIFY %s result %zu: %d of %zu "
                       "elements differ between the compiled and the eager "
                       "walk\n",
                       name_.c_str(), j, d.item<int>(), (size_t)outs[j].size());
          if (kVerifyDump) {
            auto dump = [](const char* tag, const mx::array& a) {
              std::fprintf(stderr, "  %s %s ds=%zu rowc=%d: ", tag,
                           ShapeString(a).c_str(), (size_t)a.data_size(),
                           (int)a.flags().row_contiguous);
              mx::array f = mx::astype(mx::reshape(a, mx::Shape{-1}), mx::float32);
              mx::eval(f);
              for (int q = 0; q < f.size() && q < 60; q++)
                std::fprintf(stderr, "%g ", f.data<float>()[q]);
              std::fprintf(stderr, "\n");
            };
            for (const mx::array& in : kept) dump("in", in);
            dump("compiled", outs[j]);
            dump("eager", eager[j]);
          }
          std::fflush(stderr);
        }
      }
    }
  } catch (const std::exception& e) {
    // A governor refusal is not an internal failure: it is the machine
    // saying no, and jax's users read the status code.  RESOURCE_EXHAUSTED
    // is what XLA's own backends raise for it (jax turns it into
    // `XlaRuntimeError: RESOURCE_EXHAUSTED: ...`), and the message names what
    // was needed, what was there and which variable moves the line.
    if (is_oom(e)) return absl::ResourceExhaustedError(e.what());
    return absl::InternalError(
        absl::StrCat("metaljax-native: ", name_, " failed: ", e.what()));
  }
  if (kDebug) {
    std::fprintf(stderr, "[metaljax-native] %s: %s %s\n", name_.c_str(),
                 StatsDelta(before, g_stats).c_str(),
                 DispatchDelta(dispatch_before, DispatchSnapshotSettled())
                     .c_str());
    std::fflush(stderr);
  }

  if (outs.size() != tape->results.size()) {
    return absl::InternalError(absl::StrFormat(
        "metaljax-native: %s returned %d values, the module declares %d",
        name_, outs.size(), tape->results.size()));
  }
  std::vector<std::unique_ptr<xla::PjRtBuffer>> buffers;
  buffers.reserve(outs.size());
  for (size_t j = 0; j < outs.size(); j++) {
    const ValueSpec& spec = tape->results[j];
    // A mismatch here would be a lowering bug handing back the wrong bytes
    // under the right shape, which is the one failure mode this plugin must
    // never have: check it on every call rather than trusting the tape.
    if (outs[j].dtype() != spec.dtype || !SameShape(outs[j], spec)) {
      return absl::InternalError(absl::StrFormat(
          "metaljax-native: %s result %d came back as %s, the module declares "
          "%s",
          name_, j, ShapeString(outs[j]),
          xla::ShapeUtil::HumanString(spec.shape())));
    }
    buffers.push_back(std::make_unique<MetalBuffer>(
        client_, spec.host_memory ? host_memory_space_ : memory_space_, device_,
        spec.shape(), outs[j]));
  }

  // The donation contract (P13), collected only after a run that succeeded:
  // an argument the module declares donated is the caller's to hand over, and
  // XLA's rule is that they may not touch it again.  This engine never writes
  // into an input -- the aliasing an output would need is exactly what
  // `Lowering::Run`'s copy rule refuses -- so the buffer is simply released,
  // which is the whole of what jax observes (a reuse raises, and the memory
  // goes back to MLX's pool one execute earlier than the caller's own
  // reference would have freed it).  `non_donatable_input_indices` is the
  // caller taking the promise back for one call, and it wins.
  for (int i : tape->donated_parameters) {
    if (options.non_donatable_input_indices.contains(i)) continue;
    if (static_cast<size_t>(i) < argument_handles.size() &&
        argument_handles[i] != nullptr)
      argument_handles[i]->Delete();
  }
  if (kTiming) {
    const int64_t t_end = timing_now_ns();
    const mx::metal::DispatchStats d_after = DispatchSnapshotSettled();
    const unsigned long long disp =
        d_after.dispatches - dispatch_before.dispatches;
    const unsigned long long cbufs =
        d_after.command_buffers - dispatch_before.command_buffers;
    const double busy_ms =
        static_cast<double>(d_after.gpu_span_ns - dispatch_before.gpu_span_ns) *
        1e-6;
    const double wall_ms =
        static_cast<double>(d_after.now_ns - dispatch_before.now_ns) * 1e-6;
    const double idle_ms = std::max(wall_ms - busy_ms, 0.0);
    const int64_t foot_b = ri_phys_footprint_now();
    const int64_t foot_peak_b = ri_lifetime_max_phys_footprint();
    std::fprintf(
        stderr,
        "[metaljax-timing] %s: lock=%lld args=%lld tape=%lld run=%lld "
        "(flushwait=%lld loopwait=%lld) eval=%lld contig=%lld wrap=%lld "
        "total=%lld us nargs=%zu disp=%llu cbufs=%llu gpu_busy_ms=%.2f "
        "gpu_idle_ms=%.2f foot_mb=%lld peak_foot_mb=%lld\n",
        name_.c_str(), (t_lock - t_entry) / 1000, (t_args - t_lock) / 1000,
        (t_tape - t_args) / 1000, (t_run - t_tape) / 1000,
        (g_stats.flush_eval_ns - before.flush_eval_ns) / 1000,
        (g_stats.loop_eval_ns - before.loop_eval_ns) / 1000,
        (t_eval - t_run) / 1000, (t_contig - t_eval) / 1000,
        (t_end - t_contig) / 1000, (t_end - t_entry) / 1000,
        argument_handles.size(), disp, cbufs, busy_ms, idle_ms,
        foot_b >= 0 ? (foot_b >> 20) : -1,
        foot_peak_b >= 0 ? (foot_peak_b >> 20) : -1);
    std::fflush(stderr);
  }
  return buffers;
}

absl::StatusOr<std::vector<std::vector<std::unique_ptr<xla::PjRtBuffer>>>>
MetalLoadedExecutable::Execute(
    absl::Span<const std::vector<xla::PjRtBuffer*>> argument_handles,
    const xla::ExecuteOptions& options,
    std::optional<std::vector<xla::Future<>>>& returned_futures) const {
  if (argument_handles.size() != 1) {
    return absl::UnimplementedError(absl::StrFormat(
        "metaljax-native: one device, got %d argument lists",
        argument_handles.size()));
  }
  ASSIGN_OR_RETURN(std::vector<std::unique_ptr<xla::PjRtBuffer>> buffers,
                   RunOnce(argument_handles[0], options));
  std::vector<std::vector<std::unique_ptr<xla::PjRtBuffer>>> result;
  result.push_back(std::move(buffers));
  if (returned_futures.has_value()) {
    // The run above already settled: the execution really is complete, so a
    // ready future is the truth and not a shortcut.
    returned_futures->clear();
    returned_futures->push_back(xla::Future<>(absl::OkStatus()));
  }
  return result;
}

absl::StatusOr<std::vector<std::unique_ptr<xla::PjRtBuffer>>>
MetalLoadedExecutable::ExecuteSharded(
    absl::Span<xla::PjRtBuffer* const> argument_handles,
    xla::PjRtDevice* device, const xla::ExecuteOptions& options,
    std::optional<xla::Future<>>& returned_future, bool fill_future) const {
  if (device != device_) {
    return absl::InvalidArgumentError(
        "metaljax-native: the executable is loaded on a different device.");
  }
  ASSIGN_OR_RETURN(std::vector<std::unique_ptr<xla::PjRtBuffer>> buffers,
                   RunOnce(argument_handles, options));
  if (fill_future) returned_future = xla::Future<>(absl::OkStatus());
  return buffers;
}

absl::StatusOr<std::vector<std::unique_ptr<xla::PjRtBuffer>>>
MetalLoadedExecutable::ExecutePortable(
    absl::Span<xla::PjRtBuffer* const> argument_handles,
    xla::PjRtDevice* device, const xla::ExecuteOptions& options,
    std::optional<xla::Future<>>& returned_future, bool fill_future) const {
  return ExecuteSharded(argument_handles, device, options, returned_future,
                        fill_future);
}

// --------------------------------------------------------------------------
// the metadata half (see the header: the C-API wrapper asks THIS object)
// --------------------------------------------------------------------------

absl::StatusOr<std::vector<xla::Shape>> MetalExecutable::GetOutputShapes()
    const {
  std::vector<xla::Shape> shapes;
  shapes.reserve(lowered_->results.size());
  for (const ValueSpec& spec : lowered_->results) shapes.push_back(spec.shape());
  // One program, whose result is the TUPLE of the function's results: that is
  // the shape XLA's own implementations read out of an HloModule, and what the
  // element-type and dimension queries below are consistent with.
  return std::vector<xla::Shape>{xla::ShapeUtil::MakeTupleShape(shapes)};
}

absl::StatusOr<std::vector<std::vector<xla::PrimitiveType>>>
MetalExecutable::GetOutputElementTypes() const {
  std::vector<xla::PrimitiveType> types;
  types.reserve(lowered_->results.size());
  for (const ValueSpec& spec : lowered_->results) types.push_back(spec.type);
  return std::vector<std::vector<xla::PrimitiveType>>{std::move(types)};
}

absl::StatusOr<std::vector<std::vector<xla::DimensionVector>>>
MetalExecutable::GetOutputDimensions() const {
  std::vector<xla::DimensionVector> dims;
  dims.reserve(lowered_->results.size());
  for (const ValueSpec& spec : lowered_->results)
    dims.push_back(xla::DimensionVector(spec.dims.begin(), spec.dims.end()));
  return std::vector<std::vector<xla::DimensionVector>>{std::move(dims)};
}

absl::StatusOr<xla::CompiledMemoryStats>
MetalExecutable::GetCompiledMemoryStats() const {
  xla::CompiledMemoryStats stats;
  stats.generated_code_size_in_bytes =
      static_cast<int64_t>(lowered_->stablehlo.size());
  for (const ValueSpec& spec : lowered_->parameters) {
    const int64_t b =
        spec.element_count() * static_cast<int64_t>(spec.dtype.size());
    if (spec.host_memory) {
      stats.host_argument_size_in_bytes += b;
    } else {
      stats.argument_size_in_bytes += b;
    }
  }
  for (const ValueSpec& spec : lowered_->results) {
    const int64_t b =
        spec.element_count() * static_cast<int64_t>(spec.dtype.size());
    if (spec.host_memory) {
      stats.host_output_size_in_bytes += b;
    } else {
      stats.output_size_in_bytes += b;
    }
  }
  for (const auto& ex : lowered_->donated_output_aliases) {
    if (ex.first >= 0 &&
        static_cast<size_t>(ex.first) < lowered_->results.size()) {
      const ValueSpec& spec = lowered_->results[static_cast<size_t>(ex.first)];
      const int64_t b =
          spec.element_count() * static_cast<int64_t>(spec.dtype.size());
      if (spec.host_memory) {
        stats.host_alias_size_in_bytes += b;
      } else {
        stats.alias_size_in_bytes += b;
      }
    }
  }
  auto sat_add = [](int64_t a, int64_t b) -> int64_t {
    if (a <= 0) return b > 0 ? b : 0;
    if (b <= 0) return a;
    constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
    return a > kMax - b ? kMax : a + b;
  };
  if (lowered_->program != nullptr) {
    const Program::TapeMemoryStats ts = lowered_->program->memory_stats();
    stats.temp_size_in_bytes = ts.peak_temp_bytes;
    stats.total_allocation_bytes =
        sat_add(ts.total_alloc_bytes, ts.constant_bytes);
    stats.indefinite_allocations = ts.indefinite_allocations;
    const int64_t io_live =
        std::max<int64_t>(0, sat_add(stats.argument_size_in_bytes,
                                     stats.output_size_in_bytes) -
                                 stats.alias_size_in_bytes);
    stats.peak_memory_in_bytes =
        sat_add(io_live, sat_add(ts.constant_bytes, ts.peak_temp_bytes));
  } else {
    stats.peak_memory_in_bytes =
        std::max<int64_t>(0, sat_add(stats.argument_size_in_bytes,
                                     stats.output_size_in_bytes) -
                                 stats.alias_size_in_bytes);
  }
  stats.total_size_in_bytes = stats.peak_memory_in_bytes;
  stats.peak_unpadded_heap_bytes = stats.peak_memory_in_bytes;
  return stats;
}

absl::StatusOr<absl::flat_hash_map<std::string, xla::PjRtValueType>>
MetalExecutable::GetCostAnalysis() const {
  auto sat_add = [](int64_t a, int64_t b) -> int64_t {
    if (a <= 0) return b > 0 ? b : 0;
    if (b <= 0) return a;
    constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
    return a > kMax - b ? kMax : a + b;
  };
  auto bytes = [&](const std::vector<ValueSpec>& specs) {
    int64_t total = 0;
    for (const ValueSpec& spec : specs)
      total = sat_add(
          total, spec.element_count() * static_cast<int64_t>(spec.dtype.size()));
    return total;
  };
  const int64_t arg_bytes = bytes(lowered_->parameters);
  const int64_t res_bytes = bytes(lowered_->results);
  const Program::TapeMemoryStats ts =
      lowered_->program != nullptr ? lowered_->program->memory_stats()
                                   : Program::TapeMemoryStats{};
  const int64_t peak_bytes = sat_add(
      sat_add(arg_bytes, res_bytes),
      sat_add(ts.constant_bytes, ts.peak_temp_bytes));
  const int64_t total_alloc_bytes =
      sat_add(ts.total_alloc_bytes, ts.constant_bytes);
  const int64_t foot_b = ri_phys_footprint_now();
  const int64_t peak_foot_b = ri_lifetime_max_phys_footprint();
  // FLOAT, every one of them: the C API carries a cost property as a float and
  // `PJRT_Executable_GetCostAnalysis` CHECKs the variant's alternative, so an
  // int64 here aborts the process inside jaxlib rather than raising.
  return absl::flat_hash_map<std::string, xla::PjRtValueType>{
      {"metaljax_tape_entries", static_cast<float>(lowered_->num_entries)},
      {"metaljax_argument_bytes", static_cast<float>(arg_bytes)},
      {"metaljax_result_bytes", static_cast<float>(res_bytes)},
      {"metaljax_temp_bytes", static_cast<float>(ts.peak_temp_bytes)},
      {"metaljax_constant_bytes", static_cast<float>(ts.constant_bytes)},
      {"metaljax_peak_memory_bytes", static_cast<float>(peak_bytes)},
      {"metaljax_total_alloc_bytes", static_cast<float>(total_alloc_bytes)},
      {"metaljax_indefinite_allocs",
       static_cast<float>(ts.indefinite_allocations)},
      {"metaljax_output_copies", static_cast<float>(lowered_->num_copies)},
      {"metaljax_compiled", lowered_->compiled ? 1.0f : 0.0f},
      {"metaljax_ri_phys_footprint_bytes",
       static_cast<float>(foot_b >= 0 ? foot_b : 0)},
      {"metaljax_ri_lifetime_max_phys_footprint_bytes",
       static_cast<float>(peak_foot_b >= 0 ? peak_foot_b : 0)},
  };
}

namespace {

std::vector<std::shared_ptr<const xla::PjRtLayout>> DefaultLayouts(
    const std::vector<ValueSpec>& specs) {
  // Dense row-major, which is the only layout this backend has: MLX's storage
  // is major-to-minor and the transfer paths refuse anything else.
  std::vector<std::shared_ptr<const xla::PjRtLayout>> layouts;
  layouts.reserve(specs.size());
  for (const ValueSpec& spec : specs) {
    layouts.push_back(std::make_shared<xla::PjRtLayout>(
        xla::LayoutUtil::GetDefaultLayoutForShape(spec.shape())));
  }
  return layouts;
}

}  // namespace

absl::StatusOr<std::vector<std::shared_ptr<const xla::PjRtLayout>>>
MetalExecutable::GetParameterLayouts() const {
  return DefaultLayouts(lowered_->parameters);
}

absl::StatusOr<std::vector<std::shared_ptr<const xla::PjRtLayout>>>
MetalExecutable::GetOutputLayouts() const {
  return DefaultLayouts(lowered_->results);
}

absl::StatusOr<std::vector<std::shared_ptr<xla::HloModule>>>
MetalExecutable::GetHloModules() const {
  std::lock_guard<std::mutex> lock(hlo_mu_);
  if (hlo_ == nullptr) {
    if (lowered_->stablehlo.empty()) {
      return absl::UnimplementedError(
          "metaljax-native: this executable kept no program text.");
    }
    mlir::MLIRContext context;
    absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> module =
        xla::ParseMlirModuleString(lowered_->stablehlo, context);
    if (!module.ok()) {
      return absl::UnimplementedError(absl::StrCat(
          "metaljax-native: cannot re-read this executable's program: ",
          module.status().message()));
    }
    absl::StatusOr<std::unique_ptr<xla::HloModule>> hlo =
        xla::ConvertStablehloToHlo(**module);
    if (!hlo.ok()) {
      return absl::UnimplementedError(absl::StrCat(
          "metaljax-native: this executable's program has no HLO form: ",
          hlo.status().message()));
    }
    hlo_ = std::shared_ptr<xla::HloModule>(std::move(*hlo));
  }
  return std::vector<std::shared_ptr<xla::HloModule>>{hlo_};
}

absl::StatusOr<std::vector<std::vector<absl::string_view>>>
MetalExecutable::GetParameterMemoryKinds() const {
  std::vector<absl::string_view> kinds;
  kinds.reserve(lowered_->parameters.size());
  for (const ValueSpec& spec : lowered_->parameters)
    kinds.push_back(spec.host_memory ? kHostMemoryKind : kMemoryKind);
  return std::vector<std::vector<absl::string_view>>{std::move(kinds)};
}

absl::StatusOr<std::vector<std::vector<absl::string_view>>>
MetalExecutable::GetOutputMemoryKinds() const {
  // What the MODULE asked for, per result, which is what jax turns into the
  // output shardings' `memory_kind`.  One unified pool underneath, so the
  // answer is metadata -- but it is the caller's own annotation coming back,
  // rather than "device" for everything.
  std::vector<absl::string_view> kinds;
  kinds.reserve(lowered_->results.size());
  for (const ValueSpec& spec : lowered_->results)
    kinds.push_back(spec.host_memory ? kHostMemoryKind : kMemoryKind);
  return std::vector<std::vector<absl::string_view>>{std::move(kinds)};
}

absl::StatusOr<std::string> MetalExecutable::SerializeExecutable() const {
  return SerializeMetalExecutableFromLowered(*lowered_, name_, caps_v2_);
}

namespace {

// Shared fail-closed StableHLO custom_call validator enforced BOTH before
// Mode-2 serialization AND before StableHLO fallback lowering on cache load.
// Allows ONLY the 17 deterministic HostLinalg LAPACK targets plus the exact
// built-in pure custom calls handled by LowerCustomCall (metal_lowering.cc).
absl::Status ValidateStablehloCustomCalls(mlir::ModuleOp module,
                                          bool require_host_linalg,
                                          int64_t* out_host_linalg_ops) {
  static const auto* kHostLinalgCustomTargets =
      new absl::flat_hash_set<absl::string_view>{
          "Qr",
          "lapack_sgeqrf_ffi",
          "lapack_cgeqrf_ffi",
          "ProductOfElementaryHouseholderReflectors",
          "lapack_sorgqr_ffi",
          "lapack_cungqr_ffi",
          "metaljax_eigh",
          "metaljax_svd",
          "metaljax_eig",
          "metaljax_lu",
          "metaljax_schur",
          "metaljax_hessenberg",
          "metaljax_tridiagonal",
          "metaljax_triangular_solve",
          "metaljax_tridiagonal_solve",
      };
  static const auto* kPureBuiltinCustomTargets =
      new absl::flat_hash_set<absl::string_view>{
          "ApproxTopK",
          "LayoutConstraint",
          "Sharding",
          "annotate_device_placement",
          "dce_sink",
          "shape_assertion",
          "metal_threefry2x32_ffi",
          "metaljax_evo_trunk_grad_bwd",
          "metaljax_evo_trunk_grad_fwd",
          "metaljax_evo_trunk_release_tape",
          "metaljax_evo_trunk_t0_fwd",
          "metaljax_flash_ipa_bwd",
          "metaljax_flash_ipa_fused_ln_bwd",
          "metaljax_flash_ipa_fused_ln_fwd",
          "metaljax_flash_ipa_fwd",
          "metaljax_flash_ipa_pair_ln_bias_bwd",
          "metaljax_flash_ipa_pair_ln_bias_fwd",
          "metaljax_flash_tri_attn_batched_bwd",
          "metaljax_flash_tri_attn_batched_fwd",
          "metaljax_flash_tri_attn_bwd",
          "metaljax_flash_tri_attn_fwd",
          "metaljax_flash_tri_attn_kv_only_fwd",
          "metaljax_flash_tri_attn_kv_only_fwd_nosave",
          "metaljax_flash_tri_attn_qkv_fg_bwd",
          "metaljax_flash_tri_attn_qkvg_batched_bwd",
          "metaljax_flash_tri_attn_qkvg_batched_fwd",
          "metaljax_flash_tri_attn_qkvg_bwd",
          "metaljax_flash_tri_attn_qkvg_fwd",
          "metaljax_fused_drop_res_add_bwd",
          "metaljax_fused_drop_res_add_fwd",
          "metaljax_fused_drop_res_add_ln_bwd",
          "metaljax_fused_drop_res_add_ln_fwd",
          "metaljax_fused_gate_drop_res_add_bwd",
          "metaljax_fused_gate_drop_res_add_fwd",
          "metaljax_fused_gate_drop_res_add_ln_bwd",
          "metaljax_fused_gate_drop_res_add_ln_fwd",
          "metaljax_fused_res_ln_bwd",
          "metaljax_fused_res_ln_fwd",
          "metaljax_haiku_ln_bwd",
          "metaljax_haiku_ln_fwd",
          "metaljax_pack_evo_rng_keys",
          "metaljax_pair_transition_addres_bwd",
          "metaljax_pair_transition_addres_fwd",
          "metaljax_pair_transition_bwd",
          "metaljax_pair_transition_fwd",
          "metaljax_pair_transition_res_bwd",
          "metaljax_pair_transition_res_fwd",
          "metaljax_struct_module_bwd",
          "metaljax_struct_module_fwd",
          "metaljax_template_pair_stack_bwd",
          "metaljax_template_pair_stack_fwd",
          "metaljax_tri_mul_in_bwd",
          "metaljax_tri_mul_in_fwd",
          "metaljax_tri_mul_out_bwd",
          "metaljax_tri_mul_out_fwd",
          "metaljax_tri_mul_pg4_in_bwd",
          "metaljax_tri_mul_pg4_in_fwd",
          "metaljax_tri_mul_pg4_ln_in_bwd",
          "metaljax_tri_mul_pg4_ln_in_fwd",
          "metaljax_tri_mul_pg4_ln_out_bwd",
          "metaljax_tri_mul_pg4_ln_out_fwd",
          "metaljax_tri_mul_pg4_out_bwd",
          "metaljax_tri_mul_pg4_out_fwd",
          "metaljax_tri_mul_v2_in_bwd",
          "metaljax_tri_mul_v2_in_fwd",
          "metaljax_tri_mul_v2_in_fwd_nosave",
          "metaljax_tri_mul_v2_out_bwd",
          "metaljax_tri_mul_v2_out_fwd",
          "metaljax_tri_mul_v2_out_fwd_nosave",
      };

  int64_t host_linalg_ops = 0;
  std::string reject_reason;
  module.walk([&](mlir::Operation* op) -> mlir::WalkResult {
    const llvm::StringRef op_name = op->getName().getStringRef();
    if (op_name == "stablehlo.cholesky" ||
        op_name == "stablehlo.triangular_solve") {
      ++host_linalg_ops;
      return mlir::WalkResult::advance();
    }
    if (op_name != "stablehlo.custom_call") {
      return mlir::WalkResult::advance();
    }
    auto target_attr = op->getAttrOfType<mlir::StringAttr>("call_target_name");
    if (!target_attr || target_attr.getValue().empty()) {
      reject_reason =
          "metal_lowercache: cannot serialize/load unnamed or empty "
          "stablehlo.custom_call";
      return mlir::WalkResult::interrupt();
    }
    const llvm::StringRef target_ref = target_attr.getValue();
    const absl::string_view target(target_ref.data(), target_ref.size());
    if (target == "metaljax_callback") {
      reject_reason =
          "metal_lowercache: cannot serialize/load executable containing "
          "metaljax_callback";
      return mlir::WalkResult::interrupt();
    }
    if (kHostLinalgCustomTargets->contains(target)) {
      ++host_linalg_ops;
      return mlir::WalkResult::advance();
    }
    if (kPureBuiltinCustomTargets->contains(target)) {
      return mlir::WalkResult::advance();
    }
    reject_reason = absl::StrCat(
        "metal_lowercache: unclassified stablehlo.custom_call target '",
        target, "'");
    return mlir::WalkResult::interrupt();
  });
  if (!reject_reason.empty()) {
    return absl::UnimplementedError(reject_reason);
  }
  if (require_host_linalg && host_linalg_ops == 0) {
    return absl::UnimplementedError(
        "metal_lowercache: cannot serialize executable containing unrecognized "
        "kHostCall");
  }
  if (out_host_linalg_ops) *out_host_linalg_ops = host_linalg_ops;
  return absl::OkStatus();
}

absl::Status ValidateStablehloBytecodeForLowerCache(
    absl::string_view stablehlo) {
  mlir::MLIRContext context;
  absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> module =
      xla::ParseMlirModuleString(stablehlo, context);
  if (!module.ok()) {
    return absl::UnimplementedError(absl::StrCat(
        "metal_lowercache: cannot verify StableHLO custom calls: ",
        module.status().message()));
  }
  return ValidateStablehloCustomCalls(**module, /*require_host_linalg=*/false,
                                      /*out_host_linalg_ops=*/nullptr);
}

const bool kLowerCacheValidatorRegistered = [] {
  RegisterStablehloValidatorForLowerCache(
      &ValidateStablehloBytecodeForLowerCache);
  return true;
}();

}  // namespace

absl::StatusOr<LoweredProgram> RebuildLoweredFromStablehlo(
    absl::string_view stablehlo) {
  (void)kLowerCacheValidatorRegistered;
  BindThread();
  std::unique_lock<std::recursive_mutex> submission = SubmissionLock();
  mlir::MLIRContext context;
  ASSIGN_OR_RETURN(mlir::OwningOpRef<mlir::ModuleOp> module,
                   xla::ParseMlirModuleString(stablehlo, context));
  RETURN_IF_ERROR(ValidateStablehloCustomCalls(
      *module, /*require_host_linalg=*/false, /*out_host_linalg_ops=*/nullptr));
  return LowerModule(*module);
}

absl::StatusOr<std::string> SerializeMetalExecutableFromLowered(
    const LoweredProgram& lowered, absl::string_view name, uint64_t caps_v2) {
  (void)kLowerCacheValidatorRegistered;
  BindThread();
  std::unique_lock<std::recursive_mutex> submission = SubmissionLock();
  // Recursively inspect lowered.program before touching Mode 2 StableHLO.
  bool has_host_call = false;
  if (lowered.program != nullptr) {
    std::map<int, int64_t> counts;
    lowered.program->tally(counts);
    if (counts.count(kMslScan) && counts[kMslScan] > 0) {
      return absl::UnimplementedError(
          "metal_lowercache: cannot serialize executable containing kMslScan");
    }
    has_host_call = (counts.count(kHostCall) && counts[kHostCall] > 0) ||
                    lowered.program->has_host();
  }
  bool has_fusable_patterns = true;
  if (!lowered.stablehlo.empty()) {
    mlir::MLIRContext context;
    absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> module =
        xla::ParseMlirModuleString(lowered.stablehlo, context);
    if (!module.ok()) {
      return absl::UnimplementedError(absl::StrCat(
          "metal_lowercache: cannot verify StableHLO before serialization: ",
          module.status().message()));
    }
    int64_t host_linalg_ops = 0;
    RETURN_IF_ERROR(ValidateStablehloCustomCalls(
        **module, /*require_host_linalg=*/has_host_call, &host_linalg_ops));
    if (has_host_call) {
      if (kLowerCacheTrace) {
        std::fprintf(
            stderr,
            "[metal-lowercache] mode2_allow_host_linalg name=%s ops=%lld\n",
            std::string(name).c_str(),
            static_cast<long long>(host_linalg_ops));
        std::fflush(stderr);
      }
      return SerializeMetalExecutableMode2AllowHostLinalg(lowered, name,
                                                          caps_v2);
    }
    has_fusable_patterns = ModuleHasFusablePatterns(**module);
  } else if (has_host_call) {
    return absl::UnimplementedError(
        "metal_lowercache: cannot serialize executable containing kHostCall "
        "without StableHLO bytecode");
  }
  if (!has_host_call && !has_fusable_patterns && lowered.program != nullptr &&
      lowered.packs.empty() && lowered.pack_args.empty()) {
    auto snap = SnapshotProgramToSerializable(*lowered.program);
    if (snap.ok()) {
      auto mode1_bytes =
          SerializeMetalExecutableMode1Fused(lowered, name, caps_v2, *snap);
      if (mode1_bytes.ok()) {
        if (kLowerCacheTrace) {
          std::fprintf(stderr,
                       "[metal-lowercache] mode1_fused name=%s ops=%zu\n",
                       std::string(name).c_str(), snap->ops.size());
          std::fflush(stderr);
        }
        return mode1_bytes;
      }
      if (kLowerCacheTrace) {
        std::fprintf(
            stderr,
            "[metal-lowercache] mode1_serialize_declined name=%s reason=%s\n",
            std::string(name).c_str(),
            std::string(mode1_bytes.status().message()).c_str());
        std::fflush(stderr);
      }
    } else if (kLowerCacheTrace) {
      std::fprintf(
          stderr,
          "[metal-lowercache] mode1_snapshot_declined name=%s reason=%s\n",
          std::string(name).c_str(), std::string(snap.status().message()).c_str());
      std::fflush(stderr);
    }
  }
  return SerializeMetalExecutableImpl(lowered, name, caps_v2,
                                      /*optional_tape=*/nullptr);
}

int64_t MetalExecutableLowerModuleFusedCallCount() {
  return g_lower_module_fused_calls.load(std::memory_order_relaxed);
}

void ResetMetalExecutableLowerModuleFusedCallCount() {
  g_lower_module_fused_calls.store(0, std::memory_order_relaxed);
}

}  // namespace metaljax

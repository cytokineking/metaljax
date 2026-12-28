#include "m7_hooks.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_set>
#include <vector>

#include "mlx/mlx.h"
#include "mlx_metal_encoder.h"

namespace metaljax {

// Kept false on standalone M7-4 branch.
// Stage 1 M5 Max measurement of MLX slab-accounting fix (48-block
// BF16 slab = 167 MiB > MLX_MAX_MB_PER_BUFFER = 128 MiB, grad T2, pageouts=0):
//   - N=192, T=4: inputs 1283.284 ms -> transient 1157.130 ms (+9.83%, +0 GiB RSS)
//   - N=480, T=1: inputs 2449.557 ms -> transient 2453.130 ms (-0.15%, +0 GiB RSS)
// Recommendation: enable METALJAX_CBUF_BYTES=transient in M7-INT FIRST (zero
// new Metal kernels, zero aliasing risk), and only revisit custom single-encoder
// DirectPairBlock if residual dispatch overhead exceeds 3% afterward.
bool M7DirectEncoderAvailable() { return false; }

namespace {

namespace mx = mlx::core;

constexpr unsigned long kMtlBarrierScopeBuffers = 1UL << 0;
constexpr size_t kMinAlignBytes = 256;

inline bool DirectEncoderEnvEnabled() {
  const char* s = std::getenv("METALJAX_M7_DIRECT_ENCODER");
  return s && std::strcmp(s, "1") == 0;
}

inline void MtlMemoryBarrier(MTL::ComputeCommandEncoder* raw,
                             unsigned long scope) {
  static SEL sel = sel_registerName("memoryBarrierWithScope:");
  reinterpret_cast<void (*)(void*, SEL, unsigned long)>(objc_msgSend)(
      raw, sel, scope);
}

struct DirectEncoderCounters {
  std::atomic<uint64_t> batches{0};
  std::atomic<uint64_t> dispatches{0};
  std::atomic<uint64_t> barriers{0};
  std::atomic<uint64_t> declinations{0};
};

DirectEncoderCounters& Counters() {
  static DirectEncoderCounters* c = new DirectEncoderCounters();
  return *c;
}

}  // namespace

// Self-contained single-encoder dispatch batcher with strict Metal §5.2
// non-aliasing and 256-byte offset alignment guards.
// Calling code passes contiguous inputs/outputs; any aliasing across writable
// buffer slots or unaligned offset declines cleanly so callers fall back to
// standard MLX per-op dispatch.
class M7DirectEncoderBatch {
 public:
  explicit M7DirectEncoderBatch(mx::Stream s)
      : stream_(s), enc_(mx::metal::get_command_encoder(s)) {
    Counters().batches.fetch_add(1, std::memory_order_relaxed);
  }

  static bool CanEncode(const std::vector<const mx::array*>& inputs,
                        const std::vector<const mx::array*>& outputs) {
    if (!DirectEncoderEnvEnabled()) return false;
    struct Range {
      const void* base;
      size_t start;
      size_t end;
    };
    auto overlaps = [](const Range& a, const Range& b) {
      return a.base == b.base && a.start < b.end && b.start < a.end;
    };
    std::vector<Range> writable_ranges;
    writable_ranges.reserve(outputs.size());
    for (const mx::array* out : outputs) {
      if (!out || !out->flags().row_contiguous) {
        Counters().declinations.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
      const size_t off = static_cast<size_t>(out->offset());
      if ((off & (kMinAlignBytes - 1)) != 0) {
        Counters().declinations.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
      const void* raw =
          out->data_shared_ptr()
              ? static_cast<const void*>(out->data_shared_ptr().get())
              : nullptr;
      if (!raw) {
        Counters().declinations.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
      const Range r{raw, off, off + static_cast<size_t>(out->nbytes())};
      for (const Range& prev : writable_ranges) {
        if (overlaps(prev, r)) {
          // Metal §5.2: refuse overlapping writable buffer slots.
          Counters().declinations.fetch_add(1, std::memory_order_relaxed);
          return false;
        }
      }
      writable_ranges.push_back(r);
    }
    for (const mx::array* in : inputs) {
      if (!in || !in->flags().row_contiguous) {
        Counters().declinations.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
      const void* raw =
          in->data_shared_ptr()
              ? static_cast<const void*>(in->data_shared_ptr().get())
              : nullptr;
      if (raw) {
        const size_t off = static_cast<size_t>(in->offset());
        const Range r{raw, off, off + static_cast<size_t>(in->nbytes())};
        for (const Range& w : writable_ranges) {
          if (overlaps(w, r)) {
            // Metal §5.2: refuse simultaneous read+write alias in one dispatch.
            Counters().declinations.fetch_add(1, std::memory_order_relaxed);
            return false;
          }
        }
      }
    }
    return true;
  }

  void BindInput(const mx::array& a, int idx, int64_t offset = 0) {
    enc_.set_input_array(a, idx, offset);
  }

  void BindOutput(mx::array& a, int idx, int64_t offset = 0) {
    enc_.set_output_array(a, idx, offset);
  }

  void Dispatch(MTL::ComputePipelineState* pso, MTL::Size grid,
                MTL::Size group) {
    SetPso(enc_, pso);
    enc_.dispatch_threadgroups(grid, group);
    Counters().dispatches.fetch_add(1, std::memory_order_relaxed);
  }

  void Barrier() {
    MtlMemoryBarrier(enc_.get_command_encoder(), kMtlBarrierScopeBuffers);
    Counters().barriers.fetch_add(1, std::memory_order_relaxed);
  }

  void AddTemporary(mx::array tmp) { enc_.add_temporary(std::move(tmp)); }

  mx::Stream stream() const { return stream_; }

 private:
  mx::Stream stream_;
  mx::metal::CommandEncoder& enc_;
};

}  // namespace metaljax

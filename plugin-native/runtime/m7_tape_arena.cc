#include "m7_hooks.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mlx/allocator.h"
#include "mlx/mlx.h"
#include "program.h"

namespace metaljax {

// Kept false on standalone M7-4 branch until M7-INT wires EvoTrunkGradForward/
// Backward and confirms >= 3% end-to-end gain over MLX's native pool.
bool M7DirectArenaAvailable() { return false; }

namespace {

namespace mx = mlx::core;

constexpr size_t kSlabAlignBytes = 256;
constexpr int kBlocksPerChunk = 4;
constexpr size_t kMaxIdleSlabs = 4;

inline bool CheckedAlignUp(size_t n, size_t align, size_t* out) {
  if (align == 0) return false;
  const size_t rem = n % align;
  if (rem == 0) {
    *out = n;
    return true;
  }
  const size_t add = align - rem;
  if (n > std::numeric_limits<size_t>::max() - add) return false;
  *out = n + add;
  return true;
}

inline bool CheckedMul(size_t a, size_t b, size_t* out) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
  *out = a * b;
  return true;
}

inline bool ArenaEnvEnabled() {
  const char* s = std::getenv("METALJAX_M7_TAPE_ARENA");
  return s && std::strcmp(s, "1") == 0;
}

inline bool UnderMemoryPressure() {
  return memory_pressure_level() >= 2 || governor_squeezed();
}

struct RetiredSlab {
  mx::array storage;
  size_t capacity_bytes = 0;
  uint64_t retire_epoch = 0;
};

struct ActiveChunk {
  mx::array storage;
  size_t capacity_bytes = 0;
  size_t cursor_bytes = 0;
  uint32_t registered_mask = 0;
  uint32_t released_mask = 0;
  int alloc_count = 0;
  uint64_t retire_epoch = 0;
};

}  // namespace

// Pressure-safe, 4-block LIFO-safe chunked tape slab arena.
// Every slab is a standard mx::array (uint8 1D buffer) allocated through MLX's
// allocator so mx::get_active_memory(), trim_cache(), and memory.cc's governor
// account for 100% of bytes. Sub-allocations are disjoint 256-byte-aligned
// zero-copy views sharing the slab's std::shared_ptr<Data>.
class M7TapeArena {
 public:
  struct Stats {
    uint64_t slab_allocs = 0;
    uint64_t slab_reuses = 0;
    uint64_t sub_allocs = 0;
    uint64_t pressure_purges = 0;
    size_t active_bytes = 0;
    size_t idle_bytes = 0;
    size_t active_chunks = 0;
    size_t idle_slabs = 0;
  };

  void BeginChunk(int chunk_id, size_t capacity_bytes) {
    if (capacity_bytes == 0) {
      throw std::invalid_argument("M7TapeArena::BeginChunk: capacity == 0");
    }
    size_t aligned_cap = 0;
    if (!CheckedAlignUp(capacity_bytes, kSlabAlignBytes, &aligned_cap)) {
      throw std::overflow_error("M7TapeArena::BeginChunk: capacity overflow");
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (UnderMemoryPressure()) {
      PurgeIdleLocked(true);
    }
    if (chunks_.count(chunk_id) != 0) {
      throw std::logic_error("M7TapeArena::BeginChunk: chunk already active");
    }
    // Reuse a retired slab only when strictly safe: no external array holds
    // a reference (use_count == 1) and caller has signaled GPU retirement.
    for (auto it = idle_.begin(); it != idle_.end(); ++it) {
      const bool ref_exclusive =
          it->storage.data_shared_ptr() &&
          it->storage.data_shared_ptr().use_count() == 1;
      const bool gpu_retired = it->retire_epoch <= completed_epoch_;
      if (it->capacity_bytes >= aligned_cap && ref_exclusive && gpu_retired) {
        mx::array slab = std::move(it->storage);
        const size_t cap = it->capacity_bytes;
        idle_.erase(it);
        idle_bytes_ -= cap;
        active_bytes_ += cap;
        slab_reuses_++;
        chunks_.emplace(chunk_id,
                        ActiveChunk{std::move(slab), cap, 0, 0, 0, 0, 0});
        return;
      }
    }
    // Fresh MLX-tracked buffer (no memset dispatch).
    mx::array slab({static_cast<mx::ShapeElem>(aligned_cap)}, mx::uint8,
                   nullptr, {});
    slab.set_data(mx::allocator::malloc(aligned_cap));
    slab_allocs_++;
    active_bytes_ += aligned_cap;
    chunks_.emplace(chunk_id,
                    ActiveChunk{std::move(slab), aligned_cap, 0, 0, 0, 0, 0});
  }

  void RegisterBlock(int chunk_id, int local_block_idx) {
    if (local_block_idx < 0 || local_block_idx >= kBlocksPerChunk) {
      throw std::out_of_range("M7TapeArena::RegisterBlock: idx out of [0,3]");
    }
    std::lock_guard<std::mutex> lock(mu_);
    auto it = chunks_.find(chunk_id);
    if (it == chunks_.end()) {
      throw std::logic_error("M7TapeArena::RegisterBlock: unknown chunk");
    }
    it->second.registered_mask |= (1u << local_block_idx);
  }

  mx::array Allocate(int chunk_id, int local_block_idx, const mx::Shape& shape,
                     mx::Dtype dtype) {
    if (local_block_idx < 0 || local_block_idx >= kBlocksPerChunk) {
      throw std::out_of_range("M7TapeArena::Allocate: idx out of [0,3]");
    }
    const size_t itemsize = static_cast<size_t>(dtype.size());
    if (itemsize == 0) {
      throw std::invalid_argument("M7TapeArena::Allocate: dtype size == 0");
    }
    size_t elems = 1;
    for (mx::ShapeElem d : shape) {
      if (d < 0) {
        throw std::invalid_argument("M7TapeArena::Allocate: negative dim");
      }
      if (!CheckedMul(elems, static_cast<size_t>(d), &elems)) {
        throw std::overflow_error("M7TapeArena::Allocate: element count overflow");
      }
    }
    size_t nbytes = 0;
    if (!CheckedMul(elems, itemsize, &nbytes)) {
      throw std::overflow_error("M7TapeArena::Allocate: byte size overflow");
    }
    if (nbytes == 0) {
      return mx::zeros(shape, dtype);
    }
    const size_t align = std::max(kSlabAlignBytes, itemsize);
    size_t aligned = 0;
    if (!CheckedAlignUp(nbytes, align, &aligned)) {
      throw std::overflow_error("M7TapeArena::Allocate: aligned size overflow");
    }

    std::lock_guard<std::mutex> lock(mu_);
    auto it = chunks_.find(chunk_id);
    if (it == chunks_.end()) {
      throw std::logic_error("M7TapeArena::Allocate: unknown chunk");
    }
    ActiveChunk& ch = it->second;
    // Align cursor up for dtypes wider than kSlabAlignBytes (overflow-safe).
    size_t start = 0;
    if (!CheckedAlignUp(ch.cursor_bytes, align, &start) ||
        start > ch.capacity_bytes || aligned > ch.capacity_bytes - start) {
      // Never silently overflow a chunk; fall back to a standalone MLX array.
      mx::array fallback(shape, dtype, nullptr, {});
      fallback.set_data(mx::allocator::malloc(nbytes));
      return fallback;
    }
    ch.cursor_bytes = start + aligned;
    ch.registered_mask |= (1u << local_block_idx);
    ch.alloc_count++;
    sub_allocs_++;

    // Zero-copy disjoint view into the MLX-tracked uint8 slab, materialized
    // immediately via copy_shared_buffer so offset()/data_shared_ptr()/flags()
    // are valid before any mx::eval().
    // CRITICAL: MLX's copy_shared_buffer takes `offset` in ELEMENTS of `dtype`
    // (internally multiplied by dtype.size()), NOT bytes.
    const size_t elem_offset = start / itemsize;
    if (elem_offset > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
      throw std::overflow_error("M7TapeArena::Allocate: element offset overflow");
    }
    mx::Strides strides(shape.size(), 1);
    for (size_t i = shape.size(); i-- > 1;) {
      strides[i - 1] = strides[i] * shape[i];
    }
    mx::array::Flags flags{};
    flags.contiguous = true;
    flags.row_contiguous = true;
    flags.col_contiguous = (shape.size() <= 1);
    mx::array out(shape, dtype, nullptr, {});
    out.copy_shared_buffer(ch.storage, strides, flags,
                           /*data_size=*/elems,
                           /*offset=*/static_cast<int64_t>(elem_offset));
    return out;
  }

  // Returns true if releasing this block retired the entire 4-block chunk.
  bool MarkBlockReleased(int chunk_id, int local_block_idx,
                         uint64_t retire_epoch) {
    if (local_block_idx < 0 || local_block_idx >= kBlocksPerChunk) {
      return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    auto it = chunks_.find(chunk_id);
    if (it == chunks_.end()) return false;
    ActiveChunk& ch = it->second;
    // Track the MAXIMUM retire epoch across all blocks in this chunk so
    // out-of-order releases never permit premature slab reuse.
    ch.retire_epoch = std::max(ch.retire_epoch, retire_epoch);
    ch.released_mask |= (1u << local_block_idx);
    if ((ch.released_mask & ch.registered_mask) != ch.registered_mask) {
      return false;
    }
    const size_t cap = ch.capacity_bytes;
    const uint64_t chunk_retire_epoch = ch.retire_epoch;
    active_bytes_ -= cap;
    mx::array slab = std::move(ch.storage);
    chunks_.erase(it);

    // Under memory pressure or idle cap, release straight back to MLX's pool
    // (which waits on command-buffer completion handlers automatically).
    if (UnderMemoryPressure() || !ArenaEnvEnabled() ||
        idle_.size() >= kMaxIdleSlabs) {
      if (UnderMemoryPressure()) PurgeIdleLocked(true);
      return true;
    }
    idle_bytes_ += cap;
    idle_.push_back(RetiredSlab{std::move(slab), cap, chunk_retire_epoch});
    return true;
  }

  void NotifyGpuRetired(uint64_t completed_epoch) {
    std::lock_guard<std::mutex> lock(mu_);
    completed_epoch_ = std::max(completed_epoch_, completed_epoch);
  }

  void PurgeIdle() {
    std::lock_guard<std::mutex> lock(mu_);
    PurgeIdleLocked(false);
  }

  // Hard reset for phase transitions (design -> val -> design).
  void Reset() {
    std::lock_guard<std::mutex> lock(mu_);
    chunks_.clear();
    active_bytes_ = 0;
    idle_.clear();
    idle_bytes_ = 0;
  }

  Stats GetStats() const {
    std::lock_guard<std::mutex> lock(mu_);
    return Stats{slab_allocs_,   slab_reuses_,  sub_allocs_,
                 pressure_purges_, active_bytes_, idle_bytes_,
                 chunks_.size(), idle_.size()};
  }

 private:
  void PurgeIdleLocked(bool due_to_pressure) {
    if (!idle_.empty() && due_to_pressure) {
      pressure_purges_++;
    }
    idle_.clear();
    idle_bytes_ = 0;
  }

  mutable std::mutex mu_;
  std::unordered_map<int, ActiveChunk> chunks_;
  std::deque<RetiredSlab> idle_;
  uint64_t completed_epoch_ = 0;
  uint64_t slab_allocs_ = 0;
  uint64_t slab_reuses_ = 0;
  uint64_t sub_allocs_ = 0;
  uint64_t pressure_purges_ = 0;
  size_t active_bytes_ = 0;
  size_t idle_bytes_ = 0;
};

M7TapeArena& GlobalM7TapeArena() {
  static M7TapeArena* arena = new M7TapeArena();
  return *arena;
}

}  // namespace metaljax

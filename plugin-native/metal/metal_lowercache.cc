#include "metal/metal_lowercache.h"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "metal/metal_dtypes.h"
#include "mlx/mlx.h"
#include "runtime/program.h"
#include "tsl/platform/fingerprint.h"

namespace metaljax {

bool M7LowerCacheAvailable() { return true; }

namespace {

namespace mx = mlx::core;

constexpr uint32_t kTapeOnlyMagic = 0x544C4A4Du;  // "MJLT" little-endian
constexpr size_t kSha256Bytes = CC_SHA256_DIGEST_LENGTH;  // 32

constexpr uint32_t kFlagHasTape = 1u << 0;
constexpr uint32_t kFlagHasStablehlo = 1u << 1;
constexpr uint32_t kFlagCompiled = 1u << 2;
constexpr uint32_t kFlagTapeIsFused = 1u << 3;

// Safety caps against hostile or corrupted length fields.
constexpr uint32_t kMaxRecursionDepth = 64;
constexpr uint32_t kMaxRank = 32;
constexpr uint64_t kMaxVecElems = 10'000'000ULL;
constexpr uint64_t kMaxStringBytes = 512ULL << 20;   // 512 MiB
constexpr uint64_t kMaxPayloadBytes = 1ULL << 31;    // 2 GiB
constexpr uint64_t kMaxArchiveBytes = 1ULL << 32;    // 4 GiB
constexpr size_t kSha256ChunkBytes = 1u << 28;       // 256 MiB per CC_SHA256_Update

// Incremental SHA-256 over arbitrarily large buffers without truncating CC_LONG.
void ComputeSha256(const void* data, size_t len,
                   unsigned char out[kSha256Bytes]) {
  CC_SHA256_CTX ctx;
  CC_SHA256_Init(&ctx);
  const auto* ptr = static_cast<const uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    const size_t chunk = std::min(len - off, kSha256ChunkBytes);
    CC_SHA256_Update(&ctx, ptr + off, static_cast<CC_LONG>(chunk));
    off += chunk;
  }
  CC_SHA256_Final(out, &ctx);
}

const std::unordered_set<int>& ValidOpcodeSet() {
  static const std::unordered_set<int>* kSet = [] {
    auto* s = new std::unordered_set<int>();
    for (const auto& kv : opcodes()) s->insert(kv.second);
    return s;
  }();
  return *kSet;
}

absl::Status ValidateCheckedShapeBytes(const std::vector<int64_t>& dims,
                                       uint64_t itemsize,
                                       uint64_t max_bytes,
                                       uint64_t* out_count,
                                       uint64_t* out_bytes) {
  if (dims.size() > kMaxRank) {
    return absl::InvalidArgumentError("metal_lowercache: rank > 32");
  }
  if (itemsize == 0) {
    return absl::InvalidArgumentError("metal_lowercache: itemsize == 0");
  }
  uint64_t count = 1;
  for (int64_t d : dims) {
    if (d < 0 || d > std::numeric_limits<mx::ShapeElem>::max()) {
      return absl::InvalidArgumentError("metal_lowercache: invalid dim");
    }
    const uint64_t du = static_cast<uint64_t>(d);
    if (du > 0 && count > std::numeric_limits<uint64_t>::max() / du) {
      return absl::InvalidArgumentError("metal_lowercache: element count overflow");
    }
    count *= du;
  }
  if (count > std::numeric_limits<uint64_t>::max() / itemsize) {
    return absl::InvalidArgumentError("metal_lowercache: byte size overflow");
  }
  const uint64_t total_bytes = count * itemsize;
  if (total_bytes > max_bytes) {
    return absl::InvalidArgumentError(
        "metal_lowercache: tensor exceeds max byte limit");
  }
  if (out_count) *out_count = count;
  if (out_bytes) *out_bytes = total_bytes;
  return absl::OkStatus();
}

absl::Status ValidateValueSpecPair(const ValueSpec& spec) {
  if (spec.type == xla::TOKEN) {
    if (spec.dtype != mx::bool_) {
      return absl::InvalidArgumentError(
          "metal_lowercache: xla::TOKEN ValueSpec must use bool_ storage");
    }
    return ValidateCheckedShapeBytes(spec.dims, 1, kMaxPayloadBytes, nullptr,
                                     nullptr);
  }
  std::optional<WireType> wt = WireTypeOf(spec.type);
  if (!wt.has_value()) {
    return absl::InvalidArgumentError(
        absl::StrCat("metal_lowercache: unsupported xla::PrimitiveType ",
                     static_cast<int>(spec.type)));
  }
  if (wt->device != spec.dtype) {
    return absl::InvalidArgumentError(
        "metal_lowercache: ValueSpec xla::PrimitiveType does not match MLX dtype");
  }
  auto st_dev = ValidateCheckedShapeBytes(
      spec.dims, static_cast<uint64_t>(spec.dtype.size()), kMaxPayloadBytes,
      nullptr, nullptr);
  if (!st_dev.ok()) return st_dev;
  return ValidateCheckedShapeBytes(
      spec.dims, static_cast<uint64_t>(wt->host_item), kMaxPayloadBytes,
      nullptr, nullptr);
}

absl::Status ValidateProgramRef(const Program* prog,
                                bool allow_host_call = false) {
  if (!prog) return absl::OkStatus();
  if (!allow_host_call && prog->has_host()) {
    return absl::UnimplementedError(
        "metal_lowercache: program contains HostFn (non-serializable)");
  }
  std::map<int, int64_t> counts;
  prog->tally(counts);
  const auto& valid_ops = ValidOpcodeSet();
  for (const auto& kv : counts) {
    if (kv.second <= 0) continue;
    if (kv.first == kHostCall && !allow_host_call) {
      return absl::UnimplementedError(
          "metal_lowercache: program contains kHostCall (non-serializable)");
    }
    if (kv.first == kMslScan) {
      return absl::UnimplementedError(
          "metal_lowercache: program contains kMslScan (non-serializable)");
    }
    if (valid_ops.count(kv.first) == 0) {
      return absl::UnimplementedError(
          absl::StrCat("metal_lowercache: program contains unsupported opcode ",
                       kv.first));
    }
  }
  return absl::OkStatus();
}

absl::Status ValidateEntryInvariants(const SerializableEntry& e,
                                     int32_t num_slots) {
  if (e.has_host || e.op == kHostCall) {
    return absl::UnimplementedError(
        "metal_lowercache: kHostCall / process-local HostFn is not serializable");
  }
  if (e.has_msl || e.op == kMslScan) {
    return absl::UnimplementedError(
        "metal_lowercache: kMslScan / dynamic MslPlan is not serializable");
  }
  if (ValidOpcodeSet().count(e.op) == 0) {
    return absl::InvalidArgumentError(
        absl::StrCat("metal_lowercache: unknown opcode ", e.op));
  }
  for (int32_t s : e.ins) {
    if (s < 0 || s >= num_slots) {
      return absl::InvalidArgumentError(
          "metal_lowercache: input slot index out of range");
    }
  }
  for (int32_t s : e.outs) {
    if (s < 0 || s >= num_slots) {
      return absl::InvalidArgumentError(
          "metal_lowercache: output slot index out of range");
    }
  }
  for (int32_t s : e.drops) {
    if (s < 0 || s >= num_slots) {
      return absl::InvalidArgumentError(
          "metal_lowercache: drop slot index out of range");
    }
  }
  if (e.regrid >= 0 && !is_emulated(e.regrid)) {
    return absl::InvalidArgumentError(
        "metal_lowercache: regrid specifies a non-emulated dtype code");
  }
  if (e.op == kConstant) {
    if (!e.payload.has_value()) {
      return absl::InvalidArgumentError(
          "metal_lowercache: kConstant missing payload array");
    }
    if (e.outs.size() != 1) {
      return absl::InvalidArgumentError(
          "metal_lowercache: kConstant must have exactly 1 output slot");
    }
  } else if (e.op == kWhile) {
    if (e.regions.size() != 2) {
      return absl::InvalidArgumentError(
          "metal_lowercache: kWhile must have exactly 2 regions");
    }
  } else if (e.op == kIf || e.op == kCase) {
    if (e.regions.empty()) {
      return absl::InvalidArgumentError(
          "metal_lowercache: kIf/kCase must have at least 1 region");
    }
    if (e.ins.empty()) {
      return absl::InvalidArgumentError(
          "metal_lowercache: kIf/kCase must have at least 1 operand");
    }
  } else if (e.op == kAbs || e.op == kCbrt || e.op == kCeil || e.op == kCos ||
             e.op == kErf || e.op == kErfInv || e.op == kExp ||
             e.op == kExpm1 || e.op == kFloor || e.op == kIsFinite ||
             e.op == kLog || e.op == kLog1p || e.op == kLogistic ||
             e.op == kNegate || e.op == kNot || e.op == kRoundAfz ||
             e.op == kRoundEven || e.op == kRsqrt || e.op == kSign ||
             e.op == kSin || e.op == kSqrt || e.op == kTan || e.op == kTanh ||
             e.op == kSquare || e.op == kReal || e.op == kImag ||
             e.op == kPopcnt || e.op == kClz) {
    if (e.ins.size() != 1 || e.outs.size() != 1) {
      return absl::InvalidArgumentError(
          "metal_lowercache: unary op requires 1 input and 1 output");
    }
  } else if (e.op == kAdd || e.op == kSubtract || e.op == kMultiply ||
             e.op == kDivide || e.op == kMaximum || e.op == kMinimum ||
             e.op == kAnd || e.op == kOr || e.op == kXor ||
             e.op == kRemainder || e.op == kPower || e.op == kAtan2 ||
             e.op == kShiftLeft || e.op == kShiftRightLogical ||
             e.op == kShiftRightArithmetic || e.op == kMakeComplex) {
    if (e.ins.size() != 2 || e.outs.size() != 1) {
      return absl::InvalidArgumentError(
          "metal_lowercache: binary op requires 2 inputs and 1 output");
    }
  } else if (e.op == kSelect || e.op == kClamp) {
    if (e.ins.size() != 3 || e.outs.size() != 1) {
      return absl::InvalidArgumentError(
          "metal_lowercache: select/clamp requires 3 inputs and 1 output");
    }
  } else if (e.op == kCompare) {
    if (e.ins.size() != 2 || e.outs.size() != 1 || e.attrs.empty()) {
      return absl::InvalidArgumentError(
          "metal_lowercache: kCompare requires 2 inputs, 1 output, and direction attr");
    }
  } else if (e.op == kConvert) {
    if (e.ins.size() != 1 || e.outs.size() != 1 || e.attrs.empty()) {
      return absl::InvalidArgumentError(
          "metal_lowercache: kConvert requires 1 input, 1 output, and dtype attr");
    }
  } else if (e.op == kReducePrecision) {
    if (e.ins.size() != 1 || e.outs.size() != 1 || e.attrs.size() < 3) {
      return absl::InvalidArgumentError(
          "metal_lowercache: kReducePrecision requires 1 input, 1 output, and 3 attrs");
    }
  } else if (e.op == kReshape) {
    if (e.ins.size() != 1 || e.outs.size() != 1 || e.attrs.empty() ||
        e.attrs[0] < 0 ||
        static_cast<uint64_t>(e.attrs[0]) > kMaxRank ||
        e.attrs.size() < 1u + static_cast<size_t>(e.attrs[0])) {
      return absl::InvalidArgumentError(
          "metal_lowercache: kReshape has invalid arity or shape attrs");
    }
  } else if (e.op == kTranspose) {
    if (e.ins.size() != 1 || e.outs.size() != 1 || e.attrs.empty() ||
        e.attrs[0] < 0 ||
        static_cast<uint64_t>(e.attrs[0]) > kMaxRank ||
        e.attrs.size() < 1u + static_cast<size_t>(e.attrs[0])) {
      return absl::InvalidArgumentError(
          "metal_lowercache: kTranspose has invalid arity or perm attrs");
    }
    const size_t rank = static_cast<size_t>(e.attrs[0]);
    std::vector<bool> seen(rank, false);
    for (size_t i = 0; i < rank; ++i) {
      const int64_t ax = e.attrs[1u + i];
      if (ax < 0 || static_cast<size_t>(ax) >= rank ||
          seen[static_cast<size_t>(ax)]) {
        return absl::InvalidArgumentError(
            "metal_lowercache: kTranspose perm is out of range or duplicated");
      }
      seen[static_cast<size_t>(ax)] = true;
    }
  } else if (e.op == kBroadcastInDim) {
    if (e.ins.size() != 1 || e.outs.size() != 1 || e.attrs.size() < 3 ||
        e.attrs[1] < 0 || static_cast<uint64_t>(e.attrs[1]) > kMaxRank) {
      return absl::InvalidArgumentError(
          "metal_lowercache: kBroadcastInDim has invalid arity or attrs");
    }
    const size_t in_rank = static_cast<size_t>(e.attrs[1]);
    if (e.attrs.size() <= 2u + in_rank || e.attrs[2u + in_rank] < 0 ||
        static_cast<uint64_t>(e.attrs[2u + in_rank]) > kMaxRank) {
      return absl::InvalidArgumentError(
          "metal_lowercache: kBroadcastInDim out_rank attr missing/invalid");
    }
    const size_t out_rank = static_cast<size_t>(e.attrs[2u + in_rank]);
    if (e.attrs.size() < 3u + in_rank + 2u * out_rank) {
      return absl::InvalidArgumentError(
          "metal_lowercache: kBroadcastInDim attrs truncated");
    }
  } else if (e.op == kSlice) {
    if (e.ins.size() != 1 || e.outs.size() != 1 || e.attrs.empty() ||
        e.attrs[0] < 0 || static_cast<uint64_t>(e.attrs[0]) > kMaxRank ||
        e.attrs.size() < 1u + 3u * static_cast<size_t>(e.attrs[0])) {
      return absl::InvalidArgumentError(
          "metal_lowercache: kSlice has invalid arity or slice attrs");
    }
  } else if (e.op == kConcatenate) {
    if (e.ins.empty() || e.outs.size() != 1 || e.attrs.empty()) {
      return absl::InvalidArgumentError(
          "metal_lowercache: kConcatenate has invalid arity or axis attr");
    }
  } else if (e.op == kIota) {
    if (e.outs.size() != 1 || e.attrs.size() < 4 || e.attrs[3] < 0 ||
        static_cast<uint64_t>(e.attrs[3]) > kMaxRank ||
        e.attrs.size() < 4u + static_cast<size_t>(e.attrs[3])) {
      return absl::InvalidArgumentError(
          "metal_lowercache: kIota has invalid arity or shape attrs");
    }
  } else if (e.op == kReduce) {
    if (e.ins.empty() || e.outs.empty() || e.attrs.size() < 2 ||
        e.attrs[1] < 0 || static_cast<uint64_t>(e.attrs[1]) > kMaxRank ||
        e.attrs.size() < 2u + static_cast<size_t>(e.attrs[1])) {
      return absl::InvalidArgumentError(
          "metal_lowercache: kReduce has invalid arity or dims attrs");
    }
  } else if (e.op == kArgReduce) {
    if (e.ins.empty() || e.outs.size() != 2 || e.attrs.size() < 2) {
      return absl::InvalidArgumentError(
          "metal_lowercache: kArgReduce has invalid arity or attrs");
    }
  } else if (e.op == kDotGeneral) {
    if (e.ins.size() != 2 || e.outs.size() != 1 || e.attrs.size() < 8) {
      return absl::InvalidArgumentError(
          "metal_lowercache: kDotGeneral has invalid arity or attrs");
    }
  } else if (e.op == kAddMm) {
    if (e.ins.size() != 3 || e.outs.size() != 1 || e.attrs.size() < 10) {
      return absl::InvalidArgumentError(
          "metal_lowercache: kAddMm has invalid arity or attrs");
    }
  } else if (e.op == kBitcastConvert) {
    if (e.ins.size() != 1 || e.outs.size() != 1 || e.attrs.size() < 2) {
      return absl::InvalidArgumentError(
          "metal_lowercache: kBitcastConvert has invalid arity or attrs");
    }
  }
  return absl::OkStatus();
}

enum WireDtype : uint8_t {
  kWdBool = 1,
  kWdU8 = 2,
  kWdU16 = 3,
  kWdU32 = 4,
  kWdU64 = 5,
  kWdI8 = 6,
  kWdI16 = 7,
  kWdI32 = 8,
  kWdI64 = 9,
  kWdF16 = 10,
  kWdF32 = 11,
  kWdF64 = 12,
  kWdBf16 = 13,
  kWdC64 = 14,
};

absl::StatusOr<uint8_t> EncodeDtype(const mx::Dtype& dt) {
  if (dt == mx::bool_) return kWdBool;
  if (dt == mx::uint8) return kWdU8;
  if (dt == mx::uint16) return kWdU16;
  if (dt == mx::uint32) return kWdU32;
  if (dt == mx::uint64) return kWdU64;
  if (dt == mx::int8) return kWdI8;
  if (dt == mx::int16) return kWdI16;
  if (dt == mx::int32) return kWdI32;
  if (dt == mx::int64) return kWdI64;
  if (dt == mx::float16) return kWdF16;
  if (dt == mx::float32) return kWdF32;
  if (dt == mx::float64) return kWdF64;
  if (dt == mx::bfloat16) return kWdBf16;
  if (dt == mx::complex64) return kWdC64;
  return absl::UnimplementedError(
      "metal_lowercache: unsupported MLX dtype for serialization");
}

absl::StatusOr<mx::Dtype> DecodeDtype(uint8_t code) {
  switch (code) {
    case kWdBool: return mx::bool_;
    case kWdU8: return mx::uint8;
    case kWdU16: return mx::uint16;
    case kWdU32: return mx::uint32;
    case kWdU64: return mx::uint64;
    case kWdI8: return mx::int8;
    case kWdI16: return mx::int16;
    case kWdI32: return mx::int32;
    case kWdI64: return mx::int64;
    case kWdF16: return mx::float16;
    case kWdF32: return mx::float32;
    case kWdF64: return mx::float64;
    case kWdBf16: return mx::bfloat16;
    case kWdC64: return mx::complex64;
    default:
      return absl::InvalidArgumentError(
          absl::StrCat("metal_lowercache: invalid dtype code ", code));
  }
}

class Writer {
 public:
  void PutBytes(const void* data, size_t n) {
    if (n == 0) return;
    const auto* p = static_cast<const char*>(data);
    buf_.append(p, n);
  }
  void PutU8(uint8_t v) { buf_.push_back(static_cast<char>(v)); }
  void PutU32(uint32_t v) { PutBytes(&v, sizeof(v)); }
  void PutI32(int32_t v) { PutBytes(&v, sizeof(v)); }
  void PutU64(uint64_t v) { PutBytes(&v, sizeof(v)); }
  void PutI64(int64_t v) { PutBytes(&v, sizeof(v)); }
  void PutF64(double v) { PutBytes(&v, sizeof(v)); }

  void PutString(absl::string_view s) {
    PutU64(static_cast<uint64_t>(s.size()));
    PutBytes(s.data(), s.size());
  }

  void PutVecI32(const std::vector<int32_t>& v) {
    PutU32(static_cast<uint32_t>(v.size()));
    if (!v.empty()) PutBytes(v.data(), v.size() * sizeof(int32_t));
  }

  void PutVecI32FromInt(const std::vector<int>& v) {
    PutU32(static_cast<uint32_t>(v.size()));
    for (int x : v) PutI32(static_cast<int32_t>(x));
  }

  void PutVecI64(const std::vector<int64_t>& v) {
    PutU32(static_cast<uint32_t>(v.size()));
    if (!v.empty()) PutBytes(v.data(), v.size() * sizeof(int64_t));
  }

  void PutVecF64(const std::vector<double>& v) {
    PutU32(static_cast<uint32_t>(v.size()));
    if (!v.empty()) PutBytes(v.data(), v.size() * sizeof(double));
  }

  void FinalizeWithSha256() {
    unsigned char digest[kSha256Bytes];
    ComputeSha256(buf_.data(), buf_.size(), digest);
    PutBytes(digest, kSha256Bytes);
  }

  size_t size() const { return buf_.size(); }

  std::string Take() { return std::move(buf_); }

 private:
  std::string buf_;
};

class Reader {
 public:
  explicit Reader(absl::string_view data) : data_(data) {}

  size_t remaining() const { return data_.size() - pos_; }

  absl::Status ReadBytes(void* out, size_t n) {
    if (n > remaining()) {
      return absl::InvalidArgumentError("metal_lowercache: truncated payload");
    }
    if (n > 0) std::memcpy(out, data_.data() + pos_, n);
    pos_ += n;
    return absl::OkStatus();
  }

  absl::StatusOr<uint8_t> ReadU8() {
    uint8_t v = 0;
    auto st = ReadBytes(&v, sizeof(v));
    if (!st.ok()) return st;
    return v;
  }

  absl::StatusOr<uint32_t> ReadU32() {
    uint32_t v = 0;
    auto st = ReadBytes(&v, sizeof(v));
    if (!st.ok()) return st;
    return v;
  }

  absl::StatusOr<int32_t> ReadI32() {
    int32_t v = 0;
    auto st = ReadBytes(&v, sizeof(v));
    if (!st.ok()) return st;
    return v;
  }

  absl::StatusOr<uint64_t> ReadU64() {
    uint64_t v = 0;
    auto st = ReadBytes(&v, sizeof(v));
    if (!st.ok()) return st;
    return v;
  }

  absl::StatusOr<int64_t> ReadI64() {
    int64_t v = 0;
    auto st = ReadBytes(&v, sizeof(v));
    if (!st.ok()) return st;
    return v;
  }

  absl::StatusOr<double> ReadF64() {
    double v = 0.0;
    auto st = ReadBytes(&v, sizeof(v));
    if (!st.ok()) return st;
    return v;
  }

  absl::StatusOr<std::string> ReadString(uint64_t max_bytes = kMaxStringBytes) {
    auto len = ReadU64();
    if (!len.ok()) return len.status();
    if (*len > max_bytes || *len > remaining()) {
      return absl::InvalidArgumentError(
          "metal_lowercache: invalid or truncated string length");
    }
    std::string s(static_cast<size_t>(*len), '\0');
    if (*len > 0) {
      std::memcpy(s.data(), data_.data() + pos_, static_cast<size_t>(*len));
      pos_ += static_cast<size_t>(*len);
    }
    return s;
  }

  absl::StatusOr<std::vector<int32_t>> ReadVecI32() {
    auto n = ReadU32();
    if (!n.ok()) return n.status();
    if (*n > kMaxVecElems || static_cast<uint64_t>(*n) * 4ULL > remaining()) {
      return absl::InvalidArgumentError(
          "metal_lowercache: invalid or truncated i32 vector");
    }
    std::vector<int32_t> v(*n);
    if (*n > 0) {
      std::memcpy(v.data(), data_.data() + pos_, static_cast<size_t>(*n) * 4);
      pos_ += static_cast<size_t>(*n) * 4;
    }
    return v;
  }

  absl::StatusOr<std::vector<int>> ReadVecInt() {
    auto v32 = ReadVecI32();
    if (!v32.ok()) return v32.status();
    std::vector<int> v(v32->begin(), v32->end());
    return v;
  }

  absl::StatusOr<std::vector<int64_t>> ReadVecI64() {
    auto n = ReadU32();
    if (!n.ok()) return n.status();
    if (*n > kMaxVecElems || static_cast<uint64_t>(*n) * 8ULL > remaining()) {
      return absl::InvalidArgumentError(
          "metal_lowercache: invalid or truncated i64 vector");
    }
    std::vector<int64_t> v(*n);
    if (*n > 0) {
      std::memcpy(v.data(), data_.data() + pos_, static_cast<size_t>(*n) * 8);
      pos_ += static_cast<size_t>(*n) * 8;
    }
    return v;
  }

  absl::StatusOr<std::vector<double>> ReadVecF64() {
    auto n = ReadU32();
    if (!n.ok()) return n.status();
    if (*n > kMaxVecElems || static_cast<uint64_t>(*n) * 8ULL > remaining()) {
      return absl::InvalidArgumentError(
          "metal_lowercache: invalid or truncated f64 vector");
    }
    std::vector<double> v(*n);
    if (*n > 0) {
      std::memcpy(v.data(), data_.data() + pos_, static_cast<size_t>(*n) * 8);
      pos_ += static_cast<size_t>(*n) * 8;
    }
    return v;
  }

  absl::Status ExpectEnd() const {
    if (pos_ != data_.size()) {
      return absl::InvalidArgumentError(
          "metal_lowercache: trailing unconsumed bytes in payload");
    }
    return absl::OkStatus();
  }

 private:
  absl::string_view data_;
  size_t pos_ = 0;
};

absl::StatusOr<absl::string_view> VerifyAndStripSha256(
    absl::string_view serialized) {
  if (serialized.size() < 4 + 4 + 8 + kSha256Bytes) {
    return absl::InvalidArgumentError(
        "metal_lowercache: serialized buffer too short");
  }
  if (static_cast<uint64_t>(serialized.size()) > kMaxArchiveBytes) {
    return absl::InvalidArgumentError(
        "metal_lowercache: serialized buffer exceeds max archive size");
  }
  const size_t body_len = serialized.size() - kSha256Bytes;
  unsigned char actual[kSha256Bytes];
  ComputeSha256(serialized.data(), body_len, actual);
  const char* stored = serialized.data() + body_len;
  if (std::memcmp(actual, stored, kSha256Bytes) != 0) {
    return absl::InvalidArgumentError(
        "metal_lowercache: SHA-256 integrity check failed (corrupt entry)");
  }
  return serialized.substr(0, body_len);
}

absl::Status WriteValueSpec(Writer& w, const ValueSpec& spec) {
  auto valid = ValidateValueSpecPair(spec);
  if (!valid.ok()) return valid;
  auto dt = EncodeDtype(spec.dtype);
  if (!dt.ok()) return dt.status();
  w.PutI32(static_cast<int32_t>(spec.type));
  w.PutU8(*dt);
  w.PutU8(spec.host_memory ? 1u : 0u);
  w.PutVecI64(spec.dims);
  return absl::OkStatus();
}

absl::StatusOr<ValueSpec> ReadValueSpec(Reader& r) {
  auto type = r.ReadI32();
  if (!type.ok()) return type.status();
  auto dt_code = r.ReadU8();
  if (!dt_code.ok()) return dt_code.status();
  auto dt = DecodeDtype(*dt_code);
  if (!dt.ok()) return dt.status();
  auto host = r.ReadU8();
  if (!host.ok()) return host.status();
  if (*host > 1u) {
    return absl::InvalidArgumentError("metal_lowercache: invalid host_memory");
  }
  auto dims = r.ReadVecI64();
  if (!dims.ok()) return dims.status();
  ValueSpec spec{static_cast<xla::PrimitiveType>(*type), std::move(*dims),
                 *dt, *host != 0};
  auto valid = ValidateValueSpecPair(spec);
  if (!valid.ok()) return valid;
  return spec;
}

constexpr uint64_t kMaxMode1BroadcastConstBytes = 4ULL * 1024ULL * 1024ULL;
constexpr uint64_t kMaxMode1TotalConstBytes = 64ULL * 1024ULL * 1024ULL;

bool IsExpandedBroadcastArray(const mx::array& arr) {
  if (!arr.flags().row_contiguous) return true;
  const auto& shp = arr.shape();
  const auto& str = arr.strides();
  if (str.size() == shp.size()) {
    for (size_t i = 0; i < shp.size(); ++i) {
      if (shp[i] > 1 && str[i] == 0) return true;
    }
  }
  return false;
}

absl::Status WriteArray(Writer& w, const mx::array& arr) {
  auto dt = EncodeDtype(arr.dtype());
  if (!dt.ok()) return dt.status();
  // Check logical byte size BEFORE calling mx::contiguous()/eval() so a huge
  // broadcast constant cannot OOM host/unified memory during materialization.
  const auto& shp = arr.shape();
  std::vector<int64_t> dims64(shp.begin(), shp.end());
  uint64_t logical_bytes = 0;
  auto sz_st = ValidateCheckedShapeBytes(
      dims64, static_cast<uint64_t>(arr.dtype().size()), kMaxPayloadBytes,
      nullptr, &logical_bytes);
  if (!sz_st.ok()) {
    return absl::UnimplementedError(
        absl::StrCat("metal_lowercache: constant rejected before materialization: ",
                     sz_st.message()));
  }
  if (logical_bytes > kMaxMode1BroadcastConstBytes &&
      IsExpandedBroadcastArray(arr)) {
    return absl::UnimplementedError(
        "metal_lowercache: expanded broadcast/splat constant > 4 MiB rejected "
        "before materialization");
  }
  mx::array c = mx::contiguous(arr);
  c.eval();
  const uint64_t nbytes = static_cast<uint64_t>(c.nbytes());
  if (nbytes != logical_bytes || nbytes > kMaxPayloadBytes) {
    return absl::UnimplementedError(
        "metal_lowercache: constant array exceeds max payload size");
  }
  w.PutU8(*dt);
  w.PutU32(static_cast<uint32_t>(shp.size()));
  for (mx::ShapeElem d : shp) w.PutI64(static_cast<int64_t>(d));
  w.PutU64(nbytes);
  if (nbytes > 0) {
    w.PutBytes(c.data<uint8_t>(), static_cast<size_t>(nbytes));
  }
  return absl::OkStatus();
}

absl::StatusOr<mx::array> ReadArray(Reader& r) {
  auto dt_code = r.ReadU8();
  if (!dt_code.ok()) return dt_code.status();
  auto dt = DecodeDtype(*dt_code);
  if (!dt.ok()) return dt.status();
  auto ndim = r.ReadU32();
  if (!ndim.ok()) return ndim.status();
  if (*ndim > kMaxRank) {
    return absl::InvalidArgumentError("metal_lowercache: constant rank > 32");
  }
  mx::Shape shape;
  shape.reserve(*ndim);
  uint64_t count = 1;
  for (uint32_t i = 0; i < *ndim; ++i) {
    auto d = r.ReadI64();
    if (!d.ok()) return d.status();
    if (*d < 0 || *d > std::numeric_limits<mx::ShapeElem>::max()) {
      return absl::InvalidArgumentError(
          "metal_lowercache: invalid constant dim");
    }
    const uint64_t du = static_cast<uint64_t>(*d);
    if (du > 0 && count > std::numeric_limits<uint64_t>::max() / du) {
      return absl::InvalidArgumentError("metal_lowercache: shape overflow");
    }
    count *= du;
    shape.push_back(static_cast<mx::ShapeElem>(*d));
  }
  const uint64_t itemsize = static_cast<uint64_t>(dt->size());
  if (itemsize == 0 || count > kMaxPayloadBytes / itemsize) {
    return absl::InvalidArgumentError("metal_lowercache: array bytes overflow");
  }
  const uint64_t expected_bytes = count * itemsize;
  auto nbytes = r.ReadU64();
  if (!nbytes.ok()) return nbytes.status();
  if (*nbytes != expected_bytes || *nbytes > r.remaining()) {
    return absl::InvalidArgumentError(
        "metal_lowercache: constant byte count mismatch or truncated");
  }
  if (expected_bytes == 0) {
    return mx::zeros(shape, *dt);
  }
  void* buf = std::malloc(static_cast<size_t>(expected_bytes));
  if (!buf) {
    return absl::ResourceExhaustedError(
        "metal_lowercache: failed to allocate constant buffer");
  }
  auto st = r.ReadBytes(buf, static_cast<size_t>(expected_bytes));
  if (!st.ok()) {
    std::free(buf);
    return st;
  }
  return mx::array(buf, shape, *dt, [](void* p) { std::free(p); });
}

absl::Status WriteProgram(Writer& w, const SerializableProgram& prog,
                          uint32_t depth) {
  if (depth > kMaxRecursionDepth) {
    return absl::UnimplementedError(
        "metal_lowercache: region nesting exceeds depth limit");
  }
  if (prog.num_slots < 0 || prog.num_args < 0 ||
      prog.num_args > prog.num_slots) {
    return absl::InvalidArgumentError(
        "metal_lowercache: invalid program slot/arg counts");
  }
  w.PutI32(prog.num_slots);
  w.PutI32(prog.num_args);
  w.PutVecI32(prog.outputs);
  w.PutVecI32(prog.copies);
  w.PutU8(prog.compile ? 1u : 0u);
  w.PutVecI32(prog.anchors);
  w.PutI64(prog.max_repeat);
  w.PutU32(static_cast<uint32_t>(prog.ops.size()));

  for (int32_t s : prog.outputs) {
    if (s < 0 || s >= prog.num_slots) {
      return absl::InvalidArgumentError(
          "metal_lowercache: program output slot out of range");
    }
  }
  for (const SerializableEntry& e : prog.ops) {
    auto inv = ValidateEntryInvariants(e, prog.num_slots);
    if (!inv.ok()) return inv;
    w.PutI32(e.op);
    w.PutVecI32(e.ins);
    w.PutVecI32(e.outs);
    w.PutVecI64(e.attrs);
    w.PutVecF64(e.fattrs);
    w.PutI64(e.regrid);
    w.PutVecI32(e.drops);
    w.PutI64(e.bytes);
    w.PutU8(e.payload.has_value() ? 1u : 0u);
    if (e.payload.has_value()) {
      auto st = WriteArray(w, *e.payload);
      if (!st.ok()) return st;
    }
    w.PutU32(static_cast<uint32_t>(e.regions.size()));
    for (const auto& reg : e.regions) {
      if (!reg) {
        return absl::InvalidArgumentError(
            "metal_lowercache: null region in SerializableEntry");
      }
      auto st = WriteProgram(w, *reg, depth + 1);
      if (!st.ok()) return st;
    }
  }
  return absl::OkStatus();
}

absl::StatusOr<SerializableProgram> ReadProgram(Reader& r, uint32_t depth) {
  if (depth > kMaxRecursionDepth) {
    return absl::InvalidArgumentError(
        "metal_lowercache: region nesting exceeds depth limit");
  }
  SerializableProgram prog;
  auto nslots = r.ReadI32();
  if (!nslots.ok()) return nslots.status();
  auto nargs = r.ReadI32();
  if (!nargs.ok()) return nargs.status();
  if (*nslots < 0 || *nargs < 0 || *nargs > *nslots) {
    return absl::InvalidArgumentError(
        "metal_lowercache: invalid program slot/arg counts");
  }
  prog.num_slots = *nslots;
  prog.num_args = *nargs;

  auto outs = r.ReadVecI32();
  if (!outs.ok()) return outs.status();
  prog.outputs = std::move(*outs);
  auto copies = r.ReadVecI32();
  if (!copies.ok()) return copies.status();
  prog.copies = std::move(*copies);
  auto compile = r.ReadU8();
  if (!compile.ok()) return compile.status();
  if (*compile > 1u) {
    return absl::InvalidArgumentError("metal_lowercache: invalid compile flag");
  }
  prog.compile = (*compile != 0);
  auto anchors = r.ReadVecI32();
  if (!anchors.ok()) return anchors.status();
  prog.anchors = std::move(*anchors);
  auto max_repeat = r.ReadI64();
  if (!max_repeat.ok()) return max_repeat.status();
  prog.max_repeat = *max_repeat;

  auto nops = r.ReadU32();
  if (!nops.ok()) return nops.status();
  if (*nops > kMaxVecElems) {
    return absl::InvalidArgumentError("metal_lowercache: too many tape ops");
  }
  prog.ops.reserve(*nops);
  for (int32_t s : prog.outputs) {
    if (s < 0 || s >= prog.num_slots) {
      return absl::InvalidArgumentError(
          "metal_lowercache: program output slot out of range");
    }
  }
  for (uint32_t i = 0; i < *nops; ++i) {
    SerializableEntry e;
    auto op = r.ReadI32();
    if (!op.ok()) return op.status();
    if (*op == kHostCall) {
      return absl::UnimplementedError(
          "metal_lowercache: kHostCall is not serializable");
    }
    if (*op == kMslScan) {
      return absl::UnimplementedError(
          "metal_lowercache: kMslScan is not serializable");
    }
    e.op = *op;
    auto ins = r.ReadVecI32();
    if (!ins.ok()) return ins.status();
    e.ins = std::move(*ins);
    auto eouts = r.ReadVecI32();
    if (!eouts.ok()) return eouts.status();
    e.outs = std::move(*eouts);
    auto attrs = r.ReadVecI64();
    if (!attrs.ok()) return attrs.status();
    e.attrs = std::move(*attrs);
    auto fattrs = r.ReadVecF64();
    if (!fattrs.ok()) return fattrs.status();
    e.fattrs = std::move(*fattrs);
    auto regrid = r.ReadI64();
    if (!regrid.ok()) return regrid.status();
    e.regrid = *regrid;
    auto drops = r.ReadVecI32();
    if (!drops.ok()) return drops.status();
    e.drops = std::move(*drops);
    auto bytes = r.ReadI64();
    if (!bytes.ok()) return bytes.status();
    e.bytes = *bytes;
    auto has_payload = r.ReadU8();
    if (!has_payload.ok()) return has_payload.status();
    if (*has_payload > 1u) {
      return absl::InvalidArgumentError(
          "metal_lowercache: invalid payload flag");
    }
    if (*has_payload != 0) {
      auto arr = ReadArray(r);
      if (!arr.ok()) return arr.status();
      e.payload = std::move(*arr);
    }
    auto nregs = r.ReadU32();
    if (!nregs.ok()) return nregs.status();
    if (*nregs > kMaxVecElems) {
      return absl::InvalidArgumentError("metal_lowercache: too many regions");
    }
    e.regions.reserve(*nregs);
    for (uint32_t j = 0; j < *nregs; ++j) {
      auto reg = ReadProgram(r, depth + 1);
      if (!reg.ok()) return reg.status();
      e.regions.push_back(
          std::make_shared<SerializableProgram>(std::move(*reg)));
    }
    auto inv = ValidateEntryInvariants(e, prog.num_slots);
    if (!inv.ok()) return inv;
    prog.ops.push_back(std::move(e));
  }
  return prog;
}

std::vector<int> ToIntVec(const std::vector<int32_t>& v) {
  return std::vector<int>(v.begin(), v.end());
}

absl::StatusOr<std::shared_ptr<Program>> BuildProgramRec(
    const SerializableProgram& sp) {
  if (sp.num_slots < 0 || sp.num_args < 0 || sp.num_args > sp.num_slots) {
    return absl::InvalidArgumentError(
        "metal_lowercache: invalid program slot/arg counts");
  }
  for (int32_t s : sp.outputs) {
    if (s < 0 || s >= sp.num_slots) {
      return absl::InvalidArgumentError(
          "metal_lowercache: program output slot out of range");
    }
  }
  auto prog = std::make_shared<Program>(sp.num_slots, sp.num_args);
  for (const SerializableEntry& e : sp.ops) {
    auto inv = ValidateEntryInvariants(e, sp.num_slots);
    if (!inv.ok()) return inv;
    std::vector<std::shared_ptr<Program>> regs;
    regs.reserve(e.regions.size());
    for (const auto& r : e.regions) {
      if (!r) {
        return absl::InvalidArgumentError("metal_lowercache: null region");
      }
      auto built = BuildProgramRec(*r);
      if (!built.ok()) return built.status();
      regs.push_back(std::move(*built));
    }
    prog->add(e.op, ToIntVec(e.ins), ToIntVec(e.outs), e.attrs, e.payload,
              ToIntVec(e.drops), std::move(regs), e.bytes, e.fattrs,
              /*msl=*/nullptr, /*host=*/nullptr, e.regrid);
  }
  prog->set_outputs(ToIntVec(sp.outputs), ToIntVec(sp.copies));
  prog->set_compile(sp.compile, ToIntVec(sp.anchors), sp.max_repeat);
  return prog;
}

}  // namespace

uint64_t ComputeLowerCacheAbiTag(uint64_t caps_v2) {
  std::string sig;
  sig.reserve(4096);
  absl::StrAppend(&sig, "mjlc_v", kLowerCacheFormatVersion, "|caps=", caps_v2,
                  "|ptr=", sizeof(void*), "|ops=");
  for (const auto& kv : opcodes()) {
    absl::StrAppend(&sig, kv.first, "=", kv.second, ",");
  }
  absl::StrAppend(&sig, "|dtypes=");
  for (const auto& kv : dtype_codes()) {
    absl::StrAppend(&sig, kv.first, "=", kv.second, ",");
  }
  return tsl::Fingerprint64(sig);
}

absl::StatusOr<std::string> SerializeTapeProgram(
    const SerializableProgram& prog, uint64_t caps_v2) {
  Writer w;
  w.PutU32(kTapeOnlyMagic);
  w.PutU32(kLowerCacheFormatVersion);
  w.PutU64(ComputeLowerCacheAbiTag(caps_v2));
  auto st = WriteProgram(w, prog, 0);
  if (!st.ok()) return st;
  w.FinalizeWithSha256();
  return w.Take();
}

absl::StatusOr<SerializableProgram> DeserializeTapeProgram(
    absl::string_view serialized, uint64_t expected_caps_v2) {
  auto body = VerifyAndStripSha256(serialized);
  if (!body.ok()) return body.status();
  Reader r(*body);
  auto magic = r.ReadU32();
  if (!magic.ok()) return magic.status();
  if (*magic != kTapeOnlyMagic) {
    return absl::InvalidArgumentError("metal_lowercache: bad tape magic");
  }
  auto ver = r.ReadU32();
  if (!ver.ok()) return ver.status();
  if (*ver != kLowerCacheFormatVersion) {
    return absl::InvalidArgumentError(
        "metal_lowercache: unsupported tape format version");
  }
  auto abi = r.ReadU64();
  if (!abi.ok()) return abi.status();
  if (*abi != ComputeLowerCacheAbiTag(expected_caps_v2)) {
    return absl::InvalidArgumentError(
        "metal_lowercache: tape ABI fingerprint mismatch");
  }
  auto prog = ReadProgram(r, 0);
  if (!prog.ok()) return prog.status();
  auto end = r.ExpectEnd();
  if (!end.ok()) return end;
  return prog;
}

absl::StatusOr<std::shared_ptr<Program>> BuildProgramFromSerializable(
    const SerializableProgram& prog) {
  return BuildProgramRec(prog);
}

namespace {

absl::StatusOr<SerializableProgram> SnapshotProgramRec(
    const Program& prog, uint32_t depth, uint64_t* total_const_bytes) {
  if (depth > kMaxRecursionDepth) {
    return absl::UnimplementedError(
        "metal_lowercache: program region nesting exceeds limit");
  }
  SerializableProgram sp;
  sp.num_slots = static_cast<int32_t>(prog.num_slots());
  sp.num_args = static_cast<int32_t>(prog.num_args());
  const auto& ops = prog.ops();
  sp.ops.reserve(ops.size());
  for (const Entry& e : ops) {
    if (e.op == kHostCall || e.host != nullptr) {
      return absl::UnimplementedError(
          "metal_lowercache: cannot snapshot program with kHostCall/HostFn");
    }
    if (e.op == kMslScan || e.msl != nullptr) {
      return absl::UnimplementedError(
          "metal_lowercache: cannot snapshot program with kMslScan/MslPlan");
    }
    if (e.payload.has_value()) {
      const mx::array& arr = *e.payload;
      const auto& shp = arr.shape();
      std::vector<int64_t> dims64(shp.begin(), shp.end());
      uint64_t logical_bytes = 0;
      auto sz_st = ValidateCheckedShapeBytes(
          dims64, static_cast<uint64_t>(arr.dtype().size()), kMaxPayloadBytes,
          nullptr, &logical_bytes);
      if (!sz_st.ok()) {
        return absl::UnimplementedError(absl::StrCat(
            "metal_lowercache: mode1 constant rejected: ", sz_st.message()));
      }
      if (logical_bytes > kMaxMode1BroadcastConstBytes &&
          IsExpandedBroadcastArray(arr)) {
        return absl::UnimplementedError(
            "metal_lowercache: mode1 expanded broadcast/splat constant > 4 MiB "
            "declined");
      }
      if (logical_bytes > kMaxMode1TotalConstBytes ||
          *total_const_bytes > kMaxMode1TotalConstBytes - logical_bytes) {
        return absl::UnimplementedError(
            "metal_lowercache: mode1 aggregate constants exceed 64 MiB cap");
      }
      *total_const_bytes += logical_bytes;
    }
    SerializableEntry se;
    se.op = static_cast<int32_t>(e.op);
    se.ins.assign(e.ins.begin(), e.ins.end());
    se.outs.assign(e.outs.begin(), e.outs.end());
    se.attrs = e.attrs;
    se.fattrs = e.fattrs;
    se.payload = e.payload;
    se.regrid = e.regrid;
    se.drops.assign(e.drops.begin(), e.drops.end());
    se.bytes = e.bytes;
    se.has_msl = false;
    se.has_host = false;
    se.regions.reserve(e.regions.size());
    for (const auto& reg : e.regions) {
      if (!reg) {
        return absl::InvalidArgumentError(
            "metal_lowercache: null region while snapshotting program");
      }
      auto sub = SnapshotProgramRec(*reg, depth + 1, total_const_bytes);
      if (!sub.ok()) return sub.status();
      se.regions.push_back(std::make_shared<SerializableProgram>(std::move(*sub)));
    }
    auto inv = ValidateEntryInvariants(se, sp.num_slots);
    if (!inv.ok()) return inv;
    sp.ops.push_back(std::move(se));
  }
  const auto& outs = prog.outputs();
  sp.outputs.assign(outs.begin(), outs.end());
  const auto& copies = prog.copies();
  sp.copies.assign(copies.begin(), copies.end());
  sp.compile = prog.compile_enabled();
  const auto& anchors = prog.anchors();
  sp.anchors.assign(anchors.begin(), anchors.end());
  sp.max_repeat = prog.max_repeat();
  return sp;
}

}  // namespace

absl::StatusOr<SerializableProgram> SnapshotProgramToSerializable(
    const Program& prog) {
  uint64_t total_const_bytes = 0;
  return SnapshotProgramRec(prog, 0, &total_const_bytes);
}

namespace {

std::mutex g_hydrated_tape_mu;
std::unordered_map<const Program*, std::weak_ptr<const Program>>
    g_hydrated_mode1_tapes;

using StablehloValidatorFn = absl::Status (*)(absl::string_view);
std::mutex g_validator_mu;
StablehloValidatorFn g_stablehlo_validator = nullptr;

void PruneHydratedMode1Locked() {
  for (auto it = g_hydrated_mode1_tapes.begin();
       it != g_hydrated_mode1_tapes.end();) {
    if (it->second.expired()) {
      it = g_hydrated_mode1_tapes.erase(it);
    } else {
      ++it;
    }
  }
}

bool LowerCacheTraceEnabled() {
  const char* v = std::getenv("METALJAX_LOWERCACHE_TRACE");
  return v != nullptr && std::strcmp(v, "1") == 0;
}

bool TapeEntryCompleteForDirectHydration(const SerializableEntry& e,
                                         int32_t num_slots) {
  if (e.has_host || e.has_msl || e.op == kHostCall || e.op == kMslScan) {
    return false;
  }
  if (!ValidateEntryInvariants(e, num_slots).ok()) {
    return false;
  }
  for (const auto& reg : e.regions) {
    if (!reg || reg->num_slots < 0 || reg->num_args < 0 ||
        reg->num_args > reg->num_slots) {
      return false;
    }
    for (const SerializableEntry& sub : reg->ops) {
      if (!TapeEntryCompleteForDirectHydration(sub, reg->num_slots)) {
        return false;
      }
    }
  }
  return true;
}

bool TapeCanHydrateDirectly(const SerializableProgram& sp) {
  if (sp.num_slots < 0 || sp.num_args < 0 || sp.num_args > sp.num_slots) {
    return false;
  }
  for (const SerializableEntry& e : sp.ops) {
    if (!TapeEntryCompleteForDirectHydration(e, sp.num_slots)) return false;
  }
  return true;
}

}  // namespace

void RegisterStablehloValidatorForLowerCache(StablehloValidatorFn fn) {
  std::lock_guard<std::mutex> lock(g_validator_mu);
  g_stablehlo_validator = fn;
}

// Weak-pointer-keyed registry linking a fused Mode-1 tape hydrated by
// LoadSerializedExecutableImpl() to MetalLoadedExecutable's constructor without
// modifying frozen metal_executable.h / metal_lowering.h / program.h headers.
// Comparing weak_ptr::lock() prevents raw-pointer address-reuse false hits.
void RegisterHydratedMode1Tape(const std::shared_ptr<const Program>& prog) {
  if (!prog) return;
  std::lock_guard<std::mutex> lock(g_hydrated_tape_mu);
  PruneHydratedMode1Locked();
  g_hydrated_mode1_tapes[prog.get()] = prog;
}

bool ConsumeHydratedMode1Tape(const std::shared_ptr<const Program>& prog) {
  if (!prog) return false;
  std::lock_guard<std::mutex> lock(g_hydrated_tape_mu);
  auto it = g_hydrated_mode1_tapes.find(prog.get());
  if (it == g_hydrated_mode1_tapes.end()) return false;
  auto locked = it->second.lock();
  g_hydrated_mode1_tapes.erase(it);
  return locked != nullptr && locked.get() == prog.get();
}

namespace {

absl::StatusOr<std::string> SerializeMetalExecutableImplCore(
    const LoweredProgram& lowered,
    absl::string_view name,
    uint64_t caps_v2,
    const SerializableProgram* optional_tape,
    bool tape_is_fused,
    bool allow_mode2_host_linalg) {
  if (!lowered.packs.empty() || !lowered.pack_args.empty()) {
    return absl::UnimplementedError(
        "metal_lowercache: cannot serialize executable with process-local "
        "packed weight buffers");
  }
  if (allow_mode2_host_linalg &&
      (optional_tape != nullptr || lowered.stablehlo.empty())) {
    return absl::UnimplementedError(
        "metal_lowercache: HostLinalg kHostCall is only serializable in "
        "Mode-2 StableHLO form");
  }
  // ALWAYS inspect lowered.program recursively (even on Mode 2 StableHLO
  // bridge) so kMslScan, unsupported opcodes, and unverified kHostCall/HostFn
  // are refused. Callers may set allow_mode2_host_linalg only after verifying
  // the StableHLO module contains deterministic HostLinalg targets and zero
  // metaljax_callback ops.
  auto prog_st =
      ValidateProgramRef(lowered.program.get(), allow_mode2_host_linalg);
  if (!prog_st.ok()) return prog_st;
  const bool has_tape = (optional_tape != nullptr);
  const bool has_hlo = !lowered.stablehlo.empty();
  if (!has_tape && !has_hlo) {
    return absl::UnimplementedError(
        "metal_lowercache: executable has neither serializable tape nor "
        "StableHLO bytecode");
  }

  uint32_t flags = 0;
  if (has_tape) flags |= kFlagHasTape;
  if (has_tape && tape_is_fused) flags |= kFlagTapeIsFused;
  if (has_hlo) flags |= kFlagHasStablehlo;
  if (lowered.compiled) flags |= kFlagCompiled;

  Writer w;
  w.PutU32(kLowerCacheMagic);
  w.PutU32(kLowerCacheFormatVersion);
  w.PutU64(ComputeLowerCacheAbiTag(caps_v2));
  w.PutU32(flags);
  w.PutString(name);

  w.PutU32(static_cast<uint32_t>(lowered.parameters.size()));
  for (const ValueSpec& spec : lowered.parameters) {
    auto st = WriteValueSpec(w, spec);
    if (!st.ok()) return st;
  }
  w.PutU32(static_cast<uint32_t>(lowered.results.size()));
  for (const ValueSpec& spec : lowered.results) {
    auto st = WriteValueSpec(w, spec);
    if (!st.ok()) return st;
  }

  w.PutVecI32FromInt(lowered.donated_parameters);
  w.PutU32(static_cast<uint32_t>(lowered.donated_output_aliases.size()));
  for (const auto& alias : lowered.donated_output_aliases) {
    w.PutI32(static_cast<int32_t>(alias.first));
    w.PutVecI32FromInt(alias.second);
  }

  w.PutI64(lowered.num_entries);
  w.PutI64(lowered.num_copies);
  w.PutI64(lowered.num_qmm);
  w.PutI64(lowered.num_moe);
  w.PutI64(lowered.num_sdpa);
  w.PutI64(lowered.num_ragged);
  w.PutI64(lowered.num_ragged_decode);
  w.PutI64(lowered.num_stacked);
  w.PutI64(lowered.num_stacked_pack);
  w.PutI64(lowered.num_gdn);
  w.PutI64(lowered.num_rope);
  w.PutI64(lowered.num_proj);

  if (has_tape) {
    auto st = WriteProgram(w, *optional_tape, 0);
    if (!st.ok()) return st;
  }
  if (has_hlo) {
    w.PutString(lowered.stablehlo);
  }

  w.FinalizeWithSha256();
  return w.Take();
}

}  // namespace

absl::StatusOr<std::string> SerializeMetalExecutableImpl(
    const LoweredProgram& lowered,
    absl::string_view name,
    uint64_t caps_v2,
    const SerializableProgram* optional_tape) {
  return SerializeMetalExecutableImplCore(
      lowered, name, caps_v2, optional_tape, /*tape_is_fused=*/false,
      /*allow_mode2_host_linalg=*/false);
}

// Mode-1 serializer for an already-fused SerializableProgram produced by
// LowerModuleFused (sets kFlagHasTape | kFlagTapeIsFused so cache loads may
// safely bypass LowerModuleFused).
absl::StatusOr<std::string> SerializeMetalExecutableMode1Fused(
    const LoweredProgram& lowered,
    absl::string_view name,
    uint64_t caps_v2,
    const SerializableProgram& fused_tape) {
  return SerializeMetalExecutableImplCore(
      lowered, name, caps_v2, &fused_tape, /*tape_is_fused=*/true,
      /*allow_mode2_host_linalg=*/false);
}

// Internal Mode-2 serializer used by SerializeMetalExecutableFromLowered after
// verifying via StableHLO walk that all host calls are deterministic HostLinalg
// targets (never metaljax_callback Python callbacks).
absl::StatusOr<std::string> SerializeMetalExecutableMode2AllowHostLinalg(
    const LoweredProgram& lowered,
    absl::string_view name,
    uint64_t caps_v2) {
  return SerializeMetalExecutableImplCore(
      lowered, name, caps_v2, /*optional_tape=*/nullptr,
      /*tape_is_fused=*/false, /*allow_mode2_host_linalg=*/true);
}

namespace {

absl::StatusOr<DeserializedLoweredCache> DeserializeMetalExecutableCore(
    absl::string_view serialized,
    uint64_t expected_caps_v2,
    bool* out_tape_is_fused) {
  auto body = VerifyAndStripSha256(serialized);
  if (!body.ok()) return body.status();
  Reader r(*body);

  auto magic = r.ReadU32();
  if (!magic.ok()) return magic.status();
  if (*magic != kLowerCacheMagic) {
    return absl::InvalidArgumentError("metal_lowercache: bad MJLC magic");
  }
  auto ver = r.ReadU32();
  if (!ver.ok()) return ver.status();
  if (*ver != kLowerCacheFormatVersion) {
    return absl::InvalidArgumentError(
        "metal_lowercache: unsupported MJLC format version");
  }
  auto abi = r.ReadU64();
  if (!abi.ok()) return abi.status();
  if (*abi != ComputeLowerCacheAbiTag(expected_caps_v2)) {
    return absl::InvalidArgumentError(
        "metal_lowercache: MJLC ABI fingerprint mismatch");
  }
  auto flags = r.ReadU32();
  if (!flags.ok()) return flags.status();
  constexpr uint32_t kKnownFlags =
      kFlagHasTape | kFlagHasStablehlo | kFlagCompiled | kFlagTapeIsFused;
  if ((*flags & ~kKnownFlags) != 0) {
    return absl::InvalidArgumentError("metal_lowercache: unknown header flags");
  }
  const bool has_tape = (*flags & kFlagHasTape) != 0;
  const bool has_hlo = (*flags & kFlagHasStablehlo) != 0;
  const bool tape_is_fused = (*flags & kFlagTapeIsFused) != 0;
  if (tape_is_fused && !has_tape) {
    return absl::InvalidArgumentError(
        "metal_lowercache: kFlagTapeIsFused requires kFlagHasTape");
  }
  if (!has_tape && !has_hlo) {
    return absl::InvalidArgumentError(
        "metal_lowercache: MJLC carries neither tape nor StableHLO bytecode");
  }
  if (out_tape_is_fused) *out_tape_is_fused = tape_is_fused;

  DeserializedLoweredCache out;
  out.has_tape = has_tape;
  out.has_stablehlo = has_hlo;
  out.lowered.compiled = (*flags & kFlagCompiled) != 0;

  auto name = r.ReadString();
  if (!name.ok()) return name.status();
  out.name = std::move(*name);

  auto nparams = r.ReadU32();
  if (!nparams.ok()) return nparams.status();
  if (*nparams > kMaxVecElems) {
    return absl::InvalidArgumentError("metal_lowercache: too many parameters");
  }
  out.lowered.parameters.reserve(*nparams);
  for (uint32_t i = 0; i < *nparams; ++i) {
    auto spec = ReadValueSpec(r);
    if (!spec.ok()) return spec.status();
    out.lowered.parameters.push_back(std::move(*spec));
  }

  auto nresults = r.ReadU32();
  if (!nresults.ok()) return nresults.status();
  if (*nresults > kMaxVecElems) {
    return absl::InvalidArgumentError("metal_lowercache: too many results");
  }
  out.lowered.results.reserve(*nresults);
  for (uint32_t i = 0; i < *nresults; ++i) {
    auto spec = ReadValueSpec(r);
    if (!spec.ok()) return spec.status();
    out.lowered.results.push_back(std::move(*spec));
  }

  auto donated = r.ReadVecInt();
  if (!donated.ok()) return donated.status();
  out.lowered.donated_parameters = std::move(*donated);

  auto naliases = r.ReadU32();
  if (!naliases.ok()) return naliases.status();
  if (*naliases > kMaxVecElems) {
    return absl::InvalidArgumentError("metal_lowercache: too many aliases");
  }
  out.lowered.donated_output_aliases.reserve(*naliases);
  for (uint32_t i = 0; i < *naliases; ++i) {
    auto first = r.ReadI32();
    if (!first.ok()) return first.status();
    auto second = r.ReadVecInt();
    if (!second.ok()) return second.status();
    out.lowered.donated_output_aliases.emplace_back(static_cast<int>(*first),
                                                    std::move(*second));
  }

  auto read_i64 = [&](int64_t& dst) -> absl::Status {
    auto v = r.ReadI64();
    if (!v.ok()) return v.status();
    dst = *v;
    return absl::OkStatus();
  };
  for (int64_t* field : {
           &out.lowered.num_entries,
           &out.lowered.num_copies,
           &out.lowered.num_qmm,
           &out.lowered.num_moe,
           &out.lowered.num_sdpa,
           &out.lowered.num_ragged,
           &out.lowered.num_ragged_decode,
           &out.lowered.num_stacked,
           &out.lowered.num_stacked_pack,
           &out.lowered.num_gdn,
           &out.lowered.num_rope,
           &out.lowered.num_proj,
       }) {
    auto st = read_i64(*field);
    if (!st.ok()) return st;
  }

  if (has_tape) {
    auto tape = ReadProgram(r, 0);
    if (!tape.ok()) return tape.status();
    out.tape = std::move(*tape);
  }
  if (has_hlo) {
    auto hlo = r.ReadString();
    if (!hlo.ok()) return hlo.status();
    out.lowered.stablehlo = std::move(*hlo);
  }

  auto end = r.ExpectEnd();
  if (!end.ok()) return end;
  return out;
}

}  // namespace

absl::StatusOr<DeserializedLoweredCache> DeserializeMetalExecutableImpl(
    absl::string_view serialized, uint64_t expected_caps_v2) {
  return DeserializeMetalExecutableCore(serialized, expected_caps_v2, nullptr);
}

absl::StatusOr<DeserializedLoweredCache> LoadSerializedExecutableImpl(
    absl::string_view serialized,
    uint64_t expected_caps_v2,
    const RebuildFromStablehloFn& rebuild_from_stablehlo) {
  bool tape_is_fused = false;
  auto parsed = DeserializeMetalExecutableCore(serialized, expected_caps_v2,
                                               &tape_is_fused);
  if (!parsed.ok()) return parsed.status();
  if (parsed->has_tape && parsed->tape.has_value()) {
    if (!tape_is_fused) {
      if (!parsed->has_stablehlo || parsed->lowered.stablehlo.empty()) {
        return absl::UnimplementedError(
            "metal_lowercache: Mode-1 tape lacks kFlagTapeIsFused and no "
            "StableHLO payload is present");
      }
      if (LowerCacheTraceEnabled()) {
        std::fprintf(stderr,
                     "[metal-lowercache] mode1_unfused_fallback_to_hlo name=%s\n",
                     parsed->name.c_str());
        std::fflush(stderr);
      }
    } else {
      auto prog = BuildProgramFromSerializable(*parsed->tape);
      const bool signature_matches =
          static_cast<size_t>(parsed->tape->num_args) ==
              parsed->lowered.parameters.size() &&
          parsed->tape->outputs.size() == parsed->lowered.results.size();
      const bool tape_usable =
          prog.ok() && signature_matches && parsed->lowered.packs.empty() &&
          parsed->lowered.pack_args.empty() && !(*prog)->has_host() &&
          TapeCanHydrateDirectly(*parsed->tape);
      if (tape_usable) {
        parsed->lowered.program = std::move(*prog);
        RegisterHydratedMode1Tape(parsed->lowered.program);
        if (LowerCacheTraceEnabled()) {
          std::fprintf(stderr,
                       "[metal-lowercache] mode1_hydrate name=%s has_hlo=%d\n",
                       parsed->name.c_str(), parsed->has_stablehlo ? 1 : 0);
          std::fflush(stderr);
        }
        return parsed;
      }
      if (!parsed->has_stablehlo || parsed->lowered.stablehlo.empty()) {
        if (!prog.ok()) return prog.status();
        if (!signature_matches) {
          return absl::InvalidArgumentError(
              "metal_lowercache: Mode-1 tape signature does not match header "
              "ValueSpecs");
        }
        return absl::UnimplementedError(
            "metal_lowercache: Mode-1 tape is incomplete for direct hydration "
            "and no StableHLO payload is present");
      }
      if (LowerCacheTraceEnabled()) {
        std::fprintf(stderr,
                     "[metal-lowercache] mode1_fallback_to_hlo name=%s\n",
                     parsed->name.c_str());
        std::fflush(stderr);
      }
    }
  }
  if (parsed->has_stablehlo && !parsed->lowered.stablehlo.empty()) {
    // Enforce the shared fail-closed custom_call/HostLinalg validator before
    // any StableHLO fallback lowering (even for custom test callbacks).
    StablehloValidatorFn validator = nullptr;
    {
      std::lock_guard<std::mutex> lock(g_validator_mu);
      validator = g_stablehlo_validator;
    }
    if (validator != nullptr) {
      auto vst = validator(parsed->lowered.stablehlo);
      if (!vst.ok()) return vst;
    }
    if (!rebuild_from_stablehlo) {
      return absl::UnimplementedError(
          "metal_lowercache: StableHLO fallback requires a rebuild callback");
    }
    auto rebuilt = rebuild_from_stablehlo(parsed->lowered.stablehlo);
    if (!rebuilt.ok()) return rebuilt.status();
    rebuilt->stablehlo = std::move(parsed->lowered.stablehlo);
    parsed->lowered = std::move(*rebuilt);
    return parsed;
  }
  return absl::InvalidArgumentError(
      "metal_lowercache: deserialized entry contains no runnable program");
}

}  // namespace metaljax

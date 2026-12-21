// Fused Evoformer post-op Metal kernels:
//   1. FusedDropResAdd (fwd/bwd) with inline Threefry2x32-20 (16x-tiled mask
//      reuse along broadcast axis for bcast_mode 1/2 -> ~94% fewer PRNG rounds).
//   2. FusedGateDropResAdd (fwd/bwd) fusing TriMul/TriAttn sigmoid gate +
//      optional biases + inline Threefry2x32-20 dropout + residual add.
//   3. FusedResLn (fwd/bwd) fusing residual add + Haiku two-pass FP32 LayerNorm
//      in a single register pass for C <= 512 (no intermediate stats buffer).
//   4. HaikuLnQuantI8 (fwd) fusing Haiku two-pass FP32 LayerNorm + symmetric
//      per-row INT8 quantization with nonfinite detection (row_scale=NAN,
//      invalid_flag[0]=1 via deterministic reduction, zero atomics / memsets).
//
// Notes:
//   - MLX fast::metal_kernel promotes *input* buffers with size() < 8 to the
//     `constant` address space. Tiny shapes (M < 4 || C < 8) route to exact
//     pure-MLX fallbacks (using Threefry2x32 for bit-exact dropout). For the
//     Metal fast path, rng_key and scalar parameter buffers (drop_arr, eps_arr)
//     are never cast to `const device*` so size() < 8 works safely.
//   - All activation/param fast paths support bf16 and f32 with vectorized
//     bf16x2/float2 (C==64) and bf16x4/float4 (C%4==0) accesses and scalar
//     fallbacks when C%4!=0.
#include "evo_post_op.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "mlx/fast.h"
#include "threefry.h"

namespace metaljax {
namespace {

namespace mx = mlx::core;

constexpr int kTgSize = 256;
constexpr int kBcastTile = 16;

// ============================================================================
// Common MSL headers
// ============================================================================

const std::string kEvoPostHeader = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

using bf16 = bfloat16_t;
using bf16x2 = vec<bf16, 2>;
using bf16x4 = vec<bf16, 4>;
using i8x2 = vec<int8_t, 2>;
using i8x4 = vec<int8_t, 4>;

inline float2 load_f2(const device bf16* p) {
  bf16x2 v = *(const device bf16x2*)p;
  return float2(float(v[0]), float(v[1]));
}
inline float2 load_f2(const device float* p) {
  return *(const device float2*)p;
}
inline float4 load_f4(const device bf16* p) {
  bf16x4 v = *(const device bf16x4*)p;
  return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}
inline float4 load_f4(const device float* p) {
  return *(const device float4*)p;
}
inline void store_v2(device bf16* p, float2 v) {
  *(device bf16x2*)p = bf16x2(bf16(v[0]), bf16(v[1]));
}
inline void store_v2(device float* p, float2 v) {
  *(device float2*)p = v;
}
inline void store_v4(device bf16* p, float4 v) {
  *(device bf16x4*)p = bf16x4(bf16(v[0]), bf16(v[1]), bf16(v[2]), bf16(v[3]));
}
inline void store_v4(device float* p, float4 v) {
  *(device float4*)p = v;
}
inline float2 store_round_v2(device bf16* p, float2 v) {
  bf16x2 q = bf16x2(bf16(v[0]), bf16(v[1]));
  *(device bf16x2*)p = q;
  return float2(float(q[0]), float(q[1]));
}
inline float2 store_round_v2(device float* p, float2 v) {
  *(device float2*)p = v;
  return v;
}
inline float4 store_round_v4(device bf16* p, float4 v) {
  bf16x4 q = bf16x4(bf16(v[0]), bf16(v[1]), bf16(v[2]), bf16(v[3]));
  *(device bf16x4*)p = q;
  return float4(float(q[0]), float(q[1]), float(q[2]), float(q[3]));
}
inline float4 store_round_v4(device float* p, float4 v) {
  *(device float4*)p = v;
  return v;
}

inline uint rotl32(uint x, uint d) {
  return (x << d) | (x >> (32u - d));
}
inline void tf_round(thread uint& x0, thread uint& x1, uint rot) {
  x0 += x1;
  x1 = rotl32(x1, rot) ^ x0;
}
inline uint threefry2x32_20_r0(uint k0, uint k1, uint c0, uint c1) {
  const uint ks2 = k0 ^ k1 ^ 0x1BD11BDAu;
  uint a = c0 + k0;
  uint b = c1 + k1;

  tf_round(a, b, 13u); tf_round(a, b, 15u); tf_round(a, b, 26u); tf_round(a, b, 6u);
  a += k1; b += ks2 + 1u;

  tf_round(a, b, 17u); tf_round(a, b, 29u); tf_round(a, b, 16u); tf_round(a, b, 24u);
  a += ks2; b += k0 + 2u;

  tf_round(a, b, 13u); tf_round(a, b, 15u); tf_round(a, b, 26u); tf_round(a, b, 6u);
  a += k0; b += k1 + 3u;

  tf_round(a, b, 17u); tf_round(a, b, 29u); tf_round(a, b, 16u); tf_round(a, b, 24u);
  a += k1; b += ks2 + 4u;

  tf_round(a, b, 13u); tf_round(a, b, 15u); tf_round(a, b, 26u); tf_round(a, b, 6u);
  a += ks2; b += k0 + 5u;

  return a;
}

inline float drop_scale_1(uint k0, uint k1, ulong ctr, float drop_rate, float inv_keep) {
  const uint r0 = threefry2x32_20_r0(k0, k1, uint(ctr), uint(ctr >> 32));
  const float u = float(r0 >> 8) * (1.0f / 16777216.0f);
  return (u >= drop_rate) ? inv_keep : 0.0f;
}

inline float2 drop_scale_2(uint k0, uint k1, ulong ctr_base, float drop_rate, float inv_keep) {
  return float2(
      drop_scale_1(k0, k1, ctr_base + 0ul, drop_rate, inv_keep),
      drop_scale_1(k0, k1, ctr_base + 1ul, drop_rate, inv_keep));
}

inline float4 drop_scale_4(uint k0, uint k1, ulong ctr_base, float drop_rate, float inv_keep) {
  return float4(
      drop_scale_1(k0, k1, ctr_base + 0ul, drop_rate, inv_keep),
      drop_scale_1(k0, k1, ctr_base + 1ul, drop_rate, inv_keep),
      drop_scale_1(k0, k1, ctr_base + 2ul, drop_rate, inv_keep),
      drop_scale_1(k0, k1, ctr_base + 3ul, drop_rate, inv_keep));
}

inline float sigmoid_f32(float z) {
  if (z >= 0.0f) {
    return 1.0f / (1.0f + exp(-z));
  }
  float e = exp(z);
  return e / (1.0f + e);
}
inline float2 sigmoid_f2(float2 z) {
  return float2(sigmoid_f32(z[0]), sigmoid_f32(z[1]));
}
inline float4 sigmoid_f4(float4 z) {
  return float4(sigmoid_f32(z[0]), sigmoid_f32(z[1]),
                sigmoid_f32(z[2]), sigmoid_f32(z[3]));
}

inline bool bad_f4(float4 v) {
  return !(isfinite(v[0]) && isfinite(v[1]) && isfinite(v[2]) && isfinite(v[3]));
}
inline float amax_f4(float4 v) {
  return fmax(fmax(fabs(v[0]), fabs(v[1])), fmax(fabs(v[2]), fabs(v[3])));
}
inline float safe_inv_scale_checked(float amax, bool row_bad) {
  if (row_bad || !isfinite(amax) || !(amax > 0.0f)) return 0.0f;
  float inv_s = 127.0f / amax;
  return isfinite(inv_s) ? inv_s : 0.0f;
}
inline float safe_scale_checked(float amax, bool row_bad) {
  if (row_bad || !isfinite(amax)) return as_type<float>(0x7fc00000u);
  return (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
}
inline int8_t quant_i8_mul(float v, float inv_sc) {
  return int8_t(clamp(rint(v * inv_sc), -127.0f, 127.0f));
}
inline i8x4 quant_f4_mul(float4 v, float inv_sc) {
  return i8x4(quant_i8_mul(v[0], inv_sc), quant_i8_mul(v[1], inv_sc),
              quant_i8_mul(v[2], inv_sc), quant_i8_mul(v[3], inv_sc));
}
)MSL";

// ============================================================================
// Shape / dtype / validation helpers
// ============================================================================

struct DropDims {
  int64_t B = 1;
  int64_t N1 = 1;
  int64_t N2 = 1;
  int64_t C = 1;
  int64_t M = 1;
  mx::Shape orig_shape;
};

DropDims ParseDropDims(const mx::Shape& shape, int bcast_mode, const char* who) {
  if (shape.empty()) {
    throw std::invalid_argument(std::string(who) + ": input must have rank >= 1");
  }
  if (bcast_mode < 0 || bcast_mode > 2) {
    throw std::invalid_argument(std::string(who) + ": bcast_mode must be 0, 1, or 2");
  }
  if (bcast_mode != 0 && shape.size() < 3) {
    throw std::invalid_argument(std::string(who) + ": bcast_mode 1/2 requires rank >= 3");
  }
  DropDims d;
  d.orig_shape = shape;
  const size_t r = shape.size();
  d.C = shape[r - 1];
  d.N2 = (r >= 2) ? shape[r - 2] : 1;
  d.N1 = (r >= 3) ? shape[r - 3] : 1;
  d.B = 1;
  for (size_t i = 0; i + 3 < r; ++i) d.B *= shape[i];
  d.M = d.B * d.N1 * d.N2;
  if (d.B > std::numeric_limits<int>::max() ||
      d.N1 > std::numeric_limits<int>::max() ||
      d.N2 > std::numeric_limits<int>::max() ||
      d.C > std::numeric_limits<int>::max() ||
      d.M > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(std::string(who) + ": shape dimension exceeds int32");
  }
  return d;
}

void CheckSameShape(const mx::array& a, const mx::array& b, const char* who,
                    const char* label) {
  if (a.shape() != b.shape()) {
    throw std::invalid_argument(std::string(who) + ": " + label + " shape mismatch");
  }
}

void CheckFloatDtype(const mx::array& a, const char* who, const char* label) {
  if (a.dtype() != mx::bfloat16 && a.dtype() != mx::float32) {
    throw std::invalid_argument(std::string(who) + ": " + label +
                                " must be bfloat16 or float32");
  }
}

void ValidateDropRate(float drop_rate, const char* who) {
  if (std::isnan(drop_rate)) {
    throw std::invalid_argument(std::string(who) + ": drop_rate is NaN");
  }
}

mx::array AsContigAct(const mx::array& a, mx::Dtype target_dt) {
  return mx::contiguous(a.dtype() == target_dt ? a : mx::astype(a, target_dt));
}

mx::array AsContigParam(const mx::array& a, int C) {
  mx::Dtype dt = (a.dtype() == mx::bfloat16) ? mx::bfloat16 : mx::float32;
  return mx::reshape(
      mx::contiguous(a.dtype() == dt ? a : mx::astype(a, dt)), {C});
}

mx::array AsScalar1DF32(float v) {
  return mx::reshape(mx::array(v, mx::float32), {1});
}

mx::array PrepareScalar1DF32(const mx::array& a, const char* who,
                             const char* label) {
  if (a.dtype() != mx::float32) {
    throw std::invalid_argument(std::string(who) + ": " + label +
                                " must be float32");
  }
  if (a.size() != 1) {
    throw std::invalid_argument(std::string(who) + ": " + label +
                                " must have 1 element");
  }
  return mx::reshape(mx::contiguous(a), {1});
}

// Returns {rng_key_2d [K, 2] uint32, batched_key}
std::pair<mx::array, bool> PrepareRngKey(const mx::array& key_in, int64_t B,
                                         const char* who) {
  if (key_in.dtype() != mx::uint32) {
    throw std::invalid_argument(std::string(who) + ": rng_key must be uint32");
  }
  const size_t n = key_in.size();
  if (n == 2) {
    return {mx::reshape(mx::contiguous(key_in), {1, 2}), false};
  }
  if (B > 0 && n == static_cast<size_t>(B) * 2) {
    return {mx::reshape(mx::contiguous(key_in), {static_cast<int>(B), 2}),
            B > 1};
  }
  throw std::invalid_argument(
      std::string(who) + ": rng_key must have 2 or B*2 uint32 elements");
}

// Bit-exact MLX fallback for dropout scale [B, N1, N2, C] fp32 (tiny shapes).
// Evaluates dynamic drop_arr on-device via mx::where (no host sync).
mx::array ComputeDropScaleFallback(const DropDims& d, const mx::array& key_2d,
                                   bool batched_key, const mx::array& drop_arr,
                                   int bcast_mode) {
  const int B = static_cast<int>(d.B);
  const int N1 = static_cast<int>(d.N1);
  const int N2 = static_cast<int>(d.N2);
  const int C = static_cast<int>(d.C);
  const int mN1 = (bcast_mode == 2) ? 1 : N1;
  const int mN2 = (bcast_mode == 1) ? 1 : N2;
  const mx::Shape mask_shape{B, mN1, mN2, C};
  const int64_t local_n = static_cast<int64_t>(mN1) * mN2 * C;
  mx::array k0 = mx::slice(key_2d, {0, 0}, {batched_key ? B : 1, 1});
  mx::array k1 = mx::slice(key_2d, {0, 1}, {batched_key ? B : 1, 2});
  mx::array ctr0 = batched_key
      ? mx::broadcast_to(
            mx::reshape(mx::arange(static_cast<double>(local_n), mx::uint32),
                        {1, mN1, mN2, C}),
            mask_shape)
      : mx::reshape(mx::arange(static_cast<double>(B * local_n), mx::uint32),
                    mask_shape);
  mx::array ctr1 = mx::zeros(mask_shape, mx::uint32);
  if (batched_key) {
    k0 = mx::broadcast_to(mx::reshape(k0, {B, 1, 1, 1}), mask_shape);
    k1 = mx::broadcast_to(mx::reshape(k1, {B, 1, 1, 1}), mask_shape);
  } else {
    k0 = mx::broadcast_to(mx::reshape(k0, {1, 1, 1, 1}), mask_shape);
    k1 = mx::broadcast_to(mx::reshape(k1, {1, 1, 1, 1}), mask_shape);
  }
  mx::array r0 = Threefry2x32({k0, k1, ctr0, ctr1})[0];
  mx::array u = mx::multiply(
      mx::astype(mx::right_shift(r0, mx::array(8u, mx::uint32)), mx::float32),
      mx::array(1.0f / 16777216.0f, mx::float32));
  mx::array zero = mx::array(0.0f, mx::float32);
  mx::array one = mx::array(1.0f, mx::float32);
  mx::array dr = mx::reshape(drop_arr, {1, 1, 1, 1});
  mx::array denom = mx::subtract(one, dr);
  mx::array safe_denom = mx::where(mx::greater(denom, zero), denom, one);
  mx::array inv_keep = mx::divide(one, safe_denom);
  mx::array keep = mx::greater_equal(u, dr);
  mx::array sc = mx::where(keep, inv_keep, zero);
  sc = mx::where(mx::less_equal(dr, zero), one, sc);
  sc = mx::where(mx::greater_equal(dr, one), zero, sc);
  if (bcast_mode != 0) {
    sc = mx::broadcast_to(sc, {B, N1, N2, C});
  }
  return sc;
}

mx::array SigmoidFallbackF32(const mx::array& z) {
  mx::array one = mx::array(1.0f, mx::float32);
  mx::array zero = mx::array(0.0f, mx::float32);
  mx::array pos = mx::greater_equal(z, zero);
  mx::array en = mx::exp(mx::subtract(zero, z));
  mx::array ep = mx::exp(z);
  return mx::where(pos, mx::divide(one, mx::add(one, en)),
                   mx::divide(ep, mx::add(one, ep)));
}

int ComputeGrid1D(int64_t work, const char* who) {
  if (work <= 0) return 0;
  const int64_t grid = ((work + kTgSize - 1) / kTgSize) * kTgSize;
  if (grid > std::numeric_limits<int>::max()) {
    throw std::invalid_argument(std::string(who) + ": launch grid exceeds int32");
  }
  return static_cast<int>(grid);
}

// Thread-safe lazy Metal kernel cache keyed on variant name.
const mx::fast::CustomKernelFunction& GetCachedKernel(
    const std::string& name,
    const std::vector<std::string>& inputs,
    const std::vector<std::string>& outputs,
    const std::string& body) {
  static std::mutex mu;
  static std::unordered_map<std::string, mx::fast::CustomKernelFunction> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(name);
  if (it != cache.end()) return it->second;
  auto [ins, _] = cache.emplace(
      name,
      mx::fast::metal_kernel(name, inputs, outputs, body, kEvoPostHeader,
                             /*ensure_row_contiguous=*/true,
                             /*atomic_outputs=*/false));
  return ins->second;
}

// Emits the coordinate & drop-scale prologue for dropout kernels (vec4 or scalar).
void EmitDropPrologue(std::ostringstream& ss, const char* shape_var,
                      int bcast_mode, bool use_drop, bool vec4) {
  const std::string c_expr = vec4 ? "uint(C >> 2)" : "C";
  ss << "const uint B = uint(" << shape_var << "[0]);\n"
     << "const uint N1 = uint(" << shape_var << "[1]);\n"
     << "const uint N2 = uint(" << shape_var << "[2]);\n"
     << "const uint C = uint(" << shape_var << "[3]);\n"
     << "const uint tid = thread_position_in_grid.x;\n";
  auto emit_drop_scale = [&](const char* koff_expr, const char* ctr_expr) {
    ss << "const bool key_batched = (uint(rng_key_shape[0]) == B && B > 1u);\n"
       << "const float dr = drop_arr[0];\n"
       << (vec4 ? "float4 sc;\n" : "float sc;\n")
       << "if (dr <= 0.0f) {\n"
       << "  sc = " << (vec4 ? "float4(1.0f)" : "1.0f") << ";\n"
       << "} else if (dr >= 1.0f) {\n"
       << "  sc = " << (vec4 ? "float4(0.0f)" : "0.0f") << ";\n"
       << "} else {\n"
       << "  const float inv_keep = 1.0f / (1.0f - dr);\n"
       << "  const uint koff = " << koff_expr << ";\n"
       << "  const uint k0 = rng_key[koff];\n"
       << "  const uint k1 = rng_key[koff + 1u];\n"
       << "  const ulong ctr_base = " << ctr_expr << ";\n"
       << "  sc = " << (vec4 ? "drop_scale_4" : "drop_scale_1")
       << "(k0, k1, ctr_base, dr, inv_keep);\n"
       << "}\n";
  };
  if (bcast_mode == 0) {
    ss << "const uint Cw = " << c_expr << ";\n"
       << "const uint M = B * N1 * N2;\n"
       << "if (tid >= M * Cw) return;\n"
       << "const uint cw = tid % Cw;\n"
       << "const uint row = tid / Cw;\n"
       << "const uint col = " << (vec4 ? "(cw << 2)" : "cw") << ";\n"
       << "const ulong off = ulong(row) * ulong(C) + ulong(col);\n";
    if (use_drop) {
      ss << "const uint n1n2 = N1 * N2;\n";
      emit_drop_scale(
          "(key_batched ? (row / n1n2) : 0u) * 2u",
          "key_batched ? (ulong(row - (row / n1n2) * n1n2) * ulong(C) + ulong(col)) : off");
    }
  } else if (bcast_mode == 1) {
    // Mask shape [B, N1, 1, C], shared across axis -2 (N2).
    ss << "const uint Cw = " << c_expr << ";\n"
       << "const uint n2_blks = (N2 + " << (kBcastTile - 1) << "u) / " << kBcastTile << "u;\n"
       << "if (tid >= B * N1 * n2_blks * Cw) return;\n"
       << "const uint cw = tid % Cw;\n"
       << "const uint t1 = tid / Cw;\n"
       << "const uint j_blk = t1 % n2_blks;\n"
       << "const uint t2 = t1 / n2_blks;\n"
       << "const uint i = t2 % N1;\n"
       << "const uint b = t2 / N1;\n"
       << "const uint j0 = j_blk * " << kBcastTile << "u;\n"
       << "const uint j_end = min(N2, j0 + " << kBcastTile << "u);\n"
       << "const uint col = " << (vec4 ? "(cw << 2)" : "cw") << ";\n"
       << "const ulong row_stride = ulong(C);\n"
       << "ulong off = ((ulong(b) * ulong(N1) + ulong(i)) * ulong(N2) + ulong(j0)) * row_stride + ulong(col);\n";
    if (use_drop) {
      emit_drop_scale(
          "(key_batched ? b : 0u) * 2u",
          "(key_batched ? ulong(i) : (ulong(b) * ulong(N1) + ulong(i))) * ulong(C) + ulong(col)");
    }
  } else {
    // Mask shape [B, 1, N2, C], shared across axis -3 (N1).
    ss << "const uint Cw = " << c_expr << ";\n"
       << "const uint n1_blks = (N1 + " << (kBcastTile - 1) << "u) / " << kBcastTile << "u;\n"
       << "if (tid >= B * n1_blks * N2 * Cw) return;\n"
       << "const uint cw = tid % Cw;\n"
       << "const uint t1 = tid / Cw;\n"
       << "const uint j = t1 % N2;\n"
       << "const uint t2 = t1 / N2;\n"
       << "const uint i_blk = t2 % n1_blks;\n"
       << "const uint b = t2 / n1_blks;\n"
       << "const uint i0 = i_blk * " << kBcastTile << "u;\n"
       << "const uint i_end = min(N1, i0 + " << kBcastTile << "u);\n"
       << "const uint col = " << (vec4 ? "(cw << 2)" : "cw") << ";\n"
       << "const ulong i_stride = ulong(N2) * ulong(C);\n"
       << "ulong off = ((ulong(b) * ulong(N1) + ulong(i0)) * ulong(N2) + ulong(j)) * ulong(C) + ulong(col);\n";
    if (use_drop) {
      emit_drop_scale(
          "(key_batched ? b : 0u) * 2u",
          "(key_batched ? ulong(j) : (ulong(b) * ulong(N2) + ulong(j))) * ulong(C) + ulong(col)");
    }
  }
}

int64_t ComputeDropWork(const DropDims& d, int bcast_mode, bool vec4) {
  const int64_t cw = vec4 ? (d.C >> 2) : d.C;
  if (bcast_mode == 0) {
    return d.M * cw;
  }
  if (bcast_mode == 1) {
    const int64_t n2_blks = (d.N2 + kBcastTile - 1) / kBcastTile;
    return d.B * d.N1 * n2_blks * cw;
  }
  const int64_t n1_blks = (d.N1 + kBcastTile - 1) / kBcastTile;
  return d.B * n1_blks * d.N2 * cw;
}

// ============================================================================
// 1. FusedDropResAdd (fwd / bwd)
// ============================================================================

const mx::fast::CustomKernelFunction& GetDropResAddFwdKernel(
    bool act_bf16, bool bias_bf16, int bcast_mode, bool has_bias,
    bool use_drop, bool vec4) {
  std::string name = "mjevo_dra_fwd_";
  name += act_bf16 ? "b" : "f";
  if (has_bias) name += bias_bf16 ? "b" : "f"; else name += "n";
  name += "_m" + std::to_string(bcast_mode);
  name += use_drop ? "_d" : "_0";
  name += vec4 ? "_v4" : "_s";

  std::vector<std::string> inputs = {"residual", "x"};
  if (has_bias) inputs.push_back("bias");
  if (use_drop) {
    inputs.push_back("rng_key");
    inputs.push_back("drop_arr");
  }

  std::ostringstream ss;
  EmitDropPrologue(ss, "residual_shape", bcast_mode, use_drop, vec4);
  const std::string Ta = act_bf16 ? "bf16" : "float";
  if (vec4) {
    if (has_bias) ss << "const float4 bv = load_f4(bias + col);\n";
    auto emit_body = [&]() {
      ss << "  float4 xv = load_f4(x + off)";
      if (has_bias) ss << " + bv";
      ss << ";\n";
      ss << "  float4 yv = load_f4(residual + off) + xv";
      if (use_drop) ss << " * sc";
      ss << ";\n";
      ss << "  store_v4(y + off, yv);\n";
    };
    if (bcast_mode == 0) {
      emit_body();
    } else if (bcast_mode == 1) {
      ss << "for (uint j = j0; j < j_end; ++j, off += row_stride) {\n";
      emit_body();
      ss << "}\n";
    } else {
      ss << "for (uint i = i0; i < i_end; ++i, off += i_stride) {\n";
      emit_body();
      ss << "}\n";
    }
  } else {
    if (has_bias) ss << "const float bv = float(bias[col]);\n";
    auto emit_body = [&]() {
      ss << "  float xv = float(x[off])";
      if (has_bias) ss << " + bv";
      ss << ";\n";
      ss << "  float yv = float(residual[off]) + xv";
      if (use_drop) ss << " * sc";
      ss << ";\n";
      ss << "  y[off] = " << Ta << "(yv);\n";
    };
    if (bcast_mode == 0) {
      emit_body();
    } else if (bcast_mode == 1) {
      ss << "for (uint j = j0; j < j_end; ++j, off += row_stride) {\n";
      emit_body();
      ss << "}\n";
    } else {
      ss << "for (uint i = i0; i < i_end; ++i, off += i_stride) {\n";
      emit_body();
      ss << "}\n";
    }
  }
  return GetCachedKernel(name, inputs, {"y"}, ss.str());
}

const mx::fast::CustomKernelFunction& GetDropResAddBwdKernel(
    bool act_bf16, int bcast_mode, bool vec4) {
  std::string name = "mjevo_dra_bwd_";
  name += act_bf16 ? "b" : "f";
  name += "_m" + std::to_string(bcast_mode);
  name += vec4 ? "_v4" : "_s";

  std::ostringstream ss;
  EmitDropPrologue(ss, "dy_shape", bcast_mode, /*use_drop=*/true, vec4);
  const std::string Ta = act_bf16 ? "bf16" : "float";
  auto emit_body = [&]() {
    if (vec4) {
      ss << "  store_v4(dx + off, load_f4(dy + off) * sc);\n";
    } else {
      ss << "  dx[off] = " << Ta << "(float(dy[off]) * sc);\n";
    }
  };
  if (bcast_mode == 0) {
    emit_body();
  } else if (bcast_mode == 1) {
    ss << "for (uint j = j0; j < j_end; ++j, off += row_stride) {\n";
    emit_body();
    ss << "}\n";
  } else {
    ss << "for (uint i = i0; i < i_end; ++i, off += i_stride) {\n";
    emit_body();
    ss << "}\n";
  }
  return GetCachedKernel(name, {"dy", "rng_key", "drop_arr"}, {"dx"}, ss.str());
}

// ============================================================================
// 2. FusedGateDropResAdd (fwd / bwd)
// ============================================================================

const mx::fast::CustomKernelFunction& GetGateDropResAddFwdKernel(
    bool act_bf16, bool bias_bf16, bool gbias_bf16, int bcast_mode,
    bool has_bias, bool has_gbias, bool use_drop, bool vec4) {
  std::string name = "mjevo_gdra_fwd_";
  name += act_bf16 ? "b" : "f";
  if (has_bias) name += bias_bf16 ? "b" : "f"; else name += "n";
  if (has_gbias) name += gbias_bf16 ? "b" : "f"; else name += "n";
  name += "_m" + std::to_string(bcast_mode);
  name += use_drop ? "_d" : "_0";
  name += vec4 ? "_v4" : "_s";

  std::vector<std::string> inputs = {"residual", "x"};
  if (has_bias) inputs.push_back("bias");
  inputs.push_back("gate");
  if (has_gbias) inputs.push_back("gate_bias");
  if (use_drop) {
    inputs.push_back("rng_key");
    inputs.push_back("drop_arr");
  }

  std::ostringstream ss;
  EmitDropPrologue(ss, "residual_shape", bcast_mode, use_drop, vec4);
  const std::string Ta = act_bf16 ? "bf16" : "float";
  if (vec4) {
    if (has_bias) ss << "const float4 bv = load_f4(bias + col);\n";
    if (has_gbias) ss << "const float4 gbv = load_f4(gate_bias + col);\n";
    auto emit_body = [&]() {
      ss << "  float4 xv = load_f4(x + off)";
      if (has_bias) ss << " + bv";
      ss << ";\n"
         << "  float4 gv = load_f4(gate + off)";
      if (has_gbias) ss << " + gbv";
      ss << ";\n"
         << "  float4 hv = xv * sigmoid_f4(gv);\n"
         << "  float4 yv = load_f4(residual + off) + hv";
      if (use_drop) ss << " * sc";
      ss << ";\n"
         << "  store_v4(y + off, yv);\n";
    };
    if (bcast_mode == 0) {
      emit_body();
    } else if (bcast_mode == 1) {
      ss << "for (uint j = j0; j < j_end; ++j, off += row_stride) {\n";
      emit_body();
      ss << "}\n";
    } else {
      ss << "for (uint i = i0; i < i_end; ++i, off += i_stride) {\n";
      emit_body();
      ss << "}\n";
    }
  } else {
    if (has_bias) ss << "const float bv = float(bias[col]);\n";
    if (has_gbias) ss << "const float gbv = float(gate_bias[col]);\n";
    auto emit_body = [&]() {
      ss << "  float xv = float(x[off])";
      if (has_bias) ss << " + bv";
      ss << ";\n"
         << "  float gv = float(gate[off])";
      if (has_gbias) ss << " + gbv";
      ss << ";\n"
         << "  float hv = xv * sigmoid_f32(gv);\n"
         << "  float yv = float(residual[off]) + hv";
      if (use_drop) ss << " * sc";
      ss << ";\n"
         << "  y[off] = " << Ta << "(yv);\n";
    };
    if (bcast_mode == 0) {
      emit_body();
    } else if (bcast_mode == 1) {
      ss << "for (uint j = j0; j < j_end; ++j, off += row_stride) {\n";
      emit_body();
      ss << "}\n";
    } else {
      ss << "for (uint i = i0; i < i_end; ++i, off += i_stride) {\n";
      emit_body();
      ss << "}\n";
    }
  }
  return GetCachedKernel(name, inputs, {"y"}, ss.str());
}

const mx::fast::CustomKernelFunction& GetGateDropResAddBwdKernel(
    bool act_bf16, bool bias_bf16, bool gbias_bf16, int bcast_mode,
    bool has_bias, bool has_gbias, bool use_drop, bool vec4) {
  std::string name = "mjevo_gdra_bwd_";
  name += act_bf16 ? "b" : "f";
  if (has_bias) name += bias_bf16 ? "b" : "f"; else name += "n";
  if (has_gbias) name += gbias_bf16 ? "b" : "f"; else name += "n";
  name += "_m" + std::to_string(bcast_mode);
  name += use_drop ? "_d" : "_0";
  name += vec4 ? "_v4" : "_s";

  std::vector<std::string> inputs = {"dy", "x"};
  if (has_bias) inputs.push_back("bias");
  inputs.push_back("gate");
  if (has_gbias) inputs.push_back("gate_bias");
  if (use_drop) {
    inputs.push_back("rng_key");
    inputs.push_back("drop_arr");
  }

  std::ostringstream ss;
  EmitDropPrologue(ss, "dy_shape", bcast_mode, use_drop, vec4);
  const std::string Ta = act_bf16 ? "bf16" : "float";
  if (vec4) {
    if (has_bias) ss << "const float4 bv = load_f4(bias + col);\n";
    if (has_gbias) ss << "const float4 gbv = load_f4(gate_bias + col);\n";
    auto emit_body = [&]() {
      ss << "  float4 dh = load_f4(dy + off)";
      if (use_drop) ss << " * sc";
      ss << ";\n"
         << "  float4 xv = load_f4(x + off)";
      if (has_bias) ss << " + bv";
      ss << ";\n"
         << "  float4 gv = load_f4(gate + off)";
      if (has_gbias) ss << " + gbv";
      ss << ";\n"
         << "  float4 g = sigmoid_f4(gv);\n"
         << "  store_v4(dx + off, dh * g);\n"
         << "  store_v4(dgate + off, dh * xv * g * (1.0f - g));\n";
    };
    if (bcast_mode == 0) {
      emit_body();
    } else if (bcast_mode == 1) {
      ss << "for (uint j = j0; j < j_end; ++j, off += row_stride) {\n";
      emit_body();
      ss << "}\n";
    } else {
      ss << "for (uint i = i0; i < i_end; ++i, off += i_stride) {\n";
      emit_body();
      ss << "}\n";
    }
  } else {
    if (has_bias) ss << "const float bv = float(bias[col]);\n";
    if (has_gbias) ss << "const float gbv = float(gate_bias[col]);\n";
    auto emit_body = [&]() {
      ss << "  float dh = float(dy[off])";
      if (use_drop) ss << " * sc";
      ss << ";\n"
         << "  float xv = float(x[off])";
      if (has_bias) ss << " + bv";
      ss << ";\n"
         << "  float gv = float(gate[off])";
      if (has_gbias) ss << " + gbv";
      ss << ";\n"
         << "  float g = sigmoid_f32(gv);\n"
         << "  dx[off] = " << Ta << "(dh * g);\n"
         << "  dgate[off] = " << Ta << "(dh * xv * g * (1.0f - g));\n";
    };
    if (bcast_mode == 0) {
      emit_body();
    } else if (bcast_mode == 1) {
      ss << "for (uint j = j0; j < j_end; ++j, off += row_stride) {\n";
      emit_body();
      ss << "}\n";
    } else {
      ss << "for (uint i = i0; i < i_end; ++i, off += i_stride) {\n";
      emit_body();
      ss << "}\n";
    }
  }
  return GetCachedKernel(name, inputs, {"dx", "dgate"}, ss.str());
}

// ============================================================================
// 3. FusedResLn (fwd / bwd)
// ============================================================================

const mx::fast::CustomKernelFunction& GetFusedResLnFwdKernel(
    bool act_bf16, bool param_bf16, bool vec4, bool wide) {
  std::string name = std::string("mjevo_res_ln_fwd_") +
                     (act_bf16 ? "b" : "f") +
                     (param_bf16 ? "b" : "f") +
                     (wide ? "_wide" : (vec4 ? "_v4" : "_s"));
  const std::string Ta = act_bf16 ? "bf16" : "float";
  std::ostringstream ss;
  ss << "const uint M = uint(residual_shape[0]);\n"
     << "const uint C = uint(residual_shape[1]);\n"
     << "const float eps_val = eps_arr[0];\n"
     << "const float invC = 1.0f / float(C);\n";
  if (wide) {
    ss << "const uint row = threadgroup_position_in_grid.x;\n"
       << "if (row >= M) return;\n"
       << "const uint tid = thread_position_in_threadgroup.x;\n"
       << "const uint sg = simdgroup_index_in_threadgroup;\n"
       << "const uint lane = thread_index_in_simdgroup;\n"
       << "const ulong rbase = ulong(row) * ulong(C);\n"
       << "const device " << Ta << "* rr = residual + rbase;\n"
       << "const device " << Ta << "* dr = delta + rbase;\n"
       << "device " << Ta << "* ro = res_out + rbase;\n"
       << "device " << Ta << "* lo = ln_out + rbase;\n"
       << "threadgroup float sm_mean[4];\n"
       << "threadgroup float sm_var[4];\n"
       << "float s = 0.0f;\n"
       << "for (uint j = tid * 4u; j < C; j += 512u) {\n"
       << "  float4 v = store_round_v4(ro + j, load_f4(rr + j) + load_f4(dr + j));\n"
       << "  s += (v[0] + v[1]) + (v[2] + v[3]);\n"
       << "}\n"
       << "s = simd_sum(s);\n"
       << "if (lane == 0u) sm_mean[sg] = s;\n"
       << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "const float mean = ((sm_mean[0] + sm_mean[1]) + (sm_mean[2] + sm_mean[3])) * invC;\n"
       << "float vs = 0.0f;\n"
       << "for (uint j = tid * 4u; j < C; j += 512u) {\n"
       << "  float4 d = load_f4(ro + j) - mean;\n"
       << "  vs += (d[0]*d[0] + d[1]*d[1]) + (d[2]*d[2] + d[3]*d[3]);\n"
       << "}\n"
       << "vs = simd_sum(vs);\n"
       << "if (lane == 0u) sm_var[sg] = vs;\n"
       << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "const float rstd = rsqrt(((sm_var[0] + sm_var[1]) + (sm_var[2] + sm_var[3])) * invC + eps_val);\n"
       << "for (uint j = tid * 4u; j < C; j += 512u) {\n"
       << "  float4 d = load_f4(ro + j) - mean;\n"
       << "  store_v4(lo + j, d * rstd * load_f4(gamma + j) + load_f4(beta + j));\n"
       << "}\n";
  } else if (vec4) {
    ss << "const uint row = thread_position_in_grid.x >> 5;\n"
       << "if (row >= M) return;\n"
       << "const uint lane = thread_index_in_simdgroup;\n"
       << "const ulong rbase = ulong(row) * ulong(C);\n"
       << "const device " << Ta << "* rr = residual + rbase;\n"
       << "const device " << Ta << "* dr = delta + rbase;\n"
       << "device " << Ta << "* ro = res_out + rbase;\n"
       << "device " << Ta << "* lo = ln_out + rbase;\n"
       << "if (C == 64u) {\n"
       << "  const uint j = lane * 2u;\n"
       << "  float2 v = store_round_v2(ro + j, load_f2(rr + j) + load_f2(dr + j));\n"
       << "  float mean = simd_sum(v[0] + v[1]) * (1.0f / 64.0f);\n"
       << "  float2 d = v - mean;\n"
       << "  float rstd = rsqrt(simd_sum(d[0]*d[0] + d[1]*d[1]) * (1.0f / 64.0f) + eps_val);\n"
       << "  store_v2(lo + j, d * rstd * load_f2(gamma + j) + load_f2(beta + j));\n"
       << "  return;\n"
       << "}\n"
       << "if (C == 128u) {\n"
       << "  const uint j = lane * 4u;\n"
       << "  float4 v = store_round_v4(ro + j, load_f4(rr + j) + load_f4(dr + j));\n"
       << "  float mean = simd_sum((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 128.0f);\n"
       << "  float4 d = v - mean;\n"
       << "  float rstd = rsqrt(simd_sum((d[0]*d[0] + d[1]*d[1]) + (d[2]*d[2] + d[3]*d[3])) * (1.0f / 128.0f) + eps_val);\n"
       << "  store_v4(lo + j, d * rstd * load_f4(gamma + j) + load_f4(beta + j));\n"
       << "  return;\n"
       << "}\n"
       << "if (C == 256u) {\n"
       << "  const uint j0 = lane * 4u, j1 = j0 + 128u;\n"
       << "  float4 v0 = store_round_v4(ro + j0, load_f4(rr + j0) + load_f4(dr + j0));\n"
       << "  float4 v1 = store_round_v4(ro + j1, load_f4(rr + j1) + load_f4(dr + j1));\n"
       << "  float s = ((v0[0] + v0[1]) + (v0[2] + v0[3])) + ((v1[0] + v1[1]) + (v1[2] + v1[3]));\n"
       << "  float mean = simd_sum(s) * (1.0f / 256.0f);\n"
       << "  float4 d0 = v0 - mean, d1 = v1 - mean;\n"
       << "  float vs = ((d0[0]*d0[0] + d0[1]*d0[1]) + (d0[2]*d0[2] + d0[3]*d0[3]))\n"
       << "           + ((d1[0]*d1[0] + d1[1]*d1[1]) + (d1[2]*d1[2] + d1[3]*d1[3]));\n"
       << "  float rstd = rsqrt(simd_sum(vs) * (1.0f / 256.0f) + eps_val);\n"
       << "  store_v4(lo + j0, d0 * rstd * load_f4(gamma + j0) + load_f4(beta + j0));\n"
       << "  store_v4(lo + j1, d1 * rstd * load_f4(gamma + j1) + load_f4(beta + j1));\n"
       << "  return;\n"
       << "}\n"
       << "if (C == 384u) {\n"
       << "  const uint j0 = lane * 4u, j1 = j0 + 128u, j2 = j0 + 256u;\n"
       << "  float4 v0 = store_round_v4(ro + j0, load_f4(rr + j0) + load_f4(dr + j0));\n"
       << "  float4 v1 = store_round_v4(ro + j1, load_f4(rr + j1) + load_f4(dr + j1));\n"
       << "  float4 v2 = store_round_v4(ro + j2, load_f4(rr + j2) + load_f4(dr + j2));\n"
       << "  float s = ((v0[0] + v0[1]) + (v0[2] + v0[3]))\n"
       << "          + ((v1[0] + v1[1]) + (v1[2] + v1[3]))\n"
       << "          + ((v2[0] + v2[1]) + (v2[2] + v2[3]));\n"
       << "  float mean = simd_sum(s) * (1.0f / 384.0f);\n"
       << "  float4 d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean;\n"
       << "  float vs = ((d0[0]*d0[0] + d0[1]*d0[1]) + (d0[2]*d0[2] + d0[3]*d0[3]))\n"
       << "           + ((d1[0]*d1[0] + d1[1]*d1[1]) + (d1[2]*d1[2] + d1[3]*d1[3]))\n"
       << "           + ((d2[0]*d2[0] + d2[1]*d2[1]) + (d2[2]*d2[2] + d2[3]*d2[3]));\n"
       << "  float rstd = rsqrt(simd_sum(vs) * (1.0f / 384.0f) + eps_val);\n"
       << "  store_v4(lo + j0, d0 * rstd * load_f4(gamma + j0) + load_f4(beta + j0));\n"
       << "  store_v4(lo + j1, d1 * rstd * load_f4(gamma + j1) + load_f4(beta + j1));\n"
       << "  store_v4(lo + j2, d2 * rstd * load_f4(gamma + j2) + load_f4(beta + j2));\n"
       << "  return;\n"
       << "}\n"
       << "if (C <= 512u) {\n"
       << "  float4 vx[4]; float s = 0.0f; uint k = 0u;\n"
       << "  for (uint j = lane * 4u; j < C; j += 128u, ++k) {\n"
       << "    float4 v = store_round_v4(ro + j, load_f4(rr + j) + load_f4(dr + j));\n"
       << "    vx[k] = v; s += (v[0] + v[1]) + (v[2] + v[3]);\n"
       << "  }\n"
       << "  float mean = simd_sum(s) * invC;\n"
       << "  float vs = 0.0f; k = 0u;\n"
       << "  for (uint j = lane * 4u; j < C; j += 128u, ++k) {\n"
       << "    float4 d = vx[k] - mean; vx[k] = d;\n"
       << "    vs += (d[0]*d[0] + d[1]*d[1]) + (d[2]*d[2] + d[3]*d[3]);\n"
       << "  }\n"
       << "  float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
       << "  k = 0u;\n"
       << "  for (uint j = lane * 4u; j < C; j += 128u, ++k)\n"
       << "    store_v4(lo + j, vx[k] * rstd * load_f4(gamma + j) + load_f4(beta + j));\n"
       << "  return;\n"
       << "}\n"
       << "float s = 0.0f;\n"
       << "for (uint j = lane * 4u; j < C; j += 128u) {\n"
       << "  float4 v = store_round_v4(ro + j, load_f4(rr + j) + load_f4(dr + j));\n"
       << "  s += (v[0] + v[1]) + (v[2] + v[3]);\n"
       << "}\n"
       << "float mean = simd_sum(s) * invC;\n"
       << "float vs = 0.0f;\n"
       << "for (uint j = lane * 4u; j < C; j += 128u) {\n"
       << "  float4 d = load_f4(ro + j) - mean;\n"
       << "  vs += (d[0]*d[0] + d[1]*d[1]) + (d[2]*d[2] + d[3]*d[3]);\n"
       << "}\n"
       << "float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
       << "for (uint j = lane * 4u; j < C; j += 128u) {\n"
       << "  float4 d = load_f4(ro + j) - mean;\n"
       << "  store_v4(lo + j, d * rstd * load_f4(gamma + j) + load_f4(beta + j));\n"
       << "}\n";
  } else {
    ss << "const uint row = thread_position_in_grid.x >> 5;\n"
       << "if (row >= M) return;\n"
       << "const uint lane = thread_index_in_simdgroup;\n"
       << "const ulong rbase = ulong(row) * ulong(C);\n"
       << "const device " << Ta << "* rr = residual + rbase;\n"
       << "const device " << Ta << "* dr = delta + rbase;\n"
       << "device " << Ta << "* ro = res_out + rbase;\n"
       << "device " << Ta << "* lo = ln_out + rbase;\n"
       << "if (C <= 512u) {\n"
       << "  float vx[16]; float s = 0.0f; uint k = 0u;\n"
       << "  for (uint j = lane; j < C; j += 32u, ++k) {\n"
       << "    " << Ta << " q = " << Ta << "(float(rr[j]) + float(dr[j]));\n"
       << "    ro[j] = q; float v = float(q); vx[k] = v; s += v;\n"
       << "  }\n"
       << "  float mean = simd_sum(s) * invC;\n"
       << "  float vs = 0.0f; k = 0u;\n"
       << "  for (uint j = lane; j < C; j += 32u, ++k) { float d = vx[k] - mean; vx[k] = d; vs += d * d; }\n"
       << "  float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
       << "  k = 0u;\n"
       << "  for (uint j = lane; j < C; j += 32u, ++k)\n"
       << "    lo[j] = " << Ta << "(vx[k] * rstd * float(gamma[j]) + float(beta[j]));\n"
       << "  return;\n"
       << "}\n"
       << "float s = 0.0f;\n"
       << "for (uint j = lane; j < C; j += 32u) {\n"
       << "  " << Ta << " q = " << Ta << "(float(rr[j]) + float(dr[j])); ro[j] = q; s += float(q);\n"
       << "}\n"
       << "float mean = simd_sum(s) * invC;\n"
       << "float vs = 0.0f;\n"
       << "for (uint j = lane; j < C; j += 32u) { float d = float(ro[j]) - mean; vs += d * d; }\n"
       << "float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
       << "for (uint j = lane; j < C; j += 32u)\n"
       << "  lo[j] = " << Ta << "((float(ro[j]) - mean) * rstd * float(gamma[j]) + float(beta[j]));\n";
  }
  return GetCachedKernel(name, {"residual", "delta", "gamma", "beta", "eps_arr"},
                         {"res_out", "ln_out"}, ss.str());
}

const mx::fast::CustomKernelFunction& GetFusedResLnBwdKernel(
    bool act_bf16, bool param_bf16, bool vec4, bool wide) {
  std::string name = std::string("mjevo_res_ln_bwd_") +
                     (act_bf16 ? "b" : "f") +
                     (param_bf16 ? "b" : "f") +
                     (wide ? "_wide" : (vec4 ? "_v4" : "_s"));
  const std::string Ta = act_bf16 ? "bf16" : "float";
  std::ostringstream ss;
  ss << "const uint M = uint(res_out_shape[0]);\n"
     << "const uint C = uint(res_out_shape[1]);\n"
     << "const float eps_val = eps_arr[0];\n"
     << "const float invC = 1.0f / float(C);\n";
  if (wide) {
    ss << "const uint row = threadgroup_position_in_grid.x;\n"
       << "if (row >= M) return;\n"
       << "const uint tid = thread_position_in_threadgroup.x;\n"
       << "const uint sg = simdgroup_index_in_threadgroup;\n"
       << "const uint lane = thread_index_in_simdgroup;\n"
       << "const ulong rbase = ulong(row) * ulong(C);\n"
       << "const device " << Ta << "* dro = d_res_out + rbase;\n"
       << "const device " << Ta << "* dlo = d_ln_out + rbase;\n"
       << "const device " << Ta << "* ro = res_out + rbase;\n"
       << "device " << Ta << "* din = d_in + rbase;\n"
       << "threadgroup float sm_mean[4];\n"
       << "threadgroup float sm_var[4];\n"
       << "threadgroup float sm_c1[4];\n"
       << "threadgroup float sm_c2[4];\n"
       << "float s = 0.0f;\n"
       << "for (uint j = tid * 4u; j < C; j += 512u) { float4 v = load_f4(ro + j); s += (v[0] + v[1]) + (v[2] + v[3]); }\n"
       << "s = simd_sum(s);\n"
       << "if (lane == 0u) sm_mean[sg] = s;\n"
       << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "const float mean = ((sm_mean[0] + sm_mean[1]) + (sm_mean[2] + sm_mean[3])) * invC;\n"
       << "float vs = 0.0f;\n"
       << "for (uint j = tid * 4u; j < C; j += 512u) {\n"
       << "  float4 d = load_f4(ro + j) - mean;\n"
       << "  vs += (d[0]*d[0] + d[1]*d[1]) + (d[2]*d[2] + d[3]*d[3]);\n"
       << "}\n"
       << "vs = simd_sum(vs);\n"
       << "if (lane == 0u) sm_var[sg] = vs;\n"
       << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "const float rstd = rsqrt(((sm_var[0] + sm_var[1]) + (sm_var[2] + sm_var[3])) * invC + eps_val);\n"
       << "float s1 = 0.0f, s2 = 0.0f;\n"
       << "for (uint j = tid * 4u; j < C; j += 512u) {\n"
       << "  float4 xh = (load_f4(ro + j) - mean) * rstd;\n"
       << "  float4 gs = load_f4(dlo + j) * load_f4(gamma + j);\n"
       << "  s1 += (gs[0] + gs[1]) + (gs[2] + gs[3]);\n"
       << "  s2 += (gs[0]*xh[0] + gs[1]*xh[1]) + (gs[2]*xh[2] + gs[3]*xh[3]);\n"
       << "}\n"
       << "s1 = simd_sum(s1); s2 = simd_sum(s2);\n"
       << "if (lane == 0u) { sm_c1[sg] = s1; sm_c2[sg] = s2; }\n"
       << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "const float c1 = ((sm_c1[0] + sm_c1[1]) + (sm_c1[2] + sm_c1[3])) * invC;\n"
       << "const float c2 = ((sm_c2[0] + sm_c2[1]) + (sm_c2[2] + sm_c2[3])) * invC;\n"
       << "for (uint j = tid * 4u; j < C; j += 512u) {\n"
       << "  float4 xh = (load_f4(ro + j) - mean) * rstd;\n"
       << "  float4 gs = load_f4(dlo + j) * load_f4(gamma + j);\n"
       << "  store_v4(din + j, load_f4(dro + j) + rstd * (gs - c1 - xh * c2));\n"
       << "}\n";
  } else if (vec4) {
    ss << "const uint row = thread_position_in_grid.x >> 5;\n"
       << "if (row >= M) return;\n"
       << "const uint lane = thread_index_in_simdgroup;\n"
       << "const ulong rbase = ulong(row) * ulong(C);\n"
       << "const device " << Ta << "* dro = d_res_out + rbase;\n"
       << "const device " << Ta << "* dlo = d_ln_out + rbase;\n"
       << "const device " << Ta << "* ro = res_out + rbase;\n"
       << "device " << Ta << "* din = d_in + rbase;\n"
       << "if (C == 64u) {\n"
       << "  const uint j = lane * 2u;\n"
       << "  float2 v = load_f2(ro + j);\n"
       << "  float mean = simd_sum(v[0] + v[1]) * (1.0f / 64.0f);\n"
       << "  float2 d = v - mean;\n"
       << "  float rstd = rsqrt(simd_sum(d[0]*d[0] + d[1]*d[1]) * (1.0f / 64.0f) + eps_val);\n"
       << "  float2 xh = d * rstd;\n"
       << "  float2 gs = load_f2(dlo + j) * load_f2(gamma + j);\n"
       << "  float c1 = simd_sum(gs[0] + gs[1]) * (1.0f / 64.0f);\n"
       << "  float c2 = simd_sum(gs[0]*xh[0] + gs[1]*xh[1]) * (1.0f / 64.0f);\n"
       << "  store_v2(din + j, load_f2(dro + j) + rstd * (gs - c1 - xh * c2));\n"
       << "  return;\n"
       << "}\n"
       << "if (C == 128u) {\n"
       << "  const uint j = lane * 4u;\n"
       << "  float4 v = load_f4(ro + j);\n"
       << "  float mean = simd_sum((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 128.0f);\n"
       << "  float4 d = v - mean;\n"
       << "  float rstd = rsqrt(simd_sum((d[0]*d[0] + d[1]*d[1]) + (d[2]*d[2] + d[3]*d[3])) * (1.0f / 128.0f) + eps_val);\n"
       << "  float4 xh = d * rstd;\n"
       << "  float4 gs = load_f4(dlo + j) * load_f4(gamma + j);\n"
       << "  float c1 = simd_sum((gs[0] + gs[1]) + (gs[2] + gs[3])) * (1.0f / 128.0f);\n"
       << "  float c2 = simd_sum((gs[0]*xh[0] + gs[1]*xh[1]) + (gs[2]*xh[2] + gs[3]*xh[3])) * (1.0f / 128.0f);\n"
       << "  store_v4(din + j, load_f4(dro + j) + rstd * (gs - c1 - xh * c2));\n"
       << "  return;\n"
       << "}\n"
       << "if (C == 256u) {\n"
       << "  const uint j0 = lane * 4u, j1 = j0 + 128u;\n"
       << "  float4 v0 = load_f4(ro + j0), v1 = load_f4(ro + j1);\n"
       << "  float s = ((v0[0] + v0[1]) + (v0[2] + v0[3])) + ((v1[0] + v1[1]) + (v1[2] + v1[3]));\n"
       << "  float mean = simd_sum(s) * (1.0f / 256.0f);\n"
       << "  float4 d0 = v0 - mean, d1 = v1 - mean;\n"
       << "  float vs = ((d0[0]*d0[0] + d0[1]*d0[1]) + (d0[2]*d0[2] + d0[3]*d0[3]))\n"
       << "           + ((d1[0]*d1[0] + d1[1]*d1[1]) + (d1[2]*d1[2] + d1[3]*d1[3]));\n"
       << "  float rstd = rsqrt(simd_sum(vs) * (1.0f / 256.0f) + eps_val);\n"
       << "  float4 xh0 = d0 * rstd, xh1 = d1 * rstd;\n"
       << "  float4 gs0 = load_f4(dlo + j0) * load_f4(gamma + j0);\n"
       << "  float4 gs1 = load_f4(dlo + j1) * load_f4(gamma + j1);\n"
       << "  float s1 = ((gs0[0] + gs0[1]) + (gs0[2] + gs0[3])) + ((gs1[0] + gs1[1]) + (gs1[2] + gs1[3]));\n"
       << "  float s2 = ((gs0[0]*xh0[0] + gs0[1]*xh0[1]) + (gs0[2]*xh0[2] + gs0[3]*xh0[3]))\n"
       << "           + ((gs1[0]*xh1[0] + gs1[1]*xh1[1]) + (gs1[2]*xh1[2] + gs1[3]*xh1[3]));\n"
       << "  float c1 = simd_sum(s1) * (1.0f / 256.0f);\n"
       << "  float c2 = simd_sum(s2) * (1.0f / 256.0f);\n"
       << "  store_v4(din + j0, load_f4(dro + j0) + rstd * (gs0 - c1 - xh0 * c2));\n"
       << "  store_v4(din + j1, load_f4(dro + j1) + rstd * (gs1 - c1 - xh1 * c2));\n"
       << "  return;\n"
       << "}\n"
       << "if (C == 384u) {\n"
       << "  const uint j0 = lane * 4u, j1 = j0 + 128u, j2 = j0 + 256u;\n"
       << "  float4 v0 = load_f4(ro + j0), v1 = load_f4(ro + j1), v2 = load_f4(ro + j2);\n"
       << "  float s = ((v0[0] + v0[1]) + (v0[2] + v0[3]))\n"
       << "          + ((v1[0] + v1[1]) + (v1[2] + v1[3]))\n"
       << "          + ((v2[0] + v2[1]) + (v2[2] + v2[3]));\n"
       << "  float mean = simd_sum(s) * (1.0f / 384.0f);\n"
       << "  float4 d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean;\n"
       << "  float vs = ((d0[0]*d0[0] + d0[1]*d0[1]) + (d0[2]*d0[2] + d0[3]*d0[3]))\n"
       << "           + ((d1[0]*d1[0] + d1[1]*d1[1]) + (d1[2]*d1[2] + d1[3]*d1[3]))\n"
       << "           + ((d2[0]*d2[0] + d2[1]*d2[1]) + (d2[2]*d2[2] + d2[3]*d2[3]));\n"
       << "  float rstd = rsqrt(simd_sum(vs) * (1.0f / 384.0f) + eps_val);\n"
       << "  float4 xh0 = d0 * rstd, xh1 = d1 * rstd, xh2 = d2 * rstd;\n"
       << "  float4 gs0 = load_f4(dlo + j0) * load_f4(gamma + j0);\n"
       << "  float4 gs1 = load_f4(dlo + j1) * load_f4(gamma + j1);\n"
       << "  float4 gs2 = load_f4(dlo + j2) * load_f4(gamma + j2);\n"
       << "  float s1 = ((gs0[0] + gs0[1]) + (gs0[2] + gs0[3]))\n"
       << "           + ((gs1[0] + gs1[1]) + (gs1[2] + gs1[3]))\n"
       << "           + ((gs2[0] + gs2[1]) + (gs2[2] + gs2[3]));\n"
       << "  float s2 = ((gs0[0]*xh0[0] + gs0[1]*xh0[1]) + (gs0[2]*xh0[2] + gs0[3]*xh0[3]))\n"
       << "           + ((gs1[0]*xh1[0] + gs1[1]*xh1[1]) + (gs1[2]*xh1[2] + gs1[3]*xh1[3]))\n"
       << "           + ((gs2[0]*xh2[0] + gs2[1]*xh2[1]) + (gs2[2]*xh2[2] + gs2[3]*xh2[3]));\n"
       << "  float c1 = simd_sum(s1) * (1.0f / 384.0f);\n"
       << "  float c2 = simd_sum(s2) * (1.0f / 384.0f);\n"
       << "  store_v4(din + j0, load_f4(dro + j0) + rstd * (gs0 - c1 - xh0 * c2));\n"
       << "  store_v4(din + j1, load_f4(dro + j1) + rstd * (gs1 - c1 - xh1 * c2));\n"
       << "  store_v4(din + j2, load_f4(dro + j2) + rstd * (gs2 - c1 - xh2 * c2));\n"
       << "  return;\n"
       << "}\n"
       << "if (C <= 512u) {\n"
       << "  float4 xh[4], gs[4]; float s = 0.0f; uint k = 0u;\n"
       << "  for (uint j = lane * 4u; j < C; j += 128u, ++k) {\n"
       << "    float4 v = load_f4(ro + j); xh[k] = v; s += (v[0] + v[1]) + (v[2] + v[3]);\n"
       << "  }\n"
       << "  float mean = simd_sum(s) * invC;\n"
       << "  float vs = 0.0f; k = 0u;\n"
       << "  for (uint j = lane * 4u; j < C; j += 128u, ++k) {\n"
       << "    float4 d = xh[k] - mean; xh[k] = d;\n"
       << "    vs += (d[0]*d[0] + d[1]*d[1]) + (d[2]*d[2] + d[3]*d[3]);\n"
       << "  }\n"
       << "  float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
       << "  float s1 = 0.0f, s2 = 0.0f; k = 0u;\n"
       << "  for (uint j = lane * 4u; j < C; j += 128u, ++k) {\n"
       << "    float4 xhi = xh[k] * rstd;\n"
       << "    float4 gsi = load_f4(dlo + j) * load_f4(gamma + j);\n"
       << "    xh[k] = xhi; gs[k] = gsi;\n"
       << "    s1 += (gsi[0] + gsi[1]) + (gsi[2] + gsi[3]);\n"
       << "    s2 += (gsi[0]*xhi[0] + gsi[1]*xhi[1]) + (gsi[2]*xhi[2] + gsi[3]*xhi[3]);\n"
       << "  }\n"
       << "  float c1 = simd_sum(s1) * invC, c2 = simd_sum(s2) * invC;\n"
       << "  k = 0u;\n"
       << "  for (uint j = lane * 4u; j < C; j += 128u, ++k)\n"
       << "    store_v4(din + j, load_f4(dro + j) + rstd * (gs[k] - c1 - xh[k] * c2));\n"
       << "  return;\n"
       << "}\n"
       << "float s = 0.0f;\n"
       << "for (uint j = lane * 4u; j < C; j += 128u) { float4 v = load_f4(ro + j); s += (v[0] + v[1]) + (v[2] + v[3]); }\n"
       << "float mean = simd_sum(s) * invC;\n"
       << "float vs = 0.0f;\n"
       << "for (uint j = lane * 4u; j < C; j += 128u) {\n"
       << "  float4 d = load_f4(ro + j) - mean;\n"
       << "  vs += (d[0]*d[0] + d[1]*d[1]) + (d[2]*d[2] + d[3]*d[3]);\n"
       << "}\n"
       << "float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
       << "float s1 = 0.0f, s2 = 0.0f;\n"
       << "for (uint j = lane * 4u; j < C; j += 128u) {\n"
       << "  float4 xhi = (load_f4(ro + j) - mean) * rstd;\n"
       << "  float4 gsi = load_f4(dlo + j) * load_f4(gamma + j);\n"
       << "  s1 += (gsi[0] + gsi[1]) + (gsi[2] + gsi[3]);\n"
       << "  s2 += (gsi[0]*xhi[0] + gsi[1]*xhi[1]) + (gsi[2]*xhi[2] + gsi[3]*xhi[3]);\n"
       << "}\n"
       << "float c1 = simd_sum(s1) * invC, c2 = simd_sum(s2) * invC;\n"
       << "for (uint j = lane * 4u; j < C; j += 128u) {\n"
       << "  float4 xhi = (load_f4(ro + j) - mean) * rstd;\n"
       << "  float4 gsi = load_f4(dlo + j) * load_f4(gamma + j);\n"
       << "  store_v4(din + j, load_f4(dro + j) + rstd * (gsi - c1 - xhi * c2));\n"
       << "}\n";
  } else {
    ss << "const uint row = thread_position_in_grid.x >> 5;\n"
       << "if (row >= M) return;\n"
       << "const uint lane = thread_index_in_simdgroup;\n"
       << "const ulong rbase = ulong(row) * ulong(C);\n"
       << "const device " << Ta << "* dro = d_res_out + rbase;\n"
       << "const device " << Ta << "* dlo = d_ln_out + rbase;\n"
       << "const device " << Ta << "* ro = res_out + rbase;\n"
       << "device " << Ta << "* din = d_in + rbase;\n"
       << "if (C <= 512u) {\n"
       << "  float xh[16], gs[16]; float s = 0.0f; uint k = 0u;\n"
       << "  for (uint j = lane; j < C; j += 32u, ++k) { float v = float(ro[j]); xh[k] = v; s += v; }\n"
       << "  float mean = simd_sum(s) * invC;\n"
       << "  float vs = 0.0f; k = 0u;\n"
       << "  for (uint j = lane; j < C; j += 32u, ++k) { float d = xh[k] - mean; xh[k] = d; vs += d * d; }\n"
       << "  float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
       << "  float s1 = 0.0f, s2 = 0.0f; k = 0u;\n"
       << "  for (uint j = lane; j < C; j += 32u, ++k) {\n"
       << "    float xhi = xh[k] * rstd, gsi = float(dlo[j]) * float(gamma[j]);\n"
       << "    xh[k] = xhi; gs[k] = gsi; s1 += gsi; s2 += gsi * xhi;\n"
       << "  }\n"
       << "  float c1 = simd_sum(s1) * invC, c2 = simd_sum(s2) * invC;\n"
       << "  k = 0u;\n"
       << "  for (uint j = lane; j < C; j += 32u, ++k)\n"
       << "    din[j] = " << Ta << "(float(dro[j]) + rstd * (gs[k] - c1 - xh[k] * c2));\n"
       << "  return;\n"
       << "}\n"
       << "float s = 0.0f;\n"
       << "for (uint j = lane; j < C; j += 32u) s += float(ro[j]);\n"
       << "float mean = simd_sum(s) * invC;\n"
       << "float vs = 0.0f;\n"
       << "for (uint j = lane; j < C; j += 32u) { float d = float(ro[j]) - mean; vs += d * d; }\n"
       << "float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
       << "float s1 = 0.0f, s2 = 0.0f;\n"
       << "for (uint j = lane; j < C; j += 32u) {\n"
       << "  float xhi = (float(ro[j]) - mean) * rstd;\n"
       << "  float gsi = float(dlo[j]) * float(gamma[j]);\n"
       << "  s1 += gsi; s2 += gsi * xhi;\n"
       << "}\n"
       << "float c1 = simd_sum(s1) * invC, c2 = simd_sum(s2) * invC;\n"
       << "for (uint j = lane; j < C; j += 32u) {\n"
       << "  float xhi = (float(ro[j]) - mean) * rstd;\n"
       << "  float gsi = float(dlo[j]) * float(gamma[j]);\n"
       << "  din[j] = " << Ta << "(float(dro[j]) + rstd * (gsi - c1 - xhi * c2));\n"
       << "}\n";
  }
  return GetCachedKernel(
      name, {"d_res_out", "d_ln_out", "res_out", "gamma", "eps_arr"},
      {"d_in"}, ss.str());
}

// ============================================================================
// 4. HaikuLnQuantI8 (fwd)
// ============================================================================

const mx::fast::CustomKernelFunction& GetHaikuLnQuantI8Kernel(
    bool act_bf16, bool param_bf16, bool vec4, bool wide) {
  std::string name = std::string("mjevo_ln_q_i8_") +
                     (act_bf16 ? "b" : "f") +
                     (param_bf16 ? "b" : "f") +
                     (wide ? "_wide" : (vec4 ? "_v4" : "_s"));
  const std::string Ta = act_bf16 ? "bf16" : "float";
  std::ostringstream ss;
  ss << "const uint M = uint(x_shape[0]);\n"
     << "const uint C = uint(x_shape[1]);\n"
     << "const float eps_val = eps_arr[0];\n"
     << "const float invC = 1.0f / float(C);\n";
  if (wide) {
    ss << "const uint row = threadgroup_position_in_grid.x;\n"
       << "if (row >= M) return;\n"
       << "const uint tid = thread_position_in_threadgroup.x;\n"
       << "const uint sg = simdgroup_index_in_threadgroup;\n"
       << "const uint lane = thread_index_in_simdgroup;\n"
       << "const ulong rbase = ulong(row) * ulong(C);\n"
       << "const device " << Ta << "* xr = x + rbase;\n"
       << "device int8_t* qr = x_i8 + rbase;\n"
       << "threadgroup float sm_mean[4];\n"
       << "threadgroup float sm_var[4];\n"
       << "threadgroup float sm_amax[4];\n"
       << "threadgroup uint sm_bad[4];\n"
       << "float s = 0.0f;\n"
       << "for (uint j = tid * 4u; j < C; j += 512u) { float4 v = load_f4(xr + j); s += (v[0] + v[1]) + (v[2] + v[3]); }\n"
       << "s = simd_sum(s);\n"
       << "if (lane == 0u) sm_mean[sg] = s;\n"
       << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "const float mean = ((sm_mean[0] + sm_mean[1]) + (sm_mean[2] + sm_mean[3])) * invC;\n"
       << "float vs = 0.0f;\n"
       << "for (uint j = tid * 4u; j < C; j += 512u) {\n"
       << "  float4 d = load_f4(xr + j) - mean;\n"
       << "  vs += (d[0]*d[0] + d[1]*d[1]) + (d[2]*d[2] + d[3]*d[3]);\n"
       << "}\n"
       << "vs = simd_sum(vs);\n"
       << "if (lane == 0u) sm_var[sg] = vs;\n"
       << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "const float rstd = rsqrt(((sm_var[0] + sm_var[1]) + (sm_var[2] + sm_var[3])) * invC + eps_val);\n"
       << "float amax = 0.0f;\n"
       << "bool bad = (!isfinite(mean) || !isfinite(rstd));\n"
       << "for (uint j = tid * 4u; j < C; j += 512u) {\n"
       << "  float4 yi = (load_f4(xr + j) - mean) * rstd * load_f4(gamma + j) + load_f4(beta + j);\n"
       << "  if (bad_f4(yi)) bad = true;\n"
       << "  amax = fmax(amax, amax_f4(yi));\n"
       << "}\n"
       << "amax = simd_max(amax);\n"
       << "uint sg_bad = simd_any(bad) ? 1u : 0u;\n"
       << "if (lane == 0u) { sm_amax[sg] = amax; sm_bad[sg] = sg_bad; }\n"
       << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "const float row_amax = fmax(fmax(sm_amax[0], sm_amax[1]), fmax(sm_amax[2], sm_amax[3]));\n"
       << "const bool row_bad = ((sm_bad[0] | sm_bad[1] | sm_bad[2] | sm_bad[3]) != 0u) || !isfinite(row_amax);\n"
       << "const float sc = safe_scale_checked(row_amax, row_bad);\n"
       << "const float inv_sc = safe_inv_scale_checked(row_amax, row_bad);\n"
       << "if (tid == 0u) row_scale[row] = sc;\n"
       << "for (uint j = tid * 4u; j < C; j += 512u) {\n"
       << "  if (row_bad) {\n"
       << "    *(device i8x4*)(qr + j) = i8x4(int8_t(0), int8_t(0), int8_t(0), int8_t(0));\n"
       << "  } else {\n"
       << "    float4 yi = (load_f4(xr + j) - mean) * rstd * load_f4(gamma + j) + load_f4(beta + j);\n"
       << "    *(device i8x4*)(qr + j) = quant_f4_mul(yi, inv_sc);\n"
       << "  }\n"
       << "}\n";
  } else if (vec4) {
    ss << "const uint row = thread_position_in_grid.x >> 5;\n"
       << "if (row >= M) return;\n"
       << "const uint lane = thread_index_in_simdgroup;\n"
       << "const ulong rbase = ulong(row) * ulong(C);\n"
       << "const device " << Ta << "* xr = x + rbase;\n"
       << "device int8_t* qr = x_i8 + rbase;\n"
       << "if (C == 64u) {\n"
       << "  const uint j = lane * 2u;\n"
       << "  float2 v = load_f2(xr + j);\n"
       << "  float mean = simd_sum(v[0] + v[1]) * (1.0f / 64.0f);\n"
       << "  float2 d = v - mean;\n"
       << "  float rstd = rsqrt(simd_sum(d[0]*d[0] + d[1]*d[1]) * (1.0f / 64.0f) + eps_val);\n"
       << "  float2 yi = d * rstd * load_f2(gamma + j) + load_f2(beta + j);\n"
       << "  bool bad = !isfinite(mean) || !isfinite(rstd) || !isfinite(yi[0]) || !isfinite(yi[1]);\n"
       << "  float amax = simd_max(fmax(fabs(yi[0]), fabs(yi[1])));\n"
       << "  bool row_bad = simd_any(bad) || !isfinite(amax);\n"
       << "  const float sc = safe_scale_checked(amax, row_bad);\n"
       << "  const float inv_sc = safe_inv_scale_checked(amax, row_bad);\n"
       << "  if (lane == 0u) row_scale[row] = sc;\n"
       << "  *(device i8x2*)(qr + j) = row_bad ? i8x2(int8_t(0), int8_t(0))\n"
       << "      : i8x2(quant_i8_mul(yi[0], inv_sc), quant_i8_mul(yi[1], inv_sc));\n"
       << "  return;\n"
       << "}\n"
       << "if (C == 128u) {\n"
       << "  const uint j = lane * 4u;\n"
       << "  float4 v = load_f4(xr + j);\n"
       << "  float mean = simd_sum((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 128.0f);\n"
       << "  float4 d = v - mean;\n"
       << "  float rstd = rsqrt(simd_sum((d[0]*d[0] + d[1]*d[1]) + (d[2]*d[2] + d[3]*d[3])) * (1.0f / 128.0f) + eps_val);\n"
       << "  float4 yi = d * rstd * load_f4(gamma + j) + load_f4(beta + j);\n"
       << "  bool bad = !isfinite(mean) || !isfinite(rstd) || bad_f4(yi);\n"
       << "  float amax = simd_max(amax_f4(yi));\n"
       << "  bool row_bad = simd_any(bad) || !isfinite(amax);\n"
       << "  const float sc = safe_scale_checked(amax, row_bad);\n"
       << "  const float inv_sc = safe_inv_scale_checked(amax, row_bad);\n"
       << "  if (lane == 0u) row_scale[row] = sc;\n"
       << "  *(device i8x4*)(qr + j) = row_bad ? i8x4(int8_t(0), int8_t(0), int8_t(0), int8_t(0))\n"
       << "      : quant_f4_mul(yi, inv_sc);\n"
       << "  return;\n"
       << "}\n"
       << "if (C == 256u) {\n"
       << "  const uint j0 = lane * 4u, j1 = j0 + 128u;\n"
       << "  float4 v0 = load_f4(xr + j0), v1 = load_f4(xr + j1);\n"
       << "  float s = ((v0[0] + v0[1]) + (v0[2] + v0[3])) + ((v1[0] + v1[1]) + (v1[2] + v1[3]));\n"
       << "  float mean = simd_sum(s) * (1.0f / 256.0f);\n"
       << "  float4 d0 = v0 - mean, d1 = v1 - mean;\n"
       << "  float vs = ((d0[0]*d0[0] + d0[1]*d0[1]) + (d0[2]*d0[2] + d0[3]*d0[3]))\n"
       << "           + ((d1[0]*d1[0] + d1[1]*d1[1]) + (d1[2]*d1[2] + d1[3]*d1[3]));\n"
       << "  float rstd = rsqrt(simd_sum(vs) * (1.0f / 256.0f) + eps_val);\n"
       << "  float4 y0 = d0 * rstd * load_f4(gamma + j0) + load_f4(beta + j0);\n"
       << "  float4 y1 = d1 * rstd * load_f4(gamma + j1) + load_f4(beta + j1);\n"
       << "  bool bad = !isfinite(mean) || !isfinite(rstd) || bad_f4(y0) || bad_f4(y1);\n"
       << "  float amax = simd_max(fmax(amax_f4(y0), amax_f4(y1)));\n"
       << "  bool row_bad = simd_any(bad) || !isfinite(amax);\n"
       << "  const float sc = safe_scale_checked(amax, row_bad);\n"
       << "  const float inv_sc = safe_inv_scale_checked(amax, row_bad);\n"
       << "  if (lane == 0u) row_scale[row] = sc;\n"
       << "  *(device i8x4*)(qr + j0) = row_bad ? i8x4(int8_t(0), int8_t(0), int8_t(0), int8_t(0)) : quant_f4_mul(y0, inv_sc);\n"
       << "  *(device i8x4*)(qr + j1) = row_bad ? i8x4(int8_t(0), int8_t(0), int8_t(0), int8_t(0)) : quant_f4_mul(y1, inv_sc);\n"
       << "  return;\n"
       << "}\n"
       << "if (C == 384u) {\n"
       << "  const uint j0 = lane * 4u, j1 = j0 + 128u, j2 = j0 + 256u;\n"
       << "  float4 v0 = load_f4(xr + j0), v1 = load_f4(xr + j1), v2 = load_f4(xr + j2);\n"
       << "  float s = ((v0[0] + v0[1]) + (v0[2] + v0[3]))\n"
       << "          + ((v1[0] + v1[1]) + (v1[2] + v1[3]))\n"
       << "          + ((v2[0] + v2[1]) + (v2[2] + v2[3]));\n"
       << "  float mean = simd_sum(s) * (1.0f / 384.0f);\n"
       << "  float4 d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean;\n"
       << "  float vs = ((d0[0]*d0[0] + d0[1]*d0[1]) + (d0[2]*d0[2] + d0[3]*d0[3]))\n"
       << "           + ((d1[0]*d1[0] + d1[1]*d1[1]) + (d1[2]*d1[2] + d1[3]*d1[3]))\n"
       << "           + ((d2[0]*d2[0] + d2[1]*d2[1]) + (d2[2]*d2[2] + d2[3]*d2[3]));\n"
       << "  float rstd = rsqrt(simd_sum(vs) * (1.0f / 384.0f) + eps_val);\n"
       << "  float4 y0 = d0 * rstd * load_f4(gamma + j0) + load_f4(beta + j0);\n"
       << "  float4 y1 = d1 * rstd * load_f4(gamma + j1) + load_f4(beta + j1);\n"
       << "  float4 y2 = d2 * rstd * load_f4(gamma + j2) + load_f4(beta + j2);\n"
       << "  bool bad = !isfinite(mean) || !isfinite(rstd) || bad_f4(y0) || bad_f4(y1) || bad_f4(y2);\n"
       << "  float amax = simd_max(fmax(fmax(amax_f4(y0), amax_f4(y1)), amax_f4(y2)));\n"
       << "  bool row_bad = simd_any(bad) || !isfinite(amax);\n"
       << "  const float sc = safe_scale_checked(amax, row_bad);\n"
       << "  const float inv_sc = safe_inv_scale_checked(amax, row_bad);\n"
       << "  if (lane == 0u) row_scale[row] = sc;\n"
       << "  *(device i8x4*)(qr + j0) = row_bad ? i8x4(int8_t(0), int8_t(0), int8_t(0), int8_t(0)) : quant_f4_mul(y0, inv_sc);\n"
       << "  *(device i8x4*)(qr + j1) = row_bad ? i8x4(int8_t(0), int8_t(0), int8_t(0), int8_t(0)) : quant_f4_mul(y1, inv_sc);\n"
       << "  *(device i8x4*)(qr + j2) = row_bad ? i8x4(int8_t(0), int8_t(0), int8_t(0), int8_t(0)) : quant_f4_mul(y2, inv_sc);\n"
       << "  return;\n"
       << "}\n"
       << "if (C <= 512u) {\n"
       << "  float4 vx[4]; float s = 0.0f; uint k = 0u;\n"
       << "  for (uint j = lane * 4u; j < C; j += 128u, ++k) { float4 v = load_f4(xr + j); vx[k] = v; s += (v[0] + v[1]) + (v[2] + v[3]); }\n"
       << "  float mean = simd_sum(s) * invC;\n"
       << "  float vs = 0.0f; k = 0u;\n"
       << "  for (uint j = lane * 4u; j < C; j += 128u, ++k) { float4 d = vx[k] - mean; vx[k] = d; vs += (d[0]*d[0] + d[1]*d[1]) + (d[2]*d[2] + d[3]*d[3]); }\n"
       << "  float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
       << "  float amax = 0.0f; bool bad = (!isfinite(mean) || !isfinite(rstd)); k = 0u;\n"
       << "  for (uint j = lane * 4u; j < C; j += 128u, ++k) {\n"
       << "    float4 yi = vx[k] * rstd * load_f4(gamma + j) + load_f4(beta + j);\n"
       << "    vx[k] = yi; if (bad_f4(yi)) bad = true; amax = fmax(amax, amax_f4(yi));\n"
       << "  }\n"
       << "  amax = simd_max(amax);\n"
       << "  bool row_bad = simd_any(bad) || !isfinite(amax);\n"
       << "  const float sc = safe_scale_checked(amax, row_bad);\n"
       << "  const float inv_sc = safe_inv_scale_checked(amax, row_bad);\n"
       << "  if (lane == 0u) row_scale[row] = sc;\n"
       << "  k = 0u;\n"
       << "  for (uint j = lane * 4u; j < C; j += 128u, ++k)\n"
       << "    *(device i8x4*)(qr + j) = row_bad ? i8x4(int8_t(0), int8_t(0), int8_t(0), int8_t(0)) : quant_f4_mul(vx[k], inv_sc);\n"
       << "  return;\n"
       << "}\n"
       << "float s = 0.0f;\n"
       << "for (uint j = lane * 4u; j < C; j += 128u) { float4 v = load_f4(xr + j); s += (v[0] + v[1]) + (v[2] + v[3]); }\n"
       << "float mean = simd_sum(s) * invC;\n"
       << "float vs = 0.0f;\n"
       << "for (uint j = lane * 4u; j < C; j += 128u) { float4 d = load_f4(xr + j) - mean; vs += (d[0]*d[0] + d[1]*d[1]) + (d[2]*d[2] + d[3]*d[3]); }\n"
       << "float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
       << "float amax = 0.0f; bool bad = (!isfinite(mean) || !isfinite(rstd));\n"
       << "for (uint j = lane * 4u; j < C; j += 128u) {\n"
       << "  float4 yi = (load_f4(xr + j) - mean) * rstd * load_f4(gamma + j) + load_f4(beta + j);\n"
       << "  if (bad_f4(yi)) bad = true; amax = fmax(amax, amax_f4(yi));\n"
       << "}\n"
       << "amax = simd_max(amax);\n"
       << "bool row_bad = simd_any(bad) || !isfinite(amax);\n"
       << "const float sc = safe_scale_checked(amax, row_bad);\n"
       << "const float inv_sc = safe_inv_scale_checked(amax, row_bad);\n"
       << "if (lane == 0u) row_scale[row] = sc;\n"
       << "for (uint j = lane * 4u; j < C; j += 128u) {\n"
       << "  if (row_bad) {\n"
       << "    *(device i8x4*)(qr + j) = i8x4(int8_t(0), int8_t(0), int8_t(0), int8_t(0));\n"
       << "  } else {\n"
       << "    float4 yi = (load_f4(xr + j) - mean) * rstd * load_f4(gamma + j) + load_f4(beta + j);\n"
       << "    *(device i8x4*)(qr + j) = quant_f4_mul(yi, inv_sc);\n"
       << "  }\n"
       << "}\n";
  } else {
    ss << "const uint row = thread_position_in_grid.x >> 5;\n"
       << "if (row >= M) return;\n"
       << "const uint lane = thread_index_in_simdgroup;\n"
       << "const ulong rbase = ulong(row) * ulong(C);\n"
       << "const device " << Ta << "* xr = x + rbase;\n"
       << "device int8_t* qr = x_i8 + rbase;\n"
       << "if (C <= 512u) {\n"
       << "  float vx[16]; float s = 0.0f; uint k = 0u;\n"
       << "  for (uint j = lane; j < C; j += 32u, ++k) { float v = float(xr[j]); vx[k] = v; s += v; }\n"
       << "  float mean = simd_sum(s) * invC;\n"
       << "  float vs = 0.0f; k = 0u;\n"
       << "  for (uint j = lane; j < C; j += 32u, ++k) { float d = vx[k] - mean; vx[k] = d; vs += d * d; }\n"
       << "  float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
       << "  float amax = 0.0f; bool bad = (!isfinite(mean) || !isfinite(rstd)); k = 0u;\n"
       << "  for (uint j = lane; j < C; j += 32u, ++k) {\n"
       << "    float yi = vx[k] * rstd * float(gamma[j]) + float(beta[j]);\n"
       << "    vx[k] = yi; if (!isfinite(yi)) bad = true; amax = fmax(amax, fabs(yi));\n"
       << "  }\n"
       << "  amax = simd_max(amax);\n"
       << "  bool row_bad = simd_any(bad) || !isfinite(amax);\n"
       << "  const float sc = safe_scale_checked(amax, row_bad);\n"
       << "  const float inv_sc = safe_inv_scale_checked(amax, row_bad);\n"
       << "  if (lane == 0u) row_scale[row] = sc;\n"
       << "  k = 0u;\n"
       << "  for (uint j = lane; j < C; j += 32u, ++k)\n"
       << "    qr[j] = row_bad ? int8_t(0) : quant_i8_mul(vx[k], inv_sc);\n"
       << "  return;\n"
       << "}\n"
       << "float s = 0.0f;\n"
       << "for (uint j = lane; j < C; j += 32u) s += float(xr[j]);\n"
       << "float mean = simd_sum(s) * invC;\n"
       << "float vs = 0.0f;\n"
       << "for (uint j = lane; j < C; j += 32u) { float d = float(xr[j]) - mean; vs += d * d; }\n"
       << "float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
       << "float amax = 0.0f; bool bad = (!isfinite(mean) || !isfinite(rstd));\n"
       << "for (uint j = lane; j < C; j += 32u) {\n"
       << "  float yi = (float(xr[j]) - mean) * rstd * float(gamma[j]) + float(beta[j]);\n"
       << "  if (!isfinite(yi)) bad = true; amax = fmax(amax, fabs(yi));\n"
       << "}\n"
       << "amax = simd_max(amax);\n"
       << "bool row_bad = simd_any(bad) || !isfinite(amax);\n"
       << "const float sc = safe_scale_checked(amax, row_bad);\n"
       << "const float inv_sc = safe_inv_scale_checked(amax, row_bad);\n"
       << "if (lane == 0u) row_scale[row] = sc;\n"
       << "for (uint j = lane; j < C; j += 32u) {\n"
       << "  if (row_bad) qr[j] = int8_t(0);\n"
       << "  else {\n"
       << "    float yi = (float(xr[j]) - mean) * rstd * float(gamma[j]) + float(beta[j]);\n"
       << "    qr[j] = quant_i8_mul(yi, inv_sc);\n"
       << "  }\n"
       << "}\n";
  }
  return GetCachedKernel(name, {"x", "gamma", "beta", "eps_arr"},
                         {"x_i8", "row_scale"}, ss.str());
}

// ============================================================================
// 5. FusedDropResAddLn & FusedGateDropResAddLn (fwd / bwd, fbc7.2.2)
// ============================================================================

constexpr int kLnBcastTile = 8;

int DropLnCKind(int C, bool vec4, bool wide) {
  if (wide) return -2;
  if (!vec4) return -1;
  if (C == 64 || C == 128 || C == 256 || C == 384) return C;
  if (C <= 512) return 512;
  return 513;
}

bool IsDropLnTiled(int c_kind, int bcast_mode) {
  return bcast_mode != 0 &&
         (c_kind == 64 || c_kind == 128 || c_kind == 256 || c_kind == 384);
}

int64_t ComputeDropLnWorkRows(const DropDims& d, int bcast_mode, bool tiled) {
  if (!tiled) return d.M;
  if (bcast_mode == 1) {
    return d.B * d.N1 * ((d.N2 + kLnBcastTile - 1) / kLnBcastTile);
  }
  return d.B * ((d.N1 + kLnBcastTile - 1) / kLnBcastTile) * d.N2;
}

std::string DropLnVariantTag(int c_kind) {
  switch (c_kind) {
    case -2: return "wide";
    case -1: return "s";
    case 64: return "c64";
    case 128: return "c128";
    case 256: return "c256";
    case 384: return "c384";
    case 512: return "v4_le512";
    default: return "v4_gt512";
  }
}

void EmitDropLnSetup(std::ostringstream& ss, const char* shape_var,
                     int bcast_mode, bool is_wide, bool tiled) {
  ss << "const uint B = uint(" << shape_var << "[0]);\n"
     << "const uint N1 = uint(" << shape_var << "[1]);\n"
     << "const uint N2 = uint(" << shape_var << "[2]);\n"
     << "const uint C = uint(" << shape_var << "[3]);\n"
     << "const uint M = B * N1 * N2;\n"
     << "const float eps_val = eps_arr[0];\n"
     << "const float invC = 1.0f / float(C);\n"
     << "const float dr = drop_arr[0];\n"
     << "const bool drop_none = (dr <= 0.0f);\n"
     << "const bool drop_all = (dr >= 1.0f);\n"
     << "const bool drop_active = (!drop_none && !drop_all);\n"
     << "const bool key_batched = (uint(rng_key_shape[0]) == B && B > 1u);\n"
     << "uint k0 = 0u, k1 = 0u;\n"
     << "float inv_keep = 1.0f;\n"
     << "ulong ctr_row_base = 0ul;\n";
  if (is_wide || !tiled) {
    if (is_wide) {
      ss << "const uint row = threadgroup_position_in_grid.x;\n"
         << "if (row >= M) return;\n"
         << "const uint tid = thread_position_in_threadgroup.x;\n"
         << "const uint sg = simdgroup_index_in_threadgroup;\n"
         << "const uint lane = thread_index_in_simdgroup;\n";
    } else {
      ss << "const uint row = thread_position_in_grid.x >> 5;\n"
         << "if (row >= M) return;\n"
         << "const uint lane = thread_index_in_simdgroup;\n";
    }
    ss << "const ulong rbase = ulong(row) * ulong(C);\n"
       << "if (drop_active) {\n"
       << "  inv_keep = 1.0f / (1.0f - dr);\n"
       << "  const uint n1n2 = N1 * N2;\n"
       << "  const uint b = row / n1n2;\n"
       << "  const uint rem = row - b * n1n2;\n"
       << "  const uint koff = (key_batched ? b : 0u) * 2u;\n"
       << "  k0 = rng_key[koff];\n"
       << "  k1 = rng_key[koff + 1u];\n";
    if (bcast_mode == 0) {
      ss << "  ctr_row_base = key_batched ? (ulong(rem) * ulong(C)) : rbase;\n";
    } else if (bcast_mode == 1) {
      ss << "  const uint ri = rem / N2;\n"
         << "  ctr_row_base = (key_batched ? ulong(ri) : (ulong(b) * ulong(N1) + ulong(ri))) * ulong(C);\n";
    } else {
      ss << "  const uint rj = rem % N2;\n"
         << "  ctr_row_base = (key_batched ? ulong(rj) : (ulong(b) * ulong(N2) + ulong(rj))) * ulong(C);\n";
    }
    ss << "}\n";
  } else if (bcast_mode == 1) {
    ss << "const uint sg_id = thread_position_in_grid.x >> 5;\n"
       << "const uint n2_blks = (N2 + " << (kLnBcastTile - 1) << "u) / " << kLnBcastTile << "u;\n"
       << "if (sg_id >= B * N1 * n2_blks) return;\n"
       << "const uint lane = thread_index_in_simdgroup;\n"
       << "const uint rj_blk = sg_id % n2_blks;\n"
       << "const uint t2 = sg_id / n2_blks;\n"
       << "const uint ri = t2 % N1;\n"
       << "const uint b = t2 / N1;\n"
       << "const uint t_start = rj_blk * " << kLnBcastTile << "u;\n"
       << "const uint t_end = min(N2, t_start + " << kLnBcastTile << "u);\n"
       << "const ulong rstep = ulong(C);\n"
       << "ulong rbase = ((ulong(b) * ulong(N1) + ulong(ri)) * ulong(N2) + ulong(t_start)) * ulong(C);\n"
       << "if (drop_active) {\n"
       << "  inv_keep = 1.0f / (1.0f - dr);\n"
       << "  const uint koff = (key_batched ? b : 0u) * 2u;\n"
       << "  k0 = rng_key[koff];\n"
       << "  k1 = rng_key[koff + 1u];\n"
       << "  ctr_row_base = (key_batched ? ulong(ri) : (ulong(b) * ulong(N1) + ulong(ri))) * ulong(C);\n"
       << "}\n";
  } else {
    ss << "const uint sg_id = thread_position_in_grid.x >> 5;\n"
       << "const uint n1_blks = (N1 + " << (kLnBcastTile - 1) << "u) / " << kLnBcastTile << "u;\n"
       << "if (sg_id >= B * n1_blks * N2) return;\n"
       << "const uint lane = thread_index_in_simdgroup;\n"
       << "const uint rj = sg_id % N2;\n"
       << "const uint t2 = sg_id / N2;\n"
       << "const uint ri_blk = t2 % n1_blks;\n"
       << "const uint b = t2 / n1_blks;\n"
       << "const uint t_start = ri_blk * " << kLnBcastTile << "u;\n"
       << "const uint t_end = min(N1, t_start + " << kLnBcastTile << "u);\n"
       << "const ulong rstep = ulong(N2) * ulong(C);\n"
       << "ulong rbase = ((ulong(b) * ulong(N1) + ulong(t_start)) * ulong(N2) + ulong(rj)) * ulong(C);\n"
       << "if (drop_active) {\n"
       << "  inv_keep = 1.0f / (1.0f - dr);\n"
       << "  const uint koff = (key_batched ? b : 0u) * 2u;\n"
       << "  k0 = rng_key[koff];\n"
       << "  k1 = rng_key[koff + 1u];\n"
       << "  ctr_row_base = (key_batched ? ulong(rj) : (ulong(b) * ulong(N2) + ulong(rj))) * ulong(C);\n"
       << "}\n";
  }
}

void EmitDropScaleInit(std::ostringstream& ss, const char* var_name,
                       const char* col_expr, int width) {
  const std::string vt = (width == 1) ? "float" : (width == 2 ? "float2" : "float4");
  const std::string fn = (width == 1) ? "drop_scale_1"
                                      : (width == 2 ? "drop_scale_2" : "drop_scale_4");
  ss << vt << " " << var_name << " = drop_none ? " << vt << "(1.0f) : (drop_all ? "
     << vt << "(0.0f) : " << fn << "(k0, k1, ctr_row_base + ulong(" << col_expr
     << "), dr, inv_keep));\n";
}

const mx::fast::CustomKernelFunction& GetDropResAddLnFwdKernel(
    bool gated, bool act_bf16, bool bias_bf16, bool gbias_bf16, bool param_bf16,
    int bcast_mode, bool has_bias, bool has_gbias, int c_kind) {
  std::string name = gated ? "mjevo_gdra_ln_fwd_" : "mjevo_dra_ln_fwd_";
  name += act_bf16 ? "b" : "f";
  if (has_bias) name += bias_bf16 ? "b" : "f"; else name += "n";
  if (gated) {
    if (has_gbias) name += gbias_bf16 ? "b" : "f"; else name += "n";
  }
  name += param_bf16 ? "b" : "f";
  name += "_m" + std::to_string(bcast_mode) + "_" + DropLnVariantTag(c_kind);

  std::vector<std::string> inputs = {"residual", "x"};
  if (has_bias) inputs.push_back("bias");
  if (gated) {
    inputs.push_back("gate");
    if (has_gbias) inputs.push_back("gate_bias");
  }
  inputs.push_back("gamma");
  inputs.push_back("beta");
  inputs.push_back("rng_key");
  inputs.push_back("drop_arr");
  inputs.push_back("eps_arr");

  const std::string Ta = act_bf16 ? "bf16" : "float";
  const bool is_wide = (c_kind == -2);
  const bool tiled = IsDropLnTiled(c_kind, bcast_mode);

  std::ostringstream ss;
  EmitDropLnSetup(ss, "residual_shape", bcast_mode, is_wide, tiled);

  auto emit_fwd_raw_vec = [&](const char* out_var, const char* col_expr,
                              const char* sc_expr, const char* bv_expr,
                              const char* gbv_expr, int width) {
    const std::string vt = (width == 2) ? "float2" : "float4";
    const std::string ld = (width == 2) ? "load_f2" : "load_f4";
    const std::string sg = (width == 2) ? "sigmoid_f2" : "sigmoid_f4";
    ss << vt << " " << out_var << ";\n"
       << "if (drop_all) {\n"
       << "  " << out_var << " = " << ld << "(rr + " << col_expr << ");\n"
       << "} else {\n"
       << "  " << vt << " xv_ = " << ld << "(xr + " << col_expr << ")";
    if (has_bias) ss << " + " << bv_expr;
    ss << ";\n";
    if (gated) {
      ss << "  " << vt << " gv_ = " << ld << "(gr + " << col_expr << ")";
      if (has_gbias) ss << " + " << gbv_expr;
      ss << ";\n"
         << "  " << vt << " hv_ = xv_ * " << sg << "(gv_);\n"
         << "  " << out_var << " = " << ld << "(rr + " << col_expr
         << ") + (drop_none ? hv_ : (hv_ * " << sc_expr << "));\n";
    } else {
      ss << "  " << out_var << " = " << ld << "(rr + " << col_expr
         << ") + (drop_none ? xv_ : (xv_ * " << sc_expr << "));\n";
    }
    ss << "}\n";
  };

  auto emit_row_ptrs = [&]() {
    ss << "const device " << Ta << "* rr = residual + rbase;\n"
       << "const device " << Ta << "* xr = x + rbase;\n";
    if (gated) ss << "const device " << Ta << "* gr = gate + rbase;\n";
    ss << "device " << Ta << "* ro = res_out + rbase;\n"
       << "device " << Ta << "* lo = ln_out + rbase;\n";
  };

  if (c_kind == -2) {
    emit_row_ptrs();
    ss << "threadgroup float sm_mean[4];\n"
       << "threadgroup float sm_var[4];\n"
       << "float s = 0.0f;\n"
       << "for (uint col = tid * 4u; col < C; col += 512u) {\n";
    EmitDropScaleInit(ss, "sc", "col", 4);
    emit_fwd_raw_vec("raw", "col", "sc", "load_f4(bias + col)",
                     "load_f4(gate_bias + col)", 4);
    ss << "  float4 v = store_round_v4(ro + col, raw);\n"
       << "  s += (v[0] + v[1]) + (v[2] + v[3]);\n"
       << "}\n"
       << "s = simd_sum(s);\n"
       << "if (lane == 0u) sm_mean[sg] = s;\n"
       << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "const float mean = ((sm_mean[0] + sm_mean[1]) + (sm_mean[2] + sm_mean[3])) * invC;\n"
       << "float vs = 0.0f;\n"
       << "for (uint col = tid * 4u; col < C; col += 512u) {\n"
       << "  float4 d = load_f4(ro + col) - mean;\n"
       << "  vs += (d[0]*d[0] + d[1]*d[1]) + (d[2]*d[2] + d[3]*d[3]);\n"
       << "}\n"
       << "vs = simd_sum(vs);\n"
       << "if (lane == 0u) sm_var[sg] = vs;\n"
       << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "const float rstd = rsqrt(((sm_var[0] + sm_var[1]) + (sm_var[2] + sm_var[3])) * invC + eps_val);\n"
       << "for (uint col = tid * 4u; col < C; col += 512u) {\n"
       << "  float4 d = load_f4(ro + col) - mean;\n"
       << "  store_v4(lo + col, d * rstd * load_f4(gamma + col) + load_f4(beta + col));\n"
       << "}\n";
  } else if (c_kind == 64 || c_kind == 128) {
    const int width = (c_kind == 64) ? 2 : 4;
    const std::string vt = (width == 2) ? "float2" : "float4";
    const std::string ld = (width == 2) ? "load_f2" : "load_f4";
    const std::string sr = (width == 2) ? "store_round_v2" : "store_round_v4";
    const std::string st = (width == 2) ? "store_v2" : "store_v4";
    ss << "const uint col0 = lane * " << width << "u;\n"
       << "const " << vt << " gam0 = " << ld << "(gamma + col0);\n"
       << "const " << vt << " bet0 = " << ld << "(beta + col0);\n";
    if (has_bias) {
      ss << vt << " bv0 = " << vt << "(0.0f);\n"
         << "if (!drop_all) bv0 = " << ld << "(bias + col0);\n";
    }
    if (gated && has_gbias) {
      ss << vt << " gbv0 = " << vt << "(0.0f);\n"
         << "if (!drop_all) gbv0 = " << ld << "(gate_bias + col0);\n";
    }
    EmitDropScaleInit(ss, "sc0", "col0", width);
    if (tiled) ss << "for (uint t = t_start; t < t_end; ++t, rbase += rstep) {\n";
    emit_row_ptrs();
    emit_fwd_raw_vec("raw0", "col0", "sc0", "bv0", "gbv0", width);
    ss << vt << " v0 = " << sr << "(ro + col0, raw0);\n";
    if (width == 2) {
      ss << "float mean = simd_sum(v0[0] + v0[1]) * (1.0f / 64.0f);\n"
         << "float2 d0 = v0 - mean;\n"
         << "float rstd = rsqrt(simd_sum(d0[0]*d0[0] + d0[1]*d0[1]) * (1.0f / 64.0f) + eps_val);\n";
    } else {
      ss << "float mean = simd_sum((v0[0] + v0[1]) + (v0[2] + v0[3])) * (1.0f / 128.0f);\n"
         << "float4 d0 = v0 - mean;\n"
         << "float rstd = rsqrt(simd_sum((d0[0]*d0[0] + d0[1]*d0[1]) + (d0[2]*d0[2] + d0[3]*d0[3])) * (1.0f / 128.0f) + eps_val);\n";
    }
    ss << st << "(lo + col0, d0 * rstd * gam0 + bet0);\n";
    if (tiled) ss << "}\n";
  } else if (c_kind == 256 || c_kind == 384) {
    const int nchunks = c_kind / 128;
    ss << "const uint col0 = lane * 4u;\n";
    for (int k = 1; k < nchunks; ++k) {
      ss << "const uint col" << k << " = col0 + " << (k * 128) << "u;\n";
    }
    for (int k = 0; k < nchunks; ++k) {
      const std::string sn = "sc" + std::to_string(k);
      const std::string cn = "col" + std::to_string(k);
      EmitDropScaleInit(ss, sn.c_str(), cn.c_str(), 4);
    }
    if (tiled) ss << "for (uint t = t_start; t < t_end; ++t, rbase += rstep) {\n";
    emit_row_ptrs();
    for (int k = 0; k < nchunks; ++k) {
      const std::string rn = "raw" + std::to_string(k);
      const std::string cn = "col" + std::to_string(k);
      const std::string sn = "sc" + std::to_string(k);
      const std::string bvn = "load_f4(bias + " + cn + ")";
      const std::string gbvn = "load_f4(gate_bias + " + cn + ")";
      emit_fwd_raw_vec(rn.c_str(), cn.c_str(), sn.c_str(), bvn.c_str(),
                       gbvn.c_str(), 4);
      ss << "float4 v" << k << " = store_round_v4(ro + " << cn << ", " << rn << ");\n";
    }
    ss << "float s = ";
    for (int k = 0; k < nchunks; ++k) {
      if (k > 0) ss << " + ";
      ss << "((v" << k << "[0] + v" << k << "[1]) + (v" << k << "[2] + v" << k << "[3]))";
    }
    ss << ";\n"
       << "float mean = simd_sum(s) * (1.0f / " << c_kind << ".0f);\n";
    for (int k = 0; k < nchunks; ++k) {
      ss << "float4 d" << k << " = v" << k << " - mean;\n";
    }
    ss << "float vs = ";
    for (int k = 0; k < nchunks; ++k) {
      if (k > 0) ss << " + ";
      ss << "((d" << k << "[0]*d" << k << "[0] + d" << k << "[1]*d" << k
         << "[1]) + (d" << k << "[2]*d" << k << "[2] + d" << k << "[3]*d" << k << "[3]))";
    }
    ss << ";\n"
       << "float rstd = rsqrt(simd_sum(vs) * (1.0f / " << c_kind << ".0f) + eps_val);\n";
    for (int k = 0; k < nchunks; ++k) {
      const std::string cn = "col" + std::to_string(k);
      ss << "store_v4(lo + " << cn << ", d" << k << " * rstd * load_f4(gamma + "
         << cn << ") + load_f4(beta + " << cn << "));\n";
    }
    if (tiled) ss << "}\n";
  } else if (c_kind == 512) {
    emit_row_ptrs();
    ss << "float4 vx[4]; float s = 0.0f; uint k = 0u;\n"
       << "for (uint col = lane * 4u; col < C; col += 128u, ++k) {\n";
    EmitDropScaleInit(ss, "sc", "col", 4);
    emit_fwd_raw_vec("raw", "col", "sc", "load_f4(bias + col)",
                     "load_f4(gate_bias + col)", 4);
    ss << "  float4 v = store_round_v4(ro + col, raw);\n"
       << "  vx[k] = v; s += (v[0] + v[1]) + (v[2] + v[3]);\n"
       << "}\n"
       << "float mean = simd_sum(s) * invC;\n"
       << "float vs = 0.0f; k = 0u;\n"
       << "for (uint col = lane * 4u; col < C; col += 128u, ++k) {\n"
       << "  float4 d = vx[k] - mean; vx[k] = d;\n"
       << "  vs += (d[0]*d[0] + d[1]*d[1]) + (d[2]*d[2] + d[3]*d[3]);\n"
       << "}\n"
       << "float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
       << "k = 0u;\n"
       << "for (uint col = lane * 4u; col < C; col += 128u, ++k)\n"
       << "  store_v4(lo + col, vx[k] * rstd * load_f4(gamma + col) + load_f4(beta + col));\n";
  } else if (c_kind == 513) {
    emit_row_ptrs();
    ss << "float s = 0.0f;\n"
       << "for (uint col = lane * 4u; col < C; col += 128u) {\n";
    EmitDropScaleInit(ss, "sc", "col", 4);
    emit_fwd_raw_vec("raw", "col", "sc", "load_f4(bias + col)",
                     "load_f4(gate_bias + col)", 4);
    ss << "  float4 v = store_round_v4(ro + col, raw);\n"
       << "  s += (v[0] + v[1]) + (v[2] + v[3]);\n"
       << "}\n"
       << "float mean = simd_sum(s) * invC;\n"
       << "float vs = 0.0f;\n"
       << "for (uint col = lane * 4u; col < C; col += 128u) {\n"
       << "  float4 d = load_f4(ro + col) - mean;\n"
       << "  vs += (d[0]*d[0] + d[1]*d[1]) + (d[2]*d[2] + d[3]*d[3]);\n"
       << "}\n"
       << "float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
       << "for (uint col = lane * 4u; col < C; col += 128u) {\n"
       << "  float4 d = load_f4(ro + col) - mean;\n"
       << "  store_v4(lo + col, d * rstd * load_f4(gamma + col) + load_f4(beta + col));\n"
       << "}\n";
  } else {
    emit_row_ptrs();
    auto emit_scalar_raw = [&]() {
      ss << "  float raw;\n"
         << "  if (drop_all) {\n"
         << "    raw = float(rr[col]);\n"
         << "  } else {\n"
         << "    float xv_ = float(xr[col])";
      if (has_bias) ss << " + float(bias[col])";
      ss << ";\n";
      if (gated) {
        ss << "    float gv_ = float(gr[col])";
        if (has_gbias) ss << " + float(gate_bias[col])";
        ss << ";\n"
           << "    float hv_ = xv_ * sigmoid_f32(gv_);\n"
           << "    raw = float(rr[col]) + (drop_none ? hv_ : (hv_ * sc));\n";
      } else {
        ss << "    raw = float(rr[col]) + (drop_none ? xv_ : (xv_ * sc));\n";
      }
      ss << "  }\n";
    };
    ss << "if (C <= 512u) {\n"
       << "  float vx[16]; float s = 0.0f; uint k = 0u;\n"
       << "  for (uint col = lane; col < C; col += 32u, ++k) {\n";
    EmitDropScaleInit(ss, "sc", "col", 1);
    emit_scalar_raw();
    ss << "    " << Ta << " q = " << Ta << "(raw);\n"
       << "    ro[col] = q; float v = float(q); vx[k] = v; s += v;\n"
       << "  }\n"
       << "  float mean = simd_sum(s) * invC;\n"
       << "  float vs = 0.0f; k = 0u;\n"
       << "  for (uint col = lane; col < C; col += 32u, ++k) { float d = vx[k] - mean; vx[k] = d; vs += d * d; }\n"
       << "  float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
       << "  k = 0u;\n"
       << "  for (uint col = lane; col < C; col += 32u, ++k)\n"
       << "    lo[col] = " << Ta << "(vx[k] * rstd * float(gamma[col]) + float(beta[col]));\n"
       << "  return;\n"
       << "}\n"
       << "float s = 0.0f;\n"
       << "for (uint col = lane; col < C; col += 32u) {\n";
    EmitDropScaleInit(ss, "sc", "col", 1);
    emit_scalar_raw();
    ss << "  " << Ta << " q = " << Ta << "(raw); ro[col] = q; s += float(q);\n"
       << "}\n"
       << "float mean = simd_sum(s) * invC;\n"
       << "float vs = 0.0f;\n"
       << "for (uint col = lane; col < C; col += 32u) { float d = float(ro[col]) - mean; vs += d * d; }\n"
       << "float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
       << "for (uint col = lane; col < C; col += 32u)\n"
       << "  lo[col] = " << Ta << "((float(ro[col]) - mean) * rstd * float(gamma[col]) + float(beta[col]));\n";
  }
  return GetCachedKernel(name, inputs, {"res_out", "ln_out"}, ss.str());
}

const mx::fast::CustomKernelFunction& GetDropResAddLnBwdKernel(
    bool gated, bool act_bf16, bool bias_bf16, bool gbias_bf16, bool param_bf16,
    int bcast_mode, bool has_bias, bool has_gbias, int c_kind) {
  std::string name = gated ? "mjevo_gdra_ln_bwd_" : "mjevo_dra_ln_bwd_";
  name += act_bf16 ? "b" : "f";
  if (gated) {
    if (has_bias) name += bias_bf16 ? "b" : "f"; else name += "n";
    if (has_gbias) name += gbias_bf16 ? "b" : "f"; else name += "n";
  }
  name += param_bf16 ? "b" : "f";
  name += "_m" + std::to_string(bcast_mode) + "_" + DropLnVariantTag(c_kind);

  std::vector<std::string> inputs = {"d_res_out", "d_ln_out", "res_out"};
  if (gated) {
    inputs.push_back("x");
    if (has_bias) inputs.push_back("bias");
    inputs.push_back("gate");
    if (has_gbias) inputs.push_back("gate_bias");
  }
  inputs.push_back("gamma");
  inputs.push_back("rng_key");
  inputs.push_back("drop_arr");
  inputs.push_back("eps_arr");

  std::vector<std::string> outputs = {"d_residual", "dx"};
  if (gated) outputs.push_back("dgate");

  const std::string Ta = act_bf16 ? "bf16" : "float";
  const bool is_wide = (c_kind == -2);
  const bool tiled = IsDropLnTiled(c_kind, bcast_mode);

  std::ostringstream ss;
  EmitDropLnSetup(ss, "res_out_shape", bcast_mode, is_wide, tiled);

  auto emit_row_ptrs = [&]() {
    ss << "const device " << Ta << "* dro = d_res_out + rbase;\n"
       << "const device " << Ta << "* dlo = d_ln_out + rbase;\n"
       << "const device " << Ta << "* ro = res_out + rbase;\n";
    if (gated) {
      ss << "const device " << Ta << "* xr = x + rbase;\n"
         << "const device " << Ta << "* gr = gate + rbase;\n";
    }
    ss << "device " << Ta << "* dres = d_residual + rbase;\n"
       << "device " << Ta << "* dxr = dx + rbase;\n";
    if (gated) ss << "device " << Ta << "* dgr = dgate + rbase;\n";
  };

  auto emit_bwd_write_vec = [&](const char* dtot_expr, const char* col_expr,
                                const char* sc_expr, const char* bv_expr,
                                const char* gbv_expr, int width) {
    const std::string vt = (width == 2) ? "float2" : "float4";
    const std::string ld = (width == 2) ? "load_f2" : "load_f4";
    const std::string st = (width == 2) ? "store_v2" : "store_v4";
    const std::string sg = (width == 2) ? "sigmoid_f2" : "sigmoid_f4";
    ss << st << "(dres + " << col_expr << ", " << dtot_expr << ");\n";
    if (!gated) {
      ss << st << "(dxr + " << col_expr << ", drop_all ? " << vt
         << "(0.0f) : (drop_none ? (" << dtot_expr << ") : ((" << dtot_expr
         << ") * " << sc_expr << ")));\n";
    } else {
      ss << "if (drop_all) {\n"
         << "  " << st << "(dxr + " << col_expr << ", " << vt << "(0.0f));\n"
         << "  " << st << "(dgr + " << col_expr << ", " << vt << "(0.0f));\n"
         << "} else {\n"
         << "  " << vt << " dh_ = drop_none ? (" << dtot_expr << ") : (("
         << dtot_expr << ") * " << sc_expr << ");\n"
         << "  " << vt << " xv_ = " << ld << "(xr + " << col_expr << ")";
      if (has_bias) ss << " + " << bv_expr;
      ss << ";\n"
         << "  " << vt << " gv_ = " << ld << "(gr + " << col_expr << ")";
      if (has_gbias) ss << " + " << gbv_expr;
      ss << ";\n"
         << "  " << vt << " g_ = " << sg << "(gv_);\n"
         << "  " << st << "(dxr + " << col_expr << ", dh_ * g_);\n"
         << "  " << st << "(dgr + " << col_expr << ", dh_ * xv_ * g_ * (1.0f - g_));\n"
         << "}\n";
    }
  };

  if (c_kind == -2) {
    emit_row_ptrs();
    ss << "threadgroup float sm_mean[4];\n"
       << "threadgroup float sm_var[4];\n"
       << "threadgroup float sm_c1[4];\n"
       << "threadgroup float sm_c2[4];\n"
       << "float s = 0.0f;\n"
       << "for (uint col = tid * 4u; col < C; col += 512u) { float4 v = load_f4(ro + col); s += (v[0] + v[1]) + (v[2] + v[3]); }\n"
       << "s = simd_sum(s);\n"
       << "if (lane == 0u) sm_mean[sg] = s;\n"
       << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "const float mean = ((sm_mean[0] + sm_mean[1]) + (sm_mean[2] + sm_mean[3])) * invC;\n"
       << "float vs = 0.0f;\n"
       << "for (uint col = tid * 4u; col < C; col += 512u) {\n"
       << "  float4 d = load_f4(ro + col) - mean;\n"
       << "  vs += (d[0]*d[0] + d[1]*d[1]) + (d[2]*d[2] + d[3]*d[3]);\n"
       << "}\n"
       << "vs = simd_sum(vs);\n"
       << "if (lane == 0u) sm_var[sg] = vs;\n"
       << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "const float rstd = rsqrt(((sm_var[0] + sm_var[1]) + (sm_var[2] + sm_var[3])) * invC + eps_val);\n"
       << "float s1 = 0.0f, s2 = 0.0f;\n"
       << "for (uint col = tid * 4u; col < C; col += 512u) {\n"
       << "  float4 xh = (load_f4(ro + col) - mean) * rstd;\n"
       << "  float4 gs = load_f4(dlo + col) * load_f4(gamma + col);\n"
       << "  s1 += (gs[0] + gs[1]) + (gs[2] + gs[3]);\n"
       << "  s2 += (gs[0]*xh[0] + gs[1]*xh[1]) + (gs[2]*xh[2] + gs[3]*xh[3]);\n"
       << "}\n"
       << "s1 = simd_sum(s1); s2 = simd_sum(s2);\n"
       << "if (lane == 0u) { sm_c1[sg] = s1; sm_c2[sg] = s2; }\n"
       << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "const float ln_c1 = ((sm_c1[0] + sm_c1[1]) + (sm_c1[2] + sm_c1[3])) * invC;\n"
       << "const float ln_c2 = ((sm_c2[0] + sm_c2[1]) + (sm_c2[2] + sm_c2[3])) * invC;\n"
       << "for (uint col = tid * 4u; col < C; col += 512u) {\n"
       << "  float4 xh = (load_f4(ro + col) - mean) * rstd;\n"
       << "  float4 gs = load_f4(dlo + col) * load_f4(gamma + col);\n"
       << "  float4 dtot = load_f4(dro + col) + rstd * (gs - ln_c1 - xh * ln_c2);\n";
    EmitDropScaleInit(ss, "sc", "col", 4);
    emit_bwd_write_vec("dtot", "col", "sc", "load_f4(bias + col)",
                       "load_f4(gate_bias + col)", 4);
    ss << "}\n";
  } else if (c_kind == 64 || c_kind == 128) {
    const int width = (c_kind == 64) ? 2 : 4;
    const std::string vt = (width == 2) ? "float2" : "float4";
    const std::string ld = (width == 2) ? "load_f2" : "load_f4";
    ss << "const uint col0 = lane * " << width << "u;\n"
       << "const " << vt << " gam0 = " << ld << "(gamma + col0);\n";
    if (gated && has_bias) {
      ss << vt << " bv0 = " << vt << "(0.0f);\n"
         << "if (!drop_all) bv0 = " << ld << "(bias + col0);\n";
    }
    if (gated && has_gbias) {
      ss << vt << " gbv0 = " << vt << "(0.0f);\n"
         << "if (!drop_all) gbv0 = " << ld << "(gate_bias + col0);\n";
    }
    EmitDropScaleInit(ss, "sc0", "col0", width);
    if (tiled) ss << "for (uint t = t_start; t < t_end; ++t, rbase += rstep) {\n";
    emit_row_ptrs();
    ss << vt << " v0 = " << ld << "(ro + col0);\n";
    if (width == 2) {
      ss << "float mean = simd_sum(v0[0] + v0[1]) * (1.0f / 64.0f);\n"
         << "float2 d0 = v0 - mean;\n"
         << "float rstd = rsqrt(simd_sum(d0[0]*d0[0] + d0[1]*d0[1]) * (1.0f / 64.0f) + eps_val);\n"
         << "float2 xh0 = d0 * rstd;\n"
         << "float2 gs0 = load_f2(dlo + col0) * gam0;\n"
         << "float ln_c1 = simd_sum(gs0[0] + gs0[1]) * (1.0f / 64.0f);\n"
         << "float ln_c2 = simd_sum(gs0[0]*xh0[0] + gs0[1]*xh0[1]) * (1.0f / 64.0f);\n"
         << "float2 dtot0 = load_f2(dro + col0) + rstd * (gs0 - ln_c1 - xh0 * ln_c2);\n";
    } else {
      ss << "float mean = simd_sum((v0[0] + v0[1]) + (v0[2] + v0[3])) * (1.0f / 128.0f);\n"
         << "float4 d0 = v0 - mean;\n"
         << "float rstd = rsqrt(simd_sum((d0[0]*d0[0] + d0[1]*d0[1]) + (d0[2]*d0[2] + d0[3]*d0[3])) * (1.0f / 128.0f) + eps_val);\n"
         << "float4 xh0 = d0 * rstd;\n"
         << "float4 gs0 = load_f4(dlo + col0) * gam0;\n"
         << "float ln_c1 = simd_sum((gs0[0] + gs0[1]) + (gs0[2] + gs0[3])) * (1.0f / 128.0f);\n"
         << "float ln_c2 = simd_sum((gs0[0]*xh0[0] + gs0[1]*xh0[1]) + (gs0[2]*xh0[2] + gs0[3]*xh0[3])) * (1.0f / 128.0f);\n"
         << "float4 dtot0 = load_f4(dro + col0) + rstd * (gs0 - ln_c1 - xh0 * ln_c2);\n";
    }
    emit_bwd_write_vec("dtot0", "col0", "sc0", "bv0", "gbv0", width);
    if (tiled) ss << "}\n";
  } else if (c_kind == 256 || c_kind == 384) {
    const int nchunks = c_kind / 128;
    ss << "const uint col0 = lane * 4u;\n";
    for (int k = 1; k < nchunks; ++k) {
      ss << "const uint col" << k << " = col0 + " << (k * 128) << "u;\n";
    }
    for (int k = 0; k < nchunks; ++k) {
      const std::string sn = "sc" + std::to_string(k);
      const std::string cn = "col" + std::to_string(k);
      EmitDropScaleInit(ss, sn.c_str(), cn.c_str(), 4);
    }
    if (tiled) ss << "for (uint t = t_start; t < t_end; ++t, rbase += rstep) {\n";
    emit_row_ptrs();
    for (int k = 0; k < nchunks; ++k) {
      ss << "float4 v" << k << " = load_f4(ro + col" << k << ");\n";
    }
    ss << "float s = ";
    for (int k = 0; k < nchunks; ++k) {
      if (k > 0) ss << " + ";
      ss << "((v" << k << "[0] + v" << k << "[1]) + (v" << k << "[2] + v" << k << "[3]))";
    }
    ss << ";\n"
       << "float mean = simd_sum(s) * (1.0f / " << c_kind << ".0f);\n";
    for (int k = 0; k < nchunks; ++k) {
      ss << "float4 d" << k << " = v" << k << " - mean;\n";
    }
    ss << "float vs = ";
    for (int k = 0; k < nchunks; ++k) {
      if (k > 0) ss << " + ";
      ss << "((d" << k << "[0]*d" << k << "[0] + d" << k << "[1]*d" << k
         << "[1]) + (d" << k << "[2]*d" << k << "[2] + d" << k << "[3]*d" << k << "[3]))";
    }
    ss << ";\n"
       << "float rstd = rsqrt(simd_sum(vs) * (1.0f / " << c_kind << ".0f) + eps_val);\n";
    for (int k = 0; k < nchunks; ++k) {
      ss << "float4 xh" << k << " = d" << k << " * rstd;\n"
         << "float4 gs" << k << " = load_f4(dlo + col" << k
         << ") * load_f4(gamma + col" << k << ");\n";
    }
    ss << "float s1 = ";
    for (int k = 0; k < nchunks; ++k) {
      if (k > 0) ss << " + ";
      ss << "((gs" << k << "[0] + gs" << k << "[1]) + (gs" << k << "[2] + gs" << k << "[3]))";
    }
    ss << ";\n"
       << "float s2 = ";
    for (int k = 0; k < nchunks; ++k) {
      if (k > 0) ss << " + ";
      ss << "((gs" << k << "[0]*xh" << k << "[0] + gs" << k << "[1]*xh" << k
         << "[1]) + (gs" << k << "[2]*xh" << k << "[2] + gs" << k << "[3]*xh" << k << "[3]))";
    }
    ss << ";\n"
       << "float ln_c1 = simd_sum(s1) * (1.0f / " << c_kind << ".0f);\n"
       << "float ln_c2 = simd_sum(s2) * (1.0f / " << c_kind << ".0f);\n";
    for (int k = 0; k < nchunks; ++k) {
      const std::string cn = "col" + std::to_string(k);
      const std::string sn = "sc" + std::to_string(k);
      const std::string dtn = "dtot" + std::to_string(k);
      const std::string bvn = "load_f4(bias + " + cn + ")";
      const std::string gbvn = "load_f4(gate_bias + " + cn + ")";
      ss << "float4 " << dtn << " = load_f4(dro + " << cn
         << ") + rstd * (gs" << k << " - ln_c1 - xh" << k << " * ln_c2);\n";
      emit_bwd_write_vec(dtn.c_str(), cn.c_str(), sn.c_str(), bvn.c_str(),
                         gbvn.c_str(), 4);
    }
    if (tiled) ss << "}\n";
  } else if (c_kind == 512) {
    emit_row_ptrs();
    ss << "float4 xh[4], gs[4]; float s = 0.0f; uint k = 0u;\n"
       << "for (uint col = lane * 4u; col < C; col += 128u, ++k) {\n"
       << "  float4 v = load_f4(ro + col); xh[k] = v; s += (v[0] + v[1]) + (v[2] + v[3]);\n"
       << "}\n"
       << "float mean = simd_sum(s) * invC;\n"
       << "float vs = 0.0f; k = 0u;\n"
       << "for (uint col = lane * 4u; col < C; col += 128u, ++k) {\n"
       << "  float4 d = xh[k] - mean; xh[k] = d;\n"
       << "  vs += (d[0]*d[0] + d[1]*d[1]) + (d[2]*d[2] + d[3]*d[3]);\n"
       << "}\n"
       << "float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
       << "float s1 = 0.0f, s2 = 0.0f; k = 0u;\n"
       << "for (uint col = lane * 4u; col < C; col += 128u, ++k) {\n"
       << "  float4 xhi = xh[k] * rstd;\n"
       << "  float4 gsi = load_f4(dlo + col) * load_f4(gamma + col);\n"
       << "  xh[k] = xhi; gs[k] = gsi;\n"
       << "  s1 += (gsi[0] + gsi[1]) + (gsi[2] + gsi[3]);\n"
       << "  s2 += (gsi[0]*xhi[0] + gsi[1]*xhi[1]) + (gsi[2]*xhi[2] + gsi[3]*xhi[3]);\n"
       << "}\n"
       << "float ln_c1 = simd_sum(s1) * invC, ln_c2 = simd_sum(s2) * invC;\n"
       << "k = 0u;\n"
       << "for (uint col = lane * 4u; col < C; col += 128u, ++k) {\n"
       << "  float4 dtot = load_f4(dro + col) + rstd * (gs[k] - ln_c1 - xh[k] * ln_c2);\n";
    EmitDropScaleInit(ss, "sc", "col", 4);
    emit_bwd_write_vec("dtot", "col", "sc", "load_f4(bias + col)",
                       "load_f4(gate_bias + col)", 4);
    ss << "}\n";
  } else if (c_kind == 513) {
    emit_row_ptrs();
    ss << "float s = 0.0f;\n"
       << "for (uint col = lane * 4u; col < C; col += 128u) { float4 v = load_f4(ro + col); s += (v[0] + v[1]) + (v[2] + v[3]); }\n"
       << "float mean = simd_sum(s) * invC;\n"
       << "float vs = 0.0f;\n"
       << "for (uint col = lane * 4u; col < C; col += 128u) {\n"
       << "  float4 d = load_f4(ro + col) - mean;\n"
       << "  vs += (d[0]*d[0] + d[1]*d[1]) + (d[2]*d[2] + d[3]*d[3]);\n"
       << "}\n"
       << "float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
       << "float s1 = 0.0f, s2 = 0.0f;\n"
       << "for (uint col = lane * 4u; col < C; col += 128u) {\n"
       << "  float4 xhi = (load_f4(ro + col) - mean) * rstd;\n"
       << "  float4 gsi = load_f4(dlo + col) * load_f4(gamma + col);\n"
       << "  s1 += (gsi[0] + gsi[1]) + (gsi[2] + gsi[3]);\n"
       << "  s2 += (gsi[0]*xhi[0] + gsi[1]*xhi[1]) + (gsi[2]*xhi[2] + gsi[3]*xhi[3]);\n"
       << "}\n"
       << "float ln_c1 = simd_sum(s1) * invC, ln_c2 = simd_sum(s2) * invC;\n"
       << "for (uint col = lane * 4u; col < C; col += 128u) {\n"
       << "  float4 xhi = (load_f4(ro + col) - mean) * rstd;\n"
       << "  float4 gsi = load_f4(dlo + col) * load_f4(gamma + col);\n"
       << "  float4 dtot = load_f4(dro + col) + rstd * (gsi - ln_c1 - xhi * ln_c2);\n";
    EmitDropScaleInit(ss, "sc", "col", 4);
    emit_bwd_write_vec("dtot", "col", "sc", "load_f4(bias + col)",
                       "load_f4(gate_bias + col)", 4);
    ss << "}\n";
  } else {
    emit_row_ptrs();
    auto emit_scalar_write = [&]() {
      EmitDropScaleInit(ss, "sc", "col", 1);
      ss << "  dres[col] = " << Ta << "(dtot);\n";
      if (!gated) {
        ss << "  dxr[col] = " << Ta
           << "(drop_all ? 0.0f : (drop_none ? dtot : (dtot * sc)));\n";
      } else {
        ss << "  if (drop_all) {\n"
           << "    dxr[col] = " << Ta << "(0.0f);\n"
           << "    dgr[col] = " << Ta << "(0.0f);\n"
           << "  } else {\n"
           << "    float dh_ = drop_none ? dtot : (dtot * sc);\n"
           << "    float xv_ = float(xr[col])";
        if (has_bias) ss << " + float(bias[col])";
        ss << ";\n"
           << "    float gv_ = float(gr[col])";
        if (has_gbias) ss << " + float(gate_bias[col])";
        ss << ";\n"
           << "    float g_ = sigmoid_f32(gv_);\n"
           << "    dxr[col] = " << Ta << "(dh_ * g_);\n"
           << "    dgr[col] = " << Ta << "(dh_ * xv_ * g_ * (1.0f - g_));\n"
           << "  }\n";
      }
    };
    ss << "if (C <= 512u) {\n"
       << "  float xh[16], gs[16]; float s = 0.0f; uint k = 0u;\n"
       << "  for (uint col = lane; col < C; col += 32u, ++k) { float v = float(ro[col]); xh[k] = v; s += v; }\n"
       << "  float mean = simd_sum(s) * invC;\n"
       << "  float vs = 0.0f; k = 0u;\n"
       << "  for (uint col = lane; col < C; col += 32u, ++k) { float d = xh[k] - mean; xh[k] = d; vs += d * d; }\n"
       << "  float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
       << "  float s1 = 0.0f, s2 = 0.0f; k = 0u;\n"
       << "  for (uint col = lane; col < C; col += 32u, ++k) {\n"
       << "    float xhi = xh[k] * rstd, gsi = float(dlo[col]) * float(gamma[col]);\n"
       << "    xh[k] = xhi; gs[k] = gsi; s1 += gsi; s2 += gsi * xhi;\n"
       << "  }\n"
       << "  float ln_c1 = simd_sum(s1) * invC, ln_c2 = simd_sum(s2) * invC;\n"
       << "  k = 0u;\n"
       << "  for (uint col = lane; col < C; col += 32u, ++k) {\n"
       << "    float dtot = float(dro[col]) + rstd * (gs[k] - ln_c1 - xh[k] * ln_c2);\n";
    emit_scalar_write();
    ss << "  }\n"
       << "  return;\n"
       << "}\n"
       << "float s = 0.0f;\n"
       << "for (uint col = lane; col < C; col += 32u) s += float(ro[col]);\n"
       << "float mean = simd_sum(s) * invC;\n"
       << "float vs = 0.0f;\n"
       << "for (uint col = lane; col < C; col += 32u) { float d = float(ro[col]) - mean; vs += d * d; }\n"
       << "float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
       << "float s1 = 0.0f, s2 = 0.0f;\n"
       << "for (uint col = lane; col < C; col += 32u) {\n"
       << "  float xhi = (float(ro[col]) - mean) * rstd;\n"
       << "  float gsi = float(dlo[col]) * float(gamma[col]);\n"
       << "  s1 += gsi; s2 += gsi * xhi;\n"
       << "}\n"
       << "float ln_c1 = simd_sum(s1) * invC, ln_c2 = simd_sum(s2) * invC;\n"
       << "for (uint col = lane; col < C; col += 32u) {\n"
       << "  float xhi = (float(ro[col]) - mean) * rstd;\n"
       << "  float gsi = float(dlo[col]) * float(gamma[col]);\n"
       << "  float dtot = float(dro[col]) + rstd * (gsi - ln_c1 - xhi * ln_c2);\n";
    emit_scalar_write();
    ss << "}\n";
  }
  return GetCachedKernel(name, inputs, outputs, ss.str());
}

std::vector<mx::array> LaunchDropResAddLnFwdImpl(
    bool gated,
    const mx::array& res_in,
    const mx::array& x_in,
    const mx::array& bias_in,
    const mx::array* gate_in,
    const mx::array* gbias_in,
    const mx::array& gamma_in,
    const mx::array& beta_in,
    const mx::array& key_in,
    const mx::array& drop_in,
    const mx::array& eps_in,
    int bcast_mode,
    bool has_bias,
    bool has_gate_bias,
    const char* who) {
  CheckSameShape(res_in, x_in, who, "x");
  CheckFloatDtype(res_in, who, "residual");
  CheckFloatDtype(x_in, who, "x");
  if (gated) {
    CheckSameShape(res_in, *gate_in, who, "gate");
    CheckFloatDtype(*gate_in, who, "gate");
  }
  CheckFloatDtype(gamma_in, who, "gamma");
  CheckFloatDtype(beta_in, who, "beta");
  const DropDims d = ParseDropDims(res_in.shape(), bcast_mode, who);
  if (has_bias) {
    CheckFloatDtype(bias_in, who, "bias");
    if (bias_in.size() != static_cast<size_t>(d.C)) {
      throw std::invalid_argument(std::string(who) + ": bias must have C elements");
    }
  }
  if (gated && has_gate_bias) {
    CheckFloatDtype(*gbias_in, who, "gate_bias");
    if (gbias_in->size() != static_cast<size_t>(d.C)) {
      throw std::invalid_argument(std::string(who) + ": gate_bias must have C elements");
    }
  }
  if (gamma_in.size() != static_cast<size_t>(d.C) ||
      beta_in.size() != static_cast<size_t>(d.C)) {
    throw std::invalid_argument(std::string(who) + ": gamma and beta must have C elements");
  }
  auto [key_2d, batched_key] = PrepareRngKey(key_in, d.B, who);
  const mx::array drop_arr = PrepareScalar1DF32(drop_in, who, "drop_rate");
  const mx::array eps_arr = PrepareScalar1DF32(eps_in, who, "eps");
  const mx::Dtype dt = res_in.dtype();
  if (d.M == 0 || d.C == 0) {
    return {mx::zeros(d.orig_shape, dt), mx::zeros(d.orig_shape, dt)};
  }
  const mx::Shape s4{static_cast<int>(d.B), static_cast<int>(d.N1),
                     static_cast<int>(d.N2), static_cast<int>(d.C)};
  mx::array res4 = mx::reshape(AsContigAct(res_in, dt), s4);
  mx::array x4 = mx::reshape(AsContigAct(x_in, dt), s4);
  std::optional<mx::array> g4;
  if (gated) g4 = mx::reshape(AsContigAct(*gate_in, dt), s4);

  if (d.M < 4 || d.C < 8) {
    const int C = static_cast<int>(d.C);
    mx::array xv = (x4.dtype() == mx::float32) ? x4 : mx::astype(x4, mx::float32);
    if (has_bias) {
      mx::array bf = mx::reshape(
          bias_in.dtype() == mx::float32 ? bias_in : mx::astype(bias_in, mx::float32),
          {1, 1, 1, C});
      xv = mx::add(xv, bf);
    }
    if (gated) {
      mx::array gv = (g4->dtype() == mx::float32) ? *g4 : mx::astype(*g4, mx::float32);
      if (has_gate_bias) {
        mx::array gbf = mx::reshape(
            gbias_in->dtype() == mx::float32 ? *gbias_in : mx::astype(*gbias_in, mx::float32),
            {1, 1, 1, C});
        gv = mx::add(gv, gbf);
      }
      xv = mx::multiply(xv, SigmoidFallbackF32(gv));
    }
    mx::array sc = ComputeDropScaleFallback(d, key_2d, batched_key, drop_arr, bcast_mode);
    mx::array drop_all = mx::greater_equal(mx::reshape(drop_arr, {1, 1, 1, 1}),
                                           mx::array(1.0f, mx::float32));
    mx::array delta = mx::where(drop_all, mx::array(0.0f, mx::float32),
                                mx::multiply(xv, sc));
    mx::array rf = (res4.dtype() == mx::float32) ? res4 : mx::astype(res4, mx::float32);
    mx::array ro_sum = mx::add(rf, delta);
    mx::array ro = (ro_sum.dtype() == dt) ? ro_sum : mx::astype(ro_sum, dt);
    mx::array rof = (ro.dtype() == mx::float32) ? ro : mx::astype(ro, mx::float32);
    mx::array gf = mx::reshape(
        gamma_in.dtype() == mx::float32 ? gamma_in : mx::astype(gamma_in, mx::float32),
        {1, 1, 1, C});
    mx::array betaf = mx::reshape(
        beta_in.dtype() == mx::float32 ? beta_in : mx::astype(beta_in, mx::float32),
        {1, 1, 1, C});
    mx::array mean = mx::mean(rof, /*axis=*/-1, /*keepdims=*/true);
    mx::array diff = mx::subtract(rof, mean);
    mx::array var = mx::mean(mx::multiply(diff, diff), /*axis=*/-1, /*keepdims=*/true);
    mx::array rstd = mx::rsqrt(mx::add(var, mx::reshape(eps_arr, {1, 1, 1, 1})));
    mx::array lo = mx::add(mx::multiply(mx::multiply(diff, rstd), gf), betaf);
    if (lo.dtype() != dt) lo = mx::astype(lo, dt);
    return {mx::reshape(ro, d.orig_shape), mx::reshape(lo, d.orig_shape)};
  }

  const int C = static_cast<int>(d.C);
  const bool act_bf16 = (dt == mx::bfloat16);
  const bool bias_bf16 = has_bias ? (bias_in.dtype() == mx::bfloat16) : true;
  const bool gbias_bf16 = (gated && has_gate_bias) ? (gbias_in->dtype() == mx::bfloat16) : true;
  const bool param_bf16 = (gamma_in.dtype() == mx::bfloat16 &&
                           beta_in.dtype() == mx::bfloat16);
  const mx::Dtype pdt = param_bf16 ? mx::bfloat16 : mx::float32;
  mx::array gamma = mx::reshape(AsContigAct(gamma_in, pdt), {C});
  mx::array beta = mx::reshape(AsContigAct(beta_in, pdt), {C});

  std::vector<mx::array> inputs = {res4, x4};
  if (has_bias) inputs.push_back(AsContigParam(bias_in, C));
  if (gated) {
    inputs.push_back(*g4);
    if (has_gate_bias) inputs.push_back(AsContigParam(*gbias_in, C));
  }
  inputs.push_back(gamma);
  inputs.push_back(beta);
  inputs.push_back(key_2d);
  inputs.push_back(drop_arr);
  inputs.push_back(eps_arr);

  const bool vec4 = ((C & 3) == 0);
  const bool wide = (vec4 && C > 512 && d.M <= 4096);
  const int c_kind = DropLnCKind(C, vec4, wide);
  const bool tiled = IsDropLnTiled(c_kind, bcast_mode);
  const auto& fn = GetDropResAddLnFwdKernel(
      gated, act_bf16, bias_bf16, gbias_bf16, param_bf16,
      bcast_mode, has_bias, gated && has_gate_bias, c_kind);

  std::vector<mx::array> outs;
  if (wide) {
    const int64_t grid_x = d.M * 128;
    if (grid_x > std::numeric_limits<int>::max()) {
      throw std::invalid_argument(std::string(who) + ": launch grid exceeds int32");
    }
    outs = fn(inputs, {s4, s4}, {dt, dt},
              {static_cast<int>(grid_x), 1, 1}, {128, 1, 1},
              {}, std::nullopt, false, {});
  } else {
    const int64_t work_rows = ComputeDropLnWorkRows(d, bcast_mode, tiled);
    const int warps = (vec4 && work_rows <= 1024) ? 1 : 4;
    const int64_t tgs = (work_rows + warps - 1) / warps;
    const int64_t tg_threads = warps * 32;
    const int64_t grid_x = tgs * tg_threads;
    if (grid_x > std::numeric_limits<int>::max()) {
      throw std::invalid_argument(std::string(who) + ": launch grid exceeds int32");
    }
    outs = fn(inputs, {s4, s4}, {dt, dt},
              {static_cast<int>(grid_x), 1, 1}, {static_cast<int>(tg_threads), 1, 1},
              {}, std::nullopt, false, {});
  }
  return {mx::reshape(outs[0], d.orig_shape), mx::reshape(outs[1], d.orig_shape)};
}

std::vector<mx::array> LaunchDropResAddLnBwdImpl(
    bool gated,
    const mx::array& dro_in,
    const mx::array& dlo_in,
    const mx::array& ro_in,
    const mx::array* x_in,
    const mx::array* bias_in,
    const mx::array* gate_in,
    const mx::array* gbias_in,
    const mx::array& gamma_in,
    const mx::array& key_in,
    const mx::array& drop_in,
    const mx::array& eps_in,
    int bcast_mode,
    bool has_bias,
    bool has_gate_bias,
    const char* who) {
  CheckSameShape(dro_in, dlo_in, who, "d_ln_out");
  CheckSameShape(dro_in, ro_in, who, "res_out");
  CheckFloatDtype(dro_in, who, "d_res_out");
  CheckFloatDtype(dlo_in, who, "d_ln_out");
  CheckFloatDtype(ro_in, who, "res_out");
  if (gated) {
    CheckSameShape(dro_in, *x_in, who, "x");
    CheckSameShape(dro_in, *gate_in, who, "gate");
    CheckFloatDtype(*x_in, who, "x");
    CheckFloatDtype(*gate_in, who, "gate");
  }
  CheckFloatDtype(gamma_in, who, "gamma");
  const DropDims d = ParseDropDims(dro_in.shape(), bcast_mode, who);
  if (gated && has_bias) {
    CheckFloatDtype(*bias_in, who, "bias");
    if (bias_in->size() != static_cast<size_t>(d.C)) {
      throw std::invalid_argument(std::string(who) + ": bias must have C elements");
    }
  }
  if (gated && has_gate_bias) {
    CheckFloatDtype(*gbias_in, who, "gate_bias");
    if (gbias_in->size() != static_cast<size_t>(d.C)) {
      throw std::invalid_argument(std::string(who) + ": gate_bias must have C elements");
    }
  }
  if (gamma_in.size() != static_cast<size_t>(d.C)) {
    throw std::invalid_argument(std::string(who) + ": gamma must have C elements");
  }
  auto [key_2d, batched_key] = PrepareRngKey(key_in, d.B, who);
  const mx::array drop_arr = PrepareScalar1DF32(drop_in, who, "drop_rate");
  const mx::array eps_arr = PrepareScalar1DF32(eps_in, who, "eps");
  const mx::Dtype dt = dro_in.dtype();
  if (d.M == 0 || d.C == 0) {
    if (gated) {
      return {mx::zeros(d.orig_shape, dt), mx::zeros(d.orig_shape, dt),
              mx::zeros(d.orig_shape, dt)};
    }
    return {mx::zeros(d.orig_shape, dt), mx::zeros(d.orig_shape, dt)};
  }
  const mx::Shape s4{static_cast<int>(d.B), static_cast<int>(d.N1),
                     static_cast<int>(d.N2), static_cast<int>(d.C)};
  mx::array dro4 = mx::reshape(AsContigAct(dro_in, dt), s4);
  mx::array dlo4 = mx::reshape(AsContigAct(dlo_in, dt), s4);
  mx::array ro4 = mx::reshape(AsContigAct(ro_in, dt), s4);
  std::optional<mx::array> x4, g4;
  if (gated) {
    x4 = mx::reshape(AsContigAct(*x_in, dt), s4);
    g4 = mx::reshape(AsContigAct(*gate_in, dt), s4);
  }

  if (d.M < 4 || d.C < 8) {
    const int C = static_cast<int>(d.C);
    mx::array drof = (dro4.dtype() == mx::float32) ? dro4 : mx::astype(dro4, mx::float32);
    mx::array dlof = (dlo4.dtype() == mx::float32) ? dlo4 : mx::astype(dlo4, mx::float32);
    mx::array rof = (ro4.dtype() == mx::float32) ? ro4 : mx::astype(ro4, mx::float32);
    mx::array gf = mx::reshape(
        gamma_in.dtype() == mx::float32 ? gamma_in : mx::astype(gamma_in, mx::float32),
        {1, 1, 1, C});
    mx::array mean = mx::mean(rof, /*axis=*/-1, /*keepdims=*/true);
    mx::array diff = mx::subtract(rof, mean);
    mx::array var = mx::mean(mx::multiply(diff, diff), /*axis=*/-1, /*keepdims=*/true);
    mx::array rstd = mx::rsqrt(mx::add(var, mx::reshape(eps_arr, {1, 1, 1, 1})));
    mx::array xhat = mx::multiply(diff, rstd);
    mx::array gs = mx::multiply(dlof, gf);
    mx::array c1 = mx::mean(gs, /*axis=*/-1, /*keepdims=*/true);
    mx::array c2 = mx::mean(mx::multiply(gs, xhat), /*axis=*/-1, /*keepdims=*/true);
    mx::array dtot = mx::add(
        drof,
        mx::multiply(rstd, mx::subtract(mx::subtract(gs, c1), mx::multiply(xhat, c2))));
    mx::array dres = (dtot.dtype() == dt) ? dtot : mx::astype(dtot, dt);
    mx::array sc = ComputeDropScaleFallback(d, key_2d, batched_key, drop_arr, bcast_mode);
    mx::array zero = mx::array(0.0f, mx::float32);
    mx::array drop_all = mx::greater_equal(mx::reshape(drop_arr, {1, 1, 1, 1}),
                                           mx::array(1.0f, mx::float32));
    mx::array dh = mx::where(drop_all, zero, mx::multiply(dtot, sc));
    if (!gated) {
      mx::array dx = (dh.dtype() == dt) ? dh : mx::astype(dh, dt);
      return {mx::reshape(dres, d.orig_shape), mx::reshape(dx, d.orig_shape)};
    }
    mx::array xv = (x4->dtype() == mx::float32) ? *x4 : mx::astype(*x4, mx::float32);
    mx::array gv = (g4->dtype() == mx::float32) ? *g4 : mx::astype(*g4, mx::float32);
    if (has_bias) {
      mx::array bf = mx::reshape(
          bias_in->dtype() == mx::float32 ? *bias_in : mx::astype(*bias_in, mx::float32),
          {1, 1, 1, C});
      xv = mx::add(xv, bf);
    }
    if (has_gate_bias) {
      mx::array gbf = mx::reshape(
          gbias_in->dtype() == mx::float32 ? *gbias_in : mx::astype(*gbias_in, mx::float32),
          {1, 1, 1, C});
      gv = mx::add(gv, gbf);
    }
    mx::array g = SigmoidFallbackF32(gv);
    mx::array drop_zero = mx::logical_or(drop_all, mx::equal(sc, zero));
    mx::array dx = mx::where(drop_all, zero, mx::multiply(dh, g));
    mx::array dg = mx::where(
        drop_zero, zero,
        mx::multiply(mx::multiply(dx, xv),
                     mx::subtract(mx::array(1.0f, mx::float32), g)));
    if (dx.dtype() != dt) dx = mx::astype(dx, dt);
    if (dg.dtype() != dt) dg = mx::astype(dg, dt);
    return {mx::reshape(dres, d.orig_shape), mx::reshape(dx, d.orig_shape),
            mx::reshape(dg, d.orig_shape)};
  }

  const int C = static_cast<int>(d.C);
  const bool act_bf16 = (dt == mx::bfloat16);
  const bool bias_bf16 = (gated && has_bias) ? (bias_in->dtype() == mx::bfloat16) : true;
  const bool gbias_bf16 = (gated && has_gate_bias) ? (gbias_in->dtype() == mx::bfloat16) : true;
  const bool param_bf16 = (gamma_in.dtype() == mx::bfloat16);
  mx::array gamma = AsContigParam(gamma_in, C);

  std::vector<mx::array> inputs = {dro4, dlo4, ro4};
  if (gated) {
    inputs.push_back(*x4);
    if (has_bias) inputs.push_back(AsContigParam(*bias_in, C));
    inputs.push_back(*g4);
    if (has_gate_bias) inputs.push_back(AsContigParam(*gbias_in, C));
  }
  inputs.push_back(gamma);
  inputs.push_back(key_2d);
  inputs.push_back(drop_arr);
  inputs.push_back(eps_arr);

  const bool vec4 = ((C & 3) == 0);
  const bool wide = (vec4 && C > 512 && d.M <= 4096);
  const int c_kind = DropLnCKind(C, vec4, wide);
  const bool tiled = IsDropLnTiled(c_kind, bcast_mode);
  const auto& fn = GetDropResAddLnBwdKernel(
      gated, act_bf16, bias_bf16, gbias_bf16, param_bf16,
      bcast_mode, gated && has_bias, gated && has_gate_bias, c_kind);

  const std::vector<mx::Shape> out_shapes =
      gated ? std::vector<mx::Shape>{s4, s4, s4} : std::vector<mx::Shape>{s4, s4};
  const std::vector<mx::Dtype> out_dtypes =
      gated ? std::vector<mx::Dtype>{dt, dt, dt} : std::vector<mx::Dtype>{dt, dt};

  std::vector<mx::array> outs;
  if (wide) {
    const int64_t grid_x = d.M * 128;
    if (grid_x > std::numeric_limits<int>::max()) {
      throw std::invalid_argument(std::string(who) + ": launch grid exceeds int32");
    }
    outs = fn(inputs, out_shapes, out_dtypes,
              {static_cast<int>(grid_x), 1, 1}, {128, 1, 1},
              {}, std::nullopt, false, {});
  } else {
    const int64_t work_rows = ComputeDropLnWorkRows(d, bcast_mode, tiled);
    const int warps = (vec4 && work_rows <= 1024) ? 1 : 4;
    const int64_t tgs = (work_rows + warps - 1) / warps;
    const int64_t tg_threads = warps * 32;
    const int64_t grid_x = tgs * tg_threads;
    if (grid_x > std::numeric_limits<int>::max()) {
      throw std::invalid_argument(std::string(who) + ": launch grid exceeds int32");
    }
    outs = fn(inputs, out_shapes, out_dtypes,
              {static_cast<int>(grid_x), 1, 1}, {static_cast<int>(tg_threads), 1, 1},
              {}, std::nullopt, false, {});
  }
  if (gated) {
    return {mx::reshape(outs[0], d.orig_shape),
            mx::reshape(outs[1], d.orig_shape),
            mx::reshape(outs[2], d.orig_shape)};
  }
  return {mx::reshape(outs[0], d.orig_shape),
          mx::reshape(outs[1], d.orig_shape)};
}

}  // namespace

// ============================================================================
// Public entrypoints
// ============================================================================

std::vector<mx::array> FusedDropResAddForward(
    const std::vector<mx::array>& xs,
    float drop_rate,
    int bcast_mode,
    bool has_bias) {
  constexpr const char* kWho = "FusedDropResAddForward";
  if (xs.size() < 4) {
    throw std::invalid_argument("FusedDropResAddForward: expected 4 or 5 inputs");
  }
  const bool has_dyn_drop = (xs.size() >= 5);
  if (!has_dyn_drop) {
    ValidateDropRate(drop_rate, kWho);
  }
  const mx::array& res_in = xs[0];
  const mx::array& x_in = xs[1];
  const mx::array& bias_in = xs[2];
  const mx::array& key_in = xs[3];
  CheckSameShape(res_in, x_in, kWho, "x");
  CheckFloatDtype(res_in, kWho, "residual");
  CheckFloatDtype(x_in, kWho, "x");
  const DropDims d = ParseDropDims(res_in.shape(), bcast_mode, kWho);
  if (has_bias) {
    CheckFloatDtype(bias_in, kWho, "bias");
    if (bias_in.size() != static_cast<size_t>(d.C)) {
      throw std::invalid_argument("FusedDropResAddForward: bias must have C elements");
    }
  }
  auto [key_2d, batched_key] = PrepareRngKey(key_in, d.B, kWho);
  const mx::array drop_arr = has_dyn_drop
      ? PrepareScalar1DF32(xs[4], kWho, "drop_rate")
      : AsScalar1DF32(drop_rate);
  const mx::Dtype dt = res_in.dtype();
  if (d.M == 0 || d.C == 0) {
    return {mx::zeros(d.orig_shape, dt)};
  }
  if (!has_dyn_drop && drop_rate >= 1.0f) {
    return {res_in};
  }
  const bool use_drop = has_dyn_drop || (drop_rate > 0.0f);
  const mx::Shape s4{static_cast<int>(d.B), static_cast<int>(d.N1),
                     static_cast<int>(d.N2), static_cast<int>(d.C)};
  mx::array res4 = mx::reshape(AsContigAct(res_in, dt), s4);
  mx::array x4 = mx::reshape(AsContigAct(x_in, dt), s4);

  if (d.M < 4 || d.C < 8) {
    mx::array xv = (x4.dtype() == mx::float32) ? x4 : mx::astype(x4, mx::float32);
    if (has_bias) {
      mx::array bf = mx::reshape(
          bias_in.dtype() == mx::float32 ? bias_in : mx::astype(bias_in, mx::float32),
          {1, 1, 1, static_cast<int>(d.C)});
      xv = mx::add(xv, bf);
    }
    if (use_drop) {
      mx::array zero = mx::array(0.0f, mx::float32);
      mx::array sc = ComputeDropScaleFallback(d, key_2d, batched_key, drop_arr, bcast_mode);
      mx::array drop_all = mx::greater_equal(mx::reshape(drop_arr, {1, 1, 1, 1}),
                                             mx::array(1.0f, mx::float32));
      xv = mx::where(drop_all, zero, mx::multiply(xv, sc));
    }
    mx::array rf = (res4.dtype() == mx::float32) ? res4 : mx::astype(res4, mx::float32);
    mx::array y = mx::add(rf, xv);
    if (y.dtype() != dt) y = mx::astype(y, dt);
    return {mx::reshape(y, d.orig_shape)};
  }

  const bool act_bf16 = (dt == mx::bfloat16);
  const bool bias_bf16 = has_bias ? (bias_in.dtype() == mx::bfloat16) : true;
  const bool vec4 = ((d.C & 3) == 0);
  std::vector<mx::array> inputs = {res4, x4};
  if (has_bias) inputs.push_back(AsContigParam(bias_in, static_cast<int>(d.C)));
  if (use_drop) {
    inputs.push_back(key_2d);
    inputs.push_back(drop_arr);
  }
  const int grid = ComputeGrid1D(ComputeDropWork(d, bcast_mode, vec4), kWho);
  const auto& fn = GetDropResAddFwdKernel(
      act_bf16, bias_bf16, bcast_mode, has_bias, use_drop, vec4);
  auto outs = fn(inputs, {s4}, {dt}, {grid, 1, 1}, {kTgSize, 1, 1},
                 {}, std::nullopt, false, {});
  return {mx::reshape(outs[0], d.orig_shape)};
}

std::vector<mx::array> FusedDropResAddBackward(
    const std::vector<mx::array>& xs,
    float drop_rate,
    int bcast_mode) {
  constexpr const char* kWho = "FusedDropResAddBackward";
  if (xs.size() < 2) {
    throw std::invalid_argument("FusedDropResAddBackward: expected 2 or 3 inputs");
  }
  const bool has_dyn_drop = (xs.size() >= 3);
  if (!has_dyn_drop) {
    ValidateDropRate(drop_rate, kWho);
  }
  const mx::array& dy_in = xs[0];
  const mx::array& key_in = xs[1];
  CheckFloatDtype(dy_in, kWho, "dy");
  const DropDims d = ParseDropDims(dy_in.shape(), bcast_mode, kWho);
  auto [key_2d, batched_key] = PrepareRngKey(key_in, d.B, kWho);
  const mx::array drop_arr = has_dyn_drop
      ? PrepareScalar1DF32(xs[2], kWho, "drop_rate")
      : AsScalar1DF32(drop_rate);
  const mx::Dtype dt = dy_in.dtype();
  if (d.M == 0 || d.C == 0 || (!has_dyn_drop && drop_rate >= 1.0f)) {
    return {mx::zeros(d.orig_shape, dt)};
  }
  if (!has_dyn_drop && drop_rate <= 0.0f) {
    return {dy_in};
  }
  const mx::Shape s4{static_cast<int>(d.B), static_cast<int>(d.N1),
                     static_cast<int>(d.N2), static_cast<int>(d.C)};
  mx::array dy4 = mx::reshape(AsContigAct(dy_in, dt), s4);

  if (d.M < 4 || d.C < 8) {
    mx::array dyf = (dy4.dtype() == mx::float32) ? dy4 : mx::astype(dy4, mx::float32);
    mx::array zero = mx::array(0.0f, mx::float32);
    mx::array sc = ComputeDropScaleFallback(d, key_2d, batched_key, drop_arr, bcast_mode);
    mx::array drop_all = mx::greater_equal(mx::reshape(drop_arr, {1, 1, 1, 1}),
                                           mx::array(1.0f, mx::float32));
    mx::array dx = mx::where(drop_all, zero, mx::multiply(dyf, sc));
    if (dx.dtype() != dt) dx = mx::astype(dx, dt);
    return {mx::reshape(dx, d.orig_shape)};
  }

  const bool act_bf16 = (dt == mx::bfloat16);
  const bool vec4 = ((d.C & 3) == 0);
  const int grid = ComputeGrid1D(ComputeDropWork(d, bcast_mode, vec4), kWho);
  const auto& fn = GetDropResAddBwdKernel(act_bf16, bcast_mode, vec4);
  auto outs = fn({dy4, key_2d, drop_arr}, {s4}, {dt},
                 {grid, 1, 1}, {kTgSize, 1, 1}, {}, std::nullopt, false, {});
  return {mx::reshape(outs[0], d.orig_shape)};
}

std::vector<mx::array> FusedGateDropResAddForward(
    const std::vector<mx::array>& xs,
    float drop_rate,
    int bcast_mode,
    bool has_bias,
    bool has_gate_bias) {
  constexpr const char* kWho = "FusedGateDropResAddForward";
  if (xs.size() < 6) {
    throw std::invalid_argument("FusedGateDropResAddForward: expected 6 or 7 inputs");
  }
  const bool has_dyn_drop = (xs.size() >= 7);
  if (!has_dyn_drop) {
    ValidateDropRate(drop_rate, kWho);
  }
  const mx::array& res_in = xs[0];
  const mx::array& x_in = xs[1];
  const mx::array& bias_in = xs[2];
  const mx::array& gate_in = xs[3];
  const mx::array& gbias_in = xs[4];
  const mx::array& key_in = xs[5];
  CheckSameShape(res_in, x_in, kWho, "x");
  CheckSameShape(res_in, gate_in, kWho, "gate");
  CheckFloatDtype(res_in, kWho, "residual");
  CheckFloatDtype(x_in, kWho, "x");
  CheckFloatDtype(gate_in, kWho, "gate");
  const DropDims d = ParseDropDims(res_in.shape(), bcast_mode, kWho);
  if (has_bias) {
    CheckFloatDtype(bias_in, kWho, "bias");
    if (bias_in.size() != static_cast<size_t>(d.C)) {
      throw std::invalid_argument("FusedGateDropResAddForward: bias must have C elements");
    }
  }
  if (has_gate_bias) {
    CheckFloatDtype(gbias_in, kWho, "gate_bias");
    if (gbias_in.size() != static_cast<size_t>(d.C)) {
      throw std::invalid_argument("FusedGateDropResAddForward: gate_bias must have C elements");
    }
  }
  auto [key_2d, batched_key] = PrepareRngKey(key_in, d.B, kWho);
  const mx::array drop_arr = has_dyn_drop
      ? PrepareScalar1DF32(xs[6], kWho, "drop_rate")
      : AsScalar1DF32(drop_rate);
  const mx::Dtype dt = res_in.dtype();
  if (d.M == 0 || d.C == 0) {
    return {mx::zeros(d.orig_shape, dt)};
  }
  if (!has_dyn_drop && drop_rate >= 1.0f) {
    return {res_in};
  }
  const bool use_drop = has_dyn_drop || (drop_rate > 0.0f);
  const mx::Shape s4{static_cast<int>(d.B), static_cast<int>(d.N1),
                     static_cast<int>(d.N2), static_cast<int>(d.C)};
  mx::array res4 = mx::reshape(AsContigAct(res_in, dt), s4);
  mx::array x4 = mx::reshape(AsContigAct(x_in, dt), s4);
  mx::array g4 = mx::reshape(AsContigAct(gate_in, dt), s4);

  if (d.M < 4 || d.C < 8) {
    mx::array xv = (x4.dtype() == mx::float32) ? x4 : mx::astype(x4, mx::float32);
    mx::array gv = (g4.dtype() == mx::float32) ? g4 : mx::astype(g4, mx::float32);
    if (has_bias) {
      mx::array bf = mx::reshape(
          bias_in.dtype() == mx::float32 ? bias_in : mx::astype(bias_in, mx::float32),
          {1, 1, 1, static_cast<int>(d.C)});
      xv = mx::add(xv, bf);
    }
    if (has_gate_bias) {
      mx::array gbf = mx::reshape(
          gbias_in.dtype() == mx::float32 ? gbias_in : mx::astype(gbias_in, mx::float32),
          {1, 1, 1, static_cast<int>(d.C)});
      gv = mx::add(gv, gbf);
    }
    mx::array hv = mx::multiply(xv, SigmoidFallbackF32(gv));
    if (use_drop) {
      mx::array zero = mx::array(0.0f, mx::float32);
      mx::array sc = ComputeDropScaleFallback(d, key_2d, batched_key, drop_arr, bcast_mode);
      mx::array drop_all = mx::greater_equal(mx::reshape(drop_arr, {1, 1, 1, 1}),
                                             mx::array(1.0f, mx::float32));
      hv = mx::where(drop_all, zero, mx::multiply(hv, sc));
    }
    mx::array rf = (res4.dtype() == mx::float32) ? res4 : mx::astype(res4, mx::float32);
    mx::array y = mx::add(rf, hv);
    if (y.dtype() != dt) y = mx::astype(y, dt);
    return {mx::reshape(y, d.orig_shape)};
  }

  const bool act_bf16 = (dt == mx::bfloat16);
  const bool bias_bf16 = has_bias ? (bias_in.dtype() == mx::bfloat16) : true;
  const bool gbias_bf16 = has_gate_bias ? (gbias_in.dtype() == mx::bfloat16) : true;
  const bool vec4 = ((d.C & 3) == 0);
  std::vector<mx::array> inputs = {res4, x4};
  if (has_bias) inputs.push_back(AsContigParam(bias_in, static_cast<int>(d.C)));
  inputs.push_back(g4);
  if (has_gate_bias) inputs.push_back(AsContigParam(gbias_in, static_cast<int>(d.C)));
  if (use_drop) {
    inputs.push_back(key_2d);
    inputs.push_back(drop_arr);
  }
  const int grid = ComputeGrid1D(ComputeDropWork(d, bcast_mode, vec4), kWho);
  const auto& fn = GetGateDropResAddFwdKernel(
      act_bf16, bias_bf16, gbias_bf16, bcast_mode, has_bias, has_gate_bias,
      use_drop, vec4);
  auto outs = fn(inputs, {s4}, {dt}, {grid, 1, 1}, {kTgSize, 1, 1},
                 {}, std::nullopt, false, {});
  return {mx::reshape(outs[0], d.orig_shape)};
}

std::vector<mx::array> FusedGateDropResAddBackward(
    const std::vector<mx::array>& xs,
    float drop_rate,
    int bcast_mode,
    bool has_bias,
    bool has_gate_bias) {
  constexpr const char* kWho = "FusedGateDropResAddBackward";
  if (xs.size() < 6) {
    throw std::invalid_argument("FusedGateDropResAddBackward: expected 6 or 7 inputs");
  }
  const bool has_dyn_drop = (xs.size() >= 7);
  if (!has_dyn_drop) {
    ValidateDropRate(drop_rate, kWho);
  }
  const mx::array& dy_in = xs[0];
  const mx::array& x_in = xs[1];
  const mx::array& bias_in = xs[2];
  const mx::array& gate_in = xs[3];
  const mx::array& gbias_in = xs[4];
  const mx::array& key_in = xs[5];
  CheckSameShape(dy_in, x_in, kWho, "x");
  CheckSameShape(dy_in, gate_in, kWho, "gate");
  CheckFloatDtype(dy_in, kWho, "dy");
  CheckFloatDtype(x_in, kWho, "x");
  CheckFloatDtype(gate_in, kWho, "gate");
  const DropDims d = ParseDropDims(dy_in.shape(), bcast_mode, kWho);
  if (has_bias) {
    CheckFloatDtype(bias_in, kWho, "bias");
    if (bias_in.size() != static_cast<size_t>(d.C)) {
      throw std::invalid_argument("FusedGateDropResAddBackward: bias must have C elements");
    }
  }
  if (has_gate_bias) {
    CheckFloatDtype(gbias_in, kWho, "gate_bias");
    if (gbias_in.size() != static_cast<size_t>(d.C)) {
      throw std::invalid_argument("FusedGateDropResAddBackward: gate_bias must have C elements");
    }
  }
  auto [key_2d, batched_key] = PrepareRngKey(key_in, d.B, kWho);
  const mx::array drop_arr = has_dyn_drop
      ? PrepareScalar1DF32(xs[6], kWho, "drop_rate")
      : AsScalar1DF32(drop_rate);
  const mx::Dtype dt = dy_in.dtype();
  if (d.M == 0 || d.C == 0 || (!has_dyn_drop && drop_rate >= 1.0f)) {
    return {mx::zeros(d.orig_shape, dt), mx::zeros(d.orig_shape, dt)};
  }
  const bool use_drop = has_dyn_drop || (drop_rate > 0.0f);
  const mx::Shape s4{static_cast<int>(d.B), static_cast<int>(d.N1),
                     static_cast<int>(d.N2), static_cast<int>(d.C)};
  mx::array dy4 = mx::reshape(AsContigAct(dy_in, dt), s4);
  mx::array x4 = mx::reshape(AsContigAct(x_in, dt), s4);
  mx::array g4 = mx::reshape(AsContigAct(gate_in, dt), s4);

  if (d.M < 4 || d.C < 8) {
    mx::array zero = mx::array(0.0f, mx::float32);
    mx::array dh = (dy4.dtype() == mx::float32) ? dy4 : mx::astype(dy4, mx::float32);
    std::optional<mx::array> sc_opt, drop_all_opt;
    if (use_drop) {
      sc_opt = ComputeDropScaleFallback(d, key_2d, batched_key, drop_arr, bcast_mode);
      drop_all_opt = mx::greater_equal(mx::reshape(drop_arr, {1, 1, 1, 1}),
                                       mx::array(1.0f, mx::float32));
      dh = mx::where(*drop_all_opt, zero, mx::multiply(dh, *sc_opt));
    }
    mx::array xv = (x4.dtype() == mx::float32) ? x4 : mx::astype(x4, mx::float32);
    mx::array gv = (g4.dtype() == mx::float32) ? g4 : mx::astype(g4, mx::float32);
    if (has_bias) {
      mx::array bf = mx::reshape(
          bias_in.dtype() == mx::float32 ? bias_in : mx::astype(bias_in, mx::float32),
          {1, 1, 1, static_cast<int>(d.C)});
      xv = mx::add(xv, bf);
    }
    if (has_gate_bias) {
      mx::array gbf = mx::reshape(
          gbias_in.dtype() == mx::float32 ? gbias_in : mx::astype(gbias_in, mx::float32),
          {1, 1, 1, static_cast<int>(d.C)});
      gv = mx::add(gv, gbf);
    }
    mx::array g = SigmoidFallbackF32(gv);
    mx::array dx = mx::multiply(dh, g);
    mx::array dg = mx::multiply(mx::multiply(dx, xv),
                                mx::subtract(mx::array(1.0f, mx::float32), g));
    if (use_drop) {
      mx::array drop_zero = mx::logical_or(*drop_all_opt, mx::equal(*sc_opt, zero));
      dx = mx::where(*drop_all_opt, zero, dx);
      dg = mx::where(drop_zero, zero, dg);
    }
    if (dx.dtype() != dt) dx = mx::astype(dx, dt);
    if (dg.dtype() != dt) dg = mx::astype(dg, dt);
    return {mx::reshape(dx, d.orig_shape), mx::reshape(dg, d.orig_shape)};
  }

  const bool act_bf16 = (dt == mx::bfloat16);
  const bool bias_bf16 = has_bias ? (bias_in.dtype() == mx::bfloat16) : true;
  const bool gbias_bf16 = has_gate_bias ? (gbias_in.dtype() == mx::bfloat16) : true;
  const bool vec4 = ((d.C & 3) == 0);
  std::vector<mx::array> inputs = {dy4, x4};
  if (has_bias) inputs.push_back(AsContigParam(bias_in, static_cast<int>(d.C)));
  inputs.push_back(g4);
  if (has_gate_bias) inputs.push_back(AsContigParam(gbias_in, static_cast<int>(d.C)));
  if (use_drop) {
    inputs.push_back(key_2d);
    inputs.push_back(drop_arr);
  }
  const int grid = ComputeGrid1D(ComputeDropWork(d, bcast_mode, vec4), kWho);
  const auto& fn = GetGateDropResAddBwdKernel(
      act_bf16, bias_bf16, gbias_bf16, bcast_mode, has_bias, has_gate_bias,
      use_drop, vec4);
  auto outs = fn(inputs, {s4, s4}, {dt, dt}, {grid, 1, 1}, {kTgSize, 1, 1},
                 {}, std::nullopt, false, {});
  return {mx::reshape(outs[0], d.orig_shape), mx::reshape(outs[1], d.orig_shape)};
}

std::vector<mx::array> FusedResLnForward(
    const std::vector<mx::array>& xs,
    float eps) {
  constexpr const char* kWho = "FusedResLnForward";
  if (xs.size() < 4) {
    throw std::invalid_argument("FusedResLnForward: expected 4 or 5 inputs");
  }
  const mx::array& res_in = xs[0];
  const mx::array& delta_in = xs[1];
  const mx::array& gamma_in = xs[2];
  const mx::array& beta_in = xs[3];
  const mx::array eps_arr = (xs.size() >= 5)
      ? PrepareScalar1DF32(xs[4], kWho, "eps")
      : AsScalar1DF32(eps);
  const mx::Shape orig_shape = res_in.shape();
  if (orig_shape.empty()) {
    throw std::invalid_argument("FusedResLnForward: input must have rank >= 1");
  }
  CheckSameShape(res_in, delta_in, kWho, "delta");
  CheckFloatDtype(res_in, kWho, "residual");
  CheckFloatDtype(delta_in, kWho, "delta");
  CheckFloatDtype(gamma_in, kWho, "gamma");
  CheckFloatDtype(beta_in, kWho, "beta");
  const int C = orig_shape.back();
  int64_t M = 1;
  for (size_t i = 0; i + 1 < orig_shape.size(); ++i) M *= orig_shape[i];
  if (M > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("FusedResLnForward: flattened batch M exceeds int32");
  }
  if (gamma_in.size() != static_cast<size_t>(C) ||
      beta_in.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("FusedResLnForward: gamma and beta must have C elements");
  }
  const mx::Dtype dt = res_in.dtype();
  if (M == 0 || C == 0) {
    return {mx::zeros(orig_shape, dt), mx::zeros(orig_shape, dt)};
  }
  mx::array res2d = mx::reshape(AsContigAct(res_in, dt), {static_cast<int>(M), C});
  mx::array del2d = mx::reshape(AsContigAct(delta_in, dt), {static_cast<int>(M), C});

  if (M < 4 || C < 8) {
    mx::array rf = (res2d.dtype() == mx::float32) ? res2d : mx::astype(res2d, mx::float32);
    mx::array df = (del2d.dtype() == mx::float32) ? del2d : mx::astype(del2d, mx::float32);
    mx::array gf = mx::reshape(
        gamma_in.dtype() == mx::float32 ? gamma_in : mx::astype(gamma_in, mx::float32), {1, C});
    mx::array bf = mx::reshape(
        beta_in.dtype() == mx::float32 ? beta_in : mx::astype(beta_in, mx::float32), {1, C});
    mx::array ro_sum = mx::add(rf, df);
    mx::array ro = (ro_sum.dtype() == dt) ? ro_sum : mx::astype(ro_sum, dt);
    mx::array rof = (ro.dtype() == mx::float32) ? ro : mx::astype(ro, mx::float32);
    mx::array mean = mx::mean(rof, /*axis=*/-1, /*keepdims=*/true);
    mx::array diff = mx::subtract(rof, mean);
    mx::array var = mx::mean(mx::multiply(diff, diff), /*axis=*/-1, /*keepdims=*/true);
    mx::array rstd = mx::rsqrt(mx::add(var, mx::reshape(eps_arr, {1, 1})));
    mx::array lo = mx::add(mx::multiply(mx::multiply(diff, rstd), gf), bf);
    if (lo.dtype() != dt) lo = mx::astype(lo, dt);
    return {mx::reshape(ro, orig_shape), mx::reshape(lo, orig_shape)};
  }

  // Promote gamma/beta to same param dtype (prefer bf16 only if both are bf16).
  const bool param_bf16 = (gamma_in.dtype() == mx::bfloat16 &&
                           beta_in.dtype() == mx::bfloat16);
  const mx::Dtype pdt = param_bf16 ? mx::bfloat16 : mx::float32;
  mx::array gamma = mx::reshape(AsContigAct(gamma_in, pdt), {C});
  mx::array beta = mx::reshape(AsContigAct(beta_in, pdt), {C});
  const bool act_bf16 = (dt == mx::bfloat16);
  const bool vec4 = ((C & 3) == 0);
  const bool wide = (vec4 && C > 512 && M <= 4096);
  const auto& fn = GetFusedResLnFwdKernel(act_bf16, param_bf16, vec4, wide);
  const mx::Shape s2d{static_cast<int>(M), C};
  std::vector<mx::array> outs;
  if (wide) {
    outs = fn({res2d, del2d, gamma, beta, eps_arr},
              {s2d, s2d}, {dt, dt},
              {static_cast<int>(M) * 128, 1, 1}, {128, 1, 1},
              {}, std::nullopt, false, {});
  } else {
    const int warps = (vec4 && M <= 1024) ? 1 : 4;
    const int tgs = static_cast<int>((M + warps - 1) / warps);
    const int tg_threads = warps * 32;
    outs = fn({res2d, del2d, gamma, beta, eps_arr},
              {s2d, s2d}, {dt, dt},
              {tgs * tg_threads, 1, 1}, {tg_threads, 1, 1},
              {}, std::nullopt, false, {});
  }
  return {mx::reshape(outs[0], orig_shape), mx::reshape(outs[1], orig_shape)};
}

std::vector<mx::array> FusedResLnBackward(
    const std::vector<mx::array>& xs,
    float eps) {
  constexpr const char* kWho = "FusedResLnBackward";
  if (xs.size() < 4) {
    throw std::invalid_argument("FusedResLnBackward: expected 4 or 5 inputs");
  }
  const mx::array& dro_in = xs[0];
  const mx::array& dlo_in = xs[1];
  const mx::array& ro_in = xs[2];
  const mx::array& gamma_in = xs[3];
  const mx::array eps_arr = (xs.size() >= 5)
      ? PrepareScalar1DF32(xs[4], kWho, "eps")
      : AsScalar1DF32(eps);
  const mx::Shape orig_shape = dro_in.shape();
  if (orig_shape.empty()) {
    throw std::invalid_argument("FusedResLnBackward: input must have rank >= 1");
  }
  CheckSameShape(dro_in, dlo_in, kWho, "d_ln_out");
  CheckSameShape(dro_in, ro_in, kWho, "res_out");
  CheckFloatDtype(dro_in, kWho, "d_res_out");
  CheckFloatDtype(dlo_in, kWho, "d_ln_out");
  CheckFloatDtype(ro_in, kWho, "res_out");
  CheckFloatDtype(gamma_in, kWho, "gamma");
  const int C = orig_shape.back();
  int64_t M = 1;
  for (size_t i = 0; i + 1 < orig_shape.size(); ++i) M *= orig_shape[i];
  if (M > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("FusedResLnBackward: flattened batch M exceeds int32");
  }
  if (gamma_in.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("FusedResLnBackward: gamma must have C elements");
  }
  const mx::Dtype dt = dro_in.dtype();
  if (M == 0 || C == 0) {
    return {mx::zeros(orig_shape, dt)};
  }
  mx::array dro2d = mx::reshape(AsContigAct(dro_in, dt), {static_cast<int>(M), C});
  mx::array dlo2d = mx::reshape(AsContigAct(dlo_in, dt), {static_cast<int>(M), C});
  mx::array ro2d = mx::reshape(AsContigAct(ro_in, dt), {static_cast<int>(M), C});

  if (M < 4 || C < 8) {
    mx::array drof = (dro2d.dtype() == mx::float32) ? dro2d : mx::astype(dro2d, mx::float32);
    mx::array dlof = (dlo2d.dtype() == mx::float32) ? dlo2d : mx::astype(dlo2d, mx::float32);
    mx::array rof = (ro2d.dtype() == mx::float32) ? ro2d : mx::astype(ro2d, mx::float32);
    mx::array gf = mx::reshape(
        gamma_in.dtype() == mx::float32 ? gamma_in : mx::astype(gamma_in, mx::float32), {1, C});
    mx::array mean = mx::mean(rof, /*axis=*/-1, /*keepdims=*/true);
    mx::array diff = mx::subtract(rof, mean);
    mx::array var = mx::mean(mx::multiply(diff, diff), /*axis=*/-1, /*keepdims=*/true);
    mx::array rstd = mx::rsqrt(mx::add(var, mx::reshape(eps_arr, {1, 1})));
    mx::array xhat = mx::multiply(diff, rstd);
    mx::array gs = mx::multiply(dlof, gf);
    mx::array c1 = mx::mean(gs, /*axis=*/-1, /*keepdims=*/true);
    mx::array c2 = mx::mean(mx::multiply(gs, xhat), /*axis=*/-1, /*keepdims=*/true);
    mx::array din = mx::add(
        drof,
        mx::multiply(rstd, mx::subtract(mx::subtract(gs, c1), mx::multiply(xhat, c2))));
    if (din.dtype() != dt) din = mx::astype(din, dt);
    return {mx::reshape(din, orig_shape)};
  }

  const bool param_bf16 = (gamma_in.dtype() == mx::bfloat16);
  mx::array gamma = AsContigParam(gamma_in, C);
  const bool act_bf16 = (dt == mx::bfloat16);
  const bool vec4 = ((C & 3) == 0);
  const bool wide = (vec4 && C > 512 && M <= 4096);
  const auto& fn = GetFusedResLnBwdKernel(act_bf16, param_bf16, vec4, wide);
  const mx::Shape s2d{static_cast<int>(M), C};
  std::vector<mx::array> outs;
  if (wide) {
    outs = fn({dro2d, dlo2d, ro2d, gamma, eps_arr},
              {s2d}, {dt},
              {static_cast<int>(M) * 128, 1, 1}, {128, 1, 1},
              {}, std::nullopt, false, {});
  } else {
    const int warps = (vec4 && M <= 1024) ? 1 : 4;
    const int tgs = static_cast<int>((M + warps - 1) / warps);
    const int tg_threads = warps * 32;
    outs = fn({dro2d, dlo2d, ro2d, gamma, eps_arr},
              {s2d}, {dt},
              {tgs * tg_threads, 1, 1}, {tg_threads, 1, 1},
              {}, std::nullopt, false, {});
  }
  return {mx::reshape(outs[0], orig_shape)};
}

std::vector<mx::array> HaikuLnQuantI8Forward(
    const std::vector<mx::array>& xs,
    float eps) {
  constexpr const char* kWho = "HaikuLnQuantI8Forward";
  if (xs.size() < 3) {
    throw std::invalid_argument("HaikuLnQuantI8Forward: expected 3 or 4 inputs");
  }
  const mx::array& x_in = xs[0];
  const mx::array& gamma_in = xs[1];
  const mx::array& beta_in = xs[2];
  const mx::array eps_arr = (xs.size() >= 4)
      ? PrepareScalar1DF32(xs[3], kWho, "eps")
      : AsScalar1DF32(eps);
  const mx::Shape orig_shape = x_in.shape();
  if (orig_shape.empty()) {
    throw std::invalid_argument("HaikuLnQuantI8Forward: input must have rank >= 1");
  }
  CheckFloatDtype(x_in, kWho, "x");
  CheckFloatDtype(gamma_in, kWho, "gamma");
  CheckFloatDtype(beta_in, kWho, "beta");
  const int C = orig_shape.back();
  int64_t M = 1;
  mx::Shape scale_shape;
  for (size_t i = 0; i + 1 < orig_shape.size(); ++i) {
    M *= orig_shape[i];
    scale_shape.push_back(orig_shape[i]);
  }
  if (M > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("HaikuLnQuantI8Forward: flattened batch M exceeds int32");
  }
  if (gamma_in.size() != static_cast<size_t>(C) ||
      beta_in.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("HaikuLnQuantI8Forward: gamma and beta must have C elements");
  }
  if (M == 0) {
    return {mx::zeros(orig_shape, mx::int8),
            mx::zeros(scale_shape, mx::float32),
            mx::zeros({1}, mx::uint32)};
  }
  if (C == 0) {
    return {mx::zeros(orig_shape, mx::int8),
            mx::ones(scale_shape, mx::float32),
            mx::zeros({1}, mx::uint32)};
  }

  const mx::Dtype dt = x_in.dtype();
  mx::array x2d = mx::reshape(AsContigAct(x_in, dt), {static_cast<int>(M), C});

  if (M < 4 || C < 8) {
    mx::array xf = (x2d.dtype() == mx::float32) ? x2d : mx::astype(x2d, mx::float32);
    mx::array gf = mx::reshape(
        gamma_in.dtype() == mx::float32 ? gamma_in : mx::astype(gamma_in, mx::float32), {1, C});
    mx::array bf = mx::reshape(
        beta_in.dtype() == mx::float32 ? beta_in : mx::astype(beta_in, mx::float32), {1, C});
    mx::array mean = mx::mean(xf, /*axis=*/-1, /*keepdims=*/true);
    mx::array diff = mx::subtract(xf, mean);
    mx::array var = mx::mean(mx::multiply(diff, diff), /*axis=*/-1, /*keepdims=*/true);
    mx::array rstd = mx::rsqrt(mx::add(var, mx::reshape(eps_arr, {1, 1})));
    mx::array y = mx::add(mx::multiply(mx::multiply(diff, rstd), gf), bf);
    mx::array row_finite = mx::logical_and(
        mx::isfinite(mean),
        mx::logical_and(mx::isfinite(rstd),
                        mx::all(mx::isfinite(y), /*axis=*/-1, /*keepdims=*/true)));
    mx::array amax = mx::max(mx::abs(y), /*axis=*/-1, /*keepdims=*/true);
    mx::array zero = mx::array(0.0f, mx::float32);
    mx::array one = mx::array(1.0f, mx::float32);
    mx::array pos = mx::greater(amax, zero);
    mx::array sc_raw = mx::where(
        pos, mx::divide(amax, mx::array(127.0f, mx::float32)), zero);
    mx::array bad_row = mx::logical_not(
        mx::logical_and(row_finite, mx::isfinite(amax)));
    mx::array nan_val = mx::array(std::numeric_limits<float>::quiet_NaN(), mx::float32);
    mx::array row_scale = mx::where(bad_row, nan_val, sc_raw);
    mx::array safe_amax = mx::where(pos, amax, one);
    mx::array inv_raw = mx::where(
        mx::logical_and(mx::logical_not(bad_row), pos),
        mx::divide(mx::array(127.0f, mx::float32), safe_amax),
        zero);
    mx::array inv_scale = mx::where(mx::isfinite(inv_raw), inv_raw, zero);
    mx::array qf = mx::clip(mx::round(mx::multiply(y, inv_scale)),
                            mx::array(-127.0f, mx::float32),
                            mx::array(127.0f, mx::float32));
    mx::array qi8 = mx::astype(mx::where(bad_row, zero, qf), mx::int8);
    mx::array invalid_flag = mx::reshape(
        mx::astype(mx::any(mx::isnan(row_scale)), mx::uint32), {1});
    return {mx::reshape(qi8, orig_shape),
            mx::reshape(row_scale, scale_shape),
            invalid_flag};
  }

  const bool param_bf16 = (gamma_in.dtype() == mx::bfloat16 &&
                           beta_in.dtype() == mx::bfloat16);
  const mx::Dtype pdt = param_bf16 ? mx::bfloat16 : mx::float32;
  mx::array gamma = mx::reshape(AsContigAct(gamma_in, pdt), {C});
  mx::array beta = mx::reshape(AsContigAct(beta_in, pdt), {C});
  const bool act_bf16 = (dt == mx::bfloat16);
  const bool vec4 = ((C & 3) == 0);
  const bool wide = (vec4 && C > 512 && M <= 4096);
  const auto& fn = GetHaikuLnQuantI8Kernel(act_bf16, param_bf16, vec4, wide);
  std::vector<mx::array> outs;
  if (wide) {
    outs = fn({x2d, gamma, beta, eps_arr},
              {{static_cast<int>(M), C}, {static_cast<int>(M)}},
              {mx::int8, mx::float32},
              {static_cast<int>(M) * 128, 1, 1}, {128, 1, 1},
              {}, std::nullopt, false, {});
  } else {
    const int warps = (vec4 && M <= 1024) ? 1 : 4;
    const int tgs = static_cast<int>((M + warps - 1) / warps);
    const int tg_threads = warps * 32;
    outs = fn({x2d, gamma, beta, eps_arr},
              {{static_cast<int>(M), C}, {static_cast<int>(M)}},
              {mx::int8, mx::float32},
              {tgs * tg_threads, 1, 1}, {tg_threads, 1, 1},
              {}, std::nullopt, false, {});
  }
  mx::array invalid_flag = mx::reshape(
      mx::astype(mx::any(mx::isnan(outs[1])), mx::uint32), {1});
  return {mx::reshape(outs[0], orig_shape),
          mx::reshape(outs[1], scale_shape),
          invalid_flag};
}

std::vector<mx::array> FusedDropResAddLnForward(
    const std::vector<mx::array>& xs,
    int bcast_mode,
    bool has_bias) {
  constexpr const char* kWho = "FusedDropResAddLnForward";
  if (xs.size() != 8) {
    throw std::invalid_argument("FusedDropResAddLnForward: expected 8 inputs");
  }
  return LaunchDropResAddLnFwdImpl(
      /*gated=*/false, xs[0], xs[1], xs[2], /*gate_in=*/nullptr,
      /*gbias_in=*/nullptr, xs[3], xs[4], xs[5], xs[6], xs[7],
      bcast_mode, has_bias, /*has_gate_bias=*/false, kWho);
}

std::vector<mx::array> FusedDropResAddLnBackward(
    const std::vector<mx::array>& xs,
    int bcast_mode) {
  constexpr const char* kWho = "FusedDropResAddLnBackward";
  if (xs.size() != 7) {
    throw std::invalid_argument("FusedDropResAddLnBackward: expected 7 inputs");
  }
  return LaunchDropResAddLnBwdImpl(
      /*gated=*/false, xs[0], xs[1], xs[2], /*x_in=*/nullptr,
      /*bias_in=*/nullptr, /*gate_in=*/nullptr, /*gbias_in=*/nullptr,
      xs[3], xs[4], xs[5], xs[6], bcast_mode, /*has_bias=*/false,
      /*has_gate_bias=*/false, kWho);
}

std::vector<mx::array> FusedGateDropResAddLnForward(
    const std::vector<mx::array>& xs,
    int bcast_mode,
    bool has_bias,
    bool has_gate_bias) {
  constexpr const char* kWho = "FusedGateDropResAddLnForward";
  if (xs.size() != 10) {
    throw std::invalid_argument("FusedGateDropResAddLnForward: expected 10 inputs");
  }
  return LaunchDropResAddLnFwdImpl(
      /*gated=*/true, xs[0], xs[1], xs[2], &xs[3], &xs[4],
      xs[5], xs[6], xs[7], xs[8], xs[9],
      bcast_mode, has_bias, has_gate_bias, kWho);
}

std::vector<mx::array> FusedGateDropResAddLnBackward(
    const std::vector<mx::array>& xs,
    int bcast_mode,
    bool has_bias,
    bool has_gate_bias) {
  constexpr const char* kWho = "FusedGateDropResAddLnBackward";
  if (xs.size() != 11) {
    throw std::invalid_argument("FusedGateDropResAddLnBackward: expected 11 inputs");
  }
  return LaunchDropResAddLnBwdImpl(
      /*gated=*/true, xs[0], xs[1], xs[2], &xs[3], &xs[4], &xs[5], &xs[6],
      xs[7], xs[8], xs[9], xs[10], bcast_mode, has_bias, has_gate_bias, kWho);
}

}  // namespace metaljax

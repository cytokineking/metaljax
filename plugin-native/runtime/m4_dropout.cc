#include "m4_hooks.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "evo_trunk_metal.h"
#include "mlx/mlx.h"
#include "mlx_metal_encoder.h"

namespace metaljax {
namespace {

namespace mx = mlx::core;

static_assert(kEvoSlotTmOut == 5 && kEvoSlotTmIn == 6 &&
                  kEvoSlotTaStart == 7 && kEvoSlotTaEnd == 8,
              "Compact pair dropout masks assume RNG slots 5..8");

struct M4DropoutParams {
  int32_t T;
  int32_t N;
  int32_t rng_batched;
  float keep_rate;
};

const std::string kM4DropoutMslSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline uint rotl32(uint x, uint d) {
  return (x << d) | (x >> (32u - d));
}
inline void tf_round(thread uint& x0, thread uint& x1, uint rot) {
  x0 += x1;
  x1 = rotl32(x1, rot) ^ x0;
}
inline uint threefry2x32_20_xor(uint k0, uint k1, uint c_hi, uint c_lo) {
  const uint ks2 = k0 ^ k1 ^ 0x1BD11BDAu;
  uint a = c_hi + k0;
  uint b = c_lo + k1;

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

  return a ^ b;
}

inline uchar drop_keep_1(uint k0, uint k1, ulong ctr, float keep_rate) {
  const uint word = threefry2x32_20_xor(k0, k1, uint(ctr >> 32), uint(ctr));
  const float u = as_type<float>((word >> 9u) | 0x3f800000u) - 1.0f;
  return (u < keep_rate) ? uchar(1u) : uchar(0u);
}

kernel void m4_dropout_copy_bytes(
    const device uchar* src [[buffer(0)]],
    device uchar* dst       [[buffer(1)]],
    constant uint64_t& n    [[buffer(2)]],
    uint tid                [[thread_position_in_grid]]) {
  const uint64_t base = uint64_t(tid) * 4ul;
  if (base >= n) return;
  for (uint64_t k = 0; k < 4ul && base + k < n; ++k) {
    dst[base + k] = src[base + k];
  }
}

struct M4DropoutParams {
  int32_t T;
  int32_t N;
  int32_t rng_batched;
  float keep_rate;
};

// Generates compact uint8 [T, 4, N, 128] keep masks matching exact JAX 0.11.2
// Threefry2x32-20 counter order (ctr = pos * 128 + col), r0 ^ r1, 23-bit
// mantissa uniform < keep_rate_f32 for sites 0..3 -> RNG slots 5..8.
kernel void m4_gen_pair_keep_masks(
    const device uint* rng_keys [[buffer(0)]],
    device uchar4* out_masks    [[buffer(1)]],
    constant M4DropoutParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]) {
  const ulong n_u = ulong(p.N);
  const ulong n_vec = n_u << 5u;  // N * 32 (128 / 4)
  const ulong idx = ulong(tgid.x) * 256ul + ulong(tid);
  if (idx >= n_vec) return;
  const ulong t = ulong(tgid.z);
  const ulong site = ulong(tgid.y);
  const ulong rk_off = (p.rng_batched ? t * 20ul : 0ul) + (5ul + site) * 2ul;
  const uint k0 = rng_keys[rk_off + 0ul];
  const uint k1 = rng_keys[rk_off + 1ul];
  const ulong ctr_base = idx << 2u;  // pos * 128 + col
  const float kr = p.keep_rate;
  const uchar4 m(
      drop_keep_1(k0, k1, ctr_base + 0ul, kr),
      drop_keep_1(k0, k1, ctr_base + 1ul, kr),
      drop_keep_1(k0, k1, ctr_base + 2ul, kr),
      drop_keep_1(k0, k1, ctr_base + 3ul, kr));
  out_masks[(t * 4ul + site) * n_vec + idx] = m;
}
)MSL";

inline mx::array EnsureDropoutAligned(mlx::core::metal::CommandEncoder& enc,
                                      mx::Stream s,
                                      const mx::array& a,
                                      size_t align_bytes,
                                      std::vector<mx::array>& temps) {
  if ((static_cast<size_t>(a.offset()) & (align_bytes - 1)) == 0) {
    return a;
  }
  mx::array tmp = ZeroCopyPrimitive::AllocTemp(a.shape(), a.dtype());
  const uint64_t nbytes = static_cast<uint64_t>(a.nbytes());
  if (nbytes > 0) {
    auto* copy_pso = GetOrCompileKernel(s, "evo_trunk_m4_dropout_v1",
                                        kM4DropoutMslSrc,
                                        "m4_dropout_copy_bytes");
    SetPso(enc, copy_pso);
    enc.set_input_array(a, 0);
    enc.set_output_array(tmp, 1);
    SetBytes(enc, &nbytes, sizeof(nbytes), 2);
    Dispatch1D(enc, static_cast<unsigned long>((nbytes + 3ul) / 4ul), 256);
    enc.barrier();
  }
  temps.push_back(tmp);
  return tmp;
}

class GenPairKeepMasksPrimitive : public ZeroCopyPrimitive {
 public:
  GenPairKeepMasksPrimitive(mx::Stream s, M4DropoutParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array rk = EnsureDropoutAligned(enc, stream(), inputs[0], 4, temps);
    auto* pso = GetOrCompileKernel(stream(), "evo_trunk_m4_dropout_v1",
                                   kM4DropoutMslSrc, "m4_gen_pair_keep_masks");
    SetPso(enc, pso);
    enc.set_input_array(rk, 0);
    enc.set_output_array(outputs[0], 1);
    SetBytes(enc, &p_, sizeof(p_), 2);
    const unsigned long n_vec = static_cast<unsigned long>(p_.N) * 32ul;
    const unsigned long gx = (n_vec + 255ul) / 256ul;
    DispatchThreadgroups(enc, gx, 4ul, static_cast<unsigned long>(p_.T), 256, 1,
                         1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "M4GenPairKeepMasks"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const GenPairKeepMasksPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  M4DropoutParams p_;
};

}  // namespace

bool EvoTrunkM4DropoutAvailable() { return true; }

mx::array GenerateBlockPairKeepMasks(int T,
                                     int N,
                                     const mx::array& rng_b,
                                     float drop_rate_pair,
                                     bool use_dropout) {
  if (T <= 0 || N <= 0) {
    return mx::zeros({std::max(T, 0), 4, std::max(N, 0), 128}, mx::uint8);
  }
  if (!use_dropout || drop_rate_pair <= 0.0f) {
    return mx::ones({T, 4, N, 128}, mx::uint8);
  }
  if (drop_rate_pair >= 1.0f) {
    return mx::zeros({T, 4, N, 128}, mx::uint8);
  }

  mx::array rk = (rng_b.dtype() == mx::uint32)
                     ? mx::contiguous(rng_b)
                     : mx::contiguous(mx::astype(rng_b, mx::uint32));
  bool rng_batched = false;
  if (rk.ndim() == 3) {
    if ((rk.shape(0) != 1 && rk.shape(0) != T) || rk.shape(1) < 10 ||
        rk.shape(2) != 2) {
      throw std::invalid_argument(
          "GenerateBlockPairKeepMasks: invalid 3D rng_b shape");
    }
    rng_batched = (T > 1 && rk.shape(0) == T);
  } else if (rk.ndim() == 2) {
    if (rk.shape(0) < 10 || rk.shape(1) != 2) {
      throw std::invalid_argument(
          "GenerateBlockPairKeepMasks: invalid 2D rng_b shape");
    }
  } else if (rk.size() < 20u) {
    throw std::invalid_argument(
        "GenerateBlockPairKeepMasks: rng_b must contain at least 20 uint32");
  }

  M4DropoutParams p{};
  p.T = T;
  p.N = N;
  p.rng_batched = rng_batched ? 1 : 0;
  p.keep_rate = 1.0f - drop_rate_pair;
  auto stream = mx::default_stream(mx::Device::gpu);
  return mx::array::make_arrays(
      {mx::Shape{T, 4, N, 128}}, {mx::uint8},
      std::make_shared<GenPairKeepMasksPrimitive>(stream, p), {rk})[0];
}

namespace {

constexpr const char* kM7DropoutIdxLibName = "evo_trunk_m4_dropout_idx_v1";

const std::string kM7DropoutIdxMslSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline uint idx_rotl32(uint x, uint d) {
  return (x << d) | (x >> (32u - d));
}
inline void idx_tf_round(thread uint& x0, thread uint& x1, uint rot) {
  x0 += x1;
  x1 = idx_rotl32(x1, rot) ^ x0;
}
inline uint idx_threefry2x32_20_xor(uint k0, uint k1, uint c_hi, uint c_lo) {
  const uint ks2 = k0 ^ k1 ^ 0x1BD11BDAu;
  uint a = c_hi + k0;
  uint b = c_lo + k1;

  idx_tf_round(a, b, 13u); idx_tf_round(a, b, 15u); idx_tf_round(a, b, 26u); idx_tf_round(a, b, 6u);
  a += k1; b += ks2 + 1u;
  idx_tf_round(a, b, 17u); idx_tf_round(a, b, 29u); idx_tf_round(a, b, 16u); idx_tf_round(a, b, 24u);
  a += ks2; b += k0 + 2u;
  idx_tf_round(a, b, 13u); idx_tf_round(a, b, 15u); idx_tf_round(a, b, 26u); idx_tf_round(a, b, 6u);
  a += k0; b += k1 + 3u;
  idx_tf_round(a, b, 17u); idx_tf_round(a, b, 29u); idx_tf_round(a, b, 16u); idx_tf_round(a, b, 24u);
  a += k1; b += ks2 + 4u;
  idx_tf_round(a, b, 13u); idx_tf_round(a, b, 15u); idx_tf_round(a, b, 26u); idx_tf_round(a, b, 6u);
  a += ks2; b += k0 + 5u;

  return a ^ b;
}

inline uchar idx_drop_keep_1(uint k0, uint k1, ulong ctr, float keep_rate) {
  const uint word = idx_threefry2x32_20_xor(k0, k1, uint(ctr >> 32), uint(ctr));
  const float u = as_type<float>((word >> 9u) | 0x3f800000u) - 1.0f;
  return (u < keep_rate) ? uchar(1u) : uchar(0u);
}

kernel void m4_idx_copy_bytes(
    const device uchar* src [[buffer(0)]],
    device uchar* dst       [[buffer(1)]],
    constant uint64_t& n    [[buffer(2)]],
    uint tid                [[thread_position_in_grid]]) {
  const uint64_t base = uint64_t(tid) * 4ul;
  if (base >= n) return;
  for (uint64_t k = 0; k < 4ul && base + k < n; ++k) {
    dst[base + k] = src[base + k];
  }
}

struct M4DropoutParams {
  int32_t T;
  int32_t N;
  int32_t rng_batched;
  float keep_rate;
};

// Generates compact uint8 [T, 4, N_eff, 128] keep masks matching exact
// JAX 0.11.2 Threefry2x32-20 counter order using orig_idx[pos] * 128 + col.
kernel void m4_gen_pair_keep_masks_indexed(
    const device uint* rng_keys [[buffer(0)]],
    const device int* orig_idx  [[buffer(1)]],
    device uchar4* out_masks    [[buffer(2)]],
    constant M4DropoutParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]) {
  const ulong n_u = ulong(p.N);
  const ulong n_vec = n_u << 5u;  // N_eff * 32 (128 / 4)
  const ulong idx = ulong(tgid.x) * 256ul + ulong(tid);
  if (idx >= n_vec) return;
  const ulong t = ulong(tgid.z);
  const ulong site = ulong(tgid.y);
  const ulong rk_off = (p.rng_batched ? t * 20ul : 0ul) + (5ul + site) * 2ul;
  const uint k0 = rng_keys[rk_off + 0ul];
  const uint k1 = rng_keys[rk_off + 1ul];
  const ulong pos = idx >> 5u;
  const ulong col = (idx & 31ul) << 2u;
  const ulong orig_pos = ulong(uint(orig_idx[pos]));
  const ulong ctr_base = (orig_pos << 7u) + col;
  const float kr = p.keep_rate;
  const uchar4 m(
      idx_drop_keep_1(k0, k1, ctr_base + 0ul, kr),
      idx_drop_keep_1(k0, k1, ctr_base + 1ul, kr),
      idx_drop_keep_1(k0, k1, ctr_base + 2ul, kr),
      idx_drop_keep_1(k0, k1, ctr_base + 3ul, kr));
  out_masks[(t * 4ul + site) * n_vec + idx] = m;
}

// Generates compact uint8 [T, N_eff, 256] MSA-row keep masks matching exact
// JAX 0.11.2 / evo_trunk_fwd.cc:846 / evo_trunk_msa_bwd.cc:268 counter order
// using orig_idx[j] * 256 + col for a single-slot key rng_msa_row.
kernel void m4_gen_msa_row_keep_mask_indexed(
    const device uint* rng_msa  [[buffer(0)]],
    const device int* orig_idx  [[buffer(1)]],
    device uchar4* out_masks    [[buffer(2)]],
    constant M4DropoutParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]) {
  const ulong n_u = ulong(p.N);
  const ulong n_vec = n_u << 6u;  // N_eff * 64 (256 / 4)
  const ulong idx = ulong(tgid.x) * 256ul + ulong(tid);
  if (idx >= n_vec) return;
  const ulong t = ulong(tgid.z);
  const ulong rk_off = p.rng_batched ? (t * 2ul) : 0ul;
  const uint k0 = rng_msa[rk_off + 0ul];
  const uint k1 = rng_msa[rk_off + 1ul];
  const ulong j = idx >> 6u;
  const ulong col = (idx & 63ul) << 2u;
  const ulong orig_j = ulong(uint(orig_idx[j]));
  const ulong ctr_base = (orig_j << 8u) + col;
  const float kr = p.keep_rate;
  const uchar4 m(
      idx_drop_keep_1(k0, k1, ctr_base + 0ul, kr),
      idx_drop_keep_1(k0, k1, ctr_base + 1ul, kr),
      idx_drop_keep_1(k0, k1, ctr_base + 2ul, kr),
      idx_drop_keep_1(k0, k1, ctr_base + 3ul, kr));
  out_masks[t * n_vec + idx] = m;
}
)MSL";

inline mx::array EnsureDropoutIdxAligned(mx::metal::CommandEncoder& enc,
                                         mx::Stream s,
                                         const mx::array& a,
                                         std::vector<mx::array>& temps,
                                         bool* copied_any) {
  if ((static_cast<size_t>(a.offset()) & 3u) == 0) {
    return a;
  }
  mx::array tmp = ZeroCopyPrimitive::AllocTemp(a.shape(), a.dtype());
  const uint64_t nbytes = static_cast<uint64_t>(a.nbytes());
  if (nbytes > 0) {
    auto* copy_pso = GetOrCompileKernel(s, kM7DropoutIdxLibName,
                                        kM7DropoutIdxMslSrc,
                                        "m4_idx_copy_bytes");
    SetPso(enc, copy_pso);
    enc.set_input_array(a, 0);
    enc.set_output_array(tmp, 1);
    SetBytes(enc, &nbytes, sizeof(nbytes), 2);
    Dispatch1D(enc, static_cast<unsigned long>((nbytes + 3ul) / 4ul), 256);
    *copied_any = true;
  }
  temps.push_back(tmp);
  return tmp;
}

class GenKeepMasksIndexedPrimitive : public ZeroCopyPrimitive {
 public:
  GenKeepMasksIndexedPrimitive(mx::Stream s, M4DropoutParams p, bool is_msa_row)
      : ZeroCopyPrimitive(s), p_(p), is_msa_row_(is_msa_row) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool copied_any = false;
    mx::array rk = EnsureDropoutIdxAligned(enc, stream(), inputs[0], temps,
                                           &copied_any);
    mx::array oi = EnsureDropoutIdxAligned(enc, stream(), inputs[1], temps,
                                           &copied_any);
    if (copied_any) {
      enc.barrier();
    }
    const char* kname = is_msa_row_ ? "m4_gen_msa_row_keep_mask_indexed"
                                    : "m4_gen_pair_keep_masks_indexed";
    auto* pso = GetOrCompileKernel(stream(), kM7DropoutIdxLibName,
                                   kM7DropoutIdxMslSrc, kname);
    SetPso(enc, pso);
    enc.set_input_array(rk, 0);
    enc.set_input_array(oi, 1);
    enc.set_output_array(outputs[0], 2);
    SetBytes(enc, &p_, sizeof(p_), 3);
    const unsigned long vec_per_pos = is_msa_row_ ? 64ul : 32ul;
    const unsigned long n_vec = static_cast<unsigned long>(p_.N) * vec_per_pos;
    const unsigned long gx = (n_vec + 255ul) / 256ul;
    const unsigned long gy = is_msa_row_ ? 1ul : 4ul;
    DispatchThreadgroups(enc, gx, gy, static_cast<unsigned long>(p_.T), 256, 1,
                         1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override {
    return is_msa_row_ ? "M4GenMsaRowKeepMaskIndexed"
                       : "M4GenPairKeepMasksIndexed";
  }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const GenKeepMasksIndexedPrimitive*>(&other);
    return o && is_msa_row_ == o->is_msa_row_ &&
           std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  M4DropoutParams p_;
  bool is_msa_row_;
};

mx::array PrepareOrigIdxI32(const mx::array& orig_idx_i32,
                            int N_eff,
                            const char* fn) {
  if (orig_idx_i32.ndim() != 1 || orig_idx_i32.shape(0) < N_eff) {
    throw std::invalid_argument(std::string(fn) +
                                ": orig_idx_i32 must be 1D with length >= N_eff");
  }
  return (orig_idx_i32.dtype() == mx::int32)
             ? mx::contiguous(orig_idx_i32)
             : mx::contiguous(mx::astype(orig_idx_i32, mx::int32));
}

}  // namespace

mx::array GenerateBlockPairKeepMasksIndexed(int T,
                                            int N_eff,
                                            const mx::array& rng_b,
                                            float drop_rate_pair,
                                            bool use_dropout,
                                            const mx::array& orig_idx_i32) {
  if (T <= 0 || N_eff <= 0) {
    return mx::zeros({std::max(T, 0), 4, std::max(N_eff, 0), 128}, mx::uint8);
  }
  if (!use_dropout || drop_rate_pair <= 0.0f) {
    return mx::ones({T, 4, N_eff, 128}, mx::uint8);
  }
  if (drop_rate_pair >= 1.0f) {
    return mx::zeros({T, 4, N_eff, 128}, mx::uint8);
  }

  mx::array rk = (rng_b.dtype() == mx::uint32)
                     ? mx::contiguous(rng_b)
                     : mx::contiguous(mx::astype(rng_b, mx::uint32));
  bool rng_batched = false;
  if (rk.ndim() == 3) {
    if ((rk.shape(0) != 1 && rk.shape(0) != T) || rk.shape(1) < 10 ||
        rk.shape(2) != 2) {
      throw std::invalid_argument(
          "GenerateBlockPairKeepMasksIndexed: invalid 3D rng_b shape");
    }
    rng_batched = (T > 1 && rk.shape(0) == T);
  } else if (rk.ndim() == 2) {
    if (rk.shape(0) < 10 || rk.shape(1) != 2) {
      throw std::invalid_argument(
          "GenerateBlockPairKeepMasksIndexed: invalid 2D rng_b shape");
    }
  } else if (rk.size() < 20u) {
    throw std::invalid_argument(
        "GenerateBlockPairKeepMasksIndexed: rng_b must contain at least 20 uint32");
  }
  mx::array oi = PrepareOrigIdxI32(orig_idx_i32, N_eff,
                                   "GenerateBlockPairKeepMasksIndexed");

  M4DropoutParams p{};
  p.T = T;
  p.N = N_eff;
  p.rng_batched = rng_batched ? 1 : 0;
  p.keep_rate = 1.0f - drop_rate_pair;
  auto stream = mx::default_stream(mx::Device::gpu);
  return mx::array::make_arrays(
      {mx::Shape{T, 4, N_eff, 128}}, {mx::uint8},
      std::make_shared<GenKeepMasksIndexedPrimitive>(stream, p,
                                                     /*is_msa_row=*/false),
      {rk, oi})[0];
}

mx::array GenerateBlockMsaRowKeepMaskIndexed(int T,
                                             int N_eff,
                                             const mx::array& rng_msa_row,
                                             float drop_rate_msa,
                                             bool use_dropout,
                                             const mx::array& orig_idx_i32) {
  if (T <= 0 || N_eff <= 0) {
    return mx::zeros({std::max(T, 0), std::max(N_eff, 0), 256}, mx::uint8);
  }
  if (!use_dropout || drop_rate_msa <= 0.0f) {
    return mx::ones({T, N_eff, 256}, mx::uint8);
  }
  if (drop_rate_msa >= 1.0f) {
    return mx::zeros({T, N_eff, 256}, mx::uint8);
  }

  mx::array rk = (rng_msa_row.dtype() == mx::uint32)
                     ? mx::contiguous(rng_msa_row)
                     : mx::contiguous(mx::astype(rng_msa_row, mx::uint32));
  bool rng_batched = false;
  if (rk.ndim() == 3) {
    if ((rk.shape(0) != 1 && rk.shape(0) != T) || rk.shape(1) != 1 ||
        rk.shape(2) != 2) {
      throw std::invalid_argument(
          "GenerateBlockMsaRowKeepMaskIndexed: invalid 3D rng_msa_row shape");
    }
    rng_batched = (T > 1 && rk.shape(0) == T);
  } else if (rk.ndim() == 2) {
    if ((rk.shape(0) != 1 && rk.shape(0) != T) || rk.shape(1) != 2) {
      throw std::invalid_argument(
          "GenerateBlockMsaRowKeepMaskIndexed: invalid 2D rng_msa_row shape");
    }
    rng_batched = (T > 1 && rk.shape(0) == T);
  } else if (rk.ndim() == 1 && rk.shape(0) == 2) {
    rng_batched = false;
  } else {
    throw std::invalid_argument(
        "GenerateBlockMsaRowKeepMaskIndexed: rng_msa_row must be [2], [1|T, 2], or [1|T, 1, 2]");
  }
  mx::array oi = PrepareOrigIdxI32(orig_idx_i32, N_eff,
                                   "GenerateBlockMsaRowKeepMaskIndexed");

  M4DropoutParams p{};
  p.T = T;
  p.N = N_eff;
  p.rng_batched = rng_batched ? 1 : 0;
  p.keep_rate = 1.0f - drop_rate_msa;
  auto stream = mx::default_stream(mx::Device::gpu);
  return mx::array::make_arrays(
      {mx::Shape{T, N_eff, 256}}, {mx::uint8},
      std::make_shared<GenKeepMasksIndexedPrimitive>(stream, p,
                                                     /*is_msa_row=*/true),
      {rk, oi})[0];
}

}  // namespace metaljax

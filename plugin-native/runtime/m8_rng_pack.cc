#include "m8_hooks.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "mlx/mlx.h"
#include "mlx_metal_encoder.h"

namespace metaljax {
namespace {

namespace mx = mlx::core;

constexpr const char* kM8RngPackLibName = "evo_trunk_m8_rng_pack_v1";

struct M8RngPackParams {
  int32_t T;
  int32_t num_blocks;
  int32_t num_subkeys;
  int32_t write_subkeys;
  int32_t write_carry;
};

// Single-dispatch bit-exact JAX 0.11.2 Threefry2x32-20 Evoformer key packer.
// One SIMD group (32 threads) per batch item t in [0, T):
//   next_carry, iter_key = split(carry, 2)  -> threefry2x32_20(carry, 0, 0|1)
//   subkeys[b, s]        = split(iter_key, num_subkeys)[s]
//                                           -> threefry2x32_20(iter_key, 0, s)
// Lanes 0 and 1 compute next_carry and iter_key in parallel with zero barriers
// or threadgroup memory; simd_shuffle broadcasts both across all 32 lanes.
const std::string kM8RngPackMslSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline uint m8_rotl32(uint x, uint d) {
  return (x << d) | (x >> (32u - d));
}

inline void m8_tf_round(thread uint& x0, thread uint& x1, uint rot) {
  x0 += x1;
  x1 = m8_rotl32(x1, rot) ^ x0;
}

inline uint2 m8_threefry2x32_20(uint k0, uint k1, uint c0, uint c1) {
  const uint ks2 = k0 ^ k1 ^ 0x1BD11BDAu;
  uint a = c0 + k0;
  uint b = c1 + k1;

  m8_tf_round(a, b, 13u); m8_tf_round(a, b, 15u); m8_tf_round(a, b, 26u); m8_tf_round(a, b, 6u);
  a += k1; b += ks2 + 1u;
  m8_tf_round(a, b, 17u); m8_tf_round(a, b, 29u); m8_tf_round(a, b, 16u); m8_tf_round(a, b, 24u);
  a += ks2; b += k0 + 2u;
  m8_tf_round(a, b, 13u); m8_tf_round(a, b, 15u); m8_tf_round(a, b, 26u); m8_tf_round(a, b, 6u);
  a += k0; b += k1 + 3u;
  m8_tf_round(a, b, 17u); m8_tf_round(a, b, 29u); m8_tf_round(a, b, 16u); m8_tf_round(a, b, 24u);
  a += k1; b += ks2 + 4u;
  m8_tf_round(a, b, 13u); m8_tf_round(a, b, 15u); m8_tf_round(a, b, 26u); m8_tf_round(a, b, 6u);
  a += ks2; b += k0 + 5u;

  return uint2(a, b);
}

kernel void m8_rng_copy_bytes(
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

struct M8RngPackParams {
  int32_t T;
  int32_t num_blocks;
  int32_t num_subkeys;
  int32_t write_subkeys;
  int32_t write_carry;
};

kernel void m8_pack_evo_rng_keys(
    const device uint* root_keys [[buffer(0)]],
    device uint* out_keys        [[buffer(1)]],
    device uint* carry_out       [[buffer(2)]],
    constant M8RngPackParams& p  [[buffer(3)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_threadgroup]]) {
  if (tgid >= uint(p.T)) return;
  const ulong k_off = ulong(tgid) * 2ul;
  uint ck0 = root_keys[k_off + 0ul];
  uint ck1 = root_keys[k_off + 1ul];

  const uint nb = uint(p.num_blocks);
  const uint ns = uint(p.num_subkeys);
  const ulong batch_base = ulong(tgid) * ulong(nb) * ulong(ns) * 2ul;

  for (uint b = 0u; b < nb; ++b) {
    const uint2 split2 = m8_threefry2x32_20(ck0, ck1, 0u, lane & 1u);
    const uint next_ck0 = simd_shuffle(split2.x, 0u);
    const uint next_ck1 = simd_shuffle(split2.y, 0u);
    const uint ik0 = simd_shuffle(split2.x, 1u);
    const uint ik1 = simd_shuffle(split2.y, 1u);

    if (p.write_subkeys != 0) {
      const ulong blk_base = batch_base + ulong(b) * ulong(ns) * 2ul;
      for (uint s = lane; s < ns; s += 32u) {
        const uint2 sk = m8_threefry2x32_20(ik0, ik1, 0u, s);
        out_keys[blk_base + ulong(s) * 2ul + 0ul] = sk.x;
        out_keys[blk_base + ulong(s) * 2ul + 1ul] = sk.y;
      }
    }
    ck0 = next_ck0;
    ck1 = next_ck1;
  }

  if (p.write_carry != 0 && lane == 0u) {
    carry_out[k_off + 0ul] = ck0;
    carry_out[k_off + 1ul] = ck1;
  }
}
)MSL";

mx::array EnsureU32Aligned(mx::metal::CommandEncoder& enc,
                           mx::Stream s,
                           const mx::array& a,
                           std::vector<mx::array>& temps) {
  if ((static_cast<size_t>(a.offset()) & 3u) == 0u) {
    return a;
  }
  mx::array tmp = ZeroCopyPrimitive::AllocTemp(a.shape(), a.dtype());
  const uint64_t nbytes = static_cast<uint64_t>(a.nbytes());
  if (nbytes > 0) {
    auto* copy_pso = GetOrCompileKernel(s, kM8RngPackLibName, kM8RngPackMslSrc,
                                        "m8_rng_copy_bytes");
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

class PackEvoRngKeysPrimitive : public ZeroCopyPrimitive {
 public:
  PackEvoRngKeysPrimitive(mx::Stream s, M8RngPackParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array rk = EnsureU32Aligned(enc, stream(), inputs[0], temps);
    auto* pso = GetOrCompileKernel(stream(), kM8RngPackLibName,
                                   kM8RngPackMslSrc, "m8_pack_evo_rng_keys");
    SetPso(enc, pso);
    enc.set_input_array(rk, 0);
    enc.set_output_array(outputs[0], 1);
    enc.set_output_array(outputs[1], 2);
    SetBytes(enc, &p_, sizeof(p_), 3);
    DispatchThreadgroups(enc, static_cast<unsigned long>(p_.T), 1ul, 1ul, 32ul,
                         1ul, 1ul);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "M8PackEvoRngKeys"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const PackEvoRngKeysPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  M8RngPackParams p_;
};

}  // namespace

bool M8PoolRngAvailable() { return true; }

mx::array PackEvoRngKeysMetal(const mx::array& key,
                              int num_blocks,
                              int num_subkeys_per_block,
                              mx::array* carry_out) {
  if (num_blocks < 0 || num_subkeys_per_block < 0) {
    throw std::invalid_argument(
        "PackEvoRngKeysMetal: num_blocks and num_subkeys_per_block must be >= 0");
  }

  mx::array rk = (key.dtype() == mx::uint32)
                     ? mx::contiguous(key)
                     : mx::contiguous(mx::astype(key, mx::uint32));

  bool batched = false;
  int T = 1;
  if (rk.ndim() == 1 && rk.shape(0) == 2) {
    batched = false;
    T = 1;
  } else if (rk.ndim() == 2 && rk.shape(1) == 2) {
    const int64_t t64 = static_cast<int64_t>(rk.shape(0));
    if (t64 < 0 || t64 > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      throw std::invalid_argument("PackEvoRngKeysMetal: batch dimension T out of range");
    }
    batched = true;
    T = static_cast<int>(t64);
  } else {
    throw std::invalid_argument(
        "PackEvoRngKeysMetal: key must have shape [2] or [T, 2]");
  }

  // Checked 64-bit element-count math (reject overflow or absurd allocations > 2^26 u32).
  constexpr uint64_t kMaxPackedElems = 1ULL << 26;
  auto checked_mul = [](uint64_t a, uint64_t b) -> uint64_t {
    if (a == 0ULL || b == 0ULL) return 0ULL;
    if (a > kMaxPackedElems / b) {
      throw std::invalid_argument(
          "PackEvoRngKeysMetal: output size exceeds 2^26 uint32 limit");
    }
    return a * b;
  };
  (void)checked_mul(static_cast<uint64_t>(T), 2ULL);
  uint64_t total_elems = checked_mul(static_cast<uint64_t>(T),
                                     static_cast<uint64_t>(num_blocks));
  total_elems = checked_mul(total_elems,
                            static_cast<uint64_t>(num_subkeys_per_block));
  (void)checked_mul(total_elems, 2ULL);

  const mx::Shape out_shape =
      batched ? mx::Shape{T, num_blocks, num_subkeys_per_block, 2}
              : mx::Shape{num_blocks, num_subkeys_per_block, 2};
  const mx::Shape carry_shape = batched ? mx::Shape{T, 2} : mx::Shape{2};

  if (T == 0) {
    if (carry_out != nullptr) {
      *carry_out = mx::zeros(carry_shape, mx::uint32);
    }
    return mx::zeros(out_shape, mx::uint32);
  }

  const bool want_subkeys = (num_blocks > 0 && num_subkeys_per_block > 0);
  const bool want_carry = (carry_out != nullptr);
  if (!want_subkeys && !want_carry) {
    return mx::zeros(out_shape, mx::uint32);
  }

  // Keep both writable Metal slots non-empty and unaliased (Metal §5.2).
  // Note: num_blocks == 0 with want_carry routes through the kernel (0 loop
  // iterations) so outputs[1] is always a freshly allocated non-aliased buffer
  // (avoiding lazy mx::copy elision in MLX).
  const mx::Shape alloc_out_shape = want_subkeys ? out_shape : mx::Shape{2};
  M8RngPackParams p{};
  p.T = T;
  p.num_blocks = num_blocks;
  p.num_subkeys = num_subkeys_per_block;
  p.write_subkeys = want_subkeys ? 1 : 0;
  p.write_carry = want_carry ? 1 : 0;

  auto stream = mx::default_stream(mx::Device::gpu);
  std::vector<mx::array> outs = mx::array::make_arrays(
      {alloc_out_shape, carry_shape}, {mx::uint32, mx::uint32},
      std::make_shared<PackEvoRngKeysPrimitive>(stream, p), {rk});

  if (carry_out != nullptr) {
    *carry_out = outs[1];
  }
  return want_subkeys ? outs[0] : mx::zeros(out_shape, mx::uint32);
}

}  // namespace metaljax

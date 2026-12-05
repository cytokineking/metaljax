// Bit-exact 1-dispatch Metal Threefry2x32 kernel for JAX's threefry2x32_p.
// Replaces ~100+ unfused bitwise StableHLO ops per PRNG call with 1 kernel dispatch.
#include "threefry.h"

#include <mutex>
#include <string>

#include "mlx/fast.h"

namespace metaljax {
namespace {

namespace mx = mlx::core;

const std::string kThreefryHeader = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline uint rotl32(uint x, uint d) {
  return (x << d) | (x >> (32u - d));
}

inline void tf_round(thread uint& x0, thread uint& x1, uint rot) {
  x0 += x1;
  x1 = rotl32(x1, rot) ^ x0;
}
)MSL";

mx::fast::CustomKernelFunction BuildThreefryKernel() {
  const std::string body = R"MSL(
const uint N = uint(k1_shape[0]);
const uint idx = thread_position_in_grid.x;
if (idx >= N) return;

const uint ks0 = k1[idx];
const uint ks1 = k2[idx];
const uint ks2 = ks0 ^ ks1 ^ 0x1BD11BDAu;
uint a = x1[idx] + ks0;
uint b = x2[idx] + ks1;

tf_round(a, b, 13u); tf_round(a, b, 15u); tf_round(a, b, 26u); tf_round(a, b, 6u);
a += ks1; b += ks2 + 1u;

tf_round(a, b, 17u); tf_round(a, b, 29u); tf_round(a, b, 16u); tf_round(a, b, 24u);
a += ks2; b += ks0 + 2u;

tf_round(a, b, 13u); tf_round(a, b, 15u); tf_round(a, b, 26u); tf_round(a, b, 6u);
a += ks0; b += ks1 + 3u;

tf_round(a, b, 17u); tf_round(a, b, 29u); tf_round(a, b, 16u); tf_round(a, b, 24u);
a += ks1; b += ks2 + 4u;

tf_round(a, b, 13u); tf_round(a, b, 15u); tf_round(a, b, 26u); tf_round(a, b, 6u);
a += ks2; b += ks0 + 5u;

o1[idx] = a;
o2[idx] = b;
)MSL";
  return mx::fast::metal_kernel(
      "metal_threefry2x32_ffi",
      {"k1", "k2", "x1", "x2"},
      {"o1", "o2"},
      body, kThreefryHeader, /*ensure_row_contiguous=*/true);
}

const mx::fast::CustomKernelFunction& GetThreefryKernel() {
  static std::once_flag once;
  static mx::fast::CustomKernelFunction* k = nullptr;
  std::call_once(once, []() {
    k = new mx::fast::CustomKernelFunction(BuildThreefryKernel());
  });
  return *k;
}

inline mx::array AsContigU32Flat(const mx::array& a, int N) {
  mx::array u = (a.dtype() == mx::uint32) ? a : mx::astype(a, mx::uint32);
  return mx::reshape(mx::contiguous(u), {N});
}

}  // namespace

std::vector<mx::array> Threefry2x32(const std::vector<mx::array>& xs) {
  const mx::Shape orig_shape = xs[0].shape();
  const int N = static_cast<int>(xs[0].size());
  if (N == 0) {
    return {mx::zeros(orig_shape, mx::uint32),
            mx::zeros(orig_shape, mx::uint32)};
  }
  mx::array k1 = AsContigU32Flat(xs[0], N);
  mx::array k2 = AsContigU32Flat(xs[1], N);
  mx::array x1 = AsContigU32Flat(xs[2], N);
  mx::array x2 = AsContigU32Flat(xs[3], N);

  const int tg = std::min(256, std::max(1, N));
  const int grid = ((N + tg - 1) / tg) * tg;
  auto outs = GetThreefryKernel()(
      {k1, k2, x1, x2}, {{N}, {N}}, {mx::uint32, mx::uint32},
      {grid, 1, 1}, {tg, 1, 1}, {}, std::nullopt, false, {});
  return {mx::reshape(outs[0], orig_shape), mx::reshape(outs[1], orig_shape)};
}

}  // namespace metaljax

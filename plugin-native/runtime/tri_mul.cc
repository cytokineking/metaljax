// Fused Triangle Multiplication core (outgoing 'ikc,jkc->ijc' & incoming 'kjc,kic->ijc'):
// 32x32 threadgroup-coalesced mask*proj*sigmoid(gate) + [N,N,2C] -> [C,N,N] split-transpose,
// batched NAX GEMM, and tiled [C,N,N] -> [N,N,C] transpose (fwd + bwd, 7 dispatches total).
#include "tri_mul.h"

#include <mutex>
#include <string>

#include "mlx/fast.h"

namespace metaljax {
namespace {

namespace mx = mlx::core;

const std::string kTriMulHeader = R"MSL(
#include <metal_stdlib>
using namespace metal;
using bf16 = bfloat16_t;
)MSL";

mx::fast::CustomKernelFunction BuildGateTransposeFwd() {
  const std::string body = R"MSL(
const uint M = uint(proj_shape[0]);
const uint C2 = uint(proj_shape[1]);
const uint C = C2 >> 1;
const uint tx = thread_position_in_threadgroup.x;
const uint ty = thread_position_in_threadgroup.y;
const uint c_base = threadgroup_position_in_grid.x * 32;
const uint m_base = threadgroup_position_in_grid.y * 32;

threadgroup bf16 sa[32][33];
threadgroup bf16 sb[32][33];

const uint c_in = c_base + tx;
for (uint k = 0; k < 32; k += 8) {
  const uint lm = ty + k;
  const uint m = m_base + lm;
  if (m < M && c_in < C) {
    const float mv = float(mask[m]);
    const ulong off_l = ulong(m) * ulong(C2) + c_in;
    const ulong off_r = off_l + C;
    const float pl = float(proj[off_l]);
    const float gl = float(gate[off_l]);
    const float sl = 1.0f / (1.0f + exp(-gl));
    const float pr = float(proj[off_r]);
    const float gr = float(gate[off_r]);
    const float sr = 1.0f / (1.0f + exp(-gr));
    sa[lm][tx] = bf16(mv * pl * sl);
    sb[lm][tx] = bf16(mv * pr * sr);
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint m_out = m_base + tx;
for (uint k = 0; k < 32; k += 8) {
  const uint lc = ty + k;
  const uint c_out = c_base + lc;
  if (c_out < C && m_out < M) {
    const ulong dst = ulong(c_out) * ulong(M) + m_out;
    A_t[dst] = sa[tx][lc];
    B_t[dst] = sb[tx][lc];
  }
}
)MSL";
  return mx::fast::metal_kernel(
      "metaljax_tri_mul_gt_fwd",
      {"proj", "gate", "mask"},
      {"A_t", "B_t"},
      body, kTriMulHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildTranspose2D() {
  const std::string body = R"MSL(
const uint R = uint(src_shape[0]);
const uint K = uint(src_shape[1]);
const uint tx = thread_position_in_threadgroup.x;
const uint ty = thread_position_in_threadgroup.y;
const uint k_base = threadgroup_position_in_grid.x * 32;
const uint r_base = threadgroup_position_in_grid.y * 32;

threadgroup bf16 tile[32][33];

const uint k_in = k_base + tx;
for (uint s = 0; s < 32; s += 8) {
  const uint lr = ty + s;
  const uint r = r_base + lr;
  if (r < R && k_in < K) {
    tile[lr][tx] = src[ulong(r) * ulong(K) + k_in];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint r_out = r_base + tx;
for (uint s = 0; s < 32; s += 8) {
  const uint lk = ty + s;
  const uint k_out = k_base + lk;
  if (k_out < K && r_out < R) {
    dst[ulong(k_out) * ulong(R) + r_out] = tile[tx][lk];
  }
}
)MSL";
  return mx::fast::metal_kernel(
      "metaljax_tri_mul_t2d_bf16",
      {"src"},
      {"dst"},
      body, kTriMulHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildGateTransposeBwd() {
  const std::string body = R"MSL(
const uint M = uint(proj_shape[0]);
const uint C2 = uint(proj_shape[1]);
const uint C = C2 >> 1;
const uint tx = thread_position_in_threadgroup.x;
const uint ty = thread_position_in_threadgroup.y;
const uint c_base = threadgroup_position_in_grid.x * 32;
const uint m_base = threadgroup_position_in_grid.y * 32;

threadgroup bf16 sda[32][33];
threadgroup bf16 sdb[32][33];

const uint m_in = m_base + tx;
for (uint k = 0; k < 32; k += 8) {
  const uint lc = ty + k;
  const uint c = c_base + lc;
  if (c < C && m_in < M) {
    const ulong src = ulong(c) * ulong(M) + m_in;
    sda[lc][tx] = dA_t[src];
    sdb[lc][tx] = dB_t[src];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint c_out = c_base + tx;
for (uint k = 0; k < 32; k += 8) {
  const uint lm = ty + k;
  const uint m = m_base + lm;
  if (m < M && c_out < C) {
    const float mv = float(mask[m]);
    const float da = float(sda[tx][lm]);
    const float db = float(sdb[tx][lm]);
    const ulong off_l = ulong(m) * ulong(C2) + c_out;
    const ulong off_r = off_l + C;

    const float pl = float(proj[off_l]);
    const float gl = float(gate[off_l]);
    const float sl = 1.0f / (1.0f + exp(-gl));
    const float msl = mv * sl;
    dproj[off_l] = bf16(da * msl);
    dgate[off_l] = bf16(da * msl * pl * (1.0f - sl));

    const float pr = float(proj[off_r]);
    const float gr = float(gate[off_r]);
    const float sr = 1.0f / (1.0f + exp(-gr));
    const float msr = mv * sr;
    dproj[off_r] = bf16(db * msr);
    dgate[off_r] = bf16(db * msr * pr * (1.0f - sr));
  }
}
)MSL";
  return mx::fast::metal_kernel(
      "metaljax_tri_mul_gt_bwd",
      {"dA_t", "dB_t", "proj", "gate", "mask"},
      {"dproj", "dgate"},
      body, kTriMulHeader, /*ensure_row_contiguous=*/true);
}

struct TriMulKernels {
  mx::fast::CustomKernelFunction gt_fwd;
  mx::fast::CustomKernelFunction t2d;
  mx::fast::CustomKernelFunction gt_bwd;
};

const TriMulKernels& GetTriMulKernels() {
  static std::once_flag once;
  static TriMulKernels* k = nullptr;
  std::call_once(once, []() {
    k = new TriMulKernels{
        BuildGateTransposeFwd(),
        BuildTranspose2D(),
        BuildGateTransposeBwd(),
    };
  });
  return *k;
}

inline mx::array AsContigBf16(const mx::array& a) {
  mx::array b = (a.dtype() == mx::bfloat16) ? a : mx::astype(a, mx::bfloat16);
  return mx::contiguous(b);
}

}  // namespace

std::vector<mx::array> TriMulCoreForward(const std::vector<mx::array>& xs,
                                         bool incoming) {
  mx::array proj = AsContigBf16(xs[0]);
  mx::array gate = AsContigBf16(xs[1]);
  mx::array mask = AsContigBf16(xs[2]);
  const int N = proj.shape(0);
  const int C2 = proj.shape(2);
  const int C = C2 / 2;
  const int M = N * N;

  if (M == 0 || C == 0) {
    return {mx::zeros({N, N, C}, mx::bfloat16),
            mx::zeros({C, N, N}, mx::bfloat16),
            mx::zeros({C, N, N}, mx::bfloat16)};
  }

  const auto& k = GetTriMulKernels();
  const int g_c = (C + 31) / 32;
  const int g_m = (M + 31) / 32;

  auto ab = k.gt_fwd(
      {mx::reshape(proj, {M, C2}), mx::reshape(gate, {M, C2}),
       mx::reshape(mask, {M})},
      {{C, M}, {C, M}}, {mx::bfloat16, mx::bfloat16},
      {g_c * 32, g_m * 8, 1}, {32, 8, 1}, {}, std::nullopt, false, {});
  mx::array At = mx::reshape(ab[0], {C, N, N});
  mx::array Bt = mx::reshape(ab[1], {C, N, N});

  mx::array Yt = incoming
      ? mx::matmul(mx::swapaxes(Bt, 1, 2), At)
      : mx::matmul(At, mx::swapaxes(Bt, 1, 2));

  mx::array Y2 = k.t2d(
      {mx::reshape(mx::contiguous(Yt), {C, M})},
      {{M, C}}, {mx::bfloat16},
      {g_m * 32, g_c * 8, 1}, {32, 8, 1}, {}, std::nullopt, false, {})[0];
  return {mx::reshape(Y2, {N, N, C}), At, Bt};
}

std::vector<mx::array> TriMulCoreBackward(const std::vector<mx::array>& xs,
                                          bool incoming) {
  mx::array proj = AsContigBf16(xs[0]);
  mx::array gate = AsContigBf16(xs[1]);
  mx::array mask = AsContigBf16(xs[2]);
  mx::array At = AsContigBf16(xs[3]);
  mx::array Bt = AsContigBf16(xs[4]);
  mx::array dY = AsContigBf16(xs[5]);
  const int N = proj.shape(0);
  const int C2 = proj.shape(2);
  const int C = C2 / 2;
  const int M = N * N;

  if (M == 0 || C == 0) {
    return {mx::zeros({N, N, C2}, mx::bfloat16),
            mx::zeros({N, N, C2}, mx::bfloat16)};
  }

  const auto& k = GetTriMulKernels();
  const int g_c = (C + 31) / 32;
  const int g_m = (M + 31) / 32;

  mx::array dYt2 = k.t2d(
      {mx::reshape(dY, {M, C})},
      {{C, M}}, {mx::bfloat16},
      {g_c * 32, g_m * 8, 1}, {32, 8, 1}, {}, std::nullopt, false, {})[0];
  mx::array dYt = mx::reshape(dYt2, {C, N, N});

  mx::array dAt = incoming
      ? mx::matmul(Bt, dYt)
      : mx::matmul(dYt, Bt);
  mx::array dBt = incoming
      ? mx::matmul(At, mx::swapaxes(dYt, 1, 2))
      : mx::matmul(mx::swapaxes(dYt, 1, 2), At);

  auto dpg = k.gt_bwd(
      {mx::reshape(mx::contiguous(dAt), {C, M}),
       mx::reshape(mx::contiguous(dBt), {C, M}),
       mx::reshape(proj, {M, C2}), mx::reshape(gate, {M, C2}),
       mx::reshape(mask, {M})},
      {{M, C2}, {M, C2}}, {mx::bfloat16, mx::bfloat16},
      {g_c * 32, g_m * 8, 1}, {32, 8, 1}, {}, std::nullopt, false, {});
  return {mx::reshape(dpg[0], {N, N, C2}), mx::reshape(dpg[1], {N, N, C2})};
}

}  // namespace metaljax

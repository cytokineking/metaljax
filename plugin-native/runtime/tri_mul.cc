// Fused Triangle Multiplication core (outgoing 'ikc,jkc->ijc' & incoming 'kjc,kic->ijc'):
// - Fast path (METALJAX_TRIMUL_VEC4=1 default, M%4==0 && C%4==0): 64x64 threadgroup
//   bf16x4 (128B-coalesced) loads/stores, 4x4 in-register transpose, XOR-swizzled
//   bank-conflict-free shared memory (bf16x4[64][16]), hoisted bf16x4 bias loads,
//   and fast_exp2 sigmoid.
// - Scalar fallback (odd M/C or METALJAX_TRIMUL_VEC4=0): 32x32 threadgroup scalar kernels.
#include "tri_mul.h"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

#include "mlx/fast.h"

namespace metaljax {
namespace {

namespace mx = mlx::core;

bool UseTriMulVec4() {
  const char* s = std::getenv("METALJAX_TRIMUL_VEC4");
  return !s || std::strcmp(s, "0") != 0;
}

const std::string kTriMulHeader = R"MSL(
#include <metal_stdlib>
using namespace metal;
using bf16 = bfloat16_t;
using bf16x4 = vec<bf16, 4>;

inline float fast_sigmoid(float x) {
  return 1.0f / (1.0f + metal::fast::exp2(x * -1.4426950408889634f));
}
inline float4 fast_sigmoid4(float4 v) {
  return float4(fast_sigmoid(v[0]), fast_sigmoid(v[1]),
                fast_sigmoid(v[2]), fast_sigmoid(v[3]));
}
inline float4 bf4_to_f4(bf16x4 v) {
  return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}
inline bf16x4 f4_to_bf4(float4 v) {
  return bf16x4(bf16(v[0]), bf16(v[1]), bf16(v[2]), bf16(v[3]));
}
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

mx::fast::CustomKernelFunction BuildPg4GtFwd() {
  const std::string body = R"MSL(
const uint M = uint(pg_shape[0]), C4 = uint(pg_shape[1]), C = C4 >> 2;
const uint tx = thread_position_in_threadgroup.x, ty = thread_position_in_threadgroup.y;
const uint c_base = threadgroup_position_in_grid.x * 32, m_base = threadgroup_position_in_grid.y * 32;
threadgroup bf16 sa[32][33], sb[32][33];
const uint c_in = c_base + tx;
const float bpl = (c_in < C) ? float(bias[c_in]) : 0.0f;
const float bpr = (c_in < C) ? float(bias[c_in + C]) : 0.0f;
const float bgl = (c_in < C) ? float(bias[c_in + 2 * C]) : 0.0f;
const float bgr = (c_in < C) ? float(bias[c_in + 3 * C]) : 0.0f;
for (uint k = 0; k < 32; k += 8) {
  const uint lm = ty + k, m = m_base + lm;
  if (m < M && c_in < C) {
    const float mv = float(mask[m]);
    const ulong base = ulong(m) * ulong(C4) + c_in;
    const float pl = float(pg[base]) + bpl;
    const float pr = float(pg[base + C]) + bpr;
    const float gl = float(pg[base + 2 * C]) + bgl;
    const float gr = float(pg[base + 3 * C]) + bgr;
    sa[lm][tx] = bf16(mv * pl / (1.0f + exp(-gl)));
    sb[lm][tx] = bf16(mv * pr / (1.0f + exp(-gr)));
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint m_out = m_base + tx;
for (uint k = 0; k < 32; k += 8) {
  const uint lc = ty + k, c_out = c_base + lc;
  if (c_out < C && m_out < M) {
    const ulong dst = ulong(c_out) * ulong(M) + m_out;
    A_t[dst] = sa[tx][lc];
    B_t[dst] = sb[tx][lc];
  }
}
)MSL";
  return mx::fast::metal_kernel(
      "metaljax_tri_mul_pg4_gt_fwd",
      {"pg", "bias", "mask"},
      {"A_t", "B_t"},
      body, kTriMulHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildPg4GtBwd() {
  const std::string body = R"MSL(
const uint M = uint(pg_shape[0]), C4 = uint(pg_shape[1]), C = C4 >> 2;
const uint tx = thread_position_in_threadgroup.x, ty = thread_position_in_threadgroup.y;
const uint c_base = threadgroup_position_in_grid.x * 32, m_base = threadgroup_position_in_grid.y * 32;
threadgroup bf16 sda[32][33], sdb[32][33];
const uint m_in = m_base + tx;
for (uint k = 0; k < 32; k += 8) {
  const uint lc = ty + k, c_in = c_base + lc;
  if (c_in < C && m_in < M) {
    const ulong src = ulong(c_in) * ulong(M) + m_in;
    sda[lc][tx] = dA_t[src];
    sdb[lc][tx] = dB_t[src];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
const uint c_out = c_base + tx;
const float bpl = (c_out < C) ? float(bias[c_out]) : 0.0f;
const float bpr = (c_out < C) ? float(bias[c_out + C]) : 0.0f;
const float bgl = (c_out < C) ? float(bias[c_out + 2 * C]) : 0.0f;
const float bgr = (c_out < C) ? float(bias[c_out + 3 * C]) : 0.0f;
for (uint k = 0; k < 32; k += 8) {
  const uint lm = ty + k, m = m_base + lm;
  if (m < M && c_out < C) {
    const float mv = float(mask[m]);
    const ulong base = ulong(m) * ulong(C4) + c_out;
    const float da = float(sda[tx][lm]) * mv;
    const float db = float(sdb[tx][lm]) * mv;
    const float pl = float(pg[base]) + bpl;
    const float pr = float(pg[base + C]) + bpr;
    const float sl = 1.0f / (1.0f + exp(-(float(pg[base + 2 * C]) + bgl)));
    const float sr = 1.0f / (1.0f + exp(-(float(pg[base + 3 * C]) + bgr)));
    dpg[base]         = bf16(da * sl);
    dpg[base + C]     = bf16(db * sr);
    dpg[base + 2 * C] = bf16(da * pl * sl * (1.0f - sl));
    dpg[base + 3 * C] = bf16(db * pr * sr * (1.0f - sr));
  }
}
)MSL";
  return mx::fast::metal_kernel(
      "metaljax_tri_mul_pg4_gt_bwd",
      {"dA_t", "dB_t", "pg", "bias", "mask"},
      {"dpg"},
      body, kTriMulHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildGateTransposeFwdV4() {
  const std::string body = R"MSL(
const uint M = uint(proj_shape[0]);
const uint C2 = uint(proj_shape[1]);
const uint C = C2 >> 1;
const uint tx = thread_position_in_threadgroup.x;
const uint ty = thread_position_in_threadgroup.y;
const uint c_base = threadgroup_position_in_grid.x * 64;
const uint m_base = threadgroup_position_in_grid.y * 64;

threadgroup bf16x4 sa[64][16];
threadgroup bf16x4 sb[64][16];

bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
bf16x4 b0 = a0, b1 = a0, b2 = a0, b3 = a0;

const uint c4 = c_base + tx * 4;
if (c4 < C) {
  const uint m0 = m_base + ty * 4;
  if (m0 + 0 < M) {
    const float mv = float(mask[m0 + 0]);
    const ulong off_l = ulong(m0 + 0) * ulong(C2) + c4;
    a0 = f4_to_bf4((mv * bf4_to_f4(*(const device bf16x4*)(proj + off_l))) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(gate + off_l))));
    b0 = f4_to_bf4((mv * bf4_to_f4(*(const device bf16x4*)(proj + off_l + C))) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(gate + off_l + C))));
  }
  if (m0 + 1 < M) {
    const float mv = float(mask[m0 + 1]);
    const ulong off_l = ulong(m0 + 1) * ulong(C2) + c4;
    a1 = f4_to_bf4((mv * bf4_to_f4(*(const device bf16x4*)(proj + off_l))) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(gate + off_l))));
    b1 = f4_to_bf4((mv * bf4_to_f4(*(const device bf16x4*)(proj + off_l + C))) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(gate + off_l + C))));
  }
  if (m0 + 2 < M) {
    const float mv = float(mask[m0 + 2]);
    const ulong off_l = ulong(m0 + 2) * ulong(C2) + c4;
    a2 = f4_to_bf4((mv * bf4_to_f4(*(const device bf16x4*)(proj + off_l))) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(gate + off_l))));
    b2 = f4_to_bf4((mv * bf4_to_f4(*(const device bf16x4*)(proj + off_l + C))) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(gate + off_l + C))));
  }
  if (m0 + 3 < M) {
    const float mv = float(mask[m0 + 3]);
    const ulong off_l = ulong(m0 + 3) * ulong(C2) + c4;
    a3 = f4_to_bf4((mv * bf4_to_f4(*(const device bf16x4*)(proj + off_l))) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(gate + off_l))));
    b3 = f4_to_bf4((mv * bf4_to_f4(*(const device bf16x4*)(proj + off_l + C))) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(gate + off_l + C))));
  }
}

const uint sw = ty ^ tx;
const uint c_in = tx * 4;
sa[c_in + 0][sw] = bf16x4(a0[0], a1[0], a2[0], a3[0]);
sa[c_in + 1][sw] = bf16x4(a0[1], a1[1], a2[1], a3[1]);
sa[c_in + 2][sw] = bf16x4(a0[2], a1[2], a2[2], a3[2]);
sa[c_in + 3][sw] = bf16x4(a0[3], a1[3], a2[3], a3[3]);
sb[c_in + 0][sw] = bf16x4(b0[0], b1[0], b2[0], b3[0]);
sb[c_in + 1][sw] = bf16x4(b0[1], b1[1], b2[1], b3[1]);
sb[c_in + 2][sw] = bf16x4(b0[2], b1[2], b2[2], b3[2]);
sb[c_in + 3][sw] = bf16x4(b0[3], b1[3], b2[3], b3[3]);
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint m4 = m_base + tx * 4;
if (m4 < M) {
  const uint sw_out = tx ^ ty;
  for (uint j = 0; j < 4; ++j) {
    const uint c_loc = ty * 4 + j;
    const uint c_out = c_base + c_loc;
    if (c_out < C) {
      const ulong dst = ulong(c_out) * ulong(M) + m4;
      *(device bf16x4*)(A_t + dst) = sa[c_loc][sw_out];
      *(device bf16x4*)(B_t + dst) = sb[c_loc][sw_out];
    }
  }
}
)MSL";
  return mx::fast::metal_kernel(
      "metaljax_tri_mul_gt_fwd_v4",
      {"proj", "gate", "mask"},
      {"A_t", "B_t"},
      body, kTriMulHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildTranspose2DV4() {
  const std::string body = R"MSL(
const uint R = uint(src_shape[0]);
const uint K = uint(src_shape[1]);
const uint tx = thread_position_in_threadgroup.x;
const uint ty = thread_position_in_threadgroup.y;
const uint k_base = threadgroup_position_in_grid.x * 64;
const uint r_base = threadgroup_position_in_grid.y * 64;

threadgroup bf16x4 tile[64][16];

bf16x4 v0 = bf16x4(bf16(0.0f)), v1 = v0, v2 = v0, v3 = v0;
const uint k4 = k_base + tx * 4;
if (k4 < K) {
  const uint r0 = r_base + ty * 4;
  if (r0 + 0 < R) v0 = *(const device bf16x4*)(src + ulong(r0 + 0) * ulong(K) + k4);
  if (r0 + 1 < R) v1 = *(const device bf16x4*)(src + ulong(r0 + 1) * ulong(K) + k4);
  if (r0 + 2 < R) v2 = *(const device bf16x4*)(src + ulong(r0 + 2) * ulong(K) + k4);
  if (r0 + 3 < R) v3 = *(const device bf16x4*)(src + ulong(r0 + 3) * ulong(K) + k4);
}

const uint sw = ty ^ tx;
const uint k_in = tx * 4;
tile[k_in + 0][sw] = bf16x4(v0[0], v1[0], v2[0], v3[0]);
tile[k_in + 1][sw] = bf16x4(v0[1], v1[1], v2[1], v3[1]);
tile[k_in + 2][sw] = bf16x4(v0[2], v1[2], v2[2], v3[2]);
tile[k_in + 3][sw] = bf16x4(v0[3], v1[3], v2[3], v3[3]);
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint r4 = r_base + tx * 4;
if (r4 < R) {
  const uint sw_out = tx ^ ty;
  for (uint j = 0; j < 4; ++j) {
    const uint k_loc = ty * 4 + j;
    const uint k_out = k_base + k_loc;
    if (k_out < K) {
      *(device bf16x4*)(dst + ulong(k_out) * ulong(R) + r4) = tile[k_loc][sw_out];
    }
  }
}
)MSL";
  return mx::fast::metal_kernel(
      "metaljax_tri_mul_t2d_bf16_v4",
      {"src"},
      {"dst"},
      body, kTriMulHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildGateTransposeBwdV4() {
  const std::string body = R"MSL(
const uint M = uint(proj_shape[0]);
const uint C2 = uint(proj_shape[1]);
const uint C = C2 >> 1;
const uint tx = thread_position_in_threadgroup.x;
const uint ty = thread_position_in_threadgroup.y;
const uint c_base = threadgroup_position_in_grid.x * 64;
const uint m_base = threadgroup_position_in_grid.y * 64;

threadgroup bf16x4 sda[64][16];
threadgroup bf16x4 sdb[64][16];

bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
bf16x4 b0 = a0, b1 = a0, b2 = a0, b3 = a0;

const uint m4 = m_base + tx * 4;
if (m4 < M) {
  const uint c0 = c_base + ty * 4;
  if (c0 + 0 < C) {
    const ulong s = ulong(c0 + 0) * ulong(M) + m4;
    a0 = *(const device bf16x4*)(dA_t + s);
    b0 = *(const device bf16x4*)(dB_t + s);
  }
  if (c0 + 1 < C) {
    const ulong s = ulong(c0 + 1) * ulong(M) + m4;
    a1 = *(const device bf16x4*)(dA_t + s);
    b1 = *(const device bf16x4*)(dB_t + s);
  }
  if (c0 + 2 < C) {
    const ulong s = ulong(c0 + 2) * ulong(M) + m4;
    a2 = *(const device bf16x4*)(dA_t + s);
    b2 = *(const device bf16x4*)(dB_t + s);
  }
  if (c0 + 3 < C) {
    const ulong s = ulong(c0 + 3) * ulong(M) + m4;
    a3 = *(const device bf16x4*)(dA_t + s);
    b3 = *(const device bf16x4*)(dB_t + s);
  }
}

const uint sw = ty ^ tx;
const uint m_in = tx * 4;
sda[m_in + 0][sw] = bf16x4(a0[0], a1[0], a2[0], a3[0]);
sda[m_in + 1][sw] = bf16x4(a0[1], a1[1], a2[1], a3[1]);
sda[m_in + 2][sw] = bf16x4(a0[2], a1[2], a2[2], a3[2]);
sda[m_in + 3][sw] = bf16x4(a0[3], a1[3], a2[3], a3[3]);
sdb[m_in + 0][sw] = bf16x4(b0[0], b1[0], b2[0], b3[0]);
sdb[m_in + 1][sw] = bf16x4(b0[1], b1[1], b2[1], b3[1]);
sdb[m_in + 2][sw] = bf16x4(b0[2], b1[2], b2[2], b3[2]);
sdb[m_in + 3][sw] = bf16x4(b0[3], b1[3], b2[3], b3[3]);
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint c4 = c_base + tx * 4;
if (c4 < C) {
  const uint sw_out = tx ^ ty;
  for (uint j = 0; j < 4; ++j) {
    const uint m_loc = ty * 4 + j;
    const uint m = m_base + m_loc;
    if (m < M) {
      const float mv = float(mask[m]);
      const float4 da = bf4_to_f4(sda[m_loc][sw_out]);
      const float4 db = bf4_to_f4(sdb[m_loc][sw_out]);
      const ulong off_l = ulong(m) * ulong(C2) + c4;
      const ulong off_r = off_l + C;

      const float4 pl = bf4_to_f4(*(const device bf16x4*)(proj + off_l));
      const float4 sl = fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(gate + off_l)));
      const float4 msl = mv * sl;
      *(device bf16x4*)(dproj + off_l) = f4_to_bf4(da * msl);
      *(device bf16x4*)(dgate + off_l) = f4_to_bf4(da * msl * pl * (1.0f - sl));

      const float4 pr = bf4_to_f4(*(const device bf16x4*)(proj + off_r));
      const float4 sr = fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(gate + off_r)));
      const float4 msr = mv * sr;
      *(device bf16x4*)(dproj + off_r) = f4_to_bf4(db * msr);
      *(device bf16x4*)(dgate + off_r) = f4_to_bf4(db * msr * pr * (1.0f - sr));
    }
  }
}
)MSL";
  return mx::fast::metal_kernel(
      "metaljax_tri_mul_gt_bwd_v4",
      {"dA_t", "dB_t", "proj", "gate", "mask"},
      {"dproj", "dgate"},
      body, kTriMulHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildPg4GtFwdV4() {
  const std::string body = R"MSL(
const uint M = uint(pg_shape[0]), C4 = uint(pg_shape[1]), C = C4 >> 2;
const uint tx = thread_position_in_threadgroup.x;
const uint ty = thread_position_in_threadgroup.y;
const uint c_base = threadgroup_position_in_grid.x * 64;
const uint m_base = threadgroup_position_in_grid.y * 64;

threadgroup bf16x4 sa[64][16];
threadgroup bf16x4 sb[64][16];

bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
bf16x4 b0 = a0, b1 = a0, b2 = a0, b3 = a0;

const uint c4 = c_base + tx * 4;
if (c4 < C) {
  const float4 bpl = bf4_to_f4(*(const device bf16x4*)(bias + c4));
  const float4 bpr = bf4_to_f4(*(const device bf16x4*)(bias + c4 + C));
  const float4 bgl = bf4_to_f4(*(const device bf16x4*)(bias + c4 + 2 * C));
  const float4 bgr = bf4_to_f4(*(const device bf16x4*)(bias + c4 + 3 * C));
  const uint m0 = m_base + ty * 4;
  if (m0 + 0 < M) {
    const float mv = float(mask[m0 + 0]);
    const ulong base = ulong(m0 + 0) * ulong(C4) + c4;
    a0 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg + base)) + bpl)) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg + base + 2 * C)) + bgl));
    b0 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg + base + C)) + bpr)) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg + base + 3 * C)) + bgr));
  }
  if (m0 + 1 < M) {
    const float mv = float(mask[m0 + 1]);
    const ulong base = ulong(m0 + 1) * ulong(C4) + c4;
    a1 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg + base)) + bpl)) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg + base + 2 * C)) + bgl));
    b1 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg + base + C)) + bpr)) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg + base + 3 * C)) + bgr));
  }
  if (m0 + 2 < M) {
    const float mv = float(mask[m0 + 2]);
    const ulong base = ulong(m0 + 2) * ulong(C4) + c4;
    a2 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg + base)) + bpl)) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg + base + 2 * C)) + bgl));
    b2 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg + base + C)) + bpr)) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg + base + 3 * C)) + bgr));
  }
  if (m0 + 3 < M) {
    const float mv = float(mask[m0 + 3]);
    const ulong base = ulong(m0 + 3) * ulong(C4) + c4;
    a3 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg + base)) + bpl)) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg + base + 2 * C)) + bgl));
    b3 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg + base + C)) + bpr)) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg + base + 3 * C)) + bgr));
  }
}

const uint sw = ty ^ tx;
const uint c_in = tx * 4;
sa[c_in + 0][sw] = bf16x4(a0[0], a1[0], a2[0], a3[0]);
sa[c_in + 1][sw] = bf16x4(a0[1], a1[1], a2[1], a3[1]);
sa[c_in + 2][sw] = bf16x4(a0[2], a1[2], a2[2], a3[2]);
sa[c_in + 3][sw] = bf16x4(a0[3], a1[3], a2[3], a3[3]);
sb[c_in + 0][sw] = bf16x4(b0[0], b1[0], b2[0], b3[0]);
sb[c_in + 1][sw] = bf16x4(b0[1], b1[1], b2[1], b3[1]);
sb[c_in + 2][sw] = bf16x4(b0[2], b1[2], b2[2], b3[2]);
sb[c_in + 3][sw] = bf16x4(b0[3], b1[3], b2[3], b3[3]);
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint m4 = m_base + tx * 4;
if (m4 < M) {
  const uint sw_out = tx ^ ty;
  for (uint j = 0; j < 4; ++j) {
    const uint c_loc = ty * 4 + j;
    const uint c_out = c_base + c_loc;
    if (c_out < C) {
      const ulong dst = ulong(c_out) * ulong(M) + m4;
      *(device bf16x4*)(A_t + dst) = sa[c_loc][sw_out];
      *(device bf16x4*)(B_t + dst) = sb[c_loc][sw_out];
    }
  }
}
)MSL";
  return mx::fast::metal_kernel(
      "metaljax_tri_mul_pg4_gt_fwd_v4",
      {"pg", "bias", "mask"},
      {"A_t", "B_t"},
      body, kTriMulHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildPg4GtBwdV4() {
  const std::string body = R"MSL(
const uint M = uint(pg_shape[0]), C4 = uint(pg_shape[1]), C = C4 >> 2;
const uint tx = thread_position_in_threadgroup.x;
const uint ty = thread_position_in_threadgroup.y;
const uint c_base = threadgroup_position_in_grid.x * 64;
const uint m_base = threadgroup_position_in_grid.y * 64;

threadgroup bf16x4 sda[64][16];
threadgroup bf16x4 sdb[64][16];

bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
bf16x4 b0 = a0, b1 = a0, b2 = a0, b3 = a0;

const uint m4 = m_base + tx * 4;
if (m4 < M) {
  const uint c0 = c_base + ty * 4;
  if (c0 + 0 < C) {
    const ulong s = ulong(c0 + 0) * ulong(M) + m4;
    a0 = *(const device bf16x4*)(dA_t + s);
    b0 = *(const device bf16x4*)(dB_t + s);
  }
  if (c0 + 1 < C) {
    const ulong s = ulong(c0 + 1) * ulong(M) + m4;
    a1 = *(const device bf16x4*)(dA_t + s);
    b1 = *(const device bf16x4*)(dB_t + s);
  }
  if (c0 + 2 < C) {
    const ulong s = ulong(c0 + 2) * ulong(M) + m4;
    a2 = *(const device bf16x4*)(dA_t + s);
    b2 = *(const device bf16x4*)(dB_t + s);
  }
  if (c0 + 3 < C) {
    const ulong s = ulong(c0 + 3) * ulong(M) + m4;
    a3 = *(const device bf16x4*)(dA_t + s);
    b3 = *(const device bf16x4*)(dB_t + s);
  }
}

const uint sw = ty ^ tx;
const uint m_in = tx * 4;
sda[m_in + 0][sw] = bf16x4(a0[0], a1[0], a2[0], a3[0]);
sda[m_in + 1][sw] = bf16x4(a0[1], a1[1], a2[1], a3[1]);
sda[m_in + 2][sw] = bf16x4(a0[2], a1[2], a2[2], a3[2]);
sda[m_in + 3][sw] = bf16x4(a0[3], a1[3], a2[3], a3[3]);
sdb[m_in + 0][sw] = bf16x4(b0[0], b1[0], b2[0], b3[0]);
sdb[m_in + 1][sw] = bf16x4(b0[1], b1[1], b2[1], b3[1]);
sdb[m_in + 2][sw] = bf16x4(b0[2], b1[2], b2[2], b3[2]);
sdb[m_in + 3][sw] = bf16x4(b0[3], b1[3], b2[3], b3[3]);
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint c4 = c_base + tx * 4;
if (c4 < C) {
  const float4 bpl = bf4_to_f4(*(const device bf16x4*)(bias + c4));
  const float4 bpr = bf4_to_f4(*(const device bf16x4*)(bias + c4 + C));
  const float4 bgl = bf4_to_f4(*(const device bf16x4*)(bias + c4 + 2 * C));
  const float4 bgr = bf4_to_f4(*(const device bf16x4*)(bias + c4 + 3 * C));
  const uint sw_out = tx ^ ty;
  for (uint j = 0; j < 4; ++j) {
    const uint m_loc = ty * 4 + j;
    const uint m = m_base + m_loc;
    if (m < M) {
      const float mv = float(mask[m]);
      const ulong base = ulong(m) * ulong(C4) + c4;
      const float4 da = bf4_to_f4(sda[m_loc][sw_out]) * mv;
      const float4 db = bf4_to_f4(sdb[m_loc][sw_out]) * mv;
      const float4 pl = bf4_to_f4(*(const device bf16x4*)(pg + base)) + bpl;
      const float4 pr = bf4_to_f4(*(const device bf16x4*)(pg + base + C)) + bpr;
      const float4 sl = fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg + base + 2 * C)) + bgl);
      const float4 sr = fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg + base + 3 * C)) + bgr);
      *(device bf16x4*)(dpg + base)         = f4_to_bf4(da * sl);
      *(device bf16x4*)(dpg + base + C)     = f4_to_bf4(db * sr);
      *(device bf16x4*)(dpg + base + 2 * C) = f4_to_bf4(da * pl * sl * (1.0f - sl));
      *(device bf16x4*)(dpg + base + 3 * C) = f4_to_bf4(db * pr * sr * (1.0f - sr));
    }
  }
}
)MSL";
  return mx::fast::metal_kernel(
      "metaljax_tri_mul_pg4_gt_bwd_v4",
      {"dA_t", "dB_t", "pg", "bias", "mask"},
      {"dpg"},
      body, kTriMulHeader, /*ensure_row_contiguous=*/true);
}

struct TriMulKernels {
  mx::fast::CustomKernelFunction gt_fwd;
  mx::fast::CustomKernelFunction t2d;
  mx::fast::CustomKernelFunction gt_bwd;
  mx::fast::CustomKernelFunction pg4_fwd;
  mx::fast::CustomKernelFunction pg4_bwd;
  mx::fast::CustomKernelFunction gt_fwd_v4;
  mx::fast::CustomKernelFunction t2d_v4;
  mx::fast::CustomKernelFunction gt_bwd_v4;
  mx::fast::CustomKernelFunction pg4_fwd_v4;
  mx::fast::CustomKernelFunction pg4_bwd_v4;
};

const TriMulKernels& GetTriMulKernels() {
  static std::once_flag once;
  static TriMulKernels* k = nullptr;
  std::call_once(once, []() {
    k = new TriMulKernels{
        BuildGateTransposeFwd(),
        BuildTranspose2D(),
        BuildGateTransposeBwd(),
        BuildPg4GtFwd(),
        BuildPg4GtBwd(),
        BuildGateTransposeFwdV4(),
        BuildTranspose2DV4(),
        BuildGateTransposeBwdV4(),
        BuildPg4GtFwdV4(),
        BuildPg4GtBwdV4(),
    };
  });
  return *k;
}

inline mx::array AsContigBf16(const mx::array& a) {
  mx::array b = (a.dtype() == mx::bfloat16) ? a : mx::astype(a, mx::bfloat16);
  return mx::contiguous(b);
}

inline bool CanUseVec4(int M, int C) {
  return UseTriMulVec4() && ((M & 3) == 0) && ((C & 3) == 0);
}

}  // namespace

std::vector<mx::array> TriMulCoreForward(const std::vector<mx::array>& xs,
                                         bool incoming) {
  mx::array proj = AsContigBf16(xs[0]);
  mx::array gate = AsContigBf16(xs[1]);
  mx::array mask = AsContigBf16(xs[2]);
  const int N = proj.shape(0);
  const int C2 = proj.shape(2);
  if (C2 % 2 != 0) {
    throw std::invalid_argument(
        "TriMulCoreForward: packed channel dim C2 must be divisible by 2, got " +
        std::to_string(C2));
  }
  const int C = C2 / 2;
  const int M = N * N;

  if (M == 0 || C == 0) {
    return {mx::zeros({N, N, C}, mx::bfloat16),
            mx::zeros({C, N, N}, mx::bfloat16),
            mx::zeros({C, N, N}, mx::bfloat16)};
  }

  const auto& k = GetTriMulKernels();
  const bool v4 = CanUseVec4(M, C);
  const int g_c = v4 ? ((C + 63) / 64) : ((C + 31) / 32);
  const int g_m = v4 ? ((M + 63) / 64) : ((M + 31) / 32);

  auto ab = (v4 ? k.gt_fwd_v4 : k.gt_fwd)(
      {mx::reshape(proj, {M, C2}), mx::reshape(gate, {M, C2}),
       mx::reshape(mask, {M})},
      {{C, M}, {C, M}}, {mx::bfloat16, mx::bfloat16},
      v4 ? std::make_tuple(g_c * 16, g_m * 16, 1)
         : std::make_tuple(g_c * 32, g_m * 8, 1),
      v4 ? std::make_tuple(16, 16, 1) : std::make_tuple(32, 8, 1),
      {}, std::nullopt, false, {});
  mx::array At = mx::reshape(ab[0], {C, N, N});
  mx::array Bt = mx::reshape(ab[1], {C, N, N});

  mx::array Yt = incoming
      ? mx::matmul(mx::swapaxes(Bt, 1, 2), At)
      : mx::matmul(At, mx::swapaxes(Bt, 1, 2));

  mx::array Y2 = (v4 ? k.t2d_v4 : k.t2d)(
      {mx::reshape(Yt, {C, M})},
      {{M, C}}, {mx::bfloat16},
      v4 ? std::make_tuple(g_m * 16, g_c * 16, 1)
         : std::make_tuple(g_m * 32, g_c * 8, 1),
      v4 ? std::make_tuple(16, 16, 1) : std::make_tuple(32, 8, 1),
      {}, std::nullopt, false, {})[0];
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
  if (C2 % 2 != 0) {
    throw std::invalid_argument(
        "TriMulCoreBackward: packed channel dim C2 must be divisible by 2, got " +
        std::to_string(C2));
  }
  const int C = C2 / 2;
  const int M = N * N;

  if (M == 0 || C == 0) {
    return {mx::zeros({N, N, C2}, mx::bfloat16),
            mx::zeros({N, N, C2}, mx::bfloat16)};
  }

  const auto& k = GetTriMulKernels();
  const bool v4 = CanUseVec4(M, C);
  const int g_c = v4 ? ((C + 63) / 64) : ((C + 31) / 32);
  const int g_m = v4 ? ((M + 63) / 64) : ((M + 31) / 32);

  mx::array dYt2 = (v4 ? k.t2d_v4 : k.t2d)(
      {mx::reshape(dY, {M, C})},
      {{C, M}}, {mx::bfloat16},
      v4 ? std::make_tuple(g_c * 16, g_m * 16, 1)
         : std::make_tuple(g_c * 32, g_m * 8, 1),
      v4 ? std::make_tuple(16, 16, 1) : std::make_tuple(32, 8, 1),
      {}, std::nullopt, false, {})[0];
  mx::array dYt = mx::reshape(dYt2, {C, N, N});

  mx::array dAt = incoming
      ? mx::matmul(Bt, dYt)
      : mx::matmul(dYt, Bt);
  mx::array dBt = incoming
      ? mx::matmul(At, mx::swapaxes(dYt, 1, 2))
      : mx::matmul(mx::swapaxes(dYt, 1, 2), At);

  auto dpg = (v4 ? k.gt_bwd_v4 : k.gt_bwd)(
      {mx::reshape(dAt, {C, M}),
       mx::reshape(dBt, {C, M}),
       mx::reshape(proj, {M, C2}), mx::reshape(gate, {M, C2}),
       mx::reshape(mask, {M})},
      {{M, C2}, {M, C2}}, {mx::bfloat16, mx::bfloat16},
      v4 ? std::make_tuple(g_c * 16, g_m * 16, 1)
         : std::make_tuple(g_c * 32, g_m * 8, 1),
      v4 ? std::make_tuple(16, 16, 1) : std::make_tuple(32, 8, 1),
      {}, std::nullopt, false, {});
  return {mx::reshape(dpg[0], {N, N, C2}), mx::reshape(dpg[1], {N, N, C2})};
}

std::vector<mx::array> TriMulPg4Forward(const std::vector<mx::array>& xs,
                                        bool incoming) {
  mx::array pg = AsContigBf16(xs[0]);
  mx::array bias = AsContigBf16(xs[1]);
  mx::array mask = AsContigBf16(xs[2]);
  const int N = pg.shape(0);
  const int C4 = pg.shape(2);
  if (C4 % 4 != 0) {
    throw std::invalid_argument(
        "TriMulPg4Forward: packed channel dim C4 must be divisible by 4, got " +
        std::to_string(C4));
  }
  const int C = C4 / 4;
  const int M = N * N;
  if (M == 0 || C == 0) {
    return {mx::zeros({N, N, C}, mx::bfloat16),
            mx::zeros({C, N, N}, mx::bfloat16),
            mx::zeros({C, N, N}, mx::bfloat16)};
  }
  const auto& k = GetTriMulKernels();
  const bool v4 = CanUseVec4(M, C);
  const int g_c = v4 ? ((C + 63) / 64) : ((C + 31) / 32);
  const int g_m = v4 ? ((M + 63) / 64) : ((M + 31) / 32);
  auto ab = (v4 ? k.pg4_fwd_v4 : k.pg4_fwd)(
      {mx::reshape(pg, {M, C4}), mx::reshape(bias, {C4}),
       mx::reshape(mask, {M})},
      {{C, M}, {C, M}}, {mx::bfloat16, mx::bfloat16},
      v4 ? std::make_tuple(g_c * 16, g_m * 16, 1)
         : std::make_tuple(g_c * 32, g_m * 8, 1),
      v4 ? std::make_tuple(16, 16, 1) : std::make_tuple(32, 8, 1),
      {}, std::nullopt, false, {});
  mx::array At = mx::reshape(ab[0], {C, N, N});
  mx::array Bt = mx::reshape(ab[1], {C, N, N});
  mx::array Yt = incoming
      ? mx::matmul(mx::swapaxes(Bt, 1, 2), At)
      : mx::matmul(At, mx::swapaxes(Bt, 1, 2));
  mx::array Y2 = (v4 ? k.t2d_v4 : k.t2d)(
      {mx::reshape(Yt, {C, M})},
      {{M, C}}, {mx::bfloat16},
      v4 ? std::make_tuple(g_m * 16, g_c * 16, 1)
         : std::make_tuple(g_m * 32, g_c * 8, 1),
      v4 ? std::make_tuple(16, 16, 1) : std::make_tuple(32, 8, 1),
      {}, std::nullopt, false, {})[0];
  return {mx::reshape(Y2, {N, N, C}), At, Bt};
}

std::vector<mx::array> TriMulPg4Backward(const std::vector<mx::array>& xs,
                                         bool incoming) {
  mx::array pg = AsContigBf16(xs[0]);
  mx::array bias = AsContigBf16(xs[1]);
  mx::array mask = AsContigBf16(xs[2]);
  mx::array At = AsContigBf16(xs[3]);
  mx::array Bt = AsContigBf16(xs[4]);
  mx::array dY = AsContigBf16(xs[5]);
  const int N = pg.shape(0);
  const int C4 = pg.shape(2);
  if (C4 % 4 != 0) {
    throw std::invalid_argument(
        "TriMulPg4Backward: packed channel dim C4 must be divisible by 4, got " +
        std::to_string(C4));
  }
  const int C = C4 / 4;
  const int M = N * N;
  if (M == 0 || C == 0) {
    return {mx::zeros({N, N, C4}, mx::bfloat16)};
  }
  const auto& k = GetTriMulKernels();
  const bool v4 = CanUseVec4(M, C);
  const int g_c = v4 ? ((C + 63) / 64) : ((C + 31) / 32);
  const int g_m = v4 ? ((M + 63) / 64) : ((M + 31) / 32);
  mx::array dYt2 = (v4 ? k.t2d_v4 : k.t2d)(
      {mx::reshape(dY, {M, C})},
      {{C, M}}, {mx::bfloat16},
      v4 ? std::make_tuple(g_c * 16, g_m * 16, 1)
         : std::make_tuple(g_c * 32, g_m * 8, 1),
      v4 ? std::make_tuple(16, 16, 1) : std::make_tuple(32, 8, 1),
      {}, std::nullopt, false, {})[0];
  mx::array dYt = mx::reshape(dYt2, {C, N, N});
  mx::array dAt = incoming
      ? mx::matmul(Bt, dYt)
      : mx::matmul(dYt, Bt);
  mx::array dBt = incoming
      ? mx::matmul(At, mx::swapaxes(dYt, 1, 2))
      : mx::matmul(mx::swapaxes(dYt, 1, 2), At);
  auto dpg = (v4 ? k.pg4_bwd_v4 : k.pg4_bwd)(
      {mx::reshape(dAt, {C, M}),
       mx::reshape(dBt, {C, M}),
       mx::reshape(pg, {M, C4}), mx::reshape(bias, {C4}),
       mx::reshape(mask, {M})},
      {{M, C4}}, {mx::bfloat16},
      v4 ? std::make_tuple(g_c * 16, g_m * 16, 1)
         : std::make_tuple(g_c * 32, g_m * 8, 1),
      v4 ? std::make_tuple(16, 16, 1) : std::make_tuple(32, 8, 1),
      {}, std::nullopt, false, {})[0];
  return {mx::reshape(dpg, {N, N, C4})};
}

}  // namespace metaljax

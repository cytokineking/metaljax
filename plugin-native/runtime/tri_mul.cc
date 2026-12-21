// Fused Triangle Multiplication core (outgoing 'ikc,jkc->ijc' & incoming 'kjc,kic->ijc'):
// - Fast path (METALJAX_TRIMUL_VEC4=1 default, M%4==0 && C%4==0): 64x64 threadgroup
//   bf16x4 (128B-coalesced) loads/stores, 4x4 in-register transpose, XOR-swizzled
//   bank-conflict-free shared memory (bf16x4[64][16]), hoisted bf16x4 bias loads,
//   and fast_exp2 sigmoid.
// - Scalar fallback (odd M/C or METALJAX_TRIMUL_VEC4=0): 32x32 threadgroup scalar kernels.
#include "tri_mul.h"

#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>

#include "haiku_ln.h"
#include "mlx/fast.h"

namespace metaljax {
namespace {

namespace mx = mlx::core;

bool UseTriMulVec4() {
  const char* s = std::getenv("METALJAX_TRIMUL_VEC4");
  return !s || std::strcmp(s, "0") != 0;
}

bool UseTriMulFusedLn() {
  const char* s = std::getenv("METALJAX_TRIMUL_FUSED_LN");
  return !s || std::strcmp(s, "0") != 0;
}

const std::string kTriMulHeader = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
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

mx::fast::CustomKernelFunction BuildTranspose2DBatched() {
  const std::string body = R"MSL(
const uint R = uint(src_shape[1]);
const uint K = uint(src_shape[2]);
const uint t = threadgroup_position_in_grid.z;
const uint tx = thread_position_in_threadgroup.x;
const uint ty = thread_position_in_threadgroup.y;
const uint k_base = threadgroup_position_in_grid.x * 32;
const uint r_base = threadgroup_position_in_grid.y * 32;
const ulong plane = ulong(R) * ulong(K);
const device bf16* src_t = src + ulong(t) * plane;
device bf16* dst_t = dst + ulong(t) * plane;

threadgroup bf16 tile[32][33];

const uint k_in = k_base + tx;
for (uint s = 0; s < 32; s += 8) {
  const uint lr = ty + s;
  const uint r = r_base + lr;
  if (r < R && k_in < K) {
    tile[lr][tx] = src_t[ulong(r) * ulong(K) + k_in];
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint r_out = r_base + tx;
for (uint s = 0; s < 32; s += 8) {
  const uint lk = ty + s;
  const uint k_out = k_base + lk;
  if (k_out < K && r_out < R) {
    dst_t[ulong(k_out) * ulong(R) + r_out] = tile[tx][lk];
  }
}
)MSL";
  return mx::fast::metal_kernel(
      "metaljax_tri_mul_t2d_batched_bf16",
      {"src"},
      {"dst"},
      body, kTriMulHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildTranspose2DBatchedV4() {
  const std::string body = R"MSL(
const uint R = uint(src_shape[1]);
const uint K = uint(src_shape[2]);
const uint t = threadgroup_position_in_grid.z;
const uint tx = thread_position_in_threadgroup.x;
const uint ty = thread_position_in_threadgroup.y;
const uint k_base = threadgroup_position_in_grid.x * 64;
const uint r_base = threadgroup_position_in_grid.y * 64;
const ulong plane = ulong(R) * ulong(K);
const device bf16* src_t = src + ulong(t) * plane;
device bf16* dst_t = dst + ulong(t) * plane;

threadgroup bf16x4 tile[64][16];

bf16x4 v0 = bf16x4(bf16(0.0f)), v1 = v0, v2 = v0, v3 = v0;
const uint k4 = k_base + tx * 4;
if (k4 < K) {
  const uint r0 = r_base + ty * 4;
  if (r0 + 0 < R) v0 = *(const device bf16x4*)(src_t + ulong(r0 + 0) * ulong(K) + k4);
  if (r0 + 1 < R) v1 = *(const device bf16x4*)(src_t + ulong(r0 + 1) * ulong(K) + k4);
  if (r0 + 2 < R) v2 = *(const device bf16x4*)(src_t + ulong(r0 + 2) * ulong(K) + k4);
  if (r0 + 3 < R) v3 = *(const device bf16x4*)(src_t + ulong(r0 + 3) * ulong(K) + k4);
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
      *(device bf16x4*)(dst_t + ulong(k_out) * ulong(R) + r4) = tile[k_loc][sw_out];
    }
  }
}
)MSL";
  return mx::fast::metal_kernel(
      "metaljax_tri_mul_t2d_batched_bf16_v4",
      {"src"},
      {"dst"},
      body, kTriMulHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildPg4GtFwdBatched() {
  const std::string body = R"MSL(
const uint M = uint(pg_shape[1]), C4 = uint(pg_shape[2]), C = C4 >> 2;
const uint t = threadgroup_position_in_grid.z;
const uint tx = thread_position_in_threadgroup.x, ty = thread_position_in_threadgroup.y;
const uint c_base = threadgroup_position_in_grid.x * 32, m_base = threadgroup_position_in_grid.y * 32;
const device bf16* pg_t = pg + ulong(t) * ulong(M) * ulong(C4);
const ulong mask_off = (uint(mask_shape[0]) > 1) ? (ulong(t) * ulong(M)) : 0ul;
const device bf16* mask_t = mask + mask_off;
device bf16* A_tt = A_t + ulong(t) * ulong(C) * ulong(M);
device bf16* B_tt = B_t + ulong(t) * ulong(C) * ulong(M);
threadgroup bf16 sa[32][33], sb[32][33];
const uint c_in = c_base + tx;
const float bpl = (c_in < C) ? float(bias[c_in]) : 0.0f;
const float bpr = (c_in < C) ? float(bias[c_in + C]) : 0.0f;
const float bgl = (c_in < C) ? float(bias[c_in + 2 * C]) : 0.0f;
const float bgr = (c_in < C) ? float(bias[c_in + 3 * C]) : 0.0f;
for (uint k = 0; k < 32; k += 8) {
  const uint lm = ty + k, m = m_base + lm;
  if (m < M && c_in < C) {
    const float mv = float(mask_t[m]);
    const ulong base = ulong(m) * ulong(C4) + c_in;
    const float pl = float(pg_t[base]) + bpl;
    const float pr = float(pg_t[base + C]) + bpr;
    const float gl = float(pg_t[base + 2 * C]) + bgl;
    const float gr = float(pg_t[base + 3 * C]) + bgr;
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
    A_tt[dst] = sa[tx][lc];
    B_tt[dst] = sb[tx][lc];
  }
}
)MSL";
  return mx::fast::metal_kernel(
      "metaljax_tri_mul_pg4_gt_fwd_batched",
      {"pg", "bias", "mask"},
      {"A_t", "B_t"},
      body, kTriMulHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildPg4GtBwdBatched() {
  const std::string body = R"MSL(
const uint M = uint(pg_shape[1]), C4 = uint(pg_shape[2]), C = C4 >> 2;
const uint t = threadgroup_position_in_grid.z;
const uint tx = thread_position_in_threadgroup.x, ty = thread_position_in_threadgroup.y;
const uint c_base = threadgroup_position_in_grid.x * 32, m_base = threadgroup_position_in_grid.y * 32;
const device bf16* dA_tt = dA_t + ulong(t) * ulong(C) * ulong(M);
const device bf16* dB_tt = dB_t + ulong(t) * ulong(C) * ulong(M);
const device bf16* pg_t = pg + ulong(t) * ulong(M) * ulong(C4);
const ulong mask_off = (uint(mask_shape[0]) > 1) ? (ulong(t) * ulong(M)) : 0ul;
const device bf16* mask_t = mask + mask_off;
device bf16* dpg_t = dpg + ulong(t) * ulong(M) * ulong(C4);
threadgroup bf16 sda[32][33], sdb[32][33];
const uint m_in = m_base + tx;
for (uint k = 0; k < 32; k += 8) {
  const uint lc = ty + k, c_in = c_base + lc;
  if (c_in < C && m_in < M) {
    const ulong src = ulong(c_in) * ulong(M) + m_in;
    sda[lc][tx] = dA_tt[src];
    sdb[lc][tx] = dB_tt[src];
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
    const float mv = float(mask_t[m]);
    const ulong base = ulong(m) * ulong(C4) + c_out;
    const float da = float(sda[tx][lm]) * mv;
    const float db = float(sdb[tx][lm]) * mv;
    const float pl = float(pg_t[base]) + bpl;
    const float pr = float(pg_t[base + C]) + bpr;
    const float sl = 1.0f / (1.0f + exp(-(float(pg_t[base + 2 * C]) + bgl)));
    const float sr = 1.0f / (1.0f + exp(-(float(pg_t[base + 3 * C]) + bgr)));
    dpg_t[base]         = bf16(da * sl);
    dpg_t[base + C]     = bf16(db * sr);
    dpg_t[base + 2 * C] = bf16(da * pl * sl * (1.0f - sl));
    dpg_t[base + 3 * C] = bf16(db * pr * sr * (1.0f - sr));
  }
}
)MSL";
  return mx::fast::metal_kernel(
      "metaljax_tri_mul_pg4_gt_bwd_batched",
      {"dA_t", "dB_t", "pg", "bias", "mask"},
      {"dpg"},
      body, kTriMulHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildPg4GtFwdBatchedV4() {
  const std::string body = R"MSL(
const uint M = uint(pg_shape[1]), C4 = uint(pg_shape[2]), C = C4 >> 2;
const uint t = threadgroup_position_in_grid.z;
const uint tx = thread_position_in_threadgroup.x;
const uint ty = thread_position_in_threadgroup.y;
const uint c_base = threadgroup_position_in_grid.x * 64;
const uint m_base = threadgroup_position_in_grid.y * 64;
const device bf16* pg_t = pg + ulong(t) * ulong(M) * ulong(C4);
const ulong mask_off = (uint(mask_shape[0]) > 1) ? (ulong(t) * ulong(M)) : 0ul;
const device bf16* mask_t = mask + mask_off;
device bf16* A_tt = A_t + ulong(t) * ulong(C) * ulong(M);
device bf16* B_tt = B_t + ulong(t) * ulong(C) * ulong(M);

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
    const float mv = float(mask_t[m0 + 0]);
    const ulong base = ulong(m0 + 0) * ulong(C4) + c4;
    a0 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg_t + base)) + bpl)) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg_t + base + 2 * C)) + bgl));
    b0 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg_t + base + C)) + bpr)) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg_t + base + 3 * C)) + bgr));
  }
  if (m0 + 1 < M) {
    const float mv = float(mask_t[m0 + 1]);
    const ulong base = ulong(m0 + 1) * ulong(C4) + c4;
    a1 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg_t + base)) + bpl)) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg_t + base + 2 * C)) + bgl));
    b1 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg_t + base + C)) + bpr)) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg_t + base + 3 * C)) + bgr));
  }
  if (m0 + 2 < M) {
    const float mv = float(mask_t[m0 + 2]);
    const ulong base = ulong(m0 + 2) * ulong(C4) + c4;
    a2 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg_t + base)) + bpl)) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg_t + base + 2 * C)) + bgl));
    b2 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg_t + base + C)) + bpr)) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg_t + base + 3 * C)) + bgr));
  }
  if (m0 + 3 < M) {
    const float mv = float(mask_t[m0 + 3]);
    const ulong base = ulong(m0 + 3) * ulong(C4) + c4;
    a3 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg_t + base)) + bpl)) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg_t + base + 2 * C)) + bgl));
    b3 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg_t + base + C)) + bpr)) * fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg_t + base + 3 * C)) + bgr));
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
      *(device bf16x4*)(A_tt + dst) = sa[c_loc][sw_out];
      *(device bf16x4*)(B_tt + dst) = sb[c_loc][sw_out];
    }
  }
}
)MSL";
  return mx::fast::metal_kernel(
      "metaljax_tri_mul_pg4_gt_fwd_batched_v4",
      {"pg", "bias", "mask"},
      {"A_t", "B_t"},
      body, kTriMulHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildPg4GtBwdBatchedV4() {
  const std::string body = R"MSL(
const uint M = uint(pg_shape[1]), C4 = uint(pg_shape[2]), C = C4 >> 2;
const uint t = threadgroup_position_in_grid.z;
const uint tx = thread_position_in_threadgroup.x;
const uint ty = thread_position_in_threadgroup.y;
const uint c_base = threadgroup_position_in_grid.x * 64;
const uint m_base = threadgroup_position_in_grid.y * 64;
const device bf16* dA_tt = dA_t + ulong(t) * ulong(C) * ulong(M);
const device bf16* dB_tt = dB_t + ulong(t) * ulong(C) * ulong(M);
const device bf16* pg_t = pg + ulong(t) * ulong(M) * ulong(C4);
const ulong mask_off = (uint(mask_shape[0]) > 1) ? (ulong(t) * ulong(M)) : 0ul;
const device bf16* mask_t = mask + mask_off;
device bf16* dpg_t = dpg + ulong(t) * ulong(M) * ulong(C4);

threadgroup bf16x4 sda[64][16];
threadgroup bf16x4 sdb[64][16];

bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
bf16x4 b0 = a0, b1 = a0, b2 = a0, b3 = a0;

const uint m4 = m_base + tx * 4;
if (m4 < M) {
  const uint c0 = c_base + ty * 4;
  if (c0 + 0 < C) {
    const ulong s = ulong(c0 + 0) * ulong(M) + m4;
    a0 = *(const device bf16x4*)(dA_tt + s);
    b0 = *(const device bf16x4*)(dB_tt + s);
  }
  if (c0 + 1 < C) {
    const ulong s = ulong(c0 + 1) * ulong(M) + m4;
    a1 = *(const device bf16x4*)(dA_tt + s);
    b1 = *(const device bf16x4*)(dB_tt + s);
  }
  if (c0 + 2 < C) {
    const ulong s = ulong(c0 + 2) * ulong(M) + m4;
    a2 = *(const device bf16x4*)(dA_tt + s);
    b2 = *(const device bf16x4*)(dB_tt + s);
  }
  if (c0 + 3 < C) {
    const ulong s = ulong(c0 + 3) * ulong(M) + m4;
    a3 = *(const device bf16x4*)(dA_tt + s);
    b3 = *(const device bf16x4*)(dB_tt + s);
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
      const float mv = float(mask_t[m]);
      const ulong base = ulong(m) * ulong(C4) + c4;
      const float4 da = bf4_to_f4(sda[m_loc][sw_out]) * mv;
      const float4 db = bf4_to_f4(sdb[m_loc][sw_out]) * mv;
      const float4 pl = bf4_to_f4(*(const device bf16x4*)(pg_t + base)) + bpl;
      const float4 pr = bf4_to_f4(*(const device bf16x4*)(pg_t + base + C)) + bpr;
      const float4 sl = fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg_t + base + 2 * C)) + bgl);
      const float4 sr = fast_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg_t + base + 3 * C)) + bgr);
      *(device bf16x4*)(dpg_t + base)         = f4_to_bf4(da * sl);
      *(device bf16x4*)(dpg_t + base + C)     = f4_to_bf4(db * sr);
      *(device bf16x4*)(dpg_t + base + 2 * C) = f4_to_bf4(da * pl * sl * (1.0f - sl));
      *(device bf16x4*)(dpg_t + base + 3 * C) = f4_to_bf4(db * pr * sr * (1.0f - sr));
    }
  }
}
)MSL";
  return mx::fast::metal_kernel(
      "metaljax_tri_mul_pg4_gt_bwd_batched_v4",
      {"dA_t", "dB_t", "pg", "bias", "mask"},
      {"dpg"},
      body, kTriMulHeader, /*ensure_row_contiguous=*/true);
}

// Fused [T, 128, M] -> [T, M, 128] XOR-swizzled transpose + two-pass FP32 LayerNorm.
// Each 16x16 (256-thread, 8-simdgroup) threadgroup handles 64 rows of M x all 128 channels C.
// Eliminates the intermediate [T, M, 128] DRAM round-trip and separate HaikuLN launch.
mx::fast::CustomKernelFunction BuildT2dLnFwdV4C128() {
  const std::string body = R"MSL(
const uint M = uint(yt_shape[2]);
const uint t = threadgroup_position_in_grid.z;
const uint m_base = threadgroup_position_in_grid.y * 64;
const uint tx = thread_position_in_threadgroup.x;
const uint ty = thread_position_in_threadgroup.y;
const device bf16* yt_t = yt + ulong(t) * 128ul * ulong(M);
device bf16* y_ln_t = y_ln + ulong(t) * ulong(M) * 128ul;
device float* stats_t = stats + ulong(t) * ulong(M) * 2ul;

// Two 64x64 XOR-swizzled tiles (16 KiB total) covering C = [0..63] and [64..127].
threadgroup bf16x4 tile0[64][16];
threadgroup bf16x4 tile1[64][16];

const uint m4 = m_base + tx * 4;
const uint sw = ty ^ tx;
const uint m_in = tx * 4;

{
  bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
  if (m4 < M) {
    const uint c0 = ty * 4;
    a0 = *(const device bf16x4*)(yt_t + ulong(c0 + 0) * ulong(M) + m4);
    a1 = *(const device bf16x4*)(yt_t + ulong(c0 + 1) * ulong(M) + m4);
    a2 = *(const device bf16x4*)(yt_t + ulong(c0 + 2) * ulong(M) + m4);
    a3 = *(const device bf16x4*)(yt_t + ulong(c0 + 3) * ulong(M) + m4);
  }
  tile0[m_in + 0][sw] = bf16x4(a0[0], a1[0], a2[0], a3[0]);
  tile0[m_in + 1][sw] = bf16x4(a0[1], a1[1], a2[1], a3[1]);
  tile0[m_in + 2][sw] = bf16x4(a0[2], a1[2], a2[2], a3[2]);
  tile0[m_in + 3][sw] = bf16x4(a0[3], a1[3], a2[3], a3[3]);
}
{
  bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
  if (m4 < M) {
    const uint c0 = 64u + ty * 4;
    a0 = *(const device bf16x4*)(yt_t + ulong(c0 + 0) * ulong(M) + m4);
    a1 = *(const device bf16x4*)(yt_t + ulong(c0 + 1) * ulong(M) + m4);
    a2 = *(const device bf16x4*)(yt_t + ulong(c0 + 2) * ulong(M) + m4);
    a3 = *(const device bf16x4*)(yt_t + ulong(c0 + 3) * ulong(M) + m4);
  }
  tile1[m_in + 0][sw] = bf16x4(a0[0], a1[0], a2[0], a3[0]);
  tile1[m_in + 1][sw] = bf16x4(a0[1], a1[1], a2[1], a3[1]);
  tile1[m_in + 2][sw] = bf16x4(a0[2], a1[2], a2[2], a3[2]);
  tile1[m_in + 3][sw] = bf16x4(a0[3], a1[3], a2[3], a3[3]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint h_idx = lane >> 4;
const uint c_chunk = lane & 15u;
const uint j = lane * 4;
const float eps_val = eps[0];
const float4 sc = *(const device float4*)(scale + j);
const float4 of = *(const device float4*)(offset + j);

for (uint r = 0; r < 8; ++r) {
  const uint m_loc = sg * 8 + r;
  const uint m = m_base + m_loc;
  if (m < M) {
    const uint sw_r = c_chunk ^ (m_loc >> 2);
    const bf16x4 xv = (h_idx == 0u) ? tile0[m_loc][sw_r] : tile1[m_loc][sw_r];
    const float4 v = bf4_to_f4(xv);
    const float mean = simd_sum((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 128.0f);
    const float4 d = v - mean;
    const float var = simd_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f);
    const float rstd = rsqrt(var + eps_val);
    *(device bf16x4*)(y_ln_t + ulong(m) * 128ul + j) = f4_to_bf4(d * rstd * sc + of);
    if (lane == 0u) {
      *(device float2*)(stats_t + ulong(m) * 2ul) = float2(mean, rstd);
    }
  }
}
)MSL";
  return mx::fast::metal_kernel(
      "metaljax_tri_mul_t2d_ln_fwd_v4_c128",
      {"yt", "scale", "offset", "eps"},
      {"y_ln", "stats"},
      body, kTriMulHeader, /*ensure_row_contiguous=*/true);
}

// Fused LayerNorm backward (dX only, frozen weights) + [T, M, 128] -> [T, 128, M]
// XOR-swizzled transpose. Reads yt [T, 128, M] + dy [T, M, 128] + stats [T, M, 2]
// and writes dyt [T, 128, M] directly for dAt/dBt GEMMs.
mx::fast::CustomKernelFunction BuildLnBwdT2dV4C128() {
  const std::string body = R"MSL(
const uint M = uint(yt_shape[2]);
const uint t = threadgroup_position_in_grid.z;
const uint m_base = threadgroup_position_in_grid.y * 64;
const uint tx = thread_position_in_threadgroup.x;
const uint ty = thread_position_in_threadgroup.y;
const device bf16* yt_t = yt + ulong(t) * 128ul * ulong(M);
const device bf16* dy_t = dy + ulong(t) * ulong(M) * 128ul;
const device float* stats_t = stats + ulong(t) * ulong(M) * 2ul;
device bf16* dyt_t = dyt + ulong(t) * 128ul * ulong(M);

threadgroup bf16x4 tile0[64][16];
threadgroup bf16x4 tile1[64][16];

const uint m4 = m_base + tx * 4;
const uint sw = ty ^ tx;
const uint m_in = tx * 4;

// Step 1: Coalesced load yt [128, M] + 4x4 transpose into XOR-swizzled tile0/tile1.
{
  bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
  if (m4 < M) {
    const uint c0 = ty * 4;
    a0 = *(const device bf16x4*)(yt_t + ulong(c0 + 0) * ulong(M) + m4);
    a1 = *(const device bf16x4*)(yt_t + ulong(c0 + 1) * ulong(M) + m4);
    a2 = *(const device bf16x4*)(yt_t + ulong(c0 + 2) * ulong(M) + m4);
    a3 = *(const device bf16x4*)(yt_t + ulong(c0 + 3) * ulong(M) + m4);
  }
  tile0[m_in + 0][sw] = bf16x4(a0[0], a1[0], a2[0], a3[0]);
  tile0[m_in + 1][sw] = bf16x4(a0[1], a1[1], a2[1], a3[1]);
  tile0[m_in + 2][sw] = bf16x4(a0[2], a1[2], a2[2], a3[2]);
  tile0[m_in + 3][sw] = bf16x4(a0[3], a1[3], a2[3], a3[3]);
}
{
  bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
  if (m4 < M) {
    const uint c0 = 64u + ty * 4;
    a0 = *(const device bf16x4*)(yt_t + ulong(c0 + 0) * ulong(M) + m4);
    a1 = *(const device bf16x4*)(yt_t + ulong(c0 + 1) * ulong(M) + m4);
    a2 = *(const device bf16x4*)(yt_t + ulong(c0 + 2) * ulong(M) + m4);
    a3 = *(const device bf16x4*)(yt_t + ulong(c0 + 3) * ulong(M) + m4);
  }
  tile1[m_in + 0][sw] = bf16x4(a0[0], a1[0], a2[0], a3[0]);
  tile1[m_in + 1][sw] = bf16x4(a0[1], a1[1], a2[1], a3[1]);
  tile1[m_in + 2][sw] = bf16x4(a0[2], a1[2], a2[2], a3[2]);
  tile1[m_in + 3][sw] = bf16x4(a0[3], a1[3], a2[3], a3[3]);
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Step 2: In-place LayerNorm dX in registers -> write back to tile0/tile1.
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint h_idx = lane >> 4;
const uint c_chunk = lane & 15u;
const uint j = lane * 4;
const float4 sc = *(const device float4*)(scale + j);

for (uint r = 0; r < 8; ++r) {
  const uint m_loc = sg * 8 + r;
  const uint m = m_base + m_loc;
  if (m < M) {
    const uint sw_r = c_chunk ^ (m_loc >> 2);
    const bf16x4 xv = (h_idx == 0u) ? tile0[m_loc][sw_r] : tile1[m_loc][sw_r];
    const bf16x4 dyv = *(const device bf16x4*)(dy_t + ulong(m) * 128ul + j);
    const float2 st = *(const device float2*)(stats_t + ulong(m) * 2ul);
    const float mean = st[0], rstd = st[1];
    const float4 xh = (bf4_to_f4(xv) - mean) * rstd;
    const float4 gs = bf4_to_f4(dyv) * sc;
    const float c1 = simd_sum((gs[0] + gs[1]) + (gs[2] + gs[3])) * (1.0f / 128.0f);
    const float c2 = simd_sum((gs[0] * xh[0] + gs[1] * xh[1]) + (gs[2] * xh[2] + gs[3] * xh[3])) * (1.0f / 128.0f);
    const bf16x4 dxv = f4_to_bf4(rstd * (gs - c1 - xh * c2));
    if (h_idx == 0u) {
      tile0[m_loc][sw_r] = dxv;
    } else {
      tile1[m_loc][sw_r] = dxv;
    }
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

// Step 3: 4x4 in-register transpose back + coalesced store to dyt [128, M].
if (m4 < M) {
  {
    const bf16x4 v0 = tile0[m_in + 0][sw];
    const bf16x4 v1 = tile0[m_in + 1][sw];
    const bf16x4 v2 = tile0[m_in + 2][sw];
    const bf16x4 v3 = tile0[m_in + 3][sw];
    const uint c0 = ty * 4;
    *(device bf16x4*)(dyt_t + ulong(c0 + 0) * ulong(M) + m4) = bf16x4(v0[0], v1[0], v2[0], v3[0]);
    *(device bf16x4*)(dyt_t + ulong(c0 + 1) * ulong(M) + m4) = bf16x4(v0[1], v1[1], v2[1], v3[1]);
    *(device bf16x4*)(dyt_t + ulong(c0 + 2) * ulong(M) + m4) = bf16x4(v0[2], v1[2], v2[2], v3[2]);
    *(device bf16x4*)(dyt_t + ulong(c0 + 3) * ulong(M) + m4) = bf16x4(v0[3], v1[3], v2[3], v3[3]);
  }
  {
    const bf16x4 v0 = tile1[m_in + 0][sw];
    const bf16x4 v1 = tile1[m_in + 1][sw];
    const bf16x4 v2 = tile1[m_in + 2][sw];
    const bf16x4 v3 = tile1[m_in + 3][sw];
    const uint c0 = 64u + ty * 4;
    *(device bf16x4*)(dyt_t + ulong(c0 + 0) * ulong(M) + m4) = bf16x4(v0[0], v1[0], v2[0], v3[0]);
    *(device bf16x4*)(dyt_t + ulong(c0 + 1) * ulong(M) + m4) = bf16x4(v0[1], v1[1], v2[1], v3[1]);
    *(device bf16x4*)(dyt_t + ulong(c0 + 2) * ulong(M) + m4) = bf16x4(v0[2], v1[2], v2[2], v3[2]);
    *(device bf16x4*)(dyt_t + ulong(c0 + 3) * ulong(M) + m4) = bf16x4(v0[3], v1[3], v2[3], v3[3]);
  }
}
)MSL";
  return mx::fast::metal_kernel(
      "metaljax_tri_mul_ln_bwd_t2d_v4_c128",
      {"yt", "scale", "stats", "dy"},
      {"dyt"},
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
  mx::fast::CustomKernelFunction t2d_batched;
  mx::fast::CustomKernelFunction t2d_batched_v4;
  mx::fast::CustomKernelFunction pg4_fwd_batched;
  mx::fast::CustomKernelFunction pg4_bwd_batched;
  mx::fast::CustomKernelFunction pg4_fwd_batched_v4;
  mx::fast::CustomKernelFunction pg4_bwd_batched_v4;
  mx::fast::CustomKernelFunction t2d_ln_fwd_v4_c128;
  mx::fast::CustomKernelFunction ln_bwd_t2d_v4_c128;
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
        BuildTranspose2DBatched(),
        BuildTranspose2DBatchedV4(),
        BuildPg4GtFwdBatched(),
        BuildPg4GtBwdBatched(),
        BuildPg4GtFwdBatchedV4(),
        BuildPg4GtBwdBatchedV4(),
        BuildT2dLnFwdV4C128(),
        BuildLnBwdT2dV4C128(),
    };
  });
  return *k;
}

inline mx::array AsContigBf16(const mx::array& a) {
  mx::array b = (a.dtype() == mx::bfloat16) ? a : mx::astype(a, mx::bfloat16);
  return mx::contiguous(b);
}

inline mx::array AsContigF32(const mx::array& a) {
  mx::array b = (a.dtype() == mx::float32) ? a : mx::astype(a, mx::float32);
  return mx::contiguous(b);
}

inline bool CanUseVec4(int M, int C) {
  return UseTriMulVec4() && ((M & 3) == 0) && ((C & 3) == 0);
}

// Normalizes mask to [T, M] (per-trajectory) or [1, M] (broadcast across T).
mx::array NormalizeBatchedMask(const mx::array& mask, int T, int M) {
  const size_t sz = mask.size();
  const size_t msz = static_cast<size_t>(M);
  if (sz == static_cast<size_t>(T) * msz) {
    return mx::reshape(mask, {T, M});
  }
  if (sz == msz) {
    return mx::reshape(mask, {1, M});
  }
  throw std::invalid_argument(
      "TriMulPg4Batched: mask size must be N*N or T*N*N, got " +
      std::to_string(sz));
}

// Exact MLX fallback for tiny inputs (where fast::metal_kernel promotes size<8 to constant).
std::pair<mx::array, mx::array> Pg4GtBatchedFwdMlx(
    const mx::array& pg, const mx::array& bias, const mx::array& mask_2d,
    int T, int N, int C) {
  const int M = N * N;
  mx::array pg_f = mx::astype(mx::reshape(pg, {T, M, 4 * C}), mx::float32);
  mx::array b_f = mx::astype(mx::reshape(bias, {1, 1, 4 * C}), mx::float32);
  mx::array m_f = mx::astype(mx::reshape(mask_2d, {mask_2d.shape(0), M, 1}), mx::float32);
  mx::array pl = mx::add(mx::slice(pg_f, {0, 0, 0}, {T, M, C}),
                         mx::slice(b_f, {0, 0, 0}, {1, 1, C}));
  mx::array pr = mx::add(mx::slice(pg_f, {0, 0, C}, {T, M, 2 * C}),
                         mx::slice(b_f, {0, 0, C}, {1, 1, 2 * C}));
  mx::array gl = mx::add(mx::slice(pg_f, {0, 0, 2 * C}, {T, M, 3 * C}),
                         mx::slice(b_f, {0, 0, 2 * C}, {1, 1, 3 * C}));
  mx::array gr = mx::add(mx::slice(pg_f, {0, 0, 3 * C}, {T, M, 4 * C}),
                         mx::slice(b_f, {0, 0, 3 * C}, {1, 1, 4 * C}));
  mx::array a = mx::multiply(mx::multiply(m_f, pl), mx::sigmoid(gl));
  mx::array b = mx::multiply(mx::multiply(m_f, pr), mx::sigmoid(gr));
  mx::array at = mx::astype(mx::contiguous(mx::transpose(a, {0, 2, 1})), mx::bfloat16);
  mx::array bt = mx::astype(mx::contiguous(mx::transpose(b, {0, 2, 1})), mx::bfloat16);
  return {mx::reshape(at, {T * C, N, N}), mx::reshape(bt, {T * C, N, N})};
}

mx::array Pg4GtBatchedBwdMlx(
    const mx::array& dAt, const mx::array& dBt,
    const mx::array& pg, const mx::array& bias, const mx::array& mask_2d,
    int T, int N, int C) {
  const int M = N * N;
  mx::array da = mx::astype(mx::transpose(mx::reshape(dAt, {T, C, M}), {0, 2, 1}), mx::float32);
  mx::array db = mx::astype(mx::transpose(mx::reshape(dBt, {T, C, M}), {0, 2, 1}), mx::float32);
  mx::array pg_f = mx::astype(mx::reshape(pg, {T, M, 4 * C}), mx::float32);
  mx::array b_f = mx::astype(mx::reshape(bias, {1, 1, 4 * C}), mx::float32);
  mx::array m_f = mx::astype(mx::reshape(mask_2d, {mask_2d.shape(0), M, 1}), mx::float32);
  da = mx::multiply(da, m_f);
  db = mx::multiply(db, m_f);
  mx::array pl = mx::add(mx::slice(pg_f, {0, 0, 0}, {T, M, C}),
                         mx::slice(b_f, {0, 0, 0}, {1, 1, C}));
  mx::array pr = mx::add(mx::slice(pg_f, {0, 0, C}, {T, M, 2 * C}),
                         mx::slice(b_f, {0, 0, C}, {1, 1, 2 * C}));
  mx::array sl = mx::sigmoid(mx::add(mx::slice(pg_f, {0, 0, 2 * C}, {T, M, 3 * C}),
                                     mx::slice(b_f, {0, 0, 2 * C}, {1, 1, 3 * C})));
  mx::array sr = mx::sigmoid(mx::add(mx::slice(pg_f, {0, 0, 3 * C}, {T, M, 4 * C}),
                                     mx::slice(b_f, {0, 0, 3 * C}, {1, 1, 4 * C})));
  mx::array one = mx::array(1.0f, mx::float32);
  mx::array dpl = mx::multiply(da, sl);
  mx::array dpr = mx::multiply(db, sr);
  mx::array dgl = mx::multiply(mx::multiply(dpl, pl), mx::subtract(one, sl));
  mx::array dgr = mx::multiply(mx::multiply(dpr, pr), mx::subtract(one, sr));
  mx::array dpg = mx::concatenate({dpl, dpr, dgl, dgr}, /*axis=*/2);
  return mx::reshape(mx::astype(dpg, mx::bfloat16), {T, N, N, 4 * C});
}

// Helper: computes {At [T*C, N, N], Bt [T*C, N, N], Yt [T*C, N, N]} for T >= 1.
std::tuple<mx::array, mx::array, mx::array> Pg4BatchedGemmFwd(
    const mx::array& pg, const mx::array& bias, const mx::array& mask_2d,
    int T, int N, int C, bool incoming) {
  const int C4 = C * 4;
  const int M = N * N;
  const bool tiny = (pg.size() < 8 || bias.size() < 8 || mask_2d.size() < 8 || M < 4 || C < 4);
  mx::array At = pg, Bt = pg;
  if (tiny) {
    auto ab = Pg4GtBatchedFwdMlx(pg, bias, mask_2d, T, N, C);
    At = ab.first;
    Bt = ab.second;
  } else {
    const auto& k = GetTriMulKernels();
    const bool v4 = CanUseVec4(M, C);
    const int g_c = v4 ? ((C + 63) / 64) : ((C + 31) / 32);
    const int g_m = v4 ? ((M + 63) / 64) : ((M + 31) / 32);
    auto ab = (v4 ? k.pg4_fwd_batched_v4 : k.pg4_fwd_batched)(
        {mx::reshape(pg, {T, M, C4}), mx::reshape(bias, {C4}), mask_2d},
        {{T, C, M}, {T, C, M}}, {mx::bfloat16, mx::bfloat16},
        v4 ? std::make_tuple(g_c * 16, g_m * 16, T)
           : std::make_tuple(g_c * 32, g_m * 8, T),
        v4 ? std::make_tuple(16, 16, 1) : std::make_tuple(32, 8, 1),
        {}, std::nullopt, false, {});
    At = mx::reshape(ab[0], {T * C, N, N});
    Bt = mx::reshape(ab[1], {T * C, N, N});
  }
  mx::array Yt = incoming
      ? mx::matmul(mx::swapaxes(Bt, 1, 2), At)
      : mx::matmul(At, mx::swapaxes(Bt, 1, 2));
  return {At, Bt, Yt};
}

// Helper: given dYt [T*C, N, N], computes dAt, dBt via one batched GEMM each and pg4_bwd.
mx::array Pg4BatchedGemmBwd(
    const mx::array& pg, const mx::array& bias, const mx::array& mask_2d,
    const mx::array& At, const mx::array& Bt, const mx::array& dYt,
    int T, int N, int C, bool incoming) {
  const int C4 = C * 4;
  const int M = N * N;
  mx::array dAt = incoming
      ? mx::matmul(Bt, dYt)
      : mx::matmul(dYt, Bt);
  mx::array dBt = incoming
      ? mx::matmul(At, mx::swapaxes(dYt, 1, 2))
      : mx::matmul(mx::swapaxes(dYt, 1, 2), At);
  const bool tiny = (pg.size() < 8 || bias.size() < 8 || mask_2d.size() < 8 || M < 4 || C < 4);
  if (tiny) {
    return Pg4GtBatchedBwdMlx(dAt, dBt, pg, bias, mask_2d, T, N, C);
  }
  const auto& k = GetTriMulKernels();
  const bool v4 = CanUseVec4(M, C);
  const int g_c = v4 ? ((C + 63) / 64) : ((C + 31) / 32);
  const int g_m = v4 ? ((M + 63) / 64) : ((M + 31) / 32);
  auto dpg = (v4 ? k.pg4_bwd_batched_v4 : k.pg4_bwd_batched)(
      {mx::reshape(dAt, {T, C, M}),
       mx::reshape(dBt, {T, C, M}),
       mx::reshape(pg, {T, M, C4}), mx::reshape(bias, {C4}),
       mask_2d},
      {{T, M, C4}}, {mx::bfloat16},
      v4 ? std::make_tuple(g_c * 16, g_m * 16, T)
         : std::make_tuple(g_c * 32, g_m * 8, T),
      v4 ? std::make_tuple(16, 16, 1) : std::make_tuple(32, 8, 1),
      {}, std::nullopt, false, {})[0];
  return mx::reshape(dpg, {T, N, N, C4});
}

mx::array TransposeBatchedCmToMc(const mx::array& yt, int T, int C, int M) {
  if (yt.size() < 8 || M < 4 || C < 4) {
    return mx::contiguous(mx::transpose(mx::reshape(yt, {T, C, M}), {0, 2, 1}));
  }
  const auto& k = GetTriMulKernels();
  const bool v4 = CanUseVec4(M, C);
  const int g_c = v4 ? ((C + 63) / 64) : ((C + 31) / 32);
  const int g_m = v4 ? ((M + 63) / 64) : ((M + 31) / 32);
  return (v4 ? k.t2d_batched_v4 : k.t2d_batched)(
      {mx::reshape(yt, {T, C, M})},
      {{T, M, C}}, {mx::bfloat16},
      v4 ? std::make_tuple(g_m * 16, g_c * 16, T)
         : std::make_tuple(g_m * 32, g_c * 8, T),
      v4 ? std::make_tuple(16, 16, 1) : std::make_tuple(32, 8, 1),
      {}, std::nullopt, false, {})[0];
}

mx::array TransposeBatchedMcToCm(const mx::array& y, int T, int M, int C) {
  if (y.size() < 8 || M < 4 || C < 4) {
    return mx::contiguous(mx::transpose(mx::reshape(y, {T, M, C}), {0, 2, 1}));
  }
  const auto& k = GetTriMulKernels();
  const bool v4 = CanUseVec4(M, C);
  const int g_c = v4 ? ((C + 63) / 64) : ((C + 31) / 32);
  const int g_m = v4 ? ((M + 63) / 64) : ((M + 31) / 32);
  return (v4 ? k.t2d_batched_v4 : k.t2d_batched)(
      {mx::reshape(y, {T, M, C})},
      {{T, C, M}}, {mx::bfloat16},
      v4 ? std::make_tuple(g_c * 16, g_m * 16, T)
         : std::make_tuple(g_c * 32, g_m * 8, T),
      v4 ? std::make_tuple(16, 16, 1) : std::make_tuple(32, 8, 1),
      {}, std::nullopt, false, {})[0];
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

std::vector<mx::array> TriMulPg4BatchedForward(const std::vector<mx::array>& xs,
                                               bool incoming) {
  if (xs.size() < 3) {
    throw std::invalid_argument("TriMulPg4BatchedForward: expected 3 inputs");
  }
  mx::array pg = AsContigBf16(xs[0]);
  mx::array bias = AsContigBf16(xs[1]);
  mx::array mask = AsContigBf16(xs[2]);
  if (pg.ndim() != 4) {
    throw std::invalid_argument(
        "TriMulPg4BatchedForward: pg must be 4D [T, N, N, 4C]");
  }
  const int T = pg.shape(0);
  const int N = pg.shape(1);
  if (pg.shape(2) != N) {
    throw std::invalid_argument(
        "TriMulPg4BatchedForward: pg spatial dims must match [T, N, N, 4C]");
  }
  const int C4 = pg.shape(3);
  if (C4 % 4 != 0) {
    throw std::invalid_argument(
        "TriMulPg4BatchedForward: packed channel dim C4 must be divisible by 4, got " +
        std::to_string(C4));
  }
  if (bias.size() != static_cast<size_t>(C4)) {
    throw std::invalid_argument(
        "TriMulPg4BatchedForward: bias must have 4C elements");
  }
  const int C = C4 / 4;
  const int M = N * N;
  if (T == 0 || M == 0 || C == 0) {
    return {mx::zeros({T, N, N, C}, mx::bfloat16),
            mx::zeros({T * C, N, N}, mx::bfloat16),
            mx::zeros({T * C, N, N}, mx::bfloat16)};
  }
  mx::array mask_2d = NormalizeBatchedMask(mask, T, M);
  // Zero-overhead dispatch through existing T==1 path.
  if (T == 1) {
    auto out = TriMulPg4Forward(
        {mx::reshape(pg, {N, N, C4}), mx::reshape(bias, {C4}),
         mx::reshape(mask_2d, {N, N})},
        incoming);
    return {mx::reshape(out[0], {1, N, N, C}), out[1], out[2]};
  }
  auto [At, Bt, Yt] = Pg4BatchedGemmFwd(pg, bias, mask_2d, T, N, C, incoming);
  mx::array Y2 = TransposeBatchedCmToMc(Yt, T, C, M);
  return {mx::reshape(Y2, {T, N, N, C}), At, Bt};
}

std::vector<mx::array> TriMulPg4BatchedBackward(const std::vector<mx::array>& xs,
                                                bool incoming) {
  if (xs.size() < 6) {
    throw std::invalid_argument("TriMulPg4BatchedBackward: expected 6 inputs");
  }
  mx::array pg = AsContigBf16(xs[0]);
  mx::array bias = AsContigBf16(xs[1]);
  mx::array mask = AsContigBf16(xs[2]);
  mx::array At_in = AsContigBf16(xs[3]);
  mx::array Bt_in = AsContigBf16(xs[4]);
  mx::array dY = AsContigBf16(xs[5]);
  if (pg.ndim() != 4) {
    throw std::invalid_argument(
        "TriMulPg4BatchedBackward: pg must be 4D [T, N, N, 4C]");
  }
  const int T = pg.shape(0);
  const int N = pg.shape(1);
  if (pg.shape(2) != N) {
    throw std::invalid_argument(
        "TriMulPg4BatchedBackward: pg spatial dims must match [T, N, N, 4C]");
  }
  const int C4 = pg.shape(3);
  if (C4 % 4 != 0) {
    throw std::invalid_argument(
        "TriMulPg4BatchedBackward: packed channel dim C4 must be divisible by 4, got " +
        std::to_string(C4));
  }
  if (bias.size() != static_cast<size_t>(C4)) {
    throw std::invalid_argument(
        "TriMulPg4BatchedBackward: bias must have 4C elements");
  }
  const int C = C4 / 4;
  const int M = N * N;
  if (T == 0 || M == 0 || C == 0) {
    return {mx::zeros({T, N, N, C4}, mx::bfloat16)};
  }
  const size_t tcm = static_cast<size_t>(T) * static_cast<size_t>(C) * static_cast<size_t>(M);
  if (At_in.size() != tcm || Bt_in.size() != tcm || dY.size() != tcm) {
    throw std::invalid_argument(
        "TriMulPg4BatchedBackward: At/Bt/dY element count must equal T*C*N*N");
  }
  mx::array mask_2d = NormalizeBatchedMask(mask, T, M);
  // Zero-overhead dispatch through existing T==1 path.
  if (T == 1) {
    auto out = TriMulPg4Backward(
        {mx::reshape(pg, {N, N, C4}), mx::reshape(bias, {C4}),
         mx::reshape(mask_2d, {N, N}), mx::reshape(At_in, {C, N, N}),
         mx::reshape(Bt_in, {C, N, N}), mx::reshape(dY, {N, N, C})},
        incoming);
    return {mx::reshape(out[0], {1, N, N, C4})};
  }
  mx::array At = mx::reshape(At_in, {T * C, N, N});
  mx::array Bt = mx::reshape(Bt_in, {T * C, N, N});
  mx::array dYt2 = TransposeBatchedMcToCm(dY, T, M, C);
  mx::array dYt = mx::reshape(dYt2, {T * C, N, N});
  return {Pg4BatchedGemmBwd(pg, bias, mask_2d, At, Bt, dYt, T, N, C, incoming)};
}

std::vector<mx::array> TriMulPg4LnForward(const std::vector<mx::array>& xs,
                                          bool incoming) {
  if (xs.size() < 6) {
    throw std::invalid_argument("TriMulPg4LnForward: expected 6 inputs");
  }
  mx::array pg = AsContigBf16(xs[0]);
  mx::array bias = AsContigBf16(xs[1]);
  mx::array mask = AsContigBf16(xs[2]);
  mx::array ln_scale = AsContigF32(xs[3]);
  mx::array ln_offset = AsContigF32(xs[4]);
  mx::array eps = AsContigF32(xs[5]);

  const bool batched_4d = (pg.ndim() == 4);
  if (!batched_4d && pg.ndim() != 3) {
    throw std::invalid_argument(
        "TriMulPg4LnForward: pg must be 3D [N, N, 4C] or 4D [T, N, N, 4C]");
  }
  const int T = batched_4d ? pg.shape(0) : 1;
  const int N = batched_4d ? pg.shape(1) : pg.shape(0);
  if (pg.shape(batched_4d ? 2 : 1) != N) {
    throw std::invalid_argument(
        "TriMulPg4LnForward: pg spatial dims must be square [..., N, N, 4C]");
  }
  const int C4 = batched_4d ? pg.shape(3) : pg.shape(2);
  if (C4 % 4 != 0) {
    throw std::invalid_argument(
        "TriMulPg4LnForward: packed channel dim C4 must be divisible by 4, got " +
        std::to_string(C4));
  }
  const int C = C4 / 4;
  const int M = N * N;
  if (bias.size() != static_cast<size_t>(C4)) {
    throw std::invalid_argument("TriMulPg4LnForward: bias must have 4C elements");
  }
  if (ln_scale.size() != static_cast<size_t>(C) ||
      ln_offset.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument(
        "TriMulPg4LnForward: ln_scale and ln_offset must have C elements");
  }
  if (eps.size() != 1) {
    throw std::invalid_argument("TriMulPg4LnForward: eps must have 1 element");
  }
  mx::Shape y_shape = batched_4d ? mx::Shape{T, N, N, C} : mx::Shape{N, N, C};
  mx::Shape st_shape = batched_4d ? mx::Shape{T, N, N, 2} : mx::Shape{N, N, 2};
  if (T == 0 || M == 0 || C == 0) {
    return {mx::zeros(y_shape, mx::bfloat16),
            mx::zeros({T * C, N, N}, mx::bfloat16),
            mx::zeros({T * C, N, N}, mx::bfloat16),
            mx::zeros({T * C, N, N}, mx::bfloat16),
            mx::zeros(st_shape, mx::float32)};
  }

  mx::array mask_2d = NormalizeBatchedMask(mask, T, M);
  auto [At, Bt, Yt] = Pg4BatchedGemmFwd(pg, bias, mask_2d, T, N, C, incoming);

  const bool can_fuse = UseTriMulFusedLn() && UseTriMulVec4() &&
                        (C == 128) && ((M & 3) == 0) && (M >= 4);
  if (can_fuse) {
    const auto& k = GetTriMulKernels();
    const int g_m = (M + 63) / 64;
    auto outs = k.t2d_ln_fwd_v4_c128(
        {mx::reshape(Yt, {T, 128, M}),
         mx::reshape(ln_scale, {128}),
         mx::reshape(ln_offset, {128}),
         mx::reshape(eps, {1})},
        {{T, M, 128}, {T, M, 2}},
        {mx::bfloat16, mx::float32},
        {16, g_m * 16, T}, {16, 16, 1},
        {}, std::nullopt, false, {});
    return {mx::reshape(outs[0], y_shape), At, Bt, Yt,
            mx::reshape(outs[1], st_shape)};
  }

  mx::array Y2 = TransposeBatchedCmToMc(Yt, T, C, M);
  auto ln_outs = HaikuLayerNormForward(
      {mx::reshape(Y2, y_shape), mx::reshape(ln_scale, {C}),
       mx::reshape(ln_offset, {C}), mx::reshape(eps, {1})});
  return {ln_outs[0], At, Bt, Yt, ln_outs[1]};
}

std::vector<mx::array> TriMulPg4LnBackward(const std::vector<mx::array>& xs,
                                           bool incoming) {
  if (xs.size() < 9) {
    throw std::invalid_argument("TriMulPg4LnBackward: expected 9 inputs");
  }
  mx::array pg = AsContigBf16(xs[0]);
  mx::array bias = AsContigBf16(xs[1]);
  mx::array mask = AsContigBf16(xs[2]);
  mx::array At_in = AsContigBf16(xs[3]);
  mx::array Bt_in = AsContigBf16(xs[4]);
  mx::array Yt_in = AsContigBf16(xs[5]);
  mx::array ln_stats = AsContigF32(xs[6]);
  mx::array ln_scale = AsContigF32(xs[7]);
  mx::array dY_ln = AsContigBf16(xs[8]);

  const bool batched_4d = (pg.ndim() == 4);
  if (!batched_4d && pg.ndim() != 3) {
    throw std::invalid_argument(
        "TriMulPg4LnBackward: pg must be 3D [N, N, 4C] or 4D [T, N, N, 4C]");
  }
  const int T = batched_4d ? pg.shape(0) : 1;
  const int N = batched_4d ? pg.shape(1) : pg.shape(0);
  if (pg.shape(batched_4d ? 2 : 1) != N) {
    throw std::invalid_argument(
        "TriMulPg4LnBackward: pg spatial dims must be square [..., N, N, 4C]");
  }
  const int C4 = batched_4d ? pg.shape(3) : pg.shape(2);
  if (C4 % 4 != 0) {
    throw std::invalid_argument(
        "TriMulPg4LnBackward: packed channel dim C4 must be divisible by 4, got " +
        std::to_string(C4));
  }
  const int C = C4 / 4;
  const int M = N * N;
  mx::Shape pg_shape = batched_4d ? mx::Shape{T, N, N, C4} : mx::Shape{N, N, C4};
  if (T == 0 || M == 0 || C == 0) {
    return {mx::zeros(pg_shape, mx::bfloat16)};
  }
  const size_t tcm = static_cast<size_t>(T) * static_cast<size_t>(C) * static_cast<size_t>(M);
  if (bias.size() != static_cast<size_t>(C4)) {
    throw std::invalid_argument("TriMulPg4LnBackward: bias must have 4C elements");
  }
  if (ln_scale.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("TriMulPg4LnBackward: ln_scale must have C elements");
  }
  if (ln_stats.size() != static_cast<size_t>(T) * static_cast<size_t>(M) * 2) {
    throw std::invalid_argument("TriMulPg4LnBackward: ln_stats must have T*N*N*2 elements");
  }
  if (At_in.size() != tcm || Bt_in.size() != tcm || Yt_in.size() != tcm ||
      dY_ln.size() != tcm) {
    throw std::invalid_argument(
        "TriMulPg4LnBackward: At/Bt/Yt/dY_ln element count must equal T*C*N*N");
  }

  mx::array mask_2d = NormalizeBatchedMask(mask, T, M);
  mx::array At = mx::reshape(At_in, {T * C, N, N});
  mx::array Bt = mx::reshape(Bt_in, {T * C, N, N});
  mx::array Yt = mx::reshape(Yt_in, {T * C, N, N});

  mx::array dYt = Yt;
  const bool can_fuse = UseTriMulFusedLn() && UseTriMulVec4() &&
                        (C == 128) && ((M & 3) == 0) && (M >= 4);
  if (can_fuse) {
    const auto& k = GetTriMulKernels();
    const int g_m = (M + 63) / 64;
    mx::array dYt2 = k.ln_bwd_t2d_v4_c128(
        {mx::reshape(Yt, {T, 128, M}),
         mx::reshape(ln_scale, {128}),
         mx::reshape(ln_stats, {T, M, 2}),
         mx::reshape(dY_ln, {T, M, 128})},
        {{T, 128, M}}, {mx::bfloat16},
        {16, g_m * 16, T}, {16, 16, 1},
        {}, std::nullopt, false, {})[0];
    dYt = mx::reshape(dYt2, {T * C, N, N});
  } else {
    mx::Shape y_shape = batched_4d ? mx::Shape{T, N, N, C} : mx::Shape{N, N, C};
    mx::Shape st_shape = batched_4d ? mx::Shape{T, N, N, 2} : mx::Shape{N, N, 2};
    mx::array Y2 = TransposeBatchedCmToMc(Yt, T, C, M);
    mx::array dY = HaikuLayerNormBackward(
        {mx::reshape(Y2, y_shape), mx::reshape(ln_scale, {C}),
         mx::reshape(ln_stats, st_shape), mx::reshape(dY_ln, y_shape)},
        /*need_param_grads=*/false)[0];
    mx::array dYt2 = TransposeBatchedMcToCm(dY, T, M, C);
    dYt = mx::reshape(dYt2, {T * C, N, N});
  }

  mx::array dpg = Pg4BatchedGemmBwd(pg, bias, mask_2d, At, Bt, dYt, T, N, C, incoming);
  return {mx::reshape(dpg, pg_shape)};
}

}  // namespace metaljax

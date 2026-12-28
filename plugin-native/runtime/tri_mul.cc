// Fused Triangle Multiplication core (outgoing 'ikc,jkc->ijc' & incoming 'kjc,kic->ijc'):
// - Fast path (METALJAX_TRIMUL_VEC4=1 default, M%4==0 && C%4==0): 64x64 threadgroup
//   bf16x4 (128B-coalesced) loads/stores, 4x4 in-register transpose, XOR-swizzled
//   bank-conflict-free shared memory (bf16x4[64][16]), hoisted bf16x4 bias loads,
//   and exact precise::exp sign-stable sigmoid.
// - Scalar fallback (odd M/C or METALJAX_TRIMUL_VEC4=0): 32x32 threadgroup scalar kernels.
#include "tri_mul.h"

#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>

#include "flash_tri_attn.h"
#include "haiku_ln.h"
#include "m5_hooks.h"
#include "m6_hooks.h"
#include "m8_hooks.h"
#include "m10_hooks.h"
#include "mlx/fast.h"
#include "mlx_metal_encoder.h"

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

bool UseTriMulNax() {
  const char* s = std::getenv("METALJAX_TRIMUL_NAX");
  return (!s || std::strcmp(s, "0") != 0) && Metal4NaxAvailable();
}

const std::string kTriMulNaxHeader = R"MSL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
using bf16 = bfloat16_t;
)MSL";

mx::fast::CustomKernelFunction BuildNaxBatchedGemm(
    const char* name, int bm, int bn, int nsg, bool ta, bool tb) {
  std::string body;
  body += "const uint B = uint(A_shape[0]);\n";
  body += "const int N = int(A_shape[1]);\n";
  body += "const int c = int(threadgroup_position_in_grid.z);\n";
  body += "if (uint(c) >= B) return;\n";
  body += "const ulong plane = ulong(N) * ulong(N);\n";
  body += "const array<int32_t, 2> st = {1, N};\n";
  body += "auto tA = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>((device bf16*)A + ulong(c) * plane, dextents<int32_t, 2>(N, N), st);\n";
  body += "auto tB = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>((device bf16*)B_in + ulong(c) * plane, dextents<int32_t, 2>(N, N), st);\n";
  body += "auto tC = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(C_out + ulong(c) * plane, dextents<int32_t, 2>(N, N), st);\n";
  body += "constexpr auto desc = matmul2d_descriptor(" + std::to_string(bm) + ", " +
          std::to_string(bn) + ", static_cast<int>(metal::dynamic_extent), " +
          (ta ? "true" : "false") + ", " + (tb ? "true" : "false") +
          ", false, matmul2d_descriptor::mode::multiply);\n";
  body += "matmul2d<desc, execution_simdgroups<" + std::to_string(nsg) + ">> op;\n";
  body += "const int x = int(threadgroup_position_in_grid.x) * " + std::to_string(bn) + ";\n";
  body += "const int y = int(threadgroup_position_in_grid.y) * " + std::to_string(bm) + ";\n";
  body += ta ? "auto sA = tA.slice(y, 0);\n" : "auto sA = tA.slice(0, y);\n";
  body += tb ? "auto sB = tB.slice(0, x);\n" : "auto sB = tB.slice(x, 0);\n";
  body += "auto sC = tC.slice(x, y);\n";
  body += "op.run(sA, sB, sC);\n";
  return mx::fast::metal_kernel(
      name, {"A", "B_in"}, {"C_out"},
      body, kTriMulNaxHeader, /*ensure_row_contiguous=*/true);
}

const std::string kTriMulHeader = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
using bf16 = bfloat16_t;
using bf16x4 = vec<bf16, 4>;

inline float exact_sigmoid(float x) {
  const float e = metal::precise::exp(-fabs(x));
  const float d = 1.0f + e;
  const float r = 1.0f / d;
  const float q = e * r;
  return (x >= 0.0f) ? r : fma(fma(-q, d, e), r, q);
}
inline float4 exact_sigmoid4(float4 v) {
  return float4(exact_sigmoid(v[0]), exact_sigmoid(v[1]),
                exact_sigmoid(v[2]), exact_sigmoid(v[3]));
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
    const float sl = exact_sigmoid(gl);
    const float pr = float(proj[off_r]);
    const float gr = float(gate[off_r]);
    const float sr = exact_sigmoid(gr);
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
    const float sl = exact_sigmoid(gl);
    const float msl = mv * sl;
    dproj[off_l] = bf16(da * msl);
    dgate[off_l] = bf16(da * msl * pl * (1.0f - sl));

    const float pr = float(proj[off_r]);
    const float gr = float(gate[off_r]);
    const float sr = exact_sigmoid(gr);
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
    sa[lm][tx] = bf16(mv * pl * exact_sigmoid(gl));
    sb[lm][tx] = bf16(mv * pr * exact_sigmoid(gr));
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
    const float sl = exact_sigmoid(float(pg[base + 2 * C]) + bgl);
    const float sr = exact_sigmoid(float(pg[base + 3 * C]) + bgr);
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
    a0 = f4_to_bf4((mv * bf4_to_f4(*(const device bf16x4*)(proj + off_l))) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(gate + off_l))));
    b0 = f4_to_bf4((mv * bf4_to_f4(*(const device bf16x4*)(proj + off_l + C))) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(gate + off_l + C))));
  }
  if (m0 + 1 < M) {
    const float mv = float(mask[m0 + 1]);
    const ulong off_l = ulong(m0 + 1) * ulong(C2) + c4;
    a1 = f4_to_bf4((mv * bf4_to_f4(*(const device bf16x4*)(proj + off_l))) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(gate + off_l))));
    b1 = f4_to_bf4((mv * bf4_to_f4(*(const device bf16x4*)(proj + off_l + C))) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(gate + off_l + C))));
  }
  if (m0 + 2 < M) {
    const float mv = float(mask[m0 + 2]);
    const ulong off_l = ulong(m0 + 2) * ulong(C2) + c4;
    a2 = f4_to_bf4((mv * bf4_to_f4(*(const device bf16x4*)(proj + off_l))) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(gate + off_l))));
    b2 = f4_to_bf4((mv * bf4_to_f4(*(const device bf16x4*)(proj + off_l + C))) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(gate + off_l + C))));
  }
  if (m0 + 3 < M) {
    const float mv = float(mask[m0 + 3]);
    const ulong off_l = ulong(m0 + 3) * ulong(C2) + c4;
    a3 = f4_to_bf4((mv * bf4_to_f4(*(const device bf16x4*)(proj + off_l))) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(gate + off_l))));
    b3 = f4_to_bf4((mv * bf4_to_f4(*(const device bf16x4*)(proj + off_l + C))) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(gate + off_l + C))));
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
      const float4 sl = exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(gate + off_l)));
      const float4 msl = mv * sl;
      *(device bf16x4*)(dproj + off_l) = f4_to_bf4(da * msl);
      *(device bf16x4*)(dgate + off_l) = f4_to_bf4(da * msl * pl * (1.0f - sl));

      const float4 pr = bf4_to_f4(*(const device bf16x4*)(proj + off_r));
      const float4 sr = exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(gate + off_r)));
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
  auto load_b4 = [&](uint off) {
    return float4(float(bias[off + 0u]), float(bias[off + 1u]),
                  float(bias[off + 2u]), float(bias[off + 3u]));
  };
  const float4 bpl = load_b4(c4);
  const float4 bpr = load_b4(c4 + uint(C));
  const float4 bgl = load_b4(c4 + uint(2 * C));
  const float4 bgr = load_b4(c4 + uint(3 * C));
  const uint m0 = m_base + ty * 4;
  if (m0 + 0 < M) {
    const float mv = float(mask[m0 + 0]);
    const ulong base = ulong(m0 + 0) * ulong(C4) + c4;
    a0 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg + base)) + bpl)) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg + base + 2 * C)) + bgl));
    b0 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg + base + C)) + bpr)) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg + base + 3 * C)) + bgr));
  }
  if (m0 + 1 < M) {
    const float mv = float(mask[m0 + 1]);
    const ulong base = ulong(m0 + 1) * ulong(C4) + c4;
    a1 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg + base)) + bpl)) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg + base + 2 * C)) + bgl));
    b1 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg + base + C)) + bpr)) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg + base + 3 * C)) + bgr));
  }
  if (m0 + 2 < M) {
    const float mv = float(mask[m0 + 2]);
    const ulong base = ulong(m0 + 2) * ulong(C4) + c4;
    a2 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg + base)) + bpl)) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg + base + 2 * C)) + bgl));
    b2 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg + base + C)) + bpr)) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg + base + 3 * C)) + bgr));
  }
  if (m0 + 3 < M) {
    const float mv = float(mask[m0 + 3]);
    const ulong base = ulong(m0 + 3) * ulong(C4) + c4;
    a3 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg + base)) + bpl)) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg + base + 2 * C)) + bgl));
    b3 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg + base + C)) + bpr)) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg + base + 3 * C)) + bgr));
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
  auto load_b4 = [&](uint off) {
    return float4(float(bias[off + 0u]), float(bias[off + 1u]),
                  float(bias[off + 2u]), float(bias[off + 3u]));
  };
  const float4 bpl = load_b4(c4);
  const float4 bpr = load_b4(c4 + uint(C));
  const float4 bgl = load_b4(c4 + uint(2 * C));
  const float4 bgr = load_b4(c4 + uint(3 * C));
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
      const float4 sl = exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg + base + 2 * C)) + bgl);
      const float4 sr = exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg + base + 3 * C)) + bgr);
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
    sa[lm][tx] = bf16(mv * pl * exact_sigmoid(gl));
    sb[lm][tx] = bf16(mv * pr * exact_sigmoid(gr));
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
    const float sl = exact_sigmoid(float(pg_t[base + 2 * C]) + bgl);
    const float sr = exact_sigmoid(float(pg_t[base + 3 * C]) + bgr);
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
  auto load_b4 = [&](uint off) {
    return float4(float(bias[off + 0u]), float(bias[off + 1u]),
                  float(bias[off + 2u]), float(bias[off + 3u]));
  };
  const float4 bpl = load_b4(c4);
  const float4 bpr = load_b4(c4 + uint(C));
  const float4 bgl = load_b4(c4 + uint(2 * C));
  const float4 bgr = load_b4(c4 + uint(3 * C));
  const uint m0 = m_base + ty * 4;
  if (m0 + 0 < M) {
    const float mv = float(mask_t[m0 + 0]);
    const ulong base = ulong(m0 + 0) * ulong(C4) + c4;
    a0 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg_t + base)) + bpl)) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg_t + base + 2 * C)) + bgl));
    b0 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg_t + base + C)) + bpr)) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg_t + base + 3 * C)) + bgr));
  }
  if (m0 + 1 < M) {
    const float mv = float(mask_t[m0 + 1]);
    const ulong base = ulong(m0 + 1) * ulong(C4) + c4;
    a1 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg_t + base)) + bpl)) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg_t + base + 2 * C)) + bgl));
    b1 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg_t + base + C)) + bpr)) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg_t + base + 3 * C)) + bgr));
  }
  if (m0 + 2 < M) {
    const float mv = float(mask_t[m0 + 2]);
    const ulong base = ulong(m0 + 2) * ulong(C4) + c4;
    a2 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg_t + base)) + bpl)) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg_t + base + 2 * C)) + bgl));
    b2 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg_t + base + C)) + bpr)) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg_t + base + 3 * C)) + bgr));
  }
  if (m0 + 3 < M) {
    const float mv = float(mask_t[m0 + 3]);
    const ulong base = ulong(m0 + 3) * ulong(C4) + c4;
    a3 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg_t + base)) + bpl)) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg_t + base + 2 * C)) + bgl));
    b3 = f4_to_bf4((mv * (bf4_to_f4(*(const device bf16x4*)(pg_t + base + C)) + bpr)) * exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg_t + base + 3 * C)) + bgr));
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
  auto load_b4 = [&](uint off) {
    return float4(float(bias[off + 0u]), float(bias[off + 1u]),
                  float(bias[off + 2u]), float(bias[off + 3u]));
  };
  const float4 bpl = load_b4(c4);
  const float4 bpr = load_b4(c4 + uint(C));
  const float4 bgl = load_b4(c4 + uint(2 * C));
  const float4 bgr = load_b4(c4 + uint(3 * C));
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
      const float4 sl = exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg_t + base + 2 * C)) + bgl);
      const float4 sr = exact_sigmoid4(bf4_to_f4(*(const device bf16x4*)(pg_t + base + 3 * C)) + bgr);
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

struct TriMulNaxKernels {
  mx::fast::CustomKernelFunction nn_64x128_4sg;
  mx::fast::CustomKernelFunction nt_64x128_4sg;
  mx::fast::CustomKernelFunction tn_64x128_4sg;
  mx::fast::CustomKernelFunction nn_64x256_8sg;
};

const TriMulNaxKernels& GetTriMulNaxKernels() {
  static std::once_flag once;
  static TriMulNaxKernels* k = nullptr;
  std::call_once(once, []() {
    k = new TriMulNaxKernels{
        BuildNaxBatchedGemm("metaljax_tm_nax_nn_64x128", 64, 128, 4, false, false),
        BuildNaxBatchedGemm("metaljax_tm_nax_nt_64x128", 64, 128, 4, false, true),
        BuildNaxBatchedGemm("metaljax_tm_nax_tn_64x128", 64, 128, 4, true, false),
        BuildNaxBatchedGemm("metaljax_tm_nax_nn_64x256", 64, 256, 8, false, false),
    };
  });
  return *k;
}

mx::array NaxBatchedGemm(const mx::array& A, const mx::array& B, bool ta, bool tb) {
  const int batch = A.shape(0);
  const int N = A.shape(1);
  if (!UseTriMulNax() || batch <= 0 || N < 64) {
    mx::array l = ta ? mx::swapaxes(A, 1, 2) : A;
    mx::array r = tb ? mx::swapaxes(B, 1, 2) : B;
    return mx::matmul(l, r);
  }
  const auto& kn = GetTriMulNaxKernels();
  // Empirically on M5 Max (40-core NAX):
  //   - 64x256_8sg NN wins at N in [256, 512] (0.813ms vs 1.218ms at N=480)
  //   - 64x128_4sg wins for NT/TN at all N>=64 and for NN at N>512 or N<256.
  const bool use_256 = (!ta && !tb && N >= 256 && N <= 512);
  const auto& fn = use_256
      ? kn.nn_64x256_8sg
      : (ta ? kn.tn_64x128_4sg : (tb ? kn.nt_64x128_4sg : kn.nn_64x128_4sg));
  const int bn = use_256 ? 256 : 128;
  const int nsg = use_256 ? 8 : 4;
  const int gx = (N + bn - 1) / bn;
  const int gy = (N + 63) / 64;
  const int t = 32 * nsg;
  return fn({A, B}, {{batch, N, N}}, {mx::bfloat16},
            {gx * t, gy, batch}, {t, 1, 1},
            {}, std::nullopt, false, {})[0];
}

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
      ? NaxBatchedGemm(Bt, At, /*ta=*/true, /*tb=*/false)
      : NaxBatchedGemm(At, Bt, /*ta=*/false, /*tb=*/true);
  return {At, Bt, Yt};
}

// Helper: given dYt [T*C, N, N], computes dAt, dBt via M5 NAX matmul2d (when available)
// and pg4_bwd (with zero-overhead fallback to MLX mx::matmul on non-M5 Macs).
mx::array Pg4BatchedGemmBwd(
    const mx::array& pg, const mx::array& bias, const mx::array& mask_2d,
    const mx::array& At, const mx::array& Bt, const mx::array& dYt,
    int T, int N, int C, bool incoming) {
  const int C4 = C * 4;
  const int M = N * N;
  const bool tiny = (pg.size() < 8 || bias.size() < 8 || mask_2d.size() < 8 || M < 4 || C < 4);
  mx::array dAt = incoming
      ? NaxBatchedGemm(Bt, dYt, /*ta=*/false, /*tb=*/false)
      : NaxBatchedGemm(dYt, Bt, /*ta=*/false, /*tb=*/false);
  mx::array dBt = incoming
      ? NaxBatchedGemm(At, dYt, /*ta=*/false, /*tb=*/true)
      : NaxBatchedGemm(dYt, At, /*ta=*/true, /*tb=*/false);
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
      ? NaxBatchedGemm(Bt, At, /*ta=*/true, /*tb=*/false)
      : NaxBatchedGemm(At, Bt, /*ta=*/false, /*tb=*/true);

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
      ? NaxBatchedGemm(Bt, dYt, /*ta=*/false, /*tb=*/false)
      : NaxBatchedGemm(dYt, Bt, /*ta=*/false, /*tb=*/false);
  mx::array dBt = incoming
      ? NaxBatchedGemm(At, dYt, /*ta=*/false, /*tb=*/true)
      : NaxBatchedGemm(dYt, At, /*ta=*/true, /*tb=*/false);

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
      ? NaxBatchedGemm(Bt, At, /*ta=*/true, /*tb=*/false)
      : NaxBatchedGemm(At, Bt, /*ta=*/false, /*tb=*/true);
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
      ? NaxBatchedGemm(Bt, dYt, /*ta=*/false, /*tb=*/false)
      : NaxBatchedGemm(dYt, Bt, /*ta=*/false, /*tb=*/false);
  mx::array dBt = incoming
      ? NaxBatchedGemm(At, dYt, /*ta=*/false, /*tb=*/true)
      : NaxBatchedGemm(dYt, At, /*ta=*/true, /*tb=*/false);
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

namespace {

bool UseTriMulV2() {
  const char* s = std::getenv("METALJAX_TRIMUL_V2");
  return (!s || std::strcmp(s, "0") != 0) && Metal4NaxAvailable();
}

bool UseTriMulV3Static() {
  const char* s = std::getenv("METALJAX_TRIMUL_V3_STATIC");
  return (!s || std::strcmp(s, "0") != 0) && Metal4NaxAvailable();
}

bool UseTriMulBwdV3() {
  const char* s = std::getenv("METALJAX_M8_TRIMUL_BWD_V3");
  return (!s || std::strcmp(s, "0") != 0) && Metal4NaxAvailable();
}

bool UseM10TriMulSlcMpp() {
  return Metal4NaxAvailable() && M10TriMulSlcMppEnvEnabled();
}

struct TmV2GemmParams {
  int batch;
  int N;
  int a_off;
  int b_off;
  int c_off;
  int _pad;
};

struct TmV3GemmParams {
  int batch;
  int N;
  int gx;
  int gy;
  int a_off;
  int b_off;
  int c_off;
  int _pad;
};

struct TmV2LinParams {
  int T;
  int M;
  int C_in;
  int C;
  int mask_batched;
  int has_b_pg4;
  int src_t_off;
  int dst_t_off;
};

struct TmV3BwdLinParams {
  int T;
  int M;
  int C_in;
  int C;
  int mask_batched;
  int has_b_pg4;
  int has_add;
  int src_t_off;
};

struct TmV2LnParams {
  int T;
  int M;
  int has_ln_offset;
  float eps;
  int yt_t_off;
  int io_t_off;
};

std::string BuildTriMulV2MslLibrary() {
  return R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

using bfloat16_t = bfloat;
using bf16 = bfloat16_t;
using bf16x4 = vec<bf16, 4>;
using frag_f32 = vec<float, 8>;
using frag_bf16 = vec<bf16, 8>;

struct TmV2GemmParams {
  int batch;
  int N;
  int a_off;
  int b_off;
  int c_off;
  int _pad;
};

struct TmV3GemmParams {
  int batch;
  int N;
  int gx;
  int gy;
  int a_off;
  int b_off;
  int c_off;
  int _pad;
};

struct TmV2LinParams {
  int T;
  int M;
  int C_in;
  int C;
  int mask_batched;
  int has_b_pg4;
  int src_t_off;
  int dst_t_off;
};

struct TmV3BwdLinParams {
  int T;
  int M;
  int C_in;
  int C;
  int mask_batched;
  int has_b_pg4;
  int has_add;
  int src_t_off;
};

struct TmV2LnParams {
  int T;
  int M;
  int has_ln_offset;
  float eps;
  int yt_t_off;
  int io_t_off;
};

inline float tm_exact_sigmoid(float x) {
  const float e = metal::precise::exp(-fabs(x));
  const float d = 1.0f + e;
  const float r = 1.0f / d;
  const float q = e * r;
  return (x >= 0.0f) ? r : fma(fma(-q, d, e), r, q);
}
inline float4 tm_exact_sigmoid4(float4 v) {
  return float4(tm_exact_sigmoid(v[0]), tm_exact_sigmoid(v[1]),
                tm_exact_sigmoid(v[2]), tm_exact_sigmoid(v[3]));
}
inline float4 tm_bf4_to_f4(bf16x4 v) {
  return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}
inline bf16x4 tm_f4_to_bf4(float4 v) {
  return bf16x4(bf16(v[0]), bf16(v[1]), bf16(v[2]), bf16(v[3]));
}

inline short2 tm_nax_coord(ushort lane) {
  short qid = lane >> 2;
  short fm = ((qid & 4) | ((lane >> 1) & 3));
  short fn = ((qid & 2) | (lane & 1)) * 4;
  return short2(fn, fm);
}

// Verified Apple M5 NAX 32x32 cooperative_tensor<float> lane mapping (execution_simdgroup, cap=32).
inline short2 m9_ct32_coord(uint lane) {
  const ushort qid = ushort(lane) >> 2;
  const short sy = short((qid & 4) | ((lane >> 1) & 3));
  const short sx = short(((qid & 2) | (lane & 1)) * 4);
  return short2(sx, sy);
}

// Bank-conflict-free 5-bit XOR bijection for bf16x4 [32][32] (C=128) and [32][16] (C=64) tiles.
inline uint tm_swz_bf4_128(uint r, uint c4) {
  return c4 ^ (((r & 3u) ^ (r >> 3)) << 2) ^ ((r & 4u) >> 1) ^ ((r & 4u) << 2);
}
inline uint tm_swz_bf4_64(uint r, uint c4) {
  return (c4 ^ (((r & 3u) ^ (r >> 3)) << 2) ^ ((r & 4u) >> 1)) & 15u;
}

inline void tm_load_frag_vec(thread frag_bf16& dst, const device bf16* src,
                             int row_off, int col_off, int ld, short2 sc) {
  const bf16x4 v0 = *(const device bf16x4*)(src + ulong(row_off + sc.y) * ulong(ld) + col_off + sc.x);
  const bf16x4 v1 = *(const device bf16x4*)(src + ulong(row_off + sc.y + 8) * ulong(ld) + col_off + sc.x);
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

inline void tm_load_frag_rows(thread frag_bf16& dst, const device bf16* src,
                              int row_off, int col_off, int max_rows, int ld, short2 sc) {
  int r0 = row_off + sc.y;
  int r1 = r0 + 8;
  bf16x4 v0 = (r0 < max_rows) ? *(const device bf16x4*)(src + ulong(r0) * ulong(ld) + col_off + sc.x) : bf16x4(bf16(0.0f));
  bf16x4 v1 = (r1 < max_rows) ? *(const device bf16x4*)(src + ulong(r1) * ulong(ld) + col_off + sc.x) : bf16x4(bf16(0.0f));
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

inline void tm_load_frag_tg(thread frag_bf16& dst, const threadgroup bf16* src,
                            int row_off, int col_off, int ld, short2 sc) {
  const bf16x4 v0 = *(const threadgroup bf16x4*)(src + (row_off + sc.y) * ld + col_off + sc.x);
  const bf16x4 v1 = *(const threadgroup bf16x4*)(src + (row_off + sc.y + 8) * ld + col_off + sc.x);
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

template <bool trans_b>
inline void tm_nax_mma_16x32x16(
    thread frag_f32& c0, thread frag_f32& c1,
    const thread frag_bf16& a,
    const thread frag_bf16& b0, const thread frag_bf16& b1) {
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, false, trans_b, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<bf16, bf16, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<bf16, bf16, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
  for (short i = 0; i < 8; ++i) ct_a[i] = a[i];
  for (short i = 0; i < 8; ++i) { ct_b[i] = b0[i]; ct_b[8 + i] = b1[i]; }
  for (short i = 0; i < 8; ++i) { ct_c[i] = c0[i]; ct_c[8 + i] = c1[i]; }
  op.run(ct_a, ct_b, ct_c);
  for (short i = 0; i < 8; ++i) { c0[i] = ct_c[i]; c1[i] = ct_c[8 + i]; }
}

template <int BM, int BN, int NSG, bool TA, bool TB>
inline void tm_gemm_impl(
    const device bf16* A,
    const device bf16* B_in,
    device bf16* C_out,
    constant TmV2GemmParams& p,
    uint3 tgid) {
  const int c = int(tgid.z);
  if (c >= p.batch) return;
  const int N = p.N;
  const ulong plane = ulong(N) * ulong(N);
  const array<int32_t, 2> st = {1, N};
  auto tA = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(A) + ulong(c + p.a_off) * plane, dextents<int32_t, 2>(N, N), st);
  auto tB = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(B_in) + ulong(c + p.b_off) * plane, dextents<int32_t, 2>(N, N), st);
  auto tC = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      C_out + ulong(c + p.c_off) * plane, dextents<int32_t, 2>(N, N), st);
  constexpr auto desc = matmul2d_descriptor(
      BM, BN, static_cast<int>(metal::dynamic_extent), TA, TB, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  const int x = int(tgid.x) * BN;
  const int y = int(tgid.y) * BM;
  auto sA = TA ? tA.slice(y, 0) : tA.slice(0, y);
  auto sB = TB ? tB.slice(0, x) : tB.slice(x, 0);
  auto sC = tC.slice(x, y);
  op.run(sA, sB, sC);
}

[[kernel]] void tm_v2_gemm_nn_64x128(
    const device bf16* A [[buffer(0)]],
    const device bf16* B [[buffer(1)]],
    device bf16* C [[buffer(2)]],
    constant TmV2GemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  tm_gemm_impl<64, 128, 4, false, false>(A, B, C, p, tgid);
}
[[kernel]] void tm_v2_gemm_nt_64x128(
    const device bf16* A [[buffer(0)]],
    const device bf16* B [[buffer(1)]],
    device bf16* C [[buffer(2)]],
    constant TmV2GemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  tm_gemm_impl<64, 128, 4, false, true>(A, B, C, p, tgid);
}
[[kernel]] void tm_v2_gemm_tn_64x128(
    const device bf16* A [[buffer(0)]],
    const device bf16* B [[buffer(1)]],
    device bf16* C [[buffer(2)]],
    constant TmV2GemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  tm_gemm_impl<64, 128, 4, true, false>(A, B, C, p, tgid);
}
[[kernel]] void tm_v2_gemm_nn_64x256(
    const device bf16* A [[buffer(0)]],
    const device bf16* B [[buffer(1)]],
    device bf16* C [[buffer(2)]],
    constant TmV2GemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  tm_gemm_impl<64, 256, 8, false, false>(A, B, C, p, tgid);
}
[[kernel]] void tm_v2_gemm_nt_64x256(
    const device bf16* A [[buffer(0)]],
    const device bf16* B [[buffer(1)]],
    device bf16* C [[buffer(2)]],
    constant TmV2GemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  tm_gemm_impl<64, 256, 8, false, true>(A, B, C, p, tgid);
}
[[kernel]] void tm_v2_gemm_tn_64x256(
    const device bf16* A [[buffer(0)]],
    const device bf16* B [[buffer(1)]],
    device bf16* C [[buffer(2)]],
    constant TmV2GemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  tm_gemm_impl<64, 256, 8, true, false>(A, B, C, p, tgid);
}
[[kernel]] void tm_v2_gemm_nt_64x64(
    const device bf16* A [[buffer(0)]],
    const device bf16* B [[buffer(1)]],
    device bf16* C [[buffer(2)]],
    constant TmV2GemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  tm_gemm_impl<64, 64, 4, false, true>(A, B, C, p, tgid);
}
[[kernel]] void tm_v2_gemm_tn_64x64(
    const device bf16* A [[buffer(0)]],
    const device bf16* B [[buffer(1)]],
    device bf16* C [[buffer(2)]],
    constant TmV2GemmParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  tm_gemm_impl<64, 64, 4, true, false>(A, B, C, p, tgid);
}

// Wave M6-2 / M10-3: Metal 4 static tensor::slice<E0, E1> + zero-pad 4x4 Morton bijection
// (swizzle_log=2) + empirically winning 1sg/2sg tiles on Apple M5 Max NAX.
// Strictly lossless BF16xBF16 -> FP32 accumulation (relaxed_precision=false, mode::multiply).
template <int BM, int BN, int NSG, bool TA, bool TB, bool MORTON>
inline void tm_gemm_v3_impl(
    const device bf16* A,
    const device bf16* B_in,
    device bf16* C_out,
    constant TmV3GemmParams& p,
    uint3 tgid) {
  const int c = int(tgid.z);
  if (c >= p.batch) return;
  int tx = int(tgid.x);
  int ty = int(tgid.y);
  if constexpr (MORTON) {
    const int fx = p.gx & ~3;
    const int fy = p.gy & ~3;
    if (tx < fx && ty < fy) {
      const int bx = tx >> 2;
      const int by = ty >> 2;
      const int loc = ((ty & 3) << 2) | (tx & 3);
      const int mx = (loc & 1) | ((loc >> 1) & 2);
      const int my = ((loc >> 1) & 1) | ((loc >> 2) & 2);
      tx = (bx << 2) + mx;
      ty = (by << 2) + my;
    }
  }
  const int N = p.N;
  const ulong plane = ulong(N) * ulong(N);
  const array<int32_t, 2> st = {1, N};
  auto tA = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(A) + ulong(c + p.a_off) * plane, dextents<int32_t, 2>(N, N), st);
  auto tB = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(B_in) + ulong(c + p.b_off) * plane, dextents<int32_t, 2>(N, N), st);
  auto tC = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      C_out + ulong(c + p.c_off) * plane, dextents<int32_t, 2>(N, N), st);
  constexpr auto desc = matmul2d_descriptor(
      BM, BN, static_cast<int>(metal::dynamic_extent), TA, TB, false,
      matmul2d_descriptor::mode::multiply);
  using Scope = conditional_t<NSG == 1, execution_simdgroup, execution_simdgroups<NSG>>;
  matmul2d<desc, Scope> op;
  const int x = tx * BN;
  const int y = ty * BM;
  if (x + BN <= N && y + BM <= N) {
    auto sC = tC.template slice<BN, BM>(x, y);
    if constexpr (!TA && TB) {
      auto sA = tA.template slice<dynamic_extent, BM>(0, y);
      auto sB = tB.template slice<dynamic_extent, BN>(0, x);
      op.run(sA, sB, sC);
    } else if constexpr (TA && !TB) {
      auto sA = tA.template slice<BM, dynamic_extent>(y, 0);
      auto sB = tB.template slice<BN, dynamic_extent>(x, 0);
      op.run(sA, sB, sC);
    } else {
      auto sA = tA.template slice<dynamic_extent, BM>(0, y);
      auto sB = tB.template slice<BN, dynamic_extent>(x, 0);
      op.run(sA, sB, sC);
    }
  } else {
    auto sA = TA ? tA.slice(y, 0) : tA.slice(0, y);
    auto sB = TB ? tB.slice(0, x) : tB.slice(x, 0);
    auto sC = tC.slice(x, y);
    op.run(sA, sB, sC);
  }
}

#define DEFINE_TM_V3_GEMM(NAME, BM, BN, NSG, TA, TB, MORTON) \
[[kernel]] void NAME( \
    const device bf16* A [[buffer(0)]], \
    const device bf16* B [[buffer(1)]], \
    device bf16* C [[buffer(2)]], \
    constant TmV3GemmParams& p [[buffer(3)]], \
    uint3 tgid [[threadgroup_position_in_grid]]) { \
  tm_gemm_v3_impl<BM, BN, NSG, TA, TB, MORTON>(A, B, C, p, tgid); \
}

DEFINE_TM_V3_GEMM(tm_v3_gemm_nt_32x128_2_mz, 32, 128, 2, false, true,  true)
DEFINE_TM_V3_GEMM(tm_v3_gemm_nt_32x64_2_mz,  32,  64, 2, false, true,  true)
DEFINE_TM_V3_GEMM(tm_v3_gemm_nt_32x64_1,     32,  64, 1, false, true,  false)
DEFINE_TM_V3_GEMM(tm_v3_gemm_nt_64x64_4,     64,  64, 4, false, true,  false)
DEFINE_TM_V3_GEMM(tm_v3_gemm_tn_32x64_1_mz,  32,  64, 1, true,  false, true)
DEFINE_TM_V3_GEMM(tm_v3_gemm_tn_64x32_1,     64,  32, 1, true,  false, false)
DEFINE_TM_V3_GEMM(tm_v3_gemm_tn_64x64_2,     64,  64, 2, true,  false, false)
DEFINE_TM_V3_GEMM(tm_v3_gemm_tn_64x64_4,     64,  64, 4, true,  false, false)
DEFINE_TM_V3_GEMM(tm_v3_gemm_nn_32x64_1,     32,  64, 1, false, false, false)
DEFINE_TM_V3_GEMM(tm_v3_gemm_nn_32x128_2,    32, 128, 2, false, false, false)
DEFINE_TM_V3_GEMM(tm_v3_gemm_nn_64x64_2,     64,  64, 2, false, false, false)

// Fused forward: normed [T,M,C_in] @ w_pg4 [C_in,4*C] (+ b_pg4) * mask -> gate -> transpose -> At,Bt [T*C,M].
// Zero [T,M,4*C] pg tensor in DRAM! 8 simdgroups (256 threads) per 64_M x 64_C tile.
template <int C_IN, int C, bool ALIGN_M, bool M_VEC4>
inline void tm_v2_fwd_lin_impl(
    const device bf16* normed,
    const device bf16* mask,
    const device bf16* w_pg4,
    const device bf16* b_pg4,
    device bf16* At,
    device bf16* Bt,
    constant TmV2LinParams& p,
    uint3 tgid,
    uint tid,
    uint sg,
    ushort lane,
    threadgroup bf16x4 sa[64][16],
    threadgroup bf16x4 sb[64][16]) {
  constexpr int C4 = C * 4;
  const int M = p.M;
  const int t = int(tgid.z);
  const int t_src = t + p.src_t_off;
  const int t_dst = t + p.dst_t_off;
  const int c_base = int(tgid.x) * 64;
  const int m_base = int(tgid.y) * 64;
  const uint sg_m = sg >> 1;
  const uint sg_c = sg & 1u;
  const int r_sg = m_base + int(sg_m) * 16;
  const int c_sg = c_base + int(sg_c) * 32;
  const short2 sc = tm_nax_coord(lane);

  const device bf16* normed_t = normed + ulong(t_src) * ulong(M) * ulong(C_IN);
  const device bf16* mask_t = mask + (p.mask_batched ? (ulong(t_src) * ulong(M)) : 0ul);
  device bf16* At_t = At + ulong(t_dst) * ulong(C) * ulong(M);
  device bf16* Bt_t = Bt + ulong(t_dst) * ulong(C) * ulong(M);

  frag_f32 pl0 = frag_f32(0.0f), pl1 = frag_f32(0.0f);
  frag_f32 pr0 = frag_f32(0.0f), pr1 = frag_f32(0.0f);
  frag_f32 gl0 = frag_f32(0.0f), gl1 = frag_f32(0.0f);
  frag_f32 gr0 = frag_f32(0.0f), gr1 = frag_f32(0.0f);

  #pragma unroll
  for (int kk = 0; kk < C_IN; kk += 16) {
    frag_bf16 a, b0, b1;
    if constexpr (ALIGN_M) {
      tm_load_frag_vec(a, normed_t, r_sg, kk, C_IN, sc);
    } else {
      tm_load_frag_rows(a, normed_t, r_sg, kk, M, C_IN, sc);
    }
    tm_load_frag_vec(b0, w_pg4, kk, c_sg, C4, sc);
    tm_load_frag_vec(b1, w_pg4, kk, c_sg + 16, C4, sc);
    tm_nax_mma_16x32x16<false>(pl0, pl1, a, b0, b1);

    tm_load_frag_vec(b0, w_pg4, kk, C + c_sg, C4, sc);
    tm_load_frag_vec(b1, w_pg4, kk, C + c_sg + 16, C4, sc);
    tm_nax_mma_16x32x16<false>(pr0, pr1, a, b0, b1);

    tm_load_frag_vec(b0, w_pg4, kk, 2 * C + c_sg, C4, sc);
    tm_load_frag_vec(b1, w_pg4, kk, 2 * C + c_sg + 16, C4, sc);
    tm_nax_mma_16x32x16<false>(gl0, gl1, a, b0, b1);

    tm_load_frag_vec(b0, w_pg4, kk, 3 * C + c_sg, C4, sc);
    tm_load_frag_vec(b1, w_pg4, kk, 3 * C + c_sg + 16, C4, sc);
    tm_nax_mma_16x32x16<false>(gr0, gr1, a, b0, b1);
  }

  const float4 bpl0 = p.has_b_pg4 ? tm_bf4_to_f4(*(const device bf16x4*)(b_pg4 + c_sg + sc.x)) : float4(0.0f);
  const float4 bpl1 = p.has_b_pg4 ? tm_bf4_to_f4(*(const device bf16x4*)(b_pg4 + c_sg + 16 + sc.x)) : float4(0.0f);
  const float4 bpr0 = p.has_b_pg4 ? tm_bf4_to_f4(*(const device bf16x4*)(b_pg4 + C + c_sg + sc.x)) : float4(0.0f);
  const float4 bpr1 = p.has_b_pg4 ? tm_bf4_to_f4(*(const device bf16x4*)(b_pg4 + C + c_sg + 16 + sc.x)) : float4(0.0f);
  const float4 bgl0 = p.has_b_pg4 ? tm_bf4_to_f4(*(const device bf16x4*)(b_pg4 + 2 * C + c_sg + sc.x)) : float4(0.0f);
  const float4 bgl1 = p.has_b_pg4 ? tm_bf4_to_f4(*(const device bf16x4*)(b_pg4 + 2 * C + c_sg + 16 + sc.x)) : float4(0.0f);
  const float4 bgr0 = p.has_b_pg4 ? tm_bf4_to_f4(*(const device bf16x4*)(b_pg4 + 3 * C + c_sg + sc.x)) : float4(0.0f);
  const float4 bgr1 = p.has_b_pg4 ? tm_bf4_to_f4(*(const device bf16x4*)(b_pg4 + 3 * C + c_sg + 16 + sc.x)) : float4(0.0f);

  const int r0 = r_sg + sc.y;
  const int r1 = r0 + 8;
  const float mv0 = (ALIGN_M || r0 < M) ? float(mask_t[r0]) : 0.0f;
  const float mv1 = (ALIGN_M || r1 < M) ? float(mask_t[r1]) : 0.0f;

  const uint ml0 = sg_m * 16u + uint(sc.y);
  const uint ml1 = ml0 + 8u;
  const uint c_ch0 = sg_c * 8u + uint(sc.x >> 2);
  const uint c_ch1 = c_ch0 + 4u;
  const uint sw00 = c_ch0 ^ (ml0 >> 2);
  const uint sw01 = c_ch1 ^ (ml0 >> 2);
  const uint sw10 = c_ch0 ^ (ml1 >> 2);
  const uint sw11 = c_ch1 ^ (ml1 >> 2);

  sa[ml0][sw00] = tm_f4_to_bf4((mv0 * (float4(pl0[0], pl0[1], pl0[2], pl0[3]) + bpl0)) * tm_exact_sigmoid4(float4(gl0[0], gl0[1], gl0[2], gl0[3]) + bgl0));
  sa[ml0][sw01] = tm_f4_to_bf4((mv0 * (float4(pl1[0], pl1[1], pl1[2], pl1[3]) + bpl1)) * tm_exact_sigmoid4(float4(gl1[0], gl1[1], gl1[2], gl1[3]) + bgl1));
  sa[ml1][sw10] = tm_f4_to_bf4((mv1 * (float4(pl0[4], pl0[5], pl0[6], pl0[7]) + bpl0)) * tm_exact_sigmoid4(float4(gl0[4], gl0[5], gl0[6], gl0[7]) + bgl0));
  sa[ml1][sw11] = tm_f4_to_bf4((mv1 * (float4(pl1[4], pl1[5], pl1[6], pl1[7]) + bpl1)) * tm_exact_sigmoid4(float4(gl1[4], gl1[5], gl1[6], gl1[7]) + bgl1));

  sb[ml0][sw00] = tm_f4_to_bf4((mv0 * (float4(pr0[0], pr0[1], pr0[2], pr0[3]) + bpr0)) * tm_exact_sigmoid4(float4(gr0[0], gr0[1], gr0[2], gr0[3]) + bgr0));
  sb[ml0][sw01] = tm_f4_to_bf4((mv0 * (float4(pr1[0], pr1[1], pr1[2], pr1[3]) + bpr1)) * tm_exact_sigmoid4(float4(gr1[0], gr1[1], gr1[2], gr1[3]) + bgr1));
  sb[ml1][sw10] = tm_f4_to_bf4((mv1 * (float4(pr0[4], pr0[5], pr0[6], pr0[7]) + bpr0)) * tm_exact_sigmoid4(float4(gr0[4], gr0[5], gr0[6], gr0[7]) + bgr0));
  sb[ml1][sw11] = tm_f4_to_bf4((mv1 * (float4(pr1[4], pr1[5], pr1[6], pr1[7]) + bpr1)) * tm_exact_sigmoid4(float4(gr1[4], gr1[5], gr1[6], gr1[7]) + bgr1));

  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint tx = tid & 15u;
  const uint ty = tid >> 4;
  const uint m_loc = tx * 4u;
  const uint sw_r = ty ^ tx;
  const bf16x4 a0 = sa[m_loc + 0u][sw_r];
  const bf16x4 a1 = sa[m_loc + 1u][sw_r];
  const bf16x4 a2 = sa[m_loc + 2u][sw_r];
  const bf16x4 a3 = sa[m_loc + 3u][sw_r];
  const bf16x4 b0 = sb[m_loc + 0u][sw_r];
  const bf16x4 b1 = sb[m_loc + 1u][sw_r];
  const bf16x4 b2 = sb[m_loc + 2u][sw_r];
  const bf16x4 b3 = sb[m_loc + 3u][sw_r];

  const int m4 = m_base + int(m_loc);
  if constexpr (M_VEC4) {
    if (ALIGN_M || m4 < M) {
      #pragma unroll
      for (uint j = 0; j < 4u; ++j) {
        const ulong dst = ulong(uint(c_base) + ty * 4u + j) * ulong(M) + ulong(m4);
        *(device bf16x4*)(At_t + dst) = bf16x4(a0[j], a1[j], a2[j], a3[j]);
        *(device bf16x4*)(Bt_t + dst) = bf16x4(b0[j], b1[j], b2[j], b3[j]);
      }
    }
  } else {
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
      const ulong row_off = ulong(uint(c_base) + ty * 4u + j) * ulong(M);
      if (m4 + 0 < M) { At_t[row_off + ulong(m4 + 0)] = a0[j]; Bt_t[row_off + ulong(m4 + 0)] = b0[j]; }
      if (m4 + 1 < M) { At_t[row_off + ulong(m4 + 1)] = a1[j]; Bt_t[row_off + ulong(m4 + 1)] = b1[j]; }
      if (m4 + 2 < M) { At_t[row_off + ulong(m4 + 2)] = a2[j]; Bt_t[row_off + ulong(m4 + 2)] = b2[j]; }
      if (m4 + 3 < M) { At_t[row_off + ulong(m4 + 3)] = a3[j]; Bt_t[row_off + ulong(m4 + 3)] = b3[j]; }
    }
  }
}

#define DEFINE_TM_V2_FWD_LIN(CIN, COUT, AM, MV4, SUFFIX) \
[[kernel]] void tm_v2_fwd_lin_##CIN##_##COUT##_##SUFFIX( \
    const device bf16* normed [[buffer(0)]], \
    const device bf16* mask [[buffer(1)]], \
    const device bf16* w_pg4 [[buffer(2)]], \
    const device bf16* b_pg4 [[buffer(3)]], \
    device bf16* At [[buffer(4)]], \
    device bf16* Bt [[buffer(5)]], \
    constant TmV2LinParams& p [[buffer(6)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bf16x4 sa[64][16]; \
  threadgroup bf16x4 sb[64][16]; \
  tm_v2_fwd_lin_impl<CIN, COUT, AM, MV4>(normed, mask, w_pg4, b_pg4, At, Bt, p, tgid, tid3.x, sg, ushort(lane), sa, sb); \
}

DEFINE_TM_V2_FWD_LIN(128, 128, true,  true,  am)
DEFINE_TM_V2_FWD_LIN(128, 128, false, true,  v4)
DEFINE_TM_V2_FWD_LIN(128, 128, false, false, sc)
DEFINE_TM_V2_FWD_LIN(64,  64,  true,  true,  am)
DEFINE_TM_V2_FWD_LIN(64,  64,  false, true,  v4)
DEFINE_TM_V2_FWD_LIN(64,  64,  false, false, sc)
DEFINE_TM_V2_FWD_LIN(64,  128, true,  true,  am)
DEFINE_TM_V2_FWD_LIN(64,  128, false, true,  v4)
DEFINE_TM_V2_FWD_LIN(64,  128, false, false, sc)
DEFINE_TM_V2_FWD_LIN(128, 64,  true,  true,  am)
DEFINE_TM_V2_FWD_LIN(128, 64,  false, true,  v4)
DEFINE_TM_V2_FWD_LIN(128, 64,  false, false, sc)

// Compile-time ALIGN_M32 eliminates tail-branch register pressure, compile-time
// HAS_B_PG4 eliminates bias reads (preventing inf*0=NaN when b_pg4 aliases w_pg4)
// with zero inner-loop branch, and exact (x>=0?1:e)/(1+e) sigmoid keeps strict
// BF16 rounding parity at >53 TF on M5 Max.
template <int C_IN, int C, bool ALIGN_M32, bool M_VEC4, bool HAS_B_PG4>
inline void tm_v3_fwd_lin_impl(
    const device bf16* normed,
    const device bf16* mask,
    const device bf16* w_pg4,
    const device bf16* b_pg4,
    device bf16* At,
    device bf16* Bt,
    constant TmV2LinParams& p,
    uint3 tgid,
    uint tid,
    uint sg,
    threadgroup bf16* sa,
    threadgroup bf16* sb) {
  constexpr int C4 = C * 4;
  const int M = p.M;
  const int t = int(tgid.z);
  const int t_src = t + p.src_t_off;
  const int t_dst = t + p.dst_t_off;
  const int c_base = int(tgid.x) * 64;
  const int m_base = int(tgid.y) * 32;
  const int c_sg = c_base + int(sg) * 32;
  const int sg_col_off = int(sg) * 32;

  const device bf16* normed_t = normed + ulong(t_src) * ulong(M) * ulong(C_IN);
  const device bf16* mask_t = mask + (p.mask_batched ? (ulong(t_src) * ulong(M)) : 0ul);
  device bf16* At_t = At + ulong(t_dst) * ulong(C) * ulong(M);
  device bf16* Bt_t = Bt + ulong(t_dst) * ulong(C) * ulong(M);

  auto tN = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(normed_t), dextents<int32_t, 2>(C_IN, M), array<int32_t, 2>{1, C_IN});
  auto tW = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_pg4), dextents<int32_t, 2>(C4, C_IN), array<int32_t, 2>{1, C4});
  constexpr auto desc = matmul2d_descriptor(
      32, 32, C_IN, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;

  auto wpl = tW.template slice<32, C_IN>(c_sg, 0);
  auto wgl = tW.template slice<32, C_IN>(2 * C + c_sg, 0);
  auto wpr = tW.template slice<32, C_IN>(C + c_sg, 0);
  auto wgr = tW.template slice<32, C_IN>(3 * C + c_sg, 0);

  if constexpr (ALIGN_M32) {
    auto sA = tN.template slice<C_IN, 32>(0, m_base);
    auto pl = op.template get_destination_cooperative_tensor<decltype(sA), decltype(wpl), float>();
    auto gl = op.template get_destination_cooperative_tensor<decltype(sA), decltype(wgl), float>();
    op.run(sA, wpl, pl);
    op.run(sA, wgl, gl);
    #pragma unroll
    for (ushort i = 0; i < pl.get_capacity(); ++i) {
      if (pl.is_valid_element(i)) {
        auto idx = pl.get_multidimensional_index(i);
        const float pv = HAS_B_PG4 ? (pl[i] + float(b_pg4[c_sg + idx[0]])) : pl[i];
        const float gv = HAS_B_PG4 ? (gl[i] + float(b_pg4[2 * C + c_sg + idx[0]])) : gl[i];
        const float mv = float(mask_t[m_base + idx[1]]);
        sa[idx[1] * 64 + sg_col_off + idx[0]] = bf16((mv * pv) * tm_exact_sigmoid(gv));
      }
    }
    op.run(sA, wpr, pl);
    op.run(sA, wgr, gl);
    #pragma unroll
    for (ushort i = 0; i < pl.get_capacity(); ++i) {
      if (pl.is_valid_element(i)) {
        auto idx = pl.get_multidimensional_index(i);
        const float pv = HAS_B_PG4 ? (pl[i] + float(b_pg4[C + c_sg + idx[0]])) : pl[i];
        const float gv = HAS_B_PG4 ? (gl[i] + float(b_pg4[3 * C + c_sg + idx[0]])) : gl[i];
        const float mv = float(mask_t[m_base + idx[1]]);
        sb[idx[1] * 64 + sg_col_off + idx[0]] = bf16((mv * pv) * tm_exact_sigmoid(gv));
      }
    }
  } else {
    auto sA = tN.slice(0, m_base);
    auto pl = op.template get_destination_cooperative_tensor<decltype(sA), decltype(wpl), float>();
    auto gl = op.template get_destination_cooperative_tensor<decltype(sA), decltype(wgl), float>();
    op.run(sA, wpl, pl);
    op.run(sA, wgl, gl);
    #pragma unroll
    for (ushort i = 0; i < pl.get_capacity(); ++i) {
      if (pl.is_valid_element(i)) {
        auto idx = pl.get_multidimensional_index(i);
        const int m_idx = m_base + int(idx[1]);
        if (m_idx < M) {
          const float pv = HAS_B_PG4 ? (pl[i] + float(b_pg4[c_sg + idx[0]])) : pl[i];
          const float gv = HAS_B_PG4 ? (gl[i] + float(b_pg4[2 * C + c_sg + idx[0]])) : gl[i];
          const float mv = float(mask_t[m_idx]);
          sa[idx[1] * 64 + sg_col_off + idx[0]] = bf16((mv * pv) * tm_exact_sigmoid(gv));
        }
      }
    }
    op.run(sA, wpr, pl);
    op.run(sA, wgr, gl);
    #pragma unroll
    for (ushort i = 0; i < pl.get_capacity(); ++i) {
      if (pl.is_valid_element(i)) {
        auto idx = pl.get_multidimensional_index(i);
        const int m_idx = m_base + int(idx[1]);
        if (m_idx < M) {
          const float pv = HAS_B_PG4 ? (pl[i] + float(b_pg4[C + c_sg + idx[0]])) : pl[i];
          const float gv = HAS_B_PG4 ? (gl[i] + float(b_pg4[3 * C + c_sg + idx[0]])) : gl[i];
          const float mv = float(mask_t[m_idx]);
          sb[idx[1] * 64 + sg_col_off + idx[0]] = bf16((mv * pv) * tm_exact_sigmoid(gv));
        }
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint e = tid; e < 512u; e += 64u) {
    const uint tx = e & 7u;
    const uint cy = e >> 3;
    const uint ml = tx * 4u;
    const int m4 = m_base + int(ml);
    const ulong dst = ulong(uint(c_base) + cy) * ulong(M) + ulong(m4);
    if constexpr (M_VEC4) {
      if (ALIGN_M32 || m4 < M) {
        *(device bf16x4*)(At_t + dst) =
            bf16x4(sa[ml * 64u + cy], sa[(ml + 1u) * 64u + cy], sa[(ml + 2u) * 64u + cy], sa[(ml + 3u) * 64u + cy]);
        *(device bf16x4*)(Bt_t + dst) =
            bf16x4(sb[ml * 64u + cy], sb[(ml + 1u) * 64u + cy], sb[(ml + 2u) * 64u + cy], sb[(ml + 3u) * 64u + cy]);
      }
    } else {
      if (m4 + 0 < M) { At_t[dst + 0ul] = sa[(ml + 0u) * 64u + cy]; Bt_t[dst + 0ul] = sb[(ml + 0u) * 64u + cy]; }
      if (m4 + 1 < M) { At_t[dst + 1ul] = sa[(ml + 1u) * 64u + cy]; Bt_t[dst + 1ul] = sb[(ml + 1u) * 64u + cy]; }
      if (m4 + 2 < M) { At_t[dst + 2ul] = sa[(ml + 2u) * 64u + cy]; Bt_t[dst + 2ul] = sb[(ml + 2u) * 64u + cy]; }
      if (m4 + 3 < M) { At_t[dst + 3ul] = sa[(ml + 3u) * 64u + cy]; Bt_t[dst + 3ul] = sb[(ml + 3u) * 64u + cy]; }
    }
  }
}

#define DEFINE_TM_V3_FWD_LIN(CIN, COUT, AM32, MV4, HASB, SUFFIX) \
[[kernel]] void tm_v3_fwd_lin_##CIN##_##COUT##_##SUFFIX( \
    const device bf16* normed [[buffer(0)]], \
    const device bf16* mask [[buffer(1)]], \
    const device bf16* w_pg4 [[buffer(2)]], \
    const device bf16* b_pg4 [[buffer(3)]], \
    device bf16* At [[buffer(4)]], \
    device bf16* Bt [[buffer(5)]], \
    constant TmV2LinParams& p [[buffer(6)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]]) { \
  threadgroup bf16 sa[32 * 64]; \
  threadgroup bf16 sb[32 * 64]; \
  tm_v3_fwd_lin_impl<CIN, COUT, AM32, MV4, HASB>(normed, mask, w_pg4, b_pg4, At, Bt, p, tgid, tid3.x, sg, sa, sb); \
}

#define DEFINE_TM_V3_FWD_LIN_PAIR(CIN, COUT) \
  DEFINE_TM_V3_FWD_LIN(CIN, COUT, true,  true,  true,  am) \
  DEFINE_TM_V3_FWD_LIN(CIN, COUT, true,  true,  false, am_nob) \
  DEFINE_TM_V3_FWD_LIN(CIN, COUT, false, true,  true,  v4) \
  DEFINE_TM_V3_FWD_LIN(CIN, COUT, false, true,  false, v4_nob) \
  DEFINE_TM_V3_FWD_LIN(CIN, COUT, false, false, true,  sc) \
  DEFINE_TM_V3_FWD_LIN(CIN, COUT, false, false, false, sc_nob)

DEFINE_TM_V3_FWD_LIN_PAIR(128, 128)
DEFINE_TM_V3_FWD_LIN_PAIR(64,  64)
DEFINE_TM_V3_FWD_LIN_PAIR(64,  128)
DEFINE_TM_V3_FWD_LIN_PAIR(128, 64)

// Wave M10-3: Full-C single-TG forward linear kernel (4 SGs for C=128, 2 SGs for C=64,
// gx_c=1 -> 1x normed read!), bank-conflict-free 5-bit XOR-swizzled bf16x4 TG tiles,
// direct m9_ct32_coord(lane), relaxed_precision=false (lossless BF16xBF16->FP32), and
// exact metal::precise::exp sign-stable sigmoid.
template <int C_IN, int C, bool ALIGN_M32, bool M_VEC4, bool HAS_B_PG4>
inline void tm_v4_fwd_lin_impl(
    const device bf16* normed,
    const device bf16* mask,
    const device bf16* w_pg4,
    const device bf16* b_pg4,
    device bf16* At,
    device bf16* Bt,
    constant TmV2LinParams& p,
    uint3 tgid,
    uint tid,
    uint sg,
    uint lane,
    threadgroup bf16x4 sa[32][C / 4],
    threadgroup bf16x4 sb[32][C / 4]) {
  constexpr int C4 = C * 4;
  constexpr uint C4_COLS = uint(C / 4);
  constexpr uint C4_PER_PASS = uint(C / 8);  // 16 for C=128 (128T/8), 8 for C=64 (64T/8)
  constexpr uint PASSES = C4_COLS / C4_PER_PASS;  // 2 passes for both C=128 and C=64
  const int M = p.M;
  const int t = int(tgid.z);
  const int t_src = t + p.src_t_off;
  const int t_dst = t + p.dst_t_off;
  const int m_base = int(tgid.y) * 32;
  const int c_sg = int(sg) * 32;

  const device bf16* normed_t = normed + ulong(t_src) * ulong(M) * ulong(C_IN);
  const device bf16* mask_t = mask + (p.mask_batched ? (ulong(t_src) * ulong(M)) : 0ul);
  device bf16* At_t = At + ulong(t_dst) * ulong(C) * ulong(M);
  device bf16* Bt_t = Bt + ulong(t_dst) * ulong(C) * ulong(M);

  const short2 sc = m9_ct32_coord(lane);
  const int sx = int(sc.x);
  const int sy = int(sc.y);
  const uint c4_0 = uint((c_sg + sx) >> 2);
  const uint c4_1 = c4_0 + 4u;
  const uint r0 = uint(sy), r8 = uint(sy + 8), r16 = uint(sy + 16), r24 = uint(sy + 24);
  const float mv0  = (ALIGN_M32 || m_base + int(r0)  < M) ? float(mask_t[m_base + int(r0)])  : 0.0f;
  const float mv8  = (ALIGN_M32 || m_base + int(r8)  < M) ? float(mask_t[m_base + int(r8)])  : 0.0f;
  const float mv16 = (ALIGN_M32 || m_base + int(r16) < M) ? float(mask_t[m_base + int(r16)]) : 0.0f;
  const float mv24 = (ALIGN_M32 || m_base + int(r24) < M) ? float(mask_t[m_base + int(r24)]) : 0.0f;

  auto swz = [](uint r, uint c4) -> uint {
    return (C == 128) ? tm_swz_bf4_128(r, c4) : tm_swz_bf4_64(r, c4);
  };

  auto tN = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(normed_t), dextents<int32_t, 2>(C_IN, M), array<int32_t, 2>{1, C_IN});
  auto tW = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_pg4), dextents<int32_t, 2>(C4, C_IN), array<int32_t, 2>{1, C4});
  constexpr auto desc = matmul2d_descriptor(
      32, 32, C_IN, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;

  auto wpl = tW.template slice<32, C_IN>(c_sg, 0);
  auto wgl = tW.template slice<32, C_IN>(2 * C + c_sg, 0);
  auto wpr = tW.template slice<32, C_IN>(C + c_sg, 0);
  auto wgr = tW.template slice<32, C_IN>(3 * C + c_sg, 0);

  #define TM_V4_FWD_ST4(TILE, BASE, R, C4_COL, MV, BP, BG) do { \
    if (ALIGN_M32 || m_base + int(R) < M) { \
      const float4 pv = float4(pl[BASE], pl[(BASE) + 1], pl[(BASE) + 2], pl[(BASE) + 3]) + (BP); \
      const float4 gv = float4(gl[BASE], gl[(BASE) + 1], gl[(BASE) + 2], gl[(BASE) + 3]) + (BG); \
      (TILE)[R][swz(R, C4_COL)] = tm_f4_to_bf4(((MV) * pv) * tm_exact_sigmoid4(gv)); \
    } else { \
      (TILE)[R][swz(R, C4_COL)] = bf16x4(bf16(0.0f)); \
    } \
  } while (0)

  #define TM_V4_FWD_BRANCH(SA, WP, WG, POFF, GOFF, TILE) do { \
    op.run((SA), (WP), pl); \
    op.run((SA), (WG), gl); \
    const float4 bp0 = HAS_B_PG4 ? tm_bf4_to_f4(*(const device bf16x4*)(b_pg4 + (POFF) + c_sg + sx)) : float4(0.0f); \
    const float4 bp1 = HAS_B_PG4 ? tm_bf4_to_f4(*(const device bf16x4*)(b_pg4 + (POFF) + c_sg + sx + 16)) : float4(0.0f); \
    const float4 bg0 = HAS_B_PG4 ? tm_bf4_to_f4(*(const device bf16x4*)(b_pg4 + (GOFF) + c_sg + sx)) : float4(0.0f); \
    const float4 bg1 = HAS_B_PG4 ? tm_bf4_to_f4(*(const device bf16x4*)(b_pg4 + (GOFF) + c_sg + sx + 16)) : float4(0.0f); \
    TM_V4_FWD_ST4(TILE, 0,  r0,  c4_0, mv0,  bp0, bg0); \
    TM_V4_FWD_ST4(TILE, 4,  r8,  c4_0, mv8,  bp0, bg0); \
    TM_V4_FWD_ST4(TILE, 8,  r0,  c4_1, mv0,  bp1, bg1); \
    TM_V4_FWD_ST4(TILE, 12, r8,  c4_1, mv8,  bp1, bg1); \
    TM_V4_FWD_ST4(TILE, 16, r16, c4_0, mv16, bp0, bg0); \
    TM_V4_FWD_ST4(TILE, 20, r24, c4_0, mv24, bp0, bg0); \
    TM_V4_FWD_ST4(TILE, 24, r16, c4_1, mv16, bp1, bg1); \
    TM_V4_FWD_ST4(TILE, 28, r24, c4_1, mv24, bp1, bg1); \
  } while (0)

  if constexpr (ALIGN_M32) {
    auto sA = tN.template slice<C_IN, 32>(0, m_base);
    auto pl = op.template get_destination_cooperative_tensor<decltype(sA), decltype(wpl), float>();
    auto gl = op.template get_destination_cooperative_tensor<decltype(sA), decltype(wgl), float>();
    TM_V4_FWD_BRANCH(sA, wpl, wgl, 0, 2 * C, sa);
    TM_V4_FWD_BRANCH(sA, wpr, wgr, C, 3 * C, sb);
  } else {
    auto sA = tN.slice(0, m_base);
    auto pl = op.template get_destination_cooperative_tensor<decltype(sA), decltype(wpl), float>();
    auto gl = op.template get_destination_cooperative_tensor<decltype(sA), decltype(wgl), float>();
    TM_V4_FWD_BRANCH(sA, wpl, wgl, 0, 2 * C, sa);
    TM_V4_FWD_BRANCH(sA, wpr, wgr, C, 3 * C, sb);
  }
  #undef TM_V4_FWD_BRANCH
  #undef TM_V4_FWD_ST4

  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint mc = tid & 7u;
  const uint ml = mc * 4u;
  const int m4 = m_base + int(ml);
  #pragma unroll
  for (uint pass = 0; pass < PASSES; ++pass) {
    const uint c4 = (tid >> 3) + pass * C4_PER_PASS;
    const bf16x4 a0 = sa[ml + 0u][swz(ml + 0u, c4)];
    const bf16x4 a1 = sa[ml + 1u][swz(ml + 1u, c4)];
    const bf16x4 a2 = sa[ml + 2u][swz(ml + 2u, c4)];
    const bf16x4 a3 = sa[ml + 3u][swz(ml + 3u, c4)];
    const bf16x4 b0 = sb[ml + 0u][swz(ml + 0u, c4)];
    const bf16x4 b1 = sb[ml + 1u][swz(ml + 1u, c4)];
    const bf16x4 b2 = sb[ml + 2u][swz(ml + 2u, c4)];
    const bf16x4 b3 = sb[ml + 3u][swz(ml + 3u, c4)];
    if constexpr (M_VEC4) {
      if (ALIGN_M32 || m4 < M) {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
          const ulong dst = ulong(c4 * 4u + j) * ulong(M) + ulong(m4);
          *(device bf16x4*)(At_t + dst) = bf16x4(a0[j], a1[j], a2[j], a3[j]);
          *(device bf16x4*)(Bt_t + dst) = bf16x4(b0[j], b1[j], b2[j], b3[j]);
        }
      }
    } else {
      #pragma unroll
      for (uint j = 0; j < 4u; ++j) {
        const ulong row_off = ulong(c4 * 4u + j) * ulong(M) + ulong(m4);
        if (m4 + 0 < M) { At_t[row_off + 0ul] = a0[j]; Bt_t[row_off + 0ul] = b0[j]; }
        if (m4 + 1 < M) { At_t[row_off + 1ul] = a1[j]; Bt_t[row_off + 1ul] = b1[j]; }
        if (m4 + 2 < M) { At_t[row_off + 2ul] = a2[j]; Bt_t[row_off + 2ul] = b2[j]; }
        if (m4 + 3 < M) { At_t[row_off + 3ul] = a3[j]; Bt_t[row_off + 3ul] = b3[j]; }
      }
    }
  }
}

#define DEFINE_TM_V4_FWD_LIN(CIN, COUT, AM32, MV4, HASB, SUFFIX) \
[[kernel]] void tm_v4_fwd_lin_##CIN##_##COUT##_##SUFFIX( \
    const device bf16* normed [[buffer(0)]], \
    const device bf16* mask [[buffer(1)]], \
    const device bf16* w_pg4 [[buffer(2)]], \
    const device bf16* b_pg4 [[buffer(3)]], \
    device bf16* At [[buffer(4)]], \
    device bf16* Bt [[buffer(5)]], \
    constant TmV2LinParams& p [[buffer(6)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bf16x4 sa[32][COUT / 4]; \
  threadgroup bf16x4 sb[32][COUT / 4]; \
  tm_v4_fwd_lin_impl<CIN, COUT, AM32, MV4, HASB>(normed, mask, w_pg4, b_pg4, At, Bt, p, tgid, tid3.x, sg, lane, sa, sb); \
}

#define DEFINE_TM_V4_FWD_LIN_PAIR(CIN, COUT) \
  DEFINE_TM_V4_FWD_LIN(CIN, COUT, true,  true,  true,  am) \
  DEFINE_TM_V4_FWD_LIN(CIN, COUT, true,  true,  false, am_nob) \
  DEFINE_TM_V4_FWD_LIN(CIN, COUT, false, true,  true,  v4) \
  DEFINE_TM_V4_FWD_LIN(CIN, COUT, false, true,  false, v4_nob) \
  DEFINE_TM_V4_FWD_LIN(CIN, COUT, false, false, true,  sc) \
  DEFINE_TM_V4_FWD_LIN(CIN, COUT, false, false, false, sc_nob)

DEFINE_TM_V4_FWD_LIN_PAIR(128, 128)
DEFINE_TM_V4_FWD_LIN_PAIR(64,  64)
DEFINE_TM_V4_FWD_LIN_PAIR(64,  128)
DEFINE_TM_V4_FWD_LIN_PAIR(128, 64)

// Fused [T, C, M] -> [T, M, C] transpose + FP32 LayerNorm for C in {64, 128}.
template <bool M_VEC4, bool NOSAVE>
inline void tm_v2_t2d_ln_fwd_c128_impl(
    const device bf16* yt,
    const device float* scale,
    const device float* offset,
    device bf16* y_ln,
    device float* stats,
    constant TmV2LnParams& p,
    uint3 tgid,
    uint tid,
    uint sg,
    uint lane,
    threadgroup bf16x4 tile0[64][16],
    threadgroup bf16x4 tile1[64][16]) {
  const uint M = uint(p.M);
  const uint t = tgid.z;
  const uint m_base = tgid.y * 64u;
  const uint tx = tid & 15u;
  const uint ty = tid >> 4;
  const device bf16* yt_t = yt + ulong(t + p.yt_t_off) * 128ul * ulong(M);
  device bf16* y_ln_t = y_ln + ulong(t + p.io_t_off) * ulong(M) * 128ul;
  device float* stats_t = NOSAVE ? nullptr : (stats + ulong(t + p.io_t_off) * ulong(M) * 2ul);
  const uint m4 = m_base + tx * 4u;
  const uint sw = ty ^ tx;
  const uint m_in = tx * 4u;

  auto load_half = [&](uint c_start, threadgroup bf16x4 tile[64][16]) {
    bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
    const uint c0 = c_start + ty * 4u;
    if constexpr (M_VEC4) {
      if (m4 < M) {
        a0 = *(const device bf16x4*)(yt_t + ulong(c0 + 0u) * ulong(M) + m4);
        a1 = *(const device bf16x4*)(yt_t + ulong(c0 + 1u) * ulong(M) + m4);
        a2 = *(const device bf16x4*)(yt_t + ulong(c0 + 2u) * ulong(M) + m4);
        a3 = *(const device bf16x4*)(yt_t + ulong(c0 + 3u) * ulong(M) + m4);
      }
    } else {
      for (uint k = 0; k < 4u; ++k) {
        if (m4 + k < M) {
          a0[k] = yt_t[ulong(c0 + 0u) * ulong(M) + m4 + k];
          a1[k] = yt_t[ulong(c0 + 1u) * ulong(M) + m4 + k];
          a2[k] = yt_t[ulong(c0 + 2u) * ulong(M) + m4 + k];
          a3[k] = yt_t[ulong(c0 + 3u) * ulong(M) + m4 + k];
        }
      }
    }
    tile[m_in + 0u][sw] = bf16x4(a0[0], a1[0], a2[0], a3[0]);
    tile[m_in + 1u][sw] = bf16x4(a0[1], a1[1], a2[1], a3[1]);
    tile[m_in + 2u][sw] = bf16x4(a0[2], a1[2], a2[2], a3[2]);
    tile[m_in + 3u][sw] = bf16x4(a0[3], a1[3], a2[3], a3[3]);
  };
  load_half(0u, tile0);
  load_half(64u, tile1);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint h_idx = lane >> 4;
  const uint c_chunk = lane & 15u;
  const uint j = lane * 4u;
  const float4 sc = *(const device float4*)(scale + j);
  const float4 of = p.has_ln_offset ? *(const device float4*)(offset + j) : float4(0.0f);

  for (uint r = 0; r < 8u; ++r) {
    const uint m_loc = sg * 8u + r;
    const uint m = m_base + m_loc;
    if (m < M) {
      const uint sw_r = c_chunk ^ (m_loc >> 2);
      const float4 v = tm_bf4_to_f4((h_idx == 0u) ? tile0[m_loc][sw_r] : tile1[m_loc][sw_r]);
      const float mean = simd_sum((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 128.0f);
      const float4 d = v - mean;
      const float var = simd_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f);
      const float rstd = rsqrt(var + p.eps);
      *(device bf16x4*)(y_ln_t + ulong(m) * 128ul + j) = tm_f4_to_bf4(d * rstd * sc + of);
      if constexpr (!NOSAVE) {
        if (lane == 0u) {
          *(device float2*)(stats_t + ulong(m) * 2ul) = float2(mean, rstd);
        }
      }
    }
  }
}

template <bool M_VEC4, bool NOSAVE>
inline void tm_v2_t2d_ln_fwd_c64_impl(
    const device bf16* yt,
    const device float* scale,
    const device float* offset,
    device bf16* y_ln,
    device float* stats,
    constant TmV2LnParams& p,
    uint3 tgid,
    uint tid,
    uint sg,
    uint lane,
    threadgroup bf16x4 tile0[64][16]) {
  const uint M = uint(p.M);
  const uint t = tgid.z;
  const uint m_base = tgid.y * 64u;
  const uint tx = tid & 15u;
  const uint ty = tid >> 4;
  const device bf16* yt_t = yt + ulong(t + p.yt_t_off) * 64ul * ulong(M);
  device bf16* y_ln_t = y_ln + ulong(t + p.io_t_off) * ulong(M) * 64ul;
  device float* stats_t = NOSAVE ? nullptr : (stats + ulong(t + p.io_t_off) * ulong(M) * 2ul);
  const uint m4 = m_base + tx * 4u;
  const uint sw = ty ^ tx;
  const uint m_in = tx * 4u;

  bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
  const uint c0 = ty * 4u;
  if constexpr (M_VEC4) {
    if (m4 < M) {
      a0 = *(const device bf16x4*)(yt_t + ulong(c0 + 0u) * ulong(M) + m4);
      a1 = *(const device bf16x4*)(yt_t + ulong(c0 + 1u) * ulong(M) + m4);
      a2 = *(const device bf16x4*)(yt_t + ulong(c0 + 2u) * ulong(M) + m4);
      a3 = *(const device bf16x4*)(yt_t + ulong(c0 + 3u) * ulong(M) + m4);
    }
  } else {
    for (uint k = 0; k < 4u; ++k) {
      if (m4 + k < M) {
        a0[k] = yt_t[ulong(c0 + 0u) * ulong(M) + m4 + k];
        a1[k] = yt_t[ulong(c0 + 1u) * ulong(M) + m4 + k];
        a2[k] = yt_t[ulong(c0 + 2u) * ulong(M) + m4 + k];
        a3[k] = yt_t[ulong(c0 + 3u) * ulong(M) + m4 + k];
      }
    }
  }
  tile0[m_in + 0u][sw] = bf16x4(a0[0], a1[0], a2[0], a3[0]);
  tile0[m_in + 1u][sw] = bf16x4(a0[1], a1[1], a2[1], a3[1]);
  tile0[m_in + 2u][sw] = bf16x4(a0[2], a1[2], a2[2], a3[2]);
  tile0[m_in + 3u][sw] = bf16x4(a0[3], a1[3], a2[3], a3[3]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Two rows per 32-lane simdgroup (lanes 0..15 and 16..31 each hold 64 channels via bf16x4).
  const uint half_sg = lane >> 4;
  const uint c_chunk = lane & 15u;
  const uint j = c_chunk * 4u;
  const float4 sc = *(const device float4*)(scale + j);
  const float4 of = p.has_ln_offset ? *(const device float4*)(offset + j) : float4(0.0f);

  for (uint r = 0; r < 4u; ++r) {
    const uint m_loc = sg * 8u + r * 2u + half_sg;
    const uint m = m_base + m_loc;
    const uint sw_r = c_chunk ^ (m_loc >> 2);
    const float4 v = (m < M) ? tm_bf4_to_f4(tile0[m_loc][sw_r]) : float4(0.0f);
    float s = (v[0] + v[1]) + (v[2] + v[3]);
    s += simd_shuffle_xor(s, ushort(1));
    s += simd_shuffle_xor(s, ushort(2));
    s += simd_shuffle_xor(s, ushort(4));
    s += simd_shuffle_xor(s, ushort(8));
    const float mean = s * (1.0f / 64.0f);
    const float4 d = v - mean;
    float vs = (d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3]);
    vs += simd_shuffle_xor(vs, ushort(1));
    vs += simd_shuffle_xor(vs, ushort(2));
    vs += simd_shuffle_xor(vs, ushort(4));
    vs += simd_shuffle_xor(vs, ushort(8));
    const float rstd = rsqrt(vs * (1.0f / 64.0f) + p.eps);
    if (m < M) {
      *(device bf16x4*)(y_ln_t + ulong(m) * 64ul + j) = tm_f4_to_bf4(d * rstd * sc + of);
      if constexpr (!NOSAVE) {
        if (c_chunk == 0u) {
          *(device float2*)(stats_t + ulong(m) * 2ul) = float2(mean, rstd);
        }
      }
    }
  }
}

#define DEFINE_TM_V2_T2D_LN_FWD_C128(MV4, NS, SUFFIX) \
[[kernel]] void tm_v2_t2d_ln_fwd_c128_##SUFFIX( \
    const device bf16* yt [[buffer(0)]], \
    const device float* scale [[buffer(1)]], \
    const device float* offset [[buffer(2)]], \
    device bf16* y_ln [[buffer(3)]], \
    device float* stats [[buffer(4)]], \
    constant TmV2LnParams& p [[buffer(5)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bf16x4 tile0[64][16]; \
  threadgroup bf16x4 tile1[64][16]; \
  tm_v2_t2d_ln_fwd_c128_impl<MV4, NS>(yt, scale, offset, y_ln, stats, p, tgid, tid3.x, sg, lane, tile0, tile1); \
}

#define DEFINE_TM_V2_T2D_LN_FWD_C64(MV4, NS, SUFFIX) \
[[kernel]] void tm_v2_t2d_ln_fwd_c64_##SUFFIX( \
    const device bf16* yt [[buffer(0)]], \
    const device float* scale [[buffer(1)]], \
    const device float* offset [[buffer(2)]], \
    device bf16* y_ln [[buffer(3)]], \
    device float* stats [[buffer(4)]], \
    constant TmV2LnParams& p [[buffer(5)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bf16x4 tile0[64][16]; \
  tm_v2_t2d_ln_fwd_c64_impl<MV4, NS>(yt, scale, offset, y_ln, stats, p, tgid, tid3.x, sg, lane, tile0); \
}

DEFINE_TM_V2_T2D_LN_FWD_C128(true,  false, v4_save)
DEFINE_TM_V2_T2D_LN_FWD_C128(true,  true,  v4_nosave)
DEFINE_TM_V2_T2D_LN_FWD_C128(false, false, sc_save)
DEFINE_TM_V2_T2D_LN_FWD_C128(false, true,  sc_nosave)

// Stats-only Center LayerNorm over [T, 128, M] Yt -> [T, M, 2] f32 (mean, rstd).
// Exact same coalesced load and simd_sum reduction tree as tm_v2_t2d_ln_fwd_c128,
// skipping scale/offset loads and the 256 B/pair y_ln DRAM store!
template <bool M_VEC4>
inline void tm_v2_yt_ln_stats_c128_impl(
    const device bf16* yt,
    device float* stats,
    constant TmV2LnParams& p,
    uint3 tgid,
    uint tid,
    uint sg,
    uint lane,
    threadgroup bf16x4 tile0[64][16],
    threadgroup bf16x4 tile1[64][16]) {
  const uint M = uint(p.M);
  const uint t = tgid.z;
  const uint m_base = tgid.y * 64u;
  const uint tx = tid & 15u;
  const uint ty = tid >> 4;
  const device bf16* yt_t = yt + ulong(t + p.yt_t_off) * 128ul * ulong(M);
  device float* stats_t = stats + ulong(t + p.io_t_off) * ulong(M) * 2ul;
  const uint m4 = m_base + tx * 4u;
  const uint sw = ty ^ tx;
  const uint m_in = tx * 4u;

  auto load_half = [&](uint c_start, threadgroup bf16x4 tile[64][16]) {
    bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
    const uint c0 = c_start + ty * 4u;
    if constexpr (M_VEC4) {
      if (m4 < M) {
        a0 = *(const device bf16x4*)(yt_t + ulong(c0 + 0u) * ulong(M) + m4);
        a1 = *(const device bf16x4*)(yt_t + ulong(c0 + 1u) * ulong(M) + m4);
        a2 = *(const device bf16x4*)(yt_t + ulong(c0 + 2u) * ulong(M) + m4);
        a3 = *(const device bf16x4*)(yt_t + ulong(c0 + 3u) * ulong(M) + m4);
      }
    } else {
      for (uint k = 0; k < 4u; ++k) {
        if (m4 + k < M) {
          a0[k] = yt_t[ulong(c0 + 0u) * ulong(M) + m4 + k];
          a1[k] = yt_t[ulong(c0 + 1u) * ulong(M) + m4 + k];
          a2[k] = yt_t[ulong(c0 + 2u) * ulong(M) + m4 + k];
          a3[k] = yt_t[ulong(c0 + 3u) * ulong(M) + m4 + k];
        }
      }
    }
    tile[m_in + 0u][sw] = bf16x4(a0[0], a1[0], a2[0], a3[0]);
    tile[m_in + 1u][sw] = bf16x4(a0[1], a1[1], a2[1], a3[1]);
    tile[m_in + 2u][sw] = bf16x4(a0[2], a1[2], a2[2], a3[2]);
    tile[m_in + 3u][sw] = bf16x4(a0[3], a1[3], a2[3], a3[3]);
  };
  load_half(0u, tile0);
  load_half(64u, tile1);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint h_idx = lane >> 4;
  const uint c_chunk = lane & 15u;
  for (uint r = 0; r < 8u; ++r) {
    const uint m_loc = sg * 8u + r;
    const uint m = m_base + m_loc;
    if (m < M) {
      const uint sw_r = c_chunk ^ (m_loc >> 2);
      const float4 v = tm_bf4_to_f4((h_idx == 0u) ? tile0[m_loc][sw_r] : tile1[m_loc][sw_r]);
      const float mean = simd_sum((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 128.0f);
      const float4 d = v - mean;
      const float var = simd_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f);
      const float rstd = rsqrt(var + p.eps);
      if (lane == 0u) {
        *(device float2*)(stats_t + ulong(m) * 2ul) = float2(mean, rstd);
      }
    }
  }
}

#define DEFINE_TM_V2_YT_LN_STATS_C128(MV4, SUFFIX) \
[[kernel]] void tm_v2_yt_ln_stats_c128_##SUFFIX( \
    const device bf16* yt [[buffer(0)]], \
    device float* stats [[buffer(1)]], \
    constant TmV2LnParams& p [[buffer(2)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bf16x4 tile0[64][16]; \
  threadgroup bf16x4 tile1[64][16]; \
  tm_v2_yt_ln_stats_c128_impl<MV4>(yt, stats, p, tgid, tid3.x, sg, lane, tile0, tile1); \
}

DEFINE_TM_V2_YT_LN_STATS_C128(true,  v4)
DEFINE_TM_V2_YT_LN_STATS_C128(false, sc)
DEFINE_TM_V2_T2D_LN_FWD_C64(true,   false, v4_save)
DEFINE_TM_V2_T2D_LN_FWD_C64(true,   true,  v4_nosave)
DEFINE_TM_V2_T2D_LN_FWD_C64(false,  false, sc_save)
DEFINE_TM_V2_T2D_LN_FWD_C64(false,  true,  sc_nosave)

// Fused LayerNorm backward (dX only) + [T, M, C] -> [T, C, M] transpose for C in {64, 128}.
// HAS_ST=false computes (mean, rstd) inline from Yt in TG SRAM (0-ULP identical to tm_v2_yt_ln_stats).
template <bool M_VEC4, bool HAS_ST = true>
inline void tm_v2_ln_bwd_t2d_c128_impl(
    const device bf16* yt,
    const device float* scale,
    const device float* stats,
    const device bf16* dy,
    device bf16* dyt,
    constant TmV2LnParams& p,
    uint3 tgid,
    uint tid,
    uint sg,
    uint lane,
    threadgroup bf16x4 tile0[64][16],
    threadgroup bf16x4 tile1[64][16]) {
  const uint M = uint(p.M);
  const uint t = tgid.z;
  const uint m_base = tgid.y * 64u;
  const uint tx = tid & 15u;
  const uint ty = tid >> 4;
  const device bf16* yt_t = yt + ulong(t + p.io_t_off) * 128ul * ulong(M);
  const device bf16* dy_t = dy + ulong(t + p.io_t_off) * ulong(M) * 128ul;
  const device float* stats_t = HAS_ST ? (stats + ulong(t + p.io_t_off) * ulong(M) * 2ul) : nullptr;
  device bf16* dyt_t = dyt + ulong(t + p.yt_t_off) * 128ul * ulong(M);
  const uint m4 = m_base + tx * 4u;
  const uint sw = ty ^ tx;
  const uint m_in = tx * 4u;

  auto load_half = [&](uint c_start, threadgroup bf16x4 tile[64][16]) {
    bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
    const uint c0 = c_start + ty * 4u;
    if constexpr (M_VEC4) {
      if (m4 < M) {
        a0 = *(const device bf16x4*)(yt_t + ulong(c0 + 0u) * ulong(M) + m4);
        a1 = *(const device bf16x4*)(yt_t + ulong(c0 + 1u) * ulong(M) + m4);
        a2 = *(const device bf16x4*)(yt_t + ulong(c0 + 2u) * ulong(M) + m4);
        a3 = *(const device bf16x4*)(yt_t + ulong(c0 + 3u) * ulong(M) + m4);
      }
    } else {
      for (uint k = 0; k < 4u; ++k) {
        if (m4 + k < M) {
          a0[k] = yt_t[ulong(c0 + 0u) * ulong(M) + m4 + k];
          a1[k] = yt_t[ulong(c0 + 1u) * ulong(M) + m4 + k];
          a2[k] = yt_t[ulong(c0 + 2u) * ulong(M) + m4 + k];
          a3[k] = yt_t[ulong(c0 + 3u) * ulong(M) + m4 + k];
        }
      }
    }
    tile[m_in + 0u][sw] = bf16x4(a0[0], a1[0], a2[0], a3[0]);
    tile[m_in + 1u][sw] = bf16x4(a0[1], a1[1], a2[1], a3[1]);
    tile[m_in + 2u][sw] = bf16x4(a0[2], a1[2], a2[2], a3[2]);
    tile[m_in + 3u][sw] = bf16x4(a0[3], a1[3], a2[3], a3[3]);
  };
  load_half(0u, tile0);
  load_half(64u, tile1);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint h_idx = lane >> 4;
  const uint c_chunk = lane & 15u;
  const uint j = lane * 4u;
  const float4 sc = *(const device float4*)(scale + j);

  for (uint r = 0; r < 8u; ++r) {
    const uint m_loc = sg * 8u + r;
    const uint m = m_base + m_loc;
    if (m < M) {
      const uint sw_r = c_chunk ^ (m_loc >> 2);
      const bf16x4 xv = (h_idx == 0u) ? tile0[m_loc][sw_r] : tile1[m_loc][sw_r];
      const bf16x4 dyv = *(const device bf16x4*)(dy_t + ulong(m) * 128ul + j);
      const float4 fv = tm_bf4_to_f4(xv);
      float mean = 0.0f, rstd = 0.0f;
      if constexpr (HAS_ST) {
        const float2 st = *(const device float2*)(stats_t + ulong(m) * 2ul);
        mean = st[0];
        rstd = st[1];
      } else {
        mean = simd_sum((fv[0] + fv[1]) + (fv[2] + fv[3])) * (1.0f / 128.0f);
        const float4 d = fv - mean;
        const float var = simd_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f);
        rstd = rsqrt(var + p.eps);
      }
      const float4 xh = (fv - mean) * rstd;
      const float4 gs = tm_bf4_to_f4(dyv) * sc;
      const float c1 = simd_sum((gs[0] + gs[1]) + (gs[2] + gs[3])) * (1.0f / 128.0f);
      const float c2 = simd_sum((gs[0] * xh[0] + gs[1] * xh[1]) + (gs[2] * xh[2] + gs[3] * xh[3])) * (1.0f / 128.0f);
      const bf16x4 dxv = tm_f4_to_bf4(rstd * (gs - c1 - xh * c2));
      if (h_idx == 0u) {
        tile0[m_loc][sw_r] = dxv;
      } else {
        tile1[m_loc][sw_r] = dxv;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto store_half = [&](uint c_start, threadgroup bf16x4 tile[64][16]) {
    const bf16x4 v0 = tile[m_in + 0u][sw];
    const bf16x4 v1 = tile[m_in + 1u][sw];
    const bf16x4 v2 = tile[m_in + 2u][sw];
    const bf16x4 v3 = tile[m_in + 3u][sw];
    const uint c0 = c_start + ty * 4u;
    if constexpr (M_VEC4) {
      if (m4 < M) {
        *(device bf16x4*)(dyt_t + ulong(c0 + 0u) * ulong(M) + m4) = bf16x4(v0[0], v1[0], v2[0], v3[0]);
        *(device bf16x4*)(dyt_t + ulong(c0 + 1u) * ulong(M) + m4) = bf16x4(v0[1], v1[1], v2[1], v3[1]);
        *(device bf16x4*)(dyt_t + ulong(c0 + 2u) * ulong(M) + m4) = bf16x4(v0[2], v1[2], v2[2], v3[2]);
        *(device bf16x4*)(dyt_t + ulong(c0 + 3u) * ulong(M) + m4) = bf16x4(v0[3], v1[3], v2[3], v3[3]);
      }
    } else {
      for (uint k = 0; k < 4u; ++k) {
        if (m4 + k < M) {
          const bf16x4 vk = (k == 0u) ? v0 : ((k == 1u) ? v1 : ((k == 2u) ? v2 : v3));
          dyt_t[ulong(c0 + 0u) * ulong(M) + m4 + k] = vk[0];
          dyt_t[ulong(c0 + 1u) * ulong(M) + m4 + k] = vk[1];
          dyt_t[ulong(c0 + 2u) * ulong(M) + m4 + k] = vk[2];
          dyt_t[ulong(c0 + 3u) * ulong(M) + m4 + k] = vk[3];
        }
      }
    }
  };
  store_half(0u, tile0);
  store_half(64u, tile1);
}

template <bool M_VEC4, bool HAS_ST = true>
inline void tm_v2_ln_bwd_t2d_c64_impl(
    const device bf16* yt,
    const device float* scale,
    const device float* stats,
    const device bf16* dy,
    device bf16* dyt,
    constant TmV2LnParams& p,
    uint3 tgid,
    uint tid,
    uint sg,
    uint lane,
    threadgroup bf16x4 tile0[64][16]) {
  const uint M = uint(p.M);
  const uint t = tgid.z;
  const uint m_base = tgid.y * 64u;
  const uint tx = tid & 15u;
  const uint ty = tid >> 4;
  const device bf16* yt_t = yt + ulong(t + p.io_t_off) * 64ul * ulong(M);
  const device bf16* dy_t = dy + ulong(t + p.io_t_off) * ulong(M) * 64ul;
  const device float* stats_t = HAS_ST ? (stats + ulong(t + p.io_t_off) * ulong(M) * 2ul) : nullptr;
  device bf16* dyt_t = dyt + ulong(t + p.yt_t_off) * 64ul * ulong(M);
  const uint m4 = m_base + tx * 4u;
  const uint sw = ty ^ tx;
  const uint m_in = tx * 4u;

  bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
  const uint c0 = ty * 4u;
  if constexpr (M_VEC4) {
    if (m4 < M) {
      a0 = *(const device bf16x4*)(yt_t + ulong(c0 + 0u) * ulong(M) + m4);
      a1 = *(const device bf16x4*)(yt_t + ulong(c0 + 1u) * ulong(M) + m4);
      a2 = *(const device bf16x4*)(yt_t + ulong(c0 + 2u) * ulong(M) + m4);
      a3 = *(const device bf16x4*)(yt_t + ulong(c0 + 3u) * ulong(M) + m4);
    }
  } else {
    for (uint k = 0; k < 4u; ++k) {
      if (m4 + k < M) {
        a0[k] = yt_t[ulong(c0 + 0u) * ulong(M) + m4 + k];
        a1[k] = yt_t[ulong(c0 + 1u) * ulong(M) + m4 + k];
        a2[k] = yt_t[ulong(c0 + 2u) * ulong(M) + m4 + k];
        a3[k] = yt_t[ulong(c0 + 3u) * ulong(M) + m4 + k];
      }
    }
  }
  tile0[m_in + 0u][sw] = bf16x4(a0[0], a1[0], a2[0], a3[0]);
  tile0[m_in + 1u][sw] = bf16x4(a0[1], a1[1], a2[1], a3[1]);
  tile0[m_in + 2u][sw] = bf16x4(a0[2], a1[2], a2[2], a3[2]);
  tile0[m_in + 3u][sw] = bf16x4(a0[3], a1[3], a2[3], a3[3]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint half_sg = lane >> 4;
  const uint c_chunk = lane & 15u;
  const uint j = c_chunk * 4u;
  const float4 sc = *(const device float4*)(scale + j);

  for (uint r = 0; r < 4u; ++r) {
    const uint m_loc = sg * 8u + r * 2u + half_sg;
    const uint m = m_base + m_loc;
    const uint sw_r = c_chunk ^ (m_loc >> 2);
    float4 fv = float4(0.0f), dyf = float4(0.0f);
    float mean = 0.0f, rstd = 0.0f;
    if (m < M) {
      fv = tm_bf4_to_f4(tile0[m_loc][sw_r]);
      dyf = tm_bf4_to_f4(*(const device bf16x4*)(dy_t + ulong(m) * 64ul + j));
      if constexpr (HAS_ST) {
        const float2 st = *(const device float2*)(stats_t + ulong(m) * 2ul);
        mean = st[0];
        rstd = st[1];
      }
    }
    if constexpr (!HAS_ST) {
      float s = (fv[0] + fv[1]) + (fv[2] + fv[3]);
      s += simd_shuffle_xor(s, ushort(1));
      s += simd_shuffle_xor(s, ushort(2));
      s += simd_shuffle_xor(s, ushort(4));
      s += simd_shuffle_xor(s, ushort(8));
      mean = s * (1.0f / 64.0f);
      const float4 d = (m < M) ? (fv - mean) : float4(0.0f);
      float v = (d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3]);
      v += simd_shuffle_xor(v, ushort(1));
      v += simd_shuffle_xor(v, ushort(2));
      v += simd_shuffle_xor(v, ushort(4));
      v += simd_shuffle_xor(v, ushort(8));
      rstd = rsqrt(v * (1.0f / 64.0f) + p.eps);
    }
    float4 xh = float4(0.0f), gs = float4(0.0f);
    if (m < M) {
      xh = (fv - mean) * rstd;
      gs = dyf * sc;
    }
    float c1 = (gs[0] + gs[1]) + (gs[2] + gs[3]);
    c1 += simd_shuffle_xor(c1, ushort(1));
    c1 += simd_shuffle_xor(c1, ushort(2));
    c1 += simd_shuffle_xor(c1, ushort(4));
    c1 += simd_shuffle_xor(c1, ushort(8));
    c1 *= (1.0f / 64.0f);
    float c2 = (gs[0] * xh[0] + gs[1] * xh[1]) + (gs[2] * xh[2] + gs[3] * xh[3]);
    c2 += simd_shuffle_xor(c2, ushort(1));
    c2 += simd_shuffle_xor(c2, ushort(2));
    c2 += simd_shuffle_xor(c2, ushort(4));
    c2 += simd_shuffle_xor(c2, ushort(8));
    c2 *= (1.0f / 64.0f);
    if (m < M) {
      tile0[m_loc][sw_r] = tm_f4_to_bf4(rstd * (gs - c1 - xh * c2));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bf16x4 v0 = tile0[m_in + 0u][sw];
  const bf16x4 v1 = tile0[m_in + 1u][sw];
  const bf16x4 v2 = tile0[m_in + 2u][sw];
  const bf16x4 v3 = tile0[m_in + 3u][sw];
  if constexpr (M_VEC4) {
    if (m4 < M) {
      *(device bf16x4*)(dyt_t + ulong(c0 + 0u) * ulong(M) + m4) = bf16x4(v0[0], v1[0], v2[0], v3[0]);
      *(device bf16x4*)(dyt_t + ulong(c0 + 1u) * ulong(M) + m4) = bf16x4(v0[1], v1[1], v2[1], v3[1]);
      *(device bf16x4*)(dyt_t + ulong(c0 + 2u) * ulong(M) + m4) = bf16x4(v0[2], v1[2], v2[2], v3[2]);
      *(device bf16x4*)(dyt_t + ulong(c0 + 3u) * ulong(M) + m4) = bf16x4(v0[3], v1[3], v2[3], v3[3]);
    }
  } else {
    for (uint k = 0; k < 4u; ++k) {
      if (m4 + k < M) {
        const bf16x4 vk = (k == 0u) ? v0 : ((k == 1u) ? v1 : ((k == 2u) ? v2 : v3));
        dyt_t[ulong(c0 + 0u) * ulong(M) + m4 + k] = vk[0];
        dyt_t[ulong(c0 + 1u) * ulong(M) + m4 + k] = vk[1];
        dyt_t[ulong(c0 + 2u) * ulong(M) + m4 + k] = vk[2];
        dyt_t[ulong(c0 + 3u) * ulong(M) + m4 + k] = vk[3];
      }
    }
  }
}

#define DEFINE_TM_V2_LN_BWD_C128(MV4, HS, SUFFIX) \
[[kernel]] void tm_v2_ln_bwd_t2d_c128_##SUFFIX( \
    const device bf16* yt [[buffer(0)]], \
    const device float* scale [[buffer(1)]], \
    const device float* stats [[buffer(2)]], \
    const device bf16* dy [[buffer(3)]], \
    device bf16* dyt [[buffer(4)]], \
    constant TmV2LnParams& p [[buffer(5)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bf16x4 tile0[64][16]; \
  threadgroup bf16x4 tile1[64][16]; \
  tm_v2_ln_bwd_t2d_c128_impl<MV4, HS>(yt, scale, stats, dy, dyt, p, tgid, tid3.x, sg, lane, tile0, tile1); \
}

#define DEFINE_TM_V2_LN_BWD_C64(MV4, HS, SUFFIX) \
[[kernel]] void tm_v2_ln_bwd_t2d_c64_##SUFFIX( \
    const device bf16* yt [[buffer(0)]], \
    const device float* scale [[buffer(1)]], \
    const device float* stats [[buffer(2)]], \
    const device bf16* dy [[buffer(3)]], \
    device bf16* dyt [[buffer(4)]], \
    constant TmV2LnParams& p [[buffer(5)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bf16x4 tile0[64][16]; \
  tm_v2_ln_bwd_t2d_c64_impl<MV4, HS>(yt, scale, stats, dy, dyt, p, tgid, tid3.x, sg, lane, tile0); \
}

DEFINE_TM_V2_LN_BWD_C128(true,  true,  v4)
DEFINE_TM_V2_LN_BWD_C128(false, true,  sc)
DEFINE_TM_V2_LN_BWD_C128(true,  false, v4_inl)
DEFINE_TM_V2_LN_BWD_C128(false, false, sc_inl)
DEFINE_TM_V2_LN_BWD_C64(true,   true,  v4)
DEFINE_TM_V2_LN_BWD_C64(false,  true,  sc)
DEFINE_TM_V2_LN_BWD_C64(true,   false, v4_inl)
DEFINE_TM_V2_LN_BWD_C64(false,  false, sc_inl)

// Fused backward: recompute (p, g) = normed @ w_pg4 + b_pg4 in registers,
// Fused backward (B7_lin algebraic when USE_SAVED_A=true): load XOR-swizzled
// dAt/dBt (and At/Bt when USE_SAVED_A), recompute ONLY g (16_M x 32_C per SG;
// -25% total MMAs, -16 FP32 regs/thread), and apply exact mask-agnostic gate
// backward using At/Bt directly:
//   d(p) = dA * (m * s),   d(g) = dA * At * (1 - s)   (no p needed, no 0/0!)
// For small C_in==64, C==64 at large M (>= 131072) where reading At/Bt exceeds
// SLC reuse vs the 64x64 recompute, USE_SAVED_A=false recomputes p in-register
// to avoid extra DRAM traffic. ZERO pg/dpg DRAM in both modes, 16 KiB TG SRAM!
template <int C_IN, int C, bool ALIGN_M, bool M_VEC4, bool USE_SAVED_A = true>
inline void tm_v2_bwd_pg4_lin_impl(
    const device bf16* normed,
    const device bf16* mask,
    const device bf16* w_pg4,
    const device bf16* b_pg4,
    const device bf16* dAt,
    const device bf16* dBt,
    const device bf16* At,
    const device bf16* Bt,
    device bf16* d_normed,
    constant TmV2LinParams& p,
    uint3 tgid,
    uint tid,
    uint sg,
    ushort lane,
    threadgroup bf16x4 sd0[64][16],
    threadgroup bf16x4 sd1[64][16]) {
  constexpr int C4 = C * 4;
  constexpr int HALF_CIN = C_IN / 2;
  const int M = p.M;
  const int t = int(tgid.z);
  const int t_src = t + p.src_t_off;
  const int m_base = int(tgid.y) * 64;
  const uint tx = tid & 15u;
  const uint ty = tid >> 4;
  const uint sg_m = sg >> 1;
  const uint sg_n = sg & 1u;
  const int r_sg = m_base + int(sg_m) * 16;
  const int c_in_sg = int(sg_n) * HALF_CIN;
  const short2 sc = tm_nax_coord(lane);

  const device bf16* normed_t = normed + ulong(t_src) * ulong(M) * ulong(C_IN);
  const device bf16* mask_t = mask + (p.mask_batched ? (ulong(t_src) * ulong(M)) : 0ul);
  const device bf16* dAt_t = dAt + ulong(t) * ulong(C) * ulong(M);
  const device bf16* dBt_t = dBt + ulong(t) * ulong(C) * ulong(M);
  const device bf16* At_t = USE_SAVED_A ? (At + ulong(t_src) * ulong(C) * ulong(M)) : nullptr;
  const device bf16* Bt_t = USE_SAVED_A ? (Bt + ulong(t_src) * ulong(C) * ulong(M)) : nullptr;
  device bf16* d_normed_t = d_normed + ulong(t_src) * ulong(M) * ulong(C_IN);

  const int r0 = r_sg + sc.y;
  const int r1 = r0 + 8;
  const float mv0 = (ALIGN_M || r0 < M) ? float(mask_t[r0]) : 0.0f;
  const float mv1 = (ALIGN_M || r1 < M) ? float(mask_t[r1]) : 0.0f;
  const uint ml0 = sg_m * 16u + uint(sc.y);
  const uint ml1 = ml0 + 8u;
  const uint c_ch0 = sg_n * 8u + uint(sc.x >> 2);
  const uint c_ch1 = c_ch0 + 4u;
  const uint sw_d00 = c_ch0 ^ (ml0 >> 2);
  const uint sw_d01 = c_ch1 ^ (ml0 >> 2);
  const uint sw_d10 = c_ch0 ^ (ml1 >> 2);
  const uint sw_d11 = c_ch1 ^ (ml1 >> 2);

  threadgroup bf16* dp_tg = (threadgroup bf16*)sd0;
  threadgroup bf16* dg_tg = (threadgroup bf16*)sd1;

  frag_f32 dn0 = frag_f32(0.0f), dn1 = frag_f32(0.0f);
  frag_f32 dn2 = frag_f32(0.0f), dn3 = frag_f32(0.0f);

  const uint sw_load = ty ^ tx;
  const uint m_in = tx * 4u;
  const int m4 = m_base + int(m_in);

  for (int branch = 0; branch < 2; ++branch) {
    const device bf16* src_d_t = (branch == 0) ? dAt_t : dBt_t;
    const device bf16* src_a_t = (branch == 0) ? At_t : Bt_t;
    const int p_off = (branch == 0) ? 0 : C;
    const int g_off = (branch == 0) ? (2 * C) : (3 * C);

    for (int c_base = 0; c_base < C; c_base += 64) {
      // 1. Coalesced load + 4x4 transpose of dA (sd0) (and saved A -> sd1 when USE_SAVED_A).
      const uint c0 = uint(c_base) + ty * 4u;
      auto load_transpose = [&](const device bf16* src_t, threadgroup bf16x4 dst[64][16]) {
        bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
        if constexpr (M_VEC4) {
          if (ALIGN_M || m4 < M) {
            a0 = *(const device bf16x4*)(src_t + ulong(c0 + 0u) * ulong(M) + ulong(m4));
            a1 = *(const device bf16x4*)(src_t + ulong(c0 + 1u) * ulong(M) + ulong(m4));
            a2 = *(const device bf16x4*)(src_t + ulong(c0 + 2u) * ulong(M) + ulong(m4));
            a3 = *(const device bf16x4*)(src_t + ulong(c0 + 3u) * ulong(M) + ulong(m4));
          }
        } else {
          for (uint k = 0; k < 4u; ++k) {
            if (m4 + int(k) < M) {
              a0[k] = src_t[ulong(c0 + 0u) * ulong(M) + ulong(m4) + ulong(k)];
              a1[k] = src_t[ulong(c0 + 1u) * ulong(M) + ulong(m4) + ulong(k)];
              a2[k] = src_t[ulong(c0 + 2u) * ulong(M) + ulong(m4) + ulong(k)];
              a3[k] = src_t[ulong(c0 + 3u) * ulong(M) + ulong(m4) + ulong(k)];
            }
          }
        }
        dst[m_in + 0u][sw_load] = bf16x4(a0[0], a1[0], a2[0], a3[0]);
        dst[m_in + 1u][sw_load] = bf16x4(a0[1], a1[1], a2[1], a3[1]);
        dst[m_in + 2u][sw_load] = bf16x4(a0[2], a1[2], a2[2], a3[2]);
        dst[m_in + 3u][sw_load] = bf16x4(a0[3], a1[3], a2[3], a3[3]);
      };
      load_transpose(src_d_t, sd0);
      if constexpr (USE_SAVED_A) {
        load_transpose(src_a_t, sd1);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // 2. Recompute ONLY g (USE_SAVED_A=true) or p+g (USE_SAVED_A=false).
      const int c_sg = c_base + int(sg_n) * 32;
      frag_f32 p0 = frag_f32(0.0f), p1 = frag_f32(0.0f);
      frag_f32 g0 = frag_f32(0.0f), g1 = frag_f32(0.0f);
      #pragma unroll
      for (int kk = 0; kk < C_IN; kk += 16) {
        frag_bf16 a, b0, b1;
        if constexpr (ALIGN_M) {
          tm_load_frag_vec(a, normed_t, r_sg, kk, C_IN, sc);
        } else {
          tm_load_frag_rows(a, normed_t, r_sg, kk, M, C_IN, sc);
        }
        if constexpr (!USE_SAVED_A) {
          tm_load_frag_vec(b0, w_pg4, kk, p_off + c_sg, C4, sc);
          tm_load_frag_vec(b1, w_pg4, kk, p_off + c_sg + 16, C4, sc);
          tm_nax_mma_16x32x16<false>(p0, p1, a, b0, b1);
        }
        tm_load_frag_vec(b0, w_pg4, kk, g_off + c_sg, C4, sc);
        tm_load_frag_vec(b1, w_pg4, kk, g_off + c_sg + 16, C4, sc);
        tm_nax_mma_16x32x16<false>(g0, g1, a, b0, b1);
      }

      const bf16x4 da00 = sd0[ml0][sw_d00];
      const bf16x4 da01 = sd0[ml0][sw_d01];
      const bf16x4 da10 = sd0[ml1][sw_d10];
      const bf16x4 da11 = sd0[ml1][sw_d11];
      bf16x4 at00, at01, at10, at11;
      if constexpr (USE_SAVED_A) {
        at00 = sd1[ml0][sw_d00];
        at01 = sd1[ml0][sw_d01];
        at10 = sd1[ml1][sw_d10];
        at11 = sd1[ml1][sw_d11];
      }
      // Barrier before reusing sd0/sd1 as row-major dp_tg/dg_tg!
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const float4 bg0 = p.has_b_pg4 ? tm_bf4_to_f4(*(const device bf16x4*)(b_pg4 + g_off + c_sg + sc.x)) : float4(0.0f);
      const float4 bg1 = p.has_b_pg4 ? tm_bf4_to_f4(*(const device bf16x4*)(b_pg4 + g_off + c_sg + 16 + sc.x)) : float4(0.0f);

      const int dst_col0 = int(sg_n) * 32 + sc.x;
      if constexpr (USE_SAVED_A) {
        auto write_dpdg = [&](uint ml, int row_g, int dst_c, bf16x4 da_bf, bf16x4 at_bf,
                              float mv, float4 gv, float4 bgv) {
          float4 dpl = float4(0.0f), dgl = float4(0.0f);
          if (ALIGN_M || row_g < M) {
            const float4 da = tm_bf4_to_f4(da_bf);
            const float4 at = tm_bf4_to_f4(at_bf);
            const float4 sl = tm_exact_sigmoid4(gv + bgv);
            dpl = da * (mv * sl);
            dgl = da * at * (1.0f - sl);
          }
          *(threadgroup bf16x4*)(dp_tg + int(ml) * 64 + dst_c) = tm_f4_to_bf4(dpl);
          *(threadgroup bf16x4*)(dg_tg + int(ml) * 64 + dst_c) = tm_f4_to_bf4(dgl);
        };
        write_dpdg(ml0, r0, dst_col0,      da00, at00, mv0, float4(g0[0], g0[1], g0[2], g0[3]), bg0);
        write_dpdg(ml0, r0, dst_col0 + 16, da01, at01, mv0, float4(g1[0], g1[1], g1[2], g1[3]), bg1);
        write_dpdg(ml1, r1, dst_col0,      da10, at10, mv1, float4(g0[4], g0[5], g0[6], g0[7]), bg0);
        write_dpdg(ml1, r1, dst_col0 + 16, da11, at11, mv1, float4(g1[4], g1[5], g1[6], g1[7]), bg1);
      } else {
        const float4 bp0 = p.has_b_pg4 ? tm_bf4_to_f4(*(const device bf16x4*)(b_pg4 + p_off + c_sg + sc.x)) : float4(0.0f);
        const float4 bp1 = p.has_b_pg4 ? tm_bf4_to_f4(*(const device bf16x4*)(b_pg4 + p_off + c_sg + 16 + sc.x)) : float4(0.0f);
        auto write_dpdg = [&](uint ml, int row_g, int dst_c, bf16x4 da_bf, float mv,
                              float4 pv, float4 gv, float4 bpv, float4 bgv) {
          float4 dpl = float4(0.0f), dgl = float4(0.0f);
          if (ALIGN_M || row_g < M) {
            const float4 pl = pv + bpv;
            const float4 sl = tm_exact_sigmoid4(gv + bgv);
            dpl = tm_bf4_to_f4(da_bf) * (mv * sl);
            dgl = dpl * pl * (1.0f - sl);
          }
          *(threadgroup bf16x4*)(dp_tg + int(ml) * 64 + dst_c) = tm_f4_to_bf4(dpl);
          *(threadgroup bf16x4*)(dg_tg + int(ml) * 64 + dst_c) = tm_f4_to_bf4(dgl);
        };
        write_dpdg(ml0, r0, dst_col0,      da00, mv0, float4(p0[0], p0[1], p0[2], p0[3]), float4(g0[0], g0[1], g0[2], g0[3]), bp0, bg0);
        write_dpdg(ml0, r0, dst_col0 + 16, da01, mv0, float4(p1[0], p1[1], p1[2], p1[3]), float4(g1[0], g1[1], g1[2], g1[3]), bp1, bg1);
        write_dpdg(ml1, r1, dst_col0,      da10, mv1, float4(p0[4], p0[5], p0[6], p0[7]), float4(g0[4], g0[5], g0[6], g0[7]), bp0, bg0);
        write_dpdg(ml1, r1, dst_col0 + 16, da11, mv1, float4(p1[4], p1[5], p1[6], p1[7]), float4(g1[4], g1[5], g1[6], g1[7]), bp1, bg1);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // 3. Accumulate d_normed += dp_tg @ w_p^T + dg_tg @ w_g^T (16_M x HALF_CIN per SG).
      #pragma unroll
      for (int kk = 0; kk < 64; kk += 16) {
        frag_bf16 ap, ag, wb0, wb1;
        tm_load_frag_tg(ap, dp_tg, int(sg_m) * 16, kk, 64, sc);
        tm_load_frag_tg(ag, dg_tg, int(sg_m) * 16, kk, 64, sc);

        tm_load_frag_vec(wb0, w_pg4, c_in_sg,      p_off + c_base + kk, C4, sc);
        tm_load_frag_vec(wb1, w_pg4, c_in_sg + 16, p_off + c_base + kk, C4, sc);
        tm_nax_mma_16x32x16<true>(dn0, dn1, ap, wb0, wb1);

        tm_load_frag_vec(wb0, w_pg4, c_in_sg,      g_off + c_base + kk, C4, sc);
        tm_load_frag_vec(wb1, w_pg4, c_in_sg + 16, g_off + c_base + kk, C4, sc);
        tm_nax_mma_16x32x16<true>(dn0, dn1, ag, wb0, wb1);

        if constexpr (C_IN == 128) {
          tm_load_frag_vec(wb0, w_pg4, c_in_sg + 32, p_off + c_base + kk, C4, sc);
          tm_load_frag_vec(wb1, w_pg4, c_in_sg + 48, p_off + c_base + kk, C4, sc);
          tm_nax_mma_16x32x16<true>(dn2, dn3, ap, wb0, wb1);

          tm_load_frag_vec(wb0, w_pg4, c_in_sg + 32, g_off + c_base + kk, C4, sc);
          tm_load_frag_vec(wb1, w_pg4, c_in_sg + 48, g_off + c_base + kk, C4, sc);
          tm_nax_mma_16x32x16<true>(dn2, dn3, ag, wb0, wb1);
        }
      }

      if (branch == 0 || c_base + 64 < C) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  if (ALIGN_M || r0 < M) {
    const ulong o0 = ulong(r0) * ulong(C_IN) + ulong(c_in_sg + sc.x);
    *(device bf16x4*)(d_normed_t + o0)      = tm_f4_to_bf4(float4(dn0[0], dn0[1], dn0[2], dn0[3]));
    *(device bf16x4*)(d_normed_t + o0 + 16) = tm_f4_to_bf4(float4(dn1[0], dn1[1], dn1[2], dn1[3]));
    if constexpr (C_IN == 128) {
      *(device bf16x4*)(d_normed_t + o0 + 32) = tm_f4_to_bf4(float4(dn2[0], dn2[1], dn2[2], dn2[3]));
      *(device bf16x4*)(d_normed_t + o0 + 48) = tm_f4_to_bf4(float4(dn3[0], dn3[1], dn3[2], dn3[3]));
    }
  }
  if (ALIGN_M || r1 < M) {
    const ulong o1 = ulong(r1) * ulong(C_IN) + ulong(c_in_sg + sc.x);
    *(device bf16x4*)(d_normed_t + o1)      = tm_f4_to_bf4(float4(dn0[4], dn0[5], dn0[6], dn0[7]));
    *(device bf16x4*)(d_normed_t + o1 + 16) = tm_f4_to_bf4(float4(dn1[4], dn1[5], dn1[6], dn1[7]));
    if constexpr (C_IN == 128) {
      *(device bf16x4*)(d_normed_t + o1 + 32) = tm_f4_to_bf4(float4(dn2[4], dn2[5], dn2[6], dn2[7]));
      *(device bf16x4*)(d_normed_t + o1 + 48) = tm_f4_to_bf4(float4(dn3[4], dn3[5], dn3[6], dn3[7]));
    }
  }
}

#define DEFINE_TM_V2_BWD_LIN(CIN, COUT, AM, MV4, SUFFIX) \
[[kernel]] void tm_v2_bwd_lin_##CIN##_##COUT##_##SUFFIX( \
    const device bf16* normed [[buffer(0)]], \
    const device bf16* mask [[buffer(1)]], \
    const device bf16* w_pg4 [[buffer(2)]], \
    const device bf16* b_pg4 [[buffer(3)]], \
    const device bf16* dAt [[buffer(4)]], \
    const device bf16* dBt [[buffer(5)]], \
    const device bf16* At [[buffer(6)]], \
    const device bf16* Bt [[buffer(7)]], \
    device bf16* d_normed [[buffer(8)]], \
    constant TmV2LinParams& p [[buffer(9)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bf16x4 sd0[64][16]; \
  threadgroup bf16x4 sd1[64][16]; \
  tm_v2_bwd_pg4_lin_impl<CIN, COUT, AM, MV4, true>(normed, mask, w_pg4, b_pg4, dAt, dBt, At, Bt, d_normed, p, tgid, tid3.x, sg, ushort(lane), sd0, sd1); \
}

#define DEFINE_TM_V2_BWD_LIN_RECOMP(CIN, COUT, AM, MV4, SUFFIX) \
[[kernel]] void tm_v2_bwd_lin_##CIN##_##COUT##_##SUFFIX##_recomp( \
    const device bf16* normed [[buffer(0)]], \
    const device bf16* mask [[buffer(1)]], \
    const device bf16* w_pg4 [[buffer(2)]], \
    const device bf16* b_pg4 [[buffer(3)]], \
    const device bf16* dAt [[buffer(4)]], \
    const device bf16* dBt [[buffer(5)]], \
    const device bf16* At [[buffer(6)]], \
    const device bf16* Bt [[buffer(7)]], \
    device bf16* d_normed [[buffer(8)]], \
    constant TmV2LinParams& p [[buffer(9)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bf16x4 sd0[64][16]; \
  threadgroup bf16x4 sd1[64][16]; \
  tm_v2_bwd_pg4_lin_impl<CIN, COUT, AM, MV4, false>(normed, mask, w_pg4, b_pg4, dAt, dBt, At, Bt, d_normed, p, tgid, tid3.x, sg, ushort(lane), sd0, sd1); \
}

DEFINE_TM_V2_BWD_LIN(128, 128, true,  true,  am)
DEFINE_TM_V2_BWD_LIN(128, 128, false, true,  v4)
DEFINE_TM_V2_BWD_LIN(128, 128, false, false, sc)
DEFINE_TM_V2_BWD_LIN(64,  64,  true,  true,  am)
DEFINE_TM_V2_BWD_LIN(64,  64,  false, true,  v4)
DEFINE_TM_V2_BWD_LIN(64,  64,  false, false, sc)
DEFINE_TM_V2_BWD_LIN_RECOMP(64, 64, true,  true,  am)
DEFINE_TM_V2_BWD_LIN_RECOMP(64, 64, false, true,  v4)
DEFINE_TM_V2_BWD_LIN_RECOMP(64, 64, false, false, sc)
DEFINE_TM_V2_BWD_LIN(64,  128, true,  true,  am)
DEFINE_TM_V2_BWD_LIN(64,  128, false, true,  v4)
DEFINE_TM_V2_BWD_LIN(64,  128, false, false, sc)
DEFINE_TM_V2_BWD_LIN(128, 64,  true,  true,  am)
DEFINE_TM_V2_BWD_LIN(128, 64,  false, true,  v4)
DEFINE_TM_V2_BWD_LIN(128, 64,  false, false, sc)

// Wave M8-3 (Iter 2): Static tensor_inline MPP backward linear kernel, 8 KiB TG SRAM:
//   - C_IN == 128: 4 SGs (128 threads/TG), 32_M x 64_C chunk, 16x32 op_pg (16 regs)
//     + 32x32 op_dn (single dn0 = 32 regs, ZERO dn1 spill!), single-pass 128-thread
//     load_tr, and coalesced bf16x4 epilogue via tg_slab[32*128].
//   - C_IN == 64:  2 SGs (64 threads/TG), 32_M x 64_C chunk, single dn0, coalesced
//     bf16x4 epilogue via tg_slab.
// Exact tm_exact_sigmoid and exact bf16(bf16(d_tm) + bf16(d_from_gate)) epilogue add.
template <int C_IN, int C, bool ALIGN_M32, bool M_VEC4, bool USE_SAVED_A, typename SliceN>
inline void tm_v3_bwd_pg4_lin_body(
    SliceN sN_unused,
    const device bf16* normed_t,
    const device bf16* mask_t,
    const device bf16* w_pg4,
    const device bf16* b_pg4,
    const device bf16* dAt_t,
    const device bf16* dBt_t,
    const device bf16* At_t,
    const device bf16* Bt_t,
    const device bf16* d_from_gate_t,
    device bf16* d_normed_t,
    constant TmV3BwdLinParams& p,
    int m_base,
    uint tid,
    uint sg,
    threadgroup bf16* tg_slab) {
  (void)sN_unused;
  constexpr int C4 = C * 4;
  constexpr bool USE_4SG = (C_IN == 128);
  constexpr int NSG = USE_4SG ? 4 : 2;
  constexpr int NT = NSG * 32;
  constexpr int PG_M = USE_4SG ? 16 : 32;
  constexpr int DN_N = 32;  // Every SG owns exactly ONE 32x32 dn0 (zero dn1 register spill!)
  const int M = p.M;
  const uint sg_m_pg = USE_4SG ? (sg >> 1) : 0u;
  const uint sg_c_pg = USE_4SG ? (sg & 1u) : sg;
  const int m_pg_off = int(sg_m_pg) * PG_M;
  const int c_sg_off = int(sg_c_pg) * 32;
  const int c_in_base = int(sg) * DN_N;
  const uint tx = tid & 7u;
  const uint ty = tid >> 3;
  const uint m_in = tx * 4u;
  const int m4 = m_base + int(m_in);

  threadgroup bf16* tg0 = tg_slab;
  threadgroup bf16* tg1 = tg_slab + 32 * 64;

  auto tN = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(normed_t), dextents<int32_t, 2>(C_IN, M), array<int32_t, 2>{1, C_IN});
  auto tW = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_pg4), dextents<int32_t, 2>(C4, C_IN), array<int32_t, 2>{1, C4});
  auto tDp = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      tg0, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
  auto tDg = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      tg1, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});
  auto sDp = tDp.template slice<64, 32>(0, 0);
  auto sDg = tDg.template slice<64, 32>(0, 0);

  constexpr auto desc_pg = matmul2d_descriptor(
      PG_M, 32, C_IN, false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_dn = matmul2d_descriptor(
      32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pg, execution_simdgroup> op_pg;
  matmul2d<desc_dn, execution_simdgroup> op_dn;

  auto w0_init = tW.template slice<64, 32>(0, c_in_base);
  auto dn0 = op_dn.template get_destination_cooperative_tensor<decltype(sDp), decltype(w0_init), float>();
  #pragma unroll
  for (ushort i = 0; i < dn0.get_capacity(); ++i) dn0[i] = 0.0f;

  auto run_pg = [&](int c_base, int p_off, int g_off, auto sN_pg) {
    const int c_sg = c_base + c_sg_off;
    const int m_sg = m_base + m_pg_off;
    const bool sg_valid = ALIGN_M32 || (m_sg < M);
    auto wg = tW.template slice<32, C_IN>(g_off + c_sg, 0);
    auto gl = op_pg.template get_destination_cooperative_tensor<decltype(sN_pg), decltype(wg), float>();
    if (sg_valid) {
      op_pg.run(sN_pg, wg, gl);
    }
    if constexpr (USE_SAVED_A) {
      #pragma unroll
      for (ushort i = 0; i < gl.get_capacity(); ++i) {
        if (gl.is_valid_element(i)) {
          auto idx = gl.get_multidimensional_index(i);
          const uint ml = uint(m_pg_off) + uint(idx[1]);
          const uint off = ml * 64u + uint(c_sg_off) + uint(idx[0]);
          const int m_idx = m_base + int(ml);
          if (ALIGN_M32 || m_idx < M) {
            const float da = float(tg0[off]);
            const float at = float(tg1[off]);
            const float gv = (p.has_b_pg4 != 0) ? (gl[i] + float(b_pg4[g_off + c_sg + idx[0]])) : gl[i];
            const float sl = tm_exact_sigmoid(gv);
            const float mv = float(mask_t[m_idx]);
            tg0[off] = bf16(da * (mv * sl));
            tg1[off] = bf16(da * at * (1.0f - sl));
          } else {
            tg0[off] = bf16(0.0f);
            tg1[off] = bf16(0.0f);
          }
        }
      }
    } else {
      auto wp = tW.template slice<32, C_IN>(p_off + c_sg, 0);
      auto pl = op_pg.template get_destination_cooperative_tensor<decltype(sN_pg), decltype(wp), float>();
      if (sg_valid) {
        op_pg.run(sN_pg, wp, pl);
      }
      #pragma unroll
      for (ushort i = 0; i < gl.get_capacity(); ++i) {
        if (gl.is_valid_element(i)) {
          auto idx = gl.get_multidimensional_index(i);
          const uint ml = uint(m_pg_off) + uint(idx[1]);
          const uint off = ml * 64u + uint(c_sg_off) + uint(idx[0]);
          const int m_idx = m_base + int(ml);
          if (ALIGN_M32 || m_idx < M) {
            const float da = float(tg0[off]);
            const float pv = (p.has_b_pg4 != 0) ? (pl[i] + float(b_pg4[p_off + c_sg + idx[0]])) : pl[i];
            const float gv = (p.has_b_pg4 != 0) ? (gl[i] + float(b_pg4[g_off + c_sg + idx[0]])) : gl[i];
            const float sl = tm_exact_sigmoid(gv);
            const float mv = float(mask_t[m_idx]);
            const float dpl = da * (mv * sl);
            tg0[off] = bf16(dpl);
            tg1[off] = bf16(dpl * pv * (1.0f - sl));
          } else {
            tg0[off] = bf16(0.0f);
            tg1[off] = bf16(0.0f);
          }
        }
      }
    }
  };

  for (int branch = 0; branch < 2; ++branch) {
    const device bf16* src_d_t = (branch == 0) ? dAt_t : dBt_t;
    const device bf16* src_a_t = (branch == 0) ? At_t : Bt_t;
    const int p_off = (branch == 0) ? 0 : C;
    const int g_off = (branch == 0) ? (2 * C) : (3 * C);

    for (int c_base = 0; c_base < C; c_base += 64) {
      // 1. Coalesced load + 4x4 transpose of dA -> tg0 (and A -> tg1 when USE_SAVED_A).
      auto load_tr = [&](const device bf16* src_t, threadgroup bf16* dst) {
        constexpr uint NCH = USE_4SG ? 1u : 2u;
        #pragma unroll
        for (uint ch = 0; ch < NCH; ++ch) {
          const uint c_loc = (USE_4SG ? 0u : (ch * 32u)) + ty * 4u;
          const uint c0 = uint(c_base) + c_loc;
          bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
          if constexpr (M_VEC4) {
            if (ALIGN_M32 || m4 < M) {
              a0 = *(const device bf16x4*)(src_t + ulong(c0 + 0u) * ulong(M) + ulong(m4));
              a1 = *(const device bf16x4*)(src_t + ulong(c0 + 1u) * ulong(M) + ulong(m4));
              a2 = *(const device bf16x4*)(src_t + ulong(c0 + 2u) * ulong(M) + ulong(m4));
              a3 = *(const device bf16x4*)(src_t + ulong(c0 + 3u) * ulong(M) + ulong(m4));
            }
          } else {
            #pragma unroll
            for (uint k = 0; k < 4u; ++k) {
              if (m4 + int(k) < M) {
                a0[k] = src_t[ulong(c0 + 0u) * ulong(M) + ulong(m4) + ulong(k)];
                a1[k] = src_t[ulong(c0 + 1u) * ulong(M) + ulong(m4) + ulong(k)];
                a2[k] = src_t[ulong(c0 + 2u) * ulong(M) + ulong(m4) + ulong(k)];
                a3[k] = src_t[ulong(c0 + 3u) * ulong(M) + ulong(m4) + ulong(k)];
              }
            }
          }
          *(threadgroup bf16x4*)(dst + (m_in + 0u) * 64u + c_loc) = bf16x4(a0[0], a1[0], a2[0], a3[0]);
          *(threadgroup bf16x4*)(dst + (m_in + 1u) * 64u + c_loc) = bf16x4(a0[1], a1[1], a2[1], a3[1]);
          *(threadgroup bf16x4*)(dst + (m_in + 2u) * 64u + c_loc) = bf16x4(a0[2], a1[2], a2[2], a3[2]);
          *(threadgroup bf16x4*)(dst + (m_in + 3u) * 64u + c_loc) = bf16x4(a0[3], a1[3], a2[3], a3[3]);
        }
      };
      load_tr(src_d_t, tg0);
      if constexpr (USE_SAVED_A) {
        load_tr(src_a_t, tg1);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // 2. Recompute g (and p if !USE_SAVED_A), update tg0=dp, tg1=dg in-place.
      if constexpr (ALIGN_M32) {
        run_pg(c_base, p_off, g_off, tN.template slice<C_IN, PG_M>(0, m_base + m_pg_off));
      } else {
        run_pg(c_base, p_off, g_off, tN.slice(0, min(m_base + m_pg_off, M - 1)));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // 3. Accumulate d_normed += dp @ w_p^T + dg @ w_g^T (32_M x 32_C_in per SG, single dn0!).
      auto wp0 = tW.template slice<64, 32>(p_off + c_base, c_in_base);
      auto wg0 = tW.template slice<64, 32>(g_off + c_base, c_in_base);
      op_dn.run(sDp, wp0, dn0);
      op_dn.run(sDg, wg0, dn0);

      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // 4. Stage bf16(dn0) -> contiguous tg_slab[32 * C_IN], then 100% coalesced bf16x4 store (+ optional d_from_gate).
  #pragma unroll
  for (ushort i = 0; i < dn0.get_capacity(); ++i) {
    if (dn0.is_valid_element(i)) {
      auto idx = dn0.get_multidimensional_index(i);
      tg_slab[uint(idx[1]) * uint(C_IN) + uint(c_in_base + int(idx[0]))] = bf16(dn0[i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr uint NV4_ROW = uint(C_IN) / 4u;
  constexpr uint TOTAL_V4 = 32u * NV4_ROW;
  for (uint e = tid; e < TOTAL_V4; e += uint(NT)) {
    const uint ml = e / NV4_ROW;
    const uint c4 = (e % NV4_ROW) * 4u;
    const int m_idx = m_base + int(ml);
    if (ALIGN_M32 || m_idx < M) {
      const ulong o = ulong(m_idx) * ulong(C_IN) + ulong(c4);
      bf16x4 v = *(const threadgroup bf16x4*)(tg_slab + e * 4u);
      if (p.has_add != 0) {
        const bf16x4 g = *(const device bf16x4*)(d_from_gate_t + o);
        v = bf16x4(bf16(float(v[0]) + float(g[0])), bf16(float(v[1]) + float(g[1])),
                   bf16(float(v[2]) + float(g[2])), bf16(float(v[3]) + float(g[3])));
      }
      *(device bf16x4*)(d_normed_t + o) = v;
    }
  }
}

template <int C_IN, int C, bool ALIGN_M32, bool M_VEC4, bool USE_SAVED_A = true>
inline void tm_v3_bwd_pg4_lin_impl(
    const device bf16* normed,
    const device bf16* mask,
    const device bf16* w_pg4,
    const device bf16* b_pg4,
    const device bf16* dAt,
    const device bf16* dBt,
    const device bf16* At,
    const device bf16* Bt,
    const device bf16* d_from_gate,
    device bf16* d_normed,
    constant TmV3BwdLinParams& p,
    uint3 tgid,
    uint tid,
    uint sg,
    threadgroup bf16* tg_slab) {
  const int M = p.M;
  const int t = int(tgid.z);
  const int t_src = t + p.src_t_off;
  const int m_base = int(tgid.y) * 32;
  const device bf16* normed_t = normed + ulong(t_src) * ulong(M) * ulong(C_IN);
  const device bf16* mask_t = mask + (p.mask_batched ? (ulong(t_src) * ulong(M)) : 0ul);
  const device bf16* dAt_t = dAt + ulong(t) * ulong(C) * ulong(M);
  const device bf16* dBt_t = dBt + ulong(t) * ulong(C) * ulong(M);
  const device bf16* At_t = USE_SAVED_A ? (At + ulong(t_src) * ulong(C) * ulong(M)) : nullptr;
  const device bf16* Bt_t = USE_SAVED_A ? (Bt + ulong(t_src) * ulong(C) * ulong(M)) : nullptr;
  const device bf16* d_from_gate_t = (p.has_add != 0) ? (d_from_gate + ulong(t_src) * ulong(M) * ulong(C_IN)) : nullptr;
  device bf16* d_normed_t = d_normed + ulong(t_src) * ulong(M) * ulong(C_IN);

  tm_v3_bwd_pg4_lin_body<C_IN, C, ALIGN_M32, M_VEC4, USE_SAVED_A>(
      0, normed_t, mask_t, w_pg4, b_pg4, dAt_t, dBt_t, At_t, Bt_t,
      d_from_gate_t, d_normed_t, p, m_base, tid, sg, tg_slab);
}

#define DEFINE_TM_V3_BWD_LIN(CIN, COUT, AM32, MV4, SAVED, SUFFIX) \
[[kernel]] void tm_v3_bwd_lin_##CIN##_##COUT##_##SUFFIX( \
    const device bf16* normed [[buffer(0)]], \
    const device bf16* mask [[buffer(1)]], \
    const device bf16* w_pg4 [[buffer(2)]], \
    const device bf16* b_pg4 [[buffer(3)]], \
    const device bf16* dAt [[buffer(4)]], \
    const device bf16* dBt [[buffer(5)]], \
    const device bf16* At [[buffer(6)]], \
    const device bf16* Bt [[buffer(7)]], \
    const device bf16* d_from_gate [[buffer(8)]], \
    device bf16* d_normed [[buffer(9)]], \
    constant TmV3BwdLinParams& p [[buffer(10)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]]) { \
  threadgroup bf16 tg_slab[32 * 128]; \
  tm_v3_bwd_pg4_lin_impl<CIN, COUT, AM32, MV4, SAVED>( \
      normed, mask, w_pg4, b_pg4, dAt, dBt, At, Bt, d_from_gate, d_normed, p, tgid, tid3.x, sg, tg_slab); \
}

DEFINE_TM_V3_BWD_LIN(128, 128, true,  true,  true,  am)
DEFINE_TM_V3_BWD_LIN(128, 128, false, true,  true,  v4)
DEFINE_TM_V3_BWD_LIN(128, 128, false, false, true,  sc)
DEFINE_TM_V3_BWD_LIN(64,  64,  true,  true,  true,  am)
DEFINE_TM_V3_BWD_LIN(64,  64,  false, true,  true,  v4)
DEFINE_TM_V3_BWD_LIN(64,  64,  false, false, true,  sc)
DEFINE_TM_V3_BWD_LIN(64,  64,  true,  true,  false, am_recomp)
DEFINE_TM_V3_BWD_LIN(64,  64,  false, true,  false, v4_recomp)
DEFINE_TM_V3_BWD_LIN(64,  64,  false, false, false, sc_recomp)
DEFINE_TM_V3_BWD_LIN(64,  128, true,  true,  true,  am)
DEFINE_TM_V3_BWD_LIN(64,  128, false, true,  true,  v4)
DEFINE_TM_V3_BWD_LIN(64,  128, false, false, true,  sc)
DEFINE_TM_V3_BWD_LIN(128, 64,  true,  true,  true,  am)
DEFINE_TM_V3_BWD_LIN(128, 64,  false, true,  true,  v4)
DEFINE_TM_V3_BWD_LIN(128, 64,  false, false, true,  sc)

// Wave M10-3: Single-pass 32x32x128 static tensor_inline MPP backward linear kernel
// for (C_IN=128, C=128): 4 SGs, TG_STRIDE=136 (17 KiB TG SRAM), direct m9_ct32_coord(lane),
// 7 barriers/TG (vs 13 in v3), 2x normed reads (vs 4x in v3), relaxed_precision=false.
template <bool ALIGN_M32, bool M_VEC4>
inline void tm_v4_bwd_pg4_lin_128_128_impl(
    const device bf16* normed,
    const device bf16* mask,
    const device bf16* w_pg4,
    const device bf16* b_pg4,
    const device bf16* dAt,
    const device bf16* dBt,
    const device bf16* At,
    const device bf16* Bt,
    const device bf16* d_from_gate,
    device bf16* d_normed,
    constant TmV3BwdLinParams& p,
    uint3 tgid,
    uint tid,
    uint sg,
    uint lane,
    threadgroup bf16* tg0,
    threadgroup bf16* tg1) {
  constexpr int C_IN = 128;
  constexpr int C = 128;
  constexpr int C4 = 512;
  constexpr int TG_STRIDE = 136;
  const int M = p.M;
  const int t = int(tgid.z);
  const int t_src = t + p.src_t_off;
  const int m_base = int(tgid.y) * 32;
  const int c_sg = int(sg) * 32;
  const int c_in_base = int(sg) * 32;
  const uint tx = tid & 7u;
  const uint ty = tid >> 3;
  const uint m_in = tx * 4u;
  const int m4 = m_base + int(m_in);
  const short2 sc = m9_ct32_coord(lane);
  const int sx = int(sc.x);
  const int sy = int(sc.y);

  const device bf16* normed_t = normed + ulong(t_src) * ulong(M) * ulong(C_IN);
  const device bf16* mask_t = mask + (p.mask_batched ? (ulong(t_src) * ulong(M)) : 0ul);
  const device bf16* dAt_t = dAt + ulong(t) * ulong(C) * ulong(M);
  const device bf16* dBt_t = dBt + ulong(t) * ulong(C) * ulong(M);
  const device bf16* At_t = At + ulong(t_src) * ulong(C) * ulong(M);
  const device bf16* Bt_t = Bt + ulong(t_src) * ulong(C) * ulong(M);
  const device bf16* d_from_gate_t = (p.has_add != 0) ? (d_from_gate + ulong(t_src) * ulong(M) * ulong(C_IN)) : nullptr;
  device bf16* d_normed_t = d_normed + ulong(t_src) * ulong(M) * ulong(C_IN);

  const float mv0  = (ALIGN_M32 || m_base + sy + 0  < M) ? float(mask_t[m_base + sy + 0])  : 0.0f;
  const float mv8  = (ALIGN_M32 || m_base + sy + 8  < M) ? float(mask_t[m_base + sy + 8])  : 0.0f;
  const float mv16 = (ALIGN_M32 || m_base + sy + 16 < M) ? float(mask_t[m_base + sy + 16]) : 0.0f;
  const float mv24 = (ALIGN_M32 || m_base + sy + 24 < M) ? float(mask_t[m_base + sy + 24]) : 0.0f;

  auto tN = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(normed_t), dextents<int32_t, 2>(C_IN, M), array<int32_t, 2>{1, C_IN});
  auto tW = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_pg4), dextents<int32_t, 2>(C4, C_IN), array<int32_t, 2>{1, C4});
  auto tDp = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      tg0, dextents<int32_t, 2>(128, 32), array<int32_t, 2>{1, TG_STRIDE});
  auto tDg = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      tg1, dextents<int32_t, 2>(128, 32), array<int32_t, 2>{1, TG_STRIDE});
  auto sDp0 = tDp.template slice<64, 32>(0, 0);
  auto sDp1 = tDp.template slice<64, 32>(64, 0);
  auto sDg0 = tDg.template slice<64, 32>(0, 0);
  auto sDg1 = tDg.template slice<64, 32>(64, 0);

  constexpr auto desc_pg = matmul2d_descriptor(
      32, 32, C_IN, false, false, false, matmul2d_descriptor::mode::multiply);
  // Preserve V3's 64-channel interleaved (dp0, dg0, dp1, dg1) FP32 accumulation
  // order while keeping single-pass normed reads and 7 barriers/TG.
  constexpr auto desc_dn = matmul2d_descriptor(
      32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_pg, execution_simdgroup> op_pg;
  matmul2d<desc_dn, execution_simdgroup> op_dn;

  auto w0_init = tW.template slice<64, 32>(0, c_in_base);
  auto dn0 = op_dn.template get_destination_cooperative_tensor<decltype(sDp0), decltype(w0_init), float>();
  #pragma unroll
  for (ushort i = 0; i < dn0.get_capacity(); ++i) dn0[i] = 0.0f;

  #define TM_V4_BWD_UP4(BASE, R, COL, MV, BG) do { \
    const uint off = uint(R) * uint(TG_STRIDE) + uint(COL); \
    if (ALIGN_M32 || m_base + (R) < M) { \
      const float4 da = tm_bf4_to_f4(*(const threadgroup bf16x4*)(tg0 + off)); \
      const float4 at = tm_bf4_to_f4(*(const threadgroup bf16x4*)(tg1 + off)); \
      const float4 gv = float4(gl[BASE], gl[(BASE) + 1], gl[(BASE) + 2], gl[(BASE) + 3]) + (BG); \
      const float4 sl = tm_exact_sigmoid4(gv); \
      *(threadgroup bf16x4*)(tg0 + off) = tm_f4_to_bf4(da * ((MV) * sl)); \
      *(threadgroup bf16x4*)(tg1 + off) = tm_f4_to_bf4(da * at * (1.0f - sl)); \
    } else { \
      *(threadgroup bf16x4*)(tg0 + off) = bf16x4(bf16(0.0f)); \
      *(threadgroup bf16x4*)(tg1 + off) = bf16x4(bf16(0.0f)); \
    } \
  } while (0)

  #define TM_V4_BWD_PG(GOFF, SN_PG) do { \
    auto wg = tW.template slice<32, C_IN>((GOFF) + c_sg, 0); \
    auto gl = op_pg.template get_destination_cooperative_tensor<decltype(SN_PG), decltype(wg), float>(); \
    op_pg.run((SN_PG), wg, gl); \
    const float4 bg0 = (p.has_b_pg4 != 0) ? tm_bf4_to_f4(*(const device bf16x4*)(b_pg4 + (GOFF) + c_sg + sx)) : float4(0.0f); \
    const float4 bg1 = (p.has_b_pg4 != 0) ? tm_bf4_to_f4(*(const device bf16x4*)(b_pg4 + (GOFF) + c_sg + sx + 16)) : float4(0.0f); \
    TM_V4_BWD_UP4(0,  sy + 0,  c_sg + sx,      mv0,  bg0); \
    TM_V4_BWD_UP4(4,  sy + 8,  c_sg + sx,      mv8,  bg0); \
    TM_V4_BWD_UP4(8,  sy + 0,  c_sg + sx + 16, mv0,  bg1); \
    TM_V4_BWD_UP4(12, sy + 8,  c_sg + sx + 16, mv8,  bg1); \
    TM_V4_BWD_UP4(16, sy + 16, c_sg + sx,      mv16, bg0); \
    TM_V4_BWD_UP4(20, sy + 24, c_sg + sx,      mv24, bg0); \
    TM_V4_BWD_UP4(24, sy + 16, c_sg + sx + 16, mv16, bg1); \
    TM_V4_BWD_UP4(28, sy + 24, c_sg + sx + 16, mv24, bg1); \
  } while (0)

  for (int branch = 0; branch < 2; ++branch) {
    const device bf16* src_d_t = (branch == 0) ? dAt_t : dBt_t;
    const device bf16* src_a_t = (branch == 0) ? At_t : Bt_t;
    const int p_off = (branch == 0) ? 0 : C;
    const int g_off = (branch == 0) ? (2 * C) : (3 * C);

    auto load_tr = [&](const device bf16* src_t, threadgroup bf16* dst) {
      #pragma unroll
      for (uint ch = 0; ch < 2u; ++ch) {
        const uint c_loc = ch * 64u + ty * 4u;
        bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
        if constexpr (M_VEC4) {
          if (ALIGN_M32 || m4 < M) {
            a0 = *(const device bf16x4*)(src_t + ulong(c_loc + 0u) * ulong(M) + ulong(m4));
            a1 = *(const device bf16x4*)(src_t + ulong(c_loc + 1u) * ulong(M) + ulong(m4));
            a2 = *(const device bf16x4*)(src_t + ulong(c_loc + 2u) * ulong(M) + ulong(m4));
            a3 = *(const device bf16x4*)(src_t + ulong(c_loc + 3u) * ulong(M) + ulong(m4));
          }
        } else {
          #pragma unroll
          for (uint k = 0; k < 4u; ++k) {
            if (m4 + int(k) < M) {
              a0[k] = src_t[ulong(c_loc + 0u) * ulong(M) + ulong(m4) + ulong(k)];
              a1[k] = src_t[ulong(c_loc + 1u) * ulong(M) + ulong(m4) + ulong(k)];
              a2[k] = src_t[ulong(c_loc + 2u) * ulong(M) + ulong(m4) + ulong(k)];
              a3[k] = src_t[ulong(c_loc + 3u) * ulong(M) + ulong(m4) + ulong(k)];
            }
          }
        }
        *(threadgroup bf16x4*)(dst + (m_in + 0u) * uint(TG_STRIDE) + c_loc) = bf16x4(a0[0], a1[0], a2[0], a3[0]);
        *(threadgroup bf16x4*)(dst + (m_in + 1u) * uint(TG_STRIDE) + c_loc) = bf16x4(a0[1], a1[1], a2[1], a3[1]);
        *(threadgroup bf16x4*)(dst + (m_in + 2u) * uint(TG_STRIDE) + c_loc) = bf16x4(a0[2], a1[2], a2[2], a3[2]);
        *(threadgroup bf16x4*)(dst + (m_in + 3u) * uint(TG_STRIDE) + c_loc) = bf16x4(a0[3], a1[3], a2[3], a3[3]);
      }
    };
    load_tr(src_d_t, tg0);
    load_tr(src_a_t, tg1);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if constexpr (ALIGN_M32) {
      auto sN_pg = tN.template slice<C_IN, 32>(0, m_base);
      TM_V4_BWD_PG(g_off, sN_pg);
    } else {
      auto sN_pg = tN.slice(0, m_base);
      TM_V4_BWD_PG(g_off, sN_pg);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto wp0 = tW.template slice<64, 32>(p_off + 0,  c_in_base);
    auto wg0 = tW.template slice<64, 32>(g_off + 0,  c_in_base);
    auto wp1 = tW.template slice<64, 32>(p_off + 64, c_in_base);
    auto wg1 = tW.template slice<64, 32>(g_off + 64, c_in_base);
    op_dn.run(sDp0, wp0, dn0);
    op_dn.run(sDg0, wg0, dn0);
    op_dn.run(sDp1, wp1, dn0);
    op_dn.run(sDg1, wg1, dn0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  #undef TM_V4_BWD_PG
  #undef TM_V4_BWD_UP4

  auto st_dn = [&](int base, int r, int col) {
    *(threadgroup bf16x4*)(tg0 + uint(r) * uint(C_IN) + uint(col)) =
        tm_f4_to_bf4(float4(dn0[base], dn0[base + 1], dn0[base + 2], dn0[base + 3]));
  };
  st_dn(0,  sy + 0,  c_in_base + sx);
  st_dn(4,  sy + 8,  c_in_base + sx);
  st_dn(8,  sy + 0,  c_in_base + sx + 16);
  st_dn(12, sy + 8,  c_in_base + sx + 16);
  st_dn(16, sy + 16, c_in_base + sx);
  st_dn(20, sy + 24, c_in_base + sx);
  st_dn(24, sy + 16, c_in_base + sx + 16);
  st_dn(28, sy + 24, c_in_base + sx + 16);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint e = tid; e < 1024u; e += 128u) {
    const uint ml = e / 32u;
    const uint c4 = (e % 32u) * 4u;
    const int m_idx = m_base + int(ml);
    if (ALIGN_M32 || m_idx < M) {
      const ulong o = ulong(m_idx) * ulong(C_IN) + ulong(c4);
      bf16x4 v = *(const threadgroup bf16x4*)(tg0 + e * 4u);
      if (p.has_add != 0) {
        const bf16x4 g = *(const device bf16x4*)(d_from_gate_t + o);
        v = bf16x4(bf16(float(v[0]) + float(g[0])), bf16(float(v[1]) + float(g[1])),
                   bf16(float(v[2]) + float(g[2])), bf16(float(v[3]) + float(g[3])));
      }
      *(device bf16x4*)(d_normed_t + o) = v;
    }
  }
}

#define DEFINE_TM_V4_BWD_LIN(AM32, MV4, SUFFIX) \
[[kernel]] void tm_v4_bwd_lin_128_128_##SUFFIX( \
    const device bf16* normed [[buffer(0)]], \
    const device bf16* mask [[buffer(1)]], \
    const device bf16* w_pg4 [[buffer(2)]], \
    const device bf16* b_pg4 [[buffer(3)]], \
    const device bf16* dAt [[buffer(4)]], \
    const device bf16* dBt [[buffer(5)]], \
    const device bf16* At [[buffer(6)]], \
    const device bf16* Bt [[buffer(7)]], \
    const device bf16* d_from_gate [[buffer(8)]], \
    device bf16* d_normed [[buffer(9)]], \
    constant TmV3BwdLinParams& p [[buffer(10)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bf16 tg0[32 * 136]; \
  threadgroup bf16 tg1[32 * 136]; \
  tm_v4_bwd_pg4_lin_128_128_impl<AM32, MV4>( \
      normed, mask, w_pg4, b_pg4, dAt, dBt, At, Bt, d_from_gate, d_normed, p, tgid, tid3.x, sg, lane, tg0, tg1); \
}

DEFINE_TM_V4_BWD_LIN(true,  true,  am)
DEFINE_TM_V4_BWD_LIN(false, true,  v4)
DEFINE_TM_V4_BWD_LIN(false, false, sc)

struct TmElemParams {
  ulong base;
  ulong count;
};

[[kernel]] void tm_v3_add_bf16_inplace(
    device bf16* dst [[buffer(0)]],
    const device bf16* addend [[buffer(1)]],
    constant TmElemParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) {
  const ulong i = ulong(gid.x);
  if (i < p.count) {
    const ulong idx = p.base + i;
    dst[idx] = bf16(float(dst[idx]) + float(addend[idx]));
  }
}

// Alignment-safe scalar copies (2B bf16 / 4B f32) used only if a sliced input arrives unaligned in eval_gpu.
[[kernel]] void tm_v2_copy_u16(
    const device ushort* src [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    constant TmElemParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) {
  const ulong i = ulong(gid.x);
  if (i < p.count) {
    const ulong idx = p.base + i;
    dst[idx] = src[idx];
  }
}
[[kernel]] void tm_v2_copy_u32(
    const device uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    constant TmElemParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) {
  const ulong i = ulong(gid.x);
  if (i < p.count) {
    const ulong idx = p.base + i;
    dst[idx] = src[idx];
  }
}
)MSL";
}

const std::string& GetTriMulV2MslSource() {
  static const std::string src = BuildTriMulV2MslLibrary();
  return src;
}

const char* TmV2LinSuffix(int M) {
  if ((M & 63) == 0) return "am";
  if ((M & 3) == 0) return "v4";
  return "sc";
}

MTL::ComputePipelineState* GetTmV2Pso(mx::Stream s, const std::string& name) {
  return GetOrCompileKernel(s, "metaljax_tri_mul_v2_nax", GetTriMulV2MslSource(), name);
}

void EncodeTmV2Gemm(
    mx::metal::CommandEncoder& enc,
    mx::Stream s,
    const mx::array& A,
    const mx::array& B,
    mx::array& C_out,
    int batch,
    int N,
    bool ta,
    bool tb,
    int a_off = 0,
    int b_off = 0,
    int c_off = 0) {
  if (UseTriMulV3Static()) {
    const bool use_m10 = UseM10TriMulSlcMpp();
    int bm = 32;
    int bn = 64;
    int nsg = 1;
    const char* kname = nullptr;
    if (!ta && tb) {
      if (N < 256) {
        if (use_m10) {
          bm = 32; bn = 64; nsg = 2; kname = "tm_v3_gemm_nt_32x64_2_mz";
        } else {
          bm = 64; bn = 64; nsg = 4; kname = "tm_v3_gemm_nt_64x64_4";
        }
      } else if (N <= 704) {
        bm = 32; bn = 128; nsg = 2; kname = "tm_v3_gemm_nt_32x128_2_mz";
      } else {
        bm = 32; bn = 64; nsg = 1; kname = "tm_v3_gemm_nt_32x64_1";
      }
    } else if (ta && !tb) {
      if (N < 256) {
        if (use_m10) {
          bm = 64; bn = 64; nsg = 2; kname = "tm_v3_gemm_tn_64x64_2";
        } else {
          bm = 64; bn = 64; nsg = 4; kname = "tm_v3_gemm_tn_64x64_4";
        }
      } else if (N >= 576 && N <= 704) {
        bm = 64; bn = 32; nsg = 1; kname = "tm_v3_gemm_tn_64x32_1";
      } else {
        bm = 32; bn = 64; nsg = 1; kname = "tm_v3_gemm_tn_32x64_1_mz";
      }
    } else {
      if (N < 256) {
        bm = 64; bn = 64; nsg = 2; kname = "tm_v3_gemm_nn_64x64_2";
      } else if (N >= 576 && N <= 704) {
        bm = 32; bn = 128; nsg = 2; kname = "tm_v3_gemm_nn_32x128_2";
      } else {
        bm = 32; bn = 64; nsg = 1; kname = "tm_v3_gemm_nn_32x64_1";
      }
    }
    const int gx = (N + bn - 1) / bn;
    const int gy = (N + bm - 1) / bm;
    const unsigned long t = static_cast<unsigned long>(32 * nsg);
    const TmV3GemmParams gp{batch, N, gx, gy, a_off, b_off, c_off, 0};
    SetPso(enc, GetTmV2Pso(s, kname));
    enc.set_input_array(A, 0);
    enc.set_input_array(B, 1);
    enc.set_output_array(C_out, 2);
    SetBytes(enc, &gp, sizeof(gp), 3);
    DispatchThreadgroups(enc, static_cast<unsigned long>(gx), static_cast<unsigned long>(gy),
                         static_cast<unsigned long>(batch), t, 1, 1);
    return;
  }
  // Legacy v2 dynamic fallback (METALJAX_TRIMUL_V3_STATIC=0):
  //   - 64x256_8sg: NN at N in [256, 512], and NT/TN at N in [464, 512]
  //   - 64x64_4sg:  NT/TN at N == 192 (zero tail waste vs 33% waste at bn=128)
  //   - 64x128_4sg: all other shapes
  const bool use_256 =
      (!ta && !tb && N >= 256 && N <= 512) ||
      ((ta || tb) && N >= 464 && N <= 512);
  const bool use_64 = !use_256 && (ta || tb) && (N >= 184 && N <= 192);
  const int bn = use_256 ? 256 : (use_64 ? 64 : 128);
  const int nsg = use_256 ? 8 : 4;
  const char* kname = use_256
      ? (ta ? "tm_v2_gemm_tn_64x256"
            : (tb ? "tm_v2_gemm_nt_64x256" : "tm_v2_gemm_nn_64x256"))
      : (use_64 ? (ta ? "tm_v2_gemm_tn_64x64" : "tm_v2_gemm_nt_64x64")
                : (ta ? "tm_v2_gemm_tn_64x128"
                      : (tb ? "tm_v2_gemm_nt_64x128" : "tm_v2_gemm_nn_64x128")));
  const unsigned long gx = static_cast<unsigned long>((N + bn - 1) / bn);
  const unsigned long gy = static_cast<unsigned long>((N + 63) / 64);
  const unsigned long t = static_cast<unsigned long>(32 * nsg);
  const TmV2GemmParams gp{batch, N, a_off, b_off, c_off, 0};
  SetPso(enc, GetTmV2Pso(s, kname));
  enc.set_input_array(A, 0);
  enc.set_input_array(B, 1);
  enc.set_output_array(C_out, 2);
  SetBytes(enc, &gp, sizeof(gp), 3);
  DispatchThreadgroups(enc, gx, gy, static_cast<unsigned long>(batch), t, 1, 1);
}

void EncodeTriMulV2FwdLin(
    mx::metal::CommandEncoder& enc,
    mx::Stream s,
    const mx::array& normed_a,
    const mx::array& mask,
    const mx::array& w_pg4_a,
    const mx::array& b_pg4_a,
    mx::array& At,
    mx::array& Bt,
    int T,
    int M,
    int C_in,
    int C,
    bool mask_batched,
    bool has_b_pg4,
    int src_t_off = 0,
    int dst_t_off = 0) {
  const bool use_v3 = UseTriMulV3Static() && ((C & 63) == 0);
  const bool use_v4 = use_v3 && UseM10TriMulSlcMpp();
  const unsigned long gx_c = use_v4 ? 1ul : static_cast<unsigned long>(C / 64);
  const unsigned long tz = static_cast<unsigned long>(T);
  const TmV2LinParams lp{T, M, C_in, C, mask_batched ? 1 : 0, has_b_pg4 ? 1 : 0, src_t_off, dst_t_off};
  const bool m_vec4 = ((M & 3) == 0);
  const char* v3_sfx = ((M & 31) == 0) ? "_am" : (m_vec4 ? "_v4" : "_sc");
  const char* v3_bsfx = has_b_pg4 ? "" : "_nob";
  const std::string kname = use_v4
      ? ("tm_v4_fwd_lin_" + std::to_string(C_in) + "_" + std::to_string(C) + v3_sfx + v3_bsfx)
      : (use_v3
             ? ("tm_v3_fwd_lin_" + std::to_string(C_in) + "_" + std::to_string(C) + v3_sfx + v3_bsfx)
             : ("tm_v2_fwd_lin_" + std::to_string(C_in) + "_" + std::to_string(C) +
                "_" + TmV2LinSuffix(M)));
  const unsigned long gy_m = static_cast<unsigned long>(use_v3 ? ((M + 31) / 32) : ((M + 63) / 64));
  const unsigned long tg_threads = use_v4 ? static_cast<unsigned long>(C) : (use_v3 ? 64ul : 256ul);
  SetPso(enc, GetTmV2Pso(s, kname));
  enc.set_input_array(normed_a, 0);
  enc.set_input_array(mask, 1);
  enc.set_input_array(w_pg4_a, 2);
  enc.set_input_array(b_pg4_a, 3);
  enc.set_output_array(At, 4);
  enc.set_output_array(Bt, 5);
  SetBytes(enc, &lp, sizeof(lp), 6);
  DispatchThreadgroups(enc, gx_c, gy_m, tz, tg_threads, 1, 1);
}

void EncodeTriMulV2YtLnStats(
    mx::metal::CommandEncoder& enc,
    mx::Stream s,
    const mx::array& yt,
    mx::array& stats,
    int T,
    int M,
    float eps,
    int yt_t_off = 0,
    int io_t_off = 0) {
  const bool m_vec4 = ((M & 3) == 0);
  const unsigned long gy_m = static_cast<unsigned long>((M + 63) / 64);
  const unsigned long tz = static_cast<unsigned long>(T);
  const std::string st_name =
      std::string("tm_v2_yt_ln_stats_c128_") + (m_vec4 ? "v4" : "sc");
  const TmV2LnParams lnp{T, M, 0, eps, yt_t_off, io_t_off};
  SetPso(enc, GetTmV2Pso(s, st_name));
  enc.set_input_array(yt, 0);
  enc.set_output_array(stats, 1);
  SetBytes(enc, &lnp, sizeof(lnp), 2);
  DispatchThreadgroups(enc, 1, gy_m, tz, 256, 1, 1);
}

int ComputeTriMulSlcChunk(int T, int C, int M, bool use_m10) {
  if (!use_m10 || T < 2) return T;
  const size_t atbt_1t_bytes =
      static_cast<size_t>(2) * static_cast<size_t>(C) *
      static_cast<size_t>(M) * sizeof(uint16_t);
  if (atbt_1t_bytes == 0) return T;
  // Target <= 36 MB At+Bt per chunk (ch=2 at N=184 C=128 [34.7 MB], ch=1 at N>=192 C=128 [18.9+ MB]).
  constexpr size_t kSlcAtBtBudgetBytes = 36ull * 1000ull * 1000ull;
  if (static_cast<size_t>(T) * atbt_1t_bytes <= kSlcAtBtBudgetBytes) return T;
  const int fit = static_cast<int>(kSlcAtBtBudgetBytes / atbt_1t_bytes);
  return std::max(1, std::min(T, fit));
}

struct TmElemParamsHost {
  uint64_t base;
  uint64_t count;
};

void DispatchChunkedElem1D(mx::metal::CommandEncoder& enc, uint64_t count) {
  // Metal thread_position_in_grid.x is 32-bit; chunk by 2^30 elements so
  // gid.x < 2^31 and 64-bit base+i addresses arbitrarily large (>2^32) tensors.
  constexpr uint64_t kMaxElemChunk = 1ULL << 30;
  for (uint64_t base = 0; base < count; base += kMaxElemChunk) {
    const uint64_t chunk = std::min<uint64_t>(kMaxElemChunk, count - base);
    const TmElemParamsHost ep{base, chunk};
    SetBytes(enc, &ep, sizeof(ep), 2);
    const unsigned long tgs = static_cast<unsigned long>((chunk + 255ull) / 256ull);
    DispatchThreadgroups(enc, tgs, 1, 1, 256, 1, 1);
  }
}

mx::array AlignInEncoder(
    mx::metal::CommandEncoder& enc,
    mx::Stream s,
    const mx::array& a,
    bool align16,
    std::vector<mx::array>& temps,
    bool* did_copy) {
  const int64_t mask = align16 ? 15 : 7;
  if ((a.offset() & mask) == 0) return a;
  mx::array tmp(a.shape(), a.dtype(), nullptr, {});
  tmp.set_data(mx::allocator::malloc(tmp.nbytes()));
  const uint64_t count = static_cast<uint64_t>(a.size());
  if (count > 0) {
    const bool is_u32 = (a.itemsize() == 4);
    SetPso(enc, GetTmV2Pso(s, is_u32 ? "tm_v2_copy_u32" : "tm_v2_copy_u16"));
    enc.set_input_array(a, 0);
    enc.set_output_array(tmp, 1);
    DispatchChunkedElem1D(enc, count);
    if (did_copy) *did_copy = true;
  }
  temps.push_back(tmp);
  return tmp;
}

class TriMulV2FwdPrimitive : public ZeroCopyPrimitive {
 public:
  TriMulV2FwdPrimitive(mx::Stream s, int T, int N, int C_in, int C,
                       bool incoming, bool has_b_pg4, bool has_ln_offset,
                       float eps, bool nosave, bool mask_batched,
                       bool skip_y_ln = false, bool skip_ln_stats = false)
      : ZeroCopyPrimitive(s),
        T_(T),
        N_(N),
        C_in_(C_in),
        C_(C),
        incoming_(incoming),
        has_b_pg4_(has_b_pg4),
        has_ln_offset_(has_ln_offset),
        eps_(eps),
        nosave_(nosave),
        mask_batched_(mask_batched),
        skip_y_ln_(skip_y_ln),
        skip_ln_stats_(skip_ln_stats) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    const auto& normed = inputs[0];
    const auto& mask = inputs[1];
    const auto& w_pg4 = inputs[2];
    const auto& b_pg4 = inputs[3];
    const auto& ln_scale = inputs[4];
    const auto& ln_offset = inputs[5];

    const int M = N_ * N_;
    const bool m_vec4 = ((M & 3) == 0);
    const unsigned long gy_m = static_cast<unsigned long>((M + 63) / 64);
    const unsigned long tz = static_cast<unsigned long>(T_);
    const int tc = T_ * C_;

    const bool inline_nosave = skip_y_ln_ && (nosave_ || skip_ln_stats_);
    const bool temp_save = nosave_ && !skip_y_ln_;
    const bool temp_atbt = nosave_;
    const bool use_m10 = UseM10TriMulSlcMpp();
    const int t_chunk = ComputeTriMulSlcChunk(T_, C_, M, use_m10);
    const bool chunked = (t_chunk < T_);
    const int alloc_t_ab = (temp_atbt && chunked) ? t_chunk : T_;
    const int alloc_t_y = (temp_save && chunked) ? t_chunk : T_;
    auto& y_ln = outputs[0];
    mx::array at_tmp = temp_atbt ? AllocTemp({alloc_t_ab * C_, N_, N_}, mx::bfloat16) : outputs[1];
    mx::array bt_tmp = temp_atbt ? AllocTemp({alloc_t_ab * C_, N_, N_}, mx::bfloat16) : outputs[2];
    mx::array yt_tmp = temp_save ? AllocTemp({alloc_t_y * C_, N_, N_}, mx::bfloat16) : outputs[3];
    mx::array stats_dummy = temp_save ? AllocTemp({4}, mx::float32) : outputs[0];

    mx::array& At = temp_atbt ? at_tmp : outputs[1];
    mx::array& Bt = temp_atbt ? bt_tmp : outputs[2];
    mx::array& Yt = temp_save ? yt_tmp : outputs[3];

    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool copied_any = false;
    mx::array normed_a = AlignInEncoder(enc, stream(), normed, false, temps, &copied_any);
    mx::array w_pg4_a = AlignInEncoder(enc, stream(), w_pg4, false, temps, &copied_any);
    mx::array b_pg4_a = has_b_pg4_ ? AlignInEncoder(enc, stream(), b_pg4, false, temps, &copied_any) : b_pg4;
    mx::array ln_scale_a = skip_y_ln_ ? ln_scale : AlignInEncoder(enc, stream(), ln_scale, true, temps, &copied_any);
    mx::array ln_offset_a = (has_ln_offset_ && !skip_y_ln_) ? AlignInEncoder(enc, stream(), ln_offset, true, temps, &copied_any) : ln_offset;
    if (copied_any) enc.barrier();

    for (int t0 = 0; t0 < T_; t0 += t_chunk) {
      const int bt = std::min(t_chunk, T_ - t0);
      const int btc = bt * C_;
      const int ab_off_t = (temp_atbt && chunked) ? 0 : t0;
      const int ab_off_c = ab_off_t * C_;
      const int y_off_t = (temp_save && chunked) ? 0 : t0;
      const int y_off_c = y_off_t * C_;

      // 1. Fused linear pg4 + mask + gate + transpose -> At, Bt (SLC-resident chunk).
      EncodeTriMulV2FwdLin(enc, stream(), normed_a, mask, w_pg4_a, b_pg4_a, At, Bt,
                           bt, M, C_in_, C_, mask_batched_, has_b_pg4_, t0, ab_off_t);
      enc.barrier();

      // 2. NAX batched GEMM -> Yt.
      if (incoming_) {
        EncodeTmV2Gemm(enc, stream(), Bt, At, Yt, btc, N_, /*ta=*/true, /*tb=*/false,
                       ab_off_c, ab_off_c, y_off_c);
      } else {
        EncodeTmV2Gemm(enc, stream(), At, Bt, Yt, btc, N_, /*ta=*/false, /*tb=*/true,
                       ab_off_c, ab_off_c, y_off_c);
      }

      // 3. Fused transpose [bt,C,M] -> [bt,M,C] + FP32 LayerNorm, stats-only when
      //    skip_y_ln_ && !nosave_, or skipped entirely when skip_y_ln_ && nosave_.
      if (!inline_nosave) {
        enc.barrier();
        mx::array& stats = temp_save ? stats_dummy : outputs[4];
        if (skip_y_ln_) {
          EncodeTriMulV2YtLnStats(enc, stream(), Yt, stats, bt, M, eps_, y_off_t, t0);
        } else {
          const std::string ln_name =
              "tm_v2_t2d_ln_fwd_c" + std::to_string(C_) +
              (m_vec4 ? "_v4_" : "_sc_") + (nosave_ ? "nosave" : "save");
          const TmV2LnParams lnp{bt, M, has_ln_offset_ ? 1 : 0, eps_, y_off_t, t0};
          SetPso(enc, GetTmV2Pso(stream(), ln_name));
          enc.set_input_array(Yt, 0);
          enc.set_input_array(ln_scale_a, 1);
          enc.set_input_array(ln_offset_a, 2);
          enc.set_output_array(y_ln, 3);
          enc.set_output_array(stats, 4);
          SetBytes(enc, &lnp, sizeof(lnp), 5);
          DispatchThreadgroups(enc, 1, gy_m, static_cast<unsigned long>(bt), 256, 1, 1);
        }
      }
      if ((temp_atbt || temp_save) && (t0 + t_chunk < T_)) {
        enc.barrier();
      }
    }
    (void)tz;
    (void)tc;

    if (temp_atbt) {
      temps.push_back(std::move(at_tmp));
      temps.push_back(std::move(bt_tmp));
    }
    if (temp_save) {
      temps.push_back(std::move(yt_tmp));
      temps.push_back(std::move(stats_dummy));
    }
    if (!temps.empty()) {
      RegisterTemps(enc, temps);
    }
  }

  const char* name() const override { return "TriMulV2Fwd"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const TriMulV2FwdPrimitive*>(&other);
    return o && T_ == o->T_ && N_ == o->N_ && C_in_ == o->C_in_ && C_ == o->C_ &&
           incoming_ == o->incoming_ && has_b_pg4_ == o->has_b_pg4_ &&
           has_ln_offset_ == o->has_ln_offset_ && eps_ == o->eps_ &&
           nosave_ == o->nosave_ && mask_batched_ == o->mask_batched_ &&
           skip_y_ln_ == o->skip_y_ln_ && skip_ln_stats_ == o->skip_ln_stats_;
  }

 private:
  int T_, N_, C_in_, C_;
  bool incoming_, has_b_pg4_, has_ln_offset_;
  float eps_;
  bool nosave_, mask_batched_, skip_y_ln_, skip_ln_stats_;
};

class TriMulV2RebuildABPrimitive : public ZeroCopyPrimitive {
 public:
  TriMulV2RebuildABPrimitive(mx::Stream s, int T, int N, int C_in, int C,
                             bool has_b_pg4, bool mask_batched)
      : ZeroCopyPrimitive(s),
        T_(T),
        N_(N),
        C_in_(C_in),
        C_(C),
        has_b_pg4_(has_b_pg4),
        mask_batched_(mask_batched) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    const auto& normed = inputs[0];
    const auto& mask = inputs[1];
    const auto& w_pg4 = inputs[2];
    const auto& b_pg4 = inputs[3];
    const int M = N_ * N_;

    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool copied_any = false;
    mx::array normed_a = AlignInEncoder(enc, stream(), normed, false, temps, &copied_any);
    mx::array w_pg4_a = AlignInEncoder(enc, stream(), w_pg4, false, temps, &copied_any);
    mx::array b_pg4_a = has_b_pg4_ ? AlignInEncoder(enc, stream(), b_pg4, false, temps, &copied_any) : b_pg4;
    if (copied_any) enc.barrier();

    EncodeTriMulV2FwdLin(enc, stream(), normed_a, mask, w_pg4_a, b_pg4_a,
                         outputs[0], outputs[1], T_, M, C_in_, C_,
                         mask_batched_, has_b_pg4_);
    if (!temps.empty()) {
      RegisterTemps(enc, temps);
    }
  }

  const char* name() const override { return "TriMulV2RebuildAB"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const TriMulV2RebuildABPrimitive*>(&other);
    return o && T_ == o->T_ && N_ == o->N_ && C_in_ == o->C_in_ && C_ == o->C_ &&
           has_b_pg4_ == o->has_b_pg4_ && mask_batched_ == o->mask_batched_;
  }

 private:
  int T_, N_, C_in_, C_;
  bool has_b_pg4_, mask_batched_;
};

class TriMulV2YtLnStatsPrimitive : public ZeroCopyPrimitive {
 public:
  TriMulV2YtLnStatsPrimitive(mx::Stream s, int T, int N, float eps)
      : ZeroCopyPrimitive(s), T_(T), N_(N), eps_(eps) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    const auto& yt = inputs[0];
    const int M = N_ * N_;
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool copied_any = false;
    mx::array yt_a = AlignInEncoder(enc, stream(), yt, false, temps, &copied_any);
    if (copied_any) enc.barrier();
    EncodeTriMulV2YtLnStats(enc, stream(), yt_a, outputs[0], T_, M, eps_);
    if (!temps.empty()) {
      RegisterTemps(enc, temps);
    }
  }

  const char* name() const override { return "TriMulV2YtLnStats"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const TriMulV2YtLnStatsPrimitive*>(&other);
    return o && T_ == o->T_ && N_ == o->N_ && eps_ == o->eps_;
  }

 private:
  int T_, N_;
  float eps_;
};

class TriMulV2BwdPrimitive : public ZeroCopyPrimitive {
 public:
  TriMulV2BwdPrimitive(mx::Stream s, int T, int N, int C_in, int C,
                       bool incoming, bool has_b_pg4, float eps, bool mask_batched,
                       bool input_is_dyt = false, bool has_add = false,
                       bool has_ln_stats = true)
      : ZeroCopyPrimitive(s),
        T_(T),
        N_(N),
        C_in_(C_in),
        C_(C),
        incoming_(incoming),
        has_b_pg4_(has_b_pg4),
        eps_(eps),
        mask_batched_(mask_batched),
        input_is_dyt_(input_is_dyt),
        has_add_(has_add),
        has_ln_stats_(has_ln_stats) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    const auto& dy_ln = inputs[0];
    const auto& normed = inputs[1];
    const auto& mask = inputs[2];
    const auto& w_pg4 = inputs[3];
    const auto& b_pg4 = inputs[4];
    const auto& At = inputs[5];
    const auto& Bt = inputs[6];
    const auto& Yt = inputs[7];
    const auto& ln_scale = inputs[8];
    const auto& ln_stats = inputs[9];
    const auto& d_from_gate = inputs[10];
    auto& d_normed = outputs[0];

    const int M = N_ * N_;
    const bool m_vec4 = ((M & 3) == 0);
    const unsigned long gy_m = static_cast<unsigned long>((M + 63) / 64);
    const unsigned long tz = static_cast<unsigned long>(T_);
    const int tc = T_ * C_;

    const bool use_m10 = UseM10TriMulSlcMpp();
    const int t_chunk = ComputeTriMulSlcChunk(T_, C_, M, use_m10);
    const bool chunked = (t_chunk < T_);
    const int alloc_t_tmp = chunked ? t_chunk : T_;
    mx::array dYt_tmp = input_is_dyt_ ? dy_ln : AllocTemp({alloc_t_tmp * C_, N_, N_}, mx::bfloat16);
    mx::array dAt = AllocTemp({alloc_t_tmp * C_, N_, N_}, mx::bfloat16);
    mx::array dBt = AllocTemp({alloc_t_tmp * C_, N_, N_}, mx::bfloat16);

    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool copied_any = false;
    mx::array dy_ln_a = AlignInEncoder(enc, stream(), dy_ln, false, temps, &copied_any);
    mx::array normed_a = AlignInEncoder(enc, stream(), normed, false, temps, &copied_any);
    mx::array w_pg4_a = AlignInEncoder(enc, stream(), w_pg4, false, temps, &copied_any);
    mx::array b_pg4_a = has_b_pg4_ ? AlignInEncoder(enc, stream(), b_pg4, false, temps, &copied_any) : b_pg4;
    mx::array At_a = AlignInEncoder(enc, stream(), At, false, temps, &copied_any);
    mx::array Bt_a = AlignInEncoder(enc, stream(), Bt, false, temps, &copied_any);
    mx::array Yt_a = input_is_dyt_ ? Yt : AlignInEncoder(enc, stream(), Yt, false, temps, &copied_any);
    mx::array ln_scale_a = input_is_dyt_ ? ln_scale : AlignInEncoder(enc, stream(), ln_scale, true, temps, &copied_any);
    mx::array ln_stats_a = (input_is_dyt_ || !has_ln_stats_) ? ln_stats : AlignInEncoder(enc, stream(), ln_stats, false, temps, &copied_any);
    mx::array d_from_gate_a = has_add_ ? AlignInEncoder(enc, stream(), d_from_gate, false, temps, &copied_any) : normed_a;
    if (copied_any) enc.barrier();

    mx::array& dYt = input_is_dyt_ ? dy_ln_a : dYt_tmp;
    const bool use_saved_a = !(C_in_ == 64 && C_ == 64 && M >= 131072);
    const bool use_bwd_v3 = UseTriMulBwdV3() && ((C_ & 63) == 0);
    const bool use_bwd_v4 = use_m10 && use_bwd_v3 && (C_in_ == 128) && (C_ == 128) && use_saved_a;
    const char* v3_sfx = ((M & 31) == 0) ? "am" : (m_vec4 ? "v4" : "sc");

    for (int t0 = 0; t0 < T_; t0 += t_chunk) {
      const int bt = std::min(t_chunk, T_ - t0);
      const int btc = bt * C_;
      const int dyt_off_c = input_is_dyt_ ? (t0 * C_) : 0;
      const int ab_off_c = t0 * C_;

      // 1. Fused LN backward (dX) + transpose [bt,M,C] -> [bt,C,M] (skipped if input is already dYt).
      if (!input_is_dyt_) {
        const std::string ln_bwd_name =
            "tm_v2_ln_bwd_t2d_c" + std::to_string(C_) + (m_vec4 ? "_v4" : "_sc") +
            (has_ln_stats_ ? "" : "_inl");
        const TmV2LnParams lnp{bt, M, 0, eps_, 0, t0};
        SetPso(enc, GetTmV2Pso(stream(), ln_bwd_name));
        enc.set_input_array(Yt_a, 0);
        enc.set_input_array(ln_scale_a, 1);
        enc.set_input_array(has_ln_stats_ ? ln_stats_a : ln_scale_a, 2);
        enc.set_input_array(dy_ln_a, 3);
        enc.set_output_array(dYt, 4);
        SetBytes(enc, &lnp, sizeof(lnp), 5);
        DispatchThreadgroups(enc, 1, gy_m, static_cast<unsigned long>(bt), 256, 1, 1);
        enc.barrier();
      }

      // 2 & 3. NAX batched GEMMs -> dAt, dBt (SLC-resident chunk; single trailing barrier).
      if (incoming_) {
        EncodeTmV2Gemm(enc, stream(), Bt_a, dYt, dAt, btc, N_, /*ta=*/false, /*tb=*/false,
                       ab_off_c, dyt_off_c, 0);
        EncodeTmV2Gemm(enc, stream(), At_a, dYt, dBt, btc, N_, /*ta=*/false, /*tb=*/true,
                       ab_off_c, dyt_off_c, 0);
      } else {
        EncodeTmV2Gemm(enc, stream(), dYt, Bt_a, dAt, btc, N_, /*ta=*/false, /*tb=*/false,
                       dyt_off_c, ab_off_c, 0);
        EncodeTmV2Gemm(enc, stream(), dYt, At_a, dBt, btc, N_, /*ta=*/true, /*tb=*/false,
                       dyt_off_c, ab_off_c, 0);
      }
      enc.barrier();

      // 4. Fused B7_lin algebraic recompute (g only!) + gate bwd via saved At/Bt + w_pg4^T -> d_normed (+ optional d_from_gate).
      if (use_bwd_v3) {
        const std::string bwd_lin_name = use_bwd_v4
            ? (std::string("tm_v4_bwd_lin_128_128_") + v3_sfx)
            : ("tm_v3_bwd_lin_" + std::to_string(C_in_) + "_" + std::to_string(C_) +
               "_" + v3_sfx + (use_saved_a ? "" : "_recomp"));
        const TmV3BwdLinParams lp{
            bt, M, C_in_, C_, mask_batched_ ? 1 : 0, has_b_pg4_ ? 1 : 0, has_add_ ? 1 : 0, t0};
        const unsigned long gy_m32 = static_cast<unsigned long>((M + 31) / 32);
        const unsigned long tg_threads = (C_in_ == 128) ? 128ul : 64ul;
        SetPso(enc, GetTmV2Pso(stream(), bwd_lin_name));
        enc.set_input_array(normed_a, 0);
        enc.set_input_array(mask, 1);
        enc.set_input_array(w_pg4_a, 2);
        enc.set_input_array(b_pg4_a, 3);
        enc.set_input_array(dAt, 4);
        enc.set_input_array(dBt, 5);
        enc.set_input_array(At_a, 6);
        enc.set_input_array(Bt_a, 7);
        enc.set_input_array(d_from_gate_a, 8);
        enc.set_output_array(d_normed, 9);
        SetBytes(enc, &lp, sizeof(lp), 10);
        DispatchThreadgroups(enc, 1, gy_m32, static_cast<unsigned long>(bt), tg_threads, 1, 1);
      } else {
        const std::string bwd_lin_name =
            "tm_v2_bwd_lin_" + std::to_string(C_in_) + "_" + std::to_string(C_) +
            "_" + TmV2LinSuffix(M) + (use_saved_a ? "" : "_recomp");
        const TmV2LinParams lp{bt, M, C_in_, C_, mask_batched_ ? 1 : 0, has_b_pg4_ ? 1 : 0, t0, 0};
        SetPso(enc, GetTmV2Pso(stream(), bwd_lin_name));
        enc.set_input_array(normed_a, 0);
        enc.set_input_array(mask, 1);
        enc.set_input_array(w_pg4_a, 2);
        enc.set_input_array(b_pg4_a, 3);
        enc.set_input_array(dAt, 4);
        enc.set_input_array(dBt, 5);
        enc.set_input_array(At_a, 6);
        enc.set_input_array(Bt_a, 7);
        enc.set_output_array(d_normed, 8);
        SetBytes(enc, &lp, sizeof(lp), 9);
        DispatchThreadgroups(enc, 1, gy_m, static_cast<unsigned long>(bt), 256, 1, 1);
      }
      if (t0 + t_chunk < T_) {
        enc.barrier();
      }
    }
    if (!use_bwd_v3 && has_add_) {
      enc.barrier();
      const uint64_t count = static_cast<uint64_t>(d_normed.size());
      if (count > 0) {
        SetPso(enc, GetTmV2Pso(stream(), "tm_v3_add_bf16_inplace"));
        enc.set_output_array(d_normed, 0);
        enc.set_input_array(d_from_gate_a, 1);
        DispatchChunkedElem1D(enc, count);
      }
    }
    (void)tz;
    (void)tc;

    if (!input_is_dyt_) {
      temps.push_back(std::move(dYt_tmp));
    }
    temps.push_back(std::move(dAt));
    temps.push_back(std::move(dBt));
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TriMulV2Bwd"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const TriMulV2BwdPrimitive*>(&other);
    return o && T_ == o->T_ && N_ == o->N_ && C_in_ == o->C_in_ && C_ == o->C_ &&
           incoming_ == o->incoming_ && has_b_pg4_ == o->has_b_pg4_ &&
           eps_ == o->eps_ && mask_batched_ == o->mask_batched_ &&
           input_is_dyt_ == o->input_is_dyt_ && has_add_ == o->has_add_ &&
           has_ln_stats_ == o->has_ln_stats_;
  }

 private:
  int T_, N_, C_in_, C_;
  bool incoming_, has_b_pg4_;
  float eps_;
  bool mask_batched_, input_is_dyt_, has_add_, has_ln_stats_;
};

}  // namespace

bool TriMulV2Available() { return Metal4NaxAvailable(); }

std::vector<mlx::core::array> TriMulV2Forward(
    const std::vector<mlx::core::array>& xs,
    bool incoming,
    bool has_b_pg4,
    bool has_ln_offset,
    float eps,
    bool nosave) {
  if (xs.size() < 6) {
    throw std::invalid_argument("TriMulV2Forward: expected 6 inputs");
  }
  mx::array normed = AsContigBf16(xs[0]);
  mx::array mask = AsContigBf16(xs[1]);
  mx::array w_pg4 = AsContigBf16(xs[2]);
  mx::array b_pg4 = has_b_pg4 ? AsContigBf16(xs[3]) : w_pg4;
  mx::array ln_scale = AsContigF32(xs[4]);
  mx::array ln_offset = has_ln_offset ? AsContigF32(xs[5]) : mx::zeros({4}, mx::float32);

  const bool batched_4d = (normed.ndim() == 4);
  if (!batched_4d && normed.ndim() != 3) {
    throw std::invalid_argument(
        "TriMulV2Forward: normed must be 3D [N, N, C_in] or 4D [T, N, N, C_in]");
  }
  const int T = batched_4d ? normed.shape(0) : 1;
  const int N = batched_4d ? normed.shape(1) : normed.shape(0);
  if (normed.shape(batched_4d ? 2 : 1) != N) {
    throw std::invalid_argument("TriMulV2Forward: normed spatial dims must be square");
  }
  const int C_in = batched_4d ? normed.shape(3) : normed.shape(2);
  if (w_pg4.ndim() != 2 || w_pg4.shape(0) != C_in || (w_pg4.shape(1) % 4) != 0) {
    throw std::invalid_argument("TriMulV2Forward: w_pg4 must have shape [C_in, 4*C]");
  }
  const int C = w_pg4.shape(1) / 4;
  if (C != 64 && C != 128) {
    throw std::invalid_argument("TriMulV2Forward: supports only C in {64, 128}");
  }
  const int M = N * N;
  if (has_b_pg4 && b_pg4.size() != static_cast<size_t>(4 * C)) {
    throw std::invalid_argument("TriMulV2Forward: b_pg4 must have 4*C elements");
  }
  if (ln_scale.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("TriMulV2Forward: ln_scale must have C elements");
  }
  if (has_ln_offset && ln_offset.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("TriMulV2Forward: ln_offset must have C elements");
  }

  mx::Shape y_shape = batched_4d ? mx::Shape{T, N, N, C} : mx::Shape{N, N, C};
  mx::Shape st_shape = batched_4d ? mx::Shape{T, N, N, 2} : mx::Shape{N, N, 2};
  if (T == 0 || M == 0 || C_in == 0) {
    if (nosave) return {mx::zeros(y_shape, mx::bfloat16)};
    return {mx::zeros(y_shape, mx::bfloat16),
            mx::zeros({T * C, N, N}, mx::bfloat16),
            mx::zeros({T * C, N, N}, mx::bfloat16),
            mx::zeros({T * C, N, N}, mx::bfloat16),
            mx::zeros(st_shape, mx::float32)};
  }

  mx::array mask_2d = NormalizeBatchedMask(mask, T, M);
  const bool nax_ok = UseTriMulV2() && (N >= 64) && (C_in == 64 || C_in == 128);
  if (!nax_ok) {
    mx::array pg = mx::reshape(
        mx::matmul(mx::reshape(normed, {T * M, C_in}), w_pg4),
        batched_4d ? mx::Shape{T, N, N, 4 * C} : mx::Shape{N, N, 4 * C});
    mx::array b_eff = has_b_pg4 ? mx::reshape(b_pg4, {4 * C})
                                : mx::zeros({4 * C}, mx::bfloat16);
    mx::array of_eff = has_ln_offset ? mx::reshape(ln_offset, {C})
                                     : mx::zeros({C}, mx::float32);
    auto out = TriMulPg4LnForward(
        {pg, b_eff, mask_2d, mx::reshape(ln_scale, {C}), of_eff,
         mx::array({eps}, mx::float32)},
        incoming);
    if (nosave) return {out[0]};
    return out;
  }

  const bool mask_batched = (mask_2d.shape(0) > 1);
  // Runtime byte alignment for vectorized loads is enforced inside eval_gpu via AlignInEncoder.

  std::vector<mx::Shape> out_shapes = nosave
      ? std::vector<mx::Shape>{y_shape}
      : std::vector<mx::Shape>{y_shape, {T * C, N, N}, {T * C, N, N}, {T * C, N, N}, st_shape};
  std::vector<mx::Dtype> out_dtypes = nosave
      ? std::vector<mx::Dtype>{mx::bfloat16}
      : std::vector<mx::Dtype>{mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::float32};

  return mx::array::make_arrays(
      std::move(out_shapes),
      std::move(out_dtypes),
      std::make_shared<TriMulV2FwdPrimitive>(
          mx::default_stream(mx::Device::gpu),
          T, N, C_in, C, incoming, has_b_pg4, has_ln_offset, eps, nosave, mask_batched),
      {normed, mask_2d, w_pg4, b_pg4, ln_scale, ln_offset});
}

std::vector<mlx::core::array> TriMulV2Backward(
    const std::vector<mlx::core::array>& xs,
    bool incoming,
    bool has_b_pg4,
    float eps) {
  if (xs.size() < 10) {
    throw std::invalid_argument("TriMulV2Backward: expected 10 inputs");
  }
  mx::array dy_ln = AsContigBf16(xs[0]);
  mx::array normed = AsContigBf16(xs[1]);
  mx::array mask = AsContigBf16(xs[2]);
  mx::array w_pg4 = AsContigBf16(xs[3]);
  mx::array b_pg4 = has_b_pg4 ? AsContigBf16(xs[4]) : w_pg4;
  mx::array At_in = AsContigBf16(xs[5]);
  mx::array Bt_in = AsContigBf16(xs[6]);
  mx::array Yt_in = AsContigBf16(xs[7]);
  mx::array ln_scale = AsContigF32(xs[8]);
  mx::array ln_stats = AsContigF32(xs[9]);

  const bool batched_4d = (normed.ndim() == 4);
  if (!batched_4d && normed.ndim() != 3) {
    throw std::invalid_argument(
        "TriMulV2Backward: normed must be 3D [N, N, C_in] or 4D [T, N, N, C_in]");
  }
  const int T = batched_4d ? normed.shape(0) : 1;
  const int N = batched_4d ? normed.shape(1) : normed.shape(0);
  if (normed.shape(batched_4d ? 2 : 1) != N) {
    throw std::invalid_argument("TriMulV2Backward: normed spatial dims must be square");
  }
  const int C_in = batched_4d ? normed.shape(3) : normed.shape(2);
  if (w_pg4.ndim() != 2 || w_pg4.shape(0) != C_in || (w_pg4.shape(1) % 4) != 0) {
    throw std::invalid_argument("TriMulV2Backward: w_pg4 must have shape [C_in, 4*C]");
  }
  const int C = w_pg4.shape(1) / 4;
  if (C != 64 && C != 128) {
    throw std::invalid_argument("TriMulV2Backward: supports only C in {64, 128}");
  }
  const int M = N * N;
  mx::Shape normed_shape = normed.shape();
  if (T == 0 || M == 0 || C_in == 0) {
    return {mx::zeros(normed_shape, mx::bfloat16)};
  }
  const size_t tcm = static_cast<size_t>(T) * static_cast<size_t>(C) * static_cast<size_t>(M);
  if (dy_ln.size() != tcm || At_in.size() != tcm || Bt_in.size() != tcm || Yt_in.size() != tcm) {
    throw std::invalid_argument("TriMulV2Backward: dy_ln/at/bt/yt element count mismatch");
  }
  if (has_b_pg4 && b_pg4.size() != static_cast<size_t>(4 * C)) {
    throw std::invalid_argument("TriMulV2Backward: b_pg4 must have 4*C elements");
  }
  if (ln_scale.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("TriMulV2Backward: ln_scale must have C elements");
  }
  if (ln_stats.size() != static_cast<size_t>(T) * static_cast<size_t>(M) * 2) {
    throw std::invalid_argument("TriMulV2Backward: ln_stats must have T*N*N*2 elements");
  }

  mx::array mask_2d = NormalizeBatchedMask(mask, T, M);
  mx::array At = mx::reshape(At_in, {T * C, N, N});
  mx::array Bt = mx::reshape(Bt_in, {T * C, N, N});
  mx::array Yt = mx::reshape(Yt_in, {T * C, N, N});

  const bool nax_ok = UseTriMulV2() && (N >= 64) && (C_in == 64 || C_in == 128);
  if (!nax_ok) {
    mx::array pg = mx::reshape(
        mx::matmul(mx::reshape(normed, {T * M, C_in}), w_pg4),
        batched_4d ? mx::Shape{T, N, N, 4 * C} : mx::Shape{N, N, 4 * C});
    mx::array b_eff = has_b_pg4 ? mx::reshape(b_pg4, {4 * C})
                                : mx::zeros({4 * C}, mx::bfloat16);
    auto dpg = TriMulPg4LnBackward(
        {pg, b_eff, mask_2d, At, Bt, Yt, ln_stats, mx::reshape(ln_scale, {C}), dy_ln},
        incoming)[0];
    mx::array d_normed = mx::reshape(
        mx::matmul(mx::reshape(dpg, {T * M, 4 * C}), mx::transpose(w_pg4, {1, 0})),
        normed_shape);
    return {mx::astype(d_normed, mx::bfloat16)};
  }

  const bool mask_batched = (mask_2d.shape(0) > 1);
  // Runtime byte alignment for vectorized loads is enforced inside eval_gpu via AlignInEncoder.

  return mx::array::make_arrays(
      {normed_shape},
      {mx::bfloat16},
      std::make_shared<TriMulV2BwdPrimitive>(
          mx::default_stream(mx::Device::gpu),
          T, N, C_in, C, incoming, has_b_pg4, eps, mask_batched,
          /*input_is_dyt=*/false, /*has_add=*/false, /*has_ln_stats=*/true),
      {dy_ln, normed, mask_2d, w_pg4, b_pg4, At, Bt, Yt, ln_scale, ln_stats, normed});
}

std::vector<mlx::core::array> TriMulV2ForwardV3(
    const std::vector<mlx::core::array>& xs,
    bool incoming,
    bool has_b_pg4,
    bool has_ln_offset,
    float eps,
    bool nosave,
    bool skip_y_ln) {
  if (!skip_y_ln) {
    return TriMulV2Forward(xs, incoming, has_b_pg4, has_ln_offset, eps, nosave);
  }
  if (xs.size() < 6) {
    throw std::invalid_argument("TriMulV2ForwardV3: expected 6 inputs");
  }
  mx::array normed = AsContigBf16(xs[0]);
  mx::array mask = AsContigBf16(xs[1]);
  mx::array w_pg4 = AsContigBf16(xs[2]);
  mx::array b_pg4 = has_b_pg4 ? AsContigBf16(xs[3]) : w_pg4;
  mx::array ln_scale = AsContigF32(xs[4]);
  mx::array ln_offset = has_ln_offset ? AsContigF32(xs[5]) : mx::zeros({4}, mx::float32);

  const bool batched_4d = (normed.ndim() == 4);
  if (!batched_4d && normed.ndim() != 3) {
    throw std::invalid_argument(
        "TriMulV2ForwardV3: normed must be 3D [N, N, C_in] or 4D [T, N, N, C_in]");
  }
  const int T = batched_4d ? normed.shape(0) : 1;
  const int N = batched_4d ? normed.shape(1) : normed.shape(0);
  if (normed.shape(batched_4d ? 2 : 1) != N) {
    throw std::invalid_argument("TriMulV2ForwardV3: normed spatial dims must be square");
  }
  const int C_in = batched_4d ? normed.shape(3) : normed.shape(2);
  if (w_pg4.ndim() != 2 || w_pg4.shape(0) != C_in || (w_pg4.shape(1) % 4) != 0) {
    throw std::invalid_argument("TriMulV2ForwardV3: w_pg4 must have shape [C_in, 4*C]");
  }
  const int C = w_pg4.shape(1) / 4;
  if (C != 64 && C != 128) {
    throw std::invalid_argument("TriMulV2ForwardV3: supports only C in {64, 128}");
  }
  const int M = N * N;
  if (has_b_pg4 && b_pg4.size() != static_cast<size_t>(4 * C)) {
    throw std::invalid_argument("TriMulV2ForwardV3: b_pg4 must have 4*C elements");
  }
  if (ln_scale.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("TriMulV2ForwardV3: ln_scale must have C elements");
  }
  if (has_ln_offset && ln_offset.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("TriMulV2ForwardV3: ln_offset must have C elements");
  }

  mx::Shape st_shape = batched_4d ? mx::Shape{T, N, N, 2} : mx::Shape{N, N, 2};
  if (T == 0 || M == 0 || C_in == 0) {
    if (nosave) {
      return {mx::zeros({4}, mx::bfloat16),
              mx::zeros({4}, mx::bfloat16),
              mx::zeros({4}, mx::bfloat16),
              mx::zeros({T * C, N, N}, mx::bfloat16),
              mx::zeros({0}, mx::float32)};
    }
    return {mx::zeros({4}, mx::bfloat16),
            mx::zeros({T * C, N, N}, mx::bfloat16),
            mx::zeros({T * C, N, N}, mx::bfloat16),
            mx::zeros({T * C, N, N}, mx::bfloat16),
            mx::zeros(st_shape, mx::float32)};
  }

  const bool nax_ok =
      UseTriMulV2() && (N >= 64) && (C_in == 64 || C_in == 128) && (C == 128);
  if (!nax_ok) {
    return TriMulV2Forward(xs, incoming, has_b_pg4, has_ln_offset, eps,
                           /*nosave=*/false);
  }

  mx::array mask_2d = NormalizeBatchedMask(mask, T, M);
  const bool mask_batched = (mask_2d.shape(0) > 1);
  if (nosave) {
    // 1-pass inline-stats path: suppress tm_v2_yt_ln_stats_c128 and return
    // {dummy, dummy, dummy, Yt, empty_f32_stats}; OutPostFwdEx computes
    // (mean, rstd) inline in TG SRAM with zero extra Yt DRAM read.
    auto outs = mx::array::make_arrays(
        {{4}, {4}, {4}, {T * C, N, N}},
        {mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16},
        std::make_shared<TriMulV2FwdPrimitive>(
            mx::default_stream(mx::Device::gpu),
            T, N, C_in, C, incoming, has_b_pg4, has_ln_offset, eps,
            /*nosave=*/true, mask_batched, /*skip_y_ln=*/true),
        {normed, mask_2d, w_pg4, b_pg4, ln_scale, ln_offset});
    return {outs[0], outs[1], outs[2], outs[3], mx::zeros({0}, mx::float32)};
  }
  return mx::array::make_arrays(
      {{4}, {T * C, N, N}, {T * C, N, N}, {T * C, N, N}, st_shape},
      {mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::float32},
      std::make_shared<TriMulV2FwdPrimitive>(
          mx::default_stream(mx::Device::gpu),
          T, N, C_in, C, incoming, has_b_pg4, has_ln_offset, eps,
          /*nosave=*/false, mask_batched, /*skip_y_ln=*/true),
      {normed, mask_2d, w_pg4, b_pg4, ln_scale, ln_offset});
}

bool TriMulV3StaticAvailable() { return Metal4NaxAvailable(); }

std::vector<mlx::core::array> TriMulV2ForwardV3ZeroStats(
    const std::vector<mlx::core::array>& xs,
    bool incoming,
    bool has_b_pg4,
    bool has_ln_offset,
    float eps,
    bool nosave) {
  if (nosave) {
    return TriMulV2ForwardV3(xs, incoming, has_b_pg4, has_ln_offset, eps,
                             /*nosave=*/true, /*skip_y_ln=*/true);
  }
  if (xs.size() < 6) {
    throw std::invalid_argument("TriMulV2ForwardV3ZeroStats: expected 6 inputs");
  }
  mx::array normed = AsContigBf16(xs[0]);
  mx::array mask = AsContigBf16(xs[1]);
  mx::array w_pg4 = AsContigBf16(xs[2]);
  mx::array b_pg4 = has_b_pg4 ? AsContigBf16(xs[3]) : w_pg4;
  mx::array ln_scale = AsContigF32(xs[4]);
  mx::array ln_offset = has_ln_offset ? AsContigF32(xs[5]) : mx::zeros({4}, mx::float32);

  const bool batched_4d = (normed.ndim() == 4);
  if (!batched_4d && normed.ndim() != 3) {
    throw std::invalid_argument(
        "TriMulV2ForwardV3ZeroStats: normed must be 3D or 4D");
  }
  const int T = batched_4d ? normed.shape(0) : 1;
  const int N = batched_4d ? normed.shape(1) : normed.shape(0);
  if (normed.shape(batched_4d ? 2 : 1) != N) {
    throw std::invalid_argument("TriMulV2ForwardV3ZeroStats: normed spatial dims must be square");
  }
  const int C_in = batched_4d ? normed.shape(3) : normed.shape(2);
  if (w_pg4.ndim() != 2 || w_pg4.shape(0) != C_in || (w_pg4.shape(1) % 4) != 0) {
    throw std::invalid_argument("TriMulV2ForwardV3ZeroStats: w_pg4 must have shape [C_in, 4*C]");
  }
  const int C = w_pg4.shape(1) / 4;
  if (C != 64 && C != 128) {
    throw std::invalid_argument("TriMulV2ForwardV3ZeroStats: supports only C in {64, 128}");
  }
  const int M = N * N;
  if (has_b_pg4 && b_pg4.size() != static_cast<size_t>(4 * C)) {
    throw std::invalid_argument("TriMulV2ForwardV3ZeroStats: b_pg4 must have 4*C elements");
  }
  if (ln_scale.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("TriMulV2ForwardV3ZeroStats: ln_scale must have C elements");
  }
  if (has_ln_offset && ln_offset.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("TriMulV2ForwardV3ZeroStats: ln_offset must have C elements");
  }
  if (T == 0 || M == 0 || C_in == 0) {
    return {mx::zeros({4}, mx::bfloat16),
            mx::zeros({T * C, N, N}, mx::bfloat16),
            mx::zeros({T * C, N, N}, mx::bfloat16),
            mx::zeros({T * C, N, N}, mx::bfloat16),
            mx::zeros({0}, mx::float32)};
  }
  const bool nax_ok =
      UseTriMulV2() && (N >= 64) && (C_in == 64 || C_in == 128) && (C == 128);
  if (!nax_ok) {
    return TriMulV2Forward(xs, incoming, has_b_pg4, has_ln_offset, eps,
                           /*nosave=*/false);
  }
  mx::array mask_2d = NormalizeBatchedMask(mask, T, M);
  const bool mask_batched = (mask_2d.shape(0) > 1);
  auto outs = mx::array::make_arrays(
      {{4}, {T * C, N, N}, {T * C, N, N}, {T * C, N, N}},
      {mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16},
      std::make_shared<TriMulV2FwdPrimitive>(
          mx::default_stream(mx::Device::gpu),
          T, N, C_in, C, incoming, has_b_pg4, has_ln_offset, eps,
          /*nosave=*/false, mask_batched, /*skip_y_ln=*/true,
          /*skip_ln_stats=*/true),
      {normed, mask_2d, w_pg4, b_pg4, ln_scale, ln_offset});
  return {outs[0], outs[1], outs[2], outs[3], mx::zeros({0}, mx::float32)};
}

std::vector<mlx::core::array> TriMulV2RebuildAB(
    const std::vector<mlx::core::array>& inputs,
    bool /*incoming*/,
    bool has_b_pg4) {
  const size_t min_inputs = has_b_pg4 ? 4u : 3u;
  if (inputs.size() < min_inputs) {
    throw std::invalid_argument(
        "TriMulV2RebuildAB: expected {normed, mask, w_pg4[, b_pg4]}");
  }
  mx::array normed = AsContigBf16(inputs[0]);
  mx::array mask = AsContigBf16(inputs[1]);
  mx::array w_pg4 = AsContigBf16(inputs[2]);
  // Reuse w_pg4 as never-dereferenced dummy when !has_b_pg4 (zero mx::zeros({4})).
  mx::array b_pg4 = has_b_pg4 ? AsContigBf16(inputs[3]) : w_pg4;

  const bool batched_4d = (normed.ndim() == 4);
  if (!batched_4d && normed.ndim() != 3) {
    throw std::invalid_argument(
        "TriMulV2RebuildAB: normed must be 3D [N, N, C_in] or 4D [T, N, N, C_in]");
  }
  const int T = batched_4d ? normed.shape(0) : 1;
  const int N = batched_4d ? normed.shape(1) : normed.shape(0);
  if (normed.shape(batched_4d ? 2 : 1) != N) {
    throw std::invalid_argument("TriMulV2RebuildAB: normed spatial dims must be square");
  }
  const int C_in = batched_4d ? normed.shape(3) : normed.shape(2);
  if (w_pg4.ndim() != 2 || w_pg4.shape(0) != C_in || (w_pg4.shape(1) % 4) != 0) {
    throw std::invalid_argument("TriMulV2RebuildAB: w_pg4 must have shape [C_in, 4*C]");
  }
  const int C = w_pg4.shape(1) / 4;
  if (C != 64 && C != 128) {
    throw std::invalid_argument("TriMulV2RebuildAB: supports only C in {64, 128}");
  }
  if (has_b_pg4 && b_pg4.size() != static_cast<size_t>(4 * C)) {
    throw std::invalid_argument("TriMulV2RebuildAB: b_pg4 must have 4*C elements");
  }
  const int M = N * N;
  if (T == 0 || M == 0 || C_in == 0) {
    return {mx::zeros({T * C, N, N}, mx::bfloat16),
            mx::zeros({T * C, N, N}, mx::bfloat16)};
  }

  mx::array mask_2d = NormalizeBatchedMask(mask, T, M);
  const bool nax_ok = UseTriMulV2() && (N >= 64) && (C_in == 64 || C_in == 128);
  if (!nax_ok) {
    mx::array pg = mx::matmul(mx::reshape(normed, {T * M, C_in}), w_pg4);
    if (has_b_pg4) {
      pg = mx::astype(pg, mx::float32) + mx::reshape(mx::astype(b_pg4, mx::float32), {1, 4 * C});
    } else {
      pg = mx::astype(pg, mx::float32);
    }
    pg = mx::reshape(pg, {T, M, 4 * C});
    mx::array pl = mx::slice(pg, {0, 0, 0}, {T, M, C});
    mx::array pr = mx::slice(pg, {0, 0, C}, {T, M, 2 * C});
    mx::array gl = mx::slice(pg, {0, 0, 2 * C}, {T, M, 3 * C});
    mx::array gr = mx::slice(pg, {0, 0, 3 * C}, {T, M, 4 * C});
    mx::array mm = mx::reshape(mx::astype(mask_2d, mx::float32), {mask_2d.shape(0), M, 1});
    mx::array a = mx::astype(mm * pl * mx::sigmoid(gl), mx::bfloat16);
    mx::array b = mx::astype(mm * pr * mx::sigmoid(gr), mx::bfloat16);
    mx::array At = mx::reshape(mx::transpose(a, {0, 2, 1}), {T * C, N, N});
    mx::array Bt = mx::reshape(mx::transpose(b, {0, 2, 1}), {T * C, N, N});
    return {At, Bt};
  }

  const bool mask_batched = (mask_2d.shape(0) > 1);
  return mx::array::make_arrays(
      {{T * C, N, N}, {T * C, N, N}},
      {mx::bfloat16, mx::bfloat16},
      std::make_shared<TriMulV2RebuildABPrimitive>(
          mx::default_stream(mx::Device::gpu),
          T, N, C_in, C, has_b_pg4, mask_batched),
      {normed, mask_2d, w_pg4, b_pg4});
}

mlx::core::array TriMulV2YtLnStats(
    const mlx::core::array& yt_in,
    int T,
    int N,
    bool batched_4d,
    float eps) {
  if (T < 0 || N < 0) {
    throw std::invalid_argument("TriMulV2YtLnStats: T and N must be non-negative");
  }
  if (!batched_4d && T != 1) {
    throw std::invalid_argument(
        "TriMulV2YtLnStats: T must be 1 when batched_4d is false");
  }
  mx::Shape st_shape = batched_4d ? mx::Shape{T, N, N, 2} : mx::Shape{N, N, 2};
  if (T == 0 || N == 0) {
    return mx::zeros(st_shape, mx::float32);
  }
  mx::array yt = AsContigBf16(yt_in);
  const int M = N * N;
  const size_t tm = static_cast<size_t>(T) * static_cast<size_t>(M);
  if (yt.size() == 0 || (yt.size() % tm) != 0) {
    throw std::invalid_argument("TriMulV2YtLnStats: yt size must be a positive multiple of T*N*N");
  }
  const int C = static_cast<int>(yt.size() / tm);
  if (C == 128 && N >= 64 && UseTriMulV2()) {
    return mx::array::make_arrays(
        {st_shape},
        {mx::float32},
        std::make_shared<TriMulV2YtLnStatsPrimitive>(
            mx::default_stream(mx::Device::gpu), T, N, eps),
        {yt})[0];
  }
  mx::array y = mx::transpose(mx::reshape(mx::astype(yt, mx::float32), {T, C, M}), {0, 2, 1});
  mx::array mean = mx::mean(y, /*axis=*/-1, /*keepdims=*/true);
  mx::array diff = y - mean;
  mx::array var = mx::mean(diff * diff, /*axis=*/-1, /*keepdims=*/true);
  mx::array rstd = mx::rsqrt(var + mx::array(eps, mx::float32));
  mx::array st = mx::concatenate({mean, rstd}, /*axis=*/-1);
  return mx::reshape(st, st_shape);
}

bool M8TriMulPostV3Available() { return Metal4NaxAvailable(); }

mlx::core::array RunTriMulV2BackwardV3FusedAdd(
    const std::vector<mlx::core::array>& inputs,
    const mlx::core::array& d_from_gate,
    bool incoming,
    bool has_b_pg4,
    float eps,
    bool input_is_dyt) {
  if (inputs.size() < 10) {
    throw std::invalid_argument("RunTriMulV2BackwardV3FusedAdd: expected 10 inputs");
  }
  mx::array dy_or_dyt = AsContigBf16(inputs[0]);
  mx::array normed = AsContigBf16(inputs[1]);
  mx::array mask = AsContigBf16(inputs[2]);
  mx::array w_pg4 = AsContigBf16(inputs[3]);
  mx::array b_pg4 = has_b_pg4 ? AsContigBf16(inputs[4]) : w_pg4;
  mx::array At_in = AsContigBf16(inputs[5]);
  mx::array Bt_in = AsContigBf16(inputs[6]);

  const bool batched_4d = (normed.ndim() == 4);
  if (!batched_4d && normed.ndim() != 3) {
    throw std::invalid_argument(
        "RunTriMulV2BackwardV3FusedAdd: normed must be 3D [N, N, C_in] or 4D [T, N, N, C_in]");
  }
  const int T = batched_4d ? normed.shape(0) : 1;
  const int N = batched_4d ? normed.shape(1) : normed.shape(0);
  if (normed.shape(batched_4d ? 2 : 1) != N) {
    throw std::invalid_argument("RunTriMulV2BackwardV3FusedAdd: normed spatial dims must be square");
  }
  const int C_in = batched_4d ? normed.shape(3) : normed.shape(2);
  if (w_pg4.ndim() != 2 || w_pg4.shape(0) != C_in || (w_pg4.shape(1) % 4) != 0) {
    throw std::invalid_argument("RunTriMulV2BackwardV3FusedAdd: w_pg4 must have shape [C_in, 4*C]");
  }
  const int C = w_pg4.shape(1) / 4;
  if (C != 64 && C != 128) {
    throw std::invalid_argument("RunTriMulV2BackwardV3FusedAdd: supports only C in {64, 128}");
  }
  const int M = N * N;
  mx::Shape normed_shape = normed.shape();
  const bool has_add = (d_from_gate.size() > 0);
  mx::array d_fg = has_add ? AsContigBf16(d_from_gate) : normed;
  if (has_add && d_fg.size() != normed.size()) {
    throw std::invalid_argument("RunTriMulV2BackwardV3FusedAdd: d_from_gate size mismatch");
  }
  if (T == 0 || M == 0 || C_in == 0) {
    return has_add ? mx::reshape(d_fg, normed_shape) : mx::zeros(normed_shape, mx::bfloat16);
  }
  const size_t tcm = static_cast<size_t>(T) * static_cast<size_t>(C) * static_cast<size_t>(M);
  if (dy_or_dyt.size() != tcm || At_in.size() != tcm || Bt_in.size() != tcm) {
    throw std::invalid_argument("RunTriMulV2BackwardV3FusedAdd: dy/at/bt element count mismatch");
  }
  if (has_b_pg4 && b_pg4.size() != static_cast<size_t>(4 * C)) {
    throw std::invalid_argument("RunTriMulV2BackwardV3FusedAdd: b_pg4 must have 4*C elements");
  }

  const bool has_ln_stats = (inputs[9].size() > 0);
  if (input_is_dyt) {
    if (dy_or_dyt.ndim() != 3 || dy_or_dyt.shape(0) != T * C ||
        dy_or_dyt.shape(1) != N || dy_or_dyt.shape(2) != N) {
      throw std::invalid_argument(
          "RunTriMulV2BackwardV3FusedAdd: input_is_dyt=true requires dYt shape [T*C, N, N]");
    }
  } else {
    const mx::Shape expected_dy =
        batched_4d ? mx::Shape{T, N, N, C} : mx::Shape{N, N, C};
    if (dy_or_dyt.shape() != expected_dy) {
      throw std::invalid_argument(
          "RunTriMulV2BackwardV3FusedAdd: input_is_dyt=false requires dy_ln shape matching [..., N, N, C]");
    }
  }

  mx::array Yt_in = input_is_dyt ? dy_or_dyt : AsContigBf16(inputs[7]);
  mx::array ln_scale = input_is_dyt ? mx::zeros({4}, mx::float32) : AsContigF32(inputs[8]);
  mx::array ln_stats = (!input_is_dyt && has_ln_stats) ? AsContigF32(inputs[9]) : mx::zeros({4}, mx::float32);
  if (!input_is_dyt) {
    if (Yt_in.size() != tcm) {
      throw std::invalid_argument("RunTriMulV2BackwardV3FusedAdd: yt element count mismatch");
    }
    if (ln_scale.size() != static_cast<size_t>(C)) {
      throw std::invalid_argument("RunTriMulV2BackwardV3FusedAdd: ln_scale must have C elements");
    }
    if (has_ln_stats && ln_stats.size() != static_cast<size_t>(T) * static_cast<size_t>(M) * 2) {
      throw std::invalid_argument("RunTriMulV2BackwardV3FusedAdd: ln_stats must have T*N*N*2 elements");
    }
  }

  mx::array mask_2d = NormalizeBatchedMask(mask, T, M);
  mx::array At = mx::reshape(At_in, {T * C, N, N});
  mx::array Bt = mx::reshape(Bt_in, {T * C, N, N});
  mx::array Yt = mx::reshape(Yt_in, {T * C, N, N});
  mx::array dy_arg = input_is_dyt ? mx::reshape(dy_or_dyt, {T * C, N, N}) : dy_or_dyt;

  const bool nax_ok = UseTriMulV2() && (N >= 64) && (C_in == 64 || C_in == 128);
  if (!nax_ok) {
    mx::array dy_ln = dy_or_dyt;
    mx::array st_eff = ln_stats;
    if (input_is_dyt) {
      mx::array bias_fb =
          has_b_pg4 ? mx::reshape(b_pg4, {4 * C}) : mx::zeros({4 * C}, mx::bfloat16);
      if (has_b_pg4 && (bias_fb.offset() & 7) != 0) {
        bias_fb = mx::copy(bias_fb);
      }
      mx::array d_tm = mx::reshape(
          Pg4BatchedGemmBwd(
              mx::reshape(mx::matmul(mx::reshape(normed, {T * M, C_in}), w_pg4),
                          {T, N, N, 4 * C}),
              bias_fb,
              mask_2d, At, Bt, dy_arg, T, N, C, incoming),
          {T * M, 4 * C});
      mx::array dx = mx::astype(
          mx::reshape(mx::matmul(d_tm, mx::transpose(w_pg4, {1, 0})), normed_shape),
          mx::bfloat16);
      return has_add
                 ? mx::astype(mx::add(mx::astype(dx, mx::float32),
                                      mx::astype(mx::reshape(d_fg, normed_shape), mx::float32)),
                              mx::bfloat16)
                 : dx;
    }
    if (!has_ln_stats) {
      st_eff = TriMulV2YtLnStats(Yt, T, N, batched_4d, eps);
    }
    mx::array dx = TriMulV2Backward(
        {dy_ln, normed, mask, w_pg4, b_pg4, At, Bt, Yt, ln_scale, st_eff},
        incoming, has_b_pg4, eps)[0];
    return has_add
               ? mx::astype(mx::add(mx::astype(dx, mx::float32),
                                    mx::astype(mx::reshape(d_fg, normed_shape), mx::float32)),
                            mx::bfloat16)
               : dx;
  }

  const bool mask_batched = (mask_2d.shape(0) > 1);
  return mx::array::make_arrays(
      {normed_shape},
      {mx::bfloat16},
      std::make_shared<TriMulV2BwdPrimitive>(
          mx::default_stream(mx::Device::gpu),
          T, N, C_in, C, incoming, has_b_pg4, eps, mask_batched,
          input_is_dyt, has_add, has_ln_stats),
      {dy_arg, normed, mask_2d, w_pg4, b_pg4, At, Bt, Yt, ln_scale, ln_stats,
       mx::reshape(d_fg, normed_shape)})[0];
}

bool M10TriMulSlcMppAvailable() {
  return Metal4NaxAvailable() && M10TriMulSlcMppEnvEnabled();
}

}  // namespace metaljax

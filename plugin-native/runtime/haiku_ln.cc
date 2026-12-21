// Fused 1-dispatch Metal LayerNorm forward + backward matching Haiku's
// two-pass FP32 variance E[(x - mean)^2] for bfloat16 and float32 inputs.
// - Vectorized fast path (METALJAX_HAIKU_LN_VEC4=1 default, C%4==0):
//   bf16x2/float2 for C=64, bf16x4/float4 for C=128/256/384 and generic C%4==0,
//   float2 stats load/store, dynamic warps/TG for tiny M, 4-warp wide-row kernels
//   for C>512 && M<=4096, and fused deterministic single-pass dx+dparam partials
//   for C in {64, 128, 256, 384} when need_param_grads=true (avoids 4x [M,C] FP32
//   intermediates).
// - Scalar fallback for C%4!=0 or METALJAX_HAIKU_LN_VEC4=0.
#include "haiku_ln.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>

#include "mlx/fast.h"

namespace metaljax {
namespace {

namespace mx = mlx::core;

bool UseHaikuLnVec4() {
  const char* s = std::getenv("METALJAX_HAIKU_LN_VEC4");
  return !s || std::strcmp(s, "0") != 0;
}

const std::string kLnHeader = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
using bf16 = bfloat16_t;
using bf16x2 = vec<bf16, 2>;
using bf16x4 = vec<bf16, 4>;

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
)MSL";

mx::fast::CustomKernelFunction BuildFwdKernel(bool is_bf16) {
  const std::string T = is_bf16 ? "bf16" : "float";
  std::ostringstream ss;
  ss << "const uint M = uint(x_shape[0]);\n"
     << "const uint C = uint(x_shape[1]);\n"
     << "const uint row = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;\n"
     << "if (row >= M) return;\n"
     << "const uint lane = thread_index_in_simdgroup;\n"
     << "const float eps_val = eps[0];\n"
     << "const device " << T << "* xr = x + ulong(row) * ulong(C);\n"
     << "device " << T << "* yr = y + ulong(row) * ulong(C);\n"
     << "if (C == 128) {\n"
     << "  const uint j = lane * 4;\n"
     << "  float v0 = float(xr[j + 0]), v1 = float(xr[j + 1]), v2 = float(xr[j + 2]), v3 = float(xr[j + 3]);\n"
     << "  float mean = simd_sum((v0 + v1) + (v2 + v3)) * (1.0f / 128.0f);\n"
     << "  float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean, d3 = v3 - mean;\n"
     << "  float var = simd_sum((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3)) * (1.0f / 128.0f);\n"
     << "  float rstd = rsqrt(var + eps_val);\n"
     << "  yr[j + 0] = " << T << "(d0 * rstd * scale[j + 0] + offset[j + 0]);\n"
     << "  yr[j + 1] = " << T << "(d1 * rstd * scale[j + 1] + offset[j + 1]);\n"
     << "  yr[j + 2] = " << T << "(d2 * rstd * scale[j + 2] + offset[j + 2]);\n"
     << "  yr[j + 3] = " << T << "(d3 * rstd * scale[j + 3] + offset[j + 3]);\n"
     << "  if (lane == 0) { stats[ulong(row) * 2 + 0] = mean; stats[ulong(row) * 2 + 1] = rstd; }\n"
     << "  return;\n"
     << "}\n"
     << "if (C <= 512) {\n"
     << "  float vx[16];\n"
     << "  float s = 0.0f;\n"
     << "  uint k = 0;\n"
     << "  for (uint j = lane; j < C; j += 32, ++k) { float v = float(xr[j]); vx[k] = v; s += v; }\n"
     << "  float mean = simd_sum(s) / float(C);\n"
     << "  float vs = 0.0f;\n"
     << "  k = 0;\n"
     << "  for (uint j = lane; j < C; j += 32, ++k) { float d = vx[k] - mean; vx[k] = d; vs += d * d; }\n"
     << "  float rstd = rsqrt(simd_sum(vs) / float(C) + eps_val);\n"
     << "  k = 0;\n"
     << "  for (uint j = lane; j < C; j += 32, ++k) { yr[j] = " << T << "(vx[k] * rstd * scale[j] + offset[j]); }\n"
     << "  if (lane == 0) { stats[ulong(row) * 2 + 0] = mean; stats[ulong(row) * 2 + 1] = rstd; }\n"
     << "  return;\n"
     << "}\n"
     << "float s = 0.0f;\n"
     << "for (uint j = lane; j < C; j += 32) s += float(xr[j]);\n"
     << "float mean = simd_sum(s) / float(C);\n"
     << "float vs = 0.0f;\n"
     << "for (uint j = lane; j < C; j += 32) { float d = float(xr[j]) - mean; vs += d * d; }\n"
     << "float rstd = rsqrt(simd_sum(vs) / float(C) + eps_val);\n"
     << "for (uint j = lane; j < C; j += 32) yr[j] = " << T << "((float(xr[j]) - mean) * rstd * scale[j] + offset[j]);\n"
     << "if (lane == 0) { stats[ulong(row) * 2 + 0] = mean; stats[ulong(row) * 2 + 1] = rstd; }\n";
  return mx::fast::metal_kernel(
      is_bf16 ? "metaljax_haiku_ln_fwd_bf16" : "metaljax_haiku_ln_fwd_f32",
      {"x", "scale", "offset", "eps"},
      {"y", "stats"},
      ss.str(), kLnHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildBwdDxKernel(bool is_bf16) {
  const std::string T = is_bf16 ? "bf16" : "float";
  std::ostringstream ss;
  ss << "const uint M = uint(x_shape[0]);\n"
     << "const uint C = uint(x_shape[1]);\n"
     << "const uint row = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;\n"
     << "if (row >= M) return;\n"
     << "const uint lane = thread_index_in_simdgroup;\n"
     << "const device " << T << "* xr = x + ulong(row) * ulong(C);\n"
     << "const device " << T << "* gyr = dy + ulong(row) * ulong(C);\n"
     << "device " << T << "* dxr = dx + ulong(row) * ulong(C);\n"
     << "const float mean = stats[ulong(row) * 2 + 0];\n"
     << "const float rstd = stats[ulong(row) * 2 + 1];\n"
     << "if (C == 128) {\n"
     << "  const uint j = lane * 4;\n"
     << "  float xh0 = (float(xr[j+0]) - mean) * rstd, xh1 = (float(xr[j+1]) - mean) * rstd;\n"
     << "  float xh2 = (float(xr[j+2]) - mean) * rstd, xh3 = (float(xr[j+3]) - mean) * rstd;\n"
     << "  float gs0 = float(gyr[j+0]) * scale[j+0], gs1 = float(gyr[j+1]) * scale[j+1];\n"
     << "  float gs2 = float(gyr[j+2]) * scale[j+2], gs3 = float(gyr[j+3]) * scale[j+3];\n"
     << "  float c1 = simd_sum((gs0 + gs1) + (gs2 + gs3)) * (1.0f / 128.0f);\n"
     << "  float c2 = simd_sum((gs0 * xh0 + gs1 * xh1) + (gs2 * xh2 + gs3 * xh3)) * (1.0f / 128.0f);\n"
     << "  dxr[j+0] = " << T << "(rstd * (gs0 - c1 - xh0 * c2));\n"
     << "  dxr[j+1] = " << T << "(rstd * (gs1 - c1 - xh1 * c2));\n"
     << "  dxr[j+2] = " << T << "(rstd * (gs2 - c1 - xh2 * c2));\n"
     << "  dxr[j+3] = " << T << "(rstd * (gs3 - c1 - xh3 * c2));\n"
     << "  return;\n"
     << "}\n"
     << "if (C <= 512) {\n"
     << "  float xh[16], gs[16];\n"
     << "  float s1 = 0.0f, s2 = 0.0f;\n"
     << "  uint k = 0;\n"
     << "  for (uint j = lane; j < C; j += 32, ++k) {\n"
     << "    float xhi = (float(xr[j]) - mean) * rstd;\n"
     << "    float gsi = float(gyr[j]) * scale[j];\n"
     << "    xh[k] = xhi; gs[k] = gsi; s1 += gsi; s2 += gsi * xhi;\n"
     << "  }\n"
     << "  float invC = 1.0f / float(C);\n"
     << "  float c1 = simd_sum(s1) * invC;\n"
     << "  float c2 = simd_sum(s2) * invC;\n"
     << "  k = 0;\n"
     << "  for (uint j = lane; j < C; j += 32, ++k) dxr[j] = " << T << "(rstd * (gs[k] - c1 - xh[k] * c2));\n"
     << "  return;\n"
     << "}\n"
     << "float s1 = 0.0f, s2 = 0.0f;\n"
     << "for (uint j = lane; j < C; j += 32) {\n"
     << "  float xhi = (float(xr[j]) - mean) * rstd;\n"
     << "  float gsi = float(gyr[j]) * scale[j];\n"
     << "  s1 += gsi; s2 += gsi * xhi;\n"
     << "}\n"
     << "float invC = 1.0f / float(C);\n"
     << "float c1 = simd_sum(s1) * invC;\n"
     << "float c2 = simd_sum(s2) * invC;\n"
     << "for (uint j = lane; j < C; j += 32) {\n"
     << "  float xhi = (float(xr[j]) - mean) * rstd;\n"
     << "  float gsi = float(gyr[j]) * scale[j];\n"
     << "  dxr[j] = " << T << "(rstd * (gsi - c1 - xhi * c2));\n"
     << "}\n";
  return mx::fast::metal_kernel(
      is_bf16 ? "metaljax_haiku_ln_bwd_dx_bf16" : "metaljax_haiku_ln_bwd_dx_f32",
      {"x", "scale", "stats", "dy"},
      {"dx"},
      ss.str(), kLnHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildFwdVecKernel(bool is_bf16) {
  const std::string T = is_bf16 ? "bf16" : "float";
  std::ostringstream ss;
  ss << "const uint M = uint(x_shape[0]);\n"
     << "const uint C = uint(x_shape[1]);\n"
     << "const uint row = thread_position_in_grid.x >> 5;\n"
     << "if (row >= M) return;\n"
     << "const uint lane = thread_index_in_simdgroup;\n"
     << "const float eps_val = eps[0];\n"
     << "const device " << T << "* xr = x + ulong(row) * ulong(C);\n"
     << "device " << T << "* yr = y + ulong(row) * ulong(C);\n"
     << "if (C == 64) {\n"
     << "  const uint j = lane * 2;\n"
     << "  float2 v = load_f2(xr + j);\n"
     << "  float mean = simd_sum(v[0] + v[1]) * (1.0f / 64.0f);\n"
     << "  float2 d = v - mean;\n"
     << "  float rstd = rsqrt(simd_sum(d[0] * d[0] + d[1] * d[1]) * (1.0f / 64.0f) + eps_val);\n"
     << "  float2 sc = *(const device float2*)(scale + j);\n"
     << "  float2 of = *(const device float2*)(offset + j);\n"
     << "  store_v2(yr + j, d * rstd * sc + of);\n"
     << "  if (lane == 0) *(device float2*)(stats + ulong(row) * 2) = float2(mean, rstd);\n"
     << "  return;\n"
     << "}\n"
     << "if (C == 128) {\n"
     << "  const uint j = lane * 4;\n"
     << "  float4 v = load_f4(xr + j);\n"
     << "  float mean = simd_sum((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 128.0f);\n"
     << "  float4 d = v - mean;\n"
     << "  float rstd = rsqrt(simd_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f) + eps_val);\n"
     << "  float4 sc = *(const device float4*)(scale + j);\n"
     << "  float4 of = *(const device float4*)(offset + j);\n"
     << "  store_v4(yr + j, d * rstd * sc + of);\n"
     << "  if (lane == 0) *(device float2*)(stats + ulong(row) * 2) = float2(mean, rstd);\n"
     << "  return;\n"
     << "}\n"
     << "if (C == 256) {\n"
     << "  const uint j0 = lane * 4, j1 = j0 + 128;\n"
     << "  float4 v0 = load_f4(xr + j0), v1 = load_f4(xr + j1);\n"
     << "  float s = ((v0[0] + v0[1]) + (v0[2] + v0[3])) + ((v1[0] + v1[1]) + (v1[2] + v1[3]));\n"
     << "  float mean = simd_sum(s) * (1.0f / 256.0f);\n"
     << "  float4 d0 = v0 - mean, d1 = v1 - mean;\n"
     << "  float vs = ((d0[0]*d0[0] + d0[1]*d0[1]) + (d0[2]*d0[2] + d0[3]*d0[3])) + ((d1[0]*d1[0] + d1[1]*d1[1]) + (d1[2]*d1[2] + d1[3]*d1[3]));\n"
     << "  float rstd = rsqrt(simd_sum(vs) * (1.0f / 256.0f) + eps_val);\n"
     << "  store_v4(yr + j0, d0 * rstd * (*(const device float4*)(scale + j0)) + (*(const device float4*)(offset + j0)));\n"
     << "  store_v4(yr + j1, d1 * rstd * (*(const device float4*)(scale + j1)) + (*(const device float4*)(offset + j1)));\n"
     << "  if (lane == 0) *(device float2*)(stats + ulong(row) * 2) = float2(mean, rstd);\n"
     << "  return;\n"
     << "}\n"
     << "if (C == 384) {\n"
     << "  const uint j0 = lane * 4, j1 = j0 + 128, j2 = j0 + 256;\n"
     << "  float4 v0 = load_f4(xr + j0), v1 = load_f4(xr + j1), v2 = load_f4(xr + j2);\n"
     << "  float s = ((v0[0] + v0[1]) + (v0[2] + v0[3])) + ((v1[0] + v1[1]) + (v1[2] + v1[3])) + ((v2[0] + v2[1]) + (v2[2] + v2[3]));\n"
     << "  float mean = simd_sum(s) * (1.0f / 384.0f);\n"
     << "  float4 d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean;\n"
     << "  float vs = ((d0[0]*d0[0] + d0[1]*d0[1]) + (d0[2]*d0[2] + d0[3]*d0[3])) + ((d1[0]*d1[0] + d1[1]*d1[1]) + (d1[2]*d1[2] + d1[3]*d1[3])) + ((d2[0]*d2[0] + d2[1]*d2[1]) + (d2[2]*d2[2] + d2[3]*d2[3]));\n"
     << "  float rstd = rsqrt(simd_sum(vs) * (1.0f / 384.0f) + eps_val);\n"
     << "  store_v4(yr + j0, d0 * rstd * (*(const device float4*)(scale + j0)) + (*(const device float4*)(offset + j0)));\n"
     << "  store_v4(yr + j1, d1 * rstd * (*(const device float4*)(scale + j1)) + (*(const device float4*)(offset + j1)));\n"
     << "  store_v4(yr + j2, d2 * rstd * (*(const device float4*)(scale + j2)) + (*(const device float4*)(offset + j2)));\n"
     << "  if (lane == 0) *(device float2*)(stats + ulong(row) * 2) = float2(mean, rstd);\n"
     << "  return;\n"
     << "}\n"
     << "const float invC = 1.0f / float(C);\n"
     << "if (C <= 512) {\n"
     << "  float4 vx[4];\n"
     << "  float s = 0.0f; uint k = 0;\n"
     << "  for (uint j = lane * 4; j < C; j += 128, ++k) { float4 v = load_f4(xr + j); vx[k] = v; s += (v[0] + v[1]) + (v[2] + v[3]); }\n"
     << "  float mean = simd_sum(s) * invC;\n"
     << "  float vs = 0.0f; k = 0;\n"
     << "  for (uint j = lane * 4; j < C; j += 128, ++k) { float4 d = vx[k] - mean; vx[k] = d; vs += (d[0]*d[0] + d[1]*d[1]) + (d[2]*d[2] + d[3]*d[3]); }\n"
     << "  float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
     << "  k = 0;\n"
     << "  for (uint j = lane * 4; j < C; j += 128, ++k) store_v4(yr + j, vx[k] * rstd * (*(const device float4*)(scale + j)) + (*(const device float4*)(offset + j)));\n"
     << "  if (lane == 0) *(device float2*)(stats + ulong(row) * 2) = float2(mean, rstd);\n"
     << "  return;\n"
     << "}\n"
     << "float s = 0.0f;\n"
     << "for (uint j = lane * 4; j < C; j += 128) { float4 v = load_f4(xr + j); s += (v[0] + v[1]) + (v[2] + v[3]); }\n"
     << "float mean = simd_sum(s) * invC;\n"
     << "float vs = 0.0f;\n"
     << "for (uint j = lane * 4; j < C; j += 128) { float4 d = load_f4(xr + j) - mean; vs += (d[0]*d[0] + d[1]*d[1]) + (d[2]*d[2] + d[3]*d[3]); }\n"
     << "float rstd = rsqrt(simd_sum(vs) * invC + eps_val);\n"
     << "for (uint j = lane * 4; j < C; j += 128) store_v4(yr + j, (load_f4(xr + j) - mean) * rstd * (*(const device float4*)(scale + j)) + (*(const device float4*)(offset + j)));\n"
     << "if (lane == 0) *(device float2*)(stats + ulong(row) * 2) = float2(mean, rstd);\n";
  return mx::fast::metal_kernel(
      is_bf16 ? "metaljax_haiku_ln_fwd_v4_bf16" : "metaljax_haiku_ln_fwd_v4_f32",
      {"x", "scale", "offset", "eps"},
      {"y", "stats"},
      ss.str(), kLnHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildFwdWideKernel(bool is_bf16) {
  const std::string T = is_bf16 ? "bf16" : "float";
  std::ostringstream ss;
  ss << "const uint M = uint(x_shape[0]);\n"
     << "const uint C = uint(x_shape[1]);\n"
     << "const uint row = threadgroup_position_in_grid.x;\n"
     << "if (row >= M) return;\n"
     << "const uint tid = thread_position_in_threadgroup.x;\n"
     << "const uint sg = simdgroup_index_in_threadgroup;\n"
     << "const uint lane = thread_index_in_simdgroup;\n"
     << "const float eps_val = eps[0];\n"
     << "const float invC = 1.0f / float(C);\n"
     << "const device " << T << "* xr = x + ulong(row) * ulong(C);\n"
     << "device " << T << "* yr = y + ulong(row) * ulong(C);\n"
     << "threadgroup float sm1[4];\n"
     << "threadgroup float sm2[4];\n"
     << "float s = 0.0f;\n"
     << "for (uint j = tid * 4; j < C; j += 512) { float4 v = load_f4(xr + j); s += (v[0] + v[1]) + (v[2] + v[3]); }\n"
     << "s = simd_sum(s);\n"
     << "if (lane == 0) sm1[sg] = s;\n"
     << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "const float mean = ((sm1[0] + sm1[1]) + (sm1[2] + sm1[3])) * invC;\n"
     << "float vs = 0.0f;\n"
     << "for (uint j = tid * 4; j < C; j += 512) { float4 d = load_f4(xr + j) - mean; vs += (d[0]*d[0] + d[1]*d[1]) + (d[2]*d[2] + d[3]*d[3]); }\n"
     << "vs = simd_sum(vs);\n"
     << "if (lane == 0) sm2[sg] = vs;\n"
     << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "const float rstd = rsqrt(((sm2[0] + sm2[1]) + (sm2[2] + sm2[3])) * invC + eps_val);\n"
     << "for (uint j = tid * 4; j < C; j += 512) store_v4(yr + j, (load_f4(xr + j) - mean) * rstd * (*(const device float4*)(scale + j)) + (*(const device float4*)(offset + j)));\n"
     << "if (tid == 0) *(device float2*)(stats + ulong(row) * 2) = float2(mean, rstd);\n";
  return mx::fast::metal_kernel(
      is_bf16 ? "metaljax_haiku_ln_fwd_wide_bf16" : "metaljax_haiku_ln_fwd_wide_f32",
      {"x", "scale", "offset", "eps"},
      {"y", "stats"},
      ss.str(), kLnHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildBwdDxVecKernel(bool is_bf16) {
  const std::string T = is_bf16 ? "bf16" : "float";
  std::ostringstream ss;
  ss << "const uint M = uint(x_shape[0]);\n"
     << "const uint C = uint(x_shape[1]);\n"
     << "const uint row = thread_position_in_grid.x >> 5;\n"
     << "if (row >= M) return;\n"
     << "const uint lane = thread_index_in_simdgroup;\n"
     << "const device " << T << "* xr = x + ulong(row) * ulong(C);\n"
     << "const device " << T << "* gyr = dy + ulong(row) * ulong(C);\n"
     << "device " << T << "* dxr = dx + ulong(row) * ulong(C);\n"
     << "const float2 st = *(const device float2*)(stats + ulong(row) * 2);\n"
     << "const float mean = st[0], rstd = st[1];\n"
     << "if (C == 64) {\n"
     << "  const uint j = lane * 2;\n"
     << "  float2 xh = (load_f2(xr + j) - mean) * rstd;\n"
     << "  float2 gs = load_f2(gyr + j) * (*(const device float2*)(scale + j));\n"
     << "  float c1 = simd_sum(gs[0] + gs[1]) * (1.0f / 64.0f);\n"
     << "  float c2 = simd_sum(gs[0] * xh[0] + gs[1] * xh[1]) * (1.0f / 64.0f);\n"
     << "  store_v2(dxr + j, rstd * (gs - c1 - xh * c2));\n"
     << "  return;\n"
     << "}\n"
     << "if (C == 128) {\n"
     << "  const uint j = lane * 4;\n"
     << "  float4 xh = (load_f4(xr + j) - mean) * rstd;\n"
     << "  float4 gs = load_f4(gyr + j) * (*(const device float4*)(scale + j));\n"
     << "  float c1 = simd_sum((gs[0] + gs[1]) + (gs[2] + gs[3])) * (1.0f / 128.0f);\n"
     << "  float c2 = simd_sum((gs[0]*xh[0] + gs[1]*xh[1]) + (gs[2]*xh[2] + gs[3]*xh[3])) * (1.0f / 128.0f);\n"
     << "  store_v4(dxr + j, rstd * (gs - c1 - xh * c2));\n"
     << "  return;\n"
     << "}\n"
     << "if (C == 256) {\n"
     << "  const uint j0 = lane * 4, j1 = j0 + 128;\n"
     << "  float4 xh0 = (load_f4(xr + j0) - mean) * rstd, xh1 = (load_f4(xr + j1) - mean) * rstd;\n"
     << "  float4 gs0 = load_f4(gyr + j0) * (*(const device float4*)(scale + j0));\n"
     << "  float4 gs1 = load_f4(gyr + j1) * (*(const device float4*)(scale + j1));\n"
     << "  float s1 = ((gs0[0] + gs0[1]) + (gs0[2] + gs0[3])) + ((gs1[0] + gs1[1]) + (gs1[2] + gs1[3]));\n"
     << "  float s2 = ((gs0[0]*xh0[0] + gs0[1]*xh0[1]) + (gs0[2]*xh0[2] + gs0[3]*xh0[3])) + ((gs1[0]*xh1[0] + gs1[1]*xh1[1]) + (gs1[2]*xh1[2] + gs1[3]*xh1[3]));\n"
     << "  float c1 = simd_sum(s1) * (1.0f / 256.0f);\n"
     << "  float c2 = simd_sum(s2) * (1.0f / 256.0f);\n"
     << "  store_v4(dxr + j0, rstd * (gs0 - c1 - xh0 * c2));\n"
     << "  store_v4(dxr + j1, rstd * (gs1 - c1 - xh1 * c2));\n"
     << "  return;\n"
     << "}\n"
     << "if (C == 384) {\n"
     << "  const uint j0 = lane * 4, j1 = j0 + 128, j2 = j0 + 256;\n"
     << "  float4 xh0 = (load_f4(xr + j0) - mean) * rstd, xh1 = (load_f4(xr + j1) - mean) * rstd, xh2 = (load_f4(xr + j2) - mean) * rstd;\n"
     << "  float4 gs0 = load_f4(gyr + j0) * (*(const device float4*)(scale + j0));\n"
     << "  float4 gs1 = load_f4(gyr + j1) * (*(const device float4*)(scale + j1));\n"
     << "  float4 gs2 = load_f4(gyr + j2) * (*(const device float4*)(scale + j2));\n"
     << "  float s1 = ((gs0[0] + gs0[1]) + (gs0[2] + gs0[3])) + ((gs1[0] + gs1[1]) + (gs1[2] + gs1[3])) + ((gs2[0] + gs2[1]) + (gs2[2] + gs2[3]));\n"
     << "  float s2 = ((gs0[0]*xh0[0] + gs0[1]*xh0[1]) + (gs0[2]*xh0[2] + gs0[3]*xh0[3])) + ((gs1[0]*xh1[0] + gs1[1]*xh1[1]) + (gs1[2]*xh1[2] + gs1[3]*xh1[3])) + ((gs2[0]*xh2[0] + gs2[1]*xh2[1]) + (gs2[2]*xh2[2] + gs2[3]*xh2[3]));\n"
     << "  float c1 = simd_sum(s1) * (1.0f / 384.0f);\n"
     << "  float c2 = simd_sum(s2) * (1.0f / 384.0f);\n"
     << "  store_v4(dxr + j0, rstd * (gs0 - c1 - xh0 * c2));\n"
     << "  store_v4(dxr + j1, rstd * (gs1 - c1 - xh1 * c2));\n"
     << "  store_v4(dxr + j2, rstd * (gs2 - c1 - xh2 * c2));\n"
     << "  return;\n"
     << "}\n"
     << "const float invC = 1.0f / float(C);\n"
     << "if (C <= 512) {\n"
     << "  float4 xh[4], gs[4];\n"
     << "  float s1 = 0.0f, s2 = 0.0f; uint k = 0;\n"
     << "  for (uint j = lane * 4; j < C; j += 128, ++k) {\n"
     << "    float4 xhi = (load_f4(xr + j) - mean) * rstd;\n"
     << "    float4 gsi = load_f4(gyr + j) * (*(const device float4*)(scale + j));\n"
     << "    xh[k] = xhi; gs[k] = gsi;\n"
     << "    s1 += (gsi[0] + gsi[1]) + (gsi[2] + gsi[3]);\n"
     << "    s2 += (gsi[0]*xhi[0] + gsi[1]*xhi[1]) + (gsi[2]*xhi[2] + gsi[3]*xhi[3]);\n"
     << "  }\n"
     << "  float c1 = simd_sum(s1) * invC, c2 = simd_sum(s2) * invC;\n"
     << "  k = 0;\n"
     << "  for (uint j = lane * 4; j < C; j += 128, ++k) store_v4(dxr + j, rstd * (gs[k] - c1 - xh[k] * c2));\n"
     << "  return;\n"
     << "}\n"
     << "float s1 = 0.0f, s2 = 0.0f;\n"
     << "for (uint j = lane * 4; j < C; j += 128) {\n"
     << "  float4 xhi = (load_f4(xr + j) - mean) * rstd;\n"
     << "  float4 gsi = load_f4(gyr + j) * (*(const device float4*)(scale + j));\n"
     << "  s1 += (gsi[0] + gsi[1]) + (gsi[2] + gsi[3]);\n"
     << "  s2 += (gsi[0]*xhi[0] + gsi[1]*xhi[1]) + (gsi[2]*xhi[2] + gsi[3]*xhi[3]);\n"
     << "}\n"
     << "float c1 = simd_sum(s1) * invC, c2 = simd_sum(s2) * invC;\n"
     << "for (uint j = lane * 4; j < C; j += 128) {\n"
     << "  float4 xhi = (load_f4(xr + j) - mean) * rstd;\n"
     << "  float4 gsi = load_f4(gyr + j) * (*(const device float4*)(scale + j));\n"
     << "  store_v4(dxr + j, rstd * (gsi - c1 - xhi * c2));\n"
     << "}\n";
  return mx::fast::metal_kernel(
      is_bf16 ? "metaljax_haiku_ln_bwd_dx_v4_bf16" : "metaljax_haiku_ln_bwd_dx_v4_f32",
      {"x", "scale", "stats", "dy"},
      {"dx"},
      ss.str(), kLnHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildBwdDxWideKernel(bool is_bf16) {
  const std::string T = is_bf16 ? "bf16" : "float";
  std::ostringstream ss;
  ss << "const uint M = uint(x_shape[0]);\n"
     << "const uint C = uint(x_shape[1]);\n"
     << "const uint row = threadgroup_position_in_grid.x;\n"
     << "if (row >= M) return;\n"
     << "const uint tid = thread_position_in_threadgroup.x;\n"
     << "const uint sg = simdgroup_index_in_threadgroup;\n"
     << "const uint lane = thread_index_in_simdgroup;\n"
     << "const float invC = 1.0f / float(C);\n"
     << "const device " << T << "* xr = x + ulong(row) * ulong(C);\n"
     << "const device " << T << "* gyr = dy + ulong(row) * ulong(C);\n"
     << "device " << T << "* dxr = dx + ulong(row) * ulong(C);\n"
     << "const float2 st = *(const device float2*)(stats + ulong(row) * 2);\n"
     << "const float mean = st[0], rstd = st[1];\n"
     << "threadgroup float sm1[4];\n"
     << "threadgroup float sm2[4];\n"
     << "float s1 = 0.0f, s2 = 0.0f;\n"
     << "for (uint j = tid * 4; j < C; j += 512) {\n"
     << "  float4 xhi = (load_f4(xr + j) - mean) * rstd;\n"
     << "  float4 gsi = load_f4(gyr + j) * (*(const device float4*)(scale + j));\n"
     << "  s1 += (gsi[0] + gsi[1]) + (gsi[2] + gsi[3]);\n"
     << "  s2 += (gsi[0]*xhi[0] + gsi[1]*xhi[1]) + (gsi[2]*xhi[2] + gsi[3]*xhi[3]);\n"
     << "}\n"
     << "s1 = simd_sum(s1); s2 = simd_sum(s2);\n"
     << "if (lane == 0) { sm1[sg] = s1; sm2[sg] = s2; }\n"
     << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "const float c1 = ((sm1[0] + sm1[1]) + (sm1[2] + sm1[3])) * invC;\n"
     << "const float c2 = ((sm2[0] + sm2[1]) + (sm2[2] + sm2[3])) * invC;\n"
     << "for (uint j = tid * 4; j < C; j += 512) {\n"
     << "  float4 xhi = (load_f4(xr + j) - mean) * rstd;\n"
     << "  float4 gsi = load_f4(gyr + j) * (*(const device float4*)(scale + j));\n"
     << "  store_v4(dxr + j, rstd * (gsi - c1 - xhi * c2));\n"
     << "}\n";
  return mx::fast::metal_kernel(
      is_bf16 ? "metaljax_haiku_ln_bwd_dx_wide_bf16" : "metaljax_haiku_ln_bwd_dx_wide_f32",
      {"x", "scale", "stats", "dy"},
      {"dx"},
      ss.str(), kLnHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildBwdDxDparamKernel(bool is_bf16, int c_val) {
  const std::string T = is_bf16 ? "bf16" : "float";
  std::ostringstream ss;
  ss << "const uint M = uint(x_shape[0]);\n"
     << "const uint tg = threadgroup_position_in_grid.x;\n"
     << "const uint num_tgs = threadgroups_per_grid.x;\n"
     << "const uint sg = simdgroup_index_in_threadgroup;\n"
     << "const uint lane = thread_index_in_simdgroup;\n"
     << "const uint rows_per_tg = (M + num_tgs - 1) / num_tgs;\n"
     << "const uint r_begin = tg * rows_per_tg;\n"
     << "const uint r_end = min(M, r_begin + rows_per_tg);\n";
  if (c_val == 64) {
    ss << "const uint j = lane * 2;\n"
       << "const float2 sc = *(const device float2*)(scale + j);\n"
       << "float2 ds_acc = float2(0.0f), do_acc = float2(0.0f);\n"
       << "threadgroup float2 s_ds[4][32];\n"
       << "threadgroup float2 s_do[4][32];\n"
       << "for (uint row = r_begin + sg; row < r_end; row += 4) {\n"
       << "  const ulong off = ulong(row) * 64ul + j;\n"
       << "  const float2 st = *(const device float2*)(stats + ulong(row) * 2);\n"
       << "  const float mean = st[0], rstd = st[1];\n"
       << "  const float2 xh = (load_f2(x + off) - mean) * rstd;\n"
       << "  const float2 g = load_f2(dy + off);\n"
       << "  const float2 gs = g * sc;\n"
       << "  const float c1 = simd_sum(gs[0] + gs[1]) * (1.0f / 64.0f);\n"
       << "  const float c2 = simd_sum(gs[0] * xh[0] + gs[1] * xh[1]) * (1.0f / 64.0f);\n"
       << "  store_v2(dx + off, rstd * (gs - c1 - xh * c2));\n"
       << "  ds_acc += g * xh;\n"
       << "  do_acc += g;\n"
       << "}\n"
       << "s_ds[sg][lane] = ds_acc;\n"
       << "s_do[sg][lane] = do_acc;\n"
       << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "if (sg == 0) {\n"
       << "  const ulong pout = ulong(tg) * 64ul + j;\n"
       << "  *(device float2*)(pds + pout) = (s_ds[0][lane] + s_ds[1][lane]) + (s_ds[2][lane] + s_ds[3][lane]);\n"
       << "  *(device float2*)(pdo + pout) = (s_do[0][lane] + s_do[1][lane]) + (s_do[2][lane] + s_do[3][lane]);\n"
       << "}\n";
  } else {
    const int nv = c_val / 128;
    ss << "const uint C = " << c_val << ";\n"
       << "float4 sc[" << nv << "], ds_acc[" << nv << "], do_acc[" << nv << "];\n"
       << "for (int v = 0; v < " << nv << "; ++v) {\n"
       << "  sc[v] = *(const device float4*)(scale + lane * 4 + v * 128);\n"
       << "  ds_acc[v] = float4(0.0f);\n"
       << "  do_acc[v] = float4(0.0f);\n"
       << "}\n"
       << "threadgroup float4 s_ds[4][" << (nv * 32) << "];\n"
       << "threadgroup float4 s_do[4][" << (nv * 32) << "];\n"
       << "for (uint row = r_begin + sg; row < r_end; row += 4) {\n"
       << "  const ulong rbase = ulong(row) * ulong(C);\n"
       << "  const float2 st = *(const device float2*)(stats + ulong(row) * 2);\n"
       << "  const float mean = st[0], rstd = st[1];\n"
       << "  float4 xh[" << nv << "], gs[" << nv << "];\n"
       << "  float s1 = 0.0f, s2 = 0.0f;\n"
       << "  for (int v = 0; v < " << nv << "; ++v) {\n"
       << "    const ulong off = rbase + lane * 4 + v * 128;\n"
       << "    float4 xhi = (load_f4(x + off) - mean) * rstd;\n"
       << "    float4 g = load_f4(dy + off);\n"
       << "    float4 gsi = g * sc[v];\n"
       << "    xh[v] = xhi; gs[v] = gsi;\n"
       << "    ds_acc[v] += g * xhi;\n"
       << "    do_acc[v] += g;\n"
       << "    s1 += (gsi[0] + gsi[1]) + (gsi[2] + gsi[3]);\n"
       << "    s2 += (gsi[0]*xhi[0] + gsi[1]*xhi[1]) + (gsi[2]*xhi[2] + gsi[3]*xhi[3]);\n"
       << "  }\n"
       << "  const float c1 = simd_sum(s1) * (1.0f / " << c_val << ".0f);\n"
       << "  const float c2 = simd_sum(s2) * (1.0f / " << c_val << ".0f);\n"
       << "  for (int v = 0; v < " << nv << "; ++v) {\n"
       << "    store_v4(dx + rbase + lane * 4 + v * 128, rstd * (gs[v] - c1 - xh[v] * c2));\n"
       << "  }\n"
       << "}\n"
       << "for (int v = 0; v < " << nv << "; ++v) {\n"
       << "  s_ds[sg][v * 32 + lane] = ds_acc[v];\n"
       << "  s_do[sg][v * 32 + lane] = do_acc[v];\n"
       << "}\n"
       << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "if (sg == 0) {\n"
       << "  const ulong pbase = ulong(tg) * ulong(C);\n"
       << "  for (int v = 0; v < " << nv << "; ++v) {\n"
       << "    const uint idx = v * 32 + lane;\n"
       << "    const ulong pout = pbase + lane * 4 + v * 128;\n"
       << "    *(device float4*)(pds + pout) = (s_ds[0][idx] + s_ds[1][idx]) + (s_ds[2][idx] + s_ds[3][idx]);\n"
       << "    *(device float4*)(pdo + pout) = (s_do[0][idx] + s_do[1][idx]) + (s_do[2][idx] + s_do[3][idx]);\n"
       << "  }\n"
       << "}\n";
  }
  return mx::fast::metal_kernel(
      std::string(is_bf16 ? "metaljax_haiku_ln_bwd_dp_bf16_" : "metaljax_haiku_ln_bwd_dp_f32_") +
          std::to_string(c_val),
      {"x", "scale", "stats", "dy"},
      {"dx", "pds", "pdo"},
      ss.str(), kLnHeader, /*ensure_row_contiguous=*/true);
}

struct LnKernels {
  mx::fast::CustomKernelFunction fwd_bf16;
  mx::fast::CustomKernelFunction fwd_f32;
  mx::fast::CustomKernelFunction bwd_bf16;
  mx::fast::CustomKernelFunction bwd_f32;
  mx::fast::CustomKernelFunction fwd_v4_bf16;
  mx::fast::CustomKernelFunction fwd_v4_f32;
  mx::fast::CustomKernelFunction bwd_v4_bf16;
  mx::fast::CustomKernelFunction bwd_v4_f32;
  mx::fast::CustomKernelFunction fwd_wide_bf16;
  mx::fast::CustomKernelFunction fwd_wide_f32;
  mx::fast::CustomKernelFunction bwd_wide_bf16;
  mx::fast::CustomKernelFunction bwd_wide_f32;
  mx::fast::CustomKernelFunction bwd_dp_bf16[4];
  mx::fast::CustomKernelFunction bwd_dp_f32[4];
};

const LnKernels& GetLnKernels() {
  static std::once_flag once;
  static LnKernels* k = nullptr;
  std::call_once(once, []() {
    k = new LnKernels{
        BuildFwdKernel(true),
        BuildFwdKernel(false),
        BuildBwdDxKernel(true),
        BuildBwdDxKernel(false),
        BuildFwdVecKernel(true),
        BuildFwdVecKernel(false),
        BuildBwdDxVecKernel(true),
        BuildBwdDxVecKernel(false),
        BuildFwdWideKernel(true),
        BuildFwdWideKernel(false),
        BuildBwdDxWideKernel(true),
        BuildBwdDxWideKernel(false),
        {BuildBwdDxDparamKernel(true, 64), BuildBwdDxDparamKernel(true, 128),
         BuildBwdDxDparamKernel(true, 256), BuildBwdDxDparamKernel(true, 384)},
        {BuildBwdDxDparamKernel(false, 64), BuildBwdDxDparamKernel(false, 128),
         BuildBwdDxDparamKernel(false, 256), BuildBwdDxDparamKernel(false, 384)},
    };
  });
  return *k;
}

int DparamBucket(int C) {
  switch (C) {
    case 64: return 0;
    case 128: return 1;
    case 256: return 2;
    case 384: return 3;
    default: return -1;
  }
}

}  // namespace

// Supports arbitrary leading batch dims >= 2D (e.g. [T, N, N, C], [T, S, N, C])
// by flattening all leading dims into M while scale/offset remain [C].
std::vector<mx::array> HaikuLayerNormForward(const std::vector<mx::array>& xs) {
  if (xs.size() < 4) {
    throw std::invalid_argument("HaikuLayerNormForward: expected 4 inputs");
  }
  const auto& x_in = xs[0];
  const mx::Shape orig_shape = x_in.shape();
  if (orig_shape.empty()) {
    throw std::invalid_argument("HaikuLayerNormForward: input must have rank >= 1");
  }
  const mx::Dtype dt = x_in.dtype();
  const int C = orig_shape.back();
  int64_t M = 1;
  mx::Shape stats_shape;
  for (size_t i = 0; i + 1 < orig_shape.size(); ++i) {
    M *= orig_shape[i];
    stats_shape.push_back(orig_shape[i]);
  }
  if (M > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("HaikuLayerNormForward: flattened batch M exceeds int32");
  }
  if (xs[1].size() != static_cast<size_t>(C) ||
      xs[2].size() != static_cast<size_t>(C)) {
    throw std::invalid_argument(
        "HaikuLayerNormForward: scale and offset must have C elements");
  }
  if (xs[3].size() != 1) {
    throw std::invalid_argument("HaikuLayerNormForward: eps must be a scalar (1 element)");
  }
  stats_shape.push_back(2);

  if (M == 0 || C == 0) {
    return {mx::zeros(orig_shape, dt), mx::zeros(stats_shape, mx::float32)};
  }

  const bool is_bf16 = (dt == mx::bfloat16);
  mx::array x2d = mx::reshape(
      mx::contiguous(is_bf16 ? x_in : mx::astype(x_in, mx::float32)),
      {static_cast<int>(M), C});
  mx::array scale = mx::contiguous(
      mx::reshape(xs[1].dtype() == mx::float32 ? xs[1] : mx::astype(xs[1], mx::float32), {C}));
  mx::array offset = mx::contiguous(
      mx::reshape(xs[2].dtype() == mx::float32 ? xs[2] : mx::astype(xs[2], mx::float32), {C}));
  mx::array eps = mx::contiguous(
      mx::reshape(xs[3].dtype() == mx::float32 ? xs[3] : mx::astype(xs[3], mx::float32), {1}));

  // MLX fast::metal_kernel declares input buffers with size() < 8 in Metal's
  // `constant` address space rather than `device`. Route tiny shapes through
  // exact two-pass FP32 MLX ops (zero overhead for M >= 4 && C >= 8).
  if (M < 4 || C < 8) {
    mx::array xf = (x2d.dtype() == mx::float32) ? x2d : mx::astype(x2d, mx::float32);
    mx::array mean = mx::mean(xf, /*axis=*/-1, /*keepdims=*/true);
    mx::array diff = mx::subtract(xf, mean);
    mx::array var = mx::mean(mx::multiply(diff, diff), /*axis=*/-1, /*keepdims=*/true);
    mx::array rstd = mx::rsqrt(mx::add(var, eps));
    mx::array y2d = mx::add(mx::multiply(mx::multiply(diff, rstd), scale), offset);
    if (y2d.dtype() != dt) y2d = mx::astype(y2d, dt);
    mx::array stats2d = mx::concatenate({mean, rstd}, /*axis=*/-1);
    return {mx::reshape(y2d, orig_shape), mx::reshape(stats2d, stats_shape)};
  }

  const auto& k = GetLnKernels();
  const bool vec4 = UseHaikuLnVec4() && ((C & 3) == 0);
  std::vector<mx::array> outs;
  if (vec4 && C > 512 && M <= 4096) {
    outs = (is_bf16 ? k.fwd_wide_bf16 : k.fwd_wide_f32)(
        {x2d, scale, offset, eps},
        {{static_cast<int>(M), C}, {static_cast<int>(M), 2}},
        {is_bf16 ? mx::bfloat16 : mx::float32, mx::float32},
        {static_cast<int>(M) * 128, 1, 1}, {128, 1, 1}, {}, std::nullopt, false, {});
  } else {
    const int warps = (vec4 && M <= 1024) ? 1 : 4;
    const int tgs = static_cast<int>((M + warps - 1) / warps);
    const int tg_threads = warps * 32;
    const auto& fn = vec4 ? (is_bf16 ? k.fwd_v4_bf16 : k.fwd_v4_f32)
                          : (is_bf16 ? k.fwd_bf16 : k.fwd_f32);
    outs = fn(
        {x2d, scale, offset, eps},
        {{static_cast<int>(M), C}, {static_cast<int>(M), 2}},
        {is_bf16 ? mx::bfloat16 : mx::float32, mx::float32},
        {tgs * tg_threads, 1, 1}, {tg_threads, 1, 1}, {}, std::nullopt, false, {});
  }

  mx::array y = mx::reshape(outs[0], orig_shape);
  if (y.dtype() != dt) y = mx::astype(y, dt);
  return {y, mx::reshape(outs[1], stats_shape)};
}

// Supports arbitrary leading batch dims >= 2D (e.g. [T, N, N, C], [T, S, N, C]).
// When need_param_grads=false (frozen weights), runs only bwd_v4/bwd_wide for dx
// with zero intermediate partial allocations.
std::vector<mx::array> HaikuLayerNormBackward(const std::vector<mx::array>& xs,
                                              bool need_param_grads) {
  if (xs.size() < 4) {
    throw std::invalid_argument("HaikuLayerNormBackward: expected 4 inputs");
  }
  const auto& x_in = xs[0];
  const mx::Shape orig_shape = x_in.shape();
  if (orig_shape.empty()) {
    throw std::invalid_argument("HaikuLayerNormBackward: input must have rank >= 1");
  }
  const mx::Dtype dt = x_in.dtype();
  const int C = orig_shape.back();
  int64_t M = 1;
  for (size_t i = 0; i + 1 < orig_shape.size(); ++i) M *= orig_shape[i];
  if (M > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("HaikuLayerNormBackward: flattened batch M exceeds int32");
  }
  if (xs[1].size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("HaikuLayerNormBackward: scale must have C elements");
  }
  if (xs[2].size() != static_cast<size_t>(M) * 2) {
    throw std::invalid_argument("HaikuLayerNormBackward: stats must have M*2 elements");
  }
  if (xs[3].size() != static_cast<size_t>(M) * static_cast<size_t>(C)) {
    throw std::invalid_argument("HaikuLayerNormBackward: dy must match x element count");
  }

  if (M == 0 || C == 0) {
    return {mx::zeros(orig_shape, dt), mx::zeros({C}, mx::float32),
            mx::zeros({C}, mx::float32)};
  }

  const bool is_bf16 = (dt == mx::bfloat16);
  mx::Dtype kdt = is_bf16 ? mx::bfloat16 : mx::float32;
  mx::array x2d = mx::reshape(
      mx::contiguous(x_in.dtype() == kdt ? x_in : mx::astype(x_in, kdt)),
      {static_cast<int>(M), C});
  mx::array scale = mx::contiguous(
      mx::reshape(xs[1].dtype() == mx::float32 ? xs[1] : mx::astype(xs[1], mx::float32), {C}));
  mx::array stats2d = mx::reshape(
      mx::contiguous(xs[2].dtype() == mx::float32 ? xs[2] : mx::astype(xs[2], mx::float32)),
      {static_cast<int>(M), 2});
  mx::array dy2d = mx::reshape(
      mx::contiguous(xs[3].dtype() == kdt ? xs[3] : mx::astype(xs[3], kdt)),
      {static_cast<int>(M), C});

  // MLX fast::metal_kernel declares input buffers with size() < 8 in Metal's
  // `constant` address space (e.g. stats[M,2] for M < 4, x/dy for M*C < 8,
  // scale for C < 8). Route tiny shapes through exact FP32 MLX ops.
  if (M < 4 || C < 8) {
    mx::array xf = (x2d.dtype() == mx::float32) ? x2d : mx::astype(x2d, mx::float32);
    mx::array dyf = (dy2d.dtype() == mx::float32) ? dy2d : mx::astype(dy2d, mx::float32);
    mx::array mean = mx::slice(stats2d, {0, 0}, {static_cast<int>(M), 1});
    mx::array rstd = mx::slice(stats2d, {0, 1}, {static_cast<int>(M), 2});
    mx::array xhat = mx::multiply(mx::subtract(xf, mean), rstd);
    mx::array gs = mx::multiply(dyf, scale);
    mx::array c1 = mx::mean(gs, /*axis=*/-1, /*keepdims=*/true);
    mx::array c2 = mx::mean(mx::multiply(gs, xhat), /*axis=*/-1, /*keepdims=*/true);
    mx::array dx2d = mx::multiply(
        rstd, mx::subtract(mx::subtract(gs, c1), mx::multiply(xhat, c2)));
    if (dx2d.dtype() != dt) dx2d = mx::astype(dx2d, dt);
    mx::array dscale = need_param_grads ? mx::sum(mx::multiply(dyf, xhat), 0)
                                        : mx::zeros({C}, mx::float32);
    mx::array doffset = need_param_grads ? mx::sum(dyf, 0)
                                         : mx::zeros({C}, mx::float32);
    return {mx::reshape(dx2d, orig_shape), dscale, doffset};
  }

  const auto& k = GetLnKernels();
  const bool vec4 = UseHaikuLnVec4() && ((C & 3) == 0);
  const int dp_bucket = (vec4 && need_param_grads) ? DparamBucket(C) : -1;

  if (dp_bucket >= 0) {
    const int G = static_cast<int>(std::min<int64_t>(160, (M + 3) / 4));
    const auto& fn = is_bf16 ? k.bwd_dp_bf16[dp_bucket] : k.bwd_dp_f32[dp_bucket];
    auto outs = fn(
        {x2d, scale, stats2d, dy2d},
        {{static_cast<int>(M), C}, {G, C}, {G, C}},
        {kdt, mx::float32, mx::float32},
        {G * 128, 1, 1}, {128, 1, 1}, {}, std::nullopt, false, {});
    mx::array dx = mx::reshape(outs[0], orig_shape);
    if (dx.dtype() != dt) dx = mx::astype(dx, dt);
    mx::array dscale = (G == 1) ? mx::reshape(outs[1], {C}) : mx::sum(outs[1], 0);
    mx::array doffset = (G == 1) ? mx::reshape(outs[2], {C}) : mx::sum(outs[2], 0);
    return {dx, dscale, doffset};
  }

  mx::array dx_out = x2d;
  if (vec4 && C > 512 && M <= 4096) {
    dx_out = (is_bf16 ? k.bwd_wide_bf16 : k.bwd_wide_f32)(
        {x2d, scale, stats2d, dy2d},
        {{static_cast<int>(M), C}},
        {kdt},
        {static_cast<int>(M) * 128, 1, 1}, {128, 1, 1}, {}, std::nullopt, false, {})[0];
  } else {
    const int warps = (vec4 && M <= 1024) ? 1 : 4;
    const int tgs = static_cast<int>((M + warps - 1) / warps);
    const int tg_threads = warps * 32;
    const auto& fn = vec4 ? (is_bf16 ? k.bwd_v4_bf16 : k.bwd_v4_f32)
                          : (is_bf16 ? k.bwd_bf16 : k.bwd_f32);
    dx_out = fn(
        {x2d, scale, stats2d, dy2d},
        {{static_cast<int>(M), C}},
        {kdt},
        {tgs * tg_threads, 1, 1}, {tg_threads, 1, 1}, {}, std::nullopt, false, {})[0];
  }

  mx::array dx = mx::reshape(dx_out, orig_shape);
  if (dx.dtype() != dt) dx = mx::astype(dx, dt);

  mx::array dscale = mx::zeros({C}, mx::float32);
  mx::array doffset = mx::zeros({C}, mx::float32);
  if (need_param_grads) {
    mx::array xf = mx::astype(x2d, mx::float32);
    mx::array dyf = mx::astype(dy2d, mx::float32);
    mx::array mean = mx::slice(stats2d, {0, 0}, {static_cast<int>(M), 1});
    mx::array rstd = mx::slice(stats2d, {0, 1}, {static_cast<int>(M), 2});
    mx::array xhat = mx::multiply(mx::subtract(xf, mean), rstd);
    dscale = mx::sum(mx::multiply(dyf, xhat), 0);
    doffset = mx::sum(dyf, 0);
  }
  return {dx, dscale, doffset};
}

}  // namespace metaljax

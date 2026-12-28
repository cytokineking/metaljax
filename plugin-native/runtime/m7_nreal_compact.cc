#include "m7_hooks.h"
#include "m9_hooks.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "mlx/mlx.h"
#include "mlx_metal_encoder.h"

namespace metaljax {
namespace {

namespace mx = mlx::core;

constexpr int kDefaultNRealAlign = 8;
constexpr int kMinCompactedN = 64;
constexpr int kMaxGridDim = 65535;
constexpr const char* kM7CompactLibName = "m7_nreal_compact_v1";

int ResolveNRealAlign() {
  const char* s = std::getenv("METALJAX_NREAL_ALIGN");
  if (!s || !*s) return kDefaultNRealAlign;
  char* end = nullptr;
  const long v = std::strtol(s, &end, 10);
  if (end == s || *end != '\0' || v < 1 || v > 128) {
    return kDefaultNRealAlign;
  }
  return static_cast<int>(v);
}

bool IsContiguousPrefix(const NRealCompactionPlan& plan) {
  if (static_cast<int>(plan.real_indices.size()) != plan.N_pad) {
    return false;
  }
  for (int i = 0; i < plan.N_pad; ++i) {
    if (plan.real_indices[static_cast<size_t>(i)] != i) {
      return false;
    }
  }
  return true;
}

void ValidatePlanForExec(const NRealCompactionPlan& plan, const char* fn) {
  if (plan.T <= 0 || plan.N_full <= 0 || plan.N_pad <= 0 ||
      plan.N_pad > plan.N_full || plan.N_real < 0 ||
      plan.N_real > plan.N_pad) {
    throw std::invalid_argument(std::string(fn) + ": invalid compaction plan dims");
  }
  if (static_cast<int>(plan.real_indices.size()) != plan.N_pad) {
    throw std::invalid_argument(std::string(fn) +
                                ": plan.real_indices.size() != plan.N_pad");
  }
  if (plan.T > kMaxGridDim || plan.N_full > kMaxGridDim) {
    throw std::invalid_argument(std::string(fn) +
                                ": plan dims exceed Metal threadgroup grid limit");
  }
  for (int i = 0; i < plan.N_pad; ++i) {
    const int32_t oi = plan.real_indices[static_cast<size_t>(i)];
    if (oi < 0 || oi >= plan.N_full) {
      throw std::invalid_argument(std::string(fn) +
                                  ": plan.real_indices entry out of range");
    }
  }
}

mx::array MakeOrigIdxArray(const NRealCompactionPlan& plan) {
  return mx::array(plan.real_indices.data(), mx::Shape{plan.N_pad}, mx::int32);
}

// Builds inverse map inv[N_full] -> compact index in [0, N_real), or -1 for
// ALL inactive residues (both omitted slots and trailing align-pad slots) so
// single-pass scatter always zeros every inactive position deterministically.
mx::array MakeInvIdxArray(const NRealCompactionPlan& plan) {
  std::vector<int32_t> inv(static_cast<size_t>(plan.N_full), -1);
  const int map_count =
      std::min(plan.N_real, static_cast<int>(plan.real_indices.size()));
  for (int ci = 0; ci < map_count; ++ci) {
    const int32_t oi = plan.real_indices[static_cast<size_t>(ci)];
    if (oi >= 0 && oi < plan.N_full) {
      inv[static_cast<size_t>(oi)] = ci;
    }
  }
  return mx::array(inv.data(), mx::Shape{plan.N_full}, mx::int32);
}

struct M7CompactParams {
  int32_t T;
  int32_t S;       // unused for pair kernels
  int32_t N_full;
  int32_t N_eff;
  int32_t width;   // row width in vector units (u4, u2, bytes, or elements)
  int32_t zero_pad_after;  // >=0 zeros compact indices >= zero_pad_after (bwd cotangents)
};

static_assert(sizeof(M7CompactParams) == 24, "M7CompactParams ABI");

const std::string kM7CompactMslSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct M7CompactParams {
  int T;
  int S;
  int N_full;
  int N_eff;
  int width;
  int zero_pad_after;
};

kernel void m7_compact_copy_bytes(
    const device uchar* src [[buffer(0)]],
    device uchar* dst       [[buffer(1)]],
    constant uint64_t& n    [[buffer(2)]],
    uint3 tgid              [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]],
    uint3 num_tgs           [[threadgroups_per_grid]]) {
  const uint64_t tg_idx =
      uint64_t(tgid.y) * uint64_t(num_tgs.x) + uint64_t(tgid.x);
  const uint64_t base = (tg_idx * 256ul + uint64_t(tid)) * 16ul;
  if (base >= n) return;
  const uint64_t rem = n - base;
  if (rem >= 16ul) {
    #pragma unroll
    for (uint k = 0; k < 16u; ++k) {
      dst[base + uint64_t(k)] = src[base + uint64_t(k)];
    }
  } else {
    for (uint64_t k = 0; k < rem; ++k) {
      dst[base + k] = src[base + k];
    }
  }
}

// ---------------------------------------------------------------------------
// Pair gather / scatter: [T, N, N, C] (row_bytes = C * itemsize)
// ---------------------------------------------------------------------------

kernel void m7_gather_pair_u4(
    const device uint4* src     [[buffer(0)]],
    const device int* orig_idx  [[buffer(1)]],
    device uint4* dst           [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong cw = ulong(p.width);
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong row_elems = ne * cw;
  const ulong idx = ulong(tgid.x) * 256ul + ulong(tid);
  if (idx >= row_elems) return;
  const ulong ci = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong out_off = (t * ne + ci) * row_elems + idx;
  if (p.zero_pad_after >= 0 && ci >= ulong(p.zero_pad_after)) {
    dst[out_off] = uint4(0u);
    return;
  }
  const ulong cj = idx / cw;
  const ulong c4 = idx - cj * cw;
  if (p.zero_pad_after >= 0 && cj >= ulong(p.zero_pad_after)) {
    dst[out_off] = uint4(0u);
    return;
  }
  const ulong oi = ulong(uint(orig_idx[ci]));
  const ulong oj = ulong(uint(orig_idx[cj]));
  dst[out_off] = src[((t * nf + oi) * nf + oj) * cw + c4];
}

kernel void m7_scatter_pair_u4(
    const device uint4* src     [[buffer(0)]],
    const device int* inv_idx   [[buffer(1)]],
    device uint4* dst           [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong cw = ulong(p.width);
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong row_elems = nf * cw;
  const ulong idx = ulong(tgid.x) * 256ul + ulong(tid);
  if (idx >= row_elems) return;
  const ulong i = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong out_off = (t * nf + i) * row_elems + idx;
  const int ci = inv_idx[i];
  if (ci < 0) {
    dst[out_off] = uint4(0u);
    return;
  }
  const ulong j = idx / cw;
  const ulong c4 = idx - j * cw;
  const int cj = inv_idx[j];
  if (cj < 0) {
    dst[out_off] = uint4(0u);
    return;
  }
  dst[out_off] =
      src[((t * ne + ulong(uint(ci))) * ne + ulong(uint(cj))) * cw + c4];
}

kernel void m7_gather_pair_u2(
    const device uint2* src     [[buffer(0)]],
    const device int* orig_idx  [[buffer(1)]],
    device uint2* dst           [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong cw = ulong(p.width);
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong row_elems = ne * cw;
  const ulong idx = ulong(tgid.x) * 256ul + ulong(tid);
  if (idx >= row_elems) return;
  const ulong ci = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong out_off = (t * ne + ci) * row_elems + idx;
  if (p.zero_pad_after >= 0 && ci >= ulong(p.zero_pad_after)) {
    dst[out_off] = uint2(0u);
    return;
  }
  const ulong cj = idx / cw;
  const ulong c2 = idx - cj * cw;
  if (p.zero_pad_after >= 0 && cj >= ulong(p.zero_pad_after)) {
    dst[out_off] = uint2(0u);
    return;
  }
  const ulong oi = ulong(uint(orig_idx[ci]));
  const ulong oj = ulong(uint(orig_idx[cj]));
  dst[out_off] = src[((t * nf + oi) * nf + oj) * cw + c2];
}

kernel void m7_scatter_pair_u2(
    const device uint2* src     [[buffer(0)]],
    const device int* inv_idx   [[buffer(1)]],
    device uint2* dst           [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong cw = ulong(p.width);
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong row_elems = nf * cw;
  const ulong idx = ulong(tgid.x) * 256ul + ulong(tid);
  if (idx >= row_elems) return;
  const ulong i = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong out_off = (t * nf + i) * row_elems + idx;
  const int ci = inv_idx[i];
  if (ci < 0) {
    dst[out_off] = uint2(0u);
    return;
  }
  const ulong j = idx / cw;
  const ulong c2 = idx - j * cw;
  const int cj = inv_idx[j];
  if (cj < 0) {
    dst[out_off] = uint2(0u);
    return;
  }
  dst[out_off] =
      src[((t * ne + ulong(uint(ci))) * ne + ulong(uint(cj))) * cw + c2];
}

kernel void m7_gather_pair_u1(
    const device uchar* src     [[buffer(0)]],
    const device int* orig_idx  [[buffer(1)]],
    device uchar* dst           [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong cw = ulong(p.width);
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong row_elems = ne * cw;
  const ulong idx = ulong(tgid.x) * 256ul + ulong(tid);
  if (idx >= row_elems) return;
  const ulong ci = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong out_off = (t * ne + ci) * row_elems + idx;
  if (p.zero_pad_after >= 0 && ci >= ulong(p.zero_pad_after)) {
    dst[out_off] = uchar(0u);
    return;
  }
  const ulong cj = idx / cw;
  const ulong cb = idx - cj * cw;
  if (p.zero_pad_after >= 0 && cj >= ulong(p.zero_pad_after)) {
    dst[out_off] = uchar(0u);
    return;
  }
  const ulong oi = ulong(uint(orig_idx[ci]));
  const ulong oj = ulong(uint(orig_idx[cj]));
  dst[out_off] = src[((t * nf + oi) * nf + oj) * cw + cb];
}

kernel void m7_scatter_pair_u1(
    const device uchar* src     [[buffer(0)]],
    const device int* inv_idx   [[buffer(1)]],
    device uchar* dst           [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong cw = ulong(p.width);
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong row_elems = nf * cw;
  const ulong idx = ulong(tgid.x) * 256ul + ulong(tid);
  if (idx >= row_elems) return;
  const ulong i = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong out_off = (t * nf + i) * row_elems + idx;
  const int ci = inv_idx[i];
  if (ci < 0) {
    dst[out_off] = uchar(0u);
    return;
  }
  const ulong j = idx / cw;
  const ulong cb = idx - j * cw;
  const int cj = inv_idx[j];
  if (cj < 0) {
    dst[out_off] = uchar(0u);
    return;
  }
  dst[out_off] =
      src[((t * ne + ulong(uint(ci))) * ne + ulong(uint(cj))) * cw + cb];
}

// ---------------------------------------------------------------------------
// MSA gather / scatter: [T, S, N, C] (row_bytes = C * itemsize)
// ---------------------------------------------------------------------------

kernel void m7_gather_msa_u4(
    const device uint4* src     [[buffer(0)]],
    const device int* orig_idx  [[buffer(1)]],
    device uint4* dst           [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong cw = ulong(p.width);
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong s_cnt = ulong(p.S);
  const ulong row_elems = ne * cw;
  const ulong idx = ulong(tgid.x) * 256ul + ulong(tid);
  if (idx >= row_elems) return;
  const ulong s = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong ts = t * s_cnt + s;
  const ulong out_off = ts * row_elems + idx;
  const ulong cj = idx / cw;
  if (p.zero_pad_after >= 0 && cj >= ulong(p.zero_pad_after)) {
    dst[out_off] = uint4(0u);
    return;
  }
  const ulong c4 = idx - cj * cw;
  const ulong oj = ulong(uint(orig_idx[cj]));
  dst[out_off] = src[(ts * nf + oj) * cw + c4];
}

kernel void m7_scatter_msa_u4(
    const device uint4* src     [[buffer(0)]],
    const device int* inv_idx   [[buffer(1)]],
    device uint4* dst           [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong cw = ulong(p.width);
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong s_cnt = ulong(p.S);
  const ulong row_elems = nf * cw;
  const ulong idx = ulong(tgid.x) * 256ul + ulong(tid);
  if (idx >= row_elems) return;
  const ulong s = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong ts = t * s_cnt + s;
  const ulong out_off = ts * row_elems + idx;
  const ulong j = idx / cw;
  const int cj = inv_idx[j];
  if (cj < 0) {
    dst[out_off] = uint4(0u);
    return;
  }
  const ulong c4 = idx - j * cw;
  dst[out_off] = src[(ts * ne + ulong(uint(cj))) * cw + c4];
}

kernel void m7_gather_msa_u2(
    const device uint2* src     [[buffer(0)]],
    const device int* orig_idx  [[buffer(1)]],
    device uint2* dst           [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong cw = ulong(p.width);
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong s_cnt = ulong(p.S);
  const ulong row_elems = ne * cw;
  const ulong idx = ulong(tgid.x) * 256ul + ulong(tid);
  if (idx >= row_elems) return;
  const ulong s = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong ts = t * s_cnt + s;
  const ulong out_off = ts * row_elems + idx;
  const ulong cj = idx / cw;
  if (p.zero_pad_after >= 0 && cj >= ulong(p.zero_pad_after)) {
    dst[out_off] = uint2(0u);
    return;
  }
  const ulong c2 = idx - cj * cw;
  const ulong oj = ulong(uint(orig_idx[cj]));
  dst[out_off] = src[(ts * nf + oj) * cw + c2];
}

kernel void m7_scatter_msa_u2(
    const device uint2* src     [[buffer(0)]],
    const device int* inv_idx   [[buffer(1)]],
    device uint2* dst           [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong cw = ulong(p.width);
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong s_cnt = ulong(p.S);
  const ulong row_elems = nf * cw;
  const ulong idx = ulong(tgid.x) * 256ul + ulong(tid);
  if (idx >= row_elems) return;
  const ulong s = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong ts = t * s_cnt + s;
  const ulong out_off = ts * row_elems + idx;
  const ulong j = idx / cw;
  const int cj = inv_idx[j];
  if (cj < 0) {
    dst[out_off] = uint2(0u);
    return;
  }
  const ulong c2 = idx - j * cw;
  dst[out_off] = src[(ts * ne + ulong(uint(cj))) * cw + c2];
}

kernel void m7_gather_msa_u1(
    const device uchar* src     [[buffer(0)]],
    const device int* orig_idx  [[buffer(1)]],
    device uchar* dst           [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong cw = ulong(p.width);
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong s_cnt = ulong(p.S);
  const ulong row_elems = ne * cw;
  const ulong idx = ulong(tgid.x) * 256ul + ulong(tid);
  if (idx >= row_elems) return;
  const ulong s = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong ts = t * s_cnt + s;
  const ulong out_off = ts * row_elems + idx;
  const ulong cj = idx / cw;
  if (p.zero_pad_after >= 0 && cj >= ulong(p.zero_pad_after)) {
    dst[out_off] = uchar(0u);
    return;
  }
  const ulong cb = idx - cj * cw;
  const ulong oj = ulong(uint(orig_idx[cj]));
  dst[out_off] = src[(ts * nf + oj) * cw + cb];
}

kernel void m7_scatter_msa_u1(
    const device uchar* src     [[buffer(0)]],
    const device int* inv_idx   [[buffer(1)]],
    device uchar* dst           [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong cw = ulong(p.width);
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong s_cnt = ulong(p.S);
  const ulong row_elems = nf * cw;
  const ulong idx = ulong(tgid.x) * 256ul + ulong(tid);
  if (idx >= row_elems) return;
  const ulong s = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong ts = t * s_cnt + s;
  const ulong out_off = ts * row_elems + idx;
  const ulong j = idx / cw;
  const int cj = inv_idx[j];
  if (cj < 0) {
    dst[out_off] = uchar(0u);
    return;
  }
  const ulong cb = idx - j * cw;
  dst[out_off] = src[(ts * ne + ulong(uint(cj))) * cw + cb];
}

// ---------------------------------------------------------------------------
// 2D pair mask gather / scatter: [T, N, N] for 1/2/4-byte elements
// ---------------------------------------------------------------------------

kernel void m7_gather_mask_2d_b4(
    const device uint* src      [[buffer(0)]],
    const device int* orig_idx  [[buffer(1)]],
    device uint* dst            [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong cj = ulong(tgid.x) * 256ul + ulong(tid);
  if (cj >= ne) return;
  const ulong ci = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong oi = ulong(uint(orig_idx[ci]));
  const ulong oj = ulong(uint(orig_idx[cj]));
  dst[(t * ne + ci) * ne + cj] = src[(t * nf + oi) * nf + oj];
}

kernel void m7_scatter_mask_2d_b4(
    const device uint* src      [[buffer(0)]],
    const device int* inv_idx   [[buffer(1)]],
    device uint* dst            [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong j = ulong(tgid.x) * 256ul + ulong(tid);
  if (j >= nf) return;
  const ulong i = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong out_off = (t * nf + i) * nf + j;
  const int ci = inv_idx[i];
  const int cj = inv_idx[j];
  if (ci < 0 || cj < 0) {
    dst[out_off] = 0u;
    return;
  }
  dst[out_off] = src[(t * ne + ulong(uint(ci))) * ne + ulong(uint(cj))];
}

kernel void m7_gather_mask_2d_b2(
    const device ushort* src    [[buffer(0)]],
    const device int* orig_idx  [[buffer(1)]],
    device ushort* dst          [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong cj = ulong(tgid.x) * 256ul + ulong(tid);
  if (cj >= ne) return;
  const ulong ci = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong oi = ulong(uint(orig_idx[ci]));
  const ulong oj = ulong(uint(orig_idx[cj]));
  dst[(t * ne + ci) * ne + cj] = src[(t * nf + oi) * nf + oj];
}

kernel void m7_scatter_mask_2d_b2(
    const device ushort* src    [[buffer(0)]],
    const device int* inv_idx   [[buffer(1)]],
    device ushort* dst          [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong j = ulong(tgid.x) * 256ul + ulong(tid);
  if (j >= nf) return;
  const ulong i = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong out_off = (t * nf + i) * nf + j;
  const int ci = inv_idx[i];
  const int cj = inv_idx[j];
  if (ci < 0 || cj < 0) {
    dst[out_off] = ushort(0u);
    return;
  }
  dst[out_off] = src[(t * ne + ulong(uint(ci))) * ne + ulong(uint(cj))];
}

kernel void m7_gather_mask_2d_b1(
    const device uchar* src     [[buffer(0)]],
    const device int* orig_idx  [[buffer(1)]],
    device uchar* dst           [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong cj = ulong(tgid.x) * 256ul + ulong(tid);
  if (cj >= ne) return;
  const ulong ci = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong oi = ulong(uint(orig_idx[ci]));
  const ulong oj = ulong(uint(orig_idx[cj]));
  dst[(t * ne + ci) * ne + cj] = src[(t * nf + oi) * nf + oj];
}

kernel void m7_scatter_mask_2d_b1(
    const device uchar* src     [[buffer(0)]],
    const device int* inv_idx   [[buffer(1)]],
    device uchar* dst           [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong j = ulong(tgid.x) * 256ul + ulong(tid);
  if (j >= nf) return;
  const ulong i = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong out_off = (t * nf + i) * nf + j;
  const int ci = inv_idx[i];
  const int cj = inv_idx[j];
  if (ci < 0 || cj < 0) {
    dst[out_off] = uchar(0u);
    return;
  }
  dst[out_off] = src[(t * ne + ulong(uint(ci))) * ne + ulong(uint(cj))];
}

// ---------------------------------------------------------------------------
// MSA mask gather / scatter: [T, S, N] for 1/2/4-byte elements
// ---------------------------------------------------------------------------

kernel void m7_gather_mask_msa_b4(
    const device uint* src      [[buffer(0)]],
    const device int* orig_idx  [[buffer(1)]],
    device uint* dst            [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong s_cnt = ulong(p.S);
  const ulong cj = ulong(tgid.x) * 256ul + ulong(tid);
  if (cj >= ne) return;
  const ulong s = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong ts = t * s_cnt + s;
  const ulong oj = ulong(uint(orig_idx[cj]));
  dst[ts * ne + cj] = src[ts * nf + oj];
}

kernel void m7_scatter_mask_msa_b4(
    const device uint* src      [[buffer(0)]],
    const device int* inv_idx   [[buffer(1)]],
    device uint* dst            [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong s_cnt = ulong(p.S);
  const ulong j = ulong(tgid.x) * 256ul + ulong(tid);
  if (j >= nf) return;
  const ulong s = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong ts = t * s_cnt + s;
  const ulong out_off = ts * nf + j;
  const int cj = inv_idx[j];
  if (cj < 0) {
    dst[out_off] = 0u;
    return;
  }
  dst[out_off] = src[ts * ne + ulong(uint(cj))];
}

kernel void m7_gather_mask_msa_b2(
    const device ushort* src    [[buffer(0)]],
    const device int* orig_idx  [[buffer(1)]],
    device ushort* dst          [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong s_cnt = ulong(p.S);
  const ulong cj = ulong(tgid.x) * 256ul + ulong(tid);
  if (cj >= ne) return;
  const ulong s = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong ts = t * s_cnt + s;
  const ulong oj = ulong(uint(orig_idx[cj]));
  dst[ts * ne + cj] = src[ts * nf + oj];
}

kernel void m7_scatter_mask_msa_b2(
    const device ushort* src    [[buffer(0)]],
    const device int* inv_idx   [[buffer(1)]],
    device ushort* dst          [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong s_cnt = ulong(p.S);
  const ulong j = ulong(tgid.x) * 256ul + ulong(tid);
  if (j >= nf) return;
  const ulong s = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong ts = t * s_cnt + s;
  const ulong out_off = ts * nf + j;
  const int cj = inv_idx[j];
  if (cj < 0) {
    dst[out_off] = ushort(0u);
    return;
  }
  dst[out_off] = src[ts * ne + ulong(uint(cj))];
}

kernel void m7_gather_mask_msa_b1(
    const device uchar* src     [[buffer(0)]],
    const device int* orig_idx  [[buffer(1)]],
    device uchar* dst           [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong s_cnt = ulong(p.S);
  const ulong cj = ulong(tgid.x) * 256ul + ulong(tid);
  if (cj >= ne) return;
  const ulong s = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong ts = t * s_cnt + s;
  const ulong oj = ulong(uint(orig_idx[cj]));
  dst[ts * ne + cj] = src[ts * nf + oj];
}

kernel void m7_scatter_mask_msa_b1(
    const device uchar* src     [[buffer(0)]],
    const device int* inv_idx   [[buffer(1)]],
    device uchar* dst           [[buffer(2)]],
    constant M7CompactParams& p [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
  const ulong ne = ulong(p.N_eff);
  const ulong nf = ulong(p.N_full);
  const ulong s_cnt = ulong(p.S);
  const ulong j = ulong(tgid.x) * 256ul + ulong(tid);
  if (j >= nf) return;
  const ulong s = ulong(tgid.y);
  const ulong t = ulong(tgid.z);
  const ulong ts = t * s_cnt + s;
  const ulong out_off = ts * nf + j;
  const int cj = inv_idx[j];
  if (cj < 0) {
    dst[out_off] = uchar(0u);
    return;
  }
  dst[out_off] = src[ts * ne + ulong(uint(cj))];
}
)MSL";

inline mx::array AlignInEncoder(mx::metal::CommandEncoder& enc,
                                mx::Stream s,
                                const mx::array& a,
                                size_t align_bytes,
                                std::vector<mx::array>& temps,
                                bool* copied_any) {
  if (align_bytes <= 1 ||
      (static_cast<size_t>(a.offset()) & (align_bytes - 1)) == 0) {
    return a;
  }
  mx::array tmp = ZeroCopyPrimitive::AllocTemp(a.shape(), a.dtype());
  const uint64_t nbytes = static_cast<uint64_t>(a.nbytes());
  if (nbytes > 0) {
    constexpr uint64_t kMaxCopyBytes = 16ULL << 30;
    if (nbytes > kMaxCopyBytes) {
      throw std::invalid_argument(
          "M7NRealCompact: misaligned copy exceeds 16 GiB limit");
    }
    const uint64_t total_threads = (nbytes + 15ULL) / 16ULL;
    const uint64_t total_tgs = (total_threads + 255ULL) / 256ULL;
    const unsigned long gx = static_cast<unsigned long>(
        std::min<uint64_t>(total_tgs, 4096ULL));
    const unsigned long gy = static_cast<unsigned long>(
        (total_tgs + gx - 1ULL) / gx);
    if (gy > kMaxGridDim) {
      throw std::invalid_argument(
          "M7NRealCompact: misaligned copy grid exceeds Metal limit");
    }
    auto* copy_pso = GetOrCompileKernel(s, kM7CompactLibName, kM7CompactMslSrc,
                                        "m7_compact_copy_bytes");
    SetPso(enc, copy_pso);
    enc.set_input_array(a, 0);
    enc.set_output_array(tmp, 1);
    SetBytes(enc, &nbytes, sizeof(nbytes), 2);
    DispatchThreadgroups(enc, gx, gy, 1ul, 256, 1, 1);
    *copied_any = true;
  }
  temps.push_back(tmp);
  return tmp;
}

enum class CompactKernelKind : uint8_t {
  kGatherPair,
  kScatterPair,
  kGatherMsa,
  kScatterMsa,
  kGatherMask2D,
  kScatterMask2D,
  kGatherMaskMsa,
  kScatterMaskMsa,
};

struct KernelSpec {
  const char* name;
  size_t align_bytes;
  int32_t width;
  unsigned long gx;
  unsigned long gy;
  unsigned long gz;
};

KernelSpec ResolveKernelSpec(CompactKernelKind kind,
                             int T,
                             int S,
                             int N_full,
                             int N_eff,
                             int row_bytes) {
  KernelSpec spec{};
  spec.gz = static_cast<unsigned long>(T);
  const bool is_scatter =
      (kind == CompactKernelKind::kScatterPair ||
       kind == CompactKernelKind::kScatterMsa ||
       kind == CompactKernelKind::kScatterMask2D ||
       kind == CompactKernelKind::kScatterMaskMsa);
  const unsigned long n_out = static_cast<unsigned long>(is_scatter ? N_full : N_eff);

  if (kind == CompactKernelKind::kGatherPair ||
      kind == CompactKernelKind::kScatterPair ||
      kind == CompactKernelKind::kGatherMsa ||
      kind == CompactKernelKind::kScatterMsa) {
    const bool is_pair = (kind == CompactKernelKind::kGatherPair ||
                          kind == CompactKernelKind::kScatterPair);
    if ((row_bytes % 16) == 0) {
      spec.name = is_pair ? (is_scatter ? "m7_scatter_pair_u4" : "m7_gather_pair_u4")
                          : (is_scatter ? "m7_scatter_msa_u4" : "m7_gather_msa_u4");
      spec.align_bytes = 16;
      spec.width = row_bytes / 16;
    } else if ((row_bytes % 8) == 0) {
      spec.name = is_pair ? (is_scatter ? "m7_scatter_pair_u2" : "m7_gather_pair_u2")
                          : (is_scatter ? "m7_scatter_msa_u2" : "m7_gather_msa_u2");
      spec.align_bytes = 8;
      spec.width = row_bytes / 8;
    } else {
      spec.name = is_pair ? (is_scatter ? "m7_scatter_pair_u1" : "m7_gather_pair_u1")
                          : (is_scatter ? "m7_scatter_msa_u1" : "m7_gather_msa_u1");
      spec.align_bytes = 1;
      spec.width = row_bytes;
    }
    const unsigned long total_x = n_out * static_cast<unsigned long>(spec.width);
    spec.gx = (total_x + 255ul) / 256ul;
    spec.gy = is_pair ? n_out : static_cast<unsigned long>(S);
    return spec;
  }

  const bool is_2d = (kind == CompactKernelKind::kGatherMask2D ||
                      kind == CompactKernelKind::kScatterMask2D);
  if (row_bytes == 4) {
    spec.name = is_2d ? (is_scatter ? "m7_scatter_mask_2d_b4" : "m7_gather_mask_2d_b4")
                      : (is_scatter ? "m7_scatter_mask_msa_b4" : "m7_gather_mask_msa_b4");
    spec.align_bytes = 4;
    spec.width = 1;
  } else if (row_bytes == 2) {
    spec.name = is_2d ? (is_scatter ? "m7_scatter_mask_2d_b2" : "m7_gather_mask_2d_b2")
                      : (is_scatter ? "m7_scatter_mask_msa_b2" : "m7_gather_mask_msa_b2");
    spec.align_bytes = 2;
    spec.width = 1;
  } else if (row_bytes == 1) {
    spec.name = is_2d ? (is_scatter ? "m7_scatter_mask_2d_b1" : "m7_gather_mask_2d_b1")
                      : (is_scatter ? "m7_scatter_mask_msa_b1" : "m7_gather_mask_msa_b1");
    spec.align_bytes = 1;
    spec.width = 1;
  } else {
    throw std::invalid_argument("M7NRealCompact: unsupported mask element size " +
                                std::to_string(row_bytes));
  }
  spec.gx = (n_out + 255ul) / 256ul;
  spec.gy = is_2d ? n_out : static_cast<unsigned long>(S);
  return spec;
}

class NRealCompactPrimitive : public ZeroCopyPrimitive {
 public:
  NRealCompactPrimitive(mx::Stream s,
                        CompactKernelKind kind,
                        M7CompactParams p,
                        int row_bytes)
      : ZeroCopyPrimitive(s), kind_(kind), p_(p), row_bytes_(row_bytes) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    if (outputs[0].nbytes() == 0) return;

    const KernelSpec spec =
        ResolveKernelSpec(kind_, p_.T, p_.S, p_.N_full, p_.N_eff, row_bytes_);
    if (spec.gx == 0 || spec.gy == 0 || spec.gz == 0) return;
    if (spec.gx > kMaxGridDim || spec.gy > kMaxGridDim || spec.gz > kMaxGridDim) {
      throw std::invalid_argument(
          "NRealCompactPrimitive: dispatch grid exceeds Metal limit");
    }

    M7CompactParams params = p_;
    params.width = spec.width;

    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool copied_any = false;
    mx::array src =
        AlignInEncoder(enc, stream(), inputs[0], spec.align_bytes, temps, &copied_any);
    mx::array idx =
        AlignInEncoder(enc, stream(), inputs[1], 4, temps, &copied_any);
    if (copied_any) {
      enc.barrier();
    }

    auto* pso =
        GetOrCompileKernel(stream(), kM7CompactLibName, kM7CompactMslSrc, spec.name);
    SetPso(enc, pso);
    enc.set_input_array(src, 0);
    enc.set_input_array(idx, 1);
    enc.set_output_array(outputs[0], 2);
    SetBytes(enc, &params, sizeof(params), 3);
    DispatchThreadgroups(enc, spec.gx, spec.gy, spec.gz, 256, 1, 1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "M7NRealCompact"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const NRealCompactPrimitive*>(&other);
    return o && kind_ == o->kind_ && row_bytes_ == o->row_bytes_ &&
           std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  CompactKernelKind kind_;
  M7CompactParams p_;
  int row_bytes_;
};

mx::array LaunchCompact(CompactKernelKind kind,
                        const mx::array& src,
                        const mx::array& idx_i32,
                        const mx::Shape& out_shape,
                        int T,
                        int S,
                        int N_full,
                        int N_eff,
                        int row_bytes,
                        int32_t zero_pad_after = -1) {
  mx::array src_c = mx::contiguous(src);
  mx::array idx_c = (idx_i32.dtype() == mx::int32)
                        ? mx::contiguous(idx_i32)
                        : mx::contiguous(mx::astype(idx_i32, mx::int32));
  if (out_shape.empty()) return src_c;
  for (int d : out_shape) {
    if (d == 0) return mx::zeros(out_shape, src_c.dtype());
  }
  M7CompactParams p{};
  p.T = T;
  p.S = S;
  p.N_full = N_full;
  p.N_eff = N_eff;
  p.width = 0;
  p.zero_pad_after = zero_pad_after;
  auto stream = mx::default_stream(mx::Device::gpu);
  return mx::array::make_arrays(
      {out_shape}, {src_c.dtype()},
      std::make_shared<NRealCompactPrimitive>(stream, kind, p, row_bytes),
      {src_c, idx_c})[0];
}

mx::array GatherPairImpl(const mx::array& a,
                         const mx::array& orig_idx,
                         const NRealCompactionPlan& plan,
                         bool prefix,
                         bool zero_pad) {
  const bool is_4d = (a.ndim() == 4);
  const int T_in = is_4d ? a.shape(0) : 1;
  const int lead = is_4d ? 1 : 0;
  const int C = a.shape(lead + 2);
  const int N_eff = plan.N_pad;
  const bool need_zero_pad = zero_pad && (plan.N_real < N_eff);
  if (prefix && !need_zero_pad) {
    if (is_4d) {
      return mx::contiguous(
          mx::slice(a, {0, 0, 0, 0}, {T_in, N_eff, N_eff, C}));
    }
    return mx::contiguous(mx::slice(a, {0, 0, 0}, {N_eff, N_eff, C}));
  }
  const mx::Shape out_shape = is_4d ? mx::Shape{T_in, N_eff, N_eff, C}
                                    : mx::Shape{N_eff, N_eff, C};
  const int row_bytes = C * static_cast<int>(a.itemsize());
  return LaunchCompact(CompactKernelKind::kGatherPair, a, orig_idx, out_shape,
                       T_in, 1, plan.N_full, N_eff, row_bytes,
                       need_zero_pad ? plan.N_real : -1);
}

mx::array GatherMsaImpl(const mx::array& a,
                        const mx::array& orig_idx,
                        const NRealCompactionPlan& plan,
                        bool prefix,
                        bool zero_pad) {
  const bool is_4d = (a.ndim() == 4);
  const int T_in = is_4d ? a.shape(0) : 1;
  const int lead = is_4d ? 1 : 0;
  const int S = a.shape(lead + 0);
  const int C = a.shape(lead + 2);
  const int N_eff = plan.N_pad;
  const bool need_zero_pad = zero_pad && (plan.N_real < N_eff);
  if (prefix && !need_zero_pad) {
    if (is_4d) {
      return mx::contiguous(mx::slice(a, {0, 0, 0, 0}, {T_in, S, N_eff, C}));
    }
    return mx::contiguous(mx::slice(a, {0, 0, 0}, {S, N_eff, C}));
  }
  const mx::Shape out_shape =
      is_4d ? mx::Shape{T_in, S, N_eff, C} : mx::Shape{S, N_eff, C};
  const int row_bytes = C * static_cast<int>(a.itemsize());
  return LaunchCompact(CompactKernelKind::kGatherMsa, a, orig_idx, out_shape,
                       T_in, S, plan.N_full, N_eff, row_bytes,
                       need_zero_pad ? plan.N_real : -1);
}

mx::array GatherMask2DImpl(const mx::array& a,
                           const mx::array& orig_idx,
                           const NRealCompactionPlan& plan,
                           bool prefix) {
  const bool is_3d = (a.ndim() == 3);
  const int T_in = is_3d ? a.shape(0) : 1;
  const int N_eff = plan.N_pad;
  if (prefix) {
    if (is_3d) {
      return mx::contiguous(mx::slice(a, {0, 0, 0}, {T_in, N_eff, N_eff}));
    }
    return mx::contiguous(mx::slice(a, {0, 0}, {N_eff, N_eff}));
  }
  const mx::Shape out_shape =
      is_3d ? mx::Shape{T_in, N_eff, N_eff} : mx::Shape{N_eff, N_eff};
  return LaunchCompact(CompactKernelKind::kGatherMask2D, a, orig_idx, out_shape,
                       T_in, 1, plan.N_full, N_eff,
                       static_cast<int>(a.itemsize()));
}

mx::array GatherMaskMsaImpl(const mx::array& a,
                            const mx::array& orig_idx,
                            const NRealCompactionPlan& plan,
                            bool prefix) {
  const bool is_3d = (a.ndim() == 3);
  const int T_in = is_3d ? a.shape(0) : 1;
  const int lead = is_3d ? 1 : 0;
  const int S = a.shape(lead + 0);
  const int N_eff = plan.N_pad;
  if (prefix) {
    if (is_3d) {
      return mx::contiguous(mx::slice(a, {0, 0, 0}, {T_in, S, N_eff}));
    }
    return mx::contiguous(mx::slice(a, {0, 0}, {S, N_eff}));
  }
  const mx::Shape out_shape =
      is_3d ? mx::Shape{T_in, S, N_eff} : mx::Shape{S, N_eff};
  return LaunchCompact(CompactKernelKind::kGatherMaskMsa, a, orig_idx,
                       out_shape, T_in, S, plan.N_full, N_eff,
                       static_cast<int>(a.itemsize()));
}

bool MatchesEvoTrunkSignature(const std::vector<mx::array>& inputs,
                              int T,
                              int N) {
  // Covers 4-arg subset, 7-arg T0 fwd, 8-arg GradFwd/T0, and 9-arg GradBwd.
  const size_t n_in = inputs.size();
  if (n_in != 4 && n_in != 7 && n_in != 8 && n_in != 9) return false;
  const auto& msa = inputs[0];
  const auto& pair = inputs[1];
  const auto& mm = inputs[2];
  const auto& pm = inputs[3];
  const bool batched = (msa.ndim() == 4);
  if ((!batched && msa.ndim() != 3) || pair.ndim() != msa.ndim()) return false;
  const int lead = batched ? 1 : 0;
  const int S = msa.shape(lead + 0);
  if (msa.shape(lead + 1) != N || msa.shape(lead + 2) != 256) return false;
  if (batched && (msa.shape(0) != 1 && msa.shape(0) != T)) return false;
  if (pair.shape(lead + 0) != N || pair.shape(lead + 1) != N ||
      pair.shape(lead + 2) != 128) {
    return false;
  }
  if (batched && (pair.shape(0) != 1 && pair.shape(0) != T)) return false;
  if (mm.ndim() == 2) {
    if (mm.shape(0) != S || mm.shape(1) != N) return false;
  } else if (mm.ndim() == 3) {
    if ((mm.shape(0) != 1 && mm.shape(0) != T) || mm.shape(1) != S ||
        mm.shape(2) != N) {
      return false;
    }
  } else {
    return false;
  }
  if (pm.ndim() == 2) {
    if (pm.shape(0) != N || pm.shape(1) != N) return false;
  } else if (pm.ndim() == 3) {
    if ((pm.shape(0) != 1 && pm.shape(0) != T) || pm.shape(1) != N ||
        pm.shape(2) != N) {
      return false;
    }
  } else {
    return false;
  }
  return true;
}

bool MatchesTwoCotangentSignature(const std::vector<mx::array>& inputs,
                                  int T,
                                  int N) {
  if (inputs.size() != 2) return false;
  const auto& d_msa = inputs[0];
  const auto& d_pair = inputs[1];
  const bool batched = (d_msa.ndim() == 4);
  if ((!batched && d_msa.ndim() != 3) || d_pair.ndim() != d_msa.ndim()) {
    return false;
  }
  const int lead = batched ? 1 : 0;
  if (d_msa.shape(lead + 1) != N || d_msa.shape(lead + 2) != 256) return false;
  if (batched && (d_msa.shape(0) != 1 && d_msa.shape(0) != T)) return false;
  if (d_pair.shape(lead + 0) != N || d_pair.shape(lead + 1) != N ||
      d_pair.shape(lead + 2) != 128) {
    return false;
  }
  if (batched && (d_pair.shape(0) != 1 && d_pair.shape(0) != T)) return false;
  return true;
}

bool IsPackedRowMajor3DOr2D(const mx::array& a, int T, int D1, int D2) {
  if (a.ndim() == 2) {
    return a.shape(0) == D1 && a.shape(1) == D2 && a.strides(1) == 1 &&
           (D1 <= 1 || a.strides(0) == static_cast<int64_t>(D2));
  }
  if (a.ndim() == 3) {
    return a.shape(0) == T && a.shape(1) == D1 && a.shape(2) == D2 &&
           a.strides(2) == 1 &&
           (D1 <= 1 || a.strides(1) == static_cast<int64_t>(D2)) &&
           (T <= 1 ||
            a.strides(0) ==
                static_cast<int64_t>(D1) * static_cast<int64_t>(D2));
  }
  return false;
}

bool IsBroadcastDim0Packed(const mx::array& a, int T, int D1, int D2) {
  return a.ndim() == 3 && T > 1 && a.shape(0) == T && a.shape(1) == D1 &&
         a.shape(2) == D2 && a.strides(0) == 0 && a.strides(2) == 1 &&
         (D1 <= 1 || a.strides(1) == static_cast<int64_t>(D2));
}

// Exact IEEE-754 float32 scan verifying every element is +/-0.0f or +1.0f
// (rejecting NaN, Inf, negative non-zero, subnormal, and fractional values).
//   +0.0f -> 0x00000000u, -0.0f -> 0x80000000u, +1.0f -> 0x3F800000u.
// Reads through uint8_t* with vld1q_u8 / std::memcpy to avoid strict-aliasing
// and unaligned-load UB on any slice offset.
bool ScanPairMaskBytes(const uint8_t* base,
                       int T_eff,
                       size_t n_u,
                       uint32_t* row_active,
                       uint32_t* col_active) {
#if defined(__ARM_NEON)
  const uint32x4_t v_abs_mask = vdupq_n_u32(0x7FFFFFFFu);
  const uint32x4_t v_zero = vdupq_n_u32(0u);
  const uint32x4_t v_one = vdupq_n_u32(0x3F800000u);
#endif
  const size_t row_bytes = n_u * sizeof(uint32_t);
  const size_t slice_bytes = n_u * row_bytes;
  for (int t = 0; t < T_eff; ++t) {
    const uint8_t* base_t = base + static_cast<size_t>(t) * slice_bytes;
    for (size_t i = 0; i < n_u; ++i) {
      const uint8_t* row = base_t + i * row_bytes;
      uint32_t r_any = row_active[i];
      uint32_t bad = 0u;
      size_t j = 0;
#if defined(__ARM_NEON)
      uint32x4_t v_bad = v_zero;
      uint32x4_t v_row = v_zero;
      for (; j + 8 <= n_u; j += 8) {
        const uint32x4_t v0 =
            vreinterpretq_u32_u8(vld1q_u8(row + j * sizeof(uint32_t)));
        const uint32x4_t z0 = vceqq_u32(vandq_u32(v0, v_abs_mask), v_zero);
        const uint32x4_t o0 = vceqq_u32(v0, v_one);
        v_bad = vorrq_u32(v_bad, vmvnq_u32(vorrq_u32(z0, o0)));
        v_row = vorrq_u32(v_row, o0);
        vst1q_u32(col_active + j, vorrq_u32(vld1q_u32(col_active + j), o0));

        const uint32x4_t v1 =
            vreinterpretq_u32_u8(vld1q_u8(row + (j + 4) * sizeof(uint32_t)));
        const uint32x4_t z1 = vceqq_u32(vandq_u32(v1, v_abs_mask), v_zero);
        const uint32x4_t o1 = vceqq_u32(v1, v_one);
        v_bad = vorrq_u32(v_bad, vmvnq_u32(vorrq_u32(z1, o1)));
        v_row = vorrq_u32(v_row, o1);
        vst1q_u32(col_active + j + 4,
                  vorrq_u32(vld1q_u32(col_active + j + 4), o1));
      }
      for (; j + 4 <= n_u; j += 4) {
        const uint32x4_t v =
            vreinterpretq_u32_u8(vld1q_u8(row + j * sizeof(uint32_t)));
        const uint32x4_t z = vceqq_u32(vandq_u32(v, v_abs_mask), v_zero);
        const uint32x4_t o = vceqq_u32(v, v_one);
        v_bad = vorrq_u32(v_bad, vmvnq_u32(vorrq_u32(z, o)));
        v_row = vorrq_u32(v_row, o);
        vst1q_u32(col_active + j, vorrq_u32(vld1q_u32(col_active + j), o));
      }
      bad |= vmaxvq_u32(v_bad);
      r_any |= vmaxvq_u32(v_row);
#endif
      for (; j < n_u; ++j) {
        uint32_t u = 0u;
        std::memcpy(&u, row + j * sizeof(uint32_t), sizeof(u));
        const bool is_z = (u & 0x7FFFFFFFu) == 0u;
        const bool is_o = (u == 0x3F800000u);
        if (!(is_z || is_o)) {
          bad = 1u;
        }
        if (is_o) {
          r_any = 0xFFFFFFFFu;
          col_active[j] = 0xFFFFFFFFu;
        }
      }
      if (bad != 0u) return false;
      row_active[i] = r_any;
    }
  }
  return true;
}

bool ScanMsaMaskBytes(const uint8_t* base,
                      size_t rows,
                      size_t n_u,
                      const uint32_t* is_inactive) {
#if defined(__ARM_NEON)
  const uint32x4_t v_abs_mask = vdupq_n_u32(0x7FFFFFFFu);
  const uint32x4_t v_zero = vdupq_n_u32(0u);
  const uint32x4_t v_one = vdupq_n_u32(0x3F800000u);
#endif
  const size_t row_bytes = n_u * sizeof(uint32_t);
  for (size_t r = 0; r < rows; ++r) {
    const uint8_t* row = base + r * row_bytes;
    uint32_t bad = 0u;
    size_t j = 0;
#if defined(__ARM_NEON)
    uint32x4_t v_bad = v_zero;
    for (; j + 8 <= n_u; j += 8) {
      const uint32x4_t v0 =
          vreinterpretq_u32_u8(vld1q_u8(row + j * sizeof(uint32_t)));
      const uint32x4_t z0 = vceqq_u32(vandq_u32(v0, v_abs_mask), v_zero);
      const uint32x4_t o0 = vceqq_u32(v0, v_one);
      const uint32x4_t in0 = vld1q_u32(is_inactive + j);
      v_bad = vorrq_u32(v_bad, vmvnq_u32(vorrq_u32(z0, o0)));
      v_bad = vorrq_u32(v_bad, vandq_u32(o0, in0));

      const uint32x4_t v1 =
          vreinterpretq_u32_u8(vld1q_u8(row + (j + 4) * sizeof(uint32_t)));
      const uint32x4_t z1 = vceqq_u32(vandq_u32(v1, v_abs_mask), v_zero);
      const uint32x4_t o1 = vceqq_u32(v1, v_one);
      const uint32x4_t in1 = vld1q_u32(is_inactive + j + 4);
      v_bad = vorrq_u32(v_bad, vmvnq_u32(vorrq_u32(z1, o1)));
      v_bad = vorrq_u32(v_bad, vandq_u32(o1, in1));
    }
    for (; j + 4 <= n_u; j += 4) {
      const uint32x4_t v =
          vreinterpretq_u32_u8(vld1q_u8(row + j * sizeof(uint32_t)));
      const uint32x4_t z = vceqq_u32(vandq_u32(v, v_abs_mask), v_zero);
      const uint32x4_t o = vceqq_u32(v, v_one);
      const uint32x4_t inact = vld1q_u32(is_inactive + j);
      v_bad = vorrq_u32(v_bad, vmvnq_u32(vorrq_u32(z, o)));
      v_bad = vorrq_u32(v_bad, vandq_u32(o, inact));
    }
    bad |= vmaxvq_u32(v_bad);
#endif
    for (; j < n_u; ++j) {
      uint32_t u = 0u;
      std::memcpy(&u, row + j * sizeof(uint32_t), sizeof(u));
      const bool is_z = (u & 0x7FFFFFFFu) == 0u;
      const bool is_o = (u == 0x3F800000u);
      if (!(is_z || is_o) || (is_inactive[j] != 0u && is_o)) {
        bad = 1u;
      }
    }
    if (bad != 0u) return false;
  }
  return true;
}

// Evaluates before inspecting strides because MLX assigns provisional row-major
// strides to unevaluated lazy arrays (e.g., broadcast_to before eval).
mx::array ResolveEvaluatedMaskF32(const mx::array& src,
                                  bool fast_m9,
                                  int T_dim,
                                  int D1,
                                  int D2,
                                  bool* out_bcast_dim0) {
  *out_bcast_dim0 = false;
  const bool is_f32 = (src.dtype() == mx::float32);
  if (!fast_m9) {
    mx::array arr =
        is_f32 ? mx::contiguous(src)
               : mx::contiguous(mx::astype(src, mx::float32));
    mx::eval(arr);
    return arr;
  }
  if (!is_f32) {
    mx::array arr = mx::contiguous(mx::astype(src, mx::float32));
    if (!arr.is_available()) mx::eval(arr);
    return arr;
  }
  mx::array tmp = src;
  if (!tmp.is_available()) {
    mx::eval(tmp);
  }
  if (IsBroadcastDim0Packed(tmp, T_dim, D1, D2)) {
    *out_bcast_dim0 = true;
    return tmp;
  }
  if (IsPackedRowMajor3DOr2D(tmp, T_dim, D1, D2)) {
    return tmp;
  }
  mx::array c = mx::contiguous(tmp);
  if (!c.is_available()) {
    mx::eval(c);
  }
  return c;
}

}  // namespace

bool M7NRealCompactAvailable() { return true; }

bool M7NRealCompactEnabled() {
  if (!M7NRealCompactAvailable()) return false;
  const char* s = std::getenv("METALJAX_NREAL_COMPACT");
  return (!s || !*s || std::strcmp(s, "0") != 0);
}

NRealCompactionPlan AnalyzeNRealCompaction(const mx::array& pair_mask,
                                           int T,
                                           int N_full) {
  NRealCompactionPlan plan{};
  plan.active = false;
  plan.T = T;
  plan.N_full = N_full;
  plan.N_real = N_full;
  plan.N_pad = N_full;

  if (!M7NRealCompactEnabled() || T <= 0 || N_full < kMinCompactedN ||
      N_full > kMaxGridDim || T > kMaxGridDim) {
    return plan;
  }

  int T_pm = 1;
  if (pair_mask.ndim() == 2) {
    if (pair_mask.shape(0) != N_full || pair_mask.shape(1) != N_full) {
      return plan;
    }
    T_pm = 1;
  } else if (pair_mask.ndim() == 3) {
    if ((pair_mask.shape(0) != 1 && pair_mask.shape(0) != T) ||
        pair_mask.shape(1) != N_full || pair_mask.shape(2) != N_full) {
      return plan;
    }
    T_pm = pair_mask.shape(0);
  } else {
    return plan;
  }

  const bool fast_m9 = M9CompactTplBudgetEnvEnabled();
  bool bcast_dim0 = false;
  mx::array pm = ResolveEvaluatedMaskF32(pair_mask, fast_m9, T_pm, N_full,
                                         N_full, &bcast_dim0);
  const uint8_t* raw = reinterpret_cast<const uint8_t*>(pm.data<char>());
  const int T_eff = bcast_dim0 ? 1 : T_pm;
  const size_t n_u = static_cast<size_t>(N_full);
  const size_t nn = n_u * n_u;

  std::vector<int32_t> active_idx;
  std::vector<int32_t> inactive_idx;
  active_idx.reserve(n_u);
  inactive_idx.reserve(n_u);

  if (fast_m9) {
    std::vector<uint32_t> row_active(n_u, 0u);
    std::vector<uint32_t> col_active(n_u, 0u);
    if (!ScanPairMaskBytes(raw, T_eff, n_u, row_active.data(),
                           col_active.data())) {
      return plan;
    }
    for (int k = 0; k < N_full; ++k) {
      const size_t ku = static_cast<size_t>(k);
      if (row_active[ku] | col_active[ku]) {
        active_idx.push_back(k);
      } else {
        inactive_idx.push_back(k);
      }
    }
  } else {
    std::vector<uint8_t> row_active(n_u, 0);
    std::vector<uint8_t> col_active(n_u, 0);
    for (int t = 0; t < T_eff; ++t) {
      const uint8_t* base_t =
          raw + static_cast<size_t>(t) * nn * sizeof(float);
      for (size_t i = 0; i < n_u; ++i) {
        const uint8_t* row = base_t + i * n_u * sizeof(float);
        uint8_t r_any = row_active[i];
        for (size_t j = 0; j < n_u; ++j) {
          float v = 0.0f;
          std::memcpy(&v, row + j * sizeof(float), sizeof(v));
          // Strictly reject NaN, Inf, negative, and fractional mask weights.
          if (!(v == 0.0f || v == 1.0f)) {
            return plan;
          }
          const uint8_t nz = (v != 0.0f) ? 1u : 0u;
          r_any |= nz;
          col_active[j] |= nz;
        }
        row_active[i] = r_any;
      }
    }
    for (int k = 0; k < N_full; ++k) {
      const size_t ku = static_cast<size_t>(k);
      if (row_active[ku] || col_active[ku]) {
        active_idx.push_back(k);
      } else {
        inactive_idx.push_back(k);
      }
    }
  }

  const int N_real = static_cast<int>(active_idx.size());
  plan.N_real = N_real;
  if (N_real == 0) {
    return plan;
  }

  const int align_n = ResolveNRealAlign();
  const int N_eff =
      std::min(N_full, ((N_real + align_n - 1) / align_n) * align_n);
  if (N_eff >= N_full || N_eff < kMinCompactedN) {
    return plan;
  }

  plan.real_indices.reserve(static_cast<size_t>(N_eff));
  for (int32_t k : active_idx) {
    plan.real_indices.push_back(k);
  }
  const int need_pad = N_eff - N_real;
  for (int p_i = 0; p_i < need_pad; ++p_i) {
    plan.real_indices.push_back(inactive_idx[static_cast<size_t>(p_i)]);
  }
  plan.N_pad = N_eff;
  plan.active = true;
  return plan;
}

bool ValidateMsaMaskForCompaction(const mx::array& msa_mask,
                                  const NRealCompactionPlan& plan) {
  if (!plan.active || plan.T <= 0 || plan.N_full <= 0 || plan.N_real < 0 ||
      plan.N_pad < plan.N_real || plan.N_pad > plan.N_full ||
      static_cast<int>(plan.real_indices.size()) != plan.N_pad) {
    return false;
  }

  int T_mm = 1;
  int S = 0;
  if (msa_mask.ndim() == 2) {
    if (msa_mask.shape(1) != plan.N_full) return false;
    S = msa_mask.shape(0);
    T_mm = 1;
  } else if (msa_mask.ndim() == 3) {
    if ((msa_mask.shape(0) != 1 && msa_mask.shape(0) != plan.T) ||
        msa_mask.shape(2) != plan.N_full) {
      return false;
    }
    T_mm = msa_mask.shape(0);
    S = msa_mask.shape(1);
  } else {
    return false;
  }
  if (S < 0) return false;

  std::vector<uint8_t> is_active(static_cast<size_t>(plan.N_full), 0);
  for (int ci = 0; ci < plan.N_real; ++ci) {
    const int32_t oi = plan.real_indices[static_cast<size_t>(ci)];
    if (oi < 0 || oi >= plan.N_full || is_active[static_cast<size_t>(oi)]) {
      return false;
    }
    is_active[static_cast<size_t>(oi)] = 1u;
  }

  const bool fast_m9 = M9CompactTplBudgetEnvEnabled();
  bool bcast_dim0 = false;
  mx::array mm = ResolveEvaluatedMaskF32(msa_mask, fast_m9, T_mm, S,
                                         plan.N_full, &bcast_dim0);
  const uint8_t* raw = reinterpret_cast<const uint8_t*>(mm.data<char>());
  const size_t n_u = static_cast<size_t>(plan.N_full);
  const size_t rows =
      static_cast<size_t>(bcast_dim0 ? 1 : T_mm) * static_cast<size_t>(S);

  if (fast_m9) {
    std::vector<uint32_t> is_inactive(n_u, 0xFFFFFFFFu);
    for (int ci = 0; ci < plan.N_real; ++ci) {
      is_inactive[static_cast<size_t>(plan.real_indices[static_cast<size_t>(ci)])] = 0u;
    }
    return ScanMsaMaskBytes(raw, rows, n_u, is_inactive.data());
  }

  for (size_t r = 0; r < rows; ++r) {
    const uint8_t* row = raw + r * n_u * sizeof(float);
    for (size_t j = 0; j < n_u; ++j) {
      float v = 0.0f;
      std::memcpy(&v, row + j * sizeof(float), sizeof(v));
      // Reject NaN, Inf, negative, and fractional mask weights.
      if (!(v == 0.0f || v == 1.0f)) {
        return false;
      }
      // Every globally inactive residue (including align-pad slots N_real..N_eff-1)
      // must have zero support in msa_mask across all batches and sequences.
      if (!is_active[j] && v != 0.0f) {
        return false;
      }
    }
  }
  return true;
}

std::vector<mx::array> GatherNRealInputs(const std::vector<mx::array>& inputs,
                                         const NRealCompactionPlan& plan) {
  if (!plan.active) {
    return inputs;
  }
  ValidatePlanForExec(plan, "GatherNRealInputs");
  const bool prefix = IsContiguousPrefix(plan);
  const int T = plan.T;
  const int N = plan.N_full;

  std::vector<mx::array> out;
  out.reserve(inputs.size());

  // Explicit slot dispatch covers 4-arg subset, 7-arg T0 fwd, 8-arg GradFwd,
  // 9-arg GradBwd, and 2-cotangent bwd {d_msa, d_pair} with zero shape ambiguity
  // (e.g. FP32 [1, 256, 256] MSA cotangents can never be misread as pair masks).
  if (MatchesEvoTrunkSignature(inputs, T, N)) {
    const bool is_bwd = (inputs.size() == 9);
    const bool need_orig = !prefix || (is_bwd && plan.N_real < plan.N_pad);
    const mx::array orig_idx =
        need_orig ? MakeOrigIdxArray(plan) : mx::zeros({0}, mx::int32);
    out.push_back(GatherMsaImpl(inputs[0], orig_idx, plan, prefix, is_bwd));
    out.push_back(GatherPairImpl(inputs[1], orig_idx, plan, prefix, is_bwd));
    out.push_back(GatherMaskMsaImpl(inputs[2], orig_idx, plan, prefix));
    out.push_back(GatherMask2DImpl(inputs[3], orig_idx, plan, prefix));
    for (size_t i = 4; i < inputs.size(); ++i) {
      out.push_back(inputs[i]);
    }
    return out;
  }
  if (MatchesTwoCotangentSignature(inputs, T, N)) {
    const bool need_orig = !prefix || (plan.N_real < plan.N_pad);
    const mx::array orig_idx =
        need_orig ? MakeOrigIdxArray(plan) : mx::zeros({0}, mx::int32);
    out.push_back(GatherMsaImpl(inputs[0], orig_idx, plan, prefix, true));
    out.push_back(GatherPairImpl(inputs[1], orig_idx, plan, prefix, true));
    return out;
  }

  const mx::array orig_idx =
      prefix ? mx::zeros({0}, mx::int32) : MakeOrigIdxArray(plan);
  for (const auto& a : inputs) {
    const int nd = a.ndim();
    if (nd == 4 && (a.shape(0) == 1 || a.shape(0) == T) && a.shape(1) == N &&
        a.shape(2) == N && a.shape(3) != 256) {
      out.push_back(GatherPairImpl(a, orig_idx, plan, prefix, false));
    } else if (nd == 4 && (a.shape(0) == 1 || a.shape(0) == T) &&
               a.shape(2) == N) {
      out.push_back(GatherMsaImpl(a, orig_idx, plan, prefix, false));
    } else if (nd == 3 && a.shape(0) == N && a.shape(1) == N &&
               a.shape(2) != 256) {
      out.push_back(GatherPairImpl(a, orig_idx, plan, prefix, false));
    } else if (nd == 3 && (a.shape(0) == 1 || a.shape(0) == T) &&
               a.shape(1) == N && a.shape(2) == N &&
               !(a.shape(2) == 256 && a.dtype() == mx::bfloat16)) {
      out.push_back(GatherMask2DImpl(a, orig_idx, plan, prefix));
    } else if (nd == 3 && (a.shape(0) == 1 || a.shape(0) == T) &&
               a.shape(2) == N && a.shape(1) != N &&
               !(a.shape(2) == 256 && a.dtype() == mx::bfloat16)) {
      out.push_back(GatherMaskMsaImpl(a, orig_idx, plan, prefix));
    } else if (nd == 3 && a.shape(1) == N &&
               (a.shape(2) == 256 || a.shape(2) != N)) {
      out.push_back(GatherMsaImpl(a, orig_idx, plan, prefix, false));
    } else if (nd == 2 && a.shape(0) == N && a.shape(1) == N) {
      out.push_back(GatherMask2DImpl(a, orig_idx, plan, prefix));
    } else if (nd == 2 && a.shape(1) == N) {
      out.push_back(GatherMaskMsaImpl(a, orig_idx, plan, prefix));
    } else {
      out.push_back(a);
    }
  }
  return out;
}

std::vector<mx::array> ScatterNRealOutputs(
    const std::vector<mx::array>& compact_outputs,
    const std::vector<mx::array>& full_shapes_ref,
    const NRealCompactionPlan& plan) {
  if (!plan.active) {
    return compact_outputs;
  }
  ValidatePlanForExec(plan, "ScatterNRealOutputs");
  if (compact_outputs.size() != full_shapes_ref.size()) {
    throw std::invalid_argument(
        "ScatterNRealOutputs: compact_outputs and full_shapes_ref size mismatch");
  }
  const int N_full = plan.N_full;
  const int N_eff = plan.N_pad;
  const mx::array inv_idx = MakeInvIdxArray(plan);

  std::vector<mx::array> out;
  out.reserve(compact_outputs.size());
  for (size_t i = 0; i < compact_outputs.size(); ++i) {
    const auto& c = compact_outputs[i];
    const auto& r = full_shapes_ref[i];
    if (c.shape() == r.shape()) {
      out.push_back(c);
      continue;
    }
    const int nd = r.ndim();
    if (c.ndim() != nd) {
      throw std::invalid_argument(
          "ScatterNRealOutputs: rank mismatch at index " + std::to_string(i));
    }
    if (nd == 4 && c.shape(0) == r.shape(0) && r.shape(1) == N_full &&
        r.shape(2) == N_full && c.shape(1) == N_eff && c.shape(2) == N_eff &&
        c.shape(3) == r.shape(3)) {
      const int row_bytes = r.shape(3) * static_cast<int>(c.itemsize());
      out.push_back(LaunchCompact(CompactKernelKind::kScatterPair, c, inv_idx,
                                  r.shape(), r.shape(0), 1, N_full, N_eff,
                                  row_bytes));
    } else if (nd == 4 && c.shape(0) == r.shape(0) && c.shape(1) == r.shape(1) &&
               r.shape(2) == N_full && c.shape(2) == N_eff &&
               c.shape(3) == r.shape(3)) {
      const int row_bytes = r.shape(3) * static_cast<int>(c.itemsize());
      out.push_back(LaunchCompact(CompactKernelKind::kScatterMsa, c, inv_idx,
                                  r.shape(), r.shape(0), r.shape(1), N_full,
                                  N_eff, row_bytes));
    } else if (nd == 3 && r.shape(0) == N_full && r.shape(1) == N_full &&
               c.shape(0) == N_eff && c.shape(1) == N_eff &&
               c.shape(2) == r.shape(2)) {
      const int row_bytes = r.shape(2) * static_cast<int>(c.itemsize());
      out.push_back(LaunchCompact(CompactKernelKind::kScatterPair, c, inv_idx,
                                  r.shape(), 1, 1, N_full, N_eff, row_bytes));
    } else if (nd == 3 && c.shape(0) == r.shape(0) && r.shape(1) == N_full &&
               c.shape(1) == N_eff && c.shape(2) == r.shape(2)) {
      const int row_bytes = r.shape(2) * static_cast<int>(c.itemsize());
      out.push_back(LaunchCompact(CompactKernelKind::kScatterMsa, c, inv_idx,
                                  r.shape(), 1, r.shape(0), N_full, N_eff,
                                  row_bytes));
    } else if (nd == 3 && c.shape(0) == r.shape(0) && r.shape(1) == N_full &&
               r.shape(2) == N_full && c.shape(1) == N_eff &&
               c.shape(2) == N_eff) {
      out.push_back(LaunchCompact(CompactKernelKind::kScatterMask2D, c, inv_idx,
                                  r.shape(), r.shape(0), 1, N_full, N_eff,
                                  static_cast<int>(c.itemsize())));
    } else if (nd == 3 && c.shape(0) == r.shape(0) && c.shape(1) == r.shape(1) &&
               r.shape(2) == N_full && c.shape(2) == N_eff) {
      out.push_back(LaunchCompact(CompactKernelKind::kScatterMaskMsa, c,
                                  inv_idx, r.shape(), r.shape(0), r.shape(1),
                                  N_full, N_eff,
                                  static_cast<int>(c.itemsize())));
    } else if (nd == 2 && r.shape(0) == N_full && r.shape(1) == N_full &&
               c.shape(0) == N_eff && c.shape(1) == N_eff) {
      out.push_back(LaunchCompact(CompactKernelKind::kScatterMask2D, c, inv_idx,
                                  r.shape(), 1, 1, N_full, N_eff,
                                  static_cast<int>(c.itemsize())));
    } else if (nd == 2 && c.shape(0) == r.shape(0) && r.shape(1) == N_full &&
               c.shape(1) == N_eff) {
      out.push_back(LaunchCompact(CompactKernelKind::kScatterMaskMsa, c,
                                  inv_idx, r.shape(), 1, r.shape(0), N_full,
                                  N_eff, static_cast<int>(c.itemsize())));
    } else {
      throw std::invalid_argument(
          "ScatterNRealOutputs: incompatible compact/ref shapes at index " +
          std::to_string(i));
    }
  }
  return out;
}

bool M9CompactAndTplBudgetAvailable() {
  return M9CompactTplBudgetEnvEnabled();
}

}  // namespace metaljax

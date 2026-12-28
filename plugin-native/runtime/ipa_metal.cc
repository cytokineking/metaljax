#include "ipa_metal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "mlx/mlx.h"
#include "mlx_metal_encoder.h"

namespace metaljax {
namespace {

namespace mx = mlx::core;

[[maybe_unused]] constexpr int kFastMaxH = 12;
[[maybe_unused]] constexpr int kFastCz = 128;
[[maybe_unused]] constexpr int kFastTileJ = 32;
[[maybe_unused]] constexpr int kFastMaxScalar = 32;
[[maybe_unused]] constexpr int kFastMaxPt3 = 32;
constexpr float kMaskPenalty = 1e5f;

// Struct layout shared identically between C++ host and MSL device kernels.
struct IpaParams {
  int32_t B;
  int32_t N;
  int32_t H;
  int32_t C_s;
  int32_t C_sv;
  int32_t P_qk;
  int32_t P_v;
  int32_t C_z;
  int32_t pw_batched;
  float w_c;
  float w_l;
  float mask_penalty;
};

struct IpaFusedLnParams {
  IpaParams base;
  int32_t ln_affine_batched;
  int32_t n_groups;
  int32_t _pad0;
  int32_t _pad1;
};

struct IpaP3Params {
  IpaParams base;
  int32_t n_chunks;
  int32_t _pad0;
  int32_t _pad1;
  int32_t _pad2;
  int32_t role_kind[16];
  int32_t role_c0[16];
};

const std::string kFlashIpaMslSrc = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

#define IPA_UNROLL _Pragma("clang loop unroll(full)")
using bf16 = bfloat;
using bf16x4 = vec<bf16, 4>;

constant constexpr int MAX_H = 12;
constant constexpr int PAD_H = 16;
constant constexpr int TILE_J = 32;
constant constexpr int FAST_CZ = 128;
constant constexpr int LD_Z = 136;
constant constexpr int LD_P = 32;
constant constexpr int FAST_TGS = 8;

struct IpaParams {
  int B;
  int N;
  int H;
  int C_s;
  int C_sv;
  int P_qk;
  int P_v;
  int C_z;
  int pw_batched;
  float w_c;
  float w_l;
  float mask_penalty;
};

struct IpaFusedLnParams {
  IpaParams base;
  int ln_affine_batched;
  int n_groups;
  int _pad0;
  int _pad1;
};

struct IpaP3Params {
  IpaParams base;
  int n_chunks;
  int _pad0;
  int _pad1;
  int _pad2;
  int role_kind[16];
  int role_c0[16];
};

// Alignment-safe raw byte copy for runtime offset() staging (strictly preserves bits).
// Uses ushort when both offset and nbytes are 2-byte aligned (BF16), else uchar.
kernel void ipa_copy_bytes(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant ulong& nbytes [[buffer(2)]],
    constant uint& use_u16 [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  if (use_u16 != 0u) {
    ulong off = ulong(tid) * 2ul;
    if (off < nbytes) {
      *(device ushort*)(dst + off) = *(const device ushort*)(src + off);
    }
  } else {
    ulong off = ulong(tid) * 4ul;
    ulong end = min(off + 4ul, nbytes);
    for (ulong i = off; i < end; ++i) {
      dst[i] = src[i];
    }
  }
}

inline float load_pair_1(const device float* p, ulong idx) { return p[idx]; }
inline float load_pair_1(const device bf16* p, ulong idx) { return float(p[idx]); }

inline float4 load_pair_f4(const device float* p, ulong idx) {
  return *(const device float4*)(p + idx);
}
inline float4 load_pair_f4(const device bf16* p, ulong idx) {
  bf16x4 v = *(const device bf16x4*)(p + idx);
  return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}

inline void store_pair_1(device float* p, ulong idx, float v) { p[idx] = v; }
inline void store_pair_1(device bf16* p, ulong idx, float v) { p[idx] = bf16(v); }

inline void store_pair_f4(device float* p, ulong idx, float4 v) {
  *(device float4*)(p + idx) = v;
}
inline void store_pair_f4(device bf16* p, ulong idx, float4 v) {
  *(device bf16x4*)(p + idx) = bf16x4(bf16(v[0]), bf16(v[1]), bf16(v[2]), bf16(v[3]));
}

// ============================================================================
// Exact IEEE-FP32 Flash-IPA Fast Kernels (AF2-Multimer v3 dims:
//   H=12, C_s=16, C_sv=16, P_qk=4, P_v=8, C_z=128)
//   - fwd_qkvs_fast: BM=2 query rows x 32 contiguous keys x 4 heads (float4
//     pair_bias/p_nnh), hoisted ks/kp for 2x register reuse, zero shuffles in
//     Pass 1, strict IEEE-FP32 direct (q_p - k_p)^2 & MathMode::Safe exp().
//   - fwd_pair_fast_{f32,bf16}: 0 B TG mem, 0 barriers, deferred inv_l,
//     3 SGs x 4 heads, BF16 promoted to FP32 in registers before accumulation.
//   - bwd_p0_fast: BM=2 query rows x 32 contiguous keys x 4 heads (float4
//     pair_bias/p_nnh/dp_nnh), hoisted ks/kp/vs/vp for 2x register reuse.
//   - bwd_pair_fast_{f32,bf16}: 0 B TG mem, 0 barriers, single pass reading
//     pair_act once, writing d_pair_act once, adding dp_z into dp_nnh in-place.
//   - bwd_p2_v12: zero-reread float4 p_nnh/dp_nnh/d_pair_bias, 3 SGs x 4 heads.
//   - bwd_p3_v9: j-coalesced, TG=128 (4 consecutive heads sharing cache lines).
//   - bwd_p4_dpw: deterministic IEEE-FP32 reduction for d_point_weights.
// ============================================================================

inline float sum8_keys(float x) {
  x += simd_shuffle_xor(x, ushort(4));
  x += simd_shuffle_xor(x, ushort(8));
  x += simd_shuffle_xor(x, ushort(16));
  return x;
}

// Forward Pass 1: NO pair_act. BM=2 query rows x 32 contiguous keys x 4 heads.
// Grid: (ceil(N/2), B, 1), TG: (96, 1, 1) (3 SGs x 4 heads).
kernel void flash_ipa_fwd_qkvs_fast(
    const device float* q_s [[buffer(0)]],
    const device float* k_s [[buffer(1)]],
    const device float* v_s [[buffer(2)]],
    const device float* q_p [[buffer(3)]],
    const device float* k_p [[buffer(4)]],
    const device float* v_p [[buffer(5)]],
    const device float* pair_bias [[buffer(6)]],
    const device float* mask_2d [[buffer(7)]],
    const device float* point_weights [[buffer(8)]],
    device float* out_scalar [[buffer(9)]],
    device float* out_point [[buffer(10)]],
    device float* lse_out [[buffer(11)]],
    device float* p_nnh [[buffer(12)]],
    device float* inv_l_out [[buffer(13)]],
    constant IpaParams& p [[buffer(14)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BM = 2u;
  const uint N = uint(p.N);
  const uint b = tgid.y;
  const uint i0 = tgid.x * BM;
  const uint h0 = sg * 4u;
  const float w_l = p.w_l;
  const float mask_pen = p.mask_penalty;
  const float4 pw4 = *(const device float4*)(point_weights + (p.pw_batched ? (b * 12u + h0) : h0));
  const float4 spt4 = (-0.5f * p.w_c) * pw4;

  const ulong b_s = ulong(b) * ulong(N) * 192ul;
  const ulong b_pk = ulong(b) * ulong(N) * 144ul;
  const ulong b_pv = ulong(b) * ulong(N) * 288ul;

  float4 m_i[BM];
  IPA_UNROLL for (uint r = 0u; r < BM; ++r) m_i[r] = float4(-INFINITY);

  // Pass 1: exact FP32 logits (load k_s[j,h], k_p[j,h] once, reuse across BM=2 rows).
  // Exact rounding order matching _fast_ipa_call:
  //   (scalar_dot + spt * dist2 + bias - mask_pen * (1 - mask)) * w_l
  for (uint j = lane; j < N; j += 32u) {
    const ulong kj_s0 = b_s + ulong(j) * 192ul + ulong(h0) * 16ul;
    const ulong kj_pk0 = b_pk + ulong(j) * 144ul + ulong(h0) * 12ul;
    float4 lv[BM];
    float m_pen[BM];
    IPA_UNROLL for (uint r = 0u; r < BM; ++r) {
      const uint i = i0 + r;
      if (i < N) {
        const ulong pair_idx = (ulong(b) * ulong(N) + ulong(i)) * ulong(N) + ulong(j);
        lv[r] = *(const device float4*)(pair_bias + pair_idx * 12ul + ulong(h0));
        m_pen[r] = mask_pen * (1.0f - mask_2d[pair_idx]);
      } else {
        lv[r] = float4(0.0f);
        m_pen[r] = 0.0f;
      }
    }
    for (uint hi = 0u; hi < 4u; ++hi) {
      const ulong hs = ulong(hi) * 16ul;
      const ulong hp = ulong(hi) * 12ul;
      const float4 ks0 = *(const device float4*)(k_s + kj_s0 + hs + 0ul);
      const float4 ks1 = *(const device float4*)(k_s + kj_s0 + hs + 4ul);
      const float4 ks2 = *(const device float4*)(k_s + kj_s0 + hs + 8ul);
      const float4 ks3 = *(const device float4*)(k_s + kj_s0 + hs + 12ul);
      const float4 kp0 = *(const device float4*)(k_p + kj_pk0 + hp + 0ul);
      const float4 kp1 = *(const device float4*)(k_p + kj_pk0 + hp + 4ul);
      const float4 kp2 = *(const device float4*)(k_p + kj_pk0 + hp + 8ul);
      IPA_UNROLL for (uint r = 0u; r < BM; ++r) {
        const uint i = i0 + r;
        if (i < N) {
          const ulong qi_s0 = b_s + ulong(i) * 192ul + ulong(h0) * 16ul + hs;
          const ulong qi_pk0 = b_pk + ulong(i) * 144ul + ulong(h0) * 12ul + hp;
          float ds = dot(*(const device float4*)(q_s + qi_s0 + 0ul), ks0)
                   + dot(*(const device float4*)(q_s + qi_s0 + 4ul), ks1)
                   + dot(*(const device float4*)(q_s + qi_s0 + 8ul), ks2)
                   + dot(*(const device float4*)(q_s + qi_s0 + 12ul), ks3);
          float4 d0 = *(const device float4*)(q_p + qi_pk0 + 0ul) - kp0;
          float4 d1 = *(const device float4*)(q_p + qi_pk0 + 4ul) - kp1;
          float4 d2 = *(const device float4*)(q_p + qi_pk0 + 8ul) - kp2;
          float raw = ds + spt4[hi] * (dot(d0, d0) + dot(d1, d1) + dot(d2, d2)) + lv[r][hi];
          {
#pragma clang fp contract(off)
            lv[r][hi] = (raw - m_pen[r]) * w_l;
          }
        }
      }
    }
    IPA_UNROLL for (uint r = 0u; r < BM; ++r) {
      const uint i = i0 + r;
      if (i < N) {
        const ulong pair_idx = (ulong(b) * ulong(N) + ulong(i)) * ulong(N) + ulong(j);
        *(device float4*)(p_nnh + pair_idx * 12ul + ulong(h0)) = lv[r];
        m_i[r] = max(m_i[r], lv[r]);
      }
    }
  }

  float4 inv_l[BM];
  IPA_UNROLL for (uint r = 0u; r < BM; ++r) {
    const uint i = i0 + r;
    if (i < N) {
      const ulong row_ij = (ulong(b) * ulong(N) + ulong(i)) * ulong(N);
      const ulong qi_base = (ulong(b) * ulong(N) + ulong(i)) * 12ul + ulong(h0);
      const float4 m_final = float4(
          simd_max(m_i[r][0]), simd_max(m_i[r][1]), simd_max(m_i[r][2]), simd_max(m_i[r][3]));
      float4 l_i = float4(0.0f);
      for (uint j = lane; j < N; j += 32u) {
        const ulong off = (row_ij + ulong(j)) * 12ul + ulong(h0);
        const float4 lv = *(const device float4*)(p_nnh + off);
        const float4 ev = float4(
            (m_final[0] > -INFINITY) ? exp(lv[0] - m_final[0]) : 0.0f,
            (m_final[1] > -INFINITY) ? exp(lv[1] - m_final[1]) : 0.0f,
            (m_final[2] > -INFINITY) ? exp(lv[2] - m_final[2]) : 0.0f,
            (m_final[3] > -INFINITY) ? exp(lv[3] - m_final[3]) : 0.0f);
        *(device float4*)(p_nnh + off) = ev;
        l_i += ev;
      }
      const float4 l_final = float4(
          simd_sum(l_i[0]), simd_sum(l_i[1]), simd_sum(l_i[2]), simd_sum(l_i[3]));
      inv_l[r] = float4(
          (l_final[0] > 0.0f) ? (1.0f / l_final[0]) : 0.0f,
          (l_final[1] > 0.0f) ? (1.0f / l_final[1]) : 0.0f,
          (l_final[2] > 0.0f) ? (1.0f / l_final[2]) : 0.0f,
          (l_final[3] > 0.0f) ? (1.0f / l_final[3]) : 0.0f);
      if (lane == 0u) {
        *(device float4*)(lse_out + qi_base) = float4(
            (l_final[0] > 0.0f) ? (m_final[0] + log(l_final[0])) : -INFINITY,
            (l_final[1] > 0.0f) ? (m_final[1] + log(l_final[1])) : -INFINITY,
            (l_final[2] > 0.0f) ? (m_final[2] + log(l_final[2])) : -INFINITY,
            (l_final[3] > 0.0f) ? (m_final[3] + log(l_final[3])) : -INFINITY);
        *(device float4*)(inv_l_out + qi_base) = inv_l[r];
      }
    } else {
      inv_l[r] = float4(0.0f);
    }
  }
  simdgroup_barrier(mem_flags::mem_device);

  // Pass 3: v_s / v_p (4-lane coalesced, 2x reuse of v_s[j,h], v_p[j,h]).
  const uint k_grp = lane >> 2u;
  const uint sub = lane & 3u;
  const ushort base_lane = ushort(lane & ~3u);
  for (uint hi = 0u; hi < 4u; ++hi) {
    const uint h = h0 + hi;
    float4 os_r[BM], op0_r[BM], op1_r[BM];
    IPA_UNROLL for (uint r = 0u; r < BM; ++r) {
      os_r[r] = float4(0.0f);
      op0_r[r] = float4(0.0f);
      op1_r[r] = float4(0.0f);
    }
    for (uint j = k_grp; j < N; j += 8u) {
      const float4 vs_v = *(const device float4*)(v_s + b_s + ulong(j) * 192ul + ulong(h) * 16ul + ulong(sub) * 4ul);
      float4 vp0 = float4(0.0f), vp1 = float4(0.0f);
      if (sub < 3u) {
        const ulong vp_off = b_pv + ulong(j) * 288ul + ulong(h) * 24ul + ulong(sub) * 8ul;
        vp0 = *(const device float4*)(v_p + vp_off);
        vp1 = *(const device float4*)(v_p + vp_off + 4ul);
      }
      IPA_UNROLL for (uint r = 0u; r < BM; ++r) {
        const uint i = i0 + r;
        float ev = 0.0f;
        if (i < N && sub == 0u) {
          ev = p_nnh[((ulong(b) * ulong(N) + ulong(i)) * ulong(N) + ulong(j)) * 12ul + ulong(h)];
        }
        ev = simd_shuffle(ev, base_lane);
        os_r[r] += ev * vs_v;
        if (sub < 3u) {
          op0_r[r] += ev * vp0;
          op1_r[r] += ev * vp1;
        }
      }
    }
    IPA_UNROLL for (uint r = 0u; r < BM; ++r) {
      const uint i = i0 + r;
      if (i < N) {
        const ulong qh = (ulong(b) * ulong(N) + ulong(i)) * 12ul + ulong(h);
        const float iv = inv_l[r][hi];
        float4 os_s = float4(sum8_keys(os_r[r][0]), sum8_keys(os_r[r][1]), sum8_keys(os_r[r][2]), sum8_keys(os_r[r][3]));
        float4 op0_s = float4(sum8_keys(op0_r[r][0]), sum8_keys(op0_r[r][1]), sum8_keys(op0_r[r][2]), sum8_keys(op0_r[r][3]));
        float4 op1_s = float4(sum8_keys(op1_r[r][0]), sum8_keys(op1_r[r][1]), sum8_keys(op1_r[r][2]), sum8_keys(op1_r[r][3]));
        if (k_grp == 0u) {
          *(device float4*)(out_scalar + qh * 16ul + ulong(sub) * 4ul) = os_s * iv;
          if (sub < 3u) {
            const ulong op_off = qh * 24ul + ulong(sub) * 8ul;
            *(device float4*)(out_point + op_off) = op0_s * iv;
            *(device float4*)(out_point + op_off + 4ul) = op1_s * iv;
          }
        }
      }
    }
  }
}

// Rare-path prepass (1 SG per (b, i, h)): exits in 1 instruction on normal rows.
// For extreme/all-masked rows (lse < -1e4f, e.g. -57735.027f), computes exact
// (m_i, inv_l) ONCE per row instead of inside every j-tile of bwd_p0_fast.
// Grid: (N, 3, B), TG: (128, 1, 1) (4 SGs = 4 heads).
kernel void flash_ipa_bwd_prep_extreme_fast(
    const device float* q_s [[buffer(0)]],
    const device float* k_s [[buffer(1)]],
    const device float* q_p [[buffer(2)]],
    const device float* k_p [[buffer(3)]],
    const device float* pair_bias [[buffer(4)]],
    const device float* mask_2d [[buffer(5)]],
    const device float* point_weights [[buffer(6)]],
    const device float* lse_in [[buffer(7)]],
    device float* m_fix [[buffer(8)]],
    device float* inv_l_fix [[buffer(9)]],
    constant IpaParams& p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint N = uint(p.N);
  const uint i = tgid.x;
  const uint b = tgid.z;
  const uint h = tgid.y * 4u + sg;
  const ulong qi_h = (ulong(b) * ulong(N) + ulong(i)) * 12ul + ulong(h);
  const float lse_v = lse_in[qi_h];
  if (!(isfinite(lse_v) && lse_v < -1e4f)) return;

  const float w_l = p.w_l;
  const float mask_pen = p.mask_penalty;
  const float pw = point_weights[p.pw_batched ? (b * 12u + h) : h];
  const float spt = -0.5f * p.w_c * pw;
  const ulong b_s = ulong(b) * ulong(N) * 192ul + ulong(h) * 16ul;
  const ulong b_pk = ulong(b) * ulong(N) * 144ul + ulong(h) * 12ul;
  const ulong qi_s = b_s + ulong(i) * 192ul;
  const ulong qi_pk = b_pk + ulong(i) * 144ul;
  const ulong row_ij = (ulong(b) * ulong(N) + ulong(i)) * ulong(N);

  const float4 qs0 = *(const device float4*)(q_s + qi_s + 0ul);
  const float4 qs1 = *(const device float4*)(q_s + qi_s + 4ul);
  const float4 qs2 = *(const device float4*)(q_s + qi_s + 8ul);
  const float4 qs3 = *(const device float4*)(q_s + qi_s + 12ul);
  const float4 qp0 = *(const device float4*)(q_p + qi_pk + 0ul);
  const float4 qp1 = *(const device float4*)(q_p + qi_pk + 4ul);
  const float4 qp2 = *(const device float4*)(q_p + qi_pk + 8ul);

  float m_acc = -INFINITY;
  for (uint j = lane; j < N; j += 32u) {
    const ulong kj_s = b_s + ulong(j) * 192ul;
    const ulong kj_pk = b_pk + ulong(j) * 144ul;
    float ds = dot(qs0, *(const device float4*)(k_s + kj_s + 0ul))
             + dot(qs1, *(const device float4*)(k_s + kj_s + 4ul))
             + dot(qs2, *(const device float4*)(k_s + kj_s + 8ul))
             + dot(qs3, *(const device float4*)(k_s + kj_s + 12ul));
    float4 d0 = qp0 - *(const device float4*)(k_p + kj_pk + 0ul);
    float4 d1 = qp1 - *(const device float4*)(k_p + kj_pk + 4ul);
    float4 d2 = qp2 - *(const device float4*)(k_p + kj_pk + 8ul);
    const ulong pidx = row_ij + ulong(j);
    float raw = ds + spt * (dot(d0, d0) + dot(d1, d1) + dot(d2, d2)) + pair_bias[pidx * 12ul + ulong(h)];
    float lv_j;
    {
#pragma clang fp contract(off)
      lv_j = (raw - mask_pen * (1.0f - mask_2d[pidx])) * w_l;
    }
    m_acc = max(m_acc, lv_j);
  }
  const float m_i = simd_max(m_acc);
  float l_acc = 0.0f;
  for (uint j = lane; j < N; j += 32u) {
    const ulong kj_s = b_s + ulong(j) * 192ul;
    const ulong kj_pk = b_pk + ulong(j) * 144ul;
    float ds = dot(qs0, *(const device float4*)(k_s + kj_s + 0ul))
             + dot(qs1, *(const device float4*)(k_s + kj_s + 4ul))
             + dot(qs2, *(const device float4*)(k_s + kj_s + 8ul))
             + dot(qs3, *(const device float4*)(k_s + kj_s + 12ul));
    float4 d0 = qp0 - *(const device float4*)(k_p + kj_pk + 0ul);
    float4 d1 = qp1 - *(const device float4*)(k_p + kj_pk + 4ul);
    float4 d2 = qp2 - *(const device float4*)(k_p + kj_pk + 8ul);
    const ulong pidx = row_ij + ulong(j);
    float raw = ds + spt * (dot(d0, d0) + dot(d1, d1) + dot(d2, d2)) + pair_bias[pidx * 12ul + ulong(h)];
    float diff_j;
    {
#pragma clang fp contract(off)
      float lv_j = (raw - mask_pen * (1.0f - mask_2d[pidx])) * w_l;
      diff_j = lv_j - m_i;
    }
    l_acc += exp(diff_j);
  }
  const float l_final = simd_sum(l_acc);
  if (lane == 0u) {
    m_fix[qi_h] = m_i;
    inv_l_fix[qi_h] = (l_final > 0.0f) ? (1.0f / l_final) : 0.0f;
  }
}

// Backward Pass 0: BM=2 query rows x 32 contiguous keys x 4 heads (float4),
// zero shuffles, hoisted ks/kp/vs/vp for 2x register reuse.
// O(1) exact normalization on extreme/all-masked rows via m_fix/inv_l_fix!
// Grid: (ceil(N/32), ceil(N/2), B), TG: (96, 1, 1) (3 SGs x 4 heads).
kernel void flash_ipa_bwd_p0_fast(
    const device float* d_os [[buffer(0)]],
    const device float* d_op [[buffer(1)]],
    const device float* q_s [[buffer(2)]],
    const device float* k_s [[buffer(3)]],
    const device float* v_s [[buffer(4)]],
    const device float* q_p [[buffer(5)]],
    const device float* k_p [[buffer(6)]],
    const device float* v_p [[buffer(7)]],
    const device float* pair_bias [[buffer(8)]],
    const device float* mask_2d [[buffer(9)]],
    const device float* point_weights [[buffer(10)]],
    const device float* lse_in [[buffer(11)]],
    const device float* m_fix [[buffer(12)]],
    const device float* inv_l_fix [[buffer(13)]],
    device float* p_nnh [[buffer(14)]],
    device float* dp_nnh [[buffer(15)]],
    constant IpaParams& p [[buffer(16)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint BM = 2u;
  const uint N = uint(p.N);
  const uint j = tgid.x * 32u + lane;
  if (j >= N) return;
  const uint i0 = tgid.y * BM;
  const uint b = tgid.z;
  const uint h0 = sg * 4u;
  const float w_l = p.w_l;
  const float mask_pen = p.mask_penalty;
  const float4 pw4 = *(const device float4*)(point_weights + (p.pw_batched ? (b * 12u + h0) : h0));
  const float4 spt4 = (-0.5f * p.w_c) * pw4;

  const ulong b_s = ulong(b) * ulong(N) * 192ul;
  const ulong b_pk = ulong(b) * ulong(N) * 144ul;
  const ulong b_pv = ulong(b) * ulong(N) * 288ul;
  const ulong kj_s0 = b_s + ulong(j) * 192ul + ulong(h0) * 16ul;
  const ulong kj_pk0 = b_pk + ulong(j) * 144ul + ulong(h0) * 12ul;
  const ulong kj_pv0 = b_pv + ulong(j) * 288ul + ulong(h0) * 24ul;

  float4 pv[BM], dp[BM], lse[BM];
  float m_pen[BM];
  IPA_UNROLL for (uint r = 0u; r < BM; ++r) {
    const uint i = i0 + r;
    if (i < N) {
      const ulong pair_idx = (ulong(b) * ulong(N) + ulong(i)) * ulong(N) + ulong(j);
      const ulong qi_base = (ulong(b) * ulong(N) + ulong(i)) * 12ul + ulong(h0);
      lse[r] = *(const device float4*)(lse_in + qi_base);
      pv[r] = *(const device float4*)(pair_bias + pair_idx * 12ul + ulong(h0));
      m_pen[r] = mask_pen * (1.0f - mask_2d[pair_idx]);
    } else {
      lse[r] = float4(-INFINITY);
      pv[r] = float4(0.0f);
      m_pen[r] = 0.0f;
    }
    dp[r] = float4(0.0f);
  }

  for (uint hi = 0u; hi < 4u; ++hi) {
    const ulong hs = ulong(hi) * 16ul;
    const ulong hp = ulong(hi) * 12ul;
    const ulong hv = ulong(hi) * 24ul;
    const float4 ks0 = *(const device float4*)(k_s + kj_s0 + hs + 0ul);
    const float4 ks1 = *(const device float4*)(k_s + kj_s0 + hs + 4ul);
    const float4 ks2 = *(const device float4*)(k_s + kj_s0 + hs + 8ul);
    const float4 ks3 = *(const device float4*)(k_s + kj_s0 + hs + 12ul);
    const float4 kp0 = *(const device float4*)(k_p + kj_pk0 + hp + 0ul);
    const float4 kp1 = *(const device float4*)(k_p + kj_pk0 + hp + 4ul);
    const float4 kp2 = *(const device float4*)(k_p + kj_pk0 + hp + 8ul);
    IPA_UNROLL for (uint r = 0u; r < BM; ++r) {
      const uint i = i0 + r;
      if (i < N) {
        const ulong qi_s = b_s + ulong(i) * 192ul + ulong(h0) * 16ul + hs;
        const ulong qi_pk = b_pk + ulong(i) * 144ul + ulong(h0) * 12ul + hp;
        float ds = dot(*(const device float4*)(q_s + qi_s + 0ul), ks0)
                 + dot(*(const device float4*)(q_s + qi_s + 4ul), ks1)
                 + dot(*(const device float4*)(q_s + qi_s + 8ul), ks2)
                 + dot(*(const device float4*)(q_s + qi_s + 12ul), ks3);
        float4 d0 = *(const device float4*)(q_p + qi_pk + 0ul) - kp0;
        float4 d1 = *(const device float4*)(q_p + qi_pk + 4ul) - kp1;
        float4 d2 = *(const device float4*)(q_p + qi_pk + 8ul) - kp2;
        float raw = ds + spt4[hi] * (dot(d0, d0) + dot(d1, d1) + dot(d2, d2)) + pv[r][hi];
        float lv;
        {
#pragma clang fp contract(off)
          lv = (raw - m_pen[r]) * w_l;
        }
        const float lse_v = lse[r][hi];
        if (isfinite(lse_v) && lse_v < -1e4f) {
          const ulong qi_h = (ulong(b) * ulong(N) + ulong(i)) * 12ul + ulong(h0 + hi);
          pv[r][hi] = exp(lv - m_fix[qi_h]) * inv_l_fix[qi_h];
        } else {
          pv[r][hi] = isfinite(lse_v) ? exp(lv - lse_v) : 0.0f;
        }
      }
    }
    const float4 vs0 = *(const device float4*)(v_s + kj_s0 + hs + 0ul);
    const float4 vs1 = *(const device float4*)(v_s + kj_s0 + hs + 4ul);
    const float4 vs2 = *(const device float4*)(v_s + kj_s0 + hs + 8ul);
    const float4 vs3 = *(const device float4*)(v_s + kj_s0 + hs + 12ul);
    const float4 vp0 = *(const device float4*)(v_p + kj_pv0 + hv + 0ul);
    const float4 vp1 = *(const device float4*)(v_p + kj_pv0 + hv + 4ul);
    const float4 vp2 = *(const device float4*)(v_p + kj_pv0 + hv + 8ul);
    const float4 vp3 = *(const device float4*)(v_p + kj_pv0 + hv + 12ul);
    const float4 vp4 = *(const device float4*)(v_p + kj_pv0 + hv + 16ul);
    const float4 vp5 = *(const device float4*)(v_p + kj_pv0 + hv + 20ul);
    IPA_UNROLL for (uint r = 0u; r < BM; ++r) {
      const uint i = i0 + r;
      if (i < N) {
        const ulong qi_s = b_s + ulong(i) * 192ul + ulong(h0) * 16ul + hs;
        const ulong qi_pv = b_pv + ulong(i) * 288ul + ulong(h0) * 24ul + hv;
        float d = dot(*(const device float4*)(d_os + qi_s + 0ul), vs0)
                + dot(*(const device float4*)(d_os + qi_s + 4ul), vs1)
                + dot(*(const device float4*)(d_os + qi_s + 8ul), vs2)
                + dot(*(const device float4*)(d_os + qi_s + 12ul), vs3);
        d += dot(*(const device float4*)(d_op + qi_pv + 0ul), vp0)
           + dot(*(const device float4*)(d_op + qi_pv + 4ul), vp1)
           + dot(*(const device float4*)(d_op + qi_pv + 8ul), vp2)
           + dot(*(const device float4*)(d_op + qi_pv + 12ul), vp3)
           + dot(*(const device float4*)(d_op + qi_pv + 16ul), vp4)
           + dot(*(const device float4*)(d_op + qi_pv + 20ul), vp5);
        dp[r][hi] = d;
      }
    }
  }
  IPA_UNROLL for (uint r = 0u; r < BM; ++r) {
    const uint i = i0 + r;
    if (i < N) {
      const ulong pair_idx = (ulong(b) * ulong(N) + ulong(i)) * ulong(N) + ulong(j);
      *(device float4*)(p_nnh + pair_idx * 12ul + ulong(h0)) = pv[r];
      *(device float4*)(dp_nnh + pair_idx * 12ul + ulong(h0)) = dp[r];
    }
  }
}

// V7 Forward Pass 2 (pair): multiplies accumulated out_pair by inv_l once at end.
template <typename PairT>
inline void flash_ipa_fwd_pair_v7_impl(
    const device PairT* pair_act,
    const device float* e_nnh,
    const device float* inv_l_in,
    device float* out_pair,
    IpaParams p,
    uint2 tgid,
    uint sg,
    uint lane) {
  const uint i = tgid.x;
  const uint b = tgid.y;
  const uint N = uint(p.N);
  const uint h0 = sg * 4u;
  const ulong row_ij = (ulong(b) * ulong(N) + ulong(i)) * ulong(N);
  const ulong qi_base = (ulong(b) * ulong(N) + ulong(i)) * 12ul + ulong(h0);
  const ulong oz_base = (ulong(b) * ulong(N) + ulong(i)) * 12ul * 128ul +
                        ulong(h0) * 128ul + ulong(lane) * 4ul;

  float4 oz0 = float4(0.0f);
  float4 oz1 = float4(0.0f);
  float4 oz2 = float4(0.0f);
  float4 oz3 = float4(0.0f);

  uint j = 0u;
  for (; j + 3u < N; j += 4u) {
    IPA_UNROLL for (uint k = 0u; k < 4u; ++k) {
      const ulong pair_idx = row_ij + ulong(j + k);
      const float4 zv = load_pair_f4(pair_act, pair_idx * 128ul + ulong(lane) * 4ul);
      const float4 pv = *(const device float4*)(e_nnh + pair_idx * 12ul + ulong(h0));
      oz0 += pv[0] * zv;
      oz1 += pv[1] * zv;
      oz2 += pv[2] * zv;
      oz3 += pv[3] * zv;
    }
  }
  for (; j < N; ++j) {
    const ulong pair_idx = row_ij + ulong(j);
    const float4 zv = load_pair_f4(pair_act, pair_idx * 128ul + ulong(lane) * 4ul);
    const float4 pv = *(const device float4*)(e_nnh + pair_idx * 12ul + ulong(h0));
    oz0 += pv[0] * zv;
    oz1 += pv[1] * zv;
    oz2 += pv[2] * zv;
    oz3 += pv[3] * zv;
  }

  const float4 inv_l = *(const device float4*)(inv_l_in + qi_base);
  *(device float4*)(out_pair + oz_base + 0ul * 128ul) = oz0 * inv_l[0];
  *(device float4*)(out_pair + oz_base + 1ul * 128ul) = oz1 * inv_l[1];
  *(device float4*)(out_pair + oz_base + 2ul * 128ul) = oz2 * inv_l[2];
  *(device float4*)(out_pair + oz_base + 3ul * 128ul) = oz3 * inv_l[3];
}

#define DEFINE_FWD_PAIR_V7(NAME, PAIR_T)                              \
kernel void NAME(                                                     \
    const device PAIR_T* pair_act [[buffer(0)]],                      \
    const device float* e_nnh [[buffer(1)]],                          \
    const device float* inv_l_in [[buffer(2)]],                       \
    device float* out_pair [[buffer(3)]],                             \
    constant IpaParams& p [[buffer(4)]],                              \
    uint2 tgid [[threadgroup_position_in_grid]],                      \
    uint sg [[simdgroup_index_in_threadgroup]],                       \
    uint lane [[thread_index_in_simdgroup]]) {                        \
  flash_ipa_fwd_pair_v7_impl<PAIR_T>(pair_act, e_nnh, inv_l_in, out_pair, p, tgid, sg, lane); \
}

DEFINE_FWD_PAIR_V7(flash_ipa_fwd_pair_v7_f32, float)
DEFINE_FWD_PAIR_V7(flash_ipa_fwd_pair_v7_bf16, bf16)

// General scalar forward kernel (arbitrary H, C_s, C_sv, P_qk, P_v, C_z).
// 1 SG (32 lanes) per (b, i, h).
template <typename PairT>
inline void flash_ipa_fwd_general_impl(
    const device float* q_scalar,
    const device float* k_scalar,
    const device float* v_scalar,
    const device float* q_point,
    const device float* k_point,
    const device float* v_point,
    const device PairT* pair_act,
    const device float* pair_bias,
    const device float* mask_2d,
    const device float* point_weights,
    device float* out_scalar,
    device float* out_point,
    device float* out_pair,
    device float* lse_out,
    IpaParams p,
    uint3 tgid,
    uint lane) {
  const uint h = tgid.x;
  const uint i = tgid.y;
  const uint b = tgid.z;
  const uint N = uint(p.N);
  const uint H = uint(p.H);
  const uint C_s = uint(p.C_s);
  const uint C_sv = uint(p.C_sv);
  const uint pt_qk3 = uint(p.P_qk) * 3u;
  const uint pt_v3 = uint(p.P_v) * 3u;
  const uint C_z = uint(p.C_z);

  const float pw = point_weights[p.pw_batched ? (b * H + h) : h];
  const float scale_pt = -0.5f * p.w_c * pw;
  const float w_l = p.w_l;
  const float mask_pen = p.mask_penalty;

  const ulong qi_s = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(C_s) + ulong(h) * ulong(C_s);
  const ulong qi_sv = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(C_sv) + ulong(h) * ulong(C_sv);
  const ulong qi_pqk = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(pt_qk3) + ulong(h) * ulong(pt_qk3);
  const ulong qi_pv = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(pt_v3) + ulong(h) * ulong(pt_v3);
  const ulong oz_base = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(C_z) + ulong(h) * ulong(C_z);

  const ulong ks_b = ulong(b) * ulong(N) * ulong(H) * ulong(C_s) + ulong(h) * ulong(C_s);
  const ulong vs_b = ulong(b) * ulong(N) * ulong(H) * ulong(C_sv) + ulong(h) * ulong(C_sv);
  const ulong kp_b = ulong(b) * ulong(N) * ulong(H) * ulong(pt_qk3) + ulong(h) * ulong(pt_qk3);
  const ulong vp_b = ulong(b) * ulong(N) * ulong(H) * ulong(pt_v3) + ulong(h) * ulong(pt_v3);
  const ulong row_ij = (ulong(b) * ulong(N) + ulong(i)) * ulong(N);

  const ulong stride_s = ulong(H) * ulong(C_s);
  const ulong stride_sv = ulong(H) * ulong(C_sv);
  const ulong stride_pqk = ulong(H) * ulong(pt_qk3);
  const ulong stride_pv = ulong(H) * ulong(pt_v3);

  // Pass 1: exact online LSE computation across all j.
  float m_i = -INFINITY;
  float l_i = 0.0f;
  for (uint j_tile = 0u; j_tile < N; j_tile += 32u) {
    const uint j = j_tile + lane;
    const bool valid = (j < N);
    float logit = -INFINITY;
    if (valid) {
      float dot_s = 0.0f;
      const ulong ks_off = ks_b + ulong(j) * stride_s;
      for (uint c = 0u; c < C_s; ++c) {
        dot_s += q_scalar[qi_s + ulong(c)] * k_scalar[ks_off + ulong(c)];
      }
      float dist2 = 0.0f;
      const ulong kp_off = kp_b + ulong(j) * stride_pqk;
      for (uint c = 0u; c < pt_qk3; ++c) {
        float diff = q_point[qi_pqk + ulong(c)] - k_point[kp_off + ulong(c)];
        dist2 += diff * diff;
      }
      float bias = pair_bias[(row_ij + ulong(j)) * ulong(H) + ulong(h)];
      float msk = mask_2d[row_ij + ulong(j)];
      logit = ((dot_s + scale_pt * dist2 + bias) - mask_pen * (1.0f - msk)) * w_l;
    }
    const float m_tile = simd_max(logit);
    const float m_new = max(m_i, m_tile);
    const float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
    const float p_lane = (valid && m_new > -INFINITY) ? exp(logit - m_new) : 0.0f;
    l_i = l_i * alpha + simd_sum(p_lane);
    m_i = m_new;
  }

  const float lse = (l_i > 0.0f) ? (m_i + log(l_i)) : -INFINITY;
  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  if (lane == 0u) {
    lse_out[(ulong(b) * ulong(N) + ulong(i)) * ulong(H) + ulong(h)] = lse;
  }

  // Zero outputs first, then stream tiles of p_j using exp(logit - m_i) * inv_l
  // (avoids losing log(l_i) bits when m_i == -57735.027f on all-masked rows).
  for (uint c = lane; c < C_sv; c += 32u) out_scalar[qi_sv + ulong(c)] = 0.0f;
  for (uint c = lane; c < pt_v3; c += 32u) out_point[qi_pv + ulong(c)] = 0.0f;
  for (uint c = lane; c < C_z; c += 32u) out_pair[oz_base + ulong(c)] = 0.0f;

  for (uint j_tile = 0u; j_tile < N; j_tile += 32u) {
    const uint tile_len = min(32u, N - j_tile);
    const uint j = j_tile + lane;
    const bool valid = (lane < tile_len);
    float p_lane = 0.0f;
    if (valid && isfinite(m_i) && l_i > 0.0f) {
      float dot_s = 0.0f;
      const ulong ks_off = ks_b + ulong(j) * stride_s;
      for (uint c = 0u; c < C_s; ++c) {
        dot_s += q_scalar[qi_s + ulong(c)] * k_scalar[ks_off + ulong(c)];
      }
      float dist2 = 0.0f;
      const ulong kp_off = kp_b + ulong(j) * stride_pqk;
      for (uint c = 0u; c < pt_qk3; ++c) {
        float diff = q_point[qi_pqk + ulong(c)] - k_point[kp_off + ulong(c)];
        dist2 += diff * diff;
      }
      float bias = pair_bias[(row_ij + ulong(j)) * ulong(H) + ulong(h)];
      float msk = mask_2d[row_ij + ulong(j)];
      float logit = ((dot_s + scale_pt * dist2 + bias) - mask_pen * (1.0f - msk)) * w_l;
      p_lane = exp(logit - m_i) * inv_l;
    }
    for (uint k = 0u; k < tile_len; ++k) {
      const float pk = simd_shuffle(p_lane, k);
      const uint jk = j_tile + k;
      const ulong vs_off = vs_b + ulong(jk) * stride_sv;
      for (uint c = lane; c < C_sv; c += 32u) {
        out_scalar[qi_sv + ulong(c)] += pk * v_scalar[vs_off + ulong(c)];
      }
      const ulong vp_off = vp_b + ulong(jk) * stride_pv;
      for (uint c = lane; c < pt_v3; c += 32u) {
        out_point[qi_pv + ulong(c)] += pk * v_point[vp_off + ulong(c)];
      }
      const ulong z_off = (row_ij + ulong(jk)) * ulong(C_z);
      for (uint c = lane; c < C_z; c += 32u) {
        out_pair[oz_base + ulong(c)] += pk * load_pair_1(pair_act, z_off + ulong(c));
      }
    }
  }
}

#define DEFINE_FWD_GEN(NAME, PAIR_T)                                     \
kernel void NAME(                                                        \
    const device float* q_scalar [[buffer(0)]],                          \
    const device float* k_scalar [[buffer(1)]],                          \
    const device float* v_scalar [[buffer(2)]],                          \
    const device float* q_point [[buffer(3)]],                           \
    const device float* k_point [[buffer(4)]],                           \
    const device float* v_point [[buffer(5)]],                           \
    const device PAIR_T* pair_act [[buffer(6)]],                         \
    const device float* pair_bias [[buffer(7)]],                         \
    const device float* mask_2d [[buffer(8)]],                           \
    const device float* point_weights [[buffer(9)]],                     \
    device float* out_scalar [[buffer(10)]],                             \
    device float* out_point [[buffer(11)]],                              \
    device float* out_pair [[buffer(12)]],                               \
    device float* lse_out [[buffer(13)]],                                \
    constant IpaParams& p [[buffer(14)]],                                \
    uint3 tgid [[threadgroup_position_in_grid]],                         \
    uint lane [[thread_index_in_simdgroup]]) {                           \
  flash_ipa_fwd_general_impl<PAIR_T>(                                    \
      q_scalar, k_scalar, v_scalar, q_point, k_point, v_point,           \
      pair_act, pair_bias, mask_2d, point_weights,                       \
      out_scalar, out_point, out_pair, lse_out, p, tgid, lane);          \
}

DEFINE_FWD_GEN(flash_ipa_fwd_general_f32, float)
DEFINE_FWD_GEN(flash_ipa_fwd_general_bf16, bf16)

// V6/V12 Backward Pass 2: ZERO d_pair_bias re-read, vectorized float4 p_nnh/dp_nnh/d_pair_bias!
// Grid: (N, B, 1), TG: (96, 1, 1) (3 SGs x 4 heads).
kernel void flash_ipa_bwd_p2_v12(
    const device float* q_s [[buffer(0)]],
    const device float* k_s [[buffer(1)]],
    const device float* q_p [[buffer(2)]],
    const device float* k_p [[buffer(3)]],
    const device float* point_weights [[buffer(4)]],
    const device float* p_nnh [[buffer(5)]],
    const device float* dp_nnh [[buffer(6)]],
    device float* d_q_scalar [[buffer(7)]],
    device float* d_q_point [[buffer(8)]],
    device float* d_pair_bias [[buffer(9)]],
    device float* d_pw_partial [[buffer(10)]],
    constant IpaParams& p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint i = tgid.x;
  const uint b = tgid.y;
  const uint N = uint(p.N);
  const uint h0 = sg * 4u;
  const float4 pw4 = *(const device float4*)(point_weights + (p.pw_batched ? (b * 12u + h0) : h0));
  const float w_c = p.w_c;
  const float w_l = p.w_l;
  const ulong row_ij = (ulong(b) * ulong(N) + ulong(i)) * ulong(N);
  const ulong qi_base = (ulong(b) * ulong(N) + ulong(i)) * 12ul + ulong(h0);
  const ulong b_s = ulong(b) * ulong(N) * 192ul;
  const ulong b_pk = ulong(b) * ulong(N) * 144ul;

  float4 D_acc = float4(0.0f);
  for (uint j = lane; j < N; j += 32u) {
    const ulong off = (row_ij + ulong(j)) * 12ul + ulong(h0);
    D_acc += (*(const device float4*)(p_nnh + off)) * (*(const device float4*)(dp_nnh + off));
  }
  const float4 D4 = float4(
      simd_sum(D_acc[0]), simd_sum(D_acc[1]), simd_sum(D_acc[2]), simd_sum(D_acc[3]));

  const uint k_grp = lane >> 2u;
  const uint sub = lane & 3u;
  const ushort base_lane = ushort(lane & ~3u);
  float4 qp_r[4];
  float4 dqs_r[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
  float4 dqp_r[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
  float4 dpw_r = float4(0.0f);
  IPA_UNROLL for (uint hi = 0u; hi < 4u; ++hi) {
    qp_r[hi] = (sub < 3u)
                   ? *(const device float4*)(q_p + b_pk + ulong(i) * 144ul + ulong(h0 + hi) * 12ul + ulong(sub) * 4ul)
                   : float4(0.0f);
  }
  for (uint j = k_grp; j < N; j += 8u) {
    const ulong off = (row_ij + ulong(j)) * 12ul + ulong(h0);
    float4 dl4 = float4(0.0f);
    if (sub == 0u) {
      dl4 = w_l * (*(const device float4*)(p_nnh + off)) * ((*(const device float4*)(dp_nnh + off)) - D4);
      *(device float4*)(d_pair_bias + off) = dl4;
    }
    dl4[0] = simd_shuffle(dl4[0], base_lane);
    dl4[1] = simd_shuffle(dl4[1], base_lane);
    dl4[2] = simd_shuffle(dl4[2], base_lane);
    dl4[3] = simd_shuffle(dl4[3], base_lane);
    IPA_UNROLL for (uint hi = 0u; hi < 4u; ++hi) {
      const uint h = h0 + hi;
      dqs_r[hi] += dl4[hi] * (*(const device float4*)(k_s + b_s + ulong(j) * 192ul + ulong(h) * 16ul + ulong(sub) * 4ul));
      if (sub < 3u) {
        const float4 diff = qp_r[hi] - (*(const device float4*)(k_p + b_pk + ulong(j) * 144ul + ulong(h) * 12ul + ulong(sub) * 4ul));
        dqp_r[hi] += dl4[hi] * diff;
        dpw_r[hi] += dl4[hi] * dot(diff, diff);
      }
    }
  }
  IPA_UNROLL for (uint hi = 0u; hi < 4u; ++hi) {
    const ulong qh = qi_base + ulong(hi);
    float4 dqs_s = float4(sum8_keys(dqs_r[hi][0]), sum8_keys(dqs_r[hi][1]), sum8_keys(dqs_r[hi][2]), sum8_keys(dqs_r[hi][3]));
    float4 dqp_s = float4(sum8_keys(dqp_r[hi][0]), sum8_keys(dqp_r[hi][1]), sum8_keys(dqp_r[hi][2]), sum8_keys(dqp_r[hi][3]));
    const float dpw_row = simd_sum(dpw_r[hi]);
    if (k_grp == 0u) {
      *(device float4*)(d_q_scalar + qh * 16ul + ulong(sub) * 4ul) = dqs_s;
      if (sub < 3u) {
        *(device float4*)(d_q_point + qh * 12ul + ulong(sub) * 4ul) = (-w_c * pw4[hi]) * dqp_s;
      }
      if (sub == 0u) {
        d_pw_partial[qh] = (-0.5f * w_c) * dpw_row;
      }
    }
  }
}

// V3 Backward Pass 1 (pair): 0 B TG mem, 0 barriers!
// Reads pair_act ONCE, writes d_pair_act ONCE, adds dp_z into dp_nnh in-place.
// Grid: (ceil(N/8), N, B), TG: (128, 1, 1) (4 SGs, 2 keys/SG).
template <typename PairT>
inline void flash_ipa_bwd_pair_v3_impl(
    const device PairT* pair_act,
    const device float* p_nnh,
    const device float* d_out_pair,
    device PairT* d_pair_act,
    device float* dp_nnh,
    IpaParams p,
    uint3 tgid,
    uint sg,
    uint lane) {
  const uint N = uint(p.N);
  const uint i = tgid.y;
  const uint b = tgid.z;
  const uint j0 = (tgid.x * 4u + sg) * 2u;
  const ulong doz_row = (ulong(b) * ulong(N) + ulong(i)) * 12ul * 128ul + ulong(lane) * 4ul;

  IPA_UNROLL for (uint jj = 0u; jj < 2u; ++jj) {
    const uint j = j0 + jj;
    if (j >= N) return;
    const ulong pair_idx = (ulong(b) * ulong(N) + ulong(i)) * ulong(N) + ulong(j);
    const ulong z_off = pair_idx * 128ul + ulong(lane) * 4ul;
    const float4 zv = load_pair_f4(pair_act, z_off);
    float4 dzv = float4(0.0f);
    const ulong p_off = pair_idx * 12ul;

    IPA_UNROLL for (uint hb = 0u; hb < 12u; hb += 4u) {
      float4 d0 = *(const device float4*)(d_out_pair + doz_row + ulong(hb + 0u) * 128ul);
      float4 d1 = *(const device float4*)(d_out_pair + doz_row + ulong(hb + 1u) * 128ul);
      float4 d2 = *(const device float4*)(d_out_pair + doz_row + ulong(hb + 2u) * 128ul);
      float4 d3 = *(const device float4*)(d_out_pair + doz_row + ulong(hb + 3u) * 128ul);
      float4 pv = *(const device float4*)(p_nnh + p_off + ulong(hb));
      dzv += pv[0] * d0 + pv[1] * d1 + pv[2] * d2 + pv[3] * d3;
      float s0 = simd_sum(dot(d0, zv));
      float s1 = simd_sum(dot(d1, zv));
      float s2 = simd_sum(dot(d2, zv));
      float s3 = simd_sum(dot(d3, zv));
      if (lane == 0u) {
        float4 prev = *(const device float4*)(dp_nnh + p_off + ulong(hb));
        *(device float4*)(dp_nnh + p_off + ulong(hb)) = prev + float4(s0, s1, s2, s3);
      }
    }
    store_pair_f4(d_pair_act, z_off, dzv);
  }
}

#define DEFINE_BWD_PAIR_V3(NAME, PAIR_T)                                    \
kernel void NAME(                                                           \
    const device PAIR_T* pair_act [[buffer(0)]],                            \
    const device float* p_nnh [[buffer(1)]],                                \
    const device float* d_out_pair [[buffer(2)]],                           \
    device PAIR_T* d_pair_act [[buffer(3)]],                                \
    device float* dp_nnh [[buffer(4)]],                                     \
    constant IpaParams& p [[buffer(5)]],                                    \
    uint3 tgid [[threadgroup_position_in_grid]],                            \
    uint sg [[simdgroup_index_in_threadgroup]],                             \
    uint lane [[thread_index_in_simdgroup]]) {                              \
  flash_ipa_bwd_pair_v3_impl<PAIR_T>(                                       \
      pair_act, p_nnh, d_out_pair, d_pair_act, dp_nnh, p, tgid, sg, lane);  \
}

DEFINE_BWD_PAIR_V3(flash_ipa_bwd_pair_v3_f32, float)
DEFINE_BWD_PAIR_V3(flash_ipa_bwd_pair_v3_bf16, bf16)

// V9 Backward Pass 3: j-coalesced, TG=(128,1,1) = 4 consecutive heads sharing
// p_nnh / d_pair_bias cache lines, reading [B, N, 12, D] directly!
// Grid: (ceil(N/8), 3, B).
kernel void flash_ipa_bwd_p3_v9(
    const device float* d_os [[buffer(0)]],
    const device float* d_op [[buffer(1)]],
    const device float* q_s [[buffer(2)]],
    const device float* q_p [[buffer(3)]],
    const device float* k_p [[buffer(4)]],
    const device float* point_weights [[buffer(5)]],
    const device float* p_nnh [[buffer(6)]],
    const device float* d_pair_bias [[buffer(7)]],
    device float* d_v_scalar [[buffer(8)]],
    device float* d_k_scalar [[buffer(9)]],
    device float* d_v_point [[buffer(10)]],
    device float* d_k_point [[buffer(11)]],
    constant IpaParams& p [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint N = uint(p.N);
  const uint j_grp = lane >> 2u;
  const uint sub = lane & 3u;
  const uint j = tgid.x * 8u + j_grp;
  if (j >= N) return;
  const uint h = tgid.y * 4u + sg;
  const uint b = tgid.z;
  const float pw = point_weights[p.pw_batched ? (b * 12u + h) : h];
  const float w_c_pw = p.w_c * pw;
  const ulong jh = (ulong(b) * ulong(N) + ulong(j)) * 12ul + ulong(h);
  const ulong b_base_s = ulong(b) * ulong(N) * 192ul + ulong(h) * 16ul + ulong(sub) * 4ul;
  const ulong b_base_pk = ulong(b) * ulong(N) * 144ul + ulong(h) * 12ul + ulong(sub) * 4ul;
  const ulong b_base_pv = ulong(b) * ulong(N) * 288ul + ulong(h) * 24ul + ulong(sub) * 8ul;

  const float4 kp_v = (sub < 3u)
                          ? *(const device float4*)(k_p + b_base_pk + ulong(j) * 144ul)
                          : float4(0.0f);
  float4 dvs_acc = float4(0.0f);
  float4 dks_acc = float4(0.0f);
  float4 dvp0_acc = float4(0.0f);
  float4 dvp1_acc = float4(0.0f);
  float4 dkp_acc = float4(0.0f);

  const ulong b_ij = ulong(b) * ulong(N) * ulong(N);
  for (uint i = 0u; i < N; ++i) {
    const ulong idx = (b_ij + ulong(i) * ulong(N) + ulong(j)) * 12ul + ulong(h);
    const float pv = p_nnh[idx];
    const float dl = d_pair_bias[idx];
    dvs_acc += pv * (*(const device float4*)(d_os + b_base_s + ulong(i) * 192ul));
    dks_acc += dl * (*(const device float4*)(q_s + b_base_s + ulong(i) * 192ul));
    if (sub < 3u) {
      const ulong vp_off = b_base_pv + ulong(i) * 288ul;
      dvp0_acc += pv * (*(const device float4*)(d_op + vp_off));
      dvp1_acc += pv * (*(const device float4*)(d_op + vp_off + 4ul));
      const float4 qp_v = *(const device float4*)(q_p + b_base_pk + ulong(i) * 144ul);
      dkp_acc += dl * (qp_v - kp_v);
    }
  }

  *(device float4*)(d_v_scalar + jh * 16ul + ulong(sub) * 4ul) = dvs_acc;
  *(device float4*)(d_k_scalar + jh * 16ul + ulong(sub) * 4ul) = dks_acc;
  if (sub < 3u) {
    const ulong vp_out = jh * 24ul + ulong(sub) * 8ul;
    *(device float4*)(d_v_point + vp_out) = dvp0_acc;
    *(device float4*)(d_v_point + vp_out + 4ul) = dvp1_acc;
    *(device float4*)(d_k_point + jh * 12ul + ulong(sub) * 4ul) = w_c_pw * dkp_acc;
  }
}

// General backward Pass 1: 1 SG per (b, i, h), writes p_buf, d_p_and_dl, D_buf.
template <typename PairT>
inline void flash_ipa_bwd_p1_general_impl(
    const device float* d_out_scalar,
    const device float* d_out_point,
    const device float* d_out_pair,
    const device float* q_scalar,
    const device float* k_scalar,
    const device float* v_scalar,
    const device float* q_point,
    const device float* k_point,
    const device float* v_point,
    const device PairT* pair_act,
    const device float* pair_bias,
    const device float* mask_2d,
    const device float* point_weights,
    const device float* lse_in,
    device float* p_buf,
    device float* d_p_and_dl,
    device float* D_buf,
    IpaParams p,
    uint3 tgid,
    uint lane) {
  const uint h = tgid.x;
  const uint i = tgid.y;
  const uint b = tgid.z;
  const uint N = uint(p.N);
  const uint H = uint(p.H);
  const uint C_s = uint(p.C_s);
  const uint C_sv = uint(p.C_sv);
  const uint pt_qk3 = uint(p.P_qk) * 3u;
  const uint pt_v3 = uint(p.P_v) * 3u;
  const uint C_z = uint(p.C_z);

  const float pw = point_weights[p.pw_batched ? (b * H + h) : h];
  const float scale_pt = -0.5f * p.w_c * pw;
  const float w_l = p.w_l;
  const float mask_pen = p.mask_penalty;
  const float lse_i = lse_in[(ulong(b) * ulong(N) + ulong(i)) * ulong(H) + ulong(h)];
  const bool lse_finite = isfinite(lse_i);

  const ulong qi_s = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(C_s) + ulong(h) * ulong(C_s);
  const ulong qi_sv = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(C_sv) + ulong(h) * ulong(C_sv);
  const ulong qi_pqk = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(pt_qk3) + ulong(h) * ulong(pt_qk3);
  const ulong qi_pv = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(pt_v3) + ulong(h) * ulong(pt_v3);
  const ulong doz_off = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(C_z) + ulong(h) * ulong(C_z);

  const ulong row_ij = (ulong(b) * ulong(N) + ulong(i)) * ulong(N);
  const ulong bh_row = ((ulong(b) * ulong(H) + ulong(h)) * ulong(N) + ulong(i)) * ulong(N);
  const ulong ks_b = ulong(b) * ulong(N) * ulong(H) * ulong(C_s) + ulong(h) * ulong(C_s);
  const ulong vs_b = ulong(b) * ulong(N) * ulong(H) * ulong(C_sv) + ulong(h) * ulong(C_sv);
  const ulong kp_b = ulong(b) * ulong(N) * ulong(H) * ulong(pt_qk3) + ulong(h) * ulong(pt_qk3);
  const ulong vp_b = ulong(b) * ulong(N) * ulong(H) * ulong(pt_v3) + ulong(h) * ulong(pt_v3);
  const ulong stride_s = ulong(H) * ulong(C_s);
  const ulong stride_sv = ulong(H) * ulong(C_sv);
  const ulong stride_pqk = ulong(H) * ulong(pt_qk3);
  const ulong stride_pv = ulong(H) * ulong(pt_v3);

  float m_i = -INFINITY;
  float inv_l = 0.0f;
  const bool use_m_invl = (lse_finite && lse_i < -1e4f);
  if (use_m_invl) {
    // Recompute exact (m_i, inv_l) for extreme/all-masked rows (-57735.027f).
    float m_acc = -INFINITY;
    for (uint j = lane; j < N; j += 32u) {
      float dot_s = 0.0f;
      const ulong ks_off = ks_b + ulong(j) * stride_s;
      for (uint c = 0u; c < C_s; ++c) dot_s += q_scalar[qi_s + ulong(c)] * k_scalar[ks_off + ulong(c)];
      float dist2 = 0.0f;
      const ulong kp_off = kp_b + ulong(j) * stride_pqk;
      for (uint c = 0u; c < pt_qk3; ++c) {
        float diff = q_point[qi_pqk + ulong(c)] - k_point[kp_off + ulong(c)];
        dist2 += diff * diff;
      }
      float bias = pair_bias[(row_ij + ulong(j)) * ulong(H) + ulong(h)];
      float msk = mask_2d[row_ij + ulong(j)];
      float logit = ((dot_s + scale_pt * dist2 + bias) - mask_pen * (1.0f - msk)) * w_l;
      m_acc = max(m_acc, logit);
    }
    m_i = simd_max(m_acc);
    float l_acc = 0.0f;
    for (uint j = lane; j < N; j += 32u) {
      float dot_s = 0.0f;
      const ulong ks_off = ks_b + ulong(j) * stride_s;
      for (uint c = 0u; c < C_s; ++c) dot_s += q_scalar[qi_s + ulong(c)] * k_scalar[ks_off + ulong(c)];
      float dist2 = 0.0f;
      const ulong kp_off = kp_b + ulong(j) * stride_pqk;
      for (uint c = 0u; c < pt_qk3; ++c) {
        float diff = q_point[qi_pqk + ulong(c)] - k_point[kp_off + ulong(c)];
        dist2 += diff * diff;
      }
      float bias = pair_bias[(row_ij + ulong(j)) * ulong(H) + ulong(h)];
      float msk = mask_2d[row_ij + ulong(j)];
      float logit = ((dot_s + scale_pt * dist2 + bias) - mask_pen * (1.0f - msk)) * w_l;
      l_acc += exp(logit - m_i);
    }
    const float l_final = simd_sum(l_acc);
    inv_l = (l_final > 0.0f) ? (1.0f / l_final) : 0.0f;
  }

  float D_acc = 0.0f;
  for (uint j = lane; j < N; j += 32u) {
    float p_val = 0.0f;
    if (lse_finite) {
      float dot_s = 0.0f;
      const ulong ks_off = ks_b + ulong(j) * stride_s;
      for (uint c = 0u; c < C_s; ++c) dot_s += q_scalar[qi_s + ulong(c)] * k_scalar[ks_off + ulong(c)];
      float dist2 = 0.0f;
      const ulong kp_off = kp_b + ulong(j) * stride_pqk;
      for (uint c = 0u; c < pt_qk3; ++c) {
        float diff = q_point[qi_pqk + ulong(c)] - k_point[kp_off + ulong(c)];
        dist2 += diff * diff;
      }
      float bias = pair_bias[(row_ij + ulong(j)) * ulong(H) + ulong(h)];
      float msk = mask_2d[row_ij + ulong(j)];
      float logit = ((dot_s + scale_pt * dist2 + bias) - mask_pen * (1.0f - msk)) * w_l;
      p_val = use_m_invl ? (exp(logit - m_i) * inv_l) : exp(logit - lse_i);
    }
    float dp = 0.0f;
    const ulong vs_off = vs_b + ulong(j) * stride_sv;
    for (uint c = 0u; c < C_sv; ++c) dp += d_out_scalar[qi_sv + ulong(c)] * v_scalar[vs_off + ulong(c)];
    const ulong vp_off = vp_b + ulong(j) * stride_pv;
    for (uint c = 0u; c < pt_v3; ++c) dp += d_out_point[qi_pv + ulong(c)] * v_point[vp_off + ulong(c)];
    const ulong z_off = (row_ij + ulong(j)) * ulong(C_z);
    for (uint c = 0u; c < C_z; ++c) dp += d_out_pair[doz_off + ulong(c)] * load_pair_1(pair_act, z_off + ulong(c));
    p_buf[bh_row + ulong(j)] = p_val;
    d_p_and_dl[bh_row + ulong(j)] = dp;
    D_acc += p_val * dp;
  }
  const float D_i = simd_sum(D_acc);
  if (lane == 0u) {
    D_buf[(ulong(b) * ulong(N) + ulong(i)) * ulong(H) + ulong(h)] = D_i;
  }
}

#define DEFINE_BWD_P1_GEN(NAME, PAIR_T)                                     \
kernel void NAME(                                                           \
    const device float* d_out_scalar [[buffer(0)]],                         \
    const device float* d_out_point [[buffer(1)]],                          \
    const device float* d_out_pair [[buffer(2)]],                           \
    const device float* q_scalar [[buffer(3)]],                             \
    const device float* k_scalar [[buffer(4)]],                             \
    const device float* v_scalar [[buffer(5)]],                             \
    const device float* q_point [[buffer(6)]],                              \
    const device float* k_point [[buffer(7)]],                              \
    const device float* v_point [[buffer(8)]],                              \
    const device PAIR_T* pair_act [[buffer(9)]],                            \
    const device float* pair_bias [[buffer(10)]],                           \
    const device float* mask_2d [[buffer(11)]],                             \
    const device float* point_weights [[buffer(12)]],                       \
    const device float* lse_in [[buffer(13)]],                              \
    device float* p_buf [[buffer(14)]],                                     \
    device float* d_p_and_dl [[buffer(15)]],                                \
    device float* D_buf [[buffer(16)]],                                     \
    constant IpaParams& p [[buffer(17)]],                                   \
    uint3 tgid [[threadgroup_position_in_grid]],                            \
    uint lane [[thread_index_in_simdgroup]]) {                              \
  flash_ipa_bwd_p1_general_impl<PAIR_T>(                                    \
      d_out_scalar, d_out_point, d_out_pair,                                \
      q_scalar, k_scalar, v_scalar, q_point, k_point, v_point,              \
      pair_act, pair_bias, mask_2d, point_weights, lse_in,                  \
      p_buf, d_p_and_dl, D_buf, p, tgid, lane);                             \
}

DEFINE_BWD_P1_GEN(flash_ipa_bwd_p1_general_f32, float)
DEFINE_BWD_P1_GEN(flash_ipa_bwd_p1_general_bf16, bf16)

template <typename PairT>
inline void flash_ipa_bwd_dpair_general_impl(
    const device float* p_buf,
    const device float* d_out_pair,
    device PairT* d_pair_act,
    IpaParams p,
    uint tid) {
  const ulong total = ulong(p.B) * ulong(p.N) * ulong(p.N) * ulong(p.C_z);
  if (ulong(tid) >= total) return;
  const uint C_z = uint(p.C_z);
  const uint N = uint(p.N);
  const uint H = uint(p.H);
  ulong rem = ulong(tid);
  const uint c = uint(rem % ulong(C_z)); rem /= ulong(C_z);
  const uint j = uint(rem % ulong(N));   rem /= ulong(N);
  const uint i = uint(rem % ulong(N));   rem /= ulong(N);
  const uint b = uint(rem);

  float acc = 0.0f;
  const ulong doz_base = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(C_z) + ulong(c);
  for (uint h = 0u; h < H; ++h) {
    const float pv = p_buf[((ulong(b) * ulong(H) + ulong(h)) * ulong(N) + ulong(i)) * ulong(N) + ulong(j)];
    acc += pv * d_out_pair[doz_base + ulong(h) * ulong(C_z)];
  }
  store_pair_1(d_pair_act, ulong(tid), acc);
}

#define DEFINE_BWD_DPAIR_GEN(NAME, PAIR_T)        \
kernel void NAME(                                 \
    const device float* p_buf [[buffer(0)]],      \
    const device float* d_out_pair [[buffer(1)]], \
    device PAIR_T* d_pair_act [[buffer(2)]],      \
    constant IpaParams& p [[buffer(3)]],          \
    uint tid [[thread_position_in_grid]]) {       \
  flash_ipa_bwd_dpair_general_impl<PAIR_T>(       \
      p_buf, d_out_pair, d_pair_act, p, tid);     \
}

DEFINE_BWD_DPAIR_GEN(flash_ipa_bwd_dpair_general_f32, float)
DEFINE_BWD_DPAIR_GEN(flash_ipa_bwd_dpair_general_bf16, bf16)

// General backward Pass 2: 1 SG per (b, i, h).
kernel void flash_ipa_bwd_p2_general(
    const device float* q_scalar [[buffer(0)]],
    const device float* k_scalar [[buffer(1)]],
    const device float* q_point [[buffer(2)]],
    const device float* k_point [[buffer(3)]],
    const device float* point_weights [[buffer(4)]],
    const device float* p_buf [[buffer(5)]],
    device float* d_p_and_dl [[buffer(6)]],
    const device float* D_buf [[buffer(7)]],
    device float* d_q_scalar [[buffer(8)]],
    device float* d_q_point [[buffer(9)]],
    device float* d_pair_bias [[buffer(10)]],
    device float* d_pw_partial [[buffer(11)]],
    constant IpaParams& p [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tgid.x;
  const uint i = tgid.y;
  const uint b = tgid.z;
  const uint N = uint(p.N);
  const uint H = uint(p.H);
  const uint C_s = uint(p.C_s);
  const uint pt_qk3 = uint(p.P_qk) * 3u;

  const float pw = point_weights[p.pw_batched ? (b * H + h) : h];
  const float w_c = p.w_c;
  const float w_l = p.w_l;
  const float D_i = D_buf[(ulong(b) * ulong(N) + ulong(i)) * ulong(H) + ulong(h)];

  const ulong qi_s = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(C_s) + ulong(h) * ulong(C_s);
  const ulong qi_pqk = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(pt_qk3) + ulong(h) * ulong(pt_qk3);
  const ulong row_ij = (ulong(b) * ulong(N) + ulong(i)) * ulong(N);
  const ulong bh_row = ((ulong(b) * ulong(H) + ulong(h)) * ulong(N) + ulong(i)) * ulong(N);
  const ulong ks_b = ulong(b) * ulong(N) * ulong(H) * ulong(C_s) + ulong(h) * ulong(C_s);
  const ulong kp_b = ulong(b) * ulong(N) * ulong(H) * ulong(pt_qk3) + ulong(h) * ulong(pt_qk3);
  const ulong stride_s = ulong(H) * ulong(C_s);
  const ulong stride_pqk = ulong(H) * ulong(pt_qk3);

  float dpw_acc = 0.0f;
  for (uint j = lane; j < N; j += 32u) {
    const ulong idx = bh_row + ulong(j);
    const float dl = w_l * p_buf[idx] * (d_p_and_dl[idx] - D_i);
    d_p_and_dl[idx] = dl;
    d_pair_bias[(row_ij + ulong(j)) * ulong(H) + ulong(h)] = dl;
    float dist2 = 0.0f;
    const ulong kp_off = kp_b + ulong(j) * stride_pqk;
    for (uint c = 0u; c < pt_qk3; ++c) {
      float diff = q_point[qi_pqk + ulong(c)] - k_point[kp_off + ulong(c)];
      dist2 += diff * diff;
    }
    dpw_acc += dl * dist2;
  }
  const float dpw_row = simd_sum(dpw_acc);
  if (lane == 0u) {
    d_pw_partial[(ulong(b) * ulong(N) + ulong(i)) * ulong(H) + ulong(h)] =
        (-0.5f * w_c) * dpw_row;
  }
  simdgroup_barrier(mem_flags::mem_device);

  for (uint c = lane; c < C_s; c += 32u) {
    float acc = 0.0f;
    for (uint j = 0u; j < N; ++j) {
      acc += d_p_and_dl[bh_row + ulong(j)] * k_scalar[ks_b + ulong(j) * stride_s + ulong(c)];
    }
    d_q_scalar[qi_s + ulong(c)] = acc;
  }
  for (uint c = lane; c < pt_qk3; c += 32u) {
    const float qv = q_point[qi_pqk + ulong(c)];
    float acc = 0.0f;
    for (uint j = 0u; j < N; ++j) {
      acc += d_p_and_dl[bh_row + ulong(j)] * (qv - k_point[kp_b + ulong(j) * stride_pqk + ulong(c)]);
    }
    d_q_point[qi_pqk + ulong(c)] = (-w_c * pw) * acc;
  }
}

// General backward Pass 3: 1 SG per (b, j, h).
kernel void flash_ipa_bwd_p3_general(
    const device float* d_out_scalar [[buffer(0)]],
    const device float* d_out_point [[buffer(1)]],
    const device float* q_scalar [[buffer(2)]],
    const device float* q_point [[buffer(3)]],
    const device float* k_point [[buffer(4)]],
    const device float* point_weights [[buffer(5)]],
    const device float* p_buf [[buffer(6)]],
    const device float* dl_buf [[buffer(7)]],
    device float* d_v_scalar [[buffer(8)]],
    device float* d_k_scalar [[buffer(9)]],
    device float* d_v_point [[buffer(10)]],
    device float* d_k_point [[buffer(11)]],
    constant IpaParams& p [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tgid.x;
  const uint j = tgid.y;
  const uint b = tgid.z;
  const uint N = uint(p.N);
  const uint H = uint(p.H);
  const uint C_s = uint(p.C_s);
  const uint C_sv = uint(p.C_sv);
  const uint pt_qk3 = uint(p.P_qk) * 3u;
  const uint pt_v3 = uint(p.P_v) * 3u;

  const float pw = point_weights[p.pw_batched ? (b * H + h) : h];
  const float w_c_pw = p.w_c * pw;
  const ulong bh_off = (ulong(b) * ulong(H) + ulong(h)) * ulong(N) * ulong(N);

  const ulong stride_s = ulong(H) * ulong(C_s);
  const ulong stride_sv = ulong(H) * ulong(C_sv);
  const ulong stride_pqk = ulong(H) * ulong(pt_qk3);
  const ulong stride_pv = ulong(H) * ulong(pt_v3);
  const ulong bs_s = ulong(b) * ulong(N) * stride_s + ulong(h) * ulong(C_s);
  const ulong bs_sv = ulong(b) * ulong(N) * stride_sv + ulong(h) * ulong(C_sv);
  const ulong bs_pqk = ulong(b) * ulong(N) * stride_pqk + ulong(h) * ulong(pt_qk3);
  const ulong bs_pv = ulong(b) * ulong(N) * stride_pv + ulong(h) * ulong(pt_v3);

  for (uint c = lane; c < C_sv; c += 32u) {
    float acc = 0.0f;
    for (uint i = 0u; i < N; ++i) {
      acc += p_buf[bh_off + ulong(i) * ulong(N) + ulong(j)] * d_out_scalar[bs_sv + ulong(i) * stride_sv + ulong(c)];
    }
    d_v_scalar[bs_sv + ulong(j) * stride_sv + ulong(c)] = acc;
  }
  for (uint c = lane; c < C_s; c += 32u) {
    float acc = 0.0f;
    for (uint i = 0u; i < N; ++i) {
      acc += dl_buf[bh_off + ulong(i) * ulong(N) + ulong(j)] * q_scalar[bs_s + ulong(i) * stride_s + ulong(c)];
    }
    d_k_scalar[bs_s + ulong(j) * stride_s + ulong(c)] = acc;
  }
  for (uint c = lane; c < pt_v3; c += 32u) {
    float acc = 0.0f;
    for (uint i = 0u; i < N; ++i) {
      acc += p_buf[bh_off + ulong(i) * ulong(N) + ulong(j)] * d_out_point[bs_pv + ulong(i) * stride_pv + ulong(c)];
    }
    d_v_point[bs_pv + ulong(j) * stride_pv + ulong(c)] = acc;
  }
  for (uint c = lane; c < pt_qk3; c += 32u) {
    const float kv = k_point[bs_pqk + ulong(j) * stride_pqk + ulong(c)];
    float acc = 0.0f;
    for (uint i = 0u; i < N; ++i) {
      acc += dl_buf[bh_off + ulong(i) * ulong(N) + ulong(j)] * (q_point[bs_pqk + ulong(i) * stride_pqk + ulong(c)] - kv);
    }
    d_k_point[bs_pqk + ulong(j) * stride_pqk + ulong(c)] = w_c_pw * acc;
  }
}

// Deterministic IEEE-FP32 reduction: d_pw_partial [B, N, H] -> [H] or [B, H].
kernel void flash_ipa_bwd_p4_dpw(
    const device float* d_pw_partial [[buffer(0)]],
    device float* d_point_weights [[buffer(1)]],
    constant IpaParams& p [[buffer(2)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint N = uint(p.N);
  const uint H = uint(p.H);
  float acc = 0.0f;
  if (p.pw_batched) {
    const uint b = tgid / H;
    const uint h = tgid % H;
    for (uint i = lane; i < N; i += 32u) {
      acc += d_pw_partial[(ulong(b) * ulong(N) + ulong(i)) * ulong(H) + ulong(h)];
    }
  } else {
    const uint h = tgid;
    const uint B = uint(p.B);
    for (uint b = 0u; b < B; ++b) {
      for (uint i = lane; i < N; i += 32u) {
        acc += d_pw_partial[(ulong(b) * ulong(N) + ulong(i)) * ulong(H) + ulong(h)];
      }
    }
  }
  const float total = simd_sum(acc);
  if (lane == 0u) {
    d_point_weights[tgid] = total;
  }
}

// ============================================================================
// Wave M4-4: Raw-BF16 Pair + Fused IEEE-FP32 pair_layer_norm Flash-IPA
// Strict IEEE-FP32 reconstruction in registers (zero BF16 post-LN downcast,
// zero TG mem & zero barriers in fwd_pair and per-pair bwd LN Jacobian).
// ============================================================================

inline float load_pair_bf16_ln(
    const device bf16* raw_pair_bf16,
    const device float* ln_mean,
    const device float* ln_rstd,
    const device float* ln_scale,
    const device float* ln_offset,
    ulong pair_idx,
    ulong c,
    ulong C_z,
    ulong aff_base) {
  {
#pragma clang fp contract(off)
    const float xf = float(raw_pair_bf16[pair_idx * C_z + c]);
    const float mu = ln_mean[pair_idx];
    const float rstd = ln_rstd[pair_idx];
    const float inv = ln_scale[aff_base + c] * rstd;
    return inv * (xf - mu) + ln_offset[aff_base + c];
  }
}

// Fast Forward Pass 2 (raw BF16 pair + fused IEEE-FP32 pair_layer_norm):
// Reads 264 B/pair (256 B BF16 + 4 B mean + 4 B rstd) vs 512 B FP32 (1.94x less DRAM).
// Grid: (N, B, 1), TG: (96, 1, 1) (3 SGs x 4 heads).
kernel void flash_ipa_fwd_pair_v7_bf16_ln(
    const device bf16* raw_pair_bf16 [[buffer(0)]],
    const device float* ln_mean [[buffer(1)]],
    const device float* ln_rstd [[buffer(2)]],
    const device float* ln_scale [[buffer(3)]],
    const device float* ln_offset [[buffer(4)]],
    const device float* e_nnh [[buffer(5)]],
    const device float* inv_l_in [[buffer(6)]],
    device float* out_pair [[buffer(7)]],
    constant IpaFusedLnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint i = tgid.x;
  const uint b = tgid.y;
  const uint N = uint(p.base.N);
  const uint h0 = sg * 4u;
  const ulong c4 = ulong(lane) * 4ul;
  const ulong row_ij = (ulong(b) * ulong(N) + ulong(i)) * ulong(N);
  const ulong qi_base = (ulong(b) * ulong(N) + ulong(i)) * 12ul + ulong(h0);
  const ulong oz_base = (ulong(b) * ulong(N) + ulong(i)) * 12ul * 128ul +
                        ulong(h0) * 128ul + c4;
  const ulong aff_off = (p.ln_affine_batched ? (ulong(b) * 128ul) : 0ul) + c4;
  const float4 sc = *(const device float4*)(ln_scale + aff_off);
  const float4 off = *(const device float4*)(ln_offset + aff_off);

  float4 oz0 = float4(0.0f);
  float4 oz1 = float4(0.0f);
  float4 oz2 = float4(0.0f);
  float4 oz3 = float4(0.0f);

  uint j = 0u;
  for (; j + 3u < N; j += 4u) {
    IPA_UNROLL for (uint k = 0u; k < 4u; ++k) {
      const ulong pair_idx = row_ij + ulong(j + k);
      const float4 xf = load_pair_f4(raw_pair_bf16, pair_idx * 128ul + c4);
      const float mu = ln_mean[pair_idx];
      const float rstd = ln_rstd[pair_idx];
      const float4 pv = *(const device float4*)(e_nnh + pair_idx * 12ul + ulong(h0));
      {
#pragma clang fp contract(off)
        const float4 x_c = xf - mu;
        const float4 pr = pv * rstd;
        oz0 += pr[0] * x_c;
        oz1 += pr[1] * x_c;
        oz2 += pr[2] * x_c;
        oz3 += pr[3] * x_c;
      }
    }
  }
  for (; j < N; ++j) {
    const ulong pair_idx = row_ij + ulong(j);
    const float4 xf = load_pair_f4(raw_pair_bf16, pair_idx * 128ul + c4);
    const float mu = ln_mean[pair_idx];
    const float rstd = ln_rstd[pair_idx];
    const float4 pv = *(const device float4*)(e_nnh + pair_idx * 12ul + ulong(h0));
    {
#pragma clang fp contract(off)
      const float4 x_c = xf - mu;
      const float4 pr = pv * rstd;
      oz0 += pr[0] * x_c;
      oz1 += pr[1] * x_c;
      oz2 += pr[2] * x_c;
      oz3 += pr[3] * x_c;
    }
  }

  const float4 inv_l = *(const device float4*)(inv_l_in + qi_base);
  float4 r0, r1, r2, r3;
  {
#pragma clang fp contract(off)
    r0 = (inv_l[0] > 0.0f) ? (sc * (oz0 * inv_l[0]) + off) : float4(0.0f);
    r1 = (inv_l[1] > 0.0f) ? (sc * (oz1 * inv_l[1]) + off) : float4(0.0f);
    r2 = (inv_l[2] > 0.0f) ? (sc * (oz2 * inv_l[2]) + off) : float4(0.0f);
    r3 = (inv_l[3] > 0.0f) ? (sc * (oz3 * inv_l[3]) + off) : float4(0.0f);
  }
  *(device float4*)(out_pair + oz_base + 0ul * 128ul) = r0;
  *(device float4*)(out_pair + oz_base + 1ul * 128ul) = r1;
  *(device float4*)(out_pair + oz_base + 2ul * 128ul) = r2;
  *(device float4*)(out_pair + oz_base + 3ul * 128ul) = r3;
}

// Fast Backward Pass 1 (raw BF16 pair + fused IEEE-FP32 pair_layer_norm backward):
// 1 SG (32 lanes x 4 channels = 128) handles all channels of (b, i, j):
// exact LN backward in 2 simd_sums (0 B TG mem, 0 barriers inside j loop!),
// streaming d_scale/d_offset accumulators reduced once across 4 SGs at end of row.
// Grid: (n_groups, N, B), TG: (128, 1, 1) (4 SGs).
kernel void flash_ipa_bwd_pair_v3_bf16_ln(
    const device bf16* raw_pair_bf16 [[buffer(0)]],
    const device float* p_nnh [[buffer(1)]],
    const device float* d_out_pair [[buffer(2)]],
    device bf16* d_raw_pair_bf16 [[buffer(3)]],
    device float* dp_nnh [[buffer(4)]],
    const device float* ln_mean [[buffer(5)]],
    const device float* ln_rstd [[buffer(6)]],
    const device float* ln_scale [[buffer(7)]],
    const device float* ln_offset [[buffer(8)]],
    device float* d_scale_part [[buffer(9)]],
    device float* d_offset_part [[buffer(10)]],
    constant IpaFusedLnParams& p [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint N = uint(p.base.N);
  const uint n_groups = uint(p.n_groups);
  const uint g = tgid.x;
  const uint i = tgid.y;
  const uint b = tgid.z;
  const ulong c4 = ulong(lane) * 4ul;
  const ulong doz_row = (ulong(b) * ulong(N) + ulong(i)) * 12ul * 128ul + c4;
  const ulong aff_off = (p.ln_affine_batched ? (ulong(b) * 128ul) : 0ul) + c4;
  const float4 sc = *(const device float4*)(ln_scale + aff_off);
  const float4 off = *(const device float4*)(ln_offset + aff_off);
  const ulong row_ij = (ulong(b) * ulong(N) + ulong(i)) * ulong(N);

  float4 dsc_acc = float4(0.0f);
  float4 doff_acc = float4(0.0f);

  const uint stride_j = n_groups * 4u;
  for (uint j = g * 4u + sg; j < N; j += stride_j) {
    const ulong pair_idx = row_ij + ulong(j);
    const ulong z_off = pair_idx * 128ul + c4;
    const float4 xf = load_pair_f4(raw_pair_bf16, z_off);
    const float mu = ln_mean[pair_idx];
    const float rstd = ln_rstd[pair_idx];
    float4 xhat;
    float4 zv;
    {
#pragma clang fp contract(off)
      xhat = (xf - mu) * rstd;
      zv = sc * xhat + off;
    }
    float4 dzv = float4(0.0f);
    const ulong p_off = pair_idx * 12ul;

    IPA_UNROLL for (uint hb = 0u; hb < 12u; hb += 4u) {
      float4 d0 = *(const device float4*)(d_out_pair + doz_row + ulong(hb + 0u) * 128ul);
      float4 d1 = *(const device float4*)(d_out_pair + doz_row + ulong(hb + 1u) * 128ul);
      float4 d2 = *(const device float4*)(d_out_pair + doz_row + ulong(hb + 2u) * 128ul);
      float4 d3 = *(const device float4*)(d_out_pair + doz_row + ulong(hb + 3u) * 128ul);
      float4 pv = *(const device float4*)(p_nnh + p_off + ulong(hb));
      dzv += pv[0] * d0 + pv[1] * d1 + pv[2] * d2 + pv[3] * d3;
      float s0 = simd_sum(dot(d0, zv));
      float s1 = simd_sum(dot(d1, zv));
      float s2 = simd_sum(dot(d2, zv));
      float s3 = simd_sum(dot(d3, zv));
      if (lane == 0u) {
        float4 prev = *(const device float4*)(dp_nnh + p_off + ulong(hb));
        *(device float4*)(dp_nnh + p_off + ulong(hb)) = prev + float4(s0, s1, s2, s3);
      }
    }

    float4 dx;
    {
#pragma clang fp contract(off)
      dsc_acc += dzv * xhat;
      doff_acc += dzv;
      const float4 dxhat = dzv * sc;
      const float c1 = simd_sum(dxhat[0] + dxhat[1] + dxhat[2] + dxhat[3]) * 0.0078125f;
      const float c2 = simd_sum(dot(dxhat, xhat)) * 0.0078125f;
      dx = rstd * (dxhat - c1 - xhat * c2);
    }
    store_pair_f4(d_raw_pair_bf16, z_off, dx);
  }

  threadgroup float tg_sc[4][128];
  threadgroup float tg_off[4][128];
  const uint c = lane * 4u;
  tg_sc[sg][c + 0u] = dsc_acc[0];
  tg_sc[sg][c + 1u] = dsc_acc[1];
  tg_sc[sg][c + 2u] = dsc_acc[2];
  tg_sc[sg][c + 3u] = dsc_acc[3];
  tg_off[sg][c + 0u] = doff_acc[0];
  tg_off[sg][c + 1u] = doff_acc[1];
  tg_off[sg][c + 2u] = doff_acc[2];
  tg_off[sg][c + 3u] = doff_acc[3];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float4 s_sc = float4(0.0f);
    float4 s_off = float4(0.0f);
    IPA_UNROLL for (uint k = 0u; k < 4u; ++k) {
      s_sc += float4(tg_sc[k][c + 0u], tg_sc[k][c + 1u], tg_sc[k][c + 2u], tg_sc[k][c + 3u]);
      s_off += float4(tg_off[k][c + 0u], tg_off[k][c + 1u], tg_off[k][c + 2u], tg_off[k][c + 3u]);
    }
    const ulong out_off = ((ulong(b) * ulong(N) + ulong(i)) * ulong(n_groups) + ulong(g)) * 128ul + ulong(c);
    *(device float4*)(d_scale_part + out_off) = s_sc;
    *(device float4*)(d_offset_part + out_off) = s_off;
  }
}

// General scalar forward kernel with raw BF16 pair + fused IEEE-FP32 pair_layer_norm.
// 1 SG (32 lanes) per (b, i, h).
kernel void flash_ipa_fwd_general_bf16_ln(
    const device float* q_scalar [[buffer(0)]],
    const device float* k_scalar [[buffer(1)]],
    const device float* v_scalar [[buffer(2)]],
    const device float* q_point [[buffer(3)]],
    const device float* k_point [[buffer(4)]],
    const device float* v_point [[buffer(5)]],
    const device bf16* raw_pair_bf16 [[buffer(6)]],
    const device float* ln_mean [[buffer(7)]],
    const device float* ln_rstd [[buffer(8)]],
    const device float* ln_scale [[buffer(9)]],
    const device float* ln_offset [[buffer(10)]],
    const device float* pair_bias [[buffer(11)]],
    const device float* mask_2d [[buffer(12)]],
    const device float* point_weights [[buffer(13)]],
    device float* out_scalar [[buffer(14)]],
    device float* out_point [[buffer(15)]],
    device float* out_pair [[buffer(16)]],
    device float* lse_out [[buffer(17)]],
    constant IpaFusedLnParams& pf [[buffer(18)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const IpaParams p = pf.base;
  const uint h = tgid.x;
  const uint i = tgid.y;
  const uint b = tgid.z;
  const uint N = uint(p.N);
  const uint H = uint(p.H);
  const uint C_s = uint(p.C_s);
  const uint C_sv = uint(p.C_sv);
  const uint pt_qk3 = uint(p.P_qk) * 3u;
  const uint pt_v3 = uint(p.P_v) * 3u;
  const uint C_z = uint(p.C_z);
  const ulong aff_base = pf.ln_affine_batched ? (ulong(b) * ulong(C_z)) : 0ul;

  const float pw = point_weights[p.pw_batched ? (b * H + h) : h];
  const float scale_pt = -0.5f * p.w_c * pw;
  const float w_l = p.w_l;
  const float mask_pen = p.mask_penalty;

  const ulong qi_s = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(C_s) + ulong(h) * ulong(C_s);
  const ulong qi_sv = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(C_sv) + ulong(h) * ulong(C_sv);
  const ulong qi_pqk = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(pt_qk3) + ulong(h) * ulong(pt_qk3);
  const ulong qi_pv = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(pt_v3) + ulong(h) * ulong(pt_v3);
  const ulong oz_base = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(C_z) + ulong(h) * ulong(C_z);

  const ulong ks_b = ulong(b) * ulong(N) * ulong(H) * ulong(C_s) + ulong(h) * ulong(C_s);
  const ulong vs_b = ulong(b) * ulong(N) * ulong(H) * ulong(C_sv) + ulong(h) * ulong(C_sv);
  const ulong kp_b = ulong(b) * ulong(N) * ulong(H) * ulong(pt_qk3) + ulong(h) * ulong(pt_qk3);
  const ulong vp_b = ulong(b) * ulong(N) * ulong(H) * ulong(pt_v3) + ulong(h) * ulong(pt_v3);
  const ulong row_ij = (ulong(b) * ulong(N) + ulong(i)) * ulong(N);

  const ulong stride_s = ulong(H) * ulong(C_s);
  const ulong stride_sv = ulong(H) * ulong(C_sv);
  const ulong stride_pqk = ulong(H) * ulong(pt_qk3);
  const ulong stride_pv = ulong(H) * ulong(pt_v3);

  float m_i = -INFINITY;
  float l_i = 0.0f;
  for (uint j_tile = 0u; j_tile < N; j_tile += 32u) {
    const uint j = j_tile + lane;
    const bool valid = (j < N);
    float logit = -INFINITY;
    if (valid) {
      float dot_s = 0.0f;
      const ulong ks_off = ks_b + ulong(j) * stride_s;
      for (uint c = 0u; c < C_s; ++c) dot_s += q_scalar[qi_s + ulong(c)] * k_scalar[ks_off + ulong(c)];
      float dist2 = 0.0f;
      const ulong kp_off = kp_b + ulong(j) * stride_pqk;
      for (uint c = 0u; c < pt_qk3; ++c) {
        float diff = q_point[qi_pqk + ulong(c)] - k_point[kp_off + ulong(c)];
        dist2 += diff * diff;
      }
      float bias = pair_bias[(row_ij + ulong(j)) * ulong(H) + ulong(h)];
      float msk = mask_2d[row_ij + ulong(j)];
      {
#pragma clang fp contract(off)
        logit = ((dot_s + scale_pt * dist2 + bias) - mask_pen * (1.0f - msk)) * w_l;
      }
    }
    const float m_tile = simd_max(logit);
    const float m_new = max(m_i, m_tile);
    const float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
    const float p_lane = (valid && m_new > -INFINITY) ? exp(logit - m_new) : 0.0f;
    l_i = l_i * alpha + simd_sum(p_lane);
    m_i = m_new;
  }

  const float lse = (l_i > 0.0f) ? (m_i + log(l_i)) : -INFINITY;
  const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
  if (lane == 0u) {
    lse_out[(ulong(b) * ulong(N) + ulong(i)) * ulong(H) + ulong(h)] = lse;
  }

  for (uint c = lane; c < C_sv; c += 32u) out_scalar[qi_sv + ulong(c)] = 0.0f;
  for (uint c = lane; c < pt_v3; c += 32u) out_point[qi_pv + ulong(c)] = 0.0f;
  for (uint c = lane; c < C_z; c += 32u) out_pair[oz_base + ulong(c)] = 0.0f;

  for (uint j_tile = 0u; j_tile < N; j_tile += 32u) {
    const uint tile_len = min(32u, N - j_tile);
    const uint j = j_tile + lane;
    const bool valid = (lane < tile_len);
    float p_lane = 0.0f;
    if (valid && isfinite(m_i) && l_i > 0.0f) {
      float dot_s = 0.0f;
      const ulong ks_off = ks_b + ulong(j) * stride_s;
      for (uint c = 0u; c < C_s; ++c) dot_s += q_scalar[qi_s + ulong(c)] * k_scalar[ks_off + ulong(c)];
      float dist2 = 0.0f;
      const ulong kp_off = kp_b + ulong(j) * stride_pqk;
      for (uint c = 0u; c < pt_qk3; ++c) {
        float diff = q_point[qi_pqk + ulong(c)] - k_point[kp_off + ulong(c)];
        dist2 += diff * diff;
      }
      float bias = pair_bias[(row_ij + ulong(j)) * ulong(H) + ulong(h)];
      float msk = mask_2d[row_ij + ulong(j)];
      float logit;
      {
#pragma clang fp contract(off)
        logit = ((dot_s + scale_pt * dist2 + bias) - mask_pen * (1.0f - msk)) * w_l;
      }
      p_lane = exp(logit - m_i) * inv_l;
    }
    for (uint k = 0u; k < tile_len; ++k) {
      const float pk = simd_shuffle(p_lane, k);
      const uint jk = j_tile + k;
      const ulong vs_off = vs_b + ulong(jk) * stride_sv;
      for (uint c = lane; c < C_sv; c += 32u) out_scalar[qi_sv + ulong(c)] += pk * v_scalar[vs_off + ulong(c)];
      const ulong vp_off = vp_b + ulong(jk) * stride_pv;
      for (uint c = lane; c < pt_v3; c += 32u) out_point[qi_pv + ulong(c)] += pk * v_point[vp_off + ulong(c)];
      const ulong pair_idx = row_ij + ulong(jk);
      for (uint c = lane; c < C_z; c += 32u) {
        out_pair[oz_base + ulong(c)] += pk * load_pair_bf16_ln(
            raw_pair_bf16, ln_mean, ln_rstd, ln_scale, ln_offset,
            pair_idx, ulong(c), ulong(C_z), aff_base);
      }
    }
  }
}

// General backward Pass 1 with raw BF16 pair + fused IEEE-FP32 pair_layer_norm.
kernel void flash_ipa_bwd_p1_general_bf16_ln(
    const device float* d_out_scalar [[buffer(0)]],
    const device float* d_out_point [[buffer(1)]],
    const device float* d_out_pair [[buffer(2)]],
    const device float* q_scalar [[buffer(3)]],
    const device float* k_scalar [[buffer(4)]],
    const device float* v_scalar [[buffer(5)]],
    const device float* q_point [[buffer(6)]],
    const device float* k_point [[buffer(7)]],
    const device float* v_point [[buffer(8)]],
    const device bf16* raw_pair_bf16 [[buffer(9)]],
    const device float* ln_mean [[buffer(10)]],
    const device float* ln_rstd [[buffer(11)]],
    const device float* ln_scale [[buffer(12)]],
    const device float* ln_offset [[buffer(13)]],
    const device float* pair_bias [[buffer(14)]],
    const device float* mask_2d [[buffer(15)]],
    const device float* point_weights [[buffer(16)]],
    const device float* lse_in [[buffer(17)]],
    device float* p_buf [[buffer(18)]],
    device float* d_p_and_dl [[buffer(19)]],
    device float* D_buf [[buffer(20)]],
    constant IpaFusedLnParams& pf [[buffer(21)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const IpaParams p = pf.base;
  const uint h = tgid.x;
  const uint i = tgid.y;
  const uint b = tgid.z;
  const uint N = uint(p.N);
  const uint H = uint(p.H);
  const uint C_s = uint(p.C_s);
  const uint C_sv = uint(p.C_sv);
  const uint pt_qk3 = uint(p.P_qk) * 3u;
  const uint pt_v3 = uint(p.P_v) * 3u;
  const uint C_z = uint(p.C_z);
  const ulong aff_base = pf.ln_affine_batched ? (ulong(b) * ulong(C_z)) : 0ul;

  const float pw = point_weights[p.pw_batched ? (b * H + h) : h];
  const float scale_pt = -0.5f * p.w_c * pw;
  const float w_l = p.w_l;
  const float mask_pen = p.mask_penalty;
  const float lse_i = lse_in[(ulong(b) * ulong(N) + ulong(i)) * ulong(H) + ulong(h)];
  const bool lse_finite = isfinite(lse_i);

  const ulong qi_s = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(C_s) + ulong(h) * ulong(C_s);
  const ulong qi_sv = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(C_sv) + ulong(h) * ulong(C_sv);
  const ulong qi_pqk = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(pt_qk3) + ulong(h) * ulong(pt_qk3);
  const ulong qi_pv = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(pt_v3) + ulong(h) * ulong(pt_v3);
  const ulong doz_off = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(C_z) + ulong(h) * ulong(C_z);

  const ulong row_ij = (ulong(b) * ulong(N) + ulong(i)) * ulong(N);
  const ulong bh_row = ((ulong(b) * ulong(H) + ulong(h)) * ulong(N) + ulong(i)) * ulong(N);
  const ulong ks_b = ulong(b) * ulong(N) * ulong(H) * ulong(C_s) + ulong(h) * ulong(C_s);
  const ulong vs_b = ulong(b) * ulong(N) * ulong(H) * ulong(C_sv) + ulong(h) * ulong(C_sv);
  const ulong kp_b = ulong(b) * ulong(N) * ulong(H) * ulong(pt_qk3) + ulong(h) * ulong(pt_qk3);
  const ulong vp_b = ulong(b) * ulong(N) * ulong(H) * ulong(pt_v3) + ulong(h) * ulong(pt_v3);
  const ulong stride_s = ulong(H) * ulong(C_s);
  const ulong stride_sv = ulong(H) * ulong(C_sv);
  const ulong stride_pqk = ulong(H) * ulong(pt_qk3);
  const ulong stride_pv = ulong(H) * ulong(pt_v3);

  float m_i = -INFINITY;
  float inv_l = 0.0f;
  const bool use_m_invl = (lse_finite && lse_i < -1e4f);
  if (use_m_invl) {
    float m_acc = -INFINITY;
    for (uint j = lane; j < N; j += 32u) {
      float dot_s = 0.0f;
      const ulong ks_off = ks_b + ulong(j) * stride_s;
      for (uint c = 0u; c < C_s; ++c) dot_s += q_scalar[qi_s + ulong(c)] * k_scalar[ks_off + ulong(c)];
      float dist2 = 0.0f;
      const ulong kp_off = kp_b + ulong(j) * stride_pqk;
      for (uint c = 0u; c < pt_qk3; ++c) {
        float diff = q_point[qi_pqk + ulong(c)] - k_point[kp_off + ulong(c)];
        dist2 += diff * diff;
      }
      float bias = pair_bias[(row_ij + ulong(j)) * ulong(H) + ulong(h)];
      float msk = mask_2d[row_ij + ulong(j)];
      float logit;
      {
#pragma clang fp contract(off)
        logit = ((dot_s + scale_pt * dist2 + bias) - mask_pen * (1.0f - msk)) * w_l;
      }
      m_acc = max(m_acc, logit);
    }
    m_i = simd_max(m_acc);
    float l_acc = 0.0f;
    for (uint j = lane; j < N; j += 32u) {
      float dot_s = 0.0f;
      const ulong ks_off = ks_b + ulong(j) * stride_s;
      for (uint c = 0u; c < C_s; ++c) dot_s += q_scalar[qi_s + ulong(c)] * k_scalar[ks_off + ulong(c)];
      float dist2 = 0.0f;
      const ulong kp_off = kp_b + ulong(j) * stride_pqk;
      for (uint c = 0u; c < pt_qk3; ++c) {
        float diff = q_point[qi_pqk + ulong(c)] - k_point[kp_off + ulong(c)];
        dist2 += diff * diff;
      }
      float bias = pair_bias[(row_ij + ulong(j)) * ulong(H) + ulong(h)];
      float msk = mask_2d[row_ij + ulong(j)];
      float logit;
      {
#pragma clang fp contract(off)
        logit = ((dot_s + scale_pt * dist2 + bias) - mask_pen * (1.0f - msk)) * w_l;
      }
      l_acc += exp(logit - m_i);
    }
    const float l_final = simd_sum(l_acc);
    inv_l = (l_final > 0.0f) ? (1.0f / l_final) : 0.0f;
  }

  float D_acc = 0.0f;
  for (uint j = lane; j < N; j += 32u) {
    float p_val = 0.0f;
    if (lse_finite) {
      float dot_s = 0.0f;
      const ulong ks_off = ks_b + ulong(j) * stride_s;
      for (uint c = 0u; c < C_s; ++c) dot_s += q_scalar[qi_s + ulong(c)] * k_scalar[ks_off + ulong(c)];
      float dist2 = 0.0f;
      const ulong kp_off = kp_b + ulong(j) * stride_pqk;
      for (uint c = 0u; c < pt_qk3; ++c) {
        float diff = q_point[qi_pqk + ulong(c)] - k_point[kp_off + ulong(c)];
        dist2 += diff * diff;
      }
      float bias = pair_bias[(row_ij + ulong(j)) * ulong(H) + ulong(h)];
      float msk = mask_2d[row_ij + ulong(j)];
      float logit;
      {
#pragma clang fp contract(off)
        logit = ((dot_s + scale_pt * dist2 + bias) - mask_pen * (1.0f - msk)) * w_l;
      }
      p_val = use_m_invl ? (exp(logit - m_i) * inv_l) : exp(logit - lse_i);
    }
    float dp = 0.0f;
    const ulong vs_off = vs_b + ulong(j) * stride_sv;
    for (uint c = 0u; c < C_sv; ++c) dp += d_out_scalar[qi_sv + ulong(c)] * v_scalar[vs_off + ulong(c)];
    const ulong vp_off = vp_b + ulong(j) * stride_pv;
    for (uint c = 0u; c < pt_v3; ++c) dp += d_out_point[qi_pv + ulong(c)] * v_point[vp_off + ulong(c)];
    const ulong pair_idx = row_ij + ulong(j);
    for (uint c = 0u; c < C_z; ++c) {
      dp += d_out_pair[doz_off + ulong(c)] * load_pair_bf16_ln(
          raw_pair_bf16, ln_mean, ln_rstd, ln_scale, ln_offset,
          pair_idx, ulong(c), ulong(C_z), aff_base);
    }
    p_buf[bh_row + ulong(j)] = p_val;
    d_p_and_dl[bh_row + ulong(j)] = dp;
    D_acc += p_val * dp;
  }
  const float D_i = simd_sum(D_acc);
  if (lane == 0u) {
    D_buf[(ulong(b) * ulong(N) + ulong(i)) * ulong(H) + ulong(h)] = D_i;
  }
}

// General backward d_raw_pair_bf16 + d_scale_part + d_offset_part (arbitrary C_z).
// Grid: (N, B, 1), TG: (32, 1, 1) (1 SG per row (b, i), writes [B, N, C_z] partials).
kernel void flash_ipa_bwd_dpair_general_bf16_ln(
    const device float* p_buf [[buffer(0)]],
    const device float* d_out_pair [[buffer(1)]],
    const device bf16* raw_pair_bf16 [[buffer(2)]],
    const device float* ln_mean [[buffer(3)]],
    const device float* ln_rstd [[buffer(4)]],
    const device float* ln_scale [[buffer(5)]],
    device bf16* d_raw_pair_bf16 [[buffer(6)]],
    device float* d_scale_part [[buffer(7)]],
    device float* d_offset_part [[buffer(8)]],
    constant IpaFusedLnParams& pf [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint i = tgid.x;
  const uint b = tgid.y;
  const uint N = uint(pf.base.N);
  const uint H = uint(pf.base.H);
  const uint C_z = uint(pf.base.C_z);
  const float inv_cz = 1.0f / float(C_z);
  const ulong aff_base = pf.ln_affine_batched ? (ulong(b) * ulong(C_z)) : 0ul;
  const ulong row_ij = (ulong(b) * ulong(N) + ulong(i)) * ulong(N);
  const ulong row_c = (ulong(b) * ulong(N) + ulong(i)) * ulong(C_z);
  const ulong doz_base = (ulong(b) * ulong(N) + ulong(i)) * ulong(H) * ulong(C_z);

  for (uint c = lane; c < C_z; c += 32u) {
    d_scale_part[row_c + ulong(c)] = 0.0f;
    d_offset_part[row_c + ulong(c)] = 0.0f;
  }

  for (uint j = 0u; j < N; ++j) {
    const ulong pair_idx = row_ij + ulong(j);
    const float mu = ln_mean[pair_idx];
    const float rstd = ln_rstd[pair_idx];
    float s1_acc = 0.0f;
    float s2_acc = 0.0f;
    for (uint c = lane; c < C_z; c += 32u) {
      float dzv = 0.0f;
      for (uint h = 0u; h < H; ++h) {
        const float pv = p_buf[((ulong(b) * ulong(H) + ulong(h)) * ulong(N) + ulong(i)) * ulong(N) + ulong(j)];
        dzv += pv * d_out_pair[doz_base + ulong(h) * ulong(C_z) + ulong(c)];
      }
      const float xf = float(raw_pair_bf16[pair_idx * ulong(C_z) + ulong(c)]);
      const float sc = ln_scale[aff_base + ulong(c)];
      {
#pragma clang fp contract(off)
        const float xhat = (xf - mu) * rstd;
        const float dxhat = dzv * sc;
        s1_acc += dxhat;
        s2_acc += dxhat * xhat;
        d_scale_part[row_c + ulong(c)] += dzv * xhat;
        d_offset_part[row_c + ulong(c)] += dzv;
      }
    }
    const float c1 = simd_sum(s1_acc) * inv_cz;
    const float c2 = simd_sum(s2_acc) * inv_cz;
    for (uint c = lane; c < C_z; c += 32u) {
      float dzv = 0.0f;
      for (uint h = 0u; h < H; ++h) {
        const float pv = p_buf[((ulong(b) * ulong(H) + ulong(h)) * ulong(N) + ulong(i)) * ulong(N) + ulong(j)];
        dzv += pv * d_out_pair[doz_base + ulong(h) * ulong(C_z) + ulong(c)];
      }
      const float xf = float(raw_pair_bf16[pair_idx * ulong(C_z) + ulong(c)]);
      const float sc = ln_scale[aff_base + ulong(c)];
      {
#pragma clang fp contract(off)
        const float xhat = (xf - mu) * rstd;
        const float dxhat = dzv * sc;
        const float dx = rstd * (dxhat - c1 - xhat * c2);
        d_raw_pair_bf16[pair_idx * ulong(C_z) + ulong(c)] = bf16(dx);
      }
    }
  }
}

// Deterministic IEEE-FP32 reduction: d_{scale,offset}_part [B, N * n_groups, C_z] -> [C_z] or [B, C_z].
// Grid: (ceil(C_z / 32), ln_affine_batched ? B : 1, 1), TG: (32, 8, 1).
kernel void flash_ipa_bwd_p4_dln(
    const device float* d_scale_part [[buffer(0)]],
    const device float* d_offset_part [[buffer(1)]],
    device float* d_scale [[buffer(2)]],
    device float* d_offset [[buffer(3)]],
    constant IpaFusedLnParams& pf [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]) {
  const uint lane = tid.x;
  const uint sg = tid.y;
  const uint C_z = uint(pf.base.C_z);
  const uint c = tgid.x * 32u + lane;
  const uint num_rows = uint(pf.base.N) * uint(pf.n_groups);
  const uint b_out = tgid.y;
  float sc_acc = 0.0f;
  float off_acc = 0.0f;
  if (c < C_z) {
    if (pf.ln_affine_batched) {
      const ulong b_off = ulong(b_out) * ulong(num_rows) * ulong(C_z) + ulong(c);
      for (uint r = sg; r < num_rows; r += 8u) {
        const ulong idx = b_off + ulong(r) * ulong(C_z);
        sc_acc += d_scale_part[idx];
        off_acc += d_offset_part[idx];
      }
    } else {
      const uint B = uint(pf.base.B);
      for (uint b = 0u; b < B; ++b) {
        const ulong b_off = ulong(b) * ulong(num_rows) * ulong(C_z) + ulong(c);
        for (uint r = sg; r < num_rows; r += 8u) {
          const ulong idx = b_off + ulong(r) * ulong(C_z);
          sc_acc += d_scale_part[idx];
          off_acc += d_offset_part[idx];
        }
      }
    }
  }
  threadgroup float tg_sc[8][32];
  threadgroup float tg_off[8][32];
  tg_sc[sg][lane] = sc_acc;
  tg_off[sg][lane] = off_acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && c < C_z) {
    float s_sc = 0.0f;
    float s_off = 0.0f;
    IPA_UNROLL for (uint k = 0u; k < 8u; ++k) {
      s_sc += tg_sc[k][lane];
      s_off += tg_off[k][lane];
    }
    const ulong out_idx = ulong(b_out) * ulong(C_z) + ulong(c);
    d_scale[out_idx] = s_sc;
    d_offset[out_idx] = s_off;
  }
}
)MSL";

inline mx::array EnsureEncoderAligned(mlx::core::metal::CommandEncoder& enc,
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
    const uint32_t use_u16 =
        (((static_cast<size_t>(a.offset()) & 1u) == 0u) &&
         ((nbytes & 1ul) == 0ul))
            ? 1u
            : 0u;
    auto* copy_pso = GetOrCompileKernel(
        s, "flash_ipa_v13", kFlashIpaMslSrc, "ipa_copy_bytes",
        mx::MathMode::Safe);
    SetPso(enc, copy_pso);
    enc.set_input_array(a, 0);
    enc.set_output_array(tmp, 1);
    SetBytes(enc, &nbytes, sizeof(nbytes), 2);
    SetBytes(enc, &use_u16, sizeof(use_u16), 3);
    const unsigned long nthreads = use_u16
                                       ? static_cast<unsigned long>(nbytes / 2ul)
                                       : static_cast<unsigned long>((nbytes + 3ul) / 4ul);
    Dispatch1D(enc, nthreads, 256);
    enc.barrier();
  }
  temps.push_back(tmp);
  return tmp;
}

inline void RequireDtype(const mx::array& a, mx::Dtype dt, const char* who,
                         const char* field) {
  if (a.dtype() != dt) {
    throw std::invalid_argument(std::string(who) + ": " + field +
                                " has unexpected dtype");
  }
}

IpaParams ParseAndValidateIpa(const std::vector<mx::array>& inputs,
                              int base_idx,
                              int num_heads,
                              int c_scalar,
                              int num_qk_points,
                              int num_v_points,
                              float w_c,
                              float w_l,
                              bool* is_batched_out,
                              const char* who) {
  const mx::array& qs = inputs[base_idx + 0];
  const mx::array& ks = inputs[base_idx + 1];
  const mx::array& vs = inputs[base_idx + 2];
  const mx::array& qp = inputs[base_idx + 3];
  const mx::array& kp = inputs[base_idx + 4];
  const mx::array& vp = inputs[base_idx + 5];
  const mx::array& z = inputs[base_idx + 6];
  const mx::array& bias = inputs[base_idx + 7];
  const mx::array& mask = inputs[base_idx + 8];
  const mx::array& pw = inputs[base_idx + 9];

  const int r = static_cast<int>(qs.ndim());
  if (r != 3 && r != 4) {
    throw std::invalid_argument(std::string(who) + ": q_scalar must be rank 3 or 4");
  }
  const bool batched = (r == 4);
  if (is_batched_out) *is_batched_out = batched;
  const int64_t B64 = batched ? qs.shape(0) : 1;
  const int64_t N64 = qs.shape(r - 3);
  const int64_t H64 = qs.shape(r - 2);
  const int64_t Cs64 = qs.shape(r - 1);
  const int64_t Csv64 = vs.shape(r - 1);
  const int64_t Pqk64 = qp.shape(r - 1);
  const int64_t Pv64 = vp.shape(r - 1);
  const int64_t Cz64 = z.shape(r - 1);

  if (H64 != num_heads || Cs64 != c_scalar || Pqk64 != num_qk_points ||
      Pv64 != num_v_points) {
    throw std::invalid_argument(std::string(who) + ": attrs/shape mismatch");
  }
  if (B64 < 0 || N64 < 0 || H64 <= 0 || Cs64 <= 0 || Csv64 <= 0 ||
      Pqk64 < 0 || Pv64 < 0 || Cz64 <= 0) {
    throw std::invalid_argument(std::string(who) + ": invalid dimension size");
  }
  if (B64 > std::numeric_limits<int32_t>::max() ||
      N64 > std::numeric_limits<int32_t>::max() ||
      H64 > std::numeric_limits<int32_t>::max() ||
      Cs64 > std::numeric_limits<int32_t>::max() ||
      Csv64 > std::numeric_limits<int32_t>::max() ||
      Pqk64 > std::numeric_limits<int32_t>::max() ||
      Pv64 > std::numeric_limits<int32_t>::max() ||
      Cz64 > std::numeric_limits<int32_t>::max()) {
    throw std::invalid_argument(std::string(who) + ": dimension exceeds int32");
  }

  auto prefix_ok = [&](const mx::array& a, int tail_rank) -> bool {
    if (static_cast<int>(a.ndim()) != (batched ? 1 : 0) + tail_rank) return false;
    if (batched && a.shape(0) != B64) return false;
    return true;
  };
  if (ks.shape() != qs.shape() || !prefix_ok(vs, 3) ||
      vs.shape(r - 3) != N64 || vs.shape(r - 2) != H64) {
    throw std::invalid_argument(std::string(who) + ": scalar shape mismatch");
  }
  if (kp.shape() != qp.shape() || !prefix_ok(qp, 4) || !prefix_ok(vp, 4) ||
      qp.shape(r - 3) != N64 || qp.shape(r - 2) != H64 || qp.shape(r) != 3 ||
      vp.shape(r - 3) != N64 || vp.shape(r - 2) != H64 || vp.shape(r) != 3) {
    throw std::invalid_argument(std::string(who) + ": point shape mismatch");
  }
  if (!prefix_ok(z, 3) || z.shape(r - 3) != N64 || z.shape(r - 2) != N64) {
    throw std::invalid_argument(std::string(who) + ": pair_act shape mismatch");
  }
  if (!prefix_ok(bias, 3) || bias.shape(r - 3) != N64 ||
      bias.shape(r - 2) != N64 || bias.shape(r - 1) != H64) {
    throw std::invalid_argument(std::string(who) + ": pair_bias shape mismatch");
  }
  if (!prefix_ok(mask, 2) || mask.shape(r - 3) != N64 ||
      mask.shape(r - 2) != N64) {
    throw std::invalid_argument(std::string(who) + ": mask_2d shape mismatch");
  }

  int pw_batched = 0;
  if (pw.ndim() == 1 && pw.shape(0) == H64) {
    pw_batched = 0;
  } else if (batched && pw.ndim() == 2 && pw.shape(0) == B64 &&
             pw.shape(1) == H64) {
    pw_batched = 1;
  } else {
    throw std::invalid_argument(std::string(who) + ": point_weights shape mismatch");
  }

  RequireDtype(qs, mx::float32, who, "q_scalar");
  RequireDtype(ks, mx::float32, who, "k_scalar");
  RequireDtype(vs, mx::float32, who, "v_scalar");
  RequireDtype(qp, mx::float32, who, "q_point");
  RequireDtype(kp, mx::float32, who, "k_point");
  RequireDtype(vp, mx::float32, who, "v_point");
  if (z.dtype() != mx::float32 && z.dtype() != mx::bfloat16) {
    throw std::invalid_argument(std::string(who) +
                                ": pair_act must be float32 or bfloat16");
  }
  RequireDtype(bias, mx::float32, who, "pair_bias");
  RequireDtype(mask, mx::float32, who, "mask_2d");
  RequireDtype(pw, mx::float32, who, "point_weights");

  IpaParams p;
  p.B = static_cast<int32_t>(B64);
  p.N = static_cast<int32_t>(N64);
  p.H = static_cast<int32_t>(H64);
  p.C_s = static_cast<int32_t>(Cs64);
  p.C_sv = static_cast<int32_t>(Csv64);
  p.P_qk = static_cast<int32_t>(Pqk64);
  p.P_v = static_cast<int32_t>(Pv64);
  p.C_z = static_cast<int32_t>(Cz64);
  p.pw_batched = pw_batched;
  p.w_c = w_c;
  p.w_l = w_l;
  p.mask_penalty = kMaskPenalty;
  return p;
}

inline bool CanUseFastKernel(const IpaParams& p) {
  return p.C_z == 128 && p.H == 12 && p.C_s == 16 && p.C_sv == 16 &&
         p.P_qk == 4 && p.P_v == 8;
}

inline mx::Shape MakeShape(bool batched, int B, int d0, int d1) {
  if (batched) return {B, d0, d1};
  return {d0, d1};
}
inline mx::Shape MakeShape(bool batched, int B, int d0, int d1, int d2) {
  if (batched) return {B, d0, d1, d2};
  return {d0, d1, d2};
}
inline mx::Shape MakeShape(bool batched, int B, int d0, int d1, int d2, int d3) {
  if (batched) return {B, d0, d1, d2, d3};
  return {d0, d1, d2, d3};
}

class FlashIpaFwdPrimitive : public ZeroCopyPrimitive {
 public:
  FlashIpaFwdPrimitive(mx::Stream s, IpaParams p, bool pair_bf16)
      : ZeroCopyPrimitive(s), p_(p), pair_bf16_(pair_bf16) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    if (p_.B == 0 || p_.N == 0 || p_.H == 0) return;

    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    temps.reserve(10);

    const bool use_fast = CanUseFastKernel(p_);
    const size_t pair_align = use_fast ? (pair_bf16_ ? 8u : 16u)
                                       : (pair_bf16_ ? 2u : 4u);
    const size_t vec_align = use_fast ? 16u : 4u;
    std::vector<mx::array> aligned;
    aligned.reserve(10);
    for (int i = 0; i < 10; ++i) {
      size_t req = (i == 6) ? pair_align : ((i < 6 || (use_fast && (i == 7 || i == 9))) ? vec_align : 4u);
      aligned.push_back(EnsureEncoderAligned(enc, stream(), inputs[i], req, temps));
    }

    if (use_fast) {
      mx::array p_nnh = AllocTemp({p_.B, p_.N, p_.N, p_.H}, mx::float32);
      mx::array inv_l_buf = AllocTemp({p_.B, p_.N, p_.H}, mx::float32);
      temps.push_back(p_nnh);
      temps.push_back(inv_l_buf);
      const unsigned long B = static_cast<unsigned long>(p_.B);
      const unsigned long N = static_cast<unsigned long>(p_.N);

      auto* pso0 = GetOrCompileKernel(
          stream(), "flash_ipa_v13", kFlashIpaMslSrc,
          "flash_ipa_fwd_qkvs_fast", mx::MathMode::Safe);
      SetPso(enc, pso0);
      enc.set_input_array(aligned[0], 0);   // q_s
      enc.set_input_array(aligned[1], 1);   // k_s
      enc.set_input_array(aligned[2], 2);   // v_s
      enc.set_input_array(aligned[3], 3);   // q_p
      enc.set_input_array(aligned[4], 4);   // k_p
      enc.set_input_array(aligned[5], 5);   // v_p
      enc.set_input_array(aligned[7], 6);   // pair_bias
      enc.set_input_array(aligned[8], 7);   // mask_2d
      enc.set_input_array(aligned[9], 8);   // point_weights
      enc.set_output_array(outputs[0], 9);  // out_scalar
      enc.set_output_array(outputs[1], 10); // out_point
      enc.set_output_array(outputs[3], 11); // lse
      enc.set_output_array(p_nnh, 12);
      enc.set_output_array(inv_l_buf, 13);
      SetBytes(enc, &p_, sizeof(p_), 14);
      DispatchThreadgroups(enc, (N + 1ul) / 2ul, B, 1ul, 96ul, 1ul, 1ul);
      enc.barrier();

      auto* pso1 = GetOrCompileKernel(
          stream(), "flash_ipa_v13", kFlashIpaMslSrc,
          pair_bf16_ ? "flash_ipa_fwd_pair_v7_bf16"
                     : "flash_ipa_fwd_pair_v7_f32",
          mx::MathMode::Safe);
      SetPso(enc, pso1);
      enc.set_input_array(aligned[6], 0);   // pair_act
      enc.set_input_array(p_nnh, 1);
      enc.set_input_array(inv_l_buf, 2);
      enc.set_output_array(outputs[2], 3);  // out_pair
      SetBytes(enc, &p_, sizeof(p_), 4);
      DispatchThreadgroups(enc, N, B, 1ul, 96ul, 1ul, 1ul);
    } else {
      const char* kname = pair_bf16_ ? "flash_ipa_fwd_general_bf16"
                                     : "flash_ipa_fwd_general_f32";
      auto* pso = GetOrCompileKernel(stream(), "flash_ipa_v4", kFlashIpaMslSrc,
                                     kname, mx::MathMode::Safe);
      SetPso(enc, pso);
      for (int i = 0; i < 10; ++i) enc.set_input_array(aligned[i], i);
      for (int i = 0; i < 4; ++i) enc.set_output_array(outputs[i], 10 + i);
      SetBytes(enc, &p_, sizeof(p_), 14);
      DispatchThreadgroups(enc, static_cast<unsigned long>(p_.H),
                           static_cast<unsigned long>(p_.N),
                           static_cast<unsigned long>(p_.B), 32ul, 1ul, 1ul);
    }
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "FlashIpaFwd"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const FlashIpaFwdPrimitive*>(&other);
    return o && pair_bf16_ == o->pair_bf16_ &&
           std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  IpaParams p_;
  bool pair_bf16_;
};

class FlashIpaBwdPrimitive : public ZeroCopyPrimitive {
 public:
  FlashIpaBwdPrimitive(mx::Stream s, IpaParams p, bool pair_bf16)
      : ZeroCopyPrimitive(s), p_(p), pair_bf16_(pair_bf16) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    if (p_.B == 0 || p_.N == 0 || p_.H == 0) return;

    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    temps.reserve(20);

    const bool use_fast = CanUseFastKernel(p_);
    const size_t pair_align = use_fast ? (pair_bf16_ ? 8u : 16u)
                                       : (pair_bf16_ ? 2u : 4u);
    const size_t vec_align = use_fast ? 16u : 4u;
    std::vector<mx::array> aligned;
    aligned.reserve(14);
    for (int i = 0; i < 14; ++i) {
      size_t req = (i == 9) ? pair_align : ((i == 11) ? 4u : vec_align);
      aligned.push_back(EnsureEncoderAligned(enc, stream(), inputs[i], req, temps));
    }

    const unsigned long B = static_cast<unsigned long>(p_.B);
    const unsigned long N = static_cast<unsigned long>(p_.N);
    const unsigned long H = static_cast<unsigned long>(p_.H);

    // outputs:
    //   0:d_q_s, 1:d_k_s, 2:d_v_s, 3:d_q_p, 4:d_k_p, 5:d_v_p,
    //   6:d_pair_act, 7:d_pair_bias, 8:d_point_weights
    if (use_fast) {
      mx::array p_nnh = AllocTemp({p_.B, p_.N, p_.N, p_.H}, mx::float32);
      mx::array dp_nnh = AllocTemp({p_.B, p_.N, p_.N, p_.H}, mx::float32);
      mx::array dpw_part = AllocTemp({p_.B, p_.N, p_.H}, mx::float32);
      mx::array m_fix = AllocTemp({p_.B, p_.N, p_.H}, mx::float32);
      mx::array inv_l_fix = AllocTemp({p_.B, p_.N, p_.H}, mx::float32);
      temps.push_back(p_nnh);
      temps.push_back(dp_nnh);
      temps.push_back(dpw_part);
      temps.push_back(m_fix);
      temps.push_back(inv_l_fix);

      // Rare-path prepass: computes (m_i, inv_l) ONCE for any all-masked row (lse < -1e4f).
      auto* pso_prep = GetOrCompileKernel(
          stream(), "flash_ipa_v15", kFlashIpaMslSrc,
          "flash_ipa_bwd_prep_extreme_fast", mx::MathMode::Safe);
      SetPso(enc, pso_prep);
      enc.set_input_array(aligned[3], 0);   // q_s
      enc.set_input_array(aligned[4], 1);   // k_s
      enc.set_input_array(aligned[6], 2);   // q_p
      enc.set_input_array(aligned[7], 3);   // k_p
      enc.set_input_array(aligned[10], 4);  // pair_bias
      enc.set_input_array(aligned[11], 5);  // mask_2d
      enc.set_input_array(aligned[12], 6);  // point_weights
      enc.set_input_array(aligned[13], 7);  // lse
      enc.set_output_array(m_fix, 8);
      enc.set_output_array(inv_l_fix, 9);
      SetBytes(enc, &p_, sizeof(p_), 10);
      DispatchThreadgroups(enc, N, 3ul, B, 128ul, 1ul, 1ul);
      enc.barrier();

      auto* pso0 = GetOrCompileKernel(
          stream(), "flash_ipa_v15", kFlashIpaMslSrc,
          "flash_ipa_bwd_p0_fast", mx::MathMode::Safe);
      SetPso(enc, pso0);
      enc.set_input_array(aligned[0], 0);   // d_os
      enc.set_input_array(aligned[1], 1);   // d_op
      enc.set_input_array(aligned[3], 2);   // q_s
      enc.set_input_array(aligned[4], 3);   // k_s
      enc.set_input_array(aligned[5], 4);   // v_s
      enc.set_input_array(aligned[6], 5);   // q_p
      enc.set_input_array(aligned[7], 6);   // k_p
      enc.set_input_array(aligned[8], 7);   // v_p
      enc.set_input_array(aligned[10], 8);  // pair_bias
      enc.set_input_array(aligned[11], 9);  // mask_2d
      enc.set_input_array(aligned[12], 10); // point_weights
      enc.set_input_array(aligned[13], 11); // lse
      enc.set_input_array(m_fix, 12);
      enc.set_input_array(inv_l_fix, 13);
      enc.set_output_array(p_nnh, 14);
      enc.set_output_array(dp_nnh, 15);
      SetBytes(enc, &p_, sizeof(p_), 16);
      DispatchThreadgroups(enc, (N + 31ul) / 32ul, (N + 1ul) / 2ul, B, 96ul, 1ul, 1ul);
      enc.barrier();

      // Pass 1: pair_act -> d_pair_act + dp_nnh += dp_z (0 B TG mem, 0 barriers).
      auto* pso1 = GetOrCompileKernel(
          stream(), "flash_ipa_v13", kFlashIpaMslSrc,
          pair_bf16_ ? "flash_ipa_bwd_pair_v3_bf16"
                     : "flash_ipa_bwd_pair_v3_f32",
          mx::MathMode::Safe);
      SetPso(enc, pso1);
      enc.set_input_array(aligned[9], 0);   // pair_act
      enc.set_input_array(p_nnh, 1);
      enc.set_input_array(aligned[2], 2);   // d_out_pair
      enc.set_output_array(outputs[6], 3);  // d_pair_act
      enc.set_output_array(dp_nnh, 4);
      SetBytes(enc, &p_, sizeof(p_), 5);
      DispatchThreadgroups(enc, (N + 7ul) / 8ul, N, B, 128ul, 1ul, 1ul);
      enc.barrier();

      // Pass 2: zero-reread float4 p_nnh/dp_nnh/d_pair_bias, 3 SGs x 4 heads.
      auto* pso2 = GetOrCompileKernel(
          stream(), "flash_ipa_v13", kFlashIpaMslSrc,
          "flash_ipa_bwd_p2_v12", mx::MathMode::Safe);
      SetPso(enc, pso2);
      enc.set_input_array(aligned[3], 0);   // q_s
      enc.set_input_array(aligned[4], 1);   // k_s
      enc.set_input_array(aligned[6], 2);   // q_p
      enc.set_input_array(aligned[7], 3);   // k_p
      enc.set_input_array(aligned[12], 4);  // point_weights
      enc.set_input_array(p_nnh, 5);
      enc.set_input_array(dp_nnh, 6);
      enc.set_output_array(outputs[0], 7);
      enc.set_output_array(outputs[3], 8);
      enc.set_output_array(outputs[7], 9);
      enc.set_output_array(dpw_part, 10);
      SetBytes(enc, &p_, sizeof(p_), 11);
      DispatchThreadgroups(enc, N, B, 1ul, 96ul, 1ul, 1ul);
      enc.barrier();

      // Pass 3: j-coalesced, TG=128 (4 consecutive heads sharing cache lines).
      auto* pso3 = GetOrCompileKernel(
          stream(), "flash_ipa_v13", kFlashIpaMslSrc,
          "flash_ipa_bwd_p3_v9", mx::MathMode::Safe);
      SetPso(enc, pso3);
      enc.set_input_array(aligned[0], 0);   // d_os
      enc.set_input_array(aligned[1], 1);   // d_op
      enc.set_input_array(aligned[3], 2);   // q_s
      enc.set_input_array(aligned[6], 3);   // q_p
      enc.set_input_array(aligned[7], 4);   // k_p
      enc.set_input_array(aligned[12], 5);  // point_weights
      enc.set_input_array(p_nnh, 6);
      enc.set_input_array(outputs[7], 7);
      enc.set_output_array(outputs[2], 8);
      enc.set_output_array(outputs[1], 9);
      enc.set_output_array(outputs[5], 10);
      enc.set_output_array(outputs[4], 11);
      SetBytes(enc, &p_, sizeof(p_), 12);
      DispatchThreadgroups(enc, (N + 7ul) / 8ul, 3ul, B, 128ul, 1ul, 1ul);

      // Pass 4: deterministic IEEE-FP32 reduction for d_point_weights.
      auto* pso4 = GetOrCompileKernel(
          stream(), "flash_ipa_v13", kFlashIpaMslSrc,
          "flash_ipa_bwd_p4_dpw", mx::MathMode::Safe);
      SetPso(enc, pso4);
      enc.set_input_array(dpw_part, 0);
      enc.set_output_array(outputs[8], 1);
      SetBytes(enc, &p_, sizeof(p_), 2);
      const unsigned long pw_count = p_.pw_batched ? (B * H) : H;
      DispatchThreadgroups(enc, pw_count, 1ul, 1ul, 32ul, 1ul, 1ul);
    } else {
      mx::array p_buf = AllocTemp({p_.B, p_.H, p_.N, p_.N}, mx::float32);
      mx::array dp_dl_buf = AllocTemp({p_.B, p_.H, p_.N, p_.N}, mx::float32);
      mx::array D_buf = AllocTemp({p_.B, p_.N, p_.H}, mx::float32);
      mx::array dpw_part = AllocTemp({p_.B, p_.N, p_.H}, mx::float32);
      temps.push_back(p_buf);
      temps.push_back(dp_dl_buf);
      temps.push_back(D_buf);
      temps.push_back(dpw_part);
      // General scalar fallback path (arbitrary dims).
      auto* pso1 = GetOrCompileKernel(
          stream(), "flash_ipa_v1", kFlashIpaMslSrc,
          pair_bf16_ ? "flash_ipa_bwd_p1_general_bf16"
                     : "flash_ipa_bwd_p1_general_f32",
          mx::MathMode::Safe);
      SetPso(enc, pso1);
      for (int i = 0; i < 14; ++i) enc.set_input_array(aligned[i], i);
      enc.set_output_array(p_buf, 14);
      enc.set_output_array(dp_dl_buf, 15);
      enc.set_output_array(D_buf, 16);
      SetBytes(enc, &p_, sizeof(p_), 17);
      DispatchThreadgroups(enc, H, N, B, 32ul, 1ul, 1ul);
      enc.barrier();

      auto* psod = GetOrCompileKernel(
          stream(), "flash_ipa_v1", kFlashIpaMslSrc,
          pair_bf16_ ? "flash_ipa_bwd_dpair_general_bf16"
                     : "flash_ipa_bwd_dpair_general_f32",
          mx::MathMode::Safe);
      SetPso(enc, psod);
      enc.set_input_array(p_buf, 0);
      enc.set_input_array(aligned[2], 1);
      enc.set_output_array(outputs[6], 2);
      SetBytes(enc, &p_, sizeof(p_), 3);
      const unsigned long total_z =
          B * N * N * static_cast<unsigned long>(p_.C_z);
      Dispatch1D(enc, total_z, 256ul);

      auto* pso2 = GetOrCompileKernel(
          stream(), "flash_ipa_v1", kFlashIpaMslSrc,
          "flash_ipa_bwd_p2_general", mx::MathMode::Safe);
      SetPso(enc, pso2);
      enc.set_input_array(aligned[3], 0);
      enc.set_input_array(aligned[4], 1);
      enc.set_input_array(aligned[6], 2);
      enc.set_input_array(aligned[7], 3);
      enc.set_input_array(aligned[12], 4);
      enc.set_input_array(p_buf, 5);
      enc.set_output_array(dp_dl_buf, 6);
      enc.set_input_array(D_buf, 7);
      enc.set_output_array(outputs[0], 8);
      enc.set_output_array(outputs[3], 9);
      enc.set_output_array(outputs[7], 10);
      enc.set_output_array(dpw_part, 11);
      SetBytes(enc, &p_, sizeof(p_), 12);
      DispatchThreadgroups(enc, H, N, B, 32ul, 1ul, 1ul);
      enc.barrier();

      auto* pso3 = GetOrCompileKernel(
          stream(), "flash_ipa_v1", kFlashIpaMslSrc,
          "flash_ipa_bwd_p3_general", mx::MathMode::Safe);
      SetPso(enc, pso3);
      enc.set_input_array(aligned[0], 0);
      enc.set_input_array(aligned[1], 1);
      enc.set_input_array(aligned[3], 2);
      enc.set_input_array(aligned[6], 3);
      enc.set_input_array(aligned[7], 4);
      enc.set_input_array(aligned[12], 5);
      enc.set_input_array(p_buf, 6);
      enc.set_input_array(dp_dl_buf, 7);
      enc.set_output_array(outputs[2], 8);
      enc.set_output_array(outputs[1], 9);
      enc.set_output_array(outputs[5], 10);
      enc.set_output_array(outputs[4], 11);
      SetBytes(enc, &p_, sizeof(p_), 12);
      DispatchThreadgroups(enc, H, N, B, 32ul, 1ul, 1ul);

      // Pass 4: deterministic IEEE-FP32 reduction for d_point_weights.
      auto* pso4 = GetOrCompileKernel(
          stream(), "flash_ipa_v1", kFlashIpaMslSrc,
          "flash_ipa_bwd_p4_dpw", mx::MathMode::Safe);
      SetPso(enc, pso4);
      enc.set_input_array(dpw_part, 0);
      enc.set_output_array(outputs[8], 1);
      SetBytes(enc, &p_, sizeof(p_), 2);
      const unsigned long pw_count = p_.pw_batched ? (B * H) : H;
      DispatchThreadgroups(enc, pw_count, 1ul, 1ul, 32ul, 1ul, 1ul);
    }

    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "FlashIpaBwd"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const FlashIpaBwdPrimitive*>(&other);
    return o && pair_bf16_ == o->pair_bf16_ &&
           std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  IpaParams p_;
  bool pair_bf16_;
};

IpaFusedLnParams ParseAndValidateIpaFusedLn(
    const std::vector<mx::array>& inputs,
    int base_idx,
    int num_heads,
    int c_scalar,
    int num_qk_points,
    int num_v_points,
    float w_c,
    float w_l,
    bool* is_batched_out,
    const char* who) {
  const mx::array& qs = inputs[base_idx + 0];
  const mx::array& ks = inputs[base_idx + 1];
  const mx::array& vs = inputs[base_idx + 2];
  const mx::array& qp = inputs[base_idx + 3];
  const mx::array& kp = inputs[base_idx + 4];
  const mx::array& vp = inputs[base_idx + 5];
  const mx::array& raw_pair = inputs[base_idx + 6];
  const mx::array& ln_mean = inputs[base_idx + 7];
  const mx::array& ln_rstd = inputs[base_idx + 8];
  const mx::array& ln_scale = inputs[base_idx + 9];
  const mx::array& ln_offset = inputs[base_idx + 10];
  const mx::array& bias = inputs[base_idx + 11];
  const mx::array& mask = inputs[base_idx + 12];
  const mx::array& pw = inputs[base_idx + 13];

  const int r = static_cast<int>(qs.ndim());
  if (r != 3 && r != 4) {
    throw std::invalid_argument(std::string(who) + ": q_scalar must be rank 3 or 4");
  }
  const bool batched = (r == 4);
  if (is_batched_out) *is_batched_out = batched;
  const int64_t B64 = batched ? qs.shape(0) : 1;
  const int64_t N64 = qs.shape(r - 3);
  const int64_t H64 = qs.shape(r - 2);
  const int64_t Cs64 = qs.shape(r - 1);
  const int64_t Csv64 = vs.shape(r - 1);
  const int64_t Pqk64 = qp.shape(r - 1);
  const int64_t Pv64 = vp.shape(r - 1);
  const int64_t Cz64 = raw_pair.shape(raw_pair.ndim() - 1);

  if (H64 != num_heads || Cs64 != c_scalar || Pqk64 != num_qk_points ||
      Pv64 != num_v_points) {
    throw std::invalid_argument(std::string(who) + ": attrs/shape mismatch");
  }
  if (B64 < 0 || N64 < 0 || H64 <= 0 || Cs64 <= 0 || Csv64 <= 0 ||
      Pqk64 < 0 || Pv64 < 0 || Cz64 <= 0) {
    throw std::invalid_argument(std::string(who) + ": invalid dimension size");
  }
  if (B64 > std::numeric_limits<int32_t>::max() ||
      N64 > std::numeric_limits<int32_t>::max() ||
      H64 > std::numeric_limits<int32_t>::max() ||
      Cs64 > std::numeric_limits<int32_t>::max() ||
      Csv64 > std::numeric_limits<int32_t>::max() ||
      Pqk64 > std::numeric_limits<int32_t>::max() ||
      Pv64 > std::numeric_limits<int32_t>::max() ||
      Cz64 > std::numeric_limits<int32_t>::max()) {
    throw std::invalid_argument(std::string(who) + ": dimension exceeds int32");
  }

  auto prefix_ok = [&](const mx::array& a, int tail_rank) -> bool {
    if (static_cast<int>(a.ndim()) != (batched ? 1 : 0) + tail_rank) return false;
    if (batched && a.shape(0) != B64) return false;
    return true;
  };
  if (ks.shape() != qs.shape() || !prefix_ok(vs, 3) ||
      vs.shape(r - 3) != N64 || vs.shape(r - 2) != H64) {
    throw std::invalid_argument(std::string(who) + ": scalar shape mismatch");
  }
  if (kp.shape() != qp.shape() || !prefix_ok(qp, 4) || !prefix_ok(vp, 4) ||
      qp.shape(r - 3) != N64 || qp.shape(r - 2) != H64 || qp.shape(r) != 3 ||
      vp.shape(r - 3) != N64 || vp.shape(r - 2) != H64 || vp.shape(r) != 3) {
    throw std::invalid_argument(std::string(who) + ": point shape mismatch");
  }
  if (!prefix_ok(raw_pair, 3) || raw_pair.shape(r - 3) != N64 ||
      raw_pair.shape(r - 2) != N64) {
    throw std::invalid_argument(std::string(who) + ": raw_pair_bf16 shape mismatch");
  }
  auto stats_ok = [&](const mx::array& a) -> bool {
    const int base_rank = batched ? 3 : 2;
    const int nd = static_cast<int>(a.ndim());
    if (nd != base_rank && !(nd == base_rank + 1 && a.shape(base_rank) == 1)) {
      return false;
    }
    if (batched && a.shape(0) != B64) return false;
    return a.shape(batched ? 1 : 0) == N64 && a.shape(batched ? 2 : 1) == N64;
  };
  if (!stats_ok(ln_mean) || !stats_ok(ln_rstd) ||
      ln_mean.shape() != ln_rstd.shape()) {
    throw std::invalid_argument(std::string(who) +
                                ": pair_ln_mean/rstd shape mismatch");
  }
  int ln_affine_batched = 0;
  if (ln_scale.ndim() == 1 && ln_scale.shape(0) == Cz64) {
    ln_affine_batched = 0;
  } else if (batched && ln_scale.ndim() == 2 && ln_scale.shape(0) == B64 &&
             ln_scale.shape(1) == Cz64) {
    ln_affine_batched = 1;
  } else {
    throw std::invalid_argument(std::string(who) +
                                ": pair_ln_scale shape mismatch");
  }
  if (ln_offset.shape() != ln_scale.shape()) {
    throw std::invalid_argument(std::string(who) +
                                ": pair_ln_offset shape mismatch");
  }
  if (!prefix_ok(bias, 3) || bias.shape(r - 3) != N64 ||
      bias.shape(r - 2) != N64 || bias.shape(r - 1) != H64) {
    throw std::invalid_argument(std::string(who) + ": pair_bias shape mismatch");
  }
  if (!prefix_ok(mask, 2) || mask.shape(r - 3) != N64 ||
      mask.shape(r - 2) != N64) {
    throw std::invalid_argument(std::string(who) + ": mask_2d shape mismatch");
  }
  int pw_batched = 0;
  if (pw.ndim() == 1 && pw.shape(0) == H64) {
    pw_batched = 0;
  } else if (batched && pw.ndim() == 2 && pw.shape(0) == B64 &&
             pw.shape(1) == H64) {
    pw_batched = 1;
  } else {
    throw std::invalid_argument(std::string(who) + ": point_weights shape mismatch");
  }

  RequireDtype(qs, mx::float32, who, "q_scalar");
  RequireDtype(ks, mx::float32, who, "k_scalar");
  RequireDtype(vs, mx::float32, who, "v_scalar");
  RequireDtype(qp, mx::float32, who, "q_point");
  RequireDtype(kp, mx::float32, who, "k_point");
  RequireDtype(vp, mx::float32, who, "v_point");
  RequireDtype(raw_pair, mx::bfloat16, who, "raw_pair_bf16");
  RequireDtype(ln_mean, mx::float32, who, "pair_ln_mean");
  RequireDtype(ln_rstd, mx::float32, who, "pair_ln_rstd");
  RequireDtype(ln_scale, mx::float32, who, "pair_ln_scale");
  RequireDtype(ln_offset, mx::float32, who, "pair_ln_offset");
  RequireDtype(bias, mx::float32, who, "pair_bias");
  RequireDtype(mask, mx::float32, who, "mask_2d");
  RequireDtype(pw, mx::float32, who, "point_weights");

  IpaFusedLnParams pf{};
  pf.base.B = static_cast<int32_t>(B64);
  pf.base.N = static_cast<int32_t>(N64);
  pf.base.H = static_cast<int32_t>(H64);
  pf.base.C_s = static_cast<int32_t>(Cs64);
  pf.base.C_sv = static_cast<int32_t>(Csv64);
  pf.base.P_qk = static_cast<int32_t>(Pqk64);
  pf.base.P_v = static_cast<int32_t>(Pv64);
  pf.base.C_z = static_cast<int32_t>(Cz64);
  pf.base.pw_batched = pw_batched;
  pf.base.w_c = w_c;
  pf.base.w_l = w_l;
  pf.base.mask_penalty = kMaskPenalty;
  pf.ln_affine_batched = ln_affine_batched;
  const bool fast = (Cz64 == 128 && H64 == 12 && Cs64 == 16 && Csv64 == 16 &&
                     Pqk64 == 4 && Pv64 == 8);
  pf.n_groups = (fast && N64 >= 64 && N64 < 256) ? 2 : 1;
  return pf;
}

class FlashIpaFusedLnFwdPrimitive : public ZeroCopyPrimitive {
 public:
  FlashIpaFusedLnFwdPrimitive(mx::Stream s, IpaFusedLnParams pf)
      : ZeroCopyPrimitive(s), pf_(pf) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    const IpaParams& p = pf_.base;
    if (p.B == 0 || p.N == 0 || p.H == 0) return;

    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    temps.reserve(16);

    const bool use_fast = CanUseFastKernel(p);
    const size_t pair_align = use_fast ? 8u : 2u;
    const size_t vec_align = use_fast ? 16u : 4u;
    std::vector<mx::array> aligned;
    aligned.reserve(14);
    for (int i = 0; i < 14; ++i) {
      size_t req = 4u;
      if (i == 6) {
        req = pair_align;
      } else if (i < 6 || (use_fast && (i == 9 || i == 10 || i == 11 || i == 13))) {
        req = vec_align;
      }
      aligned.push_back(EnsureEncoderAligned(enc, stream(), inputs[i], req, temps));
    }

    if (use_fast) {
      mx::array p_nnh = AllocTemp({p.B, p.N, p.N, p.H}, mx::float32);
      mx::array inv_l_buf = AllocTemp({p.B, p.N, p.H}, mx::float32);
      temps.push_back(p_nnh);
      temps.push_back(inv_l_buf);
      const unsigned long B = static_cast<unsigned long>(p.B);
      const unsigned long N = static_cast<unsigned long>(p.N);

      auto* pso0 = GetOrCompileKernel(
          stream(), "flash_ipa_v13", kFlashIpaMslSrc,
          "flash_ipa_fwd_qkvs_fast", mx::MathMode::Safe);
      SetPso(enc, pso0);
      enc.set_input_array(aligned[0], 0);   // q_s
      enc.set_input_array(aligned[1], 1);   // k_s
      enc.set_input_array(aligned[2], 2);   // v_s
      enc.set_input_array(aligned[3], 3);   // q_p
      enc.set_input_array(aligned[4], 4);   // k_p
      enc.set_input_array(aligned[5], 5);   // v_p
      enc.set_input_array(aligned[11], 6);  // pair_bias
      enc.set_input_array(aligned[12], 7);  // mask_2d
      enc.set_input_array(aligned[13], 8);  // point_weights
      enc.set_output_array(outputs[0], 9);  // out_scalar
      enc.set_output_array(outputs[1], 10); // out_point
      enc.set_output_array(outputs[3], 11); // lse
      enc.set_output_array(p_nnh, 12);
      enc.set_output_array(inv_l_buf, 13);
      SetBytes(enc, &p, sizeof(p), 14);
      DispatchThreadgroups(enc, (N + 1ul) / 2ul, B, 1ul, 96ul, 1ul, 1ul);
      enc.barrier();

      auto* pso1 = GetOrCompileKernel(
          stream(), "flash_ipa_ln_v3", kFlashIpaMslSrc,
          "flash_ipa_fwd_pair_v7_bf16_ln", mx::MathMode::Safe);
      SetPso(enc, pso1);
      enc.set_input_array(aligned[6], 0);   // raw_pair_bf16
      enc.set_input_array(aligned[7], 1);   // ln_mean
      enc.set_input_array(aligned[8], 2);   // ln_rstd
      enc.set_input_array(aligned[9], 3);   // ln_scale
      enc.set_input_array(aligned[10], 4);  // ln_offset
      enc.set_input_array(p_nnh, 5);
      enc.set_input_array(inv_l_buf, 6);
      enc.set_output_array(outputs[2], 7);  // out_pair
      SetBytes(enc, &pf_, sizeof(pf_), 8);
      DispatchThreadgroups(enc, N, B, 1ul, 96ul, 1ul, 1ul);
    } else {
      auto* pso = GetOrCompileKernel(
          stream(), "flash_ipa_ln_v3", kFlashIpaMslSrc,
          "flash_ipa_fwd_general_bf16_ln", mx::MathMode::Safe);
      SetPso(enc, pso);
      for (int i = 0; i < 14; ++i) enc.set_input_array(aligned[i], i);
      for (int i = 0; i < 4; ++i) enc.set_output_array(outputs[i], 14 + i);
      SetBytes(enc, &pf_, sizeof(pf_), 18);
      DispatchThreadgroups(enc, static_cast<unsigned long>(p.H),
                           static_cast<unsigned long>(p.N),
                           static_cast<unsigned long>(p.B), 32ul, 1ul, 1ul);
    }
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "FlashIpaFusedLnFwd"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const FlashIpaFusedLnFwdPrimitive*>(&other);
    return o && std::memcmp(&pf_, &o->pf_, sizeof(pf_)) == 0;
  }

 private:
  IpaFusedLnParams pf_;
};

class FlashIpaFusedLnBwdPrimitive : public ZeroCopyPrimitive {
 public:
  FlashIpaFusedLnBwdPrimitive(mx::Stream s, IpaFusedLnParams pf)
      : ZeroCopyPrimitive(s), pf_(pf) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    const IpaParams& p = pf_.base;
    if (p.B == 0 || p.N == 0 || p.H == 0) return;

    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    temps.reserve(28);

    const bool use_fast = CanUseFastKernel(p);
    const size_t pair_align = use_fast ? 8u : 2u;
    const size_t vec_align = use_fast ? 16u : 4u;
    std::vector<mx::array> aligned;
    aligned.reserve(18);
    for (int i = 0; i < 18; ++i) {
      size_t req = 4u;
      if (i == 9) {
        req = pair_align;
      } else if (i == 10 || i == 11 || i == 15) {
        req = 4u;
      } else {
        req = vec_align;
      }
      aligned.push_back(EnsureEncoderAligned(enc, stream(), inputs[i], req, temps));
    }

    const unsigned long B = static_cast<unsigned long>(p.B);
    const unsigned long N = static_cast<unsigned long>(p.N);
    const unsigned long H = static_cast<unsigned long>(p.H);
    const unsigned long Cz = static_cast<unsigned long>(p.C_z);
    const unsigned long b_ln_out = pf_.ln_affine_batched ? B : 1ul;
    const unsigned long pw_count = p.pw_batched ? (B * H) : H;

    // outputs (11):
    //   0:d_q_s, 1:d_k_s, 2:d_v_s, 3:d_q_p, 4:d_k_p, 5:d_v_p,
    //   6:d_raw_pair_bf16, 7:d_ln_scale, 8:d_ln_offset, 9:d_pair_bias,
    //   10:d_point_weights
    if (use_fast) {
      const int n_groups = pf_.n_groups;
      mx::array p_nnh = AllocTemp({p.B, p.N, p.N, p.H}, mx::float32);
      mx::array dp_nnh = AllocTemp({p.B, p.N, p.N, p.H}, mx::float32);
      mx::array dpw_part = AllocTemp({p.B, p.N, p.H}, mx::float32);
      mx::array m_fix = AllocTemp({p.B, p.N, p.H}, mx::float32);
      mx::array inv_l_fix = AllocTemp({p.B, p.N, p.H}, mx::float32);
      mx::array d_scale_part = AllocTemp({p.B, p.N * n_groups, p.C_z}, mx::float32);
      mx::array d_offset_part = AllocTemp({p.B, p.N * n_groups, p.C_z}, mx::float32);
      temps.push_back(p_nnh);
      temps.push_back(dp_nnh);
      temps.push_back(dpw_part);
      temps.push_back(m_fix);
      temps.push_back(inv_l_fix);
      temps.push_back(d_scale_part);
      temps.push_back(d_offset_part);

      auto* pso_prep = GetOrCompileKernel(
          stream(), "flash_ipa_v15", kFlashIpaMslSrc,
          "flash_ipa_bwd_prep_extreme_fast", mx::MathMode::Safe);
      SetPso(enc, pso_prep);
      enc.set_input_array(aligned[3], 0);   // q_s
      enc.set_input_array(aligned[4], 1);   // k_s
      enc.set_input_array(aligned[6], 2);   // q_p
      enc.set_input_array(aligned[7], 3);   // k_p
      enc.set_input_array(aligned[14], 4);  // pair_bias
      enc.set_input_array(aligned[15], 5);  // mask_2d
      enc.set_input_array(aligned[16], 6);  // point_weights
      enc.set_input_array(aligned[17], 7);  // lse
      enc.set_output_array(m_fix, 8);
      enc.set_output_array(inv_l_fix, 9);
      SetBytes(enc, &p, sizeof(p), 10);
      DispatchThreadgroups(enc, N, 3ul, B, 128ul, 1ul, 1ul);
      enc.barrier();

      auto* pso0 = GetOrCompileKernel(
          stream(), "flash_ipa_v15", kFlashIpaMslSrc,
          "flash_ipa_bwd_p0_fast", mx::MathMode::Safe);
      SetPso(enc, pso0);
      enc.set_input_array(aligned[0], 0);   // d_os
      enc.set_input_array(aligned[1], 1);   // d_op
      enc.set_input_array(aligned[3], 2);   // q_s
      enc.set_input_array(aligned[4], 3);   // k_s
      enc.set_input_array(aligned[5], 4);   // v_s
      enc.set_input_array(aligned[6], 5);   // q_p
      enc.set_input_array(aligned[7], 6);   // k_p
      enc.set_input_array(aligned[8], 7);   // v_p
      enc.set_input_array(aligned[14], 8);  // pair_bias
      enc.set_input_array(aligned[15], 9);  // mask_2d
      enc.set_input_array(aligned[16], 10); // point_weights
      enc.set_input_array(aligned[17], 11); // lse
      enc.set_input_array(m_fix, 12);
      enc.set_input_array(inv_l_fix, 13);
      enc.set_output_array(p_nnh, 14);
      enc.set_output_array(dp_nnh, 15);
      SetBytes(enc, &p, sizeof(p), 16);
      DispatchThreadgroups(enc, (N + 31ul) / 32ul, (N + 1ul) / 2ul, B, 96ul, 1ul, 1ul);
      enc.barrier();

      auto* pso1 = GetOrCompileKernel(
          stream(), "flash_ipa_ln_v3", kFlashIpaMslSrc,
          "flash_ipa_bwd_pair_v3_bf16_ln", mx::MathMode::Safe);
      SetPso(enc, pso1);
      enc.set_input_array(aligned[9], 0);   // raw_pair_bf16
      enc.set_input_array(p_nnh, 1);
      enc.set_input_array(aligned[2], 2);   // d_out_pair
      enc.set_output_array(outputs[6], 3);  // d_raw_pair_bf16
      enc.set_output_array(dp_nnh, 4);
      enc.set_input_array(aligned[10], 5);  // ln_mean
      enc.set_input_array(aligned[11], 6);  // ln_rstd
      enc.set_input_array(aligned[12], 7);  // ln_scale
      enc.set_input_array(aligned[13], 8);  // ln_offset
      enc.set_output_array(d_scale_part, 9);
      enc.set_output_array(d_offset_part, 10);
      SetBytes(enc, &pf_, sizeof(pf_), 11);
      DispatchThreadgroups(enc, static_cast<unsigned long>(n_groups), N, B, 128ul, 1ul, 1ul);
      enc.barrier();

      auto* pso2 = GetOrCompileKernel(
          stream(), "flash_ipa_v13", kFlashIpaMslSrc,
          "flash_ipa_bwd_p2_v12", mx::MathMode::Safe);
      SetPso(enc, pso2);
      enc.set_input_array(aligned[3], 0);   // q_s
      enc.set_input_array(aligned[4], 1);   // k_s
      enc.set_input_array(aligned[6], 2);   // q_p
      enc.set_input_array(aligned[7], 3);   // k_p
      enc.set_input_array(aligned[16], 4);  // point_weights
      enc.set_input_array(p_nnh, 5);
      enc.set_input_array(dp_nnh, 6);
      enc.set_output_array(outputs[0], 7);  // d_q_s
      enc.set_output_array(outputs[3], 8);  // d_q_p
      enc.set_output_array(outputs[9], 9);  // d_pair_bias
      enc.set_output_array(dpw_part, 10);
      SetBytes(enc, &p, sizeof(p), 11);
      DispatchThreadgroups(enc, N, B, 1ul, 96ul, 1ul, 1ul);
      enc.barrier();

      auto* pso3 = GetOrCompileKernel(
          stream(), "flash_ipa_v13", kFlashIpaMslSrc,
          "flash_ipa_bwd_p3_v9", mx::MathMode::Safe);
      SetPso(enc, pso3);
      enc.set_input_array(aligned[0], 0);   // d_os
      enc.set_input_array(aligned[1], 1);   // d_op
      enc.set_input_array(aligned[3], 2);   // q_s
      enc.set_input_array(aligned[6], 3);   // q_p
      enc.set_input_array(aligned[7], 4);   // k_p
      enc.set_input_array(aligned[16], 5);  // point_weights
      enc.set_input_array(p_nnh, 6);
      enc.set_input_array(outputs[9], 7);   // d_pair_bias
      enc.set_output_array(outputs[2], 8);  // d_v_s
      enc.set_output_array(outputs[1], 9);  // d_k_s
      enc.set_output_array(outputs[5], 10); // d_v_p
      enc.set_output_array(outputs[4], 11); // d_k_p
      SetBytes(enc, &p, sizeof(p), 12);
      DispatchThreadgroups(enc, (N + 7ul) / 8ul, 3ul, B, 128ul, 1ul, 1ul);

      auto* pso4 = GetOrCompileKernel(
          stream(), "flash_ipa_v13", kFlashIpaMslSrc,
          "flash_ipa_bwd_p4_dpw", mx::MathMode::Safe);
      SetPso(enc, pso4);
      enc.set_input_array(dpw_part, 0);
      enc.set_output_array(outputs[10], 1); // d_point_weights
      SetBytes(enc, &p, sizeof(p), 2);
      DispatchThreadgroups(enc, pw_count, 1ul, 1ul, 32ul, 1ul, 1ul);

      auto* pso4_ln = GetOrCompileKernel(
          stream(), "flash_ipa_ln_v3", kFlashIpaMslSrc,
          "flash_ipa_bwd_p4_dln", mx::MathMode::Safe);
      SetPso(enc, pso4_ln);
      enc.set_input_array(d_scale_part, 0);
      enc.set_input_array(d_offset_part, 1);
      enc.set_output_array(outputs[7], 2);  // d_ln_scale
      enc.set_output_array(outputs[8], 3);  // d_ln_offset
      SetBytes(enc, &pf_, sizeof(pf_), 4);
      DispatchThreadgroups(enc, (Cz + 31ul) / 32ul, b_ln_out, 1ul, 32ul, 8ul, 1ul);
    } else {
      mx::array p_buf = AllocTemp({p.B, p.H, p.N, p.N}, mx::float32);
      mx::array dp_dl_buf = AllocTemp({p.B, p.H, p.N, p.N}, mx::float32);
      mx::array D_buf = AllocTemp({p.B, p.N, p.H}, mx::float32);
      mx::array dpw_part = AllocTemp({p.B, p.N, p.H}, mx::float32);
      mx::array d_scale_part = AllocTemp({p.B, p.N, p.C_z}, mx::float32);
      mx::array d_offset_part = AllocTemp({p.B, p.N, p.C_z}, mx::float32);
      temps.push_back(p_buf);
      temps.push_back(dp_dl_buf);
      temps.push_back(D_buf);
      temps.push_back(dpw_part);
      temps.push_back(d_scale_part);
      temps.push_back(d_offset_part);

      auto* pso1 = GetOrCompileKernel(
          stream(), "flash_ipa_ln_v3", kFlashIpaMslSrc,
          "flash_ipa_bwd_p1_general_bf16_ln", mx::MathMode::Safe);
      SetPso(enc, pso1);
      for (int i = 0; i < 18; ++i) enc.set_input_array(aligned[i], i);
      enc.set_output_array(p_buf, 18);
      enc.set_output_array(dp_dl_buf, 19);
      enc.set_output_array(D_buf, 20);
      SetBytes(enc, &pf_, sizeof(pf_), 21);
      DispatchThreadgroups(enc, H, N, B, 32ul, 1ul, 1ul);
      enc.barrier();

      auto* psod = GetOrCompileKernel(
          stream(), "flash_ipa_ln_v3", kFlashIpaMslSrc,
          "flash_ipa_bwd_dpair_general_bf16_ln", mx::MathMode::Safe);
      SetPso(enc, psod);
      enc.set_input_array(p_buf, 0);
      enc.set_input_array(aligned[2], 1);   // d_out_pair
      enc.set_input_array(aligned[9], 2);   // raw_pair_bf16
      enc.set_input_array(aligned[10], 3);  // ln_mean
      enc.set_input_array(aligned[11], 4);  // ln_rstd
      enc.set_input_array(aligned[12], 5);  // ln_scale
      enc.set_output_array(outputs[6], 6);  // d_raw_pair_bf16
      enc.set_output_array(d_scale_part, 7);
      enc.set_output_array(d_offset_part, 8);
      SetBytes(enc, &pf_, sizeof(pf_), 9);
      DispatchThreadgroups(enc, N, B, 1ul, 32ul, 1ul, 1ul);

      auto* pso2 = GetOrCompileKernel(
          stream(), "flash_ipa_v1", kFlashIpaMslSrc,
          "flash_ipa_bwd_p2_general", mx::MathMode::Safe);
      SetPso(enc, pso2);
      enc.set_input_array(aligned[3], 0);   // q_s
      enc.set_input_array(aligned[4], 1);   // k_s
      enc.set_input_array(aligned[6], 2);   // q_p
      enc.set_input_array(aligned[7], 3);   // k_p
      enc.set_input_array(aligned[16], 4);  // point_weights
      enc.set_input_array(p_buf, 5);
      enc.set_output_array(dp_dl_buf, 6);
      enc.set_input_array(D_buf, 7);
      enc.set_output_array(outputs[0], 8);  // d_q_s
      enc.set_output_array(outputs[3], 9);  // d_q_p
      enc.set_output_array(outputs[9], 10); // d_pair_bias
      enc.set_output_array(dpw_part, 11);
      SetBytes(enc, &p, sizeof(p), 12);
      DispatchThreadgroups(enc, H, N, B, 32ul, 1ul, 1ul);
      enc.barrier();

      auto* pso3 = GetOrCompileKernel(
          stream(), "flash_ipa_v1", kFlashIpaMslSrc,
          "flash_ipa_bwd_p3_general", mx::MathMode::Safe);
      SetPso(enc, pso3);
      enc.set_input_array(aligned[0], 0);   // d_os
      enc.set_input_array(aligned[1], 1);   // d_op
      enc.set_input_array(aligned[3], 2);   // q_s
      enc.set_input_array(aligned[6], 3);   // q_p
      enc.set_input_array(aligned[7], 4);   // k_p
      enc.set_input_array(aligned[16], 5);  // point_weights
      enc.set_input_array(p_buf, 6);
      enc.set_input_array(dp_dl_buf, 7);
      enc.set_output_array(outputs[2], 8);  // d_v_s
      enc.set_output_array(outputs[1], 9);  // d_k_s
      enc.set_output_array(outputs[5], 10); // d_v_p
      enc.set_output_array(outputs[4], 11); // d_k_p
      SetBytes(enc, &p, sizeof(p), 12);
      DispatchThreadgroups(enc, H, N, B, 32ul, 1ul, 1ul);

      auto* pso4 = GetOrCompileKernel(
          stream(), "flash_ipa_v1", kFlashIpaMslSrc,
          "flash_ipa_bwd_p4_dpw", mx::MathMode::Safe);
      SetPso(enc, pso4);
      enc.set_input_array(dpw_part, 0);
      enc.set_output_array(outputs[10], 1); // d_point_weights
      SetBytes(enc, &p, sizeof(p), 2);
      DispatchThreadgroups(enc, pw_count, 1ul, 1ul, 32ul, 1ul, 1ul);

      auto* pso4_ln = GetOrCompileKernel(
          stream(), "flash_ipa_ln_v3", kFlashIpaMslSrc,
          "flash_ipa_bwd_p4_dln", mx::MathMode::Safe);
      SetPso(enc, pso4_ln);
      enc.set_input_array(d_scale_part, 0);
      enc.set_input_array(d_offset_part, 1);
      enc.set_output_array(outputs[7], 2);  // d_ln_scale
      enc.set_output_array(outputs[8], 3);  // d_ln_offset
      SetBytes(enc, &pf_, sizeof(pf_), 4);
      DispatchThreadgroups(enc, (Cz + 31ul) / 32ul, b_ln_out, 1ul, 32ul, 8ul, 1ul);
    }

    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "FlashIpaFusedLnBwd"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const FlashIpaFusedLnBwdPrimitive*>(&other);
    return o && std::memcmp(&pf_, &o->pf_, sizeof(pf_)) == 0;
  }

 private:
  IpaFusedLnParams pf_;
};

}  // namespace

bool FlashIpaAvailable() {
  return mx::metal::is_available();
}

std::vector<mx::array> FlashIpaForward(const std::vector<mx::array>& inputs,
                                       int num_heads,
                                       int c_scalar,
                                       int num_qk_points,
                                       int num_v_points,
                                       float w_c,
                                       float w_l) {
  if (inputs.size() != 10) {
    throw std::invalid_argument("FlashIpaForward: expected 10 inputs");
  }
  bool batched = false;
  IpaParams p = ParseAndValidateIpa(
      inputs, 0, num_heads, c_scalar, num_qk_points, num_v_points, w_c, w_l,
      &batched, "FlashIpaForward");
  const bool pair_bf16 = (inputs[6].dtype() == mx::bfloat16);

  std::vector<mx::array> contig;
  contig.reserve(10);
  for (int i = 0; i < 10; ++i) contig.push_back(mx::contiguous(inputs[i]));

  std::vector<mx::Shape> out_shapes = {
      MakeShape(batched, p.B, p.N, p.H, p.C_sv),
      MakeShape(batched, p.B, p.N, p.H, p.P_v, 3),
      MakeShape(batched, p.B, p.N, p.H, p.C_z),
      MakeShape(batched, p.B, p.N, p.H),
  };
  std::vector<mx::Dtype> out_dtypes = {
      mx::float32, mx::float32, mx::float32, mx::float32};

  if (p.B == 0 || p.N == 0 || p.H == 0) {
    std::vector<mx::array> outs;
    for (int i = 0; i < 4; ++i) outs.push_back(mx::zeros(out_shapes[i], out_dtypes[i]));
    return outs;
  }

  auto s = mx::default_stream(mx::Device::gpu);
  return mx::array::make_arrays(
      std::move(out_shapes), std::move(out_dtypes),
      std::make_shared<FlashIpaFwdPrimitive>(s, p, pair_bf16),
      std::move(contig));
}

std::vector<mx::array> FlashIpaBackward(const std::vector<mx::array>& inputs,
                                        int num_heads,
                                        int c_scalar,
                                        int num_qk_points,
                                        int num_v_points,
                                        float w_c,
                                        float w_l) {
  if (inputs.size() != 14) {
    throw std::invalid_argument("FlashIpaBackward: expected 14 inputs");
  }
  bool batched = false;
  IpaParams p = ParseAndValidateIpa(
      inputs, 3, num_heads, c_scalar, num_qk_points, num_v_points, w_c, w_l,
      &batched, "FlashIpaBackward");
  const bool pair_bf16 = (inputs[9].dtype() == mx::bfloat16);

  RequireDtype(inputs[0], mx::float32, "FlashIpaBackward", "d_out_scalar");
  RequireDtype(inputs[1], mx::float32, "FlashIpaBackward", "d_out_point");
  RequireDtype(inputs[2], mx::float32, "FlashIpaBackward", "d_out_pair");
  RequireDtype(inputs[13], mx::float32, "FlashIpaBackward", "lse");

  const mx::Shape exp_os = MakeShape(batched, p.B, p.N, p.H, p.C_sv);
  const mx::Shape exp_op = MakeShape(batched, p.B, p.N, p.H, p.P_v, 3);
  const mx::Shape exp_oz = MakeShape(batched, p.B, p.N, p.H, p.C_z);
  const mx::Shape exp_lse = MakeShape(batched, p.B, p.N, p.H);
  if (inputs[0].shape() != exp_os || inputs[1].shape() != exp_op ||
      inputs[2].shape() != exp_oz || inputs[13].shape() != exp_lse) {
    throw std::invalid_argument("FlashIpaBackward: grad/lse shape mismatch");
  }

  std::vector<mx::array> contig;
  contig.reserve(14);
  for (int i = 0; i < 14; ++i) contig.push_back(mx::contiguous(inputs[i]));

  const int src_idx[9] = {3, 4, 5, 6, 7, 8, 9, 10, 12};
  std::vector<mx::Shape> out_shapes;
  std::vector<mx::Dtype> out_dtypes;
  out_shapes.reserve(9);
  out_dtypes.reserve(9);
  for (int i = 0; i < 9; ++i) {
    out_shapes.push_back(contig[src_idx[i]].shape());
    out_dtypes.push_back(contig[src_idx[i]].dtype());
  }

  if (p.B == 0 || p.N == 0 || p.H == 0) {
    std::vector<mx::array> outs;
    for (int i = 0; i < 9; ++i) outs.push_back(mx::zeros(out_shapes[i], out_dtypes[i]));
    return outs;
  }

  auto s = mx::default_stream(mx::Device::gpu);
  return mx::array::make_arrays(
      std::move(out_shapes), std::move(out_dtypes),
      std::make_shared<FlashIpaBwdPrimitive>(s, p, pair_bf16),
      std::move(contig));
}

bool FlashIpaFusedLnAvailable() {
  return mx::metal::is_available();
}

std::vector<mx::array> FlashIpaFusedLnForward(
    const std::vector<mx::array>& inputs,
    int num_heads,
    int c_scalar,
    int num_qk_points,
    int num_v_points,
    float w_c,
    float w_l) {
  if (inputs.size() != 14) {
    throw std::invalid_argument("FlashIpaFusedLnForward: expected 14 inputs");
  }
  bool batched = false;
  IpaFusedLnParams pf = ParseAndValidateIpaFusedLn(
      inputs, 0, num_heads, c_scalar, num_qk_points, num_v_points, w_c, w_l,
      &batched, "FlashIpaFusedLnForward");
  const IpaParams& p = pf.base;

  std::vector<mx::array> contig;
  contig.reserve(14);
  for (int i = 0; i < 14; ++i) contig.push_back(mx::contiguous(inputs[i]));

  std::vector<mx::Shape> out_shapes = {
      MakeShape(batched, p.B, p.N, p.H, p.C_sv),
      MakeShape(batched, p.B, p.N, p.H, p.P_v, 3),
      MakeShape(batched, p.B, p.N, p.H, p.C_z),
      MakeShape(batched, p.B, p.N, p.H),
  };
  std::vector<mx::Dtype> out_dtypes = {
      mx::float32, mx::float32, mx::float32, mx::float32};

  if (p.B == 0 || p.N == 0 || p.H == 0) {
    std::vector<mx::array> outs;
    for (int i = 0; i < 4; ++i) outs.push_back(mx::zeros(out_shapes[i], out_dtypes[i]));
    return outs;
  }

  auto s = mx::default_stream(mx::Device::gpu);
  return mx::array::make_arrays(
      std::move(out_shapes), std::move(out_dtypes),
      std::make_shared<FlashIpaFusedLnFwdPrimitive>(s, pf),
      std::move(contig));
}

std::vector<mx::array> FlashIpaFusedLnBackward(
    const std::vector<mx::array>& inputs,
    int num_heads,
    int c_scalar,
    int num_qk_points,
    int num_v_points,
    float w_c,
    float w_l) {
  if (inputs.size() != 18) {
    throw std::invalid_argument("FlashIpaFusedLnBackward: expected 18 inputs");
  }
  bool batched = false;
  IpaFusedLnParams pf = ParseAndValidateIpaFusedLn(
      inputs, 3, num_heads, c_scalar, num_qk_points, num_v_points, w_c, w_l,
      &batched, "FlashIpaFusedLnBackward");
  const IpaParams& p = pf.base;

  RequireDtype(inputs[0], mx::float32, "FlashIpaFusedLnBackward", "d_out_scalar");
  RequireDtype(inputs[1], mx::float32, "FlashIpaFusedLnBackward", "d_out_point");
  RequireDtype(inputs[2], mx::float32, "FlashIpaFusedLnBackward", "d_out_pair");
  RequireDtype(inputs[17], mx::float32, "FlashIpaFusedLnBackward", "lse");

  const mx::Shape exp_os = MakeShape(batched, p.B, p.N, p.H, p.C_sv);
  const mx::Shape exp_op = MakeShape(batched, p.B, p.N, p.H, p.P_v, 3);
  const mx::Shape exp_oz = MakeShape(batched, p.B, p.N, p.H, p.C_z);
  const mx::Shape exp_lse = MakeShape(batched, p.B, p.N, p.H);
  if (inputs[0].shape() != exp_os || inputs[1].shape() != exp_op ||
      inputs[2].shape() != exp_oz || inputs[17].shape() != exp_lse) {
    throw std::invalid_argument("FlashIpaFusedLnBackward: grad/lse shape mismatch");
  }

  std::vector<mx::array> contig;
  contig.reserve(18);
  for (int i = 0; i < 18; ++i) contig.push_back(mx::contiguous(inputs[i]));

  // Matches metal_lowering.cc:8638: {3..9, 12, 13, 14, 16}.
  const int src_idx[11] = {3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 16};
  std::vector<mx::Shape> out_shapes;
  std::vector<mx::Dtype> out_dtypes;
  out_shapes.reserve(11);
  out_dtypes.reserve(11);
  for (int i = 0; i < 11; ++i) {
    out_shapes.push_back(contig[src_idx[i]].shape());
    out_dtypes.push_back(contig[src_idx[i]].dtype());
  }

  if (p.B == 0 || p.N == 0 || p.H == 0) {
    std::vector<mx::array> outs;
    for (int i = 0; i < 11; ++i) outs.push_back(mx::zeros(out_shapes[i], out_dtypes[i]));
    return outs;
  }

  auto s = mx::default_stream(mx::Device::gpu);
  return mx::array::make_arrays(
      std::move(out_shapes), std::move(out_dtypes),
      std::make_shared<FlashIpaFusedLnBwdPrimitive>(s, pf),
      std::move(contig));
}

namespace {

struct IpaPairLnBiasParams {
  int32_t B;
  int32_t N;
  int32_t C_z;
  int32_t H;
  int32_t ln_batched;
  int32_t w_batched;
  int32_t n_groups;
  float eps;
};

const std::string kPairLnBiasMslSrc = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

#define PLB_UNROLL _Pragma("clang loop unroll(full)")
using bf16 = bfloat;
using bf16x4 = vec<bf16, 4>;

#pragma clang fp contract(off)

struct IpaPairLnBiasParams {
  int B;
  int N;
  int C_z;
  int H;
  int ln_batched;
  int w_batched;
  int n_groups;
  float eps;
};

// Fast IEEE-FP32 forward (C_z == 128, H == 12): 1 SG (32 lanes x 4 ch) per pair.
// Zero [N,N,128] FP32 DRAM materialization; w_bias loaded once into TG memory
// with bank-conflict-free [12][4][32] layout.
// Grid: (n_tgs, B, 1), TG: (128, 1, 1) (4 SGs).
kernel void flash_ipa_pair_ln_bias_fwd_cz128_h12(
    const device bf16* raw_pair_bf16 [[buffer(0)]],
    const device float* scale [[buffer(1)]],
    const device float* offset [[buffer(2)]],
    const device float* w_bias [[buffer(3)]],
    const device float* b_bias [[buffer(4)]],
    device float* mean_out [[buffer(5)]],
    device float* rstd_out [[buffer(6)]],
    device float* bias_2d_out [[buffer(7)]],
    constant IpaPairLnBiasParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 gsize [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint b = tgid.y;
  const ulong N = ulong(p.N);
  const ulong total_pairs = N * N;
  const ulong aff_base = p.ln_batched ? (ulong(b) * 128ul) : 0ul;
  const ulong wb_base = p.w_batched ? (ulong(b) * 128ul * 12ul) : 0ul;
  const ulong bb_base = p.w_batched ? (ulong(b) * 12ul) : 0ul;

  threadgroup float w_tg[12][4][32];
  threadgroup float b_tg[12];
  PLB_UNROLL for (uint hs = 0u; hs < 3u; ++hs) {
    const uint h = sg + hs * 4u;
    PLB_UNROLL for (uint k = 0u; k < 4u; ++k) {
      const ulong c = ulong(lane) * 4ul + ulong(k);
      w_tg[h][k][lane] = w_bias[wb_base + c * 12ul + ulong(h)];
    }
  }
  if (sg == 0u && lane < 12u) {
    b_tg[lane] = b_bias[bb_base + ulong(lane)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong c4 = ulong(lane) * 4ul;
  const float4 sc = *(const device float4*)(scale + aff_base + c4);
  const float4 off = *(const device float4*)(offset + aff_base + c4);
  const ulong stride = ulong(gsize.x) * 4ul;
  const ulong pair_b_base = ulong(b) * total_pairs;

  for (ulong p_rel = ulong(tgid.x) * 4ul + ulong(sg); p_rel < total_pairs; p_rel += stride) {
    const ulong pidx = pair_b_base + p_rel;
    const bf16x4 vb = *(const device bf16x4*)(raw_pair_bf16 + pidx * 128ul + c4);
    const float4 xf = float4(float(vb[0]), float(vb[1]), float(vb[2]), float(vb[3]));
    float sx;
    {
#pragma clang fp contract(off)
      sx = (xf[0] + xf[1]) + (xf[2] + xf[3]);
    }
    const float mu = simd_sum(sx) * (1.0f / 128.0f);
    float4 diff;
    float ssq;
    {
#pragma clang fp contract(off)
      diff = xf - mu;
      ssq = ((diff[0] * diff[0]) + (diff[1] * diff[1])) +
            ((diff[2] * diff[2]) + (diff[3] * diff[3]));
    }
    const float var = simd_sum(ssq) * (1.0f / 128.0f);
    float rs;
    float4 y;
    {
#pragma clang fp contract(off)
      rs = metal::precise::rsqrt(var + p.eps);
      y = (sc * rs) * diff + off;
    }
    if (lane == 0u) {
      mean_out[pidx] = mu;
      rstd_out[pidx] = rs;
    }
    float b_out = 0.0f;
    PLB_UNROLL for (uint h = 0u; h < 12u; ++h) {
      float d;
      {
#pragma clang fp contract(off)
        d = (y[0] * w_tg[h][0][lane] + y[1] * w_tg[h][1][lane]) +
            (y[2] * w_tg[h][2][lane] + y[3] * w_tg[h][3][lane]);
      }
      const float s = simd_sum(d);
      if (lane == h) {
#pragma clang fp contract(off)
        b_out = s + b_tg[h];
      }
    }
    if (lane < 12u) {
      bias_2d_out[pidx * 12ul + ulong(lane)] = b_out;
    }
  }
}

// General IEEE-FP32 forward (arbitrary C_z >= 1, H >= 1).
// Grid: (n_tgs, B, 1), TG: (128, 1, 1) (4 SGs).
kernel void flash_ipa_pair_ln_bias_fwd_general(
    const device bf16* raw_pair_bf16 [[buffer(0)]],
    const device float* scale [[buffer(1)]],
    const device float* offset [[buffer(2)]],
    const device float* w_bias [[buffer(3)]],
    const device float* b_bias [[buffer(4)]],
    device float* mean_out [[buffer(5)]],
    device float* rstd_out [[buffer(6)]],
    device float* bias_2d_out [[buffer(7)]],
    constant IpaPairLnBiasParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 gsize [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint b = tgid.y;
  const ulong N = ulong(p.N);
  const ulong Cz = ulong(p.C_z);
  const ulong H = ulong(p.H);
  const float inv_cz = 1.0f / float(p.C_z);
  const ulong total_pairs = N * N;
  const ulong aff_base = p.ln_batched ? (ulong(b) * Cz) : 0ul;
  const ulong wb_base = p.w_batched ? (ulong(b) * Cz * H) : 0ul;
  const ulong bb_base = p.w_batched ? (ulong(b) * H) : 0ul;
  const ulong stride = ulong(gsize.x) * 4ul;
  const ulong pair_b_base = ulong(b) * total_pairs;

  for (ulong p_rel = ulong(tgid.x) * 4ul + ulong(sg); p_rel < total_pairs; p_rel += stride) {
    const ulong pidx = pair_b_base + p_rel;
    const ulong x_base = pidx * Cz;
    float s1 = 0.0f;
    for (ulong c = ulong(lane); c < Cz; c += 32ul) {
      const float xf = float(raw_pair_bf16[x_base + c]);
      s1 += xf;
    }
    const float mu = simd_sum(s1) * inv_cz;
    float s2 = 0.0f;
    for (ulong c = ulong(lane); c < Cz; c += 32ul) {
      const float xf = float(raw_pair_bf16[x_base + c]);
      const float diff = xf - mu;
      s2 += diff * diff;
    }
    float var = simd_sum(s2) * inv_cz;
    float rs;
    {
#pragma clang fp contract(off)
      rs = metal::precise::rsqrt(var + p.eps);
    }
    if (lane == 0u) {
      mean_out[pidx] = mu;
      rstd_out[pidx] = rs;
    }
    for (ulong h0 = 0ul; h0 < H; h0 += 16ul) {
      const uint h_cnt = uint(min(16ul, H - h0));
      float acc[16];
      PLB_UNROLL for (uint k = 0u; k < 16u; ++k) acc[k] = 0.0f;
      for (ulong c = ulong(lane); c < Cz; c += 32ul) {
        const float xf = float(raw_pair_bf16[x_base + c]);
        const float sc = scale[aff_base + c];
        const float off = offset[aff_base + c];
        float y;
        {
#pragma clang fp contract(off)
          y = (sc * rs) * (xf - mu) + off;
        }
        const ulong w_row = wb_base + c * H + h0;
        for (uint k = 0u; k < h_cnt; ++k) {
          const float wv = w_bias[w_row + ulong(k)];
          acc[k] += y * wv;
        }
      }
      float b_out = 0.0f;
      for (uint k = 0u; k < h_cnt; ++k) {
        const float s = simd_sum(acc[k]);
        if (lane == k) {
#pragma clang fp contract(off)
          b_out = s + b_bias[bb_base + h0 + ulong(k)];
        }
      }
      if (lane < h_cnt) {
        bias_2d_out[pidx * H + h0 + ulong(lane)] = b_out;
      }
    }
  }
}

// Fast IEEE-FP32 backward Pass 1 (C_z == 128, H == 12): zero atomics.
// Writes d_raw_pair_bf16 directly and deterministic [B, G, ...] partials.
// Grid: (G, B, 1), TG: (128, 1, 1) (4 SGs).
kernel void flash_ipa_pair_ln_bias_bwd_p1_cz128_h12(
    const device bf16* raw_pair_bf16 [[buffer(0)]],
    const device float* scale [[buffer(1)]],
    const device float* offset [[buffer(2)]],
    const device float* w_bias [[buffer(3)]],
    const device float* mean_in [[buffer(4)]],
    const device float* rstd_in [[buffer(5)]],
    const device float* d_bias_2d [[buffer(6)]],
    device bf16* d_raw_pair_bf16 [[buffer(7)]],
    device float* d_scale_part [[buffer(8)]],
    device float* d_offset_part [[buffer(9)]],
    device float* d_w_bias_part [[buffer(10)]],
    device float* d_b_bias_part [[buffer(11)]],
    constant IpaPairLnBiasParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint g = tgid.x;
  const uint b = tgid.y;
  const ulong G = ulong(p.n_groups);
  const ulong N = ulong(p.N);
  const ulong total_pairs = N * N;
  const ulong per_group = (total_pairs + G - 1ul) / G;
  const ulong g_start = ulong(g) * per_group;
  const ulong g_end = min(total_pairs, g_start + per_group);
  const ulong pair_b_base = ulong(b) * total_pairs;
  const ulong aff_base = p.ln_batched ? (ulong(b) * 128ul) : 0ul;
  const ulong wb_base = p.w_batched ? (ulong(b) * 128ul * 12ul) : 0ul;
  const ulong c4 = ulong(lane) * 4ul;

  threadgroup float w_tg[12][4][32];
  threadgroup float4 red_tg[4][32];
  threadgroup float red_b_tg[4][12];
  PLB_UNROLL for (uint hs = 0u; hs < 3u; ++hs) {
    const uint h = sg + hs * 4u;
    PLB_UNROLL for (uint k = 0u; k < 4u; ++k) {
      const ulong c = c4 + ulong(k);
      w_tg[h][k][lane] = w_bias[wb_base + c * 12ul + ulong(h)];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float4 sc = *(const device float4*)(scale + aff_base + c4);
  const float4 off = *(const device float4*)(offset + aff_base + c4);

  float4 d_sc_acc = float4(0.0f);
  float4 d_off_acc = float4(0.0f);
  float4 dw_acc[12];
  PLB_UNROLL for (uint h = 0u; h < 12u; ++h) dw_acc[h] = float4(0.0f);
  float db_lane = 0.0f;

  for (ulong p_rel = g_start + ulong(sg); p_rel < g_end; p_rel += 4ul) {
    const ulong pidx = pair_b_base + p_rel;
    const bf16x4 vb = *(const device bf16x4*)(raw_pair_bf16 + pidx * 128ul + c4);
    const float4 xf = float4(float(vb[0]), float(vb[1]), float(vb[2]), float(vb[3]));
    const float mu = mean_in[pidx];
    const float rs = rstd_in[pidx];
    float4 xhat;
    float4 y;
    {
#pragma clang fp contract(off)
      const float4 diff = xf - mu;
      xhat = diff * rs;
      y = (sc * rs) * diff + off;
    }
    const ulong db_off = pidx * 12ul;
    const float4 db0 = *(const device float4*)(d_bias_2d + db_off);
    const float4 db1 = *(const device float4*)(d_bias_2d + db_off + 4ul);
    const float4 db2 = *(const device float4*)(d_bias_2d + db_off + 8ul);
    if (lane < 4u) {
#pragma clang fp contract(off)
      db_lane += db0[lane];
    } else if (lane < 8u) {
#pragma clang fp contract(off)
      db_lane += db1[lane - 4u];
    } else if (lane < 12u) {
#pragma clang fp contract(off)
      db_lane += db2[lane - 8u];
    }

    float4 dy = float4(0.0f);
#define PLB_ACC_H(H_IDX, DB_VAL)                                         \
  do {                                                                   \
    const float dbv = (DB_VAL);                                          \
    const float4 wh = float4(w_tg[H_IDX][0][lane], w_tg[H_IDX][1][lane], \
                             w_tg[H_IDX][2][lane], w_tg[H_IDX][3][lane]);\
    dy += dbv * wh;                                                      \
    dw_acc[H_IDX] += y * dbv;                                            \
  } while (0)
    PLB_ACC_H(0, db0[0]);
    PLB_ACC_H(1, db0[1]);
    PLB_ACC_H(2, db0[2]);
    PLB_ACC_H(3, db0[3]);
    PLB_ACC_H(4, db1[0]);
    PLB_ACC_H(5, db1[1]);
    PLB_ACC_H(6, db1[2]);
    PLB_ACC_H(7, db1[3]);
    PLB_ACC_H(8, db2[0]);
    PLB_ACC_H(9, db2[1]);
    PLB_ACC_H(10, db2[2]);
    PLB_ACC_H(11, db2[3]);
#undef PLB_ACC_H

    float4 dxhat;
    float s1;
    float s2;
    {
#pragma clang fp contract(off)
      d_sc_acc += dy * xhat;
      d_off_acc += dy;
      dxhat = dy * sc;
      s1 = (dxhat[0] + dxhat[1]) + (dxhat[2] + dxhat[3]);
      s2 = ((dxhat[0] * xhat[0]) + (dxhat[1] * xhat[1])) +
           ((dxhat[2] * xhat[2]) + (dxhat[3] * xhat[3]));
    }
    const float c1 = simd_sum(s1) * (1.0f / 128.0f);
    const float c2 = simd_sum(s2) * (1.0f / 128.0f);
    float4 dx;
    {
#pragma clang fp contract(off)
      dx = rs * ((dxhat - c1) - xhat * c2);
    }
    *(device bf16x4*)(d_raw_pair_bf16 + pidx * 128ul + c4) =
        bf16x4(bf16(dx[0]), bf16(dx[1]), bf16(dx[2]), bf16(dx[3]));
  }

  const ulong bg_idx = ulong(b) * G + ulong(g);

  red_tg[sg][lane] = d_sc_acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float4 s;
    {
#pragma clang fp contract(off)
      s = ((red_tg[0][lane] + red_tg[1][lane]) + red_tg[2][lane]) + red_tg[3][lane];
    }
    *(device float4*)(d_scale_part + bg_idx * 128ul + c4) = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  red_tg[sg][lane] = d_off_acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float4 s;
    {
#pragma clang fp contract(off)
      s = ((red_tg[0][lane] + red_tg[1][lane]) + red_tg[2][lane]) + red_tg[3][lane];
    }
    *(device float4*)(d_offset_part + bg_idx * 128ul + c4) = s;
  }

  if (lane < 12u) {
    red_b_tg[sg][lane] = db_lane;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 12u) {
    float s;
    {
#pragma clang fp contract(off)
      s = ((red_b_tg[0][lane] + red_b_tg[1][lane]) + red_b_tg[2][lane]) + red_b_tg[3][lane];
    }
    d_b_bias_part[bg_idx * 12ul + ulong(lane)] = s;
  }

  PLB_UNROLL for (uint h = 0u; h < 12u; ++h) {
    red_tg[sg][lane] = dw_acc[h];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      float4 s;
      {
#pragma clang fp contract(off)
        s = ((red_tg[0][lane] + red_tg[1][lane]) + red_tg[2][lane]) + red_tg[3][lane];
      }
      *(device float4*)(d_w_bias_part + (bg_idx * 12ul + ulong(h)) * 128ul + c4) = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// General IEEE-FP32 backward Pass 1 (arbitrary C_z >= 1, H >= 1): zero atomics.
// Grid: (G, B, 1), TG: (32, 1, 1) (1 SG per group).
kernel void flash_ipa_pair_ln_bias_bwd_p1_general(
    const device bf16* raw_pair_bf16 [[buffer(0)]],
    const device float* scale [[buffer(1)]],
    const device float* offset [[buffer(2)]],
    const device float* w_bias [[buffer(3)]],
    const device float* mean_in [[buffer(4)]],
    const device float* rstd_in [[buffer(5)]],
    const device float* d_bias_2d [[buffer(6)]],
    device bf16* d_raw_pair_bf16 [[buffer(7)]],
    device float* d_scale_part [[buffer(8)]],
    device float* d_offset_part [[buffer(9)]],
    device float* d_w_bias_part [[buffer(10)]],
    device float* d_b_bias_part [[buffer(11)]],
    constant IpaPairLnBiasParams& p [[buffer(12)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint g = tgid.x;
  const uint b = tgid.y;
  const ulong G = ulong(p.n_groups);
  const ulong N = ulong(p.N);
  const ulong Cz = ulong(p.C_z);
  const ulong H = ulong(p.H);
  const float inv_cz = 1.0f / float(p.C_z);
  const ulong total_pairs = N * N;
  const ulong per_group = (total_pairs + G - 1ul) / G;
  const ulong g_start = ulong(g) * per_group;
  const ulong g_end = min(total_pairs, g_start + per_group);
  const ulong pair_b_base = ulong(b) * total_pairs;
  const ulong aff_base = p.ln_batched ? (ulong(b) * Cz) : 0ul;
  const ulong wb_base = p.w_batched ? (ulong(b) * Cz * H) : 0ul;
  const ulong bg_idx = ulong(b) * G + ulong(g);
  const ulong dln_base = bg_idx * Cz;
  const ulong dw_part_base = bg_idx * H * Cz;
  const ulong db_part_base = bg_idx * H;

  for (ulong c = ulong(lane); c < Cz; c += 32ul) {
    d_scale_part[dln_base + c] = 0.0f;
    d_offset_part[dln_base + c] = 0.0f;
  }
  for (ulong h = 0ul; h < H; ++h) {
    const ulong row = dw_part_base + h * Cz;
    for (ulong c = ulong(lane); c < Cz; c += 32ul) {
      d_w_bias_part[row + c] = 0.0f;
    }
  }
  for (ulong h = ulong(lane); h < H; h += 32ul) {
    d_b_bias_part[db_part_base + h] = 0.0f;
  }

  for (ulong p_rel = g_start; p_rel < g_end; ++p_rel) {
    const ulong pidx = pair_b_base + p_rel;
    const ulong x_base = pidx * Cz;
    const ulong db_base = pidx * H;
    const float mu = mean_in[pidx];
    const float rs = rstd_in[pidx];

    float s1_acc = 0.0f;
    float s2_acc = 0.0f;
    for (ulong c = ulong(lane); c < Cz; c += 32ul) {
      const float xf = float(raw_pair_bf16[x_base + c]);
      const float sc = scale[aff_base + c];
      const float off = offset[aff_base + c];
      float xhat;
      float y;
      {
#pragma clang fp contract(off)
        const float diff = xf - mu;
        xhat = diff * rs;
        y = (sc * rs) * diff + off;
      }
      float dy = 0.0f;
      const ulong w_row = wb_base + c * H;
      for (ulong h = 0ul; h < H; ++h) {
        const float db = d_bias_2d[db_base + h];
        const float wv = w_bias[w_row + h];
        dy += db * wv;
        d_w_bias_part[dw_part_base + h * Cz + c] += y * db;
      }
      {
#pragma clang fp contract(off)
        d_scale_part[dln_base + c] += dy * xhat;
        d_offset_part[dln_base + c] += dy;
        const float dxhat = dy * sc;
        s1_acc += dxhat;
        s2_acc += dxhat * xhat;
      }
    }
    const float c1 = simd_sum(s1_acc) * inv_cz;
    const float c2 = simd_sum(s2_acc) * inv_cz;
    for (ulong c = ulong(lane); c < Cz; c += 32ul) {
      const float xf = float(raw_pair_bf16[x_base + c]);
      const float sc = scale[aff_base + c];
      float dy = 0.0f;
      const ulong w_row = wb_base + c * H;
      for (ulong h = 0ul; h < H; ++h) {
        const float db = d_bias_2d[db_base + h];
        const float wv = w_bias[w_row + h];
        dy += db * wv;
      }
      {
#pragma clang fp contract(off)
        const float xhat = (xf - mu) * rs;
        const float dxhat = dy * sc;
        const float dx = rs * ((dxhat - c1) - xhat * c2);
        d_raw_pair_bf16[x_base + c] = bf16(dx);
      }
    }
    for (ulong h = ulong(lane); h < H; h += 32ul) {
#pragma clang fp contract(off)
      d_b_bias_part[db_part_base + h] += d_bias_2d[db_base + h];
    }
  }
}

// Deterministic IEEE-FP32 reduction: d_{scale,offset}_part [B, G, C_z] -> [C_z] or [B, C_z].
// Grid: (ceil(C_z / 32), ln_batched ? B : 1, 1), TG: (32, 8, 1).
kernel void flash_ipa_pair_ln_bias_bwd_p2_dln(
    const device float* d_scale_part [[buffer(0)]],
    const device float* d_offset_part [[buffer(1)]],
    device float* d_scale [[buffer(2)]],
    device float* d_offset [[buffer(3)]],
    constant IpaPairLnBiasParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]) {
  const uint lane = tid.x;
  const uint sg = tid.y;
  const ulong Cz = ulong(p.C_z);
  const ulong G = ulong(p.n_groups);
  const ulong c = ulong(tgid.x) * 32ul + ulong(lane);
  const ulong b_out = ulong(tgid.y);
  float sc_acc = 0.0f;
  float off_acc = 0.0f;
  if (c < Cz) {
    if (p.ln_batched) {
      const ulong b_off = b_out * G * Cz + c;
      for (ulong g = ulong(sg); g < G; g += 8ul) {
        const ulong idx = b_off + g * Cz;
        sc_acc += d_scale_part[idx];
        off_acc += d_offset_part[idx];
      }
    } else {
      const ulong B = ulong(p.B);
      for (ulong b = 0ul; b < B; ++b) {
        const ulong b_off = b * G * Cz + c;
        for (ulong g = ulong(sg); g < G; g += 8ul) {
          const ulong idx = b_off + g * Cz;
          sc_acc += d_scale_part[idx];
          off_acc += d_offset_part[idx];
        }
      }
    }
  }
  threadgroup float tg_sc[8][32];
  threadgroup float tg_off[8][32];
  tg_sc[sg][lane] = sc_acc;
  tg_off[sg][lane] = off_acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && c < Cz) {
    float s_sc = 0.0f;
    float s_off = 0.0f;
    PLB_UNROLL for (uint k = 0u; k < 8u; ++k) {
#pragma clang fp contract(off)
      s_sc += tg_sc[k][lane];
      s_off += tg_off[k][lane];
    }
    const ulong out_idx = b_out * Cz + c;
    d_scale[out_idx] = s_sc;
    d_offset[out_idx] = s_off;
  }
}

// Deterministic IEEE-FP32 reduction:
//   d_w_bias_part [B, G, H, C_z] -> d_w_bias [C_z, H] or [B, C_z, H]
//   d_b_bias_part [B, G, H]      -> d_b_bias [H] or [B, H] (when tgid.x == 0)
// Grid: (ceil(C_z / 32), H, w_batched ? B : 1), TG: (32, 8, 1).
kernel void flash_ipa_pair_ln_bias_bwd_p2_dwb(
    const device float* d_w_bias_part [[buffer(0)]],
    const device float* d_b_bias_part [[buffer(1)]],
    device float* d_w_bias [[buffer(2)]],
    device float* d_b_bias [[buffer(3)]],
    constant IpaPairLnBiasParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
  const uint lane = tid.x;
  const uint sg = tid.y;
  const ulong Cz = ulong(p.C_z);
  const ulong H = ulong(p.H);
  const ulong G = ulong(p.n_groups);
  const ulong c = ulong(tgid.x) * 32ul + ulong(lane);
  const ulong h = ulong(tgid.y);
  const ulong b_out = ulong(tgid.z);

  float dw_acc = 0.0f;
  float db_acc = 0.0f;
  if (p.w_batched) {
    const ulong b_w_off = b_out * G * H * Cz + h * Cz + c;
    if (c < Cz) {
      for (ulong g = ulong(sg); g < G; g += 8ul) {
#pragma clang fp contract(off)
        dw_acc += d_w_bias_part[b_w_off + g * H * Cz];
      }
    }
    if (tgid.x == 0u && lane == 0u) {
      const ulong b_b_off = b_out * G * H + h;
      for (ulong g = ulong(sg); g < G; g += 8ul) {
#pragma clang fp contract(off)
        db_acc += d_b_bias_part[b_b_off + g * H];
      }
    }
  } else {
    const ulong B = ulong(p.B);
    for (ulong b = 0ul; b < B; ++b) {
      if (c < Cz) {
        const ulong b_w_off = b * G * H * Cz + h * Cz + c;
        for (ulong g = ulong(sg); g < G; g += 8ul) {
#pragma clang fp contract(off)
          dw_acc += d_w_bias_part[b_w_off + g * H * Cz];
        }
      }
      if (tgid.x == 0u && lane == 0u) {
        const ulong b_b_off = b * G * H + h;
        for (ulong g = ulong(sg); g < G; g += 8ul) {
#pragma clang fp contract(off)
          db_acc += d_b_bias_part[b_b_off + g * H];
        }
      }
    }
  }

  threadgroup float tg_dw[8][32];
  threadgroup float tg_db[8];
  tg_dw[sg][lane] = dw_acc;
  if (tgid.x == 0u && lane == 0u) {
    tg_db[sg] = db_acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && c < Cz) {
    float s = 0.0f;
    PLB_UNROLL for (uint k = 0u; k < 8u; ++k) {
#pragma clang fp contract(off)
      s += tg_dw[k][lane];
    }
    d_w_bias[(b_out * Cz + c) * H + h] = s;
  }
  if (tgid.x == 0u && sg == 0u && lane == 0u) {
    float sb = 0.0f;
    PLB_UNROLL for (uint k = 0u; k < 8u; ++k) {
#pragma clang fp contract(off)
      sb += tg_db[k];
    }
    d_b_bias[b_out * H + h] = sb;
  }
}
)MSL";

inline bool CanUsePairLnBiasFast(const IpaPairLnBiasParams& p) {
  return p.C_z == 128 && p.H == 12;
}

IpaPairLnBiasParams ParseAndValidatePairLnBias(
    const std::vector<mx::array>& inputs,
    bool is_bwd,
    float eps,
    bool* batched_out,
    const char* who) {
  const mx::array& raw_pair = inputs[0];
  const mx::array& scale = inputs[1];
  const mx::array& offset = inputs[2];
  const mx::array& w_bias = inputs[3];

  const int r = static_cast<int>(raw_pair.ndim());
  if (r != 3 && r != 4) {
    throw std::invalid_argument(std::string(who) +
                                ": raw_pair_bf16 must be rank 3 or 4");
  }
  const bool batched = (r == 4);
  if (batched_out) *batched_out = batched;
  const int64_t B64 = batched ? raw_pair.shape(0) : 1;
  const int64_t N64 = raw_pair.shape(batched ? 1 : 0);
  const int64_t N264 = raw_pair.shape(batched ? 2 : 1);
  const int64_t Cz64 = raw_pair.shape(batched ? 3 : 2);
  if (N64 != N264 || Cz64 <= 0) {
    throw std::invalid_argument(std::string(who) +
                                ": invalid raw_pair_bf16 dims");
  }
  RequireDtype(raw_pair, mx::bfloat16, who, "raw_pair_bf16");
  RequireDtype(scale, mx::float32, who, "scale");
  RequireDtype(offset, mx::float32, who, "offset");
  RequireDtype(w_bias, mx::float32, who, "w_bias");

  int ln_batched = 0;
  if (scale.ndim() == 1 && scale.shape(0) == Cz64) {
    ln_batched = 0;
  } else if (batched && scale.ndim() == 2 && scale.shape(0) == B64 &&
             scale.shape(1) == Cz64) {
    ln_batched = 1;
  } else {
    throw std::invalid_argument(std::string(who) + ": invalid scale shape");
  }
  if (offset.shape() != scale.shape()) {
    throw std::invalid_argument(std::string(who) +
                                ": offset shape must match scale");
  }

  int w_batched = 0;
  int64_t H64 = 0;
  if (w_bias.ndim() == 2 && w_bias.shape(0) == Cz64) {
    w_batched = 0;
    H64 = w_bias.shape(1);
  } else if (batched && w_bias.ndim() == 3 && w_bias.shape(0) == B64 &&
             w_bias.shape(1) == Cz64) {
    w_batched = 1;
    H64 = w_bias.shape(2);
  } else {
    throw std::invalid_argument(std::string(who) + ": invalid w_bias shape");
  }
  if (H64 <= 0) {
    throw std::invalid_argument(std::string(who) + ": invalid w_bias H dim");
  }

  auto stats_ok = [&](const mx::array& a) -> bool {
    const int want_rank = batched ? 4 : 3;
    if (static_cast<int>(a.ndim()) != want_rank) return false;
    if (batched && a.shape(0) != B64) return false;
    return a.shape(batched ? 1 : 0) == N64 &&
           a.shape(batched ? 2 : 1) == N64 &&
           a.shape(want_rank - 1) == 1;
  };
  auto bias_ok = [&](const mx::array& a) -> bool {
    const int want_rank = batched ? 4 : 3;
    if (static_cast<int>(a.ndim()) != want_rank) return false;
    if (batched && a.shape(0) != B64) return false;
    return a.shape(batched ? 1 : 0) == N64 &&
           a.shape(batched ? 2 : 1) == N64 &&
           a.shape(want_rank - 1) == H64;
  };

  if (!is_bwd) {
    const mx::array& b_bias = inputs[4];
    RequireDtype(b_bias, mx::float32, who, "b_bias");
    const bool b_ok = w_batched
                          ? (b_bias.ndim() == 2 && b_bias.shape(0) == B64 &&
                             b_bias.shape(1) == H64)
                          : (b_bias.ndim() == 1 && b_bias.shape(0) == H64);
    if (!b_ok) {
      throw std::invalid_argument(std::string(who) + ": invalid b_bias shape");
    }
  } else {
    const mx::array& mean = inputs[4];
    const mx::array& rstd = inputs[5];
    const mx::array& d_bias_2d = inputs[6];
    RequireDtype(mean, mx::float32, who, "mean");
    RequireDtype(rstd, mx::float32, who, "rstd");
    RequireDtype(d_bias_2d, mx::float32, who, "d_bias_2d");
    if (!stats_ok(mean) || !stats_ok(rstd) || !bias_ok(d_bias_2d)) {
      throw std::invalid_argument(std::string(who) +
                                  ": invalid stats/d_bias_2d shape");
    }
  }

  IpaPairLnBiasParams p{};
  p.B = static_cast<int32_t>(B64);
  p.N = static_cast<int32_t>(N64);
  p.C_z = static_cast<int32_t>(Cz64);
  p.H = static_cast<int32_t>(H64);
  p.ln_batched = ln_batched;
  p.w_batched = w_batched;
  p.eps = eps;

  const int64_t total_pairs = N64 * N64;
  const bool fast = (Cz64 == 128 && H64 == 12);
  int64_t groups = 1;
  if (total_pairs > 0) {
    const int64_t per_g = fast ? 128 : 16;
    groups = std::min<int64_t>(256, (total_pairs + per_g - 1) / per_g);
    const int64_t denom = std::max<int64_t>(1, B64 * H64 * Cz64);
    const int64_t cap_groups = std::max<int64_t>(1, (16LL * 1024LL * 1024LL) / denom);
    groups = std::max<int64_t>(1, std::min<int64_t>(groups, cap_groups));
  }
  p.n_groups = static_cast<int32_t>(groups);
  return p;
}

class FlashIpaPairLnBiasFwdPrimitive : public ZeroCopyPrimitive {
 public:
  FlashIpaPairLnBiasFwdPrimitive(mx::Stream s, IpaPairLnBiasParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    if (p_.B == 0 || p_.N == 0) return;

    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    temps.reserve(8);

    const bool use_fast = CanUsePairLnBiasFast(p_);
    std::vector<mx::array> aligned;
    aligned.reserve(5);
    for (int i = 0; i < 5; ++i) {
      size_t req = 4u;
      if (i == 0) {
        req = use_fast ? 8u : 2u;
      } else if (use_fast && (i == 1 || i == 2)) {
        req = 16u;
      }
      aligned.push_back(EnsureEncoderAligned(enc, stream(), inputs[i], req, temps));
    }

    const unsigned long B = static_cast<unsigned long>(p_.B);
    const unsigned long total_pairs =
        static_cast<unsigned long>(p_.N) * static_cast<unsigned long>(p_.N);
    const unsigned long n_tgs =
        std::max(1ul, std::min<unsigned long>(65535ul, (total_pairs + 3ul) / 4ul));
    const char* kname = use_fast ? "flash_ipa_pair_ln_bias_fwd_cz128_h12"
                                 : "flash_ipa_pair_ln_bias_fwd_general";
    auto* pso = GetOrCompileKernel(
        stream(), "flash_ipa_pair_ln_bias_v1", kPairLnBiasMslSrc, kname,
        mx::MathMode::Safe);
    SetPso(enc, pso);
    for (int i = 0; i < 5; ++i) enc.set_input_array(aligned[i], i);
    for (int i = 0; i < 3; ++i) enc.set_output_array(outputs[i], 5 + i);
    SetBytes(enc, &p_, sizeof(p_), 8);
    DispatchThreadgroups(enc, n_tgs, B, 1ul, 128ul, 1ul, 1ul);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "FlashIpaPairLnBiasFwd"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const FlashIpaPairLnBiasFwdPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  IpaPairLnBiasParams p_;
};

class FlashIpaPairLnBiasBwdPrimitive : public ZeroCopyPrimitive {
 public:
  FlashIpaPairLnBiasBwdPrimitive(mx::Stream s, IpaPairLnBiasParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    if (p_.B == 0 || p_.N == 0) return;

    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    temps.reserve(16);

    const bool use_fast = CanUsePairLnBiasFast(p_);
    std::vector<mx::array> aligned;
    aligned.reserve(7);
    for (int i = 0; i < 7; ++i) {
      size_t req = 4u;
      if (i == 0) {
        req = use_fast ? 8u : 2u;
      } else if (use_fast && (i == 1 || i == 2 || i == 6)) {
        req = 16u;
      }
      aligned.push_back(EnsureEncoderAligned(enc, stream(), inputs[i], req, temps));
    }

    const int G = p_.n_groups;
    mx::array d_scale_part = AllocTemp({p_.B, G, p_.C_z}, mx::float32);
    mx::array d_offset_part = AllocTemp({p_.B, G, p_.C_z}, mx::float32);
    mx::array d_w_bias_part = AllocTemp({p_.B, G, p_.H, p_.C_z}, mx::float32);
    mx::array d_b_bias_part = AllocTemp({p_.B, G, p_.H}, mx::float32);
    temps.push_back(d_scale_part);
    temps.push_back(d_offset_part);
    temps.push_back(d_w_bias_part);
    temps.push_back(d_b_bias_part);

    const unsigned long B = static_cast<unsigned long>(p_.B);
    const unsigned long Cz = static_cast<unsigned long>(p_.C_z);
    const unsigned long H = static_cast<unsigned long>(p_.H);
    const unsigned long Gul = static_cast<unsigned long>(G);
    const unsigned long b_ln_out = p_.ln_batched ? B : 1ul;
    const unsigned long b_w_out = p_.w_batched ? B : 1ul;

    const char* p1_name = use_fast ? "flash_ipa_pair_ln_bias_bwd_p1_cz128_h12"
                                   : "flash_ipa_pair_ln_bias_bwd_p1_general";
    auto* pso1 = GetOrCompileKernel(
        stream(), "flash_ipa_pair_ln_bias_v1", kPairLnBiasMslSrc, p1_name,
        mx::MathMode::Safe);
    SetPso(enc, pso1);
    for (int i = 0; i < 7; ++i) enc.set_input_array(aligned[i], i);
    enc.set_output_array(outputs[0], 7);  // d_raw_pair_bf16
    enc.set_output_array(d_scale_part, 8);
    enc.set_output_array(d_offset_part, 9);
    enc.set_output_array(d_w_bias_part, 10);
    enc.set_output_array(d_b_bias_part, 11);
    SetBytes(enc, &p_, sizeof(p_), 12);
    DispatchThreadgroups(enc, Gul, B, 1ul, use_fast ? 128ul : 32ul, 1ul, 1ul);
    enc.barrier();

    auto* pso2_ln = GetOrCompileKernel(
        stream(), "flash_ipa_pair_ln_bias_v1", kPairLnBiasMslSrc,
        "flash_ipa_pair_ln_bias_bwd_p2_dln", mx::MathMode::Safe);
    SetPso(enc, pso2_ln);
    enc.set_input_array(d_scale_part, 0);
    enc.set_input_array(d_offset_part, 1);
    enc.set_output_array(outputs[1], 2);  // d_scale
    enc.set_output_array(outputs[2], 3);  // d_offset
    SetBytes(enc, &p_, sizeof(p_), 4);
    DispatchThreadgroups(enc, (Cz + 31ul) / 32ul, b_ln_out, 1ul, 32ul, 8ul, 1ul);

    auto* pso2_wb = GetOrCompileKernel(
        stream(), "flash_ipa_pair_ln_bias_v1", kPairLnBiasMslSrc,
        "flash_ipa_pair_ln_bias_bwd_p2_dwb", mx::MathMode::Safe);
    SetPso(enc, pso2_wb);
    enc.set_input_array(d_w_bias_part, 0);
    enc.set_input_array(d_b_bias_part, 1);
    enc.set_output_array(outputs[3], 2);  // d_w_bias
    enc.set_output_array(outputs[4], 3);  // d_b_bias
    SetBytes(enc, &p_, sizeof(p_), 4);
    DispatchThreadgroups(enc, (Cz + 31ul) / 32ul, H, b_w_out, 32ul, 8ul, 1ul);

    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "FlashIpaPairLnBiasBwd"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const FlashIpaPairLnBiasBwdPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  IpaPairLnBiasParams p_;
};

}  // namespace

bool FlashIpaPairLnBiasAvailable() {
  return mx::metal::is_available();
}

std::vector<mx::array> FlashIpaPairLnBiasForward(
    const std::vector<mx::array>& inputs,
    float eps) {
  if (inputs.size() != 5) {
    throw std::invalid_argument("FlashIpaPairLnBiasForward: expected 5 inputs");
  }
  bool batched = false;
  IpaPairLnBiasParams p = ParseAndValidatePairLnBias(
      inputs, /*is_bwd=*/false, eps, &batched, "FlashIpaPairLnBiasForward");

  std::vector<mx::array> contig;
  contig.reserve(5);
  for (int i = 0; i < 5; ++i) contig.push_back(mx::contiguous(inputs[i]));

  std::vector<mx::Shape> out_shapes = {
      MakeShape(batched, p.B, p.N, p.N, 1),
      MakeShape(batched, p.B, p.N, p.N, 1),
      MakeShape(batched, p.B, p.N, p.N, p.H),
  };
  std::vector<mx::Dtype> out_dtypes = {mx::float32, mx::float32, mx::float32};

  if (p.B == 0 || p.N == 0) {
    std::vector<mx::array> outs;
    for (int i = 0; i < 3; ++i) outs.push_back(mx::zeros(out_shapes[i], out_dtypes[i]));
    return outs;
  }

  auto s = mx::default_stream(mx::Device::gpu);
  return mx::array::make_arrays(
      std::move(out_shapes), std::move(out_dtypes),
      std::make_shared<FlashIpaPairLnBiasFwdPrimitive>(s, p),
      std::move(contig));
}

std::vector<mx::array> FlashIpaPairLnBiasBackward(
    const std::vector<mx::array>& inputs,
    float eps) {
  if (inputs.size() != 7) {
    throw std::invalid_argument("FlashIpaPairLnBiasBackward: expected 7 inputs");
  }
  bool batched = false;
  IpaPairLnBiasParams p = ParseAndValidatePairLnBias(
      inputs, /*is_bwd=*/true, eps, &batched, "FlashIpaPairLnBiasBackward");

  std::vector<mx::array> contig;
  contig.reserve(7);
  for (int i = 0; i < 7; ++i) contig.push_back(mx::contiguous(inputs[i]));

  mx::Shape db_shape = p.w_batched ? mx::Shape{p.B, p.H} : mx::Shape{p.H};
  std::vector<mx::Shape> out_shapes = {
      contig[0].shape(),
      contig[1].shape(),
      contig[2].shape(),
      contig[3].shape(),
      std::move(db_shape),
  };
  std::vector<mx::Dtype> out_dtypes = {
      mx::bfloat16, mx::float32, mx::float32, mx::float32, mx::float32};

  if (p.B == 0 || p.N == 0) {
    std::vector<mx::array> outs;
    for (int i = 0; i < 5; ++i) outs.push_back(mx::zeros(out_shapes[i], out_dtypes[i]));
    return outs;
  }

  auto s = mx::default_stream(mx::Device::gpu);
  return mx::array::make_arrays(
      std::move(out_shapes), std::move(out_dtypes),
      std::make_shared<FlashIpaPairLnBiasBwdPrimitive>(s, p),
      std::move(contig));
}

}  // namespace metaljax

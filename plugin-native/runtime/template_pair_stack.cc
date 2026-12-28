#include "template_pair_stack.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "flash_tri_attn.h"
#include "haiku_ln.h"
#include "m8_hooks.h"
#include "m9_hooks.h"
#include "mlx/mlx.h"
#include "mlx_metal_encoder.h"
#include "pair_transition.h"
#include "program.h"
#include "tri_mul.h"

namespace metaljax {
int64_t CurrentGovBudget();
namespace {

namespace mx = mlx::core;

constexpr char kTpsMslLibName[] = "m7_3b_template_pair_stack_v1";

// ============================================================================
// Portable C=64 Metal Post-Op Kernels (strict BF16xBF16->FP32, precise::exp)
// ============================================================================

const std::string kTpsMslSrc = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

using bf16 = bfloat;
using bf16x2 = vec<bf16, 2>;
using bf16x4 = vec<bf16, 4>;

inline float2 bf2_to_f2(bf16x2 v) {
  return float2(float(v[0]), float(v[1]));
}
inline bf16x2 f2_to_bf2(float2 v) {
  return bf16x2(bf16(v[0]), bf16(v[1]));
}
inline float2 round_bf2(float2 v) {
  return bf2_to_f2(f2_to_bf2(v));
}
inline float4 bf4_to_f4(bf16x4 v) {
  return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}

// High-accuracy sigmoid using metal::precise::exp + fma (zero fast::exp*).
inline float tps_sigmoid(float z) {
  const float e = metal::precise::exp(-fabs(z));
  const float d = 1.0f + e;
  const float r = 1.0f / d;
  const float q = e * r;
  return (z >= 0.0f) ? r : fma(fma(-q, d, e), r, q);
}
inline float2 tps_sigmoid2(float2 z) {
  return float2(tps_sigmoid(z[0]), tps_sigmoid(z[1]));
}

// Exact JAX 0.11.2 Threefry2x32-20 (big-endian counter, r0^r1, 23-bit mantissa).
inline uint tps_rotl32(uint x, uint d) {
  return (x << d) | (x >> (32u - d));
}
inline void tps_tf_round(thread uint& x0, thread uint& x1, uint rot) {
  x0 += x1;
  x1 = tps_rotl32(x1, rot) ^ x0;
}
inline uint tps_threefry2x32_20_xor(uint k0, uint k1, uint c_hi, uint c_lo) {
  const uint ks2 = k0 ^ k1 ^ 0x1BD11BDAu;
  uint a = c_hi + k0;
  uint b = c_lo + k1;

  tps_tf_round(a, b, 13u); tps_tf_round(a, b, 15u); tps_tf_round(a, b, 26u); tps_tf_round(a, b, 6u);
  a += k1; b += ks2 + 1u;
  tps_tf_round(a, b, 17u); tps_tf_round(a, b, 29u); tps_tf_round(a, b, 16u); tps_tf_round(a, b, 24u);
  a += ks2; b += k0 + 2u;
  tps_tf_round(a, b, 13u); tps_tf_round(a, b, 15u); tps_tf_round(a, b, 26u); tps_tf_round(a, b, 6u);
  a += k0; b += k1 + 3u;
  tps_tf_round(a, b, 17u); tps_tf_round(a, b, 29u); tps_tf_round(a, b, 16u); tps_tf_round(a, b, 24u);
  a += k1; b += ks2 + 4u;
  tps_tf_round(a, b, 13u); tps_tf_round(a, b, 15u); tps_tf_round(a, b, 26u); tps_tf_round(a, b, 6u);
  a += ks2; b += k0 + 5u;

  return a ^ b;
}

inline float tps_drop_scale_1(uint k0, uint k1, ulong ctr, float keep_rate, float inv_keep) {
  const uint word = tps_threefry2x32_20_xor(k0, k1, uint(ctr >> 32), uint(ctr));
  const float u = as_type<float>((word >> 9u) | 0x3f800000u) - 1.0f;
  return (u < keep_rate) ? inv_keep : 0.0f;
}
inline float2 tps_drop_scale_2(uint k0, uint k1, ulong ctr_base, float keep_rate, float inv_keep) {
  return float2(
      tps_drop_scale_1(k0, k1, ctr_base + 0ul, keep_rate, inv_keep),
      tps_drop_scale_1(k0, k1, ctr_base + 1ul, keep_rate, inv_keep));
}

inline float2 tps_ln_fwd_64(float2 pv, float2 ln_s, float2 ln_o, float eps) {
  const float mean = simd_sum(pv[0] + pv[1]) * (1.0f / 64.0f);
  const float2 d = pv - mean;
  const float rstd = rsqrt(simd_sum(d[0] * d[0] + d[1] * d[1]) * (1.0f / 64.0f) + eps);
  return round_bf2((d * rstd) * ln_s + ln_o);
}

inline float2 tps_ln_bwd_dx_64(float2 pv, float2 d_ln_tot, float2 ln_s, float eps) {
  const float mean = simd_sum(pv[0] + pv[1]) * (1.0f / 64.0f);
  const float2 d = pv - mean;
  const float rstd = rsqrt(simd_sum(d[0] * d[0] + d[1] * d[1]) * (1.0f / 64.0f) + eps);
  const float2 xhat = d * rstd;
  const float2 gs = d_ln_tot * ln_s;
  const float c1 = simd_sum(gs[0] + gs[1]) * (1.0f / 64.0f);
  const float c2 = simd_sum(gs[0] * xhat[0] + gs[1] * xhat[1]) * (1.0f / 64.0f);
  return rstd * (gs - c1 - xhat * c2);
}

inline float2 tps_proj4_bwd(const device bf16* d_bias, const device bf16* feat_2d_w,
                            ulong t, ulong M, ulong b_pos, uint col) {
  const float4 db = float4(
      float(d_bias[(t * 4ul + 0ul) * M + b_pos]),
      float(d_bias[(t * 4ul + 1ul) * M + b_pos]),
      float(d_bias[(t * 4ul + 2ul) * M + b_pos]),
      float(d_bias[(t * 4ul + 3ul) * M + b_pos]));
  const device bf16* wp = feat_2d_w + ulong(col) * 4ul;
  return float2(
      dot(db, bf4_to_f4(*(const device bf16x4*)(wp + 0))),
      dot(db, bf4_to_f4(*(const device bf16x4*)(wp + 4))));
}

kernel void tps_copy_bytes(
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

struct TpsPostFwdParams {
  int32_t N;
  int32_t T;
  int32_t mode;
  int32_t mask_batched;
  int32_t rng_batched;
  int32_t _pad;
  float drop_rate;
  float eps;
  uint64_t off_b_o;
  uint64_t off_b_go;
  uint64_t off_ln_s;
  uint64_t off_ln_o;
  uint64_t off_feat_2d_w;
  uint64_t rng_slot_idx;
};

struct TpsPostBwdParams {
  int32_t T;
  int32_t N;
  int32_t mode;
  int32_t mask_batched;
  int32_t rng_batched;
  int32_t _pad;
  float drop_rate;
  float eps;
  uint64_t off_b_o;
  uint64_t off_b_go;
  uint64_t off_ln_s;
  uint64_t off_feat_2d_w;
  uint64_t rng_slot_idx;
};

// Forward modes 0/1: TriMul out/gate + bias + sigmoid + per_row drop + res + LN (+ proj4)
inline void tps_emit_post_m01(
    const device bf16* pair_in,
    const device bf16* out_pre,
    const device bf16* gate_pre,
    const device bf16* bf16_slab,
    const device float* f32_slab,
    const device uint* rng_keys,
    device bf16* pair_out,
    device bf16* ln_out,
    device bf16* bias_out,
    constant TpsPostFwdParams& p,
    bool write_proj4,
    uint3 tg_pos,
    uint sg_id,
    uint lane) {
  const ulong N = ulong(p.N);
  const ulong M = N * N;
  const ulong row = ulong(tg_pos.x) * 8ul + ulong(sg_id);
  if (row >= M) return;
  const ulong t = ulong(tg_pos.z);

  const ulong i = row / N;
  const ulong j = row - i * N;
  const uint col = uint(lane) * 2u;
  const ulong off = (t * M + row) * 64ul + ulong(col);

  const float2 b_o = round_bf2(*(const device float2*)(f32_slab + p.off_b_o + col));
  const float2 b_go = round_bf2(*(const device float2*)(f32_slab + p.off_b_go + col));
  const float2 o = round_bf2(bf2_to_f2(*(const device bf16x2*)(out_pre + off)) + b_o);
  const float2 g_pre = round_bf2(bf2_to_f2(*(const device bf16x2*)(gate_pre + off)) + b_go);
  const float2 g = round_bf2(tps_sigmoid2(g_pre));
  float2 x = round_bf2(o * g);

  if (p.drop_rate >= 1.0f) {
    x = float2(0.0f);
  } else if (p.drop_rate > 0.0f) {
    const float keep_rate = 1.0f - p.drop_rate;
    const float inv_keep = 1.0f / float(bf16(keep_rate));
    const ulong rk_off = (p.rng_batched ? t * 40ul : 0ul) + p.rng_slot_idx * 2ul;
    const uint k0 = rng_keys[rk_off + 0ul];
    const uint k1 = rng_keys[rk_off + 1ul];
    const ulong ctr_base = j * 64ul + ulong(col);
    x = round_bf2(x * tps_drop_scale_2(k0, k1, ctr_base, keep_rate, inv_keep));
  }

  const float2 p_in = bf2_to_f2(*(const device bf16x2*)(pair_in + off));
  const float2 pv = round_bf2(p_in + x);
  *(device bf16x2*)(pair_out + off) = f2_to_bf2(pv);

  const float2 ln_s = *(const device float2*)(f32_slab + p.off_ln_s + col);
  const float2 ln_o = *(const device float2*)(f32_slab + p.off_ln_o + col);
  const float2 lnv = tps_ln_fwd_64(pv, ln_s, ln_o, p.eps);
  *(device bf16x2*)(ln_out + off) = f2_to_bf2(lnv);

  if (write_proj4) {
    const device bf16* wp = bf16_slab + p.off_feat_2d_w + ulong(col) * 4ul;
    float4 acc = lnv[0] * bf4_to_f4(*(const device bf16x4*)(wp + 0)) +
                 lnv[1] * bf4_to_f4(*(const device bf16x4*)(wp + 4));
    acc[0] = simd_sum(acc[0]);
    acc[1] = simd_sum(acc[1]);
    acc[2] = simd_sum(acc[2]);
    acc[3] = simd_sum(acc[3]);
    if (lane < 4u) {
      bias_out[(t * 4ul + ulong(lane)) * M + row] = bf16(acc[lane]);
    }
  }
}

kernel void tps_pair_post_m0(
    const device bf16* pair_in    [[buffer(0)]],
    const device bf16* out_pre    [[buffer(1)]],
    const device bf16* gate_pre   [[buffer(2)]],
    const device bf16* bf16_slab  [[buffer(3)]],
    const device float* f32_slab  [[buffer(4)]],
    const device uint* rng_keys   [[buffer(5)]],
    device bf16* pair_out         [[buffer(6)]],
    device bf16* ln_out           [[buffer(7)]],
    constant TpsPostFwdParams& p  [[buffer(8)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  tps_emit_post_m01(pair_in, out_pre, gate_pre, bf16_slab, f32_slab,
                    rng_keys, pair_out, ln_out, nullptr, p, false,
                    tg_pos, sg_id, lane);
}

kernel void tps_pair_post_m1(
    const device bf16* pair_in    [[buffer(0)]],
    const device bf16* out_pre    [[buffer(1)]],
    const device bf16* gate_pre   [[buffer(2)]],
    const device bf16* bf16_slab  [[buffer(3)]],
    const device float* f32_slab  [[buffer(4)]],
    const device uint* rng_keys   [[buffer(5)]],
    device bf16* pair_out         [[buffer(6)]],
    device bf16* ln_out           [[buffer(7)]],
    device bf16* bias_out         [[buffer(8)]],
    constant TpsPostFwdParams& p  [[buffer(9)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  tps_emit_post_m01(pair_in, out_pre, gate_pre, bf16_slab, f32_slab,
                    rng_keys, pair_out, ln_out, bias_out, p, true,
                    tg_pos, sg_id, lane);
}

// Forward mode 2: ta_start -> ta_end (8x8 tiled, writes transposed ln_out[j,i] + bias_out[h,j,i])
kernel void tps_pair_post_m2(
    const device bf16* pair_in    [[buffer(0)]],
    const device bf16* out_pre    [[buffer(1)]],
    const device bf16* row_valid  [[buffer(2)]],
    const device bf16* bf16_slab  [[buffer(3)]],
    const device float* f32_slab  [[buffer(4)]],
    const device uint* rng_keys   [[buffer(5)]],
    device bf16* pair_out         [[buffer(6)]],
    device bf16* ln_out           [[buffer(7)]],
    device bf16* bias_out         [[buffer(8)]],
    constant TpsPostFwdParams& p  [[buffer(9)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const ulong N = ulong(p.N);
  const ulong i = ulong(tg_pos.y) * 8ul + ulong(sg_id);
  if (i >= N) return;
  const ulong j0 = ulong(tg_pos.x) * 8ul;
  const ulong j_end = min(j0 + 8ul, N);
  const ulong t = ulong(tg_pos.z);
  const ulong M = N * N;
  const ulong t_pair_off = t * M * 64ul;
  const ulong t_mask_off = p.mask_batched ? (t * N) : 0ul;
  const uint col = uint(lane) * 2u;

  const float rv = float(row_valid[t_mask_off + i]);
  const float2 b_o = round_bf2(*(const device float2*)(f32_slab + p.off_b_o + col));
  const float2 ln_s = *(const device float2*)(f32_slab + p.off_ln_s + col);
  const float2 ln_o = *(const device float2*)(f32_slab + p.off_ln_o + col);
  const device bf16* wp = bf16_slab + p.off_feat_2d_w + ulong(col) * 4ul;
  const float4 w0 = bf4_to_f4(*(const device bf16x4*)(wp + 0));
  const float4 w1 = bf4_to_f4(*(const device bf16x4*)(wp + 4));

  const bool drop_all = (p.drop_rate >= 1.0f);
  const bool use_drop = (!drop_all && p.drop_rate > 0.0f);
  const float keep_rate = 1.0f - p.drop_rate;
  const float inv_keep = use_drop ? (1.0f / float(bf16(keep_rate))) : 0.0f;
  uint k0 = 0u, k1 = 0u;
  if (use_drop) {
    const ulong rk_off = (p.rng_batched ? t * 40ul : 0ul) + p.rng_slot_idx * 2ul;
    k0 = rng_keys[rk_off + 0ul];
    k1 = rng_keys[rk_off + 1ul];
  }

  for (ulong j = j0; j < j_end; ++j) {
    const ulong row = i * N + j;
    const ulong row_t = j * N + i;
    const ulong off = t_pair_off + row * 64ul + ulong(col);
    const ulong off_t = t_pair_off + row_t * 64ul + ulong(col);

    float2 x = round_bf2(rv * bf2_to_f2(*(const device bf16x2*)(out_pre + off)) + b_o);
    if (drop_all) {
      x = float2(0.0f);
    } else if (use_drop) {
      const ulong ctr_base = j * 64ul + ulong(col);
      x = round_bf2(x * tps_drop_scale_2(k0, k1, ctr_base, keep_rate, inv_keep));
    }
    const float2 p_in = bf2_to_f2(*(const device bf16x2*)(pair_in + off));
    const float2 pv = round_bf2(p_in + x);
    *(device bf16x2*)(pair_out + off) = f2_to_bf2(pv);

    const float2 lnv = tps_ln_fwd_64(pv, ln_s, ln_o, p.eps);
    *(device bf16x2*)(ln_out + off_t) = f2_to_bf2(lnv);

    float4 acc = lnv[0] * w0 + lnv[1] * w1;
    acc[0] = simd_sum(acc[0]);
    acc[1] = simd_sum(acc[1]);
    acc[2] = simd_sum(acc[2]);
    acc[3] = simd_sum(acc[3]);
    if (lane < 4u) {
      bias_out[(t * 4ul + ulong(lane)) * M + row_t] = bf16(acc[lane]);
    }
  }
}

// Forward mode 3: ta_end -> pair_trans (8x8 tiled, reads transposed out_pre_t[j,i], per_col drop)
kernel void tps_pair_post_m3(
    const device bf16* pair_in    [[buffer(0)]],
    const device bf16* out_pre_t  [[buffer(1)]],
    const device bf16* col_valid  [[buffer(2)]],
    const device float* f32_slab  [[buffer(3)]],
    const device uint* rng_keys   [[buffer(4)]],
    device bf16* pair_out         [[buffer(5)]],
    device bf16* ln_out           [[buffer(6)]],
    constant TpsPostFwdParams& p  [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const ulong N = ulong(p.N);
  const ulong i = ulong(tg_pos.y) * 8ul + ulong(sg_id);
  if (i >= N) return;
  const ulong j0 = ulong(tg_pos.x) * 8ul;
  const ulong j_end = min(j0 + 8ul, N);
  const ulong t = ulong(tg_pos.z);
  const ulong M = N * N;
  const ulong t_pair_off = t * M * 64ul;
  const ulong t_mask_off = p.mask_batched ? (t * N) : 0ul;
  const uint col = uint(lane) * 2u;

  const float2 b_o = round_bf2(*(const device float2*)(f32_slab + p.off_b_o + col));
  const float2 ln_s = *(const device float2*)(f32_slab + p.off_ln_s + col);
  const float2 ln_o = *(const device float2*)(f32_slab + p.off_ln_o + col);

  const bool drop_all = (p.drop_rate >= 1.0f);
  const bool use_drop = (!drop_all && p.drop_rate > 0.0f);
  float2 ds = float2(1.0f);
  if (drop_all) {
    ds = float2(0.0f);
  } else if (use_drop) {
    const float keep_rate = 1.0f - p.drop_rate;
    const float inv_keep = 1.0f / float(bf16(keep_rate));
    const ulong rk_off = (p.rng_batched ? t * 40ul : 0ul) + p.rng_slot_idx * 2ul;
    const uint k0 = rng_keys[rk_off + 0ul];
    const uint k1 = rng_keys[rk_off + 1ul];
    const ulong ctr_base = i * 64ul + ulong(col);
    ds = tps_drop_scale_2(k0, k1, ctr_base, keep_rate, inv_keep);
  }

  for (ulong j = j0; j < j_end; ++j) {
    const ulong row = i * N + j;
    const ulong row_t = j * N + i;
    const ulong off = t_pair_off + row * 64ul + ulong(col);
    const ulong off_t = t_pair_off + row_t * 64ul + ulong(col);

    const float rv = float(col_valid[t_mask_off + j]);
    float2 x = round_bf2(rv * bf2_to_f2(*(const device bf16x2*)(out_pre_t + off_t)) + b_o);
    if (drop_all) {
      x = float2(0.0f);
    } else if (use_drop) {
      x = round_bf2(x * ds);
    }
    const float2 p_in = bf2_to_f2(*(const device bf16x2*)(pair_in + off));
    const float2 pv = round_bf2(p_in + x);
    *(device bf16x2*)(pair_out + off) = f2_to_bf2(pv);
    *(device bf16x2*)(ln_out + off) = f2_to_bf2(tps_ln_fwd_64(pv, ln_s, ln_o, p.eps));
  }
}

inline float2 tps_eval_drop_bwd(const device uint* rng_keys,
                                constant TpsPostBwdParams& p,
                                ulong t, ulong axis_idx, uint col) {
  if (p.drop_rate <= 0.0f) return float2(1.0f);
  if (p.drop_rate >= 1.0f) return float2(0.0f);
  const float keep_rate = 1.0f - p.drop_rate;
  const float inv_keep = 1.0f / float(bf16(keep_rate));
  const ulong rk_off = (p.rng_batched ? t * 40ul : 0ul) + p.rng_slot_idx * 2ul;
  const uint k0 = rng_keys[rk_off + 0ul];
  const uint k1 = rng_keys[rk_off + 1ul];
  const ulong ctr_base = axis_idx * 64ul + ulong(col);
  return tps_drop_scale_2(k0, k1, ctr_base, keep_rate, inv_keep);
}

inline void tps_emit_post_bwd_gated(
    const device bf16* pair_post,
    const device bf16* d_pair_out,
    const device bf16* d_ln_out,
    const device bf16* out_pre,
    const device bf16* gate_pre,
    const device bf16* d_bias,
    const device bf16* bf16_slab,
    const device float* f32_slab,
    const device uint* rng_keys,
    device bf16* d_pair_in,
    device bf16* d_out_pre,
    device bf16* d_gate_pre,
    constant TpsPostBwdParams& p,
    bool has_bias_proj,
    uint3 tgid,
    uint sg_id,
    uint lane) {
  const ulong N = ulong(p.N);
  const ulong M = N * N;
  const ulong t = ulong(tgid.y);
  const ulong row = ulong(tgid.x) * 8ul + ulong(sg_id);
  if (row >= M) return;

  const ulong i = row / N;
  const ulong j = row - i * N;
  const uint col = lane * 2u;
  const ulong off = (t * M + row) * 64ul + ulong(col);

  const float2 pv = bf2_to_f2(*(const device bf16x2*)(pair_post + off));
  const float2 dp_out = bf2_to_f2(*(const device bf16x2*)(d_pair_out + off));
  float2 d_ln_tot = bf2_to_f2(*(const device bf16x2*)(d_ln_out + off));
  if (has_bias_proj) {
    d_ln_tot = round_bf2(d_ln_tot + tps_proj4_bwd(d_bias, bf16_slab + p.off_feat_2d_w, t, M, row, col));
  }
  const float2 ln_s = *(const device float2*)(f32_slab + p.off_ln_s + col);
  const float2 d_pv = round_bf2(dp_out + tps_ln_bwd_dx_64(pv, d_ln_tot, ln_s, p.eps));
  *(device bf16x2*)(d_pair_in + off) = f2_to_bf2(d_pv);

  const float2 ds = tps_eval_drop_bwd(rng_keys, p, t, j, col);
  const float2 dh = round_bf2(d_pv * ds);
  const float2 b_o = round_bf2(*(const device float2*)(f32_slab + p.off_b_o + col));
  const float2 b_go = round_bf2(*(const device float2*)(f32_slab + p.off_b_go + col));
  const float2 o = round_bf2(bf2_to_f2(*(const device bf16x2*)(out_pre + off)) + b_o);
  const float2 g_pre = round_bf2(bf2_to_f2(*(const device bf16x2*)(gate_pre + off)) + b_go);
  const float2 g_f32 = tps_sigmoid2(g_pre);
  const float2 g = round_bf2(g_f32);
  const float2 d_o = round_bf2(dh * g);
  const float2 d_g = round_bf2(dh * o) * g_f32 * (1.0f - g_f32);
  *(device bf16x2*)(d_out_pre + off) = f2_to_bf2(d_o);
  *(device bf16x2*)(d_gate_pre + off) = f2_to_bf2(d_g);
}

kernel void tps_pair_post_bwd_m0(
    const device bf16* pair_post    [[buffer(0)]],
    const device bf16* d_pair_out   [[buffer(1)]],
    const device bf16* d_ln_out     [[buffer(2)]],
    const device bf16* out_pre      [[buffer(3)]],
    const device bf16* gate_pre     [[buffer(4)]],
    const device bf16* d_bias       [[buffer(5)]],
    const device bf16* bf16_slab    [[buffer(6)]],
    const device float* f32_slab    [[buffer(7)]],
    const device uint* rng_keys     [[buffer(8)]],
    device bf16* d_pair_in          [[buffer(9)]],
    device bf16* d_out_pre          [[buffer(10)]],
    device bf16* d_gate_pre         [[buffer(11)]],
    constant TpsPostBwdParams& p    [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  tps_emit_post_bwd_gated(pair_post, d_pair_out, d_ln_out, out_pre, gate_pre,
                          d_bias, bf16_slab, f32_slab, rng_keys,
                          d_pair_in, d_out_pre, d_gate_pre, p, false,
                          tgid, sg_id, lane);
}

kernel void tps_pair_post_bwd_m1(
    const device bf16* pair_post    [[buffer(0)]],
    const device bf16* d_pair_out   [[buffer(1)]],
    const device bf16* d_ln_out     [[buffer(2)]],
    const device bf16* out_pre      [[buffer(3)]],
    const device bf16* gate_pre     [[buffer(4)]],
    const device bf16* d_bias       [[buffer(5)]],
    const device bf16* bf16_slab    [[buffer(6)]],
    const device float* f32_slab    [[buffer(7)]],
    const device uint* rng_keys     [[buffer(8)]],
    device bf16* d_pair_in          [[buffer(9)]],
    device bf16* d_out_pre          [[buffer(10)]],
    device bf16* d_gate_pre         [[buffer(11)]],
    constant TpsPostBwdParams& p    [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  tps_emit_post_bwd_gated(pair_post, d_pair_out, d_ln_out, out_pre, gate_pre,
                          d_bias, bf16_slab, f32_slab, rng_keys,
                          d_pair_in, d_out_pre, d_gate_pre, p, true,
                          tgid, sg_id, lane);
}

// Backward mode 2 (ta_start): inverse transpose of d_ln_out[j,i] + proj4_bwd(d_bias[h,j,i])
kernel void tps_pair_post_bwd_m2(
    const device bf16* pair_post    [[buffer(0)]],
    const device bf16* d_pair_out   [[buffer(1)]],
    const device bf16* d_ln_out     [[buffer(2)]],
    const device bf16* d_bias       [[buffer(3)]],
    const device bf16* row_valid    [[buffer(4)]],
    const device bf16* bf16_slab    [[buffer(5)]],
    const device float* f32_slab    [[buffer(6)]],
    const device uint* rng_keys     [[buffer(7)]],
    device bf16* d_pair_in          [[buffer(8)]],
    device bf16* d_out_pre          [[buffer(9)]],
    constant TpsPostBwdParams& p    [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  threadgroup float2 tile[4][8][32];
  const ulong N = ulong(p.N);
  const ulong M = N * N;
  const ulong t = ulong(tgid.z);
  const ulong i0 = ulong(tgid.x) * 8ul;
  const ulong j0 = ulong(tgid.y) * 4ul;
  const uint col = lane * 2u;
  const ulong t_rv = p.mask_batched ? t : 0ul;

  {
    const uint lj = sg_id >> 1u;
    const uint li_base = (sg_id & 1u) * 4u;
    const ulong j = j0 + ulong(lj);
    if (j < N) {
      for (uint k = 0; k < 4u; ++k) {
        const uint li = li_base + k;
        const ulong i = i0 + ulong(li);
        if (i < N) {
          const ulong row_t = j * N + i;
          const ulong off_t = (t * M + row_t) * 64ul + ulong(col);
          float2 d_tot = bf2_to_f2(*(const device bf16x2*)(d_ln_out + off_t));
          d_tot = round_bf2(d_tot + tps_proj4_bwd(d_bias, bf16_slab + p.off_feat_2d_w, t, M, row_t, col));
          tile[lj][li][lane] = d_tot;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint li = sg_id;
  const ulong i = i0 + ulong(li);
  if (i >= N) return;
  const float rv = float(row_valid[t_rv * N + i]);
  const float2 ln_s = *(const device float2*)(f32_slab + p.off_ln_s + col);
  for (uint lj = 0; lj < 4u; ++lj) {
    const ulong j = j0 + ulong(lj);
    if (j < N) {
      const ulong row = i * N + j;
      const ulong off = (t * M + row) * 64ul + ulong(col);
      const float2 pv = bf2_to_f2(*(const device bf16x2*)(pair_post + off));
      const float2 dp_out = bf2_to_f2(*(const device bf16x2*)(d_pair_out + off));
      const float2 d_pv = round_bf2(dp_out + tps_ln_bwd_dx_64(pv, tile[lj][li][lane], ln_s, p.eps));
      *(device bf16x2*)(d_pair_in + off) = f2_to_bf2(d_pv);
      const float2 ds = tps_eval_drop_bwd(rng_keys, p, t, j, col);
      *(device bf16x2*)(d_out_pre + off) = f2_to_bf2(rv * d_pv * ds);
    }
  }
}

// Backward mode 3 (ta_end): writes transposed d_out_pre_t[j, i]
kernel void tps_pair_post_bwd_m3(
    const device bf16* pair_post    [[buffer(0)]],
    const device bf16* d_pair_out   [[buffer(1)]],
    const device bf16* d_ln_out     [[buffer(2)]],
    const device bf16* col_valid    [[buffer(3)]],
    const device float* f32_slab    [[buffer(4)]],
    const device uint* rng_keys     [[buffer(5)]],
    device bf16* d_pair_in          [[buffer(6)]],
    device bf16* d_out_pre_t        [[buffer(7)]],
    constant TpsPostBwdParams& p    [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  threadgroup bf16x2 tile[8][8][32];
  const ulong N = ulong(p.N);
  const ulong M = N * N;
  const ulong t = ulong(tgid.z);
  const ulong i0 = ulong(tgid.x) * 8ul;
  const ulong j0 = ulong(tgid.y) * 8ul;
  const uint col = lane * 2u;
  const ulong t_rv = p.mask_batched ? t : 0ul;

  {
    const uint li = sg_id;
    const ulong i = i0 + ulong(li);
    if (i < N) {
      const float2 ds_i = tps_eval_drop_bwd(rng_keys, p, t, i, col);
      const float2 ln_s = *(const device float2*)(f32_slab + p.off_ln_s + col);
      for (uint lj = 0; lj < 8u; ++lj) {
        const ulong j = j0 + ulong(lj);
        if (j < N) {
          const ulong row = i * N + j;
          const ulong off = (t * M + row) * 64ul + ulong(col);
          const float2 pv = bf2_to_f2(*(const device bf16x2*)(pair_post + off));
          const float2 dp_out = bf2_to_f2(*(const device bf16x2*)(d_pair_out + off));
          const float2 d_ln = bf2_to_f2(*(const device bf16x2*)(d_ln_out + off));
          const float2 d_pv = round_bf2(dp_out + tps_ln_bwd_dx_64(pv, d_ln, ln_s, p.eps));
          *(device bf16x2*)(d_pair_in + off) = f2_to_bf2(d_pv);
          const float rv = float(col_valid[t_rv * N + j]);
          tile[li][lj][lane] = f2_to_bf2(rv * d_pv * ds_i);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint lj = sg_id;
  const ulong j = j0 + ulong(lj);
  if (j < N) {
    for (uint li = 0; li < 8u; ++li) {
      const ulong i = i0 + ulong(li);
      if (i < N) {
        const ulong off_t = (t * M + j * N + i) * 64ul + ulong(col);
        *(device bf16x2*)(d_out_pre_t + off_t) = tile[li][lj][lane];
      }
    }
  }
}

// Reconstruct y_ln[T, M, 64] from saved Yt[T*64, M] + ln_stats[T, M, 2]
struct TpsTransposeYlnParams {
  int32_t T;
  int32_t M;
  uint64_t off_c_ln_s;
  uint64_t off_c_ln_o;
};

kernel void tps_transpose_yt_to_yln(
    const device bf16* yt              [[buffer(0)]],
    const device float* ln_stats       [[buffer(1)]],
    const device float* f32_slab       [[buffer(2)]],
    device bf16* y_ln                  [[buffer(3)]],
    constant TpsTransposeYlnParams& p  [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid  [[thread_position_in_threadgroup]]) {
  threadgroup bf16 tile[32][33];
  const ulong M = ulong(p.M);
  const ulong t = ulong(tgid.z);
  const ulong c0 = ulong(tgid.y) * 32ul;
  const ulong m0 = ulong(tgid.x) * 32ul;
  const uint tx = tid.x;
  const uint ty = tid.y;

  const ulong gm_load = m0 + ulong(tx);
  if (gm_load < M) {
    for (uint lc = ty; lc < 32u; lc += 8u) {
      tile[lc][tx] = yt[(t * 64ul + c0 + ulong(lc)) * M + gm_load];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong gc = c0 + ulong(tx);
  const float sc = f32_slab[p.off_c_ln_s + gc];
  const float of = f32_slab[p.off_c_ln_o + gc];
  for (uint lm = ty; lm < 32u; lm += 8u) {
    const ulong gm = m0 + ulong(lm);
    if (gm < M) {
      const ulong st_off = (t * M + gm) * 2ul;
      const float mean = ln_stats[st_off + 0ul];
      const float rstd = ln_stats[st_off + 1ul];
      const float val = (float(tile[tx][lm]) - mean) * rstd * sc + of;
      y_ln[(t * M + gm) * 64ul + gc] = bf16(val);
    }
  }
}
)MSL";

// ============================================================================
// Alignment & MLX Array Helpers
// ============================================================================

inline mx::array AsContigBf16(const mx::array& a) {
  return (a.dtype() == mx::bfloat16) ? mx::contiguous(a)
                                     : mx::contiguous(mx::astype(a, mx::bfloat16));
}

inline mx::array AsContigF32(const mx::array& a) {
  return (a.dtype() == mx::float32) ? mx::contiguous(a)
                                    : mx::contiguous(mx::astype(a, mx::float32));
}

inline mx::array AsContigU32(const mx::array& a) {
  return (a.dtype() == mx::uint32) ? mx::contiguous(a)
                                   : mx::contiguous(mx::astype(a, mx::uint32));
}

class TpsAlignOffsetPrimitive : public ZeroCopyPrimitive {
 public:
  TpsAlignOffsetPrimitive(mx::Stream s, size_t align_bytes)
      : ZeroCopyPrimitive(s), align_bytes_(align_bytes) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    const mx::array& a = inputs[0];
    if (a.flags().row_contiguous &&
        (static_cast<size_t>(a.offset()) & (align_bytes_ - 1)) == 0) {
      outputs[0].copy_shared_buffer(a);
      return;
    }
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    const uint64_t nbytes = static_cast<uint64_t>(a.nbytes());
    if (nbytes > 0) {
      auto* pso = GetOrCompileKernel(stream(), kTpsMslLibName, kTpsMslSrc,
                                     "tps_copy_bytes");
      SetPso(enc, pso);
      enc.set_input_array(a, 0);
      enc.set_output_array(outputs[0], 1);
      SetBytes(enc, &nbytes, sizeof(nbytes), 2);
      Dispatch1D(enc, static_cast<unsigned long>((nbytes + 3ul) / 4ul), 256);
    }
  }

  const char* name() const override { return "TpsAlignOffset"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const TpsAlignOffsetPrimitive*>(&other);
    return o && align_bytes_ == o->align_bytes_;
  }

 private:
  size_t align_bytes_;
};

// Runtime-enforced contiguous + aligned byte offset (zero-copy/zero-dispatch
// when materialized buffer is already row-contiguous and aligned, and safe on
// lazy MLX slices whose pre-eval offset() is not yet finalized).
inline mx::array EnsureContiguousZeroOffset(const mx::array& a,
                                            size_t align_bytes = 16) {
  mx::array c = mx::contiguous(a);
  if (c.size() == 0) return c;
  if (c.is_available() && c.flags().row_contiguous &&
      (static_cast<size_t>(c.offset()) & (align_bytes - 1)) == 0) {
    return c;
  }
  return mx::array::make_arrays(
      {c.shape()}, {c.dtype()},
      std::make_shared<TpsAlignOffsetPrimitive>(
          mx::default_stream(mx::Device::gpu), align_bytes),
      {c})[0];
}

inline mx::array SliceBf16(const mx::array& slab, int64_t blk_base, int64_t off,
                           mx::Shape shape) {
  int64_t count = 1;
  for (auto d : shape) count *= d;
  return EnsureContiguousZeroOffset(
      mx::reshape(
          mx::slice(slab, {static_cast<mx::ShapeElem>(blk_base + off)},
                    {static_cast<mx::ShapeElem>(blk_base + off + count)}),
          std::move(shape)),
      16);
}

inline mx::array SliceF32(const mx::array& slab, int64_t blk_base, int64_t off,
                          mx::Shape shape) {
  int64_t count = 1;
  for (auto d : shape) count *= d;
  return EnsureContiguousZeroOffset(
      mx::reshape(
          mx::slice(slab, {static_cast<mx::ShapeElem>(blk_base + off)},
                    {static_cast<mx::ShapeElem>(blk_base + off + count)}),
          std::move(shape)),
      16);
}

bool ReadUseDropoutU8(const mx::array& flag, float dr) {
  if (dr <= 0.0f) return false;
  mx::array f = mx::contiguous(flag);
  f.eval();
  if (f.size() != 1) {
    throw std::invalid_argument(
        "TemplatePairStack: use_dropout_u8 must have exactly 1 element");
  }
  if (f.dtype() == mx::bool_) return f.data<bool>()[0];
  if (f.dtype() == mx::uint8) return f.data<uint8_t>()[0] != 0;
  if (f.dtype() == mx::int8) return f.data<int8_t>()[0] != 0;
  mx::array u = mx::contiguous(mx::astype(f, mx::uint8));
  u.eval();
  return u.data<uint8_t>()[0] != 0;
}

inline mx::array EnsureTpsAligned(mlx::core::metal::CommandEncoder& enc,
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
    auto* pso = GetOrCompileKernel(s, kTpsMslLibName, kTpsMslSrc,
                                   "tps_copy_bytes");
    SetPso(enc, pso);
    enc.set_input_array(a, 0);
    enc.set_output_array(tmp, 1);
    SetBytes(enc, &nbytes, sizeof(nbytes), 2);
    Dispatch1D(enc, static_cast<unsigned long>((nbytes + 3ul) / 4ul), 256);
    enc.barrier();
  }
  temps.push_back(tmp);
  return tmp;
}

// Builds safe additive attention bias [Tm, B, 1, 1, N] bf16 and row_valid [Tm, B] bf16.
std::pair<mx::array, mx::array> BuildSafeMaskBias(const mx::array& mask_f32,
                                                  int Tm, int B, int N) {
  mx::array m = mx::reshape(mask_f32, {Tm, B, N});
  mx::array valid = mx::greater(m, mx::array(0.5f, mx::float32));
  mx::array raw_bias = mx::multiply(
      mx::array(1.0e9f, mx::float32),
      mx::subtract(m, mx::array(1.0f, mx::float32)));
  mx::array has_valid = mx::any(valid, /*axis=*/-1, /*keepdims=*/true);
  mx::array col_idx = mx::reshape(mx::arange(N, mx::int32), {1, 1, N});
  mx::array fallback = mx::where(
      mx::equal(col_idx, mx::array(0, mx::int32)),
      mx::array(0.0f, mx::float32), mx::array(-1.0e9f, mx::float32));
  mx::array safe_bias = mx::where(has_valid, raw_bias, fallback);
  return {mx::reshape(mx::astype(safe_bias, mx::bfloat16), {Tm, B, 1, 1, N}),
          mx::reshape(mx::astype(has_valid, mx::bfloat16), {Tm, B})};
}

// ============================================================================
// Zero-copy Metal Primitives for C=64 Post-Ops
// ============================================================================

struct TpsPostFwdParams {
  int32_t N;
  int32_t T;
  int32_t mode;
  int32_t mask_batched;
  int32_t rng_batched;
  int32_t _pad;
  float drop_rate;
  float eps;
  uint64_t off_b_o;
  uint64_t off_b_go;
  uint64_t off_ln_s;
  uint64_t off_ln_o;
  uint64_t off_feat_2d_w;
  uint64_t rng_slot_idx;
};

struct TpsPostBwdParams {
  int32_t T;
  int32_t N;
  int32_t mode;
  int32_t mask_batched;
  int32_t rng_batched;
  int32_t _pad;
  float drop_rate;
  float eps;
  uint64_t off_b_o;
  uint64_t off_b_go;
  uint64_t off_ln_s;
  uint64_t off_feat_2d_w;
  uint64_t rng_slot_idx;
};

static_assert(sizeof(TpsPostFwdParams) == 80, "TpsPostFwdParams ABI");
static_assert(sizeof(TpsPostBwdParams) == 72, "TpsPostBwdParams ABI");

class TpsPairPostFwdPrimitive : public ZeroCopyPrimitive {
 public:
  TpsPairPostFwdPrimitive(mx::Stream s, TpsPostFwdParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    const unsigned long T = static_cast<unsigned long>(p_.T);
    const unsigned long N = static_cast<unsigned long>(p_.N);
    const unsigned long M = N * N;

    if (p_.mode == 0 || p_.mode == 1) {
      // inputs: {pair_in, out_pre, gate_pre, bf16_slab, f32_slab, rng_b}
      mx::array pin = EnsureTpsAligned(enc, stream(), inputs[0], 16, temps);
      mx::array op = EnsureTpsAligned(enc, stream(), inputs[1], 16, temps);
      mx::array gp = EnsureTpsAligned(enc, stream(), inputs[2], 16, temps);
      mx::array bs = EnsureTpsAligned(enc, stream(), inputs[3], 16, temps);
      mx::array fs = EnsureTpsAligned(enc, stream(), inputs[4], 16, temps);
      mx::array rk = EnsureTpsAligned(enc, stream(), inputs[5], 16, temps);
      const char* kname = (p_.mode == 0) ? "tps_pair_post_m0" : "tps_pair_post_m1";
      auto* pso = GetOrCompileKernel(stream(), kTpsMslLibName, kTpsMslSrc, kname);
      SetPso(enc, pso);
      enc.set_input_array(pin, 0);
      enc.set_input_array(op, 1);
      enc.set_input_array(gp, 2);
      enc.set_input_array(bs, 3);
      enc.set_input_array(fs, 4);
      enc.set_input_array(rk, 5);
      enc.set_output_array(outputs[0], 6);
      enc.set_output_array(outputs[1], 7);
      if (p_.mode == 1) {
        enc.set_output_array(outputs[2], 8);
        SetBytes(enc, &p_, sizeof(p_), 9);
      } else {
        SetBytes(enc, &p_, sizeof(p_), 8);
      }
      DispatchThreadgroups(enc, (M + 7ul) / 8ul, 1ul, T, 256, 1, 1);
    } else if (p_.mode == 2) {
      // inputs: {pair_in, out_pre, row_valid, bf16_slab, f32_slab, rng_b}
      mx::array pin = EnsureTpsAligned(enc, stream(), inputs[0], 16, temps);
      mx::array op = EnsureTpsAligned(enc, stream(), inputs[1], 16, temps);
      mx::array rv = EnsureTpsAligned(enc, stream(), inputs[2], 16, temps);
      mx::array bs = EnsureTpsAligned(enc, stream(), inputs[3], 16, temps);
      mx::array fs = EnsureTpsAligned(enc, stream(), inputs[4], 16, temps);
      mx::array rk = EnsureTpsAligned(enc, stream(), inputs[5], 16, temps);
      auto* pso = GetOrCompileKernel(stream(), kTpsMslLibName, kTpsMslSrc,
                                     "tps_pair_post_m2");
      SetPso(enc, pso);
      enc.set_input_array(pin, 0);
      enc.set_input_array(op, 1);
      enc.set_input_array(rv, 2);
      enc.set_input_array(bs, 3);
      enc.set_input_array(fs, 4);
      enc.set_input_array(rk, 5);
      enc.set_output_array(outputs[0], 6);
      enc.set_output_array(outputs[1], 7);
      enc.set_output_array(outputs[2], 8);
      SetBytes(enc, &p_, sizeof(p_), 9);
      const unsigned long tgs = (N + 7ul) / 8ul;
      DispatchThreadgroups(enc, tgs, tgs, T, 256, 1, 1);
    } else {
      // mode 3: inputs: {pair_in, out_pre_t, col_valid, f32_slab, rng_b}
      mx::array pin = EnsureTpsAligned(enc, stream(), inputs[0], 16, temps);
      mx::array op = EnsureTpsAligned(enc, stream(), inputs[1], 16, temps);
      mx::array cv = EnsureTpsAligned(enc, stream(), inputs[2], 16, temps);
      mx::array fs = EnsureTpsAligned(enc, stream(), inputs[3], 16, temps);
      mx::array rk = EnsureTpsAligned(enc, stream(), inputs[4], 16, temps);
      auto* pso = GetOrCompileKernel(stream(), kTpsMslLibName, kTpsMslSrc,
                                     "tps_pair_post_m3");
      SetPso(enc, pso);
      enc.set_input_array(pin, 0);
      enc.set_input_array(op, 1);
      enc.set_input_array(cv, 2);
      enc.set_input_array(fs, 3);
      enc.set_input_array(rk, 4);
      enc.set_output_array(outputs[0], 5);
      enc.set_output_array(outputs[1], 6);
      SetBytes(enc, &p_, sizeof(p_), 7);
      const unsigned long tgs = (N + 7ul) / 8ul;
      DispatchThreadgroups(enc, tgs, tgs, T, 256, 1, 1);
    }
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TpsPairPostFwd"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const TpsPairPostFwdPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  TpsPostFwdParams p_;
};

class TpsPairPostBwdPrimitive : public ZeroCopyPrimitive {
 public:
  TpsPairPostBwdPrimitive(mx::Stream s, TpsPostBwdParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    const unsigned long T = static_cast<unsigned long>(p_.T);
    const unsigned long N = static_cast<unsigned long>(p_.N);
    const unsigned long M = N * N;

    if (p_.mode == 0 || p_.mode == 1) {
      // inputs: {pair_post, d_pair_out, d_ln_out, out_pre, gate_pre, d_bias, bf16_slab, f32_slab, rng_b}
      mx::array pp = EnsureTpsAligned(enc, stream(), inputs[0], 16, temps);
      mx::array dpo = EnsureTpsAligned(enc, stream(), inputs[1], 16, temps);
      mx::array dln = EnsureTpsAligned(enc, stream(), inputs[2], 16, temps);
      mx::array op = EnsureTpsAligned(enc, stream(), inputs[3], 16, temps);
      mx::array gp = EnsureTpsAligned(enc, stream(), inputs[4], 16, temps);
      mx::array db = EnsureTpsAligned(enc, stream(), inputs[5], 16, temps);
      mx::array bs = EnsureTpsAligned(enc, stream(), inputs[6], 16, temps);
      mx::array fs = EnsureTpsAligned(enc, stream(), inputs[7], 16, temps);
      mx::array rk = EnsureTpsAligned(enc, stream(), inputs[8], 16, temps);
      const char* kname = (p_.mode == 0) ? "tps_pair_post_bwd_m0" : "tps_pair_post_bwd_m1";
      auto* pso = GetOrCompileKernel(stream(), kTpsMslLibName, kTpsMslSrc, kname);
      SetPso(enc, pso);
      enc.set_input_array(pp, 0);
      enc.set_input_array(dpo, 1);
      enc.set_input_array(dln, 2);
      enc.set_input_array(op, 3);
      enc.set_input_array(gp, 4);
      enc.set_input_array(db, 5);
      enc.set_input_array(bs, 6);
      enc.set_input_array(fs, 7);
      enc.set_input_array(rk, 8);
      enc.set_output_array(outputs[0], 9);
      enc.set_output_array(outputs[1], 10);
      enc.set_output_array(outputs[2], 11);
      SetBytes(enc, &p_, sizeof(p_), 12);
      DispatchThreadgroups(enc, (M + 7ul) / 8ul, T, 1ul, 256, 1, 1);
    } else if (p_.mode == 2) {
      // inputs: {pair_post, d_pair_out, d_ln_out, d_bias, row_valid, bf16_slab, f32_slab, rng_b}
      mx::array pp = EnsureTpsAligned(enc, stream(), inputs[0], 16, temps);
      mx::array dpo = EnsureTpsAligned(enc, stream(), inputs[1], 16, temps);
      mx::array dln = EnsureTpsAligned(enc, stream(), inputs[2], 16, temps);
      mx::array db = EnsureTpsAligned(enc, stream(), inputs[3], 16, temps);
      mx::array rv = EnsureTpsAligned(enc, stream(), inputs[4], 16, temps);
      mx::array bs = EnsureTpsAligned(enc, stream(), inputs[5], 16, temps);
      mx::array fs = EnsureTpsAligned(enc, stream(), inputs[6], 16, temps);
      mx::array rk = EnsureTpsAligned(enc, stream(), inputs[7], 16, temps);
      auto* pso = GetOrCompileKernel(stream(), kTpsMslLibName, kTpsMslSrc,
                                     "tps_pair_post_bwd_m2");
      SetPso(enc, pso);
      enc.set_input_array(pp, 0);
      enc.set_input_array(dpo, 1);
      enc.set_input_array(dln, 2);
      enc.set_input_array(db, 3);
      enc.set_input_array(rv, 4);
      enc.set_input_array(bs, 5);
      enc.set_input_array(fs, 6);
      enc.set_input_array(rk, 7);
      enc.set_output_array(outputs[0], 8);
      enc.set_output_array(outputs[1], 9);
      SetBytes(enc, &p_, sizeof(p_), 10);
      DispatchThreadgroups(enc, (N + 7ul) / 8ul, (N + 3ul) / 4ul, T, 256, 1, 1);
    } else {
      // mode 3: inputs: {pair_post, d_pair_out, d_ln_out, col_valid, f32_slab, rng_b}
      mx::array pp = EnsureTpsAligned(enc, stream(), inputs[0], 16, temps);
      mx::array dpo = EnsureTpsAligned(enc, stream(), inputs[1], 16, temps);
      mx::array dln = EnsureTpsAligned(enc, stream(), inputs[2], 16, temps);
      mx::array cv = EnsureTpsAligned(enc, stream(), inputs[3], 16, temps);
      mx::array fs = EnsureTpsAligned(enc, stream(), inputs[4], 16, temps);
      mx::array rk = EnsureTpsAligned(enc, stream(), inputs[5], 16, temps);
      auto* pso = GetOrCompileKernel(stream(), kTpsMslLibName, kTpsMslSrc,
                                     "tps_pair_post_bwd_m3");
      SetPso(enc, pso);
      enc.set_input_array(pp, 0);
      enc.set_input_array(dpo, 1);
      enc.set_input_array(dln, 2);
      enc.set_input_array(cv, 3);
      enc.set_input_array(fs, 4);
      enc.set_input_array(rk, 5);
      enc.set_output_array(outputs[0], 6);
      enc.set_output_array(outputs[1], 7);
      SetBytes(enc, &p_, sizeof(p_), 8);
      const unsigned long tgs = (N + 7ul) / 8ul;
      DispatchThreadgroups(enc, tgs, tgs, T, 256, 1, 1);
    }
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TpsPairPostBwd"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const TpsPairPostBwdPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  TpsPostBwdParams p_;
};

struct TpsTransposeYlnParams {
  int32_t T;
  int32_t M;
  uint64_t off_c_ln_s;
  uint64_t off_c_ln_o;
};

class TpsTransposeYtToYlnPrimitive : public ZeroCopyPrimitive {
 public:
  TpsTransposeYtToYlnPrimitive(mx::Stream s, TpsTransposeYlnParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array yt = EnsureTpsAligned(enc, stream(), inputs[0], 16, temps);
    mx::array st = EnsureTpsAligned(enc, stream(), inputs[1], 16, temps);
    mx::array fs = EnsureTpsAligned(enc, stream(), inputs[2], 16, temps);
    auto* pso = GetOrCompileKernel(stream(), kTpsMslLibName, kTpsMslSrc,
                                   "tps_transpose_yt_to_yln");
    SetPso(enc, pso);
    enc.set_input_array(yt, 0);
    enc.set_input_array(st, 1);
    enc.set_input_array(fs, 2);
    enc.set_output_array(outputs[0], 3);
    SetBytes(enc, &p_, sizeof(p_), 4);
    const unsigned long gx = (static_cast<unsigned long>(p_.M) + 31ul) / 32ul;
    DispatchThreadgroups(enc, gx, 2ul, static_cast<unsigned long>(p_.T),
                         32, 8, 1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TpsTransposeYtToYln"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const TpsTransposeYtToYlnPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  TpsTransposeYlnParams p_;
};

inline mx::array RunTransposeYtToYln(int T, int N, const mx::array& yt,
                                     const mx::array& ln_stats,
                                     const mx::array& f32_slab,
                                     uint64_t off_c_ln_s, uint64_t off_c_ln_o) {
  TpsTransposeYlnParams p{};
  p.T = T;
  p.M = N * N;
  p.off_c_ln_s = off_c_ln_s;
  p.off_c_ln_o = off_c_ln_o;
  auto stream = mx::default_stream(mx::Device::gpu);
  return mx::array::make_arrays(
      {mx::Shape{T, N, N, static_cast<int>(kTmplCt)}}, {mx::bfloat16},
      std::make_shared<TpsTransposeYtToYlnPrimitive>(stream, p),
      {AsContigBf16(yt), AsContigF32(ln_stats), f32_slab})[0];
}

// ============================================================================
// Thread-safe TemplateTapeStore (token handoff matching EvoTrunk)
// ============================================================================

struct TemplateBlockTape {
  std::optional<mx::array> pair_in;
  std::optional<mx::array> pair_after_tmo;
  std::optional<mx::array> pair_after_tmi;
  std::optional<mx::array> pair_after_tas;
  std::optional<mx::array> pair_after_tae;
  std::optional<mx::array> ta_start_out;
  std::optional<mx::array> ta_start_lse;
  std::optional<mx::array> ta_end_out;
  std::optional<mx::array> ta_end_lse;
  std::optional<mx::array> pt_relu_mask_u32;
  // Optional TriMul intermediates (avoids cubic TriMul fwd recompute in bwd).
  std::optional<mx::array> tmo_at;
  std::optional<mx::array> tmo_bt;
  std::optional<mx::array> tmo_yt;
  std::optional<mx::array> tmo_ln_stats;
  std::optional<mx::array> tmi_at;
  std::optional<mx::array> tmi_bt;
  std::optional<mx::array> tmi_yt;
  std::optional<mx::array> tmi_ln_stats;

  void Clear() {
    pair_in.reset();
    pair_after_tmo.reset();
    pair_after_tmi.reset();
    pair_after_tas.reset();
    pair_after_tae.reset();
    ta_start_out.reset();
    ta_start_lse.reset();
    ta_end_out.reset();
    ta_end_lse.reset();
    pt_relu_mask_u32.reset();
    tmo_at.reset();
    tmo_bt.reset();
    tmo_yt.reset();
    tmo_ln_stats.reset();
    tmi_at.reset();
    tmi_bt.reset();
    tmi_yt.reset();
    tmi_ln_stats.reset();
  }
};

struct TemplateTapeEntry {
  uint64_t tape_id = 0;
  uint64_t epoch = 0;
  int num_blocks = 0;
  int T = 1;
  int N = 0;
  bool apply_out_ln = false;
  bool consume_once = true;
  size_t approx_bytes = 0;
  std::vector<TemplateBlockTape> blocks;
  std::optional<mx::array> pre_out_ln;
  std::optional<mx::array> out_ln_stats;
  std::optional<mx::array> tm0_ln_stats;
};

size_t ComputeTemplateTapeBytes(const TemplateTapeEntry& entry) {
  size_t total = 0;
  auto add = [&total](const std::optional<mx::array>& arr) {
    if (arr.has_value()) total += arr->nbytes();
  };
  for (const auto& b : entry.blocks) {
    add(b.pair_in);
    add(b.pair_after_tmo);
    add(b.pair_after_tmi);
    add(b.pair_after_tas);
    add(b.pair_after_tae);
    add(b.ta_start_out);
    add(b.ta_start_lse);
    add(b.ta_end_out);
    add(b.ta_end_lse);
    add(b.pt_relu_mask_u32);
    add(b.tmo_at);
    add(b.tmo_bt);
    add(b.tmo_yt);
    add(b.tmo_ln_stats);
    add(b.tmi_at);
    add(b.tmi_bt);
    add(b.tmi_yt);
    add(b.tmi_ln_stats);
  }
  add(entry.pre_out_ln);
  add(entry.out_ln_stats);
  add(entry.tm0_ln_stats);
  return total;
}

class TemplateTapeStore {
 public:
  // Bounded LRU across all saved 2-block Cz=64 tapes. Entries are stored as
  // immutable-after-eval std::shared_ptr<TemplateTapeEntry> and never mutated
  // on eviction, release, or backward read, so concurrent/repeated VJP calls
  // remain exception-safe and race-free.
  static constexpr size_t kMaxLiveEntries = 4;
  static constexpr size_t kMaxLiveBytes = 256ULL * 1024ULL * 1024ULL;

  std::pair<uint64_t, uint64_t> Register(TemplateTapeEntry&& entry) {
    std::lock_guard<std::mutex> lock(mu_);
    const uint64_t id = next_id_.fetch_add(1, std::memory_order_relaxed);
    const uint64_t epoch = next_epoch_.fetch_add(1, std::memory_order_relaxed);
    entry.tape_id = id;
    entry.epoch = epoch;
    const size_t entry_bytes = entry.approx_bytes;
    auto sp = std::make_shared<TemplateTapeEntry>(std::move(entry));
    entries_[id] = std::move(sp);
    lru_.push_back(id);
    total_live_bytes_ += entry_bytes;
    while (lru_.size() > kMaxLiveEntries ||
           (lru_.size() > 1 && total_live_bytes_ > kMaxLiveBytes)) {
      const uint64_t victim = lru_.front();
      lru_.pop_front();
      auto vit = entries_.find(victim);
      if (vit != entries_.end()) {
        const size_t vb = vit->second->approx_bytes;
        total_live_bytes_ = (vb <= total_live_bytes_) ? (total_live_bytes_ - vb) : 0;
        entries_.erase(vit);
      }
    }
    return {id, epoch};
  }

  std::shared_ptr<TemplateTapeEntry> Acquire(uint64_t id, uint64_t epoch) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = entries_.find(id);
    if (it == entries_.end() || it->second->epoch != epoch) {
      return nullptr;
    }
    auto qit = std::find(lru_.begin(), lru_.end(), id);
    if (qit != lru_.end()) {
      lru_.erase(qit);
      lru_.push_back(id);
    }
    // Copy shared_ptr under mutex before releasing lock; do not erase on read
    // so repeated VJP pullback invocations reuse the same tape entry.
    return it->second;
  }

  void Release(uint64_t id, uint64_t epoch) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = entries_.find(id);
    if (it == entries_.end() || it->second->epoch != epoch) return;
    const size_t eb = it->second->approx_bytes;
    total_live_bytes_ = (eb <= total_live_bytes_) ? (total_live_bytes_ - eb) : 0;
    entries_.erase(it);
    auto qit = std::find(lru_.begin(), lru_.end(), id);
    if (qit != lru_.end()) lru_.erase(qit);
  }

  void Clear() {
    std::lock_guard<std::mutex> lock(mu_);
    entries_.clear();
    lru_.clear();
    total_live_bytes_ = 0;
  }

 private:
  std::mutex mu_;
  std::atomic<uint64_t> next_id_{1};
  std::atomic<uint64_t> next_epoch_{1};
  size_t total_live_bytes_ = 0;
  std::unordered_map<uint64_t, std::shared_ptr<TemplateTapeEntry>> entries_;
  std::deque<uint64_t> lru_;
};

TemplateTapeStore& GlobalTemplateTapeStore() {
  static TemplateTapeStore* store = new TemplateTapeStore();
  return *store;
}

bool ShouldSaveTriMulTape(int T, int N) {
  const char* env = std::getenv("METALJAX_TMPL_STACK_SAVE_TM");
  if (env && *env) return std::strcmp(env, "0") != 0;
  // Save TriMul (At, Bt, Yt, ln_stats) to avoid cubic recompute in bwd for
  // typical template shapes without pinning ~290-356 MiB on (T=1, N=464/480)
  // or ~1.4 GiB on (T=1, N=640).
  // M9-4 proof-or-kill (standalone TPS, 12 reps, dx_norm bit-exact):
  //   T=4,N=192 (147k): -1.61 ms (25.79 vs 27.40 ms), +1.3 MiB  -> KEEP
  //   T=1,N=464 (215k): -0.96 ms (55.87 vs 56.83 ms), +266 MiB  -> KILL
  //   T=1,N=480 (230k): -1.89 ms (55.33 vs 57.22 ms), +291 MiB  -> KILL
  //                     (E2E medium_457_drop: +356 MiB peak, +21.9 ms jitter)
  if (T <= 0 || N <= 0) return false;
  const uint64_t n_u = static_cast<uint64_t>(N);
  if (n_u > 400ULL) return false;
  const uint64_t nn = n_u * n_u;
  if (static_cast<uint64_t>(T) > 160000ULL / nn) return false;
  // Opt-out restores unconditional legacy <= 160k check.
  if (!M9CompactTplBudgetEnvEnabled()) return true;

  // Under OS memory pressure (>= WARNING) or critical headroom (< 2 GiB),
  // shed even <= 160k TriMul tapes cleanly to protect 16 GiB / pressured Macs.
  constexpr uint64_t kMinTinyHeadroomBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
  constexpr int kPressureWarning = 2;

  const MemSample ms =
      g_gov.on ? governor_sample(/*force=*/false) : read_machine();
  if (ms.pressure >= kPressureWarning || ms.footprint < 0 || ms.claimed < 0) {
    return false;
  }
  const uint64_t cur_foot = static_cast<uint64_t>(ms.footprint);
  const int64_t total_raw = (ms.total > 0) ? ms.total : machine_memory();
  if (total_raw <= 0) return false;
  const uint64_t total_ram = static_cast<uint64_t>(total_raw);
  const uint64_t claimed = static_cast<uint64_t>(ms.claimed);
  const uint64_t other_claimed =
      (claimed > cur_foot) ? (claimed - cur_foot) : 0ULL;
  uint64_t budget_avail =
      (total_ram > other_claimed) ? (total_ram - other_claimed) : 0ULL;

  if (g_gov.on) {
    if (g_gov.sys_ceiling > 0) {
      const uint64_t sys_ceil = static_cast<uint64_t>(g_gov.sys_ceiling);
      const uint64_t sys_avail =
          (sys_ceil > other_claimed) ? (sys_ceil - other_claimed) : 0ULL;
      budget_avail = std::min(budget_avail, sys_avail);
    }
    const int64_t cur_gov_b = CurrentGovBudget();
    if (cur_gov_b > 0) {
      budget_avail = std::min(budget_avail, static_cast<uint64_t>(cur_gov_b));
    }
    if (g_gov.budget > 0) {
      budget_avail = std::min(budget_avail, static_cast<uint64_t>(g_gov.budget));
    }
  }
  const uint64_t headroom =
      (budget_avail > cur_foot) ? (budget_avail - cur_foot) : 0ULL;
  return headroom >= kMinTinyHeadroomBytes;
}

void ValidateCommonInputs(const std::vector<mx::array>& inputs,
                          const TemplateStackAttrs& attrs,
                          const char* who,
                          bool is_bwd,
                          int* out_T,
                          int* out_N,
                          bool* out_batched,
                          int* out_Tm,
                          bool* out_rng_batched,
                          mx::Dtype* out_dt) {
  const size_t need = is_bwd ? 7u : 6u;
  if (inputs.size() != need) {
    throw std::invalid_argument(std::string(who) + ": expected " +
                                std::to_string(need) + " inputs");
  }
  if (attrs.c_t != kTmplCt || attrs.num_heads != kTmplHtri ||
      attrs.head_dim != kTmplDtri || attrs.num_blocks <= 0) {
    throw std::invalid_argument(
        std::string(who) + ": requires c_t=64, num_heads=4, head_dim=16, num_blocks>=1");
  }
  const mx::array& act = inputs[0];
  const mx::array& mask = inputs[1];
  const mx::array& bf16_slab = inputs[2];
  const mx::array& f32_slab = inputs[3];
  const mx::array& rng = inputs[4];
  const bool batched = (act.ndim() == 4);
  if (!batched && act.ndim() != 3) {
    throw std::invalid_argument(std::string(who) + ": act must be 3D or 4D");
  }
  const int lead = batched ? 1 : 0;
  const int T = batched ? act.shape(0) : 1;
  const int N = act.shape(lead + 0);
  if (act.shape(lead + 1) != N || act.shape(lead + 2) != kTmplCt) {
    throw std::invalid_argument(
        std::string(who) + ": act must be [N,N,64] or [T,N,N,64]");
  }
  int Tm = 1;
  if (mask.ndim() == 2 && mask.shape(0) == N && mask.shape(1) == N) {
    Tm = 1;
  } else if (mask.ndim() == 3 &&
             (mask.shape(0) == 1 || mask.shape(0) == T) &&
             mask.shape(1) == N && mask.shape(2) == N) {
    Tm = mask.shape(0);
  } else {
    throw std::invalid_argument(std::string(who) + ": invalid pair_mask shape");
  }
  if (bf16_slab.dtype() != mx::bfloat16 || f32_slab.dtype() != mx::float32 ||
      rng.dtype() != mx::uint32) {
    throw std::invalid_argument(std::string(who) + ": slab/rng dtype mismatch");
  }
  const bool apply_out_ln = (attrs.flags & kTmplFlagApplyOutLn) != 0;
  const size_t need_bf16 = static_cast<size_t>(attrs.num_blocks * kTmplBf16Off.stride);
  const size_t need_f32 = static_cast<size_t>(attrs.num_blocks * kTmplF32Off.stride) +
                          (apply_out_ln ? static_cast<size_t>(2 * kTmplCt) : 0u);
  if (bf16_slab.size() < need_bf16 || f32_slab.size() < need_f32) {
    throw std::invalid_argument(std::string(who) + ": weight slab too small");
  }
  const bool rng_4d = (rng.ndim() == 4);
  if ((!rng_4d && rng.ndim() != 3) ||
      rng.shape(rng_4d ? 1 : 0) < attrs.num_blocks ||
      rng.shape(rng_4d ? 2 : 1) != static_cast<int>(kTmplRngSplitCount) ||
      rng.shape(rng_4d ? 3 : 2) != 2 ||
      (rng_4d && rng.shape(0) != 1 && rng.shape(0) != T)) {
    throw std::invalid_argument(
        std::string(who) + ": rng_keys must be [B,20,2] or [T,B,20,2]");
  }
  *out_T = T;
  *out_N = N;
  *out_batched = batched;
  *out_Tm = Tm;
  *out_rng_batched = (batched && rng_4d && rng.shape(0) > 1);
  *out_dt = act.dtype();
}

mx::array SliceRngBlock(const mx::array& rng_keys, int64_t b, bool rng_4d) {
  if (rng_4d) {
    const int rt = rng_keys.shape(0);
    return mx::contiguous(mx::reshape(
        mx::slice(rng_keys, {0, static_cast<mx::ShapeElem>(b), 0, 0},
                  {rt, static_cast<mx::ShapeElem>(b + 1),
                   static_cast<mx::ShapeElem>(kTmplRngSplitCount), 2}),
        {rt, static_cast<int>(kTmplRngSplitCount), 2}));
  }
  return mx::contiguous(mx::reshape(
      mx::slice(rng_keys, {static_cast<mx::ShapeElem>(b), 0, 0},
                {static_cast<mx::ShapeElem>(b + 1),
                 static_cast<mx::ShapeElem>(kTmplRngSplitCount), 2}),
      {static_cast<int>(kTmplRngSplitCount), 2}));
}

mx::array MakeTokenArray(uint64_t id, uint64_t epoch) {
  uint64_t vals[2] = {id, epoch};
  return mx::array(vals, {2}, mx::uint64);
}

std::pair<uint64_t, uint64_t> ReadTokenArray(const mx::array& tok) {
  mx::array c = mx::contiguous(tok);
  c.eval();
  if (c.dtype() != mx::uint64 || c.size() != 2) {
    throw std::invalid_argument(
        "TemplatePairStackBackward: tape_token must be uint64[2]");
  }
  const uint64_t* ptr = c.data<uint64_t>();
  return {ptr[0], ptr[1]};
}

int ParseTpsAppleGpuGen(const std::string& arch) {
  auto pos = arch.find("_g");
  if (pos == std::string::npos) return 0;
  size_t i = pos + 2;
  int gen = 0;
  while (i < arch.size() && std::isdigit(static_cast<unsigned char>(arch[i]))) {
    gen = gen * 10 + (arch[i] - '0');
    ++i;
  }
  return gen;
}

bool TpsDeviceSupportsBfloat16() {
  int gen = 0;
  try {
    const auto& info = mx::device_info(mx::Device::gpu);
    auto it = info.find("architecture");
    if (it != info.end()) {
      if (const auto* arch = std::get_if<std::string>(&it->second)) {
        gen = ParseTpsAppleGpuGen(*arch);
      }
    }
  } catch (...) {
    return false;
  }
  if (const char* override_arch = std::getenv("MLX_METAL_GPU_ARCH")) {
    if (override_arch[0] != '\0') {
      const int ogen = ParseTpsAppleGpuGen(override_arch);
      if (ogen > 0) gen = std::min(gen, ogen);
    }
  }
  // Apple9+ (M3 g15, M4 g16, M5 g17+) supports native hardware BF16 ops.
  const bool hw_supports_bf16 = (gen >= 15);
  if (const char* dt = std::getenv("METALJAX_SIMDGROUP_FLASH_DTYPE")) {
    std::string v(dt);
    for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (v == "fp16" || v == "half") return false;
  }
  return hw_supports_bf16;
}

// ============================================================================
// Wave M11-2: Lossless C=64 / H=4 / D=16 Metal 4 MPP Kernels (relaxed=false)
// ============================================================================

inline bool M11Tmpl64EnvEnabled() {
  return M9EnvDefaultOn("METALJAX_M11_TMPL64");
}
inline bool M11Tmpl64BwdPrepEnvEnabled(int64_t T, int64_t N) {
  if (!M11Tmpl64EnvEnabled()) return false;
  if (const char* v = std::getenv("METALJAX_M11_TMPL64_BWD_PREP"); v && *v) {
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
           std::strcmp(v, "FALSE") != 0;
  }
  // Keep 11-buffer M11BwdScratch enabled for small/medium shapes (T=4 N=184,
  // T=1 N<=480) where it wins cleanly without crossing the M5 Max 60 GiB
  // wired-RAM cliff or pressuring 16-48 GiB Macs at N>=624.
  if (T <= 0 || N <= 0 || N > 548) return false;
  return (N * N) <= (300000LL / T);
}
inline bool M11Tmpl64PostEnvEnabled() {
  return M11Tmpl64EnvEnabled() && M9EnvDefaultOn("METALJAX_M11_TMPL64_POST");
}
inline bool M11Tmpl64ConcEnvEnabled() {
  return M9EnvDefaultOn("METALJAX_M11_TMPL64_CONC");
}
inline int M11Tmpl64DbSlabs(int nbg, int T, int H, int N, int N_pad) {
  constexpr long kMaxBytes = 384L * 1024L * 1024L;
  const long one_slab = long(T) * long(H) * long(N) * long(N_pad) * 4L;
  if (one_slab <= 0 || one_slab > kMaxBytes) return 0;
  const int max_slabs = static_cast<int>(kMaxBytes / one_slab);
  if (const char* s = std::getenv("METALJAX_M11_TMPL64_SLABS"); s && *s) {
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (end != s && v > 0) {
      return std::clamp(static_cast<int>(v), 1, std::min(max_slabs, std::max(1, nbg)));
    }
  }
  // 8 slabs give 928-1600 TGs (23-40 waves on 40-core M5 Max) while halving
  // dBslab footprint (81.9 MiB at N=800 vs 163.8 MiB for S=16).
  return std::clamp(std::min(8, max_slabs), 1, std::max(1, nbg));
}

constexpr char kM11TpsMslLibName[] = "m11_2_tmpl64_mpp_v1";

const std::string kM11TpsMslSrc = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

using bf16 = bfloat;
using bf16x2 = vec<bf16, 2>;
using bf16x4 = vec<bf16, 4>;
using frag_f32 = vec<float, 8>;
using frag_bf16 = vec<bf16, 8>;

constant float kM11Log2E = 1.4426950408889634f;
constant float kM11LogitLo = -1.0e8f;
constant float kM11LogitHi =  1.0e8f;

inline float2 m11_bf2_to_f2(bf16x2 v) { return float2(float(v[0]), float(v[1])); }
inline bf16x2 m11_f2_to_bf2(float2 v) { return bf16x2(bf16(v[0]), bf16(v[1])); }
inline float2 m11_round_bf2(float2 v) { return m11_bf2_to_f2(m11_f2_to_bf2(v)); }
inline float4 m11_bf4_to_f4(bf16x4 v) {
  return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}
inline bf16x4 m11_f4_to_bf4(float4 v) {
  return bf16x4(bf16(v[0]), bf16(v[1]), bf16(v[2]), bf16(v[3]));
}

// High-accuracy sigmoid using metal::precise::exp + fma (zero fast::exp*).
inline float m11_sigmoid(float z) {
  const float e = metal::precise::exp(-fabs(z));
  const float d = 1.0f + e;
  const float r = 1.0f / d;
  const float q = e * r;
  return (z >= 0.0f) ? r : fma(fma(-q, d, e), r, q);
}

// Exact JAX 0.11.2 Threefry2x32-20.
inline uint m11_rotl32(uint x, uint d) { return (x << d) | (x >> (32u - d)); }
inline void m11_tf_round(thread uint& x0, thread uint& x1, uint rot) {
  x0 += x1;
  x1 = m11_rotl32(x1, rot) ^ x0;
}
inline uint m11_threefry2x32_20_xor(uint k0, uint k1, uint c_hi, uint c_lo) {
  const uint ks2 = k0 ^ k1 ^ 0x1BD11BDAu;
  uint a = c_hi + k0;
  uint b = c_lo + k1;
  m11_tf_round(a, b, 13u); m11_tf_round(a, b, 15u); m11_tf_round(a, b, 26u); m11_tf_round(a, b, 6u);
  a += k1; b += ks2 + 1u;
  m11_tf_round(a, b, 17u); m11_tf_round(a, b, 29u); m11_tf_round(a, b, 16u); m11_tf_round(a, b, 24u);
  a += ks2; b += k0 + 2u;
  m11_tf_round(a, b, 13u); m11_tf_round(a, b, 15u); m11_tf_round(a, b, 26u); m11_tf_round(a, b, 6u);
  a += k0; b += k1 + 3u;
  m11_tf_round(a, b, 17u); m11_tf_round(a, b, 29u); m11_tf_round(a, b, 16u); m11_tf_round(a, b, 24u);
  a += k1; b += ks2 + 4u;
  m11_tf_round(a, b, 13u); m11_tf_round(a, b, 15u); m11_tf_round(a, b, 26u); m11_tf_round(a, b, 6u);
  a += ks2; b += k0 + 5u;
  return a ^ b;
}
inline float m11_drop_scale_1(uint k0, uint k1, ulong ctr, float keep_rate, float inv_keep) {
  const uint word = m11_threefry2x32_20_xor(k0, k1, uint(ctr >> 32), uint(ctr));
  const float u = as_type<float>((word >> 9u) | 0x3f800000u) - 1.0f;
  return (u < keep_rate) ? inv_keep : 0.0f;
}
inline float2 m11_drop_scale_2(uint k0, uint k1, ulong ctr_base, float keep_rate, float inv_keep) {
  return float2(
      m11_drop_scale_1(k0, k1, ctr_base + 0ul, keep_rate, inv_keep),
      m11_drop_scale_1(k0, k1, ctr_base + 1ul, keep_rate, inv_keep));
}

inline float2 m11_ln_fwd_64(float2 pv, float2 ln_s, float2 ln_o, float eps) {
  const float mean = simd_sum(pv[0] + pv[1]) * (1.0f / 64.0f);
  const float2 d = pv - mean;
  const float rstd = rsqrt(simd_sum(d[0] * d[0] + d[1] * d[1]) * (1.0f / 64.0f) + eps);
  return m11_round_bf2((d * rstd) * ln_s + ln_o);
}

inline float2 m11_ln_bwd_dx_64(float2 pv, float2 d_ln_tot, float2 ln_s, float eps) {
  const float mean = simd_sum(pv[0] + pv[1]) * (1.0f / 64.0f);
  const float2 d = pv - mean;
  const float rstd = rsqrt(simd_sum(d[0] * d[0] + d[1] * d[1]) * (1.0f / 64.0f) + eps);
  const float2 xhat = d * rstd;
  const float2 gs = d_ln_tot * ln_s;
  const float c1 = simd_sum(gs[0] + gs[1]) * (1.0f / 64.0f);
  const float c2 = simd_sum(gs[0] * xhat[0] + gs[1] * xhat[1]) * (1.0f / 64.0f);
  return rstd * (gs - c1 - xhat * c2);
}

inline float2 m11_proj4_bwd(const device bf16* d_bias, const device bf16* feat_2d_w,
                            ulong t, ulong M, ulong b_pos, uint col) {
  const float4 db = float4(
      float(d_bias[(t * 4ul + 0ul) * M + b_pos]),
      float(d_bias[(t * 4ul + 1ul) * M + b_pos]),
      float(d_bias[(t * 4ul + 2ul) * M + b_pos]),
      float(d_bias[(t * 4ul + 3ul) * M + b_pos]));
  const device bf16* wp = feat_2d_w + ulong(col) * 4ul;
  return float2(
      dot(db, m11_bf4_to_f4(*(const device bf16x4*)(wp + 0))),
      dot(db, m11_bf4_to_f4(*(const device bf16x4*)(wp + 4))));
}

inline short2 m11_nax_coord(ushort lane) {
  short qid = lane >> 2;
  short fm = ((qid & 4) | ((lane >> 1) & 3));
  short fn = ((qid & 2) | (lane & 1)) * 4;
  return short2(fn, fm);
}

inline void m11_load_frag_vec(thread frag_bf16& dst, const device bf16* src,
                              int row_off, int col_off, int ld, short2 sc) {
  const bf16x4 v0 = *(const device bf16x4*)(src + long(row_off + sc.y) * ld + col_off + sc.x);
  const bf16x4 v1 = *(const device bf16x4*)(src + long(row_off + sc.y + 8) * ld + col_off + sc.x);
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

inline void m11_load_frag_rows(thread frag_bf16& dst, const device bf16* src,
                               int row_off, int col_off, int max_rows, int ld, short2 sc) {
  int r0 = row_off + sc.y, r1 = r0 + 8;
  bf16x4 v0 = (r0 < max_rows) ? *(const device bf16x4*)(src + long(r0) * ld + col_off + sc.x) : bf16x4(bf16(0.0f));
  bf16x4 v1 = (r1 < max_rows) ? *(const device bf16x4*)(src + long(r1) * ld + col_off + sc.x) : bf16x4(bf16(0.0f));
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

inline void m11_load_frag_tg(thread frag_bf16& dst, const threadgroup bf16* src,
                             int row_off, int col_off, int ld, short2 sc) {
  const bf16x4 v0 = *(const threadgroup bf16x4*)(src + (row_off + sc.y) * ld + col_off + sc.x);
  const bf16x4 v1 = *(const threadgroup bf16x4*)(src + (row_off + sc.y + 8) * ld + col_off + sc.x);
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

inline void m11_store_frag_rows(const thread frag_f32& src, device bf16* dst,
                                int row_off, int col_off, int max_rows, int ld, short2 sc) {
  int r0 = row_off + sc.y, r1 = r0 + 8;
  if (r0 < max_rows) {
    *(device bf16x4*)(dst + long(r0) * ld + col_off + sc.x) =
        bf16x4(bf16(src[0]), bf16(src[1]), bf16(src[2]), bf16(src[3]));
  }
  if (r1 < max_rows) {
    *(device bf16x4*)(dst + long(r1) * ld + col_off + sc.x) =
        bf16x4(bf16(src[4]), bf16(src[5]), bf16(src[6]), bf16(src[7]));
  }
}

inline void m11_store_frag_tg(const thread frag_f32& src, threadgroup bf16* dst,
                              int row_off, int col_off, int ld, short2 sc) {
  *(threadgroup bf16x4*)(dst + (row_off + sc.y) * ld + col_off + sc.x) =
      bf16x4(bf16(src[0]), bf16(src[1]), bf16(src[2]), bf16(src[3]));
  *(threadgroup bf16x4*)(dst + (row_off + sc.y + 8) * ld + col_off + sc.x) =
      bf16x4(bf16(src[4]), bf16(src[5]), bf16(src[6]), bf16(src[7]));
}

// Lossless BF16xBF16 -> FP32 MPP matmul2d (relaxed_precision = false).
template <bool trans_b>
inline void m11_mma_16x32x16(
    thread frag_f32& c0, thread frag_f32& c1,
    const thread frag_bf16& a,
    const thread frag_bf16& b0, const thread frag_bf16& b1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, trans_b, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<bf16, bf16, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<bf16, bf16, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
  for (short i = 0; i < 8; ++i) ct_a[i] = a[i];
  for (short i = 0; i < 8; ++i) { ct_b[i] = b0[i]; ct_b[8 + i] = b1[i]; }
  for (short i = 0; i < 8; ++i) { ct_c[i] = c0[i]; ct_c[8 + i] = c1[i]; }
  op.run(ct_a, ct_b, ct_c);
  for (short i = 0; i < 8; ++i) { c0[i] = ct_c[i]; c1[i] = ct_c[8 + i]; }
}

template <bool trans_b>
inline void m11_mma_16x16x32(
    thread frag_f32& c0,
    const thread frag_bf16& a0, const thread frag_bf16& a1,
    const thread frag_bf16& b0, const thread frag_bf16& b1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 16, 32, false, trans_b, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<bf16, bf16, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<bf16, bf16, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
  for (short i = 0; i < 8; ++i) { ct_a[i] = a0[i]; ct_a[8 + i] = a1[i]; }
  for (short i = 0; i < 8; ++i) { ct_b[i] = b0[i]; ct_b[8 + i] = b1[i]; }
  for (short i = 0; i < 8; ++i) ct_c[i] = c0[i];
  op.run(ct_a, ct_b, ct_c);
  for (short i = 0; i < 8; ++i) c0[i] = ct_c[i];
}

struct M11TaBwdParams {
  int32_t T;
  int32_t N;
  int32_t N_pad;
  int32_t S;
  int32_t mask_batched;
  int32_t mask_aligned4;
  float eps;
  int32_t _pad;
  uint64_t off_ln_s;
  uint64_t off_ln_o;
  uint64_t off_feat_2d_w;
  uint64_t off_w_qkvg;
  uint64_t off_gb;
};

template <bool TRANSPOSE_IN>
inline void m11_d16_ln_proj4_qkvfg_prep_impl(
    const device bf16* pair_src,
    const device bf16* d_attn,
    const device bf16* y_gated,
    const device float* lse,
    const device bf16* bf16_slab,
    const device float* f32_slab,
    device bf16* Q_hm,
    device bf16* K_hm,
    device bf16* V_hm,
    device bf16* G_attn_hm,
    device float2* LDrow,
    device bf16* d_normed_g,
    device bf16* bias_out,
    device bf16* bias_t_out,
    constant M11TaBwdParams& p,
    uint3 tgid,
    ushort sg,
    ushort lane,
    threadgroup bf16* ln_smem,
    threadgroup bf16* bias_t_smem)
{
  const int N = p.N, Np = p.N_pad;
  const long Nl = long(N), Npl = long(Np), M = Nl * Nl;
  const int q0 = int(tgid.x) * 16;
  const int b0 = int(tgid.y) * 8;
  const long t = long(tgid.z);
  const uint col = uint(lane) * 2u;
  const float2 ln_s = *(const device float2*)(f32_slab + p.off_ln_s + col);
  const float2 ln_o = *(const device float2*)(f32_slab + p.off_ln_o + col);

  if (TRANSPOSE_IN) {
    for (int p_i = 0; p_i < 2; ++p_i) {
      const int lq = p_i * 8 + int(sg);
      const int q = q0 + lq;
      if (q < N) {
        for (int lb = 0; lb < 8; ++lb) {
          const int b = b0 + lb;
          bf16x2 v = bf16x2(bf16(0.0f));
          if (b < N) {
            const ulong off = (t * M + ulong(q) * ulong(N) + ulong(b)) * 64ul + ulong(col);
            const float2 pv = m11_bf2_to_f2(*(const device bf16x2*)(pair_src + off));
            v = m11_f2_to_bf2(m11_ln_fwd_64(pv, ln_s, ln_o, p.eps));
          }
          *(threadgroup bf16x2*)(ln_smem + (lb * 16 + lq) * 64 + col) = v;
        }
      } else {
        for (int lb = 0; lb < 8; ++lb) {
          *(threadgroup bf16x2*)(ln_smem + (lb * 16 + lq) * 64 + col) = bf16x2(bf16(0.0f));
        }
      }
    }
  } else {
    const int lb = int(sg);
    const int b = b0 + lb;
    if (b < N) {
      for (int lq = 0; lq < 16; ++lq) {
        const int q = q0 + lq;
        bf16x2 v = bf16x2(bf16(0.0f));
        if (q < N) {
          const ulong off = (t * M + ulong(b) * ulong(N) + ulong(q)) * 64ul + ulong(col);
          const float2 pv = m11_bf2_to_f2(*(const device bf16x2*)(pair_src + off));
          v = m11_f2_to_bf2(m11_ln_fwd_64(pv, ln_s, ln_o, p.eps));
        }
        *(threadgroup bf16x2*)(ln_smem + (lb * 16 + lq) * 64 + col) = v;
      }
    } else {
      for (int lq = 0; lq < 16; ++lq) {
        *(threadgroup bf16x2*)(ln_smem + (lb * 16 + lq) * 64 + col) = bf16x2(bf16(0.0f));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int lb = int(sg);
  const int b = b0 + lb;
  const bool b_in = (b < N);
  const short2 sc = m11_nax_coord(lane);
  threadgroup bf16* my_smem = ln_smem + lb * 16 * 64;
  const device bf16* fw = bf16_slab + p.off_feat_2d_w;
  const device bf16* wqkvg = bf16_slab + p.off_w_qkvg;
  const device bf16* gb = bf16_slab + p.off_gb;

  {
    frag_bf16 xa0, xa1, w0, w1;
    frag_f32 bacc = frag_f32(0.0f);
    for (int k0 = 0; k0 < 64; k0 += 32) {
      m11_load_frag_tg(xa0, my_smem, 0, k0, 64, sc);
      m11_load_frag_tg(xa1, my_smem, 0, k0 + 16, 64, sc);
      for (short i = 0; i < 2; ++i) {
        int r0 = k0 + sc.y + i * 8;
        int r1 = k0 + 16 + sc.y + i * 8;
        bf16x4 fw0 = (sc.x == 0) ? *(const device bf16x4*)(fw + r0 * 4) : bf16x4(bf16(0.0f));
        bf16x4 fw1 = (sc.x == 0) ? *(const device bf16x4*)(fw + r1 * 4) : bf16x4(bf16(0.0f));
        for (short j = 0; j < 4; ++j) {
          w0[i * 4 + j] = fw0[j];
          w1[i * 4 + j] = fw1[j];
        }
      }
      m11_mma_16x16x32<false>(bacc, xa0, xa1, w0, w1);
    }
    if (sc.x == 0) {
      const int lq0 = sc.y, lq1 = sc.y + 8;
      for (short h = 0; h < 4; ++h) {
        const bf16 v0 = b_in && (q0 + lq0 < N) ? bf16(bacc[h]) : bf16(0.0f);
        const bf16 v1 = b_in && (q0 + lq1 < N) ? bf16(bacc[4 + h]) : bf16(0.0f);
        bias_t_smem[(h * 16 + lq0) * 8 + lb] = v0;
        bias_t_smem[(h * 16 + lq1) * 8 + lb] = v1;
        if (b_in) {
          device bf16* bp = bias_out + (t * 4L + long(h)) * Nl * Npl + long(b) * Npl;
          if (q0 + lq0 < Np) bp[q0 + lq0] = v0;
          if (q0 + lq1 < Np) bp[q0 + lq1] = v1;
        }
      }
    }
  }

  if (b_in) {
    const bool q_full = (q0 + 16 <= N);
    const long hm_stride = Nl * 16L;
    const long hm_b_off = long(b) * hm_stride;
    const long tb = t * Nl + long(b);
    const long pair_base = tb * Nl * 64L;
    const device bf16* Gop = d_attn + pair_base;
    const device bf16* Ygp = y_gated + pair_base;
    device bf16* dXp = d_normed_g + pair_base;

    frag_bf16 xa0, xa1, xa2, xa3;
    m11_load_frag_tg(xa0, my_smem, 0, 0, 64, sc);
    m11_load_frag_tg(xa1, my_smem, 0, 16, 64, sc);
    m11_load_frag_tg(xa2, my_smem, 0, 32, 64, sc);
    m11_load_frag_tg(xa3, my_smem, 0, 48, 64, sc);

    for (int part = 0; part < 3; ++part) {
      device bf16* dst_base = (part == 0) ? Q_hm : ((part == 1) ? K_hm : V_hm);
      const int wcol0 = part * 64;
      for (int h2 = 0; h2 < 2; ++h2) {
        const int hcol = wcol0 + h2 * 32;
        frag_f32 c0 = frag_f32(0.0f), c1 = frag_f32(0.0f);
        for (int k = 0; k < 4; ++k) {
          const frag_bf16 xa = (k == 0) ? xa0 : ((k == 1) ? xa1 : ((k == 2) ? xa2 : xa3));
          frag_bf16 w0, w1;
          m11_load_frag_vec(w0, wqkvg, k * 16, hcol, 256, sc);
          m11_load_frag_vec(w1, wqkvg, k * 16, hcol + 16, 256, sc);
          m11_mma_16x32x16<false>(c0, c1, xa, w0, w1);
        }
        const int ha = h2 * 2, hb = h2 * 2 + 1;
        device bf16* dst_a = dst_base + (t * 4L + long(ha)) * Nl * hm_stride + hm_b_off;
        device bf16* dst_b = dst_base + (t * 4L + long(hb)) * Nl * hm_stride + hm_b_off;
        m11_store_frag_rows(c0, dst_a, q0, 0, N, 16, sc);
        m11_store_frag_rows(c1, dst_b, q0, 0, N, 16, sc);
      }
    }

    const int r0 = q0 + sc.y, r1 = r0 + 8;
    const bool r0ok = (r0 < N), r1ok = (r1 < N);
    for (int h2 = 0; h2 < 2; ++h2) {
      const int hcol = 192 + h2 * 32;
      frag_f32 gf0 = frag_f32(0.0f), gf1 = frag_f32(0.0f);
      for (int k = 0; k < 4; ++k) {
        const frag_bf16 xa = (k == 0) ? xa0 : ((k == 1) ? xa1 : ((k == 2) ? xa2 : xa3));
        frag_bf16 w0, w1;
        m11_load_frag_vec(w0, wqkvg, k * 16, hcol, 256, sc);
        m11_load_frag_vec(w1, wqkvg, k * 16, hcol + 16, 256, sc);
        m11_mma_16x32x16<false>(gf0, gf1, xa, w0, w1);
      }
      for (int hs = 0; hs < 2; ++hs) {
        const int h = h2 * 2 + hs;
        const int hc = h * 16;
        const frag_f32 gf = (hs == 0) ? gf0 : gf1;
        frag_bf16 go, yg;
        if (q_full) {
          m11_load_frag_vec(go, Gop, q0, hc, 64, sc);
          m11_load_frag_vec(yg, Ygp, q0, hc, 64, sc);
        } else {
          m11_load_frag_rows(go, Gop, q0, hc, N, 64, sc);
          m11_load_frag_rows(yg, Ygp, q0, hc, N, 64, sc);
        }
        const bf16x4 gbv = *(const device bf16x4*)(gb + hc + sc.x);
        frag_f32 ga, dgp;
        float dr[2] = {0.0f, 0.0f};
        for (short i = 0; i < 2; ++i) {
          float s = 0.0f;
          for (short j = 0; j < 4; ++j) {
            const short idx = i * 4 + j;
            const float gof = float(go[idx]), ygf = float(yg[idx]);
            const float xv = float(bf16(gf[idx])) + float(gbv[j]);
            const float sv = m11_sigmoid(xv);
            const float pv = gof * ygf;
            s += pv;
            ga[idx] = gof * sv;
            dgp[idx] = pv * (1.0f - sv);
          }
          s += simd_shuffle_xor(s, ushort(1));
          s += simd_shuffle_xor(s, ushort(8));
          dr[i] = s;
        }
        device bf16* dst_g = G_attn_hm + (t * 4L + long(h)) * Nl * hm_stride + hm_b_off;
        m11_store_frag_rows(ga, dst_g, q0, 0, N, 16, sc);
        m11_store_frag_tg(dgp, my_smem, 0, hc, 64, sc);
        if (sc.x == 0) {
          const long lse_base = (tb * 4L + long(h)) * Nl;
          const long ld_base = (t * 4L + long(h)) * Nl * Nl + long(b) * Nl;
          const device float* Lp = lse + lse_base * 2L;
          if (r0ok) {
            const float2 lv = *(const device float2*)(Lp + 2L * r0);
            const float lme = (lv.y > 0.0f)
                ? ((fabs(lv.x) <= 4096.0f) ? fma(lv.x, kM11Log2E, -log2(lv.y)) : NAN)
                : INFINITY;
            LDrow[ld_base + long(r0)] = float2(lme, dr[0]);
          }
          if (r1ok) {
            const float2 lv = *(const device float2*)(Lp + 2L * r1);
            const float lme = (lv.y > 0.0f)
                ? ((fabs(lv.x) <= 4096.0f) ? fma(lv.x, kM11Log2E, -log2(lv.y)) : NAN)
                : INFINITY;
            LDrow[ld_base + long(r1)] = float2(lme, dr[1]);
          }
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const device bf16* wg = wqkvg + 192;
    for (int c0 = 0; c0 < 64; c0 += 32) {
      frag_f32 dn0 = frag_f32(0.0f), dn1 = frag_f32(0.0f);
      for (int k0 = 0; k0 < 64; k0 += 16) {
        frag_bf16 da, w0, w1;
        m11_load_frag_tg(da, my_smem, 0, k0, 64, sc);
        m11_load_frag_vec(w0, wg, c0, k0, 256, sc);
        m11_load_frag_vec(w1, wg, c0 + 16, k0, 256, sc);
        m11_mma_16x32x16<true>(dn0, dn1, da, w0, w1);
      }
      m11_store_frag_rows(dn0, dXp, q0, c0, N, 64, sc);
      m11_store_frag_rows(dn1, dXp, q0, c0 + 16, N, 64, sc);
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint tid = uint(sg) * 32u + uint(lane);
  if (tid < 128u) {
    const uint half_b = tid & 1u;
    const uint lq = (tid >> 1u) & 15u;
    const uint h = tid >> 5u;
    const int q = q0 + int(lq);
    const int bc = b0 + int(half_b) * 4;
    if (q < N && bc < Np) {
      const bf16x4 v = *(const threadgroup bf16x4*)(bias_t_smem + (h * 16u + lq) * 8u + half_b * 4u);
      device bf16* btp = bias_t_out + (t * 4L + long(h)) * Nl * Npl + long(q) * Npl + long(bc);
      if (bc + 4 <= N) {
        *(device bf16x4*)btp = v;
      } else {
        for (int j = 0; j < 4 && bc + j < Np; ++j) {
          btp[j] = (bc + j < N) ? v[j] : bf16(0.0f);
        }
      }
    }
  }
}

kernel void m11_d16_prep_tas(
    const device bf16* pair_src [[buffer(0)]], const device bf16* d_attn [[buffer(1)]],
    const device bf16* y_gated [[buffer(2)]], const device float* lse [[buffer(3)]],
    const device bf16* bf16_slab [[buffer(4)]], const device float* f32_slab [[buffer(5)]],
    device bf16* Q_hm [[buffer(6)]], device bf16* K_hm [[buffer(7)]],
    device bf16* V_hm [[buffer(8)]], device bf16* G_attn_hm [[buffer(9)]],
    device float2* LDrow [[buffer(10)]], device bf16* d_normed_g [[buffer(11)]],
    device bf16* bias_out [[buffer(12)]], device bf16* bias_t_out [[buffer(13)]],
    constant M11TaBwdParams& p [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup bf16 ln_smem[8 * 16 * 64];
  threadgroup bf16 bias_t_smem[4 * 16 * 8];
  m11_d16_ln_proj4_qkvfg_prep_impl<false>(
      pair_src, d_attn, y_gated, lse, bf16_slab, f32_slab,
      Q_hm, K_hm, V_hm, G_attn_hm, LDrow, d_normed_g, bias_out, bias_t_out,
      p, tgid, sg, lane, ln_smem, bias_t_smem);
}

kernel void m11_d16_prep_tae(
    const device bf16* pair_src [[buffer(0)]], const device bf16* d_attn [[buffer(1)]],
    const device bf16* y_gated [[buffer(2)]], const device float* lse [[buffer(3)]],
    const device bf16* bf16_slab [[buffer(4)]], const device float* f32_slab [[buffer(5)]],
    device bf16* Q_hm [[buffer(6)]], device bf16* K_hm [[buffer(7)]],
    device bf16* V_hm [[buffer(8)]], device bf16* G_attn_hm [[buffer(9)]],
    device float2* LDrow [[buffer(10)]], device bf16* d_normed_g [[buffer(11)]],
    device bf16* bias_out [[buffer(12)]], device bf16* bias_t_out [[buffer(13)]],
    constant M11TaBwdParams& p [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup bf16 ln_smem[8 * 16 * 64];
  threadgroup bf16 bias_t_smem[4 * 16 * 8];
  m11_d16_ln_proj4_qkvfg_prep_impl<true>(
      pair_src, d_attn, y_gated, lse, bf16_slab, f32_slab,
      Q_hm, K_hm, V_hm, G_attn_hm, LDrow, d_normed_g, bias_out, bias_t_out,
      p, tgid, sg, lane, ln_smem, bias_t_smem);
}

// QT=1, K_TILE=32 D=16 dQ+dBslab:
// - RW=4: 128 threads, 16 KiB double-buffered qsmem4 (1 barrier/k0), db_prev prefetched,
//   100% thread utilization during dBslab store.
// - RW=8: 256 threads, 16 KiB single-buffered qsmem4 (2 barriers/k0), 2x less dBslab RMW.
template <int RW>
inline void m11_d16_dq_db_q1_k32_impl(
    const device bf16* Q_hm,
    const device bf16* K_hm,
    const device bf16* V_hm,
    const device bf16* G_hm,
    const device float* lse,
    const device float2* LDrow,
    const device bf16* mask,
    const device bf16* bias,
    device bf16* dQ_hm,
    device float* dBslab,
    constant M11TaBwdParams& p,
    threadgroup float4* qsmem4,
    uint3 tgpig,
    ushort sg,
    ushort lane)
{
  const int N = p.N, Np = p.N_pad, S = p.S;
  const int z_id = int(tgpig.x), h = int(tgpig.y), q_blk = int(tgpig.z);
  const int q0 = q_blk * 16;
  if (q0 >= N) return;
  const int rr = int(sg);
  const bool qa_full = (q0 + 16 <= N);
  const int r_tid = rr * 32 + int(lane);
  const int db_u = r_tid >> 6;
  const int db_sub = r_tid & 63;
  const int db_row_l = db_sub >> 2;
  const int db_col_l = (db_sub & 3) * 4;
  const short2 sc = m11_nax_coord(lane);
  const int t = z_id / S, slab = z_id - t * S;
  const long nbg = (long(N) + long(RW - 1)) / long(RW);
  const int bg_begin = int((long(slab) * nbg) / long(S));
  const int bg_end = int(((long(slab) + 1L) * nbg) / long(S));
  if (bg_begin >= bg_end) return;

  const long Nl = long(N), Npl = long(Np);
  const long hm_b_stride = Nl * 16L;
  const long th_plane = (long(t) * 4L + long(h)) * Nl;
  const device bf16* Q_th = Q_hm + th_plane * hm_b_stride;
  const device bf16* K_th = K_hm + th_plane * hm_b_stride;
  const device bf16* V_th = V_hm + th_plane * hm_b_stride;
  const device bf16* G_th = G_hm + th_plane * hm_b_stride;
  device bf16* dQ_th = dQ_hm + th_plane * hm_b_stride;
  const device float2* LD_th = LDrow + th_plane * Nl;
  const device bf16* bp = bias + th_plane * Npl;
  device float* dBp = dBslab + ((long(t) * long(S) + long(slab)) * 4L + long(h)) * Nl * Npl;

  const int db_gr = q0 + db_row_l;
  const bool db_r_ok = (r_tid < 128) && (db_gr < N);
  const int ra0 = q0 + sc.y, ra1 = ra0 + 8;
  const bool ra0_in = (ra0 < N), ra1_in = (ra1 < N);
  const device bf16* brow_a0 = bp + long(min(ra0, N - 1)) * Npl;
  const device bf16* brow_a1 = bp + long(min(ra1, N - 1)) * Npl;
  const long mt = p.mask_batched ? long(t) : 0L;
  const device bf16* mask_t = mask + mt * Nl * Nl;
  const bool mask_vec_ok = (p.mask_aligned4 != 0) && ((N & 3) == 0);
  const int k_full_end = N & ~31;
  int step_idx = 0;

  for (int bg = bg_begin; bg < bg_end; ++bg) {
    const bool first_bg = (bg == bg_begin);
    const int b = bg * RW + rr;
    const bool b_ok = (b < N);
    const int bc = min(b, N - 1);
    const long off_hm = long(bc) * hm_b_stride;
    const device bf16* Qp = Q_th + off_hm;
    const device bf16* Kp = K_th + off_hm;
    const device bf16* Vp = V_th + off_hm;
    const device bf16* Gp = G_th + off_hm;
    device bf16* dQp = dQ_th + off_hm;
    const device float2* LDp = LD_th + long(bc) * Nl;
    const device float* Lp = lse + ((long(t) * Nl + long(bc)) * 4L + long(h)) * Nl * 2L;
    const device bf16* mp = mask_t + long(bc) * Nl;

    frag_bf16 qfa, gfa;
    frag_f32 dqfa = frag_f32(0.0f);
    float lme0 = INFINITY, di0 = 0.0f, lme1 = INFINITY, di1 = 0.0f;
    if (b_ok) {
      if (qa_full) {
        m11_load_frag_vec(qfa, Qp, q0, 0, 16, sc);
        m11_load_frag_vec(gfa, Gp, q0, 0, 16, sc);
      } else {
        m11_load_frag_rows(qfa, Qp, q0, 0, N, 16, sc);
        m11_load_frag_rows(gfa, Gp, q0, 0, N, 16, sc);
      }
      if (ra0_in) { float2 v = LDp[ra0]; lme0 = v.x; di0 = v.y; }
      if (ra1_in) { float2 v = LDp[ra1]; lme1 = v.x; di1 = v.y; }
    }
    const bool both_fin = isfinite(lme0) && isfinite(lme1);

    auto do_step_full = [&](int k0, bool is_first_bg) {
      const int db_gc = k0 + db_u * 16 + db_col_l;
      const long db_off = long(db_gr) * Npl + long(db_gc);
      const bool db_w_ok = db_r_ok && (db_gc < Np);
      float4 db_prev = float4(0.0f);
      if (!is_first_bg && db_w_ok) {
        db_prev = *(const device float4*)(dBp + db_off);
      }
      const int c0b = k0 + sc.x, c1b = c0b + 16;
      float4 fsv_a0 = float4(0.0f), fsv_a1 = float4(0.0f);
      float4 fsv_b0 = float4(0.0f), fsv_b1 = float4(0.0f);
      if (b_ok) {
        frag_bf16 v00, v10, k00, k10;
        m11_load_frag_vec(v00, Vp, k0, 0, 16, sc);
        m11_load_frag_vec(v10, Vp, k0 + 16, 0, 16, sc);
        frag_f32 dp0 = frag_f32(0.0f), dp1 = frag_f32(0.0f);
        m11_mma_16x32x16<true>(dp0, dp1, gfa, v00, v10);
        m11_load_frag_vec(k00, Kp, k0, 0, 16, sc);
        m11_load_frag_vec(k10, Kp, k0 + 16, 0, 16, sc);
        frag_f32 s0 = frag_f32(0.0f), s1 = frag_f32(0.0f);
        m11_mma_16x32x16<true>(s0, s1, qfa, k00, k10);
        const bf16x4 b0v_0 = *(const device bf16x4*)(brow_a0 + c0b);
        const bf16x4 b0v_1 = *(const device bf16x4*)(brow_a1 + c0b);
        const bf16x4 b1v_0 = *(const device bf16x4*)(brow_a0 + c1b);
        const bf16x4 b1v_1 = *(const device bf16x4*)(brow_a1 + c1b);
        bf16x4 m0v, m1v;
        if (mask_vec_ok) {
          m0v = *(const device bf16x4*)(mp + c0b);
          m1v = *(const device bf16x4*)(mp + c1b);
        } else {
          for (short j = 0; j < 4; ++j) { m0v[j] = mp[c0b + j]; m1v[j] = mp[c1b + j]; }
        }
        frag_bf16 ds0, ds1;
        if (both_fin) {
          for (short i = 0; i < 2; ++i) {
            const bf16x4 b0v = (i == 0) ? b0v_0 : b0v_1;
            const bf16x4 b1v = (i == 0) ? b1v_0 : b1v_1;
            const float lme = (i == 0) ? lme0 : lme1;
            const float di = (i == 0) ? di0 : di1;
            float4 f0, f1;
            for (short j = 0; j < 4; ++j) {
              const float z0 = s0[i * 4 + j] + (float(m0v[j]) + float(b0v[j]));
              const float c0 = clamp(z0, kM11LogitLo, kM11LogitHi);
              const float az0 = fabs(z0);
              const float cd0 = (az0 < kM11LogitHi) ? 1.0f : ((az0 == kM11LogitHi) ? 0.5f : 0.0f);
              f0[j] = metal::precise::exp2(fma(c0, kM11Log2E, -lme)) * (dp0[i * 4 + j] - di) * cd0;
              ds0[i * 4 + j] = bf16(f0[j]);

              const float z1 = s1[i * 4 + j] + (float(m1v[j]) + float(b1v[j]));
              const float c1 = clamp(z1, kM11LogitLo, kM11LogitHi);
              const float az1 = fabs(z1);
              const float cd1 = (az1 < kM11LogitHi) ? 1.0f : ((az1 == kM11LogitHi) ? 0.5f : 0.0f);
              f1[j] = metal::precise::exp2(fma(c1, kM11Log2E, -lme)) * (dp1[i * 4 + j] - di) * cd1;
              ds1[i * 4 + j] = bf16(f1[j]);
            }
            if (i == 0) { fsv_a0 = f0; fsv_b0 = f1; }
            else        { fsv_a1 = f0; fsv_b1 = f1; }
          }
        } else {
          for (short i = 0; i < 2; ++i) {
            const int ra = (i == 0) ? ra0 : ra1;
            const bf16x4 b0v = (i == 0) ? b0v_0 : b0v_1;
            const bf16x4 b1v = (i == 0) ? b1v_0 : b1v_1;
            const float lme = (i == 0) ? lme0 : lme1;
            const float di = (i == 0) ? di0 : di1;
            float4 f0 = float4(0.0f), f1 = float4(0.0f);
            if (!isinf(lme)) {
              for (short j = 0; j < 4; ++j) {
                const float z0 = s0[i * 4 + j] + (float(m0v[j]) + float(b0v[j]));
                const float c0 = clamp(z0, kM11LogitLo, kM11LogitHi);
                const float az0 = fabs(z0);
                const float cd0 = (az0 < kM11LogitHi) ? 1.0f : ((az0 == kM11LogitHi) ? 0.5f : 0.0f);
                const float pv0 = isfinite(lme)
                    ? metal::precise::exp2(fma(c0, kM11Log2E, -lme))
                    : (metal::precise::exp2((c0 - Lp[2 * ra]) * kM11Log2E) * Lp[2 * ra + 1]);
                f0[j] = pv0 * (dp0[i * 4 + j] - di) * cd0;

                const float z1 = s1[i * 4 + j] + (float(m1v[j]) + float(b1v[j]));
                const float c1 = clamp(z1, kM11LogitLo, kM11LogitHi);
                const float az1 = fabs(z1);
                const float cd1 = (az1 < kM11LogitHi) ? 1.0f : ((az1 == kM11LogitHi) ? 0.5f : 0.0f);
                const float pv1 = isfinite(lme)
                    ? metal::precise::exp2(fma(c1, kM11Log2E, -lme))
                    : (metal::precise::exp2((c1 - Lp[2 * ra]) * kM11Log2E) * Lp[2 * ra + 1]);
                f1[j] = pv1 * (dp1[i * 4 + j] - di) * cd1;
              }
            }
            for (short j = 0; j < 4; ++j) { ds0[i * 4 + j] = bf16(f0[j]); ds1[i * 4 + j] = bf16(f1[j]); }
            if (i == 0) { fsv_a0 = f0; fsv_b0 = f1; }
            else        { fsv_a1 = f0; fsv_b1 = f1; }
          }
        }
        m11_mma_16x16x32<false>(dqfa, ds0, ds1, k00, k10);
      }
      threadgroup float4* cur = (RW == 4) ? (qsmem4 + (step_idx & 1) * 512) : qsmem4;
      if (RW == 8 && step_idx > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      cur[rr * 128 + sc.y * 4 + (sc.x >> 2)] = fsv_a0;
      cur[rr * 128 + (sc.y + 8) * 4 + (sc.x >> 2)] = fsv_a1;
      cur[rr * 128 + 64 + sc.y * 4 + (sc.x >> 2)] = fsv_b0;
      cur[rr * 128 + 64 + (sc.y + 8) * 4 + (sc.x >> 2)] = fsv_b1;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (db_w_ok) {
        float4 sum = (cur[r_tid] + cur[r_tid + 128]) + (cur[r_tid + 256] + cur[r_tid + 384]);
        if (RW == 8) {
          sum += (cur[r_tid + 512] + cur[r_tid + 640]) + (cur[r_tid + 768] + cur[r_tid + 896]);
        }
        *(device float4*)(dBp + db_off) = is_first_bg ? sum : (db_prev + sum);
      }
    };

    if (qa_full) {
      if (first_bg) {
        for (int k0 = 0; k0 < k_full_end; k0 += 32, ++step_idx) do_step_full(k0, true);
      } else {
        for (int k0 = 0; k0 < k_full_end; k0 += 32, ++step_idx) do_step_full(k0, false);
      }
    }
    for (int k0 = qa_full ? k_full_end : 0; k0 < N; k0 += 32, ++step_idx) {
      const int db_gc = k0 + db_u * 16 + db_col_l;
      const long db_off = long(db_gr) * Npl + long(db_gc);
      const bool db_w_ok = db_r_ok && (db_gc < Np);
      float4 db_prev = float4(0.0f);
      if (!first_bg && db_w_ok) {
        db_prev = *(const device float4*)(dBp + db_off);
      }
      const int c0b = k0 + sc.x, c1b = c0b + 16;
      float4 fsv_a0 = float4(0.0f), fsv_a1 = float4(0.0f);
      float4 fsv_b0 = float4(0.0f), fsv_b1 = float4(0.0f);
      if (b_ok) {
        frag_bf16 v00, v10, k00, k10;
        m11_load_frag_rows(v00, Vp, k0, 0, N, 16, sc);
        m11_load_frag_rows(v10, Vp, k0 + 16, 0, N, 16, sc);
        frag_f32 dp0 = frag_f32(0.0f), dp1 = frag_f32(0.0f);
        m11_mma_16x32x16<true>(dp0, dp1, gfa, v00, v10);
        m11_load_frag_rows(k00, Kp, k0, 0, N, 16, sc);
        m11_load_frag_rows(k10, Kp, k0 + 16, 0, N, 16, sc);
        frag_f32 s0 = frag_f32(0.0f), s1 = frag_f32(0.0f);
        m11_mma_16x32x16<true>(s0, s1, qfa, k00, k10);
        frag_bf16 ds0, ds1;
        for (short i = 0; i < 2; ++i) {
          const bool rok = (i == 0) ? ra0_in : ra1_in;
          const int ra = (i == 0) ? ra0 : ra1;
          const device bf16* brow = (i == 0) ? brow_a0 : brow_a1;
          const float lme = (i == 0) ? lme0 : lme1;
          const float di = (i == 0) ? di0 : di1;
          float4 f0 = float4(0.0f), f1 = float4(0.0f);
          for (short j = 0; j < 4; ++j) {
            const int c0 = c0b + j, c1 = c1b + j;
            if (rok && c0 < N && !isinf(lme)) {
              const float z0 = s0[i * 4 + j] + (float(mp[c0]) + float(brow[c0]));
              const float cc0 = clamp(z0, kM11LogitLo, kM11LogitHi);
              const float az0 = fabs(z0);
              const float cd0 = (az0 < kM11LogitHi) ? 1.0f : ((az0 == kM11LogitHi) ? 0.5f : 0.0f);
              const float pv0 = isfinite(lme)
                  ? metal::precise::exp2(fma(cc0, kM11Log2E, -lme))
                  : (metal::precise::exp2((cc0 - Lp[2 * ra]) * kM11Log2E) * Lp[2 * ra + 1]);
              f0[j] = pv0 * (dp0[i * 4 + j] - di) * cd0;
            }
            if (rok && c1 < N && !isinf(lme)) {
              const float z1 = s1[i * 4 + j] + (float(mp[c1]) + float(brow[c1]));
              const float cc1 = clamp(z1, kM11LogitLo, kM11LogitHi);
              const float az1 = fabs(z1);
              const float cd1 = (az1 < kM11LogitHi) ? 1.0f : ((az1 == kM11LogitHi) ? 0.5f : 0.0f);
              const float pv1 = isfinite(lme)
                  ? metal::precise::exp2(fma(cc1, kM11Log2E, -lme))
                  : (metal::precise::exp2((cc1 - Lp[2 * ra]) * kM11Log2E) * Lp[2 * ra + 1]);
              f1[j] = pv1 * (dp1[i * 4 + j] - di) * cd1;
            }
            ds0[i * 4 + j] = bf16(f0[j]);
            ds1[i * 4 + j] = bf16(f1[j]);
          }
          if (i == 0) { fsv_a0 = f0; fsv_b0 = f1; }
          else        { fsv_a1 = f0; fsv_b1 = f1; }
        }
        m11_mma_16x16x32<false>(dqfa, ds0, ds1, k00, k10);
      }
      threadgroup float4* cur = (RW == 4) ? (qsmem4 + (step_idx & 1) * 512) : qsmem4;
      if (RW == 8 && step_idx > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      cur[rr * 128 + sc.y * 4 + (sc.x >> 2)] = fsv_a0;
      cur[rr * 128 + (sc.y + 8) * 4 + (sc.x >> 2)] = fsv_a1;
      cur[rr * 128 + 64 + sc.y * 4 + (sc.x >> 2)] = fsv_b0;
      cur[rr * 128 + 64 + (sc.y + 8) * 4 + (sc.x >> 2)] = fsv_b1;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (db_w_ok) {
        float4 sum = (cur[r_tid] + cur[r_tid + 128]) + (cur[r_tid + 256] + cur[r_tid + 384]);
        if (RW == 8) {
          sum += (cur[r_tid + 512] + cur[r_tid + 640]) + (cur[r_tid + 768] + cur[r_tid + 896]);
        }
        *(device float4*)(dBp + db_off) = first_bg ? sum : (db_prev + sum);
      }
    }
    if (b_ok) {
      m11_store_frag_rows(dqfa, dQp, q0, 0, N, 16, sc);
    }
  }
}

kernel void m11_d16_dq_db_q1r8_k32(
    const device bf16* Q_hm [[buffer(0)]], const device bf16* K_hm [[buffer(1)]],
    const device bf16* V_hm [[buffer(2)]], const device bf16* G_hm [[buffer(3)]],
    const device float* lse [[buffer(4)]], const device float2* LDrow [[buffer(5)]],
    const device bf16* mask [[buffer(6)]], const device bf16* bias [[buffer(7)]],
    device bf16* dQ_hm [[buffer(8)]], device float* dBslab [[buffer(9)]],
    constant M11TaBwdParams& p [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 qsmem4[8 * 128];
  m11_d16_dq_db_q1_k32_impl<8>(Q_hm, K_hm, V_hm, G_hm, lse, LDrow, mask, bias, dQ_hm, dBslab, p, qsmem4, tgpig, sg, lane);
}

template <bool K32, bool BSWIZ = false>
inline void m11_d16_dkv_impl(
    const device bf16* Q_hm,
    const device bf16* K_hm,
    const device bf16* V_hm,
    const device bf16* G_hm,
    const device float* lse,
    const device float2* LDrow,
    const device bf16* mask,
    const device bf16* biasT,
    device bf16* dK_hm,
    device bf16* dV_hm,
    constant M11TaBwdParams& p,
    uint3 tgpig,
    ushort sg,
    ushort lane)
{
  const int N = p.N, Np = p.N_pad;
  const int k_span = K32 ? 128 : 64;
  const int nk_tgs = (N + k_span - 1) / k_span;
  int b, h, t, k_blk;
  if (BSWIZ) {
    k_blk = int(tgpig.x);
    b = int(tgpig.y);
    const int th = int(tgpig.z);
    t = th >> 2;
    h = th & 3;
  } else {
    b = int(tgpig.x);
    h = int(tgpig.y);
    const int tk = int(tgpig.z);
    t = tk / nk_tgs;
    k_blk = tk - t * nk_tgs;
  }
  const int k0 = (k_blk * 4 + int(sg)) * (K32 ? 32 : 16);
  if (k0 >= N) return;
  const bool k_full = (k0 + (K32 ? 32 : 16) <= N);
  const short2 sc = m11_nax_coord(lane);

  const long Nl = long(N), Npl = long(Np);
  const long hm_b_stride = Nl * 16L;
  const long th_plane = (long(t) * 4L + long(h)) * Nl;
  const long hm_off = (th_plane + long(b)) * hm_b_stride;
  const device bf16* Qp = Q_hm + hm_off;
  const device bf16* Kp = K_hm + hm_off;
  const device bf16* Vp = V_hm + hm_off;
  const device bf16* Gp = G_hm + hm_off;
  device bf16* dKp = dK_hm + hm_off;
  device bf16* dVp = dV_hm + hm_off;
  const device float2* LDp = LDrow + (th_plane + long(b)) * Nl;
  const device float* Lp = lse + ((long(t) * Nl + long(b)) * 4L + long(h)) * Nl * 2L;
  const long mt = p.mask_batched ? long(t) : 0L;
  const device bf16* mp = mask + (mt * Nl + long(b)) * Nl;
  const device bf16* btp = biasT + th_plane * Npl;

  constexpr int KT = K32 ? 2 : 1;
  frag_bf16 kf[KT], vf[KT];
  frag_f32 dkf[KT], dvf[KT];
  float mk0[KT], mk1[KT];
  bool kr0ok[KT], kr1ok[KT];
  const device bf16* btrow0[KT];
  const device bf16* btrow1[KT];
  #pragma unroll
  for (int kt = 0; kt < KT; ++kt) {
    const int kc = k0 + kt * 16;
    const int kr0 = kc + sc.y, kr1 = kr0 + 8;
    kr0ok[kt] = (kr0 < N); kr1ok[kt] = (kr1 < N);
    mk0[kt] = kr0ok[kt] ? float(mp[kr0]) : 0.0f;
    mk1[kt] = kr1ok[kt] ? float(mp[kr1]) : 0.0f;
    btrow0[kt] = btp + long(min(kr0, N - 1)) * Npl;
    btrow1[kt] = btp + long(min(kr1, N - 1)) * Npl;
    if (k_full) {
      m11_load_frag_vec(kf[kt], Kp, kc, 0, 16, sc);
      m11_load_frag_vec(vf[kt], Vp, kc, 0, 16, sc);
    } else {
      m11_load_frag_rows(kf[kt], Kp, kc, 0, N, 16, sc);
      m11_load_frag_rows(vf[kt], Vp, kc, 0, N, 16, sc);
    }
    dkf[kt] = frag_f32(0.0f);
    dvf[kt] = frag_f32(0.0f);
  }

  const int q_full_end = N & ~31;
  if (k_full) {
    for (int q0 = 0; q0 < q_full_end; q0 += 32) {
      const int c0b = q0 + sc.x, c1b = c0b + 16;
      frag_bf16 q00, q10, g00, g10;
      m11_load_frag_vec(q00, Qp, q0, 0, 16, sc);
      m11_load_frag_vec(q10, Qp, q0 + 16, 0, 16, sc);
      m11_load_frag_vec(g00, Gp, q0, 0, 16, sc);
      m11_load_frag_vec(g10, Gp, q0 + 16, 0, 16, sc);
      float lme0[4], d0[4], lme1[4], d1[4];
      bool all_fin = true;
      for (short j = 0; j < 4; ++j) {
        float2 v0 = LDp[c0b + j]; lme0[j] = v0.x; d0[j] = v0.y;
        float2 v1 = LDp[c1b + j]; lme1[j] = v1.x; d1[j] = v1.y;
        all_fin &= (isfinite(v0.x) && isfinite(v1.x));
      }
      #pragma unroll
      for (int kt = 0; kt < KT; ++kt) {
        frag_f32 st0 = frag_f32(0.0f), st1 = frag_f32(0.0f);
        frag_f32 dpt0 = frag_f32(0.0f), dpt1 = frag_f32(0.0f);
        m11_mma_16x32x16<true>(st0, st1, kf[kt], q00, q10);
        m11_mma_16x32x16<true>(dpt0, dpt1, vf[kt], g00, g10);
        const bf16x4 bt00 = *(const device bf16x4*)(btrow0[kt] + c0b);
        const bf16x4 bt01 = *(const device bf16x4*)(btrow0[kt] + c1b);
        const bf16x4 bt10 = *(const device bf16x4*)(btrow1[kt] + c0b);
        const bf16x4 bt11 = *(const device bf16x4*)(btrow1[kt] + c1b);
        frag_bf16 pt0, pt1, dst0, dst1;
        if (all_fin) {
          for (short i = 0; i < 2; ++i) {
            const float mki = (i == 0) ? mk0[kt] : mk1[kt];
            const bf16x4 b0v = (i == 0) ? bt00 : bt10;
            const bf16x4 b1v = (i == 0) ? bt01 : bt11;
            for (short j = 0; j < 4; ++j) {
              const float z0 = st0[i * 4 + j] + (mki + float(b0v[j]));
              const float cc0 = clamp(z0, kM11LogitLo, kM11LogitHi);
              const float az0 = fabs(z0);
              const float cd0 = (az0 < kM11LogitHi) ? 1.0f : ((az0 == kM11LogitHi) ? 0.5f : 0.0f);
              const float pv0 = metal::precise::exp2(fma(cc0, kM11Log2E, -lme0[j]));
              pt0[i * 4 + j] = bf16(pv0);
              dst0[i * 4 + j] = bf16(pv0 * (dpt0[i * 4 + j] - d0[j]) * cd0);

              const float z1 = st1[i * 4 + j] + (mki + float(b1v[j]));
              const float cc1 = clamp(z1, kM11LogitLo, kM11LogitHi);
              const float az1 = fabs(z1);
              const float cd1 = (az1 < kM11LogitHi) ? 1.0f : ((az1 == kM11LogitHi) ? 0.5f : 0.0f);
              const float pv1 = metal::precise::exp2(fma(cc1, kM11Log2E, -lme1[j]));
              pt1[i * 4 + j] = bf16(pv1);
              dst1[i * 4 + j] = bf16(pv1 * (dpt1[i * 4 + j] - d1[j]) * cd1);
            }
          }
        } else {
          for (short i = 0; i < 2; ++i) {
            const float mki = (i == 0) ? mk0[kt] : mk1[kt];
            const bf16x4 b0v = (i == 0) ? bt00 : bt10;
            const bf16x4 b1v = (i == 0) ? bt01 : bt11;
            for (short j = 0; j < 4; ++j) {
              if (!isinf(lme0[j])) {
                const float z0 = st0[i * 4 + j] + (mki + float(b0v[j]));
                const float cc0 = clamp(z0, kM11LogitLo, kM11LogitHi);
                const float az0 = fabs(z0);
                const float cd0 = (az0 < kM11LogitHi) ? 1.0f : ((az0 == kM11LogitHi) ? 0.5f : 0.0f);
                const float pv0 = isfinite(lme0[j])
                    ? metal::precise::exp2(fma(cc0, kM11Log2E, -lme0[j]))
                    : (metal::precise::exp2((cc0 - Lp[2 * (c0b + j)]) * kM11Log2E) * Lp[2 * (c0b + j) + 1]);
                pt0[i * 4 + j] = bf16(pv0);
                dst0[i * 4 + j] = bf16(pv0 * (dpt0[i * 4 + j] - d0[j]) * cd0);
              } else { pt0[i * 4 + j] = bf16(0.0f); dst0[i * 4 + j] = bf16(0.0f); }
              if (!isinf(lme1[j])) {
                const float z1 = st1[i * 4 + j] + (mki + float(b1v[j]));
                const float cc1 = clamp(z1, kM11LogitLo, kM11LogitHi);
                const float az1 = fabs(z1);
                const float cd1 = (az1 < kM11LogitHi) ? 1.0f : ((az1 == kM11LogitHi) ? 0.5f : 0.0f);
                const float pv1 = isfinite(lme1[j])
                    ? metal::precise::exp2(fma(cc1, kM11Log2E, -lme1[j]))
                    : (metal::precise::exp2((cc1 - Lp[2 * (c1b + j)]) * kM11Log2E) * Lp[2 * (c1b + j) + 1]);
                pt1[i * 4 + j] = bf16(pv1);
                dst1[i * 4 + j] = bf16(pv1 * (dpt1[i * 4 + j] - d1[j]) * cd1);
              } else { pt1[i * 4 + j] = bf16(0.0f); dst1[i * 4 + j] = bf16(0.0f); }
            }
          }
        }
        m11_mma_16x16x32<false>(dvf[kt], pt0, pt1, g00, g10);
        m11_mma_16x16x32<false>(dkf[kt], dst0, dst1, q00, q10);
      }
    }
  }
  for (int q0 = k_full ? q_full_end : 0; q0 < N; q0 += 32) {
    const int c0b = q0 + sc.x, c1b = c0b + 16;
    frag_bf16 q00, q10, g00, g10;
    m11_load_frag_rows(q00, Qp, q0, 0, N, 16, sc);
    m11_load_frag_rows(q10, Qp, q0 + 16, 0, N, 16, sc);
    m11_load_frag_rows(g00, Gp, q0, 0, N, 16, sc);
    m11_load_frag_rows(g10, Gp, q0 + 16, 0, N, 16, sc);
    float lme0[4], d0[4], lme1[4], d1[4];
    for (short j = 0; j < 4; ++j) {
      int cq0 = c0b + j, cq1 = c1b + j;
      if (cq0 < N) { float2 v = LDp[cq0]; lme0[j] = v.x; d0[j] = v.y; }
      else { lme0[j] = INFINITY; d0[j] = 0.0f; }
      if (cq1 < N) { float2 v = LDp[cq1]; lme1[j] = v.x; d1[j] = v.y; }
      else { lme1[j] = INFINITY; d1[j] = 0.0f; }
    }
    #pragma unroll
    for (int kt = 0; kt < KT; ++kt) {
      frag_f32 st0 = frag_f32(0.0f), st1 = frag_f32(0.0f);
      frag_f32 dpt0 = frag_f32(0.0f), dpt1 = frag_f32(0.0f);
      m11_mma_16x32x16<true>(st0, st1, kf[kt], q00, q10);
      m11_mma_16x32x16<true>(dpt0, dpt1, vf[kt], g00, g10);
      frag_bf16 pt0, pt1, dst0, dst1;
      for (short i = 0; i < 2; ++i) {
        const bool kok = (i == 0) ? kr0ok[kt] : kr1ok[kt];
        const float mki = (i == 0) ? mk0[kt] : mk1[kt];
        const device bf16* btrow = (i == 0) ? btrow0[kt] : btrow1[kt];
        for (short j = 0; j < 4; ++j) {
          const int cq0 = c0b + j, cq1 = c1b + j;
          if (kok && cq0 < N && !isinf(lme0[j])) {
            const float z0 = st0[i * 4 + j] + (mki + float(btrow[cq0]));
            const float cc0 = clamp(z0, kM11LogitLo, kM11LogitHi);
            const float az0 = fabs(z0);
            const float cd0 = (az0 < kM11LogitHi) ? 1.0f : ((az0 == kM11LogitHi) ? 0.5f : 0.0f);
            const float pv0 = isfinite(lme0[j])
                ? metal::precise::exp2(fma(cc0, kM11Log2E, -lme0[j]))
                : (metal::precise::exp2((cc0 - Lp[2 * cq0]) * kM11Log2E) * Lp[2 * cq0 + 1]);
            pt0[i * 4 + j] = bf16(pv0);
            dst0[i * 4 + j] = bf16(pv0 * (dpt0[i * 4 + j] - d0[j]) * cd0);
          } else { pt0[i * 4 + j] = bf16(0.0f); dst0[i * 4 + j] = bf16(0.0f); }
          if (kok && cq1 < N && !isinf(lme1[j])) {
            const float z1 = st1[i * 4 + j] + (mki + float(btrow[cq1]));
            const float cc1 = clamp(z1, kM11LogitLo, kM11LogitHi);
            const float az1 = fabs(z1);
            const float cd1 = (az1 < kM11LogitHi) ? 1.0f : ((az1 == kM11LogitHi) ? 0.5f : 0.0f);
            const float pv1 = isfinite(lme1[j])
                ? metal::precise::exp2(fma(cc1, kM11Log2E, -lme1[j]))
                : (metal::precise::exp2((cc1 - Lp[2 * cq1]) * kM11Log2E) * Lp[2 * cq1 + 1]);
            pt1[i * 4 + j] = bf16(pv1);
            dst1[i * 4 + j] = bf16(pv1 * (dpt1[i * 4 + j] - d1[j]) * cd1);
          } else { pt1[i * 4 + j] = bf16(0.0f); dst1[i * 4 + j] = bf16(0.0f); }
        }
      }
      m11_mma_16x16x32<false>(dvf[kt], pt0, pt1, g00, g10);
      m11_mma_16x16x32<false>(dkf[kt], dst0, dst1, q00, q10);
    }
  }
  #pragma unroll
  for (int kt = 0; kt < KT; ++kt) {
    const int kc = k0 + kt * 16;
    if (kc < N) {
      m11_store_frag_rows(dkf[kt], dKp, kc, 0, N, 16, sc);
      m11_store_frag_rows(dvf[kt], dVp, kc, 0, N, 16, sc);
    }
  }
}

kernel void m11_d16_dkv_k16_bswiz(
    const device bf16* Q_hm [[buffer(0)]], const device bf16* K_hm [[buffer(1)]],
    const device bf16* V_hm [[buffer(2)]], const device bf16* G_hm [[buffer(3)]],
    const device float* lse [[buffer(4)]], const device float2* LDrow [[buffer(5)]],
    const device bf16* mask [[buffer(6)]], const device bf16* biasT [[buffer(7)]],
    device bf16* dK_hm [[buffer(8)]], device bf16* dV_hm [[buffer(9)]],
    constant M11TaBwdParams& p [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  m11_d16_dkv_impl<false, true>(Q_hm, K_hm, V_hm, G_hm, lse, LDrow, mask, biasT, dK_hm, dV_hm, p, tgpig, sg, lane);
}

kernel void m11_d16_db_f32(
    const device float* dBslab [[buffer(0)]],
    device bf16* dBias [[buffer(1)]],
    constant M11TaBwdParams& p [[buffer(2)]],
    uint3 tpitg [[thread_position_in_grid]],
    uint3 tgpig [[threadgroup_position_in_grid]]) {
  const long nslabs = long(p.S);
  const long N = long(p.N), Np = long(p.N_pad);
  const long t = long(tgpig.y);
  if (Np == N) {
    const long plane = 4L * N * N;
    const long idx4 = long(tpitg.x) * 4L;
    if (idx4 >= plane) return;
    const device float* src_t = dBslab + t * nslabs * plane;
    device bf16* dst_t = dBias + t * plane;
    float4 acc = float4(0.0f);
    for (long g = 0; g < nslabs; ++g) {
      acc += *(const device float4*)(src_t + g * plane + idx4);
    }
    *(device bf16x4*)(dst_t + idx4) = m11_f4_to_bf4(acc);
  } else {
    const long np4 = Np >> 2;
    const long row_cnt = 4L * N;
    const long tidx = long(tpitg.x);
    const long c4 = tidx % np4;
    const long hr = tidx / np4;
    if (hr >= row_cnt) return;
    const long plane_p = row_cnt * Np;
    const long plane_o = row_cnt * N;
    const long col = c4 * 4L;
    const device float* src_t = dBslab + t * nslabs * plane_p + hr * Np + col;
    float4 acc = float4(0.0f);
    for (long g = 0; g < nslabs; ++g) {
      acc += *(const device float4*)(src_t + g * plane_p);
    }
    device bf16* dst_t = dBias + t * plane_o + hr * N + col;
    for (long j = 0; j < 4L && col + j < N; ++j) {
      dst_t[j] = bf16(acc[j]);
    }
  }
}

kernel void m11_d16_dqkv_add_normed(
    const device bf16* dQ_hm [[buffer(0)]],
    const device bf16* dK_hm [[buffer(1)]],
    const device bf16* dV_hm [[buffer(2)]],
    const device bf16* bf16_slab [[buffer(3)]],
    device bf16* d_normed [[buffer(4)]],
    constant M11TaBwdParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  const int N = p.N;
  const int q0 = (int(tgid.x) * 4 + int(sg)) * 16;
  if (q0 >= N) return;
  const int b = int(tgid.y);
  const long t = long(tgid.z);
  const bool q_full = (q0 + 16 <= N);
  const short2 sc = m11_nax_coord(lane);
  const long Nl = long(N);
  const long hm_b_stride = Nl * 16L;
  const long hm_b_off = long(b) * hm_b_stride;
  const device bf16* wqkvg = bf16_slab + p.off_w_qkvg;
  device bf16* dXp = d_normed + (t * Nl + long(b)) * Nl * 64L;

  frag_f32 dn0 = frag_f32(0.0f), dn1 = frag_f32(0.0f);
  frag_f32 dn2 = frag_f32(0.0f), dn3 = frag_f32(0.0f);
  for (int part = 0; part < 3; ++part) {
    const device bf16* src_base = (part == 0) ? dQ_hm : ((part == 1) ? dK_hm : dV_hm);
    const int kbase = part * 64;
    for (int h = 0; h < 4; ++h) {
      const device bf16* sp = src_base + (t * 4L + long(h)) * Nl * hm_b_stride + hm_b_off;
      frag_bf16 da;
      if (q_full) m11_load_frag_vec(da, sp, q0, 0, 16, sc);
      else m11_load_frag_rows(da, sp, q0, 0, N, 16, sc);
      frag_bf16 w0, w1, w2, w3;
      m11_load_frag_vec(w0, wqkvg, 0, kbase + h * 16, 256, sc);
      m11_load_frag_vec(w1, wqkvg, 16, kbase + h * 16, 256, sc);
      m11_load_frag_vec(w2, wqkvg, 32, kbase + h * 16, 256, sc);
      m11_load_frag_vec(w3, wqkvg, 48, kbase + h * 16, 256, sc);
      m11_mma_16x32x16<true>(dn0, dn1, da, w0, w1);
      m11_mma_16x32x16<true>(dn2, dn3, da, w2, w3);
    }
  }
  frag_bf16 g0, g1, g2, g3;
  if (q_full) {
    m11_load_frag_vec(g0, dXp, q0, 0, 64, sc);
    m11_load_frag_vec(g1, dXp, q0, 16, 64, sc);
    m11_load_frag_vec(g2, dXp, q0, 32, 64, sc);
    m11_load_frag_vec(g3, dXp, q0, 48, 64, sc);
  } else {
    m11_load_frag_rows(g0, dXp, q0, 0, N, 64, sc);
    m11_load_frag_rows(g1, dXp, q0, 16, N, 64, sc);
    m11_load_frag_rows(g2, dXp, q0, 32, N, 64, sc);
    m11_load_frag_rows(g3, dXp, q0, 48, N, 64, sc);
  }
  frag_f32 o0, o1, o2, o3;
  for (short i = 0; i < 8; ++i) {
    o0[i] = float(bf16(dn0[i])) + float(g0[i]);
    o1[i] = float(bf16(dn1[i])) + float(g1[i]);
    o2[i] = float(bf16(dn2[i])) + float(g2[i]);
    o3[i] = float(bf16(dn3[i])) + float(g3[i]);
  }
  m11_store_frag_rows(o0, dXp, q0, 0, N, 64, sc);
  m11_store_frag_rows(o1, dXp, q0, 16, N, 64, sc);
  m11_store_frag_rows(o2, dXp, q0, 32, N, 64, sc);
  m11_store_frag_rows(o3, dXp, q0, 48, N, 64, sc);
}

struct M11PostBwdWoParams {
  int32_t T;
  int32_t N;
  int32_t mode;
  int32_t mask_batched;
  int32_t rng_batched;
  int32_t _pad;
  float drop_rate;
  float eps;
  uint64_t off_ln_s;
  uint64_t off_feat_2d_w;
  uint64_t off_w_o;
  uint64_t rng_slot_idx;
};

inline float2 m11_eval_drop_bwd(const device uint* rng_keys,
                                constant M11PostBwdWoParams& p,
                                ulong t, ulong axis_idx, uint col) {
  if (p.drop_rate <= 0.0f) return float2(1.0f);
  if (p.drop_rate >= 1.0f) return float2(0.0f);
  const float keep_rate = 1.0f - p.drop_rate;
  const float inv_keep = 1.0f / float(bf16(keep_rate));
  const ulong rk_off = (p.rng_batched ? t * 40ul : 0ul) + p.rng_slot_idx * 2ul;
  return m11_drop_scale_2(rng_keys[rk_off + 0ul], rng_keys[rk_off + 1ul],
                          axis_idx * 64ul + ulong(col), keep_rate, inv_keep);
}

kernel void m11_post_bwd_m2_wo_c64(
    const device bf16* pair_post [[buffer(0)]],
    const device bf16* d_pair_out [[buffer(1)]],
    const device bf16* d_ln_out [[buffer(2)]],
    const device bf16* d_bias [[buffer(3)]],
    const device bf16* row_valid [[buffer(4)]],
    const device bf16* bf16_slab [[buffer(5)]],
    const device float* f32_slab [[buffer(6)]],
    const device uint* rng_keys [[buffer(7)]],
    device bf16* d_pair_in [[buffer(8)]],
    device bf16* d_tas_attn [[buffer(9)]],
    constant M11PostBwdWoParams& p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup bf16 tile[8 * 16 * 64];
  const ulong N = ulong(p.N);
  const ulong M = N * N;
  const ulong t = ulong(tgid.z);
  const ulong i0 = ulong(tgid.x) * 8ul;
  const ulong j0 = ulong(tgid.y) * 16ul;
  const uint col = uint(lane) * 2u;
  const ulong t_rv = p.mask_batched ? t : 0ul;
  const device bf16* fw = bf16_slab + p.off_feat_2d_w;

  for (uint jp = 0; jp < 2u; ++jp) {
    const uint lj = jp * 8u + uint(sg);
    const ulong j = j0 + ulong(lj);
    if (j < N) {
      for (uint li = 0; li < 8u; ++li) {
        const ulong i = i0 + ulong(li);
        if (i < N) {
          const ulong row_t = j * N + i;
          const ulong off_t = (t * M + row_t) * 64ul + ulong(col);
          float2 d_tot = m11_bf2_to_f2(*(const device bf16x2*)(d_ln_out + off_t));
          d_tot = m11_round_bf2(d_tot + m11_proj4_bwd(d_bias, fw, t, M, row_t, col));
          *(threadgroup bf16x2*)(tile + (li * 16u + lj) * 64u + col) = m11_f2_to_bf2(d_tot);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint li = uint(sg);
  const ulong i = i0 + ulong(li);
  if (i >= N) return;
  const float rv = float(row_valid[t_rv * N + i]);
  const float2 ln_s = *(const device float2*)(f32_slab + p.off_ln_s + col);
  threadgroup bf16* my_smem = tile + li * 16u * 64u;
  for (uint lj = 0; lj < 16u; ++lj) {
    const ulong j = j0 + ulong(lj);
    if (j < N) {
      const ulong row = i * N + j;
      const ulong off = (t * M + row) * 64ul + ulong(col);
      const float2 pv = m11_bf2_to_f2(*(const device bf16x2*)(pair_post + off));
      const float2 dp_out = m11_bf2_to_f2(*(const device bf16x2*)(d_pair_out + off));
      const float2 d_tot = m11_bf2_to_f2(*(const threadgroup bf16x2*)(my_smem + lj * 64u + col));
      const float2 d_pv = m11_round_bf2(dp_out + m11_ln_bwd_dx_64(pv, d_tot, ln_s, p.eps));
      *(device bf16x2*)(d_pair_in + off) = m11_f2_to_bf2(d_pv);
      const float2 ds = m11_eval_drop_bwd(rng_keys, p, t, j, col);
      *(threadgroup bf16x2*)(my_smem + lj * 64u + col) = m11_f2_to_bf2(rv * d_pv * ds);
    } else {
      *(threadgroup bf16x2*)(my_smem + lj * 64u + col) = bf16x2(bf16(0.0f));
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const short2 sc = m11_nax_coord(lane);
  const device bf16* wo = bf16_slab + p.off_w_o;
  device bf16* dst = d_tas_attn + (t * M + i * N) * 64ul;
  for (int c0 = 0; c0 < 64; c0 += 32) {
    frag_f32 acc0 = frag_f32(0.0f), acc1 = frag_f32(0.0f);
    for (int k0 = 0; k0 < 64; k0 += 16) {
      frag_bf16 da, w0, w1;
      m11_load_frag_tg(da, my_smem, 0, k0, 64, sc);
      m11_load_frag_vec(w0, wo, c0, k0, 64, sc);
      m11_load_frag_vec(w1, wo, c0 + 16, k0, 64, sc);
      m11_mma_16x32x16<true>(acc0, acc1, da, w0, w1);
    }
    m11_store_frag_rows(acc0, dst, int(j0), c0, p.N, 64, sc);
    m11_store_frag_rows(acc1, dst, int(j0), c0 + 16, p.N, 64, sc);
  }
}

kernel void m11_post_bwd_m3_wo_c64(
    const device bf16* pair_post [[buffer(0)]],
    const device bf16* d_pair_out [[buffer(1)]],
    const device bf16* d_ln_out [[buffer(2)]],
    const device bf16* col_valid [[buffer(3)]],
    const device bf16* bf16_slab [[buffer(4)]],
    const device float* f32_slab [[buffer(5)]],
    const device uint* rng_keys [[buffer(6)]],
    device bf16* d_pair_in [[buffer(7)]],
    device bf16* d_tae_attn [[buffer(8)]],
    constant M11PostBwdWoParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup bf16 tile[8 * 16 * 64];
  const ulong N = ulong(p.N);
  const ulong M = N * N;
  const ulong t = ulong(tgid.z);
  const ulong i0 = ulong(tgid.x) * 16ul;
  const ulong j0 = ulong(tgid.y) * 8ul;
  const uint col = uint(lane) * 2u;
  const ulong t_rv = p.mask_batched ? t : 0ul;
  const float2 ln_s = *(const device float2*)(f32_slab + p.off_ln_s + col);

  for (uint ip = 0; ip < 2u; ++ip) {
    const uint li = ip * 8u + uint(sg);
    const ulong i = i0 + ulong(li);
    if (i < N) {
      const float2 ds_i = m11_eval_drop_bwd(rng_keys, p, t, i, col);
      for (uint lj = 0; lj < 8u; ++lj) {
        const ulong j = j0 + ulong(lj);
        if (j < N) {
          const ulong row = i * N + j;
          const ulong off = (t * M + row) * 64ul + ulong(col);
          const float2 pv = m11_bf2_to_f2(*(const device bf16x2*)(pair_post + off));
          const float2 dp_out = m11_bf2_to_f2(*(const device bf16x2*)(d_pair_out + off));
          const float2 d_ln = m11_bf2_to_f2(*(const device bf16x2*)(d_ln_out + off));
          const float2 d_pv = m11_round_bf2(dp_out + m11_ln_bwd_dx_64(pv, d_ln, ln_s, p.eps));
          *(device bf16x2*)(d_pair_in + off) = m11_f2_to_bf2(d_pv);
          const float rv = float(col_valid[t_rv * N + j]);
          *(threadgroup bf16x2*)(tile + (lj * 16u + li) * 64u + col) = m11_f2_to_bf2(rv * d_pv * ds_i);
        }
      }
    } else {
      for (uint lj = 0; lj < 8u; ++lj) {
        *(threadgroup bf16x2*)(tile + (lj * 16u + li) * 64u + col) = bf16x2(bf16(0.0f));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint lj = uint(sg);
  const ulong j = j0 + ulong(lj);
  if (j >= N) return;
  threadgroup bf16* my_smem = tile + lj * 16u * 64u;
  const short2 sc = m11_nax_coord(lane);
  const device bf16* wo = bf16_slab + p.off_w_o;
  device bf16* dst = d_tae_attn + (t * M + j * N) * 64ul;
  for (int c0 = 0; c0 < 64; c0 += 32) {
    frag_f32 acc0 = frag_f32(0.0f), acc1 = frag_f32(0.0f);
    for (int k0 = 0; k0 < 64; k0 += 16) {
      frag_bf16 da, w0, w1;
      m11_load_frag_tg(da, my_smem, 0, k0, 64, sc);
      m11_load_frag_vec(w0, wo, c0, k0, 64, sc);
      m11_load_frag_vec(w1, wo, c0 + 16, k0, 64, sc);
      m11_mma_16x32x16<true>(acc0, acc1, da, w0, w1);
    }
    m11_store_frag_rows(acc0, dst, int(i0), c0, p.N, 64, sc);
    m11_store_frag_rows(acc1, dst, int(i0), c0 + 16, p.N, 64, sc);
  }
}

struct M11LnBwdAddParams {
  uint64_t rows;
  uint64_t off_ln_s;
  float eps;
  float _pad;
};

kernel void m11_ln_bwd_add_c64(
    const device bf16* x [[buffer(0)]],
    const device bf16* dy [[buffer(1)]],
    const device bf16* res [[buffer(2)]],
    const device float* f32_slab [[buffer(3)]],
    device bf16* out [[buffer(4)]],
    constant M11LnBwdAddParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  const ulong row = ulong(tgid.x) * 8ul + ulong(sg);
  if (row >= p.rows) return;
  const uint col = uint(lane) * 2u;
  const ulong off = row * 64ul + ulong(col);
  const float2 xv = m11_bf2_to_f2(*(const device bf16x2*)(x + off));
  const float2 dyv = m11_bf2_to_f2(*(const device bf16x2*)(dy + off));
  const float2 rv = m11_bf2_to_f2(*(const device bf16x2*)(res + off));
  const float2 ln_s = *(const device float2*)(f32_slab + p.off_ln_s + col);
  const float2 dx = m11_ln_bwd_dx_64(xv, dyv, ln_s, p.eps);
  *(device bf16x2*)(out + off) = m11_f2_to_bf2(rv + dx);
}
)MSL";

struct M11TaBwdParams {
  int32_t T;
  int32_t N;
  int32_t N_pad;
  int32_t S;
  int32_t mask_batched;
  int32_t mask_aligned4;
  float eps;
  int32_t _pad;
  uint64_t off_ln_s;
  uint64_t off_ln_o;
  uint64_t off_feat_2d_w;
  uint64_t off_w_qkvg;
  uint64_t off_gb;
};
static_assert(sizeof(M11TaBwdParams) == 72, "M11TaBwdParams ABI");

struct M11PostBwdWoParams {
  int32_t T;
  int32_t N;
  int32_t mode;
  int32_t mask_batched;
  int32_t rng_batched;
  int32_t _pad;
  float drop_rate;
  float eps;
  uint64_t off_ln_s;
  uint64_t off_feat_2d_w;
  uint64_t off_w_o;
  uint64_t rng_slot_idx;
};
static_assert(sizeof(M11PostBwdWoParams) == 64, "M11PostBwdWoParams ABI");

struct M11LnBwdAddParams {
  uint64_t rows;
  uint64_t off_ln_s;
  float eps;
  float _pad;
};
static_assert(sizeof(M11LnBwdAddParams) == 24, "M11LnBwdAddParams ABI");

// Shared across all sequential M11D16TaBwdFusedPrimitive calls within a single
// TemplatePairStackBackward invocation so MLX's command buffer retains 1x temp
// footprint instead of 4x (saving ~1.3 GiB at N=640, ~2.0 GiB at N=800).
struct M11BwdScratch {
  bool initialized = false;
  int T = 0, N = 0, N_pad = 0, S = 0;
  std::vector<mx::array> bufs;
};

class M11D16TaBwdFusedPrimitive : public ZeroCopyPrimitive {
 public:
  M11D16TaBwdFusedPrimitive(mx::Stream s, M11TaBwdParams p,
                            bool transpose_in, bool conc,
                            std::shared_ptr<M11BwdScratch> scratch = nullptr)
      : ZeroCopyPrimitive(s), p_(p), transpose_in_(transpose_in), conc_(conc),
        scratch_(std::move(scratch)) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array pair_src = EnsureTpsAligned(enc, stream(), inputs[0], 16, temps);
    mx::array d_attn = EnsureTpsAligned(enc, stream(), inputs[1], 16, temps);
    mx::array y_gated = EnsureTpsAligned(enc, stream(), inputs[2], 16, temps);
    mx::array lse = EnsureTpsAligned(enc, stream(), inputs[3], 16, temps);
    mx::array mask_in = EnsureTpsAligned(enc, stream(), inputs[4], 16, temps);
    mx::array bf16_slab = EnsureTpsAligned(enc, stream(), inputs[5], 16, temps);
    mx::array f32_slab = EnsureTpsAligned(enc, stream(), inputs[6], 16, temps);

    const int T = p_.T, N = p_.N, Np = p_.N_pad, S = p_.S;
    M11TaBwdParams prm = p_;
    prm.mask_aligned4 = ((N & 3) == 0) ? 1 : 0;

    bool reused = false;
    std::vector<mx::array> local_bufs;
    std::vector<mx::array>* bp = &local_bufs;
    if (scratch_) {
      if (scratch_->initialized && scratch_->T == T && scratch_->N == N &&
          scratch_->N_pad == Np && scratch_->S == S &&
          scratch_->bufs.size() == 11) {
        reused = true;
      } else {
        scratch_->bufs.clear();
        scratch_->bufs.reserve(11);
        scratch_->bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, 4, N, N, 16}, mx::bfloat16));
        scratch_->bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, 4, N, N, 16}, mx::bfloat16));
        scratch_->bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, 4, N, N, 16}, mx::bfloat16));
        scratch_->bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, 4, N, N, 16}, mx::bfloat16));
        scratch_->bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, 4, N, N, 2}, mx::float32));
        scratch_->bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, 4, N, Np}, mx::bfloat16));
        scratch_->bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, 4, N, Np}, mx::bfloat16));
        scratch_->bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, 4, N, N, 16}, mx::bfloat16));
        scratch_->bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, 4, N, N, 16}, mx::bfloat16));
        scratch_->bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, 4, N, N, 16}, mx::bfloat16));
        scratch_->bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, S, 4, N, Np}, mx::float32));
        scratch_->T = T; scratch_->N = N; scratch_->N_pad = Np; scratch_->S = S;
        scratch_->initialized = true;
      }
      bp = &scratch_->bufs;
    } else {
      local_bufs.reserve(11);
      local_bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, 4, N, N, 16}, mx::bfloat16));
      local_bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, 4, N, N, 16}, mx::bfloat16));
      local_bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, 4, N, N, 16}, mx::bfloat16));
      local_bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, 4, N, N, 16}, mx::bfloat16));
      local_bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, 4, N, N, 2}, mx::float32));
      local_bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, 4, N, Np}, mx::bfloat16));
      local_bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, 4, N, Np}, mx::bfloat16));
      local_bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, 4, N, N, 16}, mx::bfloat16));
      local_bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, 4, N, N, 16}, mx::bfloat16));
      local_bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, 4, N, N, 16}, mx::bfloat16));
      local_bufs.push_back(ZeroCopyPrimitive::AllocTemp({T, S, 4, N, Np}, mx::float32));
    }
    if (!temps.empty() || reused) enc.barrier();

    mx::array& Q_hm = (*bp)[0];
    mx::array& K_hm = (*bp)[1];
    mx::array& V_hm = (*bp)[2];
    mx::array& G_hm = (*bp)[3];
    mx::array& LDrow = (*bp)[4];
    mx::array& bias = (*bp)[5];
    mx::array& bias_t = (*bp)[6];
    mx::array& dQ_hm = (*bp)[7];
    mx::array& dK_hm = (*bp)[8];
    mx::array& dV_hm = (*bp)[9];
    mx::array& dBslab = (*bp)[10];

    const char* prep_k = transpose_in_ ? "m11_d16_prep_tae" : "m11_d16_prep_tas";
    auto* pso_prep = GetOrCompileKernel(stream(), kM11TpsMslLibName, kM11TpsMslSrc, prep_k);
    SetPso(enc, pso_prep);
    enc.set_input_array(pair_src, 0);
    enc.set_input_array(d_attn, 1);
    enc.set_input_array(y_gated, 2);
    enc.set_input_array(lse, 3);
    enc.set_input_array(bf16_slab, 4);
    enc.set_input_array(f32_slab, 5);
    enc.set_output_array(Q_hm, 6);
    enc.set_output_array(K_hm, 7);
    enc.set_output_array(V_hm, 8);
    enc.set_output_array(G_hm, 9);
    enc.set_output_array(LDrow, 10);
    enc.set_output_array(outputs[0], 11);
    enc.set_output_array(bias, 12);
    enc.set_output_array(bias_t, 13);
    SetBytes(enc, &prm, sizeof(prm), 14);
    DispatchThreadgroups(enc,
                         static_cast<unsigned long>((N + 15) / 16),
                         static_cast<unsigned long>((N + 7) / 8),
                         static_cast<unsigned long>(T), 256, 1, 1);
    enc.barrier();

    // dq_db (writes dQ_hm, dBslab) and dkv (writes dK_hm, dV_hm) have strictly
    // disjoint outputs and share read-only inputs, so running them concurrently
    // by default keeps both pipelines saturated without extra barriers or memory.
    auto* pso_dq = GetOrCompileKernel(stream(), kM11TpsMslLibName, kM11TpsMslSrc,
                                      "m11_d16_dq_db_q1r8_k32");
    SetPso(enc, pso_dq);
    enc.set_input_array(Q_hm, 0);
    enc.set_input_array(K_hm, 1);
    enc.set_input_array(V_hm, 2);
    enc.set_input_array(G_hm, 3);
    enc.set_input_array(lse, 4);
    enc.set_input_array(LDrow, 5);
    enc.set_input_array(mask_in, 6);
    enc.set_input_array(bias, 7);
    enc.set_output_array(dQ_hm, 8);
    enc.set_output_array(dBslab, 9);
    SetBytes(enc, &prm, sizeof(prm), 10);
    DispatchThreadgroups(enc,
                         static_cast<unsigned long>(T * S), 4ul,
                         static_cast<unsigned long>((N + 15) / 16), 256, 1, 1);
    if (!conc_ && N > 256) enc.barrier();

    auto* pso_dkv = GetOrCompileKernel(stream(), kM11TpsMslLibName, kM11TpsMslSrc,
                                       "m11_d16_dkv_k16_bswiz");
    SetPso(enc, pso_dkv);
    enc.set_input_array(Q_hm, 0);
    enc.set_input_array(K_hm, 1);
    enc.set_input_array(V_hm, 2);
    enc.set_input_array(G_hm, 3);
    enc.set_input_array(lse, 4);
    enc.set_input_array(LDrow, 5);
    enc.set_input_array(mask_in, 6);
    enc.set_input_array(bias_t, 7);
    enc.set_output_array(dK_hm, 8);
    enc.set_output_array(dV_hm, 9);
    SetBytes(enc, &prm, sizeof(prm), 10);
    const int nk = (N + 63) / 64;
    DispatchThreadgroups(enc,
                         static_cast<unsigned long>(nk),
                         static_cast<unsigned long>(N),
                         static_cast<unsigned long>(4 * T), 128, 1, 1);
    enc.barrier();

    auto* pso_db = GetOrCompileKernel(stream(), kM11TpsMslLibName, kM11TpsMslSrc, "m11_d16_db_f32");
    const long plane4 = 4L * long(N) * long(Np >> 2);
    const unsigned long red_tgs = static_cast<unsigned long>((plane4 + 255) / 256);
    SetPso(enc, pso_db);
    enc.set_input_array(dBslab, 0);
    enc.set_output_array(outputs[1], 1);
    SetBytes(enc, &prm, sizeof(prm), 2);
    DispatchThreadgroups(enc, red_tgs, static_cast<unsigned long>(T), 1ul, 256, 1, 1);

    auto* pso_ep = GetOrCompileKernel(stream(), kM11TpsMslLibName, kM11TpsMslSrc, "m11_d16_dqkv_add_normed");
    SetPso(enc, pso_ep);
    enc.set_input_array(dQ_hm, 0);
    enc.set_input_array(dK_hm, 1);
    enc.set_input_array(dV_hm, 2);
    enc.set_input_array(bf16_slab, 3);
    enc.set_output_array(outputs[0], 4);
    SetBytes(enc, &prm, sizeof(prm), 5);
    DispatchThreadgroups(enc,
                         static_cast<unsigned long>((N + 63) / 64),
                         static_cast<unsigned long>(N),
                         static_cast<unsigned long>(T), 128, 1, 1);

    if (scratch_) {
      for (const auto& b : scratch_->bufs) {
        enc.add_temporary(mx::array(b));
      }
    } else {
      for (auto& b : local_bufs) {
        enc.add_temporary(std::move(b));
      }
    }
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "M11D16TaBwdFused"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const M11D16TaBwdFusedPrimitive*>(&other);
    return o && transpose_in_ == o->transpose_in_ && conc_ == o->conc_ &&
           scratch_ == o->scratch_ &&
           std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  M11TaBwdParams p_;
  bool transpose_in_;
  bool conc_;
  std::shared_ptr<M11BwdScratch> scratch_;
};

class M11PostBwdWoPrimitive : public ZeroCopyPrimitive {
 public:
  M11PostBwdWoPrimitive(mx::Stream s, M11PostBwdWoParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    const unsigned long T = static_cast<unsigned long>(p_.T);
    const unsigned long N = static_cast<unsigned long>(p_.N);
    if (p_.mode == 2) {
      mx::array pp = EnsureTpsAligned(enc, stream(), inputs[0], 16, temps);
      mx::array dpo = EnsureTpsAligned(enc, stream(), inputs[1], 16, temps);
      mx::array dln = EnsureTpsAligned(enc, stream(), inputs[2], 16, temps);
      mx::array db = EnsureTpsAligned(enc, stream(), inputs[3], 16, temps);
      mx::array rv = EnsureTpsAligned(enc, stream(), inputs[4], 16, temps);
      mx::array bs = EnsureTpsAligned(enc, stream(), inputs[5], 16, temps);
      mx::array fs = EnsureTpsAligned(enc, stream(), inputs[6], 16, temps);
      mx::array rk = EnsureTpsAligned(enc, stream(), inputs[7], 16, temps);
      if (!temps.empty()) enc.barrier();
      auto* pso = GetOrCompileKernel(stream(), kM11TpsMslLibName, kM11TpsMslSrc,
                                     "m11_post_bwd_m2_wo_c64");
      SetPso(enc, pso);
      enc.set_input_array(pp, 0);
      enc.set_input_array(dpo, 1);
      enc.set_input_array(dln, 2);
      enc.set_input_array(db, 3);
      enc.set_input_array(rv, 4);
      enc.set_input_array(bs, 5);
      enc.set_input_array(fs, 6);
      enc.set_input_array(rk, 7);
      enc.set_output_array(outputs[0], 8);
      enc.set_output_array(outputs[1], 9);
      SetBytes(enc, &p_, sizeof(p_), 10);
      DispatchThreadgroups(enc, (N + 7ul) / 8ul, (N + 15ul) / 16ul, T, 256, 1, 1);
    } else {
      mx::array pp = EnsureTpsAligned(enc, stream(), inputs[0], 16, temps);
      mx::array dpo = EnsureTpsAligned(enc, stream(), inputs[1], 16, temps);
      mx::array dln = EnsureTpsAligned(enc, stream(), inputs[2], 16, temps);
      mx::array cv = EnsureTpsAligned(enc, stream(), inputs[3], 16, temps);
      mx::array bs = EnsureTpsAligned(enc, stream(), inputs[4], 16, temps);
      mx::array fs = EnsureTpsAligned(enc, stream(), inputs[5], 16, temps);
      mx::array rk = EnsureTpsAligned(enc, stream(), inputs[6], 16, temps);
      if (!temps.empty()) enc.barrier();
      auto* pso = GetOrCompileKernel(stream(), kM11TpsMslLibName, kM11TpsMslSrc,
                                     "m11_post_bwd_m3_wo_c64");
      SetPso(enc, pso);
      enc.set_input_array(pp, 0);
      enc.set_input_array(dpo, 1);
      enc.set_input_array(dln, 2);
      enc.set_input_array(cv, 3);
      enc.set_input_array(bs, 4);
      enc.set_input_array(fs, 5);
      enc.set_input_array(rk, 6);
      enc.set_output_array(outputs[0], 7);
      enc.set_output_array(outputs[1], 8);
      SetBytes(enc, &p_, sizeof(p_), 9);
      DispatchThreadgroups(enc, (N + 15ul) / 16ul, (N + 7ul) / 8ul, T, 256, 1, 1);
    }
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "M11PostBwdWo"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const M11PostBwdWoPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  M11PostBwdWoParams p_;
};

class M11LnBwdAddPrimitive : public ZeroCopyPrimitive {
 public:
  M11LnBwdAddPrimitive(mx::Stream s, M11LnBwdAddParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array x = EnsureTpsAligned(enc, stream(), inputs[0], 16, temps);
    mx::array dy = EnsureTpsAligned(enc, stream(), inputs[1], 16, temps);
    mx::array res = EnsureTpsAligned(enc, stream(), inputs[2], 16, temps);
    mx::array fs = EnsureTpsAligned(enc, stream(), inputs[3], 16, temps);
    if (!temps.empty()) enc.barrier();
    auto* pso = GetOrCompileKernel(stream(), kM11TpsMslLibName, kM11TpsMslSrc,
                                   "m11_ln_bwd_add_c64");
    SetPso(enc, pso);
    enc.set_input_array(x, 0);
    enc.set_input_array(dy, 1);
    enc.set_input_array(res, 2);
    enc.set_input_array(fs, 3);
    enc.set_output_array(outputs[0], 4);
    SetBytes(enc, &p_, sizeof(p_), 5);
    DispatchThreadgroups(enc, static_cast<unsigned long>((p_.rows + 7ul) / 8ul),
                         1ul, 1ul, 256, 1, 1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "M11LnBwdAddC64"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const M11LnBwdAddPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  M11LnBwdAddParams p_;
};

}  // namespace

bool M7TemplateStackAvailable() {
  return TpsDeviceSupportsBfloat16() &&
         (Metal4NaxAvailable() || SimdgroupFlashAvailable());
}

void ClearTemplateTapeStore() {
  GlobalTemplateTapeStore().Clear();
}

std::vector<mx::array> TemplatePairStackForward(
    const std::vector<mx::array>& inputs,
    const TemplateStackAttrs& attrs) {
  int T = 1, N = 0, Tm = 1;
  bool batched = false, rng_batched = false;
  mx::Dtype orig_dt = mx::bfloat16;
  ValidateCommonInputs(inputs, attrs, "TemplatePairStackForward", false,
                       &T, &N, &batched, &Tm, &rng_batched, &orig_dt);

  const bool apply_out_ln = (attrs.flags & kTmplFlagApplyOutLn) != 0;
  const bool save_tape = (attrs.flags & kTmplFlagSaveTape) != 0;
  const bool consume_once = (attrs.flags & kTmplFlagConsumeOnce) != 0;

  if (N == 0) {
    return {inputs[0], MakeTokenArray(0, 0)};
  }

  const int C = static_cast<int>(kTmplCt);
  const int H = static_cast<int>(kTmplHtri);
  const int D = static_cast<int>(kTmplDtri);
  const int Hpt = static_cast<int>(kTmplHpt);
  const int M = N * N;
  const mx::Shape out_shape = batched ? mx::Shape{T, N, N, C} : mx::Shape{N, N, C};
  const mx::Shape p4_shape{T, N, N, C};

  if (!M7TemplateStackAvailable()) {
    throw std::runtime_error(
        "TemplatePairStackForward requires Apple9+ (M3+) BF16 Metal hardware");
  }
  mx::array pair = mx::reshape(EnsureContiguousZeroOffset(AsContigBf16(inputs[0]), 16), p4_shape);
  mx::array mask_f32 = mx::reshape(AsContigF32(inputs[1]), {Tm, N, N});
  mx::array bf16_slab = mx::reshape(
      EnsureContiguousZeroOffset(inputs[2], 16),
      {static_cast<mx::ShapeElem>(inputs[2].size())});
  mx::array f32_slab = mx::reshape(
      EnsureContiguousZeroOffset(inputs[3], 16),
      {static_cast<mx::ShapeElem>(inputs[3].size())});
  mx::array rng_keys = mx::contiguous(inputs[4]);
  const bool rng_4d = (rng_keys.ndim() == 4);
  const bool eff_use_dropout = ReadUseDropoutU8(inputs[5], attrs.dropout_rate);
  const float eff_dr = eff_use_dropout ? attrs.dropout_rate : 0.0f;
  const float eps = attrs.eps;
  mx::array eps_arr = mx::reshape(mx::array(eps, mx::float32), {1});
  mx::array pair_mask_bf16 = mx::astype(mask_f32, mx::bfloat16);
  const bool mask_batched = (Tm > 1);

  auto [safe_row_bias, pair_row_valid] = BuildSafeMaskBias(mask_f32, Tm, N, N);
  mx::array mask_t = mx::swapaxes(mask_f32, 1, 2);
  auto [safe_col_bias, pair_col_valid] = BuildSafeMaskBias(mask_t, Tm, N, N);

  const bool save_tm = save_tape && ShouldSaveTriMulTape(T, N);
  TemplateTapeEntry tape_entry;
  if (save_tape) {
    tape_entry.num_blocks = static_cast<int>(attrs.num_blocks);
    tape_entry.T = T;
    tape_entry.N = N;
    tape_entry.apply_out_ln = apply_out_ln;
    tape_entry.consume_once = consume_once;
    tape_entry.blocks.resize(static_cast<size_t>(attrs.num_blocks));
  }
  std::vector<mx::array> eval_list;

  auto stream = mx::default_stream(mx::Device::gpu);
  mx::array empty_u32 = mx::zeros({4}, mx::uint32);

  for (int64_t b = 0; b < attrs.num_blocks; ++b) {
    const int64_t b_bf16 = b * kTmplBf16Off.stride;
    const int64_t b_f32 = b * kTmplF32Off.stride;
    mx::array rng_b = eff_dr > 0.0f
                          ? EnsureContiguousZeroOffset(
                                SliceRngBlock(rng_keys, b, rng_4d), 16)
                          : empty_u32;
    TemplateBlockTape* bt = save_tape ? &tape_entry.blocks[static_cast<size_t>(b)] : nullptr;
    if (bt) bt->pair_in = pair;

    // Input LayerNorm for TriMulOutgoing
    mx::array tmo_in_s = SliceF32(f32_slab, b_f32, kTmplF32Off.tm_out_in_ln_s, {C});
    mx::array tmo_in_o = SliceF32(f32_slab, b_f32, kTmplF32Off.tm_out_in_ln_o, {C});
    auto tm_out_ln_res = HaikuLayerNormForward({pair, tmo_in_s, tmo_in_o, eps_arr});
    mx::array tm_out_ln = tm_out_ln_res[0];
    if (save_tape && b == 0) {
      tape_entry.tm0_ln_stats = tm_out_ln_res[1];
      eval_list.push_back(tm_out_ln_res[1]);
    }

    // 1. TriangleMultiplicationOutgoing (C=64, per_row drop, slot 1)
    mx::array tmo_w_pg4 = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.tm_out_w_pg4, {C, 4 * C});
    mx::array tmo_b_pg4 = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.tm_out_b_pg4, {4 * C});
    mx::array tmo_w_o = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.tm_out_w_o, {C, C});
    mx::array tmo_w_go = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.tm_out_w_go, {C, C});
    mx::array tmo_c_s = SliceF32(f32_slab, b_f32, kTmplF32Off.tm_out_c_ln_s, {C});
    mx::array tmo_c_o = SliceF32(f32_slab, b_f32, kTmplF32Off.tm_out_c_ln_o, {C});

    auto tmo_res = TriMulV2Forward(
        {tm_out_ln, pair_mask_bf16, tmo_w_pg4, tmo_b_pg4, tmo_c_s, tmo_c_o},
        /*incoming=*/false, /*has_b_pg4=*/true, /*has_ln_offset=*/true, eps,
        /*nosave=*/!save_tm);
    mx::array tmo_out_pre = mx::reshape(
        mx::matmul(mx::reshape(tmo_res[0], {T * M, C}), tmo_w_o), p4_shape);
    mx::array tmo_gate_pre = mx::reshape(
        mx::matmul(mx::reshape(tm_out_ln, {T * M, C}), tmo_w_go), p4_shape);
    TpsPostFwdParams pm0{};
    pm0.N = N; pm0.T = T; pm0.mode = 0;
    pm0.mask_batched = mask_batched ? 1 : 0;
    pm0.rng_batched = rng_batched ? 1 : 0;
    pm0.drop_rate = eff_dr; pm0.eps = eps;
    pm0.off_b_o = static_cast<uint64_t>(b_f32 + kTmplF32Off.tm_out_b_o);
    pm0.off_b_go = static_cast<uint64_t>(b_f32 + kTmplF32Off.tm_out_b_go);
    pm0.off_ln_s = static_cast<uint64_t>(b_f32 + kTmplF32Off.tm_in_in_ln_s);
    pm0.off_ln_o = static_cast<uint64_t>(b_f32 + kTmplF32Off.tm_in_in_ln_o);
    pm0.rng_slot_idx = kTmplSlotTmOut;
    auto post_tmo = mx::array::make_arrays(
        {p4_shape, p4_shape}, {mx::bfloat16, mx::bfloat16},
        std::make_shared<TpsPairPostFwdPrimitive>(stream, pm0),
        {pair, tmo_out_pre, tmo_gate_pre, bf16_slab, f32_slab, rng_b});
    pair = post_tmo[0];
    mx::array tm_in_ln = post_tmo[1];
    if (bt) {
      bt->pair_after_tmo = pair;
      if (save_tm) {
        bt->tmo_at = tmo_res[1];
        bt->tmo_bt = tmo_res[2];
        bt->tmo_yt = tmo_res[3];
        bt->tmo_ln_stats = tmo_res[4];
      }
    }

    // 2. TriangleMultiplicationIncoming (C=64, per_row drop, slot 2)
    mx::array tmi_w_pg4 = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.tm_in_w_pg4, {C, 4 * C});
    mx::array tmi_b_pg4 = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.tm_in_b_pg4, {4 * C});
    mx::array tmi_w_o = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.tm_in_w_o, {C, C});
    mx::array tmi_w_go = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.tm_in_w_go, {C, C});
    mx::array tmi_c_s = SliceF32(f32_slab, b_f32, kTmplF32Off.tm_in_c_ln_s, {C});
    mx::array tmi_c_o = SliceF32(f32_slab, b_f32, kTmplF32Off.tm_in_c_ln_o, {C});

    auto tmi_res = TriMulV2Forward(
        {tm_in_ln, pair_mask_bf16, tmi_w_pg4, tmi_b_pg4, tmi_c_s, tmi_c_o},
        /*incoming=*/true, /*has_b_pg4=*/true, /*has_ln_offset=*/true, eps,
        /*nosave=*/!save_tm);
    mx::array tmi_out_pre = mx::reshape(
        mx::matmul(mx::reshape(tmi_res[0], {T * M, C}), tmi_w_o), p4_shape);
    mx::array tmi_gate_pre = mx::reshape(
        mx::matmul(mx::reshape(tm_in_ln, {T * M, C}), tmi_w_go), p4_shape);
    TpsPostFwdParams pm1{};
    pm1.N = N; pm1.T = T; pm1.mode = 1;
    pm1.mask_batched = mask_batched ? 1 : 0;
    pm1.rng_batched = rng_batched ? 1 : 0;
    pm1.drop_rate = eff_dr; pm1.eps = eps;
    pm1.off_b_o = static_cast<uint64_t>(b_f32 + kTmplF32Off.tm_in_b_o);
    pm1.off_b_go = static_cast<uint64_t>(b_f32 + kTmplF32Off.tm_in_b_go);
    pm1.off_ln_s = static_cast<uint64_t>(b_f32 + kTmplF32Off.ta_start_ln_s);
    pm1.off_ln_o = static_cast<uint64_t>(b_f32 + kTmplF32Off.ta_start_ln_o);
    pm1.off_feat_2d_w = static_cast<uint64_t>(b_bf16 + kTmplBf16Off.ta_start_feat_2d_w);
    pm1.rng_slot_idx = kTmplSlotTmIn;
    auto post_tmi = mx::array::make_arrays(
        {p4_shape, p4_shape, mx::Shape{T, H, N, N}},
        {mx::bfloat16, mx::bfloat16, mx::bfloat16},
        std::make_shared<TpsPairPostFwdPrimitive>(stream, pm1),
        {pair, tmi_out_pre, tmi_gate_pre, bf16_slab, f32_slab, rng_b});
    pair = post_tmi[0];
    mx::array tas_ln = post_tmi[1];
    mx::array tas_bias = post_tmi[2];
    if (bt) {
      bt->pair_after_tmi = pair;
      if (save_tm) {
        bt->tmi_at = tmi_res[1];
        bt->tmi_bt = tmi_res[2];
        bt->tmi_yt = tmi_res[3];
        bt->tmi_ln_stats = tmi_res[4];
      }
    }

    // 3. TriangleAttentionStartingNode (H=4, D=16, per_row drop, slot 3)
    mx::array tas_w_qkvg = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.ta_start_w_qkvg, {C, 4 * C});
    mx::array tas_gb = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.ta_start_gb, {H, D});
    mx::array tas_w_o = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.ta_start_w_o, {C, C});
    mx::array tas_qkvg = mx::reshape(
        mx::matmul(mx::reshape(tas_ln, {T * M, C}), tas_w_qkvg),
        {T, N, N, 4, H, D});
    auto tas_res = FlashTriAttnQkvgBatchedForward(
        {EnsureContiguousZeroOffset(tas_qkvg, 16), tas_gb,
         EnsureContiguousZeroOffset(safe_row_bias, 16),
         EnsureContiguousZeroOffset(tas_bias, 16)});
    mx::array tas_out_pre = mx::reshape(
        mx::matmul(mx::reshape(tas_res[0], {T * M, C}), tas_w_o), p4_shape);
    TpsPostFwdParams pm2{};
    pm2.N = N; pm2.T = T; pm2.mode = 2;
    pm2.mask_batched = mask_batched ? 1 : 0;
    pm2.rng_batched = rng_batched ? 1 : 0;
    pm2.drop_rate = eff_dr; pm2.eps = eps;
    pm2.off_b_o = static_cast<uint64_t>(b_f32 + kTmplF32Off.ta_start_b_o);
    pm2.off_ln_s = static_cast<uint64_t>(b_f32 + kTmplF32Off.ta_end_ln_s);
    pm2.off_ln_o = static_cast<uint64_t>(b_f32 + kTmplF32Off.ta_end_ln_o);
    pm2.off_feat_2d_w = static_cast<uint64_t>(b_bf16 + kTmplBf16Off.ta_end_feat_2d_w);
    pm2.rng_slot_idx = kTmplSlotTaStart;
    auto post_tas = mx::array::make_arrays(
        {p4_shape, p4_shape, mx::Shape{T, H, N, N}},
        {mx::bfloat16, mx::bfloat16, mx::bfloat16},
        std::make_shared<TpsPairPostFwdPrimitive>(stream, pm2),
        {pair, tas_out_pre, pair_row_valid, bf16_slab, f32_slab, rng_b});
    pair = post_tas[0];
    mx::array tae_ln_t = post_tas[1];
    mx::array tae_bias_t = post_tas[2];
    if (bt) {
      bt->pair_after_tas = pair;
      bt->ta_start_out = tas_res[0];
      bt->ta_start_lse = tas_res[1];
    }

    // 4. TriangleAttentionEndingNode (H=4, D=16, per_col drop, slot 4)
    mx::array tae_w_qkvg = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.ta_end_w_qkvg, {C, 4 * C});
    mx::array tae_gb = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.ta_end_gb, {H, D});
    mx::array tae_w_o = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.ta_end_w_o, {C, C});
    mx::array tae_qkvg = mx::reshape(
        mx::matmul(mx::reshape(tae_ln_t, {T * M, C}), tae_w_qkvg),
        {T, N, N, 4, H, D});
    auto tae_res = FlashTriAttnQkvgBatchedForward(
        {EnsureContiguousZeroOffset(tae_qkvg, 16), tae_gb,
         EnsureContiguousZeroOffset(safe_col_bias, 16),
         EnsureContiguousZeroOffset(tae_bias_t, 16)});
    mx::array tae_out_t = mx::reshape(
        mx::matmul(mx::reshape(tae_res[0], {T * M, C}), tae_w_o), p4_shape);
    if (bt) {
      bt->ta_end_out = tae_res[0];
      bt->ta_end_lse = tae_res[1];
    }
    TpsPostFwdParams pm3{};
    pm3.N = N; pm3.T = T; pm3.mode = 3;
    pm3.mask_batched = mask_batched ? 1 : 0;
    pm3.rng_batched = rng_batched ? 1 : 0;
    pm3.drop_rate = eff_dr; pm3.eps = eps;
    pm3.off_b_o = static_cast<uint64_t>(b_f32 + kTmplF32Off.ta_end_b_o);
    pm3.off_ln_s = static_cast<uint64_t>(b_f32 + kTmplF32Off.pair_trans_ln_s);
    pm3.off_ln_o = static_cast<uint64_t>(b_f32 + kTmplF32Off.pair_trans_ln_o);
    pm3.rng_slot_idx = kTmplSlotTaEnd;
    auto post_tae = mx::array::make_arrays(
        {p4_shape, p4_shape}, {mx::bfloat16, mx::bfloat16},
        std::make_shared<TpsPairPostFwdPrimitive>(stream, pm3),
        {pair, tae_out_t, pair_col_valid, f32_slab, rng_b});
    pair = post_tae[0];
    mx::array pt_ln = post_tae[1];
    if (bt) {
      bt->pair_after_tae = pair;
    }

    // 5. PairTransition (C=64, H=128, dropout_rate=0.0)
    mx::array pt_w1 = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.pair_trans_w1, {C, Hpt});
    mx::array pt_b1 = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.pair_trans_b1, {Hpt});
    mx::array pt_w2 = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.pair_trans_w2, {Hpt, C});
    mx::array pt_b2 = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.pair_trans_b2, {C});
    auto pt_res = PairTransitionAddResForward(
        {pt_ln, pt_w1, pt_b1, pt_w2, pt_b2, pair}, /*need_mask=*/save_tape);
    pair = pt_res[0];
    if (bt) {
      bt->pt_relu_mask_u32 = pt_res[1];
      eval_list.push_back(*bt->pair_in);
      eval_list.push_back(*bt->pair_after_tmo);
      eval_list.push_back(*bt->pair_after_tmi);
      eval_list.push_back(*bt->pair_after_tas);
      eval_list.push_back(*bt->pair_after_tae);
      eval_list.push_back(*bt->ta_start_out);
      eval_list.push_back(*bt->ta_start_lse);
      eval_list.push_back(*bt->ta_end_out);
      eval_list.push_back(*bt->ta_end_lse);
      eval_list.push_back(*bt->pt_relu_mask_u32);
      if (save_tm) {
        eval_list.push_back(*bt->tmo_at);
        eval_list.push_back(*bt->tmo_bt);
        eval_list.push_back(*bt->tmo_yt);
        eval_list.push_back(*bt->tmo_ln_stats);
        eval_list.push_back(*bt->tmi_at);
        eval_list.push_back(*bt->tmi_bt);
        eval_list.push_back(*bt->tmi_yt);
        eval_list.push_back(*bt->tmi_ln_stats);
      }
    }
  }

  // Output LayerNorm (applied ONCE after all blocks, before template averaging)
  if (apply_out_ln) {
    const int64_t out_ln_base = attrs.num_blocks * kTmplF32Off.stride;
    mx::array out_ln_s = SliceF32(f32_slab, out_ln_base, 0, {C});
    mx::array out_ln_o = SliceF32(f32_slab, out_ln_base, C, {C});
    if (save_tape) tape_entry.pre_out_ln = pair;
    auto out_ln_res = HaikuLayerNormForward({pair, out_ln_s, out_ln_o, eps_arr});
    pair = out_ln_res[0];
    if (save_tape) {
      tape_entry.out_ln_stats = out_ln_res[1];
      eval_list.push_back(*tape_entry.pre_out_ln);
      eval_list.push_back(*tape_entry.out_ln_stats);
    }
  }

  mx::array out = mx::reshape(pair, out_shape);
  if (orig_dt != mx::bfloat16) out = mx::astype(out, orig_dt);

  if (save_tape) {
    tape_entry.approx_bytes = ComputeTemplateTapeBytes(tape_entry);
    eval_list.push_back(out);
    mx::async_eval(eval_list);
    auto [tid, epoch] = GlobalTemplateTapeStore().Register(std::move(tape_entry));
    return {out, MakeTokenArray(tid, epoch)};
  }
  return {out, MakeTokenArray(0, 0)};
}

std::vector<mx::array> TemplatePairStackBackward(
    const std::vector<mx::array>& inputs,
    const TemplateStackAttrs& attrs) {
  int T = 1, N = 0, Tm = 1;
  bool batched = false, rng_batched = false;
  mx::Dtype orig_dt = mx::bfloat16;
  ValidateCommonInputs(inputs, attrs, "TemplatePairStackBackward", true,
                       &T, &N, &batched, &Tm, &rng_batched, &orig_dt);

  const int C = static_cast<int>(kTmplCt);
  const int H = static_cast<int>(kTmplHtri);
  const int D = static_cast<int>(kTmplDtri);
  const int Hpt = static_cast<int>(kTmplHpt);
  const int M = N * N;
  const mx::Shape out_shape = batched ? mx::Shape{T, N, N, C} : mx::Shape{N, N, C};
  const mx::Shape p4_shape{T, N, N, C};

  if (N == 0) {
    return {inputs[0]};
  }

  auto [tid, epoch] = ReadTokenArray(inputs[6]);
  auto entry = GlobalTemplateTapeStore().Acquire(tid, epoch);
  if (!entry || entry->num_blocks != attrs.num_blocks ||
      entry->T != T || entry->N != N) {
    throw std::runtime_error(
        "TemplatePairStackBackward: missing or expired tape entry");
  }
  struct TapeReleaseGuard {
    uint64_t tid;
    uint64_t epoch;
    bool active;
    ~TapeReleaseGuard() {
      if (active) GlobalTemplateTapeStore().Release(tid, epoch);
    }
  } release_guard{
      tid, epoch,
      entry->consume_once && entry->approx_bytes > (64ULL << 20)};

  if (!M7TemplateStackAvailable()) {
    throw std::runtime_error(
        "TemplatePairStackBackward requires Apple9+ (M3+) BF16 Metal hardware");
  }
  mx::array dp = mx::reshape(EnsureContiguousZeroOffset(AsContigBf16(inputs[0]), 16), p4_shape);
  mx::array mask_f32 = mx::reshape(AsContigF32(inputs[1]), {Tm, N, N});
  mx::array bf16_slab = mx::reshape(
      EnsureContiguousZeroOffset(inputs[2], 16),
      {static_cast<mx::ShapeElem>(inputs[2].size())});
  mx::array f32_slab = mx::reshape(
      EnsureContiguousZeroOffset(inputs[3], 16),
      {static_cast<mx::ShapeElem>(inputs[3].size())});
  mx::array rng_keys = mx::contiguous(inputs[4]);
  const bool rng_4d = (rng_keys.ndim() == 4);
  const bool eff_use_dropout = ReadUseDropoutU8(inputs[5], attrs.dropout_rate);
  const float eff_dr = eff_use_dropout ? attrs.dropout_rate : 0.0f;
  const float eps = attrs.eps;
  mx::array eps_arr = mx::reshape(mx::array(eps, mx::float32), {1});
  mx::array pair_mask_bf16 = mx::astype(mask_f32, mx::bfloat16);
  const bool mask_batched = (Tm > 1);

  auto [safe_row_bias, pair_row_valid] = BuildSafeMaskBias(mask_f32, Tm, N, N);
  mx::array mask_t = mx::swapaxes(mask_f32, 1, 2);
  auto [safe_col_bias, pair_col_valid] = BuildSafeMaskBias(mask_t, Tm, N, N);

  auto stream = mx::default_stream(mx::Device::gpu);
  mx::array empty_u32 = mx::zeros({4}, mx::uint32);
  mx::array dummy_bf16 = mx::zeros({16}, mx::bfloat16);

  // Backward through optional output_layer_norm
  if (entry->apply_out_ln) {
    const int64_t out_ln_base = attrs.num_blocks * kTmplF32Off.stride;
    mx::array out_ln_s = SliceF32(f32_slab, out_ln_base, 0, {C});
    dp = HaikuLayerNormBackward(
        {*entry->pre_out_ln, out_ln_s, *entry->out_ln_stats, dp},
        /*need_param_grads=*/false)[0];
  }

  auto m11_scratch = std::make_shared<M11BwdScratch>();
  for (int64_t b = attrs.num_blocks - 1; b >= 0; --b) {
    const int64_t b_bf16 = b * kTmplBf16Off.stride;
    const int64_t b_f32 = b * kTmplF32Off.stride;
    const TemplateBlockTape& tape = entry->blocks[static_cast<size_t>(b)];
    mx::array rng_b = eff_dr > 0.0f
                          ? EnsureContiguousZeroOffset(
                                SliceRngBlock(rng_keys, b, rng_4d), 16)
                          : empty_u32;

    mx::array pair_in = *tape.pair_in;
    mx::array pair_after_tmo = *tape.pair_after_tmo;
    mx::array pair_after_tmi = *tape.pair_after_tmi;
    mx::array pair_after_tas = *tape.pair_after_tas;
    mx::array pair_after_tae = *tape.pair_after_tae;
    mx::array ta_start_out = *tape.ta_start_out;
    mx::array ta_start_lse = *tape.ta_start_lse;
    mx::array ta_end_out = *tape.ta_end_out;
    mx::array ta_end_lse = *tape.ta_end_lse;
    mx::array pt_mask = *tape.pt_relu_mask_u32;

    // 5. PairTransition backward
    // Note: PairTransitionAddResBackward(need_weight_grads=false) never reads
    // xs[1] (x_normed); avoid the dead HaikuLayerNormForward(pair_after_tae)
    // when M11 is enabled.
    mx::array pt_w1 = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.pair_trans_w1, {C, Hpt});
    mx::array pt_w2 = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.pair_trans_w2, {Hpt, C});
    const bool use_m11_nax = Metal4NaxAvailable() && M11Tmpl64EnvEnabled();
    const bool use_m11_post = use_m11_nax && M11Tmpl64PostEnvEnabled();
    const bool use_m11_ta_bwd =
        use_m11_nax && M11Tmpl64BwdPrepEnvEnabled(T, N) && (N >= 16);
    const bool m11_conc = M11Tmpl64ConcEnvEnabled();
    const int m11_nbg = (N + 7) / 8;
    const int m11_n_pad = (N + 3) & ~3;
    const int m11_slabs = use_m11_ta_bwd ? M11Tmpl64DbSlabs(m11_nbg, T, H, N, m11_n_pad) : 0;

    mx::array pt_x_dummy = dp;
    if (!use_m11_post) {
      mx::array pt_ln_s = SliceF32(f32_slab, b_f32, kTmplF32Off.pair_trans_ln_s, {C});
      mx::array pt_ln_o = SliceF32(f32_slab, b_f32, kTmplF32Off.pair_trans_ln_o, {C});
      pt_x_dummy = HaikuLayerNormForward(
          {pair_after_tae, pt_ln_s, pt_ln_o, eps_arr})[0];
    }
    mx::array d_pt_ln = PairTransitionAddResBackward(
        {dp, pt_x_dummy, pt_w1, pt_w2, pt_mask},
        /*need_weight_grads=*/false,
        /*emit_weight_grad_slots=*/false)[0];

    // 4. TriangleAttentionEndingNode backward + PostOpBwd(mode=3)
    mx::array d_tae_attn = dummy_bf16;
    if (use_m11_post) {
      M11PostBwdWoParams p3{};
      p3.T = T; p3.N = N; p3.mode = 3;
      p3.mask_batched = mask_batched ? 1 : 0;
      p3.rng_batched = rng_batched ? 1 : 0;
      p3.drop_rate = eff_dr; p3.eps = eps;
      p3.off_ln_s = static_cast<uint64_t>(b_f32 + kTmplF32Off.pair_trans_ln_s);
      p3.off_w_o = static_cast<uint64_t>(b_bf16 + kTmplBf16Off.ta_end_w_o);
      p3.rng_slot_idx = kTmplSlotTaEnd;
      auto post3 = mx::array::make_arrays(
          {p4_shape, p4_shape}, {mx::bfloat16, mx::bfloat16},
          std::make_shared<M11PostBwdWoPrimitive>(stream, p3),
          {pair_after_tae, dp, d_pt_ln, pair_col_valid, bf16_slab, f32_slab, rng_b});
      dp = post3[0];
      d_tae_attn = post3[1];
    } else {
      TpsPostBwdParams pb3{};
      pb3.T = T; pb3.N = N; pb3.mode = 3;
      pb3.mask_batched = mask_batched ? 1 : 0;
      pb3.rng_batched = rng_batched ? 1 : 0;
      pb3.drop_rate = eff_dr; pb3.eps = eps;
      pb3.off_ln_s = static_cast<uint64_t>(b_f32 + kTmplF32Off.pair_trans_ln_s);
      pb3.rng_slot_idx = kTmplSlotTaEnd;
      auto post3 = mx::array::make_arrays(
          {p4_shape, p4_shape}, {mx::bfloat16, mx::bfloat16},
          std::make_shared<TpsPairPostBwdPrimitive>(stream, pb3),
          {pair_after_tae, dp, d_pt_ln, pair_col_valid, f32_slab, rng_b});
      dp = post3[0];
      mx::array tae_w_o = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.ta_end_w_o, {C, C});
      d_tae_attn = mx::reshape(
          mx::matmul(mx::reshape(post3[1], {T * M, C}), mx::transpose(tae_w_o)),
          p4_shape);
    }

    mx::array d_tae_ln_t = dummy_bf16, d_tae_bias_t = dummy_bf16;
    if (use_m11_ta_bwd && m11_slabs > 0) {
      M11TaBwdParams tp{};
      tp.T = T; tp.N = N; tp.N_pad = m11_n_pad; tp.S = m11_slabs;
      tp.mask_batched = mask_batched ? 1 : 0;
      tp.eps = eps;
      tp.off_ln_s = static_cast<uint64_t>(b_f32 + kTmplF32Off.ta_end_ln_s);
      tp.off_ln_o = static_cast<uint64_t>(b_f32 + kTmplF32Off.ta_end_ln_o);
      tp.off_feat_2d_w = static_cast<uint64_t>(b_bf16 + kTmplBf16Off.ta_end_feat_2d_w);
      tp.off_w_qkvg = static_cast<uint64_t>(b_bf16 + kTmplBf16Off.ta_end_w_qkvg);
      tp.off_gb = static_cast<uint64_t>(b_bf16 + kTmplBf16Off.ta_end_gb);
      auto tae_out = mx::array::make_arrays(
          {p4_shape, mx::Shape{T, H, N, N}}, {mx::bfloat16, mx::bfloat16},
          std::make_shared<M11D16TaBwdFusedPrimitive>(
              stream, tp, /*transpose_in=*/true, m11_conc, m11_scratch),
          {pair_after_tas, d_tae_attn, ta_end_out, ta_end_lse, safe_col_bias,
           bf16_slab, f32_slab});
      d_tae_ln_t = tae_out[0];
      d_tae_bias_t = tae_out[1];
    } else {
      mx::array tae_ln_s = SliceF32(f32_slab, b_f32, kTmplF32Off.ta_end_ln_s, {C});
      mx::array tae_ln_o = SliceF32(f32_slab, b_f32, kTmplF32Off.ta_end_ln_o, {C});
      mx::array tae_fw = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.ta_end_feat_2d_w, {C, H});
      mx::array tae_ln_t = EnsureContiguousZeroOffset(
          mx::swapaxes(
              HaikuLayerNormForward({pair_after_tas, tae_ln_s, tae_ln_o, eps_arr})[0],
              1, 2),
          16);
      mx::array tae_bias_t = mx::transpose(
          mx::reshape(mx::matmul(mx::reshape(tae_ln_t, {T * M, C}), tae_fw),
                      {T, N, N, H}),
          {0, 3, 1, 2});
      mx::array tae_w_qkvg = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.ta_end_w_qkvg, {C, 4 * C});
      mx::array tae_gb = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.ta_end_gb, {H, D});
      mx::array tae_qkvg = mx::reshape(
          mx::matmul(mx::reshape(tae_ln_t, {T * M, C}), tae_w_qkvg),
          {T, N, N, 4, H, D});
      auto tae_bwd = FlashTriAttnQkvgBatchedBackward(
          {EnsureContiguousZeroOffset(tae_qkvg, 16), tae_gb, ta_end_out,
           ta_end_lse, EnsureContiguousZeroOffset(mx::reshape(d_tae_attn, {T, N, N, H, D}), 16),
           EnsureContiguousZeroOffset(safe_col_bias, 16),
           EnsureContiguousZeroOffset(tae_bias_t, 16)});
      d_tae_ln_t = mx::reshape(
          mx::matmul(mx::reshape(tae_bwd[0], {T * M, 4 * C}),
                     mx::transpose(tae_w_qkvg)),
          p4_shape);
      d_tae_bias_t = tae_bwd[1];
    }

    // 3. TriangleAttentionStartingNode backward + PostOpBwd(mode=2)
    mx::array d_tas_attn = dummy_bf16;
    if (use_m11_post) {
      M11PostBwdWoParams p2{};
      p2.T = T; p2.N = N; p2.mode = 2;
      p2.mask_batched = mask_batched ? 1 : 0;
      p2.rng_batched = rng_batched ? 1 : 0;
      p2.drop_rate = eff_dr; p2.eps = eps;
      p2.off_ln_s = static_cast<uint64_t>(b_f32 + kTmplF32Off.ta_end_ln_s);
      p2.off_feat_2d_w = static_cast<uint64_t>(b_bf16 + kTmplBf16Off.ta_end_feat_2d_w);
      p2.off_w_o = static_cast<uint64_t>(b_bf16 + kTmplBf16Off.ta_start_w_o);
      p2.rng_slot_idx = kTmplSlotTaStart;
      auto post2 = mx::array::make_arrays(
          {p4_shape, p4_shape}, {mx::bfloat16, mx::bfloat16},
          std::make_shared<M11PostBwdWoPrimitive>(stream, p2),
          {pair_after_tas, dp, d_tae_ln_t, d_tae_bias_t, pair_row_valid,
           bf16_slab, f32_slab, rng_b});
      dp = post2[0];
      d_tas_attn = post2[1];
    } else {
      TpsPostBwdParams pb2{};
      pb2.T = T; pb2.N = N; pb2.mode = 2;
      pb2.mask_batched = mask_batched ? 1 : 0;
      pb2.rng_batched = rng_batched ? 1 : 0;
      pb2.drop_rate = eff_dr; pb2.eps = eps;
      pb2.off_ln_s = static_cast<uint64_t>(b_f32 + kTmplF32Off.ta_end_ln_s);
      pb2.off_feat_2d_w = static_cast<uint64_t>(b_bf16 + kTmplBf16Off.ta_end_feat_2d_w);
      pb2.rng_slot_idx = kTmplSlotTaStart;
      auto post2 = mx::array::make_arrays(
          {p4_shape, p4_shape}, {mx::bfloat16, mx::bfloat16},
          std::make_shared<TpsPairPostBwdPrimitive>(stream, pb2),
          {pair_after_tas, dp, d_tae_ln_t, d_tae_bias_t, pair_row_valid,
           bf16_slab, f32_slab, rng_b});
      dp = post2[0];
      mx::array tas_w_o = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.ta_start_w_o, {C, C});
      d_tas_attn = mx::reshape(
          mx::matmul(mx::reshape(post2[1], {T * M, C}), mx::transpose(tas_w_o)),
          p4_shape);
    }

    mx::array d_tas_ln = dummy_bf16, d_tas_bias = dummy_bf16;
    if (use_m11_ta_bwd && m11_slabs > 0) {
      M11TaBwdParams tp{};
      tp.T = T; tp.N = N; tp.N_pad = m11_n_pad; tp.S = m11_slabs;
      tp.mask_batched = mask_batched ? 1 : 0;
      tp.eps = eps;
      tp.off_ln_s = static_cast<uint64_t>(b_f32 + kTmplF32Off.ta_start_ln_s);
      tp.off_ln_o = static_cast<uint64_t>(b_f32 + kTmplF32Off.ta_start_ln_o);
      tp.off_feat_2d_w = static_cast<uint64_t>(b_bf16 + kTmplBf16Off.ta_start_feat_2d_w);
      tp.off_w_qkvg = static_cast<uint64_t>(b_bf16 + kTmplBf16Off.ta_start_w_qkvg);
      tp.off_gb = static_cast<uint64_t>(b_bf16 + kTmplBf16Off.ta_start_gb);
      auto tas_out = mx::array::make_arrays(
          {p4_shape, mx::Shape{T, H, N, N}}, {mx::bfloat16, mx::bfloat16},
          std::make_shared<M11D16TaBwdFusedPrimitive>(
              stream, tp, /*transpose_in=*/false, m11_conc, m11_scratch),
          {pair_after_tmi, d_tas_attn, ta_start_out, ta_start_lse, safe_row_bias,
           bf16_slab, f32_slab});
      d_tas_ln = tas_out[0];
      d_tas_bias = tas_out[1];
    } else {
      mx::array tas_ln_s = SliceF32(f32_slab, b_f32, kTmplF32Off.ta_start_ln_s, {C});
      mx::array tas_ln_o = SliceF32(f32_slab, b_f32, kTmplF32Off.ta_start_ln_o, {C});
      mx::array tas_fw = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.ta_start_feat_2d_w, {C, H});
      mx::array tas_ln = HaikuLayerNormForward(
          {pair_after_tmi, tas_ln_s, tas_ln_o, eps_arr})[0];
      mx::array tas_bias = mx::transpose(
          mx::reshape(mx::matmul(mx::reshape(tas_ln, {T * M, C}), tas_fw),
                      {T, N, N, H}),
          {0, 3, 1, 2});
      mx::array tas_w_qkvg = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.ta_start_w_qkvg, {C, 4 * C});
      mx::array tas_gb = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.ta_start_gb, {H, D});
      mx::array tas_qkvg = mx::reshape(
          mx::matmul(mx::reshape(tas_ln, {T * M, C}), tas_w_qkvg),
          {T, N, N, 4, H, D});
      auto tas_bwd = FlashTriAttnQkvgBatchedBackward(
          {EnsureContiguousZeroOffset(tas_qkvg, 16), tas_gb, ta_start_out,
           ta_start_lse, EnsureContiguousZeroOffset(mx::reshape(d_tas_attn, {T, N, N, H, D}), 16),
           EnsureContiguousZeroOffset(safe_row_bias, 16),
           EnsureContiguousZeroOffset(tas_bias, 16)});
      d_tas_ln = mx::reshape(
          mx::matmul(mx::reshape(tas_bwd[0], {T * M, 4 * C}),
                     mx::transpose(tas_w_qkvg)),
          p4_shape);
      d_tas_bias = tas_bwd[1];
    }

    // 2. TriangleMultiplicationIncoming backward + PostOpBwd(mode=1)
    mx::array tmi_in_s = SliceF32(f32_slab, b_f32, kTmplF32Off.tm_in_in_ln_s, {C});
    mx::array tmi_in_o = SliceF32(f32_slab, b_f32, kTmplF32Off.tm_in_in_ln_o, {C});
    mx::array tmi_ln = HaikuLayerNormForward(
        {pair_after_tmo, tmi_in_s, tmi_in_o, eps_arr})[0];
    mx::array tmi_w_pg4 = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.tm_in_w_pg4, {C, 4 * C});
    mx::array tmi_b_pg4 = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.tm_in_b_pg4, {4 * C});
    mx::array tmi_w_o = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.tm_in_w_o, {C, C});
    mx::array tmi_w_go = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.tm_in_w_go, {C, C});
    mx::array tmi_c_s = SliceF32(f32_slab, b_f32, kTmplF32Off.tm_in_c_ln_s, {C});
    mx::array tmi_c_o = SliceF32(f32_slab, b_f32, kTmplF32Off.tm_in_c_ln_o, {C});

    mx::array tmi_yln = dummy_bf16, tmi_at = dummy_bf16, tmi_bt = dummy_bf16;
    mx::array tmi_yt = dummy_bf16, tmi_st = dummy_bf16;
    if (tape.tmi_at.has_value()) {
      tmi_at = *tape.tmi_at;
      tmi_bt = *tape.tmi_bt;
      tmi_yt = *tape.tmi_yt;
      tmi_st = *tape.tmi_ln_stats;
      tmi_yln = RunTransposeYtToYln(
          T, N, tmi_yt, tmi_st, f32_slab,
          static_cast<uint64_t>(b_f32 + kTmplF32Off.tm_in_c_ln_s),
          static_cast<uint64_t>(b_f32 + kTmplF32Off.tm_in_c_ln_o));
    } else {
      auto tm_fwd = TriMulV2Forward(
          {tmi_ln, pair_mask_bf16, tmi_w_pg4, tmi_b_pg4, tmi_c_s, tmi_c_o},
          /*incoming=*/true, /*has_b_pg4=*/true, /*has_ln_offset=*/true, eps,
          /*nosave=*/false);
      tmi_yln = tm_fwd[0];
      tmi_at = tm_fwd[1];
      tmi_bt = tm_fwd[2];
      tmi_yt = tm_fwd[3];
      tmi_st = tm_fwd[4];
    }
    mx::array tmi_out_pre = mx::reshape(
        mx::matmul(mx::reshape(tmi_yln, {T * M, C}), tmi_w_o), p4_shape);
    mx::array tmi_gate_pre = mx::reshape(
        mx::matmul(mx::reshape(tmi_ln, {T * M, C}), tmi_w_go), p4_shape);

    TpsPostBwdParams pb1{};
    pb1.T = T; pb1.N = N; pb1.mode = 1;
    pb1.mask_batched = mask_batched ? 1 : 0;
    pb1.rng_batched = rng_batched ? 1 : 0;
    pb1.drop_rate = eff_dr; pb1.eps = eps;
    pb1.off_b_o = static_cast<uint64_t>(b_f32 + kTmplF32Off.tm_in_b_o);
    pb1.off_b_go = static_cast<uint64_t>(b_f32 + kTmplF32Off.tm_in_b_go);
    pb1.off_ln_s = static_cast<uint64_t>(b_f32 + kTmplF32Off.ta_start_ln_s);
    pb1.off_feat_2d_w = static_cast<uint64_t>(b_bf16 + kTmplBf16Off.ta_start_feat_2d_w);
    pb1.rng_slot_idx = kTmplSlotTmIn;
    auto post1 = mx::array::make_arrays(
        {p4_shape, p4_shape, p4_shape},
        {mx::bfloat16, mx::bfloat16, mx::bfloat16},
        std::make_shared<TpsPairPostBwdPrimitive>(stream, pb1),
        {pair_after_tmi, dp, d_tas_ln, tmi_out_pre, tmi_gate_pre, d_tas_bias,
         bf16_slab, f32_slab, rng_b});
    dp = post1[0];
    mx::array d_tmi_yln = mx::reshape(
        mx::matmul(mx::reshape(post1[1], {T * M, C}), mx::transpose(tmi_w_o)),
        p4_shape);
    mx::array d_tmi_from_gate = mx::reshape(
        mx::matmul(mx::reshape(post1[2], {T * M, C}), mx::transpose(tmi_w_go)),
        p4_shape);
    mx::array d_tmi_ln = use_m11_post
        ? RunTriMulV2BackwardV3FusedAdd(
              {d_tmi_yln, tmi_ln, pair_mask_bf16, tmi_w_pg4, tmi_b_pg4, tmi_at,
               tmi_bt, tmi_yt, tmi_c_s, tmi_st},
              d_tmi_from_gate, /*incoming=*/true, /*has_b_pg4=*/true, eps,
              /*input_is_dyt=*/false)
        : mx::add(
              TriMulV2Backward(
                  {d_tmi_yln, tmi_ln, pair_mask_bf16, tmi_w_pg4, tmi_b_pg4, tmi_at,
                   tmi_bt, tmi_yt, tmi_c_s, tmi_st},
                  /*incoming=*/true, /*has_b_pg4=*/true, eps)[0],
              d_tmi_from_gate);

    // 1. TriangleMultiplicationOutgoing backward + PostOpBwd(mode=0)
    mx::array tmo_in_s = SliceF32(f32_slab, b_f32, kTmplF32Off.tm_out_in_ln_s, {C});
    mx::array tmo_in_o = SliceF32(f32_slab, b_f32, kTmplF32Off.tm_out_in_ln_o, {C});
    auto tmo_ln_res = HaikuLayerNormForward(
        {pair_in, tmo_in_s, tmo_in_o, eps_arr});
    mx::array tmo_ln = tmo_ln_res[0];
    mx::array tmo_ln_stats = (b == 0 && entry->tm0_ln_stats.has_value())
                                 ? *entry->tm0_ln_stats
                                 : tmo_ln_res[1];
    mx::array tmo_w_pg4 = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.tm_out_w_pg4, {C, 4 * C});
    mx::array tmo_b_pg4 = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.tm_out_b_pg4, {4 * C});
    mx::array tmo_w_o = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.tm_out_w_o, {C, C});
    mx::array tmo_w_go = SliceBf16(bf16_slab, b_bf16, kTmplBf16Off.tm_out_w_go, {C, C});
    mx::array tmo_c_s = SliceF32(f32_slab, b_f32, kTmplF32Off.tm_out_c_ln_s, {C});
    mx::array tmo_c_o = SliceF32(f32_slab, b_f32, kTmplF32Off.tm_out_c_ln_o, {C});

    mx::array tmo_yln = dummy_bf16, tmo_at = dummy_bf16, tmo_bt = dummy_bf16;
    mx::array tmo_yt = dummy_bf16, tmo_st = dummy_bf16;
    if (tape.tmo_at.has_value()) {
      tmo_at = *tape.tmo_at;
      tmo_bt = *tape.tmo_bt;
      tmo_yt = *tape.tmo_yt;
      tmo_st = *tape.tmo_ln_stats;
      tmo_yln = RunTransposeYtToYln(
          T, N, tmo_yt, tmo_st, f32_slab,
          static_cast<uint64_t>(b_f32 + kTmplF32Off.tm_out_c_ln_s),
          static_cast<uint64_t>(b_f32 + kTmplF32Off.tm_out_c_ln_o));
    } else {
      auto tm_fwd = TriMulV2Forward(
          {tmo_ln, pair_mask_bf16, tmo_w_pg4, tmo_b_pg4, tmo_c_s, tmo_c_o},
          /*incoming=*/false, /*has_b_pg4=*/true, /*has_ln_offset=*/true, eps,
          /*nosave=*/false);
      tmo_yln = tm_fwd[0];
      tmo_at = tm_fwd[1];
      tmo_bt = tm_fwd[2];
      tmo_yt = tm_fwd[3];
      tmo_st = tm_fwd[4];
    }
    mx::array tmo_out_pre = mx::reshape(
        mx::matmul(mx::reshape(tmo_yln, {T * M, C}), tmo_w_o), p4_shape);
    mx::array tmo_gate_pre = mx::reshape(
        mx::matmul(mx::reshape(tmo_ln, {T * M, C}), tmo_w_go), p4_shape);

    TpsPostBwdParams pb0{};
    pb0.T = T; pb0.N = N; pb0.mode = 0;
    pb0.mask_batched = mask_batched ? 1 : 0;
    pb0.rng_batched = rng_batched ? 1 : 0;
    pb0.drop_rate = eff_dr; pb0.eps = eps;
    pb0.off_b_o = static_cast<uint64_t>(b_f32 + kTmplF32Off.tm_out_b_o);
    pb0.off_b_go = static_cast<uint64_t>(b_f32 + kTmplF32Off.tm_out_b_go);
    pb0.off_ln_s = static_cast<uint64_t>(b_f32 + kTmplF32Off.tm_in_in_ln_s);
    pb0.rng_slot_idx = kTmplSlotTmOut;
    auto post0 = mx::array::make_arrays(
        {p4_shape, p4_shape, p4_shape},
        {mx::bfloat16, mx::bfloat16, mx::bfloat16},
        std::make_shared<TpsPairPostBwdPrimitive>(stream, pb0),
        {pair_after_tmo, dp, d_tmi_ln, tmo_out_pre, tmo_gate_pre, dummy_bf16,
         bf16_slab, f32_slab, rng_b});
    dp = post0[0];
    mx::array d_tmo_yln = mx::reshape(
        mx::matmul(mx::reshape(post0[1], {T * M, C}), mx::transpose(tmo_w_o)),
        p4_shape);
    mx::array d_tmo_from_gate = mx::reshape(
        mx::matmul(mx::reshape(post0[2], {T * M, C}), mx::transpose(tmo_w_go)),
        p4_shape);
    mx::array d_tmo_ln = use_m11_post
        ? RunTriMulV2BackwardV3FusedAdd(
              {d_tmo_yln, tmo_ln, pair_mask_bf16, tmo_w_pg4, tmo_b_pg4, tmo_at,
               tmo_bt, tmo_yt, tmo_c_s, tmo_st},
              d_tmo_from_gate, /*incoming=*/false, /*has_b_pg4=*/true, eps,
              /*input_is_dyt=*/false)
        : mx::add(
              TriMulV2Backward(
                  {d_tmo_yln, tmo_ln, pair_mask_bf16, tmo_w_pg4, tmo_b_pg4, tmo_at,
                   tmo_bt, tmo_yt, tmo_c_s, tmo_st},
                  /*incoming=*/false, /*has_b_pg4=*/true, eps)[0],
              d_tmo_from_gate);

    // Backprop through input LayerNorm of TriMulOutgoing into dp
    if (use_m11_post) {
      M11LnBwdAddParams lnp{};
      lnp.rows = static_cast<uint64_t>(T) * static_cast<uint64_t>(M);
      lnp.off_ln_s = static_cast<uint64_t>(b_f32 + kTmplF32Off.tm_out_in_ln_s);
      lnp.eps = eps;
      dp = mx::array::make_arrays(
          {p4_shape}, {mx::bfloat16},
          std::make_shared<M11LnBwdAddPrimitive>(stream, lnp),
          {pair_in, d_tmo_ln, dp, f32_slab})[0];
    } else {
      mx::array d_pair_from_tmo_ln = HaikuLayerNormBackward(
          {pair_in, tmo_in_s, tmo_ln_stats, d_tmo_ln},
          /*need_param_grads=*/false)[0];
      dp = mx::add(dp, d_pair_from_tmo_ln);
    }
  }

  mx::array out = mx::reshape(dp, out_shape);
  if (orig_dt != mx::bfloat16) out = mx::astype(out, orig_dt);
  mx::async_eval({out});
  return {out};
}

}  // namespace metaljax

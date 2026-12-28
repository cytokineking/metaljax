#include "m5_hooks.h"
#include "m10_hooks.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "flash_tri_attn.h"
#include "haiku_ln.h"
#include "mlx/mlx.h"
#include "mlx_metal_encoder.h"

namespace metaljax {
namespace {

namespace mx = mlx::core;

bool UseTriAttnOutPost() {
  const char* s = std::getenv("METALJAX_TRIATTN_OUT_POST");
  return (!s || std::strcmp(s, "0") != 0) && Metal4NaxAvailable();
}

bool UsePostV3() {
  const char* s = std::getenv("METALJAX_M8_POST_V3");
  return (!s || std::strcmp(s, "0") != 0) && Metal4NaxAvailable();
}

bool UsePostV4() {
  return Metal4NaxAvailable() && M10PostOpsV4MppEnvEnabled() && UsePostV3();
}

inline mx::array AsContigBf16(const mx::array& a) {
  return (a.dtype() == mx::bfloat16) ? mx::contiguous(a)
                                     : mx::contiguous(mx::astype(a, mx::bfloat16));
}

inline mx::array AsContigF32(const mx::array& a) {
  return (a.dtype() == mx::float32) ? mx::contiguous(a)
                                    : mx::contiguous(mx::astype(a, mx::float32));
}

inline mx::array AsContigU8(const mx::array& a) {
  return (a.dtype() == mx::uint8) ? mx::contiguous(a)
                                  : mx::contiguous(mx::astype(a, mx::uint8));
}

inline mx::array AsContigU32(const mx::array& a) {
  return (a.dtype() == mx::uint32) ? mx::contiguous(a)
                                   : mx::contiguous(mx::astype(a, mx::uint32));
}

inline float RoundF32ToBf16Float(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0) {
    u |= 0x00400000u;
  } else {
    u += 0x7fffu + ((u >> 16) & 1u);
  }
  u &= 0xffff0000u;
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

struct TaPostParams {
  int32_t T;
  int32_t N;
  int32_t M;
  int32_t mode;
  int32_t valid_batched;
  int32_t use_precomputed_mask;
  int32_t mask_batched;
  int32_t rng_batched;
  float drop_rate;
  float keep_rate;
  float inv_keep;
  float eps;
};

struct TapDropParams {
  int32_t T;
  int32_t N;
  int32_t C;
  int32_t rng_batched;
  float keep_rate;
  float inv_keep;
};

static_assert(sizeof(TaPostParams) == 48, "TaPostParams ABI");
static_assert(sizeof(TapDropParams) == 24, "TapDropParams ABI");

const std::string& GetTriAttnOutPostMslSource() {
  static const std::string src = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

using bf16 = bfloat;
using bf16x4 = vec<bf16, 4>;
using frag_f32 = vec<float, 8>;
using frag_bf16 = vec<bf16, 8>;

struct TaPostParams {
  int T;
  int N;
  int M;
  int mode;
  int valid_batched;
  int use_precomputed_mask;
  int mask_batched;
  int rng_batched;
  float drop_rate;
  float keep_rate;
  float inv_keep;
  float eps;
};

inline float4 tap_bf4_to_f4(bf16x4 v) {
  return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}
inline bf16x4 tap_f4_to_bf4(float4 v) {
  return bf16x4(bf16(v[0]), bf16(v[1]), bf16(v[2]), bf16(v[3]));
}
inline float4 tap_round_bf4(float4 v) {
  return tap_bf4_to_f4(tap_f4_to_bf4(v));
}

inline uint tap_rotl32(uint x, uint d) {
  return (x << d) | (x >> (32u - d));
}
inline void tap_tf_round(thread uint& x0, thread uint& x1, uint rot) {
  x0 += x1;
  x1 = tap_rotl32(x1, rot) ^ x0;
}
inline uint tap_threefry2x32_20_xor(uint k0, uint k1, uint c_hi, uint c_lo) {
  const uint ks2 = k0 ^ k1 ^ 0x1BD11BDAu;
  uint a = c_hi + k0;
  uint b = c_lo + k1;

  tap_tf_round(a, b, 13u); tap_tf_round(a, b, 15u); tap_tf_round(a, b, 26u); tap_tf_round(a, b, 6u);
  a += k1; b += ks2 + 1u;
  tap_tf_round(a, b, 17u); tap_tf_round(a, b, 29u); tap_tf_round(a, b, 16u); tap_tf_round(a, b, 24u);
  a += ks2; b += k0 + 2u;
  tap_tf_round(a, b, 13u); tap_tf_round(a, b, 15u); tap_tf_round(a, b, 26u); tap_tf_round(a, b, 6u);
  a += k0; b += k1 + 3u;
  tap_tf_round(a, b, 17u); tap_tf_round(a, b, 29u); tap_tf_round(a, b, 16u); tap_tf_round(a, b, 24u);
  a += k1; b += ks2 + 4u;
  tap_tf_round(a, b, 13u); tap_tf_round(a, b, 15u); tap_tf_round(a, b, 26u); tap_tf_round(a, b, 6u);
  a += ks2; b += k0 + 5u;

  return a ^ b;
}

inline uint tap_keep_bits_4(
    bool use_precomputed_mask,
    const device uchar* mask_u8_t,
    uint k0, uint k1,
    uint axis_idx, uint col,
    float keep_rate) {
  if (use_precomputed_mask) {
    const uchar4 mv = *(const device uchar4*)(mask_u8_t + ulong(axis_idx) * 128ul + ulong(col));
    return ((mv[0] != 0u) ? 1u : 0u) |
           ((mv[1] != 0u) ? 2u : 0u) |
           ((mv[2] != 0u) ? 4u : 0u) |
           ((mv[3] != 0u) ? 8u : 0u);
  }
  const ulong ctr = ulong(axis_idx) * 128ul + ulong(col);
  uint bits = 0u;
  #pragma unroll
  for (uint i = 0; i < 4u; ++i) {
    const ulong c = ctr + ulong(i);
    const uint word = tap_threefry2x32_20_xor(k0, k1, uint(c >> 32), uint(c));
    const float u = as_type<float>((word >> 9u) | 0x3f800000u) - 1.0f;
    if (u < keep_rate) bits |= (1u << i);
  }
  return bits;
}

inline float4 tap_bits_to_scale4(uint bits, float inv_keep) {
  return float4(
      (bits & 1u) ? inv_keep : 0.0f,
      (bits & 2u) ? inv_keep : 0.0f,
      (bits & 4u) ? inv_keep : 0.0f,
      (bits & 8u) ? inv_keep : 0.0f);
}

inline short2 tap_nax_coord(ushort lane) {
  short qid = lane >> 2;
  short fm = ((qid & 4) | ((lane >> 1) & 3));
  short fn = ((qid & 2) | (lane & 1)) * 4;
  return short2(fn, fm);
}

inline void tap_load_frag_vec(thread frag_bf16& dst, const device bf16* src,
                              int row_off, int col_off, int ld, short2 sc) {
  const bf16x4 v0 = *(const device bf16x4*)(src + ulong(row_off + sc.y) * ulong(ld) + col_off + sc.x);
  const bf16x4 v1 = *(const device bf16x4*)(src + ulong(row_off + sc.y + 8) * ulong(ld) + col_off + sc.x);
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

inline void tap_load_frag_pair(thread frag_bf16& dst, const device bf16* src,
                               int row0, bool ok0, int row1, bool ok1,
                               int col_off, short2 sc) {
  const bf16x4 v0 = ok0 ? *(const device bf16x4*)(src + ulong(row0) * 128ul + col_off + sc.x) : bf16x4(bf16(0.0f));
  const bf16x4 v1 = ok1 ? *(const device bf16x4*)(src + ulong(row1) * 128ul + col_off + sc.x) : bf16x4(bf16(0.0f));
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

inline void tap_load_frag_tg(thread frag_bf16& dst, const threadgroup bf16x4* src,
                             int row_off, int col_off_v4, int ld_v4, short2 sc) {
  const int c4 = col_off_v4 + (sc.x >> 2);
  const bf16x4 v0 = src[(row_off + sc.y) * ld_v4 + c4];
  const bf16x4 v1 = src[(row_off + sc.y + 8) * ld_v4 + c4];
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

template <bool trans_b>
inline void tap_nax_mma_16x32x16(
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

inline float4 tap_proj4_bwd(const device bf16* d_proj4, const device bf16* feat_2d_w,
                            ulong t, ulong M, ulong row_t, uint col) {
  const float4 db = float4(
      float(d_proj4[(t * 4ul + 0ul) * M + row_t]),
      float(d_proj4[(t * 4ul + 1ul) * M + row_t]),
      float(d_proj4[(t * 4ul + 2ul) * M + row_t]),
      float(d_proj4[(t * 4ul + 3ul) * M + row_t]));
  const device bf16* wp = feat_2d_w + ulong(col) * 4ul;
  return float4(
      dot(db, tap_bf4_to_f4(*(const device bf16x4*)(wp + 0))),
      dot(db, tap_bf4_to_f4(*(const device bf16x4*)(wp + 4))),
      dot(db, tap_bf4_to_f4(*(const device bf16x4*)(wp + 8))),
      dot(db, tap_bf4_to_f4(*(const device bf16x4*)(wp + 12))));
}

inline float4 tap_haiku_ln_bwd_dx_128(float4 pv, float4 d_ln_tot, float4 ln_s, float eps) {
  const float sum = (pv[0] + pv[1]) + (pv[2] + pv[3]);
  const float mean = simd_sum(sum) * (1.0f / 128.0f);
  const float4 d = pv - mean;
  const float sq = (d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3]);
  const float rstd = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + eps);
  const float4 xhat = d * rstd;
  const float4 gs = d_ln_tot * ln_s;
  const float c1 = simd_sum((gs[0] + gs[1]) + (gs[2] + gs[3])) * (1.0f / 128.0f);
  const float c2 = simd_sum((gs[0] * xhat[0] + gs[1] * xhat[1]) +
                            (gs[2] * xhat[2] + gs[3] * xhat[3])) * (1.0f / 128.0f);
  return rstd * (gs - c1 - xhat * c2);
}

// ============================================================================
// Mode 2 Forward (ta_start post -> ta_end inputs; transpose OUT + proj4):
//   16_i x 16_j per TG (4x fewer TGs, 8x fewer w_o reloads vs old 8x8 js=0..1),
//   looping 2x2 over coalesced TG-staged 8_i x 8_j sub-tiles (ml = li*8 + lj).
//   TG SRAM: 18.5 KiB (float4 raw_tg[1152] = 64x36 bf16x4, bank-conflict-reduced
//   ld_v4=36, + p4_tg[64][4] bf16).
//   Zero N-strided 32B DRAM loads/stores; every DRAM burst is 8 x 256B = 2 KiB!
// ============================================================================
constant int kTapTgStrideV4 = 36;

template <bool ALIGN_N>
inline void ta_out_post_fwd_m2_impl(
    const device bf16* pair_in,
    const device bf16* attn_out,
    const device bf16* w_o,
    const device float* b_o,
    const device bf16* valid_mask,
    const device float* next_ln_s,
    const device float* next_ln_o,
    const device bf16* feat_2d_w,
    const device uchar* mask_u8,
    const device uint* rng_keys,
    device bf16* pair_out,
    device bf16* next_ln_t,
    device bf16* proj4_t,
    constant TaPostParams& p,
    uint3 tgid,
    uint sg,
    ushort lane,
    threadgroup float4 raw_tg[1152],
    threadgroup bf16 p4_tg[64][4]) {
  threadgroup bf16x4* buf_tg = (threadgroup bf16x4*)raw_tg;
  const int N = p.N;
  const int M = p.M;
  const ulong t = ulong(tgid.z);
  const int i0 = int(tgid.y) * 16;
  const int j0 = int(tgid.x) * 16;
  const uint sg_m = sg >> 2;
  const uint sg_c = sg & 3u;
  const int r_sg = int(sg_m) * 32;
  const int c_sg = int(sg_c) * 32;
  const short2 sc = tap_nax_coord(lane);

  const ulong t_pair_off = t * ulong(M) * 128ul;
  const device bf16* pair_in_t = pair_in + t_pair_off;
  const device bf16* attn_out_t = attn_out + t_pair_off;
  const device bf16* valid_t = valid_mask + (p.valid_batched ? (t * ulong(N)) : 0ul);
  device bf16* pair_out_t = pair_out + t_pair_off;
  device bf16* next_ln_out_t = next_ln_t + t_pair_off;

  const float4 bo0 = *(const device float4*)(b_o + c_sg + sc.x);
  const float4 bo1 = *(const device float4*)(b_o + c_sg + 16 + sc.x);
  const uint col = uint(lane) * 4u;
  const float4 ln_s = *(const device float4*)(next_ln_s + col);
  const float4 ln_o = *(const device float4*)(next_ln_o + col);
  const device bf16* wp = feat_2d_w + ulong(col) * 4ul;
  const float4 w0 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 0));
  const float4 w1 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 4));
  const float4 w2 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 8));
  const float4 w3 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 12));

  const bool do_drop = (p.drop_rate > 0.0f);
  const bool full_drop = (p.drop_rate >= 1.0f);
  const device uchar* mask_u8_t =
      (do_drop && !full_drop && p.use_precomputed_mask)
          ? (mask_u8 + (p.mask_batched ? (t * ulong(N) * 128ul) : 0ul))
          : nullptr;
  uint k0 = 0u, k1 = 0u;
  if (do_drop && !full_drop && !p.use_precomputed_mask) {
    const ulong rk = p.rng_batched ? (t * 2ul) : 0ul;
    k0 = rng_keys[rk + 0ul];
    k1 = rng_keys[rk + 1ul];
  }

  const uint ml0a = uint(r_sg + sc.y);
  const uint ml1a = ml0a + 8u;
  const uint ml0b = ml0a + 16u;
  const uint ml1b = ml0a + 24u;
  const uint col0 = uint(c_sg + sc.x);
  const uint col1 = col0 + 16u;
  const uint c4_0 = col0 >> 2;
  const uint c4_1 = col1 >> 2;

  for (int ii = 0; ii < 2; ++ii) {
    const int i_tile = i0 + ii * 8;
    if (!ALIGN_N && i_tile >= N) break;
    const int gi_ln = i_tile + int(sg);
    const int gi0a = i_tile + int(ml0a >> 3);
    const int gi1a = i_tile + int(ml1a >> 3);
    const int gi0b = i_tile + int(ml0b >> 3);
    const int gi1b = i_tile + int(ml1b >> 3);
    const float rv0a = (ALIGN_N || gi0a < N) ? float(valid_t[gi0a]) : 0.0f;
    const float rv1a = (ALIGN_N || gi1a < N) ? float(valid_t[gi1a]) : 0.0f;
    const float rv0b = (ALIGN_N || gi0b < N) ? float(valid_t[gi0b]) : 0.0f;
    const float rv1b = (ALIGN_N || gi1b < N) ? float(valid_t[gi1b]) : 0.0f;

    for (int jj = 0; jj < 2; ++jj) {
      const int j_tile = j0 + jj * 8;
      if (!ALIGN_N && j_tile >= N) break;

      // Phase 1: coalesced full-row 8 x 256B = 2 KiB DRAM -> TG SRAM loads.
      if (ALIGN_N || gi_ln < N) {
        #pragma unroll
        for (uint lj = 0; lj < 8u; ++lj) {
          const int gj = j_tile + int(lj);
          const bf16x4 v = (ALIGN_N || gj < N)
              ? *(const device bf16x4*)(attn_out_t + (ulong(gi_ln) * ulong(N) + ulong(gj)) * 128ul + col)
              : bf16x4(bf16(0.0f));
          buf_tg[(sg * 8u + lj) * kTapTgStrideV4 + lane] = v;
        }
      } else {
        #pragma unroll
        for (uint lj = 0; lj < 8u; ++lj) {
          buf_tg[(sg * 8u + lj) * kTapTgStrideV4 + lane] = bf16x4(bf16(0.0f));
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Phase 2: NAX attn_out @ w_o reading a from TG SRAM, reusing w_o 2x across r_sg/r_sg+16.
      frag_f32 o00 = frag_f32(0.0f), o01 = frag_f32(0.0f);
      frag_f32 o10 = frag_f32(0.0f), o11 = frag_f32(0.0f);
      #pragma unroll
      for (int kk = 0; kk < 128; kk += 16) {
        frag_bf16 a0, a1, b0, b1;
        tap_load_frag_tg(a0, buf_tg, r_sg, kk >> 2, kTapTgStrideV4, sc);
        tap_load_frag_tg(a1, buf_tg, r_sg + 16, kk >> 2, kTapTgStrideV4, sc);
        tap_load_frag_vec(b0, w_o, kk, c_sg, 128, sc);
        tap_load_frag_vec(b1, w_o, kk, c_sg + 16, 128, sc);
        tap_nax_mma_16x32x16<false>(o00, o01, a0, b0, b1);
        tap_nax_mma_16x32x16<false>(o10, o11, a1, b0, b1);
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto store_x = [&](uint ml, int gi, float rv, uint c_off, uint c4, float4 ov, float4 bov) {
        const int gj = j_tile + int(ml & 7u);
        if (!ALIGN_N && (gi >= N || gj >= N)) {
          buf_tg[ml * kTapTgStrideV4 + c4] = bf16x4(bf16(0.0f));
          return;
        }
        float4 x = tap_round_bf4(rv * tap_round_bf4(ov) + bov);
        if (do_drop) {
          if (full_drop) {
            x = float4(0.0f);
          } else {
            const uint bits = tap_keep_bits_4(
                p.use_precomputed_mask != 0, mask_u8_t, k0, k1, uint(gj), c_off, p.keep_rate);
            x = tap_round_bf4(x * tap_bits_to_scale4(bits, p.inv_keep));
          }
        }
        buf_tg[ml * kTapTgStrideV4 + c4] = tap_f4_to_bf4(x);
      };

      store_x(ml0a, gi0a, rv0a, col0, c4_0, float4(o00[0], o00[1], o00[2], o00[3]), bo0);
      store_x(ml0a, gi0a, rv0a, col1, c4_1, float4(o01[0], o01[1], o01[2], o01[3]), bo1);
      store_x(ml1a, gi1a, rv1a, col0, c4_0, float4(o00[4], o00[5], o00[6], o00[7]), bo0);
      store_x(ml1a, gi1a, rv1a, col1, c4_1, float4(o01[4], o01[5], o01[6], o01[7]), bo1);
      store_x(ml0b, gi0b, rv0b, col0, c4_0, float4(o10[0], o10[1], o10[2], o10[3]), bo0);
      store_x(ml0b, gi0b, rv0b, col1, c4_1, float4(o11[0], o11[1], o11[2], o11[3]), bo1);
      store_x(ml1b, gi1b, rv1b, col0, c4_0, float4(o10[4], o10[5], o10[6], o10[7]), bo0);
      store_x(ml1b, gi1b, rv1b, col1, c4_1, float4(o11[4], o11[5], o11[6], o11[7]), bo1);

      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Phase 3: coalesced 8-row pair_in read + pair_out write + LN + proj4.
      if (ALIGN_N || gi_ln < N) {
        #pragma unroll
        for (uint lj = 0; lj < 8u; ++lj) {
          const int gj = j_tile + int(lj);
          if (ALIGN_N || gj < N) {
            const uint ml = sg * 8u + lj;
            const ulong off = (ulong(gi_ln) * ulong(N) + ulong(gj)) * 128ul + col;
            const float4 x = tap_bf4_to_f4(buf_tg[ml * kTapTgStrideV4 + lane]);
            const float4 p_in = tap_bf4_to_f4(*(const device bf16x4*)(pair_in_t + off));
            const bf16x4 pv_bf = tap_f4_to_bf4(p_in + x);
            *(device bf16x4*)(pair_out_t + off) = pv_bf;
            const float4 pv = tap_bf4_to_f4(pv_bf);
            const float mean = simd_sum((pv[0] + pv[1]) + (pv[2] + pv[3])) * (1.0f / 128.0f);
            const float4 d = pv - mean;
            const float rstd = rsqrt(simd_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f) + p.eps);
            const bf16x4 lnv_bf = tap_f4_to_bf4((d * rstd) * ln_s + ln_o);
            buf_tg[ml * kTapTgStrideV4 + lane] = lnv_bf;
            const float4 lnv = tap_bf4_to_f4(lnv_bf);
            float4 acc = lnv[0] * w0 + lnv[1] * w1 + lnv[2] * w2 + lnv[3] * w3;
            acc[0] = simd_sum(acc[0]);
            acc[1] = simd_sum(acc[1]);
            acc[2] = simd_sum(acc[2]);
            acc[3] = simd_sum(acc[3]);
            if (lane < 4u) {
              p4_tg[ml][lane] = bf16(acc[lane]);
            }
          }
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Phase 4: coalesced 8-row transposed writes of next_ln_t + proj4_t.
      const int gj_out = j_tile + int(sg);
      if (ALIGN_N || gj_out < N) {
        #pragma unroll
        for (uint li = 0; li < 8u; ++li) {
          const int gi = i_tile + int(li);
          if (ALIGN_N || gi < N) {
            const uint ml = li * 8u + sg;
            const ulong row_t = ulong(gj_out) * ulong(N) + ulong(gi);
            *(device bf16x4*)(next_ln_out_t + row_t * 128ul + col) = buf_tg[ml * kTapTgStrideV4 + lane];
            if (lane < 4u) {
              proj4_t[(t * 4ul + ulong(lane)) * ulong(M) + row_t] = p4_tg[ml][lane];
            }
          }
        }
      }

      if (ii == 0 || jj == 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

// ============================================================================
// Mode 2 Backward (ta_start post bwd -> d_pair_in + row-major d_attn_out):
//   16_i x 16_j per TG, looping 2x2 over coalesced TG-staged 8_i x 8_j sub-tiles.
//   TG SRAM: 18 KiB (float4 raw_tg[1152]: exact FP32 d_tot_tg[4][8][32] aliased
//   with bank-conflict-reduced bf16x4 dop_tg[64][36]).
//   Zero N-strided 32B d_attn_out writes; coalesced d_proj4 warp loads!
// ============================================================================
template <bool ALIGN_N>
inline void ta_out_post_bwd_m2_impl(
    const device bf16* d_pair_out,
    const device bf16* d_next_ln_t,
    const device bf16* d_proj4,
    const device bf16* pair_post,
    const device bf16* valid_mask,
    const device bf16* w_o,
    const device float* next_ln_s,
    const device bf16* feat_2d_w,
    const device uchar* mask_u8,
    const device uint* rng_keys,
    device bf16* d_pair_in,
    device bf16* d_attn_out,
    constant TaPostParams& p,
    uint3 tgid,
    uint sg,
    ushort lane,
    threadgroup float4 raw_tg[1152]) {
  threadgroup bf16x4* dop_tg = (threadgroup bf16x4*)raw_tg;
  const int N = p.N;
  const int M = p.M;
  const ulong t = ulong(tgid.z);
  const int i0 = int(tgid.y) * 16;
  const int j0 = int(tgid.x) * 16;
  const uint sg_m = sg >> 2;
  const uint sg_c = sg & 3u;
  const int r_sg = int(sg_m) * 32;
  const int c_sg = int(sg_c) * 32;
  const short2 sc = tap_nax_coord(lane);

  const ulong t_pair_off = t * ulong(M) * 128ul;
  const device bf16* d_pair_out_t = d_pair_out + t_pair_off;
  const device bf16* d_next_ln_base = d_next_ln_t + t_pair_off;
  const device bf16* pair_post_t = pair_post + t_pair_off;
  const device bf16* valid_t = valid_mask + (p.valid_batched ? (t * ulong(N)) : 0ul);
  device bf16* d_pair_in_t = d_pair_in + t_pair_off;
  device bf16* d_attn_out_t = d_attn_out + t_pair_off;

  const uint col = uint(lane) * 4u;
  const float4 ln_s = *(const device float4*)(next_ln_s + col);
  const device bf16* wp = feat_2d_w + ulong(col) * 4ul;
  const float4 fw0 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 0));
  const float4 fw1 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 4));
  const float4 fw2 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 8));
  const float4 fw3 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 12));

  const bool do_drop = (p.drop_rate > 0.0f);
  const bool full_drop = (p.drop_rate >= 1.0f);
  const device uchar* mask_u8_t =
      (do_drop && !full_drop && p.use_precomputed_mask)
          ? (mask_u8 + (p.mask_batched ? (t * ulong(N) * 128ul) : 0ul))
          : nullptr;
  uint k0 = 0u, k1 = 0u;
  if (do_drop && !full_drop && !p.use_precomputed_mask) {
    const ulong rk = p.rng_batched ? (t * 2ul) : 0ul;
    k0 = rng_keys[rk + 0ul];
    k1 = rng_keys[rk + 1ul];
  }

  const uint ml0a = uint(r_sg + sc.y);
  const uint ml1a = ml0a + 8u;
  const uint ml0b = ml0a + 16u;
  const uint ml1b = ml0a + 24u;
  const uint c4_0 = uint(c_sg + sc.x) >> 2;
  const uint c4_1 = c4_0 + 4u;

  for (int ii = 0; ii < 2; ++ii) {
    const int i_tile = i0 + ii * 8;
    if (!ALIGN_N && i_tile >= N) break;
    const int gi_ln = i_tile + int(sg);
    const float rv_ln = (ALIGN_N || gi_ln < N) ? float(valid_t[gi_ln]) : 0.0f;

    for (int jj = 0; jj < 2; ++jj) {
      const int j_tile = j0 + jj * 8;
      if (!ALIGN_N && j_tile >= N) break;

      bf16x4 dop_reg[2][4];
      #pragma unroll
      for (int jh = 0; jh < 2; ++jh) {
        const int j_sub = j_tile + jh * 4;
        // Phase 1: coalesced transposed loads along i into exact FP32 d_tot (raw_tg).
        {
          const uint lj = sg >> 1;
          const uint li_base = (sg & 1u) * 4u;
          const int gj = j_sub + int(lj);
          if (ALIGN_N || gj < N) {
            const uint p4_h = uint(lane) >> 2;
            const uint p4_k = uint(lane) & 3u;
            const int p4_gi = i_tile + int(li_base + p4_k);
            const float p4_me = (uint(lane) < 16u && (ALIGN_N || p4_gi < N))
                ? float(d_proj4[(t * 4ul + ulong(p4_h)) * ulong(M) + ulong(gj) * ulong(N) + ulong(p4_gi)])
                : 0.0f;
            #pragma unroll
            for (uint k = 0; k < 4u; ++k) {
              const uint li = li_base + k;
              const int gi = i_tile + int(li);
              if (ALIGN_N || gi < N) {
                const ulong row_t = ulong(gj) * ulong(N) + ulong(gi);
                float4 d_tot = tap_bf4_to_f4(*(const device bf16x4*)(d_next_ln_base + row_t * 128ul + col));
                const float4 db = float4(
                    simd_shuffle(p4_me, ushort(k)),
                    simd_shuffle(p4_me, ushort(4u + k)),
                    simd_shuffle(p4_me, ushort(8u + k)),
                    simd_shuffle(p4_me, ushort(12u + k)));
                d_tot += float4(dot(db, fw0), dot(db, fw1), dot(db, fw2), dot(db, fw3));
                raw_tg[(lj * 8u + li) * 32u + lane] = d_tot;
              }
            }
          }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: coalesced row-major LN bwd -> d_pair_in + dop_reg[jh][4] in registers.
        #pragma unroll
        for (uint lj = 0; lj < 4u; ++lj) {
          dop_reg[jh][lj] = bf16x4(bf16(0.0f));
          const int gj = j_sub + int(lj);
          if (ALIGN_N || (gi_ln < N && gj < N)) {
            const ulong off = (ulong(gi_ln) * ulong(N) + ulong(gj)) * 128ul + col;
            const float4 pv = tap_bf4_to_f4(*(const device bf16x4*)(pair_post_t + off));
            const float4 dp_out = tap_bf4_to_f4(*(const device bf16x4*)(d_pair_out_t + off));
            const float4 d_pv = dp_out + tap_haiku_ln_bwd_dx_128(pv, raw_tg[(lj * 8u + sg) * 32u + lane], ln_s, p.eps);
            *(device bf16x4*)(d_pair_in_t + off) = tap_f4_to_bf4(d_pv);
            float4 ds = float4(1.0f);
            if (do_drop) {
              if (full_drop) {
                ds = float4(0.0f);
              } else {
                const uint bits = tap_keep_bits_4(
                    p.use_precomputed_mask != 0, mask_u8_t, k0, k1, uint(gj), col, p.keep_rate);
                ds = tap_bits_to_scale4(bits, p.inv_keep);
              }
            }
            dop_reg[jh][lj] = tap_f4_to_bf4((rv_ln * d_pv) * ds);
          }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      // Stage all 64 rows (8_i x 8_j) into dop_tg (aliases raw_tg).
      #pragma unroll
      for (uint jh = 0; jh < 2u; ++jh) {
        #pragma unroll
        for (uint lj = 0; lj < 4u; ++lj) {
          dop_tg[(sg * 8u + jh * 4u + lj) * kTapTgStrideV4 + lane] = dop_reg[jh][lj];
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Phase 3: NAX d_out_pre @ w_o^T (reusing wb0, wb1 2x across r_sg/r_sg+16).
      frag_f32 da00 = frag_f32(0.0f), da01 = frag_f32(0.0f);
      frag_f32 da10 = frag_f32(0.0f), da11 = frag_f32(0.0f);
      #pragma unroll
      for (int kk = 0; kk < 128; kk += 16) {
        frag_bf16 ao0, ao1, wb0, wb1;
        tap_load_frag_tg(ao0, dop_tg, r_sg, kk >> 2, kTapTgStrideV4, sc);
        tap_load_frag_tg(ao1, dop_tg, r_sg + 16, kk >> 2, kTapTgStrideV4, sc);
        tap_load_frag_vec(wb0, w_o, c_sg, kk, 128, sc);
        tap_load_frag_vec(wb1, w_o, c_sg + 16, kk, 128, sc);
        tap_nax_mma_16x32x16<true>(da00, da01, ao0, wb0, wb1);
        tap_nax_mma_16x32x16<true>(da10, da11, ao1, wb0, wb1);
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      dop_tg[ml0a * kTapTgStrideV4 + c4_0] = tap_f4_to_bf4(float4(da00[0], da00[1], da00[2], da00[3]));
      dop_tg[ml0a * kTapTgStrideV4 + c4_1] = tap_f4_to_bf4(float4(da01[0], da01[1], da01[2], da01[3]));
      dop_tg[ml1a * kTapTgStrideV4 + c4_0] = tap_f4_to_bf4(float4(da00[4], da00[5], da00[6], da00[7]));
      dop_tg[ml1a * kTapTgStrideV4 + c4_1] = tap_f4_to_bf4(float4(da01[4], da01[5], da01[6], da01[7]));
      dop_tg[ml0b * kTapTgStrideV4 + c4_0] = tap_f4_to_bf4(float4(da10[0], da10[1], da10[2], da10[3]));
      dop_tg[ml0b * kTapTgStrideV4 + c4_1] = tap_f4_to_bf4(float4(da11[0], da11[1], da11[2], da11[3]));
      dop_tg[ml1b * kTapTgStrideV4 + c4_0] = tap_f4_to_bf4(float4(da10[4], da10[5], da10[6], da10[7]));
      dop_tg[ml1b * kTapTgStrideV4 + c4_1] = tap_f4_to_bf4(float4(da11[4], da11[5], da11[6], da11[7]));

      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Phase 4: coalesced full-row 8 x 256B = 2 KiB writes to row-major d_attn_out.
      if (ALIGN_N || gi_ln < N) {
        #pragma unroll
        for (uint lj = 0; lj < 8u; ++lj) {
          const int gj = j_tile + int(lj);
          if (ALIGN_N || gj < N) {
            const ulong o = (ulong(gi_ln) * ulong(N) + ulong(gj)) * 128ul + col;
            *(device bf16x4*)(d_attn_out_t + o) = dop_tg[(sg * 8u + lj) * kTapTgStrideV4 + lane];
          }
        }
      }

      if (ii == 0 || jj == 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

// ============================================================================
// Mode 3 Forward (ta_end post -> transpose IN, row-major pair_out + pt_ln):
//   16_i x 16_j per TG, looping 2x2 over coalesced TG-staged 8_i x 8_j sub-tiles.
//   TG SRAM: 18 KiB (float4 raw_tg[1152] = 64x36 bf16x4).
//   Coalesced 8-row transposed loads of attn_out_t; hoisted ds[i] per SG!
// ============================================================================
template <bool ALIGN_N>
inline void ta_out_post_fwd_m3_impl(
    const device bf16* pair_in,
    const device bf16* attn_out_t,
    const device bf16* w_o,
    const device float* b_o,
    const device bf16* valid_mask,
    const device float* next_ln_s,
    const device float* next_ln_o,
    const device uchar* mask_u8,
    const device uint* rng_keys,
    device bf16* pair_out,
    device bf16* pt_ln,
    constant TaPostParams& p,
    uint3 tgid,
    uint sg,
    ushort lane,
    threadgroup float4 raw_tg[1152]) {
  threadgroup bf16x4* buf_tg = (threadgroup bf16x4*)raw_tg;
  const int N = p.N;
  const int M = p.M;
  const ulong t = ulong(tgid.z);
  const int i0 = int(tgid.y) * 16;
  const int j0 = int(tgid.x) * 16;
  const uint sg_m = sg >> 2;
  const uint sg_c = sg & 3u;
  const int r_sg = int(sg_m) * 32;
  const int c_sg = int(sg_c) * 32;
  const short2 sc = tap_nax_coord(lane);

  const ulong t_pair_off = t * ulong(M) * 128ul;
  const device bf16* pair_in_t = pair_in + t_pair_off;
  const device bf16* attn_t_base = attn_out_t + t_pair_off;
  const device bf16* valid_t = valid_mask + (p.valid_batched ? (t * ulong(N)) : 0ul);
  device bf16* pair_out_t = pair_out + t_pair_off;
  device bf16* pt_ln_t = pt_ln + t_pair_off;

  const float4 bo0 = *(const device float4*)(b_o + c_sg + sc.x);
  const float4 bo1 = *(const device float4*)(b_o + c_sg + 16 + sc.x);
  const uint col = uint(lane) * 4u;
  const float4 ln_s = *(const device float4*)(next_ln_s + col);
  const float4 ln_o = *(const device float4*)(next_ln_o + col);

  const bool do_drop = (p.drop_rate > 0.0f);
  const bool full_drop = (p.drop_rate >= 1.0f);
  const device uchar* mask_u8_t =
      (do_drop && !full_drop && p.use_precomputed_mask)
          ? (mask_u8 + (p.mask_batched ? (t * ulong(N) * 128ul) : 0ul))
          : nullptr;
  uint k0 = 0u, k1 = 0u;
  if (do_drop && !full_drop && !p.use_precomputed_mask) {
    const ulong rk = p.rng_batched ? (t * 2ul) : 0ul;
    k0 = rng_keys[rk + 0ul];
    k1 = rng_keys[rk + 1ul];
  }

  const uint ml0a = uint(r_sg + sc.y);
  const uint ml1a = ml0a + 8u;
  const uint ml0b = ml0a + 16u;
  const uint ml1b = ml0a + 24u;
  const uint c4_0 = uint(c_sg + sc.x) >> 2;
  const uint c4_1 = c4_0 + 4u;

  for (int ii = 0; ii < 2; ++ii) {
    const int i_tile = i0 + ii * 8;
    if (!ALIGN_N && i_tile >= N) break;
    const int gi_ln = i_tile + int(sg);
    float4 ds_i = float4(1.0f);
    if (full_drop) {
      ds_i = float4(0.0f);
    } else if (do_drop && (ALIGN_N || gi_ln < N)) {
      const uint bits = tap_keep_bits_4(
          p.use_precomputed_mask != 0, mask_u8_t, k0, k1, uint(gi_ln), col, p.keep_rate);
      ds_i = tap_bits_to_scale4(bits, p.inv_keep);
    }

    for (int jj = 0; jj < 2; ++jj) {
      const int j_tile = j0 + jj * 8;
      if (!ALIGN_N && j_tile >= N) break;

      // Phase 1: coalesced full-row 8 x 256B transposed attn_out_t loads -> buf_tg.
      const int gj_in = j_tile + int(sg);
      if (ALIGN_N || gj_in < N) {
        #pragma unroll
        for (uint li = 0; li < 8u; ++li) {
          const int gi = i_tile + int(li);
          const bf16x4 v = (ALIGN_N || gi < N)
              ? *(const device bf16x4*)(attn_t_base + (ulong(gj_in) * ulong(N) + ulong(gi)) * 128ul + col)
              : bf16x4(bf16(0.0f));
          buf_tg[(sg * 8u + li) * kTapTgStrideV4 + lane] = v;
        }
      } else {
        #pragma unroll
        for (uint li = 0; li < 8u; ++li) {
          buf_tg[(sg * 8u + li) * kTapTgStrideV4 + lane] = bf16x4(bf16(0.0f));
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Phase 2: NAX attn_out_t @ w_o reading a from TG SRAM, reusing w_o 2x.
      frag_f32 o00 = frag_f32(0.0f), o01 = frag_f32(0.0f);
      frag_f32 o10 = frag_f32(0.0f), o11 = frag_f32(0.0f);
      #pragma unroll
      for (int kk = 0; kk < 128; kk += 16) {
        frag_bf16 a0, a1, b0, b1;
        tap_load_frag_tg(a0, buf_tg, r_sg, kk >> 2, kTapTgStrideV4, sc);
        tap_load_frag_tg(a1, buf_tg, r_sg + 16, kk >> 2, kTapTgStrideV4, sc);
        tap_load_frag_vec(b0, w_o, kk, c_sg, 128, sc);
        tap_load_frag_vec(b1, w_o, kk, c_sg + 16, 128, sc);
        tap_nax_mma_16x32x16<false>(o00, o01, a0, b0, b1);
        tap_nax_mma_16x32x16<false>(o10, o11, a1, b0, b1);
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int gj0a = j_tile + int(ml0a >> 3);
      const int gj1a = j_tile + int(ml1a >> 3);
      const int gj0b = j_tile + int(ml0b >> 3);
      const int gj1b = j_tile + int(ml1b >> 3);
      const float rv0a = (ALIGN_N || gj0a < N) ? float(valid_t[gj0a]) : 0.0f;
      const float rv1a = (ALIGN_N || gj1a < N) ? float(valid_t[gj1a]) : 0.0f;
      const float rv0b = (ALIGN_N || gj0b < N) ? float(valid_t[gj0b]) : 0.0f;
      const float rv1b = (ALIGN_N || gj1b < N) ? float(valid_t[gj1b]) : 0.0f;

      buf_tg[ml0a * kTapTgStrideV4 + c4_0] = tap_f4_to_bf4(rv0a * tap_round_bf4(float4(o00[0], o00[1], o00[2], o00[3])) + bo0);
      buf_tg[ml0a * kTapTgStrideV4 + c4_1] = tap_f4_to_bf4(rv0a * tap_round_bf4(float4(o01[0], o01[1], o01[2], o01[3])) + bo1);
      buf_tg[ml1a * kTapTgStrideV4 + c4_0] = tap_f4_to_bf4(rv1a * tap_round_bf4(float4(o00[4], o00[5], o00[6], o00[7])) + bo0);
      buf_tg[ml1a * kTapTgStrideV4 + c4_1] = tap_f4_to_bf4(rv1a * tap_round_bf4(float4(o01[4], o01[5], o01[6], o01[7])) + bo1);
      buf_tg[ml0b * kTapTgStrideV4 + c4_0] = tap_f4_to_bf4(rv0b * tap_round_bf4(float4(o10[0], o10[1], o10[2], o10[3])) + bo0);
      buf_tg[ml0b * kTapTgStrideV4 + c4_1] = tap_f4_to_bf4(rv0b * tap_round_bf4(float4(o11[0], o11[1], o11[2], o11[3])) + bo1);
      buf_tg[ml1b * kTapTgStrideV4 + c4_0] = tap_f4_to_bf4(rv1b * tap_round_bf4(float4(o10[4], o10[5], o10[6], o10[7])) + bo0);
      buf_tg[ml1b * kTapTgStrideV4 + c4_1] = tap_f4_to_bf4(rv1b * tap_round_bf4(float4(o11[4], o11[5], o11[6], o11[7])) + bo1);

      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Phase 3: coalesced full-row 8 x 256B pair_in/pair_out/pt_ln pass.
      if (ALIGN_N || gi_ln < N) {
        #pragma unroll
        for (uint lj = 0; lj < 8u; ++lj) {
          const int gj = j_tile + int(lj);
          if (ALIGN_N || gj < N) {
            float4 x = tap_bf4_to_f4(buf_tg[(lj * 8u + sg) * kTapTgStrideV4 + lane]);
            if (full_drop) {
              x = float4(0.0f);
            } else if (do_drop) {
              x = tap_round_bf4(x * ds_i);
            }
            const ulong off = (ulong(gi_ln) * ulong(N) + ulong(gj)) * 128ul + col;
            const float4 p_in = tap_bf4_to_f4(*(const device bf16x4*)(pair_in_t + off));
            const float4 pv = tap_round_bf4(p_in + x);
            *(device bf16x4*)(pair_out_t + off) = tap_f4_to_bf4(pv);

            const float mean = simd_sum((pv[0] + pv[1]) + (pv[2] + pv[3])) * (1.0f / 128.0f);
            const float4 d = pv - mean;
            const float rstd = rsqrt(simd_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f) + p.eps);
            *(device bf16x4*)(pt_ln_t + off) = tap_f4_to_bf4((d * rstd) * ln_s + ln_o);
          }
        }
      }

      if (ii == 0 || jj == 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

// ============================================================================
// Mode 3 Backward (ta_end post bwd -> d_pair_in + transposed d_attn_out):
//   16_i x 16_j per TG, looping 2x2 over coalesced TG-staged 8_i x 8_j sub-tiles.
//   TG SRAM: 18 KiB (float4 raw_tg[1152] = 64x36 bf16x4).
//   Exact FP32 d_pv; hoisted ds[i] per SG; coalesced 8-row transposed writes!
// ============================================================================
template <bool ALIGN_N>
inline void ta_out_post_bwd_m3_impl(
    const device bf16* d_pair_out,
    const device bf16* d_pt_ln,
    const device bf16* pair_post,
    const device bf16* valid_mask,
    const device bf16* w_o,
    const device float* next_ln_s,
    const device uchar* mask_u8,
    const device uint* rng_keys,
    device bf16* d_pair_in,
    device bf16* d_attn_out_t,
    constant TaPostParams& p,
    uint3 tgid,
    uint sg,
    ushort lane,
    threadgroup float4 raw_tg[1152]) {
  threadgroup bf16x4* dop_tg = (threadgroup bf16x4*)raw_tg;
  const int N = p.N;
  const int M = p.M;
  const ulong t = ulong(tgid.z);
  const int i0 = int(tgid.y) * 16;
  const int j0 = int(tgid.x) * 16;
  const uint sg_m = sg >> 2;
  const uint sg_c = sg & 3u;
  const int r_sg = int(sg_m) * 32;
  const int c_sg = int(sg_c) * 32;
  const short2 sc = tap_nax_coord(lane);

  const ulong t_pair_off = t * ulong(M) * 128ul;
  const device bf16* d_pair_out_t = d_pair_out + t_pair_off;
  const device bf16* d_pt_ln_t = d_pt_ln + t_pair_off;
  const device bf16* pair_post_t = pair_post + t_pair_off;
  const device bf16* valid_t = valid_mask + (p.valid_batched ? (t * ulong(N)) : 0ul);
  device bf16* d_pair_in_t = d_pair_in + t_pair_off;
  device bf16* d_attn_t_base = d_attn_out_t + t_pair_off;

  const uint col = uint(lane) * 4u;
  const float4 ln_s = *(const device float4*)(next_ln_s + col);

  const bool do_drop = (p.drop_rate > 0.0f);
  const bool full_drop = (p.drop_rate >= 1.0f);
  const device uchar* mask_u8_t =
      (do_drop && !full_drop && p.use_precomputed_mask)
          ? (mask_u8 + (p.mask_batched ? (t * ulong(N) * 128ul) : 0ul))
          : nullptr;
  uint k0 = 0u, k1 = 0u;
  if (do_drop && !full_drop && !p.use_precomputed_mask) {
    const ulong rk = p.rng_batched ? (t * 2ul) : 0ul;
    k0 = rng_keys[rk + 0ul];
    k1 = rng_keys[rk + 1ul];
  }

  const uint ml0a = uint(r_sg + sc.y);
  const uint ml1a = ml0a + 8u;
  const uint ml0b = ml0a + 16u;
  const uint ml1b = ml0a + 24u;
  const uint c4_0 = uint(c_sg + sc.x) >> 2;
  const uint c4_1 = c4_0 + 4u;

  for (int ii = 0; ii < 2; ++ii) {
    const int i_tile = i0 + ii * 8;
    if (!ALIGN_N && i_tile >= N) break;
    const int gi_ln = i_tile + int(sg);
    float4 ds_i = float4(1.0f);
    if (full_drop) {
      ds_i = float4(0.0f);
    } else if (do_drop && (ALIGN_N || gi_ln < N)) {
      const uint bits = tap_keep_bits_4(
          p.use_precomputed_mask != 0, mask_u8_t, k0, k1, uint(gi_ln), col, p.keep_rate);
      ds_i = tap_bits_to_scale4(bits, p.inv_keep);
    }

    for (int jj = 0; jj < 2; ++jj) {
      const int j_tile = j0 + jj * 8;
      if (!ALIGN_N && j_tile >= N) break;

      // Phase 1: coalesced full-row 8 x 256B LN bwd -> d_pair_in + dop_tg.
      #pragma unroll
      for (uint lj = 0; lj < 8u; ++lj) {
        const int gj = j_tile + int(lj);
        if (ALIGN_N || (gi_ln < N && gj < N)) {
          const ulong off = (ulong(gi_ln) * ulong(N) + ulong(gj)) * 128ul + col;
          const float4 pv = tap_bf4_to_f4(*(const device bf16x4*)(pair_post_t + off));
          const float4 dp_out = tap_bf4_to_f4(*(const device bf16x4*)(d_pair_out_t + off));
          const float4 d_ln = tap_bf4_to_f4(*(const device bf16x4*)(d_pt_ln_t + off));
          const float4 d_pv = dp_out + tap_haiku_ln_bwd_dx_128(pv, d_ln, ln_s, p.eps);
          *(device bf16x4*)(d_pair_in_t + off) = tap_f4_to_bf4(d_pv);
          const float rv = float(valid_t[gj]);
          dop_tg[(lj * 8u + sg) * kTapTgStrideV4 + lane] = tap_f4_to_bf4((rv * d_pv) * ds_i);
        } else {
          dop_tg[(lj * 8u + sg) * kTapTgStrideV4 + lane] = bf16x4(bf16(0.0f));
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Phase 2: NAX dop_tg @ w_o^T (reusing wb0, wb1 2x across r_sg/r_sg+16).
      frag_f32 da00 = frag_f32(0.0f), da01 = frag_f32(0.0f);
      frag_f32 da10 = frag_f32(0.0f), da11 = frag_f32(0.0f);
      #pragma unroll
      for (int kk = 0; kk < 128; kk += 16) {
        frag_bf16 ao0, ao1, wb0, wb1;
        tap_load_frag_tg(ao0, dop_tg, r_sg, kk >> 2, kTapTgStrideV4, sc);
        tap_load_frag_tg(ao1, dop_tg, r_sg + 16, kk >> 2, kTapTgStrideV4, sc);
        tap_load_frag_vec(wb0, w_o, c_sg, kk, 128, sc);
        tap_load_frag_vec(wb1, w_o, c_sg + 16, kk, 128, sc);
        tap_nax_mma_16x32x16<true>(da00, da01, ao0, wb0, wb1);
        tap_nax_mma_16x32x16<true>(da10, da11, ao1, wb0, wb1);
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      dop_tg[ml0a * kTapTgStrideV4 + c4_0] = tap_f4_to_bf4(float4(da00[0], da00[1], da00[2], da00[3]));
      dop_tg[ml0a * kTapTgStrideV4 + c4_1] = tap_f4_to_bf4(float4(da01[0], da01[1], da01[2], da01[3]));
      dop_tg[ml1a * kTapTgStrideV4 + c4_0] = tap_f4_to_bf4(float4(da00[4], da00[5], da00[6], da00[7]));
      dop_tg[ml1a * kTapTgStrideV4 + c4_1] = tap_f4_to_bf4(float4(da01[4], da01[5], da01[6], da01[7]));
      dop_tg[ml0b * kTapTgStrideV4 + c4_0] = tap_f4_to_bf4(float4(da10[0], da10[1], da10[2], da10[3]));
      dop_tg[ml0b * kTapTgStrideV4 + c4_1] = tap_f4_to_bf4(float4(da11[0], da11[1], da11[2], da11[3]));
      dop_tg[ml1b * kTapTgStrideV4 + c4_0] = tap_f4_to_bf4(float4(da10[4], da10[5], da10[6], da10[7]));
      dop_tg[ml1b * kTapTgStrideV4 + c4_1] = tap_f4_to_bf4(float4(da11[4], da11[5], da11[6], da11[7]));

      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Phase 3: coalesced full-row 8 x 256B transposed writes to d_attn_out_t.
      const int gj_out = j_tile + int(sg);
      if (ALIGN_N || gj_out < N) {
        #pragma unroll
        for (uint li = 0; li < 8u; ++li) {
          const int gi = i_tile + int(li);
          if (ALIGN_N || gi < N) {
            const ulong o_t = (ulong(gj_out) * ulong(N) + ulong(gi)) * 128ul + col;
            *(device bf16x4*)(d_attn_t_base + o_t) = dop_tg[(sg * 8u + li) * kTapTgStrideV4 + lane];
          }
        }
      }

      if (ii == 0 || jj == 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

#define DEFINE_TAP_FWD_M2(AN, SUFFIX) \
[[kernel]] void ta_out_post_fwd_m2_c128_##SUFFIX( \
    const device bf16* pair_in [[buffer(0)]], \
    const device bf16* attn_out [[buffer(1)]], \
    const device bf16* w_o [[buffer(2)]], \
    const device float* b_o [[buffer(3)]], \
    const device bf16* valid_mask [[buffer(4)]], \
    const device float* next_ln_s [[buffer(5)]], \
    const device float* next_ln_o [[buffer(6)]], \
    const device bf16* feat_2d_w [[buffer(7)]], \
    const device uchar* mask_u8 [[buffer(8)]], \
    const device uint* rng_keys [[buffer(9)]], \
    device bf16* pair_out [[buffer(10)]], \
    device bf16* next_ln_t [[buffer(11)]], \
    device bf16* proj4_t [[buffer(12)]], \
    constant TaPostParams& p [[buffer(13)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float4 raw_tg[1152]; \
  threadgroup bf16 p4_tg[64][4]; \
  ta_out_post_fwd_m2_impl<AN>( \
      pair_in, attn_out, w_o, b_o, valid_mask, next_ln_s, next_ln_o, \
      feat_2d_w, mask_u8, rng_keys, pair_out, next_ln_t, proj4_t, p, \
      tgid, sg, ushort(lane), raw_tg, p4_tg); \
}

#define DEFINE_TAP_FWD_M3(AN, SUFFIX) \
[[kernel]] void ta_out_post_fwd_m3_c128_##SUFFIX( \
    const device bf16* pair_in [[buffer(0)]], \
    const device bf16* attn_out_t [[buffer(1)]], \
    const device bf16* w_o [[buffer(2)]], \
    const device float* b_o [[buffer(3)]], \
    const device bf16* valid_mask [[buffer(4)]], \
    const device float* next_ln_s [[buffer(5)]], \
    const device float* next_ln_o [[buffer(6)]], \
    const device uchar* mask_u8 [[buffer(7)]], \
    const device uint* rng_keys [[buffer(8)]], \
    device bf16* pair_out [[buffer(9)]], \
    device bf16* pt_ln [[buffer(10)]], \
    constant TaPostParams& p [[buffer(11)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float4 raw_tg[1152]; \
  ta_out_post_fwd_m3_impl<AN>( \
      pair_in, attn_out_t, w_o, b_o, valid_mask, next_ln_s, next_ln_o, \
      mask_u8, rng_keys, pair_out, pt_ln, p, \
      tgid, sg, ushort(lane), raw_tg); \
}

#define DEFINE_TAP_BWD_M2(AN, SUFFIX) \
[[kernel]] void ta_out_post_bwd_m2_c128_##SUFFIX( \
    const device bf16* d_pair_out [[buffer(0)]], \
    const device bf16* d_next_ln_t [[buffer(1)]], \
    const device bf16* d_proj4 [[buffer(2)]], \
    const device bf16* pair_post [[buffer(3)]], \
    const device bf16* valid_mask [[buffer(4)]], \
    const device bf16* w_o [[buffer(5)]], \
    const device float* next_ln_s [[buffer(6)]], \
    const device bf16* feat_2d_w [[buffer(7)]], \
    const device uchar* mask_u8 [[buffer(8)]], \
    const device uint* rng_keys [[buffer(9)]], \
    device bf16* d_pair_in [[buffer(10)]], \
    device bf16* d_attn_out [[buffer(11)]], \
    constant TaPostParams& p [[buffer(12)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float4 raw_tg[1152]; \
  ta_out_post_bwd_m2_impl<AN>( \
      d_pair_out, d_next_ln_t, d_proj4, pair_post, valid_mask, w_o, \
      next_ln_s, feat_2d_w, mask_u8, rng_keys, d_pair_in, d_attn_out, p, \
      tgid, sg, ushort(lane), raw_tg); \
}

#define DEFINE_TAP_BWD_M3(AN, SUFFIX) \
[[kernel]] void ta_out_post_bwd_m3_c128_##SUFFIX( \
    const device bf16* d_pair_out [[buffer(0)]], \
    const device bf16* d_pt_ln [[buffer(1)]], \
    const device bf16* pair_post [[buffer(2)]], \
    const device bf16* valid_mask [[buffer(3)]], \
    const device bf16* w_o [[buffer(4)]], \
    const device float* next_ln_s [[buffer(5)]], \
    const device uchar* mask_u8 [[buffer(6)]], \
    const device uint* rng_keys [[buffer(7)]], \
    device bf16* d_pair_in [[buffer(8)]], \
    device bf16* d_attn_out_t [[buffer(9)]], \
    constant TaPostParams& p [[buffer(10)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float4 raw_tg[1152]; \
  ta_out_post_bwd_m3_impl<AN>( \
      d_pair_out, d_pt_ln, pair_post, valid_mask, w_o, next_ln_s, \
      mask_u8, rng_keys, d_pair_in, d_attn_out_t, p, \
      tgid, sg, ushort(lane), raw_tg); \
}

DEFINE_TAP_FWD_M2(true,  an)
DEFINE_TAP_FWD_M2(false, gn)
DEFINE_TAP_FWD_M3(true,  an)
DEFINE_TAP_FWD_M3(false, gn)
DEFINE_TAP_BWD_M2(true,  an)
DEFINE_TAP_BWD_M2(false, gn)
DEFINE_TAP_BWD_M3(true,  an)
DEFINE_TAP_BWD_M3(false, gn)

// ============================================================================
// Wave M8-3 V3 Static-MPP TriAttnOutPost Kernels:
//   Replaces manual kk+=16 frag loops + volatile barriers with static
//   tensor_inline MPP matmul2d<32, 32, 128> directly over the M6-6 coalesced
//   16x16 TG-staged buffer (row stride = kTapTgStrideV4 * 4 = 144 bf16).
// ============================================================================
template <bool ALIGN_N>
inline void ta_out_post_fwd_m2_v3_impl(
    const device bf16* pair_in,
    const device bf16* attn_out,
    const device bf16* w_o,
    const device float* b_o,
    const device bf16* valid_mask,
    const device float* next_ln_s,
    const device float* next_ln_o,
    const device bf16* feat_2d_w,
    const device uchar* mask_u8,
    const device uint* rng_keys,
    device bf16* pair_out,
    device bf16* next_ln_t,
    device bf16* proj4_t,
    constant TaPostParams& p,
    uint3 tgid,
    uint sg,
    ushort lane,
    threadgroup float4 raw_tg[1152],
    threadgroup bf16 p4_tg[64][4]) {
  threadgroup bf16x4* buf_tg = (threadgroup bf16x4*)raw_tg;
  threadgroup bf16* buf_bf = (threadgroup bf16*)buf_tg;
  const int N = p.N;
  const int M = p.M;
  const ulong t = ulong(tgid.z);
  const int i0 = int(tgid.y) * 16;
  const int j0 = int(tgid.x) * 16;
  const int r_sg = int(sg >> 2) * 32;
  const int c_sg = int(sg & 3u) * 32;

  const ulong t_pair_off = t * ulong(M) * 128ul;
  const device bf16* pair_in_t = pair_in + t_pair_off;
  const device bf16* attn_out_t = attn_out + t_pair_off;
  const device bf16* valid_t = valid_mask + (p.valid_batched ? (t * ulong(N)) : 0ul);
  device bf16* pair_out_t = pair_out + t_pair_off;
  device bf16* next_ln_out_t = next_ln_t + t_pair_off;

  const uint col = uint(lane) * 4u;
  const float4 ln_s = *(const device float4*)(next_ln_s + col);
  const float4 ln_o = *(const device float4*)(next_ln_o + col);
  const device bf16* wp = feat_2d_w + ulong(col) * 4ul;
  const float4 w0 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 0));
  const float4 w1 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 4));
  const float4 w2 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 8));
  const float4 w3 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 12));

  const bool do_drop = (p.drop_rate > 0.0f);
  const bool full_drop = (p.drop_rate >= 1.0f);
  const device uchar* mask_u8_t =
      (do_drop && !full_drop && p.use_precomputed_mask)
          ? (mask_u8 + (p.mask_batched ? (t * ulong(N) * 128ul) : 0ul))
          : nullptr;
  uint k0 = 0u, k1 = 0u;
  if (do_drop && !full_drop && !p.use_precomputed_mask) {
    const ulong rk = p.rng_batched ? (t * 2ul) : 0ul;
    k0 = rng_keys[rk + 0ul];
    k1 = rng_keys[rk + 1ul];
  }

  auto tA_tg = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      buf_bf, dextents<int32_t, 2>(128, 64), array<int32_t, 2>{1, kTapTgStrideV4 * 4});
  auto tWo = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_o), dextents<int32_t, 2>(128, 128), array<int32_t, 2>{1, 128});
  auto sA = tA_tg.template slice<128, 32>(0, r_sg);
  auto sWo = tWo.template slice<32, 128>(c_sg, 0);
  constexpr auto desc = matmul2d_descriptor(
      32, 32, 128, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;

  for (int ii = 0; ii < 2; ++ii) {
    const int i_tile = i0 + ii * 8;
    if (!ALIGN_N && i_tile >= N) break;
    const int gi_ln = i_tile + int(sg);

    for (int jj = 0; jj < 2; ++jj) {
      const int j_tile = j0 + jj * 8;
      if (!ALIGN_N && j_tile >= N) break;

      if (ALIGN_N || gi_ln < N) {
        #pragma unroll
        for (uint lj = 0; lj < 8u; ++lj) {
          const int gj = j_tile + int(lj);
          const bf16x4 v = (ALIGN_N || gj < N)
              ? *(const device bf16x4*)(attn_out_t + (ulong(gi_ln) * ulong(N) + ulong(gj)) * 128ul + col)
              : bf16x4(bf16(0.0f));
          buf_tg[(sg * 8u + lj) * kTapTgStrideV4 + lane] = v;
        }
      } else {
        #pragma unroll
        for (uint lj = 0; lj < 8u; ++lj) {
          buf_tg[(sg * 8u + lj) * kTapTgStrideV4 + lane] = bf16x4(bf16(0.0f));
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto ov = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sWo), float>();
      op.run(sA, sWo, ov);

      threadgroup_barrier(mem_flags::mem_threadgroup);

      #pragma unroll
      for (ushort i = 0; i < ov.get_capacity(); ++i) {
        if (ov.is_valid_element(i)) {
          auto idx = ov.get_multidimensional_index(i);
          const uint ml = uint(r_sg) + uint(idx[1]);
          const uint c_off = uint(c_sg) + uint(idx[0]);
          buf_bf[ml * uint(kTapTgStrideV4 * 4) + c_off] = bf16(ov[i]);
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (ALIGN_N || gi_ln < N) {
        const float rv = float(valid_t[gi_ln]);
        const float4 bo = *(const device float4*)(b_o + col);
        #pragma unroll
        for (uint lj = 0; lj < 8u; ++lj) {
          const int gj = j_tile + int(lj);
          if (ALIGN_N || gj < N) {
            const uint ml = sg * 8u + lj;
            const ulong off = (ulong(gi_ln) * ulong(N) + ulong(gj)) * 128ul + col;
            float4 x = tap_round_bf4(rv * tap_bf4_to_f4(buf_tg[ml * kTapTgStrideV4 + lane]) + bo);
            if (do_drop) {
              if (full_drop) {
                x = float4(0.0f);
              } else {
                const uint bits = tap_keep_bits_4(
                    p.use_precomputed_mask != 0, mask_u8_t, k0, k1,
                    uint(gj), col, p.keep_rate);
                x = tap_round_bf4(x * tap_bits_to_scale4(bits, p.inv_keep));
              }
            }
            const float4 p_in = tap_bf4_to_f4(*(const device bf16x4*)(pair_in_t + off));
            const bf16x4 pv_bf = tap_f4_to_bf4(p_in + x);
            *(device bf16x4*)(pair_out_t + off) = pv_bf;
            const float4 pv = tap_bf4_to_f4(pv_bf);
            const float mean = simd_sum((pv[0] + pv[1]) + (pv[2] + pv[3])) * (1.0f / 128.0f);
            const float4 d = pv - mean;
            const float rstd = rsqrt(simd_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f) + p.eps);
            const bf16x4 lnv_bf = tap_f4_to_bf4((d * rstd) * ln_s + ln_o);
            buf_tg[ml * kTapTgStrideV4 + lane] = lnv_bf;
            const float4 lnv = tap_bf4_to_f4(lnv_bf);
            float4 acc = lnv[0] * w0 + lnv[1] * w1 + lnv[2] * w2 + lnv[3] * w3;
            acc[0] = simd_sum(acc[0]);
            acc[1] = simd_sum(acc[1]);
            acc[2] = simd_sum(acc[2]);
            acc[3] = simd_sum(acc[3]);
            if (lane < 4u) {
              p4_tg[ml][lane] = bf16(acc[lane]);
            }
          }
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int gj_out = j_tile + int(sg);
      if (ALIGN_N || gj_out < N) {
        #pragma unroll
        for (uint li = 0; li < 8u; ++li) {
          const int gi = i_tile + int(li);
          if (ALIGN_N || gi < N) {
            const uint ml = li * 8u + sg;
            const ulong row_t = ulong(gj_out) * ulong(N) + ulong(gi);
            *(device bf16x4*)(next_ln_out_t + row_t * 128ul + col) = buf_tg[ml * kTapTgStrideV4 + lane];
            if (lane < 4u) {
              proj4_t[(t * 4ul + ulong(lane)) * ulong(M) + row_t] = p4_tg[ml][lane];
            }
          }
        }
      }

      if (ii == 0 || jj == 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

template <bool ALIGN_N>
inline void ta_out_post_bwd_m2_v3_impl(
    const device bf16* d_pair_out,
    const device bf16* d_next_ln_t,
    const device bf16* d_proj4,
    const device bf16* pair_post,
    const device bf16* valid_mask,
    const device bf16* w_o,
    const device float* next_ln_s,
    const device bf16* feat_2d_w,
    const device uchar* mask_u8,
    const device uint* rng_keys,
    device bf16* d_pair_in,
    device bf16* d_attn_out,
    constant TaPostParams& p,
    uint3 tgid,
    uint sg,
    ushort lane,
    threadgroup float4 raw_tg[1152]) {
  threadgroup bf16x4* dop_tg = (threadgroup bf16x4*)raw_tg;
  threadgroup bf16* dop_bf = (threadgroup bf16*)dop_tg;
  const int N = p.N;
  const int M = p.M;
  const ulong t = ulong(tgid.z);
  const int i0 = int(tgid.y) * 16;
  const int j0 = int(tgid.x) * 16;
  const int r_sg = int(sg >> 2) * 32;
  const int c_sg = int(sg & 3u) * 32;

  const ulong t_pair_off = t * ulong(M) * 128ul;
  const device bf16* d_pair_out_t = d_pair_out + t_pair_off;
  const device bf16* d_next_ln_base = d_next_ln_t + t_pair_off;
  const device bf16* pair_post_t = pair_post + t_pair_off;
  const device bf16* valid_t = valid_mask + (p.valid_batched ? (t * ulong(N)) : 0ul);
  device bf16* d_pair_in_t = d_pair_in + t_pair_off;
  device bf16* d_attn_out_t = d_attn_out + t_pair_off;

  const uint col = uint(lane) * 4u;
  const float4 ln_s = *(const device float4*)(next_ln_s + col);
  const device bf16* wp = feat_2d_w + ulong(col) * 4ul;
  const float4 fw0 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 0));
  const float4 fw1 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 4));
  const float4 fw2 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 8));
  const float4 fw3 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 12));

  const bool do_drop = (p.drop_rate > 0.0f);
  const bool full_drop = (p.drop_rate >= 1.0f);
  const device uchar* mask_u8_t =
      (do_drop && !full_drop && p.use_precomputed_mask)
          ? (mask_u8 + (p.mask_batched ? (t * ulong(N) * 128ul) : 0ul))
          : nullptr;
  uint k0 = 0u, k1 = 0u;
  if (do_drop && !full_drop && !p.use_precomputed_mask) {
    const ulong rk = p.rng_batched ? (t * 2ul) : 0ul;
    k0 = rng_keys[rk + 0ul];
    k1 = rng_keys[rk + 1ul];
  }

  auto tDop = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      dop_bf, dextents<int32_t, 2>(128, 64), array<int32_t, 2>{1, kTapTgStrideV4 * 4});
  auto tWo = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_o), dextents<int32_t, 2>(128, 128), array<int32_t, 2>{1, 128});
  auto sDop = tDop.template slice<128, 32>(0, r_sg);
  auto sWo_t = tWo.template slice<128, 32>(0, c_sg);
  constexpr auto desc = matmul2d_descriptor(
      32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;

  for (int ii = 0; ii < 2; ++ii) {
    const int i_tile = i0 + ii * 8;
    if (!ALIGN_N && i_tile >= N) break;
    const int gi_ln = i_tile + int(sg);
    const float rv_ln = (ALIGN_N || gi_ln < N) ? float(valid_t[gi_ln]) : 0.0f;

    for (int jj = 0; jj < 2; ++jj) {
      const int j_tile = j0 + jj * 8;
      if (!ALIGN_N && j_tile >= N) break;

      bf16x4 dop_reg[2][4];
      #pragma unroll
      for (int jh = 0; jh < 2; ++jh) {
        const int j_sub = j_tile + jh * 4;
        {
          const uint lj = sg >> 1;
          const uint li_base = (sg & 1u) * 4u;
          const int gj = j_sub + int(lj);
          if (ALIGN_N || gj < N) {
            const uint p4_h = uint(lane) >> 2;
            const uint p4_k = uint(lane) & 3u;
            const int p4_gi = i_tile + int(li_base + p4_k);
            const float p4_me = (uint(lane) < 16u && (ALIGN_N || p4_gi < N))
                ? float(d_proj4[(t * 4ul + ulong(p4_h)) * ulong(M) + ulong(gj) * ulong(N) + ulong(p4_gi)])
                : 0.0f;
            #pragma unroll
            for (uint k = 0; k < 4u; ++k) {
              const uint li = li_base + k;
              const int gi = i_tile + int(li);
              if (ALIGN_N || gi < N) {
                const ulong row_t = ulong(gj) * ulong(N) + ulong(gi);
                float4 d_tot = tap_bf4_to_f4(*(const device bf16x4*)(d_next_ln_base + row_t * 128ul + col));
                const float4 db = float4(
                    simd_shuffle(p4_me, ushort(k)),
                    simd_shuffle(p4_me, ushort(4u + k)),
                    simd_shuffle(p4_me, ushort(8u + k)),
                    simd_shuffle(p4_me, ushort(12u + k)));
                d_tot += float4(dot(db, fw0), dot(db, fw1), dot(db, fw2), dot(db, fw3));
                raw_tg[(lj * 8u + li) * 32u + lane] = d_tot;
              }
            }
          }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint lj = 0; lj < 4u; ++lj) {
          dop_reg[jh][lj] = bf16x4(bf16(0.0f));
          const int gj = j_sub + int(lj);
          if (ALIGN_N || (gi_ln < N && gj < N)) {
            const ulong off = (ulong(gi_ln) * ulong(N) + ulong(gj)) * 128ul + col;
            const float4 pv = tap_bf4_to_f4(*(const device bf16x4*)(pair_post_t + off));
            const float4 dp_out = tap_bf4_to_f4(*(const device bf16x4*)(d_pair_out_t + off));
            const float4 d_pv = dp_out + tap_haiku_ln_bwd_dx_128(pv, raw_tg[(lj * 8u + sg) * 32u + lane], ln_s, p.eps);
            *(device bf16x4*)(d_pair_in_t + off) = tap_f4_to_bf4(d_pv);
            float4 ds = float4(1.0f);
            if (do_drop) {
              if (full_drop) {
                ds = float4(0.0f);
              } else {
                const uint bits = tap_keep_bits_4(
                    p.use_precomputed_mask != 0, mask_u8_t, k0, k1, uint(gj), col, p.keep_rate);
                ds = tap_bits_to_scale4(bits, p.inv_keep);
              }
            }
            dop_reg[jh][lj] = tap_f4_to_bf4((rv_ln * d_pv) * ds);
          }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      #pragma unroll
      for (uint jh = 0; jh < 2u; ++jh) {
        #pragma unroll
        for (uint lj = 0; lj < 4u; ++lj) {
          dop_tg[(sg * 8u + jh * 4u + lj) * kTapTgStrideV4 + lane] = dop_reg[jh][lj];
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto da = op.template get_destination_cooperative_tensor<decltype(sDop), decltype(sWo_t), float>();
      op.run(sDop, sWo_t, da);

      threadgroup_barrier(mem_flags::mem_threadgroup);

      #pragma unroll
      for (ushort i = 0; i < da.get_capacity(); ++i) {
        if (da.is_valid_element(i)) {
          auto idx = da.get_multidimensional_index(i);
          const uint ml = uint(r_sg) + uint(idx[1]);
          const uint c_off = uint(c_sg) + uint(idx[0]);
          dop_bf[ml * uint(kTapTgStrideV4 * 4) + c_off] = bf16(da[i]);
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (ALIGN_N || gi_ln < N) {
        #pragma unroll
        for (uint lj = 0; lj < 8u; ++lj) {
          const int gj = j_tile + int(lj);
          if (ALIGN_N || gj < N) {
            const ulong o = (ulong(gi_ln) * ulong(N) + ulong(gj)) * 128ul + col;
            *(device bf16x4*)(d_attn_out_t + o) = dop_tg[(sg * 8u + lj) * kTapTgStrideV4 + lane];
          }
        }
      }

      if (ii == 0 || jj == 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

template <bool ALIGN_N>
inline void ta_out_post_fwd_m3_v3_impl(
    const device bf16* pair_in,
    const device bf16* attn_out_t,
    const device bf16* w_o,
    const device float* b_o,
    const device bf16* valid_mask,
    const device float* next_ln_s,
    const device float* next_ln_o,
    const device uchar* mask_u8,
    const device uint* rng_keys,
    device bf16* pair_out,
    device bf16* pt_ln,
    constant TaPostParams& p,
    uint3 tgid,
    uint sg,
    ushort lane,
    threadgroup float4 raw_tg[1152]) {
  threadgroup bf16x4* buf_tg = (threadgroup bf16x4*)raw_tg;
  threadgroup bf16* buf_bf = (threadgroup bf16*)buf_tg;
  const int N = p.N;
  const int M = p.M;
  const ulong t = ulong(tgid.z);
  const int i0 = int(tgid.y) * 16;
  const int j0 = int(tgid.x) * 16;
  const int r_sg = int(sg >> 2) * 32;
  const int c_sg = int(sg & 3u) * 32;

  const ulong t_pair_off = t * ulong(M) * 128ul;
  const device bf16* pair_in_t = pair_in + t_pair_off;
  const device bf16* attn_t_base = attn_out_t + t_pair_off;
  const device bf16* valid_t = valid_mask + (p.valid_batched ? (t * ulong(N)) : 0ul);
  device bf16* pair_out_t = pair_out + t_pair_off;
  device bf16* pt_ln_t = pt_ln + t_pair_off;

  const uint col = uint(lane) * 4u;
  const float4 ln_s = *(const device float4*)(next_ln_s + col);
  const float4 ln_o = *(const device float4*)(next_ln_o + col);

  const bool do_drop = (p.drop_rate > 0.0f);
  const bool full_drop = (p.drop_rate >= 1.0f);
  const device uchar* mask_u8_t =
      (do_drop && !full_drop && p.use_precomputed_mask)
          ? (mask_u8 + (p.mask_batched ? (t * ulong(N) * 128ul) : 0ul))
          : nullptr;
  uint k0 = 0u, k1 = 0u;
  if (do_drop && !full_drop && !p.use_precomputed_mask) {
    const ulong rk = p.rng_batched ? (t * 2ul) : 0ul;
    k0 = rng_keys[rk + 0ul];
    k1 = rng_keys[rk + 1ul];
  }

  auto tA_tg = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      buf_bf, dextents<int32_t, 2>(128, 64), array<int32_t, 2>{1, kTapTgStrideV4 * 4});
  auto tWo = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_o), dextents<int32_t, 2>(128, 128), array<int32_t, 2>{1, 128});
  auto sA = tA_tg.template slice<128, 32>(0, r_sg);
  auto sWo = tWo.template slice<32, 128>(c_sg, 0);
  constexpr auto desc = matmul2d_descriptor(
      32, 32, 128, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;

  for (int ii = 0; ii < 2; ++ii) {
    const int i_tile = i0 + ii * 8;
    if (!ALIGN_N && i_tile >= N) break;
    const int gi_ln = i_tile + int(sg);
    float4 ds_i = float4(1.0f);
    if (full_drop) {
      ds_i = float4(0.0f);
    } else if (do_drop && (ALIGN_N || gi_ln < N)) {
      const uint bits = tap_keep_bits_4(
          p.use_precomputed_mask != 0, mask_u8_t, k0, k1, uint(gi_ln), col, p.keep_rate);
      ds_i = tap_bits_to_scale4(bits, p.inv_keep);
    }

    for (int jj = 0; jj < 2; ++jj) {
      const int j_tile = j0 + jj * 8;
      if (!ALIGN_N && j_tile >= N) break;

      const int gj_in = j_tile + int(sg);
      if (ALIGN_N || gj_in < N) {
        #pragma unroll
        for (uint li = 0; li < 8u; ++li) {
          const int gi = i_tile + int(li);
          const bf16x4 v = (ALIGN_N || gi < N)
              ? *(const device bf16x4*)(attn_t_base + (ulong(gj_in) * ulong(N) + ulong(gi)) * 128ul + col)
              : bf16x4(bf16(0.0f));
          buf_tg[(sg * 8u + li) * kTapTgStrideV4 + lane] = v;
        }
      } else {
        #pragma unroll
        for (uint li = 0; li < 8u; ++li) {
          buf_tg[(sg * 8u + li) * kTapTgStrideV4 + lane] = bf16x4(bf16(0.0f));
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto ov = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sWo), float>();
      op.run(sA, sWo, ov);

      threadgroup_barrier(mem_flags::mem_threadgroup);

      #pragma unroll
      for (ushort i = 0; i < ov.get_capacity(); ++i) {
        if (ov.is_valid_element(i)) {
          auto idx = ov.get_multidimensional_index(i);
          const uint ml = uint(r_sg) + uint(idx[1]);
          const uint c_off = uint(c_sg) + uint(idx[0]);
          buf_bf[ml * uint(kTapTgStrideV4 * 4) + c_off] = bf16(ov[i]);
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (ALIGN_N || gi_ln < N) {
        const float4 bo = *(const device float4*)(b_o + col);
        #pragma unroll
        for (uint lj = 0; lj < 8u; ++lj) {
          const int gj = j_tile + int(lj);
          if (ALIGN_N || gj < N) {
            const float rv = float(valid_t[gj]);
            float4 x = tap_round_bf4(rv * tap_bf4_to_f4(buf_tg[(lj * 8u + sg) * kTapTgStrideV4 + lane]) + bo);
            if (full_drop) {
              x = float4(0.0f);
            } else if (do_drop) {
              x = tap_round_bf4(x * ds_i);
            }
            const ulong off = (ulong(gi_ln) * ulong(N) + ulong(gj)) * 128ul + col;
            const float4 p_in = tap_bf4_to_f4(*(const device bf16x4*)(pair_in_t + off));
            const float4 pv = tap_round_bf4(p_in + x);
            *(device bf16x4*)(pair_out_t + off) = tap_f4_to_bf4(pv);

            const float mean = simd_sum((pv[0] + pv[1]) + (pv[2] + pv[3])) * (1.0f / 128.0f);
            const float4 d = pv - mean;
            const float rstd = rsqrt(simd_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f) + p.eps);
            *(device bf16x4*)(pt_ln_t + off) = tap_f4_to_bf4((d * rstd) * ln_s + ln_o);
          }
        }
      }

      if (ii == 0 || jj == 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

template <bool ALIGN_N>
inline void ta_out_post_bwd_m3_v3_impl(
    const device bf16* d_pair_out,
    const device bf16* d_pt_ln,
    const device bf16* pair_post,
    const device bf16* valid_mask,
    const device bf16* w_o,
    const device float* next_ln_s,
    const device uchar* mask_u8,
    const device uint* rng_keys,
    device bf16* d_pair_in,
    device bf16* d_attn_out_t,
    constant TaPostParams& p,
    uint3 tgid,
    uint sg,
    ushort lane,
    threadgroup float4 raw_tg[1152]) {
  threadgroup bf16x4* dop_tg = (threadgroup bf16x4*)raw_tg;
  threadgroup bf16* dop_bf = (threadgroup bf16*)dop_tg;
  const int N = p.N;
  const int M = p.M;
  const ulong t = ulong(tgid.z);
  const int i0 = int(tgid.y) * 16;
  const int j0 = int(tgid.x) * 16;
  const int r_sg = int(sg >> 2) * 32;
  const int c_sg = int(sg & 3u) * 32;

  const ulong t_pair_off = t * ulong(M) * 128ul;
  const device bf16* d_pair_out_t = d_pair_out + t_pair_off;
  const device bf16* d_pt_ln_t = d_pt_ln + t_pair_off;
  const device bf16* pair_post_t = pair_post + t_pair_off;
  const device bf16* valid_t = valid_mask + (p.valid_batched ? (t * ulong(N)) : 0ul);
  device bf16* d_pair_in_t = d_pair_in + t_pair_off;
  device bf16* d_attn_t_base = d_attn_out_t + t_pair_off;

  const uint col = uint(lane) * 4u;
  const float4 ln_s = *(const device float4*)(next_ln_s + col);

  const bool do_drop = (p.drop_rate > 0.0f);
  const bool full_drop = (p.drop_rate >= 1.0f);
  const device uchar* mask_u8_t =
      (do_drop && !full_drop && p.use_precomputed_mask)
          ? (mask_u8 + (p.mask_batched ? (t * ulong(N) * 128ul) : 0ul))
          : nullptr;
  uint k0 = 0u, k1 = 0u;
  if (do_drop && !full_drop && !p.use_precomputed_mask) {
    const ulong rk = p.rng_batched ? (t * 2ul) : 0ul;
    k0 = rng_keys[rk + 0ul];
    k1 = rng_keys[rk + 1ul];
  }

  auto tDop = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      dop_bf, dextents<int32_t, 2>(128, 64), array<int32_t, 2>{1, kTapTgStrideV4 * 4});
  auto tWo = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_o), dextents<int32_t, 2>(128, 128), array<int32_t, 2>{1, 128});
  auto sDop = tDop.template slice<128, 32>(0, r_sg);
  auto sWo_t = tWo.template slice<128, 32>(0, c_sg);
  constexpr auto desc = matmul2d_descriptor(
      32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;

  for (int ii = 0; ii < 2; ++ii) {
    const int i_tile = i0 + ii * 8;
    if (!ALIGN_N && i_tile >= N) break;
    const int gi_ln = i_tile + int(sg);
    float4 ds_i = float4(1.0f);
    if (full_drop) {
      ds_i = float4(0.0f);
    } else if (do_drop && (ALIGN_N || gi_ln < N)) {
      const uint bits = tap_keep_bits_4(
          p.use_precomputed_mask != 0, mask_u8_t, k0, k1, uint(gi_ln), col, p.keep_rate);
      ds_i = tap_bits_to_scale4(bits, p.inv_keep);
    }

    for (int jj = 0; jj < 2; ++jj) {
      const int j_tile = j0 + jj * 8;
      if (!ALIGN_N && j_tile >= N) break;

      #pragma unroll
      for (uint lj = 0; lj < 8u; ++lj) {
        const int gj = j_tile + int(lj);
        if (ALIGN_N || (gi_ln < N && gj < N)) {
          const ulong off = (ulong(gi_ln) * ulong(N) + ulong(gj)) * 128ul + col;
          const float4 pv = tap_bf4_to_f4(*(const device bf16x4*)(pair_post_t + off));
          const float4 dp_out = tap_bf4_to_f4(*(const device bf16x4*)(d_pair_out_t + off));
          const float4 d_ln = tap_bf4_to_f4(*(const device bf16x4*)(d_pt_ln_t + off));
          const float4 d_pv = dp_out + tap_haiku_ln_bwd_dx_128(pv, d_ln, ln_s, p.eps);
          *(device bf16x4*)(d_pair_in_t + off) = tap_f4_to_bf4(d_pv);
          const float rv = float(valid_t[gj]);
          dop_tg[(lj * 8u + sg) * kTapTgStrideV4 + lane] = tap_f4_to_bf4((rv * d_pv) * ds_i);
        } else {
          dop_tg[(lj * 8u + sg) * kTapTgStrideV4 + lane] = bf16x4(bf16(0.0f));
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto da = op.template get_destination_cooperative_tensor<decltype(sDop), decltype(sWo_t), float>();
      op.run(sDop, sWo_t, da);

      threadgroup_barrier(mem_flags::mem_threadgroup);

      #pragma unroll
      for (ushort i = 0; i < da.get_capacity(); ++i) {
        if (da.is_valid_element(i)) {
          auto idx = da.get_multidimensional_index(i);
          const uint ml = uint(r_sg) + uint(idx[1]);
          const uint c_off = uint(c_sg) + uint(idx[0]);
          dop_bf[ml * uint(kTapTgStrideV4 * 4) + c_off] = bf16(da[i]);
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int gj_out = j_tile + int(sg);
      if (ALIGN_N || gj_out < N) {
        #pragma unroll
        for (uint li = 0; li < 8u; ++li) {
          const int gi = i_tile + int(li);
          if (ALIGN_N || gi < N) {
            const ulong o_t = (ulong(gj_out) * ulong(N) + ulong(gi)) * 128ul + col;
            *(device bf16x4*)(d_attn_t_base + o_t) = dop_tg[(sg * 8u + li) * kTapTgStrideV4 + lane];
          }
        }
      }

      if (ii == 0 || jj == 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

#define DEFINE_TAP_FWD_M2_V3(AN, SUFFIX) \
[[kernel]] void ta_out_post_fwd_m2_v3_c128_##SUFFIX( \
    const device bf16* pair_in [[buffer(0)]], \
    const device bf16* attn_out [[buffer(1)]], \
    const device bf16* w_o [[buffer(2)]], \
    const device float* b_o [[buffer(3)]], \
    const device bf16* valid_mask [[buffer(4)]], \
    const device float* next_ln_s [[buffer(5)]], \
    const device float* next_ln_o [[buffer(6)]], \
    const device bf16* feat_2d_w [[buffer(7)]], \
    const device uchar* mask_u8 [[buffer(8)]], \
    const device uint* rng_keys [[buffer(9)]], \
    device bf16* pair_out [[buffer(10)]], \
    device bf16* next_ln_t [[buffer(11)]], \
    device bf16* proj4_t [[buffer(12)]], \
    constant TaPostParams& p [[buffer(13)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float4 raw_tg[1152]; \
  threadgroup bf16 p4_tg[64][4]; \
  ta_out_post_fwd_m2_v3_impl<AN>( \
      pair_in, attn_out, w_o, b_o, valid_mask, next_ln_s, next_ln_o, \
      feat_2d_w, mask_u8, rng_keys, pair_out, next_ln_t, proj4_t, p, \
      tgid, sg, ushort(lane), raw_tg, p4_tg); \
}

#define DEFINE_TAP_FWD_M3_V3(AN, SUFFIX) \
[[kernel]] void ta_out_post_fwd_m3_v3_c128_##SUFFIX( \
    const device bf16* pair_in [[buffer(0)]], \
    const device bf16* attn_out_t [[buffer(1)]], \
    const device bf16* w_o [[buffer(2)]], \
    const device float* b_o [[buffer(3)]], \
    const device bf16* valid_mask [[buffer(4)]], \
    const device float* next_ln_s [[buffer(5)]], \
    const device float* next_ln_o [[buffer(6)]], \
    const device uchar* mask_u8 [[buffer(7)]], \
    const device uint* rng_keys [[buffer(8)]], \
    device bf16* pair_out [[buffer(9)]], \
    device bf16* pt_ln [[buffer(10)]], \
    constant TaPostParams& p [[buffer(11)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float4 raw_tg[1152]; \
  ta_out_post_fwd_m3_v3_impl<AN>( \
      pair_in, attn_out_t, w_o, b_o, valid_mask, next_ln_s, next_ln_o, \
      mask_u8, rng_keys, pair_out, pt_ln, p, \
      tgid, sg, ushort(lane), raw_tg); \
}

#define DEFINE_TAP_BWD_M2_V3(AN, SUFFIX) \
[[kernel]] void ta_out_post_bwd_m2_v3_c128_##SUFFIX( \
    const device bf16* d_pair_out [[buffer(0)]], \
    const device bf16* d_next_ln_t [[buffer(1)]], \
    const device bf16* d_proj4 [[buffer(2)]], \
    const device bf16* pair_post [[buffer(3)]], \
    const device bf16* valid_mask [[buffer(4)]], \
    const device bf16* w_o [[buffer(5)]], \
    const device float* next_ln_s [[buffer(6)]], \
    const device bf16* feat_2d_w [[buffer(7)]], \
    const device uchar* mask_u8 [[buffer(8)]], \
    const device uint* rng_keys [[buffer(9)]], \
    device bf16* d_pair_in [[buffer(10)]], \
    device bf16* d_attn_out [[buffer(11)]], \
    constant TaPostParams& p [[buffer(12)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float4 raw_tg[1152]; \
  ta_out_post_bwd_m2_v3_impl<AN>( \
      d_pair_out, d_next_ln_t, d_proj4, pair_post, valid_mask, w_o, \
      next_ln_s, feat_2d_w, mask_u8, rng_keys, d_pair_in, d_attn_out, p, \
      tgid, sg, ushort(lane), raw_tg); \
}

#define DEFINE_TAP_BWD_M3_V3(AN, SUFFIX) \
[[kernel]] void ta_out_post_bwd_m3_v3_c128_##SUFFIX( \
    const device bf16* d_pair_out [[buffer(0)]], \
    const device bf16* d_pt_ln [[buffer(1)]], \
    const device bf16* pair_post [[buffer(2)]], \
    const device bf16* valid_mask [[buffer(3)]], \
    const device bf16* w_o [[buffer(4)]], \
    const device float* next_ln_s [[buffer(5)]], \
    const device uchar* mask_u8 [[buffer(6)]], \
    const device uint* rng_keys [[buffer(7)]], \
    device bf16* d_pair_in [[buffer(8)]], \
    device bf16* d_attn_out_t [[buffer(9)]], \
    constant TaPostParams& p [[buffer(10)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float4 raw_tg[1152]; \
  ta_out_post_bwd_m3_v3_impl<AN>( \
      d_pair_out, d_pt_ln, pair_post, valid_mask, w_o, next_ln_s, \
      mask_u8, rng_keys, d_pair_in, d_attn_out_t, p, \
      tgid, sg, ushort(lane), raw_tg); \
}

DEFINE_TAP_FWD_M2_V3(true,  an)
DEFINE_TAP_FWD_M2_V3(false, gn)
DEFINE_TAP_FWD_M3_V3(true,  an)
DEFINE_TAP_FWD_M3_V3(false, gn)
DEFINE_TAP_BWD_M2_V3(true,  an)
DEFINE_TAP_BWD_M2_V3(false, gn)
DEFINE_TAP_BWD_M3_V3(true,  an)
DEFINE_TAP_BWD_M3_V3(false, gn)

// ============================================================================
// Wave M10-4 V4 Single-Pass 8x8 Static-MPP TriAttnOutPost Kernels:
//   - Eliminates 2x2 sub-tile loop and jh=0..1 half-loop!
//   - Cuts barriers/TG: fwd_m2 19->4, bwd_m2 35->5, fwd_m3 15->3, bwd_m3 15->3!
//   - 100% lossless BF16 x BF16 -> FP32 (relaxed_precision = false everywhere)
//   - Direct tap_ct32_coord bf16x4 stores (zero is_valid_element scalar loops!)
//   - 16 KiB buf_tg[64][32] bf16x4 (+ 512 B p4_tg[64][4] for m2)
// ============================================================================
inline short2 tap_ct32_coord(uint lane) {
  const ushort qid = ushort(lane) >> 2;
  const short sy = short((qid & 4) | ((lane >> 1) & 3));
  const short sx = short(((qid & 2) | (lane & 1)) * 4);
  return short2(sx, sy);
}

template <bool ALIGN_N>
inline void ta_out_post_fwd_m2_v4_impl(
    const device bf16* pair_in,
    const device bf16* attn_out,
    const device bf16* w_o,
    const device float* b_o,
    const device bf16* valid_mask,
    const device float* next_ln_s,
    const device float* next_ln_o,
    const device bf16* feat_2d_w,
    const device uchar* mask_u8,
    const device uint* rng_keys,
    device bf16* pair_out,
    device bf16* next_ln_t,
    device bf16* proj4_t,
    constant TaPostParams& p,
    uint3 tgid,
    uint sg,
    ushort lane,
    threadgroup bf16x4 buf_tg[64][32],
    threadgroup bf16 p4_tg[64][4]) {
  const int N = p.N;
  const int M = p.M;
  const ulong t = ulong(tgid.z);
  const int i0 = int(tgid.y) * 16;
  const int j0 = int(tgid.x) * 16;
  const int r_sg = int(sg >> 2) * 32;
  const int c_sg = int(sg & 3u) * 32;
  const short2 sc = tap_ct32_coord(uint(lane));
  const int sx = int(sc.x), sy = int(sc.y);
  const int c4_0 = (c_sg + sx) >> 2;
  const int c4_1 = c4_0 + 4;

  const ulong t_pair_off = t * ulong(M) * 128ul;
  const device bf16* pair_in_t = pair_in + t_pair_off;
  const device bf16* attn_out_t = attn_out + t_pair_off;
  const device bf16* valid_t = valid_mask + (p.valid_batched ? (t * ulong(N)) : 0ul);
  device bf16* pair_out_t = pair_out + t_pair_off;
  device bf16* next_ln_out_t = next_ln_t + t_pair_off;

  const uint col = uint(lane) * 4u;
  const float4 bo0 = *(const device float4*)(b_o + c_sg + sx);
  const float4 bo1 = *(const device float4*)(b_o + c_sg + sx + 16);
  const float4 ln_s = *(const device float4*)(next_ln_s + col);
  const float4 ln_o = *(const device float4*)(next_ln_o + col);
  const device bf16* wp = feat_2d_w + ulong(col) * 4ul;
  const float4 w0 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 0));
  const float4 w1 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 4));
  const float4 w2 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 8));
  const float4 w3 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 12));

  const bool do_drop = (p.drop_rate > 0.0f);
  const bool full_drop = (p.drop_rate >= 1.0f);
  const device uchar* mask_u8_t =
      (do_drop && !full_drop && p.use_precomputed_mask)
          ? (mask_u8 + (p.mask_batched ? (t * ulong(N) * 128ul) : 0ul))
          : nullptr;
  uint k0 = 0u, k1 = 0u;
  if (do_drop && !full_drop && !p.use_precomputed_mask) {
    const ulong rk = p.rng_batched ? (t * 2ul) : 0ul;
    k0 = rng_keys[rk + 0ul];
    k1 = rng_keys[rk + 1ul];
  }

  auto tA_tg = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      (threadgroup bf16*)&buf_tg[0][0], dextents<int32_t, 2>(128, 64), array<int32_t, 2>{1, 128});
  auto tWo = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_o), dextents<int32_t, 2>(128, 128), array<int32_t, 2>{1, 128});
  auto sA = tA_tg.template slice<128, 32>(0, r_sg);
  auto sWo = tWo.template slice<32, 128>(c_sg, 0);
  constexpr auto desc = matmul2d_descriptor(
      32, 32, 128, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;

  for (int ii = 0; ii < 2; ++ii) {
    const int i_tile = i0 + ii * 8;
    if (!ALIGN_N && i_tile >= N) break;
    const int gi_ln = i_tile + int(sg);
    const int gi0 = i_tile + ((r_sg + sy) >> 3);
    const int gi1 = i_tile + ((r_sg + sy + 8) >> 3);
    const int gi2 = i_tile + ((r_sg + sy + 16) >> 3);
    const int gi3 = i_tile + ((r_sg + sy + 24) >> 3);
    const float rv0 = (ALIGN_N || gi0 < N) ? float(valid_t[gi0]) : 0.0f;
    const float rv1 = (ALIGN_N || gi1 < N) ? float(valid_t[gi1]) : 0.0f;
    const float rv2 = (ALIGN_N || gi2 < N) ? float(valid_t[gi2]) : 0.0f;
    const float rv3 = (ALIGN_N || gi3 < N) ? float(valid_t[gi3]) : 0.0f;

    for (int jj = 0; jj < 2; ++jj) {
      const int j_tile = j0 + jj * 8;
      if (!ALIGN_N && j_tile >= N) break;

      if (ALIGN_N || gi_ln < N) {
        #pragma unroll
        for (uint lj = 0; lj < 8u; ++lj) {
          const int gj = j_tile + int(lj);
          buf_tg[sg * 8u + lj][lane] = (ALIGN_N || gj < N)
              ? *(const device bf16x4*)(attn_out_t + (ulong(gi_ln) * ulong(N) + ulong(gj)) * 128ul + col)
              : bf16x4(bf16(0.0f));
        }
      } else {
        #pragma unroll
        for (uint lj = 0; lj < 8u; ++lj) {
          buf_tg[sg * 8u + lj][lane] = bf16x4(bf16(0.0f));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto ov = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sWo), float>();
      op.run(sA, sWo, ov);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto st_x = [&](ushort base, int r_off, int c4, float rv, float4 bov) {
        float4 v(ov[base + 0], ov[base + 1], ov[base + 2], ov[base + 3]);
        buf_tg[r_sg + sy + r_off][c4] = tap_f4_to_bf4(rv * tap_round_bf4(v) + bov);
      };
      st_x(0, 0, c4_0, rv0, bo0);  st_x(8, 0, c4_1, rv0, bo1);
      st_x(4, 8, c4_0, rv1, bo0);  st_x(12, 8, c4_1, rv1, bo1);
      st_x(16, 16, c4_0, rv2, bo0); st_x(24, 16, c4_1, rv2, bo1);
      st_x(20, 24, c4_0, rv3, bo0); st_x(28, 24, c4_1, rv3, bo1);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (ALIGN_N || gi_ln < N) {
        #pragma unroll
        for (uint lj = 0; lj < 8u; ++lj) {
          const int gj = j_tile + int(lj);
          if (ALIGN_N || gj < N) {
            const uint ml = sg * 8u + lj;
            const ulong off = (ulong(gi_ln) * ulong(N) + ulong(gj)) * 128ul + col;
            float4 x = tap_bf4_to_f4(buf_tg[ml][lane]);
            if (do_drop) {
              if (full_drop) {
                x = float4(0.0f);
              } else {
                const uint bits = tap_keep_bits_4(
                    p.use_precomputed_mask != 0, mask_u8_t, k0, k1,
                    uint(gj), col, p.keep_rate);
                x = tap_round_bf4(x * tap_bits_to_scale4(bits, p.inv_keep));
              }
            }
            const float4 p_in = tap_bf4_to_f4(*(const device bf16x4*)(pair_in_t + off));
            const bf16x4 pv_bf = tap_f4_to_bf4(p_in + x);
            *(device bf16x4*)(pair_out_t + off) = pv_bf;
            const float4 pv = tap_bf4_to_f4(pv_bf);
            const float mean = simd_sum((pv[0] + pv[1]) + (pv[2] + pv[3])) * (1.0f / 128.0f);
            const float4 d = pv - mean;
            const float rstd = rsqrt(simd_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f) + p.eps);
            const bf16x4 lnv_bf = tap_f4_to_bf4((d * rstd) * ln_s + ln_o);
            buf_tg[ml][lane] = lnv_bf;
            const float4 lnv = tap_bf4_to_f4(lnv_bf);
            float4 acc = lnv[0] * w0 + lnv[1] * w1 + lnv[2] * w2 + lnv[3] * w3;
            acc[0] = simd_sum(acc[0]);
            acc[1] = simd_sum(acc[1]);
            acc[2] = simd_sum(acc[2]);
            acc[3] = simd_sum(acc[3]);
            if (lane < 4u) {
              p4_tg[ml][lane] = bf16(acc[lane]);
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int gj_out = j_tile + int(sg);
      if (ALIGN_N || gj_out < N) {
        #pragma unroll
        for (uint li = 0; li < 8u; ++li) {
          const int gi = i_tile + int(li);
          if (ALIGN_N || gi < N) {
            const uint ml = li * 8u + sg;
            const ulong row_t = ulong(gj_out) * ulong(N) + ulong(gi);
            *(device bf16x4*)(next_ln_out_t + row_t * 128ul + col) = buf_tg[ml][lane];
          }
        }
        const uint p4_h = uint(lane) >> 3;
        const uint p4_li = uint(lane) & 7u;
        const int p4_gi = i_tile + int(p4_li);
        if (ALIGN_N || p4_gi < N) {
          proj4_t[(t * 4ul + ulong(p4_h)) * ulong(M) + ulong(gj_out) * ulong(N) + ulong(p4_gi)] =
              p4_tg[p4_li * 8u + sg][p4_h];
        }
      }
      if (ii == 0 || jj == 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

template <bool ALIGN_N>
inline void ta_out_post_bwd_m2_v4_impl(
    const device bf16* d_pair_out,
    const device bf16* d_next_ln_t,
    const device bf16* d_proj4,
    const device bf16* pair_post,
    const device bf16* valid_mask,
    const device bf16* w_o,
    const device float* next_ln_s,
    const device bf16* feat_2d_w,
    const device uchar* mask_u8,
    const device uint* rng_keys,
    device bf16* d_pair_in,
    device bf16* d_attn_out,
    constant TaPostParams& p,
    uint3 tgid,
    uint sg,
    ushort lane,
    threadgroup bf16x4 buf_tg[64][32],
    threadgroup bf16 p4_tg[64][4]) {
  const int N = p.N;
  const int M = p.M;
  const ulong t = ulong(tgid.z);
  const int i0 = int(tgid.y) * 16;
  const int j0 = int(tgid.x) * 16;
  const int r_sg = int(sg >> 2) * 32;
  const int c_sg = int(sg & 3u) * 32;
  const short2 sc = tap_ct32_coord(uint(lane));
  const int sx = int(sc.x), sy = int(sc.y);
  const int c4_0 = (c_sg + sx) >> 2;
  const int c4_1 = c4_0 + 4;

  const ulong t_pair_off = t * ulong(M) * 128ul;
  const device bf16* d_pair_out_t = d_pair_out + t_pair_off;
  const device bf16* d_next_ln_base = d_next_ln_t + t_pair_off;
  const device bf16* pair_post_t = pair_post + t_pair_off;
  const device bf16* valid_t = valid_mask + (p.valid_batched ? (t * ulong(N)) : 0ul);
  device bf16* d_pair_in_t = d_pair_in + t_pair_off;
  device bf16* d_attn_out_t = d_attn_out + t_pair_off;
  const uint col = uint(lane) * 4u;
  const float4 ln_s = *(const device float4*)(next_ln_s + col);
  const device bf16* wp = feat_2d_w + ulong(col) * 4ul;
  const float4 fw0 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 0));
  const float4 fw1 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 4));
  const float4 fw2 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 8));
  const float4 fw3 = tap_bf4_to_f4(*(const device bf16x4*)(wp + 12));

  const bool do_drop = (p.drop_rate > 0.0f);
  const bool full_drop = (p.drop_rate >= 1.0f);
  const device uchar* mask_u8_t =
      (do_drop && !full_drop && p.use_precomputed_mask)
          ? (mask_u8 + (p.mask_batched ? (t * ulong(N) * 128ul) : 0ul))
          : nullptr;
  uint k0 = 0u, k1 = 0u;
  if (do_drop && !full_drop && !p.use_precomputed_mask) {
    const ulong rk = p.rng_batched ? (t * 2ul) : 0ul;
    k0 = rng_keys[rk + 0ul];
    k1 = rng_keys[rk + 1ul];
  }

  auto tDop = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      (threadgroup bf16*)&buf_tg[0][0], dextents<int32_t, 2>(128, 64), array<int32_t, 2>{1, 128});
  auto tWo = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_o), dextents<int32_t, 2>(128, 128), array<int32_t, 2>{1, 128});
  auto sDop = tDop.template slice<128, 32>(0, r_sg);
  auto sWo_t = tWo.template slice<128, 32>(0, c_sg);
  constexpr auto desc = matmul2d_descriptor(
      32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;

  for (int ii = 0; ii < 2; ++ii) {
    const int i_tile = i0 + ii * 8;
    if (!ALIGN_N && i_tile >= N) break;
    const int gi_ln = i_tile + int(sg);
    const float rv_ln = (ALIGN_N || gi_ln < N) ? float(valid_t[gi_ln]) : 0.0f;

    for (int jj = 0; jj < 2; ++jj) {
      const int j_tile = j0 + jj * 8;
      if (!ALIGN_N && j_tile >= N) break;

      const int gj_in = j_tile + int(sg);
      if (ALIGN_N || gj_in < N) {
        #pragma unroll
        for (uint li = 0; li < 8u; ++li) {
          const int gi = i_tile + int(li);
          if (ALIGN_N || gi < N) {
            const ulong row_t = ulong(gj_in) * ulong(N) + ulong(gi);
            buf_tg[sg * 8u + li][lane] = *(const device bf16x4*)(d_next_ln_base + row_t * 128ul + col);
          }
        }
        const uint p4_h = uint(lane) >> 3;
        const uint p4_li = uint(lane) & 7u;
        const int p4_gi = i_tile + int(p4_li);
        p4_tg[sg * 8u + p4_li][p4_h] = (ALIGN_N || p4_gi < N)
            ? d_proj4[(t * 4ul + ulong(p4_h)) * ulong(M) + ulong(gj_in) * ulong(N) + ulong(p4_gi)]
            : bf16(0.0f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      bf16x4 dop_reg[8];
      #pragma unroll
      for (uint lj = 0; lj < 8u; ++lj) {
        dop_reg[lj] = bf16x4(bf16(0.0f));
        const int gj = j_tile + int(lj);
        if (ALIGN_N || (gi_ln < N && gj < N)) {
          const uint ml_t = lj * 8u + sg;
          const float4 db = float4(float(p4_tg[ml_t][0]), float(p4_tg[ml_t][1]),
                                   float(p4_tg[ml_t][2]), float(p4_tg[ml_t][3]));
          const float4 d_tot = tap_bf4_to_f4(buf_tg[ml_t][lane]) +
                               float4(dot(db, fw0), dot(db, fw1), dot(db, fw2), dot(db, fw3));
          const ulong off = (ulong(gi_ln) * ulong(N) + ulong(gj)) * 128ul + col;
          const float4 pv = tap_bf4_to_f4(*(const device bf16x4*)(pair_post_t + off));
          const float4 dp_out = tap_bf4_to_f4(*(const device bf16x4*)(d_pair_out_t + off));
          const float4 d_pv = dp_out + tap_haiku_ln_bwd_dx_128(pv, d_tot, ln_s, p.eps);
          *(device bf16x4*)(d_pair_in_t + off) = tap_f4_to_bf4(d_pv);
          float4 ds = float4(1.0f);
          if (do_drop) {
            if (full_drop) {
              ds = float4(0.0f);
            } else {
              const uint bits = tap_keep_bits_4(
                  p.use_precomputed_mask != 0, mask_u8_t, k0, k1, uint(gj), col, p.keep_rate);
              ds = tap_bits_to_scale4(bits, p.inv_keep);
            }
          }
          dop_reg[lj] = tap_f4_to_bf4((rv_ln * d_pv) * ds);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      #pragma unroll
      for (uint lj = 0; lj < 8u; ++lj) {
        buf_tg[sg * 8u + lj][lane] = dop_reg[lj];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto da = op.template get_destination_cooperative_tensor<decltype(sDop), decltype(sWo_t), float>();
      op.run(sDop, sWo_t, da);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto st_da = [&](ushort base, int r_off, int c4) {
        buf_tg[r_sg + sy + r_off][c4] =
            tap_f4_to_bf4(float4(da[base + 0], da[base + 1], da[base + 2], da[base + 3]));
      };
      st_da(0, 0, c4_0);  st_da(8, 0, c4_1);
      st_da(4, 8, c4_0);  st_da(12, 8, c4_1);
      st_da(16, 16, c4_0); st_da(24, 16, c4_1);
      st_da(20, 24, c4_0); st_da(28, 24, c4_1);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (ALIGN_N || gi_ln < N) {
        #pragma unroll
        for (uint lj = 0; lj < 8u; ++lj) {
          const int gj = j_tile + int(lj);
          if (ALIGN_N || gj < N) {
            const ulong o = (ulong(gi_ln) * ulong(N) + ulong(gj)) * 128ul + col;
            *(device bf16x4*)(d_attn_out_t + o) = buf_tg[sg * 8u + lj][lane];
          }
        }
      }
      if (ii == 0 || jj == 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

template <bool ALIGN_N>
inline void ta_out_post_fwd_m3_v4_impl(
    const device bf16* pair_in,
    const device bf16* attn_out_t,
    const device bf16* w_o,
    const device float* b_o,
    const device bf16* valid_mask,
    const device float* next_ln_s,
    const device float* next_ln_o,
    const device uchar* mask_u8,
    const device uint* rng_keys,
    device bf16* pair_out,
    device bf16* pt_ln,
    constant TaPostParams& p,
    uint3 tgid,
    uint sg,
    ushort lane,
    threadgroup bf16x4 buf_tg[64][32]) {
  const int N = p.N;
  const int M = p.M;
  const ulong t = ulong(tgid.z);
  const int i0 = int(tgid.y) * 8;
  const int j0 = int(tgid.x) * 8;
  const int r_sg = int(sg >> 2) * 32;
  const int c_sg = int(sg & 3u) * 32;
  const short2 sc = tap_ct32_coord(uint(lane));
  const int sx = int(sc.x), sy = int(sc.y);

  const ulong t_pair_off = t * ulong(M) * 128ul;
  const device bf16* pair_in_t = pair_in + t_pair_off;
  const device bf16* attn_t_base = attn_out_t + t_pair_off;
  const device bf16* valid_t = valid_mask + (p.valid_batched ? (t * ulong(N)) : 0ul);
  device bf16* pair_out_t = pair_out + t_pair_off;
  device bf16* pt_ln_t = pt_ln + t_pair_off;
  const uint col = uint(lane) * 4u;

  // Phase 1: coalesced 8 x 256B transposed load -> buf_tg.
  const int gj_in = j0 + int(sg);
  if (ALIGN_N || gj_in < N) {
    #pragma unroll
    for (uint li = 0; li < 8u; ++li) {
      const int gi = i0 + int(li);
      buf_tg[sg * 8u + li][lane] = (ALIGN_N || gi < N)
          ? *(const device bf16x4*)(attn_t_base + (ulong(gj_in) * ulong(N) + ulong(gi)) * 128ul + col)
          : bf16x4(bf16(0.0f));
    }
  } else {
    #pragma unroll
    for (uint li = 0; li < 8u; ++li) {
      buf_tg[sg * 8u + li][lane] = bf16x4(bf16(0.0f));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2: static tensor_inline MPP matmul2d<32, 32, 128>.
  auto tA_tg = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      (threadgroup bf16*)&buf_tg[0][0], dextents<int32_t, 2>(128, 64), array<int32_t, 2>{1, 128});
  auto tWo = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_o), dextents<int32_t, 2>(128, 128), array<int32_t, 2>{1, 128});
  auto sA = tA_tg.template slice<128, 32>(0, r_sg);
  auto sWo = tWo.template slice<32, 128>(c_sg, 0);
  constexpr auto desc = matmul2d_descriptor(
      32, 32, 128, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto ov = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sWo), float>();
  op.run(sA, sWo, ov);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float4 bo0 = *(const device float4*)(b_o + c_sg + sx);
  const float4 bo1 = *(const device float4*)(b_o + c_sg + sx + 16);
  const int gj0 = j0 + ((r_sg + sy) >> 3);
  const int gj1 = j0 + ((r_sg + sy + 8) >> 3);
  const int gj2 = j0 + ((r_sg + sy + 16) >> 3);
  const int gj3 = j0 + ((r_sg + sy + 24) >> 3);
  const float rv0 = (ALIGN_N || gj0 < N) ? float(valid_t[gj0]) : 0.0f;
  const float rv1 = (ALIGN_N || gj1 < N) ? float(valid_t[gj1]) : 0.0f;
  const float rv2 = (ALIGN_N || gj2 < N) ? float(valid_t[gj2]) : 0.0f;
  const float rv3 = (ALIGN_N || gj3 < N) ? float(valid_t[gj3]) : 0.0f;
  const int c4_0 = (c_sg + sx) >> 2;
  const int c4_1 = c4_0 + 4;
  auto st_x = [&](ushort base, int r_off, int c4, float rv, float4 bov) {
    float4 v(ov[base + 0], ov[base + 1], ov[base + 2], ov[base + 3]);
    buf_tg[r_sg + sy + r_off][c4] = tap_f4_to_bf4(rv * tap_round_bf4(v) + bov);
  };
  st_x(0, 0, c4_0, rv0, bo0);  st_x(8, 0, c4_1, rv0, bo1);
  st_x(4, 8, c4_0, rv1, bo0);  st_x(12, 8, c4_1, rv1, bo1);
  st_x(16, 16, c4_0, rv2, bo0); st_x(24, 16, c4_1, rv2, bo1);
  st_x(20, 24, c4_0, rv3, bo0); st_x(28, 24, c4_1, rv3, bo1);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 3: coalesced 8 x 256B pair_in/pair_out/pt_ln pass.
  const int gi_ln = i0 + int(sg);
  if (ALIGN_N || gi_ln < N) {
    const bool do_drop = (p.drop_rate > 0.0f);
    const bool full_drop = (p.drop_rate >= 1.0f);
    const device uchar* mask_u8_t =
        (do_drop && !full_drop && p.use_precomputed_mask)
            ? (mask_u8 + (p.mask_batched ? (t * ulong(N) * 128ul) : 0ul))
            : nullptr;
    uint k0 = 0u, k1 = 0u;
    if (do_drop && !full_drop && !p.use_precomputed_mask) {
      const ulong rk = p.rng_batched ? (t * 2ul) : 0ul;
      k0 = rng_keys[rk + 0ul];
      k1 = rng_keys[rk + 1ul];
    }
    float4 ds_i = float4(1.0f);
    if (full_drop) {
      ds_i = float4(0.0f);
    } else if (do_drop) {
      const uint bits = tap_keep_bits_4(
          p.use_precomputed_mask != 0, mask_u8_t, k0, k1, uint(gi_ln), col, p.keep_rate);
      ds_i = tap_bits_to_scale4(bits, p.inv_keep);
    }
    const float4 ln_s = *(const device float4*)(next_ln_s + col);
    const float4 ln_o = *(const device float4*)(next_ln_o + col);
    #pragma unroll
    for (uint lj = 0; lj < 8u; ++lj) {
      const int gj = j0 + int(lj);
      if (ALIGN_N || gj < N) {
        float4 x = tap_bf4_to_f4(buf_tg[lj * 8u + sg][lane]);
        if (full_drop) x = float4(0.0f);
        else if (do_drop) x = tap_round_bf4(x * ds_i);
        const ulong off = (ulong(gi_ln) * ulong(N) + ulong(gj)) * 128ul + col;
        const float4 p_in = tap_bf4_to_f4(*(const device bf16x4*)(pair_in_t + off));
        const float4 pv = tap_round_bf4(p_in + x);
        *(device bf16x4*)(pair_out_t + off) = tap_f4_to_bf4(pv);
        const float mean = simd_sum((pv[0] + pv[1]) + (pv[2] + pv[3])) * (1.0f / 128.0f);
        const float4 d = pv - mean;
        const float rstd = rsqrt(simd_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f) + p.eps);
        *(device bf16x4*)(pt_ln_t + off) = tap_f4_to_bf4((d * rstd) * ln_s + ln_o);
      }
    }
  }
}

template <bool ALIGN_N>
inline void ta_out_post_bwd_m3_v4_impl(
    const device bf16* d_pair_out,
    const device bf16* d_pt_ln,
    const device bf16* pair_post,
    const device bf16* valid_mask,
    const device bf16* w_o,
    const device float* next_ln_s,
    const device uchar* mask_u8,
    const device uint* rng_keys,
    device bf16* d_pair_in,
    device bf16* d_attn_out_t,
    constant TaPostParams& p,
    uint3 tgid,
    uint sg,
    ushort lane,
    threadgroup bf16x4 buf_tg[64][32]) {
  const int N = p.N;
  const int M = p.M;
  const ulong t = ulong(tgid.z);
  const int i0 = int(tgid.y) * 8;
  const int j0 = int(tgid.x) * 8;
  const int r_sg = int(sg >> 2) * 32;
  const int c_sg = int(sg & 3u) * 32;
  const short2 sc = tap_ct32_coord(uint(lane));
  const int sx = int(sc.x), sy = int(sc.y);

  const ulong t_pair_off = t * ulong(M) * 128ul;
  const device bf16* d_pair_out_t = d_pair_out + t_pair_off;
  const device bf16* d_pt_ln_t = d_pt_ln + t_pair_off;
  const device bf16* pair_post_t = pair_post + t_pair_off;
  const device bf16* valid_t = valid_mask + (p.valid_batched ? (t * ulong(N)) : 0ul);
  device bf16* d_pair_in_t = d_pair_in + t_pair_off;
  device bf16* d_attn_t_base = d_attn_out_t + t_pair_off;
  const uint col = uint(lane) * 4u;
  const int gi_ln = i0 + int(sg);

  const bool do_drop = (p.drop_rate > 0.0f);
  const bool full_drop = (p.drop_rate >= 1.0f);
  const device uchar* mask_u8_t =
      (do_drop && !full_drop && p.use_precomputed_mask)
          ? (mask_u8 + (p.mask_batched ? (t * ulong(N) * 128ul) : 0ul))
          : nullptr;
  uint k0 = 0u, k1 = 0u;
  if (do_drop && !full_drop && !p.use_precomputed_mask) {
    const ulong rk = p.rng_batched ? (t * 2ul) : 0ul;
    k0 = rng_keys[rk + 0ul];
    k1 = rng_keys[rk + 1ul];
  }
  float4 ds_i = float4(1.0f);
  if (full_drop) {
    ds_i = float4(0.0f);
  } else if (do_drop && (ALIGN_N || gi_ln < N)) {
    const uint bits = tap_keep_bits_4(
        p.use_precomputed_mask != 0, mask_u8_t, k0, k1, uint(gi_ln), col, p.keep_rate);
    ds_i = tap_bits_to_scale4(bits, p.inv_keep);
  }
  const float4 ln_s = *(const device float4*)(next_ln_s + col);

  // Phase 1: coalesced 8 x 256B LN bwd -> d_pair_in + buf_tg.
  #pragma unroll
  for (uint lj = 0; lj < 8u; ++lj) {
    const int gj = j0 + int(lj);
    if (ALIGN_N || (gi_ln < N && gj < N)) {
      const ulong off = (ulong(gi_ln) * ulong(N) + ulong(gj)) * 128ul + col;
      const float4 pv = tap_bf4_to_f4(*(const device bf16x4*)(pair_post_t + off));
      const float4 dp_out = tap_bf4_to_f4(*(const device bf16x4*)(d_pair_out_t + off));
      const float4 d_ln = tap_bf4_to_f4(*(const device bf16x4*)(d_pt_ln_t + off));
      const float4 d_pv = dp_out + tap_haiku_ln_bwd_dx_128(pv, d_ln, ln_s, p.eps);
      *(device bf16x4*)(d_pair_in_t + off) = tap_f4_to_bf4(d_pv);
      const float rv = float(valid_t[gj]);
      buf_tg[lj * 8u + sg][lane] = tap_f4_to_bf4((rv * d_pv) * ds_i);
    } else {
      buf_tg[lj * 8u + sg][lane] = bf16x4(bf16(0.0f));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2: static tensor_inline MPP buf_tg @ w_o^T.
  auto tDop = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      (threadgroup bf16*)&buf_tg[0][0], dextents<int32_t, 2>(128, 64), array<int32_t, 2>{1, 128});
  auto tWo = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_o), dextents<int32_t, 2>(128, 128), array<int32_t, 2>{1, 128});
  auto sDop = tDop.template slice<128, 32>(0, r_sg);
  auto sWo_t = tWo.template slice<128, 32>(0, c_sg);
  constexpr auto desc = matmul2d_descriptor(
      32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto da = op.template get_destination_cooperative_tensor<decltype(sDop), decltype(sWo_t), float>();
  op.run(sDop, sWo_t, da);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int c4_0 = (c_sg + sx) >> 2;
  const int c4_1 = c4_0 + 4;
  auto st_da = [&](ushort base, int r_off, int c4) {
    buf_tg[r_sg + sy + r_off][c4] =
        tap_f4_to_bf4(float4(da[base + 0], da[base + 1], da[base + 2], da[base + 3]));
  };
  st_da(0, 0, c4_0);  st_da(8, 0, c4_1);
  st_da(4, 8, c4_0);  st_da(12, 8, c4_1);
  st_da(16, 16, c4_0); st_da(24, 16, c4_1);
  st_da(20, 24, c4_0); st_da(28, 24, c4_1);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 3: coalesced 8 x 256B transposed write to d_attn_out_t.
  const int gj_out = j0 + int(sg);
  if (ALIGN_N || gj_out < N) {
    #pragma unroll
    for (uint li = 0; li < 8u; ++li) {
      const int gi = i0 + int(li);
      if (ALIGN_N || gi < N) {
        const ulong o_t = (ulong(gj_out) * ulong(N) + ulong(gi)) * 128ul + col;
        *(device bf16x4*)(d_attn_t_base + o_t) = buf_tg[sg * 8u + li][lane];
      }
    }
  }
}

#define DEFINE_TAP_FWD_M2_V4(AN, SUFFIX) \
[[kernel]] void ta_out_post_fwd_m2_v4_c128_##SUFFIX( \
    const device bf16* pair_in [[buffer(0)]], \
    const device bf16* attn_out [[buffer(1)]], \
    const device bf16* w_o [[buffer(2)]], \
    const device float* b_o [[buffer(3)]], \
    const device bf16* valid_mask [[buffer(4)]], \
    const device float* next_ln_s [[buffer(5)]], \
    const device float* next_ln_o [[buffer(6)]], \
    const device bf16* feat_2d_w [[buffer(7)]], \
    const device uchar* mask_u8 [[buffer(8)]], \
    const device uint* rng_keys [[buffer(9)]], \
    device bf16* pair_out [[buffer(10)]], \
    device bf16* next_ln_t [[buffer(11)]], \
    device bf16* proj4_t [[buffer(12)]], \
    constant TaPostParams& p [[buffer(13)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bf16x4 buf_tg[64][32]; \
  threadgroup bf16 p4_tg[64][4]; \
  ta_out_post_fwd_m2_v4_impl<AN>( \
      pair_in, attn_out, w_o, b_o, valid_mask, next_ln_s, next_ln_o, \
      feat_2d_w, mask_u8, rng_keys, pair_out, next_ln_t, proj4_t, p, \
      tgid, sg, ushort(lane), buf_tg, p4_tg); \
}

#define DEFINE_TAP_FWD_M3_V4(AN, SUFFIX) \
[[kernel]] void ta_out_post_fwd_m3_v4_c128_##SUFFIX( \
    const device bf16* pair_in [[buffer(0)]], \
    const device bf16* attn_out_t [[buffer(1)]], \
    const device bf16* w_o [[buffer(2)]], \
    const device float* b_o [[buffer(3)]], \
    const device bf16* valid_mask [[buffer(4)]], \
    const device float* next_ln_s [[buffer(5)]], \
    const device float* next_ln_o [[buffer(6)]], \
    const device uchar* mask_u8 [[buffer(7)]], \
    const device uint* rng_keys [[buffer(8)]], \
    device bf16* pair_out [[buffer(9)]], \
    device bf16* pt_ln [[buffer(10)]], \
    constant TaPostParams& p [[buffer(11)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bf16x4 buf_tg[64][32]; \
  ta_out_post_fwd_m3_v4_impl<AN>( \
      pair_in, attn_out_t, w_o, b_o, valid_mask, next_ln_s, next_ln_o, \
      mask_u8, rng_keys, pair_out, pt_ln, p, \
      tgid, sg, ushort(lane), buf_tg); \
}

#define DEFINE_TAP_BWD_M2_V4(AN, SUFFIX) \
[[kernel]] void ta_out_post_bwd_m2_v4_c128_##SUFFIX( \
    const device bf16* d_pair_out [[buffer(0)]], \
    const device bf16* d_next_ln_t [[buffer(1)]], \
    const device bf16* d_proj4 [[buffer(2)]], \
    const device bf16* pair_post [[buffer(3)]], \
    const device bf16* valid_mask [[buffer(4)]], \
    const device bf16* w_o [[buffer(5)]], \
    const device float* next_ln_s [[buffer(6)]], \
    const device bf16* feat_2d_w [[buffer(7)]], \
    const device uchar* mask_u8 [[buffer(8)]], \
    const device uint* rng_keys [[buffer(9)]], \
    device bf16* d_pair_in [[buffer(10)]], \
    device bf16* d_attn_out [[buffer(11)]], \
    constant TaPostParams& p [[buffer(12)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bf16x4 buf_tg[64][32]; \
  threadgroup bf16 p4_tg[64][4]; \
  ta_out_post_bwd_m2_v4_impl<AN>( \
      d_pair_out, d_next_ln_t, d_proj4, pair_post, valid_mask, w_o, \
      next_ln_s, feat_2d_w, mask_u8, rng_keys, d_pair_in, d_attn_out, p, \
      tgid, sg, ushort(lane), buf_tg, p4_tg); \
}

#define DEFINE_TAP_BWD_M3_V4(AN, SUFFIX) \
[[kernel]] void ta_out_post_bwd_m3_v4_c128_##SUFFIX( \
    const device bf16* d_pair_out [[buffer(0)]], \
    const device bf16* d_pt_ln [[buffer(1)]], \
    const device bf16* pair_post [[buffer(2)]], \
    const device bf16* valid_mask [[buffer(3)]], \
    const device bf16* w_o [[buffer(4)]], \
    const device float* next_ln_s [[buffer(5)]], \
    const device uchar* mask_u8 [[buffer(6)]], \
    const device uint* rng_keys [[buffer(7)]], \
    device bf16* d_pair_in [[buffer(8)]], \
    device bf16* d_attn_out_t [[buffer(9)]], \
    constant TaPostParams& p [[buffer(10)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bf16x4 buf_tg[64][32]; \
  ta_out_post_bwd_m3_v4_impl<AN>( \
      d_pair_out, d_pt_ln, pair_post, valid_mask, w_o, next_ln_s, \
      mask_u8, rng_keys, d_pair_in, d_attn_out_t, p, \
      tgid, sg, ushort(lane), buf_tg); \
}

DEFINE_TAP_FWD_M2_V4(true,  an)
DEFINE_TAP_FWD_M2_V4(false, gn)
DEFINE_TAP_FWD_M3_V4(true,  an)
DEFINE_TAP_FWD_M3_V4(false, gn)
DEFINE_TAP_BWD_M2_V4(true,  an)
DEFINE_TAP_BWD_M2_V4(false, gn)
DEFINE_TAP_BWD_M3_V4(true,  an)
DEFINE_TAP_BWD_M3_V4(false, gn)

[[kernel]] void tap_copy_u8(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant ulong& count [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) {
  const ulong i = ulong(gid.x);
  if (i < count) dst[i] = src[i];
}
[[kernel]] void tap_copy_u16(
    const device ushort* src [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    constant ulong& count [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) {
  const ulong i = ulong(gid.x);
  if (i < count) dst[i] = src[i];
}
[[kernel]] void tap_copy_u32(
    const device uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    constant ulong& count [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) {
  const ulong i = ulong(gid.x);
  if (i < count) dst[i] = src[i];
}

struct TapDropParams {
  int T;
  int N;
  int C;
  int rng_batched;
  float keep_rate;
  float inv_keep;
};

[[kernel]] void tap_threefry_keep_scale_f32(
    const device uint* rng_keys [[buffer(0)]],
    device float* out_scale     [[buffer(1)]],
    constant TapDropParams& p   [[buffer(2)]],
    uint3 gid                   [[thread_position_in_grid]]) {
  const ulong total = ulong(p.T) * ulong(p.N) * ulong(p.C);
  const ulong idx = ulong(gid.x);
  if (idx >= total) return;
  const ulong nc = ulong(p.N) * ulong(p.C);
  const ulong t = idx / nc;
  const ulong ctr = idx - t * nc;
  const ulong rk = p.rng_batched ? (t * 2ul) : 0ul;
  const uint word = tap_threefry2x32_20_xor(
      rng_keys[rk + 0ul], rng_keys[rk + 1ul],
      uint(ctr >> 32), uint(ctr));
  const float u = as_type<float>((word >> 9u) | 0x3f800000u) - 1.0f;
  out_scale[idx] = (u < p.keep_rate) ? p.inv_keep : 0.0f;
}
)MSL";
  return src;
}

MTL::ComputePipelineState* GetTapPso(mx::Stream s, const std::string& name) {
  return GetOrCompileKernel(s, "metaljax_m5_triattn_post_v4",
                            GetTriAttnOutPostMslSource(), name);
}

mx::array AlignInEncoder(mx::metal::CommandEncoder& enc,
                         mx::Stream s,
                         const mx::array& a,
                         int64_t align_bytes,
                         std::vector<mx::array>& temps,
                         bool* did_copy) {
  // MLX array::offset() is already in bytes.
  const int64_t item = static_cast<int64_t>(a.itemsize());
  const int64_t byte_off = a.offset();
  if ((byte_off & (align_bytes - 1)) == 0) return a;
  mx::array tmp = ZeroCopyPrimitive::AllocTemp(a.shape(), a.dtype());
  const uint64_t count = static_cast<uint64_t>(a.size());
  if (count > 0) {
    const char* kname = (item == 4) ? "tap_copy_u32"
                                    : ((item == 2) ? "tap_copy_u16" : "tap_copy_u8");
    SetPso(enc, GetTapPso(s, kname));
    enc.set_input_array(a, 0);
    enc.set_output_array(tmp, 1);
    SetBytes(enc, &count, sizeof(count), 2);
    const unsigned long tgs = static_cast<unsigned long>((count + 255ull) / 256ull);
    DispatchThreadgroups(enc, tgs, 1, 1, 256, 1, 1);
    if (did_copy) *did_copy = true;
  }
  temps.push_back(tmp);
  return tmp;
}

class TriAttnOutPostFwdPrimitive : public ZeroCopyPrimitive {
 public:
  TriAttnOutPostFwdPrimitive(mx::Stream s, TaPostParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool copied = false;

    const bool do_drop = (p_.drop_rate > 0.0f && p_.drop_rate < 1.0f);
    mx::array pair_in = AlignInEncoder(enc, stream(), inputs[0], 16, temps, &copied);
    mx::array attn_out = AlignInEncoder(enc, stream(), inputs[1], 16, temps, &copied);
    mx::array w_o = AlignInEncoder(enc, stream(), inputs[2], 16, temps, &copied);
    mx::array b_o = AlignInEncoder(enc, stream(), inputs[3], 16, temps, &copied);
    mx::array valid_m = AlignInEncoder(enc, stream(), inputs[4], 2, temps, &copied);
    mx::array ln_s = AlignInEncoder(enc, stream(), inputs[5], 16, temps, &copied);
    mx::array ln_o = AlignInEncoder(enc, stream(), inputs[6], 16, temps, &copied);
    mx::array feat_w = (p_.mode == 2)
                           ? AlignInEncoder(enc, stream(), inputs[7], 16, temps, &copied)
                           : inputs[7];
    mx::array mask_u8 = (do_drop && p_.use_precomputed_mask)
                            ? AlignInEncoder(enc, stream(), inputs[8], 4, temps, &copied)
                            : inputs[8];
    mx::array rng_k = (do_drop && !p_.use_precomputed_mask)
                          ? AlignInEncoder(enc, stream(), inputs[9], 4, temps, &copied)
                          : inputs[9];
    if (copied) enc.barrier();

    // Stage 1 proof-or-kill: V3 (rp=false) beats V4 on fwd_m2/fwd_m3;
    // V4 wins on bwd (m2 16x16, m3 8x8).
    const bool use_v3 = UsePostV3();
    const bool an = ((p_.N & 15) == 0);
    const unsigned long gxy = static_cast<unsigned long>((p_.N + 15) / 16);
    if (p_.mode == 2) {
      const char* kn = use_v3 ? (an ? "ta_out_post_fwd_m2_v3_c128_an"
                                    : "ta_out_post_fwd_m2_v3_c128_gn")
                              : (an ? "ta_out_post_fwd_m2_c128_an"
                                    : "ta_out_post_fwd_m2_c128_gn");
      SetPso(enc, GetTapPso(stream(), kn));
      enc.set_input_array(pair_in, 0);
      enc.set_input_array(attn_out, 1);
      enc.set_input_array(w_o, 2);
      enc.set_input_array(b_o, 3);
      enc.set_input_array(valid_m, 4);
      enc.set_input_array(ln_s, 5);
      enc.set_input_array(ln_o, 6);
      enc.set_input_array(feat_w, 7);
      enc.set_input_array(mask_u8, 8);
      enc.set_input_array(rng_k, 9);
      enc.set_output_array(outputs[0], 10);
      enc.set_output_array(outputs[1], 11);
      enc.set_output_array(outputs[2], 12);
      SetBytes(enc, &p_, sizeof(p_), 13);
    } else {
      const char* kn = use_v3 ? (an ? "ta_out_post_fwd_m3_v3_c128_an"
                                    : "ta_out_post_fwd_m3_v3_c128_gn")
                              : (an ? "ta_out_post_fwd_m3_c128_an"
                                    : "ta_out_post_fwd_m3_c128_gn");
      SetPso(enc, GetTapPso(stream(), kn));
      enc.set_input_array(pair_in, 0);
      enc.set_input_array(attn_out, 1);
      enc.set_input_array(w_o, 2);
      enc.set_input_array(b_o, 3);
      enc.set_input_array(valid_m, 4);
      enc.set_input_array(ln_s, 5);
      enc.set_input_array(ln_o, 6);
      enc.set_input_array(mask_u8, 7);
      enc.set_input_array(rng_k, 8);
      enc.set_output_array(outputs[0], 9);
      enc.set_output_array(outputs[1], 10);
      SetBytes(enc, &p_, sizeof(p_), 11);
    }
    DispatchThreadgroups(enc, gxy, gxy, static_cast<unsigned long>(p_.T), 256, 1, 1);
    if (!temps.empty()) RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TriAttnOutPostFwd"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const TriAttnOutPostFwdPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  TaPostParams p_;
};

class TriAttnOutPostBwdPrimitive : public ZeroCopyPrimitive {
 public:
  TriAttnOutPostBwdPrimitive(mx::Stream s, TaPostParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool copied = false;

    const bool do_drop = (p_.drop_rate > 0.0f && p_.drop_rate < 1.0f);
    mx::array d_pair_out = AlignInEncoder(enc, stream(), inputs[0], 16, temps, &copied);
    mx::array d_next_ln = AlignInEncoder(enc, stream(), inputs[1], 16, temps, &copied);
    mx::array d_proj4 = (p_.mode == 2)
                            ? AlignInEncoder(enc, stream(), inputs[2], 2, temps, &copied)
                            : inputs[2];
    mx::array pair_post = AlignInEncoder(enc, stream(), inputs[3], 16, temps, &copied);
    mx::array valid_m = AlignInEncoder(enc, stream(), inputs[4], 2, temps, &copied);
    mx::array w_o = AlignInEncoder(enc, stream(), inputs[5], 16, temps, &copied);
    mx::array ln_s = AlignInEncoder(enc, stream(), inputs[6], 16, temps, &copied);
    mx::array feat_w = (p_.mode == 2)
                           ? AlignInEncoder(enc, stream(), inputs[7], 16, temps, &copied)
                           : inputs[7];
    mx::array mask_u8 = (do_drop && p_.use_precomputed_mask)
                            ? AlignInEncoder(enc, stream(), inputs[8], 4, temps, &copied)
                            : inputs[8];
    mx::array rng_k = (do_drop && !p_.use_precomputed_mask)
                          ? AlignInEncoder(enc, stream(), inputs[9], 4, temps, &copied)
                          : inputs[9];
    if (copied) enc.barrier();

    const bool use_v4 = UsePostV4();
    const bool use_8x8 = use_v4 && (p_.mode == 3);
    const bool an = use_8x8 ? ((p_.N & 7) == 0) : ((p_.N & 15) == 0);
    const bool use_v3 = UsePostV3();
    const unsigned long gxy = static_cast<unsigned long>(
        use_8x8 ? ((p_.N + 7) / 8) : ((p_.N + 15) / 16));
    if (p_.mode == 2) {
      const char* kn = use_v4 ? (an ? "ta_out_post_bwd_m2_v4_c128_an"
                                    : "ta_out_post_bwd_m2_v4_c128_gn")
                              : (use_v3 ? (an ? "ta_out_post_bwd_m2_v3_c128_an"
                                              : "ta_out_post_bwd_m2_v3_c128_gn")
                                        : (an ? "ta_out_post_bwd_m2_c128_an"
                                              : "ta_out_post_bwd_m2_c128_gn"));
      SetPso(enc, GetTapPso(stream(), kn));
      enc.set_input_array(d_pair_out, 0);
      enc.set_input_array(d_next_ln, 1);
      enc.set_input_array(d_proj4, 2);
      enc.set_input_array(pair_post, 3);
      enc.set_input_array(valid_m, 4);
      enc.set_input_array(w_o, 5);
      enc.set_input_array(ln_s, 6);
      enc.set_input_array(feat_w, 7);
      enc.set_input_array(mask_u8, 8);
      enc.set_input_array(rng_k, 9);
      enc.set_output_array(outputs[0], 10);
      enc.set_output_array(outputs[1], 11);
      SetBytes(enc, &p_, sizeof(p_), 12);
    } else {
      const char* kn = use_v4 ? (an ? "ta_out_post_bwd_m3_v4_c128_an"
                                    : "ta_out_post_bwd_m3_v4_c128_gn")
                              : (use_v3 ? (an ? "ta_out_post_bwd_m3_v3_c128_an"
                                              : "ta_out_post_bwd_m3_v3_c128_gn")
                                        : (an ? "ta_out_post_bwd_m3_c128_an"
                                              : "ta_out_post_bwd_m3_c128_gn"));
      SetPso(enc, GetTapPso(stream(), kn));
      enc.set_input_array(d_pair_out, 0);
      enc.set_input_array(d_next_ln, 1);
      enc.set_input_array(pair_post, 2);
      enc.set_input_array(valid_m, 3);
      enc.set_input_array(w_o, 4);
      enc.set_input_array(ln_s, 5);
      enc.set_input_array(mask_u8, 6);
      enc.set_input_array(rng_k, 7);
      enc.set_output_array(outputs[0], 8);
      enc.set_output_array(outputs[1], 9);
      SetBytes(enc, &p_, sizeof(p_), 10);
    }
    DispatchThreadgroups(enc, gxy, gxy, static_cast<unsigned long>(p_.T), 256, 1, 1);
    if (!temps.empty()) RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TriAttnOutPostBwd"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const TriAttnOutPostBwdPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  TaPostParams p_;
};

class TapThreefryKeepScalePrimitive : public ZeroCopyPrimitive {
 public:
  TapThreefryKeepScalePrimitive(mx::Stream s, TapDropParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool copied = false;
    mx::array rk = AlignInEncoder(enc, stream(), inputs[0], 4, temps, &copied);
    if (copied) enc.barrier();
    SetPso(enc, GetTapPso(stream(), "tap_threefry_keep_scale_f32"));
    enc.set_input_array(rk, 0);
    enc.set_output_array(outputs[0], 1);
    SetBytes(enc, &p_, sizeof(p_), 2);
    const unsigned long total =
        static_cast<unsigned long>(p_.T) * static_cast<unsigned long>(p_.N) *
        static_cast<unsigned long>(p_.C);
    Dispatch1D(enc, total, 256);
    if (!temps.empty()) RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TriAttnOutPostThreefryKeepScale"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const TapThreefryKeepScalePrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  TapDropParams p_;
};

void ValidateValidMask(const mx::array& vm, int T, int N, bool* valid_batched,
                       const char* who) {
  if (vm.size() == static_cast<size_t>(N)) {
    *valid_batched = false;
    return;
  }
  if (vm.size() == static_cast<size_t>(T) * static_cast<size_t>(N)) {
    *valid_batched = (T > 1);
    return;
  }
  throw std::invalid_argument(std::string(who) + ": valid_mask must have [N] or [T, N] elements");
}

void ValidateMaskOrKey(const mx::array& mk, int T, int N, int C,
                       bool use_precomputed_mask, bool* is_batched,
                       const char* who) {
  if (use_precomputed_mask) {
    const size_t nc = static_cast<size_t>(N) * static_cast<size_t>(C);
    if (mk.size() == nc) {
      *is_batched = false;
      return;
    }
    if (mk.size() == static_cast<size_t>(T) * nc) {
      *is_batched = (T > 1);
      return;
    }
    throw std::invalid_argument(
        std::string(who) + ": precomputed uint8 keep mask size mismatch");
  }
  if (mk.size() == 2) {
    *is_batched = false;
    return;
  }
  if (mk.size() == static_cast<size_t>(T) * 2) {
    *is_batched = (T > 1);
    return;
  }
  throw std::invalid_argument(
      std::string(who) + ": rng key must have [2] or [T, 2] uint32 elements");
}

mx::array BuildKeepScaleFallback(int T, int N, int C, int mode,
                                 bool use_precomputed_mask,
                                 const mx::array& mask_or_key,
                                 float drop_rate) {
  const float keep_rate = 1.0f - drop_rate;
  const float inv_keep = 1.0f / RoundF32ToBf16Float(keep_rate);
  // mode == 2: row-broadcast (axis j) -> [T, 1, N, C]
  // mode == 3: col-broadcast (axis i) -> [T, N, 1, C]
  auto shape_for = [&](int tb) -> mx::Shape {
    return (mode == 2) ? mx::Shape{tb, 1, N, C} : mx::Shape{tb, N, 1, C};
  };
  if (drop_rate >= 1.0f) return mx::zeros(shape_for(T), mx::float32);
  if (use_precomputed_mask) {
    mx::array m = AsContigU8(mask_or_key);
    const bool m_batched = (m.size() == static_cast<size_t>(T) * N * C && T > 1);
    mx::array m4 = mx::reshape(m, shape_for(m_batched ? T : 1));
    return mx::where(mx::greater(m4, mx::array(uint8_t{0}, mx::uint8)),
                     mx::array(inv_keep, mx::float32),
                     mx::array(0.0f, mx::float32));
  }
  mx::array rk = AsContigU32(mask_or_key);
  const bool rk_batched = (rk.size() == static_cast<size_t>(T) * 2 && T > 1);
  TapDropParams dp{T, N, C, rk_batched ? 1 : 0, keep_rate, inv_keep};
  return mx::array::make_arrays(
      {shape_for(T)}, {mx::float32},
      std::make_shared<TapThreefryKeepScalePrimitive>(
          mx::default_stream(mx::Device::gpu), dp),
      {rk})[0];
}

}  // namespace

bool TriAttnOutPostAvailable() { return Metal4NaxAvailable(); }

std::vector<mx::array> TriAttnOutPostForward(
    const std::vector<mx::array>& inputs,
    int mode,
    bool use_precomputed_mask,
    float drop_rate,
    float eps) {
  if (mode != 2 && mode != 3) {
    throw std::invalid_argument("TriAttnOutPostForward: mode must be 2 or 3");
  }
  if (inputs.size() < 9) {
    throw std::invalid_argument("TriAttnOutPostForward: expected 9 inputs");
  }
  mx::array pair_in = AsContigBf16(inputs[0]);
  mx::array attn_out = AsContigBf16(inputs[1]);
  mx::array w_o = AsContigBf16(inputs[2]);
  mx::array b_o = AsContigF32(inputs[3]);
  mx::array valid_mask = AsContigBf16(inputs[4]);
  mx::array next_ln_s = AsContigF32(inputs[5]);
  mx::array next_ln_o = AsContigF32(inputs[6]);
  mx::array feat_2d_w = (mode == 2) ? AsContigBf16(inputs[7]) : next_ln_s;

  const bool batched_4d = (pair_in.ndim() == 4);
  if (!batched_4d && pair_in.ndim() != 3) {
    throw std::invalid_argument(
        "TriAttnOutPostForward: pair_in must be 3D [N,N,C] or 4D [T,N,N,C]");
  }
  const int T = batched_4d ? pair_in.shape(0) : 1;
  const int N = batched_4d ? pair_in.shape(1) : pair_in.shape(0);
  const int C = batched_4d ? pair_in.shape(3) : pair_in.shape(2);
  if (pair_in.shape(batched_4d ? 2 : 1) != N || attn_out.shape() != pair_in.shape()) {
    throw std::invalid_argument("TriAttnOutPostForward: pair_in/attn_out shape mismatch");
  }
  if (w_o.ndim() != 2 || w_o.shape(0) != C || w_o.shape(1) != C) {
    throw std::invalid_argument("TriAttnOutPostForward: w_o must be [C, C]");
  }
  if (b_o.size() != static_cast<size_t>(C) ||
      next_ln_s.size() != static_cast<size_t>(C) ||
      next_ln_o.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("TriAttnOutPostForward: b_o/next_ln_s/o must have C elements");
  }
  if (mode == 2 &&
      (feat_2d_w.ndim() != 2 || feat_2d_w.shape(0) != C || feat_2d_w.shape(1) != 4)) {
    throw std::invalid_argument("TriAttnOutPostForward: feat_2d_w must be [C, 4]");
  }

  const int M = N * N;
  mx::Shape ps = batched_4d ? mx::Shape{T, N, N, C} : mx::Shape{N, N, C};
  mx::Shape p4s = batched_4d ? mx::Shape{T, 4, N, N} : mx::Shape{4, N, N};
  if (T == 0 || M == 0) {
    if (mode == 2) {
      return {mx::zeros(ps, mx::bfloat16), mx::zeros(ps, mx::bfloat16),
              mx::zeros(p4s, mx::bfloat16)};
    }
    return {mx::zeros(ps, mx::bfloat16), mx::zeros(ps, mx::bfloat16)};
  }

  bool valid_batched = false;
  ValidateValidMask(valid_mask, T, N, &valid_batched, "TriAttnOutPostForward");

  const bool do_drop = (drop_rate > 0.0f && drop_rate < 1.0f);
  bool mask_batched = false;
  bool rng_batched = false;
  mx::array mask_u8 = next_ln_s;
  mx::array rng_key = next_ln_s;
  if (do_drop) {
    if (inputs[8].size() == 0) {
      throw std::invalid_argument(
          "TriAttnOutPostForward: missing mask_u8_or_rng_key for drop_rate > 0");
    }
    if (use_precomputed_mask) {
      mask_u8 = AsContigU8(inputs[8]);
      ValidateMaskOrKey(mask_u8, T, N, C, true, &mask_batched, "TriAttnOutPostForward");
    } else {
      rng_key = AsContigU32(inputs[8]);
      ValidateMaskOrKey(rng_key, T, N, C, false, &rng_batched, "TriAttnOutPostForward");
    }
  }

  const bool nax_ok = UseTriAttnOutPost() && (C == 128);
  if (!nax_ok) {
    mx::array out_pre = mx::reshape(
        mx::matmul(mx::reshape(attn_out, {T * M, C}), w_o), {T, N, N, C});
    if (mode == 3) {
      out_pre = mx::transpose(out_pre, {0, 2, 1, 3});
    }
    mx::array rv4 = mx::reshape(
        mx::astype(valid_mask, mx::float32),
        (mode == 2) ? mx::Shape{valid_batched ? T : 1, N, 1, 1}
                    : mx::Shape{valid_batched ? T : 1, 1, N, 1});
    mx::array x = mx::astype(
        mx::add(mx::multiply(rv4, mx::astype(out_pre, mx::float32)),
                mx::reshape(b_o, {1, 1, 1, C})),
        mx::bfloat16);
    if (drop_rate > 0.0f) {
      mx::array sc = BuildKeepScaleFallback(
          T, N, C, mode, use_precomputed_mask,
          use_precomputed_mask ? mask_u8 : rng_key, drop_rate);
      x = mx::astype(mx::multiply(mx::astype(x, mx::float32), sc), mx::bfloat16);
    }
    mx::array pair_out = mx::reshape(
        mx::astype(mx::add(mx::astype(mx::reshape(pair_in, {T, N, N, C}), mx::float32),
                           mx::astype(x, mx::float32)),
                   mx::bfloat16),
        ps);
    mx::array lnv = HaikuLayerNormForward(
        {mx::reshape(pair_out, {T, N, N, C}), next_ln_s, next_ln_o,
         mx::array({eps}, mx::float32)})[0];
    if (mode == 2) {
      mx::array lnv_t = mx::transpose(lnv, {0, 2, 1, 3});
      mx::array p4 = mx::matmul(
          mx::reshape(mx::astype(lnv_t, mx::float32), {T * M, C}),
          mx::astype(feat_2d_w, mx::float32));
      p4 = mx::transpose(mx::reshape(p4, {T, N, N, 4}), {0, 3, 1, 2});
      return {pair_out, mx::reshape(lnv_t, ps),
              mx::reshape(mx::astype(p4, mx::bfloat16), p4s)};
    }
    return {pair_out, mx::reshape(lnv, ps)};
  }

  TaPostParams p{};
  p.T = T;
  p.N = N;
  p.M = M;
  p.mode = mode;
  p.valid_batched = valid_batched ? 1 : 0;
  p.use_precomputed_mask = use_precomputed_mask ? 1 : 0;
  p.mask_batched = mask_batched ? 1 : 0;
  p.rng_batched = rng_batched ? 1 : 0;
  p.drop_rate = drop_rate;
  p.keep_rate = 1.0f - drop_rate;
  p.inv_keep = (drop_rate > 0.0f && drop_rate < 1.0f)
                   ? (1.0f / RoundF32ToBf16Float(1.0f - drop_rate))
                   : (drop_rate >= 1.0f ? 0.0f : 1.0f);
  p.eps = eps;

  if (mode == 2) {
    return mx::array::make_arrays(
        {ps, ps, p4s}, {mx::bfloat16, mx::bfloat16, mx::bfloat16},
        std::make_shared<TriAttnOutPostFwdPrimitive>(
            mx::default_stream(mx::Device::gpu), p),
        {pair_in, attn_out, w_o, b_o, valid_mask, next_ln_s, next_ln_o,
         feat_2d_w, mask_u8, rng_key});
  }
  return mx::array::make_arrays(
      {ps, ps}, {mx::bfloat16, mx::bfloat16},
      std::make_shared<TriAttnOutPostFwdPrimitive>(
          mx::default_stream(mx::Device::gpu), p),
      {pair_in, attn_out, w_o, b_o, valid_mask, next_ln_s, next_ln_o,
       feat_2d_w, mask_u8, rng_key});
}

std::vector<mx::array> TriAttnOutPostBackward(
    const std::vector<mx::array>& inputs,
    int mode,
    bool use_precomputed_mask,
    float drop_rate,
    float eps) {
  if (mode != 2 && mode != 3) {
    throw std::invalid_argument("TriAttnOutPostBackward: mode must be 2 or 3");
  }
  if (inputs.size() < 9) {
    throw std::invalid_argument("TriAttnOutPostBackward: expected 9 inputs");
  }
  mx::array d_pair_out = AsContigBf16(inputs[0]);
  mx::array d_next_ln = AsContigBf16(inputs[1]);
  mx::array next_ln_s = AsContigF32(inputs[6]);
  mx::array d_proj4 = (mode == 2) ? AsContigBf16(inputs[2]) : next_ln_s;
  mx::array pair_post = AsContigBf16(inputs[3]);
  mx::array valid_mask = AsContigBf16(inputs[4]);
  mx::array w_o = AsContigBf16(inputs[5]);
  mx::array feat_2d_w = (mode == 2) ? AsContigBf16(inputs[7]) : next_ln_s;

  const bool batched_4d = (pair_post.ndim() == 4);
  if (!batched_4d && pair_post.ndim() != 3) {
    throw std::invalid_argument(
        "TriAttnOutPostBackward: pair_post must be 3D [N,N,C] or 4D [T,N,N,C]");
  }
  const int T = batched_4d ? pair_post.shape(0) : 1;
  const int N = batched_4d ? pair_post.shape(1) : pair_post.shape(0);
  const int C = batched_4d ? pair_post.shape(3) : pair_post.shape(2);
  const int M = N * N;
  mx::Shape ps = batched_4d ? mx::Shape{T, N, N, C} : mx::Shape{N, N, C};

  if (pair_post.shape(batched_4d ? 2 : 1) != N ||
      d_pair_out.shape() != pair_post.shape() ||
      d_next_ln.shape() != pair_post.shape()) {
    throw std::invalid_argument(
        "TriAttnOutPostBackward: pair_post/d_pair_out/d_next_ln shape mismatch");
  }
  if (w_o.ndim() != 2 || w_o.shape(0) != C || w_o.shape(1) != C) {
    throw std::invalid_argument("TriAttnOutPostBackward: w_o must be [C, C]");
  }
  if (next_ln_s.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("TriAttnOutPostBackward: next_ln_s must have C elements");
  }
  if (mode == 2) {
    if (d_proj4.size() != static_cast<size_t>(T) * 4 * static_cast<size_t>(M)) {
      throw std::invalid_argument("TriAttnOutPostBackward: d_proj4 size mismatch");
    }
    if (feat_2d_w.ndim() != 2 || feat_2d_w.shape(0) != C || feat_2d_w.shape(1) != 4) {
      throw std::invalid_argument("TriAttnOutPostBackward: feat_2d_w must be [C, 4]");
    }
  }
  if (T == 0 || M == 0) {
    return {mx::zeros(ps, mx::bfloat16), mx::zeros(ps, mx::bfloat16)};
  }

  bool valid_batched = false;
  ValidateValidMask(valid_mask, T, N, &valid_batched, "TriAttnOutPostBackward");

  const bool do_drop = (drop_rate > 0.0f && drop_rate < 1.0f);
  bool mask_batched = false;
  bool rng_batched = false;
  mx::array mask_u8 = next_ln_s;
  mx::array rng_key = next_ln_s;
  if (do_drop) {
    if (inputs[8].size() == 0) {
      throw std::invalid_argument(
          "TriAttnOutPostBackward: missing mask_u8_or_rng_key for drop_rate > 0");
    }
    if (use_precomputed_mask) {
      mask_u8 = AsContigU8(inputs[8]);
      ValidateMaskOrKey(mask_u8, T, N, C, true, &mask_batched, "TriAttnOutPostBackward");
    } else {
      rng_key = AsContigU32(inputs[8]);
      ValidateMaskOrKey(rng_key, T, N, C, false, &rng_batched, "TriAttnOutPostBackward");
    }
  }

  const bool nax_ok = UseTriAttnOutPost() && (C == 128);
  if (!nax_ok) {
    mx::array d_ln_tot = mx::astype(mx::reshape(d_next_ln, {T, N, N, C}), mx::float32);
    if (mode == 2) {
      mx::array db = mx::reshape(
          mx::transpose(mx::reshape(mx::astype(d_proj4, mx::float32), {T, 4, M}),
                        {0, 2, 1}),
          {T * M, 4});
      mx::array dp4 = mx::matmul(
          db, mx::transpose(mx::astype(feat_2d_w, mx::float32), {1, 0}));
      d_ln_tot = mx::add(d_ln_tot, mx::reshape(dp4, {T, N, N, C}));
      d_ln_tot = mx::transpose(d_ln_tot, {0, 2, 1, 3});
    }
    mx::array pv_f = mx::astype(mx::reshape(pair_post, {T, N, N, C}), mx::float32);
    mx::array mean = mx::mean(pv_f, -1, /*keepdims=*/true);
    mx::array d = mx::subtract(pv_f, mean);
    mx::array var = mx::mean(mx::multiply(d, d), -1, /*keepdims=*/true);
    mx::array rstd = mx::rsqrt(mx::add(var, mx::array(eps, mx::float32)));
    mx::array xhat = mx::multiply(d, rstd);
    mx::array gs = mx::multiply(d_ln_tot, mx::reshape(next_ln_s, {1, 1, 1, C}));
    mx::array c1 = mx::mean(gs, -1, /*keepdims=*/true);
    mx::array c2 = mx::mean(mx::multiply(gs, xhat), -1, /*keepdims=*/true);
    mx::array dx = mx::multiply(
        rstd, mx::subtract(mx::subtract(gs, c1), mx::multiply(xhat, c2)));
    mx::array d_pv = mx::add(
        mx::astype(mx::reshape(d_pair_out, {T, N, N, C}), mx::float32), dx);
    mx::array d_pair_in = mx::reshape(mx::astype(d_pv, mx::bfloat16), ps);

    mx::array rv4 = mx::reshape(
        mx::astype(valid_mask, mx::float32),
        (mode == 2) ? mx::Shape{valid_batched ? T : 1, N, 1, 1}
                    : mx::Shape{valid_batched ? T : 1, 1, N, 1});
    mx::array d_out_pre = mx::multiply(rv4, d_pv);
    if (drop_rate > 0.0f) {
      mx::array ds = BuildKeepScaleFallback(
          T, N, C, mode, use_precomputed_mask,
          use_precomputed_mask ? mask_u8 : rng_key, drop_rate);
      d_out_pre = mx::multiply(d_out_pre, ds);
    }
    if (mode == 3) {
      d_out_pre = mx::transpose(d_out_pre, {0, 2, 1, 3});
    }
    mx::array d_attn_out = mx::reshape(
        mx::matmul(mx::reshape(mx::astype(d_out_pre, mx::bfloat16), {T * M, C}),
                   mx::transpose(w_o, {1, 0})),
        ps);
    return {d_pair_in, mx::astype(d_attn_out, mx::bfloat16)};
  }

  TaPostParams p{};
  p.T = T;
  p.N = N;
  p.M = M;
  p.mode = mode;
  p.valid_batched = valid_batched ? 1 : 0;
  p.use_precomputed_mask = use_precomputed_mask ? 1 : 0;
  p.mask_batched = mask_batched ? 1 : 0;
  p.rng_batched = rng_batched ? 1 : 0;
  p.drop_rate = drop_rate;
  p.keep_rate = 1.0f - drop_rate;
  p.inv_keep = (drop_rate > 0.0f && drop_rate < 1.0f)
                   ? (1.0f / RoundF32ToBf16Float(1.0f - drop_rate))
                   : (drop_rate >= 1.0f ? 0.0f : 1.0f);
  p.eps = eps;

  return mx::array::make_arrays(
      {ps, ps}, {mx::bfloat16, mx::bfloat16},
      std::make_shared<TriAttnOutPostBwdPrimitive>(
          mx::default_stream(mx::Device::gpu), p),
      {d_pair_out, d_next_ln, d_proj4, pair_post, valid_mask, w_o, next_ln_s,
       feat_2d_w, mask_u8, rng_key});
}

}  // namespace metaljax

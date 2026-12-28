#include "m4_hooks.h"
#include "m5_hooks.h"
#include "m8_hooks.h"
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

bool UseTriMulOutPost() {
  const char* s = std::getenv("METALJAX_TRIMUL_OUT_POST");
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

struct TmPostFwdParams {
  int32_t T;
  int32_t N;
  int32_t M;
  int32_t has_next_ln;
  int32_t write_proj4;
  int32_t use_precomputed_mask;
  int32_t mask_batched;
  int32_t rng_batched;
  int32_t fuse_yt_transpose;
  int32_t has_center_stats;
  int32_t _pad0;
  int32_t _pad1;
  float drop_rate;
  float keep_rate;
  float inv_keep;
  float eps;
};

struct TmPostBwdParams {
  int32_t T;
  int32_t N;
  int32_t M;
  int32_t fuse_yt_transpose;
  int32_t has_d_next_ln;
  int32_t has_proj4;
  int32_t use_precomputed_mask;
  int32_t mask_batched;
  int32_t rng_batched;
  int32_t has_center_stats;
  float drop_rate;
  float keep_rate;
  float inv_keep;
  float eps;
};

struct TmpDropParams {
  int32_t T;
  int32_t N;
  int32_t C;
  int32_t rng_batched;
  float keep_rate;
  float inv_keep;
};

static_assert(sizeof(TmPostFwdParams) == 64, "TmPostFwdParams ABI");
static_assert(sizeof(TmPostBwdParams) == 56, "TmPostBwdParams ABI");
static_assert(sizeof(TmpDropParams) == 24, "TmpDropParams ABI");

const std::string& GetTriMulOutPostMslSource() {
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

struct TmPostFwdParams {
  int T;
  int N;
  int M;
  int has_next_ln;
  int write_proj4;
  int use_precomputed_mask;
  int mask_batched;
  int rng_batched;
  int fuse_yt_transpose;
  int has_center_stats;
  int _pad0;
  int _pad1;
  float drop_rate;
  float keep_rate;
  float inv_keep;
  float eps;
};

struct TmPostBwdParams {
  int T;
  int N;
  int M;
  int fuse_yt_transpose;
  int has_d_next_ln;
  int has_proj4;
  int use_precomputed_mask;
  int mask_batched;
  int rng_batched;
  int has_center_stats;
  float drop_rate;
  float keep_rate;
  float inv_keep;
  float eps;
};

inline float4 tmp_bf4_to_f4(bf16x4 v) {
  return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}
inline bf16x4 tmp_f4_to_bf4(float4 v) {
  return bf16x4(bf16(v[0]), bf16(v[1]), bf16(v[2]), bf16(v[3]));
}
inline float4 tmp_round_bf4(float4 v) {
  return tmp_bf4_to_f4(tmp_f4_to_bf4(v));
}

inline float tmp_sigmoid(float z) {
  const float e = metal::precise::exp(-fabs(z));
  const float d = 1.0f + e;
  const float r = 1.0f / d;
  const float q = e * r;
  return (z >= 0.0f) ? r : fma(fma(-q, d, e), r, q);
}
inline float4 tmp_sigmoid4(float4 v) {
  return float4(tmp_sigmoid(v[0]), tmp_sigmoid(v[1]),
                tmp_sigmoid(v[2]), tmp_sigmoid(v[3]));
}

inline uint tmp_rotl32(uint x, uint d) {
  return (x << d) | (x >> (32u - d));
}
inline void tmp_tf_round(thread uint& x0, thread uint& x1, uint rot) {
  x0 += x1;
  x1 = tmp_rotl32(x1, rot) ^ x0;
}
inline uint tmp_threefry2x32_20_xor(uint k0, uint k1, uint c_hi, uint c_lo) {
  const uint ks2 = k0 ^ k1 ^ 0x1BD11BDAu;
  uint a = c_hi + k0;
  uint b = c_lo + k1;

  tmp_tf_round(a, b, 13u); tmp_tf_round(a, b, 15u); tmp_tf_round(a, b, 26u); tmp_tf_round(a, b, 6u);
  a += k1; b += ks2 + 1u;
  tmp_tf_round(a, b, 17u); tmp_tf_round(a, b, 29u); tmp_tf_round(a, b, 16u); tmp_tf_round(a, b, 24u);
  a += ks2; b += k0 + 2u;
  tmp_tf_round(a, b, 13u); tmp_tf_round(a, b, 15u); tmp_tf_round(a, b, 26u); tmp_tf_round(a, b, 6u);
  a += k0; b += k1 + 3u;
  tmp_tf_round(a, b, 17u); tmp_tf_round(a, b, 29u); tmp_tf_round(a, b, 16u); tmp_tf_round(a, b, 24u);
  a += k1; b += ks2 + 4u;
  tmp_tf_round(a, b, 13u); tmp_tf_round(a, b, 15u); tmp_tf_round(a, b, 26u); tmp_tf_round(a, b, 6u);
  a += ks2; b += k0 + 5u;

  return a ^ b;
}

inline uint tmp_keep_bits_4(
    bool use_precomputed_mask,
    const device uchar* mask_u8_t,
    uint k0, uint k1,
    uint j, uint col,
    float keep_rate) {
  if (use_precomputed_mask) {
    const uchar4 mv = *(const device uchar4*)(mask_u8_t + ulong(j) * 128ul + ulong(col));
    return ((mv[0] != 0u) ? 1u : 0u) |
           ((mv[1] != 0u) ? 2u : 0u) |
           ((mv[2] != 0u) ? 4u : 0u) |
           ((mv[3] != 0u) ? 8u : 0u);
  }
  const ulong ctr = ulong(j) * 128ul + ulong(col);
  uint bits = 0u;
  #pragma unroll
  for (uint i = 0; i < 4u; ++i) {
    const ulong c = ctr + ulong(i);
    const uint word = tmp_threefry2x32_20_xor(k0, k1, uint(c >> 32), uint(c));
    const float u = as_type<float>((word >> 9u) | 0x3f800000u) - 1.0f;
    if (u < keep_rate) bits |= (1u << i);
  }
  return bits;
}

inline float4 tmp_bits_to_scale4(uint bits, float inv_keep) {
  return float4(
      (bits & 1u) ? inv_keep : 0.0f,
      (bits & 2u) ? inv_keep : 0.0f,
      (bits & 4u) ? inv_keep : 0.0f,
      (bits & 8u) ? inv_keep : 0.0f);
}

inline short2 tmp_nax_coord(ushort lane) {
  short qid = lane >> 2;
  short fm = ((qid & 4) | ((lane >> 1) & 3));
  short fn = ((qid & 2) | (lane & 1)) * 4;
  return short2(fn, fm);
}

inline void tmp_load_frag_vec(thread frag_bf16& dst, const device bf16* src,
                              int row_off, int col_off, int ld, short2 sc) {
  const bf16x4 v0 = *(const device bf16x4*)(src + ulong(row_off + sc.y) * ulong(ld) + col_off + sc.x);
  const bf16x4 v1 = *(const device bf16x4*)(src + ulong(row_off + sc.y + 8) * ulong(ld) + col_off + sc.x);
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

inline void tmp_load_frag_rows(thread frag_bf16& dst, const device bf16* src,
                               int row_off, int col_off, int max_rows, int ld, short2 sc) {
  const int r0 = row_off + sc.y;
  const int r1 = r0 + 8;
  const bf16x4 v0 = (r0 < max_rows) ? *(const device bf16x4*)(src + ulong(r0) * ulong(ld) + col_off + sc.x) : bf16x4(bf16(0.0f));
  const bf16x4 v1 = (r1 < max_rows) ? *(const device bf16x4*)(src + ulong(r1) * ulong(ld) + col_off + sc.x) : bf16x4(bf16(0.0f));
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

inline void tmp_load_frag_tg(thread frag_bf16& dst, const threadgroup bf16x4* src,
                             int row_off, int col_off_v4, int ld_v4, short2 sc) {
  const int c4 = col_off_v4 + (sc.x >> 2);
  const bf16x4 v0 = src[(row_off + sc.y) * ld_v4 + c4];
  const bf16x4 v1 = src[(row_off + sc.y + 8) * ld_v4 + c4];
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

inline void tmp_load_frag_tg_swz(thread frag_bf16& dst, const threadgroup bf16x4* tg,
                                 int row_off, int col_off_v4, short2 sc) {
  const uint r0 = uint(row_off + sc.y);
  const uint r1 = r0 + 8u;
  const uint c4 = uint(col_off_v4 + (sc.x >> 2));
  const bf16x4 v0 = tg[r0 * 32u + (c4 ^ (r0 >> 2))];
  const bf16x4 v1 = tg[r1 * 32u + (c4 ^ (r1 >> 2))];
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

inline uint tmp_dpv_f4_row(uint ml) {
  // Bijective map ml in 0..31 -> rows 16..31 (rr=0,1 in tg1) & 0..15 (rr=2,3 in tg0).
  return ((ml & 2u) ? 0u : 16u) + ((ml >> 2) << 1) + (ml & 1u);
}

template <bool trans_b>
inline void tmp_nax_mma_16x32x16(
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

inline float4 tmp_proj4_bwd(const device bf16* d_proj4, const device bf16* feat_2d_w,
                            ulong t, ulong M, ulong row, uint col) {
  const float4 db = float4(
      float(d_proj4[(t * 4ul + 0ul) * M + row]),
      float(d_proj4[(t * 4ul + 1ul) * M + row]),
      float(d_proj4[(t * 4ul + 2ul) * M + row]),
      float(d_proj4[(t * 4ul + 3ul) * M + row]));
  const device bf16* wp = feat_2d_w + ulong(col) * 4ul;
  return float4(
      dot(db, tmp_bf4_to_f4(*(const device bf16x4*)(wp + 0))),
      dot(db, tmp_bf4_to_f4(*(const device bf16x4*)(wp + 4))),
      dot(db, tmp_bf4_to_f4(*(const device bf16x4*)(wp + 8))),
      dot(db, tmp_bf4_to_f4(*(const device bf16x4*)(wp + 12))));
}

inline float4 tmp_haiku_ln_bwd_dx_128(float4 pv, float4 d_ln_tot, float4 ln_s, float eps) {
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
// Fused NAX TriMulV2OutPostForward (C == 128):
//   32_M x 128_C per TG (8 simdgroups, 256 threads; each SG handles 16_M x 32_C).
//   Zero [N,N,128] out_pre or gate_pre DRAM traffic!
//   TG SRAM: 8 KiB (pv_tg[32][32] bf16x4).
// ============================================================================
template <bool ALIGN_M, bool HAS_LN, bool WRITE_PROJ4>
inline void tm_out_post_fwd_c128_impl(
    const device bf16* pair_in,
    const device bf16* y_ln,
    const device bf16* tm_ln,
    const device bf16* w_o,
    const device float* b_o,
    const device bf16* w_go,
    const device float* b_go,
    const device float* next_ln_s,
    const device float* next_ln_o,
    const device bf16* feat_2d_w,
    const device uchar* mask_u8,
    const device uint* rng_keys,
    device bf16* pair_out,
    device bf16* next_ln_out,
    device bf16* proj4_out,
    constant TmPostFwdParams& p,
    uint3 tgid,
    uint sg,
    ushort lane,
    threadgroup bf16x4 pv_tg[32][32]) {
  const int M = p.M;
  const uint N = uint(p.N);
  const ulong t = ulong(tgid.z);
  const int m_base = int(tgid.y) * 32;
  const uint sg_m = sg >> 2;
  const uint sg_c = sg & 3u;
  const int r_sg = m_base + int(sg_m) * 16;
  const int c_sg = int(sg_c) * 32;
  const short2 sc = tmp_nax_coord(lane);

  const ulong t_pair_off = t * ulong(M) * 128ul;
  const device bf16* pair_in_t = pair_in + t_pair_off;
  const device bf16* y_ln_t = y_ln + t_pair_off;
  const device bf16* tm_ln_t = tm_ln + t_pair_off;
  device bf16* pair_out_t = pair_out + t_pair_off;
  device bf16* next_ln_out_t = HAS_LN ? (next_ln_out + t_pair_off) : nullptr;

  frag_f32 o0 = frag_f32(0.0f), o1 = frag_f32(0.0f);
  frag_f32 g0 = frag_f32(0.0f), g1 = frag_f32(0.0f);

  #pragma unroll
  for (int kk = 0; kk < 128; kk += 16) {
    frag_bf16 ay, at, b0, b1;
    if constexpr (ALIGN_M) {
      tmp_load_frag_vec(ay, y_ln_t, r_sg, kk, 128, sc);
      tmp_load_frag_vec(at, tm_ln_t, r_sg, kk, 128, sc);
    } else {
      tmp_load_frag_rows(ay, y_ln_t, r_sg, kk, M, 128, sc);
      tmp_load_frag_rows(at, tm_ln_t, r_sg, kk, M, 128, sc);
    }
    tmp_load_frag_vec(b0, w_o, kk, c_sg, 128, sc);
    tmp_load_frag_vec(b1, w_o, kk, c_sg + 16, 128, sc);
    tmp_nax_mma_16x32x16<false>(o0, o1, ay, b0, b1);

    tmp_load_frag_vec(b0, w_go, kk, c_sg, 128, sc);
    tmp_load_frag_vec(b1, w_go, kk, c_sg + 16, 128, sc);
    tmp_nax_mma_16x32x16<false>(g0, g1, at, b0, b1);
  }

  const float4 bo0 = *(const device float4*)(b_o + c_sg + sc.x);
  const float4 bo1 = *(const device float4*)(b_o + c_sg + 16 + sc.x);
  const float4 bg0 = *(const device float4*)(b_go + c_sg + sc.x);
  const float4 bg1 = *(const device float4*)(b_go + c_sg + 16 + sc.x);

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

  auto finish_chunk = [&](int r_row, uint ml, uint c_off,
                          float4 ov, float4 gv, float4 bov, float4 bgv) {
    if (!ALIGN_M && r_row >= M) return;
    float4 x = tmp_round_bf4((tmp_round_bf4(ov) + bov) * tmp_sigmoid4(tmp_round_bf4(gv) + bgv));
    if (do_drop) {
      if (full_drop) {
        x = float4(0.0f);
      } else {
        const uint j = uint(r_row) % N;
        const uint bits = tmp_keep_bits_4(
            p.use_precomputed_mask != 0, mask_u8_t, k0, k1, j, c_off, p.keep_rate);
        x = tmp_round_bf4(x * tmp_bits_to_scale4(bits, p.inv_keep));
      }
    }
    const ulong off = ulong(r_row) * 128ul + ulong(c_off);
    const float4 p_in = tmp_bf4_to_f4(*(const device bf16x4*)(pair_in_t + off));
    const bf16x4 pv_bf = tmp_f4_to_bf4(p_in + x);
    *(device bf16x4*)(pair_out_t + off) = pv_bf;
    if constexpr (HAS_LN || WRITE_PROJ4) {
      pv_tg[ml][c_off >> 2] = pv_bf;
    }
  };

  const int r0 = r_sg + sc.y;
  const int r1 = r0 + 8;
  const uint ml0 = sg_m * 16u + uint(sc.y);
  const uint ml1 = ml0 + 8u;
  const uint col0 = uint(c_sg + sc.x);
  const uint col1 = col0 + 16u;

  finish_chunk(r0, ml0, col0, float4(o0[0], o0[1], o0[2], o0[3]), float4(g0[0], g0[1], g0[2], g0[3]), bo0, bg0);
  finish_chunk(r0, ml0, col1, float4(o1[0], o1[1], o1[2], o1[3]), float4(g1[0], g1[1], g1[2], g1[3]), bo1, bg1);
  finish_chunk(r1, ml1, col0, float4(o0[4], o0[5], o0[6], o0[7]), float4(g0[4], g0[5], g0[6], g0[7]), bo0, bg0);
  finish_chunk(r1, ml1, col1, float4(o1[4], o1[5], o1[6], o1[7]), float4(g1[4], g1[5], g1[6], g1[7]), bo1, bg1);

  if constexpr (HAS_LN || WRITE_PROJ4) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint col = uint(lane) * 4u;
    const float4 ln_s = *(const device float4*)(next_ln_s + col);
    const float4 ln_o = *(const device float4*)(next_ln_o + col);
    float4 w0, w1, w2, w3;
    if constexpr (WRITE_PROJ4) {
      const device bf16* wp = feat_2d_w + ulong(col) * 4ul;
      w0 = tmp_bf4_to_f4(*(const device bf16x4*)(wp + 0));
      w1 = tmp_bf4_to_f4(*(const device bf16x4*)(wp + 4));
      w2 = tmp_bf4_to_f4(*(const device bf16x4*)(wp + 8));
      w3 = tmp_bf4_to_f4(*(const device bf16x4*)(wp + 12));
    }
    #pragma unroll
    for (uint rr = 0; rr < 4u; ++rr) {
      const uint ml = sg * 4u + rr;
      const int row = m_base + int(ml);
      if (ALIGN_M || row < M) {
        const float4 pv = tmp_bf4_to_f4(pv_tg[ml][lane]);
        const float mean = simd_sum((pv[0] + pv[1]) + (pv[2] + pv[3])) * (1.0f / 128.0f);
        const float4 d = pv - mean;
        const float rstd = rsqrt(simd_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f) + p.eps);
        const bf16x4 lnv_bf = tmp_f4_to_bf4((d * rstd) * ln_s + ln_o);
        if constexpr (HAS_LN) {
          *(device bf16x4*)(next_ln_out_t + ulong(row) * 128ul + col) = lnv_bf;
        }
        if constexpr (WRITE_PROJ4) {
          const float4 lnv = tmp_bf4_to_f4(lnv_bf);
          float4 acc = lnv[0] * w0 + lnv[1] * w1 + lnv[2] * w2 + lnv[3] * w3;
          acc[0] = simd_sum(acc[0]);
          acc[1] = simd_sum(acc[1]);
          acc[2] = simd_sum(acc[2]);
          acc[3] = simd_sum(acc[3]);
          if (lane < 4u) {
            proj4_out[(t * 4ul + ulong(lane)) * ulong(M) + ulong(row)] = bf16(acc[lane]);
          }
        }
      }
    }
  }
}

#define DEFINE_TMP_FWD(AM, HAS_LN, WP4, SUFFIX) \
[[kernel]] void tm_out_post_fwd_c128_##SUFFIX( \
    const device bf16* pair_in [[buffer(0)]], \
    const device bf16* y_ln [[buffer(1)]], \
    const device bf16* tm_ln [[buffer(2)]], \
    const device bf16* w_o [[buffer(3)]], \
    const device float* b_o [[buffer(4)]], \
    const device bf16* w_go [[buffer(5)]], \
    const device float* b_go [[buffer(6)]], \
    const device float* next_ln_s [[buffer(7)]], \
    const device float* next_ln_o [[buffer(8)]], \
    const device bf16* feat_2d_w [[buffer(9)]], \
    const device uchar* mask_u8 [[buffer(10)]], \
    const device uint* rng_keys [[buffer(11)]], \
    device bf16* pair_out [[buffer(12)]], \
    device bf16* next_ln_out [[buffer(13)]], \
    device bf16* proj4_out [[buffer(14)]], \
    constant TmPostFwdParams& p [[buffer(15)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bf16x4 pv_tg[32][32]; \
  tm_out_post_fwd_c128_impl<AM, HAS_LN, WP4>( \
      pair_in, y_ln, tm_ln, w_o, b_o, w_go, b_go, next_ln_s, next_ln_o, \
      feat_2d_w, mask_u8, rng_keys, pair_out, next_ln_out, proj4_out, p, \
      tgid, sg, ushort(lane), pv_tg); \
}

DEFINE_TMP_FWD(true,  false, false, am_noln)
DEFINE_TMP_FWD(false, false, false, gn_noln)
DEFINE_TMP_FWD(true,  true,  false, am_ln)
DEFINE_TMP_FWD(false, true,  false, gn_ln)
DEFINE_TMP_FWD(true,  true,  true,  am_ln_p4)
DEFINE_TMP_FWD(false, true,  true,  gn_ln_p4)
DEFINE_TMP_FWD(true,  false, true,  am_p4)
DEFINE_TMP_FWD(false, false, true,  gn_p4)

// ============================================================================
// Fused NAX TriMulV2OutPostForward with Yt->y_ln transpose + Center LN (C==128):
//   32_M x 128_C per TG (8 simdgroups, 256 threads), ONLY 8 KiB TG SRAM
//   (pv_tg[32][32] bf16x4 reused between Phase 0 Yt transpose+LN and Phase 2
//   pair_out LN+proj4). Template-specialized on HAS_ST (precomputed stats vs
//   inline TG-SRAM simd_sum mean/rstd, zero extra DRAM read!).
//   Empirically faster than 64_M (16 KiB) at N=192, 480, 640 on M5 Max.
// ============================================================================
template <bool ALIGN_M, bool M_VEC4, bool HAS_ST>
inline void tm_out_post_fwd_yt_c128_impl(
    const device bf16* pair_in,
    const device bf16* yt,
    const device bf16* tm_ln,
    const device bf16* w_o,
    const device float* b_o,
    const device bf16* w_go,
    const device float* b_go,
    const device float* next_ln_s,
    const device float* next_ln_o,
    const device bf16* feat_2d_w,
    const device uchar* mask_u8,
    const device uint* rng_keys,
    const device float* center_ln_s,
    const device float* center_ln_o,
    const device float* center_ln_stats,
    device bf16* pair_out,
    device bf16* next_ln_out,
    device bf16* proj4_out,
    constant TmPostFwdParams& p,
    uint3 tgid,
    uint tid,
    uint sg,
    ushort lane,
    threadgroup bf16x4 pv_tg[32][32]) {
  const int M = p.M;
  const uint N = uint(p.N);
  const ulong t = ulong(tgid.z);
  const int m_base = int(tgid.y) * 32;
  const uint sg_m = sg >> 2;
  const uint sg_c = sg & 3u;
  const int r_sg = m_base + int(sg_m) * 16;
  const int c_sg = int(sg_c) * 32;
  const short2 sc = tmp_nax_coord(lane);

  const ulong t_pair_off = t * ulong(M) * 128ul;
  const device bf16* pair_in_t = pair_in + t_pair_off;
  const device bf16* yt_t = yt + t * 128ul * ulong(M);
  const device bf16* tm_ln_t = tm_ln + t_pair_off;
  device bf16* pair_out_t = pair_out + t_pair_off;
  device bf16* next_ln_out_t = p.has_next_ln ? (next_ln_out + t_pair_off) : nullptr;
  threadgroup bf16x4* tg0 = &pv_tg[0][0];

  // Phase 0: Coalesced load + 4x4 transpose of Yt[t*128:+128, m_base:+32] -> XOR-swizzled tg0.
  {
    const uint tx = tid & 7u;   // 0..7 -> m4 = m_base + tx * 4 (32 rows)
    const uint ty = tid >> 3;   // 0..31 -> c0 = ty * 4 (128 cols)
    const int m4 = m_base + int(tx) * 4;
    const uint c0 = ty * 4u;
    bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
    float4 mean4 = float4(0.0f), rstd4 = float4(1.0f);
    const device float* st_t = HAS_ST ? (center_ln_stats + t * ulong(M) * 2ul) : nullptr;
    if constexpr (M_VEC4) {
      if (ALIGN_M || m4 < M) {
        a0 = *(const device bf16x4*)(yt_t + ulong(c0 + 0u) * ulong(M) + ulong(m4));
        a1 = *(const device bf16x4*)(yt_t + ulong(c0 + 1u) * ulong(M) + ulong(m4));
        a2 = *(const device bf16x4*)(yt_t + ulong(c0 + 2u) * ulong(M) + ulong(m4));
        a3 = *(const device bf16x4*)(yt_t + ulong(c0 + 3u) * ulong(M) + ulong(m4));
        if constexpr (HAS_ST) {
          #pragma unroll
          for (uint k = 0; k < 4u; ++k) {
            const float2 st = *(const device float2*)(st_t + ulong(m4 + int(k)) * 2ul);
            mean4[k] = st.x;
            rstd4[k] = st.y;
          }
        }
      }
    } else {
      #pragma unroll
      for (uint k = 0; k < 4u; ++k) {
        if (m4 + int(k) < M) {
          a0[k] = yt_t[ulong(c0 + 0u) * ulong(M) + ulong(m4) + ulong(k)];
          a1[k] = yt_t[ulong(c0 + 1u) * ulong(M) + ulong(m4) + ulong(k)];
          a2[k] = yt_t[ulong(c0 + 2u) * ulong(M) + ulong(m4) + ulong(k)];
          a3[k] = yt_t[ulong(c0 + 3u) * ulong(M) + ulong(m4) + ulong(k)];
          if constexpr (HAS_ST) {
            const float2 st = *(const device float2*)(st_t + ulong(m4 + int(k)) * 2ul);
            mean4[k] = st.x;
            rstd4[k] = st.y;
          }
        }
      }
    }
    const uint m_in = tx * 4u;
    const uint sw = ty ^ tx;
    if constexpr (HAS_ST) {
      const float4 csc = *(const device float4*)(center_ln_s + c0);
      const float4 cof = *(const device float4*)(center_ln_o + c0);
      tg0[(m_in + 0u) * 32u + sw] = tmp_f4_to_bf4((float4(float(a0[0]), float(a1[0]), float(a2[0]), float(a3[0])) - mean4[0]) * rstd4[0] * csc + cof);
      tg0[(m_in + 1u) * 32u + sw] = tmp_f4_to_bf4((float4(float(a0[1]), float(a1[1]), float(a2[1]), float(a3[1])) - mean4[1]) * rstd4[1] * csc + cof);
      tg0[(m_in + 2u) * 32u + sw] = tmp_f4_to_bf4((float4(float(a0[2]), float(a1[2]), float(a2[2]), float(a3[2])) - mean4[2]) * rstd4[2] * csc + cof);
      tg0[(m_in + 3u) * 32u + sw] = tmp_f4_to_bf4((float4(float(a0[3]), float(a1[3]), float(a2[3]), float(a3[3])) - mean4[3]) * rstd4[3] * csc + cof);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      tg0[(m_in + 0u) * 32u + sw] = bf16x4(a0[0], a1[0], a2[0], a3[0]);
      tg0[(m_in + 1u) * 32u + sw] = bf16x4(a0[1], a1[1], a2[1], a3[1]);
      tg0[(m_in + 2u) * 32u + sw] = bf16x4(a0[2], a1[2], a2[2], a3[2]);
      tg0[(m_in + 3u) * 32u + sw] = bf16x4(a0[3], a1[3], a2[3], a3[3]);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint col = uint(lane) * 4u;
      const float4 csc = *(const device float4*)(center_ln_s + col);
      const float4 cof = *(const device float4*)(center_ln_o + col);
      #pragma unroll
      for (uint rr = 0; rr < 4u; ++rr) {
        const uint ml = sg * 4u + rr;
        const int row = m_base + int(ml);
        if (ALIGN_M || row < M) {
          const uint sw_r = uint(lane) ^ (ml >> 2);
          const float4 v = tmp_bf4_to_f4(tg0[ml * 32u + sw_r]);
          const float mean = simd_sum((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 128.0f);
          const float4 d = v - mean;
          const float rstd = rsqrt(simd_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f) + p.eps);
          tg0[ml * 32u + sw_r] = tmp_f4_to_bf4((d * rstd) * csc + cof);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Phase 1: out_pre = y_ln(from tg0) @ w_o, gate_pre = tm_ln @ w_go.
  frag_f32 o0 = frag_f32(0.0f), o1 = frag_f32(0.0f);
  frag_f32 g0 = frag_f32(0.0f), g1 = frag_f32(0.0f);

  #pragma unroll
  for (int kk = 0; kk < 128; kk += 16) {
    frag_bf16 ay, at, b0, b1;
    tmp_load_frag_tg_swz(ay, tg0, int(sg_m) * 16, kk >> 2, sc);
    if constexpr (ALIGN_M) {
      tmp_load_frag_vec(at, tm_ln_t, r_sg, kk, 128, sc);
    } else {
      tmp_load_frag_rows(at, tm_ln_t, r_sg, kk, M, 128, sc);
    }
    tmp_load_frag_vec(b0, w_o, kk, c_sg, 128, sc);
    tmp_load_frag_vec(b1, w_o, kk, c_sg + 16, 128, sc);
    tmp_nax_mma_16x32x16<false>(o0, o1, ay, b0, b1);

    tmp_load_frag_vec(b0, w_go, kk, c_sg, 128, sc);
    tmp_load_frag_vec(b1, w_go, kk, c_sg + 16, 128, sc);
    tmp_nax_mma_16x32x16<false>(g0, g1, at, b0, b1);
  }

  const bool need_ln = (p.has_next_ln != 0 || p.write_proj4 != 0);
  if (need_ln) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float4 bo0 = *(const device float4*)(b_o + c_sg + sc.x);
  const float4 bo1 = *(const device float4*)(b_o + c_sg + 16 + sc.x);
  const float4 bg0 = *(const device float4*)(b_go + c_sg + sc.x);
  const float4 bg1 = *(const device float4*)(b_go + c_sg + 16 + sc.x);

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

  auto finish_chunk = [&](int r_row, uint ml, uint c_off,
                          float4 ov, float4 gv, float4 bov, float4 bgv) {
    if (!ALIGN_M && r_row >= M) return;
    float4 x = tmp_round_bf4((tmp_round_bf4(ov) + bov) * tmp_sigmoid4(tmp_round_bf4(gv) + bgv));
    if (do_drop) {
      if (full_drop) {
        x = float4(0.0f);
      } else {
        const uint j = uint(r_row) % N;
        const uint bits = tmp_keep_bits_4(
            p.use_precomputed_mask != 0, mask_u8_t, k0, k1, j, c_off, p.keep_rate);
        x = tmp_round_bf4(x * tmp_bits_to_scale4(bits, p.inv_keep));
      }
    }
    const ulong off = ulong(r_row) * 128ul + ulong(c_off);
    const float4 p_in = tmp_bf4_to_f4(*(const device bf16x4*)(pair_in_t + off));
    const bf16x4 pv_bf = tmp_f4_to_bf4(p_in + x);
    *(device bf16x4*)(pair_out_t + off) = pv_bf;
    if (need_ln) {
      pv_tg[ml][c_off >> 2] = pv_bf;
    }
  };

  const int r0 = r_sg + sc.y;
  const int r1 = r0 + 8;
  const uint ml0 = sg_m * 16u + uint(sc.y);
  const uint ml1 = ml0 + 8u;
  const uint col0 = uint(c_sg + sc.x);
  const uint col1 = col0 + 16u;

  finish_chunk(r0, ml0, col0, float4(o0[0], o0[1], o0[2], o0[3]), float4(g0[0], g0[1], g0[2], g0[3]), bo0, bg0);
  finish_chunk(r0, ml0, col1, float4(o1[0], o1[1], o1[2], o1[3]), float4(g1[0], g1[1], g1[2], g1[3]), bo1, bg1);
  finish_chunk(r1, ml1, col0, float4(o0[4], o0[5], o0[6], o0[7]), float4(g0[4], g0[5], g0[6], g0[7]), bo0, bg0);
  finish_chunk(r1, ml1, col1, float4(o1[4], o1[5], o1[6], o1[7]), float4(g1[4], g1[5], g1[6], g1[7]), bo1, bg1);

  if (need_ln) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint col = uint(lane) * 4u;
    const float4 ln_s = *(const device float4*)(next_ln_s + col);
    const float4 ln_o = *(const device float4*)(next_ln_o + col);
    float4 w0 = float4(0.0f), w1 = float4(0.0f), w2 = float4(0.0f), w3 = float4(0.0f);
    if (p.write_proj4) {
      const device bf16* wp = feat_2d_w + ulong(col) * 4ul;
      w0 = tmp_bf4_to_f4(*(const device bf16x4*)(wp + 0));
      w1 = tmp_bf4_to_f4(*(const device bf16x4*)(wp + 4));
      w2 = tmp_bf4_to_f4(*(const device bf16x4*)(wp + 8));
      w3 = tmp_bf4_to_f4(*(const device bf16x4*)(wp + 12));
    }
    #pragma unroll
    for (uint rr = 0; rr < 4u; ++rr) {
      const uint ml = sg * 4u + rr;
      const int row = m_base + int(ml);
      if (ALIGN_M || row < M) {
        const float4 pv = tmp_bf4_to_f4(pv_tg[ml][lane]);
        const float mean = simd_sum((pv[0] + pv[1]) + (pv[2] + pv[3])) * (1.0f / 128.0f);
        const float4 d = pv - mean;
        const float rstd = rsqrt(simd_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f) + p.eps);
        const bf16x4 lnv_bf = tmp_f4_to_bf4((d * rstd) * ln_s + ln_o);
        if (p.has_next_ln) {
          *(device bf16x4*)(next_ln_out_t + ulong(row) * 128ul + col) = lnv_bf;
        }
        if (p.write_proj4) {
          const float4 lnv = tmp_bf4_to_f4(lnv_bf);
          float4 acc = lnv[0] * w0 + lnv[1] * w1 + lnv[2] * w2 + lnv[3] * w3;
          acc[0] = simd_sum(acc[0]);
          acc[1] = simd_sum(acc[1]);
          acc[2] = simd_sum(acc[2]);
          acc[3] = simd_sum(acc[3]);
          if (lane < 4u) {
            proj4_out[(t * 4ul + ulong(lane)) * ulong(M) + ulong(row)] = bf16(acc[lane]);
          }
        }
      }
    }
  }
}

#define DEFINE_TMP_FWD_YT(AM, MV4, HS, SUFFIX) \
[[kernel]] void tm_out_post_fwd_c128_##SUFFIX( \
    const device bf16* pair_in [[buffer(0)]], \
    const device bf16* yt [[buffer(1)]], \
    const device bf16* tm_ln [[buffer(2)]], \
    const device bf16* w_o [[buffer(3)]], \
    const device float* b_o [[buffer(4)]], \
    const device bf16* w_go [[buffer(5)]], \
    const device float* b_go [[buffer(6)]], \
    const device float* next_ln_s [[buffer(7)]], \
    const device float* next_ln_o [[buffer(8)]], \
    const device bf16* feat_2d_w [[buffer(9)]], \
    const device uchar* mask_u8 [[buffer(10)]], \
    const device uint* rng_keys [[buffer(11)]], \
    const device float* center_ln_s [[buffer(12)]], \
    const device float* center_ln_o [[buffer(13)]], \
    const device float* center_ln_stats [[buffer(14)]], \
    device bf16* pair_out [[buffer(15)]], \
    device bf16* next_ln_out [[buffer(16)]], \
    device bf16* proj4_out [[buffer(17)]], \
    constant TmPostFwdParams& p [[buffer(18)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bf16x4 pv_tg[32][32]; \
  tm_out_post_fwd_yt_c128_impl<AM, MV4, HS>( \
      pair_in, yt, tm_ln, w_o, b_o, w_go, b_go, next_ln_s, next_ln_o, \
      feat_2d_w, mask_u8, rng_keys, center_ln_s, center_ln_o, center_ln_stats, \
      pair_out, next_ln_out, proj4_out, p, tgid, tid3.x, sg, ushort(lane), pv_tg); \
}

DEFINE_TMP_FWD_YT(true,  true,  true,  am_yt_st)
DEFINE_TMP_FWD_YT(true,  true,  false, am_yt_inl)
DEFINE_TMP_FWD_YT(false, true,  true,  v4_yt_st)
DEFINE_TMP_FWD_YT(false, true,  false, v4_yt_inl)
DEFINE_TMP_FWD_YT(false, false, true,  sc_yt_st)
DEFINE_TMP_FWD_YT(false, false, false, sc_yt_inl)

// ============================================================================
// Fused NAX TriMulV2OutPostBackward (C == 128):
//   32_M x 128_C per TG (8 simdgroups, 256 threads; 16_M x 32_C per SG).
//   TG SRAM: 16 KiB (tg0[32][32] + tg1[32][32] bf16x4).
//   ZERO [N,N,128] y_ln, out_pre, gate_pre, d_out_pre, d_gate_pre DRAM!
//   Note: inputs[3] is literal pair_in (pv = bf16(pair_in + x) recomputed inline).
// ============================================================================
template <bool ALIGN_M, bool M_VEC4, bool FUSE_YT>
inline void tm_out_post_bwd_c128_impl(
    const device bf16* d_pair_out,
    const device bf16* d_next_ln_out,
    const device bf16* d_proj4,
    const device bf16* pair_in,
    const device bf16* y_or_yt,
    const device bf16* tm_ln,
    const device bf16* w_o,
    const device float* b_o,
    const device bf16* w_go,
    const device float* b_go,
    const device float* next_ln_s,
    const device bf16* feat_2d_w,
    const device uchar* mask_u8,
    const device uint* rng_keys,
    const device float* center_ln_s,
    const device float* center_ln_o,
    const device float* center_ln_stats,
    device bf16* d_pair_in,
    device bf16* d_y_ln,
    device bf16* d_tm_ln_from_gate,
    constant TmPostBwdParams& p,
    uint3 tgid,
    uint tid,
    uint sg,
    ushort lane,
    threadgroup float4 tg_f4[32][32]) {
  // Single contiguous 16 KiB TG slab:
  //   - As two 8 KiB bf16x4[32][32] planes: tg0 (bytes 0..8191), tg1 (bytes 8192..16383)
  //   - As one 16 KiB float4[32][32] plane: exact FP32 d_pv exchange (matches evo_trunk_bwd.cc!)
  threadgroup bf16x4* tg0 = (threadgroup bf16x4*)tg_f4;
  threadgroup bf16x4* tg1 = ((threadgroup bf16x4*)tg_f4) + 1024;
  const int M = p.M;
  const uint N = uint(p.N);
  const ulong t = ulong(tgid.z);
  const int m_base = int(tgid.y) * 32;
  const uint sg_m = sg >> 2;
  const uint sg_c = sg & 3u;
  const int r_sg = m_base + int(sg_m) * 16;
  const int c_sg = int(sg_c) * 32;
  const short2 sc = tmp_nax_coord(lane);

  const ulong t_pair_off = t * ulong(M) * 128ul;
  const device bf16* d_pair_out_t = d_pair_out + t_pair_off;
  const device bf16* d_next_ln_t = p.has_d_next_ln ? (d_next_ln_out + t_pair_off) : nullptr;
  const device bf16* pair_in_t = pair_in + t_pair_off;
  const device bf16* tm_ln_t = tm_ln + t_pair_off;
  device bf16* d_pair_in_t = d_pair_in + t_pair_off;
  device bf16* d_y_ln_t = d_y_ln + t_pair_off;
  device bf16* d_tm_ln_t = d_tm_ln_from_gate + t_pair_off;

  // Phase 0: When FUSE_YT, transpose Yt[t*128:+128, m_base:+32] + Center LN -> XOR-swizzled tg0!
  if constexpr (FUSE_YT) {
    const device bf16* yt_t = y_or_yt + t * 128ul * ulong(M);
    const device float* st_t = center_ln_stats + t * ulong(M) * 2ul;
    const uint tx = tid & 7u;   // 0..7 -> m4 = m_base + tx * 4 (32 rows)
    const uint ty = tid >> 3;   // 0..31 -> c0 = ty * 4 (128 cols)
    const int m4 = m_base + int(tx) * 4;
    const uint c0 = ty * 4u;
    bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
    float4 mean4 = float4(0.0f), rstd4 = float4(1.0f);
    if constexpr (M_VEC4) {
      if (ALIGN_M || m4 < M) {
        a0 = *(const device bf16x4*)(yt_t + ulong(c0 + 0u) * ulong(M) + ulong(m4));
        a1 = *(const device bf16x4*)(yt_t + ulong(c0 + 1u) * ulong(M) + ulong(m4));
        a2 = *(const device bf16x4*)(yt_t + ulong(c0 + 2u) * ulong(M) + ulong(m4));
        a3 = *(const device bf16x4*)(yt_t + ulong(c0 + 3u) * ulong(M) + ulong(m4));
        #pragma unroll
        for (uint k = 0; k < 4u; ++k) {
          const float2 st = *(const device float2*)(st_t + ulong(m4 + int(k)) * 2ul);
          mean4[k] = st.x;
          rstd4[k] = st.y;
        }
      }
    } else {
      #pragma unroll
      for (uint k = 0; k < 4u; ++k) {
        if (m4 + int(k) < M) {
          a0[k] = yt_t[ulong(c0 + 0u) * ulong(M) + ulong(m4) + ulong(k)];
          a1[k] = yt_t[ulong(c0 + 1u) * ulong(M) + ulong(m4) + ulong(k)];
          a2[k] = yt_t[ulong(c0 + 2u) * ulong(M) + ulong(m4) + ulong(k)];
          a3[k] = yt_t[ulong(c0 + 3u) * ulong(M) + ulong(m4) + ulong(k)];
          const float2 st = *(const device float2*)(st_t + ulong(m4 + int(k)) * 2ul);
          mean4[k] = st.x;
          rstd4[k] = st.y;
        }
      }
    }
    const float4 csc = *(const device float4*)(center_ln_s + c0);
    const float4 cof = *(const device float4*)(center_ln_o + c0);
    const uint m_in = tx * 4u;
    const uint sw = ty ^ tx;
    tg0[(m_in + 0u) * 32u + sw] = tmp_f4_to_bf4((float4(float(a0[0]), float(a1[0]), float(a2[0]), float(a3[0])) - mean4[0]) * rstd4[0] * csc + cof);
    tg0[(m_in + 1u) * 32u + sw] = tmp_f4_to_bf4((float4(float(a0[1]), float(a1[1]), float(a2[1]), float(a3[1])) - mean4[1]) * rstd4[1] * csc + cof);
    tg0[(m_in + 2u) * 32u + sw] = tmp_f4_to_bf4((float4(float(a0[2]), float(a1[2]), float(a2[2]), float(a3[2])) - mean4[2]) * rstd4[2] * csc + cof);
    tg0[(m_in + 3u) * 32u + sw] = tmp_f4_to_bf4((float4(float(a0[3]), float(a1[3]), float(a2[3]), float(a3[3])) - mean4[3]) * rstd4[3] * csc + cof);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Phase 1: Recompute out_pre = y_ln @ w_o and gate_pre = tm_ln @ w_go (16_M x 32_C per SG).
  const device bf16* y_ln_t = FUSE_YT ? nullptr : (y_or_yt + t_pair_off);
  frag_f32 o0 = frag_f32(0.0f), o1 = frag_f32(0.0f);
  frag_f32 g0 = frag_f32(0.0f), g1 = frag_f32(0.0f);

  #pragma unroll
  for (int kk = 0; kk < 128; kk += 16) {
    frag_bf16 ay, at, b0, b1;
    if constexpr (FUSE_YT) {
      tmp_load_frag_tg_swz(ay, tg0, int(sg_m) * 16, kk >> 2, sc);
    } else if constexpr (ALIGN_M) {
      tmp_load_frag_vec(ay, y_ln_t, r_sg, kk, 128, sc);
    } else {
      tmp_load_frag_rows(ay, y_ln_t, r_sg, kk, M, 128, sc);
    }
    if constexpr (ALIGN_M) {
      tmp_load_frag_vec(at, tm_ln_t, r_sg, kk, 128, sc);
    } else {
      tmp_load_frag_rows(at, tm_ln_t, r_sg, kk, M, 128, sc);
    }
    tmp_load_frag_vec(b0, w_o, kk, c_sg, 128, sc);
    tmp_load_frag_vec(b1, w_o, kk, c_sg + 16, 128, sc);
    tmp_nax_mma_16x32x16<false>(o0, o1, ay, b0, b1);

    tmp_load_frag_vec(b0, w_go, kk, c_sg, 128, sc);
    tmp_load_frag_vec(b1, w_go, kk, c_sg + 16, 128, sc);
    tmp_nax_mma_16x32x16<false>(g0, g1, at, b0, b1);
  }

  if constexpr (FUSE_YT) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Phase 2: Recompute pv = bf16(pair_in + x), write pv -> tg0, run Haiku LN bwd -> d_pair_in & tg0.
  const float4 bo0 = *(const device float4*)(b_o + c_sg + sc.x);
  const float4 bo1 = *(const device float4*)(b_o + c_sg + 16 + sc.x);
  const float4 bg0 = *(const device float4*)(b_go + c_sg + sc.x);
  const float4 bg1 = *(const device float4*)(b_go + c_sg + 16 + sc.x);

  const int r0 = r_sg + sc.y;
  const int r1 = r0 + 8;
  const uint ml0 = sg_m * 16u + uint(sc.y);
  const uint ml1 = ml0 + 8u;
  const uint col0 = uint(c_sg + sc.x);
  const uint col1 = col0 + 16u;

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

  // Pack all 16 keep bits into 1 uint register so ds stays tiny across the LN loop!
  uint keep16 = 0xffffu;
  auto prep_chunk = [&](int r_row, uint ml, uint c_off, uint bit_shift,
                        thread float4& ov, thread float4& gv,
                        float4 bov, float4 bgv) {
    ov = tmp_round_bf4(ov) + bov;
    gv = tmp_sigmoid4(tmp_round_bf4(gv) + bgv);
    if (!ALIGN_M && r_row >= M) return;
    float4 x = tmp_round_bf4(ov * gv);
    if (do_drop) {
      if (full_drop) {
        x = float4(0.0f);
        keep16 &= ~(0xfu << bit_shift);
      } else {
        const uint j = uint(r_row) % N;
        const uint bits = tmp_keep_bits_4(
            p.use_precomputed_mask != 0, mask_u8_t, k0, k1, j, c_off, p.keep_rate);
        keep16 = (keep16 & ~(0xfu << bit_shift)) | (bits << bit_shift);
        x = tmp_round_bf4(x * tmp_bits_to_scale4(bits, p.inv_keep));
      }
    }
    const ulong off = ulong(r_row) * 128ul + ulong(c_off);
    const float4 p_in = tmp_bf4_to_f4(*(const device bf16x4*)(pair_in_t + off));
    tg0[ml * 32u + (c_off >> 2)] = tmp_f4_to_bf4(p_in + x);
  };

  float4 ov00 = float4(o0[0], o0[1], o0[2], o0[3]), gv00 = float4(g0[0], g0[1], g0[2], g0[3]);
  float4 ov01 = float4(o1[0], o1[1], o1[2], o1[3]), gv01 = float4(g1[0], g1[1], g1[2], g1[3]);
  float4 ov10 = float4(o0[4], o0[5], o0[6], o0[7]), gv10 = float4(g0[4], g0[5], g0[6], g0[7]);
  float4 ov11 = float4(o1[4], o1[5], o1[6], o1[7]), gv11 = float4(g1[4], g1[5], g1[6], g1[7]);

  prep_chunk(r0, ml0, col0,  0u, ov00, gv00, bo0, bg0);
  prep_chunk(r0, ml0, col1,  4u, ov01, gv01, bo1, bg1);
  prep_chunk(r1, ml1, col0,  8u, ov10, gv10, bo0, bg0);
  prep_chunk(r1, ml1, col1, 12u, ov11, gv11, bo1, bg1);

  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Preserve exact FP32 d_pv across the TG exchange (matching evo_trunk_bwd.cc:335-347):
  //   rr=0,1 store FP32 d_pv directly into unused tg1 (bytes 8192..16383),
  //   rr=2,3 hold FP32 d_pv in registers until all SGs finish reading pv from tg0,
  //   then write rr=2,3 into tg0 (bytes 0..8191) -> exact 16 KiB total, zero race!
  float4 dpv_hi0 = float4(0.0f), dpv_hi1 = float4(0.0f);
  {
    const uint col = uint(lane) * 4u;
    const float4 ln_s = (p.has_d_next_ln || p.has_proj4) ? *(const device float4*)(next_ln_s + col) : float4(0.0f);
    #pragma unroll
    for (uint rr = 0; rr < 4u; ++rr) {
      const uint ml = sg * 4u + rr;
      const int row = m_base + int(ml);
      if (ALIGN_M || row < M) {
        const ulong off = ulong(row) * 128ul + ulong(col);
        float4 d_pv = tmp_bf4_to_f4(*(const device bf16x4*)(d_pair_out_t + off));
        if (p.has_d_next_ln || p.has_proj4) {
          float4 d_ln_tot = p.has_d_next_ln
                                ? tmp_bf4_to_f4(*(const device bf16x4*)(d_next_ln_t + off))
                                : float4(0.0f);
          if (p.has_proj4) {
            d_ln_tot += tmp_proj4_bwd(d_proj4, feat_2d_w, t, ulong(M), ulong(row), col);
          }
          const float4 pv = tmp_bf4_to_f4(tg0[ml * 32u + lane]);
          d_pv += tmp_haiku_ln_bwd_dx_128(pv, d_ln_tot, ln_s, p.eps);
        }
        *(device bf16x4*)(d_pair_in_t + off) = tmp_f4_to_bf4(d_pv);
        if (rr < 2u) {
          tg_f4[tmp_dpv_f4_row(ml)][lane] = d_pv;
        } else if (rr == 2u) {
          dpv_hi0 = d_pv;
        } else {
          dpv_hi1 = d_pv;
        }
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (ALIGN_M || (m_base + int(sg * 4u + 2u)) < M) {
    tg_f4[tmp_dpv_f4_row(sg * 4u + 2u)][lane] = dpv_hi0;
  }
  if (ALIGN_M || (m_base + int(sg * 4u + 3u)) < M) {
    tg_f4[tmp_dpv_f4_row(sg * 4u + 3u)][lane] = dpv_hi1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint c4_0 = col0 >> 2;
  const uint c4_1 = col1 >> 2;
  const uint fr0 = tmp_dpv_f4_row(ml0);
  const uint fr1 = tmp_dpv_f4_row(ml1);
  const float4 dpv00 = (ALIGN_M || r0 < M) ? tg_f4[fr0][c4_0] : float4(0.0f);
  const float4 dpv01 = (ALIGN_M || r0 < M) ? tg_f4[fr0][c4_1] : float4(0.0f);
  const float4 dpv10 = (ALIGN_M || r1 < M) ? tg_f4[fr1][c4_0] : float4(0.0f);
  const float4 dpv11 = (ALIGN_M || r1 < M) ? tg_f4[fr1][c4_1] : float4(0.0f);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto write_dodg = [&](int r_row, uint ml, uint c4, uint bit_shift,
                        float4 dpv, float4 ov, float4 gv) {
    float4 d_o = float4(0.0f), d_g = float4(0.0f);
    if (ALIGN_M || r_row < M) {
      const float4 ds = do_drop
                            ? tmp_bits_to_scale4((keep16 >> bit_shift) & 0xfu, p.inv_keep)
                            : float4(1.0f);
      d_o = (dpv * ds) * gv;
      d_g = d_o * ov * (1.0f - gv);
    }
    tg0[ml * 32u + c4] = tmp_f4_to_bf4(d_o);
    tg1[ml * 32u + c4] = tmp_f4_to_bf4(d_g);
  };
  write_dodg(r0, ml0, c4_0,  0u, dpv00, ov00, gv00);
  write_dodg(r0, ml0, c4_1,  4u, dpv01, ov01, gv01);
  write_dodg(r1, ml1, c4_0,  8u, dpv10, ov10, gv10);
  write_dodg(r1, ml1, c4_1, 12u, dpv11, ov11, gv11);

  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 3: d_y_ln = d_out_pre @ w_o^T, d_tm_ln_from_gate = d_gate_pre @ w_go^T.
  frag_f32 dy0 = frag_f32(0.0f), dy1 = frag_f32(0.0f);
  frag_f32 dt0 = frag_f32(0.0f), dt1 = frag_f32(0.0f);
  const threadgroup bf16x4* do_tg = (const threadgroup bf16x4*)tg0;
  const threadgroup bf16x4* dg_tg = (const threadgroup bf16x4*)tg1;

  #pragma unroll
  for (int kk = 0; kk < 128; kk += 16) {
    frag_bf16 ao, ag, wb0, wb1;
    tmp_load_frag_tg(ao, do_tg, int(sg_m) * 16, kk >> 2, 32, sc);
    tmp_load_frag_tg(ag, dg_tg, int(sg_m) * 16, kk >> 2, 32, sc);

    tmp_load_frag_vec(wb0, w_o, c_sg, kk, 128, sc);
    tmp_load_frag_vec(wb1, w_o, c_sg + 16, kk, 128, sc);
    tmp_nax_mma_16x32x16<true>(dy0, dy1, ao, wb0, wb1);

    tmp_load_frag_vec(wb0, w_go, c_sg, kk, 128, sc);
    tmp_load_frag_vec(wb1, w_go, c_sg + 16, kk, 128, sc);
    tmp_nax_mma_16x32x16<true>(dt0, dt1, ag, wb0, wb1);
  }

  if (ALIGN_M || r0 < M) {
    const ulong o0 = ulong(r0) * 128ul + ulong(col0);
    *(device bf16x4*)(d_y_ln_t + o0)      = tmp_f4_to_bf4(float4(dy0[0], dy0[1], dy0[2], dy0[3]));
    *(device bf16x4*)(d_y_ln_t + o0 + 16) = tmp_f4_to_bf4(float4(dy1[0], dy1[1], dy1[2], dy1[3]));
    *(device bf16x4*)(d_tm_ln_t + o0)      = tmp_f4_to_bf4(float4(dt0[0], dt0[1], dt0[2], dt0[3]));
    *(device bf16x4*)(d_tm_ln_t + o0 + 16) = tmp_f4_to_bf4(float4(dt1[0], dt1[1], dt1[2], dt1[3]));
  }
  if (ALIGN_M || r1 < M) {
    const ulong o1 = ulong(r1) * 128ul + ulong(col0);
    *(device bf16x4*)(d_y_ln_t + o1)      = tmp_f4_to_bf4(float4(dy0[4], dy0[5], dy0[6], dy0[7]));
    *(device bf16x4*)(d_y_ln_t + o1 + 16) = tmp_f4_to_bf4(float4(dy1[4], dy1[5], dy1[6], dy1[7]));
    *(device bf16x4*)(d_tm_ln_t + o1)      = tmp_f4_to_bf4(float4(dt0[4], dt0[5], dt0[6], dt0[7]));
    *(device bf16x4*)(d_tm_ln_t + o1 + 16) = tmp_f4_to_bf4(float4(dt1[4], dt1[5], dt1[6], dt1[7]));
  }
}

#define DEFINE_TMP_BWD(AM, MV4, FYT, SUFFIX) \
[[kernel]] void tm_out_post_bwd_c128_##SUFFIX( \
    const device bf16* d_pair_out [[buffer(0)]], \
    const device bf16* d_next_ln_out [[buffer(1)]], \
    const device bf16* d_proj4 [[buffer(2)]], \
    const device bf16* pair_in [[buffer(3)]], \
    const device bf16* y_or_yt [[buffer(4)]], \
    const device bf16* tm_ln [[buffer(5)]], \
    const device bf16* w_o [[buffer(6)]], \
    const device float* b_o [[buffer(7)]], \
    const device bf16* w_go [[buffer(8)]], \
    const device float* b_go [[buffer(9)]], \
    const device float* next_ln_s [[buffer(10)]], \
    const device bf16* feat_2d_w [[buffer(11)]], \
    const device uchar* mask_u8 [[buffer(12)]], \
    const device uint* rng_keys [[buffer(13)]], \
    const device float* center_ln_s [[buffer(14)]], \
    const device float* center_ln_o [[buffer(15)]], \
    const device float* center_ln_stats [[buffer(16)]], \
    device bf16* d_pair_in [[buffer(17)]], \
    device bf16* d_y_ln [[buffer(18)]], \
    device bf16* d_tm_ln_from_gate [[buffer(19)]], \
    constant TmPostBwdParams& p [[buffer(20)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float4 tg_f4[32][32]; \
  tm_out_post_bwd_c128_impl<AM, MV4, FYT>( \
      d_pair_out, d_next_ln_out, d_proj4, pair_in, y_or_yt, tm_ln, \
      w_o, b_o, w_go, b_go, next_ln_s, feat_2d_w, mask_u8, rng_keys, \
      center_ln_s, center_ln_o, center_ln_stats, \
      d_pair_in, d_y_ln, d_tm_ln_from_gate, p, \
      tgid, tid3.x, sg, ushort(lane), tg_f4); \
}

DEFINE_TMP_BWD(true,  true,  false, am_yln)
DEFINE_TMP_BWD(false, true,  false, v4_yln)
DEFINE_TMP_BWD(false, false, false, sc_yln)
DEFINE_TMP_BWD(true,  true,  true,  am_yt)
DEFINE_TMP_BWD(false, true,  true,  v4_yt)
DEFINE_TMP_BWD(false, false, true,  sc_yt)

// ============================================================================
// Wave M8-3 V3 Static-MPP TriMulV2OutPost Kernels (8 SGs = 256 threads/TG):
//   Static tensor_inline matmul2d<16, 32, 128> (exact BF16->FP32 accum,
//   metal::precise::exp sigmoid via tmp_sigmoid, zero volatile barriers,
//   1-pass Yt transpose & 4-row serial LN/epilogue loops).
// ============================================================================
template <bool ALIGN_M, bool HAS_LN, bool WRITE_PROJ4, typename SliceY, typename SliceT>
inline void tm_out_post_fwd_v3_body(
    SliceY sY,
    SliceT sT,
    const device bf16* pair_in_t,
    const device bf16* w_o,
    const device float* b_o,
    const device bf16* w_go,
    const device float* b_go,
    const device float* next_ln_s,
    const device float* next_ln_o,
    const device bf16* feat_2d_w,
    const device uchar* mask_u8_t,
    uint k0, uint k1,
    device bf16* pair_out_t,
    device bf16* next_ln_out_t,
    device bf16* proj4_out,
    constant TmPostFwdParams& p,
    ulong t,
    int m_base,
    uint sg,
    ushort lane,
    threadgroup bf16x4 pv_tg[32][32]) {
  const int M = p.M;
  const uint N = uint(p.N);
  const int r_sg = int(sg >> 2) * 16;
  const int c_sg = int(sg & 3u) * 32;
  const bool sg_valid = ALIGN_M || (m_base + r_sg < M);
  threadgroup bf16* pv_bf = (threadgroup bf16*)pv_tg;

  auto tWo = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_o), dextents<int32_t, 2>(128, 128), array<int32_t, 2>{1, 128});
  auto tWgo = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_go), dextents<int32_t, 2>(128, 128), array<int32_t, 2>{1, 128});
  auto sWo = tWo.template slice<32, 128>(c_sg, 0);
  auto sWgo = tWgo.template slice<32, 128>(c_sg, 0);

  constexpr auto desc = matmul2d_descriptor(
      16, 32, 128, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto ov = op.template get_destination_cooperative_tensor<decltype(sY), decltype(sWo), float>();
  auto gv = op.template get_destination_cooperative_tensor<decltype(sT), decltype(sWgo), float>();
  if (sg_valid) {
    op.run(sY, sWo, ov);
    op.run(sT, sWgo, gv);
    // Stage x = bf16(o * g) into pv_tg, then 100% coalesced bf16x4 pair_in/pair_out + tmp_keep_bits_4 (+ LN/proj4).
    #pragma unroll
    for (ushort i = 0; i < ov.get_capacity(); ++i) {
      if (ov.is_valid_element(i)) {
        auto idx = ov.get_multidimensional_index(i);
        const uint ml = uint(r_sg) + uint(idx[1]);
        const uint col = uint(c_sg) + uint(idx[0]);
        const float o_val = float(bf16(ov[i])) + b_o[col];
        const float g_val = tmp_sigmoid(float(bf16(gv[i])) + b_go[col]);
        pv_bf[ml * 128u + col] = bf16(o_val * g_val);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool do_drop = (p.drop_rate > 0.0f);
  const bool full_drop = (p.drop_rate >= 1.0f);
  const uint col = uint(lane) * 4u;
  float4 ln_s = float4(0.0f), ln_o = float4(0.0f);
  float4 w0 = float4(0.0f), w1 = float4(0.0f), w2 = float4(0.0f), w3 = float4(0.0f);
  if constexpr (HAS_LN || WRITE_PROJ4) {
    ln_s = *(const device float4*)(next_ln_s + col);
    ln_o = *(const device float4*)(next_ln_o + col);
  }
  if constexpr (WRITE_PROJ4) {
    const device bf16* wp = feat_2d_w + ulong(col) * 4ul;
    w0 = tmp_bf4_to_f4(*(const device bf16x4*)(wp + 0));
    w1 = tmp_bf4_to_f4(*(const device bf16x4*)(wp + 4));
    w2 = tmp_bf4_to_f4(*(const device bf16x4*)(wp + 8));
    w3 = tmp_bf4_to_f4(*(const device bf16x4*)(wp + 12));
  }
  #pragma unroll
  for (uint rr = 0; rr < 4u; ++rr) {
    const uint ml = sg * 4u + rr;
    const int row = m_base + int(ml);
    if (ALIGN_M || row < M) {
      float4 x = tmp_bf4_to_f4(pv_tg[ml][lane]);
      if (do_drop) {
        if (full_drop) {
          x = float4(0.0f);
        } else {
          const uint bits = tmp_keep_bits_4(
              p.use_precomputed_mask != 0, mask_u8_t, k0, k1,
              uint(row) % N, col, p.keep_rate);
          x = tmp_round_bf4(x * tmp_bits_to_scale4(bits, p.inv_keep));
        }
      }
      const ulong off = ulong(row) * 128ul + ulong(col);
      const float4 p_in = tmp_bf4_to_f4(*(const device bf16x4*)(pair_in_t + off));
      const bf16x4 pv_bf4 = tmp_f4_to_bf4(p_in + x);
      *(device bf16x4*)(pair_out_t + off) = pv_bf4;
      if constexpr (HAS_LN || WRITE_PROJ4) {
        const float4 pv = tmp_bf4_to_f4(pv_bf4);
        const float mean = simd_sum((pv[0] + pv[1]) + (pv[2] + pv[3])) * (1.0f / 128.0f);
        const float4 d = pv - mean;
        const float rstd = rsqrt(simd_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f) + p.eps);
        const bf16x4 lnv_bf = tmp_f4_to_bf4((d * rstd) * ln_s + ln_o);
        if constexpr (HAS_LN) {
          *(device bf16x4*)(next_ln_out_t + off) = lnv_bf;
        }
        if constexpr (WRITE_PROJ4) {
          const float4 lnv = tmp_bf4_to_f4(lnv_bf);
          float4 acc = lnv[0] * w0 + lnv[1] * w1 + lnv[2] * w2 + lnv[3] * w3;
          acc[0] = simd_sum(acc[0]);
          acc[1] = simd_sum(acc[1]);
          acc[2] = simd_sum(acc[2]);
          acc[3] = simd_sum(acc[3]);
          if (lane < 4u) {
            proj4_out[(t * 4ul + ulong(lane)) * ulong(M) + ulong(row)] = bf16(acc[lane]);
          }
        }
      }
    }
  }
}

template <bool ALIGN_M, bool HAS_LN, bool WRITE_PROJ4>
inline void tm_out_post_fwd_v3_c128_impl(
    const device bf16* pair_in,
    const device bf16* y_ln,
    const device bf16* tm_ln,
    const device bf16* w_o,
    const device float* b_o,
    const device bf16* w_go,
    const device float* b_go,
    const device float* next_ln_s,
    const device float* next_ln_o,
    const device bf16* feat_2d_w,
    const device uchar* mask_u8,
    const device uint* rng_keys,
    device bf16* pair_out,
    device bf16* next_ln_out,
    device bf16* proj4_out,
    constant TmPostFwdParams& p,
    uint3 tgid,
    uint sg,
    ushort lane,
    threadgroup bf16x4 pv_tg[32][32]) {
  const int M = p.M;
  const uint N = uint(p.N);
  const ulong t = ulong(tgid.z);
  const int m_base = int(tgid.y) * 32;
  const int r_sg = int(sg >> 2) * 16;
  const ulong t_pair_off = t * ulong(M) * 128ul;
  const device bf16* pair_in_t = pair_in + t_pair_off;
  const device bf16* y_ln_t = y_ln + t_pair_off;
  const device bf16* tm_ln_t = tm_ln + t_pair_off;
  device bf16* pair_out_t = pair_out + t_pair_off;
  device bf16* next_ln_out_t = HAS_LN ? (next_ln_out + t_pair_off) : nullptr;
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
  auto tY = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(y_ln_t), dextents<int32_t, 2>(128, M), array<int32_t, 2>{1, 128});
  auto tT = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(tm_ln_t), dextents<int32_t, 2>(128, M), array<int32_t, 2>{1, 128});
  if constexpr (ALIGN_M) {
    tm_out_post_fwd_v3_body<true, HAS_LN, WRITE_PROJ4>(
        tY.template slice<128, 16>(0, m_base + r_sg), tT.template slice<128, 16>(0, m_base + r_sg),
        pair_in_t, w_o, b_o, w_go, b_go, next_ln_s, next_ln_o, feat_2d_w,
        mask_u8_t, k0, k1, pair_out_t, next_ln_out_t, proj4_out, p, t, m_base, sg, lane, pv_tg);
  } else {
    const int y_sg = min(m_base + r_sg, M - 1);
    tm_out_post_fwd_v3_body<false, HAS_LN, WRITE_PROJ4>(
        tY.slice(0, y_sg), tT.slice(0, y_sg),
        pair_in_t, w_o, b_o, w_go, b_go, next_ln_s, next_ln_o, feat_2d_w,
        mask_u8_t, k0, k1, pair_out_t, next_ln_out_t, proj4_out, p, t, m_base, sg, lane, pv_tg);
  }
}

template <bool ALIGN_M, bool M_VEC4, bool HAS_ST>
inline void tm_out_post_fwd_yt_v3_c128_impl(
    const device bf16* pair_in,
    const device bf16* yt,
    const device bf16* tm_ln,
    const device bf16* w_o,
    const device float* b_o,
    const device bf16* w_go,
    const device float* b_go,
    const device float* next_ln_s,
    const device float* next_ln_o,
    const device bf16* feat_2d_w,
    const device uchar* mask_u8,
    const device uint* rng_keys,
    const device float* center_ln_s,
    const device float* center_ln_o,
    const device float* center_ln_stats,
    device bf16* pair_out,
    device bf16* next_ln_out,
    device bf16* proj4_out,
    constant TmPostFwdParams& p,
    uint3 tgid,
    uint tid,
    uint sg,
    ushort lane,
    threadgroup bf16x4 pv_tg[32][32]) {
  const int M = p.M;
  const uint N = uint(p.N);
  const ulong t = ulong(tgid.z);
  const int m_base = int(tgid.y) * 32;
  const int r_sg = int(sg >> 2) * 16;
  const int c_sg = int(sg & 3u) * 32;
  const bool sg_valid = ALIGN_M || (m_base + r_sg < M);
  const ulong t_pair_off = t * ulong(M) * 128ul;
  const device bf16* pair_in_t = pair_in + t_pair_off;
  const device bf16* yt_t = yt + t * 128ul * ulong(M);
  const device bf16* tm_ln_t = tm_ln + t_pair_off;
  device bf16* pair_out_t = pair_out + t_pair_off;
  device bf16* next_ln_out_t = p.has_next_ln ? (next_ln_out + t_pair_off) : nullptr;
  threadgroup bf16* pv_bf = (threadgroup bf16*)pv_tg;

  // Phase 0: 1-pass coalesced load + 4x4 transpose Yt -> row-major pv_tg[32][32] bf16x4.
  {
    const uint tx = tid & 7u;   // 0..7 -> 32 rows
    const uint ty = tid >> 3;   // 0..31 -> 128 cols in 1 pass!
    const int m4 = m_base + int(tx) * 4;
    const uint m_in = tx * 4u;
    const uint c0 = ty * 4u;
    const device float* st_t = HAS_ST ? (center_ln_stats + t * ulong(M) * 2ul) : nullptr;
    bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
    float4 mean4 = float4(0.0f), rstd4 = float4(1.0f);
    if constexpr (M_VEC4) {
      if (ALIGN_M || m4 < M) {
        a0 = *(const device bf16x4*)(yt_t + ulong(c0 + 0u) * ulong(M) + ulong(m4));
        a1 = *(const device bf16x4*)(yt_t + ulong(c0 + 1u) * ulong(M) + ulong(m4));
        a2 = *(const device bf16x4*)(yt_t + ulong(c0 + 2u) * ulong(M) + ulong(m4));
        a3 = *(const device bf16x4*)(yt_t + ulong(c0 + 3u) * ulong(M) + ulong(m4));
        if constexpr (HAS_ST) {
          #pragma unroll
          for (uint k = 0; k < 4u; ++k) {
            const float2 st = *(const device float2*)(st_t + ulong(m4 + int(k)) * 2ul);
            mean4[k] = st.x;
            rstd4[k] = st.y;
          }
        }
      }
    } else {
      #pragma unroll
      for (uint k = 0; k < 4u; ++k) {
        if (m4 + int(k) < M) {
          a0[k] = yt_t[ulong(c0 + 0u) * ulong(M) + ulong(m4) + ulong(k)];
          a1[k] = yt_t[ulong(c0 + 1u) * ulong(M) + ulong(m4) + ulong(k)];
          a2[k] = yt_t[ulong(c0 + 2u) * ulong(M) + ulong(m4) + ulong(k)];
          a3[k] = yt_t[ulong(c0 + 3u) * ulong(M) + ulong(m4) + ulong(k)];
          if constexpr (HAS_ST) {
            const float2 st = *(const device float2*)(st_t + ulong(m4 + int(k)) * 2ul);
            mean4[k] = st.x;
            rstd4[k] = st.y;
          }
        }
      }
    }
    if constexpr (HAS_ST) {
      const float4 csc = *(const device float4*)(center_ln_s + c0);
      const float4 cof = *(const device float4*)(center_ln_o + c0);
      pv_tg[m_in + 0u][ty] = tmp_f4_to_bf4((float4(float(a0[0]), float(a1[0]), float(a2[0]), float(a3[0])) - mean4[0]) * rstd4[0] * csc + cof);
      pv_tg[m_in + 1u][ty] = tmp_f4_to_bf4((float4(float(a0[1]), float(a1[1]), float(a2[1]), float(a3[1])) - mean4[1]) * rstd4[1] * csc + cof);
      pv_tg[m_in + 2u][ty] = tmp_f4_to_bf4((float4(float(a0[2]), float(a1[2]), float(a2[2]), float(a3[2])) - mean4[2]) * rstd4[2] * csc + cof);
      pv_tg[m_in + 3u][ty] = tmp_f4_to_bf4((float4(float(a0[3]), float(a1[3]), float(a2[3]), float(a3[3])) - mean4[3]) * rstd4[3] * csc + cof);
    } else {
      pv_tg[m_in + 0u][ty] = bf16x4(a0[0], a1[0], a2[0], a3[0]);
      pv_tg[m_in + 1u][ty] = bf16x4(a0[1], a1[1], a2[1], a3[1]);
      pv_tg[m_in + 2u][ty] = bf16x4(a0[2], a1[2], a2[2], a3[2]);
      pv_tg[m_in + 3u][ty] = bf16x4(a0[3], a1[3], a2[3], a3[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (!HAS_ST) {
      const uint col = uint(lane) * 4u;
      const float4 csc = *(const device float4*)(center_ln_s + col);
      const float4 cof = *(const device float4*)(center_ln_o + col);
      #pragma unroll
      for (uint rr = 0; rr < 4u; ++rr) {
        const uint ml = sg * 4u + rr;
        const int row = m_base + int(ml);
        if (ALIGN_M || row < M) {
          const float4 v = tmp_bf4_to_f4(pv_tg[ml][lane]);
          const float mean = simd_sum((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 128.0f);
          const float4 d = v - mean;
          const float rstd = rsqrt(simd_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f) + p.eps);
          pv_tg[ml][lane] = tmp_f4_to_bf4((d * rstd) * csc + cof);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // Phase 1: static tensor_inline MPP matmul2d<16, 32, 128> (8 SGs).
  auto tY_tg = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      pv_bf, dextents<int32_t, 2>(128, 32), array<int32_t, 2>{1, 128});
  auto sY = tY_tg.template slice<128, 16>(0, r_sg);
  auto tT = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(tm_ln_t), dextents<int32_t, 2>(128, M), array<int32_t, 2>{1, 128});
  auto tWo = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_o), dextents<int32_t, 2>(128, 128), array<int32_t, 2>{1, 128});
  auto tWgo = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_go), dextents<int32_t, 2>(128, 128), array<int32_t, 2>{1, 128});
  auto sWo = tWo.template slice<32, 128>(c_sg, 0);
  auto sWgo = tWgo.template slice<32, 128>(c_sg, 0);
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 128, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto ov = op.template get_destination_cooperative_tensor<decltype(sY), decltype(sWo), float>();
  if (sg_valid) {
    op.run(sY, sWo, ov);
  }
  auto run_tail = [&](auto sT) {
    auto gv = op.template get_destination_cooperative_tensor<decltype(sT), decltype(sWgo), float>();
    if (sg_valid) {
      op.run(sT, sWgo, gv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
    if (sg_valid) {
      #pragma unroll
      for (ushort i = 0; i < ov.get_capacity(); ++i) {
        if (ov.is_valid_element(i)) {
          auto idx = ov.get_multidimensional_index(i);
          const uint ml = uint(r_sg) + uint(idx[1]);
          const uint col = uint(c_sg) + uint(idx[0]);
          const float o_val = float(bf16(ov[i])) + b_o[col];
          const float g_val = tmp_sigmoid(float(bf16(gv[i])) + b_go[col]);
          pv_bf[ml * 128u + col] = bf16(o_val * g_val);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool need_ln = (p.has_next_ln != 0 || p.write_proj4 != 0);
    const uint col = uint(lane) * 4u;
    float4 ln_s = float4(0.0f), ln_o = float4(0.0f);
    float4 w0 = float4(0.0f), w1 = float4(0.0f), w2 = float4(0.0f), w3 = float4(0.0f);
    if (need_ln) {
      ln_s = *(const device float4*)(next_ln_s + col);
      ln_o = *(const device float4*)(next_ln_o + col);
    }
    if (p.write_proj4) {
      const device bf16* wp = feat_2d_w + ulong(col) * 4ul;
      w0 = tmp_bf4_to_f4(*(const device bf16x4*)(wp + 0));
      w1 = tmp_bf4_to_f4(*(const device bf16x4*)(wp + 4));
      w2 = tmp_bf4_to_f4(*(const device bf16x4*)(wp + 8));
      w3 = tmp_bf4_to_f4(*(const device bf16x4*)(wp + 12));
    }
    #pragma unroll
    for (uint rr = 0; rr < 4u; ++rr) {
      const uint ml = sg * 4u + rr;
      const int row = m_base + int(ml);
      if (ALIGN_M || row < M) {
        float4 x = tmp_bf4_to_f4(pv_tg[ml][lane]);
        if (do_drop) {
          if (full_drop) {
            x = float4(0.0f);
          } else {
            const uint bits = tmp_keep_bits_4(
                p.use_precomputed_mask != 0, mask_u8_t, k0, k1,
                uint(row) % N, col, p.keep_rate);
            x = tmp_round_bf4(x * tmp_bits_to_scale4(bits, p.inv_keep));
          }
        }
        const ulong off = ulong(row) * 128ul + ulong(col);
        const float4 p_in = tmp_bf4_to_f4(*(const device bf16x4*)(pair_in_t + off));
        const bf16x4 pv_bf4 = tmp_f4_to_bf4(p_in + x);
        *(device bf16x4*)(pair_out_t + off) = pv_bf4;
        if (need_ln) {
          const float4 pv = tmp_bf4_to_f4(pv_bf4);
          const float mean = simd_sum((pv[0] + pv[1]) + (pv[2] + pv[3])) * (1.0f / 128.0f);
          const float4 d = pv - mean;
          const float rstd = rsqrt(simd_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f) + p.eps);
          const bf16x4 lnv_bf = tmp_f4_to_bf4((d * rstd) * ln_s + ln_o);
          if (p.has_next_ln) {
            *(device bf16x4*)(next_ln_out_t + off) = lnv_bf;
          }
          if (p.write_proj4) {
            const float4 lnv = tmp_bf4_to_f4(lnv_bf);
            float4 acc = lnv[0] * w0 + lnv[1] * w1 + lnv[2] * w2 + lnv[3] * w3;
            acc[0] = simd_sum(acc[0]);
            acc[1] = simd_sum(acc[1]);
            acc[2] = simd_sum(acc[2]);
            acc[3] = simd_sum(acc[3]);
            if (lane < 4u) {
              proj4_out[(t * 4ul + ulong(lane)) * ulong(M) + ulong(row)] = bf16(acc[lane]);
            }
          }
        }
      }
    }
  };
  if constexpr (ALIGN_M) {
    run_tail(tT.template slice<128, 16>(0, m_base + r_sg));
  } else {
    run_tail(tT.slice(0, min(m_base + r_sg, M - 1)));
  }
}

// V3 static-MPP backward: 8 SGs (256 threads/TG), 32_M x 128_C per TG,
// 16 KiB tg_f4 (+ 256 B c_stats_tg when FUSE_DYT).
// Supports:
//   - FUSE_YT=true, HAS_ST=false: zero-stats inline simd_sum (0-ULP vs tm_v2_yt_ln_stats)
//   - FUSE_DYT=true: fuses center_ln_bwd + 4x4 transpose -> dYt [T, C, M] directly
//     (zero d_y_ln DRAM buffer, zero tm_v2_ln_bwd_t2d dispatch!)
template <bool ALIGN_M, bool M_VEC4, bool FUSE_YT, bool FUSE_DYT, bool HAS_ST,
          typename SliceY, typename SliceT>
inline void tm_out_post_bwd_v3_body(
    SliceY sY,
    SliceT sT,
    const device bf16* d_pair_out_t,
    const device bf16* d_next_ln_t,
    const device bf16* d_proj4,
    const device bf16* pair_in_t,
    const device bf16* yt_t,
    const device bf16* w_o,
    const device float* b_o,
    const device bf16* w_go,
    const device float* b_go,
    const device float* next_ln_s,
    const device bf16* feat_2d_w,
    const device uchar* mask_u8_t,
    uint k0, uint k1,
    const device float* center_ln_s,
    device bf16* d_pair_in_t,
    device bf16* d_y_or_dyt_t,
    device bf16* d_tm_ln_t,
    constant TmPostBwdParams& p,
    ulong t,
    int m_base,
    uint tid,
    uint sg,
    ushort lane,
    threadgroup float4 tg_f4[32][32],
    threadgroup float2 c_stats_tg[32]) {
  threadgroup bf16x4* tg0 = (threadgroup bf16x4*)tg_f4;
  threadgroup bf16x4* tg1 = ((threadgroup bf16x4*)tg_f4) + 1024;
  threadgroup bf16* tg0_bf = (threadgroup bf16*)tg0;
  threadgroup bf16* tg1_bf = (threadgroup bf16*)tg1;
  const int M = p.M;
  const uint N = uint(p.N);
  const int r_sg = int(sg >> 2) * 16;
  const int c_sg = int(sg & 3u) * 32;
  const bool sg_valid = ALIGN_M || (m_base + r_sg < M);

  auto tWo = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_o), dextents<int32_t, 2>(128, 128), array<int32_t, 2>{1, 128});
  auto tWgo = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_go), dextents<int32_t, 2>(128, 128), array<int32_t, 2>{1, 128});

  // Phase 1: static tensor_inline MPP matmul2d<16, 32, 128> (8 SGs).
  constexpr auto desc_fwd = matmul2d_descriptor(
      16, 32, 128, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_fwd, execution_simdgroup> op_fwd;
  auto sWo_f = tWo.template slice<32, 128>(c_sg, 0);
  auto sWgo_f = tWgo.template slice<32, 128>(c_sg, 0);
  auto ov = op_fwd.template get_destination_cooperative_tensor<decltype(sY), decltype(sWo_f), float>();
  auto gv = op_fwd.template get_destination_cooperative_tensor<decltype(sT), decltype(sWgo_f), float>();
  if (sg_valid) {
    op_fwd.run(sY, sWo_f, ov);
    op_fwd.run(sT, sWgo_f, gv);
  }

  if constexpr (FUSE_YT) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Phase 2: Stage x = bf16(o * g) into tg0_bf (zero DRAM / Threefry inside scalar loop!),
  // then coalesced bf16x4 pair_in + tmp_keep_bits_4 + Haiku LN bwd -> d_pair_in & exact FP32 (d_pv * ds) in tg_f4.
  const bool do_drop = (p.drop_rate > 0.0f);
  const bool full_drop = (p.drop_rate >= 1.0f);
  if (sg_valid) {
    #pragma unroll
    for (ushort i = 0; i < ov.get_capacity(); ++i) {
      if (ov.is_valid_element(i)) {
        auto idx = ov.get_multidimensional_index(i);
        const uint ml = uint(r_sg) + uint(idx[1]);
        const uint col = uint(c_sg) + uint(idx[0]);
        const float o_val = float(bf16(ov[i])) + b_o[col];
        const float g_val = tmp_sigmoid(float(bf16(gv[i])) + b_go[col]);
        ov[i] = o_val;
        gv[i] = g_val;
        tg0_bf[ml * 128u + col] = bf16(o_val * g_val);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Preserve exact FP32 (d_pv * ds) across the 16 KiB TG exchange (zero keep32 reg needed!):
  //   rr=0,1 -> tg1 (rows 16..31), rr=2,3 -> dpv_hi[0..1] regs -> barrier -> tg0 (rows 0..15).
  float4 dpv_hi[2];
  {
    const uint col = uint(lane) * 4u;
    const float4 ln_s = (p.has_d_next_ln || p.has_proj4) ? *(const device float4*)(next_ln_s + col) : float4(0.0f);
    #pragma unroll
    for (uint rr = 0; rr < 4u; ++rr) {
      const uint ml = sg * 4u + rr;
      const int row = m_base + int(ml);
      if (ALIGN_M || row < M) {
        const ulong off = ulong(row) * 128ul + ulong(col);
        float4 x = tmp_bf4_to_f4(tg0[ml * 32u + lane]);
        float4 ds = float4(1.0f);
        if (do_drop) {
          if (full_drop) {
            ds = float4(0.0f);
            x = float4(0.0f);
          } else {
            const uint bits = tmp_keep_bits_4(
                p.use_precomputed_mask != 0, mask_u8_t, k0, k1,
                uint(row) % N, col, p.keep_rate);
            ds = tmp_bits_to_scale4(bits, p.inv_keep);
            x = tmp_round_bf4(x * ds);
          }
        }
        float4 d_pv = tmp_bf4_to_f4(*(const device bf16x4*)(d_pair_out_t + off));
        if (p.has_d_next_ln || p.has_proj4) {
          float4 d_ln_tot = p.has_d_next_ln
                                ? tmp_bf4_to_f4(*(const device bf16x4*)(d_next_ln_t + off))
                                : float4(0.0f);
          if (p.has_proj4) {
            d_ln_tot += tmp_proj4_bwd(d_proj4, feat_2d_w, t, ulong(M), ulong(row), col);
          }
          const float4 p_in = tmp_bf4_to_f4(*(const device bf16x4*)(pair_in_t + off));
          const float4 pv = tmp_round_bf4(p_in + x);
          d_pv += tmp_haiku_ln_bwd_dx_128(pv, d_ln_tot, ln_s, p.eps);
        }
        *(device bf16x4*)(d_pair_in_t + off) = tmp_f4_to_bf4(d_pv);
        const float4 dpv_ds = d_pv * ds;
        if (rr < 2u) {
          tg_f4[tmp_dpv_f4_row(ml)][lane] = dpv_ds;
        } else {
          dpv_hi[rr - 2u] = dpv_ds;
        }
      } else if (rr >= 2u) {
        dpv_hi[rr - 2u] = float4(0.0f);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (uint k = 0; k < 2u; ++k) {
    const uint ml = sg * 4u + 2u + k;
    if (ALIGN_M || (m_base + int(ml)) < M) {
      tg_f4[tmp_dpv_f4_row(ml)][lane] = dpv_hi[k];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const threadgroup float* dpv_f32 = (const threadgroup float*)tg_f4;
  if (sg_valid) {
    #pragma unroll
    for (ushort i = 0; i < ov.get_capacity(); ++i) {
      if (ov.is_valid_element(i)) {
        auto idx = ov.get_multidimensional_index(i);
        const uint ml = uint(r_sg) + uint(idx[1]);
        const uint col = uint(c_sg) + uint(idx[0]);
        const int row = m_base + int(ml);
        float d_o = 0.0f, d_g = 0.0f;
        if (ALIGN_M || row < M) {
          const float dpv_ds = dpv_f32[tmp_dpv_f4_row(ml) * 128u + col];
          const float o_val = ov[i];
          const float g_val = gv[i];
          d_o = dpv_ds * g_val;
          d_g = d_o * o_val * (1.0f - g_val);
        }
        ov[i] = float(bf16(d_o));
        gv[i] = float(bf16(d_g));
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg_valid) {
    #pragma unroll
    for (ushort i = 0; i < ov.get_capacity(); ++i) {
      if (ov.is_valid_element(i)) {
        auto idx = ov.get_multidimensional_index(i);
        const uint ml = uint(r_sg) + uint(idx[1]);
        const uint col = uint(c_sg) + uint(idx[0]);
        tg0_bf[ml * 128u + col] = bf16(ov[i]);
        tg1_bf[ml * 128u + col] = bf16(gv[i]);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 3: static tensor_inline MPP d_y_ln = d_o @ w_o^T, d_tm_ln_from_gate = d_g @ w_go^T.
  auto tDo = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      tg0_bf, dextents<int32_t, 2>(128, 32), array<int32_t, 2>{1, 128});
  auto tDg = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      tg1_bf, dextents<int32_t, 2>(128, 32), array<int32_t, 2>{1, 128});
  auto sDo = tDo.template slice<128, 16>(0, r_sg);
  auto sDg = tDg.template slice<128, 16>(0, r_sg);
  auto sWo_t = tWo.template slice<128, 32>(0, c_sg);
  auto sWgo_t = tWgo.template slice<128, 32>(0, c_sg);
  constexpr auto desc_bwd = matmul2d_descriptor(
      16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_bwd, execution_simdgroup> op_bwd;
  auto dy = op_bwd.template get_destination_cooperative_tensor<decltype(sDo), decltype(sWo_t), float>();
  auto dt = op_bwd.template get_destination_cooperative_tensor<decltype(sDg), decltype(sWgo_t), float>();
  if (sg_valid) {
    op_bwd.run(sDo, sWo_t, dy);
    op_bwd.run(sDg, sWgo_t, dt);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Stage dt -> tg1, dy -> tg0 for 100% coalesced bf16x4 DRAM writes!
  if (sg_valid) {
    #pragma unroll
    for (ushort i = 0; i < dt.get_capacity(); ++i) {
      if (dt.is_valid_element(i)) {
        auto idx = dt.get_multidimensional_index(i);
        const uint off_tg = (uint(r_sg) + uint(idx[1])) * 128u + uint(c_sg + int(idx[0]));
        tg1_bf[off_tg] = bf16(dt[i]);
        tg0_bf[off_tg] = bf16(dy[i]);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    const uint col = uint(lane) * 4u;
    #pragma unroll
    for (uint rr = 0; rr < 4u; ++rr) {
      const uint ml = sg * 4u + rr;
      const int row = m_base + int(ml);
      if (ALIGN_M || row < M) {
        const ulong off = ulong(row) * 128ul + ulong(col);
        *(device bf16x4*)(d_tm_ln_t + off) = tg1[ml * 32u + lane];
        if constexpr (!FUSE_DYT) {
          *(device bf16x4*)(d_y_or_dyt_t + off) = tg0[ml * 32u + lane];
        }
      }
    }
  }

  if constexpr (FUSE_DYT) {
    // Phase 4: 1-pass fuse center_ln_bwd + 4x4 transpose -> dYt [T, C, M] directly (zero d_y_ln DRAM!).
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tx = tid & 7u;
    const uint ty = tid >> 3;   // 0..31 -> 128 cols in 1 pass!
    const int m4 = m_base + int(tx) * 4;
    const uint m_in = tx * 4u;
    const uint c0 = ty * 4u;
    bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
    if constexpr (M_VEC4) {
      if (ALIGN_M || m4 < M) {
        a0 = *(const device bf16x4*)(yt_t + ulong(c0 + 0u) * ulong(M) + ulong(m4));
        a1 = *(const device bf16x4*)(yt_t + ulong(c0 + 1u) * ulong(M) + ulong(m4));
        a2 = *(const device bf16x4*)(yt_t + ulong(c0 + 2u) * ulong(M) + ulong(m4));
        a3 = *(const device bf16x4*)(yt_t + ulong(c0 + 3u) * ulong(M) + ulong(m4));
      }
    } else {
      #pragma unroll
      for (uint k = 0; k < 4u; ++k) {
        if (m4 + int(k) < M) {
          a0[k] = yt_t[ulong(c0 + 0u) * ulong(M) + ulong(m4) + ulong(k)];
          a1[k] = yt_t[ulong(c0 + 1u) * ulong(M) + ulong(m4) + ulong(k)];
          a2[k] = yt_t[ulong(c0 + 2u) * ulong(M) + ulong(m4) + ulong(k)];
          a3[k] = yt_t[ulong(c0 + 3u) * ulong(M) + ulong(m4) + ulong(k)];
        }
      }
    }
    tg1[(m_in + 0u) * 32u + ty] = bf16x4(a0[0], a1[0], a2[0], a3[0]);
    tg1[(m_in + 1u) * 32u + ty] = bf16x4(a0[1], a1[1], a2[1], a3[1]);
    tg1[(m_in + 2u) * 32u + ty] = bf16x4(a0[2], a1[2], a2[2], a3[2]);
    tg1[(m_in + 3u) * 32u + ty] = bf16x4(a0[3], a1[3], a2[3], a3[3]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = uint(lane) * 4u;
    const float4 c_sc = *(const device float4*)(center_ln_s + col);
    #pragma unroll
    for (uint rr = 0; rr < 4u; ++rr) {
      const uint ml = sg * 4u + rr;
      const int row = m_base + int(ml);
      if (ALIGN_M || row < M) {
        const float2 st = c_stats_tg[ml];
        const float4 xv = tmp_bf4_to_f4(tg1[ml * 32u + lane]);
        const float4 dyv = tmp_bf4_to_f4(tg0[ml * 32u + lane]);
        const float4 xh = (xv - st.x) * st.y;
        const float4 gs = dyv * c_sc;
        const float c1 = simd_sum((gs[0] + gs[1]) + (gs[2] + gs[3])) * (1.0f / 128.0f);
        const float c2 = simd_sum((gs[0] * xh[0] + gs[1] * xh[1]) + (gs[2] * xh[2] + gs[3] * xh[3])) * (1.0f / 128.0f);
        tg1[ml * 32u + lane] = tmp_f4_to_bf4(st.y * (gs - c1 - xh * c2));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bf16x4 v0 = tg1[(m_in + 0u) * 32u + ty];
    const bf16x4 v1 = tg1[(m_in + 1u) * 32u + ty];
    const bf16x4 v2 = tg1[(m_in + 2u) * 32u + ty];
    const bf16x4 v3 = tg1[(m_in + 3u) * 32u + ty];
    if constexpr (M_VEC4) {
      if (ALIGN_M || m4 < M) {
        *(device bf16x4*)(d_y_or_dyt_t + ulong(c0 + 0u) * ulong(M) + ulong(m4)) = bf16x4(v0[0], v1[0], v2[0], v3[0]);
        *(device bf16x4*)(d_y_or_dyt_t + ulong(c0 + 1u) * ulong(M) + ulong(m4)) = bf16x4(v0[1], v1[1], v2[1], v3[1]);
        *(device bf16x4*)(d_y_or_dyt_t + ulong(c0 + 2u) * ulong(M) + ulong(m4)) = bf16x4(v0[2], v1[2], v2[2], v3[2]);
        *(device bf16x4*)(d_y_or_dyt_t + ulong(c0 + 3u) * ulong(M) + ulong(m4)) = bf16x4(v0[3], v1[3], v2[3], v3[3]);
      }
    } else {
      #pragma unroll
      for (uint k = 0; k < 4u; ++k) {
        if (m4 + int(k) < M) {
          const bf16x4 vk = (k == 0u) ? v0 : ((k == 1u) ? v1 : ((k == 2u) ? v2 : v3));
          d_y_or_dyt_t[ulong(c0 + 0u) * ulong(M) + ulong(m4) + ulong(k)] = vk[0];
          d_y_or_dyt_t[ulong(c0 + 1u) * ulong(M) + ulong(m4) + ulong(k)] = vk[1];
          d_y_or_dyt_t[ulong(c0 + 2u) * ulong(M) + ulong(m4) + ulong(k)] = vk[2];
          d_y_or_dyt_t[ulong(c0 + 3u) * ulong(M) + ulong(m4) + ulong(k)] = vk[3];
        }
      }
    }
  }
}

template <bool ALIGN_M, bool M_VEC4, bool FUSE_YT, bool FUSE_DYT, bool HAS_ST>
inline void tm_out_post_bwd_v3_c128_impl(
    const device bf16* d_pair_out,
    const device bf16* d_next_ln_out,
    const device bf16* d_proj4,
    const device bf16* pair_in,
    const device bf16* y_or_yt,
    const device bf16* tm_ln,
    const device bf16* w_o,
    const device float* b_o,
    const device bf16* w_go,
    const device float* b_go,
    const device float* next_ln_s,
    const device bf16* feat_2d_w,
    const device uchar* mask_u8,
    const device uint* rng_keys,
    const device float* center_ln_s,
    const device float* center_ln_o,
    const device float* center_ln_stats,
    device bf16* d_pair_in,
    device bf16* d_y_or_dyt,
    device bf16* d_tm_ln_from_gate,
    constant TmPostBwdParams& p,
    uint3 tgid,
    uint tid,
    uint sg,
    ushort lane,
    threadgroup float4 tg_f4[32][32],
    threadgroup float2 c_stats_tg[32]) {
  threadgroup bf16x4* tg0 = (threadgroup bf16x4*)tg_f4;
  threadgroup bf16* tg0_bf = (threadgroup bf16*)tg0;
  const int M = p.M;
  const uint N = uint(p.N);
  const ulong t = ulong(tgid.z);
  const int m_base = int(tgid.y) * 32;
  const int r_sg = int(sg >> 2) * 16;
  const ulong t_pair_off = t * ulong(M) * 128ul;
  const device bf16* d_pair_out_t = d_pair_out + t_pair_off;
  const device bf16* d_next_ln_t = p.has_d_next_ln ? (d_next_ln_out + t_pair_off) : nullptr;
  const device bf16* pair_in_t = pair_in + t_pair_off;
  const device bf16* yt_t = FUSE_YT ? (y_or_yt + t * 128ul * ulong(M)) : nullptr;
  const device bf16* tm_ln_t = tm_ln + t_pair_off;
  device bf16* d_pair_in_t = d_pair_in + t_pair_off;
  device bf16* d_y_or_dyt_t = d_y_or_dyt + (FUSE_DYT ? (t * 128ul * ulong(M)) : t_pair_off);
  device bf16* d_tm_ln_t = d_tm_ln_from_gate + t_pair_off;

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

  // Phase 0: When FUSE_YT, 1-pass transpose Yt[t*128:+128, m_base:+32] + Center LN -> row-major tg0.
  if constexpr (FUSE_YT) {
    const device float* st_t = HAS_ST ? (center_ln_stats + t * ulong(M) * 2ul) : nullptr;
    const uint tx = tid & 7u;
    const uint ty = tid >> 3;   // 0..31 -> 128 cols in 1 pass!
    const int m4 = m_base + int(tx) * 4;
    const uint m_in = tx * 4u;
    const uint c0 = ty * 4u;
    bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
    float4 mean4 = float4(0.0f), rstd4 = float4(1.0f);
    if constexpr (M_VEC4) {
      if (ALIGN_M || m4 < M) {
        a0 = *(const device bf16x4*)(yt_t + ulong(c0 + 0u) * ulong(M) + ulong(m4));
        a1 = *(const device bf16x4*)(yt_t + ulong(c0 + 1u) * ulong(M) + ulong(m4));
        a2 = *(const device bf16x4*)(yt_t + ulong(c0 + 2u) * ulong(M) + ulong(m4));
        a3 = *(const device bf16x4*)(yt_t + ulong(c0 + 3u) * ulong(M) + ulong(m4));
        if constexpr (HAS_ST) {
          #pragma unroll
          for (uint k = 0; k < 4u; ++k) {
            const float2 st = *(const device float2*)(st_t + ulong(m4 + int(k)) * 2ul);
            mean4[k] = st.x;
            rstd4[k] = st.y;
          }
        }
      }
    } else {
      #pragma unroll
      for (uint k = 0; k < 4u; ++k) {
        if (m4 + int(k) < M) {
          a0[k] = yt_t[ulong(c0 + 0u) * ulong(M) + ulong(m4) + ulong(k)];
          a1[k] = yt_t[ulong(c0 + 1u) * ulong(M) + ulong(m4) + ulong(k)];
          a2[k] = yt_t[ulong(c0 + 2u) * ulong(M) + ulong(m4) + ulong(k)];
          a3[k] = yt_t[ulong(c0 + 3u) * ulong(M) + ulong(m4) + ulong(k)];
          if constexpr (HAS_ST) {
            const float2 st = *(const device float2*)(st_t + ulong(m4 + int(k)) * 2ul);
            mean4[k] = st.x;
            rstd4[k] = st.y;
          }
        }
      }
    }
    if constexpr (HAS_ST) {
      if constexpr (FUSE_DYT) {
        if (ty == 0u) {
          #pragma unroll
          for (uint k = 0; k < 4u; ++k) {
            c_stats_tg[m_in + k] = float2(mean4[k], rstd4[k]);
          }
        }
      }
      const float4 csc = *(const device float4*)(center_ln_s + c0);
      const float4 cof = *(const device float4*)(center_ln_o + c0);
      tg0[(m_in + 0u) * 32u + ty] = tmp_f4_to_bf4((float4(float(a0[0]), float(a1[0]), float(a2[0]), float(a3[0])) - mean4[0]) * rstd4[0] * csc + cof);
      tg0[(m_in + 1u) * 32u + ty] = tmp_f4_to_bf4((float4(float(a0[1]), float(a1[1]), float(a2[1]), float(a3[1])) - mean4[1]) * rstd4[1] * csc + cof);
      tg0[(m_in + 2u) * 32u + ty] = tmp_f4_to_bf4((float4(float(a0[2]), float(a1[2]), float(a2[2]), float(a3[2])) - mean4[2]) * rstd4[2] * csc + cof);
      tg0[(m_in + 3u) * 32u + ty] = tmp_f4_to_bf4((float4(float(a0[3]), float(a1[3]), float(a2[3]), float(a3[3])) - mean4[3]) * rstd4[3] * csc + cof);
    } else {
      const bf16x4 t0(a0[0], a1[0], a2[0], a3[0]);
      const bf16x4 t1(a0[1], a1[1], a2[1], a3[1]);
      const bf16x4 t2(a0[2], a1[2], a2[2], a3[2]);
      const bf16x4 t3(a0[3], a1[3], a2[3], a3[3]);
      tg0[(m_in + 0u) * 32u + ty] = t0;
      tg0[(m_in + 1u) * 32u + ty] = t1;
      tg0[(m_in + 2u) * 32u + ty] = t2;
      tg0[(m_in + 3u) * 32u + ty] = t3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (!HAS_ST) {
      const uint col = uint(lane) * 4u;
      const float4 csc = *(const device float4*)(center_ln_s + col);
      const float4 cof = *(const device float4*)(center_ln_o + col);
      #pragma unroll
      for (uint rr = 0; rr < 4u; ++rr) {
        const uint ml = sg * 4u + rr;
        const int row = m_base + int(ml);
        if (ALIGN_M || row < M) {
          const float4 v = tmp_bf4_to_f4(tg0[ml * 32u + lane]);
          const float mean = simd_sum((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 128.0f);
          const float4 d = v - mean;
          const float var = simd_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f);
          const float rstd = rsqrt(var + p.eps);
          if constexpr (FUSE_DYT) {
            if (lane == 0u) c_stats_tg[ml] = float2(mean, rstd);
          }
          tg0[ml * 32u + lane] = tmp_f4_to_bf4((d * rstd) * csc + cof);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  auto tT = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(tm_ln_t), dextents<int32_t, 2>(128, M), array<int32_t, 2>{1, 128});
  if constexpr (FUSE_YT) {
    auto tY_tg = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
        tg0_bf, dextents<int32_t, 2>(128, 32), array<int32_t, 2>{1, 128});
    auto sY = tY_tg.template slice<128, 16>(0, r_sg);
    if constexpr (ALIGN_M) {
      tm_out_post_bwd_v3_body<true, M_VEC4, true, FUSE_DYT, HAS_ST>(
          sY, tT.template slice<128, 16>(0, m_base + r_sg),
          d_pair_out_t, d_next_ln_t, d_proj4, pair_in_t, yt_t,
          w_o, b_o, w_go, b_go, next_ln_s, feat_2d_w, mask_u8_t, k0, k1,
          center_ln_s, d_pair_in_t, d_y_or_dyt_t, d_tm_ln_t,
          p, t, m_base, tid, sg, lane, tg_f4, c_stats_tg);
    } else {
      tm_out_post_bwd_v3_body<false, M_VEC4, true, FUSE_DYT, HAS_ST>(
          sY, tT.slice(0, min(m_base + r_sg, M - 1)),
          d_pair_out_t, d_next_ln_t, d_proj4, pair_in_t, yt_t,
          w_o, b_o, w_go, b_go, next_ln_s, feat_2d_w, mask_u8_t, k0, k1,
          center_ln_s, d_pair_in_t, d_y_or_dyt_t, d_tm_ln_t,
          p, t, m_base, tid, sg, lane, tg_f4, c_stats_tg);
    }
  } else {
    auto tY = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bf16*>(y_or_yt + t_pair_off), dextents<int32_t, 2>(128, M), array<int32_t, 2>{1, 128});
    if constexpr (ALIGN_M) {
      tm_out_post_bwd_v3_body<true, M_VEC4, false, false, true>(
          tY.template slice<128, 16>(0, m_base + r_sg), tT.template slice<128, 16>(0, m_base + r_sg),
          d_pair_out_t, d_next_ln_t, d_proj4, pair_in_t, yt_t,
          w_o, b_o, w_go, b_go, next_ln_s, feat_2d_w, mask_u8_t, k0, k1,
          center_ln_s, d_pair_in_t, d_y_or_dyt_t, d_tm_ln_t,
          p, t, m_base, tid, sg, lane, tg_f4, c_stats_tg);
    } else {
      const int y_sg = min(m_base + r_sg, M - 1);
      tm_out_post_bwd_v3_body<false, M_VEC4, false, false, true>(
          tY.slice(0, y_sg), tT.slice(0, y_sg),
          d_pair_out_t, d_next_ln_t, d_proj4, pair_in_t, yt_t,
          w_o, b_o, w_go, b_go, next_ln_s, feat_2d_w, mask_u8_t, k0, k1,
          center_ln_s, d_pair_in_t, d_y_or_dyt_t, d_tm_ln_t,
          p, t, m_base, tid, sg, lane, tg_f4, c_stats_tg);
    }
  }
}

#define DEFINE_TMP_FWD_V3(AM, HAS_LN, WP4, SUFFIX) \
[[kernel]] void tm_out_post_fwd_v3_c128_##SUFFIX( \
    const device bf16* pair_in [[buffer(0)]], \
    const device bf16* y_ln [[buffer(1)]], \
    const device bf16* tm_ln [[buffer(2)]], \
    const device bf16* w_o [[buffer(3)]], \
    const device float* b_o [[buffer(4)]], \
    const device bf16* w_go [[buffer(5)]], \
    const device float* b_go [[buffer(6)]], \
    const device float* next_ln_s [[buffer(7)]], \
    const device float* next_ln_o [[buffer(8)]], \
    const device bf16* feat_2d_w [[buffer(9)]], \
    const device uchar* mask_u8 [[buffer(10)]], \
    const device uint* rng_keys [[buffer(11)]], \
    device bf16* pair_out [[buffer(12)]], \
    device bf16* next_ln_out [[buffer(13)]], \
    device bf16* proj4_out [[buffer(14)]], \
    constant TmPostFwdParams& p [[buffer(15)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bf16x4 pv_tg[32][32]; \
  tm_out_post_fwd_v3_c128_impl<AM, HAS_LN, WP4>( \
      pair_in, y_ln, tm_ln, w_o, b_o, w_go, b_go, next_ln_s, next_ln_o, \
      feat_2d_w, mask_u8, rng_keys, pair_out, next_ln_out, proj4_out, p, \
      tgid, sg, ushort(lane), pv_tg); \
}

#define DEFINE_TMP_FWD_YT_V3(AM, MV4, HS, SUFFIX) \
[[kernel]] void tm_out_post_fwd_v3_c128_##SUFFIX( \
    const device bf16* pair_in [[buffer(0)]], \
    const device bf16* yt [[buffer(1)]], \
    const device bf16* tm_ln [[buffer(2)]], \
    const device bf16* w_o [[buffer(3)]], \
    const device float* b_o [[buffer(4)]], \
    const device bf16* w_go [[buffer(5)]], \
    const device float* b_go [[buffer(6)]], \
    const device float* next_ln_s [[buffer(7)]], \
    const device float* next_ln_o [[buffer(8)]], \
    const device bf16* feat_2d_w [[buffer(9)]], \
    const device uchar* mask_u8 [[buffer(10)]], \
    const device uint* rng_keys [[buffer(11)]], \
    const device float* center_ln_s [[buffer(12)]], \
    const device float* center_ln_o [[buffer(13)]], \
    const device float* center_ln_stats [[buffer(14)]], \
    device bf16* pair_out [[buffer(15)]], \
    device bf16* next_ln_out [[buffer(16)]], \
    device bf16* proj4_out [[buffer(17)]], \
    constant TmPostFwdParams& p [[buffer(18)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bf16x4 pv_tg[32][32]; \
  tm_out_post_fwd_yt_v3_c128_impl<AM, MV4, HS>( \
      pair_in, yt, tm_ln, w_o, b_o, w_go, b_go, next_ln_s, next_ln_o, \
      feat_2d_w, mask_u8, rng_keys, center_ln_s, center_ln_o, center_ln_stats, \
      pair_out, next_ln_out, proj4_out, p, tgid, tid3.x, sg, ushort(lane), pv_tg); \
}

#define DEFINE_TMP_BWD_V3(AM, MV4, FYT, FDYT, HS, SUFFIX) \
[[kernel]] void tm_out_post_bwd_v3_c128_##SUFFIX( \
    const device bf16* d_pair_out [[buffer(0)]], \
    const device bf16* d_next_ln_out [[buffer(1)]], \
    const device bf16* d_proj4 [[buffer(2)]], \
    const device bf16* pair_in [[buffer(3)]], \
    const device bf16* y_or_yt [[buffer(4)]], \
    const device bf16* tm_ln [[buffer(5)]], \
    const device bf16* w_o [[buffer(6)]], \
    const device float* b_o [[buffer(7)]], \
    const device bf16* w_go [[buffer(8)]], \
    const device float* b_go [[buffer(9)]], \
    const device float* next_ln_s [[buffer(10)]], \
    const device bf16* feat_2d_w [[buffer(11)]], \
    const device uchar* mask_u8 [[buffer(12)]], \
    const device uint* rng_keys [[buffer(13)]], \
    const device float* center_ln_s [[buffer(14)]], \
    const device float* center_ln_o [[buffer(15)]], \
    const device float* center_ln_stats [[buffer(16)]], \
    device bf16* d_pair_in [[buffer(17)]], \
    device bf16* d_y_or_dyt [[buffer(18)]], \
    device bf16* d_tm_ln_from_gate [[buffer(19)]], \
    constant TmPostBwdParams& p [[buffer(20)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float4 tg_f4[32][32]; \
  threadgroup float2 c_stats_tg[32]; \
  tm_out_post_bwd_v3_c128_impl<AM, MV4, FYT, FDYT, HS>( \
      d_pair_out, d_next_ln_out, d_proj4, pair_in, y_or_yt, tm_ln, \
      w_o, b_o, w_go, b_go, next_ln_s, feat_2d_w, mask_u8, rng_keys, \
      center_ln_s, center_ln_o, center_ln_stats, \
      d_pair_in, d_y_or_dyt, d_tm_ln_from_gate, p, \
      tgid, tid3.x, sg, ushort(lane), tg_f4, c_stats_tg); \
}

DEFINE_TMP_FWD_V3(true,  false, false, am_noln)
DEFINE_TMP_FWD_V3(false, false, false, gn_noln)
DEFINE_TMP_FWD_V3(true,  true,  false, am_ln)
DEFINE_TMP_FWD_V3(false, true,  false, gn_ln)
DEFINE_TMP_FWD_V3(true,  true,  true,  am_ln_p4)
DEFINE_TMP_FWD_V3(false, true,  true,  gn_ln_p4)
DEFINE_TMP_FWD_V3(true,  false, true,  am_p4)
DEFINE_TMP_FWD_V3(false, false, true,  gn_p4)

DEFINE_TMP_FWD_YT_V3(true,  true,  true,  am_yt_st)
DEFINE_TMP_FWD_YT_V3(true,  true,  false, am_yt_inl)
DEFINE_TMP_FWD_YT_V3(false, true,  true,  v4_yt_st)
DEFINE_TMP_FWD_YT_V3(false, true,  false, v4_yt_inl)
DEFINE_TMP_FWD_YT_V3(false, false, true,  sc_yt_st)
DEFINE_TMP_FWD_YT_V3(false, false, false, sc_yt_inl)

DEFINE_TMP_BWD_V3(true,  true,  false, false, true,  am_yln)
DEFINE_TMP_BWD_V3(false, true,  false, false, true,  v4_yln)
DEFINE_TMP_BWD_V3(false, false, false, false, true,  sc_yln)
DEFINE_TMP_BWD_V3(true,  true,  true,  false, true,  am_yt_st)
DEFINE_TMP_BWD_V3(false, true,  true,  false, true,  v4_yt_st)
DEFINE_TMP_BWD_V3(false, false, true,  false, true,  sc_yt_st)
DEFINE_TMP_BWD_V3(true,  true,  true,  false, false, am_yt_inl)
DEFINE_TMP_BWD_V3(false, true,  true,  false, false, v4_yt_inl)
DEFINE_TMP_BWD_V3(false, false, true,  false, false, sc_yt_inl)
DEFINE_TMP_BWD_V3(true,  true,  true,  true,  false, am_dyt_inl)
DEFINE_TMP_BWD_V3(false, true,  true,  true,  false, v4_dyt_inl)
DEFINE_TMP_BWD_V3(false, false, true,  true,  false, sc_dyt_inl)

// ============================================================================
// Wave M10-4 V4 Static-MPP TriMulV2OutPost Kernels (8 SGs = 256 threads/TG):
//   - 100% lossless BF16 x BF16 -> FP32 (relaxed_precision = false everywhere)
//   - Static tensor_inline matmul2d<16, 32, 128> (zero register spill!)
//   - Direct tmp_ct16_coord bf16x4 loads/stores (zero is_valid_element loops!)
//   - Eliminates Phase 3 staging barriers (direct DRAM writes for d_tm_ln & d_y_ln)
//   - Eliminates double Yt DRAM read in FUSE_DYT via yt_raw_tg[32][32] (0 extra regs!)
// ============================================================================
inline short2 tmp_ct16_coord(uint lane) {
  const ushort qid = ushort(lane) >> 2;
  const short sy = short((qid & 4) | ((lane >> 1) & 3));
  const short sx = short(((qid & 2) | (lane & 1)) * 4);
  return short2(sx, sy);
}

template <bool ALIGN_M, bool HAS_LN, bool WRITE_PROJ4, typename SliceY, typename SliceT>
inline void tm_out_post_fwd_v4_body(
    SliceY sY,
    SliceT sT,
    const device bf16* pair_in_t,
    const device bf16* w_o,
    const device float* b_o,
    const device bf16* w_go,
    const device float* b_go,
    const device float* next_ln_s,
    const device float* next_ln_o,
    const device bf16* feat_2d_w,
    const device uchar* mask_u8_t,
    uint k0, uint k1,
    device bf16* pair_out_t,
    device bf16* next_ln_out_t,
    device bf16* proj4_out,
    constant TmPostFwdParams& p,
    ulong t,
    int m_base,
    uint sg,
    ushort lane,
    bool need_pre_barrier,
    threadgroup bf16x4 pv_tg[32][32]) {
  const int M = p.M;
  const uint N = uint(p.N);
  const int r_sg = int(sg >> 2) * 16;
  const int c_sg = int(sg & 3u) * 32;
  const bool sg_valid = ALIGN_M || (m_base + r_sg < M);
  const short2 sc = tmp_ct16_coord(uint(lane));
  const int sx = int(sc.x), sy = int(sc.y);

  auto tWo = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_o), dextents<int32_t, 2>(128, 128), array<int32_t, 2>{1, 128});
  auto tWgo = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_go), dextents<int32_t, 2>(128, 128), array<int32_t, 2>{1, 128});
  auto sWo = tWo.template slice<32, 128>(c_sg, 0);
  auto sWgo = tWgo.template slice<32, 128>(c_sg, 0);

  constexpr auto desc = matmul2d_descriptor(
      16, 32, 128, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto ov = op.template get_destination_cooperative_tensor<decltype(sY), decltype(sWo), float>();
  auto gv = op.template get_destination_cooperative_tensor<decltype(sT), decltype(sWgo), float>();
  if (sg_valid) {
    op.run(sY, sWo, ov);
    op.run(sT, sWgo, gv);
  }

  if (need_pre_barrier && (HAS_LN || WRITE_PROJ4)) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (sg_valid) {
    const float4 bo0 = *(const device float4*)(b_o + c_sg + sx);
    const float4 bo1 = *(const device float4*)(b_o + c_sg + sx + 16);
    const float4 bg0 = *(const device float4*)(b_go + c_sg + sx);
    const float4 bg1 = *(const device float4*)(b_go + c_sg + sx + 16);
    const bool do_drop = (p.drop_rate > 0.0f);
    const bool full_drop = (p.drop_rate >= 1.0f);

    auto emit4 = [&](ushort base, int r_off, int c_off, float4 bov, float4 bgv) {
      const int ml = r_sg + sy + r_off;
      const int row = m_base + ml;
      if (!ALIGN_M && row >= M) return;
      float4 o4(ov[base + 0], ov[base + 1], ov[base + 2], ov[base + 3]);
      float4 g4(gv[base + 0], gv[base + 1], gv[base + 2], gv[base + 3]);
      float4 x = tmp_round_bf4((tmp_round_bf4(o4) + bov) * tmp_sigmoid4(tmp_round_bf4(g4) + bgv));
      const uint c_abs = uint(c_sg + c_off);
      if (do_drop) {
        if (full_drop) {
          x = float4(0.0f);
        } else {
          const uint bits = tmp_keep_bits_4(
              p.use_precomputed_mask != 0, mask_u8_t, k0, k1,
              uint(row) % N, c_abs, p.keep_rate);
          x = tmp_round_bf4(x * tmp_bits_to_scale4(bits, p.inv_keep));
        }
      }
      const ulong off = ulong(row) * 128ul + ulong(c_abs);
      const float4 p_in = tmp_bf4_to_f4(*(const device bf16x4*)(pair_in_t + off));
      const bf16x4 pv_bf = tmp_f4_to_bf4(p_in + x);
      *(device bf16x4*)(pair_out_t + off) = pv_bf;
      if constexpr (HAS_LN || WRITE_PROJ4) {
        pv_tg[ml][c_abs >> 2] = pv_bf;
      }
    };
    emit4(0, 0, sx, bo0, bg0);  emit4(8, 0, sx + 16, bo1, bg1);
    emit4(4, 8, sx, bo0, bg0);  emit4(12, 8, sx + 16, bo1, bg1);
  }

  if constexpr (HAS_LN || WRITE_PROJ4) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint col = uint(lane) * 4u;
    const float4 ln_s = *(const device float4*)(next_ln_s + col);
    const float4 ln_o = *(const device float4*)(next_ln_o + col);
    float4 w0 = float4(0.0f), w1 = float4(0.0f), w2 = float4(0.0f), w3 = float4(0.0f);
    if constexpr (WRITE_PROJ4) {
      const device bf16* wp = feat_2d_w + ulong(col) * 4ul;
      w0 = tmp_bf4_to_f4(*(const device bf16x4*)(wp + 0));
      w1 = tmp_bf4_to_f4(*(const device bf16x4*)(wp + 4));
      w2 = tmp_bf4_to_f4(*(const device bf16x4*)(wp + 8));
      w3 = tmp_bf4_to_f4(*(const device bf16x4*)(wp + 12));
    }
    #pragma unroll
    for (uint rr = 0; rr < 4u; ++rr) {
      const uint ml = sg * 4u + rr;
      const int row = m_base + int(ml);
      if (ALIGN_M || row < M) {
        const float4 pv = tmp_bf4_to_f4(pv_tg[ml][lane]);
        const float mean = simd_sum((pv[0] + pv[1]) + (pv[2] + pv[3])) * (1.0f / 128.0f);
        const float4 d = pv - mean;
        const float rstd = rsqrt(simd_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f) + p.eps);
        const bf16x4 lnv_bf = tmp_f4_to_bf4((d * rstd) * ln_s + ln_o);
        if constexpr (HAS_LN) {
          *(device bf16x4*)(next_ln_out_t + ulong(row) * 128ul + col) = lnv_bf;
        }
        if constexpr (WRITE_PROJ4) {
          const float4 lnv = tmp_bf4_to_f4(lnv_bf);
          float4 acc = lnv[0] * w0 + lnv[1] * w1 + lnv[2] * w2 + lnv[3] * w3;
          acc[0] = simd_sum(acc[0]);
          acc[1] = simd_sum(acc[1]);
          acc[2] = simd_sum(acc[2]);
          acc[3] = simd_sum(acc[3]);
          if (lane < 4u) {
            proj4_out[(t * 4ul + ulong(lane)) * ulong(M) + ulong(row)] = bf16(acc[lane]);
          }
        }
      }
    }
  }
}

template <bool ALIGN_M, bool HAS_LN, bool WRITE_PROJ4>
inline void tm_out_post_fwd_v4_c128_impl(
    const device bf16* pair_in,
    const device bf16* y_ln,
    const device bf16* tm_ln,
    const device bf16* w_o,
    const device float* b_o,
    const device bf16* w_go,
    const device float* b_go,
    const device float* next_ln_s,
    const device float* next_ln_o,
    const device bf16* feat_2d_w,
    const device uchar* mask_u8,
    const device uint* rng_keys,
    device bf16* pair_out,
    device bf16* next_ln_out,
    device bf16* proj4_out,
    constant TmPostFwdParams& p,
    uint3 tgid,
    uint sg,
    ushort lane,
    threadgroup bf16x4 pv_tg[32][32]) {
  const int M = p.M;
  const uint N = uint(p.N);
  const ulong t = ulong(tgid.z);
  const int m_base = int(tgid.y) * 32;
  const int r_sg = int(sg >> 2) * 16;
  const ulong t_pair_off = t * ulong(M) * 128ul;
  const device bf16* pair_in_t = pair_in + t_pair_off;
  const device bf16* y_ln_t = y_ln + t_pair_off;
  const device bf16* tm_ln_t = tm_ln + t_pair_off;
  device bf16* pair_out_t = pair_out + t_pair_off;
  device bf16* next_ln_out_t = HAS_LN ? (next_ln_out + t_pair_off) : nullptr;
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
  auto tY = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(y_ln_t), dextents<int32_t, 2>(128, M), array<int32_t, 2>{1, 128});
  auto tT = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(tm_ln_t), dextents<int32_t, 2>(128, M), array<int32_t, 2>{1, 128});
  if constexpr (ALIGN_M) {
    tm_out_post_fwd_v4_body<true, HAS_LN, WRITE_PROJ4>(
        tY.template slice<128, 16>(0, m_base + r_sg), tT.template slice<128, 16>(0, m_base + r_sg),
        pair_in_t, w_o, b_o, w_go, b_go, next_ln_s, next_ln_o, feat_2d_w,
        mask_u8_t, k0, k1, pair_out_t, next_ln_out_t, proj4_out, p, t, m_base, sg, lane, false, pv_tg);
  } else {
    const int y_sg = min(m_base + r_sg, M - 1);
    tm_out_post_fwd_v4_body<false, HAS_LN, WRITE_PROJ4>(
        tY.slice(0, y_sg), tT.slice(0, y_sg),
        pair_in_t, w_o, b_o, w_go, b_go, next_ln_s, next_ln_o, feat_2d_w,
        mask_u8_t, k0, k1, pair_out_t, next_ln_out_t, proj4_out, p, t, m_base, sg, lane, false, pv_tg);
  }
}

template <bool ALIGN_M, bool M_VEC4, bool HAS_ST>
inline void tm_out_post_fwd_yt_v4_c128_impl(
    const device bf16* pair_in,
    const device bf16* yt,
    const device bf16* tm_ln,
    const device bf16* w_o,
    const device float* b_o,
    const device bf16* w_go,
    const device float* b_go,
    const device float* next_ln_s,
    const device float* next_ln_o,
    const device bf16* feat_2d_w,
    const device uchar* mask_u8,
    const device uint* rng_keys,
    const device float* center_ln_s,
    const device float* center_ln_o,
    const device float* center_ln_stats,
    device bf16* pair_out,
    device bf16* next_ln_out,
    device bf16* proj4_out,
    constant TmPostFwdParams& p,
    uint3 tgid,
    uint tid,
    uint sg,
    ushort lane,
    threadgroup bf16x4 pv_tg[32][32]) {
  const int M = p.M;
  const uint N = uint(p.N);
  const ulong t = ulong(tgid.z);
  const int m_base = int(tgid.y) * 32;
  const int r_sg = int(sg >> 2) * 16;
  const ulong t_pair_off = t * ulong(M) * 128ul;
  const device bf16* pair_in_t = pair_in + t_pair_off;
  const device bf16* yt_t = yt + t * 128ul * ulong(M);
  const device bf16* tm_ln_t = tm_ln + t_pair_off;
  device bf16* pair_out_t = pair_out + t_pair_off;
  device bf16* next_ln_out_t = p.has_next_ln ? (next_ln_out + t_pair_off) : nullptr;
  threadgroup bf16* pv_bf = (threadgroup bf16*)pv_tg;

  // Phase 0: 1-pass coalesced load + 4x4 transpose Yt -> row-major pv_tg[32][32].
  {
    const uint tx = tid & 7u;
    const uint ty = tid >> 3;
    const int m4 = m_base + int(tx) * 4;
    const uint m_in = tx * 4u;
    const uint c0 = ty * 4u;
    const device float* st_t = HAS_ST ? (center_ln_stats + t * ulong(M) * 2ul) : nullptr;
    bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
    float4 mean4 = float4(0.0f), rstd4 = float4(1.0f);
    if constexpr (M_VEC4) {
      if (ALIGN_M || m4 < M) {
        a0 = *(const device bf16x4*)(yt_t + ulong(c0 + 0u) * ulong(M) + ulong(m4));
        a1 = *(const device bf16x4*)(yt_t + ulong(c0 + 1u) * ulong(M) + ulong(m4));
        a2 = *(const device bf16x4*)(yt_t + ulong(c0 + 2u) * ulong(M) + ulong(m4));
        a3 = *(const device bf16x4*)(yt_t + ulong(c0 + 3u) * ulong(M) + ulong(m4));
        if constexpr (HAS_ST) {
          #pragma unroll
          for (uint k = 0; k < 4u; ++k) {
            const float2 st = *(const device float2*)(st_t + ulong(m4 + int(k)) * 2ul);
            mean4[k] = st.x;
            rstd4[k] = st.y;
          }
        }
      }
    } else {
      #pragma unroll
      for (uint k = 0; k < 4u; ++k) {
        if (m4 + int(k) < M) {
          a0[k] = yt_t[ulong(c0 + 0u) * ulong(M) + ulong(m4) + ulong(k)];
          a1[k] = yt_t[ulong(c0 + 1u) * ulong(M) + ulong(m4) + ulong(k)];
          a2[k] = yt_t[ulong(c0 + 2u) * ulong(M) + ulong(m4) + ulong(k)];
          a3[k] = yt_t[ulong(c0 + 3u) * ulong(M) + ulong(m4) + ulong(k)];
          if constexpr (HAS_ST) {
            const float2 st = *(const device float2*)(st_t + ulong(m4 + int(k)) * 2ul);
            mean4[k] = st.x;
            rstd4[k] = st.y;
          }
        }
      }
    }
    if constexpr (HAS_ST) {
      const float4 csc = *(const device float4*)(center_ln_s + c0);
      const float4 cof = *(const device float4*)(center_ln_o + c0);
      pv_tg[m_in + 0u][ty] = tmp_f4_to_bf4((float4(float(a0[0]), float(a1[0]), float(a2[0]), float(a3[0])) - mean4[0]) * rstd4[0] * csc + cof);
      pv_tg[m_in + 1u][ty] = tmp_f4_to_bf4((float4(float(a0[1]), float(a1[1]), float(a2[1]), float(a3[1])) - mean4[1]) * rstd4[1] * csc + cof);
      pv_tg[m_in + 2u][ty] = tmp_f4_to_bf4((float4(float(a0[2]), float(a1[2]), float(a2[2]), float(a3[2])) - mean4[2]) * rstd4[2] * csc + cof);
      pv_tg[m_in + 3u][ty] = tmp_f4_to_bf4((float4(float(a0[3]), float(a1[3]), float(a2[3]), float(a3[3])) - mean4[3]) * rstd4[3] * csc + cof);
    } else {
      pv_tg[m_in + 0u][ty] = bf16x4(a0[0], a1[0], a2[0], a3[0]);
      pv_tg[m_in + 1u][ty] = bf16x4(a0[1], a1[1], a2[1], a3[1]);
      pv_tg[m_in + 2u][ty] = bf16x4(a0[2], a1[2], a2[2], a3[2]);
      pv_tg[m_in + 3u][ty] = bf16x4(a0[3], a1[3], a2[3], a3[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (!HAS_ST) {
      const uint col = uint(lane) * 4u;
      const float4 csc = *(const device float4*)(center_ln_s + col);
      const float4 cof = *(const device float4*)(center_ln_o + col);
      #pragma unroll
      for (uint rr = 0; rr < 4u; ++rr) {
        const uint ml = sg * 4u + rr;
        const int row = m_base + int(ml);
        if (ALIGN_M || row < M) {
          const float4 v = tmp_bf4_to_f4(pv_tg[ml][lane]);
          const float mean = simd_sum((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 128.0f);
          const float4 d = v - mean;
          const float rstd = rsqrt(simd_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f) + p.eps);
          pv_tg[ml][lane] = tmp_f4_to_bf4((d * rstd) * csc + cof);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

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
  auto tY_tg = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      pv_bf, dextents<int32_t, 2>(128, 32), array<int32_t, 2>{1, 128});
  auto sY = tY_tg.template slice<128, 16>(0, r_sg);
  auto tT = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(tm_ln_t), dextents<int32_t, 2>(128, M), array<int32_t, 2>{1, 128});
  if constexpr (ALIGN_M) {
    tm_out_post_fwd_v4_body<true, true, true>(
        sY, tT.template slice<128, 16>(0, m_base + r_sg),
        pair_in_t, w_o, b_o, w_go, b_go, next_ln_s, next_ln_o, feat_2d_w,
        mask_u8_t, k0, k1, pair_out_t, next_ln_out_t, proj4_out, p, t, m_base, sg, lane, true, pv_tg);
  } else {
    tm_out_post_fwd_v4_body<false, true, true>(
        sY, tT.slice(0, min(m_base + r_sg, M - 1)),
        pair_in_t, w_o, b_o, w_go, b_go, next_ln_s, next_ln_o, feat_2d_w,
        mask_u8_t, k0, k1, pair_out_t, next_ln_out_t, proj4_out, p, t, m_base, sg, lane, true, pv_tg);
  }
}

template <bool ALIGN_M, bool M_VEC4, bool FUSE_YT, bool FUSE_DYT, bool HAS_ST,
          typename SliceY, typename SliceT>
inline void tm_out_post_bwd_v4_body(
    SliceY sY,
    SliceT sT,
    const device bf16* d_pair_out_t,
    const device bf16* d_next_ln_t,
    const device bf16* d_proj4,
    const device bf16* pair_in_t,
    const device bf16* w_o,
    const device float* b_o,
    const device bf16* w_go,
    const device float* b_go,
    const device float* next_ln_s,
    const device bf16* feat_2d_w,
    const device uchar* mask_u8_t,
    uint k0, uint k1,
    const device float* center_ln_s,
    device bf16* d_pair_in_t,
    device bf16* d_y_or_dyt_t,
    device bf16* d_tm_ln_t,
    constant TmPostBwdParams& p,
    ulong t,
    int m_base,
    uint tid,
    uint sg,
    ushort lane,
    threadgroup float4 tg_f4[32][32],
    threadgroup float2 c_stats_tg[32],
    threadgroup bf16x4 yt_raw_tg[32][32]) {
  threadgroup bf16x4* tg0 = (threadgroup bf16x4*)tg_f4;
  threadgroup bf16x4* tg1 = ((threadgroup bf16x4*)tg_f4) + 1024;
  threadgroup bf16* tg0_bf = (threadgroup bf16*)tg0;
  threadgroup bf16* tg1_bf = (threadgroup bf16*)tg1;
  const int M = p.M;
  const uint N = uint(p.N);
  const int r_sg = int(sg >> 2) * 16;
  const int c_sg = int(sg & 3u) * 32;
  const bool sg_valid = ALIGN_M || (m_base + r_sg < M);
  const short2 sc = tmp_ct16_coord(uint(lane));
  const int sx = int(sc.x), sy = int(sc.y);

  auto tWo = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_o), dextents<int32_t, 2>(128, 128), array<int32_t, 2>{1, 128});
  auto tWgo = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_go), dextents<int32_t, 2>(128, 128), array<int32_t, 2>{1, 128});

  constexpr auto desc_fwd = matmul2d_descriptor(
      16, 32, 128, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_fwd, execution_simdgroup> op_fwd;
  auto sWo_f = tWo.template slice<32, 128>(c_sg, 0);
  auto sWgo_f = tWgo.template slice<32, 128>(c_sg, 0);
  auto ov = op_fwd.template get_destination_cooperative_tensor<decltype(sY), decltype(sWo_f), float>();
  auto gv = op_fwd.template get_destination_cooperative_tensor<decltype(sT), decltype(sWgo_f), float>();
  if (sg_valid) {
    op_fwd.run(sY, sWo_f, ov);
    op_fwd.run(sT, sWgo_f, gv);
  }
  if constexpr (FUSE_YT) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (sg_valid) {
    const float4 bo0 = *(const device float4*)(b_o + c_sg + sx);
    const float4 bo1 = *(const device float4*)(b_o + c_sg + sx + 16);
    const float4 bg0 = *(const device float4*)(b_go + c_sg + sx);
    const float4 bg1 = *(const device float4*)(b_go + c_sg + sx + 16);
    auto stage_x4 = [&](ushort base, int r_off, int c_off, float4 bov, float4 bgv) {
      const int ml = r_sg + sy + r_off;
      float4 o4(ov[base + 0], ov[base + 1], ov[base + 2], ov[base + 3]);
      float4 g4(gv[base + 0], gv[base + 1], gv[base + 2], gv[base + 3]);
      o4 = tmp_round_bf4(o4) + bov;
      g4 = tmp_sigmoid4(tmp_round_bf4(g4) + bgv);
      ov[base + 0] = o4[0]; ov[base + 1] = o4[1]; ov[base + 2] = o4[2]; ov[base + 3] = o4[3];
      gv[base + 0] = g4[0]; gv[base + 1] = g4[1]; gv[base + 2] = g4[2]; gv[base + 3] = g4[3];
      tg0[ml * 32 + ((c_sg + c_off) >> 2)] = tmp_f4_to_bf4(o4 * g4);
    };
    stage_x4(0, 0, sx, bo0, bg0);  stage_x4(8, 0, sx + 16, bo1, bg1);
    stage_x4(4, 8, sx, bo0, bg0);  stage_x4(12, 8, sx + 16, bo1, bg1);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool do_drop = (p.drop_rate > 0.0f);
  const bool full_drop = (p.drop_rate >= 1.0f);
  float4 dpv_hi[2];
  {
    const uint col = uint(lane) * 4u;
    const float4 ln_s = (p.has_d_next_ln || p.has_proj4) ? *(const device float4*)(next_ln_s + col) : float4(0.0f);
    #pragma unroll
    for (uint rr = 0; rr < 4u; ++rr) {
      const uint ml = sg * 4u + rr;
      const int row = m_base + int(ml);
      if (ALIGN_M || row < M) {
        const ulong off = ulong(row) * 128ul + ulong(col);
        float4 x = tmp_bf4_to_f4(tg0[ml * 32u + lane]);
        float4 ds = float4(1.0f);
        if (do_drop) {
          if (full_drop) {
            ds = float4(0.0f);
            x = float4(0.0f);
          } else {
            const uint bits = tmp_keep_bits_4(
                p.use_precomputed_mask != 0, mask_u8_t, k0, k1,
                uint(row) % N, col, p.keep_rate);
            ds = tmp_bits_to_scale4(bits, p.inv_keep);
            x = tmp_round_bf4(x * ds);
          }
        }
        float4 d_pv = tmp_bf4_to_f4(*(const device bf16x4*)(d_pair_out_t + off));
        if (p.has_d_next_ln || p.has_proj4) {
          float4 d_ln_tot = p.has_d_next_ln
                                ? tmp_bf4_to_f4(*(const device bf16x4*)(d_next_ln_t + off))
                                : float4(0.0f);
          if (p.has_proj4) {
            d_ln_tot += tmp_proj4_bwd(d_proj4, feat_2d_w, t, ulong(M), ulong(row), col);
          }
          const float4 p_in = tmp_bf4_to_f4(*(const device bf16x4*)(pair_in_t + off));
          const float4 pv = tmp_round_bf4(p_in + x);
          d_pv += tmp_haiku_ln_bwd_dx_128(pv, d_ln_tot, ln_s, p.eps);
        }
        *(device bf16x4*)(d_pair_in_t + off) = tmp_f4_to_bf4(d_pv);
        const float4 dpv_ds = d_pv * ds;
        if (rr < 2u) {
          tg_f4[tmp_dpv_f4_row(ml)][lane] = dpv_ds;
        } else {
          dpv_hi[rr - 2u] = dpv_ds;
        }
      } else if (rr >= 2u) {
        dpv_hi[rr - 2u] = float4(0.0f);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma unroll
  for (uint k = 0; k < 2u; ++k) {
    const uint ml = sg * 4u + 2u + k;
    if (ALIGN_M || (m_base + int(ml)) < M) {
      tg_f4[tmp_dpv_f4_row(ml)][lane] = dpv_hi[k];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg_valid) {
    auto comp_dodg4 = [&](ushort base, int r_off, int c_off) {
      const uint ml = uint(r_sg + sy + r_off);
      const int row = m_base + int(ml);
      float4 d_o = float4(0.0f), d_g = float4(0.0f);
      if (ALIGN_M || row < M) {
        const float4 dpv_ds = tg_f4[tmp_dpv_f4_row(ml)][(c_sg + c_off) >> 2];
        const float4 o4(ov[base + 0], ov[base + 1], ov[base + 2], ov[base + 3]);
        const float4 g4(gv[base + 0], gv[base + 1], gv[base + 2], gv[base + 3]);
        d_o = dpv_ds * g4;
        d_g = d_o * o4 * (1.0f - g4);
      }
      ov[base + 0] = d_o[0]; ov[base + 1] = d_o[1]; ov[base + 2] = d_o[2]; ov[base + 3] = d_o[3];
      gv[base + 0] = d_g[0]; gv[base + 1] = d_g[1]; gv[base + 2] = d_g[2]; gv[base + 3] = d_g[3];
    };
    comp_dodg4(0, 0, sx);  comp_dodg4(8, 0, sx + 16);
    comp_dodg4(4, 8, sx);  comp_dodg4(12, 8, sx + 16);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg_valid) {
    auto st_dodg4 = [&](ushort base, int r_off, int c_off) {
      const uint idx = uint(r_sg + sy + r_off) * 32u + uint((c_sg + c_off) >> 2);
      tg0[idx] = tmp_f4_to_bf4(float4(ov[base + 0], ov[base + 1], ov[base + 2], ov[base + 3]));
      tg1[idx] = tmp_f4_to_bf4(float4(gv[base + 0], gv[base + 1], gv[base + 2], gv[base + 3]));
    };
    st_dodg4(0, 0, sx);  st_dodg4(8, 0, sx + 16);
    st_dodg4(4, 8, sx);  st_dodg4(12, 8, sx + 16);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 3: static tensor_inline MPP 16x32x128 d_y_ln = d_o @ w_o^T, d_tm_ln_from_gate = d_g @ w_go^T.
  auto tDo = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      tg0_bf, dextents<int32_t, 2>(128, 32), array<int32_t, 2>{1, 128});
  auto tDg = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      tg1_bf, dextents<int32_t, 2>(128, 32), array<int32_t, 2>{1, 128});
  auto sDo = tDo.template slice<128, 16>(0, r_sg);
  auto sDg = tDg.template slice<128, 16>(0, r_sg);
  auto sWo_t = tWo.template slice<128, 32>(0, c_sg);
  auto sWgo_t = tWgo.template slice<128, 32>(0, c_sg);
  constexpr auto desc_bwd = matmul2d_descriptor(
      16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_bwd, execution_simdgroup> op_bwd;
  auto dy = op_bwd.template get_destination_cooperative_tensor<decltype(sDo), decltype(sWo_t), float>();
  auto dt = op_bwd.template get_destination_cooperative_tensor<decltype(sDg), decltype(sWgo_t), float>();
  if (sg_valid) {
    op_bwd.run(sDo, sWo_t, dy);
    op_bwd.run(sDg, sWgo_t, dt);
    auto st_out4 = [&](ushort base, int r_off, int c_off) {
      const int row = m_base + r_sg + sy + r_off;
      if (!ALIGN_M && row >= M) return;
      const ulong off = ulong(row) * 128ul + ulong(c_sg + c_off);
      *(device bf16x4*)(d_tm_ln_t + off) =
          tmp_f4_to_bf4(float4(dt[base + 0], dt[base + 1], dt[base + 2], dt[base + 3]));
      if constexpr (!FUSE_DYT) {
        *(device bf16x4*)(d_y_or_dyt_t + off) =
            tmp_f4_to_bf4(float4(dy[base + 0], dy[base + 1], dy[base + 2], dy[base + 3]));
      }
    };
    st_out4(0, 0, sx);  st_out4(8, 0, sx + 16);
    st_out4(4, 8, sx);  st_out4(12, 8, sx + 16);
  }

  if constexpr (FUSE_DYT) {
    // Phase 4: Zero DRAM re-read of Yt! Read cached yt_raw_tg (0 extra regs, 24.25 KiB TG SRAM).
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_valid) {
      auto st_dy4 = [&](ushort base, int r_off, int c_off) {
        const uint idx = uint(r_sg + sy + r_off) * 32u + uint((c_sg + c_off) >> 2);
        tg0[idx] = tmp_f4_to_bf4(float4(dy[base + 0], dy[base + 1], dy[base + 2], dy[base + 3]));
      };
      st_dy4(0, 0, sx);  st_dy4(8, 0, sx + 16);
      st_dy4(4, 8, sx);  st_dy4(12, 8, sx + 16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = uint(lane) * 4u;
    const float4 c_sc = *(const device float4*)(center_ln_s + col);
    #pragma unroll
    for (uint rr = 0; rr < 4u; ++rr) {
      const uint ml = sg * 4u + rr;
      const int row = m_base + int(ml);
      if (ALIGN_M || row < M) {
        const float2 st = c_stats_tg[ml];
        const float4 xv = tmp_bf4_to_f4(yt_raw_tg[ml][lane]);
        const float4 dyv = tmp_bf4_to_f4(tg0[ml * 32u + lane]);
        const float4 xh = (xv - st.x) * st.y;
        const float4 gs = dyv * c_sc;
        const float c1 = simd_sum((gs[0] + gs[1]) + (gs[2] + gs[3])) * (1.0f / 128.0f);
        const float c2 = simd_sum((gs[0] * xh[0] + gs[1] * xh[1]) + (gs[2] * xh[2] + gs[3] * xh[3])) * (1.0f / 128.0f);
        tg1[ml * 32u + lane] = tmp_f4_to_bf4(st.y * (gs - c1 - xh * c2));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tx = tid & 7u;
    const uint ty = tid >> 3;
    const int m4 = m_base + int(tx) * 4;
    const uint m_in = tx * 4u;
    const uint c0 = ty * 4u;
    const bf16x4 v0 = tg1[(m_in + 0u) * 32u + ty];
    const bf16x4 v1 = tg1[(m_in + 1u) * 32u + ty];
    const bf16x4 v2 = tg1[(m_in + 2u) * 32u + ty];
    const bf16x4 v3 = tg1[(m_in + 3u) * 32u + ty];
    if constexpr (M_VEC4) {
      if (ALIGN_M || m4 < M) {
        *(device bf16x4*)(d_y_or_dyt_t + ulong(c0 + 0u) * ulong(M) + ulong(m4)) = bf16x4(v0[0], v1[0], v2[0], v3[0]);
        *(device bf16x4*)(d_y_or_dyt_t + ulong(c0 + 1u) * ulong(M) + ulong(m4)) = bf16x4(v0[1], v1[1], v2[1], v3[1]);
        *(device bf16x4*)(d_y_or_dyt_t + ulong(c0 + 2u) * ulong(M) + ulong(m4)) = bf16x4(v0[2], v1[2], v2[2], v3[2]);
        *(device bf16x4*)(d_y_or_dyt_t + ulong(c0 + 3u) * ulong(M) + ulong(m4)) = bf16x4(v0[3], v1[3], v2[3], v3[3]);
      }
    } else {
      #pragma unroll
      for (uint k = 0; k < 4u; ++k) {
        if (m4 + int(k) < M) {
          const bf16x4 vk = (k == 0u) ? v0 : ((k == 1u) ? v1 : ((k == 2u) ? v2 : v3));
          d_y_or_dyt_t[ulong(c0 + 0u) * ulong(M) + ulong(m4) + ulong(k)] = vk[0];
          d_y_or_dyt_t[ulong(c0 + 1u) * ulong(M) + ulong(m4) + ulong(k)] = vk[1];
          d_y_or_dyt_t[ulong(c0 + 2u) * ulong(M) + ulong(m4) + ulong(k)] = vk[2];
          d_y_or_dyt_t[ulong(c0 + 3u) * ulong(M) + ulong(m4) + ulong(k)] = vk[3];
        }
      }
    }
  }
}

template <bool ALIGN_M, bool M_VEC4, bool FUSE_YT, bool FUSE_DYT, bool HAS_ST>
inline void tm_out_post_bwd_v4_c128_impl(
    const device bf16* d_pair_out,
    const device bf16* d_next_ln_out,
    const device bf16* d_proj4,
    const device bf16* pair_in,
    const device bf16* y_or_yt,
    const device bf16* tm_ln,
    const device bf16* w_o,
    const device float* b_o,
    const device bf16* w_go,
    const device float* b_go,
    const device float* next_ln_s,
    const device bf16* feat_2d_w,
    const device uchar* mask_u8,
    const device uint* rng_keys,
    const device float* center_ln_s,
    const device float* center_ln_o,
    const device float* center_ln_stats,
    device bf16* d_pair_in,
    device bf16* d_y_or_dyt,
    device bf16* d_tm_ln_from_gate,
    constant TmPostBwdParams& p,
    uint3 tgid,
    uint tid,
    uint sg,
    ushort lane,
    threadgroup float4 tg_f4[32][32],
    threadgroup float2 c_stats_tg[32],
    threadgroup bf16x4 yt_raw_tg[32][32]) {
  threadgroup bf16x4* tg0 = (threadgroup bf16x4*)tg_f4;
  threadgroup bf16* tg0_bf = (threadgroup bf16*)tg0;
  const int M = p.M;
  const uint N = uint(p.N);
  const ulong t = ulong(tgid.z);
  const int m_base = int(tgid.y) * 32;
  const int r_sg = int(sg >> 2) * 16;
  const ulong t_pair_off = t * ulong(M) * 128ul;
  const device bf16* d_pair_out_t = d_pair_out + t_pair_off;
  const device bf16* d_next_ln_t = p.has_d_next_ln ? (d_next_ln_out + t_pair_off) : nullptr;
  const device bf16* pair_in_t = pair_in + t_pair_off;
  const device bf16* yt_t = FUSE_YT ? (y_or_yt + t * 128ul * ulong(M)) : nullptr;
  const device bf16* tm_ln_t = tm_ln + t_pair_off;
  device bf16* d_pair_in_t = d_pair_in + t_pair_off;
  device bf16* d_y_or_dyt_t = d_y_or_dyt + (FUSE_DYT ? (t * 128ul * ulong(M)) : t_pair_off);
  device bf16* d_tm_ln_t = d_tm_ln_from_gate + t_pair_off;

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

  if constexpr (FUSE_YT) {
    const device float* st_t = HAS_ST ? (center_ln_stats + t * ulong(M) * 2ul) : nullptr;
    const uint tx = tid & 7u;
    const uint ty = tid >> 3;
    const int m4 = m_base + int(tx) * 4;
    const uint m_in = tx * 4u;
    const uint c0 = ty * 4u;
    bf16x4 a0 = bf16x4(bf16(0.0f)), a1 = a0, a2 = a0, a3 = a0;
    float4 mean4 = float4(0.0f), rstd4 = float4(1.0f);
    if constexpr (M_VEC4) {
      if (ALIGN_M || m4 < M) {
        a0 = *(const device bf16x4*)(yt_t + ulong(c0 + 0u) * ulong(M) + ulong(m4));
        a1 = *(const device bf16x4*)(yt_t + ulong(c0 + 1u) * ulong(M) + ulong(m4));
        a2 = *(const device bf16x4*)(yt_t + ulong(c0 + 2u) * ulong(M) + ulong(m4));
        a3 = *(const device bf16x4*)(yt_t + ulong(c0 + 3u) * ulong(M) + ulong(m4));
        if constexpr (HAS_ST) {
          #pragma unroll
          for (uint k = 0; k < 4u; ++k) {
            const float2 st = *(const device float2*)(st_t + ulong(m4 + int(k)) * 2ul);
            mean4[k] = st.x;
            rstd4[k] = st.y;
          }
        }
      }
    } else {
      #pragma unroll
      for (uint k = 0; k < 4u; ++k) {
        if (m4 + int(k) < M) {
          a0[k] = yt_t[ulong(c0 + 0u) * ulong(M) + ulong(m4) + ulong(k)];
          a1[k] = yt_t[ulong(c0 + 1u) * ulong(M) + ulong(m4) + ulong(k)];
          a2[k] = yt_t[ulong(c0 + 2u) * ulong(M) + ulong(m4) + ulong(k)];
          a3[k] = yt_t[ulong(c0 + 3u) * ulong(M) + ulong(m4) + ulong(k)];
          if constexpr (HAS_ST) {
            const float2 st = *(const device float2*)(st_t + ulong(m4 + int(k)) * 2ul);
            mean4[k] = st.x;
            rstd4[k] = st.y;
          }
        }
      }
    }
    const bf16x4 t0(a0[0], a1[0], a2[0], a3[0]);
    const bf16x4 t1(a0[1], a1[1], a2[1], a3[1]);
    const bf16x4 t2(a0[2], a1[2], a2[2], a3[2]);
    const bf16x4 t3(a0[3], a1[3], a2[3], a3[3]);
    if constexpr (FUSE_DYT) {
      yt_raw_tg[m_in + 0u][ty] = t0;
      yt_raw_tg[m_in + 1u][ty] = t1;
      yt_raw_tg[m_in + 2u][ty] = t2;
      yt_raw_tg[m_in + 3u][ty] = t3;
    }
    if constexpr (HAS_ST) {
      if constexpr (FUSE_DYT) {
        if (ty == 0u) {
          #pragma unroll
          for (uint k = 0; k < 4u; ++k) {
            c_stats_tg[m_in + k] = float2(mean4[k], rstd4[k]);
          }
        }
      }
      const float4 csc = *(const device float4*)(center_ln_s + c0);
      const float4 cof = *(const device float4*)(center_ln_o + c0);
      tg0[(m_in + 0u) * 32u + ty] = tmp_f4_to_bf4((tmp_bf4_to_f4(t0) - mean4[0]) * rstd4[0] * csc + cof);
      tg0[(m_in + 1u) * 32u + ty] = tmp_f4_to_bf4((tmp_bf4_to_f4(t1) - mean4[1]) * rstd4[1] * csc + cof);
      tg0[(m_in + 2u) * 32u + ty] = tmp_f4_to_bf4((tmp_bf4_to_f4(t2) - mean4[2]) * rstd4[2] * csc + cof);
      tg0[(m_in + 3u) * 32u + ty] = tmp_f4_to_bf4((tmp_bf4_to_f4(t3) - mean4[3]) * rstd4[3] * csc + cof);
    } else {
      tg0[(m_in + 0u) * 32u + ty] = t0;
      tg0[(m_in + 1u) * 32u + ty] = t1;
      tg0[(m_in + 2u) * 32u + ty] = t2;
      tg0[(m_in + 3u) * 32u + ty] = t3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (!HAS_ST) {
      const uint col = uint(lane) * 4u;
      const float4 csc = *(const device float4*)(center_ln_s + col);
      const float4 cof = *(const device float4*)(center_ln_o + col);
      #pragma unroll
      for (uint rr = 0; rr < 4u; ++rr) {
        const uint ml = sg * 4u + rr;
        const int row = m_base + int(ml);
        if (ALIGN_M || row < M) {
          const float4 v = tmp_bf4_to_f4(tg0[ml * 32u + lane]);
          const float mean = simd_sum((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 128.0f);
          const float4 d = v - mean;
          const float var = simd_sum((d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3])) * (1.0f / 128.0f);
          const float rstd = rsqrt(var + p.eps);
          if constexpr (FUSE_DYT) {
            if (lane == 0u) c_stats_tg[ml] = float2(mean, rstd);
          }
          tg0[ml * 32u + lane] = tmp_f4_to_bf4((d * rstd) * csc + cof);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  auto tT = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(tm_ln_t), dextents<int32_t, 2>(128, M), array<int32_t, 2>{1, 128});
  if constexpr (FUSE_YT) {
    auto tY_tg = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
        tg0_bf, dextents<int32_t, 2>(128, 32), array<int32_t, 2>{1, 128});
    auto sY = tY_tg.template slice<128, 16>(0, r_sg);
    if constexpr (ALIGN_M) {
      tm_out_post_bwd_v4_body<true, M_VEC4, true, FUSE_DYT, HAS_ST>(
          sY, tT.template slice<128, 16>(0, m_base + r_sg),
          d_pair_out_t, d_next_ln_t, d_proj4, pair_in_t,
          w_o, b_o, w_go, b_go, next_ln_s, feat_2d_w, mask_u8_t, k0, k1,
          center_ln_s, d_pair_in_t, d_y_or_dyt_t, d_tm_ln_t,
          p, t, m_base, tid, sg, lane, tg_f4, c_stats_tg, yt_raw_tg);
    } else {
      tm_out_post_bwd_v4_body<false, M_VEC4, true, FUSE_DYT, HAS_ST>(
          sY, tT.slice(0, min(m_base + r_sg, M - 1)),
          d_pair_out_t, d_next_ln_t, d_proj4, pair_in_t,
          w_o, b_o, w_go, b_go, next_ln_s, feat_2d_w, mask_u8_t, k0, k1,
          center_ln_s, d_pair_in_t, d_y_or_dyt_t, d_tm_ln_t,
          p, t, m_base, tid, sg, lane, tg_f4, c_stats_tg, yt_raw_tg);
    }
  } else {
    auto tY = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bf16*>(y_or_yt + t_pair_off), dextents<int32_t, 2>(128, M), array<int32_t, 2>{1, 128});
    if constexpr (ALIGN_M) {
      tm_out_post_bwd_v4_body<true, M_VEC4, false, false, true>(
          tY.template slice<128, 16>(0, m_base + r_sg), tT.template slice<128, 16>(0, m_base + r_sg),
          d_pair_out_t, d_next_ln_t, d_proj4, pair_in_t,
          w_o, b_o, w_go, b_go, next_ln_s, feat_2d_w, mask_u8_t, k0, k1,
          center_ln_s, d_pair_in_t, d_y_or_dyt_t, d_tm_ln_t,
          p, t, m_base, tid, sg, lane, tg_f4, c_stats_tg, yt_raw_tg);
    } else {
      const int y_sg = min(m_base + r_sg, M - 1);
      tm_out_post_bwd_v4_body<false, M_VEC4, false, false, true>(
          tY.slice(0, y_sg), tT.slice(0, y_sg),
          d_pair_out_t, d_next_ln_t, d_proj4, pair_in_t,
          w_o, b_o, w_go, b_go, next_ln_s, feat_2d_w, mask_u8_t, k0, k1,
          center_ln_s, d_pair_in_t, d_y_or_dyt_t, d_tm_ln_t,
          p, t, m_base, tid, sg, lane, tg_f4, c_stats_tg, yt_raw_tg);
    }
  }
}

#define DEFINE_TMP_FWD_V4(AM, HAS_LN, WP4, SUFFIX) \
[[kernel]] void tm_out_post_fwd_v4_c128_##SUFFIX( \
    const device bf16* pair_in [[buffer(0)]], \
    const device bf16* y_ln [[buffer(1)]], \
    const device bf16* tm_ln [[buffer(2)]], \
    const device bf16* w_o [[buffer(3)]], \
    const device float* b_o [[buffer(4)]], \
    const device bf16* w_go [[buffer(5)]], \
    const device float* b_go [[buffer(6)]], \
    const device float* next_ln_s [[buffer(7)]], \
    const device float* next_ln_o [[buffer(8)]], \
    const device bf16* feat_2d_w [[buffer(9)]], \
    const device uchar* mask_u8 [[buffer(10)]], \
    const device uint* rng_keys [[buffer(11)]], \
    device bf16* pair_out [[buffer(12)]], \
    device bf16* next_ln_out [[buffer(13)]], \
    device bf16* proj4_out [[buffer(14)]], \
    constant TmPostFwdParams& p [[buffer(15)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bf16x4 pv_tg[32][32]; \
  tm_out_post_fwd_v4_c128_impl<AM, HAS_LN, WP4>( \
      pair_in, y_ln, tm_ln, w_o, b_o, w_go, b_go, next_ln_s, next_ln_o, \
      feat_2d_w, mask_u8, rng_keys, pair_out, next_ln_out, proj4_out, p, \
      tgid, sg, ushort(lane), pv_tg); \
}

#define DEFINE_TMP_FWD_YT_V4(AM, MV4, HS, SUFFIX) \
[[kernel]] void tm_out_post_fwd_v4_c128_##SUFFIX( \
    const device bf16* pair_in [[buffer(0)]], \
    const device bf16* yt [[buffer(1)]], \
    const device bf16* tm_ln [[buffer(2)]], \
    const device bf16* w_o [[buffer(3)]], \
    const device float* b_o [[buffer(4)]], \
    const device bf16* w_go [[buffer(5)]], \
    const device float* b_go [[buffer(6)]], \
    const device float* next_ln_s [[buffer(7)]], \
    const device float* next_ln_o [[buffer(8)]], \
    const device bf16* feat_2d_w [[buffer(9)]], \
    const device uchar* mask_u8 [[buffer(10)]], \
    const device uint* rng_keys [[buffer(11)]], \
    const device float* center_ln_s [[buffer(12)]], \
    const device float* center_ln_o [[buffer(13)]], \
    const device float* center_ln_stats [[buffer(14)]], \
    device bf16* pair_out [[buffer(15)]], \
    device bf16* next_ln_out [[buffer(16)]], \
    device bf16* proj4_out [[buffer(17)]], \
    constant TmPostFwdParams& p [[buffer(18)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bf16x4 pv_tg[32][32]; \
  tm_out_post_fwd_yt_v4_c128_impl<AM, MV4, HS>( \
      pair_in, yt, tm_ln, w_o, b_o, w_go, b_go, next_ln_s, next_ln_o, \
      feat_2d_w, mask_u8, rng_keys, center_ln_s, center_ln_o, center_ln_stats, \
      pair_out, next_ln_out, proj4_out, p, tgid, tid3.x, sg, ushort(lane), pv_tg); \
}

#define DEFINE_TMP_BWD_V4(AM, MV4, FYT, FDYT, HS, SUFFIX) \
[[kernel]] void tm_out_post_bwd_v4_c128_##SUFFIX( \
    const device bf16* d_pair_out [[buffer(0)]], \
    const device bf16* d_next_ln_out [[buffer(1)]], \
    const device bf16* d_proj4 [[buffer(2)]], \
    const device bf16* pair_in [[buffer(3)]], \
    const device bf16* y_or_yt [[buffer(4)]], \
    const device bf16* tm_ln [[buffer(5)]], \
    const device bf16* w_o [[buffer(6)]], \
    const device float* b_o [[buffer(7)]], \
    const device bf16* w_go [[buffer(8)]], \
    const device float* b_go [[buffer(9)]], \
    const device float* next_ln_s [[buffer(10)]], \
    const device bf16* feat_2d_w [[buffer(11)]], \
    const device uchar* mask_u8 [[buffer(12)]], \
    const device uint* rng_keys [[buffer(13)]], \
    const device float* center_ln_s [[buffer(14)]], \
    const device float* center_ln_o [[buffer(15)]], \
    const device float* center_ln_stats [[buffer(16)]], \
    device bf16* d_pair_in [[buffer(17)]], \
    device bf16* d_y_or_dyt [[buffer(18)]], \
    device bf16* d_tm_ln_from_gate [[buffer(19)]], \
    constant TmPostBwdParams& p [[buffer(20)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint3 tid3 [[thread_position_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float4 tg_f4[32][32]; \
  threadgroup float2 c_stats_tg[32]; \
  threadgroup bf16x4 yt_raw_tg[32][32]; \
  tm_out_post_bwd_v4_c128_impl<AM, MV4, FYT, FDYT, HS>( \
      d_pair_out, d_next_ln_out, d_proj4, pair_in, y_or_yt, tm_ln, \
      w_o, b_o, w_go, b_go, next_ln_s, feat_2d_w, mask_u8, rng_keys, \
      center_ln_s, center_ln_o, center_ln_stats, \
      d_pair_in, d_y_or_dyt, d_tm_ln_from_gate, p, \
      tgid, tid3.x, sg, ushort(lane), tg_f4, c_stats_tg, yt_raw_tg); \
}

DEFINE_TMP_FWD_V4(true,  false, false, am_noln)
DEFINE_TMP_FWD_V4(false, false, false, gn_noln)
DEFINE_TMP_FWD_V4(true,  true,  false, am_ln)
DEFINE_TMP_FWD_V4(false, true,  false, gn_ln)
DEFINE_TMP_FWD_V4(true,  true,  true,  am_ln_p4)
DEFINE_TMP_FWD_V4(false, true,  true,  gn_ln_p4)
DEFINE_TMP_FWD_V4(true,  false, true,  am_p4)
DEFINE_TMP_FWD_V4(false, false, true,  gn_p4)

DEFINE_TMP_FWD_YT_V4(true,  true,  true,  am_yt_st)
DEFINE_TMP_FWD_YT_V4(true,  true,  false, am_yt_inl)
DEFINE_TMP_FWD_YT_V4(false, true,  true,  v4_yt_st)
DEFINE_TMP_FWD_YT_V4(false, true,  false, v4_yt_inl)
DEFINE_TMP_FWD_YT_V4(false, false, true,  sc_yt_st)
DEFINE_TMP_FWD_YT_V4(false, false, false, sc_yt_inl)

DEFINE_TMP_BWD_V4(true,  true,  false, false, true,  am_yln)
DEFINE_TMP_BWD_V4(false, true,  false, false, true,  v4_yln)
DEFINE_TMP_BWD_V4(false, false, false, false, true,  sc_yln)
DEFINE_TMP_BWD_V4(true,  true,  true,  false, true,  am_yt_st)
DEFINE_TMP_BWD_V4(false, true,  true,  false, true,  v4_yt_st)
DEFINE_TMP_BWD_V4(false, false, true,  false, true,  sc_yt_st)
DEFINE_TMP_BWD_V4(true,  true,  true,  false, false, am_yt_inl)
DEFINE_TMP_BWD_V4(false, true,  true,  false, false, v4_yt_inl)
DEFINE_TMP_BWD_V4(false, false, true,  false, false, sc_yt_inl)
DEFINE_TMP_BWD_V4(true,  true,  true,  true,  false, am_dyt_inl)
DEFINE_TMP_BWD_V4(false, true,  true,  true,  false, v4_dyt_inl)
DEFINE_TMP_BWD_V4(false, false, true,  true,  false, sc_dyt_inl)

// Alignment-safe scalar copies (1B u8 / 2B u16 / 4B u32).
[[kernel]] void tmp_copy_u8(
    const device uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant ulong& count [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) {
  const ulong i = ulong(gid.x);
  if (i < count) dst[i] = src[i];
}
[[kernel]] void tmp_copy_u16(
    const device ushort* src [[buffer(0)]],
    device ushort* dst [[buffer(1)]],
    constant ulong& count [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) {
  const ulong i = ulong(gid.x);
  if (i < count) dst[i] = src[i];
}
[[kernel]] void tmp_copy_u32(
    const device uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    constant ulong& count [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) {
  const ulong i = ulong(gid.x);
  if (i < count) dst[i] = src[i];
}

struct TmpDropParams {
  int T;
  int N;
  int C;
  int rng_batched;
  float keep_rate;
  float inv_keep;
};

// Exact JAX 0.11.2 Threefry2x32-20 keep-scale generator for fallback path (C != 128 or opt-out).
[[kernel]] void tmp_threefry_keep_scale_f32(
    const device uint* rng_keys [[buffer(0)]],
    device float* out_scale     [[buffer(1)]],
    constant TmpDropParams& p   [[buffer(2)]],
    uint3 gid                   [[thread_position_in_grid]]) {
  const ulong total = ulong(p.T) * ulong(p.N) * ulong(p.C);
  const ulong idx = ulong(gid.x);
  if (idx >= total) return;
  const ulong nc = ulong(p.N) * ulong(p.C);
  const ulong t = idx / nc;
  const ulong ctr = idx - t * nc;
  const ulong rk = p.rng_batched ? (t * 2ul) : 0ul;
  const uint word = tmp_threefry2x32_20_xor(
      rng_keys[rk + 0ul], rng_keys[rk + 1ul],
      uint(ctr >> 32), uint(ctr));
  const float u = as_type<float>((word >> 9u) | 0x3f800000u) - 1.0f;
  out_scale[idx] = (u < p.keep_rate) ? p.inv_keep : 0.0f;
}
)MSL";
  return src;
}

MTL::ComputePipelineState* GetTmpPso(mx::Stream s, const std::string& name) {
  return GetOrCompileKernel(s, "metaljax_m4_trimul_post_v4",
                            GetTriMulOutPostMslSource(), name);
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
  mx::array tmp(a.shape(), a.dtype(), nullptr, {});
  tmp.set_data(mx::allocator::malloc(tmp.nbytes()));
  const uint64_t count = static_cast<uint64_t>(a.size());
  if (count > 0) {
    const char* kname = (item == 4) ? "tmp_copy_u32"
                                    : ((item == 2) ? "tmp_copy_u16" : "tmp_copy_u8");
    SetPso(enc, GetTmpPso(s, kname));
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

class TriMulOutPostFwdPrimitive : public ZeroCopyPrimitive {
 public:
  TriMulOutPostFwdPrimitive(mx::Stream s, TmPostFwdParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool copied = false;

    const bool need_ln = (p_.has_next_ln != 0 || p_.write_proj4 != 0);
    const bool do_drop = (p_.drop_rate > 0.0f && p_.drop_rate < 1.0f);

    mx::array pair_in = AlignInEncoder(enc, stream(), inputs[0], 16, temps, &copied);
    mx::array y_ln = AlignInEncoder(enc, stream(), inputs[1], 16, temps, &copied);
    mx::array tm_ln = AlignInEncoder(enc, stream(), inputs[2], 16, temps, &copied);
    mx::array w_o = AlignInEncoder(enc, stream(), inputs[3], 16, temps, &copied);
    mx::array b_o = AlignInEncoder(enc, stream(), inputs[4], 16, temps, &copied);
    mx::array w_go = AlignInEncoder(enc, stream(), inputs[5], 16, temps, &copied);
    mx::array b_go = AlignInEncoder(enc, stream(), inputs[6], 16, temps, &copied);
    mx::array ln_s = need_ln ? AlignInEncoder(enc, stream(), inputs[7], 16, temps, &copied) : inputs[7];
    mx::array ln_o = need_ln ? AlignInEncoder(enc, stream(), inputs[8], 16, temps, &copied) : inputs[8];
    mx::array feat_w = p_.write_proj4 ? AlignInEncoder(enc, stream(), inputs[9], 16, temps, &copied) : inputs[9];
    mx::array mask_u8 = (do_drop && p_.use_precomputed_mask)
                            ? AlignInEncoder(enc, stream(), inputs[10], 4, temps, &copied)
                            : inputs[10];
    mx::array rng_k = (do_drop && !p_.use_precomputed_mask)
                          ? AlignInEncoder(enc, stream(), inputs[11], 4, temps, &copied)
                          : inputs[11];
    mx::array c_ln_s = p_.fuse_yt_transpose ? AlignInEncoder(enc, stream(), inputs[12], 16, temps, &copied) : inputs[12];
    mx::array c_ln_o = p_.fuse_yt_transpose ? AlignInEncoder(enc, stream(), inputs[13], 16, temps, &copied) : inputs[13];
    mx::array c_ln_st = (p_.fuse_yt_transpose && p_.has_center_stats)
                            ? AlignInEncoder(enc, stream(), inputs[14], 8, temps, &copied)
                            : inputs[14];
    if (copied) enc.barrier();

    mx::array dummy_proj4 = outputs[0];
    mx::array dummy_ln = outputs[0];
    size_t out_idx = 1;
    mx::array& next_ln_out = p_.has_next_ln ? outputs[out_idx++] : dummy_ln;
    mx::array& proj4_out = p_.write_proj4 ? outputs[out_idx++] : dummy_proj4;
    mx::array proj4_scratch = p_.write_proj4 ? proj4_out : AllocTemp({4}, mx::bfloat16);
    mx::array ln_scratch = p_.has_next_ln ? next_ln_out : AllocTemp({4}, mx::bfloat16);

    // Stage 1 proof-or-kill: V3 (rp=false) beats V4-8SG on fwd_yt_inl (8-10%);
    // V4-8SG + yt_raw_tg wins massively on FusedDYt backward (-21.8% to -23.6%).
    const bool use_v3 = UsePostV3();
    const unsigned long tg_threads = 256ul;
    const std::string pfx = use_v3 ? "tm_out_post_fwd_v3_c128_"
                                   : "tm_out_post_fwd_c128_";
    if (p_.fuse_yt_transpose) {
      const bool am = ((p_.M & 31) == 0);
      const bool mv4 = ((p_.M & 3) == 0);
      const std::string kname =
          pfx +
          (am ? "am_yt_" : (mv4 ? "v4_yt_" : "sc_yt_")) +
          (p_.has_center_stats ? "st" : "inl");
      SetPso(enc, GetTmpPso(stream(), kname));
      enc.set_input_array(pair_in, 0);
      enc.set_input_array(y_ln, 1);
      enc.set_input_array(tm_ln, 2);
      enc.set_input_array(w_o, 3);
      enc.set_input_array(b_o, 4);
      enc.set_input_array(w_go, 5);
      enc.set_input_array(b_go, 6);
      enc.set_input_array(ln_s, 7);
      enc.set_input_array(ln_o, 8);
      enc.set_input_array(feat_w, 9);
      enc.set_input_array(mask_u8, 10);
      enc.set_input_array(rng_k, 11);
      enc.set_input_array(c_ln_s, 12);
      enc.set_input_array(c_ln_o, 13);
      enc.set_input_array(c_ln_st, 14);
      enc.set_output_array(outputs[0], 15);
      enc.set_output_array(p_.has_next_ln ? next_ln_out : ln_scratch, 16);
      enc.set_output_array(p_.write_proj4 ? proj4_out : proj4_scratch, 17);
      SetBytes(enc, &p_, sizeof(p_), 18);
      const unsigned long gy = static_cast<unsigned long>((p_.M + 31) / 32);
      DispatchThreadgroups(enc, 1, gy, static_cast<unsigned long>(p_.T), tg_threads, 1, 1);
    } else {
      const bool am = ((p_.M & 31) == 0);
      std::string kname = pfx;
      kname += am ? "am_" : "gn_";
      if (p_.has_next_ln && p_.write_proj4) {
        kname += "ln_p4";
      } else if (p_.has_next_ln) {
        kname += "ln";
      } else if (p_.write_proj4) {
        kname += "p4";
      } else {
        kname += "noln";
      }

      SetPso(enc, GetTmpPso(stream(), kname));
      enc.set_input_array(pair_in, 0);
      enc.set_input_array(y_ln, 1);
      enc.set_input_array(tm_ln, 2);
      enc.set_input_array(w_o, 3);
      enc.set_input_array(b_o, 4);
      enc.set_input_array(w_go, 5);
      enc.set_input_array(b_go, 6);
      enc.set_input_array(ln_s, 7);
      enc.set_input_array(ln_o, 8);
      enc.set_input_array(feat_w, 9);
      enc.set_input_array(mask_u8, 10);
      enc.set_input_array(rng_k, 11);
      enc.set_output_array(outputs[0], 12);
      enc.set_output_array(p_.has_next_ln ? next_ln_out : ln_scratch, 13);
      enc.set_output_array(p_.write_proj4 ? proj4_out : proj4_scratch, 14);
      SetBytes(enc, &p_, sizeof(p_), 15);
      const unsigned long gy = static_cast<unsigned long>((p_.M + 31) / 32);
      DispatchThreadgroups(enc, 1, gy, static_cast<unsigned long>(p_.T), tg_threads, 1, 1);
    }

    if (!p_.has_next_ln) temps.push_back(std::move(ln_scratch));
    if (!p_.write_proj4) temps.push_back(std::move(proj4_scratch));
    if (!temps.empty()) RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TriMulV2OutPostFwd"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const TriMulOutPostFwdPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  TmPostFwdParams p_;
};

class TriMulOutPostBwdPrimitive : public ZeroCopyPrimitive {
 public:
  TriMulOutPostBwdPrimitive(mx::Stream s, TmPostBwdParams p, bool fuse_dyt = false)
      : ZeroCopyPrimitive(s), p_(p), fuse_dyt_(fuse_dyt) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool copied = false;

    const bool do_drop = (p_.drop_rate > 0.0f && p_.drop_rate < 1.0f);
    const bool need_ln_s = (p_.has_d_next_ln != 0 || p_.has_proj4 != 0);

    mx::array d_pair_out = AlignInEncoder(enc, stream(), inputs[0], 16, temps, &copied);
    mx::array d_next_ln = p_.has_d_next_ln ? AlignInEncoder(enc, stream(), inputs[1], 16, temps, &copied) : inputs[1];
    mx::array d_proj4 = p_.has_proj4 ? AlignInEncoder(enc, stream(), inputs[2], 16, temps, &copied) : inputs[2];
    mx::array pair_in = AlignInEncoder(enc, stream(), inputs[3], 16, temps, &copied);
    mx::array y_or_yt = AlignInEncoder(enc, stream(), inputs[4], 16, temps, &copied);
    mx::array tm_ln = AlignInEncoder(enc, stream(), inputs[5], 16, temps, &copied);
    mx::array w_o = AlignInEncoder(enc, stream(), inputs[6], 16, temps, &copied);
    mx::array b_o = AlignInEncoder(enc, stream(), inputs[7], 16, temps, &copied);
    mx::array w_go = AlignInEncoder(enc, stream(), inputs[8], 16, temps, &copied);
    mx::array b_go = AlignInEncoder(enc, stream(), inputs[9], 16, temps, &copied);
    mx::array next_ln_s = need_ln_s ? AlignInEncoder(enc, stream(), inputs[10], 16, temps, &copied) : inputs[10];
    mx::array feat_w = p_.has_proj4 ? AlignInEncoder(enc, stream(), inputs[11], 16, temps, &copied) : inputs[11];
    mx::array mask_u8 = (do_drop && p_.use_precomputed_mask)
                            ? AlignInEncoder(enc, stream(), inputs[12], 4, temps, &copied)
                            : inputs[12];
    mx::array rng_k = (do_drop && !p_.use_precomputed_mask)
                          ? AlignInEncoder(enc, stream(), inputs[13], 4, temps, &copied)
                          : inputs[13];
    mx::array c_ln_s = p_.fuse_yt_transpose ? AlignInEncoder(enc, stream(), inputs[14], 16, temps, &copied) : inputs[14];
    mx::array c_ln_o = p_.fuse_yt_transpose ? AlignInEncoder(enc, stream(), inputs[15], 16, temps, &copied) : inputs[15];
    mx::array c_ln_st = (p_.fuse_yt_transpose && p_.has_center_stats && !fuse_dyt_)
                            ? AlignInEncoder(enc, stream(), inputs[16], 8, temps, &copied)
                            : inputs[16];
    if (copied) enc.barrier();

    const bool am = ((p_.M & 31) == 0);
    const bool mv4 = ((p_.M & 3) == 0);
    // Stage 1 proof-or-kill:
    // - FusedDYt -> V4-8SG + yt_raw_tg (-21.8% / -23.6% / -23.4% vs fbc16).
    // - zero-stats yt_inl -> V3 (rp=false).
    // - standalone bwd_yln / bwd_yt_st -> V2 (rp=false, 4-12% faster than V4-8SG).
    const bool use_v4 = UsePostV4() && fuse_dyt_;
    const bool use_v3 =
        UsePostV3() && (fuse_dyt_ || (p_.fuse_yt_transpose && !p_.has_center_stats));
    std::string kname;
    if (use_v4) {
      kname = "tm_out_post_bwd_v4_c128_";
      kname += am ? "am_" : (mv4 ? "v4_" : "sc_");
      if (fuse_dyt_) {
        kname += "dyt_inl";
      } else if (p_.fuse_yt_transpose) {
        kname += p_.has_center_stats ? "yt_st" : "yt_inl";
      } else {
        kname += "yln";
      }
    } else if (use_v3) {
      kname = "tm_out_post_bwd_v3_c128_";
      kname += am ? "am_" : (mv4 ? "v4_" : "sc_");
      if (fuse_dyt_) {
        kname += "dyt_inl";
      } else if (p_.fuse_yt_transpose) {
        kname += p_.has_center_stats ? "yt_st" : "yt_inl";
      } else {
        kname += "yln";
      }
    } else {
      kname = "tm_out_post_bwd_c128_";
      kname += am ? "am_" : (mv4 ? "v4_" : "sc_");
      kname += p_.fuse_yt_transpose ? "yt" : "yln";
    }

    SetPso(enc, GetTmpPso(stream(), kname));
    enc.set_input_array(d_pair_out, 0);
    enc.set_input_array(d_next_ln, 1);
    enc.set_input_array(d_proj4, 2);
    enc.set_input_array(pair_in, 3);
    enc.set_input_array(y_or_yt, 4);
    enc.set_input_array(tm_ln, 5);
    enc.set_input_array(w_o, 6);
    enc.set_input_array(b_o, 7);
    enc.set_input_array(w_go, 8);
    enc.set_input_array(b_go, 9);
    enc.set_input_array(next_ln_s, 10);
    enc.set_input_array(feat_w, 11);
    enc.set_input_array(mask_u8, 12);
    enc.set_input_array(rng_k, 13);
    enc.set_input_array(c_ln_s, 14);
    enc.set_input_array(c_ln_o, 15);
    enc.set_input_array(c_ln_st, 16);
    enc.set_output_array(outputs[0], 17);
    enc.set_output_array(outputs[1], 18);
    enc.set_output_array(outputs[2], 19);
    SetBytes(enc, &p_, sizeof(p_), 20);

    const unsigned long gy = static_cast<unsigned long>((p_.M + 31) / 32);
    const unsigned long tg_threads = 256ul;
    DispatchThreadgroups(enc, 1, gy, static_cast<unsigned long>(p_.T), tg_threads, 1, 1);

    if (!temps.empty()) RegisterTemps(enc, temps);
  }

  const char* name() const override {
    return fuse_dyt_ ? "TriMulV2OutPostBwdFusedDYt" : "TriMulV2OutPostBwd";
  }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const TriMulOutPostBwdPrimitive*>(&other);
    return o && fuse_dyt_ == o->fuse_dyt_ && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  TmPostBwdParams p_;
  bool fuse_dyt_;
};

class ThreefryKeepScalePrimitive : public ZeroCopyPrimitive {
 public:
  ThreefryKeepScalePrimitive(mx::Stream s, TmpDropParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool copied = false;
    mx::array rk = AlignInEncoder(enc, stream(), inputs[0], 4, temps, &copied);
    if (copied) enc.barrier();
    SetPso(enc, GetTmpPso(stream(), "tmp_threefry_keep_scale_f32"));
    enc.set_input_array(rk, 0);
    enc.set_output_array(outputs[0], 1);
    SetBytes(enc, &p_, sizeof(p_), 2);
    const unsigned long total =
        static_cast<unsigned long>(p_.T) * static_cast<unsigned long>(p_.N) *
        static_cast<unsigned long>(p_.C);
    Dispatch1D(enc, total, 256);
    if (!temps.empty()) RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TriMulOutPostThreefryKeepScale"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const ThreefryKeepScalePrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  TmpDropParams p_;
};

// Portable MLX fallback (used if C != 128 or METALJAX_TRIMUL_OUT_POST=0).
mx::array BuildKeepScaleFallback(int T, int N, int C, bool use_precomputed_mask,
                                 const mx::array& mask_or_key, float drop_rate) {
  const float keep_rate = 1.0f - drop_rate;
  const float inv_keep = 1.0f / RoundF32ToBf16Float(keep_rate);
  if (drop_rate >= 1.0f) return mx::zeros({T, 1, N, C}, mx::float32);
  if (use_precomputed_mask) {
    mx::array m = AsContigU8(mask_or_key);
    const bool m_batched = (m.size() == static_cast<size_t>(T) * N * C && T > 1);
    mx::array m4 = mx::reshape(m, {m_batched ? T : 1, 1, N, C});
    return mx::where(mx::greater(m4, mx::array(uint8_t{0}, mx::uint8)),
                     mx::array(inv_keep, mx::float32),
                     mx::array(0.0f, mx::float32));
  }
  mx::array rk = AsContigU32(mask_or_key);
  const bool rk_batched = (rk.size() == static_cast<size_t>(T) * 2 && T > 1);
  TmpDropParams dp{T, N, C, rk_batched ? 1 : 0, keep_rate, inv_keep};
  return mx::array::make_arrays(
      {{T, 1, N, C}}, {mx::float32},
      std::make_shared<ThreefryKeepScalePrimitive>(
          mx::default_stream(mx::Device::gpu), dp),
      {rk})[0];
}

bool ValidateMaskOrKey(const mx::array& mk, int T, int N, int C,
                       bool use_precomputed_mask, bool* is_batched,
                       const char* who) {
  if (use_precomputed_mask) {
    const size_t nc = static_cast<size_t>(N) * static_cast<size_t>(C);
    if (mk.size() == nc) {
      *is_batched = false;
      return true;
    }
    if (mk.size() == static_cast<size_t>(T) * nc) {
      *is_batched = (T > 1);
      return true;
    }
    throw std::invalid_argument(
        std::string(who) + ": precomputed uint8 keep mask size mismatch");
  }
  if (mk.size() == 2) {
    *is_batched = false;
    return true;
  }
  if (mk.size() == static_cast<size_t>(T) * 2) {
    *is_batched = (T > 1);
    return true;
  }
  throw std::invalid_argument(
      std::string(who) + ": rng key must have [2] or [T, 2] uint32 elements");
}

}  // namespace

bool TriMulOutPostAvailable() { return Metal4NaxAvailable(); }

std::vector<mlx::core::array> TriMulV2OutPostForward(
    const std::vector<mlx::core::array>& inputs,
    bool has_next_ln,
    bool write_proj4,
    bool use_precomputed_mask,
    float drop_rate,
    float eps) {
  const size_t base_n = 9 + (write_proj4 ? 1 : 0);
  if (inputs.size() < base_n) {
    throw std::invalid_argument("TriMulV2OutPostForward: too few inputs");
  }
  mx::array pair_in = AsContigBf16(inputs[0]);
  mx::array y_ln = AsContigBf16(inputs[1]);
  mx::array tm_ln = AsContigBf16(inputs[2]);
  mx::array w_o = AsContigBf16(inputs[3]);
  mx::array b_o = AsContigF32(inputs[4]);
  mx::array w_go = AsContigBf16(inputs[5]);
  mx::array b_go = AsContigF32(inputs[6]);
  const bool need_ln = (has_next_ln || write_proj4);
  mx::array next_ln_s = need_ln ? AsContigF32(inputs[7]) : b_o;
  mx::array next_ln_o = need_ln ? AsContigF32(inputs[8]) : b_o;
  mx::array feat_2d_w = write_proj4 ? AsContigBf16(inputs[9]) : b_o;

  const bool batched_4d = (pair_in.ndim() == 4);
  if (!batched_4d && pair_in.ndim() != 3) {
    throw std::invalid_argument(
        "TriMulV2OutPostForward: pair_in must be 3D [N,N,C] or 4D [T,N,N,C]");
  }
  const int T = batched_4d ? pair_in.shape(0) : 1;
  const int N = batched_4d ? pair_in.shape(1) : pair_in.shape(0);
  const int C = batched_4d ? pair_in.shape(3) : pair_in.shape(2);
  if (pair_in.shape(batched_4d ? 2 : 1) != N || y_ln.shape() != pair_in.shape() ||
      tm_ln.shape() != pair_in.shape()) {
    throw std::invalid_argument("TriMulV2OutPostForward: pair_in/y_ln/tm_ln shape mismatch");
  }
  if (w_o.ndim() != 2 || w_o.shape(0) != C || w_o.shape(1) != C ||
      w_go.ndim() != 2 || w_go.shape(0) != C || w_go.shape(1) != C) {
    throw std::invalid_argument("TriMulV2OutPostForward: w_o/w_go must be [C, C]");
  }
  if (b_o.size() != static_cast<size_t>(C) || b_go.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("TriMulV2OutPostForward: b_o/b_go must have C elements");
  }
  if (need_ln && (next_ln_s.size() != static_cast<size_t>(C) ||
                  next_ln_o.size() != static_cast<size_t>(C))) {
    throw std::invalid_argument("TriMulV2OutPostForward: next_ln_s/o must have C elements");
  }
  if (write_proj4 && (feat_2d_w.ndim() != 2 || feat_2d_w.shape(0) != C || feat_2d_w.shape(1) != 4)) {
    throw std::invalid_argument("TriMulV2OutPostForward: feat_2d_w must be [C, 4]");
  }

  const int M = N * N;
  mx::Shape ps = batched_4d ? mx::Shape{T, N, N, C} : mx::Shape{N, N, C};
  mx::Shape p4s = batched_4d ? mx::Shape{T, 4, N, N} : mx::Shape{4, N, N};
  if (T == 0 || M == 0) {
    std::vector<mx::array> outs;
    outs.push_back(mx::zeros(ps, mx::bfloat16));
    if (has_next_ln) outs.push_back(mx::zeros(ps, mx::bfloat16));
    if (write_proj4) outs.push_back(mx::zeros(p4s, mx::bfloat16));
    return outs;
  }

  const bool do_drop = (drop_rate > 0.0f && drop_rate < 1.0f);
  bool mask_batched = false;
  bool rng_batched = false;
  mx::array mask_u8 = b_o;
  mx::array rng_key = b_o;
  if (do_drop) {
    if (inputs.size() <= base_n) {
      throw std::invalid_argument(
          "TriMulV2OutPostForward: missing mask_u8_or_rng_key for drop_rate > 0");
    }
    if (use_precomputed_mask) {
      mask_u8 = AsContigU8(inputs[base_n]);
      ValidateMaskOrKey(mask_u8, T, N, C, true, &mask_batched, "TriMulV2OutPostForward");
    } else {
      rng_key = AsContigU32(inputs[base_n]);
      ValidateMaskOrKey(rng_key, T, N, C, false, &rng_batched, "TriMulV2OutPostForward");
    }
  }

  const bool nax_ok = UseTriMulOutPost() && (C == 128);
  if (!nax_ok) {
    mx::array out_pre = mx::reshape(
        mx::matmul(mx::reshape(y_ln, {T * M, C}), w_o), {T, N, N, C});
    mx::array gate_pre = mx::reshape(
        mx::matmul(mx::reshape(tm_ln, {T * M, C}), w_go), {T, N, N, C});
    mx::array o = mx::add(mx::astype(out_pre, mx::float32), mx::reshape(b_o, {1, 1, 1, C}));
    mx::array g = mx::sigmoid(
        mx::add(mx::astype(gate_pre, mx::float32), mx::reshape(b_go, {1, 1, 1, C})));
    mx::array x = mx::astype(mx::multiply(o, g), mx::bfloat16);
    if (drop_rate > 0.0f) {
      mx::array sc = BuildKeepScaleFallback(
          T, N, C, use_precomputed_mask,
          use_precomputed_mask ? mask_u8 : rng_key, drop_rate);
      x = mx::astype(mx::multiply(mx::astype(x, mx::float32), sc), mx::bfloat16);
    }
    mx::array pair_out = mx::reshape(
        mx::astype(mx::add(mx::astype(mx::reshape(pair_in, {T, N, N, C}), mx::float32),
                           mx::astype(x, mx::float32)),
                   mx::bfloat16),
        ps);
    std::vector<mx::array> outs;
    outs.push_back(pair_out);
    if (need_ln) {
      mx::array lnv = HaikuLayerNormForward(
          {pair_out, next_ln_s, next_ln_o, mx::array({eps}, mx::float32)})[0];
      if (has_next_ln) outs.push_back(lnv);
      if (write_proj4) {
        mx::array p4 = mx::matmul(mx::reshape(lnv, {T * M, C}), feat_2d_w);
        p4 = mx::transpose(mx::reshape(p4, {T, M, 4}), {0, 2, 1});
        outs.push_back(mx::reshape(mx::astype(p4, mx::bfloat16), p4s));
      }
    }
    return outs;
  }

  TmPostFwdParams p{};
  p.T = T;
  p.N = N;
  p.M = M;
  p.has_next_ln = has_next_ln ? 1 : 0;
  p.write_proj4 = write_proj4 ? 1 : 0;
  p.use_precomputed_mask = use_precomputed_mask ? 1 : 0;
  p.mask_batched = mask_batched ? 1 : 0;
  p.rng_batched = rng_batched ? 1 : 0;
  p.drop_rate = drop_rate;
  p.keep_rate = 1.0f - drop_rate;
  p.inv_keep = (drop_rate > 0.0f && drop_rate < 1.0f)
                   ? (1.0f / RoundF32ToBf16Float(1.0f - drop_rate))
                   : (drop_rate >= 1.0f ? 0.0f : 1.0f);
  p.eps = eps;

  std::vector<mx::Shape> out_shapes = {ps};
  std::vector<mx::Dtype> out_dtypes = {mx::bfloat16};
  if (has_next_ln) {
    out_shapes.push_back(ps);
    out_dtypes.push_back(mx::bfloat16);
  }
  if (write_proj4) {
    out_shapes.push_back(p4s);
    out_dtypes.push_back(mx::bfloat16);
  }

  return mx::array::make_arrays(
      std::move(out_shapes), std::move(out_dtypes),
      std::make_shared<TriMulOutPostFwdPrimitive>(
          mx::default_stream(mx::Device::gpu), p),
      {pair_in, y_ln, tm_ln, w_o, b_o, w_go, b_go, next_ln_s, next_ln_o,
       feat_2d_w, mask_u8, rng_key, b_o, b_o, b_o});
}

std::vector<mlx::core::array> TriMulV2OutPostBackward(
    const std::vector<mlx::core::array>& inputs,
    bool incoming,
    bool fuse_yt_transpose,
    bool use_precomputed_mask,
    float drop_rate,
    float eps) {
  (void)incoming;  // Both outgoing & incoming share [T*C, N, N] Yt and bcast=2 j-dropout layouts.
  const size_t need = fuse_yt_transpose ? 17 : 14;
  if (inputs.size() < need) {
    throw std::invalid_argument("TriMulV2OutPostBackward: too few inputs");
  }
  mx::array d_pair_out = AsContigBf16(inputs[0]);
  const bool has_d_next_ln = (inputs[1].size() > 0);
  const bool has_proj4 = (inputs[2].size() > 0 && inputs[12].size() > 0);
  mx::array pair_in = AsContigBf16(inputs[3]);
  mx::array y_or_yt = AsContigBf16(inputs[4]);
  mx::array tm_ln = AsContigBf16(inputs[5]);
  mx::array w_o = AsContigBf16(inputs[6]);
  mx::array b_o = AsContigF32(inputs[7]);
  mx::array w_go = AsContigBf16(inputs[8]);
  mx::array b_go = AsContigF32(inputs[9]);
  mx::array d_next_ln_out = has_d_next_ln ? AsContigBf16(inputs[1]) : b_o;
  mx::array d_proj4 = has_proj4 ? AsContigBf16(inputs[2]) : b_o;
  const bool need_ln_s = (has_d_next_ln || has_proj4);
  mx::array next_ln_s = need_ln_s ? AsContigF32(inputs[10]) : b_o;
  // inputs[11] is next_ln_o (unused by LN backward dx).
  mx::array feat_2d_w = has_proj4 ? AsContigBf16(inputs[12]) : b_o;

  const bool batched_4d = (pair_in.ndim() == 4);
  if (!batched_4d && pair_in.ndim() != 3) {
    throw std::invalid_argument(
        "TriMulV2OutPostBackward: pair_in must be 3D [N,N,C] or 4D [T,N,N,C]");
  }
  const int T = batched_4d ? pair_in.shape(0) : 1;
  const int N = batched_4d ? pair_in.shape(1) : pair_in.shape(0);
  const int C = batched_4d ? pair_in.shape(3) : pair_in.shape(2);
  const int M = N * N;
  mx::Shape ps = batched_4d ? mx::Shape{T, N, N, C} : mx::Shape{N, N, C};

  if (pair_in.shape(batched_4d ? 2 : 1) != N || d_pair_out.shape() != pair_in.shape() ||
      tm_ln.shape() != pair_in.shape()) {
    throw std::invalid_argument(
        "TriMulV2OutPostBackward: pair_in/d_pair_out/tm_ln shape mismatch");
  }
  if (has_d_next_ln && d_next_ln_out.shape() != pair_in.shape()) {
    throw std::invalid_argument("TriMulV2OutPostBackward: d_next_ln_out shape mismatch");
  }
  if (has_proj4) {
    if (d_proj4.size() != static_cast<size_t>(T) * 4 * static_cast<size_t>(M)) {
      throw std::invalid_argument("TriMulV2OutPostBackward: d_proj4 size mismatch");
    }
    if (feat_2d_w.ndim() != 2 || feat_2d_w.shape(0) != C || feat_2d_w.shape(1) != 4) {
      throw std::invalid_argument("TriMulV2OutPostBackward: feat_2d_w must be [C, 4]");
    }
  }
  if (w_o.ndim() != 2 || w_o.shape(0) != C || w_o.shape(1) != C ||
      w_go.ndim() != 2 || w_go.shape(0) != C || w_go.shape(1) != C) {
    throw std::invalid_argument("TriMulV2OutPostBackward: w_o/w_go must be [C, C]");
  }
  if (b_o.size() != static_cast<size_t>(C) || b_go.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("TriMulV2OutPostBackward: b_o/b_go must have C elements");
  }
  if (need_ln_s && next_ln_s.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("TriMulV2OutPostBackward: next_ln_s must have C elements");
  }

  mx::array c_ln_s = b_o;
  mx::array c_ln_o = b_o;
  mx::array c_ln_st = b_o;
  bool has_center_stats = false;
  if (fuse_yt_transpose) {
    if (y_or_yt.size() != static_cast<size_t>(T) * static_cast<size_t>(C) * static_cast<size_t>(M)) {
      throw std::invalid_argument("TriMulV2OutPostBackward: Yt size mismatch");
    }
    c_ln_s = AsContigF32(inputs[14]);
    c_ln_o = AsContigF32(inputs[15]);
    has_center_stats = (inputs[16].size() > 0);
    c_ln_st = has_center_stats ? AsContigF32(inputs[16]) : b_o;
    if (c_ln_s.size() != static_cast<size_t>(C) || c_ln_o.size() != static_cast<size_t>(C) ||
        (has_center_stats && c_ln_st.size() != static_cast<size_t>(T) * static_cast<size_t>(M) * 2)) {
      throw std::invalid_argument("TriMulV2OutPostBackward: center LN stats/params mismatch");
    }
  } else if (y_or_yt.shape() != pair_in.shape()) {
    throw std::invalid_argument("TriMulV2OutPostBackward: y_ln shape mismatch");
  }

  if (T == 0 || M == 0) {
    return {mx::zeros(ps, mx::bfloat16),
            mx::zeros(ps, mx::bfloat16),
            mx::zeros(ps, mx::bfloat16)};
  }

  const bool do_drop = (drop_rate > 0.0f && drop_rate < 1.0f);
  bool mask_batched = false;
  bool rng_batched = false;
  mx::array mask_u8 = b_o;
  mx::array rng_key = b_o;
  if (do_drop) {
    if (inputs[13].size() == 0) {
      throw std::invalid_argument(
          "TriMulV2OutPostBackward: missing mask_u8_or_rng_key for drop_rate > 0");
    }
    if (use_precomputed_mask) {
      mask_u8 = AsContigU8(inputs[13]);
      ValidateMaskOrKey(mask_u8, T, N, C, true, &mask_batched, "TriMulV2OutPostBackward");
    } else {
      rng_key = AsContigU32(inputs[13]);
      ValidateMaskOrKey(rng_key, T, N, C, false, &rng_batched, "TriMulV2OutPostBackward");
    }
  }

  const bool nax_ok = UseTriMulOutPost() && (C == 128) &&
                      (has_center_stats || !fuse_yt_transpose || UsePostV3());
  if (!nax_ok) {
    mx::array y_ln = y_or_yt;
    if (fuse_yt_transpose) {
      mx::array yt_3d = mx::transpose(mx::reshape(y_or_yt, {T, C, M}), {0, 2, 1});
      mx::array yt_f = mx::astype(yt_3d, mx::float32);
      mx::array mean = has_center_stats
                           ? mx::slice(mx::reshape(c_ln_st, {T, M, 2}), {0, 0, 0}, {T, M, 1})
                           : mx::mean(yt_f, -1, /*keepdims=*/true);
      mx::array d = mx::subtract(yt_f, mean);
      mx::array rstd = has_center_stats
                           ? mx::slice(mx::reshape(c_ln_st, {T, M, 2}), {0, 0, 1}, {T, M, 2})
                           : mx::rsqrt(mx::add(mx::mean(mx::multiply(d, d), -1, /*keepdims=*/true),
                                               mx::array(eps, mx::float32)));
      mx::array y_f = mx::add(
          mx::multiply(mx::multiply(d, rstd), mx::reshape(c_ln_s, {1, 1, C})),
          mx::reshape(c_ln_o, {1, 1, C}));
      y_ln = mx::reshape(mx::astype(y_f, mx::bfloat16), ps);
    }
    mx::array out_pre = mx::reshape(
        mx::matmul(mx::reshape(y_ln, {T * M, C}), w_o), {T, N, N, C});
    mx::array gate_pre = mx::reshape(
        mx::matmul(mx::reshape(tm_ln, {T * M, C}), w_go), {T, N, N, C});
    mx::array o = mx::add(mx::astype(out_pre, mx::float32), mx::reshape(b_o, {1, 1, 1, C}));
    mx::array g = mx::sigmoid(
        mx::add(mx::astype(gate_pre, mx::float32), mx::reshape(b_go, {1, 1, 1, C})));
    mx::array x = mx::astype(mx::multiply(o, g), mx::bfloat16);
    mx::array ds = mx::ones({1, 1, 1, 1}, mx::float32);
    if (drop_rate > 0.0f) {
      ds = BuildKeepScaleFallback(
          T, N, C, use_precomputed_mask,
          use_precomputed_mask ? mask_u8 : rng_key, drop_rate);
      x = mx::astype(mx::multiply(mx::astype(x, mx::float32), ds), mx::bfloat16);
    }
    mx::array pv = mx::astype(
        mx::add(mx::astype(mx::reshape(pair_in, {T, N, N, C}), mx::float32),
                mx::astype(x, mx::float32)),
        mx::bfloat16);
    mx::array d_pv = mx::astype(mx::reshape(d_pair_out, {T, N, N, C}), mx::float32);
    if (has_d_next_ln || has_proj4) {
      mx::array d_ln_tot = has_d_next_ln
                               ? mx::astype(mx::reshape(d_next_ln_out, {T, N, N, C}), mx::float32)
                               : mx::zeros({T, N, N, C}, mx::float32);
      if (has_proj4) {
        mx::array db = mx::reshape(
            mx::transpose(mx::reshape(mx::astype(d_proj4, mx::float32), {T, 4, M}),
                          {0, 2, 1}),
            {T * M, 4});
        mx::array dp4 = mx::matmul(
            db, mx::transpose(mx::astype(feat_2d_w, mx::float32), {1, 0}));
        d_ln_tot = mx::add(d_ln_tot, mx::reshape(dp4, {T, N, N, C}));
      }
      mx::array pv_f = mx::astype(pv, mx::float32);
      mx::array mean = mx::mean(pv_f, -1, /*keepdims=*/true);
      mx::array d = mx::subtract(pv_f, mean);
      mx::array var = mx::mean(mx::multiply(d, d), -1, /*keepdims=*/true);
      mx::array rstd = mx::rsqrt(mx::add(var, mx::array(eps, mx::float32)));
      mx::array xhat = mx::multiply(d, rstd);
      mx::array gs = mx::multiply(d_ln_tot, mx::reshape(next_ln_s, {1, 1, 1, C}));
      mx::array c1 = mx::mean(gs, -1, /*keepdims=*/true);
      mx::array c2 = mx::mean(mx::multiply(gs, xhat), -1, /*keepdims=*/true);
      mx::array dx = mx::multiply(rstd, mx::subtract(mx::subtract(gs, c1), mx::multiply(xhat, c2)));
      d_pv = mx::add(d_pv, dx);
    }
    mx::array d_pair_in = mx::reshape(mx::astype(d_pv, mx::bfloat16), ps);
    mx::array dh = mx::multiply(d_pv, ds);
    mx::array d_o = mx::multiply(dh, g);
    mx::array d_g = mx::multiply(mx::multiply(d_o, o), mx::subtract(mx::array(1.0f, mx::float32), g));
    mx::array d_y_ln = mx::reshape(
        mx::matmul(mx::reshape(mx::astype(d_o, mx::bfloat16), {T * M, C}),
                   mx::transpose(w_o, {1, 0})),
        ps);
    mx::array d_tm_ln = mx::reshape(
        mx::matmul(mx::reshape(mx::astype(d_g, mx::bfloat16), {T * M, C}),
                   mx::transpose(w_go, {1, 0})),
        ps);
    return {d_pair_in, mx::astype(d_y_ln, mx::bfloat16), mx::astype(d_tm_ln, mx::bfloat16)};
  }

  TmPostBwdParams p{};
  p.T = T;
  p.N = N;
  p.M = M;
  p.fuse_yt_transpose = fuse_yt_transpose ? 1 : 0;
  p.has_d_next_ln = has_d_next_ln ? 1 : 0;
  p.has_proj4 = has_proj4 ? 1 : 0;
  p.use_precomputed_mask = use_precomputed_mask ? 1 : 0;
  p.mask_batched = mask_batched ? 1 : 0;
  p.rng_batched = rng_batched ? 1 : 0;
  p.has_center_stats = has_center_stats ? 1 : 0;
  p.drop_rate = drop_rate;
  p.keep_rate = 1.0f - drop_rate;
  p.inv_keep = (drop_rate > 0.0f && drop_rate < 1.0f)
                   ? (1.0f / RoundF32ToBf16Float(1.0f - drop_rate))
                   : (drop_rate >= 1.0f ? 0.0f : 1.0f);
  p.eps = eps;

  return mx::array::make_arrays(
      {ps, ps, ps}, {mx::bfloat16, mx::bfloat16, mx::bfloat16},
      std::make_shared<TriMulOutPostBwdPrimitive>(
          mx::default_stream(mx::Device::gpu), p),
      {d_pair_out, d_next_ln_out, d_proj4, pair_in, y_or_yt, tm_ln,
       w_o, b_o, w_go, b_go, next_ln_s, feat_2d_w, mask_u8, rng_key,
       c_ln_s, c_ln_o, c_ln_st});
}

// Lit true via Wave M5-1 1-pass inline-stats path: callers pass
// TriMulV2ForwardV3(..., nosave=true, skip_y_ln=true) (suppresses
// tm_v2_yt_ln_stats_c128 and emits empty {0} ln_stats) directly into
// TriMulV2OutPostForwardEx(..., fuse_yt_transpose=true).
bool TriMulOutPostFuseYtFwdAvailable() { return Metal4NaxAvailable(); }

std::vector<mlx::core::array> TriMulV2OutPostForwardEx(
    const std::vector<mlx::core::array>& inputs,
    bool has_next_ln,
    bool write_proj4,
    bool use_precomputed_mask,
    bool fuse_yt_transpose,
    float drop_rate,
    float eps) {
  if (!fuse_yt_transpose) {
    return TriMulV2OutPostForward(inputs, has_next_ln, write_proj4,
                                  use_precomputed_mask, drop_rate, eps);
  }
  const size_t base_n = 9 + (write_proj4 ? 1 : 0);
  if (inputs.size() < base_n + 4) {
    throw std::invalid_argument(
        "TriMulV2OutPostForwardEx: too few inputs for fuse_yt_transpose=true");
  }
  mx::array pair_in = AsContigBf16(inputs[0]);
  mx::array yt = AsContigBf16(inputs[1]);
  mx::array tm_ln = AsContigBf16(inputs[2]);
  mx::array w_o = AsContigBf16(inputs[3]);
  mx::array b_o = AsContigF32(inputs[4]);
  mx::array w_go = AsContigBf16(inputs[5]);
  mx::array b_go = AsContigF32(inputs[6]);
  const bool need_ln = (has_next_ln || write_proj4);
  mx::array next_ln_s = need_ln ? AsContigF32(inputs[7]) : b_o;
  mx::array next_ln_o = need_ln ? AsContigF32(inputs[8]) : b_o;
  mx::array feat_2d_w = write_proj4 ? AsContigBf16(inputs[9]) : b_o;
  mx::array c_ln_s = AsContigF32(inputs[base_n + 1]);
  mx::array c_ln_o = AsContigF32(inputs[base_n + 2]);
  const bool has_center_stats = (inputs[base_n + 3].size() > 0);
  mx::array c_ln_st = has_center_stats ? AsContigF32(inputs[base_n + 3]) : b_o;

  const bool batched_4d = (pair_in.ndim() == 4);
  if (!batched_4d && pair_in.ndim() != 3) {
    throw std::invalid_argument(
        "TriMulV2OutPostForwardEx: pair_in must be 3D [N,N,C] or 4D [T,N,N,C]");
  }
  const int T = batched_4d ? pair_in.shape(0) : 1;
  const int N = batched_4d ? pair_in.shape(1) : pair_in.shape(0);
  const int C = batched_4d ? pair_in.shape(3) : pair_in.shape(2);
  const int M = N * N;
  mx::Shape ps = batched_4d ? mx::Shape{T, N, N, C} : mx::Shape{N, N, C};
  mx::Shape p4s = batched_4d ? mx::Shape{T, 4, N, N} : mx::Shape{4, N, N};
  if (pair_in.shape(batched_4d ? 2 : 1) != N || tm_ln.shape() != pair_in.shape()) {
    throw std::invalid_argument("TriMulV2OutPostForwardEx: pair_in/tm_ln shape mismatch");
  }
  if (yt.size() != static_cast<size_t>(T) * static_cast<size_t>(C) * static_cast<size_t>(M)) {
    throw std::invalid_argument("TriMulV2OutPostForwardEx: Yt size mismatch");
  }
  if (w_o.ndim() != 2 || w_o.shape(0) != C || w_o.shape(1) != C ||
      w_go.ndim() != 2 || w_go.shape(0) != C || w_go.shape(1) != C) {
    throw std::invalid_argument("TriMulV2OutPostForwardEx: w_o/w_go must be [C, C]");
  }
  if (b_o.size() != static_cast<size_t>(C) || b_go.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("TriMulV2OutPostForwardEx: b_o/b_go must have C elements");
  }
  if (need_ln && (next_ln_s.size() != static_cast<size_t>(C) ||
                  next_ln_o.size() != static_cast<size_t>(C))) {
    throw std::invalid_argument("TriMulV2OutPostForwardEx: next_ln_s/o must have C elements");
  }
  if (write_proj4 && (feat_2d_w.ndim() != 2 || feat_2d_w.shape(0) != C || feat_2d_w.shape(1) != 4)) {
    throw std::invalid_argument("TriMulV2OutPostForwardEx: feat_2d_w must be [C, 4]");
  }
  if (c_ln_s.size() != static_cast<size_t>(C) || c_ln_o.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("TriMulV2OutPostForwardEx: center LN params must have C elements");
  }
  if (has_center_stats &&
      c_ln_st.size() != static_cast<size_t>(T) * static_cast<size_t>(M) * 2) {
    throw std::invalid_argument("TriMulV2OutPostForwardEx: center LN stats size mismatch");
  }
  if (T == 0 || M == 0) {
    std::vector<mx::array> outs;
    outs.push_back(mx::zeros(ps, mx::bfloat16));
    if (has_next_ln) outs.push_back(mx::zeros(ps, mx::bfloat16));
    if (write_proj4) outs.push_back(mx::zeros(p4s, mx::bfloat16));
    return outs;
  }

  const bool do_drop = (drop_rate > 0.0f && drop_rate < 1.0f);
  bool mask_batched = false;
  bool rng_batched = false;
  mx::array mask_u8 = b_o;
  mx::array rng_key = b_o;
  if (do_drop) {
    if (inputs[base_n].size() == 0) {
      throw std::invalid_argument(
          "TriMulV2OutPostForwardEx: missing mask_u8_or_rng_key for drop_rate > 0");
    }
    if (use_precomputed_mask) {
      mask_u8 = AsContigU8(inputs[base_n]);
      ValidateMaskOrKey(mask_u8, T, N, C, true, &mask_batched, "TriMulV2OutPostForwardEx");
    } else {
      rng_key = AsContigU32(inputs[base_n]);
      ValidateMaskOrKey(rng_key, T, N, C, false, &rng_batched, "TriMulV2OutPostForwardEx");
    }
  }

  const bool nax_ok = UseTriMulOutPost() && (C == 128);
  if (!nax_ok) {
    mx::array yt_3d = mx::transpose(mx::reshape(yt, {T, C, M}), {0, 2, 1});
    mx::array y_f = mx::astype(yt_3d, mx::float32);
    mx::array mean = has_center_stats
                         ? mx::slice(mx::reshape(c_ln_st, {T, M, 2}), {0, 0, 0}, {T, M, 1})
                         : mx::mean(y_f, -1, /*keepdims=*/true);
    mx::array d = mx::subtract(y_f, mean);
    mx::array rstd = has_center_stats
                         ? mx::slice(mx::reshape(c_ln_st, {T, M, 2}), {0, 0, 1}, {T, M, 2})
                         : mx::rsqrt(mx::add(mx::mean(mx::multiply(d, d), -1, /*keepdims=*/true),
                                             mx::array(eps, mx::float32)));
    mx::array y_ln = mx::reshape(
        mx::astype(mx::add(mx::multiply(mx::multiply(d, rstd),
                                        mx::reshape(c_ln_s, {1, 1, C})),
                           mx::reshape(c_ln_o, {1, 1, C})),
                   mx::bfloat16),
        ps);
    std::vector<mx::array> fwd_ins = {pair_in, y_ln, tm_ln, w_o, b_o, w_go, b_go, next_ln_s, next_ln_o};
    if (write_proj4) fwd_ins.push_back(feat_2d_w);
    if (do_drop) fwd_ins.push_back(use_precomputed_mask ? mask_u8 : rng_key);
    return TriMulV2OutPostForward(fwd_ins, has_next_ln, write_proj4,
                                  use_precomputed_mask, drop_rate, eps);
  }

  TmPostFwdParams p{};
  p.T = T;
  p.N = N;
  p.M = M;
  p.has_next_ln = has_next_ln ? 1 : 0;
  p.write_proj4 = write_proj4 ? 1 : 0;
  p.use_precomputed_mask = use_precomputed_mask ? 1 : 0;
  p.mask_batched = mask_batched ? 1 : 0;
  p.rng_batched = rng_batched ? 1 : 0;
  p.fuse_yt_transpose = 1;
  p.has_center_stats = has_center_stats ? 1 : 0;
  p.drop_rate = drop_rate;
  p.keep_rate = 1.0f - drop_rate;
  p.inv_keep = (drop_rate > 0.0f && drop_rate < 1.0f)
                   ? (1.0f / RoundF32ToBf16Float(1.0f - drop_rate))
                   : (drop_rate >= 1.0f ? 0.0f : 1.0f);
  p.eps = eps;

  std::vector<mx::Shape> out_shapes = {ps};
  std::vector<mx::Dtype> out_dtypes = {mx::bfloat16};
  if (has_next_ln) {
    out_shapes.push_back(ps);
    out_dtypes.push_back(mx::bfloat16);
  }
  if (write_proj4) {
    out_shapes.push_back(p4s);
    out_dtypes.push_back(mx::bfloat16);
  }

  return mx::array::make_arrays(
      std::move(out_shapes), std::move(out_dtypes),
      std::make_shared<TriMulOutPostFwdPrimitive>(
          mx::default_stream(mx::Device::gpu), p),
      {pair_in, yt, tm_ln, w_o, b_o, w_go, b_go, next_ln_s, next_ln_o,
       feat_2d_w, mask_u8, rng_key, c_ln_s, c_ln_o, c_ln_st});
}

TriMulV2OutPostBwdResult RunTriMulV2OutPostBackwardFusedDYt(
    const std::vector<mlx::core::array>& inputs,
    bool incoming,
    bool use_precomputed_mask,
    float drop_rate,
    float eps) {
  (void)incoming;
  if (inputs.size() < 16) {
    throw std::invalid_argument("RunTriMulV2OutPostBackwardFusedDYt: expected 16 or 17 inputs");
  }
  mx::array d_pair_out = AsContigBf16(inputs[0]);
  const bool has_d_next_ln = (inputs[1].size() > 0);
  const bool has_proj4 = (inputs[2].size() > 0 && inputs[12].size() > 0);
  mx::array pair_in = AsContigBf16(inputs[3]);
  mx::array yt = AsContigBf16(inputs[4]);
  mx::array tm_ln = AsContigBf16(inputs[5]);
  mx::array w_o = AsContigBf16(inputs[6]);
  mx::array b_o = AsContigF32(inputs[7]);
  mx::array w_go = AsContigBf16(inputs[8]);
  mx::array b_go = AsContigF32(inputs[9]);
  mx::array d_next_ln_out = has_d_next_ln ? AsContigBf16(inputs[1]) : b_o;
  mx::array d_proj4 = has_proj4 ? AsContigBf16(inputs[2]) : b_o;
  const bool need_ln_s = (has_d_next_ln || has_proj4);
  mx::array next_ln_s = need_ln_s ? AsContigF32(inputs[10]) : b_o;
  mx::array feat_2d_w = has_proj4 ? AsContigBf16(inputs[12]) : b_o;
  mx::array c_ln_s = AsContigF32(inputs[14]);
  mx::array c_ln_o = AsContigF32(inputs[15]);
  mx::array c_ln_st = b_o;  // Always computed inline in Phase 0 (zero-stats Yt, 0-ULP vs tm_v2_yt_ln_stats).

  const bool batched_4d = (pair_in.ndim() == 4);
  if (!batched_4d && pair_in.ndim() != 3) {
    throw std::invalid_argument(
        "RunTriMulV2OutPostBackwardFusedDYt: pair_in must be 3D [N,N,C] or 4D [T,N,N,C]");
  }
  const int T = batched_4d ? pair_in.shape(0) : 1;
  const int N = batched_4d ? pair_in.shape(1) : pair_in.shape(0);
  const int C = batched_4d ? pair_in.shape(3) : pair_in.shape(2);
  const int M = N * N;
  mx::Shape ps = batched_4d ? mx::Shape{T, N, N, C} : mx::Shape{N, N, C};
  mx::Shape dyt_shape = {T * C, N, N};

  if (pair_in.shape(batched_4d ? 2 : 1) != N || d_pair_out.shape() != pair_in.shape() ||
      tm_ln.shape() != pair_in.shape()) {
    throw std::invalid_argument(
        "RunTriMulV2OutPostBackwardFusedDYt: pair_in/d_pair_out/tm_ln shape mismatch");
  }
  if (yt.size() != static_cast<size_t>(T) * static_cast<size_t>(C) * static_cast<size_t>(M)) {
    throw std::invalid_argument("RunTriMulV2OutPostBackwardFusedDYt: Yt size mismatch");
  }
  if (has_d_next_ln && d_next_ln_out.shape() != pair_in.shape()) {
    throw std::invalid_argument("RunTriMulV2OutPostBackwardFusedDYt: d_next_ln_out shape mismatch");
  }
  if (has_proj4) {
    if (d_proj4.size() != static_cast<size_t>(T) * 4 * static_cast<size_t>(M)) {
      throw std::invalid_argument("RunTriMulV2OutPostBackwardFusedDYt: d_proj4 size mismatch");
    }
    if (feat_2d_w.ndim() != 2 || feat_2d_w.shape(0) != C || feat_2d_w.shape(1) != 4) {
      throw std::invalid_argument("RunTriMulV2OutPostBackwardFusedDYt: feat_2d_w must be [C, 4]");
    }
  }
  if (w_o.ndim() != 2 || w_o.shape(0) != C || w_o.shape(1) != C ||
      w_go.ndim() != 2 || w_go.shape(0) != C || w_go.shape(1) != C) {
    throw std::invalid_argument("RunTriMulV2OutPostBackwardFusedDYt: w_o/w_go must be [C, C]");
  }
  if (b_o.size() != static_cast<size_t>(C) || b_go.size() != static_cast<size_t>(C) ||
      c_ln_s.size() != static_cast<size_t>(C) || c_ln_o.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("RunTriMulV2OutPostBackwardFusedDYt: bias/LN param size mismatch");
  }
  if (need_ln_s && next_ln_s.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("RunTriMulV2OutPostBackwardFusedDYt: next_ln_s must have C elements");
  }
  if (T == 0 || M == 0) {
    return {mx::zeros(ps, mx::bfloat16),
            mx::zeros(dyt_shape, mx::bfloat16),
            mx::zeros(ps, mx::bfloat16)};
  }

  const bool do_drop = (drop_rate > 0.0f && drop_rate < 1.0f);
  bool mask_batched = false;
  bool rng_batched = false;
  mx::array mask_u8 = b_o;
  mx::array rng_key = b_o;
  if (do_drop) {
    if (inputs[13].size() == 0) {
      throw std::invalid_argument(
          "RunTriMulV2OutPostBackwardFusedDYt: missing mask_u8_or_rng_key for drop_rate > 0");
    }
    if (use_precomputed_mask) {
      mask_u8 = AsContigU8(inputs[13]);
      ValidateMaskOrKey(mask_u8, T, N, C, true, &mask_batched,
                        "RunTriMulV2OutPostBackwardFusedDYt");
    } else {
      rng_key = AsContigU32(inputs[13]);
      ValidateMaskOrKey(rng_key, T, N, C, false, &rng_batched,
                        "RunTriMulV2OutPostBackwardFusedDYt");
    }
  }

  const bool nax_ok = UseTriMulOutPost() && UsePostV3() && (C == 128);
  if (!nax_ok) {
    std::vector<mx::array> fwd_ins(inputs.begin(), inputs.begin() + 16);
    fwd_ins.push_back(mx::zeros({0}, mx::float32));
    auto res = TriMulV2OutPostBackward(
        fwd_ins, incoming, /*fuse_yt_transpose=*/true, use_precomputed_mask, drop_rate, eps);
    mx::array yt_3d = mx::transpose(mx::reshape(mx::astype(yt, mx::float32), {T, C, M}), {0, 2, 1});
    mx::array mean = mx::mean(yt_3d, -1, /*keepdims=*/true);
    mx::array d = mx::subtract(yt_3d, mean);
    mx::array rstd = mx::rsqrt(mx::add(mx::mean(mx::multiply(d, d), -1, /*keepdims=*/true),
                                       mx::array(eps, mx::float32)));
    mx::array xhat = mx::multiply(d, rstd);
    mx::array gs = mx::multiply(mx::reshape(mx::astype(res[1], mx::float32), {T, M, C}),
                                mx::reshape(c_ln_s, {1, 1, C}));
    mx::array c1 = mx::mean(gs, -1, /*keepdims=*/true);
    mx::array c2 = mx::mean(mx::multiply(gs, xhat), -1, /*keepdims=*/true);
    mx::array dx = mx::multiply(rstd, mx::subtract(mx::subtract(gs, c1), mx::multiply(xhat, c2)));
    mx::array d_yt = mx::reshape(mx::transpose(mx::astype(dx, mx::bfloat16), {0, 2, 1}), dyt_shape);
    return {res[0], d_yt, res[2]};
  }

  TmPostBwdParams p{};
  p.T = T;
  p.N = N;
  p.M = M;
  p.fuse_yt_transpose = 1;
  p.has_d_next_ln = has_d_next_ln ? 1 : 0;
  p.has_proj4 = has_proj4 ? 1 : 0;
  p.use_precomputed_mask = use_precomputed_mask ? 1 : 0;
  p.mask_batched = mask_batched ? 1 : 0;
  p.rng_batched = rng_batched ? 1 : 0;
  p.has_center_stats = 0;
  p.drop_rate = drop_rate;
  p.keep_rate = 1.0f - drop_rate;
  p.inv_keep = (drop_rate > 0.0f && drop_rate < 1.0f)
                   ? (1.0f / RoundF32ToBf16Float(1.0f - drop_rate))
                   : (drop_rate >= 1.0f ? 0.0f : 1.0f);
  p.eps = eps;

  auto outs = mx::array::make_arrays(
      {ps, dyt_shape, ps}, {mx::bfloat16, mx::bfloat16, mx::bfloat16},
      std::make_shared<TriMulOutPostBwdPrimitive>(
          mx::default_stream(mx::Device::gpu), p, /*fuse_dyt=*/true),
      {d_pair_out, d_next_ln_out, d_proj4, pair_in, yt, tm_ln,
       w_o, b_o, w_go, b_go, next_ln_s, feat_2d_w, mask_u8, rng_key,
       c_ln_s, c_ln_o, c_ln_st});
  return {outs[0], outs[1], outs[2]};
}

}  // namespace metaljax

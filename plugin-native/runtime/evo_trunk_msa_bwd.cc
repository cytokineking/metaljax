#include "evo_trunk_metal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "evo_post_op.h"
#include "evo_trunk_tape.h"
#include "flash_tri_attn.h"
#include "haiku_ln.h"
#include "m4_hooks.h"
#include "m6_hooks.h"
#include "mlx/mlx.h"
#include "mlx_metal_encoder.h"
#include "pair_transition.h"

namespace metaljax {
namespace {

namespace mx = mlx::core;

bool UseMsaS2Fused() {
  const char* s = std::getenv("METALJAX_MSA_S2_FUSED");
  return (!s || std::strcmp(s, "0") != 0) && Metal4NaxAvailable();
}

bool UseMsaRowS4Fused() {
  const char* s = std::getenv("METALJAX_MSA_ROW_S4_FUSED");
  return (s && std::strcmp(s, "1") == 0) && Metal4NaxAvailable();
}

inline bool EnvDefaultOnM11(const char* name) {
  const char* s = std::getenv(name);
  return !s || std::strcmp(s, "0") != 0;
}

inline bool UseM11MsaOpmMasterBwd() {
  return Metal4NaxAvailable() && EnvDefaultOnM11("METALJAX_M11_MSA_OPM");
}

inline bool UseM11OpmBwd() {
  return UseM11MsaOpmMasterBwd() && EnvDefaultOnM11("METALJAX_M11_OPM_BWD");
}

inline int M11OpmBwdSplits(int /*N*/) {
  if (const char* s = std::getenv("METALJAX_M11_OPM_BWD_SPLITS")) {
    int v = std::atoi(s);
    if (v >= 1 && v <= 32) return v;
  }
  return 8;
}

inline mx::array SliceBf16(const mx::array& slab, int64_t blk_base, int64_t off,
                           mx::Shape shape) {
  int64_t count = 1;
  for (auto d : shape) count *= d;
  return mx::reshape(
      mx::slice(slab, {static_cast<mx::ShapeElem>(blk_base + off)},
                {static_cast<mx::ShapeElem>(blk_base + off + count)}),
      std::move(shape));
}

inline mx::array SliceF32(const mx::array& slab, int64_t blk_base, int64_t off,
                          mx::Shape shape) {
  int64_t count = 1;
  for (auto d : shape) count *= d;
  return mx::reshape(
      mx::slice(slab, {static_cast<mx::ShapeElem>(blk_base + off)},
                {static_cast<mx::ShapeElem>(blk_base + off + count)}),
      std::move(shape));
}

inline mx::array Flatten1DContig(const mx::array& a, mx::Dtype dt) {
  mx::array c = (a.dtype() == dt) ? mx::contiguous(a)
                                  : mx::contiguous(mx::astype(a, dt));
  return mx::reshape(c, {static_cast<mx::ShapeElem>(c.size())});
}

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

inline mx::array MakeEpsArr(const EvoTrunkBlockContext& ctx) {
  if (ctx.eps_arr.has_value()) {
    return mx::reshape(AsContigF32(*ctx.eps_arr), {1});
  }
  return mx::reshape(mx::array(ctx.eps, mx::float32), {1});
}

inline int NormalizeMaskBatch(const mx::array& mask, int T, int R, int C,
                              const char* who, mx::array* out_3d) {
  if (mask.ndim() == 2) {
    if (mask.shape(0) != R || mask.shape(1) != C) {
      throw std::invalid_argument(std::string(who) + ": 2D mask shape mismatch");
    }
    *out_3d = mx::reshape(mask, {1, R, C});
    return 1;
  }
  if (mask.ndim() == 3) {
    if ((mask.shape(0) != 1 && mask.shape(0) != T) || mask.shape(1) != R ||
        mask.shape(2) != C) {
      throw std::invalid_argument(std::string(who) + ": 3D mask shape mismatch");
    }
    *out_3d = mask;
    return mask.shape(0);
  }
  throw std::invalid_argument(std::string(who) + ": mask must be 2D or 3D");
}

inline std::pair<mx::array, mx::array> BuildSafeMaskBias(
    const mx::array& mask_f32, int Tm, int B, int N) {
  mx::array m3 = mx::reshape(mask_f32, {Tm, B, N});
  mx::array valid = mx::greater(m3, mx::array(0.5f, mx::float32));
  mx::array raw_bias = mx::multiply(
      mx::array(1.0e9f, mx::float32),
      mx::subtract(m3, mx::array(1.0f, mx::float32)));
  mx::array has_valid = mx::any(valid, /*axis=*/-1, /*keepdims=*/true);
  mx::array col_idx = mx::reshape(mx::arange(N, mx::int32), {1, 1, N});
  mx::array fallback = mx::where(
      mx::equal(col_idx, mx::array(0, mx::int32)),
      mx::array(0.0f, mx::float32), mx::array(-1.0e9f, mx::float32));
  mx::array safe_bias = mx::where(has_valid, raw_bias, fallback);
  return {mx::reshape(mx::astype(safe_bias, mx::bfloat16), {Tm, B, 1, 1, N}),
          mx::reshape(mx::astype(has_valid, mx::bfloat16), {Tm, B})};
}

inline std::pair<mx::array, bool> PrepareRngBlock(
    const EvoTrunkBlockContext& ctx) {
  if (!ctx.rng_b.has_value()) {
    return {mx::zeros({20}, mx::uint32), false};
  }
  mx::array r = Flatten1DContig(*ctx.rng_b, mx::uint32);
  const size_t n = r.size();
  const size_t need_batched = static_cast<size_t>(ctx.T) * 20u;
  if (ctx.T > 1 && n >= need_batched && ctx.rng_b->ndim() >= 3 &&
      ctx.rng_b->shape(0) == ctx.T) {
    return {r, true};
  }
  if (n < 20u) {
    throw std::invalid_argument("EvoTrunkBlockContext.rng_b too small");
  }
  return {r, false};
}

// ============================================================================
// MSL kernels for MSA backward (Row drop, Col1/Col2 gate/collapse, OPM post)
// ============================================================================

const std::string kMsaBwdMslSrc = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

using bf16 = bfloat;
using bf16x4 = vec<bf16, 4>;

inline float4 bf4_to_f4(bf16x4 v) {
  return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}
inline bf16x4 f4_to_bf4(float4 v) {
  return bf16x4(bf16(v[0]), bf16(v[1]), bf16(v[2]), bf16(v[3]));
}
inline float4 round_bf4(float4 v) {
  return bf4_to_f4(f4_to_bf4(v));
}

inline uint rotl32(uint x, uint d) {
  return (x << d) | (x >> (32u - d));
}
inline void tf_round(thread uint& x0, thread uint& x1, uint rot) {
  x0 += x1;
  x1 = rotl32(x1, rot) ^ x0;
}
inline uint threefry2x32_20_xor(uint k0, uint k1, uint c_hi, uint c_lo) {
  const uint ks2 = k0 ^ k1 ^ 0x1BD11BDAu;
  uint a = c_hi + k0;
  uint b = c_lo + k1;

  tf_round(a, b, 13u); tf_round(a, b, 15u); tf_round(a, b, 26u); tf_round(a, b, 6u);
  a += k1; b += ks2 + 1u;
  tf_round(a, b, 17u); tf_round(a, b, 29u); tf_round(a, b, 16u); tf_round(a, b, 24u);
  a += ks2; b += k0 + 2u;
  tf_round(a, b, 13u); tf_round(a, b, 15u); tf_round(a, b, 26u); tf_round(a, b, 6u);
  a += k0; b += k1 + 3u;
  tf_round(a, b, 17u); tf_round(a, b, 29u); tf_round(a, b, 16u); tf_round(a, b, 24u);
  a += k1; b += ks2 + 4u;
  tf_round(a, b, 13u); tf_round(a, b, 15u); tf_round(a, b, 26u); tf_round(a, b, 6u);
  a += ks2; b += k0 + 5u;

  return a ^ b;
}

inline float drop_scale_1(uint k0, uint k1, ulong ctr, float keep_rate, float inv_keep) {
  const uint word = threefry2x32_20_xor(k0, k1, uint(ctr >> 32), uint(ctr));
  const float u = as_type<float>((word >> 9u) | 0x3f800000u) - 1.0f;
  return (u < keep_rate) ? inv_keep : 0.0f;
}
inline float4 drop_scale_4(uint k0, uint k1, ulong ctr_base, float keep_rate, float inv_keep) {
  return float4(
      drop_scale_1(k0, k1, ctr_base + 0ul, keep_rate, inv_keep),
      drop_scale_1(k0, k1, ctr_base + 1ul, keep_rate, inv_keep),
      drop_scale_1(k0, k1, ctr_base + 2ul, keep_rate, inv_keep),
      drop_scale_1(k0, k1, ctr_base + 3ul, keep_rate, inv_keep));
}

inline float sigmoid_f32(float z) {
  if (z >= 0.0f) return 1.0f / (1.0f + metal::precise::exp(-z));
  float e = metal::precise::exp(z);
  return e / (1.0f + e);
}
inline float4 sigmoid_f4(float4 z) {
  return float4(sigmoid_f32(z[0]), sigmoid_f32(z[1]),
                sigmoid_f32(z[2]), sigmoid_f32(z[3]));
}

kernel void trunk_msa_bwd_copy_bytes(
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

// ---------------------------------------------------------------------------
// 1. MsaDropResAddBwd (bcast_mode=2, row_valid[s])
// ---------------------------------------------------------------------------
struct MsaDropBwdParams {
  int32_t T;
  int32_t S;
  int32_t N;
  int32_t mask_batched;
  float drop_rate;
  int32_t use_mask_u8;
  uint64_t rng_slot_idx;
  uint64_t rng_t_stride;
};

kernel void trunk_msa_drop_res_add_bwd(
    const device bf16* d_msa     [[buffer(0)]],
    const device bf16* row_valid [[buffer(1)]],
    const device uint* rng_keys  [[buffer(2)]],
    device bf16* d_out_pre       [[buffer(3)]],
    constant MsaDropBwdParams& p [[buffer(4)]],
    uint tid                     [[thread_position_in_grid]]) {
  const uint Cw = 64u;
  const ulong total = ulong(p.T) * ulong(p.S) * ulong(p.N) * ulong(Cw);
  if (ulong(tid) >= total) return;
  const uint cw = tid % Cw;
  const ulong row = ulong(tid) / ulong(Cw);
  const ulong sn_stride = ulong(p.S) * ulong(p.N);
  const ulong t = row / sn_stride;
  const ulong sn = row - t * sn_stride;
  const ulong s = sn / ulong(p.N);
  const ulong j = sn - s * ulong(p.N);
  const uint col = cw << 2u;
  const ulong off = row * 256ul + ulong(col);

  const ulong t_rv = p.mask_batched ? t : 0ul;
  const float rv = float(row_valid[t_rv * ulong(p.S) + s]);
  float4 dx = bf4_to_f4(*(const device bf16x4*)(d_msa + off)) * rv;
  if (p.drop_rate >= 1.0f) {
    dx = float4(0.0f);
  } else if (p.drop_rate > 0.0f) {
    const float keep_rate = 1.0f - p.drop_rate;
    const float inv_keep = 1.0f / float(bf16(keep_rate));
    if (p.use_mask_u8) {
      const ulong moff = (t * ulong(p.N) + ulong(j)) * 256ul + ulong(col);
      const uchar4 m = *(const device uchar4*)(((const device uchar*)rng_keys) + moff);
      dx *= float4(m[0] ? inv_keep : 0.0f, m[1] ? inv_keep : 0.0f,
                   m[2] ? inv_keep : 0.0f, m[3] ? inv_keep : 0.0f);
    } else {
      const ulong kp = t * p.rng_t_stride + p.rng_slot_idx;
      const uint k0 = rng_keys[kp * 2ul + 0ul];
      const uint k1 = rng_keys[kp * 2ul + 1ul];
      const ulong ctr_base = j * 256ul + ulong(col);
      dx *= drop_scale_4(k0, k1, ctr_base, keep_rate, inv_keep);
    }
  }
  *(device bf16x4*)(d_out_pre + off) = f4_to_bf4(dx);
}

// ---------------------------------------------------------------------------
// 2. MsaCol1GateBwd (S=1 exact)
// ---------------------------------------------------------------------------
struct MsaColBwdParams {
  int32_t T;
  int32_t N;
  int32_t mask_batched;
  int32_t _pad;
  uint64_t off_gb;
};

kernel void trunk_msa_col1_gate_bwd(
    const device bf16* d_out     [[buffer(0)]],
    const device bf16* qkvg      [[buffer(1)]],
    const device bf16* bf16_slab [[buffer(2)]],
    device bf16* d_qkvg          [[buffer(3)]],
    constant MsaColBwdParams& p  [[buffer(4)]],
    uint tid                     [[thread_position_in_grid]]) {
  const uint Cw = 64u;
  const ulong total = ulong(p.T) * ulong(p.N) * ulong(Cw);
  if (ulong(tid) >= total) return;
  const uint cw = tid % Cw;
  const ulong tn = ulong(tid) / ulong(Cw);
  const uint col = cw << 2u;
  const ulong base = tn * 1024ul + ulong(col);

  const float4 do_v = bf4_to_f4(*(const device bf16x4*)(d_out + tn * 256ul + ulong(col)));
  const float4 v = bf4_to_f4(*(const device bf16x4*)(qkvg + base + 512ul));
  const float4 g = bf4_to_f4(*(const device bf16x4*)(qkvg + base + 768ul));
  const float4 gb = bf4_to_f4(*(const device bf16x4*)(bf16_slab + p.off_gb + ulong(col)));
  const float4 sig = sigmoid_f4(g + gb);
  const float4 dv = do_v * sig;
  const float4 dg = dv * v * (1.0f - sig);

  const bf16x4 z4 = bf16x4(bf16(0.0f));
  *(device bf16x4*)(d_qkvg + base + 0ul) = z4;
  *(device bf16x4*)(d_qkvg + base + 256ul) = z4;
  *(device bf16x4*)(d_qkvg + base + 512ul) = f4_to_bf4(dv);
  *(device bf16x4*)(d_qkvg + base + 768ul) = f4_to_bf4(dg);
}

// ---------------------------------------------------------------------------
// 2b. MsaCol1GateBwdVg (S=1 fused: only writes [T,N,512] d_vg, halves matmul)
// ---------------------------------------------------------------------------
kernel void trunk_msa_col1_gate_bwd_vg(
    const device bf16* d_out     [[buffer(0)]],
    const device bf16* qkvg      [[buffer(1)]],
    const device bf16* bf16_slab [[buffer(2)]],
    device bf16* d_vg            [[buffer(3)]],
    constant MsaColBwdParams& p  [[buffer(4)]],
    uint tid                     [[thread_position_in_grid]]) {
  const uint Cw = 64u;
  const ulong total = ulong(p.T) * ulong(p.N) * ulong(Cw);
  if (ulong(tid) >= total) return;
  const uint cw = tid % Cw;
  const ulong tn = ulong(tid) / ulong(Cw);
  const uint col = cw << 2u;
  const ulong base = tn * 1024ul + ulong(col);

  const float4 do_v = bf4_to_f4(*(const device bf16x4*)(d_out + tn * 256ul + ulong(col)));
  const float4 v = bf4_to_f4(*(const device bf16x4*)(qkvg + base + 512ul));
  const float4 g = bf4_to_f4(*(const device bf16x4*)(qkvg + base + 768ul));
  const float4 gb = bf4_to_f4(*(const device bf16x4*)(bf16_slab + p.off_gb + ulong(col)));
  const float4 sig = sigmoid_f4(g + gb);
  const float4 dv = do_v * sig;
  const float4 dg = dv * v * (1.0f - sig);

  *(device bf16x4*)(d_vg + tn * 512ul + ulong(col)) = f4_to_bf4(dv);
  *(device bf16x4*)(d_vg + tn * 512ul + 256ul + ulong(col)) = f4_to_bf4(dg);
}

// ---------------------------------------------------------------------------
// 2c. MsaCol2MaskedResLnBwd (fuses keep_cond, sanitize, LN stats+bwd, add d_msa)
// ---------------------------------------------------------------------------
struct MsaCol2LnBwdParams {
  int32_t T;
  int32_t N;
  int32_t mask_batched;
  float eps;
};

kernel void trunk_msa_col2_masked_res_ln_bwd(
    const device bf16* d_msa          [[buffer(0)]],
    const device bf16* d_ln_mc        [[buffer(1)]],
    const device bf16* msa_after_row  [[buffer(2)]],
    const device bf16* msa_mask       [[buffer(3)]],
    const device float* qln_s         [[buffer(4)]],
    device bf16* d_msa_out            [[buffer(5)]],
    constant MsaCol2LnBwdParams& p    [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  const ulong N = ulong(p.N);
  const ulong row = ulong(tgid.x) * 8ul + ulong(sg_id);
  const ulong rows_per_t = 2ul * N;
  if (row >= rows_per_t) return;
  const ulong t = ulong(tgid.y);
  const ulong s = row / N;
  const ulong n = row - s * N;
  const ulong t_m = p.mask_batched ? t : 0ul;
  const bool valid = float(msa_mask[(t_m * 2ul + s) * N + n]) > 0.5f;

  const uint col = lane * 4u;
  const ulong off = (t * rows_per_t + row) * 256ul + ulong(col);
  const bf16x4 x_raw_bf0 = *(const device bf16x4*)(msa_after_row + off);
  const bf16x4 x_raw_bf1 = *(const device bf16x4*)(msa_after_row + off + 128ul);
  const float4 x_raw0 = bf4_to_f4(x_raw_bf0);
  const float4 x_raw1 = bf4_to_f4(x_raw_bf1);

  const bool4 keep0 = bool4(
      valid || isfinite(x_raw0[0]), valid || isfinite(x_raw0[1]),
      valid || isfinite(x_raw0[2]), valid || isfinite(x_raw0[3]));
  const bool4 keep1 = bool4(
      valid || isfinite(x_raw1[0]), valid || isfinite(x_raw1[1]),
      valid || isfinite(x_raw1[2]), valid || isfinite(x_raw1[3]));
  const float4 x0 = select(float4(0.0f), x_raw0, keep0);
  const float4 x1 = select(float4(0.0f), x_raw1, keep1);

  const float sum_x = ((x0[0] + x0[1]) + (x0[2] + x0[3])) +
                      ((x1[0] + x1[1]) + (x1[2] + x1[3]));
  const float mean = simd_sum(sum_x) * (1.0f / 256.0f);
  const float4 d0 = x0 - mean;
  const float4 d1 = x1 - mean;
  const float sq = ((d0[0] * d0[0] + d0[1] * d0[1]) + (d0[2] * d0[2] + d0[3] * d0[3])) +
                   ((d1[0] * d1[0] + d1[1] * d1[1]) + (d1[2] * d1[2] + d1[3] * d1[3]));
  const float rstd = rsqrt(simd_sum(sq) * (1.0f / 256.0f) + p.eps);
  const float4 xhat0 = d0 * rstd;
  const float4 xhat1 = d1 * rstd;

  const float4 s0 = *(const device float4*)(qln_s + col);
  const float4 s1 = *(const device float4*)(qln_s + col + 128u);
  const float4 gs0 = bf4_to_f4(*(const device bf16x4*)(d_ln_mc + off)) * s0;
  const float4 gs1 = bf4_to_f4(*(const device bf16x4*)(d_ln_mc + off + 128ul)) * s1;
  const float c1 = simd_sum(((gs0[0] + gs0[1]) + (gs0[2] + gs0[3])) +
                            ((gs1[0] + gs1[1]) + (gs1[2] + gs1[3]))) * (1.0f / 256.0f);
  const float c2 = simd_sum(((gs0[0] * xhat0[0] + gs0[1] * xhat0[1]) + (gs0[2] * xhat0[2] + gs0[3] * xhat0[3])) +
                            ((gs1[0] * xhat1[0] + gs1[1] * xhat1[1]) + (gs1[2] * xhat1[2] + gs1[3] * xhat1[3]))) * (1.0f / 256.0f);
  const float4 dx0 = round_bf4(select(float4(0.0f), rstd * (gs0 - c1 - xhat0 * c2), keep0));
  const float4 dx1 = round_bf4(select(float4(0.0f), rstd * (gs1 - c1 - xhat1 * c2), keep1));

  const float4 dm0 = bf4_to_f4(*(const device bf16x4*)(d_msa + off));
  const float4 dm1 = bf4_to_f4(*(const device bf16x4*)(d_msa + off + 128ul));
  *(device bf16x4*)(d_msa_out + off) = f4_to_bf4(dm0 + dx0);
  *(device bf16x4*)(d_msa_out + off + 128ul) = f4_to_bf4(dm1 + dx1);
}

// ---------------------------------------------------------------------------
// 3. MsaCol2CollapseBwd (S=2 exact, matching trunk_msa_col2_collapse)
// ---------------------------------------------------------------------------
kernel void trunk_msa_col2_collapse_bwd(
    const device bf16* d_out     [[buffer(0)]],
    const device bf16* qkvg      [[buffer(1)]],
    const device bf16* msa_mask  [[buffer(2)]],
    const device bf16* bf16_slab [[buffer(3)]],
    device bf16* d_qkvg          [[buffer(4)]],
    constant MsaColBwdParams& p  [[buffer(5)]],
    uint3 tgid  [[threadgroup_position_in_grid]],
    uint sg_id  [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]) {
  const uint idx = tgid.x * 8u + sg_id;
  const uint total = uint(p.N) * 8u;
  if (idx >= total) return;
  const ulong t = ulong(tgid.y);
  const ulong N = ulong(p.N);
  const uint h = idx & 7u;
  const ulong n = ulong(idx >> 3u);
  const uint d = lane;
  const ulong hd = ulong(h * 32u + d);

  const ulong s0_idx = t * 2ul * N + n;
  const ulong s1_idx = (t * 2ul + 1ul) * N + n;
  const ulong s0_base = s0_idx * 1024ul;
  const ulong s1_base = s1_idx * 1024ul;
  const float scale = 0.17677669529663689f;  // 32^-0.5

  const float q0 = float(qkvg[s0_base + 0ul + hd]);
  const float q1 = float(qkvg[s1_base + 0ul + hd]);
  const float k0 = float(qkvg[s0_base + 256ul + hd]);
  const float k1 = float(qkvg[s1_base + 256ul + hd]);
  const float v0 = float(qkvg[s0_base + 512ul + hd]);
  const float v1 = float(qkvg[s1_base + 512ul + hd]);
  const float g0 = float(qkvg[s0_base + 768ul + hd]);
  const float g1 = float(qkvg[s1_base + 768ul + hd]);
  const float gb = float(bf16_slab[p.off_gb + hd]);

  const float kd = k0 - k1;
  const float d0_raw = simd_sum((q0 * scale) * kd);
  const float d1_raw = simd_sum((q1 * scale) * kd);
  const float d0 = clamp(d0_raw, -1.0e8f, 1.0e8f);
  const float d1 = clamp(d1_raw, -1.0e8f, 1.0e8f);

  const ulong t_m = p.mask_batched ? t : 0ul;
  const bool m0 = float(msa_mask[t_m * 2ul * N + n]) > 0.5f;
  const bool m1 = float(msa_mask[(t_m * 2ul + 1ul) * N + n]) > 0.5f;

  const float sig0 = sigmoid_f32(g0 + gb);
  const float sig1 = sigmoid_f32(g1 + gb);
  const float do0 = float(d_out[s0_idx * 256ul + hd]);
  const float do1 = float(d_out[s1_idx * 256ul + hd]);
  const float dw0 = do0 * sig0;
  const float dw1 = do1 * sig1;

  float wa0, wa1;
  float dq0 = 0.0f, dq1 = 0.0f, dk0 = 0.0f, dk1 = 0.0f;
  float dv0 = 0.0f, dv1 = 0.0f;

  if (m0 ^ m1) {
    const float sv = m0 ? v0 : v1;
    wa0 = sv;
    wa1 = sv;
    if (m0) {
      dv0 = dw0 + dw1;
    } else {
      dv1 = dw0 + dw1;
    }
  } else if (!m0 && !m1) {
    wa0 = float(bf16(0.5f * v0 + 0.5f * v1));
    wa1 = wa0;
    dv0 = 0.5f * (dw0 + dw1);
    dv1 = dv0;
  } else {
    const float p0 = sigmoid_f32(d0);
    const float p1 = sigmoid_f32(d1);
    wa0 = float(bf16(p0 * v0 + (1.0f - p0) * v1));
    wa1 = float(bf16(p1 * v0 + (1.0f - p1) * v1));
    dv0 = p0 * dw0 + p1 * dw1;
    dv1 = (1.0f - p0) * dw0 + (1.0f - p1) * dw1;
    const float vd = v0 - v1;
    const float dp0 = simd_sum(dw0 * vd);
    const float dp1 = simd_sum(dw1 * vd);
    const float dd0 = (d0_raw > -1.0e8f && d0_raw < 1.0e8f)
                          ? dp0 * p0 * (1.0f - p0)
                          : 0.0f;
    const float dd1 = (d1_raw > -1.0e8f && d1_raw < 1.0e8f)
                          ? dp1 * p1 * (1.0f - p1)
                          : 0.0f;
    dq0 = (dd0 * scale) * kd;
    dq1 = (dd1 * scale) * kd;
    dk0 = scale * (dd0 * q0 + dd1 * q1);
    dk1 = -dk0;
  }

  const float dg0 = do0 * wa0 * sig0 * (1.0f - sig0);
  const float dg1 = do1 * wa1 * sig1 * (1.0f - sig1);

  d_qkvg[s0_base + 0ul + hd] = bf16(dq0);
  d_qkvg[s0_base + 256ul + hd] = bf16(dk0);
  d_qkvg[s0_base + 512ul + hd] = bf16(dv0);
  d_qkvg[s0_base + 768ul + hd] = bf16(dg0);
  d_qkvg[s1_base + 0ul + hd] = bf16(dq1);
  d_qkvg[s1_base + 256ul + hd] = bf16(dk1);
  d_qkvg[s1_base + 512ul + hd] = bf16(dv1);
  d_qkvg[s1_base + 768ul + hd] = bf16(dg1);
}

// ---------------------------------------------------------------------------
// 4. OpmPostLnProj8Bwd:
//    d_zln = d_msa_row_bias @ feat_2d_w^T
//    d_pv  = d_pair_post_opm + haiku_ln_bwd_dx(pair_ref, d_zln, z_ln_s, eps)
//    d_pair_out = d_pv
//    if emit_opm_raw: d_opm_raw = d_pv * opm_inv_norm
// ---------------------------------------------------------------------------
struct OpmPostBwdParams {
  int32_t T;
  int32_t N;
  int32_t emit_opm_raw;
  int32_t inv_norm_batched;
  float eps;
  float _pad;
  uint64_t off_zln_s;
  uint64_t off_feat_2d_w;  // [128, 8] bf16
};

kernel void trunk_opm_post_ln_proj8_bwd(
    const device bf16* d_pair_in     [[buffer(0)]],
    const device bf16* d_bias        [[buffer(1)]],
    const device bf16* pair_ref      [[buffer(2)]],
    const device float* opm_inv_norm [[buffer(3)]],
    const device bf16* bf16_slab     [[buffer(4)]],
    const device float* f32_slab     [[buffer(5)]],
    device bf16* d_pair_out          [[buffer(6)]],
    device bf16* d_opm_raw           [[buffer(7)]],
    constant OpmPostBwdParams& p     [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  const ulong N = ulong(p.N);
  const ulong M = N * N;
  const ulong t = ulong(tgid.y);
  const ulong row = ulong(tgid.x) * 8ul + ulong(sg_id);
  if (row >= M) return;

  const uint col = lane * 4u;
  const ulong off = (t * M + row) * 128ul + ulong(col);

  const float4 db_lo = float4(
      float(d_bias[(t * 8ul + 0ul) * M + row]),
      float(d_bias[(t * 8ul + 1ul) * M + row]),
      float(d_bias[(t * 8ul + 2ul) * M + row]),
      float(d_bias[(t * 8ul + 3ul) * M + row]));
  const float4 db_hi = float4(
      float(d_bias[(t * 8ul + 4ul) * M + row]),
      float(d_bias[(t * 8ul + 5ul) * M + row]),
      float(d_bias[(t * 8ul + 6ul) * M + row]),
      float(d_bias[(t * 8ul + 7ul) * M + row]));

  const device bf16* wp = bf16_slab + p.off_feat_2d_w + ulong(col) * 8ul;
  const float4 d_zln = float4(
      dot(db_lo, bf4_to_f4(*(const device bf16x4*)(wp + 0))) +
          dot(db_hi, bf4_to_f4(*(const device bf16x4*)(wp + 4))),
      dot(db_lo, bf4_to_f4(*(const device bf16x4*)(wp + 8))) +
          dot(db_hi, bf4_to_f4(*(const device bf16x4*)(wp + 12))),
      dot(db_lo, bf4_to_f4(*(const device bf16x4*)(wp + 16))) +
          dot(db_hi, bf4_to_f4(*(const device bf16x4*)(wp + 20))),
      dot(db_lo, bf4_to_f4(*(const device bf16x4*)(wp + 24))) +
          dot(db_hi, bf4_to_f4(*(const device bf16x4*)(wp + 28))));

  const float4 pv = bf4_to_f4(*(const device bf16x4*)(pair_ref + off));
  const float sum = (pv[0] + pv[1]) + (pv[2] + pv[3]);
  const float mean = simd_sum(sum) * (1.0f / 128.0f);
  const float4 d = pv - mean;
  const float sq = (d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3]);
  const float rstd = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
  const float4 xhat = d * rstd;
  const float4 z_s = *(const device float4*)(f32_slab + p.off_zln_s + col);
  const float4 gs = d_zln * z_s;
  const float c1 = simd_sum((gs[0] + gs[1]) + (gs[2] + gs[3])) * (1.0f / 128.0f);
  const float c2 = simd_sum((gs[0] * xhat[0] + gs[1] * xhat[1]) +
                            (gs[2] * xhat[2] + gs[3] * xhat[3])) * (1.0f / 128.0f);
  const float4 d_pv = bf4_to_f4(*(const device bf16x4*)(d_pair_in + off)) +
                      rstd * (gs - c1 - xhat * c2);
  *(device bf16x4*)(d_pair_out + off) = f4_to_bf4(d_pv);

  if (p.emit_opm_raw != 0) {
    const ulong t_in = p.inv_norm_batched ? t : 0ul;
    const float inv_n = opm_inv_norm[t_in * M + row];
    *(device bf16x4*)(d_opm_raw + off) = f4_to_bf4(d_pv * inv_n);
  }
}

// ---------------------------------------------------------------------------
// 5. Fused MSA-row LN + Proj8 (for T2/T3_TM fallback when msa_row_bias absent)
// ---------------------------------------------------------------------------
struct Proj8FwdParams {
  int32_t T;
  int32_t N;
  float eps;
  float _pad;
  uint64_t off_zln_s;
  uint64_t off_zln_o;
  uint64_t off_feat_2d_w;
};

kernel void trunk_msa_bwd_zln_proj8(
    const device bf16* pair_in   [[buffer(0)]],
    const device bf16* bf16_slab [[buffer(1)]],
    const device float* f32_slab [[buffer(2)]],
    device bf16* bias_out        [[buffer(3)]],
    constant Proj8FwdParams& p   [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  const ulong N = ulong(p.N);
  const ulong M = N * N;
  const ulong t = ulong(tgid.y);
  const ulong row = ulong(tgid.x) * 8ul + ulong(sg_id);
  if (row >= M) return;
  const uint col = lane * 4u;
  const ulong off = (t * M + row) * 128ul + ulong(col);
  const float4 pv = bf4_to_f4(*(const device bf16x4*)(pair_in + off));
  const float sum = (pv[0] + pv[1]) + (pv[2] + pv[3]);
  const float mean = simd_sum(sum) * (1.0f / 128.0f);
  const float4 d = pv - mean;
  const float sq = (d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3]);
  const float rstd = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
  const float4 z_s = *(const device float4*)(f32_slab + p.off_zln_s + col);
  const float4 z_o = *(const device float4*)(f32_slab + p.off_zln_o + col);
  const float4 zv = round_bf4((d * rstd) * z_s + z_o);

  const device bf16* wp = bf16_slab + p.off_feat_2d_w + ulong(col) * 8ul;
  float4 acc_lo = zv[0] * bf4_to_f4(*(const device bf16x4*)(wp + 0)) +
                  zv[1] * bf4_to_f4(*(const device bf16x4*)(wp + 8)) +
                  zv[2] * bf4_to_f4(*(const device bf16x4*)(wp + 16)) +
                  zv[3] * bf4_to_f4(*(const device bf16x4*)(wp + 24));
  float4 acc_hi = zv[0] * bf4_to_f4(*(const device bf16x4*)(wp + 4)) +
                  zv[1] * bf4_to_f4(*(const device bf16x4*)(wp + 12)) +
                  zv[2] * bf4_to_f4(*(const device bf16x4*)(wp + 20)) +
                  zv[3] * bf4_to_f4(*(const device bf16x4*)(wp + 28));
  acc_lo = float4(simd_sum(acc_lo[0]), simd_sum(acc_lo[1]),
                  simd_sum(acc_lo[2]), simd_sum(acc_lo[3]));
  acc_hi = float4(simd_sum(acc_hi[0]), simd_sum(acc_hi[1]),
                  simd_sum(acc_hi[2]), simd_sum(acc_hi[3]));
  if (lane < 8u) {
    float val = (lane < 4u) ? acc_lo[lane] : acc_hi[lane - 4u];
    bias_out[(t * 8ul + ulong(lane)) * M + row] = bf16(val);
  }
}
)MSL";

// ============================================================================
// Wave M6-6 Fused NAX Kernels:
//   (A) Shared-bias MSARow backward for S <= 4 (reads [T,8,N,N] bias 1x,
//       writes bf16 d_pair_bias directly, zero dBslab/biasT/dBias_reduce).
//   (B) On-chip K=64 OPM fold backward for S <= 4 (1x d_opm read, zero
//       [S,N,32,128] tmp/d_tmp DRAM allocations or transpose copies!).
// ============================================================================
const std::string kMsaM6FusedMslSrc = R"MSL(
#include <metal_stdlib>
#include <metal_atomic>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

using bf16 = bfloat;
using bf16x4 = vec<bf16, 4>;
using frag_f32 = vec<float, 8>;
using frag_bf16 = vec<bf16, 8>;

constant float kM6Log2E = 1.4426950408889634f;
constant int kOpmSplits = 8;

inline float4 m6_bf4_to_f4(bf16x4 v) {
  return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}
inline bf16x4 m6_f4_to_bf4(float4 v) {
  return bf16x4(bf16(v[0]), bf16(v[1]), bf16(v[2]), bf16(v[3]));
}
inline float m6_sigmoid_f32(float z) {
  if (z >= 0.0f) return 1.0f / (1.0f + metal::precise::exp(-z));
  float e = metal::precise::exp(z);
  return e / (1.0f + e);
}
inline short2 m6_nax_coord(ushort lane) {
  short qid = lane >> 2;
  short fm = ((qid & 4) | ((lane >> 1) & 3));
  short fn = ((qid & 2) | (lane & 1)) * 4;
  return short2(fn, fm);
}
template <bool trans_b>
inline void m6_mma_16x32x16(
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

[[kernel]] void trunk_m6_zero_f32(
    device float* dst [[buffer(0)]],
    constant ulong& count [[buffer(1)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong base = ulong(tid) * 4ul;
  if (base >= count) return;
  if (base + 4ul <= count) {
    *(device float4*)(dst + base) = float4(0.0f);
  } else {
    for (ulong i = 0; base + i < count; ++i) dst[base + i] = 0.0f;
  }
}

struct MsaRowS4Params {
  int32_t T;
  int32_t S;
  int32_t N;
  int32_t mask_batched;
};

// Cast accumulated FP32 dK/dV into d_qkvg slots 1 and 2.
[[kernel]] void trunk_m6_cast_kv_to_qkvg(
    const device float* dk_f32 [[buffer(0)]],
    const device float* dv_f32 [[buffer(1)]],
    device bf16* d_qkvg        [[buffer(2)]],
    constant MsaRowS4Params& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
  const ulong total = ulong(p.T) * ulong(p.S) * ulong(p.N) * 64ul;
  if (ulong(tid) >= total) return;
  const ulong row = ulong(tid) >> 6;
  const ulong col = ulong(tid & 63u) << 2;
  const ulong src_off = row * 256ul + col;
  const ulong dst_base = row * 1024ul + col;
  *(device bf16x4*)(d_qkvg + dst_base + 256ul) = m6_f4_to_bf4(*(const device float4*)(dk_f32 + src_off));
  *(device bf16x4*)(d_qkvg + dst_base + 512ul) = m6_f4_to_bf4(*(const device float4*)(dv_f32 + src_off));
}

inline void m6_load_qkv_tile(
    thread frag_bf16& f0, thread frag_bf16& f1,
    const device bf16* base, int row0, int N, int ld, short2 sc) {
  const int r0 = row0 + sc.y;
  const int r1 = r0 + 8;
  const bf16x4 a0 = (r0 < N) ? *(const device bf16x4*)(base + ulong(r0) * ulong(ld) + sc.x) : bf16x4(bf16(0.0f));
  const bf16x4 a1 = (r1 < N) ? *(const device bf16x4*)(base + ulong(r1) * ulong(ld) + sc.x) : bf16x4(bf16(0.0f));
  const bf16x4 b0 = (r0 < N) ? *(const device bf16x4*)(base + ulong(r0) * ulong(ld) + 16 + sc.x) : bf16x4(bf16(0.0f));
  const bf16x4 b1 = (r1 < N) ? *(const device bf16x4*)(base + ulong(r1) * ulong(ld) + 16 + sc.x) : bf16x4(bf16(0.0f));
  f0[0] = a0[0]; f0[1] = a0[1]; f0[2] = a0[2]; f0[3] = a0[3];
  f0[4] = a1[0]; f0[5] = a1[1]; f0[6] = a1[2]; f0[7] = a1[3];
  f1[0] = b0[0]; f1[1] = b0[1]; f1[2] = b0[2]; f1[3] = b0[3];
  f1[4] = b1[0]; f1[5] = b1[1]; f1[6] = b1[2]; f1[7] = b1[3];
}

inline void m6_load_bias_16x32(
    thread float (&b0)[8], thread float (&b1)[8],
    const device bf16* bias_h, int q0, int k0, int N, short2 sc) {
  const int r0 = q0 + sc.y;
  const int r1 = r0 + 8;
  const int c0 = k0 + sc.x;
  const int c1 = c0 + 16;
  #pragma unroll
  for (short j = 0; j < 4; ++j) {
    b0[j]     = (r0 < N && c0 + j < N) ? float(bias_h[ulong(r0) * ulong(N) + ulong(c0 + j)]) : 0.0f;
    b0[4 + j] = (r1 < N && c0 + j < N) ? float(bias_h[ulong(r1) * ulong(N) + ulong(c0 + j)]) : 0.0f;
    b1[j]     = (r0 < N && c1 + j < N) ? float(bias_h[ulong(r0) * ulong(N) + ulong(c1 + j)]) : 0.0f;
    b1[4 + j] = (r1 < N && c1 + j < N) ? float(bias_h[ulong(r1) * ulong(N) + ulong(c1 + j)]) : 0.0f;
  }
}

inline void m6_store_bias_16x32(
    device bf16* dbias_h, int q0, int k0, int N, short2 sc,
    const thread float (&db0)[8], const thread float (&db1)[8]) {
  const int r0 = q0 + sc.y;
  const int r1 = r0 + 8;
  const int c0 = k0 + sc.x;
  const int c1 = c0 + 16;
  const bool vec_ok = ((N & 3) == 0);
  if (r0 < N) {
    if (vec_ok && c0 + 4 <= N) *(device bf16x4*)(dbias_h + ulong(r0) * ulong(N) + ulong(c0)) = m6_f4_to_bf4(float4(db0[0], db0[1], db0[2], db0[3]));
    else for (short j = 0; j < 4 && c0 + j < N; ++j) dbias_h[ulong(r0) * ulong(N) + ulong(c0 + j)] = bf16(db0[j]);
    if (vec_ok && c1 + 4 <= N) *(device bf16x4*)(dbias_h + ulong(r0) * ulong(N) + ulong(c1)) = m6_f4_to_bf4(float4(db1[0], db1[1], db1[2], db1[3]));
    else for (short j = 0; j < 4 && c1 + j < N; ++j) dbias_h[ulong(r0) * ulong(N) + ulong(c1 + j)] = bf16(db1[j]);
  }
  if (r1 < N) {
    if (vec_ok && c0 + 4 <= N) *(device bf16x4*)(dbias_h + ulong(r1) * ulong(N) + ulong(c0)) = m6_f4_to_bf4(float4(db0[4], db0[5], db0[6], db0[7]));
    else for (short j = 0; j < 4 && c0 + j < N; ++j) dbias_h[ulong(r1) * ulong(N) + ulong(c0 + j)] = bf16(db0[4 + j]);
    if (vec_ok && c1 + 4 <= N) *(device bf16x4*)(dbias_h + ulong(r1) * ulong(N) + ulong(c1)) = m6_f4_to_bf4(float4(db1[4], db1[5], db1[6], db1[7]));
    else for (short j = 0; j < 4 && c1 + j < N; ++j) dbias_h[ulong(r1) * ulong(N) + ulong(c1 + j)] = bf16(db1[4 + j]);
  }
}

template <int NSG, int S_MAX>
inline void m6_msa_row_s4_impl(
    const device bf16* qkvg,
    const device bf16* gb,
    const device bf16* out_gated,
    const device float* lse,
    const device bf16* d_attn,
    const device bf16* mask_bias,
    const device bf16* pair_bias,
    device bf16* d_qkvg,
    device bf16* d_pair_bias,
    device atomic_float* dk_f32,
    device atomic_float* dv_f32,
    constant MsaRowS4Params& p,
    uint3 tgid,
    uint sg,
    ushort lane,
    threadgroup bf16 p_tg[NSG][16][32],
    threadgroup bf16 ds_tg[NSG][16][32],
    threadgroup float dq_tg[NSG][S_MAX > 2 ? S_MAX : 1][S_MAX > 2 ? 16 : 1][S_MAX > 2 ? 32 : 1],
    threadgroup float lm_tg[NSG][S_MAX][16],
    threadgroup float li_tg[NSG][S_MAX][16],
    threadgroup float D_tg[NSG][S_MAX][16]) {
  const int N = p.N;
  const int S = p.S;
  const int q_blk = int(tgid.x) * NSG + int(sg);
  const int q0 = q_blk * 16;
  if (q0 >= N) return;
  const ulong t = ulong(tgid.z);
  const ulong h = ulong(tgid.y);
  const ulong t_m = p.mask_batched ? t : 0ul;
  const short2 sc = m6_nax_coord(lane);
  const ulong N_u = ulong(N);
  const ulong S_u = ulong(S);
  const ulong hd_off = h * 32ul;

  const device bf16* gb_h = gb + hd_off;
  const bf16 gb_r0[4] = {gb_h[sc.x], gb_h[sc.x + 1], gb_h[sc.x + 2], gb_h[sc.x + 3]};
  const bf16 gb_r1[4] = {gb_h[16 + sc.x], gb_h[17 + sc.x], gb_h[18 + sc.x], gb_h[19 + sc.x]};

  // Avoid runtime-indexed vec<bf16,8>/vec<float,8> local arrays (Metal 4.0 M5
  // compiler miscompiles them): keep q/dwa in L1 across kb, scalar stats in TG
  // SRAM, and explicit dq0_s0/s1 registers for S_MAX <= 2.
  frag_f32 dq0_s0 = frag_f32(0.0f), dq1_s0 = frag_f32(0.0f);
  frag_f32 dq0_s1 = frag_f32(0.0f), dq1_s1 = frag_f32(0.0f);

  const int rq0 = q0 + sc.y;
  const int rq1 = rq0 + 8;

  for (int s = 0; s < S; ++s) {
    const ulong tsn_base = (t * S_u + ulong(s)) * N_u;
    const device bf16* q_ptr = qkvg + tsn_base * 1024ul + hd_off;
    const device bf16* g_ptr = q_ptr + 768ul;
    const device bf16* da_ptr = d_attn + tsn_base * 256ul + hd_off;
    const device bf16* o_ptr = out_gated + tsn_base * 256ul + hd_off;
    device bf16* dg_ptr = d_qkvg + tsn_base * 1024ul + 768ul + hd_off;

    frag_bf16 da0, da1, o0, o1, g0, g1;
    m6_load_qkv_tile(da0, da1, da_ptr, q0, N, 256, sc);
    m6_load_qkv_tile(o0, o1, o_ptr, q0, N, 256, sc);
    m6_load_qkv_tile(g0, g1, g_ptr, q0, N, 1024, sc);

    float dsum0 = 0.0f, dsum1 = 0.0f;
    float4 dg00(0.0f), dg01(0.0f), dg10(0.0f), dg11(0.0f);
    #pragma unroll
    for (short j = 0; j < 4; ++j) {
      const float gv0 = float(g0[j]) + float(gb_r0[j]);
      const float sg0 = m6_sigmoid_f32(gv0);
      const float v0 = float(da0[j]) * float(o0[j]);
      dg00[j] = v0 * (1.0f - sg0);
      dsum0 += v0;

      const float gv1 = float(g1[j]) + float(gb_r1[j]);
      const float sg1 = m6_sigmoid_f32(gv1);
      const float v1 = float(da1[j]) * float(o1[j]);
      dg01[j] = v1 * (1.0f - sg1);
      dsum0 += v1;

      const float gv2 = float(g0[4 + j]) + float(gb_r0[j]);
      const float sg2 = m6_sigmoid_f32(gv2);
      const float v2 = float(da0[4 + j]) * float(o0[4 + j]);
      dg10[j] = v2 * (1.0f - sg2);
      dsum1 += v2;

      const float gv3 = float(g1[4 + j]) + float(gb_r1[j]);
      const float sg3 = m6_sigmoid_f32(gv3);
      const float v3 = float(da1[4 + j]) * float(o1[4 + j]);
      dg11[j] = v3 * (1.0f - sg3);
      dsum1 += v3;
    }
    dsum0 += simd_shuffle_xor(dsum0, ushort(1));
    dsum0 += simd_shuffle_xor(dsum0, ushort(8));
    dsum1 += simd_shuffle_xor(dsum1, ushort(1));
    dsum1 += simd_shuffle_xor(dsum1, ushort(8));
    if (sc.x == 0) {
      D_tg[sg][s][sc.y] = dsum0;
      D_tg[sg][s][sc.y + 8] = dsum1;
    }

    if (rq0 < N) {
      *(device bf16x4*)(dg_ptr + ulong(rq0) * 1024ul + sc.x) = m6_f4_to_bf4(dg00);
      *(device bf16x4*)(dg_ptr + ulong(rq0) * 1024ul + 16 + sc.x) = m6_f4_to_bf4(dg01);
      if (sc.x == 0) {
        const float2 lv = *(const device float2*)(lse + (((t * S_u + ulong(s)) * 8ul + h) * N_u + ulong(rq0)) * 2ul);
        lm_tg[sg][s][sc.y] = lv.x; li_tg[sg][s][sc.y] = lv.y;
      }
    } else if (sc.x == 0) {
      lm_tg[sg][s][sc.y] = -INFINITY; li_tg[sg][s][sc.y] = 0.0f;
    }
    if (rq1 < N) {
      *(device bf16x4*)(dg_ptr + ulong(rq1) * 1024ul + sc.x) = m6_f4_to_bf4(dg10);
      *(device bf16x4*)(dg_ptr + ulong(rq1) * 1024ul + 16 + sc.x) = m6_f4_to_bf4(dg11);
      if (sc.x == 0) {
        const float2 lv = *(const device float2*)(lse + (((t * S_u + ulong(s)) * 8ul + h) * N_u + ulong(rq1)) * 2ul);
        lm_tg[sg][s][sc.y + 8] = lv.x; li_tg[sg][s][sc.y + 8] = lv.y;
      }
    } else if (sc.x == 0) {
      lm_tg[sg][s][sc.y + 8] = -INFINITY; li_tg[sg][s][sc.y + 8] = 0.0f;
    }

    if (S_MAX > 2) {
      #pragma unroll
      for (short j = 0; j < 4; ++j) {
        dq_tg[sg][S_MAX > 2 ? s : 0][sc.y][sc.x + j] = 0.0f;
        dq_tg[sg][S_MAX > 2 ? s : 0][sc.y][16 + sc.x + j] = 0.0f;
        dq_tg[sg][S_MAX > 2 ? s : 0][sc.y + 8][sc.x + j] = 0.0f;
        dq_tg[sg][S_MAX > 2 ? s : 0][sc.y + 8][16 + sc.x + j] = 0.0f;
      }
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const device bf16* bias_h = pair_bias + (t * 8ul + h) * N_u * N_u;
  device bf16* dbias_h = d_pair_bias + (t * 8ul + h) * N_u * N_u;
  const int num_k = (N + 31) >> 5;
  const float lo = -1.0e8f, hi = 1.0e8f;

  for (int kb = 0; kb < num_k; ++kb) {
    const int k0 = ((kb + q_blk) % num_k) * 32;
    float b0[8], b1[8];
    m6_load_bias_16x32(b0, b1, bias_h, q0, k0, N, sc);
    float db0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float db1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int s = 0; s < S; ++s) {
      const ulong tsn_base = (t * S_u + ulong(s)) * N_u;
      const device bf16* k_ptr = qkvg + tsn_base * 1024ul + 256ul + hd_off;
      const device bf16* v_ptr = k_ptr + 256ul;
      frag_bf16 k0_f, k1_f, k2_f, k3_f, v0_f, v1_f, v2_f, v3_f;
      m6_load_qkv_tile(k0_f, k1_f, k_ptr, k0, N, 1024, sc);
      m6_load_qkv_tile(k2_f, k3_f, k_ptr, k0 + 16, N, 1024, sc);
      m6_load_qkv_tile(v0_f, v1_f, v_ptr, k0, N, 1024, sc);
      m6_load_qkv_tile(v2_f, v3_f, v_ptr, k0 + 16, N, 1024, sc);

      frag_bf16 qs0, qs1, dw0, dw1, _da0, _da1, _g0, _g1;
      m6_load_qkv_tile(qs0, qs1, qkvg + tsn_base * 1024ul + hd_off, q0, N, 1024, sc);
      m6_load_qkv_tile(_da0, _da1, d_attn + tsn_base * 256ul + hd_off, q0, N, 256, sc);
      m6_load_qkv_tile(_g0, _g1, qkvg + tsn_base * 1024ul + 768ul + hd_off, q0, N, 1024, sc);
      #pragma unroll
      for (short j = 0; j < 4; ++j) {
        dw0[j]     = bf16(float(_da0[j])     * m6_sigmoid_f32(float(_g0[j])     + float(gb_r0[j])));
        dw1[j]     = bf16(float(_da1[j])     * m6_sigmoid_f32(float(_g1[j])     + float(gb_r1[j])));
        dw0[4 + j] = bf16(float(_da0[4 + j]) * m6_sigmoid_f32(float(_g0[4 + j]) + float(gb_r0[j])));
        dw1[4 + j] = bf16(float(_da1[4 + j]) * m6_sigmoid_f32(float(_g1[4 + j]) + float(gb_r1[j])));
      }

      frag_f32 s0 = frag_f32(0.0f), s1 = frag_f32(0.0f);
      frag_f32 dp0 = frag_f32(0.0f), dp1 = frag_f32(0.0f);
      m6_mma_16x32x16<true>(s0, s1, qs0, k0_f, k2_f);
      m6_mma_16x32x16<true>(s0, s1, qs1, k1_f, k3_f);
      m6_mma_16x32x16<true>(dp0, dp1, dw0, v0_f, v2_f);
      m6_mma_16x32x16<true>(dp0, dp1, dw1, v1_f, v3_f);

      const device bf16* mb = mask_bias + (t_m * S_u + ulong(s)) * N_u;
      frag_bf16 p0, p1, ds0, ds1;
      #pragma unroll
      for (short r = 0; r < 2; ++r) {
        const bool qok = (r == 0 ? rq0 : rq1) < N;
        const short r_loc = sc.y + r * 8;
        const float lm = lm_tg[sg][s][r_loc];
        const float li = li_tg[sg][s][r_loc];
        const float dv = D_tg[sg][s][r_loc];
        #pragma unroll
        for (short j = 0; j < 4; ++j) {
          const short idx = r * 4 + j;
          const int c0 = k0 + sc.x + j;
          const int c1 = c0 + 16;
          if (qok && c0 < N && li > 0.0f) {
            const float z = s0[idx] + float(mb[c0]) + b0[idx];
            const float c = clamp(z, lo, hi);
            const float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);
            const float pv = metal::precise::exp2((c - lm) * kM6Log2E) * li;
            const float dsv = pv * (dp0[idx] - dv) * cd;
            p0[idx] = bf16(pv); ds0[idx] = bf16(dsv); db0[idx] += dsv;
          } else { p0[idx] = bf16(0.0f); ds0[idx] = bf16(0.0f); }
          if (qok && c1 < N && li > 0.0f) {
            const float z = s1[idx] + float(mb[c1]) + b1[idx];
            const float c = clamp(z, lo, hi);
            const float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);
            const float pv = metal::precise::exp2((c - lm) * kM6Log2E) * li;
            const float dsv = pv * (dp1[idx] - dv) * cd;
            p1[idx] = bf16(pv); ds1[idx] = bf16(dsv); db1[idx] += dsv;
          } else { p1[idx] = bf16(0.0f); ds1[idx] = bf16(0.0f); }
        }
      }

      if (S_MAX <= 2) {
        if (s == 0) {
          m6_mma_16x32x16<false>(dq0_s0, dq1_s0, ds0, k0_f, k1_f);
          m6_mma_16x32x16<false>(dq0_s0, dq1_s0, ds1, k2_f, k3_f);
        } else {
          m6_mma_16x32x16<false>(dq0_s1, dq1_s1, ds0, k0_f, k1_f);
          m6_mma_16x32x16<false>(dq0_s1, dq1_s1, ds1, k2_f, k3_f);
        }
      } else {
        frag_f32 dql0 = frag_f32(0.0f), dql1 = frag_f32(0.0f);
        m6_mma_16x32x16<false>(dql0, dql1, ds0, k0_f, k1_f);
        m6_mma_16x32x16<false>(dql0, dql1, ds1, k2_f, k3_f);
        #pragma unroll
        for (short j = 0; j < 4; ++j) {
          dq_tg[sg][S_MAX > 2 ? s : 0][sc.y][sc.x + j] += dql0[j];
          dq_tg[sg][S_MAX > 2 ? s : 0][sc.y][16 + sc.x + j] += dql1[j];
          dq_tg[sg][S_MAX > 2 ? s : 0][sc.y + 8][sc.x + j] += dql0[4 + j];
          dq_tg[sg][S_MAX > 2 ? s : 0][sc.y + 8][16 + sc.x + j] += dql1[4 + j];
        }
      }

      // Transpose P and dS via SG-private TG SRAM (2 KiB each, zero inter-SG stalls).
      #pragma unroll
      for (short j = 0; j < 4; ++j) {
        p_tg[sg][sc.y][sc.x + j] = p0[j];
        p_tg[sg][sc.y + 8][sc.x + j] = p0[4 + j];
        p_tg[sg][sc.y][16 + sc.x + j] = p1[j];
        p_tg[sg][sc.y + 8][16 + sc.x + j] = p1[4 + j];
        ds_tg[sg][sc.y][sc.x + j] = ds0[j];
        ds_tg[sg][sc.y + 8][sc.x + j] = ds0[4 + j];
        ds_tg[sg][sc.y][16 + sc.x + j] = ds1[j];
        ds_tg[sg][sc.y + 8][16 + sc.x + j] = ds1[4 + j];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      frag_bf16 pt0, pt1, dst0, dst1;
      #pragma unroll
      for (short j = 0; j < 4; ++j) {
        pt0[j]     = p_tg[sg][sc.x + j][sc.y];
        pt0[4 + j] = p_tg[sg][sc.x + j][sc.y + 8];
        pt1[j]     = p_tg[sg][sc.x + j][16 + sc.y];
        pt1[4 + j] = p_tg[sg][sc.x + j][16 + sc.y + 8];
        dst0[j]     = ds_tg[sg][sc.x + j][sc.y];
        dst0[4 + j] = ds_tg[sg][sc.x + j][sc.y + 8];
        dst1[j]     = ds_tg[sg][sc.x + j][16 + sc.y];
        dst1[4 + j] = ds_tg[sg][sc.x + j][16 + sc.y + 8];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      frag_f32 dk00(0.0f), dk01(0.0f), dk10(0.0f), dk11(0.0f);
      frag_f32 dv00(0.0f), dv01(0.0f), dv10(0.0f), dv11(0.0f);
      m6_mma_16x32x16<false>(dk00, dk01, dst0, qs0, qs1);
      m6_mma_16x32x16<false>(dk10, dk11, dst1, qs0, qs1);
      m6_mma_16x32x16<false>(dv00, dv01, pt0, dw0, dw1);
      m6_mma_16x32x16<false>(dv10, dv11, pt1, dw0, dw1);

      const ulong kv_base = tsn_base * 256ul + hd_off;
      auto atomic_add_tile = [&](device atomic_float* dst, int r_base,
                                 const thread frag_f32& f0, const thread frag_f32& f1) {
        const int r0 = r_base + sc.y;
        const int r1 = r0 + 8;
        if (r0 < N) {
          const ulong o0 = kv_base + ulong(r0) * 256ul + ulong(sc.x);
          #pragma unroll
          for (short j = 0; j < 4; ++j) {
            atomic_fetch_add_explicit(dst + o0 + j, f0[j], memory_order_relaxed);
            atomic_fetch_add_explicit(dst + o0 + 16 + j, f1[j], memory_order_relaxed);
          }
        }
        if (r1 < N) {
          const ulong o1 = kv_base + ulong(r1) * 256ul + ulong(sc.x);
          #pragma unroll
          for (short j = 0; j < 4; ++j) {
            atomic_fetch_add_explicit(dst + o1 + j, f0[4 + j], memory_order_relaxed);
            atomic_fetch_add_explicit(dst + o1 + 16 + j, f1[4 + j], memory_order_relaxed);
          }
        }
      };
      atomic_add_tile(dk_f32, k0, dk00, dk01);
      atomic_add_tile(dk_f32, k0 + 16, dk10, dk11);
      atomic_add_tile(dv_f32, k0, dv00, dv01);
      atomic_add_tile(dv_f32, k0 + 16, dv10, dv11);
    }

    m6_store_bias_16x32(dbias_h, q0, k0, N, sc, db0, db1);
  }

  for (int s = 0; s < S; ++s) {
    const ulong tsn_base = (t * S_u + ulong(s)) * N_u;
    device bf16* dq_ptr = d_qkvg + tsn_base * 1024ul + hd_off;
    if (S_MAX <= 2) {
      const frag_f32 od0 = (s == 0) ? dq0_s0 : dq0_s1;
      const frag_f32 od1 = (s == 0) ? dq1_s0 : dq1_s1;
      if (rq0 < N) {
        *(device bf16x4*)(dq_ptr + ulong(rq0) * 1024ul + sc.x) = m6_f4_to_bf4(float4(od0[0], od0[1], od0[2], od0[3]));
        *(device bf16x4*)(dq_ptr + ulong(rq0) * 1024ul + 16 + sc.x) = m6_f4_to_bf4(float4(od1[0], od1[1], od1[2], od1[3]));
      }
      if (rq1 < N) {
        *(device bf16x4*)(dq_ptr + ulong(rq1) * 1024ul + sc.x) = m6_f4_to_bf4(float4(od0[4], od0[5], od0[6], od0[7]));
        *(device bf16x4*)(dq_ptr + ulong(rq1) * 1024ul + 16 + sc.x) = m6_f4_to_bf4(float4(od1[4], od1[5], od1[6], od1[7]));
      }
    } else {
      if (rq0 < N) {
        *(device bf16x4*)(dq_ptr + ulong(rq0) * 1024ul + sc.x) = m6_f4_to_bf4(float4(dq_tg[sg][S_MAX > 2 ? s : 0][sc.y][sc.x], dq_tg[sg][S_MAX > 2 ? s : 0][sc.y][sc.x+1], dq_tg[sg][S_MAX > 2 ? s : 0][sc.y][sc.x+2], dq_tg[sg][S_MAX > 2 ? s : 0][sc.y][sc.x+3]));
        *(device bf16x4*)(dq_ptr + ulong(rq0) * 1024ul + 16 + sc.x) = m6_f4_to_bf4(float4(dq_tg[sg][S_MAX > 2 ? s : 0][sc.y][16+sc.x], dq_tg[sg][S_MAX > 2 ? s : 0][sc.y][17+sc.x], dq_tg[sg][S_MAX > 2 ? s : 0][sc.y][18+sc.x], dq_tg[sg][S_MAX > 2 ? s : 0][sc.y][19+sc.x]));
      }
      if (rq1 < N) {
        *(device bf16x4*)(dq_ptr + ulong(rq1) * 1024ul + sc.x) = m6_f4_to_bf4(float4(dq_tg[sg][S_MAX > 2 ? s : 0][sc.y+8][sc.x], dq_tg[sg][S_MAX > 2 ? s : 0][sc.y+8][sc.x+1], dq_tg[sg][S_MAX > 2 ? s : 0][sc.y+8][sc.x+2], dq_tg[sg][S_MAX > 2 ? s : 0][sc.y+8][sc.x+3]));
        *(device bf16x4*)(dq_ptr + ulong(rq1) * 1024ul + 16 + sc.x) = m6_f4_to_bf4(float4(dq_tg[sg][S_MAX > 2 ? s : 0][sc.y+8][16+sc.x], dq_tg[sg][S_MAX > 2 ? s : 0][sc.y+8][17+sc.x], dq_tg[sg][S_MAX > 2 ? s : 0][sc.y+8][18+sc.x], dq_tg[sg][S_MAX > 2 ? s : 0][sc.y+8][19+sc.x]));
      }
    }
  }
}

[[kernel]] void trunk_m6_msa_row_s2_bwd(
    const device bf16* qkvg        [[buffer(0)]],
    const device bf16* gb          [[buffer(1)]],
    const device bf16* out_gated   [[buffer(2)]],
    const device float* lse        [[buffer(3)]],
    const device bf16* d_attn      [[buffer(4)]],
    const device bf16* mask_bias   [[buffer(5)]],
    const device bf16* pair_bias   [[buffer(6)]],
    device bf16* d_qkvg            [[buffer(7)]],
    device bf16* d_pair_bias       [[buffer(8)]],
    device atomic_float* dk_f32    [[buffer(9)]],
    device atomic_float* dv_f32    [[buffer(10)]],
    constant MsaRowS4Params& p     [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  threadgroup bf16 p_tg[4][16][32];
  threadgroup bf16 ds_tg[4][16][32];
  threadgroup float dq_tg[4][1][1][1];
  threadgroup float lm_tg[4][2][16];
  threadgroup float li_tg[4][2][16];
  threadgroup float D_tg[4][2][16];
  m6_msa_row_s4_impl<4, 2>(
      qkvg, gb, out_gated, lse, d_attn, mask_bias, pair_bias,
      d_qkvg, d_pair_bias, dk_f32, dv_f32, p, tgid, sg, ushort(lane),
      p_tg, ds_tg, dq_tg, lm_tg, li_tg, D_tg);
}

[[kernel]] void trunk_m6_msa_row_s4_bwd(
    const device bf16* qkvg        [[buffer(0)]],
    const device bf16* gb          [[buffer(1)]],
    const device bf16* out_gated   [[buffer(2)]],
    const device float* lse        [[buffer(3)]],
    const device bf16* d_attn      [[buffer(4)]],
    const device bf16* mask_bias   [[buffer(5)]],
    const device bf16* pair_bias   [[buffer(6)]],
    device bf16* d_qkvg            [[buffer(7)]],
    device bf16* d_pair_bias       [[buffer(8)]],
    device atomic_float* dk_f32    [[buffer(9)]],
    device atomic_float* dv_f32    [[buffer(10)]],
    constant MsaRowS4Params& p     [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  threadgroup bf16 p_tg[2][16][32];
  threadgroup bf16 ds_tg[2][16][32];
  threadgroup float dq_tg[2][4][16][32];
  threadgroup float lm_tg[2][4][16];
  threadgroup float li_tg[2][4][16];
  threadgroup float D_tg[2][4][16];
  m6_msa_row_s4_impl<2, 4>(
      qkvg, gb, out_gated, lse, d_attn, mask_bias, pair_bias,
      d_qkvg, d_pair_bias, dk_f32, dv_f32, p, tgid, sg, ushort(lane),
      p_tg, ds_tg, dq_tg, lm_tg, li_tg, D_tg);
}

// ---------------------------------------------------------------------------
// (B) On-chip K=64 OPM fold backward for S <= 4 (1x d_opm read, zero tmp/d_tmp)
// ---------------------------------------------------------------------------
struct OpmFoldParams {
  int32_t T;
  int32_t S;
  int32_t N;
  int32_t num_sb;
};

[[kernel]] void trunk_m6_opm_fold_bwd(
    const device bf16* d_opm_raw [[buffer(0)]],
    const device bf16* left      [[buffer(1)]],
    const device bf16* right     [[buffer(2)]],
    const device bf16* w_ecf     [[buffer(3)]],
    device atomic_float* dL_spl  [[buffer(4)]],
    device atomic_float* dR_f32  [[buffer(5)]],
    constant OpmFoldParams& p    [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  const int j = int(tgid.x);
  const int z0 = int(tgid.y) * 64;
  const int t = int(tgid.z) / p.num_sb;
  const int sb = int(tgid.z) - t * p.num_sb;
  const int s_base = sb * 2;
  const int S = p.S;
  const int N = p.N;
  const ulong N_u = ulong(N);
  const ulong S_u = ulong(S);
  const int split = j & (kOpmSplits - 1);

  threadgroup bf16 tmp_j[64 * 64];    // [64_sa, 64_z] = 8 KiB
  threadgroup bf16 dO_tg[64 * 64];    // [64_i, 64_z]  = 8 KiB (reused for d_tmp)
  threadgroup bf16 L_tg[64 * 64];     // [64_i, 64_sa] = 8 KiB
  threadgroup float r_tg[64];         // [2, 32] = 256 B

  // Step 1: Load R[t, s_base..s_base+1, j, 0..31] and compute tmp_j[sa, zz].
  if (tid < 64u) {
    const int sl = int(tid >> 5);
    const int b = int(tid & 31u);
    const int s = s_base + sl;
    r_tg[tid] = (s < S) ? float(right[((ulong(t) * S_u + ulong(s)) * N_u + ulong(j)) * 32ul + ulong(b)]) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 128 threads: 2 threads per a/s_loc? 64 sa x 64 z = 4096 elems = 32 elems/thread.
  const int zz_base = int(tid & 15u) * 4;
  const int sa_base = int(tid >> 4) * 8;
  #pragma unroll
  for (int da = 0; da < 8; ++da) {
    const int sa = sa_base + da;
    const int sl = sa >> 5;
    const int a = sa & 31;
    const int s = s_base + sl;
    if (s < S) {
      float4 acc(0.0f);
      const ulong w_a_off = ulong(a) * 128ul + ulong(z0 + zz_base);
      const int r_off = sl * 32;
      for (int b = 0; b < 32; ++b) {
        const float rv = r_tg[r_off + b];
        const float4 wv = m6_bf4_to_f4(*(const device bf16x4*)(w_ecf + ulong(b) * 4096ul + w_a_off));
        acc += rv * wv;
      }
      *(threadgroup bf16x4*)(tmp_j + sa * 64 + zz_base) = m6_f4_to_bf4(acc);
    } else {
      *(threadgroup bf16x4*)(tmp_j + sa * 64 + zz_base) = bf16x4(bf16(0.0f));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const array<int32_t, 2> st64 = {1, 64};
  auto tO = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(dO_tg, dextents<int32_t, 2>(64, 64), st64);
  auto tL = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(L_tg, dextents<int32_t, 2>(64, 64), st64);
  auto tT = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(tmp_j, dextents<int32_t, 2>(64, 64), st64);

  constexpr auto desc_dt = matmul2d_descriptor(64, 64, 64, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_dl = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_dt, execution_simdgroups<4>> op_dt;
  matmul2d<desc_dl, execution_simdgroups<4>> op_dl;

  auto ct_dtmp = op_dt.get_destination_cooperative_tensor<decltype(tL), decltype(tO), float>();
  #pragma unroll
  for (uint16_t i = 0; i < ct_dtmp.get_capacity(); ++i) {
    if (ct_dtmp.is_valid_element(i)) ct_dtmp[i] = 0.0f;
  }

  const int num_ib = (N + 63) >> 6;
  const int j_grp = j >> 4;
  const ulong dO_t_base = ulong(t) * N_u * N_u * 128ul + ulong(j) * 128ul + ulong(z0);
  const ulong dL_spl_base = (ulong(split) * ulong(p.T) + ulong(t)) * S_u * N_u * 32ul;

  for (int blk = 0; blk < num_ib; ++blk) {
    const int i0 = ((blk + j_grp) % num_ib) * 64;
    // Coalesced load dO_tg[64, 64] (4 SGs x 16 rows x 128 B cache line).
    const int z_vec = int(lane) * 4;
    const bool z_in = (z_vec < 64);
    for (int ri = int(sg); ri < 64; ri += 4) {
      const int gi = i0 + ri;
      if (z_in) {
        const bf16x4 v = (gi < N)
            ? *(const device bf16x4*)(d_opm_raw + dO_t_base + ulong(gi) * N_u * 128ul + ulong(z_vec))
            : bf16x4(bf16(0.0f));
        *(threadgroup bf16x4*)(dO_tg + ri * 64 + z_vec) = v;
      }
      if (lane < 16u) {
        const int sl = int(lane) >> 3;
        const int a4 = int(lane & 7u) * 4;
        const int s = s_base + sl;
        const bf16x4 lv = (gi < N && s < S)
            ? *(const device bf16x4*)(left + ((ulong(t) * S_u + ulong(s)) * N_u + ulong(gi)) * 32ul + ulong(a4))
            : bf16x4(bf16(0.0f));
        *(threadgroup bf16x4*)(L_tg + ri * 64 + sl * 32 + a4) = lv;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op_dt.run(tL, tO, ct_dtmp);

    auto ct_dl = op_dl.get_destination_cooperative_tensor<decltype(tO), decltype(tT), float>();
    op_dl.run(tO, tT, ct_dl);

    #pragma unroll
    for (uint16_t i = 0; i < ct_dl.get_capacity(); ++i) {
      if (ct_dl.is_valid_element(i)) {
        const auto idx = ct_dl.get_multidimensional_index(i);
        const int sa = int(idx[0]);
        const int ri = int(idx[1]);
        const int sl = sa >> 5;
        const int a = sa & 31;
        const int s = s_base + sl;
        const int gi = i0 + ri;
        if (s < S && gi < N) {
          atomic_fetch_add_explicit(
              dL_spl + dL_spl_base + (ulong(s) * N_u + ulong(gi)) * 32ul + ulong(a),
              ct_dl[i], memory_order_relaxed);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Step 3: Store bf16(ct_dtmp) into dO_tg and contract with W_ecf -> dR_f32!
  #pragma unroll
  for (uint16_t i = 0; i < ct_dtmp.get_capacity(); ++i) {
    if (ct_dtmp.is_valid_element(i)) {
      const auto idx = ct_dtmp.get_multidimensional_index(i);
      dO_tg[int(idx[1]) * 64 + int(idx[0])] = bf16(ct_dtmp[i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 128 threads = 32 b's x 4 a-chunks (8 a's each, reduced with simd xor 1, 2).
  const int b = int(tid >> 2);
  const int ac = int(tid & 3u);
  const int a0 = ac * 8;
  for (int sl = 0; sl < 2; ++sl) {
    const int s = s_base + sl;
    if (s >= S) break;
    float acc = 0.0f;
    for (int da = 0; da < 8; ++da) {
      const int a = a0 + da;
      const ulong w_off = ulong(b) * 4096ul + ulong(a) * 128ul + ulong(z0);
      const int dt_off = (sl * 32 + a) * 64;
      #pragma unroll
      for (int zz = 0; zz < 64; zz += 4) {
        const float4 dv = m6_bf4_to_f4(*(const threadgroup bf16x4*)(dO_tg + dt_off + zz));
        const float4 wv = m6_bf4_to_f4(*(const device bf16x4*)(w_ecf + w_off + ulong(zz)));
        acc += dot(dv, wv);
      }
    }
    acc += simd_shuffle_xor(acc, ushort(1));
    acc += simd_shuffle_xor(acc, ushort(2));
    if (ac == 0) {
      atomic_fetch_add_explicit(
          dR_f32 + ((ulong(t) * S_u + ulong(s)) * N_u + ulong(j)) * 32ul + ulong(b),
          acc, memory_order_relaxed);
    }
  }
}

struct OpmEpiParams {
  int32_t T;
  int32_t S;
  int32_t N;
  int32_t mask_batched;
};

// Reduce dL_split[8, T, S, N, 32] + dR_f32[T, S, N, 32] -> bf16 masked d_lr[T, S, N, 64]
kernel void trunk_m6_opm_fold_epilogue(
    const device float* dL_spl   [[buffer(0)]],
    const device float* dR_f32   [[buffer(1)]],
    const device float* msa_mask [[buffer(2)]],
    device bf16* d_lr            [[buffer(3)]],
    constant OpmEpiParams& p     [[buffer(4)]],
    uint tid                     [[thread_position_in_grid]]) {
  const ulong total = ulong(p.T) * ulong(p.S) * ulong(p.N) * 8ul;
  if (ulong(tid) >= total) return;
  const ulong row = ulong(tid) >> 3;
  const ulong c4 = ulong(tid & 7u) << 2;
  const ulong sn_stride = ulong(p.S) * ulong(p.N);
  const ulong t = row / sn_stride;
  const ulong sn = row - t * sn_stride;
  const ulong t_m = p.mask_batched ? t : 0ul;
  const float mv = msa_mask[t_m * sn_stride + sn];

  float4 dl(0.0f);
  const ulong spl_stride = ulong(p.T) * sn_stride * 32ul;
  const ulong row32 = row * 32ul + c4;
  #pragma unroll
  for (int sp = 0; sp < kOpmSplits; ++sp) {
    dl += *(const device float4*)(dL_spl + ulong(sp) * spl_stride + row32);
  }
  const float4 dr = *(const device float4*)(dR_f32 + row32);
  const float4 dl_bf = m6_bf4_to_f4(m6_f4_to_bf4(dl));
  const float4 dr_bf = m6_bf4_to_f4(m6_f4_to_bf4(dr));
  *(device bf16x4*)(d_lr + row * 64ul + c4) = m6_f4_to_bf4(dl_bf * mv);
  *(device bf16x4*)(d_lr + row * 64ul + 32ul + c4) = m6_f4_to_bf4(dr_bf * mv);
}
)MSL";

// ============================================================================
// Wave M11-1 Backward Fused Kernels (100% lossless BF16xBF16->FP32,
// relaxed_precision=false, exact precise::exp, ZERO d_opm_raw DRAM traffic!):
//   1. m11_bwd_opm_right_ecf_t: tmp_j[T, N, 64, 128] = right @ w_ecf
//   2. m11_bwd_opm_post_dl_dt: fuses OpmPostLnProj8Bwd + dL (zero atomics!) +
//      d_tmp_f32 (low-contention atomic across ceil(N/64) blocks over 6-25 MiB)
//   3. m11_bwd_opm_dr_dl_epi: contracts d_tmp_f32 -> bf16 @ w_ecf^T + reduces
//      dL_spl -> masked d_lr[T, 2, N, 64]
//   4. m11_bwd_mt_res_ln: SRAM-fused MsaTrans (C=256, H=1024) + ResLnBackward
//   5. m11_bwd_mc2_fused: 1-dispatch MsaCol2 bwd (w_o^T + collapse + w_qkvg^T +
//      masked_res_ln_bwd, zero d_mc_wa / d_qkvg / d_ln_mc DRAM traffic!)
// ============================================================================
const std::string kM11MsaOpmBwdMslSrc = R"MSL(
#include <metal_stdlib>
#include <metal_atomic>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

using bf16 = bfloat;
using bf16x4 = vec<bf16, 4>;

inline float4 m11b_bf4_to_f4(bf16x4 v) {
  return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}
inline bf16x4 m11b_f4_to_bf4(float4 v) {
  return bf16x4(bf16(v[0]), bf16(v[1]), bf16(v[2]), bf16(v[3]));
}
inline float4 m11b_round_bf4(float4 v) {
  return m11b_bf4_to_f4(m11b_f4_to_bf4(v));
}
inline float m11b_sigmoid_f32(float z) {
  if (z >= 0.0f) return 1.0f / (1.0f + metal::precise::exp(-z));
  float e = metal::precise::exp(z);
  return e / (1.0f + e);
}
inline short2 m11b_ct32_coord(uint lane) {
  const ushort qid = ushort(lane) >> 2;
  const short sy = short((qid & 4) | ((lane >> 1) & 3));
  const short sx = short(((qid & 2) | (lane & 1)) * 4);
  return short2(sx, sy);
}

kernel void m11b_zero_f32(
    device float* dst [[buffer(0)]],
    constant ulong& count [[buffer(1)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong base = ulong(tid) * 4ul;
  if (base >= count) return;
  if (base + 4ul <= count) {
    *(device float4*)(dst + base) = float4(0.0f);
  } else {
    for (ulong i = 0; base + i < count; ++i) dst[base + i] = 0.0f;
  }
}

// ---------------------------------------------------------------------------
// 6. m11_bwd_opm_fold_fused_j (S=2, v2):
//    Per-(j, t) TG, BM_i=32, 28.25 KiB TG SRAM (tmp_j[64,128] + dO_tg[32,128]
//    + L_tg[32,64] + r_tg[64]).
//    ZERO d_opm_raw, ZERO tmp_j DRAM, ZERO d_tmp_f32 DRAM, ZERO d_tmp atomics,
//    ZERO dR_f32 atomics! 2x fewer w_ecf loads in Step 1 (shared across s=0,1).
// ---------------------------------------------------------------------------
struct M11BwdOpmFoldJParams {
  int32_t T;
  int32_t N;
  int32_t splits;
  int32_t mask_batched;
  int32_t inv_norm_batched;
  float eps;
  uint64_t off_w_ecf;
  uint64_t off_zln_s;
  uint64_t off_feat_2d_w;
};

template <bool EMIT_PAIR_BWD>
inline void m11_bwd_opm_fold_fused_j_impl(
    const device bf16* d_pair_in,
    const device bf16* d_bias,
    const device bf16* pair_ref,
    const device float* opm_inv_norm,
    const device bf16* lr_4d,
    const device float* msa_mask,
    const device bf16* bf16_slab,
    const device float* f32_slab,
    device bf16* d_pair_out,
    device atomic_float* dL_spl,
    device bf16* d_lr,
    constant M11BwdOpmFoldJParams& p,
    threadgroup bf16* tmp_j,
    threadgroup bf16* dO_tg,
    threadgroup bf16* L_tg,
    threadgroup float* r_tg,
    uint3 tg_pos,
    uint tid,
    uint sg,
    uint lane) {
  const int N = p.N;
  const ulong N_u = ulong(N);
  const ulong M = N_u * N_u;
  const int j = int(tg_pos.x);
  const ulong t = ulong(tg_pos.y);
  const device bf16* w_ecf = bf16_slab + p.off_w_ecf;

  // Step 1: load right[t, 0..1, j, 0..31] and build tmp_j[64_sa, 128_z] in SRAM.
  if (tid < 64u) {
    const uint s = tid >> 5;
    const uint b = tid & 31u;
    r_tg[tid] = float(lr_4d[((t * 2ul + ulong(s)) * N_u + ulong(j)) * 64ul + 32ul + ulong(b)]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint z4 = lane * 4u;  // 0..124
  for (int ak = 0; ak < 8; ++ak) {
    const int a = int(sg) * 8 + ak;
    float4 acc0(0.0f), acc1(0.0f);
    const ulong a_off = ulong(a) * 128ul + ulong(z4);
    for (int b = 0; b < 32; ++b) {
      const float4 wv = m11b_bf4_to_f4(*(const device bf16x4*)(w_ecf + ulong(b) * 4096ul + a_off));
      acc0 += r_tg[b] * wv;
      acc1 += r_tg[32 + b] * wv;
    }
    *(threadgroup bf16x4*)(tmp_j + a * 128 + int(z4)) = m11b_f4_to_bf4(acc0);
    *(threadgroup bf16x4*)(tmp_j + (32 + a) * 128 + int(z4)) = m11b_f4_to_bf4(acc1);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float4 z_s(0.0f);
  float4 fw0a(0.0f), fw0b(0.0f), fw1a(0.0f), fw1b(0.0f);
  float4 fw2a(0.0f), fw2b(0.0f), fw3a(0.0f), fw3b(0.0f);
  if constexpr (EMIT_PAIR_BWD) {
    z_s = *(const device float4*)(f32_slab + p.off_zln_s + z4);
    const device bf16* wp = bf16_slab + p.off_feat_2d_w + ulong(z4) * 8ul;
    fw0a = m11b_bf4_to_f4(*(const device bf16x4*)(wp + 0));
    fw0b = m11b_bf4_to_f4(*(const device bf16x4*)(wp + 4));
    fw1a = m11b_bf4_to_f4(*(const device bf16x4*)(wp + 8));
    fw1b = m11b_bf4_to_f4(*(const device bf16x4*)(wp + 12));
    fw2a = m11b_bf4_to_f4(*(const device bf16x4*)(wp + 16));
    fw2b = m11b_bf4_to_f4(*(const device bf16x4*)(wp + 20));
    fw3a = m11b_bf4_to_f4(*(const device bf16x4*)(wp + 24));
    fw3b = m11b_bf4_to_f4(*(const device bf16x4*)(wp + 28));
  }

  auto tT = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      tmp_j, dextents<int32_t, 2>(128, 64), array<int32_t, 2>{1, 128});
  auto tO = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      dO_tg, dextents<int32_t, 2>(128, 32), array<int32_t, 2>{1, 128});
  auto tL = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      L_tg, dextents<int32_t, 2>(64, 32), array<int32_t, 2>{1, 64});

  constexpr auto d_dt_mul = matmul2d_descriptor(
      32, 32, 32, true, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_dt_mac = matmul2d_descriptor(
      32, 32, 32, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto d_dl_mul = matmul2d_descriptor(
      32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<d_dt_mul, execution_simdgroup> op_dt_mul;
  matmul2d<d_dt_mac, execution_simdgroup> op_dt_mac;
  matmul2d<d_dl_mul, execution_simdgroup> op_dl_mul;

  const int sg_sa = int(sg >> 1) * 32;
  const int sg_z = int(sg & 1u) * 64;
  const int sg_k = sg_z;
  const int s_out = int(sg >> 1);
  auto sL = tL.template slice<32, 32>(sg_sa, 0);
  auto sO0 = tO.template slice<32, 32>(sg_z, 0);
  auto sO1 = tO.template slice<32, 32>(sg_z + 32, 0);
  auto dt0 = op_dt_mul.template get_destination_cooperative_tensor<decltype(sL), decltype(sO0), float>();
  auto dt1 = op_dt_mul.template get_destination_cooperative_tensor<decltype(sL), decltype(sO1), float>();

  auto sO_dl = tO.template slice<64, 32>(sg_k, 0);
  auto sT_dl = tT.template slice<64, 32>(sg_k, sg_sa);

  const short2 sc = m11b_ct32_coord(lane);
  const int sx = int(sc.x), sy = int(sc.y);
  const ulong t_pair_off = t * M * 128ul;
  const ulong t_inv_off = (p.inv_norm_batched ? t : 0ul) * M;
  const int sp = j % p.splits;
  const ulong spl_stride = ulong(p.T) * 2ul * N_u * 32ul;
  const ulong dl_base = ulong(sp) * spl_stride + (t * 2ul + ulong(s_out)) * N_u * 32ul;
  const int num_i32 = (N + 31) >> 5;
  const int j_grp = j >> 4;

  // Step 2: loop i0 in staggered 32-row chunks; keep d_tmp 100% in registers!
  for (int blk = 0; blk < num_i32; ++blk) {
    const int i0 = ((blk + j_grp) % num_i32) * 32;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int lr = int(sg) * 8 + k;
      const int gi = i0 + lr;
      if (gi < N) {
        const ulong row = ulong(gi) * N_u + ulong(j);
        const ulong off = t_pair_off + row * 128ul + ulong(z4);
        const float inv_n = opm_inv_norm[t_inv_off + row];
        float4 d_pv = m11b_bf4_to_f4(*(const device bf16x4*)(d_pair_in + off));
        if constexpr (EMIT_PAIR_BWD) {
          const float4 db_lo = float4(
              float(d_bias[(t * 8ul + 0ul) * M + row]),
              float(d_bias[(t * 8ul + 1ul) * M + row]),
              float(d_bias[(t * 8ul + 2ul) * M + row]),
              float(d_bias[(t * 8ul + 3ul) * M + row]));
          const float4 db_hi = float4(
              float(d_bias[(t * 8ul + 4ul) * M + row]),
              float(d_bias[(t * 8ul + 5ul) * M + row]),
              float(d_bias[(t * 8ul + 6ul) * M + row]),
              float(d_bias[(t * 8ul + 7ul) * M + row]));
          const float4 d_zln = float4(
              dot(db_lo, fw0a) + dot(db_hi, fw0b),
              dot(db_lo, fw1a) + dot(db_hi, fw1b),
              dot(db_lo, fw2a) + dot(db_hi, fw2b),
              dot(db_lo, fw3a) + dot(db_hi, fw3b));
          const float4 pv = m11b_bf4_to_f4(*(const device bf16x4*)(pair_ref + off));
          const float sum = (pv[0] + pv[1]) + (pv[2] + pv[3]);
          const float mean = simd_sum(sum) * (1.0f / 128.0f);
          const float4 d = pv - mean;
          const float sq = (d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3]);
          const float rstd = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
          const float4 xhat = d * rstd;
          const float4 gs = d_zln * z_s;
          const float c1 = simd_sum((gs[0] + gs[1]) + (gs[2] + gs[3])) * (1.0f / 128.0f);
          const float c2 = simd_sum((gs[0] * xhat[0] + gs[1] * xhat[1]) +
                                    (gs[2] * xhat[2] + gs[3] * xhat[3])) * (1.0f / 128.0f);
          d_pv += rstd * (gs - c1 - xhat * c2);
          *(device bf16x4*)(d_pair_out + off) = m11b_f4_to_bf4(d_pv);
        }
        *(threadgroup bf16x4*)(dO_tg + lr * 128 + int(z4)) = m11b_f4_to_bf4(d_pv * inv_n);
        if (lane < 16u) {
          const uint sl = lane >> 3;
          const uint a4 = (lane & 7u) * 4u;
          *(threadgroup bf16x4*)(L_tg + lr * 64 + int(sl * 32u + a4)) =
              *(const device bf16x4*)(lr_4d + ((t * 2ul + ulong(sl)) * N_u + ulong(gi)) * 64ul + ulong(a4));
        }
      } else {
        *(threadgroup bf16x4*)(dO_tg + lr * 128 + int(z4)) = bf16x4(bf16(0.0f));
        if (lane < 16u) {
          const uint sl = lane >> 3;
          const uint a4 = (lane & 7u) * 4u;
          *(threadgroup bf16x4*)(L_tg + lr * 64 + int(sl * 32u + a4)) = bf16x4(bf16(0.0f));
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (blk == 0) {
      op_dt_mul.run(sL, sO0, dt0);
      op_dt_mul.run(sL, sO1, dt1);
    } else {
      op_dt_mac.run(sL, sO0, dt0);
      op_dt_mac.run(sL, sO1, dt1);
    }

    auto dl_acc = op_dl_mul.template get_destination_cooperative_tensor<decltype(sO_dl), decltype(sT_dl), float>();
    op_dl_mul.run(sO_dl, sT_dl, dl_acc);

    auto at_dl = [&](ushort base, int r_off, int c_off) {
      const int gi = i0 + sy + r_off;
      if (gi >= N) return;
      const ulong off = dl_base + ulong(gi) * 32ul + ulong(c_off);
      #pragma unroll
      for (short e = 0; e < 4; ++e) {
        atomic_fetch_add_explicit(dL_spl + off + ulong(e), dl_acc[base + e], memory_order_relaxed);
      }
    };
    at_dl(0, 0, sx); at_dl(8, 0, sx + 16);
    at_dl(4, 8, sx); at_dl(12, 8, sx + 16);
    at_dl(16, 16, sx); at_dl(24, 16, sx + 16);
    at_dl(20, 24, sx); at_dl(28, 24, sx + 16);

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Step 3: write bf16(d_tmp) into tmp_j[64, 128] SRAM and contract @ w_ecf^T -> d_lr[right]!
  auto st_dt = [&](const thread decltype(dt0)& acc, int z_off) {
    auto st4 = [&](ushort base, int r_off, int c_off) {
      *(threadgroup bf16x4*)(tmp_j + (sg_sa + sy + r_off) * 128 + z_off + c_off) =
          m11b_f4_to_bf4(float4(acc[base + 0], acc[base + 1], acc[base + 2], acc[base + 3]));
    };
    st4(0, 0, sx); st4(8, 0, sx + 16);
    st4(4, 8, sx); st4(12, 8, sx + 16);
    st4(16, 16, sx); st4(24, 16, sx + 16);
    st4(20, 24, sx); st4(28, 24, sx + 16);
  };
  st_dt(dt0, sg_z);
  st_dt(dt1, sg_z + 32);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong t_m = p.mask_batched ? t : 0ul;
  const ulong b_base = ulong(sg) * 8ul;
  for (int s = 0; s < 2; ++s) {
    const float mv = msa_mask[(t_m * 2ul + ulong(s)) * N_u + ulong(j)];
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    for (uint a = 0; a < 32u; ++a) {
      const ulong az = ulong(a) * 128ul + ulong(z4);
      const float4 dv = m11b_bf4_to_f4(*(const threadgroup bf16x4*)(tmp_j + (uint(s) * 32u + a) * 128u + z4));
      acc0 += dot(dv, m11b_bf4_to_f4(*(const device bf16x4*)(w_ecf + (b_base + 0ul) * 4096ul + az)));
      acc1 += dot(dv, m11b_bf4_to_f4(*(const device bf16x4*)(w_ecf + (b_base + 1ul) * 4096ul + az)));
      acc2 += dot(dv, m11b_bf4_to_f4(*(const device bf16x4*)(w_ecf + (b_base + 2ul) * 4096ul + az)));
      acc3 += dot(dv, m11b_bf4_to_f4(*(const device bf16x4*)(w_ecf + (b_base + 3ul) * 4096ul + az)));
      acc4 += dot(dv, m11b_bf4_to_f4(*(const device bf16x4*)(w_ecf + (b_base + 4ul) * 4096ul + az)));
      acc5 += dot(dv, m11b_bf4_to_f4(*(const device bf16x4*)(w_ecf + (b_base + 5ul) * 4096ul + az)));
      acc6 += dot(dv, m11b_bf4_to_f4(*(const device bf16x4*)(w_ecf + (b_base + 6ul) * 4096ul + az)));
      acc7 += dot(dv, m11b_bf4_to_f4(*(const device bf16x4*)(w_ecf + (b_base + 7ul) * 4096ul + az)));
    }
    acc0 = simd_sum(acc0); acc1 = simd_sum(acc1); acc2 = simd_sum(acc2); acc3 = simd_sum(acc3);
    acc4 = simd_sum(acc4); acc5 = simd_sum(acc5); acc6 = simd_sum(acc6); acc7 = simd_sum(acc7);
    if (lane < 8u) {
      float v = 0.0f;
      if (lane == 0u) v = acc0;
      else if (lane == 1u) v = acc1;
      else if (lane == 2u) v = acc2;
      else if (lane == 3u) v = acc3;
      else if (lane == 4u) v = acc4;
      else if (lane == 5u) v = acc5;
      else if (lane == 6u) v = acc6;
      else v = acc7;
      d_lr[((t * 2ul + ulong(s)) * N_u + ulong(j)) * 64ul + 32ul + b_base + ulong(lane)] =
          bf16(float(bf16(v)) * mv);
    }
  }
}

kernel void m11_bwd_opm_fold_fused_j_0(
    const device bf16* d_pair_in [[buffer(0)]],
    const device bf16* d_bias [[buffer(1)]],
    const device bf16* pair_ref [[buffer(2)]],
    const device float* opm_inv_norm [[buffer(3)]],
    const device bf16* lr_4d [[buffer(4)]],
    const device float* msa_mask [[buffer(5)]],
    const device bf16* bf16_slab [[buffer(6)]],
    const device float* f32_slab [[buffer(7)]],
    device bf16* d_pair_out [[buffer(8)]],
    device atomic_float* dL_spl [[buffer(9)]],
    device bf16* d_lr [[buffer(10)]],
    constant M11BwdOpmFoldJParams& p [[buffer(11)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bf16 tmp_j[64 * 128];
  threadgroup bf16 dO_tg[32 * 128];
  threadgroup bf16 L_tg[32 * 64];
  threadgroup float r_tg[64];
  m11_bwd_opm_fold_fused_j_impl<false>(
      d_pair_in, d_bias, pair_ref, opm_inv_norm, lr_4d, msa_mask, bf16_slab, f32_slab,
      d_pair_out, dL_spl, d_lr, p, tmp_j, dO_tg, L_tg, r_tg, tg_pos, tid, sg, lane);
}

kernel void m11_bwd_opm_fold_fused_j_1(
    const device bf16* d_pair_in [[buffer(0)]],
    const device bf16* d_bias [[buffer(1)]],
    const device bf16* pair_ref [[buffer(2)]],
    const device float* opm_inv_norm [[buffer(3)]],
    const device bf16* lr_4d [[buffer(4)]],
    const device float* msa_mask [[buffer(5)]],
    const device bf16* bf16_slab [[buffer(6)]],
    const device float* f32_slab [[buffer(7)]],
    device bf16* d_pair_out [[buffer(8)]],
    device atomic_float* dL_spl [[buffer(9)]],
    device bf16* d_lr [[buffer(10)]],
    constant M11BwdOpmFoldJParams& p [[buffer(11)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bf16 tmp_j[64 * 128];
  threadgroup bf16 dO_tg[32 * 128];
  threadgroup bf16 L_tg[32 * 64];
  threadgroup float r_tg[64];
  m11_bwd_opm_fold_fused_j_impl<true>(
      d_pair_in, d_bias, pair_ref, opm_inv_norm, lr_4d, msa_mask, bf16_slab, f32_slab,
      d_pair_out, dL_spl, d_lr, p, tmp_j, dO_tg, L_tg, r_tg, tg_pos, tid, sg, lane);
}

kernel void m11_bwd_opm_dl_epi(
    const device float* dL_spl [[buffer(0)]],
    const device float* msa_mask [[buffer(1)]],
    device bf16* d_lr [[buffer(2)]],
    constant M11BwdOpmFoldJParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong N_u = ulong(p.N);
  const ulong total = ulong(p.T) * 2ul * N_u * 8ul;
  if (ulong(tid) >= total) return;
  const ulong row = ulong(tid) >> 3;
  const ulong c4 = ulong(tid & 7u) << 2;
  const ulong sn_stride = 2ul * N_u;
  const ulong t = row / sn_stride;
  const ulong sn = row - t * sn_stride;
  const ulong t_m = p.mask_batched ? t : 0ul;
  const float mv = msa_mask[t_m * sn_stride + sn];
  float4 dl(0.0f);
  const ulong spl_stride = ulong(p.T) * sn_stride * 32ul;
  const ulong row32 = row * 32ul + c4;
  for (int sp = 0; sp < p.splits; ++sp) {
    dl += *(const device float4*)(dL_spl + ulong(sp) * spl_stride + row32);
  }
  const float4 dl_bf = m11b_bf4_to_f4(m11b_f4_to_bf4(dl));
  *(device bf16x4*)(d_lr + row * 64ul + c4) = m11b_f4_to_bf4(dl_bf * mv);
}
)MSL";

struct MsaCol2LnBwdParams {
  int32_t T;
  int32_t N;
  int32_t mask_batched;
  float eps;
};

struct MsaRowS4Params {
  int32_t T;
  int32_t S;
  int32_t N;
  int32_t mask_batched;
};

struct OpmFoldParams {
  int32_t T;
  int32_t S;
  int32_t N;
  int32_t num_sb;
};

struct OpmEpiParams {
  int32_t T;
  int32_t S;
  int32_t N;
  int32_t mask_batched;
};

struct M11BwdOpmFoldJParams {
  int32_t T;
  int32_t N;
  int32_t splits;
  int32_t mask_batched;
  int32_t inv_norm_batched;
  float eps;
  uint64_t off_w_ecf;
  uint64_t off_zln_s;
  uint64_t off_feat_2d_w;
};

struct MsaDropBwdParams {
  int32_t T;
  int32_t S;
  int32_t N;
  int32_t mask_batched;
  float drop_rate;
  int32_t use_mask_u8;
  uint64_t rng_slot_idx;
  uint64_t rng_t_stride;
};

struct MsaColBwdParams {
  int32_t T;
  int32_t N;
  int32_t mask_batched;
  int32_t _pad;
  uint64_t off_gb;
};

struct OpmPostBwdParams {
  int32_t T;
  int32_t N;
  int32_t emit_opm_raw;
  int32_t inv_norm_batched;
  float eps;
  float _pad;
  uint64_t off_zln_s;
  uint64_t off_feat_2d_w;
};

struct Proj8FwdParams {
  int32_t T;
  int32_t N;
  float eps;
  float _pad;
  uint64_t off_zln_s;
  uint64_t off_zln_o;
  uint64_t off_feat_2d_w;
};

inline mx::array EnsureMsaBwdAligned(mlx::core::metal::CommandEncoder& enc,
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
    auto* copy_pso = GetOrCompileKernel(s, "evo_trunk_msa_bwd_v1",
                                        kMsaBwdMslSrc,
                                        "trunk_msa_bwd_copy_bytes");
    SetPso(enc, copy_pso);
    enc.set_input_array(a, 0);
    enc.set_output_array(tmp, 1);
    SetBytes(enc, &nbytes, sizeof(nbytes), 2);
    Dispatch1D(enc, static_cast<unsigned long>((nbytes + 3ul) / 4ul), 256);
    enc.barrier();
  }
  temps.push_back(tmp);
  return tmp;
}

class MsaAlignOffsetPrimitive : public ZeroCopyPrimitive {
 public:
  MsaAlignOffsetPrimitive(mx::Stream s, size_t align_bytes)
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
      auto* copy_pso = GetOrCompileKernel(stream(), "evo_trunk_msa_bwd_v1",
                                          kMsaBwdMslSrc,
                                          "trunk_msa_bwd_copy_bytes");
      SetPso(enc, copy_pso);
      enc.set_input_array(a, 0);
      enc.set_output_array(outputs[0], 1);
      SetBytes(enc, &nbytes, sizeof(nbytes), 2);
      Dispatch1D(enc, static_cast<unsigned long>((nbytes + 3ul) / 4ul), 256);
    }
  }

  const char* name() const override { return "TrunkMsaBwdAlignOffset"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const MsaAlignOffsetPrimitive*>(&other);
    return o && align_bytes_ == o->align_bytes_;
  }

 private:
  size_t align_bytes_;
};

inline mx::array AlignOffset0(const mx::array& a, size_t align_bytes) {
  mx::array c = mx::contiguous(a);
  if (c.size() == 0) return c;
  if (c.is_available() &&
      (static_cast<size_t>(c.offset()) & (align_bytes - 1)) == 0) {
    return c;
  }
  return mx::array::make_arrays(
      {c.shape()}, {c.dtype()},
      std::make_shared<MsaAlignOffsetPrimitive>(
          mx::default_stream(mx::Device::gpu), align_bytes),
      {c})[0];
}

class MsaDropResAddBwdPrimitive : public ZeroCopyPrimitive {
 public:
  MsaDropResAddBwdPrimitive(mx::Stream s, MsaDropBwdParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureMsaBwdAligned(enc, stream(), inputs[0], 8, temps);
    mx::array a1 = EnsureMsaBwdAligned(enc, stream(), inputs[1], 2, temps);
    mx::array a2 = EnsureMsaBwdAligned(enc, stream(), inputs[2], 4, temps);
    auto* pso = GetOrCompileKernel(stream(), "evo_trunk_msa_bwd_v1",
                                   kMsaBwdMslSrc, "trunk_msa_drop_res_add_bwd");
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_input_array(a2, 2);
    enc.set_output_array(outputs[0], 3);
    SetBytes(enc, &p_, sizeof(p_), 4);
    const unsigned long work = static_cast<unsigned long>(p_.T) *
                               static_cast<unsigned long>(p_.S) *
                               static_cast<unsigned long>(p_.N) * 64ul;
    Dispatch1D(enc, work, 256);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TrunkMsaDropResAddBwd"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const MsaDropResAddBwdPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  MsaDropBwdParams p_;
};

class MsaCol1GateBwdPrimitive : public ZeroCopyPrimitive {
 public:
  MsaCol1GateBwdPrimitive(mx::Stream s, MsaColBwdParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureMsaBwdAligned(enc, stream(), inputs[0], 8, temps);
    mx::array a1 = EnsureMsaBwdAligned(enc, stream(), inputs[1], 8, temps);
    mx::array a2 = EnsureMsaBwdAligned(enc, stream(), inputs[2], 8, temps);
    auto* pso = GetOrCompileKernel(stream(), "evo_trunk_msa_bwd_v1",
                                   kMsaBwdMslSrc, "trunk_msa_col1_gate_bwd");
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_input_array(a2, 2);
    enc.set_output_array(outputs[0], 3);
    SetBytes(enc, &p_, sizeof(p_), 4);
    const unsigned long work =
        static_cast<unsigned long>(p_.T) * static_cast<unsigned long>(p_.N) *
        64ul;
    Dispatch1D(enc, work, 256);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TrunkMsaCol1GateBwd"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const MsaCol1GateBwdPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  MsaColBwdParams p_;
};

class MsaCol2CollapseBwdPrimitive : public ZeroCopyPrimitive {
 public:
  MsaCol2CollapseBwdPrimitive(mx::Stream s, MsaColBwdParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureMsaBwdAligned(enc, stream(), inputs[0], 2, temps);
    mx::array a1 = EnsureMsaBwdAligned(enc, stream(), inputs[1], 2, temps);
    mx::array a2 = EnsureMsaBwdAligned(enc, stream(), inputs[2], 2, temps);
    mx::array a3 = EnsureMsaBwdAligned(enc, stream(), inputs[3], 2, temps);
    auto* pso = GetOrCompileKernel(stream(), "evo_trunk_msa_bwd_v1",
                                   kMsaBwdMslSrc,
                                   "trunk_msa_col2_collapse_bwd");
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_input_array(a2, 2);
    enc.set_input_array(a3, 3);
    enc.set_output_array(outputs[0], 4);
    SetBytes(enc, &p_, sizeof(p_), 5);
    const unsigned long total = static_cast<unsigned long>(p_.N) * 8ul;
    DispatchThreadgroups(enc, (total + 7ul) / 8ul,
                         static_cast<unsigned long>(p_.T), 1, 256, 1, 1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TrunkMsaCol2CollapseBwd"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const MsaCol2CollapseBwdPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  MsaColBwdParams p_;
};

class OpmPostLnProj8BwdPrimitive : public ZeroCopyPrimitive {
 public:
  OpmPostLnProj8BwdPrimitive(mx::Stream s, OpmPostBwdParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureMsaBwdAligned(enc, stream(), inputs[0], 8, temps);
    mx::array a1 = EnsureMsaBwdAligned(enc, stream(), inputs[1], 2, temps);
    mx::array a2 = EnsureMsaBwdAligned(enc, stream(), inputs[2], 8, temps);
    mx::array a3 = EnsureMsaBwdAligned(enc, stream(), inputs[3], 4, temps);
    mx::array a4 = EnsureMsaBwdAligned(enc, stream(), inputs[4], 8, temps);
    mx::array a5 = EnsureMsaBwdAligned(enc, stream(), inputs[5], 16, temps);
    auto* pso = GetOrCompileKernel(stream(), "evo_trunk_msa_bwd_v1",
                                   kMsaBwdMslSrc,
                                   "trunk_opm_post_ln_proj8_bwd");
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_input_array(a2, 2);
    enc.set_input_array(a3, 3);
    enc.set_input_array(a4, 4);
    enc.set_input_array(a5, 5);
    enc.set_output_array(outputs[0], 6);
    enc.set_output_array(outputs[1], 7);
    SetBytes(enc, &p_, sizeof(p_), 8);
    const unsigned long M =
        static_cast<unsigned long>(p_.N) * static_cast<unsigned long>(p_.N);
    DispatchThreadgroups(enc, (M + 7ul) / 8ul,
                         static_cast<unsigned long>(p_.T), 1, 256, 1, 1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TrunkOpmPostLnProj8Bwd"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const OpmPostLnProj8BwdPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  OpmPostBwdParams p_;
};

class Proj8FwdPrimitive : public ZeroCopyPrimitive {
 public:
  Proj8FwdPrimitive(mx::Stream s, Proj8FwdParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureMsaBwdAligned(enc, stream(), inputs[0], 8, temps);
    mx::array a1 = EnsureMsaBwdAligned(enc, stream(), inputs[1], 8, temps);
    mx::array a2 = EnsureMsaBwdAligned(enc, stream(), inputs[2], 16, temps);
    auto* pso = GetOrCompileKernel(stream(), "evo_trunk_msa_bwd_v1",
                                   kMsaBwdMslSrc, "trunk_msa_bwd_zln_proj8");
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_input_array(a2, 2);
    enc.set_output_array(outputs[0], 3);
    SetBytes(enc, &p_, sizeof(p_), 4);
    const unsigned long M =
        static_cast<unsigned long>(p_.N) * static_cast<unsigned long>(p_.N);
    DispatchThreadgroups(enc, (M + 7ul) / 8ul,
                         static_cast<unsigned long>(p_.T), 1, 256, 1, 1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TrunkProj8Fwd"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const Proj8FwdPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  Proj8FwdParams p_;
};

class MsaCol1GateBwdVgPrimitive : public ZeroCopyPrimitive {
 public:
  MsaCol1GateBwdVgPrimitive(mx::Stream s, MsaColBwdParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureMsaBwdAligned(enc, stream(), inputs[0], 8, temps);
    mx::array a1 = EnsureMsaBwdAligned(enc, stream(), inputs[1], 8, temps);
    mx::array a2 = EnsureMsaBwdAligned(enc, stream(), inputs[2], 8, temps);
    auto* pso = GetOrCompileKernel(stream(), "evo_trunk_msa_bwd_v1",
                                   kMsaBwdMslSrc, "trunk_msa_col1_gate_bwd_vg");
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_input_array(a2, 2);
    enc.set_output_array(outputs[0], 3);
    SetBytes(enc, &p_, sizeof(p_), 4);
    const unsigned long work =
        static_cast<unsigned long>(p_.T) * static_cast<unsigned long>(p_.N) *
        64ul;
    Dispatch1D(enc, work, 256);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TrunkMsaCol1GateBwdVg"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const MsaCol1GateBwdVgPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  MsaColBwdParams p_;
};

class MsaCol2MaskedResLnBwdPrimitive : public ZeroCopyPrimitive {
 public:
  MsaCol2MaskedResLnBwdPrimitive(mx::Stream s, MsaCol2LnBwdParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureMsaBwdAligned(enc, stream(), inputs[0], 8, temps);
    mx::array a1 = EnsureMsaBwdAligned(enc, stream(), inputs[1], 8, temps);
    mx::array a2 = EnsureMsaBwdAligned(enc, stream(), inputs[2], 8, temps);
    mx::array a3 = EnsureMsaBwdAligned(enc, stream(), inputs[3], 2, temps);
    mx::array a4 = EnsureMsaBwdAligned(enc, stream(), inputs[4], 16, temps);
    auto* pso = GetOrCompileKernel(stream(), "evo_trunk_msa_bwd_v1",
                                   kMsaBwdMslSrc,
                                   "trunk_msa_col2_masked_res_ln_bwd");
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_input_array(a2, 2);
    enc.set_input_array(a3, 3);
    enc.set_input_array(a4, 4);
    enc.set_output_array(outputs[0], 5);
    SetBytes(enc, &p_, sizeof(p_), 6);
    const unsigned long rows = static_cast<unsigned long>(p_.N) * 2ul;
    DispatchThreadgroups(enc, (rows + 7ul) / 8ul,
                         static_cast<unsigned long>(p_.T), 1, 256, 1, 1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TrunkMsaCol2MaskedResLnBwd"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const MsaCol2MaskedResLnBwdPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  MsaCol2LnBwdParams p_;
};

class MsaRowS4BwdPrimitive : public ZeroCopyPrimitive {
 public:
  MsaRowS4BwdPrimitive(mx::Stream s, MsaRowS4Params p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureMsaBwdAligned(enc, stream(), inputs[0], 8, temps);
    mx::array a1 = EnsureMsaBwdAligned(enc, stream(), inputs[1], 8, temps);
    mx::array a2 = EnsureMsaBwdAligned(enc, stream(), inputs[2], 8, temps);
    mx::array a3 = EnsureMsaBwdAligned(enc, stream(), inputs[3], 8, temps);
    mx::array a4 = EnsureMsaBwdAligned(enc, stream(), inputs[4], 8, temps);
    mx::array a5 = EnsureMsaBwdAligned(enc, stream(), inputs[5], 2, temps);
    mx::array a6 = EnsureMsaBwdAligned(enc, stream(), inputs[6], 8, temps);

    const mx::Shape kv_shape{p_.T, p_.S, p_.N, static_cast<int>(kEvoTrunkCm)};
    mx::array dk_f32 = AllocTemp(kv_shape, mx::float32);
    mx::array dv_f32 = AllocTemp(kv_shape, mx::float32);
    temps.push_back(dk_f32);
    temps.push_back(dv_f32);

    const uint64_t kv_count = static_cast<uint64_t>(dk_f32.size());
    auto* zero_pso = GetOrCompileKernel(stream(), "evo_trunk_msa_m6_v1",
                                        kMsaM6FusedMslSrc, "trunk_m6_zero_f32");
    SetPso(enc, zero_pso);
    enc.set_output_array(dk_f32, 0);
    SetBytes(enc, &kv_count, sizeof(kv_count), 1);
    Dispatch1D(enc, (kv_count + 3ul) / 4ul, 256);
    enc.set_output_array(dv_f32, 0);
    SetBytes(enc, &kv_count, sizeof(kv_count), 1);
    Dispatch1D(enc, (kv_count + 3ul) / 4ul, 256);
    enc.barrier();

    const bool s2 = (p_.S <= 2);
    auto* bwd_pso = GetOrCompileKernel(
        stream(), "evo_trunk_msa_m6_v1", kMsaM6FusedMslSrc,
        s2 ? "trunk_m6_msa_row_s2_bwd" : "trunk_m6_msa_row_s4_bwd");
    SetPso(enc, bwd_pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_input_array(a2, 2);
    enc.set_input_array(a3, 3);
    enc.set_input_array(a4, 4);
    enc.set_input_array(a5, 5);
    enc.set_input_array(a6, 6);
    enc.set_output_array(outputs[0], 7);
    enc.set_output_array(outputs[1], 8);
    enc.set_output_array(dk_f32, 9);
    enc.set_output_array(dv_f32, 10);
    SetBytes(enc, &p_, sizeof(p_), 11);
    const unsigned long nq = static_cast<unsigned long>((p_.N + 15) / 16);
    const unsigned long nsg = s2 ? 4ul : 2ul;
    DispatchThreadgroups(enc, (nq + nsg - 1ul) / nsg, 8ul,
                         static_cast<unsigned long>(p_.T), nsg * 32ul, 1, 1);
    enc.barrier();

    auto* cast_pso = GetOrCompileKernel(stream(), "evo_trunk_msa_m6_v1",
                                        kMsaM6FusedMslSrc,
                                        "trunk_m6_cast_kv_to_qkvg");
    SetPso(enc, cast_pso);
    enc.set_input_array(dk_f32, 0);
    enc.set_input_array(dv_f32, 1);
    enc.set_output_array(outputs[0], 2);
    SetBytes(enc, &p_, sizeof(p_), 3);
    Dispatch1D(enc, kv_count / 4ul, 256);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TrunkMsaRowS4BwdFused"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const MsaRowS4BwdPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  MsaRowS4Params p_;
};

class OpmFoldBwdPrimitive : public ZeroCopyPrimitive {
 public:
  OpmFoldBwdPrimitive(mx::Stream s, OpmFoldParams fp, OpmEpiParams ep)
      : ZeroCopyPrimitive(s), fp_(fp), ep_(ep) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array d_opm = EnsureMsaBwdAligned(enc, stream(), inputs[0], 8, temps);
    mx::array left = EnsureMsaBwdAligned(enc, stream(), inputs[1], 8, temps);
    mx::array right = EnsureMsaBwdAligned(enc, stream(), inputs[2], 8, temps);
    mx::array w_ecf = EnsureMsaBwdAligned(enc, stream(), inputs[3], 8, temps);
    mx::array mask_f32 = EnsureMsaBwdAligned(enc, stream(), inputs[4], 4, temps);

    mx::array dL_spl = AllocTemp(
        {8, fp_.T, fp_.S, fp_.N, static_cast<int>(kEvoTrunkCopm)}, mx::float32);
    mx::array dR_f32 = AllocTemp(
        {fp_.T, fp_.S, fp_.N, static_cast<int>(kEvoTrunkCopm)}, mx::float32);
    temps.push_back(dL_spl);
    temps.push_back(dR_f32);

    const uint64_t dl_count = static_cast<uint64_t>(dL_spl.size());
    const uint64_t dr_count = static_cast<uint64_t>(dR_f32.size());
    auto* zero_pso = GetOrCompileKernel(stream(), "evo_trunk_msa_m6_v1",
                                        kMsaM6FusedMslSrc, "trunk_m6_zero_f32");
    SetPso(enc, zero_pso);
    enc.set_output_array(dL_spl, 0);
    SetBytes(enc, &dl_count, sizeof(dl_count), 1);
    Dispatch1D(enc, (dl_count + 3ul) / 4ul, 256);
    enc.set_output_array(dR_f32, 0);
    SetBytes(enc, &dr_count, sizeof(dr_count), 1);
    Dispatch1D(enc, (dr_count + 3ul) / 4ul, 256);
    enc.barrier();

    auto* fold_pso = GetOrCompileKernel(stream(), "evo_trunk_msa_m6_v1",
                                        kMsaM6FusedMslSrc,
                                        "trunk_m6_opm_fold_bwd");
    SetPso(enc, fold_pso);
    enc.set_input_array(d_opm, 0);
    enc.set_input_array(left, 1);
    enc.set_input_array(right, 2);
    enc.set_input_array(w_ecf, 3);
    enc.set_output_array(dL_spl, 4);
    enc.set_output_array(dR_f32, 5);
    SetBytes(enc, &fp_, sizeof(fp_), 6);
    DispatchThreadgroups(enc, static_cast<unsigned long>(fp_.N), 2ul,
                         static_cast<unsigned long>(fp_.T * fp_.num_sb),
                         128ul, 1, 1);
    enc.barrier();

    auto* epi_pso = GetOrCompileKernel(stream(), "evo_trunk_msa_m6_v1",
                                       kMsaM6FusedMslSrc,
                                       "trunk_m6_opm_fold_epilogue");
    SetPso(enc, epi_pso);
    enc.set_input_array(dL_spl, 0);
    enc.set_input_array(dR_f32, 1);
    enc.set_input_array(mask_f32, 2);
    enc.set_output_array(outputs[0], 3);
    SetBytes(enc, &ep_, sizeof(ep_), 4);
    const unsigned long epi_work =
        static_cast<unsigned long>(fp_.T) * static_cast<unsigned long>(fp_.S) *
        static_cast<unsigned long>(fp_.N) * 8ul;
    Dispatch1D(enc, epi_work, 256);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TrunkOpmFoldBwdFused"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const OpmFoldBwdPrimitive*>(&other);
    return o && std::memcmp(&fp_, &o->fp_, sizeof(fp_)) == 0 &&
           std::memcmp(&ep_, &o->ep_, sizeof(ep_)) == 0;
  }

 private:
  OpmFoldParams fp_;
  OpmEpiParams ep_;
};

class M11OpmFoldJPrimitive : public ZeroCopyPrimitive {
 public:
  M11OpmFoldJPrimitive(mx::Stream s, M11BwdOpmFoldJParams p, bool emit_pair_bwd)
      : ZeroCopyPrimitive(s), p_(p), emit_pair_bwd_(emit_pair_bwd) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array d_pair_in = EnsureMsaBwdAligned(enc, stream(), inputs[0], 8, temps);
    mx::array d_bias = EnsureMsaBwdAligned(enc, stream(), inputs[1], 2, temps);
    mx::array pair_ref = EnsureMsaBwdAligned(enc, stream(), inputs[2], 8, temps);
    mx::array inv_norm = EnsureMsaBwdAligned(enc, stream(), inputs[3], 4, temps);
    mx::array lr_4d = EnsureMsaBwdAligned(enc, stream(), inputs[4], 8, temps);
    mx::array msa_mask = EnsureMsaBwdAligned(enc, stream(), inputs[5], 4, temps);
    mx::array bf16_slab = EnsureMsaBwdAligned(enc, stream(), inputs[6], 8, temps);
    mx::array f32_slab = EnsureMsaBwdAligned(enc, stream(), inputs[7], 16, temps);

    mx::array dL_spl = AllocTemp({p_.splits, p_.T, 2, p_.N, 32}, mx::float32);
    temps.push_back(dL_spl);

    const uint64_t dl_count = static_cast<uint64_t>(dL_spl.size());
    auto* zero_pso = GetOrCompileKernel(stream(), "evo_m11_opm_bwd_v3",
                                        kM11MsaOpmBwdMslSrc, "m11b_zero_f32");
    SetPso(enc, zero_pso);
    enc.set_output_array(dL_spl, 0);
    SetBytes(enc, &dl_count, sizeof(dl_count), 1);
    Dispatch1D(enc, (dl_count + 3ul) / 4ul, 256);
    enc.barrier();

    auto* fold_pso = GetOrCompileKernel(
        stream(), "evo_m11_opm_bwd_v3", kM11MsaOpmBwdMslSrc,
        emit_pair_bwd_ ? "m11_bwd_opm_fold_fused_j_1"
                       : "m11_bwd_opm_fold_fused_j_0");
    SetPso(enc, fold_pso);
    enc.set_input_array(d_pair_in, 0);
    enc.set_input_array(d_bias, 1);
    enc.set_input_array(pair_ref, 2);
    enc.set_input_array(inv_norm, 3);
    enc.set_input_array(lr_4d, 4);
    enc.set_input_array(msa_mask, 5);
    enc.set_input_array(bf16_slab, 6);
    enc.set_input_array(f32_slab, 7);
    if (emit_pair_bwd_) {
      enc.set_output_array(outputs[0], 8);
    } else {
      mx::array d0 = AllocTemp({8}, mx::bfloat16);
      enc.set_output_array(d0, 8);
      temps.push_back(std::move(d0));
    }
    enc.set_output_array(dL_spl, 9);
    enc.set_output_array(outputs[emit_pair_bwd_ ? 1 : 0], 10);
    SetBytes(enc, &p_, sizeof(p_), 11);
    DispatchThreadgroups(enc, static_cast<unsigned long>(p_.N),
                         static_cast<unsigned long>(p_.T), 1, 128, 1, 1);
    enc.barrier();

    auto* epi_pso = GetOrCompileKernel(stream(), "evo_m11_opm_bwd_v3",
                                       kM11MsaOpmBwdMslSrc,
                                       "m11_bwd_opm_dl_epi");
    SetPso(enc, epi_pso);
    enc.set_input_array(dL_spl, 0);
    enc.set_input_array(msa_mask, 1);
    enc.set_output_array(outputs[emit_pair_bwd_ ? 1 : 0], 2);
    SetBytes(enc, &p_, sizeof(p_), 3);
    const unsigned long epi_work =
        static_cast<unsigned long>(p_.T) * 2ul *
        static_cast<unsigned long>(p_.N) * 8ul;
    Dispatch1D(enc, epi_work, 256);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "M11OpmFoldJBwd"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const M11OpmFoldJPrimitive*>(&other);
    return o && emit_pair_bwd_ == o->emit_pair_bwd_ &&
           std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  M11BwdOpmFoldJParams p_;
  bool emit_pair_bwd_;
};

std::vector<mx::array> RunM11OpmPostFoldBwdS2(
    int T, int N, bool emit_pair_bwd, bool inv_norm_batched, bool mask_batched,
    float eps, const mx::array& d_pair_in, const mx::array& d_bias,
    const mx::array& pair_ref, const mx::array& opm_inv_norm,
    const mx::array& lr_4d, const mx::array& msa_mask_f32,
    const mx::array& bf16_slab, const mx::array& f32_slab,
    int64_t b_bf16, int64_t b_f32, bool batched) {
  auto stream = mx::default_stream(mx::Device::gpu);
  mx::Shape ps = batched ? mx::Shape{T, N, N, kEvoTrunkCz}
                         : mx::Shape{N, N, kEvoTrunkCz};
  mx::Shape lrs{T, 2, N, 2 * static_cast<int>(kEvoTrunkCopm)};
  M11BwdOpmFoldJParams fp{};
  fp.T = T;
  fp.N = N;
  fp.splits = M11OpmBwdSplits(N);
  fp.mask_batched = mask_batched ? 1 : 0;
  fp.inv_norm_batched = inv_norm_batched ? 1 : 0;
  fp.eps = eps;
  fp.off_w_ecf = static_cast<uint64_t>(b_bf16 + kEvoBf16Off.opm_out_w_ecf);
  fp.off_zln_s = static_cast<uint64_t>(b_f32 + kEvoF32Off.msa_row_zln_s);
  fp.off_feat_2d_w =
      static_cast<uint64_t>(b_bf16 + kEvoBf16Off.msa_row_feat_2d_w);
  return mx::array::make_arrays(
      emit_pair_bwd ? std::vector<mx::Shape>{ps, lrs}
                    : std::vector<mx::Shape>{lrs},
      emit_pair_bwd ? std::vector<mx::Dtype>{mx::bfloat16, mx::bfloat16}
                    : std::vector<mx::Dtype>{mx::bfloat16},
      std::make_shared<M11OpmFoldJPrimitive>(stream, fp, emit_pair_bwd),
      {AsContigBf16(d_pair_in), AsContigBf16(d_bias), AsContigBf16(pair_ref),
       AsContigF32(opm_inv_norm), AsContigBf16(lr_4d),
       AsContigF32(msa_mask_f32), bf16_slab, f32_slab});
}

mx::array RunMsaCol1GateBwdVg(int T, int N, const mx::array& d_out,
                              const mx::array& qkvg, const mx::array& bf16_slab,
                              uint64_t off_gb, bool batched) {
  MsaColBwdParams p{};
  p.T = T;
  p.N = N;
  p.off_gb = off_gb;
  auto stream = mx::default_stream(mx::Device::gpu);
  mx::Shape vs = batched ? mx::Shape{T, 1, N, 2 * kEvoTrunkCm}
                         : mx::Shape{1, N, 2 * kEvoTrunkCm};
  return mx::array::make_arrays(
      {vs}, {mx::bfloat16},
      std::make_shared<MsaCol1GateBwdVgPrimitive>(stream, p),
      {AsContigBf16(d_out), AsContigBf16(qkvg), bf16_slab})[0];
}

mx::array RunMsaCol2MaskedResLnBwd(
    int T, int N, bool mask_batched, float eps, const mx::array& d_msa,
    const mx::array& d_ln_mc, const mx::array& msa_after_row,
    const mx::array& msa_mask_bf16, const mx::array& qln_s, bool batched) {
  MsaCol2LnBwdParams p{};
  p.T = T;
  p.N = N;
  p.mask_batched = mask_batched ? 1 : 0;
  p.eps = eps;
  auto stream = mx::default_stream(mx::Device::gpu);
  mx::Shape ms = batched ? mx::Shape{T, 2, N, kEvoTrunkCm}
                         : mx::Shape{2, N, kEvoTrunkCm};
  return mx::array::make_arrays(
      {ms}, {mx::bfloat16},
      std::make_shared<MsaCol2MaskedResLnBwdPrimitive>(stream, p),
      {AsContigBf16(d_msa), AsContigBf16(d_ln_mc), AsContigBf16(msa_after_row),
       AsContigBf16(msa_mask_bf16), AsContigF32(qln_s)})[0];
}

std::vector<mx::array> RunMsaRowS4BwdKernel(
    int T, int S, int N, bool mask_batched, const mx::array& qkvg,
    const mx::array& gb, const mx::array& out_gated, const mx::array& lse,
    const mx::array& d_attn, const mx::array& safe_mask_bias,
    const mx::array& pair_bias) {
  MsaRowS4Params p{};
  p.T = T;
  p.S = S;
  p.N = N;
  p.mask_batched = mask_batched ? 1 : 0;
  auto stream = mx::default_stream(mx::Device::gpu);
  mx::Shape qs{T, S, N, 4, static_cast<int>(kEvoTrunkHmsa),
               static_cast<int>(kEvoTrunkDmsa)};
  mx::Shape bs{T, static_cast<int>(kEvoTrunkHmsa), N, N};
  return mx::array::make_arrays(
      {qs, bs}, {mx::bfloat16, mx::bfloat16},
      std::make_shared<MsaRowS4BwdPrimitive>(stream, p),
      {AsContigBf16(qkvg), AsContigBf16(gb), AsContigBf16(out_gated),
       AsContigF32(lse), AsContigBf16(d_attn), AsContigBf16(safe_mask_bias),
       AsContigBf16(pair_bias)});
}

mx::array RunOpmFoldBwdKernel(
    int T, int S, int N, bool mask_batched, const mx::array& d_opm_raw,
    const mx::array& left, const mx::array& right, const mx::array& w_ecf,
    const mx::array& msa_mask_f32) {
  OpmFoldParams fp{};
  fp.T = T;
  fp.S = S;
  fp.N = N;
  fp.num_sb = (S + 1) / 2;
  OpmEpiParams ep{};
  ep.T = T;
  ep.S = S;
  ep.N = N;
  ep.mask_batched = mask_batched ? 1 : 0;
  auto stream = mx::default_stream(mx::Device::gpu);
  mx::Shape lrs{T, S, N, 2 * static_cast<int>(kEvoTrunkCopm)};
  return mx::array::make_arrays(
      {lrs}, {mx::bfloat16},
      std::make_shared<OpmFoldBwdPrimitive>(stream, fp, ep),
      {AsContigBf16(d_opm_raw), AsContigBf16(left), AsContigBf16(right),
       AsContigBf16(w_ecf), AsContigF32(msa_mask_f32)})[0];
}

mx::array RunMsaDropResAddBwd(int T, int S, int N, bool mask_batched,
                              float drop_rate, const mx::array& d_msa,
                              const mx::array& row_valid,
                              const mx::array& rng_or_mask,
                              uint64_t rng_slot_idx,
                              uint64_t rng_t_stride, bool batched,
                              bool use_mask_u8 = false) {
  MsaDropBwdParams p{};
  p.T = T;
  p.S = S;
  p.N = N;
  p.mask_batched = mask_batched ? 1 : 0;
  p.drop_rate = drop_rate;
  p.use_mask_u8 = use_mask_u8 ? 1 : 0;
  p.rng_slot_idx = rng_slot_idx;
  p.rng_t_stride = rng_t_stride;
  auto stream = mx::default_stream(mx::Device::gpu);
  mx::Shape ms = batched ? mx::Shape{T, S, N, kEvoTrunkCm}
                         : mx::Shape{S, N, kEvoTrunkCm};
  return mx::array::make_arrays(
      {ms}, {mx::bfloat16},
      std::make_shared<MsaDropResAddBwdPrimitive>(stream, p),
      {AsContigBf16(d_msa), AsContigBf16(row_valid),
       mx::contiguous(rng_or_mask)})[0];
}

mx::array RunMsaCol1GateBwd(int T, int N, const mx::array& d_out,
                            const mx::array& qkvg, const mx::array& bf16_slab,
                            uint64_t off_gb, bool batched) {
  MsaColBwdParams p{};
  p.T = T;
  p.N = N;
  p.off_gb = off_gb;
  auto stream = mx::default_stream(mx::Device::gpu);
  mx::Shape qs = batched
                     ? mx::Shape{T, 1, N, 4, kEvoTrunkHmsa, kEvoTrunkDmsa}
                     : mx::Shape{1, N, 4, kEvoTrunkHmsa, kEvoTrunkDmsa};
  return mx::array::make_arrays(
      {qs}, {mx::bfloat16},
      std::make_shared<MsaCol1GateBwdPrimitive>(stream, p),
      {AsContigBf16(d_out), AsContigBf16(qkvg), bf16_slab})[0];
}

mx::array RunMsaCol2CollapseBwd(int T, int N, bool mask_batched,
                                const mx::array& d_out, const mx::array& qkvg,
                                const mx::array& msa_mask_bf16,
                                const mx::array& bf16_slab, uint64_t off_gb,
                                bool batched) {
  MsaColBwdParams p{};
  p.T = T;
  p.N = N;
  p.mask_batched = mask_batched ? 1 : 0;
  p.off_gb = off_gb;
  auto stream = mx::default_stream(mx::Device::gpu);
  mx::Shape qs = batched
                     ? mx::Shape{T, 2, N, 4, kEvoTrunkHmsa, kEvoTrunkDmsa}
                     : mx::Shape{2, N, 4, kEvoTrunkHmsa, kEvoTrunkDmsa};
  return mx::array::make_arrays(
      {qs}, {mx::bfloat16},
      std::make_shared<MsaCol2CollapseBwdPrimitive>(stream, p),
      {AsContigBf16(d_out), AsContigBf16(qkvg), AsContigBf16(msa_mask_bf16),
       bf16_slab})[0];
}

std::vector<mx::array> RunOpmPostLnProj8Bwd(
    int T, int N, bool emit_opm_raw, bool inv_norm_batched, float eps,
    const mx::array& d_pair_in, const mx::array& d_bias,
    const mx::array& pair_ref, const mx::array& opm_inv_norm,
    const mx::array& bf16_slab, const mx::array& f32_slab, uint64_t off_zln_s,
    uint64_t off_feat_2d_w, bool batched) {
  OpmPostBwdParams p{};
  p.T = T;
  p.N = N;
  p.emit_opm_raw = emit_opm_raw ? 1 : 0;
  p.inv_norm_batched = inv_norm_batched ? 1 : 0;
  p.eps = eps;
  p.off_zln_s = off_zln_s;
  p.off_feat_2d_w = off_feat_2d_w;
  auto stream = mx::default_stream(mx::Device::gpu);
  mx::Shape ps = batched ? mx::Shape{T, N, N, kEvoTrunkCz}
                         : mx::Shape{N, N, kEvoTrunkCz};
  mx::Shape raw_shape = emit_opm_raw ? ps : mx::Shape{8};
  return mx::array::make_arrays(
      {ps, raw_shape}, {mx::bfloat16, mx::bfloat16},
      std::make_shared<OpmPostLnProj8BwdPrimitive>(stream, p),
      {AsContigBf16(d_pair_in), AsContigBf16(d_bias), AsContigBf16(pair_ref),
       AsContigF32(opm_inv_norm), bf16_slab, f32_slab});
}

mx::array RunProj8Fwd(int T, int N, float eps, const mx::array& pair_in,
                      const mx::array& bf16_slab, const mx::array& f32_slab,
                      uint64_t off_zln_s, uint64_t off_zln_o,
                      uint64_t off_feat_2d_w, bool batched) {
  Proj8FwdParams p{};
  p.T = T;
  p.N = N;
  p.eps = eps;
  p.off_zln_s = off_zln_s;
  p.off_zln_o = off_zln_o;
  p.off_feat_2d_w = off_feat_2d_w;
  auto stream = mx::default_stream(mx::Device::gpu);
  mx::Shape bs = batched ? mx::Shape{T, kEvoTrunkHmsa, N, N}
                         : mx::Shape{kEvoTrunkHmsa, N, N};
  return mx::array::make_arrays(
      {bs}, {mx::bfloat16},
      std::make_shared<Proj8FwdPrimitive>(stream, p),
      {AsContigBf16(pair_in), bf16_slab, f32_slab})[0];
}

inline std::vector<mx::array> RunFlashQkvgFwd(
    bool batched, const mx::array& qkvg, const mx::array& gb,
    const mx::array& mask, const mx::array& bias) {
  if (batched) {
    return FlashTriAttnQkvgBatchedForward({qkvg, gb, mask, bias});
  }
  auto res = FlashTriAttnQkvgForward(
      {mx::squeeze(qkvg, 0), gb, mx::squeeze(mask, 0), mx::squeeze(bias, 0)});
  return {mx::expand_dims(res[0], 0), mx::expand_dims(res[1], 0)};
}

inline std::vector<mx::array> RunFlashQkvgBwd(
    bool batched, const mx::array& qkvg, const mx::array& gb,
    const mx::array& out, const mx::array& lse, const mx::array& d_out,
    const mx::array& mask, const mx::array& bias) {
  if (batched) {
    return FlashTriAttnQkvgBatchedBackward(
        {qkvg, gb, out, lse, d_out, mask, bias});
  }
  auto res = FlashTriAttnQkvgBackward(
      {mx::squeeze(qkvg, 0), gb, mx::squeeze(out, 0), mx::squeeze(lse, 0),
       mx::squeeze(d_out, 0), mx::squeeze(mask, 0), mx::squeeze(bias, 0)});
  return {mx::expand_dims(res[0], 0), mx::expand_dims(res[1], 0)};
}

// Single-trajectory bilinear OPM backward mirroring ComputeOpmRaw in
// evo_trunk_metal.cc (1 <= S <= 8 fast path + chunked S > 8 fallback).
mx::array ComputeOpmBackwardOne(const mx::array& d_opm_raw,
                                const mx::array& left_in,
                                const mx::array& right_in,
                                const mx::array& msa_mask_f32,
                                const mx::array& w_lr,
                                const mx::array& w_ecf,
                                int S, int N,
                                bool lr_already_masked) {
  constexpr int kCopm = static_cast<int>(kEvoTrunkCopm);
  constexpr int kCz = static_cast<int>(kEvoTrunkCz);
  mx::array m_col_f32 = mx::reshape(AsContigF32(msa_mask_f32), {S, N, 1});
  // M3-1 saves already-masked opm_lr (mask * proj). Do NOT re-multiply when
  // lr_already_masked is true so fractional masks are never double-masked.
  mx::array left = lr_already_masked
                       ? left_in
                       : AsContigBf16(
                             mx::multiply(AsContigF32(left_in), m_col_f32));
  mx::array right = lr_already_masked
                        ? right_in
                        : AsContigBf16(
                              mx::multiply(AsContigF32(right_in), m_col_f32));
  mx::array d_left = mx::zeros({S, N, kCopm}, mx::bfloat16);
  mx::array d_right = mx::zeros({S, N, kCopm}, mx::bfloat16);

  if (S <= 8) {
    mx::array d_opm_2d = mx::reshape(d_opm_raw, {N, N * kCz});
    mx::array tmp = mx::reshape(
        mx::matmul(mx::reshape(right, {S * N, kCopm}), w_ecf),
        {S, N, kCopm, kCz});
    mx::array tmp_2d = mx::reshape(
        mx::transpose(tmp, {0, 2, 1, 3}),
        {S * kCopm, N * kCz});
    mx::array left_2d =
        (S == 1) ? mx::reshape(left, {N, kCopm})
                 : mx::reshape(mx::transpose(left, {1, 0, 2}),
                               {N, S * kCopm});
    mx::array d_left_2d = mx::matmul(d_opm_2d, mx::transpose(tmp_2d));
    d_left = (S == 1) ? mx::reshape(d_left_2d, {1, N, kCopm})
                      : mx::transpose(
                            mx::reshape(d_left_2d, {N, S, kCopm}),
                            {1, 0, 2});
    mx::array d_tmp_2d = mx::matmul(mx::transpose(left_2d), d_opm_2d);
    mx::array d_tmp = mx::reshape(
        mx::transpose(
            mx::reshape(d_tmp_2d, {S, kCopm, N, kCz}),
            {0, 2, 1, 3}),
        {S * N, kCopm * kCz});
    d_right = mx::reshape(mx::matmul(d_tmp, mx::transpose(w_ecf)),
                          {S, N, kCopm});
  } else {
    mx::array w_flat = mx::reshape(
        mx::transpose(mx::reshape(w_ecf, {kCopm, kCopm, kCz}),
                      {1, 0, 2}),
        {kCopm * kCopm, kCz});
    mx::array w_flat_t = mx::transpose(w_flat);
    mx::array r_2d = mx::reshape(right, {S, N * kCopm});
    mx::array r_2d_t = mx::transpose(r_2d);
    mx::array d_r_f32 = mx::zeros({S, N * kCopm}, mx::float32);
    std::vector<mx::array> d_left_chunks;
    for (int i0 = 0; i0 < N; i0 += 64) {
      int i1 = std::min(i0 + 64, N);
      int ni = i1 - i0;
      mx::array lc = mx::slice(left, {0, i0, 0}, {S, i1, kCopm});
      mx::array l_2d =
          mx::reshape(mx::transpose(lc, {1, 2, 0}), {ni * kCopm, S});
      mx::array d_c = mx::reshape(
          mx::slice(d_opm_raw, {i0, 0, 0}, {i1, N, kCz}),
          {ni * N, kCz});
      mx::array d_outer = mx::reshape(
          mx::transpose(
              mx::reshape(mx::matmul(d_c, w_flat_t),
                          {ni, N, kCopm, kCopm}),
              {0, 2, 1, 3}),
          {ni * kCopm, N * kCopm});
      mx::array d_lc_2d = mx::matmul(d_outer, r_2d_t);  // [ni * 32, S]
      d_left_chunks.push_back(mx::transpose(
          mx::reshape(d_lc_2d, {ni, kCopm, S}), {2, 0, 1}));
      mx::array d_r_part = mx::matmul(mx::transpose(l_2d), d_outer);
      d_r_f32 = mx::add(d_r_f32, mx::astype(d_r_part, mx::float32));
    }
    d_left = d_left_chunks.size() == 1 ? d_left_chunks[0]
                                       : mx::concatenate(d_left_chunks, 1);
    d_right = mx::reshape(mx::astype(d_r_f32, mx::bfloat16),
                          {S, N, kCopm});
  }

  mx::array d_lr = AsContigBf16(
      mx::multiply(AsContigF32(mx::concatenate({d_left, d_right}, -1)),
                   m_col_f32));
  return mx::reshape(
      mx::matmul(mx::reshape(d_lr, {S * N, 2 * kCopm}),
                 mx::transpose(w_lr)),
      {S, N, static_cast<int>(kEvoTrunkCm)});
}

mx::array ComputeOpmBackward(const EvoTrunkBlockContext& ctx,
                             const EvoTrunkBlockTape& tape,
                             const mx::array& msa_opm_in,
                             const mx::array& d_msa_res,
                             const mx::array& d_opm_raw,
                             const mx::array& msa_mask_3d,
                             int mm_t,
                             const mx::array& bf16_slab,
                             const mx::array& f32_slab,
                             const mx::array& eps_arr,
                             bool batched) {
  const int T = static_cast<int>(ctx.T);
  const int S = static_cast<int>(ctx.S);
  const int N = static_cast<int>(ctx.N);
  const int64_t b_bf16 = ctx.bf16_block_base;
  const int64_t b_f32 = ctx.f32_block_base;
  const mx::array opm_w_lr = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.opm_w_lr,
                                       {kEvoTrunkCm, 2 * kEvoTrunkCopm});
  const mx::array opm_b_lr = mx::astype(
      SliceF32(f32_slab, b_f32, kEvoF32Off.opm_b_lr, {2 * kEvoTrunkCopm}),
      mx::bfloat16);
  const mx::array opm_w_ecf = SliceBf16(
      bf16_slab, b_bf16, kEvoBf16Off.opm_out_w_ecf,
      {kEvoTrunkCopm, kEvoTrunkCopm * kEvoTrunkCz});
  const mx::array opm_ln_s =
      SliceF32(f32_slab, b_f32, kEvoF32Off.opm_ln_s, {kEvoTrunkCm});

  mx::array msa_mask_f32 = AsContigF32(msa_mask_3d);
  mx::array lr_4d = mx::zeros({T, S, N, 2 * kEvoTrunkCopm}, mx::bfloat16);
  const bool lr_already_masked = tape.opm_lr.has_value();
  if (lr_already_masked) {
    lr_4d = mx::reshape(AsContigBf16(*tape.opm_lr),
                        {T, S, N, 2 * kEvoTrunkCopm});
  } else {
    mx::array ln_msa =
        tape.opm_ln_msa.has_value()
            ? mx::reshape(AsContigBf16(*tape.opm_ln_msa),
                          {T, S, N, kEvoTrunkCm})
            : HaikuLayerNormForward(
                  {mx::reshape(AsContigBf16(msa_opm_in),
                               {T, S, N, kEvoTrunkCm}),
                   opm_ln_s,
                   SliceF32(f32_slab, b_f32, kEvoF32Off.opm_ln_o, {kEvoTrunkCm}),
                   eps_arr})[0];
    lr_4d = mx::reshape(
        mx::addmm(opm_b_lr, mx::reshape(ln_msa, {T * S * N, kEvoTrunkCm}),
                  opm_w_lr, 1.0f, 1.0f),
        {T, S, N, 2 * kEvoTrunkCopm});
  }

  mx::array d_raw_4d =
      mx::reshape(AsContigBf16(d_opm_raw), {T, N, N, kEvoTrunkCz});
  mx::Shape ms = batched ? mx::Shape{T, S, N, kEvoTrunkCm}
                         : mx::Shape{S, N, kEvoTrunkCm};
  mx::array d_ln_msa = mx::zeros(ms, mx::bfloat16);
  constexpr int kCopm = static_cast<int>(kEvoTrunkCopm);
  constexpr int kCz = static_cast<int>(kEvoTrunkCz);
  const int64_t tsn = static_cast<int64_t>(T) * S * N;
  // Hybrid batched OPM backward (T > 1, S <= 8, tmp_all <= ~24 MiB for SLC):
  //   - Batches w_ecf (forward tmp & backward dr), dt_3d (left^T @ d_opm), and
  //     final w_lr projection across T to eliminate small GEMM dispatches.
  //   - Keeps dl_2d = d_t @ tm_t^T as 2D per-t GEMMs because MLX Metal disables
  //     split-K on 3D batched matmul with large K = N*128 (~2.1x slower).
  // Larger T*S*N or S > 8 keeps the SLC-warm per-t loop to avoid thrashing.
  if (UseMsaS2Fused() && S <= 4 && N >= 16) {
    const int mt_dim = (mm_t > 1) ? T : 1;
    mx::array mm_src =
        (mm_t > 1) ? msa_mask_3d
                   : mx::slice(msa_mask_3d, {0, 0, 0}, {1, S, N});
    mx::array m_col_f32 = mx::reshape(AsContigF32(mm_src), {mt_dim, S, N, 1});
    mx::array left_raw = mx::slice(lr_4d, {0, 0, 0, 0}, {T, S, N, kCopm});
    mx::array right_raw =
        mx::slice(lr_4d, {0, 0, 0, kCopm}, {T, S, N, 2 * kCopm});
    mx::array left =
        lr_already_masked
            ? AsContigBf16(left_raw)
            : AsContigBf16(mx::multiply(AsContigF32(left_raw), m_col_f32));
    mx::array right =
        lr_already_masked
            ? AsContigBf16(right_raw)
            : AsContigBf16(mx::multiply(AsContigF32(right_raw), m_col_f32));
    mx::array d_lr = RunOpmFoldBwdKernel(
        T, S, N, (mm_t > 1), d_raw_4d, left, right, opm_w_ecf, mm_src);
    d_ln_msa = mx::reshape(
        mx::matmul(mx::reshape(d_lr, {T * S * N, 2 * kCopm}),
                   mx::transpose(opm_w_lr)),
        ms);
  } else if (T > 1 && S <= 8 && tsn <= 3072) {
    const int mt_dim = (mm_t > 1) ? T : 1;
    mx::array mm_src =
        (mm_t > 1) ? msa_mask_f32
                   : mx::slice(msa_mask_f32, {0, 0, 0}, {1, S, N});
    mx::array m_col_f32 = mx::reshape(AsContigF32(mm_src), {mt_dim, S, N, 1});
    mx::array left_raw = mx::slice(lr_4d, {0, 0, 0, 0}, {T, S, N, kCopm});
    mx::array right_raw =
        mx::slice(lr_4d, {0, 0, 0, kCopm}, {T, S, N, 2 * kCopm});
    mx::array left =
        lr_already_masked
            ? AsContigBf16(left_raw)
            : AsContigBf16(mx::multiply(AsContigF32(left_raw), m_col_f32));
    mx::array right =
        lr_already_masked
            ? AsContigBf16(right_raw)
            : AsContigBf16(mx::multiply(AsContigF32(right_raw), m_col_f32));

    mx::array tmp_all = mx::reshape(
        mx::matmul(mx::reshape(right, {T * S * N, kCopm}), opm_w_ecf),
        {T, S, N, kCopm, kCz});
    mx::array l_3d =
        (S == 1) ? mx::reshape(left, {T, N, kCopm})
                 : mx::reshape(mx::transpose(left, {0, 2, 1, 3}),
                               {T, N, S * kCopm});
    mx::array d_3d = mx::reshape(d_raw_4d, {T, N, N * kCz});
    mx::array dt_3d = mx::matmul(mx::swapaxes(l_3d, -1, -2), d_3d);

    std::vector<mx::array> dls;
    dls.reserve(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
      mx::array d_t = mx::reshape(
          mx::slice(d_raw_4d, {t, 0, 0, 0}, {t + 1, N, N, kCz}),
          {N, N * kCz});
      mx::array tm_t = mx::reshape(
          mx::transpose(
              mx::reshape(
                  mx::slice(tmp_all, {t, 0, 0, 0, 0},
                            {t + 1, S, N, kCopm, kCz}),
                  {S, N, kCopm, kCz}),
              {0, 2, 1, 3}),
          {S * kCopm, N * kCz});
      mx::array dl_2d = mx::matmul(d_t, mx::transpose(tm_t));
      dls.push_back(
          (S == 1) ? mx::reshape(dl_2d, {1, N, kCopm})
                   : mx::transpose(mx::reshape(dl_2d, {N, S, kCopm}),
                                   {1, 0, 2}));
    }
    mx::array d_left = mx::stack(dls, 0);
    mx::array dt_all = mx::reshape(
        mx::transpose(mx::reshape(dt_3d, {T, S, kCopm, N, kCz}),
                      {0, 1, 3, 2, 4}),
        {T * S * N, kCopm * kCz});
    mx::array d_right = mx::reshape(
        mx::matmul(dt_all, mx::transpose(opm_w_ecf)), {T, S, N, kCopm});

    mx::array d_lr = AsContigBf16(
        mx::multiply(AsContigF32(mx::concatenate({d_left, d_right}, -1)),
                     m_col_f32));
    d_ln_msa = mx::reshape(
        mx::matmul(mx::reshape(d_lr, {T * S * N, 2 * kCopm}),
                   mx::transpose(opm_w_lr)),
        ms);
  } else {
    std::vector<mx::array> d_ln_chunks;
    d_ln_chunks.reserve(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
      mx::array d_raw_t = mx::reshape(
          mx::slice(d_raw_4d, {t, 0, 0, 0}, {t + 1, N, N, kEvoTrunkCz}),
          {N, N, kEvoTrunkCz});
      mx::array lr_t = mx::reshape(
          mx::slice(lr_4d, {t, 0, 0, 0}, {t + 1, S, N, 2 * kEvoTrunkCopm}),
          {S, N, 2 * kEvoTrunkCopm});
      mx::array left_t = mx::slice(lr_t, {0, 0, 0}, {S, N, kEvoTrunkCopm});
      mx::array right_t =
          mx::slice(lr_t, {0, 0, kEvoTrunkCopm}, {S, N, 2 * kEvoTrunkCopm});
      int mt = (mm_t > 1) ? t : 0;
      mx::array mm_t_arr = mx::reshape(
          mx::slice(msa_mask_f32, {mt, 0, 0}, {mt + 1, S, N}), {S, N});
      d_ln_chunks.push_back(ComputeOpmBackwardOne(
          d_raw_t, left_t, right_t, mm_t_arr, opm_w_lr, opm_w_ecf, S, N,
          lr_already_masked));
    }
    d_ln_msa = (T == 1) ? mx::reshape(d_ln_chunks[0], ms)
                        : mx::reshape(mx::stack(d_ln_chunks, 0), ms);
  }
  return FusedResLnBackward(
      {AlignOffset0(mx::reshape(AsContigBf16(d_msa_res), ms), 8),
       AlignOffset0(d_ln_msa, 8),
       AlignOffset0(mx::reshape(AsContigBf16(msa_opm_in), ms), 8),
       AlignOffset0(opm_ln_s, 16), eps_arr},
      ctx.eps)[0];
}

mx::array RunMsaTransBackward(const EvoTrunkBlockContext& ctx,
                              const EvoTrunkBlockTape& tape,
                              const mx::array& msa_after_col,
                              const mx::array& d_msa,
                              const mx::array& bf16_slab,
                              const mx::array& f32_slab,
                              const mx::array& eps_arr,
                              bool batched) {
  const int T = static_cast<int>(ctx.T);
  const int S = static_cast<int>(ctx.S);
  const int N = static_cast<int>(ctx.N);
  const int M_msa = T * S * N;
  const int64_t b_bf16 = ctx.bf16_block_base;
  const int64_t b_f32 = ctx.f32_block_base;
  const mx::Shape ms = batched ? mx::Shape{T, S, N, kEvoTrunkCm}
                               : mx::Shape{S, N, kEvoTrunkCm};

  mx::array mt_ln_s = AlignOffset0(
      SliceF32(f32_slab, b_f32, kEvoF32Off.msa_trans_ln_s, {kEvoTrunkCm}), 16);
  mx::array mt_w1 = AlignOffset0(
      SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_trans_w1,
                {kEvoTrunkCm, kEvoTrunkHmt}),
      8);
  mx::array mt_w2 = AlignOffset0(
      SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_trans_w2,
                {kEvoTrunkHmt, kEvoTrunkCm}),
      8);
  mx::array dm_a = AlignOffset0(d_msa, 8);
  mx::array mc_a = AlignOffset0(msa_after_col, 8);

  mx::array d_ln_mt = dm_a;
  if (tape.msa_trans_h.has_value() && tape.msa_trans_h->dtype() == mx::uint32) {
    // M3-1 saves PairTransitionForward(..., need_mask=true)[1] as packed
    // 1-bit uint32[..., 32] ReLU mask (32x smaller than BF16 [..., 1024]).
    constexpr int kMaskWords = static_cast<int>((kEvoTrunkHmt + 31) / 32);
    if (tape.msa_trans_h->size() !=
        static_cast<size_t>(M_msa) * static_cast<size_t>(kMaskWords)) {
      throw std::invalid_argument(
          "RunMsaTransBackward: packed uint32 msa_trans_h shape mismatch");
    }
    mx::array mask_u32 = mx::reshape(
        AlignOffset0(AsContigU32(*tape.msa_trans_h), 16), {M_msa, kMaskWords});
    mx::array d_ln_2d = PairTransitionAddResBackward(
        {mx::reshape(dm_a, {M_msa, kEvoTrunkCm}),
         mx::reshape(mc_a, {M_msa, kEvoTrunkCm}), mt_w1, mt_w2, mask_u32},
        /*need_weight_grads=*/false,
        /*emit_weight_grad_slots=*/false)[0];
    d_ln_mt = mx::reshape(d_ln_2d, ms);
  } else {
    mx::array h_act = mx::zeros({1}, mx::bfloat16);
    if (tape.msa_trans_h.has_value()) {
      h_act =
          mx::reshape(AsContigBf16(*tape.msa_trans_h), {M_msa, kEvoTrunkHmt});
    } else {
      mx::array mt_ln_o =
          SliceF32(f32_slab, b_f32, kEvoF32Off.msa_trans_ln_o, {kEvoTrunkCm});
      mx::array mt_b1 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_trans_b1,
                                  {kEvoTrunkHmt});
      mx::array ln_mt =
          HaikuLayerNormForward({mc_a, mt_ln_s, mt_ln_o, eps_arr})[0];
      h_act = mx::addmm(mt_b1, mx::reshape(ln_mt, {M_msa, kEvoTrunkCm}), mt_w1,
                        1.0f, 1.0f);
    }
    mx::array dh_pre = mx::matmul(mx::reshape(dm_a, {M_msa, kEvoTrunkCm}),
                                  mx::transpose(mt_w2));
    mx::array dh = mx::where(
        mx::greater(h_act, mx::array(0.0f, mx::bfloat16)), dh_pre,
        mx::array(0.0f, mx::bfloat16));
    d_ln_mt = mx::reshape(mx::matmul(dh, mx::transpose(mt_w1)), ms);
  }
  return FusedResLnBackward(
      {dm_a, AlignOffset0(d_ln_mt, 8), mc_a, mt_ln_s, eps_arr}, ctx.eps)[0];
}

mx::array RunMsaColBackward(const EvoTrunkBlockContext& ctx,
                            const EvoTrunkBlockTape& tape,
                            const mx::array& msa_after_row,
                            const mx::array& d_msa,
                            const mx::array& msa_mask_3d,
                            int mm_t,
                            const mx::array& bf16_slab,
                            const mx::array& f32_slab,
                            const mx::array& eps_arr,
                            bool batched) {
  const int T = static_cast<int>(ctx.T);
  const int S = static_cast<int>(ctx.S);
  const int N = static_cast<int>(ctx.N);
  const int64_t b_bf16 = ctx.bf16_block_base;
  const int64_t b_f32 = ctx.f32_block_base;
  const mx::Shape ms = batched ? mx::Shape{T, S, N, kEvoTrunkCm}
                               : mx::Shape{S, N, kEvoTrunkCm};

  mx::array mc_qln_s =
      SliceF32(f32_slab, b_f32, kEvoF32Off.msa_col_qln_s, {kEvoTrunkCm});
  mx::array mc_qln_o =
      SliceF32(f32_slab, b_f32, kEvoF32Off.msa_col_qln_o, {kEvoTrunkCm});
  mx::array mc_w_qkvg =
      SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_col_w_qkvg,
                {kEvoTrunkCm, 4 * kEvoTrunkCm});
  mx::array mc_w_o = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_col_w_o,
                               {kEvoTrunkCm, kEvoTrunkCm});

  if (S == 1) {
    mx::array mc_qkvg =
        tape.msa_col_qkvg.has_value()
            ? mx::reshape(AsContigBf16(*tape.msa_col_qkvg),
                          {T, 1, N, 4, kEvoTrunkHmsa, kEvoTrunkDmsa})
            : mx::reshape(
                  mx::matmul(
                      mx::reshape(HaikuLayerNormForward(
                                      {msa_after_row, mc_qln_s, mc_qln_o,
                                       eps_arr})[0],
                                  {T * N, kEvoTrunkCm}),
                      mc_w_qkvg),
                  {T, 1, N, 4, kEvoTrunkHmsa, kEvoTrunkDmsa});
    mx::array d_mc_wa = mx::reshape(
        mx::matmul(mx::reshape(d_msa, {T * N, kEvoTrunkCm}),
                   mx::transpose(mc_w_o)),
        ms);
    if (UseMsaS2Fused()) {
      mx::array d_vg = RunMsaCol1GateBwdVg(
          T, N, d_mc_wa, mc_qkvg, bf16_slab,
          static_cast<uint64_t>(b_bf16 + kEvoBf16Off.msa_col_gb), batched);
      mx::array w_vg = AsContigBf16(
          mx::slice(mc_w_qkvg, {0, 2 * kEvoTrunkCm},
                    {kEvoTrunkCm, 4 * kEvoTrunkCm}));
      mx::array d_ln_mc = mx::reshape(
          mx::matmul(mx::reshape(d_vg, {T * N, 2 * kEvoTrunkCm}),
                     mx::transpose(w_vg)),
          ms);
      return FusedResLnBackward(
          {AlignOffset0(d_msa, 8), AlignOffset0(d_ln_mc, 8),
           AlignOffset0(msa_after_row, 8), AlignOffset0(mc_qln_s, 16), eps_arr},
          ctx.eps)[0];
    }
    mx::array d_qkvg = RunMsaCol1GateBwd(
        T, N, d_mc_wa, mc_qkvg, bf16_slab,
        static_cast<uint64_t>(b_bf16 + kEvoBf16Off.msa_col_gb), batched);
    mx::array d_ln_mc = mx::reshape(
        mx::matmul(mx::reshape(d_qkvg, {T * N, 4 * kEvoTrunkCm}),
                   mx::transpose(mc_w_qkvg)),
        ms);
    return FusedResLnBackward(
        {AlignOffset0(d_msa, 8), AlignOffset0(d_ln_mc, 8),
         AlignOffset0(msa_after_row, 8), AlignOffset0(mc_qln_s, 16), eps_arr},
        ctx.eps)[0];
  }

  if (S == 2) {
    if (UseMsaS2Fused()) {
      mx::array msa_mask_bf16 = AsContigBf16(msa_mask_3d);
      mx::array mc_qkvg = mx::zeros({1}, mx::bfloat16);
      if (tape.msa_col_qkvg.has_value()) {
        mc_qkvg = mx::reshape(AsContigBf16(*tape.msa_col_qkvg),
                              {T, 2, N, 4, kEvoTrunkHmsa, kEvoTrunkDmsa});
      } else {
        mx::array valid_s2 =
            ctx.msa_mask_s2_sanitized.has_value()
                ? *ctx.msa_mask_s2_sanitized
                : mx::greater(AsContigF32(msa_mask_3d),
                              mx::array(0.5f, mx::float32));
        mx::array keep_cond = mx::logical_or(
            mx::reshape(valid_s2, {mm_t, 2, N, 1}),
            mx::isfinite(mx::reshape(msa_after_row, {T, 2, N, kEvoTrunkCm})));
        mx::array sanitized = mx::reshape(
            mx::where(keep_cond,
                      mx::reshape(msa_after_row, {T, 2, N, kEvoTrunkCm}),
                      mx::array(0.0f, mx::bfloat16)),
            ms);
        mc_qkvg = mx::reshape(
            mx::matmul(mx::reshape(HaikuLayerNormForward(
                                       {sanitized, mc_qln_s, mc_qln_o,
                                        eps_arr})[0],
                                   {T * 2 * N, kEvoTrunkCm}),
                       mc_w_qkvg),
            {T, 2, N, 4, kEvoTrunkHmsa, kEvoTrunkDmsa});
      }
      mx::array d_mc_wa = mx::reshape(
          mx::matmul(mx::reshape(d_msa, {T * 2 * N, kEvoTrunkCm}),
                     mx::transpose(mc_w_o)),
          ms);
      mx::array d_qkvg = RunMsaCol2CollapseBwd(
          T, N, (mm_t > 1), d_mc_wa, mc_qkvg, msa_mask_bf16, bf16_slab,
          static_cast<uint64_t>(b_bf16 + kEvoBf16Off.msa_col_gb), batched);
      mx::array d_ln_mc = mx::reshape(
          mx::matmul(mx::reshape(d_qkvg, {T * 2 * N, 4 * kEvoTrunkCm}),
                     mx::transpose(mc_w_qkvg)),
          ms);
      return RunMsaCol2MaskedResLnBwd(
          T, N, (mm_t > 1), ctx.eps, d_msa, d_ln_mc, msa_after_row,
          msa_mask_bf16, mc_qln_s, batched);
    }
    mx::array valid_s2 =
        ctx.msa_mask_s2_sanitized.has_value()
            ? *ctx.msa_mask_s2_sanitized
            : mx::greater(AsContigF32(msa_mask_3d), mx::array(0.5f, mx::float32));
    mx::array keep_cond = mx::logical_or(
        mx::reshape(valid_s2, {mm_t, 2, N, 1}),
        mx::isfinite(mx::reshape(msa_after_row, {T, 2, N, kEvoTrunkCm})));
    mx::array sanitized = mx::reshape(
        mx::where(keep_cond, mx::reshape(msa_after_row, {T, 2, N, kEvoTrunkCm}),
                  mx::array(0.0f, mx::bfloat16)),
        ms);
    mx::array mc_qkvg =
        tape.msa_col_qkvg.has_value()
            ? mx::reshape(AsContigBf16(*tape.msa_col_qkvg),
                          {T, 2, N, 4, kEvoTrunkHmsa, kEvoTrunkDmsa})
            : mx::reshape(
                  mx::matmul(
                      mx::reshape(HaikuLayerNormForward(
                                      {sanitized, mc_qln_s, mc_qln_o,
                                       eps_arr})[0],
                                  {T * 2 * N, kEvoTrunkCm}),
                      mc_w_qkvg),
                  {T, 2, N, 4, kEvoTrunkHmsa, kEvoTrunkDmsa});
    mx::array d_mc_wa = mx::reshape(
        mx::matmul(mx::reshape(d_msa, {T * 2 * N, kEvoTrunkCm}),
                   mx::transpose(mc_w_o)),
        ms);
    mx::array d_qkvg = RunMsaCol2CollapseBwd(
        T, N, (mm_t > 1), d_mc_wa, mc_qkvg, AsContigBf16(msa_mask_3d),
        bf16_slab, static_cast<uint64_t>(b_bf16 + kEvoBf16Off.msa_col_gb),
        batched);
    mx::array d_ln_mc = mx::reshape(
        mx::matmul(mx::reshape(d_qkvg, {T * 2 * N, 4 * kEvoTrunkCm}),
                   mx::transpose(mc_w_qkvg)),
        ms);
    mx::array d_sanitized =
        HaikuLayerNormBackward(
            {sanitized, mc_qln_s,
             HaikuLayerNormForward({sanitized, mc_qln_s, mc_qln_o, eps_arr})[1],
             d_ln_mc},
            /*need_param_grads=*/false)[0];
    mx::array d_from_attn = mx::reshape(
        mx::where(keep_cond, mx::reshape(d_sanitized, {T, 2, N, kEvoTrunkCm}),
                  mx::array(0.0f, mx::bfloat16)),
        ms);
    return mx::add(d_msa, d_from_attn);
  }

  // General S > 2 path: recompute scaled QKVG & FlashTriAttn forward with exact
  // -1e9 additive mask (ensures consistent q scaling regardless of tape format).
  mx::array msa_t =
      mx::swapaxes(mx::reshape(msa_after_row, {T, S, N, kEvoTrunkCm}), 1, 2);
  mx::array ln_mc =
      HaikuLayerNormForward({msa_t, mc_qln_s, mc_qln_o, eps_arr})[0];
  mx::array mc_qkvg = mx::reshape(
      mx::matmul(mx::reshape(ln_mc, {T * N * S, kEvoTrunkCm}), mc_w_qkvg),
      {T, N, S, 4, kEvoTrunkHmsa, kEvoTrunkDmsa});
  const mx::array q_scale(0.1767578125f, mx::bfloat16);  // bf16(32^-0.5)
  mx::array mc_q = mx::multiply(
      mx::slice(mc_qkvg, {0, 0, 0, 0, 0, 0},
                {T, N, S, 1, kEvoTrunkHmsa, kEvoTrunkDmsa}),
      q_scale);
  mx::array mc_kvg = mx::slice(mc_qkvg, {0, 0, 0, 1, 0, 0},
                               {T, N, S, 4, kEvoTrunkHmsa, kEvoTrunkDmsa});
  mx::array mc_qkvg_scaled = mx::concatenate({mc_q, mc_kvg}, 3);
  mx::array mc_gb = AlignOffset0(
      SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_col_gb,
                {kEvoTrunkHmsa, kEvoTrunkDmsa}),
      8);
  mx::array mc_zero_bias = mx::zeros({T, kEvoTrunkHmsa, S, S}, mx::bfloat16);

  mx::array mc_raw_bias = mx::zeros({1}, mx::bfloat16);
  if (ctx.msa_col_raw_bias.has_value() && ctx.msa_col_raw_bias->size() >= 8) {
    mx::array rb = AsContigBf16(*ctx.msa_col_raw_bias);
    const int tm = (rb.ndim() == 5) ? rb.shape(0) : 1;
    mc_raw_bias = AlignOffset0(mx::reshape(rb, {tm, N, 1, 1, S}), 8);
  } else {
    mc_raw_bias = mx::reshape(
        mx::astype(
            mx::multiply(mx::array(1.0e9f, mx::float32),
                         mx::subtract(mx::swapaxes(AsContigF32(msa_mask_3d), -1, -2),
                                      mx::array(1.0f, mx::float32))),
            mx::bfloat16),
        {mm_t, N, 1, 1, S});
  }

  auto mc_fwd = RunFlashQkvgFwd(batched, mc_qkvg_scaled, mc_gb, mc_raw_bias,
                                mc_zero_bias);
  mx::array d_msa_t =
      mx::swapaxes(mx::reshape(d_msa, {T, S, N, kEvoTrunkCm}), 1, 2);
  mx::array d_mc_wa = mx::reshape(
      mx::matmul(mx::reshape(d_msa_t, {T * N * S, kEvoTrunkCm}),
                 mx::transpose(mc_w_o)),
      {T, N, S, kEvoTrunkHmsa, kEvoTrunkDmsa});
  auto mc_bwd = RunFlashQkvgBwd(batched, mc_qkvg_scaled, mc_gb, mc_fwd[0],
                                mc_fwd[1], d_mc_wa, mc_raw_bias, mc_zero_bias);
  mx::array d_q_unscaled = mx::multiply(
      mx::slice(mc_bwd[0], {0, 0, 0, 0, 0, 0},
                {T, N, S, 1, kEvoTrunkHmsa, kEvoTrunkDmsa}),
      q_scale);
  mx::array d_kvg = mx::slice(mc_bwd[0], {0, 0, 0, 1, 0, 0},
                              {T, N, S, 4, kEvoTrunkHmsa, kEvoTrunkDmsa});
  mx::array d_qkvg_unscaled = mx::concatenate({d_q_unscaled, d_kvg}, 3);
  mx::array d_ln_mc = mx::reshape(
      mx::matmul(mx::reshape(d_qkvg_unscaled, {T * N * S, 4 * kEvoTrunkCm}),
                 mx::transpose(mc_w_qkvg)),
      {T, N, S, kEvoTrunkCm});
  mx::array d_msa_t_out = FusedResLnBackward(
      {AlignOffset0(d_msa_t, 8), AlignOffset0(d_ln_mc, 8),
       AlignOffset0(msa_t, 8), AlignOffset0(mc_qln_s, 16), eps_arr},
      ctx.eps)[0];
  return mx::reshape(mx::swapaxes(d_msa_t_out, 1, 2), ms);
}

std::pair<mx::array, mx::array> RunMsaRowBackward(
    const EvoTrunkBlockContext& ctx,
    const EvoTrunkBlockTape& tape,
    const mx::array& msa_row_in,
    const mx::array& pair_bias_src,
    const mx::array& d_msa,
    const mx::array& msa_mask_3d,
    int mm_t,
    const mx::array& bf16_slab,
    const mx::array& f32_slab,
    const mx::array& rng_keys,
    uint64_t rng_t_stride,
    const mx::array& eps_arr,
    bool batched) {
  const int T = static_cast<int>(ctx.T);
  const int S = static_cast<int>(ctx.S);
  const int N = static_cast<int>(ctx.N);
  const int64_t b_bf16 = ctx.bf16_block_base;
  const int64_t b_f32 = ctx.f32_block_base;
  const float eff_dr = ctx.use_dropout ? ctx.eff_dr_msa : 0.0f;
  const mx::Shape ms = batched ? mx::Shape{T, S, N, kEvoTrunkCm}
                               : mx::Shape{S, N, kEvoTrunkCm};
  const uint64_t mr_slot =
      ctx.opm_first ? static_cast<uint64_t>(kEvoSlotMsaRow)
                    : static_cast<uint64_t>(kEvoSlotMsaRow - 1);

  mx::array safe_msa_row_bias = mx::zeros({1}, mx::bfloat16);
  mx::array msa_row_valid = mx::zeros({1}, mx::bfloat16);
  bool mr_batched = false;
  if (ctx.safe_msa_row_bias.has_value() && ctx.msa_row_valid.has_value()) {
    mx::array sb = AsContigBf16(*ctx.safe_msa_row_bias);
    mx::array rv = AsContigBf16(*ctx.msa_row_valid);
    const int tm = (sb.ndim() == 5) ? sb.shape(0) : 1;
    safe_msa_row_bias = mx::reshape(sb, {tm, S, 1, 1, N});
    msa_row_valid = mx::reshape(rv, {tm, S});
    mr_batched = (tm > 1);
  } else {
    auto [sb, rv] = BuildSafeMaskBias(AsContigF32(msa_mask_3d), mm_t, S, N);
    safe_msa_row_bias = sb;
    msa_row_valid = rv;
    mr_batched = (mm_t > 1);
  }

  const bool use_indexed_msa_drop =
      ctx.orig_idx.has_value() && eff_dr > 0.0f && eff_dr < 1.0f;
  mx::array msa_rng_or_mask = rng_keys;
  if (use_indexed_msa_drop) {
    mx::array rng_msa_row =
        (rng_t_stride > 0ULL)
            ? mx::contiguous(mx::reshape(
                  mx::slice(mx::reshape(rng_keys, {T, 10, 2}),
                            {0, static_cast<int>(mr_slot), 0},
                            {T, static_cast<int>(mr_slot + 1), 2}),
                  {T, 2}))
            : mx::contiguous(mx::slice(
                  rng_keys, {static_cast<mx::ShapeElem>(mr_slot * 2ULL)},
                  {static_cast<mx::ShapeElem>(mr_slot * 2ULL + 2ULL)}));
    msa_rng_or_mask = GenerateBlockMsaRowKeepMaskIndexed(
        T, N, rng_msa_row, eff_dr, /*use_dropout=*/true, *ctx.orig_idx);
  }
  mx::array d_mr_out = RunMsaDropResAddBwd(
      T, S, N, mr_batched, eff_dr, d_msa, msa_row_valid, msa_rng_or_mask,
      mr_slot, rng_t_stride, batched, use_indexed_msa_drop);

  mx::array mr_qln_s =
      SliceF32(f32_slab, b_f32, kEvoF32Off.msa_row_qln_s, {kEvoTrunkCm});
  mx::array mr_qln_o =
      SliceF32(f32_slab, b_f32, kEvoF32Off.msa_row_qln_o, {kEvoTrunkCm});
  mx::array mr_w_qkvg =
      SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_row_w_qkvg,
                {kEvoTrunkCm, 4 * kEvoTrunkCm});
  mx::array mr_gb = AlignOffset0(
      SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_row_gb,
                {kEvoTrunkHmsa, kEvoTrunkDmsa}),
      8);
  mx::array mr_w_o = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_row_w_o,
                               {kEvoTrunkCm, kEvoTrunkCm});

  mx::array mr_qkvg = AlignOffset0(
      tape.msa_row_qkvg.has_value()
          ? mx::reshape(AsContigBf16(*tape.msa_row_qkvg),
                        {T, S, N, 4, kEvoTrunkHmsa, kEvoTrunkDmsa})
          : mx::reshape(
                mx::matmul(
                    mx::reshape(HaikuLayerNormForward(
                                    {msa_row_in, mr_qln_s, mr_qln_o,
                                     eps_arr})[0],
                                {T * S * N, kEvoTrunkCm}),
                    mr_w_qkvg),
                {T, S, N, 4, kEvoTrunkHmsa, kEvoTrunkDmsa}),
      8);
  mx::array msa_row_bias_4d = AlignOffset0(
      tape.msa_row_bias.has_value()
          ? mx::reshape(AsContigBf16(*tape.msa_row_bias),
                        {T, kEvoTrunkHmsa, N, N})
          : mx::reshape(
                RunProj8Fwd(T, N, ctx.eps, pair_bias_src, bf16_slab, f32_slab,
                            static_cast<uint64_t>(b_f32 +
                                                  kEvoF32Off.msa_row_zln_s),
                            static_cast<uint64_t>(b_f32 +
                                                  kEvoF32Off.msa_row_zln_o),
                            static_cast<uint64_t>(
                                b_bf16 + kEvoBf16Off.msa_row_feat_2d_w),
                            batched),
                {T, kEvoTrunkHmsa, N, N}),
      8);
  mx::array safe_msa_row_bias_a = AlignOffset0(safe_msa_row_bias, 8);

  mx::array mr_out = mx::zeros({1}, mx::bfloat16);
  mx::array mr_lse = mx::zeros({1}, mx::float32);
  if (tape.msa_row_out.has_value() && tape.msa_row_lse.has_value()) {
    mr_out = AlignOffset0(
        mx::reshape(AsContigBf16(*tape.msa_row_out),
                    {T, S, N, kEvoTrunkHmsa, kEvoTrunkDmsa}),
        8);
    mr_lse = AlignOffset0(
        mx::reshape(AsContigF32(*tape.msa_row_lse),
                    {T, S, kEvoTrunkHmsa, N, 2}),
        16);
  } else {
    auto fwd = RunFlashQkvgFwd(batched, mr_qkvg, mr_gb, safe_msa_row_bias_a,
                               msa_row_bias_4d);
    mr_out = fwd[0];
    mr_lse = fwd[1];
  }

  mx::array d_mr_attn = mx::reshape(
      mx::matmul(mx::reshape(d_mr_out, {T * S * N, kEvoTrunkCm}),
                 mx::transpose(mr_w_o)),
      {T, S, N, kEvoTrunkHmsa, kEvoTrunkDmsa});
  auto mr_bwd = (UseMsaRowS4Fused() && S <= 4 && N >= 16)
                    ? RunMsaRowS4BwdKernel(T, S, N, mr_batched, mr_qkvg, mr_gb,
                                           mr_out, mr_lse, d_mr_attn,
                                           safe_msa_row_bias_a, msa_row_bias_4d)
                    : RunFlashQkvgBwd(batched, mr_qkvg, mr_gb, mr_out, mr_lse,
                                      d_mr_attn, safe_msa_row_bias_a,
                                      msa_row_bias_4d);
  mx::array d_ln_mr = mx::reshape(
      mx::matmul(mx::reshape(mr_bwd[0], {T * S * N, 4 * kEvoTrunkCm}),
                 mx::transpose(mr_w_qkvg)),
      ms);
  mx::array d_msa_prev = FusedResLnBackward(
      {AlignOffset0(d_msa, 8), AlignOffset0(d_ln_mr, 8),
       AlignOffset0(msa_row_in, 8), AlignOffset0(mr_qln_s, 16), eps_arr},
      ctx.eps)[0];
  mx::Shape bias_shape = batched ? mx::Shape{T, kEvoTrunkHmsa, N, N}
                                 : mx::Shape{kEvoTrunkHmsa, N, N};
  return {d_msa_prev, mx::reshape(mr_bwd[1], bias_shape)};
}

}  // namespace

void RunEvoBlockMsaOpmBackward(const EvoTrunkBlockContext& ctx,
                               const EvoTrunkBlockTape& tape,
                               const mx::array& msa_mask,
                               const mx::array& d_msa_row_bias,
                               mx::array& d_msa,
                               mx::array& d_pair) {
  if (ctx.pair_only) return;
  if (!ctx.bf16_slab.has_value() || !ctx.f32_slab.has_value()) {
    throw std::invalid_argument(
        "RunEvoBlockMsaOpmBackward: missing bf16_slab/f32_slab in ctx");
  }
  const int T = static_cast<int>(ctx.T);
  const int S = static_cast<int>(ctx.S);
  const int N = static_cast<int>(ctx.N);
  const bool batched = ctx.batched || (T > 1);
  if (T == 0 || S == 0 || N == 0) return;

  const mx::array bf16_slab =
      AlignOffset0(Flatten1DContig(*ctx.bf16_slab, mx::bfloat16), 16);
  const mx::array f32_slab =
      AlignOffset0(Flatten1DContig(*ctx.f32_slab, mx::float32), 16);
  const int64_t b_bf16 = ctx.bf16_block_base;
  const int64_t b_f32 = ctx.f32_block_base;
  const mx::array eps_arr = MakeEpsArr(ctx);
  auto [rng_keys, batched_rng] = PrepareRngBlock(ctx);
  const uint64_t rng_t_stride = batched_rng ? 10ULL : 0ULL;

  // Keep msa_mask in FP32 so nonbinary masks preserve precision in OPM and
  // attention biases.
  mx::array msa_mask_3d = mx::zeros({1, S, N}, mx::float32);
  const int mm_t = NormalizeMaskBatch(AsContigF32(msa_mask), T, S, N,
                                      "RunEvoBlockMsaOpmBackward", &msa_mask_3d);

  const mx::Shape ms = batched ? mx::Shape{T, S, N, kEvoTrunkCm}
                               : mx::Shape{S, N, kEvoTrunkCm};
  const mx::Shape ps = batched ? mx::Shape{T, N, N, kEvoTrunkCz}
                               : mx::Shape{N, N, kEvoTrunkCz};
  mx::array dm = AlignOffset0(mx::reshape(AsContigBf16(d_msa), ms), 8);
  mx::array dp = AlignOffset0(mx::reshape(AsContigBf16(d_pair), ps), 8);

  if (!tape.msa_in.has_value() ||
      (!ctx.opm_first && !tape.pair_in.has_value()) ||
      !tape.pair_after_opm.has_value() || !tape.msa_after_row.has_value() ||
      !tape.msa_after_col.has_value()) {
    throw std::invalid_argument(
        "RunEvoBlockMsaOpmBackward: missing required T1/T2 MSA/OPM checkpoints");
  }
  const mx::array msa_in =
      AlignOffset0(mx::reshape(AsContigBf16(*tape.msa_in), ms), 8);
  const mx::array pair_after_opm =
      AlignOffset0(mx::reshape(AsContigBf16(*tape.pair_after_opm), ps), 8);
  const mx::array msa_after_row =
      AlignOffset0(mx::reshape(AsContigBf16(*tape.msa_after_row), ms), 8);
  const mx::array msa_after_col =
      AlignOffset0(mx::reshape(AsContigBf16(*tape.msa_after_col), ms), 8);

  mx::array opm_inv_norm = mx::zeros({1, N, N}, mx::float32);
  bool inv_norm_batched = false;
  if (ctx.opm_inv_norm.has_value()) {
    mx::array in_arr = AsContigF32(*ctx.opm_inv_norm);
    inv_norm_batched = (in_arr.ndim() == 3 && in_arr.shape(0) > 1);
    opm_inv_norm = in_arr;
  } else {
    mx::array mm_f32 = AsContigF32(msa_mask_3d);
    mx::array opm_norm = mx::matmul(mx::swapaxes(mm_f32, -1, -2), mm_f32);
    opm_inv_norm = mx::divide(
        mx::array(1.0f, mx::float32),
        mx::add(opm_norm, mx::array(1.0e-3f, mx::float32)));
    inv_norm_batched = (mm_t > 1);
  }

  (void)d_msa_row_bias;  // Computed analytically from MSARowAttn backward below.

  if (ctx.opm_first) {
    // Multimer reverse order: MSATrans -> MSACol -> MSARow -> OpmPostProj8 -> OPM.
    dm = RunMsaTransBackward(ctx, tape, msa_after_col, dm, bf16_slab, f32_slab,
                             eps_arr, batched);
    dm = RunMsaColBackward(ctx, tape, msa_after_row, dm, msa_mask_3d, mm_t,
                           bf16_slab, f32_slab, eps_arr, batched);
    auto [dm_prev, d_bias_local] = RunMsaRowBackward(
        ctx, tape, msa_in, pair_after_opm, dm, msa_mask_3d, mm_t, bf16_slab,
        f32_slab, rng_keys, rng_t_stride, eps_arr, batched);
    dm = dm_prev;

    if (S == 2 && UseM11OpmBwd() && N >= 16) {
      const mx::array opm_w_lr = SliceBf16(
          bf16_slab, b_bf16, kEvoBf16Off.opm_w_lr,
          {kEvoTrunkCm, 2 * kEvoTrunkCopm});
      const mx::array opm_ln_s =
          SliceF32(f32_slab, b_f32, kEvoF32Off.opm_ln_s, {kEvoTrunkCm});
      mx::array lr_4d = mx::zeros({T, 2, N, 2 * kEvoTrunkCopm}, mx::bfloat16);
      if (tape.opm_lr.has_value()) {
        lr_4d = mx::reshape(AsContigBf16(*tape.opm_lr),
                            {T, 2, N, 2 * kEvoTrunkCopm});
      } else {
        const mx::array opm_b_lr = mx::astype(
            SliceF32(f32_slab, b_f32, kEvoF32Off.opm_b_lr, {2 * kEvoTrunkCopm}),
            mx::bfloat16);
        mx::array ln_msa =
            tape.opm_ln_msa.has_value()
                ? mx::reshape(AsContigBf16(*tape.opm_ln_msa),
                              {T, 2, N, kEvoTrunkCm})
                : HaikuLayerNormForward(
                      {mx::reshape(msa_in, {T, 2, N, kEvoTrunkCm}),
                       opm_ln_s,
                       SliceF32(f32_slab, b_f32, kEvoF32Off.opm_ln_o,
                                {kEvoTrunkCm}),
                       eps_arr})[0];
        mx::array m_col_f32 = mx::reshape(
            AsContigF32(msa_mask_3d), {mm_t, 2, N, 1});
        lr_4d = AsContigBf16(mx::multiply(
            mx::reshape(
                mx::addmm(opm_b_lr,
                          mx::reshape(ln_msa, {T * 2 * N, kEvoTrunkCm}),
                          opm_w_lr, 1.0f, 1.0f),
                {T, 2, N, 2 * kEvoTrunkCopm}),
            m_col_f32));
      }
      auto opm_b = RunM11OpmPostFoldBwdS2(
          T, N, /*emit_pair_bwd=*/true, inv_norm_batched, (mm_t > 1), ctx.eps,
          dp, d_bias_local, pair_after_opm, opm_inv_norm, lr_4d, msa_mask_3d,
          bf16_slab, f32_slab, b_bf16, b_f32, batched);
      dp = opm_b[0];
      mx::array d_lr = opm_b[1];
      mx::array d_ln_msa = mx::reshape(
          mx::matmul(mx::reshape(d_lr, {T * 2 * N, 2 * kEvoTrunkCopm}),
                     mx::transpose(opm_w_lr)),
          ms);
      dm = FusedResLnBackward(
          {AlignOffset0(dm, 8), AlignOffset0(d_ln_msa, 8),
           msa_in, AlignOffset0(opm_ln_s, 16), eps_arr},
          ctx.eps)[0];
    } else {
      auto opm_post = RunOpmPostLnProj8Bwd(
          T, N, /*emit_opm_raw=*/true, inv_norm_batched, ctx.eps, dp,
          d_bias_local, pair_after_opm, opm_inv_norm, bf16_slab, f32_slab,
          static_cast<uint64_t>(b_f32 + kEvoF32Off.msa_row_zln_s),
          static_cast<uint64_t>(b_bf16 + kEvoBf16Off.msa_row_feat_2d_w), batched);
      dp = opm_post[0];
      mx::array d_opm_raw = opm_post[1];

      dm = ComputeOpmBackward(
          ctx, tape, msa_in, dm, d_opm_raw, msa_mask_3d, mm_t, bf16_slab, f32_slab,
          eps_arr, batched);
    }
  } else {
    // Monomer reverse order: OPM -> MSATrans -> MSACol -> MSARow -> Proj8Zln(pair_in).
    const mx::array pair_in =
        AlignOffset0(mx::reshape(AsContigBf16(*tape.pair_in), ps), 8);
    // Recompute msa_after_trans without assuming BF16 msa_trans_h (M3-1 saves
    // packed uint32[..., 32]); ComputeOpmBackward consumes tape.opm_lr /
    // tape.opm_ln_msa directly.
    mx::array mt_ln_s = AlignOffset0(
        SliceF32(f32_slab, b_f32, kEvoF32Off.msa_trans_ln_s, {kEvoTrunkCm}),
        16);
    mx::array mt_ln_o = AlignOffset0(
        SliceF32(f32_slab, b_f32, kEvoF32Off.msa_trans_ln_o, {kEvoTrunkCm}),
        16);
    mx::array mt_w1 = AlignOffset0(
        SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_trans_w1,
                  {kEvoTrunkCm, kEvoTrunkHmt}),
        8);
    mx::array mt_b1 = AlignOffset0(
        SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_trans_b1, {kEvoTrunkHmt}),
        8);
    mx::array mt_w2 = AlignOffset0(
        SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_trans_w2,
                  {kEvoTrunkHmt, kEvoTrunkCm}),
        8);
    mx::array mt_b2 = AlignOffset0(
        SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_trans_b2, {kEvoTrunkCm}),
        8);
    mx::array ln_mt =
        HaikuLayerNormForward({msa_after_col, mt_ln_s, mt_ln_o, eps_arr})[0];
    mx::array mt_out = PairTransitionForward(
        {AlignOffset0(ln_mt, 8), mt_w1, mt_b1, mt_w2, mt_b2},
        /*add_residual=*/false, /*need_mask=*/false)[0];
    mx::array msa_after_trans = mx::add(msa_after_col, mt_out);

    if (S == 2 && UseM11OpmBwd() && N >= 16) {
      const mx::array opm_w_lr = SliceBf16(
          bf16_slab, b_bf16, kEvoBf16Off.opm_w_lr,
          {kEvoTrunkCm, 2 * kEvoTrunkCopm});
      const mx::array opm_ln_s =
          SliceF32(f32_slab, b_f32, kEvoF32Off.opm_ln_s, {kEvoTrunkCm});
      mx::array lr_4d = mx::zeros({T, 2, N, 2 * kEvoTrunkCopm}, mx::bfloat16);
      if (tape.opm_lr.has_value()) {
        lr_4d = mx::reshape(AsContigBf16(*tape.opm_lr),
                            {T, 2, N, 2 * kEvoTrunkCopm});
      } else {
        const mx::array opm_b_lr = mx::astype(
            SliceF32(f32_slab, b_f32, kEvoF32Off.opm_b_lr, {2 * kEvoTrunkCopm}),
            mx::bfloat16);
        mx::array ln_msa =
            tape.opm_ln_msa.has_value()
                ? mx::reshape(AsContigBf16(*tape.opm_ln_msa),
                              {T, 2, N, kEvoTrunkCm})
                : HaikuLayerNormForward(
                      {mx::reshape(msa_after_trans, {T, 2, N, kEvoTrunkCm}),
                       opm_ln_s,
                       SliceF32(f32_slab, b_f32, kEvoF32Off.opm_ln_o,
                                {kEvoTrunkCm}),
                       eps_arr})[0];
        mx::array m_col_f32 = mx::reshape(
            AsContigF32(msa_mask_3d), {mm_t, 2, N, 1});
        lr_4d = AsContigBf16(mx::multiply(
            mx::reshape(
                mx::addmm(opm_b_lr,
                          mx::reshape(ln_msa, {T * 2 * N, kEvoTrunkCm}),
                          opm_w_lr, 1.0f, 1.0f),
                {T, 2, N, 2 * kEvoTrunkCopm}),
            m_col_f32));
      }
      auto opm_b = RunM11OpmPostFoldBwdS2(
          T, N, /*emit_pair_bwd=*/false, inv_norm_batched, (mm_t > 1), ctx.eps,
          dp, dp, pair_in, opm_inv_norm, lr_4d, msa_mask_3d,
          bf16_slab, f32_slab, b_bf16, b_f32, batched);
      mx::array d_lr = opm_b[0];
      mx::array d_ln_msa = mx::reshape(
          mx::matmul(mx::reshape(d_lr, {T * 2 * N, 2 * kEvoTrunkCopm}),
                     mx::transpose(opm_w_lr)),
          ms);
      dm = FusedResLnBackward(
          {AlignOffset0(dm, 8), AlignOffset0(d_ln_msa, 8),
           AlignOffset0(msa_after_trans, 8), AlignOffset0(opm_ln_s, 16), eps_arr},
          ctx.eps)[0];
    } else {
      mx::array inv_bcast = inv_norm_batched
                                ? mx::reshape(opm_inv_norm, {T, N, N, 1})
                                : mx::reshape(opm_inv_norm, {1, N, N, 1});
      mx::array d_opm_raw = mx::reshape(
          mx::astype(mx::multiply(AsContigF32(mx::reshape(dp, {T, N, N, kEvoTrunkCz})),
                                  inv_bcast),
                     mx::bfloat16),
          ps);
      dm = ComputeOpmBackward(
          ctx, tape, msa_after_trans, dm, d_opm_raw, msa_mask_3d, mm_t, bf16_slab,
          f32_slab, eps_arr, batched);
    }

    dm = RunMsaTransBackward(ctx, tape, msa_after_col, dm, bf16_slab, f32_slab,
                             eps_arr, batched);
    dm = RunMsaColBackward(ctx, tape, msa_after_row, dm, msa_mask_3d, mm_t,
                           bf16_slab, f32_slab, eps_arr, batched);
    auto [dm_prev, d_bias_local] = RunMsaRowBackward(
        ctx, tape, msa_in, pair_in, dm, msa_mask_3d, mm_t, bf16_slab, f32_slab,
        rng_keys, rng_t_stride, eps_arr, batched);
    dm = dm_prev;

    dp = RunOpmPostLnProj8Bwd(
        T, N, /*emit_opm_raw=*/false, inv_norm_batched, ctx.eps, dp,
        d_bias_local, pair_in, opm_inv_norm, bf16_slab, f32_slab,
        static_cast<uint64_t>(b_f32 + kEvoF32Off.msa_row_zln_s),
        static_cast<uint64_t>(b_bf16 + kEvoBf16Off.msa_row_feat_2d_w),
        batched)[0];
  }

  d_msa = dm;
  d_pair = dp;
}

bool MsaS2FusedAvailable() { return Metal4NaxAvailable(); }

// Fused S<=2 MSA Column attention backward (closed-form sigmoid/gate + masked
// LayerNorm+residual backward).
// inputs (4 arrays): {d_out [T,S,N,8,32] bf16, qkvg [T,S,N,4,8,32] bf16,
//                     msa_mask [Tm,S,N] bf16, gb [8,32] bf16}
// Returns: {d_qkvg [T,S,N,4,8,32] bf16} (for S==1 or S==2).
// Alternate full-block 9-array inputs:
//   {d_msa, msa_after_row, msa_mask, qkvg_or_empty, w_qkvg, w_o, gb, qln_s,
//    qln_o} -> returns {d_msa_prev}.
std::vector<mlx::core::array> RunMsaCol2FusedBackward(
    const std::vector<mlx::core::array>& inputs,
    int T,
    int S,
    int N,
    bool mask_batched) {
  if (S != 1 && S != 2) {
    throw std::invalid_argument("RunMsaCol2FusedBackward: S must be 1 or 2");
  }
  if (inputs.size() == 4) {
    mx::array gb_flat = Flatten1DContig(inputs[3], mx::bfloat16);
    if (S == 1) {
      return {RunMsaCol1GateBwd(T, N, inputs[0], inputs[1], gb_flat, 0, true)};
    }
    return {RunMsaCol2CollapseBwd(T, N, mask_batched, inputs[0], inputs[1],
                                    inputs[2], gb_flat, 0, true)};
  }
  if (inputs.size() < 9) {
    throw std::invalid_argument(
        "RunMsaCol2FusedBackward: expected 4 or 9 inputs");
  }
  mx::Shape ms{T, S, N, static_cast<int>(kEvoTrunkCm)};
  mx::array d_msa = mx::reshape(AsContigBf16(inputs[0]), ms);
  mx::array msa_after_row = mx::reshape(AsContigBf16(inputs[1]), ms);
  mx::array msa_mask_bf16 = AsContigBf16(inputs[2]);
  mx::array w_qkvg = AsContigBf16(inputs[4]);
  mx::array w_o = AsContigBf16(inputs[5]);
  mx::array gb_flat = Flatten1DContig(inputs[6], mx::bfloat16);
  mx::array qln_s = AsContigF32(inputs[7]);
  mx::array qln_o = AsContigF32(inputs[8]);
  mx::array eps_arr = mx::reshape(mx::array(1e-5f, mx::float32), {1});

  mx::array qkvg = mx::zeros({1}, mx::bfloat16);
  if (inputs[3].size() > 0) {
    qkvg = mx::reshape(AsContigBf16(inputs[3]),
                       {T, S, N, 4, static_cast<int>(kEvoTrunkHmsa),
                        static_cast<int>(kEvoTrunkDmsa)});
  } else {
    mx::array ln_src = msa_after_row;
    if (S == 2) {
      const int mm_t = mask_batched ? T : 1;
      mx::array valid_s2 = mx::greater(AsContigF32(inputs[2]),
                                       mx::array(0.5f, mx::float32));
      mx::array keep_cond = mx::logical_or(
          mx::reshape(valid_s2, {mm_t, 2, N, 1}),
          mx::isfinite(msa_after_row));
      ln_src = mx::reshape(
          mx::where(keep_cond, msa_after_row, mx::array(0.0f, mx::bfloat16)),
          ms);
    }
    mx::array ln_in = HaikuLayerNormForward(
        {ln_src, qln_s, qln_o, eps_arr})[0];
    qkvg = mx::reshape(
        mx::matmul(mx::reshape(ln_in, {T * S * N, kEvoTrunkCm}), w_qkvg),
        {T, S, N, 4, static_cast<int>(kEvoTrunkHmsa),
         static_cast<int>(kEvoTrunkDmsa)});
  }
  mx::array d_mc_wa = mx::reshape(
      mx::matmul(mx::reshape(d_msa, {T * S * N, kEvoTrunkCm}),
                 mx::transpose(w_o)),
      ms);
  if (S == 1) {
    mx::array d_vg = RunMsaCol1GateBwdVg(T, N, d_mc_wa, qkvg, gb_flat, 0, true);
    mx::array w_vg = AsContigBf16(
        mx::slice(w_qkvg, {0, 2 * kEvoTrunkCm},
                  {kEvoTrunkCm, 4 * kEvoTrunkCm}));
    mx::array d_ln_mc = mx::reshape(
        mx::matmul(mx::reshape(d_vg, {T * N, 2 * kEvoTrunkCm}),
                   mx::transpose(w_vg)),
        ms);
    return {FusedResLnBackward(
        {AlignOffset0(d_msa, 8), AlignOffset0(d_ln_mc, 8),
         AlignOffset0(msa_after_row, 8), AlignOffset0(qln_s, 16), eps_arr},
        1e-5f)[0]};
  }
  mx::array d_qkvg = RunMsaCol2CollapseBwd(
      T, N, mask_batched, d_mc_wa, qkvg, msa_mask_bf16, gb_flat, 0, true);
  mx::array d_ln_mc = mx::reshape(
      mx::matmul(mx::reshape(d_qkvg, {T * 2 * N, 4 * kEvoTrunkCm}),
                 mx::transpose(w_qkvg)),
      ms);
  return {RunMsaCol2MaskedResLnBwd(
      T, N, mask_batched, 1e-5f, d_msa, d_ln_mc, msa_after_row, msa_mask_bf16,
      qln_s, true)};
}

// Fused S<=4 shared-bias MSARow attention backward.
// inputs (7 arrays):
//   {qkvg [T,S,N,4,8,32] bf16, gb [8,32] bf16, out_gated [T,S,N,8,32] bf16,
//    lse [T,S,8,N,2] f32, d_attn [T,S,N,8,32] bf16,
//    safe_mask_bias [Tm,S,1,1,N] bf16, pair_bias [T,8,N,N] bf16}
// Returns: {d_qkvg [T,S,N,4,8,32] bf16, d_pair_bias [T,8,N,N] bf16}.
std::vector<mlx::core::array> RunMsaRowS4FusedBackward(
    const std::vector<mlx::core::array>& inputs,
    int T,
    int S,
    int N,
    bool mask_batched,
    float /*drop_rate*/) {
  if (inputs.size() < 7) {
    throw std::invalid_argument(
        "RunMsaRowS4FusedBackward: expected 7 inputs");
  }
  if (S < 1 || S > 4) {
    throw std::invalid_argument("RunMsaRowS4FusedBackward: S must be in 1..4");
  }
  return RunMsaRowS4BwdKernel(T, S, N, mask_batched, inputs[0], inputs[1],
                              inputs[2], inputs[3], inputs[4], inputs[5],
                              inputs[6]);
}

// Fused S<=4 OPM fold backward (1x d_opm read, zero [S,N,32,128] DRAM traffic).
// inputs (6 arrays):
//   {d_opm_raw [T,N,N,128] bf16, left [T,S,N,32] bf16, right [T,S,N,32] bf16,
//    msa_mask_f32 [Tm,S,N] f32, w_lr [256,64] bf16, w_ecf [32,4096] bf16}
// Returns: d_ln_msa [T,S,N,256] bf16.
mlx::core::array RunOpmFoldBackward(
    const std::vector<mlx::core::array>& inputs,
    int T,
    int S,
    int N,
    bool inv_norm_batched) {
  if (inputs.size() < 6) {
    throw std::invalid_argument("RunOpmFoldBackward: expected 6 inputs");
  }
  if (S < 1 || S > 4) {
    throw std::invalid_argument("RunOpmFoldBackward: S must be in 1..4");
  }
  mx::array d_lr = RunOpmFoldBwdKernel(T, S, N, inv_norm_batched, inputs[0],
                                       inputs[1], inputs[2], inputs[5],
                                       inputs[3]);
  return mx::reshape(
      mx::matmul(mx::reshape(d_lr, {T * S * N, 2 * kEvoTrunkCopm}),
                 mx::transpose(AsContigBf16(inputs[4]))),
      {T, S, N, static_cast<int>(kEvoTrunkCm)});
}

}  // namespace metaljax

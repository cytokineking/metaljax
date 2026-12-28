#include "evo_trunk_metal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "evo_post_op.h"
#include "evo_trunk_tape.h"
#include "flash_tri_attn.h"
#include "haiku_ln.h"
#include "m4_hooks.h"
#include "m5_hooks.h"
#include "m6_hooks.h"
#include "m7_hooks.h"
#include "m8_hooks.h"
#include "m10_hooks.h"
#include "mlx/mlx.h"
#include "mlx_metal_encoder.h"
#include "pair_transition.h"
#include "tri_mul.h"

namespace metaljax {
namespace {

namespace mx = mlx::core;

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

inline bool UseTrunkDropoutMasks() {
  const char* s = std::getenv("METALJAX_TRUNK_DROPOUT_MASKS");
  return (!s || std::strcmp(s, "0") != 0) && EvoTrunkM4DropoutAvailable();
}

inline bool UseTriMulOutPost() {
  const char* s = std::getenv("METALJAX_TRIMUL_OUT_POST");
  return (!s || std::strcmp(s, "0") != 0) && TriMulOutPostAvailable();
}

inline bool UseTriAttnOutPost() {
  const char* s = std::getenv("METALJAX_TRIATTN_OUT_POST");
  return (!s || std::strcmp(s, "0") != 0) && TriAttnOutPostAvailable();
}

inline bool UseFuseYtFwd() {
  const char* s = std::getenv("METALJAX_FUSE_YT_FWD");
  return (!s || std::strcmp(s, "0") != 0) && TriMulOutPostFuseYtFwdAvailable();
}

inline bool UseM8FuseDYt() {
  const char* s = std::getenv("METALJAX_M8_FUSE_DYT");
  return (!s || std::strcmp(s, "0") != 0) && M8TriMulPostV3Available();
}

inline bool UseM8TriAttnPrep() {
  const char* s = std::getenv("METALJAX_M8_TRIATTN_PREP");
  return (!s || std::strcmp(s, "0") != 0) && M8PrepTapeAvailable();
}

inline bool UseTrunkQkvFgBwd(int T, int N) {
  const char* s = std::getenv("METALJAX_TRUNK_QKVFG_BWD");
  return (!s || std::strcmp(s, "0") != 0) && FlashTriAttnKvOnlyAvailable() &&
         FlashTriAttnQkvFgBwdFastEligible(T, N, N,
                                          static_cast<int>(kEvoTrunkHtri),
                                          static_cast<int>(kEvoTrunkDtri),
                                          static_cast<int>(kEvoTrunkCz));
}

int ResolveBwdEvalEvery(int64_t N, const EvoTrunkBudgetPlan& bwd_plan) {
  const char* s = std::getenv("METALJAX_EVO_TRUNK_BWD_EVAL_EVERY");
  if (!s || !*s) s = std::getenv("METALJAX_EVO_TRUNK_EVAL_EVERY");
  if (s && *s) {
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (end != s && *end == '\0' && v >= 0) return static_cast<int>(v);
  }
  if (EvoTrunkM4TapePolicyAvailable()) return bwd_plan.eval_every_bwd;
  return (N <= 256) ? 4 : ((N < 480) ? 2 : 1);
}

inline mx::array SlicePairDropMaskSite(const mx::array& masks_u8, int T, int N,
                                       int site) {
  return mx::contiguous(mx::reshape(
      mx::slice(masks_u8, {0, site, 0, 0}, {T, site + 1, N, 128}),
      {T, N, 128}));
}

inline mx::array SliceRngKeySite(const mx::array& rng_keys_flat,
                                 bool batched_rng, int T, int slot) {
  if (rng_keys_flat.size() < 20u) {
    return mx::zeros(batched_rng ? mx::Shape{T, 2} : mx::Shape{2}, mx::uint32);
  }
  if (batched_rng) {
    mx::array rk = mx::reshape(rng_keys_flat, {T, 10, 2});
    return mx::contiguous(mx::reshape(
        mx::slice(rk, {0, slot, 0}, {T, slot + 1, 2}), {T, 2}));
  }
  mx::array rk = mx::reshape(rng_keys_flat, {10, 2});
  return mx::contiguous(mx::reshape(
      mx::slice(rk, {slot, 0}, {slot + 1, 2}), {2}));
}

struct BwdVariantKey {
  uint64_t hi = 0;
  uint64_t lo = 0;
  bool operator==(const BwdVariantKey& o) const noexcept {
    return hi == o.hi && lo == o.lo;
  }
};

struct BwdVariantKeyHash {
  size_t operator()(const BwdVariantKey& k) const noexcept {
    uint64_t h = k.hi ^ (k.lo + 0x9e3779b97f4a7c15ULL + (k.hi << 6) + (k.hi >> 2));
    return std::hash<uint64_t>{}(h);
  }
};

uint64_t EncodeBwdShapeSelectors(int T, int N) {
  const uint64_t un = static_cast<uint64_t>(std::max(N, 0));
  const uint64_t ut = static_cast<uint64_t>(std::max(T, 0));
  const uint64_t M = ut * un * un;
  uint64_t lo = (un & 0xFFFFFu);
  lo |= (ut & 0xFFFFFu) << 20;
  lo |= (M & 31ULL) << 40;
  lo |= static_cast<uint64_t>(N <= 160 ? 1 : 0) << 45;
  lo |= static_cast<uint64_t>(N < 256 ? 1 : 0) << 46;
  lo |= static_cast<uint64_t>(N <= 544 ? 1 : 0) << 47;
  lo |= static_cast<uint64_t>(N <= 704 ? 1 : 0) << 48;
  lo |= static_cast<uint64_t>(N < 704 ? 1 : 0) << 49;
  lo |= static_cast<uint64_t>((N & 31) == 0 ? 1 : 0) << 50;
  lo |= static_cast<uint64_t>((M & 15) == 0 ? 1 : 0) << 51;
  lo |= static_cast<uint64_t>((M & 31) == 0 ? 1 : 0) << 52;
  return lo;
}

// Per-variant synchronous proof prevents async_eval event wedges on first compile.
std::mutex g_bwd_proven_mu;
std::unordered_set<BwdVariantKey, BwdVariantKeyHash> g_bwd_proven_variants;

bool IsBwdVariantProven(const BwdVariantKey& key) {
  std::lock_guard<std::mutex> lock(g_bwd_proven_mu);
  return g_bwd_proven_variants.count(key) != 0;
}

void MarkBwdVariantProven(const BwdVariantKey& key) {
  std::lock_guard<std::mutex> lock(g_bwd_proven_mu);
  g_bwd_proven_variants.insert(key);
}

// ============================================================================
// MSL kernels for pair backward post-ops, Yt->Yln transpose, and LN+Proj4
// ============================================================================

const std::string kPairBwdMslSrc = R"MSL(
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

inline float4 mask_scale_4(const device uchar* mask_u8, ulong off, float inv_keep) {
  const uchar4 m = *(const device uchar4*)(mask_u8 + off);
  return float4(m[0] ? inv_keep : 0.0f,
                m[1] ? inv_keep : 0.0f,
                m[2] ? inv_keep : 0.0f,
                m[3] ? inv_keep : 0.0f);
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

inline float4 haiku_ln_bwd_dx_128(float4 pv, float4 d_ln_tot, float4 ln_s, float eps) {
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

inline float4 proj4_bwd(const device bf16* d_bias, const device bf16* feat_2d_w,
                        ulong t, ulong M, ulong b_pos, uint col) {
  const float4 db = float4(
      float(d_bias[(t * 4ul + 0ul) * M + b_pos]),
      float(d_bias[(t * 4ul + 1ul) * M + b_pos]),
      float(d_bias[(t * 4ul + 2ul) * M + b_pos]),
      float(d_bias[(t * 4ul + 3ul) * M + b_pos]));
  const device bf16* wp = feat_2d_w + ulong(col) * 4ul;
  return float4(
      dot(db, bf4_to_f4(*(const device bf16x4*)(wp + 0))),
      dot(db, bf4_to_f4(*(const device bf16x4*)(wp + 4))),
      dot(db, bf4_to_f4(*(const device bf16x4*)(wp + 8))),
      dot(db, bf4_to_f4(*(const device bf16x4*)(wp + 12))));
}

kernel void trunk_bwd_copy_bytes(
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

struct PairPostOpBwdParams {
  int32_t T;
  int32_t N;
  int32_t mode;
  int32_t mask_batched;
  int32_t use_mask_u8;
  int32_t _pad;
  float drop_rate;
  float eps;
  uint64_t off_b_o;
  uint64_t off_b_go;
  uint64_t off_ln_s;
  uint64_t off_feat_2d_w;
  uint64_t rng_slot_idx;
  uint64_t rng_t_stride;
};

inline float4 eval_drop_scale(const device uint* rng_keys,
                              constant PairPostOpBwdParams& p,
                              ulong t, ulong axis_idx, uint col) {
  if (p.drop_rate <= 0.0f) return float4(1.0f);
  if (p.drop_rate >= 1.0f) return float4(0.0f);
  const float keep_rate = 1.0f - p.drop_rate;
  const float inv_keep = 1.0f / float(bf16(keep_rate));
  if (p.use_mask_u8) {
    const ulong site = p.rng_slot_idx - 5ul;
    const ulong moff = ((t * 4ul + site) * ulong(p.N) + axis_idx) * 128ul + ulong(col);
    return mask_scale_4((const device uchar*)rng_keys, moff, inv_keep);
  }
  const ulong key_pair_idx = t * p.rng_t_stride + p.rng_slot_idx;
  const uint k0 = rng_keys[key_pair_idx * 2ul + 0ul];
  const uint k1 = rng_keys[key_pair_idx * 2ul + 1ul];
  const ulong ctr_base = axis_idx * 128ul + ulong(col);
  return drop_scale_4(k0, k1, ctr_base, keep_rate, inv_keep);
}

inline void emit_pair_post_bwd_gated(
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
    constant PairPostOpBwdParams& p,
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
  const uint col = lane * 4u;
  const ulong off = (t * M + row) * 128ul + ulong(col);

  const float4 pv = bf4_to_f4(*(const device bf16x4*)(pair_post + off));
  const float4 dp_out = bf4_to_f4(*(const device bf16x4*)(d_pair_out + off));
  float4 d_ln_tot = bf4_to_f4(*(const device bf16x4*)(d_ln_out + off));
  if (has_bias_proj) {
    d_ln_tot += proj4_bwd(d_bias, bf16_slab + p.off_feat_2d_w, t, M, row, col);
  }
  const float4 ln_s = *(const device float4*)(f32_slab + p.off_ln_s + col);
  const float4 d_pv = dp_out + haiku_ln_bwd_dx_128(pv, d_ln_tot, ln_s, p.eps);
  *(device bf16x4*)(d_pair_in + off) = f4_to_bf4(d_pv);

  const float4 ds = eval_drop_scale(rng_keys, p, t, j, col);
  const float4 dh = d_pv * ds;
  const float4 b_o = *(const device float4*)(f32_slab + p.off_b_o + col);
  const float4 b_go = *(const device float4*)(f32_slab + p.off_b_go + col);
  const float4 o = bf4_to_f4(*(const device bf16x4*)(out_pre + off)) + b_o;
  const float4 g = sigmoid_f4(bf4_to_f4(*(const device bf16x4*)(gate_pre + off)) + b_go);
  const float4 d_o = dh * g;
  const float4 d_g = d_o * o * (1.0f - g);
  *(device bf16x4*)(d_out_pre + off) = f4_to_bf4(d_o);
  *(device bf16x4*)(d_gate_pre + off) = f4_to_bf4(d_g);
}

kernel void trunk_pair_post_bwd_m0(
    const device bf16* pair_post    [[buffer(0)]],
    const device bf16* d_pair_out   [[buffer(1)]],
    const device bf16* d_ln_out     [[buffer(2)]],
    const device bf16* out_pre      [[buffer(3)]],
    const device bf16* gate_pre     [[buffer(4)]],
    const device bf16* d_bias       [[buffer(5)]],
    const device bf16* row_valid    [[buffer(6)]],
    const device bf16* bf16_slab    [[buffer(7)]],
    const device float* f32_slab    [[buffer(8)]],
    const device uint* rng_keys     [[buffer(9)]],
    device bf16* d_pair_in          [[buffer(10)]],
    device bf16* d_out_pre          [[buffer(11)]],
    device bf16* d_gate_pre         [[buffer(12)]],
    constant PairPostOpBwdParams& p [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  (void)row_valid;
  emit_pair_post_bwd_gated(pair_post, d_pair_out, d_ln_out, out_pre, gate_pre,
                           d_bias, bf16_slab, f32_slab, rng_keys,
                           d_pair_in, d_out_pre, d_gate_pre, p, false,
                           tgid, sg_id, lane);
}

kernel void trunk_pair_post_bwd_m1(
    const device bf16* pair_post    [[buffer(0)]],
    const device bf16* d_pair_out   [[buffer(1)]],
    const device bf16* d_ln_out     [[buffer(2)]],
    const device bf16* out_pre      [[buffer(3)]],
    const device bf16* gate_pre     [[buffer(4)]],
    const device bf16* d_bias       [[buffer(5)]],
    const device bf16* row_valid    [[buffer(6)]],
    const device bf16* bf16_slab    [[buffer(7)]],
    const device float* f32_slab    [[buffer(8)]],
    const device uint* rng_keys     [[buffer(9)]],
    device bf16* d_pair_in          [[buffer(10)]],
    device bf16* d_out_pre          [[buffer(11)]],
    device bf16* d_gate_pre         [[buffer(12)]],
    constant PairPostOpBwdParams& p [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  (void)row_valid;
  emit_pair_post_bwd_gated(pair_post, d_pair_out, d_ln_out, out_pre, gate_pre,
                           d_bias, bf16_slab, f32_slab, rng_keys,
                           d_pair_in, d_out_pre, d_gate_pre, p, true,
                           tgid, sg_id, lane);
}

// Mode 2 (ta_start -> ta_end): 8x4 FP32 tile (16 KiB) for coalesced inverse
// transpose of (d_ln_out[j, i] + d_bias[:, j, i] @ feat_2d_w^T).
kernel void trunk_pair_post_bwd_m2(
    const device bf16* pair_post    [[buffer(0)]],
    const device bf16* d_pair_out   [[buffer(1)]],
    const device bf16* d_ln_out     [[buffer(2)]],
    const device bf16* out_pre      [[buffer(3)]],
    const device bf16* gate_pre     [[buffer(4)]],
    const device bf16* d_bias       [[buffer(5)]],
    const device bf16* row_valid    [[buffer(6)]],
    const device bf16* bf16_slab    [[buffer(7)]],
    const device float* f32_slab    [[buffer(8)]],
    const device uint* rng_keys     [[buffer(9)]],
    device bf16* d_pair_in          [[buffer(10)]],
    device bf16* d_out_pre          [[buffer(11)]],
    constant PairPostOpBwdParams& p [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  (void)out_pre;
  (void)gate_pre;
  threadgroup float4 tile[4][8][32];
  const ulong N = ulong(p.N);
  const ulong M = N * N;
  const ulong t = ulong(tgid.z);
  const ulong i0 = ulong(tgid.x) * 8ul;
  const ulong j0 = ulong(tgid.y) * 4ul;
  const uint col = lane * 4u;
  const ulong t_rv = p.mask_batched ? t : 0ul;

  // Phase 1: coalesced loads along i at transposed row (j0+lj, i0+li).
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
          const ulong off_t = (t * M + row_t) * 128ul + ulong(col);
          float4 d_tot = bf4_to_f4(*(const device bf16x4*)(d_ln_out + off_t));
          d_tot += proj4_bwd(d_bias, bf16_slab + p.off_feat_2d_w, t, M, row_t, col);
          tile[lj][li][lane] = d_tot;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2: coalesced reads/writes at (i0+li, j0+lj).
  const uint li = sg_id;
  const ulong i = i0 + ulong(li);
  if (i >= N) return;
  const float rv = float(row_valid[t_rv * N + i]);
  const float4 ln_s = *(const device float4*)(f32_slab + p.off_ln_s + col);
  for (uint lj = 0; lj < 4u; ++lj) {
    const ulong j = j0 + ulong(lj);
    if (j < N) {
      const ulong row = i * N + j;
      const ulong off = (t * M + row) * 128ul + ulong(col);
      const float4 pv = bf4_to_f4(*(const device bf16x4*)(pair_post + off));
      const float4 dp_out = bf4_to_f4(*(const device bf16x4*)(d_pair_out + off));
      const float4 d_pv = dp_out + haiku_ln_bwd_dx_128(pv, tile[lj][li][lane], ln_s, p.eps);
      *(device bf16x4*)(d_pair_in + off) = f4_to_bf4(d_pv);
      const float4 ds = eval_drop_scale(rng_keys, p, t, j, col);
      *(device bf16x4*)(d_out_pre + off) = f4_to_bf4(rv * d_pv * ds);
    }
  }
}

// Mode 3 (ta_end -> pair_trans): 8x8 BF16x4 tile (16 KiB) for coalesced
// transpose write to d_out_pre[j, i].
kernel void trunk_pair_post_bwd_m3(
    const device bf16* pair_post    [[buffer(0)]],
    const device bf16* d_pair_out   [[buffer(1)]],
    const device bf16* d_ln_out     [[buffer(2)]],
    const device bf16* out_pre      [[buffer(3)]],
    const device bf16* gate_pre     [[buffer(4)]],
    const device bf16* d_bias       [[buffer(5)]],
    const device bf16* row_valid    [[buffer(6)]],
    const device bf16* bf16_slab    [[buffer(7)]],
    const device float* f32_slab    [[buffer(8)]],
    const device uint* rng_keys     [[buffer(9)]],
    device bf16* d_pair_in          [[buffer(10)]],
    device bf16* d_out_pre          [[buffer(11)]],
    constant PairPostOpBwdParams& p [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  (void)out_pre;
  (void)gate_pre;
  (void)d_bias;
  (void)bf16_slab;
  threadgroup bf16x4 tile[8][8][32];
  const ulong N = ulong(p.N);
  const ulong M = N * N;
  const ulong t = ulong(tgid.z);
  const ulong i0 = ulong(tgid.x) * 8ul;
  const ulong j0 = ulong(tgid.y) * 8ul;
  const uint col = lane * 4u;
  const ulong t_rv = p.mask_batched ? t : 0ul;

  // Phase 1: coalesced on (i0+li, j0+lj); per_column dropout depends only on i.
  {
    const uint li = sg_id;
    const ulong i = i0 + ulong(li);
    if (i < N) {
      const float4 ds_i = eval_drop_scale(rng_keys, p, t, i, col);
      const float4 ln_s = *(const device float4*)(f32_slab + p.off_ln_s + col);
      for (uint lj = 0; lj < 8u; ++lj) {
        const ulong j = j0 + ulong(lj);
        if (j < N) {
          const ulong row = i * N + j;
          const ulong off = (t * M + row) * 128ul + ulong(col);
          const float4 pv = bf4_to_f4(*(const device bf16x4*)(pair_post + off));
          const float4 dp_out = bf4_to_f4(*(const device bf16x4*)(d_pair_out + off));
          const float4 d_ln = bf4_to_f4(*(const device bf16x4*)(d_ln_out + off));
          const float4 d_pv = dp_out + haiku_ln_bwd_dx_128(pv, d_ln, ln_s, p.eps);
          *(device bf16x4*)(d_pair_in + off) = f4_to_bf4(d_pv);
          const float rv = float(row_valid[t_rv * N + j]);
          tile[li][lj][lane] = f4_to_bf4(rv * d_pv * ds_i);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2: coalesced transposed write to d_out_pre[t, j0+lj, i0+li].
  const uint lj = sg_id;
  const ulong j = j0 + ulong(lj);
  if (j < N) {
    for (uint li = 0; li < 8u; ++li) {
      const ulong i = i0 + ulong(li);
      if (i < N) {
        const ulong off_t = (t * M + j * N + i) * 128ul + ulong(col);
        *(device bf16x4*)(d_out_pre + off_t) = tile[li][lj][lane];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Fused Yt[T, 128, M] + ln_stats[T, M, 2] -> y_ln[T, M, 128] (bank-conflict free)
// ---------------------------------------------------------------------------
struct TransposeYlnParams {
  int32_t T;
  int32_t M;
  uint64_t off_c_ln_s;
  uint64_t off_c_ln_o;
};

kernel void trunk_bwd_transpose_yt_to_yln(
    const device bf16* yt        [[buffer(0)]],
    const device float* ln_stats [[buffer(1)]],
    const device float* f32_slab [[buffer(2)]],
    device bf16* y_ln            [[buffer(3)]],
    constant TransposeYlnParams& p [[buffer(4)]],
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
      tile[lc][tx] = yt[(t * 128ul + c0 + ulong(lc)) * M + gm_load];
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
      const float v = float(tile[tx][lm]);
      y_ln[(t * M + gm) * 128ul + gc] = bf16((v - mean) * rstd * sc + of);
    }
  }
}

// ---------------------------------------------------------------------------
// Fused LN + Proj4 (for T2/T3_TM recompute of ta_start/ta_end)
// ---------------------------------------------------------------------------
struct LnProj4Params {
  int32_t T;
  int32_t N;
  int32_t transpose_out;
  float eps;
  uint64_t off_ln_s;
  uint64_t off_ln_o;
  uint64_t off_feat_2d_w;
};

inline float4 compute_ln_proj4_row(
    float4 pv,
    const device float* f32_slab,
    const device bf16* bf16_slab,
    constant LnProj4Params& p,
    uint col,
    thread float4& bias4_out) {
  const float sum = (pv[0] + pv[1]) + (pv[2] + pv[3]);
  const float mean = simd_sum(sum) * (1.0f / 128.0f);
  const float4 d = pv - mean;
  const float sq = (d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3]);
  const float rstd = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
  const float4 ln_s = *(const device float4*)(f32_slab + p.off_ln_s + col);
  const float4 ln_o = *(const device float4*)(f32_slab + p.off_ln_o + col);
  const float4 lnv = round_bf4((d * rstd) * ln_s + ln_o);

  const device bf16* wp = bf16_slab + p.off_feat_2d_w + ulong(col) * 4ul;
  float4 acc = lnv[0] * bf4_to_f4(*(const device bf16x4*)(wp + 0)) +
               lnv[1] * bf4_to_f4(*(const device bf16x4*)(wp + 4)) +
               lnv[2] * bf4_to_f4(*(const device bf16x4*)(wp + 8)) +
               lnv[3] * bf4_to_f4(*(const device bf16x4*)(wp + 12));
  bias4_out = float4(simd_sum(acc[0]), simd_sum(acc[1]),
                     simd_sum(acc[2]), simd_sum(acc[3]));
  return lnv;
}

kernel void trunk_bwd_ln_proj4_m0(
    const device bf16* pair_in   [[buffer(0)]],
    const device bf16* bf16_slab [[buffer(1)]],
    const device float* f32_slab [[buffer(2)]],
    device bf16* ln_out          [[buffer(3)]],
    device bf16* bias_out        [[buffer(4)]],
    constant LnProj4Params& p    [[buffer(5)]],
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
  float4 acc;
  const float4 lnv = compute_ln_proj4_row(pv, f32_slab, bf16_slab, p, col, acc);
  *(device bf16x4*)(ln_out + off) = f4_to_bf4(lnv);
  if (lane < 4u) {
    bias_out[(t * 4ul + ulong(lane)) * M + row] = bf16(acc[lane]);
  }
}

kernel void trunk_bwd_ln_proj4_m1(
    const device bf16* pair_in   [[buffer(0)]],
    const device bf16* bf16_slab [[buffer(1)]],
    const device float* f32_slab [[buffer(2)]],
    device bf16* ln_out          [[buffer(3)]],
    device bf16* bias_out        [[buffer(4)]],
    constant LnProj4Params& p    [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]) {
  threadgroup bf16x4 tile[8][8][32];
  threadgroup bf16 b_tile[8][8][4];
  const ulong N = ulong(p.N);
  const ulong M = N * N;
  const ulong t = ulong(tgid.z);
  const ulong i0 = ulong(tgid.x) * 8ul;
  const ulong j0 = ulong(tgid.y) * 8ul;
  const uint col = lane * 4u;

  {
    const uint li = sg_id;
    const ulong i = i0 + ulong(li);
    if (i < N) {
      for (uint lj = 0; lj < 8u; ++lj) {
        const ulong j = j0 + ulong(lj);
        if (j < N) {
          const ulong off = (t * M + i * N + j) * 128ul + ulong(col);
          const float4 pv = bf4_to_f4(*(const device bf16x4*)(pair_in + off));
          float4 acc;
          const float4 lnv = compute_ln_proj4_row(pv, f32_slab, bf16_slab, p, col, acc);
          tile[li][lj][lane] = f4_to_bf4(lnv);
          if (lane < 4u) b_tile[li][lj][lane] = bf16(acc[lane]);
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
        const ulong row_t = j * N + i;
        const ulong off_t = (t * M + row_t) * 128ul + ulong(col);
        *(device bf16x4*)(ln_out + off_t) = tile[li][lj][lane];
        if (lane < 4u) {
          bias_out[(t * 4ul + ulong(lane)) * M + row_t] = b_tile[li][lj][lane];
        }
      }
    }
  }
}
)MSL";

struct PairPostOpBwdParams {
  int32_t T;
  int32_t N;
  int32_t mode;
  int32_t mask_batched;
  int32_t use_mask_u8;
  int32_t _pad;
  float drop_rate;
  float eps;
  uint64_t off_b_o;
  uint64_t off_b_go;
  uint64_t off_ln_s;
  uint64_t off_feat_2d_w;
  uint64_t rng_slot_idx;
  uint64_t rng_t_stride;
};

struct TransposeYlnParams {
  int32_t T;
  int32_t M;
  uint64_t off_c_ln_s;
  uint64_t off_c_ln_o;
};

struct LnProj4Params {
  int32_t T;
  int32_t N;
  int32_t transpose_out;
  float eps;
  uint64_t off_ln_s;
  uint64_t off_ln_o;
  uint64_t off_feat_2d_w;
};

inline mx::array EnsureBwdAligned(mlx::core::metal::CommandEncoder& enc,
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
    auto* copy_pso = GetOrCompileKernel(s, "evo_trunk_pair_bwd_v1",
                                        kPairBwdMslSrc, "trunk_bwd_copy_bytes");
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

class AlignOffsetPrimitive : public ZeroCopyPrimitive {
 public:
  AlignOffsetPrimitive(mx::Stream s, size_t align_bytes)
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
      auto* copy_pso = GetOrCompileKernel(stream(), "evo_trunk_pair_bwd_v1",
                                          kPairBwdMslSrc,
                                          "trunk_bwd_copy_bytes");
      SetPso(enc, copy_pso);
      enc.set_input_array(a, 0);
      enc.set_output_array(outputs[0], 1);
      SetBytes(enc, &nbytes, sizeof(nbytes), 2);
      Dispatch1D(enc, static_cast<unsigned long>((nbytes + 3ul) / 4ul), 256);
    }
  }

  const char* name() const override { return "TrunkBwdAlignOffset"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const AlignOffsetPrimitive*>(&other);
    return o && align_bytes_ == o->align_bytes_;
  }

 private:
  size_t align_bytes_;
};

class FreshCopyPrimitive : public ZeroCopyPrimitive {
 public:
  explicit FreshCopyPrimitive(mx::Stream s) : ZeroCopyPrimitive(s) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    const mx::array& a = inputs[0];
    AllocateOutputs(outputs);
    const uint64_t nbytes = static_cast<uint64_t>(a.nbytes());
    if (nbytes > 0) {
      auto& enc = mx::metal::get_command_encoder(stream());
      auto* copy_pso = GetOrCompileKernel(stream(), "evo_trunk_pair_bwd_v1",
                                          kPairBwdMslSrc,
                                          "trunk_bwd_copy_bytes");
      SetPso(enc, copy_pso);
      enc.set_input_array(a, 0);
      enc.set_output_array(outputs[0], 1);
      SetBytes(enc, &nbytes, sizeof(nbytes), 2);
      Dispatch1D(enc, static_cast<unsigned long>((nbytes + 3ul) / 4ul), 256);
    }
  }

  const char* name() const override { return "TrunkBwdFreshCopy"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    return dynamic_cast<const FreshCopyPrimitive*>(&other) != nullptr;
  }
};

// Always returns a newly allocated, bit-exact copy in a's original dtype
// (unlike mx::copy, which may share the underlying MLX buffer descriptor).
inline mx::array FreshCopySameDtype(const mx::array& a) {
  if (a.size() == 0) {
    return mx::zeros(a.shape(), a.dtype());
  }
  mx::array c = mx::contiguous(a);
  return mx::array::make_arrays(
      {c.shape()}, {c.dtype()},
      std::make_shared<FreshCopyPrimitive>(mx::default_stream(mx::Device::gpu)),
      {c})[0];
}

// Ensures a contiguous array satisfies byte-offset alignment for delegated
// primitives (FusedResLnBackward, FlashTriAttn, PairTransitionAddResBackward).
// Zero-copy and zero-dispatch when already aligned (both evaluated and lazy).
inline mx::array AlignOffset0(const mx::array& a, size_t align_bytes) {
  mx::array c = mx::contiguous(a);
  if (c.size() == 0) return c;
  if (c.is_available() &&
      (static_cast<size_t>(c.offset()) & (align_bytes - 1)) == 0) {
    return c;
  }
  return mx::array::make_arrays(
      {c.shape()}, {c.dtype()},
      std::make_shared<AlignOffsetPrimitive>(
          mx::default_stream(mx::Device::gpu), align_bytes),
      {c})[0];
}

class PairPostOpBwdPrimitive : public ZeroCopyPrimitive {
 public:
  PairPostOpBwdPrimitive(mx::Stream s, PairPostOpBwdParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureBwdAligned(enc, stream(), inputs[0], 8, temps);
    mx::array a1 = EnsureBwdAligned(enc, stream(), inputs[1], 8, temps);
    mx::array a2 = EnsureBwdAligned(enc, stream(), inputs[2], 8, temps);
    mx::array a3 = EnsureBwdAligned(enc, stream(), inputs[3], 8, temps);
    mx::array a4 = EnsureBwdAligned(enc, stream(), inputs[4], 8, temps);
    mx::array a5 = EnsureBwdAligned(enc, stream(), inputs[5], 2, temps);
    mx::array a6 = EnsureBwdAligned(enc, stream(), inputs[6], 2, temps);
    mx::array a7 = EnsureBwdAligned(enc, stream(), inputs[7], 8, temps);
    mx::array a8 = EnsureBwdAligned(enc, stream(), inputs[8], 16, temps);
    mx::array a9 = EnsureBwdAligned(enc, stream(), inputs[9], 4, temps);
    const char* kname = p_.mode == 0   ? "trunk_pair_post_bwd_m0"
                        : p_.mode == 1 ? "trunk_pair_post_bwd_m1"
                        : p_.mode == 2 ? "trunk_pair_post_bwd_m2"
                                       : "trunk_pair_post_bwd_m3";
    auto* pso = GetOrCompileKernel(stream(), "evo_trunk_pair_bwd_v2",
                                   kPairBwdMslSrc, kname);
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_input_array(a2, 2);
    enc.set_input_array(a3, 3);
    enc.set_input_array(a4, 4);
    enc.set_input_array(a5, 5);
    enc.set_input_array(a6, 6);
    enc.set_input_array(a7, 7);
    enc.set_input_array(a8, 8);
    enc.set_input_array(a9, 9);
    enc.set_output_array(outputs[0], 10);
    enc.set_output_array(outputs[1], 11);
    if (p_.mode == 0 || p_.mode == 1) {
      enc.set_output_array(outputs[2], 12);
      SetBytes(enc, &p_, sizeof(p_), 13);
      const unsigned long M =
          static_cast<unsigned long>(p_.N) * static_cast<unsigned long>(p_.N);
      DispatchThreadgroups(enc, (M + 7ul) / 8ul,
                           static_cast<unsigned long>(p_.T), 1, 256, 1, 1);
    } else if (p_.mode == 2) {
      SetBytes(enc, &p_, sizeof(p_), 12);
      const unsigned long gx = (static_cast<unsigned long>(p_.N) + 7ul) / 8ul;
      const unsigned long gy = (static_cast<unsigned long>(p_.N) + 3ul) / 4ul;
      DispatchThreadgroups(enc, gx, gy, static_cast<unsigned long>(p_.T), 256,
                           1, 1);
    } else {
      SetBytes(enc, &p_, sizeof(p_), 12);
      const unsigned long g = (static_cast<unsigned long>(p_.N) + 7ul) / 8ul;
      DispatchThreadgroups(enc, g, g, static_cast<unsigned long>(p_.T), 256, 1,
                           1);
    }
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TrunkPairPostOpBwd"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const PairPostOpBwdPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  PairPostOpBwdParams p_;
};

class TransposeYtToYlnPrimitive : public ZeroCopyPrimitive {
 public:
  TransposeYtToYlnPrimitive(mx::Stream s, TransposeYlnParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureBwdAligned(enc, stream(), inputs[0], 2, temps);
    mx::array a1 = EnsureBwdAligned(enc, stream(), inputs[1], 8, temps);
    mx::array a2 = EnsureBwdAligned(enc, stream(), inputs[2], 4, temps);
    auto* pso = GetOrCompileKernel(stream(), "evo_trunk_pair_bwd_v1",
                                   kPairBwdMslSrc,
                                   "trunk_bwd_transpose_yt_to_yln");
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_input_array(a2, 2);
    enc.set_output_array(outputs[0], 3);
    SetBytes(enc, &p_, sizeof(p_), 4);
    const unsigned long gx = (static_cast<unsigned long>(p_.M) + 31ul) / 32ul;
    DispatchThreadgroups(enc, gx, 4, static_cast<unsigned long>(p_.T), 32, 8, 1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TrunkTransposeYtToYln"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const TransposeYtToYlnPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  TransposeYlnParams p_;
};

class LnProj4Primitive : public ZeroCopyPrimitive {
 public:
  LnProj4Primitive(mx::Stream s, LnProj4Params p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureBwdAligned(enc, stream(), inputs[0], 8, temps);
    mx::array a1 = EnsureBwdAligned(enc, stream(), inputs[1], 8, temps);
    mx::array a2 = EnsureBwdAligned(enc, stream(), inputs[2], 16, temps);
    auto* pso = GetOrCompileKernel(
        stream(), "evo_trunk_pair_bwd_v1", kPairBwdMslSrc,
        p_.transpose_out ? "trunk_bwd_ln_proj4_m1" : "trunk_bwd_ln_proj4_m0");
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_input_array(a2, 2);
    enc.set_output_array(outputs[0], 3);
    enc.set_output_array(outputs[1], 4);
    SetBytes(enc, &p_, sizeof(p_), 5);
    if (p_.transpose_out) {
      const unsigned long g = (static_cast<unsigned long>(p_.N) + 7ul) / 8ul;
      DispatchThreadgroups(enc, g, g, static_cast<unsigned long>(p_.T), 256, 1,
                           1);
    } else {
      const unsigned long M =
          static_cast<unsigned long>(p_.N) * static_cast<unsigned long>(p_.N);
      DispatchThreadgroups(enc, (M + 7ul) / 8ul,
                           static_cast<unsigned long>(p_.T), 1, 256, 1, 1);
    }
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TrunkLnProj4"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const LnProj4Primitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  LnProj4Params p_;
};

std::vector<mx::array> RunPairPostOpBwd(
    int mode,
    int T,
    int N,
    bool mask_batched,
    float drop_rate,
    float eps,
    const mx::array& pair_post,
    const mx::array& d_pair_out,
    const mx::array& d_ln_out,
    const mx::array& out_pre,
    const mx::array& gate_pre,
    const mx::array& d_bias,
    const mx::array& row_valid,
    const mx::array& bf16_slab,
    const mx::array& f32_slab,
    const mx::array& rng_or_mask,
    bool use_mask_u8,
    uint64_t off_b_o,
    uint64_t off_b_go,
    uint64_t off_ln_s,
    uint64_t off_feat_2d_w,
    uint64_t rng_slot_idx,
    uint64_t rng_t_stride,
    bool batched) {
  PairPostOpBwdParams p{};
  p.T = T;
  p.N = N;
  p.mode = mode;
  p.mask_batched = mask_batched ? 1 : 0;
  p.use_mask_u8 = use_mask_u8 ? 1 : 0;
  p.drop_rate = drop_rate;
  p.eps = eps;
  p.off_b_o = off_b_o;
  p.off_b_go = off_b_go;
  p.off_ln_s = off_ln_s;
  p.off_feat_2d_w = off_feat_2d_w;
  p.rng_slot_idx = rng_slot_idx;
  p.rng_t_stride = rng_t_stride;
  auto stream = mx::default_stream(mx::Device::gpu);
  mx::Shape ps = batched ? mx::Shape{T, N, N, kEvoTrunkCz}
                         : mx::Shape{N, N, kEvoTrunkCz};
  std::vector<mx::array> ins = {
      AsContigBf16(pair_post), AsContigBf16(d_pair_out),
      AsContigBf16(d_ln_out),  AsContigBf16(out_pre),
      AsContigBf16(gate_pre),  AsContigBf16(d_bias),
      AsContigBf16(row_valid), bf16_slab,
      f32_slab,                mx::contiguous(rng_or_mask)};
  if (mode == 0 || mode == 1) {
    return mx::array::make_arrays(
        {ps, ps, ps}, {mx::bfloat16, mx::bfloat16, mx::bfloat16},
        std::make_shared<PairPostOpBwdPrimitive>(stream, p), std::move(ins));
  }
  return mx::array::make_arrays(
      {ps, ps}, {mx::bfloat16, mx::bfloat16},
      std::make_shared<PairPostOpBwdPrimitive>(stream, p), std::move(ins));
}

mx::array RunTransposeYtToYln(int T, int N, const mx::array& yt,
                              const mx::array& ln_stats,
                              const mx::array& f32_slab, uint64_t off_c_ln_s,
                              uint64_t off_c_ln_o, bool batched) {
  TransposeYlnParams p{};
  p.T = T;
  p.M = N * N;
  p.off_c_ln_s = off_c_ln_s;
  p.off_c_ln_o = off_c_ln_o;
  auto stream = mx::default_stream(mx::Device::gpu);
  mx::Shape ys = batched ? mx::Shape{T, N, N, kEvoTrunkCz}
                         : mx::Shape{N, N, kEvoTrunkCz};
  return mx::array::make_arrays(
      {ys}, {mx::bfloat16},
      std::make_shared<TransposeYtToYlnPrimitive>(stream, p),
      {AsContigBf16(yt), AsContigF32(ln_stats), f32_slab})[0];
}

std::vector<mx::array> RunLnProj4(int T, int N, bool transpose_out, float eps,
                                  const mx::array& pair_in,
                                  const mx::array& bf16_slab,
                                  const mx::array& f32_slab, uint64_t off_ln_s,
                                  uint64_t off_ln_o, uint64_t off_feat_2d_w,
                                  bool batched) {
  LnProj4Params p{};
  p.T = T;
  p.N = N;
  p.transpose_out = transpose_out ? 1 : 0;
  p.eps = eps;
  p.off_ln_s = off_ln_s;
  p.off_ln_o = off_ln_o;
  p.off_feat_2d_w = off_feat_2d_w;
  auto stream = mx::default_stream(mx::Device::gpu);
  mx::Shape ls = batched ? mx::Shape{T, N, N, kEvoTrunkCz}
                         : mx::Shape{N, N, kEvoTrunkCz};
  mx::Shape bs = batched ? mx::Shape{T, kEvoTrunkHtri, N, N}
                         : mx::Shape{kEvoTrunkHtri, N, N};
  return mx::array::make_arrays(
      {ls, bs}, {mx::bfloat16, mx::bfloat16},
      std::make_shared<LnProj4Primitive>(stream, p),
      {AsContigBf16(pair_in), bf16_slab, f32_slab});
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

}  // namespace

void RunEvoBlockPairBackward(const EvoTrunkBlockContext& ctx,
                             const EvoTrunkBlockTape& tape,
                             const mx::array& pair_mask,
                             mx::array& d_pair,
                             mx::array& d_msa_row_bias_out) {
  if (!ctx.bf16_slab.has_value() || !ctx.f32_slab.has_value()) {
    throw std::invalid_argument(
        "RunEvoBlockPairBackward: missing bf16_slab/f32_slab in ctx");
  }
  const int T = static_cast<int>(ctx.T);
  const int N = static_cast<int>(ctx.N);
  const int M = N * N;
  const bool batched = ctx.batched || (T > 1);
  if (T == 0 || N == 0) return;

  const mx::array bf16_slab =
      AlignOffset0(Flatten1DContig(*ctx.bf16_slab, mx::bfloat16), 16);
  const mx::array f32_slab =
      AlignOffset0(Flatten1DContig(*ctx.f32_slab, mx::float32), 16);
  const int64_t b_bf16 = ctx.bf16_block_base;
  const int64_t b_f32 = ctx.f32_block_base;
  const float eff_dr = ctx.use_dropout ? ctx.eff_dr_pair : 0.0f;
  const float eps = ctx.eps;
  const mx::array eps_arr = MakeEpsArr(ctx);
  auto [rng_keys, batched_rng] = PrepareRngBlock(ctx);
  const uint64_t rng_t_stride = batched_rng ? 10ULL : 0ULL;
  const bool use_indexed_drop = ctx.orig_idx.has_value();
  const bool use_drop_masks =
      (eff_dr > 0.0f && eff_dr < 1.0f &&
       (use_indexed_drop || UseTrunkDropoutMasks()));
  const mx::array pair_rng_or_mask =
      use_drop_masks
          ? (use_indexed_drop
                 ? GenerateBlockPairKeepMasksIndexed(
                       T, N, ctx.rng_b.has_value() ? *ctx.rng_b : rng_keys,
                       eff_dr, /*use_dropout=*/true, *ctx.orig_idx)
                 : GenerateBlockPairKeepMasks(
                       T, N, ctx.rng_b.has_value() ? *ctx.rng_b : rng_keys,
                       eff_dr, /*use_dropout=*/true))
          : rng_keys;
  const bool use_tm_out_post = UseTriMulOutPost();
  const bool use_ta_out_post = UseTriAttnOutPost();
  const bool use_m8_fuse_dyt = UseM8FuseDYt();
  const bool use_m8_prep = UseM8TriAttnPrep();
  const mx::array dummy_bf16 = mx::zeros({8}, mx::bfloat16);
  const mx::array empty_bf16 = mx::zeros({0}, mx::bfloat16);
  const mx::array empty_f32 = mx::zeros({0}, mx::float32);

  // Keep pair_mask in FP32 for attention biases so fractional masks never round
  // to 1.0 before computing 1e9 * (m - 1); cast to BF16 only for TriMulV2.
  mx::array pair_mask_3d = mx::zeros({1, N, N}, mx::float32);
  const int pm_t = NormalizeMaskBatch(AsContigF32(pair_mask), T, N, N,
                                      "RunEvoBlockPairBackward", &pair_mask_3d);
  const mx::array pair_mask_bf16 = AsContigBf16(pair_mask_3d);
  const mx::array pair_mask_arg =
      (pm_t == 1 && !batched) ? mx::reshape(pair_mask_bf16, {N, N})
                              : pair_mask_bf16;

  // Safe pair attention biases and row_valid flags (reuse from ctx when present).
  mx::array safe_pair_row_bias = dummy_bf16;
  mx::array pair_row_valid = dummy_bf16;
  bool pr_batched = false;
  if (ctx.safe_pair_row_bias.has_value() && ctx.pair_row_valid.has_value()) {
    mx::array sb = AsContigBf16(*ctx.safe_pair_row_bias);
    mx::array rv = AsContigBf16(*ctx.pair_row_valid);
    const int tm = (sb.ndim() == 5) ? sb.shape(0) : 1;
    safe_pair_row_bias = mx::reshape(sb, {tm, N, 1, 1, N});
    pair_row_valid = mx::reshape(rv, {tm, N});
    pr_batched = (tm > 1);
  } else {
    auto [sb, rv] = BuildSafeMaskBias(AsContigF32(pair_mask_3d), pm_t, N, N);
    safe_pair_row_bias = sb;
    pair_row_valid = rv;
    pr_batched = (pm_t > 1);
  }

  mx::array safe_pair_col_bias = dummy_bf16;
  mx::array pair_col_valid = dummy_bf16;
  bool pc_batched = false;
  if (ctx.safe_pair_col_bias.has_value() && ctx.pair_col_valid.has_value()) {
    mx::array sb = AsContigBf16(*ctx.safe_pair_col_bias);
    mx::array rv = AsContigBf16(*ctx.pair_col_valid);
    const int tm = (sb.ndim() == 5) ? sb.shape(0) : 1;
    safe_pair_col_bias = mx::reshape(sb, {tm, N, 1, 1, N});
    pair_col_valid = mx::reshape(rv, {tm, N});
    pc_batched = (tm > 1);
  } else {
    mx::array pm_t_f32 = mx::swapaxes(AsContigF32(pair_mask_3d), -1, -2);
    auto [sb, rv] = BuildSafeMaskBias(pm_t_f32, pm_t, N, N);
    safe_pair_col_bias = sb;
    pair_col_valid = rv;
    pc_batched = (pm_t > 1);
  }

  const mx::Shape p_shape_4d{T, N, N, kEvoTrunkCz};
  const mx::Shape p_shape = batched ? p_shape_4d : mx::Shape{N, N, kEvoTrunkCz};
  mx::array dp = AlignOffset0(mx::reshape(AsContigBf16(d_pair), p_shape), 8);

  // M3-1 adds opm_b_out / opm_denom in pair_only=true and saves the post-bias
  // tensor in tape.pair_after_opm; since that bias is constant, d_pair_in =
  // d_pair_after_opm directly.
  if (!tape.pair_after_opm.has_value()) {
    throw std::invalid_argument(
        "RunEvoBlockPairBackward: missing pair_after_opm checkpoint");
  }
  const mx::array pair_after_opm =
      AlignOffset0(mx::reshape(AsContigBf16(*tape.pair_after_opm), p_shape), 8);

  // M10-5 Slim-Tape deterministic replay: reconstruct any omitted
  // pair_after_tmo / pair_after_tmi / pair_after_tas / pair_after_tae using
  // the exact forward post-op kernels and exact block RNG keys / masks.
  const bool do_pair_drop = (eff_dr > 0.0f && eff_dr < 1.0f);
  std::optional<mx::array> replayed_tmo_ln;
  std::optional<mx::array> replayed_tm_in_ln;
  std::optional<mx::array> replayed_tas_ln;
  std::optional<mx::array> replayed_tas_bias;
  std::optional<mx::array> replayed_tae_ln_t;
  std::optional<mx::array> replayed_tae_bias_t;

  mx::array pair_after_tmo = dummy_bf16;
  if (tape.pair_after_tmo.has_value()) {
    pair_after_tmo =
        AlignOffset0(mx::reshape(AsContigBf16(*tape.pair_after_tmo), p_shape), 8);
  } else {
    if (!tape.tmo_yt.has_value() || !use_tm_out_post || !UseFuseYtFwd()) {
      throw std::invalid_argument(
          "RunEvoBlockPairBackward: missing pair_after_tmo (and cannot replay "
          "without tmo_yt + TriMulV2OutPostForwardEx)");
    }
    mx::array tmo_in_s = AlignOffset0(
        SliceF32(f32_slab, b_f32, kEvoF32Off.tm_out_in_ln_s, {kEvoTrunkCz}), 16);
    mx::array tmo_in_o = AlignOffset0(
        SliceF32(f32_slab, b_f32, kEvoF32Off.tm_out_in_ln_o, {kEvoTrunkCz}), 16);
    mx::array tmo_ln_r =
        tape.tmo_ln_in.has_value()
            ? mx::reshape(AsContigBf16(*tape.tmo_ln_in), p_shape)
            : HaikuLayerNormForward(
                  {pair_after_opm, tmo_in_s, tmo_in_o, eps_arr})[0];
    replayed_tmo_ln = tmo_ln_r;
    mx::array tmo_w_o = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.tm_out_w_o,
                                  {kEvoTrunkCz, kEvoTrunkCz});
    mx::array tmo_b_o =
        SliceF32(f32_slab, b_f32, kEvoF32Off.tm_out_b_o, {kEvoTrunkCz});
    mx::array tmo_w_go = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.tm_out_w_go,
                                   {kEvoTrunkCz, kEvoTrunkCz});
    mx::array tmo_b_go =
        SliceF32(f32_slab, b_f32, kEvoF32Off.tm_out_b_go, {kEvoTrunkCz});
    mx::array tmi_in_s =
        SliceF32(f32_slab, b_f32, kEvoF32Off.tm_in_in_ln_s, {kEvoTrunkCz});
    mx::array tmi_in_o =
        SliceF32(f32_slab, b_f32, kEvoF32Off.tm_in_in_ln_o, {kEvoTrunkCz});
    mx::array tmo_c_s =
        SliceF32(f32_slab, b_f32, kEvoF32Off.tm_out_c_ln_s, {kEvoTrunkCz});
    mx::array tmo_c_o =
        SliceF32(f32_slab, b_f32, kEvoF32Off.tm_out_c_ln_o, {kEvoTrunkCz});
    mx::array tmo_st_arg =
        tape.tmo_ln_stats.has_value() ? *tape.tmo_ln_stats : empty_f32;
    mx::array tmo_mask_or_rng =
        !do_pair_drop
            ? empty_bf16
            : (use_drop_masks
                   ? SlicePairDropMaskSite(pair_rng_or_mask, T, N, 0)
                   : SliceRngKeySite(rng_keys, batched_rng, T,
                                     static_cast<int>(kEvoSlotTmOut)));
    auto post_tmo = TriMulV2OutPostForwardEx(
        {pair_after_opm, *tape.tmo_yt, tmo_ln_r, tmo_w_o, tmo_b_o, tmo_w_go,
         tmo_b_go, tmi_in_s, tmi_in_o, tmo_mask_or_rng, tmo_c_s, tmo_c_o,
         tmo_st_arg},
        /*has_next_ln=*/true, /*write_proj4=*/false,
        /*use_precomputed_mask=*/use_drop_masks, /*fuse_yt_transpose=*/true,
        eff_dr, eps);
    pair_after_tmo =
        AlignOffset0(mx::reshape(AsContigBf16(post_tmo[0]), p_shape), 8);
    replayed_tm_in_ln = mx::reshape(AsContigBf16(post_tmo[1]), p_shape);
  }

  mx::array pair_after_tmi = dummy_bf16;
  if (tape.pair_after_tmi.has_value()) {
    pair_after_tmi = mx::reshape(AsContigBf16(*tape.pair_after_tmi), p_shape);
  } else {
    if (!tape.tmi_yt.has_value() || !use_tm_out_post || !UseFuseYtFwd()) {
      throw std::invalid_argument(
          "RunEvoBlockPairBackward: missing pair_after_tmi (and cannot replay "
          "without tmi_yt + TriMulV2OutPostForwardEx)");
    }
    mx::array tmi_ln_r = dummy_bf16;
    if (tape.tmi_ln_in.has_value()) {
      tmi_ln_r = mx::reshape(AsContigBf16(*tape.tmi_ln_in), p_shape);
    } else if (replayed_tm_in_ln.has_value()) {
      tmi_ln_r = *replayed_tm_in_ln;
    } else {
      tmi_ln_r = HaikuLayerNormForward(
          {pair_after_tmo,
           SliceF32(f32_slab, b_f32, kEvoF32Off.tm_in_in_ln_s, {kEvoTrunkCz}),
           SliceF32(f32_slab, b_f32, kEvoF32Off.tm_in_in_ln_o, {kEvoTrunkCz}),
           eps_arr})[0];
    }
    replayed_tm_in_ln = tmi_ln_r;
    mx::array tmi_w_o = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.tm_in_w_o,
                                  {kEvoTrunkCz, kEvoTrunkCz});
    mx::array tmi_b_o =
        SliceF32(f32_slab, b_f32, kEvoF32Off.tm_in_b_o, {kEvoTrunkCz});
    mx::array tmi_w_go = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.tm_in_w_go,
                                   {kEvoTrunkCz, kEvoTrunkCz});
    mx::array tmi_b_go =
        SliceF32(f32_slab, b_f32, kEvoF32Off.tm_in_b_go, {kEvoTrunkCz});
    mx::array tas_ln_s =
        SliceF32(f32_slab, b_f32, kEvoF32Off.ta_start_ln_s, {kEvoTrunkCz});
    mx::array tas_ln_o =
        SliceF32(f32_slab, b_f32, kEvoF32Off.ta_start_ln_o, {kEvoTrunkCz});
    mx::array tas_feat_2d_w = SliceBf16(
        bf16_slab, b_bf16, kEvoBf16Off.ta_start_feat_2d_w,
        {kEvoTrunkCz, kEvoTrunkHtri});
    mx::array tmi_c_s =
        SliceF32(f32_slab, b_f32, kEvoF32Off.tm_in_c_ln_s, {kEvoTrunkCz});
    mx::array tmi_c_o =
        SliceF32(f32_slab, b_f32, kEvoF32Off.tm_in_c_ln_o, {kEvoTrunkCz});
    mx::array tmi_st_arg =
        tape.tmi_ln_stats.has_value() ? *tape.tmi_ln_stats : empty_f32;
    mx::array tmi_mask_or_rng =
        !do_pair_drop
            ? empty_bf16
            : (use_drop_masks
                   ? SlicePairDropMaskSite(pair_rng_or_mask, T, N, 1)
                   : SliceRngKeySite(rng_keys, batched_rng, T,
                                     static_cast<int>(kEvoSlotTmIn)));
    const bool have_tas_out_lse_pre =
        tape.ta_start_out.has_value() && tape.ta_start_lse.has_value();
    const bool need_tas_ln_proj4_pre =
        !(tape.ta_start_bias.has_value() &&
          (tape.ta_start_qkvg.has_value() || tape.ta_start_ln_in.has_value()));
    const bool will_use_tas_m8_prep =
        UseTrunkQkvFgBwd(T, N) && have_tas_out_lse_pre &&
        !tape.ta_start_qkvg.has_value() && use_m8_prep && need_tas_ln_proj4_pre &&
        !tape.ta_start_ln_in.has_value() && !tape.ta_start_bias.has_value() &&
        FlashTriAttnQkvFgBwdPreppedEligible(
            T, N, N, static_cast<int>(kEvoTrunkHtri),
            static_cast<int>(kEvoTrunkDtri), static_cast<int>(kEvoTrunkCz));
    const bool emit_tas_ln_proj4 = !will_use_tas_m8_prep;
    std::vector<mx::array> tmi_post_ins = {
        pair_after_tmo, *tape.tmi_yt, tmi_ln_r, tmi_w_o, tmi_b_o, tmi_w_go,
        tmi_b_go, tas_ln_s, tas_ln_o};
    if (emit_tas_ln_proj4) {
      tmi_post_ins.push_back(tas_feat_2d_w);
    }
    tmi_post_ins.push_back(tmi_mask_or_rng);
    tmi_post_ins.push_back(tmi_c_s);
    tmi_post_ins.push_back(tmi_c_o);
    tmi_post_ins.push_back(tmi_st_arg);
    auto post_tmi = TriMulV2OutPostForwardEx(
        tmi_post_ins,
        /*has_next_ln=*/emit_tas_ln_proj4, /*write_proj4=*/emit_tas_ln_proj4,
        /*use_precomputed_mask=*/use_drop_masks, /*fuse_yt_transpose=*/true,
        eff_dr, eps);
    pair_after_tmi = mx::reshape(AsContigBf16(post_tmi[0]), p_shape);
    if (emit_tas_ln_proj4) {
      replayed_tas_ln = post_tmi[1];
      replayed_tas_bias = post_tmi[2];
    }
  }

  mx::array pair_after_tas = dummy_bf16;
  if (tape.pair_after_tas.has_value()) {
    pair_after_tas = mx::reshape(AsContigBf16(*tape.pair_after_tas), p_shape);
  } else {
    if (!tape.ta_start_out.has_value() || !use_ta_out_post) {
      throw std::invalid_argument(
          "RunEvoBlockPairBackward: missing pair_after_tas (and cannot replay "
          "without ta_start_out + TriAttnOutPostForward)");
    }
    mx::array tas_w_o = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.ta_start_w_o,
                                  {kEvoTrunkCz, kEvoTrunkCz});
    mx::array tas_b_o =
        SliceF32(f32_slab, b_f32, kEvoF32Off.ta_start_b_o, {kEvoTrunkCz});
    mx::array tae_ln_s =
        SliceF32(f32_slab, b_f32, kEvoF32Off.ta_end_ln_s, {kEvoTrunkCz});
    mx::array tae_ln_o =
        SliceF32(f32_slab, b_f32, kEvoF32Off.ta_end_ln_o, {kEvoTrunkCz});
    mx::array tae_feat_2d_w = SliceBf16(
        bf16_slab, b_bf16, kEvoBf16Off.ta_end_feat_2d_w,
        {kEvoTrunkCz, kEvoTrunkHtri});
    mx::array tas_rv_arg =
        batched ? pair_row_valid : mx::reshape(pair_row_valid, {N});
    mx::array tas_mask_or_rng =
        !do_pair_drop
            ? empty_bf16
            : (use_drop_masks
                   ? SlicePairDropMaskSite(pair_rng_or_mask, T, N, 2)
                   : SliceRngKeySite(rng_keys, batched_rng, T,
                                     static_cast<int>(kEvoSlotTaStart)));
    auto post_tas = TriAttnOutPostForward(
        {pair_after_tmi,
         mx::reshape(AsContigBf16(*tape.ta_start_out), p_shape), tas_w_o,
         tas_b_o, tas_rv_arg, tae_ln_s, tae_ln_o, tae_feat_2d_w,
         tas_mask_or_rng},
        /*mode=*/2, /*use_precomputed_mask=*/use_drop_masks, eff_dr, eps);
    pair_after_tas = mx::reshape(AsContigBf16(post_tas[0]), p_shape);
    replayed_tae_ln_t = post_tas[1];
    replayed_tae_bias_t = post_tas[2];
  }

  mx::array pair_after_tae = dummy_bf16;
  if (tape.pair_after_tae.has_value()) {
    pair_after_tae = mx::reshape(AsContigBf16(*tape.pair_after_tae), p_shape);
  } else {
    if (!tape.ta_end_out.has_value() || !use_ta_out_post) {
      throw std::invalid_argument(
          "RunEvoBlockPairBackward: missing pair_after_tae (and cannot replay "
          "without ta_end_out + TriAttnOutPostForward)");
    }
    mx::array tae_w_o = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.ta_end_w_o,
                                  {kEvoTrunkCz, kEvoTrunkCz});
    mx::array tae_b_o =
        SliceF32(f32_slab, b_f32, kEvoF32Off.ta_end_b_o, {kEvoTrunkCz});
    mx::array pt_ln_s =
        SliceF32(f32_slab, b_f32, kEvoF32Off.pair_trans_ln_s, {kEvoTrunkCz});
    mx::array pt_ln_o =
        SliceF32(f32_slab, b_f32, kEvoF32Off.pair_trans_ln_o, {kEvoTrunkCz});
    mx::array tae_cv_arg =
        batched ? pair_col_valid : mx::reshape(pair_col_valid, {N});
    mx::array tae_mask_or_rng =
        !do_pair_drop
            ? empty_bf16
            : (use_drop_masks
                   ? SlicePairDropMaskSite(pair_rng_or_mask, T, N, 3)
                   : SliceRngKeySite(rng_keys, batched_rng, T,
                                     static_cast<int>(kEvoSlotTaEnd)));
    auto post_tae = TriAttnOutPostForward(
        {pair_after_tas,
         mx::reshape(AsContigBf16(*tape.ta_end_out), p_shape), tae_w_o, tae_b_o,
         tae_cv_arg, pt_ln_s, pt_ln_o, empty_bf16, tae_mask_or_rng},
        /*mode=*/3, /*use_precomputed_mask=*/use_drop_masks, eff_dr, eps);
    pair_after_tae = mx::reshape(AsContigBf16(post_tae[0]), p_shape);
  }

  // -------------------------------------------------------------------------
  // Sublayer 9: PairTransition (zero weight grads, fused SRAM NAX backward)
  // -------------------------------------------------------------------------
  mx::array d_pt_ln = dp;
  {
    mx::array pt_w1 = AlignOffset0(
        SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.pair_trans_w1,
                  {kEvoTrunkCz, kEvoTrunkHpt}),
        8);
    mx::array pt_w2 = AlignOffset0(
        SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.pair_trans_w2,
                  {kEvoTrunkHpt, kEvoTrunkCz}),
        8);
    mx::array pt_mask = dummy_bf16;
    mx::array pt_x_arg =
        tape.pt_ln_in.has_value()
            ? AlignOffset0(mx::reshape(AsContigBf16(*tape.pt_ln_in), p_shape), 8)
            : dp;
    if (tape.pt_relu_mask_u32.has_value()) {
      pt_mask = AlignOffset0(AsContigU32(*tape.pt_relu_mask_u32), 16);
    } else {
      mx::array pt_ln =
          tape.pt_ln_in.has_value()
              ? pt_x_arg
              : HaikuLayerNormForward(
                    {AlignOffset0(pair_after_tae, 8),
                     AlignOffset0(SliceF32(f32_slab, b_f32,
                                           kEvoF32Off.pair_trans_ln_s,
                                           {kEvoTrunkCz}),
                                  16),
                     AlignOffset0(SliceF32(f32_slab, b_f32,
                                           kEvoF32Off.pair_trans_ln_o,
                                           {kEvoTrunkCz}),
                                  16),
                     eps_arr})[0];
      mx::array pt_b1 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.pair_trans_b1,
                                  {kEvoTrunkHpt});
      mx::array pt_b2 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.pair_trans_b2,
                                  {kEvoTrunkCz});
      pt_mask = PairTransitionForward({pt_ln, pt_w1, pt_b1, pt_w2, pt_b2},
                                      /*add_residual=*/false,
                                      /*need_mask=*/true)[1];
      pt_x_arg = pt_ln;
    }
    d_pt_ln = PairTransitionAddResBackward(
        {dp, pt_x_arg, pt_w1, pt_w2, pt_mask},
        /*need_weight_grads=*/false,
        /*emit_weight_grad_slots=*/false)[0];
  }

  // -------------------------------------------------------------------------
  // Sublayer 8: TriangleAttentionEndingNode + PairPostOpBwd(mode=3)
  // -------------------------------------------------------------------------
  mx::array d_tae_ln_t = dp;
  mx::array d_tae_bias_t = dummy_bf16;
  {
    mx::array tae_w_o = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.ta_end_w_o,
                                  {kEvoTrunkCz, kEvoTrunkCz});
    mx::array d_tae_attn = dummy_bf16;
    if (use_ta_out_post) {
      mx::array pt_ln_s =
          SliceF32(f32_slab, b_f32, kEvoF32Off.pair_trans_ln_s, {kEvoTrunkCz});
      const bool do_pair_drop = (eff_dr > 0.0f && eff_dr < 1.0f);
      mx::array mask_or_rng =
          !do_pair_drop
              ? empty_bf16
              : (use_drop_masks
                     ? SlicePairDropMaskSite(pair_rng_or_mask, T, N, 3)
                     : SliceRngKeySite(rng_keys, batched_rng, T,
                                       static_cast<int>(kEvoSlotTaEnd)));
      auto post3 = TriAttnOutPostBackward(
          {dp, d_pt_ln, empty_bf16, pair_after_tae, pair_col_valid, tae_w_o,
           pt_ln_s, empty_bf16, mask_or_rng},
          /*mode=*/3, /*use_precomputed_mask=*/use_drop_masks, eff_dr, eps);
      dp = post3[0];
      d_tae_attn = mx::reshape(
          post3[1], {T, N, N, kEvoTrunkHtri, kEvoTrunkDtri});
    } else {
      auto post3 = RunPairPostOpBwd(
          /*mode=*/3, T, N, pc_batched, eff_dr, eps, pair_after_tae, dp,
          d_pt_ln, dummy_bf16, dummy_bf16, dummy_bf16, pair_col_valid,
          bf16_slab, f32_slab, pair_rng_or_mask, use_drop_masks,
          static_cast<uint64_t>(b_f32 + kEvoF32Off.ta_end_b_o), 0ULL,
          static_cast<uint64_t>(b_f32 + kEvoF32Off.pair_trans_ln_s), 0ULL,
          static_cast<uint64_t>(kEvoSlotTaEnd), rng_t_stride, batched);
      dp = post3[0];
      mx::array d_tae_out_t = post3[1];
      d_tae_attn = mx::reshape(
          mx::matmul(mx::reshape(d_tae_out_t, {T * M, kEvoTrunkCz}),
                     mx::transpose(tae_w_o)),
          {T, N, N, kEvoTrunkHtri, kEvoTrunkDtri});
    }

    mx::array tae_w_qkvg =
        SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.ta_end_w_qkvg,
                  {kEvoTrunkCz, 4 * kEvoTrunkCz});
    const bool have_tae_out_lse =
        tape.ta_end_out.has_value() && tape.ta_end_lse.has_value();
    mx::array tae_gb_raw =
        SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.ta_end_gb,
                  {kEvoTrunkHtri, kEvoTrunkDtri});
    mx::array tae_gb = have_tae_out_lse ? tae_gb_raw : AlignOffset0(tae_gb_raw, 8);

    const bool need_ln_proj4 =
        !(tape.ta_end_bias.has_value() &&
          (tape.ta_end_qkvg.has_value() || tape.ta_end_ln_in.has_value()));
    const bool use_tae_qkvfg =
        UseTrunkQkvFgBwd(T, N) && have_tae_out_lse && !tape.ta_end_qkvg.has_value();
    const bool use_tae_m8_prep =
        use_tae_qkvfg && use_m8_prep && need_ln_proj4 &&
        !tape.ta_end_ln_in.has_value() && !tape.ta_end_bias.has_value() &&
        FlashTriAttnQkvFgBwdPreppedEligible(
            T, N, N, static_cast<int>(kEvoTrunkHtri),
            static_cast<int>(kEvoTrunkDtri), static_cast<int>(kEvoTrunkCz));

    if (use_tae_m8_prep) {
      mx::array tae_out = mx::reshape(AsContigBf16(*tape.ta_end_out),
                                      {T, N, N, kEvoTrunkHtri, kEvoTrunkDtri});
      mx::array tae_lse = mx::reshape(AsContigF32(*tape.ta_end_lse),
                                      {T, N, kEvoTrunkHtri, N, 2});
      mx::array tae_ln_s =
          SliceF32(f32_slab, b_f32, kEvoF32Off.ta_end_ln_s, {kEvoTrunkCz});
      mx::array tae_ln_o =
          SliceF32(f32_slab, b_f32, kEvoF32Off.ta_end_ln_o, {kEvoTrunkCz});
      mx::array tae_feat_2d_w =
          SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.ta_end_feat_2d_w,
                    {kEvoTrunkCz, kEvoTrunkHtri});
      mx::array tae_w_qkv = mx::slice(
          tae_w_qkvg, {0, 0}, {kEvoTrunkCz, 3 * kEvoTrunkCz});
      mx::array tae_w_g = mx::slice(
          tae_w_qkvg, {0, 3 * kEvoTrunkCz}, {kEvoTrunkCz, 4 * kEvoTrunkCz});
      mx::array transpose_tag = mx::ones({1}, mx::uint8);
      auto prep = RunLnProj4QkvFgBwdPrep(
          {pair_after_tas, tae_ln_s, tae_ln_o, tae_feat_2d_w, tae_w_qkv,
           tae_w_g, tae_gb_raw, d_tae_attn, tae_out, tae_lse, transpose_tag},
          static_cast<int>(kEvoTrunkHtri), static_cast<int>(kEvoTrunkDtri),
          1.0f, eps);
      auto prepped_bwd = FlashTriAttnQkvFusedGateBackwardPrepped(
          {prep.qkv, prep.bias, prep.bias_t, prep.g_attn, prep.l_eff_d,
           safe_pair_col_bias, tae_out, tae_lse},
          static_cast<int>(kEvoTrunkHtri), static_cast<int>(kEvoTrunkDtri),
          1.0f);
      d_tae_ln_t = mx::reshape(
          RunDQkvAddNormedC128(prepped_bwd[0], tae_w_qkv, prep.d_normed_g,
                               /*trans_w=*/true),
          p_shape);
      d_tae_bias_t = mx::reshape(prepped_bwd[1], {T, kEvoTrunkHtri, N, N});
    } else {
      mx::array tae_ln_t = dummy_bf16;
      mx::array tae_bias_t = dummy_bf16;
      if (!need_ln_proj4) {
        tae_bias_t = *tape.ta_end_bias;
        if (tape.ta_end_ln_in.has_value()) tae_ln_t = *tape.ta_end_ln_in;
      } else if (!tape.ta_end_ln_in.has_value() && !tape.ta_end_bias.has_value() &&
                 replayed_tae_ln_t.has_value() &&
                 replayed_tae_bias_t.has_value()) {
        tae_ln_t = *replayed_tae_ln_t;
        tae_bias_t = *replayed_tae_bias_t;
      } else {
        auto lp = RunLnProj4(
            T, N, /*transpose_out=*/true, eps, pair_after_tas, bf16_slab,
            f32_slab, static_cast<uint64_t>(b_f32 + kEvoF32Off.ta_end_ln_s),
            static_cast<uint64_t>(b_f32 + kEvoF32Off.ta_end_ln_o),
            static_cast<uint64_t>(b_bf16 + kEvoBf16Off.ta_end_feat_2d_w),
            batched);
        tae_ln_t = tape.ta_end_ln_in.has_value() ? *tape.ta_end_ln_in : lp[0];
        tae_bias_t = tape.ta_end_bias.has_value() ? *tape.ta_end_bias : lp[1];
      }

      if (use_tae_qkvfg) {
        mx::array tae_bias_4d =
            mx::reshape(AsContigBf16(tae_bias_t), {T, kEvoTrunkHtri, N, N});
        mx::array tae_out = mx::reshape(AsContigBf16(*tape.ta_end_out),
                                        {T, N, N, kEvoTrunkHtri, kEvoTrunkDtri});
        mx::array tae_lse = mx::reshape(AsContigF32(*tape.ta_end_lse),
                                        {T, N, kEvoTrunkHtri, N, 2});
        mx::array tae_w_qkv = mx::slice(
            tae_w_qkvg, {0, 0}, {kEvoTrunkCz, 3 * kEvoTrunkCz});
        mx::array tae_w_g = mx::slice(
            tae_w_qkvg, {0, 3 * kEvoTrunkCz}, {kEvoTrunkCz, 4 * kEvoTrunkCz});
        mx::array tae_normed_4d =
            mx::reshape(AsContigBf16(tae_ln_t), {T, N, N, kEvoTrunkCz});
        mx::array tae_qkv = mx::reshape(
            mx::matmul(mx::reshape(tae_normed_4d, {T * M, kEvoTrunkCz}), tae_w_qkv),
            {T, N, N, 3, kEvoTrunkHtri, kEvoTrunkDtri});
        // _metal_trunk.py prescales w_q by bf16(32^-0.5) -> pass scale=1.0f.
        auto fg_bwd = FlashTriAttnQkvFusedGateBackward(
            {d_tae_attn, tae_normed_4d, tae_qkv, tae_w_g, tae_gb_raw,
             safe_pair_col_bias, tae_bias_4d, tae_out, tae_lse},
            static_cast<int>(kEvoTrunkHtri), static_cast<int>(kEvoTrunkDtri),
            1.0f, /*need_w_grads=*/false);
        if (use_m8_prep) {
          d_tae_ln_t = mx::reshape(
              RunDQkvAddNormedC128(fg_bwd[1], tae_w_qkv, fg_bwd[0],
                                   /*trans_w=*/true),
              p_shape);
        } else {
          mx::array d_tae_from_qkv = mx::reshape(
              mx::matmul(mx::reshape(fg_bwd[1], {T * M, 3 * kEvoTrunkCz}),
                         mx::transpose(tae_w_qkv)),
              p_shape);
          d_tae_ln_t = mx::add(mx::reshape(fg_bwd[0], p_shape), d_tae_from_qkv);
        }
        d_tae_bias_t = mx::reshape(fg_bwd[2], {T, kEvoTrunkHtri, N, N});
      } else {
        mx::array tae_qkvg_raw =
            tape.ta_end_qkvg.has_value()
                ? mx::reshape(AsContigBf16(*tape.ta_end_qkvg),
                              {T, N, N, 4, kEvoTrunkHtri, kEvoTrunkDtri})
                : mx::reshape(mx::matmul(mx::reshape(AsContigBf16(tae_ln_t),
                                                     {T * M, kEvoTrunkCz}),
                                         tae_w_qkvg),
                              {T, N, N, 4, kEvoTrunkHtri, kEvoTrunkDtri});
        mx::array tae_qkvg =
            have_tae_out_lse ? tae_qkvg_raw : AlignOffset0(tae_qkvg_raw, 8);
        mx::array tae_bias_raw =
            mx::reshape(AsContigBf16(tae_bias_t), {T, kEvoTrunkHtri, N, N});
        mx::array tae_bias_4d =
            have_tae_out_lse ? tae_bias_raw : AlignOffset0(tae_bias_raw, 8);
        mx::array safe_pair_col_bias_a =
            have_tae_out_lse ? safe_pair_col_bias
                             : AlignOffset0(safe_pair_col_bias, 8);

        mx::array tae_out = dummy_bf16;
        mx::array tae_lse = dummy_bf16;
        if (have_tae_out_lse) {
          tae_out = mx::reshape(AsContigBf16(*tape.ta_end_out),
                                {T, N, N, kEvoTrunkHtri, kEvoTrunkDtri});
          tae_lse = mx::reshape(AsContigF32(*tape.ta_end_lse),
                                {T, N, kEvoTrunkHtri, N, 2});
        } else {
          auto fwd = RunFlashQkvgFwd(batched, tae_qkvg, tae_gb,
                                     safe_pair_col_bias_a, tae_bias_4d);
          tae_out = fwd[0];
          tae_lse = fwd[1];
        }

        auto tae_bwd = RunFlashQkvgBwd(batched, tae_qkvg, tae_gb, tae_out, tae_lse,
                                       d_tae_attn, safe_pair_col_bias_a,
                                       tae_bias_4d);
        d_tae_ln_t = mx::reshape(
            mx::matmul(mx::reshape(tae_bwd[0], {T * M, 4 * kEvoTrunkCz}),
                       mx::transpose(tae_w_qkvg)),
            p_shape);
        d_tae_bias_t = mx::reshape(tae_bwd[1], {T, kEvoTrunkHtri, N, N});
      }
    }
  }

  // -------------------------------------------------------------------------
  // Sublayer 7: TriangleAttentionStartingNode + PairPostOpBwd(mode=2)
  // -------------------------------------------------------------------------
  mx::array d_tas_ln = dp;
  mx::array d_tas_bias = dummy_bf16;
  {
    mx::array tas_w_o = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.ta_start_w_o,
                                  {kEvoTrunkCz, kEvoTrunkCz});
    mx::array d_tas_attn = dummy_bf16;
    if (use_ta_out_post) {
      mx::array tae_ln_s =
          SliceF32(f32_slab, b_f32, kEvoF32Off.ta_end_ln_s, {kEvoTrunkCz});
      mx::array tae_feat_2d_w =
          SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.ta_end_feat_2d_w,
                    {kEvoTrunkCz, kEvoTrunkHtri});
      const bool do_pair_drop = (eff_dr > 0.0f && eff_dr < 1.0f);
      mx::array mask_or_rng =
          !do_pair_drop
              ? empty_bf16
              : (use_drop_masks
                     ? SlicePairDropMaskSite(pair_rng_or_mask, T, N, 2)
                     : SliceRngKeySite(rng_keys, batched_rng, T,
                                       static_cast<int>(kEvoSlotTaStart)));
      auto post2 = TriAttnOutPostBackward(
          {dp, d_tae_ln_t, d_tae_bias_t, pair_after_tas, pair_row_valid,
           tas_w_o, tae_ln_s, tae_feat_2d_w, mask_or_rng},
          /*mode=*/2, /*use_precomputed_mask=*/use_drop_masks, eff_dr, eps);
      dp = post2[0];
      d_tas_attn = mx::reshape(
          post2[1], {T, N, N, kEvoTrunkHtri, kEvoTrunkDtri});
    } else {
      auto post2 = RunPairPostOpBwd(
          /*mode=*/2, T, N, pr_batched, eff_dr, eps, pair_after_tas, dp,
          d_tae_ln_t, dummy_bf16, dummy_bf16, d_tae_bias_t, pair_row_valid,
          bf16_slab, f32_slab, pair_rng_or_mask, use_drop_masks,
          static_cast<uint64_t>(b_f32 + kEvoF32Off.ta_start_b_o), 0ULL,
          static_cast<uint64_t>(b_f32 + kEvoF32Off.ta_end_ln_s),
          static_cast<uint64_t>(b_bf16 + kEvoBf16Off.ta_end_feat_2d_w),
          static_cast<uint64_t>(kEvoSlotTaStart), rng_t_stride, batched);
      dp = post2[0];
      mx::array d_tas_out_pre = post2[1];
      d_tas_attn = mx::reshape(
          mx::matmul(mx::reshape(d_tas_out_pre, {T * M, kEvoTrunkCz}),
                     mx::transpose(tas_w_o)),
          {T, N, N, kEvoTrunkHtri, kEvoTrunkDtri});
    }

    mx::array tas_w_qkvg =
        SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.ta_start_w_qkvg,
                  {kEvoTrunkCz, 4 * kEvoTrunkCz});
    const bool have_tas_out_lse =
        tape.ta_start_out.has_value() && tape.ta_start_lse.has_value();
    mx::array tas_gb_raw =
        SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.ta_start_gb,
                  {kEvoTrunkHtri, kEvoTrunkDtri});
    mx::array tas_gb = have_tas_out_lse ? tas_gb_raw : AlignOffset0(tas_gb_raw, 8);

    const bool need_ln_proj4 =
        !(tape.ta_start_bias.has_value() &&
          (tape.ta_start_qkvg.has_value() || tape.ta_start_ln_in.has_value()));
    const bool use_tas_qkvfg =
        UseTrunkQkvFgBwd(T, N) && have_tas_out_lse && !tape.ta_start_qkvg.has_value();
    const bool use_tas_m8_prep =
        use_tas_qkvfg && use_m8_prep && need_ln_proj4 &&
        !tape.ta_start_ln_in.has_value() && !tape.ta_start_bias.has_value() &&
        FlashTriAttnQkvFgBwdPreppedEligible(
            T, N, N, static_cast<int>(kEvoTrunkHtri),
            static_cast<int>(kEvoTrunkDtri), static_cast<int>(kEvoTrunkCz));

    if (use_tas_m8_prep) {
      mx::array tas_out = mx::reshape(AsContigBf16(*tape.ta_start_out),
                                      {T, N, N, kEvoTrunkHtri, kEvoTrunkDtri});
      mx::array tas_lse = mx::reshape(AsContigF32(*tape.ta_start_lse),
                                      {T, N, kEvoTrunkHtri, N, 2});
      mx::array tas_ln_s =
          SliceF32(f32_slab, b_f32, kEvoF32Off.ta_start_ln_s, {kEvoTrunkCz});
      mx::array tas_ln_o =
          SliceF32(f32_slab, b_f32, kEvoF32Off.ta_start_ln_o, {kEvoTrunkCz});
      mx::array tas_feat_2d_w =
          SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.ta_start_feat_2d_w,
                    {kEvoTrunkCz, kEvoTrunkHtri});
      mx::array tas_w_qkv = mx::slice(
          tas_w_qkvg, {0, 0}, {kEvoTrunkCz, 3 * kEvoTrunkCz});
      mx::array tas_w_g = mx::slice(
          tas_w_qkvg, {0, 3 * kEvoTrunkCz}, {kEvoTrunkCz, 4 * kEvoTrunkCz});
      auto prep = RunLnProj4QkvFgBwdPrep(
          {pair_after_tmi, tas_ln_s, tas_ln_o, tas_feat_2d_w, tas_w_qkv,
           tas_w_g, tas_gb_raw, d_tas_attn, tas_out, tas_lse},
          static_cast<int>(kEvoTrunkHtri), static_cast<int>(kEvoTrunkDtri),
          1.0f, eps);
      auto prepped_bwd = FlashTriAttnQkvFusedGateBackwardPrepped(
          {prep.qkv, prep.bias, prep.bias_t, prep.g_attn, prep.l_eff_d,
           safe_pair_row_bias, tas_out, tas_lse},
          static_cast<int>(kEvoTrunkHtri), static_cast<int>(kEvoTrunkDtri),
          1.0f);
      d_tas_ln = mx::reshape(
          RunDQkvAddNormedC128(prepped_bwd[0], tas_w_qkv, prep.d_normed_g,
                               /*trans_w=*/true),
          p_shape);
      d_tas_bias = mx::reshape(prepped_bwd[1], {T, kEvoTrunkHtri, N, N});
    } else {
      mx::array tas_ln = dummy_bf16;
      mx::array tas_bias = dummy_bf16;
      if (!need_ln_proj4) {
        tas_bias = *tape.ta_start_bias;
        if (tape.ta_start_ln_in.has_value()) tas_ln = *tape.ta_start_ln_in;
      } else if (!tape.ta_start_ln_in.has_value() &&
                 !tape.ta_start_bias.has_value() &&
                 replayed_tas_ln.has_value() &&
                 replayed_tas_bias.has_value()) {
        tas_ln = *replayed_tas_ln;
        tas_bias = *replayed_tas_bias;
      } else {
        auto lp = RunLnProj4(
            T, N, /*transpose_out=*/false, eps, pair_after_tmi, bf16_slab,
            f32_slab, static_cast<uint64_t>(b_f32 + kEvoF32Off.ta_start_ln_s),
            static_cast<uint64_t>(b_f32 + kEvoF32Off.ta_start_ln_o),
            static_cast<uint64_t>(b_bf16 + kEvoBf16Off.ta_start_feat_2d_w),
            batched);
        tas_ln = tape.ta_start_ln_in.has_value() ? *tape.ta_start_ln_in : lp[0];
        tas_bias = tape.ta_start_bias.has_value() ? *tape.ta_start_bias : lp[1];
      }

      if (use_tas_qkvfg) {
        mx::array tas_bias_4d =
            mx::reshape(AsContigBf16(tas_bias), {T, kEvoTrunkHtri, N, N});
        mx::array tas_out = mx::reshape(AsContigBf16(*tape.ta_start_out),
                                        {T, N, N, kEvoTrunkHtri, kEvoTrunkDtri});
        mx::array tas_lse = mx::reshape(AsContigF32(*tape.ta_start_lse),
                                        {T, N, kEvoTrunkHtri, N, 2});
        mx::array tas_w_qkv = mx::slice(
            tas_w_qkvg, {0, 0}, {kEvoTrunkCz, 3 * kEvoTrunkCz});
        mx::array tas_w_g = mx::slice(
            tas_w_qkvg, {0, 3 * kEvoTrunkCz}, {kEvoTrunkCz, 4 * kEvoTrunkCz});
        mx::array tas_normed_4d =
            mx::reshape(AsContigBf16(tas_ln), {T, N, N, kEvoTrunkCz});
        mx::array tas_qkv = mx::reshape(
            mx::matmul(mx::reshape(tas_normed_4d, {T * M, kEvoTrunkCz}), tas_w_qkv),
            {T, N, N, 3, kEvoTrunkHtri, kEvoTrunkDtri});
        // _metal_trunk.py prescales w_q by bf16(32^-0.5) -> pass scale=1.0f.
        auto fg_bwd = FlashTriAttnQkvFusedGateBackward(
            {d_tas_attn, tas_normed_4d, tas_qkv, tas_w_g, tas_gb_raw,
             safe_pair_row_bias, tas_bias_4d, tas_out, tas_lse},
            static_cast<int>(kEvoTrunkHtri), static_cast<int>(kEvoTrunkDtri),
            1.0f, /*need_w_grads=*/false);
        if (use_m8_prep) {
          d_tas_ln = mx::reshape(
              RunDQkvAddNormedC128(fg_bwd[1], tas_w_qkv, fg_bwd[0],
                                   /*trans_w=*/true),
              p_shape);
        } else {
          mx::array d_tas_from_qkv = mx::reshape(
              mx::matmul(mx::reshape(fg_bwd[1], {T * M, 3 * kEvoTrunkCz}),
                         mx::transpose(tas_w_qkv)),
              p_shape);
          d_tas_ln = mx::add(mx::reshape(fg_bwd[0], p_shape), d_tas_from_qkv);
        }
        d_tas_bias = mx::reshape(fg_bwd[2], {T, kEvoTrunkHtri, N, N});
      } else {
        mx::array tas_qkvg_raw =
            tape.ta_start_qkvg.has_value()
                ? mx::reshape(AsContigBf16(*tape.ta_start_qkvg),
                              {T, N, N, 4, kEvoTrunkHtri, kEvoTrunkDtri})
                : mx::reshape(mx::matmul(mx::reshape(AsContigBf16(tas_ln),
                                                     {T * M, kEvoTrunkCz}),
                                         tas_w_qkvg),
                              {T, N, N, 4, kEvoTrunkHtri, kEvoTrunkDtri});
        mx::array tas_qkvg =
            have_tas_out_lse ? tas_qkvg_raw : AlignOffset0(tas_qkvg_raw, 8);
        mx::array tas_bias_raw =
            mx::reshape(AsContigBf16(tas_bias), {T, kEvoTrunkHtri, N, N});
        mx::array tas_bias_4d =
            have_tas_out_lse ? tas_bias_raw : AlignOffset0(tas_bias_raw, 8);
        mx::array safe_pair_row_bias_a =
            have_tas_out_lse ? safe_pair_row_bias
                             : AlignOffset0(safe_pair_row_bias, 8);

        mx::array tas_out = dummy_bf16;
        mx::array tas_lse = dummy_bf16;
        if (have_tas_out_lse) {
          tas_out = mx::reshape(AsContigBf16(*tape.ta_start_out),
                                {T, N, N, kEvoTrunkHtri, kEvoTrunkDtri});
          tas_lse = mx::reshape(AsContigF32(*tape.ta_start_lse),
                                {T, N, kEvoTrunkHtri, N, 2});
        } else {
          auto fwd = RunFlashQkvgFwd(batched, tas_qkvg, tas_gb,
                                     safe_pair_row_bias_a, tas_bias_4d);
          tas_out = fwd[0];
          tas_lse = fwd[1];
        }

        auto tas_bwd = RunFlashQkvgBwd(batched, tas_qkvg, tas_gb, tas_out, tas_lse,
                                       d_tas_attn, safe_pair_row_bias_a,
                                       tas_bias_4d);
        d_tas_ln = mx::reshape(
            mx::matmul(mx::reshape(tas_bwd[0], {T * M, 4 * kEvoTrunkCz}),
                       mx::transpose(tas_w_qkvg)),
            p_shape);
        d_tas_bias = mx::reshape(tas_bwd[1], {T, kEvoTrunkHtri, N, N});
      }
    }
  }

  // -------------------------------------------------------------------------
  // Sublayer 6: TriangleMultiplicationIncoming + PairPostOpBwd(mode=1)
  // -------------------------------------------------------------------------
  mx::array d_tmi_ln = dp;
  {
    mx::array tmi_w_pg4 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.tm_in_w_pg4,
                                    {kEvoTrunkCz, 4 * kEvoTrunkCz});
    mx::array tmi_b_pg4 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.tm_in_b_pg4,
                                    {4 * kEvoTrunkCz});
    mx::array tmi_w_o = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.tm_in_w_o,
                                  {kEvoTrunkCz, kEvoTrunkCz});
    mx::array tmi_w_go = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.tm_in_w_go,
                                   {kEvoTrunkCz, kEvoTrunkCz});
    mx::array tmi_c_s = SliceF32(f32_slab, b_f32, kEvoF32Off.tm_in_c_ln_s,
                                 {kEvoTrunkCz});
    mx::array tmi_c_o = SliceF32(f32_slab, b_f32, kEvoF32Off.tm_in_c_ln_o,
                                 {kEvoTrunkCz});

    mx::array tmi_ln =
        tape.tmi_ln_in.has_value()
            ? mx::reshape(AsContigBf16(*tape.tmi_ln_in), p_shape)
            : (replayed_tm_in_ln.has_value()
                   ? *replayed_tm_in_ln
                   : HaikuLayerNormForward(
                         {pair_after_tmo,
                          SliceF32(f32_slab, b_f32, kEvoF32Off.tm_in_in_ln_s,
                                   {kEvoTrunkCz}),
                          SliceF32(f32_slab, b_f32, kEvoF32Off.tm_in_in_ln_o,
                                   {kEvoTrunkCz}),
                          eps_arr})[0]);

    const bool has_tmi_yt = tape.tmi_yt.has_value();
    const bool has_tmi_st = tape.tmi_ln_stats.has_value();
    const bool have_tmi_yt = has_tmi_yt && has_tmi_st;
    const bool can_tmi_zero_stats_dyt =
        use_tm_out_post && use_m8_fuse_dyt && has_tmi_yt && !has_tmi_st &&
        (kEvoTrunkCz == 128);
    const bool can_tmi_recomp_dyt =
        use_tm_out_post && use_m8_fuse_dyt && UseFuseYtFwd() && !has_tmi_yt &&
        (kEvoTrunkCz == 128);
    const bool have_tmi_tm =
        tape.tmi_at.has_value() && tape.tmi_bt.has_value() &&
        (have_tmi_yt || can_tmi_zero_stats_dyt);
    mx::array tmi_yln = dummy_bf16;
    mx::array tmi_at = dummy_bf16;
    mx::array tmi_bt = dummy_bf16;
    mx::array tmi_yt = dummy_bf16;
    mx::array tmi_st = dummy_bf16;
    if (use_tm_out_post) {
      bool use_tmi_dyt_path = can_tmi_zero_stats_dyt;
      if (have_tmi_tm) {
        tmi_at = *tape.tmi_at;
        tmi_bt = *tape.tmi_bt;
        tmi_yt = *tape.tmi_yt;
        if (has_tmi_st) tmi_st = *tape.tmi_ln_stats;
      } else if (have_tmi_yt || can_tmi_zero_stats_dyt) {
        // T2.5_YT: rebuild (At, Bt) cheaply without cubic GEMM.
        auto ab = TriMulV2RebuildAB(
            {tmi_ln, pair_mask_arg, tmi_w_pg4, tmi_b_pg4},
            /*incoming=*/true, /*has_b_pg4=*/true);
        tmi_at = ab[0];
        tmi_bt = ab[1];
        tmi_yt = *tape.tmi_yt;
        if (has_tmi_st) tmi_st = *tape.tmi_ln_stats;
      } else if (can_tmi_recomp_dyt) {
        auto tm_fwd = TriMulV2ForwardV3ZeroStats(
            {tmi_ln, pair_mask_arg, tmi_w_pg4, tmi_b_pg4, tmi_c_s, tmi_c_o},
            /*incoming=*/true, /*has_b_pg4=*/true, /*has_ln_offset=*/true, eps,
            /*nosave=*/false);
        tmi_yln = tm_fwd[0];
        tmi_at = tm_fwd[1];
        tmi_bt = tm_fwd[2];
        tmi_yt = tm_fwd[3];
        if (tm_fwd[4].size() > 0) {
          tmi_st = tm_fwd[4];
          use_tmi_dyt_path = false;
        } else {
          use_tmi_dyt_path = true;
        }
      } else {
        auto tm_fwd = TriMulV2Forward(
            {tmi_ln, pair_mask_arg, tmi_w_pg4, tmi_b_pg4, tmi_c_s, tmi_c_o},
            /*incoming=*/true, /*has_b_pg4=*/true, /*has_ln_offset=*/true, eps,
            /*nosave=*/false);
        tmi_yln = tm_fwd[0];
        tmi_at = tm_fwd[1];
        tmi_bt = tm_fwd[2];
        tmi_yt = tm_fwd[3];
        tmi_st = tm_fwd[4];
      }
      mx::array tmi_b_o =
          SliceF32(f32_slab, b_f32, kEvoF32Off.tm_in_b_o, {kEvoTrunkCz});
      mx::array tmi_b_go =
          SliceF32(f32_slab, b_f32, kEvoF32Off.tm_in_b_go, {kEvoTrunkCz});
      mx::array tas_ln_s =
          SliceF32(f32_slab, b_f32, kEvoF32Off.ta_start_ln_s, {kEvoTrunkCz});
      mx::array tas_ln_o =
          SliceF32(f32_slab, b_f32, kEvoF32Off.ta_start_ln_o, {kEvoTrunkCz});
      mx::array tas_feat_2d_w =
          SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.ta_start_feat_2d_w,
                    {kEvoTrunkCz, kEvoTrunkHtri});
      const bool do_pair_drop = (eff_dr > 0.0f && eff_dr < 1.0f);
      mx::array mask_or_rng =
          !do_pair_drop
              ? empty_bf16
              : (use_drop_masks
                     ? SlicePairDropMaskSite(pair_rng_or_mask, T, N, 1)
                     : SliceRngKeySite(rng_keys, batched_rng, T,
                                       static_cast<int>(kEvoSlotTmIn)));
      if (use_tmi_dyt_path) {
        std::vector<mx::array> op_ins = {
            dp, d_tas_ln, d_tas_bias, pair_after_tmo, tmi_yt, tmi_ln, tmi_w_o,
            tmi_b_o, tmi_w_go, tmi_b_go, tas_ln_s, tas_ln_o, tas_feat_2d_w,
            mask_or_rng, tmi_c_s, tmi_c_o};
        auto op_res = RunTriMulV2OutPostBackwardFusedDYt(
            op_ins, /*incoming=*/true, /*use_precomputed_mask=*/use_drop_masks,
            eff_dr, eps);
        dp = op_res.d_pair_in;
        // Fused d_from_gate addition inside RunTriMulV2BackwardV3FusedAdd;
        // never add d_tm_ln_from_gate a second time!
        d_tmi_ln = RunTriMulV2BackwardV3FusedAdd(
            {op_res.d_yt, tmi_ln, pair_mask_arg, tmi_w_pg4, tmi_b_pg4, tmi_at,
             tmi_bt, empty_bf16, empty_f32, empty_f32},
            op_res.d_tm_ln_from_gate, /*incoming=*/true, /*has_b_pg4=*/true,
            eps, /*input_is_dyt=*/true);
      } else {
        std::vector<mx::array> op_ins = {
            dp, d_tas_ln, d_tas_bias, pair_after_tmo,
            have_tmi_yt ? tmi_yt : tmi_yln, tmi_ln, tmi_w_o, tmi_b_o, tmi_w_go,
            tmi_b_go, tas_ln_s, tas_ln_o, tas_feat_2d_w, mask_or_rng};
        if (have_tmi_yt) {
          op_ins.push_back(tmi_c_s);
          op_ins.push_back(tmi_c_o);
          op_ins.push_back(tmi_st);
        }
        auto op_out = TriMulV2OutPostBackward(
            op_ins, /*incoming=*/true, /*fuse_yt_transpose=*/have_tmi_yt,
            /*use_precomputed_mask=*/use_drop_masks, eff_dr, eps);
        dp = op_out[0];
        mx::array d_tmi_yln = op_out[1];
        if (d_tmi_yln.shape() != p_shape && d_tmi_yln.ndim() == 3 &&
            d_tmi_yln.shape(0) == T * kEvoTrunkCz) {
          d_tmi_yln = mx::reshape(
              mx::transpose(
                  mx::reshape(d_tmi_yln, {T, kEvoTrunkCz, N, N}), {0, 2, 3, 1}),
              p_shape);
        }
        mx::array d_tmi_from_gate = op_out[2];
        mx::array d_tmi_from_tm = TriMulV2Backward(
            {d_tmi_yln, tmi_ln, pair_mask_arg, tmi_w_pg4, tmi_b_pg4, tmi_at,
             tmi_bt, tmi_yt, tmi_c_s, tmi_st},
            /*incoming=*/true, /*has_b_pg4=*/true, eps)[0];
        d_tmi_ln = mx::add(d_tmi_from_tm, d_tmi_from_gate);
      }
    } else {
      if (have_tmi_tm || have_tmi_yt) {
        if (have_tmi_tm) {
          tmi_at = *tape.tmi_at;
          tmi_bt = *tape.tmi_bt;
        } else {
          auto ab = TriMulV2RebuildAB(
              {tmi_ln, pair_mask_arg, tmi_w_pg4, tmi_b_pg4},
              /*incoming=*/true, /*has_b_pg4=*/true);
          tmi_at = ab[0];
          tmi_bt = ab[1];
        }
        tmi_yt = *tape.tmi_yt;
        tmi_st = *tape.tmi_ln_stats;
        tmi_yln = RunTransposeYtToYln(
            T, N, tmi_yt, tmi_st, f32_slab,
            static_cast<uint64_t>(b_f32 + kEvoF32Off.tm_in_c_ln_s),
            static_cast<uint64_t>(b_f32 + kEvoF32Off.tm_in_c_ln_o), batched);
      } else {
        auto tm_fwd = TriMulV2Forward(
            {tmi_ln, pair_mask_arg, tmi_w_pg4, tmi_b_pg4, tmi_c_s, tmi_c_o},
            /*incoming=*/true, /*has_b_pg4=*/true, /*has_ln_offset=*/true, eps,
            /*nosave=*/false);
        tmi_yln = tm_fwd[0];
        tmi_at = tm_fwd[1];
        tmi_bt = tm_fwd[2];
        tmi_yt = tm_fwd[3];
        tmi_st = tm_fwd[4];
      }

      mx::array tmi_ln_2d = mx::reshape(tmi_ln, {T * M, kEvoTrunkCz});
      mx::array tmi_out_pre = mx::reshape(
          mx::matmul(mx::reshape(tmi_yln, {T * M, kEvoTrunkCz}), tmi_w_o),
          p_shape);
      mx::array tmi_gate_pre =
          mx::reshape(mx::matmul(tmi_ln_2d, tmi_w_go), p_shape);

      auto post1 = RunPairPostOpBwd(
          /*mode=*/1, T, N, false, eff_dr, eps, pair_after_tmi, dp,
          d_tas_ln, tmi_out_pre, tmi_gate_pre, d_tas_bias, dummy_bf16, bf16_slab,
          f32_slab, pair_rng_or_mask, use_drop_masks,
          static_cast<uint64_t>(b_f32 + kEvoF32Off.tm_in_b_o),
          static_cast<uint64_t>(b_f32 + kEvoF32Off.tm_in_b_go),
          static_cast<uint64_t>(b_f32 + kEvoF32Off.ta_start_ln_s),
          static_cast<uint64_t>(b_bf16 + kEvoBf16Off.ta_start_feat_2d_w),
          static_cast<uint64_t>(kEvoSlotTmIn), rng_t_stride, batched);
      dp = post1[0];
      mx::array d_tmi_out_pre = post1[1];
      mx::array d_tmi_gate_pre = post1[2];

      mx::array d_tmi_yln = mx::reshape(
          mx::matmul(mx::reshape(d_tmi_out_pre, {T * M, kEvoTrunkCz}),
                     mx::transpose(tmi_w_o)),
          p_shape);
      mx::array d_tmi_from_tm = TriMulV2Backward(
          {d_tmi_yln, tmi_ln, pair_mask_arg, tmi_w_pg4, tmi_b_pg4, tmi_at, tmi_bt,
           tmi_yt, tmi_c_s, tmi_st},
          /*incoming=*/true, /*has_b_pg4=*/true, eps)[0];
      mx::array d_tmi_from_gate = mx::reshape(
          mx::matmul(mx::reshape(d_tmi_gate_pre, {T * M, kEvoTrunkCz}),
                     mx::transpose(tmi_w_go)),
          p_shape);
      d_tmi_ln = mx::add(d_tmi_from_tm, d_tmi_from_gate);
    }
  }

  // -------------------------------------------------------------------------
  // Sublayer 5: TriangleMultiplicationOutgoing + PairPostOpBwd(mode=0)
  // -------------------------------------------------------------------------
  {
    mx::array tmo_w_pg4 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.tm_out_w_pg4,
                                    {kEvoTrunkCz, 4 * kEvoTrunkCz});
    mx::array tmo_b_pg4 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.tm_out_b_pg4,
                                    {4 * kEvoTrunkCz});
    mx::array tmo_w_o = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.tm_out_w_o,
                                  {kEvoTrunkCz, kEvoTrunkCz});
    mx::array tmo_w_go = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.tm_out_w_go,
                                   {kEvoTrunkCz, kEvoTrunkCz});
    mx::array tmo_c_s = SliceF32(f32_slab, b_f32, kEvoF32Off.tm_out_c_ln_s,
                                 {kEvoTrunkCz});
    mx::array tmo_c_o = SliceF32(f32_slab, b_f32, kEvoF32Off.tm_out_c_ln_o,
                                 {kEvoTrunkCz});
    mx::array tmo_in_s = AlignOffset0(
        SliceF32(f32_slab, b_f32, kEvoF32Off.tm_out_in_ln_s, {kEvoTrunkCz}),
        16);

    mx::array tmo_ln =
        tape.tmo_ln_in.has_value()
            ? mx::reshape(AsContigBf16(*tape.tmo_ln_in), p_shape)
            : (replayed_tmo_ln.has_value()
                   ? *replayed_tmo_ln
                   : HaikuLayerNormForward(
                         {pair_after_opm, tmo_in_s,
                          SliceF32(f32_slab, b_f32, kEvoF32Off.tm_out_in_ln_o,
                                   {kEvoTrunkCz}),
                          eps_arr})[0]);

    const bool has_tmo_yt = tape.tmo_yt.has_value();
    const bool has_tmo_st = tape.tmo_ln_stats.has_value();
    const bool have_tmo_yt = has_tmo_yt && has_tmo_st;
    const bool can_tmo_zero_stats_dyt =
        use_tm_out_post && use_m8_fuse_dyt && has_tmo_yt && !has_tmo_st &&
        (kEvoTrunkCz == 128);
    const bool can_tmo_recomp_dyt =
        use_tm_out_post && use_m8_fuse_dyt && UseFuseYtFwd() && !has_tmo_yt &&
        (kEvoTrunkCz == 128);
    const bool have_tmo_tm =
        tape.tmo_at.has_value() && tape.tmo_bt.has_value() &&
        (have_tmo_yt || can_tmo_zero_stats_dyt);
    mx::array tmo_yln = dummy_bf16;
    mx::array tmo_at = dummy_bf16;
    mx::array tmo_bt = dummy_bf16;
    mx::array tmo_yt = dummy_bf16;
    mx::array tmo_st = dummy_bf16;
    mx::array d_tmo_ln = dp;
    if (use_tm_out_post) {
      bool use_tmo_dyt_path = can_tmo_zero_stats_dyt;
      if (have_tmo_tm) {
        tmo_at = *tape.tmo_at;
        tmo_bt = *tape.tmo_bt;
        tmo_yt = *tape.tmo_yt;
        if (has_tmo_st) tmo_st = *tape.tmo_ln_stats;
      } else if (have_tmo_yt || can_tmo_zero_stats_dyt) {
        // T2.5_YT: rebuild (At, Bt) cheaply without cubic GEMM.
        auto ab = TriMulV2RebuildAB(
            {tmo_ln, pair_mask_arg, tmo_w_pg4, tmo_b_pg4},
            /*incoming=*/false, /*has_b_pg4=*/true);
        tmo_at = ab[0];
        tmo_bt = ab[1];
        tmo_yt = *tape.tmo_yt;
        if (has_tmo_st) tmo_st = *tape.tmo_ln_stats;
      } else if (can_tmo_recomp_dyt) {
        auto tm_fwd = TriMulV2ForwardV3ZeroStats(
            {tmo_ln, pair_mask_arg, tmo_w_pg4, tmo_b_pg4, tmo_c_s, tmo_c_o},
            /*incoming=*/false, /*has_b_pg4=*/true, /*has_ln_offset=*/true, eps,
            /*nosave=*/false);
        tmo_yln = tm_fwd[0];
        tmo_at = tm_fwd[1];
        tmo_bt = tm_fwd[2];
        tmo_yt = tm_fwd[3];
        if (tm_fwd[4].size() > 0) {
          tmo_st = tm_fwd[4];
          use_tmo_dyt_path = false;
        } else {
          use_tmo_dyt_path = true;
        }
      } else {
        auto tm_fwd = TriMulV2Forward(
            {tmo_ln, pair_mask_arg, tmo_w_pg4, tmo_b_pg4, tmo_c_s, tmo_c_o},
            /*incoming=*/false, /*has_b_pg4=*/true, /*has_ln_offset=*/true, eps,
            /*nosave=*/false);
        tmo_yln = tm_fwd[0];
        tmo_at = tm_fwd[1];
        tmo_bt = tm_fwd[2];
        tmo_yt = tm_fwd[3];
        tmo_st = tm_fwd[4];
      }
      mx::array tmo_b_o =
          SliceF32(f32_slab, b_f32, kEvoF32Off.tm_out_b_o, {kEvoTrunkCz});
      mx::array tmo_b_go =
          SliceF32(f32_slab, b_f32, kEvoF32Off.tm_out_b_go, {kEvoTrunkCz});
      mx::array tmi_in_s =
          SliceF32(f32_slab, b_f32, kEvoF32Off.tm_in_in_ln_s, {kEvoTrunkCz});
      mx::array tmi_in_o =
          SliceF32(f32_slab, b_f32, kEvoF32Off.tm_in_in_ln_o, {kEvoTrunkCz});
      const bool do_pair_drop = (eff_dr > 0.0f && eff_dr < 1.0f);
      mx::array mask_or_rng =
          !do_pair_drop
              ? empty_bf16
              : (use_drop_masks
                     ? SlicePairDropMaskSite(pair_rng_or_mask, T, N, 0)
                     : SliceRngKeySite(rng_keys, batched_rng, T,
                                       static_cast<int>(kEvoSlotTmOut)));
      if (use_tmo_dyt_path) {
        std::vector<mx::array> op_ins = {
            dp, d_tmi_ln, empty_bf16, pair_after_opm, tmo_yt, tmo_ln, tmo_w_o,
            tmo_b_o, tmo_w_go, tmo_b_go, tmi_in_s, tmi_in_o, empty_bf16,
            mask_or_rng, tmo_c_s, tmo_c_o};
        auto op_res = RunTriMulV2OutPostBackwardFusedDYt(
            op_ins, /*incoming=*/false, /*use_precomputed_mask=*/use_drop_masks,
            eff_dr, eps);
        dp = op_res.d_pair_in;
        // Fused d_from_gate addition inside RunTriMulV2BackwardV3FusedAdd;
        // never add d_tm_ln_from_gate a second time!
        d_tmo_ln = RunTriMulV2BackwardV3FusedAdd(
            {op_res.d_yt, tmo_ln, pair_mask_arg, tmo_w_pg4, tmo_b_pg4, tmo_at,
             tmo_bt, empty_bf16, empty_f32, empty_f32},
            op_res.d_tm_ln_from_gate, /*incoming=*/false, /*has_b_pg4=*/true,
            eps, /*input_is_dyt=*/true);
      } else {
        std::vector<mx::array> op_ins = {
            dp, d_tmi_ln, empty_bf16, pair_after_opm,
            have_tmo_yt ? tmo_yt : tmo_yln, tmo_ln, tmo_w_o, tmo_b_o, tmo_w_go,
            tmo_b_go, tmi_in_s, tmi_in_o, empty_bf16, mask_or_rng};
        if (have_tmo_yt) {
          op_ins.push_back(tmo_c_s);
          op_ins.push_back(tmo_c_o);
          op_ins.push_back(tmo_st);
        }
        auto op_out = TriMulV2OutPostBackward(
            op_ins, /*incoming=*/false, /*fuse_yt_transpose=*/have_tmo_yt,
            /*use_precomputed_mask=*/use_drop_masks, eff_dr, eps);
        dp = op_out[0];
        mx::array d_tmo_yln = op_out[1];
        if (d_tmo_yln.shape() != p_shape && d_tmo_yln.ndim() == 3 &&
            d_tmo_yln.shape(0) == T * kEvoTrunkCz) {
          d_tmo_yln = mx::reshape(
              mx::transpose(
                  mx::reshape(d_tmo_yln, {T, kEvoTrunkCz, N, N}), {0, 2, 3, 1}),
              p_shape);
        }
        mx::array d_tmo_from_gate = op_out[2];
        mx::array d_tmo_from_tm = TriMulV2Backward(
            {d_tmo_yln, tmo_ln, pair_mask_arg, tmo_w_pg4, tmo_b_pg4, tmo_at,
             tmo_bt, tmo_yt, tmo_c_s, tmo_st},
            /*incoming=*/false, /*has_b_pg4=*/true, eps)[0];
        d_tmo_ln = mx::add(d_tmo_from_tm, d_tmo_from_gate);
      }
    } else {
      if (have_tmo_tm || have_tmo_yt) {
        if (have_tmo_tm) {
          tmo_at = *tape.tmo_at;
          tmo_bt = *tape.tmo_bt;
        } else {
          auto ab = TriMulV2RebuildAB(
              {tmo_ln, pair_mask_arg, tmo_w_pg4, tmo_b_pg4},
              /*incoming=*/false, /*has_b_pg4=*/true);
          tmo_at = ab[0];
          tmo_bt = ab[1];
        }
        tmo_yt = *tape.tmo_yt;
        tmo_st = *tape.tmo_ln_stats;
        tmo_yln = RunTransposeYtToYln(
            T, N, tmo_yt, tmo_st, f32_slab,
            static_cast<uint64_t>(b_f32 + kEvoF32Off.tm_out_c_ln_s),
            static_cast<uint64_t>(b_f32 + kEvoF32Off.tm_out_c_ln_o), batched);
      } else {
        auto tm_fwd = TriMulV2Forward(
            {tmo_ln, pair_mask_arg, tmo_w_pg4, tmo_b_pg4, tmo_c_s, tmo_c_o},
            /*incoming=*/false, /*has_b_pg4=*/true, /*has_ln_offset=*/true, eps,
            /*nosave=*/false);
        tmo_yln = tm_fwd[0];
        tmo_at = tm_fwd[1];
        tmo_bt = tm_fwd[2];
        tmo_yt = tm_fwd[3];
        tmo_st = tm_fwd[4];
      }

      mx::array tmo_ln_2d = mx::reshape(tmo_ln, {T * M, kEvoTrunkCz});
      mx::array tmo_out_pre = mx::reshape(
          mx::matmul(mx::reshape(tmo_yln, {T * M, kEvoTrunkCz}), tmo_w_o),
          p_shape);
      mx::array tmo_gate_pre =
          mx::reshape(mx::matmul(tmo_ln_2d, tmo_w_go), p_shape);

      auto post0 = RunPairPostOpBwd(
          /*mode=*/0, T, N, false, eff_dr, eps, pair_after_tmo, dp,
          d_tmi_ln, tmo_out_pre, tmo_gate_pre, dummy_bf16, dummy_bf16, bf16_slab,
          f32_slab, pair_rng_or_mask, use_drop_masks,
          static_cast<uint64_t>(b_f32 + kEvoF32Off.tm_out_b_o),
          static_cast<uint64_t>(b_f32 + kEvoF32Off.tm_out_b_go),
          static_cast<uint64_t>(b_f32 + kEvoF32Off.tm_in_in_ln_s), 0ULL,
          static_cast<uint64_t>(kEvoSlotTmOut), rng_t_stride, batched);
      dp = post0[0];
      mx::array d_tmo_out_pre = post0[1];
      mx::array d_tmo_gate_pre = post0[2];

      mx::array d_tmo_yln = mx::reshape(
          mx::matmul(mx::reshape(d_tmo_out_pre, {T * M, kEvoTrunkCz}),
                     mx::transpose(tmo_w_o)),
          p_shape);
      mx::array d_tmo_from_tm = TriMulV2Backward(
          {d_tmo_yln, tmo_ln, pair_mask_arg, tmo_w_pg4, tmo_b_pg4, tmo_at, tmo_bt,
           tmo_yt, tmo_c_s, tmo_st},
          /*incoming=*/false, /*has_b_pg4=*/true, eps)[0];
      mx::array d_tmo_from_gate = mx::reshape(
          mx::matmul(mx::reshape(d_tmo_gate_pre, {T * M, kEvoTrunkCz}),
                     mx::transpose(tmo_w_go)),
          p_shape);
      d_tmo_ln = mx::add(d_tmo_from_tm, d_tmo_from_gate);
    }

    dp = FusedResLnBackward(
        {AlignOffset0(dp, 8), AlignOffset0(d_tmo_ln, 8), pair_after_opm,
         tmo_in_s, eps_arr},
        eps)[0];
  }

  d_pair = dp;
  // In opm_first=true, RunEvoBlockMsaOpmBackward produces and joins
  // d_msa_row_bias directly inside OpmPostLnProj8Bwd; in opm_first=false,
  // it joins d_msa_row_bias into d_pair_in directly. Emit a lazy zero shape
  // placeholder so callers inspecting d_msa_row_bias_out always get a valid
  // array without paying DRAM traffic.
  mx::Shape bias_shape = batched
                             ? mx::Shape{T, kEvoTrunkHmsa, N, N}
                             : mx::Shape{kEvoTrunkHmsa, N, N};
  d_msa_row_bias_out = mx::zeros(bias_shape, mx::bfloat16);
}

std::vector<mx::array> EvoTrunkGradBackward(const std::vector<mx::array>& xs,
                                            int64_t num_blocks,
                                            bool pair_only,
                                            bool opm_first,
                                            float dropout_rate_msa,
                                            float dropout_rate_pair,
                                            float eps) {
  if (xs.size() != 9) {
    throw std::invalid_argument("EvoTrunkGradBackward: expected 9 inputs");
  }
  const mx::Dtype orig_msa_dt = xs[0].dtype();
  const mx::Dtype orig_pair_dt = xs[1].dtype();
  mx::array d_msa = AsContigBf16(xs[0]);
  mx::array d_pair = AsContigBf16(xs[1]);

  if ((d_msa.ndim() != 3 && d_msa.ndim() != 4) ||
      d_pair.ndim() != d_msa.ndim()) {
    throw std::invalid_argument(
        "EvoTrunkGradBackward: invalid d_msa/d_pair rank");
  }
  const bool batched = (d_msa.ndim() == 4);
  const int64_t T = batched ? d_msa.shape(0) : 1;
  const int64_t S = batched ? d_msa.shape(1) : d_msa.shape(0);
  int64_t N = batched ? d_msa.shape(2) : d_msa.shape(1);
  if (d_msa.shape(d_msa.ndim() - 1) != kEvoTrunkCm ||
      d_pair.shape(batched ? 1 : 0) != N ||
      d_pair.shape(batched ? 2 : 1) != N ||
      d_pair.shape(d_pair.ndim() - 1) != kEvoTrunkCz) {
    throw std::invalid_argument(
        "EvoTrunkGradBackward: expected AF2-Multimer dims c_m=256, c_z=128");
  }
  if (batched && d_pair.shape(0) != T) {
    throw std::invalid_argument("EvoTrunkGradBackward: T mismatch");
  }

  // Read dynamic device scalar use_dropout_u8 and tape_token_u64x2 once.
  if (xs[7].size() != 1) {
    throw std::invalid_argument(
        "EvoTrunkGradBackward: use_dropout_u8 must have 1 element");
  }
  if (xs[8].size() != 2) {
    throw std::invalid_argument(
        "EvoTrunkGradBackward: tape_token_u64x2 must have 2 elements");
  }
  mx::array ud_arr = (xs[7].dtype() == mx::uint8)
                         ? mx::contiguous(xs[7])
                         : mx::contiguous(mx::astype(xs[7], mx::uint8));
  mx::array tok_arr = (xs[8].dtype() == mx::uint64)
                          ? mx::contiguous(xs[8])
                          : mx::contiguous(mx::astype(xs[8], mx::uint64));
  mx::eval({ud_arr, tok_arr});
  const bool use_dropout = (ud_arr.data<uint8_t>()[0] != 0);
  const uint64_t tape_id = tok_arr.data<uint64_t>()[0];
  const uint64_t epoch = tok_arr.data<uint64_t>()[1];

  auto tape_entry = GlobalEvoTrunkTapeStore().Acquire(tape_id, epoch);
  struct TapeReleaseGuard {
    std::shared_ptr<EvoTrunkTapeEntry> entry;
    uint64_t id;
    uint64_t ep;
    ~TapeReleaseGuard() {
      if (entry && entry->consume_once) {
        GlobalEvoTrunkTapeStore().Release(id, ep);
      }
    }
  } release_guard{tape_entry, tape_id, epoch};

  if (num_blocks == 0 || T == 0 || N == 0 || (!pair_only && S == 0)) {
    return {FreshCopySameDtype(xs[0]), FreshCopySameDtype(xs[1])};
  }
  if (num_blocks != static_cast<int64_t>(tape_entry->num_blocks) ||
      static_cast<int64_t>(tape_entry->blocks.size()) < num_blocks) {
    throw std::invalid_argument(
        "EvoTrunkGradBackward: num_blocks mismatch against tape entry");
  }
  if (tape_entry->pair_only != pair_only ||
      tape_entry->opm_first != opm_first) {
    throw std::invalid_argument(
        "EvoTrunkGradBackward: pair_only/opm_first mismatch against tape");
  }

  if (xs[4].dtype() != mx::bfloat16 || xs[5].dtype() != mx::float32 ||
      xs[6].dtype() != mx::uint32) {
    throw std::invalid_argument(
        "EvoTrunkGradBackward: slab/rng dtype mismatch");
  }
  d_msa = AlignOffset0(d_msa, 8);
  d_pair = AlignOffset0(d_pair, 8);
  // Keep masks in FP32 so nonbinary masks (e.g. 0.999f) never round to 1.0
  // when computing attention biases or OPM normalization.
  mx::array pair_mask_in = AlignOffset0(AsContigF32(xs[3]), 16);
  mx::array bf16_slab = AlignOffset0(Flatten1DContig(xs[4], mx::bfloat16), 16);
  mx::array f32_slab = AlignOffset0(Flatten1DContig(xs[5], mx::float32), 16);
  mx::array rng_keys = mx::contiguous(xs[6]);
  if (bf16_slab.size() < static_cast<size_t>(num_blocks * kEvoBf16Off.stride) ||
      f32_slab.size() < static_cast<size_t>(num_blocks * kEvoF32Off.stride)) {
    throw std::invalid_argument(
        "EvoTrunkGradBackward: weight slab too small");
  }
  const bool rng_batched =
      (batched && rng_keys.ndim() == 4 && rng_keys.shape(0) == T);
  const size_t min_rng =
      static_cast<size_t>(rng_batched ? T : 1) * static_cast<size_t>(num_blocks) * 20u;
  if (rng_keys.size() < min_rng) {
    throw std::invalid_argument("EvoTrunkGradBackward: rng_keys too small");
  }

  const int Ti = static_cast<int>(T);
  const int Si = static_cast<int>(S);
  const int N_full = static_cast<int>(N);
  const NRealCompactionPlan compact_plan = tape_entry->compact_plan;
  const std::optional<mx::array> orig_idx_opt = tape_entry->compact_orig_idx;
  const mx::array d_msa_full_ref = d_msa;
  const mx::array d_pair_full_ref = d_pair;
  mx::array msa_mask_arg = xs[2];
  if (compact_plan.active) {
    if (compact_plan.T != Ti || compact_plan.N_full != N_full) {
      throw std::invalid_argument(
          "EvoTrunkGradBackward: compact_plan shape mismatch against inputs");
    }
    if (pair_only) {
      mx::array dummy_msa_1 =
          batched ? mx::zeros({Ti, 1, N_full, static_cast<int>(kEvoTrunkCm)},
                              mx::bfloat16)
                  : mx::zeros({1, N_full, static_cast<int>(kEvoTrunkCm)},
                              mx::bfloat16);
      mx::array dummy_mm_1 =
          batched ? mx::zeros({1, 1, N_full}, mx::float32)
                  : mx::zeros({1, N_full}, mx::float32);
      auto gathered = GatherNRealInputs(
          {dummy_msa_1, d_pair, dummy_mm_1, pair_mask_in, xs[4], xs[5], xs[6],
           xs[7], xs[8]},
          compact_plan);
      d_pair = AlignOffset0(gathered[1], 8);
      pair_mask_in = AlignOffset0(AsContigF32(gathered[3]), 16);
    } else {
      auto gathered = GatherNRealInputs(
          {d_msa, d_pair, AsContigF32(xs[2]), pair_mask_in, xs[4], xs[5], xs[6],
           xs[7], xs[8]},
          compact_plan);
      d_msa = AlignOffset0(gathered[0], 8);
      d_pair = AlignOffset0(gathered[1], 8);
      msa_mask_arg = gathered[2];
      pair_mask_in = AlignOffset0(AsContigF32(gathered[3]), 16);
    }
    N = compact_plan.N_pad;
  }
  const int Ni = static_cast<int>(N);
  mx::array pair_mask_3d = mx::zeros({1, Ni, Ni}, mx::float32);
  const int pm_t = NormalizeMaskBatch(
      pair_mask_in, Ti, Ni, Ni, "EvoTrunkGradBackward(pair_mask)",
      &pair_mask_3d);

  const float eff_dr_msa = use_dropout ? dropout_rate_msa : 0.0f;
  const float eff_dr_pair = use_dropout ? dropout_rate_pair : 0.0f;
  const EvoTrunkBudgetPlan bwd_plan = PlanEvoTrunkBudgeted(
      static_cast<int>(num_blocks), Ti, Si, Ni, EvoTapeTier::kT0, pair_only,
      /*prune_t4_ln=*/false, opm_first);
  const uint64_t pressure_sync_bytes =
      ResolveDynamicPressureSyncBytes(bwd_plan);
  const int eval_every = ResolveBwdEvalEvery(N, bwd_plan);
  const bool use_indexed_drop = orig_idx_opt.has_value();
  const bool use_drop_masks =
      (eff_dr_pair > 0.0f && eff_dr_pair < 1.0f &&
       (use_indexed_drop || UseTrunkDropoutMasks()));

  // Precompute shared masks/biases once across all blocks (all in FP32).
  mx::array eps_arr = mx::reshape(mx::array(eps, mx::float32), {1});
  mx::array dummy_bf16 = mx::zeros({8}, mx::bfloat16);

  auto [safe_pair_row_bias, pair_row_valid] =
      BuildSafeMaskBias(pair_mask_3d, pm_t, Ni, Ni);
  auto [safe_pair_col_bias, pair_col_valid] = BuildSafeMaskBias(
      mx::swapaxes(pair_mask_3d, -1, -2), pm_t, Ni, Ni);

  int mm_t = 1;
  mx::array msa_mask_3d = mx::zeros({1, std::max(Si, 1), Ni}, mx::float32);
  mx::array opm_inv_norm = dummy_bf16;
  mx::array safe_msa_row_bias = dummy_bf16;
  mx::array msa_row_valid = dummy_bf16;
  mx::array msa_col_raw_bias = dummy_bf16;
  mx::array msa_mask_s2_sanitized = dummy_bf16;
  // Preserve original msa_mask dtype in pair_only for exact opm_denom rounding
  // on kT1 replay (evo_trunk_fwd.cc matches modules.py:1928).
  mx::array pair_mask_arg =
      batched ? pair_mask_3d : mx::reshape(pair_mask_3d, {Ni, Ni});

  if (!pair_only) {
    mx::array msa_mask_in = AlignOffset0(AsContigF32(msa_mask_arg), 16);
    mm_t = NormalizeMaskBatch(
        msa_mask_in, Ti, Si, Ni, "EvoTrunkGradBackward(msa_mask)",
        &msa_mask_3d);
    mx::array opm_norm =
        mx::matmul(mx::swapaxes(msa_mask_3d, -1, -2), msa_mask_3d);
    opm_inv_norm = mx::divide(
        mx::array(1.0f, mx::float32),
        mx::add(opm_norm, mx::array(1.0e-3f, mx::float32)));
    if (!batched && mm_t == 1) {
      opm_inv_norm = mx::reshape(opm_inv_norm, {Ni, Ni});
    }
    std::tie(safe_msa_row_bias, msa_row_valid) =
        BuildSafeMaskBias(msa_mask_3d, mm_t, Si, Ni);
    if (S > 2) {
      msa_col_raw_bias = mx::reshape(
          mx::astype(
              mx::multiply(mx::array(1.0e9f, mx::float32),
                           mx::subtract(mx::swapaxes(msa_mask_3d, -1, -2),
                                        mx::array(1.0f, mx::float32))),
              mx::bfloat16),
          {mm_t, Ni, 1, 1, Si});
    } else if (S == 2) {
      msa_mask_s2_sanitized =
          mx::greater(msa_mask_3d, mx::array(0.5f, mx::float32));
    }
    msa_mask_arg =
        batched ? msa_mask_3d : mx::reshape(msa_mask_3d, {Si, Ni});
  }

  const uint64_t s_mode =
      pair_only ? 3ULL : ((S == 1) ? 0ULL : (S == 2) ? 1ULL : 2ULL);
  const uint64_t n_bucket = (N < 160) ? 0ULL : (N <= 256) ? 1ULL : 2ULL;
  const uint64_t base_variant_key =
      s_mode |
      (static_cast<uint64_t>((N & 7) == 0 ? 1 : 0) << 2) |
      (static_cast<uint64_t>(((N * N) & 63) == 0 ? 1 : 0) << 3) |
      (static_cast<uint64_t>(pair_only ? 1 : 0) << 4) |
      (static_cast<uint64_t>(opm_first ? 1 : 0) << 5) |
      (static_cast<uint64_t>(batched ? 1 : 0) << 6) |
      (static_cast<uint64_t>(eff_dr_msa > 0.0f ? 1 : 0) << 7) |
      (static_cast<uint64_t>(eff_dr_pair > 0.0f ? 1 : 0) << 8) |
      (static_cast<uint64_t>(Metal4NaxAvailable() ? 1 : 0) << 9) |
      (n_bucket << 10);

  std::vector<mx::array> pending;
  for (int64_t b = num_blocks - 1; b >= 0; --b) {
    const int64_t step = (num_blocks - 1) - b;
    const EvoTrunkBlockTape& stored =
        tape_entry->blocks[static_cast<size_t>(b)];
    if (stored.tier == EvoTapeTier::kT0) {
      throw std::runtime_error(
          "EvoTrunkGradBackward: kT0 tape is forward-only");
    }

    EvoTrunkBlockContext ctx{};
    ctx.block_idx = b;
    ctx.T = T;
    ctx.S = S;
    ctx.N = N;
    ctx.batched = batched;
    ctx.pair_only = pair_only;
    ctx.opm_first = opm_first;
    ctx.use_dropout = use_dropout;
    ctx.eff_dr_msa = eff_dr_msa;
    ctx.eff_dr_pair = eff_dr_pair;
    ctx.eps = eps;
    ctx.bf16_block_base = b * kEvoBf16Off.stride;
    ctx.f32_block_base = b * kEvoF32Off.stride;
    ctx.bf16_slab = bf16_slab;
    ctx.f32_slab = f32_slab;
    if (rng_batched) {
      ctx.rng_b = mx::slice(
          rng_keys, {0, static_cast<mx::ShapeElem>(b), 0, 0},
          {static_cast<mx::ShapeElem>(T), static_cast<mx::ShapeElem>(b + 1), 10,
           2});
      ctx.rng_b = mx::reshape(*ctx.rng_b, {Ti, 10, 2});
    } else {
      mx::array r_flat = mx::reshape(rng_keys, {static_cast<mx::ShapeElem>(rng_keys.size())});
      ctx.rng_b = mx::reshape(
          mx::slice(r_flat, {static_cast<mx::ShapeElem>(b * 20)},
                    {static_cast<mx::ShapeElem>((b + 1) * 20)}),
          {10, 2});
    }
    ctx.eps_arr = eps_arr;
    ctx.safe_pair_row_bias = safe_pair_row_bias;
    ctx.pair_row_valid = pair_row_valid;
    ctx.safe_pair_col_bias = safe_pair_col_bias;
    ctx.pair_col_valid = pair_col_valid;
    ctx.orig_idx = orig_idx_opt;
    if (!pair_only) {
      ctx.opm_inv_norm = opm_inv_norm;
      ctx.safe_msa_row_bias = safe_msa_row_bias;
      ctx.msa_row_valid = msa_row_valid;
      ctx.msa_col_raw_bias = msa_col_raw_bias;
      ctx.msa_mask_s2_sanitized = msa_mask_s2_sanitized;
    }

    EvoTrunkBlockTape replay_tape;
    const EvoTrunkBlockTape* cur_tape = &stored;
    EvoTapeTier effective_replay_tier = stored.tier;
    if (stored.tier == EvoTapeTier::kT1) {
      if (!stored.pair_in.has_value() ||
          (!pair_only && !stored.msa_in.has_value())) {
        throw std::invalid_argument(
            "EvoTrunkGradBackward: kT1 block missing msa_in/pair_in");
      }
      // Match M3-1 RunEvoBlockForward's exact unbatched/batched mask and
      // safe-bias shapes (avoiding [1, B, 1, 1, N] row-0 broadcast on !batched).
      EvoTrunkBlockContext replay_ctx = ctx;
      replay_ctx.safe_pair_row_bias =
          batched ? safe_pair_row_bias
                  : mx::reshape(safe_pair_row_bias, {Ni, 1, 1, Ni});
      replay_ctx.pair_row_valid =
          batched ? pair_row_valid : mx::reshape(pair_row_valid, {Ni});
      replay_ctx.safe_pair_col_bias =
          batched ? safe_pair_col_bias
                  : mx::reshape(safe_pair_col_bias, {Ni, 1, 1, Ni});
      replay_ctx.pair_col_valid =
          batched ? pair_col_valid : mx::reshape(pair_col_valid, {Ni});
      if (!pair_only) {
        replay_ctx.opm_inv_norm =
            batched ? opm_inv_norm : mx::reshape(opm_inv_norm, {Ni, Ni});
        replay_ctx.safe_msa_row_bias =
            batched ? safe_msa_row_bias
                    : mx::reshape(safe_msa_row_bias, {Si, 1, 1, Ni});
        replay_ctx.msa_row_valid =
            batched ? msa_row_valid : mx::reshape(msa_row_valid, {Si});
        if (S > 2) {
          replay_ctx.msa_col_raw_bias =
              batched ? msa_col_raw_bias
                      : mx::reshape(msa_col_raw_bias, {Ni, 1, 1, Si});
        } else {
          replay_ctx.msa_col_raw_bias.reset();
        }
        if (S == 2) {
          replay_ctx.msa_mask_s2_sanitized =
              batched ? msa_mask_s2_sanitized
                      : mx::reshape(msa_mask_s2_sanitized, {Si, Ni});
        } else {
          replay_ctx.msa_mask_s2_sanitized.reset();
        }
      }
      mx::array msa_tmp =
          pair_only ? mx::zeros({1}, mx::bfloat16) : *stored.msa_in;
      mx::array pair_tmp = *stored.pair_in;
      // Align kT1 replay TriAttn forward route with UseTrunkKvOnly(kT1, Ni):
      // kT4 forces QkvgForward even when forward used KvOnlyCoopFwd; kT3Tm
      // replays KvOnlyCoopFwd (saving ta_*_out/lse) whenever forward did.
      const char* kv_s = std::getenv("METALJAX_TRUNK_KV_ONLY");
      const char* coop_s = std::getenv("METALJAX_M8_TRUNK_KVONLY_COOP");
      const bool replay_kv_only =
          (!kv_s || std::strcmp(kv_s, "0") != 0) &&
          FlashTriAttnKvOnlyAvailable() &&
          (!coop_s || std::strcmp(coop_s, "0") != 0) &&
          M8TriAttnV2Available() && (Ni >= 160);
      effective_replay_tier =
          replay_kv_only ? EvoTapeTier::kT3Tm : EvoTapeTier::kT4;
      replay_tape.keep_full_pair_tape = true;
      RunEvoBlockForward(replay_ctx, msa_tmp, pair_tmp, msa_mask_arg,
                         pair_mask_arg, effective_replay_tier, &replay_tape);
      cur_tape = &replay_tape;
    }

    const bool replayed_tm_flag =
        (!cur_tape->pair_after_tmo.has_value() ||
         !cur_tape->pair_after_tmi.has_value());
    const bool replayed_ta_flag =
        (!cur_tape->pair_after_tas.has_value() ||
         !cur_tape->pair_after_tae.has_value());
    const bool m_align32 =
        ((static_cast<uint64_t>(Ti) * static_cast<uint64_t>(Ni) *
          static_cast<uint64_t>(Ni)) %
         32ULL) == 0ULL;
    const uint64_t tm_regime = (Ni < 256) ? 0ULL : ((Ni < 704) ? 1ULL : 2ULL);

    mx::array d_msa_row_bias = dummy_bf16;
    RunEvoBlockPairBackward(ctx, *cur_tape, pair_mask_arg, d_pair,
                            d_msa_row_bias);
    if (!pair_only) {
      RunEvoBlockMsaOpmBackward(ctx, *cur_tape, msa_mask_arg, d_msa_row_bias,
                                d_msa, d_pair);
    }

    const BwdVariantKey variant_key{
        base_variant_key |
            (static_cast<uint64_t>(stored.tier) << 12) |
            (static_cast<uint64_t>(use_drop_masks ? 1 : 0) << 15) |
            (static_cast<uint64_t>(UseTriAttnOutPost() ? 1 : 0) << 16) |
            (static_cast<uint64_t>(UseTriMulOutPost() ? 1 : 0) << 17) |
            (static_cast<uint64_t>(UseTrunkQkvFgBwd(Ti, Ni) ? 1 : 0) << 18) |
            (static_cast<uint64_t>(UseM8FuseDYt() ? 1 : 0) << 19) |
            (static_cast<uint64_t>(UseM8TriAttnPrep() ? 1 : 0) << 20) |
            (static_cast<uint64_t>(effective_replay_tier) << 21) |
            (static_cast<uint64_t>((Ni & 31) == 0 ? 1 : 0) << 24) |
            (tm_regime << 25) |
            (static_cast<uint64_t>(m_align32 ? 1 : 0) << 27) |
            (static_cast<uint64_t>(M10SlimTapeEnvEnabled() ? 1 : 0) << 28) |
            (static_cast<uint64_t>(replayed_tm_flag ? 1 : 0) << 29) |
            (static_cast<uint64_t>(replayed_ta_flag ? 1 : 0) << 30),
        EncodeBwdShapeSelectors(Ti, Ni)};

    // Release replay intermediates and LIFO-release block b's tape buffers.
    replay_tape.Clear();
    GlobalEvoTrunkTapeStore().ReleaseBlock(tape_entry, static_cast<int>(b));

    std::vector<mx::array> cur_roots =
        pair_only ? std::vector<mx::array>{d_pair}
                  : std::vector<mx::array>{d_msa, d_pair};

    // M2-3/M8-1 async pacing: synchronous proof for unseen variants, keep=1
    // depth otherwise. At b == 0 settle previous pending work and submit the
    // final blocks via async_eval (do not synchronously drain to 0 in-flight
    // command buffers right before TemplatePairStack/ExtraMSA backward).
    if (!IsBwdVariantProven(variant_key)) {
      if (!pending.empty()) {
        mx::eval(pending);
        pending.clear();
      }
      mx::eval(cur_roots);
      MarkBwdVariantProven(variant_key);
    } else if (eval_every > 0 && (((step + 1) % eval_every == 0) || (b == 0))) {
      if (!pending.empty()) {
        mx::eval(pending);
        pending.clear();
      }
      if (IsGovernorUnderMemoryPressure(pressure_sync_bytes)) {
        mx::eval(cur_roots);
      } else {
        mx::async_eval(cur_roots);
        if (b > 0) pending = std::move(cur_roots);
      }
    }
  }

  if (!pending.empty()) {
    mx::eval(pending);
    pending.clear();
  }

  if (compact_plan.active) {
    if (pair_only) {
      d_pair = ScatterNRealOutputs({d_pair}, {d_pair_full_ref}, compact_plan)[0];
    } else {
      auto scattered = ScatterNRealOutputs(
          {d_msa, d_pair}, {d_msa_full_ref, d_pair_full_ref}, compact_plan);
      d_msa = scattered[0];
      d_pair = scattered[1];
    }
  }

  mx::array d_msa_out = pair_only
                            ? FreshCopySameDtype(xs[0])
                            : (orig_msa_dt == mx::bfloat16
                                   ? d_msa
                                   : mx::astype(d_msa, orig_msa_dt));
  mx::array d_pair_out = (orig_pair_dt == mx::bfloat16)
                             ? d_pair
                             : mx::astype(d_pair, orig_pair_dt);
  return {d_msa_out, d_pair_out};
}

}  // namespace metaljax

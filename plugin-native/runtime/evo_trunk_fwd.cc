#include "evo_trunk_metal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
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
#include "m9_hooks.h"
#include "m10_hooks.h"
#include "mlx/mlx.h"
#include "mlx_metal_encoder.h"
#include "pair_transition.h"
#include "program.h"
#include "tri_mul.h"

namespace metaljax {
namespace {

namespace mx = mlx::core;

thread_local std::vector<uint64_t> t_exec_scope_stack;

// ============================================================================
// Internal helpers shared by RunEvoBlockForward and EvoTrunkGradForward
// ============================================================================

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

inline mx::array EnsureZeroOffsetIfMisaligned(const mx::array& a,
                                               size_t align_bytes) {
  mx::array c = mx::contiguous(a);
  if ((static_cast<size_t>(c.offset()) & (align_bytes - 1)) != 0) {
    return fresh_copy(c);
  }
  return c;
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

bool ReadUseDropoutU8(const mx::array& flag, float dr_msa, float dr_pair) {
  if (dr_msa <= 0.0f && dr_pair <= 0.0f) return false;
  mx::array f = mx::contiguous(flag);
  f.eval();
  if (f.size() != 1) {
    throw std::invalid_argument(
        "EvoTrunkGradForward: use_dropout_u8 must have exactly 1 element");
  }
  if (f.dtype() == mx::bool_) return f.data<bool>()[0];
  if (f.dtype() == mx::uint8) return f.data<uint8_t>()[0] != 0;
  if (f.dtype() == mx::int8) return f.data<int8_t>()[0] != 0;
  mx::array u = mx::contiguous(mx::astype(f, mx::uint8));
  u.eval();
  return u.data<uint8_t>()[0] != 0;
}

struct GradVariantKey {
  uint64_t hi = 0;
  uint64_t lo = 0;
  bool operator==(const GradVariantKey& o) const noexcept {
    return hi == o.hi && lo == o.lo;
  }
};

struct GradVariantKeyHash {
  size_t operator()(const GradVariantKey& k) const noexcept {
    uint64_t h = k.hi ^ (k.lo + 0x9e3779b97f4a7c15ULL + (k.hi << 6) + (k.hi >> 2));
    return std::hash<uint64_t>{}(h);
  }
};

uint64_t EncodeGradShapeSelectors(int T, int N) {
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

// Per-variant synchronous first-run proof prevents async_eval event wedges if
// a previously unseen kernel variant ever fails to compile.
std::mutex g_grad_proven_mu;
std::unordered_set<GradVariantKey, GradVariantKeyHash> g_grad_proven_variants;

bool IsGradVariantProven(const GradVariantKey& key) {
  std::lock_guard<std::mutex> lock(g_grad_proven_mu);
  return g_grad_proven_variants.count(key) != 0;
}

void MarkGradVariantProven(const GradVariantKey& key) {
  std::lock_guard<std::mutex> lock(g_grad_proven_mu);
  g_grad_proven_variants.insert(key);
}

inline bool UseTrunkDropoutMasks() {
  const char* s = std::getenv("METALJAX_TRUNK_DROPOUT_MASKS");
  return (!s || std::strcmp(s, "0") != 0) && EvoTrunkM4DropoutAvailable();
}

inline bool UseM8TrunkKvOnlyCoop() {
  const char* s = std::getenv("METALJAX_M8_TRUNK_KVONLY_COOP");
  return (!s || std::strcmp(s, "0") != 0) && M8TriAttnV2Available();
}

inline bool UseTrunkKvOnly(EvoTapeTier save_tier, int N) {
  const char* s = std::getenv("METALJAX_TRUNK_KV_ONLY");
  if ((s && std::strcmp(s, "0") == 0) || !FlashTriAttnKvOnlyAvailable()) {
    return false;
  }
  if (UseM8TrunkKvOnlyCoop() &&
      EvoTapeTierRank(save_tier) <= EvoTapeTierRank(EvoTapeTier::kT3Tm) &&
      N >= 160) {
    return true;
  }
  return (save_tier == EvoTapeTier::kT0 && N >= 320);
}

inline bool UseM8ZeroStatsYt() {
  const char* s = std::getenv("METALJAX_M8_FUSE_DYT");
  return (!s || std::strcmp(s, "0") != 0) && M8TriMulPostV3Available();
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

inline bool UseM7MonomerEpilogueEnv() {
  const char* s = std::getenv("METALJAX_M7_MONOMER_EPILOGUE");
  return (!s || std::strcmp(s, "0") != 0) && M7MonomerEpilogueAvailable();
}

inline bool EnvDefaultOn(const char* name) {
  const char* s = std::getenv(name);
  return !s || std::strcmp(s, "0") != 0;
}

inline bool UseM11MsaOpmMaster() {
  return Metal4NaxAvailable() && EnvDefaultOn("METALJAX_M11_MSA_OPM");
}

inline bool UseM11OpmFwd() {
  return UseM11MsaOpmMaster() && EnvDefaultOn("METALJAX_M11_OPM_FWD");
}

inline int M11OpmRightEcTiles() {
  if (const char* s = std::getenv("METALJAX_M11_OPM_RIGHT_EC_TILES")) {
    int v = std::atoi(s);
    if (v == 1 || v == 2 || v == 4 || v == 8) return v;
  }
  return 4;
}

inline int M11OpmFwdBj(int T, int N) {
  if (const char* s = std::getenv("METALJAX_M11_OPM_FWD_BJ")) {
    int v = std::atoi(s);
    if (v >= 1 && v <= 64) return v;
  }
  return (T == 1 && N <= 256) ? 4 : 8;
}

std::optional<mx::array> MakeOrigIdxIfNonIdentity(
    const NRealCompactionPlan& plan) {
  if (!plan.active || static_cast<int>(plan.real_indices.size()) != plan.N_pad) {
    return std::nullopt;
  }
  bool identity = true;
  for (int i = 0; i < plan.N_pad; ++i) {
    if (plan.real_indices[static_cast<size_t>(i)] != i) {
      identity = false;
      break;
    }
  }
  if (identity) return std::nullopt;
  return mx::array(plan.real_indices.data(), mx::Shape{plan.N_pad}, mx::int32);
}

inline bool UseSlimTapeTa() {
  return M10SlimTapeEnvEnabled() && UseTriAttnOutPost();
}

inline bool UseSlimTapeTm(EvoTapeTier save_tier) {
  return UseSlimTapeTa() && UseTriMulOutPost() && UseFuseYtFwd() &&
         EvoTapeTierRank(save_tier) >= EvoTapeTierRank(EvoTapeTier::kT25Yt) &&
         EvoTapeTierRank(save_tier) < EvoTapeTierRank(EvoTapeTier::kT4);
}

uint64_t MakeGradVariantKey(int S, int N, bool batched, bool pair_only,
                            bool opm_first, EvoTapeTier tier, bool dr_msa,
                            bool dr_pair, bool use_nax_pt, bool mask_batched,
                            bool rng_batched, bool use_drop_masks,
                            bool use_kv_only, bool use_ta_out_post,
                            bool use_fuse_yt_fwd) {
  const uint64_t s_mode =
      pair_only ? 3ull : (S == 1 ? 0ull : (S == 2 ? 1ull : 2ull));
  const uint64_t tm_regime = (N < 256) ? 0ull : ((N < 704) ? 1ull : 2ull);
  uint64_t k = s_mode;
  k |= static_cast<uint64_t>((N & 7) == 0 ? 1 : 0) << 2;
  k |= static_cast<uint64_t>(((N * N) & 63) == 0 ? 1 : 0) << 3;
  k |= static_cast<uint64_t>(use_nax_pt ? 1 : 0) << 4;
  k |= static_cast<uint64_t>(dr_msa ? 1 : 0) << 5;
  k |= static_cast<uint64_t>(dr_pair ? 1 : 0) << 6;
  k |= static_cast<uint64_t>(batched ? 1 : 0) << 7;
  k |= static_cast<uint64_t>(pair_only ? 1 : 0) << 8;
  k |= static_cast<uint64_t>(opm_first ? 1 : 0) << 9;
  k |= static_cast<uint64_t>(static_cast<uint8_t>(tier)) << 10;
  k |= static_cast<uint64_t>(mask_batched ? 1 : 0) << 13;
  k |= static_cast<uint64_t>(rng_batched ? 1 : 0) << 14;
  k |= static_cast<uint64_t>(use_drop_masks ? 1 : 0) << 15;
  k |= static_cast<uint64_t>(use_kv_only ? 1 : 0) << 16;
  k |= static_cast<uint64_t>(use_ta_out_post ? 1 : 0) << 17;
  k |= static_cast<uint64_t>(use_fuse_yt_fwd ? 1 : 0) << 18;
  k |= static_cast<uint64_t>((N & 31) == 0 ? 1 : 0) << 24;
  k |= tm_regime << 25;
  k |= static_cast<uint64_t>(M10SlimTapeEnvEnabled() ? 1 : 0) << 27;
  return k;
}

// Builds safe additive attention bias [B, 1, 1, N] (or [Tm, B, 1, 1, N]) bf16
// and row_valid [B] (or [Tm, B]) bf16 matching _accel_metal.py.
std::pair<mx::array, mx::array> BuildSafeMaskBias(const mx::array& mask_f32,
                                                  int Tm, int B, int N,
                                                  bool batched) {
  mx::array m = batched ? mx::reshape(mask_f32, {Tm, B, N})
                        : mx::reshape(mask_f32, {B, N});
  mx::array valid = mx::greater(m, mx::array(0.5f, mx::float32));
  mx::array raw_bias = mx::multiply(
      mx::array(1.0e9f, mx::float32),
      mx::subtract(m, mx::array(1.0f, mx::float32)));
  mx::array has_valid = mx::any(valid, /*axis=*/-1, /*keepdims=*/true);
  mx::array col_idx = batched ? mx::reshape(mx::arange(N, mx::int32), {1, 1, N})
                              : mx::reshape(mx::arange(N, mx::int32), {1, N});
  mx::array fallback = mx::where(
      mx::equal(col_idx, mx::array(0, mx::int32)),
      mx::array(0.0f, mx::float32), mx::array(-1.0e9f, mx::float32));
  mx::array safe_bias = mx::where(has_valid, raw_bias, fallback);
  if (batched) {
    return {mx::reshape(mx::astype(safe_bias, mx::bfloat16), {Tm, B, 1, 1, N}),
            mx::reshape(mx::astype(has_valid, mx::bfloat16), {Tm, B})};
  }
  return {mx::reshape(mx::astype(safe_bias, mx::bfloat16), {B, 1, 1, N}),
          mx::reshape(mx::astype(has_valid, mx::bfloat16), {B})};
}

// ============================================================================
// Upgraded MSL kernels (v3): T-batching (tg_z = t), 8x8 tiled transpose
// launch in pair_post_m2 / m3, opm_first=False pair_ln_proj8 / opm_post_ln,
// and pair_only opm_bias_ln (exact modules.py:1911-1945 rounding).
// ============================================================================

const std::string kTrunkMslSrc = R"MSL(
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

// Bit-exact match to JAX 0.11.2 apply_dropout on BF16 (verified on all 65536
// BF16 patterns for rate=0.15 and rate=0.25):
//   keep = (uniform_f32 < keep_rate_f32)
//   out = keep * bf16(x) * (1.0f / float(bf16(keep_rate_f32))) -> bf16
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

kernel void trunk_copy_bytes(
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
// 1a. OpmPostLnProj8 (opm_first=True) / OpmPostLn (opm_first=False, skip bias):
//     opm_d = bf16((opm_raw + opm_b_out) * opm_inv_norm[t_m, i, j])
//     p     = bf16(pair_in + opm_d)
//     tm_out_ln = bf16(LN(p, tm_s, tm_o, eps))
//     if write_bias: msa_row_bias[t, h, i, j] = bf16(dot(bf16(LN(p, z_s, z_o, eps)), feat_2d_w[:, h]))
// ---------------------------------------------------------------------------
struct OpmPostParams {
  int32_t N;
  int32_t T;
  int32_t inv_norm_batched;
  int32_t write_bias;
  float eps;
  float opm_denom;
  uint64_t off_opm_b_out;    // f32 elems
  uint64_t off_zln_s;        // f32 elems
  uint64_t off_zln_o;        // f32 elems
  uint64_t off_tm_ln_s;      // f32 elems
  uint64_t off_tm_ln_o;      // f32 elems
  uint64_t off_feat_2d_w;    // bf16 elems ([128, 8])
};

inline void emit_proj8(
    float4 normed,
    const device bf16* bf16_slab,
    const device float* f32_slab,
    device bf16* msa_row_bias,
    uint64_t off_zln_s,
    uint64_t off_zln_o,
    uint64_t off_feat_2d_w,
    ulong t,
    ulong M,
    ulong row,
    uint col,
    uint lane) {
  const float4 z_s = *(const device float4*)(f32_slab + off_zln_s + col);
  const float4 z_o = *(const device float4*)(f32_slab + off_zln_o + col);
  const float4 zv = round_bf4(normed * z_s + z_o);

  const device bf16* wp = bf16_slab + off_feat_2d_w + ulong(col) * 8ul;
  const bf16x4 w0a = *(const device bf16x4*)(wp + 0);
  const bf16x4 w0b = *(const device bf16x4*)(wp + 4);
  const bf16x4 w1a = *(const device bf16x4*)(wp + 8);
  const bf16x4 w1b = *(const device bf16x4*)(wp + 12);
  const bf16x4 w2a = *(const device bf16x4*)(wp + 16);
  const bf16x4 w2b = *(const device bf16x4*)(wp + 20);
  const bf16x4 w3a = *(const device bf16x4*)(wp + 24);
  const bf16x4 w3b = *(const device bf16x4*)(wp + 28);

  float4 acc_lo = zv[0] * bf4_to_f4(w0a) + zv[1] * bf4_to_f4(w1a) +
                  zv[2] * bf4_to_f4(w2a) + zv[3] * bf4_to_f4(w3a);
  float4 acc_hi = zv[0] * bf4_to_f4(w0b) + zv[1] * bf4_to_f4(w1b) +
                  zv[2] * bf4_to_f4(w2b) + zv[3] * bf4_to_f4(w3b);
  acc_lo[0] = simd_sum(acc_lo[0]);
  acc_lo[1] = simd_sum(acc_lo[1]);
  acc_lo[2] = simd_sum(acc_lo[2]);
  acc_lo[3] = simd_sum(acc_lo[3]);
  acc_hi[0] = simd_sum(acc_hi[0]);
  acc_hi[1] = simd_sum(acc_hi[1]);
  acc_hi[2] = simd_sum(acc_hi[2]);
  acc_hi[3] = simd_sum(acc_hi[3]);
  if (lane < 8u) {
    float val = (lane < 4u) ? acc_lo[lane] : acc_hi[lane - 4u];
    msa_row_bias[(t * 8ul + ulong(lane)) * M + row] = bf16(val);
  }
}

kernel void trunk_opm_post_ln_proj8(
    const device bf16* pair_in       [[buffer(0)]],
    const device bf16* opm_raw       [[buffer(1)]],
    const device float* opm_inv_norm [[buffer(2)]],
    const device bf16* bf16_slab     [[buffer(3)]],
    const device float* f32_slab     [[buffer(4)]],
    device bf16* pair_out            [[buffer(5)]],
    device bf16* tm_out_ln           [[buffer(6)]],
    device bf16* msa_row_bias        [[buffer(7)]],
    constant OpmPostParams& p        [[buffer(8)]],
    uint3 tg_pos                     [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]) {
  const ulong N = ulong(p.N);
  const ulong M = N * N;
  const ulong row = ulong(tg_pos.x) * 8ul + ulong(sg_id);
  if (row >= M) return;
  const ulong t = ulong(tg_pos.z);

  const uint col = uint(lane) * 4u;
  const ulong off = (t * M + row) * 128ul + ulong(col);
  const ulong inv_off = (p.inv_norm_batched ? t : 0ul) * M + row;

  const float inv_n = opm_inv_norm[inv_off];
  const float4 b_out = *(const device float4*)(f32_slab + p.off_opm_b_out + col);
  const float4 o_raw = bf4_to_f4(*(const device bf16x4*)(opm_raw + off));
  const float4 opm_d = round_bf4((o_raw + b_out) * inv_n);
  const float4 p_in = bf4_to_f4(*(const device bf16x4*)(pair_in + off));
  const float4 pv = round_bf4(p_in + opm_d);
  *(device bf16x4*)(pair_out + off) = f4_to_bf4(pv);

  float sum = (pv[0] + pv[1]) + (pv[2] + pv[3]);
  float mean = simd_sum(sum) * (1.0f / 128.0f);
  float4 d = pv - mean;
  float sq = (d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3]);
  float rstd = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
  float4 normed = d * rstd;

  const float4 tm_s = *(const device float4*)(f32_slab + p.off_tm_ln_s + col);
  const float4 tm_o = *(const device float4*)(f32_slab + p.off_tm_ln_o + col);
  *(device bf16x4*)(tm_out_ln + off) = f4_to_bf4(normed * tm_s + tm_o);

  if (p.write_bias) {
    emit_proj8(normed, bf16_slab, f32_slab, msa_row_bias,
               p.off_zln_s, p.off_zln_o, p.off_feat_2d_w,
               t, M, row, col, lane);
  }
}

// ---------------------------------------------------------------------------
// 1b. PairLnProj8 (for opm_first=False: pre-OPM msa_row_bias from pair_in)
// ---------------------------------------------------------------------------
kernel void trunk_pair_ln_proj8(
    const device bf16* pair_in       [[buffer(0)]],
    const device bf16* bf16_slab     [[buffer(1)]],
    const device float* f32_slab     [[buffer(2)]],
    device bf16* msa_row_bias        [[buffer(3)]],
    constant OpmPostParams& p        [[buffer(4)]],
    uint3 tg_pos                     [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]) {
  const ulong N = ulong(p.N);
  const ulong M = N * N;
  const ulong row = ulong(tg_pos.x) * 8ul + ulong(sg_id);
  if (row >= M) return;
  const ulong t = ulong(tg_pos.z);

  const uint col = uint(lane) * 4u;
  const ulong off = (t * M + row) * 128ul + ulong(col);
  const float4 pv = bf4_to_f4(*(const device bf16x4*)(pair_in + off));

  float sum = (pv[0] + pv[1]) + (pv[2] + pv[3]);
  float mean = simd_sum(sum) * (1.0f / 128.0f);
  float4 d = pv - mean;
  float sq = (d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3]);
  float rstd = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
  emit_proj8(d * rstd, bf16_slab, f32_slab, msa_row_bias,
             p.off_zln_s, p.off_zln_o, p.off_feat_2d_w,
             t, M, row, col, lane);
}

// ---------------------------------------------------------------------------
// 1c. PairOnlyOpmBiasLn (ExtraMSA empty_extra_msa=True, modules.py:1928-1945):
//     opm_d = bf16(bf16(opm_b_out) / opm_denom)   (denom=bf16(1e-3) or f32(1e-3))
//     p     = bf16(pair_in + opm_d)
//     tm_out_ln = bf16(LN(p, tm_s, tm_o, eps))
// ---------------------------------------------------------------------------
kernel void trunk_pair_only_opm_bias_ln(
    const device bf16* pair_in   [[buffer(0)]],
    const device float* f32_slab [[buffer(1)]],
    device bf16* pair_out        [[buffer(2)]],
    device bf16* tm_out_ln       [[buffer(3)]],
    constant OpmPostParams& p    [[buffer(4)]],
    uint3 tg_pos                 [[threadgroup_position_in_grid]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]) {
  const ulong N = ulong(p.N);
  const ulong M = N * N;
  const ulong row = ulong(tg_pos.x) * 8ul + ulong(sg_id);
  if (row >= M) return;
  const ulong t = ulong(tg_pos.z);

  const uint col = uint(lane) * 4u;
  const ulong off = (t * M + row) * 128ul + ulong(col);

  const float4 b_out_bf = round_bf4(*(const device float4*)(f32_slab + p.off_opm_b_out + col));
  const float4 opm_d = round_bf4(b_out_bf / p.opm_denom);
  const float4 p_in = bf4_to_f4(*(const device bf16x4*)(pair_in + off));
  const float4 pv = round_bf4(p_in + opm_d);
  *(device bf16x4*)(pair_out + off) = f4_to_bf4(pv);

  float sum = (pv[0] + pv[1]) + (pv[2] + pv[3]);
  float mean = simd_sum(sum) * (1.0f / 128.0f);
  float4 d = pv - mean;
  float sq = (d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3]);
  float rstd = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
  const float4 tm_s = *(const device float4*)(f32_slab + p.off_tm_ln_s + col);
  const float4 tm_o = *(const device float4*)(f32_slab + p.off_tm_ln_o + col);
  *(device bf16x4*)(tm_out_ln + off) = f4_to_bf4((d * rstd) * tm_s + tm_o);
}

// ---------------------------------------------------------------------------
// 2. Unified Pair Post-Op + Residual + LayerNorm + Optional Bias Proj4
//    mode 0: gate + drop(bcast=2) + res + ln               (1D launch, tg_z=t)
//    mode 1: gate + drop(bcast=2) + res + ln + proj4       (1D launch, tg_z=t)
//    mode 2: row_valid*out + b_o + drop(bcast=2) + res + ln_T + proj4_T (8x8 tile, tg_z=t)
//    mode 3: T(row_valid*out_t) + b_o + drop(bcast=1) + res + ln        (8x8 tile, tg_z=t)
// ---------------------------------------------------------------------------
struct PairPostOpParams {
  int32_t N;
  int32_t T;
  int32_t mode;
  int32_t mask_batched;
  int32_t rng_batched;
  int32_t use_mask_u8;
  float drop_rate;
  float eps;
  uint64_t off_b_o;          // f32 elems
  uint64_t off_b_go;         // f32 elems (modes 0,1)
  uint64_t off_ln_s;         // f32 elems
  uint64_t off_ln_o;         // f32 elems
  uint64_t off_feat_2d_w;    // bf16 elems ([128, 4], modes 1,2)
  uint64_t rng_key_pair_idx; // slot index inside per-block [10, 2]
};

inline void emit_pair_post_m01(
    const device bf16* pair_in,
    const device bf16* out_pre,
    const device bf16* gate_pre,
    const device bf16* bf16_slab,
    const device float* f32_slab,
    const device uint* rng_keys,
    device bf16* pair_out,
    device bf16* ln_out,
    device bf16* bias_out,
    constant PairPostOpParams& p,
    int mode,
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
  const uint col = uint(lane) * 4u;
  const ulong off = (t * M + row) * 128ul + ulong(col);

  const float4 b_o = *(const device float4*)(f32_slab + p.off_b_o + col);
  const float4 b_go = *(const device float4*)(f32_slab + p.off_b_go + col);
  float4 o = bf4_to_f4(*(const device bf16x4*)(out_pre + off)) + b_o;
  float4 g = bf4_to_f4(*(const device bf16x4*)(gate_pre + off)) + b_go;
  float4 x = round_bf4(o * sigmoid_f4(g));

  if (p.drop_rate >= 1.0f) {
    x = float4(0.0f);
  } else if (p.drop_rate > 0.0f) {
    const float keep_rate = 1.0f - p.drop_rate;
    const float inv_keep = 1.0f / float(bf16(keep_rate));
    float4 ds;
    if (p.use_mask_u8) {
      const ulong site = p.rng_key_pair_idx - 5ul;
      const ulong moff = ((t * 4ul + site) * N + j) * 128ul + ulong(col);
      ds = mask_scale_4((const device uchar*)rng_keys, moff, inv_keep);
    } else {
      const ulong rk_off = (p.rng_batched ? t * 20ul : 0ul) + p.rng_key_pair_idx * 2ul;
      const uint k0 = rng_keys[rk_off + 0ul];
      const uint k1 = rng_keys[rk_off + 1ul];
      const ulong ctr_base = j * 128ul + ulong(col);
      ds = drop_scale_4(k0, k1, ctr_base, keep_rate, inv_keep);
    }
    x = round_bf4(x * ds);
  }

  const float4 p_in = bf4_to_f4(*(const device bf16x4*)(pair_in + off));
  const float4 pv = round_bf4(p_in + x);
  *(device bf16x4*)(pair_out + off) = f4_to_bf4(pv);

  float sum = (pv[0] + pv[1]) + (pv[2] + pv[3]);
  float mean = simd_sum(sum) * (1.0f / 128.0f);
  float4 d = pv - mean;
  float sq = (d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3]);
  float rstd = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
  const float4 ln_s = *(const device float4*)(f32_slab + p.off_ln_s + col);
  const float4 ln_o = *(const device float4*)(f32_slab + p.off_ln_o + col);
  const float4 lnv = round_bf4((d * rstd) * ln_s + ln_o);
  *(device bf16x4*)(ln_out + off) = f4_to_bf4(lnv);

  if (mode == 1) {
    const device bf16* wp = bf16_slab + p.off_feat_2d_w + ulong(col) * 4ul;
    float4 acc = lnv[0] * bf4_to_f4(*(const device bf16x4*)(wp + 0)) +
                 lnv[1] * bf4_to_f4(*(const device bf16x4*)(wp + 4)) +
                 lnv[2] * bf4_to_f4(*(const device bf16x4*)(wp + 8)) +
                 lnv[3] * bf4_to_f4(*(const device bf16x4*)(wp + 12));
    acc[0] = simd_sum(acc[0]);
    acc[1] = simd_sum(acc[1]);
    acc[2] = simd_sum(acc[2]);
    acc[3] = simd_sum(acc[3]);
    if (lane < 4u) {
      bias_out[(t * 4ul + ulong(lane)) * M + row] = bf16(acc[lane]);
    }
  }
}

kernel void trunk_pair_post_m0(
    const device bf16* pair_in    [[buffer(0)]],
    const device bf16* out_pre    [[buffer(1)]],
    const device bf16* gate_pre   [[buffer(2)]],
    const device bf16* row_valid  [[buffer(3)]],
    const device bf16* bf16_slab  [[buffer(4)]],
    const device float* f32_slab  [[buffer(5)]],
    const device uint* rng_keys   [[buffer(6)]],
    device bf16* pair_out         [[buffer(7)]],
    device bf16* ln_out           [[buffer(8)]],
    constant PairPostOpParams& p  [[buffer(9)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  (void)row_valid;
  emit_pair_post_m01(pair_in, out_pre, gate_pre, bf16_slab, f32_slab,
                     rng_keys, pair_out, ln_out, nullptr, p, 0, tg_pos, sg_id, lane);
}

kernel void trunk_pair_post_m1(
    const device bf16* pair_in    [[buffer(0)]],
    const device bf16* out_pre    [[buffer(1)]],
    const device bf16* gate_pre   [[buffer(2)]],
    const device bf16* row_valid  [[buffer(3)]],
    const device bf16* bf16_slab  [[buffer(4)]],
    const device float* f32_slab  [[buffer(5)]],
    const device uint* rng_keys   [[buffer(6)]],
    device bf16* pair_out         [[buffer(7)]],
    device bf16* ln_out           [[buffer(8)]],
    device bf16* bias_out         [[buffer(9)]],
    constant PairPostOpParams& p  [[buffer(10)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  (void)row_valid;
  emit_pair_post_m01(pair_in, out_pre, gate_pre, bf16_slab, f32_slab,
                     rng_keys, pair_out, ln_out, bias_out, p, 1, tg_pos, sg_id, lane);
}

// 2D 8x8 tiled (i, j) launch: each simdgroup fixes i = tg_pos.y*8 + sg_id and
// sweeps j = tg_pos.x*8 .. min(j0+8, N). Across the 8 simdgroups per TG,
// transposed accesses touch 8 contiguous 256B rows -> 8 TLB entries vs 64.
kernel void trunk_pair_post_m2(
    const device bf16* pair_in    [[buffer(0)]],
    const device bf16* out_pre    [[buffer(1)]],
    const device bf16* gate_pre   [[buffer(2)]],
    const device bf16* row_valid  [[buffer(3)]],
    const device bf16* bf16_slab  [[buffer(4)]],
    const device float* f32_slab  [[buffer(5)]],
    const device uint* rng_keys   [[buffer(6)]],
    device bf16* pair_out         [[buffer(7)]],
    device bf16* ln_out           [[buffer(8)]],
    device bf16* bias_out         [[buffer(9)]],
    constant PairPostOpParams& p  [[buffer(10)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  (void)gate_pre;
  const ulong N = ulong(p.N);
  const ulong i = ulong(tg_pos.y) * 8ul + ulong(sg_id);
  if (i >= N) return;
  const ulong j0 = ulong(tg_pos.x) * 8ul;
  const ulong j_end = min(j0 + 8ul, N);
  const ulong t = ulong(tg_pos.z);
  const ulong M = N * N;
  const ulong t_pair_off = t * M * 128ul;
  const ulong t_mask_off = p.mask_batched ? (t * N) : 0ul;
  const uint col = uint(lane) * 4u;

  const float rv = float(row_valid[t_mask_off + i]);
  const float4 b_o = *(const device float4*)(f32_slab + p.off_b_o + col);
  const float4 ln_s = *(const device float4*)(f32_slab + p.off_ln_s + col);
  const float4 ln_o = *(const device float4*)(f32_slab + p.off_ln_o + col);
  const device bf16* wp = bf16_slab + p.off_feat_2d_w + ulong(col) * 4ul;
  const float4 w0 = bf4_to_f4(*(const device bf16x4*)(wp + 0));
  const float4 w1 = bf4_to_f4(*(const device bf16x4*)(wp + 4));
  const float4 w2 = bf4_to_f4(*(const device bf16x4*)(wp + 8));
  const float4 w3 = bf4_to_f4(*(const device bf16x4*)(wp + 12));

  const bool drop_all = (p.drop_rate >= 1.0f);
  const bool use_drop = (!drop_all && p.drop_rate > 0.0f);
  const bool use_mask = (use_drop && p.use_mask_u8 != 0);
  const float keep_rate = 1.0f - p.drop_rate;
  const float inv_keep = use_drop ? (1.0f / float(bf16(keep_rate))) : 0.0f;
  uint k0 = 0u, k1 = 0u;
  const ulong site_base =
      use_mask ? ((t * 4ul + (p.rng_key_pair_idx - 5ul)) * N) : 0ul;
  if (use_drop && !use_mask) {
    const ulong rk_off = (p.rng_batched ? t * 20ul : 0ul) + p.rng_key_pair_idx * 2ul;
    k0 = rng_keys[rk_off + 0ul];
    k1 = rng_keys[rk_off + 1ul];
  }

  for (ulong j = j0; j < j_end; ++j) {
    const ulong row = i * N + j;
    const ulong row_t = j * N + i;
    const ulong off = t_pair_off + row * 128ul + ulong(col);
    const ulong off_t = t_pair_off + row_t * 128ul + ulong(col);

    float4 x = round_bf4(rv * bf4_to_f4(*(const device bf16x4*)(out_pre + off)) + b_o);
    if (drop_all) {
      x = float4(0.0f);
    } else if (use_mask) {
      const ulong moff = (site_base + j) * 128ul + ulong(col);
      x = round_bf4(x * mask_scale_4((const device uchar*)rng_keys, moff, inv_keep));
    } else if (use_drop) {
      const ulong ctr_base = j * 128ul + ulong(col);
      x = round_bf4(x * drop_scale_4(k0, k1, ctr_base, keep_rate, inv_keep));
    }
    const float4 p_in = bf4_to_f4(*(const device bf16x4*)(pair_in + off));
    const float4 pv = round_bf4(p_in + x);
    *(device bf16x4*)(pair_out + off) = f4_to_bf4(pv);

    float sum = (pv[0] + pv[1]) + (pv[2] + pv[3]);
    float mean = simd_sum(sum) * (1.0f / 128.0f);
    float4 d = pv - mean;
    float sq = (d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3]);
    float rstd = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
    const float4 lnv = round_bf4((d * rstd) * ln_s + ln_o);
    *(device bf16x4*)(ln_out + off_t) = f4_to_bf4(lnv);

    float4 acc = lnv[0] * w0 + lnv[1] * w1 + lnv[2] * w2 + lnv[3] * w3;
    acc[0] = simd_sum(acc[0]);
    acc[1] = simd_sum(acc[1]);
    acc[2] = simd_sum(acc[2]);
    acc[3] = simd_sum(acc[3]);
    if (lane < 4u) {
      bias_out[(t * 4ul + ulong(lane)) * M + row_t] = bf16(acc[lane]);
    }
  }
}

kernel void trunk_pair_post_m3(
    const device bf16* pair_in    [[buffer(0)]],
    const device bf16* out_pre    [[buffer(1)]],
    const device bf16* gate_pre   [[buffer(2)]],
    const device bf16* row_valid  [[buffer(3)]],
    const device bf16* bf16_slab  [[buffer(4)]],
    const device float* f32_slab  [[buffer(5)]],
    const device uint* rng_keys   [[buffer(6)]],
    device bf16* pair_out         [[buffer(7)]],
    device bf16* ln_out           [[buffer(8)]],
    constant PairPostOpParams& p  [[buffer(9)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  (void)gate_pre;
  (void)bf16_slab;
  const ulong N = ulong(p.N);
  const ulong i = ulong(tg_pos.y) * 8ul + ulong(sg_id);
  if (i >= N) return;
  const ulong j0 = ulong(tg_pos.x) * 8ul;
  const ulong j_end = min(j0 + 8ul, N);
  const ulong t = ulong(tg_pos.z);
  const ulong M = N * N;
  const ulong t_pair_off = t * M * 128ul;
  const ulong t_mask_off = p.mask_batched ? (t * N) : 0ul;
  const uint col = uint(lane) * 4u;

  const float4 b_o = *(const device float4*)(f32_slab + p.off_b_o + col);
  const float4 ln_s = *(const device float4*)(f32_slab + p.off_ln_s + col);
  const float4 ln_o = *(const device float4*)(f32_slab + p.off_ln_o + col);

  // mode 3 is per_column (bcast_mode=1, axis i): dropout mask is invariant across j!
  const bool drop_all = (p.drop_rate >= 1.0f);
  const bool use_drop = (!drop_all && p.drop_rate > 0.0f);
  float4 ds = float4(1.0f);
  if (drop_all) {
    ds = float4(0.0f);
  } else if (use_drop) {
    const float keep_rate = 1.0f - p.drop_rate;
    const float inv_keep = 1.0f / float(bf16(keep_rate));
    if (p.use_mask_u8) {
      const ulong site = p.rng_key_pair_idx - 5ul;
      const ulong moff = ((t * 4ul + site) * N + i) * 128ul + ulong(col);
      ds = mask_scale_4((const device uchar*)rng_keys, moff, inv_keep);
    } else {
      const ulong rk_off = (p.rng_batched ? t * 20ul : 0ul) + p.rng_key_pair_idx * 2ul;
      const uint k0 = rng_keys[rk_off + 0ul];
      const uint k1 = rng_keys[rk_off + 1ul];
      const ulong ctr_base = i * 128ul + ulong(col);
      ds = drop_scale_4(k0, k1, ctr_base, keep_rate, inv_keep);
    }
  }

  for (ulong j = j0; j < j_end; ++j) {
    const ulong row = i * N + j;
    const ulong row_t = j * N + i;
    const ulong off = t_pair_off + row * 128ul + ulong(col);
    const ulong off_t = t_pair_off + row_t * 128ul + ulong(col);

    const float rv = float(row_valid[t_mask_off + j]);
    float4 x = round_bf4(rv * bf4_to_f4(*(const device bf16x4*)(out_pre + off_t)) + b_o);
    if (drop_all) {
      x = float4(0.0f);
    } else if (use_drop) {
      x = round_bf4(x * ds);
    }
    const float4 p_in = bf4_to_f4(*(const device bf16x4*)(pair_in + off));
    const float4 pv = round_bf4(p_in + x);
    *(device bf16x4*)(pair_out + off) = f4_to_bf4(pv);

    float sum = (pv[0] + pv[1]) + (pv[2] + pv[3]);
    float mean = simd_sum(sum) * (1.0f / 128.0f);
    float4 d = pv - mean;
    float sq = (d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3]);
    float rstd = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
    const float4 lnv = round_bf4((d * rstd) * ln_s + ln_o);
    *(device bf16x4*)(ln_out + off) = f4_to_bf4(lnv);
  }
}

// ---------------------------------------------------------------------------
// 3. MSA row post-op (tg_z = t): msa_out = msa_in + drop_bcast2(rv[t_m,s]*out_pre + b_o)
// ---------------------------------------------------------------------------
struct MsaPostParams {
  int32_t S;
  int32_t N;
  int32_t T;
  int32_t mask_batched;
  int32_t rng_batched;
  int32_t use_mask_u8;
  float drop_rate;
  int32_t _pad;
  uint64_t off_b_o;
  uint64_t rng_key_pair_idx;
};

kernel void trunk_msa_drop_res_add(
    const device bf16* msa_in    [[buffer(0)]],
    const device bf16* out_pre   [[buffer(1)]],
    const device bf16* row_valid [[buffer(2)]],
    const device float* f32_slab [[buffer(3)]],
    const device uint* rng_keys  [[buffer(4)]],
    device bf16* msa_out         [[buffer(5)]],
    constant MsaPostParams& p    [[buffer(6)]],
    uint3 tg_pos                 [[threadgroup_position_in_grid]],
    uint tid_tg                  [[thread_index_in_threadgroup]]) {
  const uint Cw = 64u;  // 256 / 4
  const uint total = uint(p.S) * uint(p.N) * Cw;
  const uint tid = tg_pos.x * 256u + tid_tg;
  if (tid >= total) return;
  const ulong t = ulong(tg_pos.z);
  const uint cw = tid % Cw;
  const uint row = tid / Cw;
  const uint j = row % uint(p.N);
  const uint s = row / uint(p.N);
  const uint col = cw << 2u;
  const ulong off = (t * ulong(p.S) * ulong(p.N) + ulong(row)) * 256ul + ulong(col);
  const ulong rv_off = (p.mask_batched ? (t * ulong(p.S)) : 0ul) + ulong(s);

  const float rv = float(row_valid[rv_off]);
  const float4 b_o = *(const device float4*)(f32_slab + p.off_b_o + col);
  float4 x = round_bf4(rv * bf4_to_f4(*(const device bf16x4*)(out_pre + off)) + b_o);
  if (p.drop_rate >= 1.0f) {
    x = float4(0.0f);
  } else if (p.drop_rate > 0.0f) {
    const float keep_rate = 1.0f - p.drop_rate;
    const float inv_keep = 1.0f / float(bf16(keep_rate));
    float4 ds;
    if (p.use_mask_u8) {
      const ulong moff = (t * ulong(p.N) + ulong(j)) * 256ul + ulong(col);
      ds = mask_scale_4((const device uchar*)rng_keys, moff, inv_keep);
    } else {
      const ulong rk_off = (p.rng_batched ? t * 20ul : 0ul) + p.rng_key_pair_idx * 2ul;
      const uint k0 = rng_keys[rk_off + 0ul];
      const uint k1 = rng_keys[rk_off + 1ul];
      const ulong ctr_base = ulong(j) * 256ul + ulong(col);
      ds = drop_scale_4(k0, k1, ctr_base, keep_rate, inv_keep);
    }
    x = round_bf4(x * ds);
  }
  const float4 r = bf4_to_f4(*(const device bf16x4*)(msa_in + off));
  *(device bf16x4*)(msa_out + off) = f4_to_bf4(r + x);
}

// ---------------------------------------------------------------------------
// 4. Exact MSAColumnAttention S=1 and S=2 collapses (tg_z = t)
// ---------------------------------------------------------------------------
struct MsaColParams {
  int32_t N;
  int32_t T;
  int32_t mask_batched;
  int32_t _pad;
  uint64_t off_gb;  // bf16 elems ([256])
};

kernel void trunk_msa_col1_gate(
    const device bf16* qkvg      [[buffer(0)]],
    const device bf16* bf16_slab [[buffer(1)]],
    device bf16* out             [[buffer(2)]],
    constant MsaColParams& p     [[buffer(3)]],
    uint3 tg_pos                 [[threadgroup_position_in_grid]],
    uint tid_tg                  [[thread_index_in_threadgroup]]) {
  const uint Cw = 64u;
  const uint tid = tg_pos.x * 256u + tid_tg;
  if (tid >= uint(p.N) * Cw) return;
  const ulong t = ulong(tg_pos.z);
  const uint cw = tid % Cw;
  const uint n = tid / Cw;
  const uint col = cw << 2u;
  const ulong base = (t * ulong(p.N) + ulong(n)) * 1024ul + ulong(col);
  const float4 v = bf4_to_f4(*(const device bf16x4*)(qkvg + base + 512ul));
  const float4 g = bf4_to_f4(*(const device bf16x4*)(qkvg + base + 768ul));
  const float4 gb = bf4_to_f4(*(const device bf16x4*)(bf16_slab + p.off_gb + col));
  *(device bf16x4*)(out + (t * ulong(p.N) + ulong(n)) * 256ul + ulong(col)) =
      f4_to_bf4(v * sigmoid_f4(g + gb));
}

kernel void trunk_msa_col2_collapse(
    const device bf16* qkvg      [[buffer(0)]],
    const device bf16* msa_mask  [[buffer(1)]],
    const device bf16* bf16_slab [[buffer(2)]],
    device bf16* out             [[buffer(3)]],
    constant MsaColParams& p     [[buffer(4)]],
    uint3 tg_pos                 [[threadgroup_position_in_grid]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]) {
  const uint idx = tg_pos.x * 8u + sg_id;
  const uint total = uint(p.N) * 8u;
  if (idx >= total) return;
  const ulong t = ulong(tg_pos.z);
  const uint h = idx & 7u;
  const uint n = idx >> 3u;
  const uint d = uint(lane);
  const uint hd = h * 32u + d;

  const ulong N = ulong(p.N);
  const ulong t_qkvg_off = t * 2ul * N * 1024ul;
  const ulong t_out_off = t * 2ul * N * 256ul;
  const ulong t_mask_off = p.mask_batched ? (t * 2ul * N) : 0ul;
  const ulong s0_base = t_qkvg_off + ulong(n) * 1024ul;
  const ulong s1_base = t_qkvg_off + (N + ulong(n)) * 1024ul;
  const float scale = 0.17677669529663689f;  // 32^-0.5

  const float q0 = float(qkvg[s0_base + 0ul + hd]) * scale;
  const float q1 = float(qkvg[s1_base + 0ul + hd]) * scale;
  const float k0 = float(qkvg[s0_base + 256ul + hd]);
  const float k1 = float(qkvg[s1_base + 256ul + hd]);
  const float kd = k0 - k1;
  const float d0 = clamp(simd_sum(q0 * kd), -1.0e8f, 1.0e8f);
  const float d1 = clamp(simd_sum(q1 * kd), -1.0e8f, 1.0e8f);

  const bool m0 = float(msa_mask[t_mask_off + ulong(n)]) > 0.5f;
  const bool m1 = float(msa_mask[t_mask_off + N + ulong(n)]) > 0.5f;
  const float p0_s0 = (m0 && m1) ? sigmoid_f32(d0) : 0.5f;
  const float p0_s1 = (m0 && m1) ? sigmoid_f32(d1) : 0.5f;

  const float v0 = float(qkvg[s0_base + 512ul + hd]);
  const float v1 = float(qkvg[s1_base + 512ul + hd]);
  const float gb = float(bf16_slab[p.off_gb + hd]);
  const float g0 = float(qkvg[s0_base + 768ul + hd]);
  const float g1 = float(qkvg[s1_base + 768ul + hd]);

  float wa0, wa1;
  if (m0 ^ m1) {
    float sv = m0 ? v0 : v1;
    wa0 = sv;
    wa1 = sv;
  } else {
    wa0 = float(bf16(p0_s0 * v0 + (1.0f - p0_s0) * v1));
    wa1 = float(bf16(p0_s1 * v0 + (1.0f - p0_s1) * v1));
  }
  out[t_out_off + ulong(n) * 256ul + hd] = bf16(wa0 * sigmoid_f32(g0 + gb));
  out[t_out_off + (N + ulong(n)) * 256ul + hd] = bf16(wa1 * sigmoid_f32(g1 + gb));
}
)MSL";

// ============================================================================
// M5 NAX Single-Kernel SRAM-Fused PairTransition (C=128, H=512) + Ext Residual
// (Supports arbitrary M = T * N * N rows natively via flattened [M, 128].)
// ============================================================================
const std::string kNaxPtAddResSrc = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

using bf16 = bfloat;
using bf16x4 = vec<bf16, 4>;
using frag_f32 = vec<float, 8>;
using frag_bf16 = vec<bf16, 8>;

inline float4 bf4_to_f4(bf16x4 v) {
  return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}
inline bf16x4 f4_to_bf4(float4 v) {
  return bf16x4(bf16(v[0]), bf16(v[1]), bf16(v[2]), bf16(v[3]));
}
inline float4 round_bf4(float4 v) {
  return bf4_to_f4(f4_to_bf4(v));
}
inline short2 pt_nax_coord(uint lane) {
  short qid = lane >> 2;
  short fm = ((qid & 4) | ((lane >> 1) & 3));
  short fn = ((qid & 2) | (lane & 1)) * 4;
  return short2(fn, fm);
}
inline void pt_load_frag_vec(thread frag_bf16& dst, const device bf16* src,
                             int row_off, int col_off, int ld, short2 sc) {
  const bf16x4 v0 = *(const device bf16x4*)(src + ulong(row_off + sc.y) * ulong(ld) + col_off + sc.x);
  const bf16x4 v1 = *(const device bf16x4*)(src + ulong(row_off + sc.y + 8) * ulong(ld) + col_off + sc.x);
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}
inline void pt_load_frag_tg(thread frag_bf16& dst, const threadgroup bf16* src,
                            int row_off, int col_off, int ld, short2 sc) {
  const bf16x4 v0 = *(const threadgroup bf16x4*)(src + (row_off + sc.y) * ld + col_off + sc.x);
  const bf16x4 v1 = *(const threadgroup bf16x4*)(src + (row_off + sc.y + 8) * ld + col_off + sc.x);
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}
inline void pt_nax_mma_16x32x16(
    thread frag_f32& c0, thread frag_f32& c1,
    const thread frag_bf16& a,
    const thread frag_bf16& b0, const thread frag_bf16& b1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, false, false,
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

struct PtAddResParams {
  int32_t M;
  int32_t H;
  uint64_t off_w1;
  uint64_t off_b1;
  uint64_t off_w2;
  uint64_t off_b2;
};

struct M11OpmLnLrParams {
  int32_t T;
  int32_t S;
  int32_t N;
  int32_t mask_batched;
  float eps;
  int32_t _pad;
  uint64_t off_ln_s;
  uint64_t off_ln_o;
  uint64_t off_b_lr;
  uint64_t off_w_lr;
};

struct M11OpmRightEcfParams {
  int32_t T;
  int32_t N;
  int32_t ec_tiles;
  int32_t _pad;
  uint64_t off_w_ecf;
};

struct M11OpmFwdFusedParams {
  int32_t T;
  int32_t N;
  int32_t bj;
  int32_t inv_norm_batched;
  float eps;
  int32_t _pad;
  uint64_t off_opm_b_out;
  uint64_t off_zln_s;
  uint64_t off_zln_o;
  uint64_t off_tm_ln_s;
  uint64_t off_tm_ln_o;
  uint64_t off_feat_2d_w;
};

template <bool align_m>
inline void pt_addres_impl(
    const device bf16* x,
    const device bf16* bf16_slab,
    const device bf16* residual,
    device bf16* out,
    constant PtAddResParams& p,
    threadgroup bf16* x_tg,
    threadgroup bf16* h_tg,
    uint tg_id,
    uint sg,
    uint lane,
    uint tid) {
  const int M = p.M;
  const int H = p.H;
  const int C = 128;
  const int m0 = int(tg_id) * 64;
  if (m0 >= M) return;
  const device bf16* w1 = bf16_slab + p.off_w1;
  const device bf16* b1 = bf16_slab + p.off_b1;
  const device bf16* w2 = bf16_slab + p.off_w2;
  const device bf16* b2 = bf16_slab + p.off_b2;

  const short2 sc = pt_nax_coord(lane);
  const int sg_m = int(sg >> 1);
  const int sg_n = int(sg & 1);
  const int h_r = sg_m * 32;
  const int h_c = sg_n * 32;
  const int c_base = sg_n * 64;

  for (int idx = int(tid); idx < 2048; idx += 128) {
    const int rm = idx >> 5;
    const int rc = (idx & 31) << 2;
    const bf16x4 xv = (align_m || m0 + rm < M)
        ? *(const device bf16x4*)(x + ulong(m0 + rm) * 128ul + rc)
        : bf16x4(bf16(0.0f));
    *(threadgroup bf16x4*)(x_tg + rm * 128 + rc) = xv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  frag_f32 y00 = frag_f32(0.0f), y01 = frag_f32(0.0f);
  frag_f32 y10 = frag_f32(0.0f), y11 = frag_f32(0.0f);
  frag_f32 y02 = frag_f32(0.0f), y03 = frag_f32(0.0f);
  frag_f32 y12 = frag_f32(0.0f), y13 = frag_f32(0.0f);

  for (int h0 = 0; h0 < H; h0 += 64) {
    frag_f32 h00 = frag_f32(0.0f), h01 = frag_f32(0.0f);
    frag_f32 h10 = frag_f32(0.0f), h11 = frag_f32(0.0f);
    #pragma unroll
    for (int kk = 0; kk < C; kk += 16) {
      volatile int compiler_barrier;
      frag_bf16 a0, a1, b0, b1;
      pt_load_frag_tg(a0, x_tg, h_r, kk, C, sc);
      pt_load_frag_tg(a1, x_tg, h_r + 16, kk, C, sc);
      pt_load_frag_vec(b0, w1, kk, h0 + h_c, H, sc);
      pt_load_frag_vec(b1, w1, kk, h0 + h_c + 16, H, sc);
      pt_nax_mma_16x32x16(h00, h01, a0, b0, b1);
      pt_nax_mma_16x32x16(h10, h11, a1, b0, b1);
      (void)compiler_barrier;
    }
    const float4 bv0 = bf4_to_f4(*(const device bf16x4*)(b1 + h0 + h_c + sc.x));
    const float4 bv1 = bf4_to_f4(*(const device bf16x4*)(b1 + h0 + h_c + 16 + sc.x));
    for (int pair_i = 0; pair_i < 2; ++pair_i) {
      const frag_f32 f0 = (pair_i == 0) ? h00 : h10;
      const frag_f32 f1 = (pair_i == 0) ? h01 : h11;
      const int lr0 = h_r + pair_i * 16 + sc.y;
      const int lr1 = lr0 + 8;
      float4 v00 = float4(f0[0], f0[1], f0[2], f0[3]) + bv0;
      float4 v01 = float4(f1[0], f1[1], f1[2], f1[3]) + bv1;
      float4 v10 = float4(f0[4], f0[5], f0[6], f0[7]) + bv0;
      float4 v11 = float4(f1[4], f1[5], f1[6], f1[7]) + bv1;
      v00 = select(v00, float4(0.0f), v00 <= 0.0f);
      v01 = select(v01, float4(0.0f), v01 <= 0.0f);
      v10 = select(v10, float4(0.0f), v10 <= 0.0f);
      v11 = select(v11, float4(0.0f), v11 <= 0.0f);
      if (!align_m) {
        if (m0 + lr0 >= M) { v00 = float4(0.0f); v01 = float4(0.0f); }
        if (m0 + lr1 >= M) { v10 = float4(0.0f); v11 = float4(0.0f); }
      }
      *(threadgroup bf16x4*)(h_tg + lr0 * 64 + h_c + sc.x) = f4_to_bf4(v00);
      *(threadgroup bf16x4*)(h_tg + lr0 * 64 + h_c + 16 + sc.x) = f4_to_bf4(v01);
      *(threadgroup bf16x4*)(h_tg + lr1 * 64 + h_c + sc.x) = f4_to_bf4(v10);
      *(threadgroup bf16x4*)(h_tg + lr1 * 64 + h_c + 16 + sc.x) = f4_to_bf4(v11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int kk = 0; kk < 64; kk += 16) {
      volatile int compiler_barrier;
      frag_bf16 ha0, ha1, wb0, wb1, wb2, wb3;
      pt_load_frag_tg(ha0, h_tg, h_r, kk, 64, sc);
      pt_load_frag_tg(ha1, h_tg, h_r + 16, kk, 64, sc);
      pt_load_frag_vec(wb0, w2, h0 + kk, c_base, C, sc);
      pt_load_frag_vec(wb1, w2, h0 + kk, c_base + 16, C, sc);
      pt_nax_mma_16x32x16(y00, y01, ha0, wb0, wb1);
      pt_nax_mma_16x32x16(y10, y11, ha1, wb0, wb1);
      pt_load_frag_vec(wb2, w2, h0 + kk, c_base + 32, C, sc);
      pt_load_frag_vec(wb3, w2, h0 + kk, c_base + 48, C, sc);
      pt_nax_mma_16x32x16(y02, y03, ha0, wb2, wb3);
      pt_nax_mma_16x32x16(y12, y13, ha1, wb2, wb3);
      (void)compiler_barrier;
    }
    if (h0 + 64 < H) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int yc = 0; yc < 4; ++yc) {
    const int m_off = (yc & 1) ? 16 : 0;
    const int c_off = (yc & 2) ? 32 : 0;
    const frag_f32 f0 = (yc == 0) ? y00 : (yc == 1) ? y10 : (yc == 2) ? y02 : y12;
    const frag_f32 f1 = (yc == 0) ? y01 : (yc == 1) ? y11 : (yc == 2) ? y03 : y13;
    const float4 bv0 = bf4_to_f4(*(const device bf16x4*)(b2 + c_base + c_off + sc.x));
    const float4 bv1 = bf4_to_f4(*(const device bf16x4*)(b2 + c_base + c_off + 16 + sc.x));
    const int lr0 = h_r + m_off + sc.y;
    const int lr1 = lr0 + 8;
    float4 v00 = float4(f0[0], f0[1], f0[2], f0[3]) + bv0;
    float4 v01 = float4(f1[0], f1[1], f1[2], f1[3]) + bv1;
    float4 v10 = float4(f0[4], f0[5], f0[6], f0[7]) + bv0;
    float4 v11 = float4(f1[4], f1[5], f1[6], f1[7]) + bv1;
    if (align_m || m0 + lr0 < M) {
      const ulong o0 = ulong(m0 + lr0) * 128ul + c_base + c_off + sc.x;
      v00 += bf4_to_f4(*(const device bf16x4*)(residual + o0));
      v01 += bf4_to_f4(*(const device bf16x4*)(residual + o0 + 16));
      *(device bf16x4*)(out + o0) = f4_to_bf4(v00);
      *(device bf16x4*)(out + o0 + 16) = f4_to_bf4(v01);
    }
    if (align_m || m0 + lr1 < M) {
      const ulong o1 = ulong(m0 + lr1) * 128ul + c_base + c_off + sc.x;
      v10 += bf4_to_f4(*(const device bf16x4*)(residual + o1));
      v11 += bf4_to_f4(*(const device bf16x4*)(residual + o1 + 16));
      *(device bf16x4*)(out + o1) = f4_to_bf4(v10);
      *(device bf16x4*)(out + o1 + 16) = f4_to_bf4(v11);
    }
  }
}

kernel void trunk_pt_addres_c128_am(
    const device bf16* x [[buffer(0)]],
    const device bf16* bf16_slab [[buffer(1)]],
    const device bf16* residual [[buffer(2)]],
    device bf16* out [[buffer(3)]],
    constant PtAddResParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup bf16 x_tg[64 * 128];
  threadgroup bf16 h_tg[4096];
  pt_addres_impl<true>(x, bf16_slab, residual, out, p, x_tg, h_tg, tg_id, sg, lane, tid);
}

kernel void trunk_pt_addres_c128(
    const device bf16* x [[buffer(0)]],
    const device bf16* bf16_slab [[buffer(1)]],
    const device bf16* residual [[buffer(2)]],
    device bf16* out [[buffer(3)]],
    constant PtAddResParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_position_in_threadgroup]]) {
  threadgroup bf16 x_tg[64 * 128];
  threadgroup bf16 h_tg[4096];
  pt_addres_impl<false>(x, bf16_slab, residual, out, p, x_tg, h_tg, tg_id, sg, lane, tid);
}
)MSL";

// ============================================================================
// Wave M11-1: Lossless BF16xBF16->FP32 (relaxed_precision=false) S=2 Fused
//             OPM Forward (eliminates opm_raw DRAM) & MC2+MT Forward
//             (12 dispatches -> 2 dispatches, exact precise::exp / rounding).
// ============================================================================
const std::string kM11MsaOpmFwdMslSrc = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

using bf16 = bfloat;
using bf16x4 = vec<bf16, 4>;

inline float4 m11_bf4_to_f4(bf16x4 v) {
  return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}
inline bf16x4 m11_f4_to_bf4(float4 v) {
  return bf16x4(bf16(v[0]), bf16(v[1]), bf16(v[2]), bf16(v[3]));
}
inline float4 m11_round_bf4(float4 v) {
  return m11_bf4_to_f4(m11_f4_to_bf4(v));
}
inline float m11_sigmoid_f32(float z) {
  if (z >= 0.0f) return 1.0f / (1.0f + metal::precise::exp(-z));
  float e = metal::precise::exp(z);
  return e / (1.0f + e);
}
inline short2 m11_ct32_coord(uint lane) {
  const ushort qid = ushort(lane) >> 2;
  const short sy = short((qid & 4) | ((lane >> 1) & 3));
  const short sx = short(((qid & 2) | (lane & 1)) * 4);
  return short2(sx, sy);
}

// ---------------------------------------------------------------------------
// 1. m11_opm_ln_lr_mask:
//    ln_msa = bf16(LN(msa, opm_ln_s, opm_ln_o, eps))
//    lr = bf16(ln_msa @ opm_w_lr + bf16(opm_b_lr)) * bf16(msa_mask)
//    4 SGs, 32 rows/TG, ln_tg[32, 256] = 16 KiB TG SRAM.
// ---------------------------------------------------------------------------
struct M11OpmLnLrParams {
  int32_t T;
  int32_t S;
  int32_t N;
  int32_t mask_batched;
  float eps;
  int32_t _pad;
  uint64_t off_ln_s;   // f32
  uint64_t off_ln_o;   // f32
  uint64_t off_b_lr;   // f32
  uint64_t off_w_lr;   // bf16 [256, 64]
};

template <bool SAVE_LN>
inline void m11_opm_ln_lr_impl(
    const device bf16* msa,
    const device bf16* msa_mask,
    const device bf16* bf16_slab,
    const device float* f32_slab,
    device bf16* opm_lr,
    device bf16* ln_out,
    constant M11OpmLnLrParams& p,
    threadgroup bf16* ln_tg,
    uint tg_id,
    uint sg,
    uint lane) {
  const ulong total_rows = ulong(p.T) * ulong(p.S) * ulong(p.N);
  const ulong r0 = ulong(tg_id) * 32ul;
  if (r0 >= total_rows) return;

  const uint col0 = lane * 4u;
  const uint col1 = col0 + 128u;
  const float4 s0 = *(const device float4*)(f32_slab + p.off_ln_s + col0);
  const float4 s1 = *(const device float4*)(f32_slab + p.off_ln_s + col1);
  const float4 o0 = *(const device float4*)(f32_slab + p.off_ln_o + col0);
  const float4 o1 = *(const device float4*)(f32_slab + p.off_ln_o + col1);

  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint lr = sg * 8u + uint(k);
    const ulong gr = r0 + ulong(lr);
    if (gr < total_rows) {
      const ulong off = gr * 256ul;
      const float4 x0 = m11_bf4_to_f4(*(const device bf16x4*)(msa + off + col0));
      const float4 x1 = m11_bf4_to_f4(*(const device bf16x4*)(msa + off + col1));
      const float sum = ((x0[0] + x0[1]) + (x0[2] + x0[3])) +
                        ((x1[0] + x1[1]) + (x1[2] + x1[3]));
      const float mean = simd_sum(sum) * (1.0f / 256.0f);
      const float4 d0 = x0 - mean;
      const float4 d1 = x1 - mean;
      const float sq = ((d0[0] * d0[0] + d0[1] * d0[1]) + (d0[2] * d0[2] + d0[3] * d0[3])) +
                       ((d1[0] * d1[0] + d1[1] * d1[1]) + (d1[2] * d1[2] + d1[3] * d1[3]));
      const float rstd = rsqrt(simd_sum(sq) * (1.0f / 256.0f) + p.eps);
      const bf16x4 y0 = m11_f4_to_bf4((d0 * rstd) * s0 + o0);
      const bf16x4 y1 = m11_f4_to_bf4((d1 * rstd) * s1 + o1);
      *(threadgroup bf16x4*)(ln_tg + lr * 256u + col0) = y0;
      *(threadgroup bf16x4*)(ln_tg + lr * 256u + col1) = y1;
      if constexpr (SAVE_LN) {
        *(device bf16x4*)(ln_out + off + col0) = y0;
        *(device bf16x4*)(ln_out + off + col1) = y1;
      }
    } else {
      *(threadgroup bf16x4*)(ln_tg + lr * 256u + col0) = bf16x4(bf16(0.0f));
      *(threadgroup bf16x4*)(ln_tg + lr * 256u + col1) = bf16x4(bf16(0.0f));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg >= 2u) return;
  const int nc = int(sg) * 32;
  const device bf16* w_lr = bf16_slab + p.off_w_lr;
  auto tX = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      ln_tg, dextents<int32_t, 2>(256, 32), array<int32_t, 2>{1, 256});
  auto tW = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_lr), dextents<int32_t, 2>(64, 256), array<int32_t, 2>{1, 64});
  constexpr auto d_mul = matmul2d_descriptor(
      32, 32, 128, false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_mac = matmul2d_descriptor(
      32, 32, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_mul, execution_simdgroup> op_mul;
  matmul2d<d_mac, execution_simdgroup> op_mac;
  auto sA0 = tX.template slice<128, 32>(0, 0);
  auto sA1 = tX.template slice<128, 32>(128, 0);
  auto sB0 = tW.template slice<32, 128>(nc, 0);
  auto sB1 = tW.template slice<32, 128>(nc, 128);
  auto acc = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
  op_mul.run(sA0, sB0, acc);
  op_mac.run(sA1, sB1, acc);

  const short2 sc = m11_ct32_coord(lane);
  const int sx = int(sc.x), sy = int(sc.y);
  const float4 b0 = m11_round_bf4(*(const device float4*)(f32_slab + p.off_b_lr + nc + sx));
  const float4 b1 = m11_round_bf4(*(const device float4*)(f32_slab + p.off_b_lr + nc + sx + 16));
  const ulong sn_stride = ulong(p.S) * ulong(p.N);

  auto st4 = [&](ushort base, int r_off, int c_off, float4 bv) {
    const ulong gr = r0 + ulong(sy + r_off);
    if (gr >= total_rows) return;
    const ulong t = gr / sn_stride;
    const ulong sn = gr - t * sn_stride;
    const ulong t_m = p.mask_batched ? t : 0ul;
    const float mv = float(msa_mask[t_m * sn_stride + sn]);
    float4 v(acc[base + 0] + bv[0], acc[base + 1] + bv[1],
             acc[base + 2] + bv[2], acc[base + 3] + bv[3]);
    v = m11_round_bf4(v) * mv;
    *(device bf16x4*)(opm_lr + gr * 64ul + ulong(nc + c_off)) = m11_f4_to_bf4(v);
  };
  st4(0, 0, sx, b0); st4(8, 0, sx + 16, b1);
  st4(4, 8, sx, b0); st4(12, 8, sx + 16, b1);
  st4(16, 16, sx, b0); st4(24, 16, sx + 16, b1);
  st4(20, 24, sx, b0); st4(28, 24, sx + 16, b1);
}

kernel void m11_opm_ln_lr_mask_0(
    const device bf16* msa [[buffer(0)]],
    const device bf16* msa_mask [[buffer(1)]],
    const device bf16* bf16_slab [[buffer(2)]],
    const device float* f32_slab [[buffer(3)]],
    device bf16* opm_lr [[buffer(4)]],
    device bf16* ln_out [[buffer(5)]],
    constant M11OpmLnLrParams& p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bf16 ln_tg[32 * 256];
  m11_opm_ln_lr_impl<false>(msa, msa_mask, bf16_slab, f32_slab, opm_lr, ln_out, p, ln_tg, tg_id, sg, lane);
}

kernel void m11_opm_ln_lr_mask_1(
    const device bf16* msa [[buffer(0)]],
    const device bf16* msa_mask [[buffer(1)]],
    const device bf16* bf16_slab [[buffer(2)]],
    const device float* f32_slab [[buffer(3)]],
    device bf16* opm_lr [[buffer(4)]],
    device bf16* ln_out [[buffer(5)]],
    constant M11OpmLnLrParams& p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bf16 ln_tg[32 * 256];
  m11_opm_ln_lr_impl<true>(msa, msa_mask, bf16_slab, f32_slab, opm_lr, ln_out, p, ln_tg, tg_id, sg, lane);
}

// ---------------------------------------------------------------------------
// 2. m11_opm_right_ecf_t (S=2):
//    tmp_j[t, j, s*32 + a, z] = right[t, s, j, :] @ w_ecf[:, a*128 + z]
//    Grid: (4096/128 = 32, ceil(N/32), T*2), 4 SGs (128 threads), 2 KiB TG SRAM.
// ---------------------------------------------------------------------------
struct M11OpmRightEcfParams {
  int32_t T;
  int32_t N;
  int32_t ec_tiles;
  int32_t _pad;
  uint64_t off_w_ecf;  // bf16 [32, 4096]
};

kernel void m11_opm_right_ecf_t(
    const device bf16* opm_lr [[buffer(0)]],
    const device bf16* bf16_slab [[buffer(1)]],
    device bf16* tmp_j [[buffer(2)]],
    constant M11OpmRightEcfParams& p [[buffer(3)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int N = p.N;
  const int j0 = int(tg_pos.y) * 32;
  const int ts = int(tg_pos.z);
  const int t = ts >> 1;
  const int s = ts & 1;
  const int e0 = int(tg_pos.x) * (128 * p.ec_tiles);

  threadgroup bf16 r_tg[32 * 32];  // 2 KiB
  if (lane < 8u) {
    const uint col = lane * 4u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int rj = int(sg) * 8 + k;
      const int gj = j0 + rj;
      const bf16x4 v = (gj < N)
          ? *(const device bf16x4*)(opm_lr + ((ulong(t) * 2ul + ulong(s)) * ulong(N) + ulong(gj)) * 64ul + 32ul + ulong(col))
          : bf16x4(bf16(0.0f));
      *(threadgroup bf16x4*)(r_tg + rj * 32 + int(col)) = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto tR = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      r_tg, dextents<int32_t, 2>(32, 32), array<int32_t, 2>{1, 32});
  auto tW = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(bf16_slab + p.off_w_ecf), dextents<int32_t, 2>(4096, 32),
      array<int32_t, 2>{1, 4096});
  constexpr auto d_mul = matmul2d_descriptor(
      32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<d_mul, execution_simdgroup> op_mul;
  auto sA = tR.template slice<32, 32>(0, 0);
  const short2 sc = m11_ct32_coord(lane);
  const int sx = int(sc.x), sy = int(sc.y);
  const ulong s_off = ulong(s) * 4096ul;
  const ulong t_off = ulong(t) * ulong(N) * 8192ul;

  for (int ti = 0; ti < p.ec_tiles; ++ti) {
    const int ec = e0 + (ti * 4 + int(sg)) * 32;
    auto sB = tW.template slice<32, 32>(ec, 0);
    auto acc = op_mul.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
    op_mul.run(sA, sB, acc);

    auto st4 = [&](ushort base, int r_off, int c_off) {
      const int gj = j0 + sy + r_off;
      if (gj >= N) return;
      const ulong off = t_off + ulong(gj) * 8192ul + s_off + ulong(ec + c_off);
      *(device bf16x4*)(tmp_j + off) = m11_f4_to_bf4(float4(
          acc[base + 0], acc[base + 1], acc[base + 2], acc[base + 3]));
    };
    st4(0, 0, sx); st4(8, 0, sx + 16);
    st4(4, 8, sx); st4(12, 8, sx + 16);
    st4(16, 16, sx); st4(24, 16, sx + 16);
    st4(20, 24, sx); st4(28, 24, sx + 16);
  }
}

// ---------------------------------------------------------------------------
// 3. m11_opm_fwd_fused (S=2):
//    Fuses left @ tmp_j + opm_b_out + * inv_norm + pair_in -> pair_out,
//    tm_out_ln, and optional msa_row_bias (ZERO opm_raw DRAM traffic!).
//    BM_i=64, BJ=8 (or 4 for small T=1), 4 SGs, 24 KiB TG SRAM (L_tg + C_tg).
// ---------------------------------------------------------------------------
struct M11OpmFwdFusedParams {
  int32_t T;
  int32_t N;
  int32_t bj;
  int32_t inv_norm_batched;
  float eps;
  int32_t _pad;
  uint64_t off_opm_b_out;  // f32
  uint64_t off_zln_s;      // f32
  uint64_t off_zln_o;      // f32
  uint64_t off_tm_ln_s;    // f32
  uint64_t off_tm_ln_o;    // f32
  uint64_t off_feat_2d_w;  // bf16 [128, 8]
};

template <bool WRITE_BIAS>
inline void m11_opm_fwd_fused_impl(
    const device bf16* opm_lr,
    const device bf16* tmp_j,
    const device bf16* pair_in,
    const device float* opm_inv_norm,
    const device bf16* bf16_slab,
    const device float* f32_slab,
    device bf16* pair_out,
    device bf16* tm_out_ln,
    device bf16* msa_row_bias,
    constant M11OpmFwdFusedParams& p,
    threadgroup bf16* L_tg,
    threadgroup bf16* C_tg,
    uint3 tg_pos,
    uint sg,
    uint lane) {
  const int N = p.N;
  const ulong N_u = ulong(N);
  const ulong M = N_u * N_u;
  const int i0 = int(tg_pos.y) * 64;
  const int j0 = int(tg_pos.x) * p.bj;
  const int j_end = min(j0 + p.bj, N);
  const ulong t = ulong(tg_pos.z);

  // Stage L_tg[64, 64] = [left(s=0, 0..31), left(s=1, 0..31)] (8 KiB).
  const uint l_col = (lane & 7u) * 4u;
  #pragma unroll
  for (int iter = 0; iter < 4; ++iter) {
    const uint row_idx = sg * 16u + uint(iter) * 4u + (lane >> 3);
    const int gi = i0 + int(row_idx);
    const bf16x4 l0 = (gi < N)
        ? *(const device bf16x4*)(opm_lr + (t * 2ul * N_u + ulong(gi)) * 64ul + ulong(l_col))
        : bf16x4(bf16(0.0f));
    const bf16x4 l1 = (gi < N)
        ? *(const device bf16x4*)(opm_lr + ((t * 2ul + 1ul) * N_u + ulong(gi)) * 64ul + ulong(l_col))
        : bf16x4(bf16(0.0f));
    *(threadgroup bf16x4*)(L_tg + row_idx * 64u + l_col) = l0;
    *(threadgroup bf16x4*)(L_tg + row_idx * 64u + 32u + l_col) = l1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const short2 sc = m11_ct32_coord(lane);
  const int sx = int(sc.x), sy = int(sc.y);
  const int z_c = int(sg) * 32;
  const float4 b_out0 = *(const device float4*)(f32_slab + p.off_opm_b_out + z_c + sx);
  const float4 b_out1 = *(const device float4*)(f32_slab + p.off_opm_b_out + z_c + sx + 16);

  const uint ln_col = lane * 4u;
  const float4 tm_s = *(const device float4*)(f32_slab + p.off_tm_ln_s + ln_col);
  const float4 tm_o = *(const device float4*)(f32_slab + p.off_tm_ln_o + ln_col);
  float4 z_s(0.0f), z_o(0.0f);
  float4 fw0a(0.0f), fw0b(0.0f), fw1a(0.0f), fw1b(0.0f);
  float4 fw2a(0.0f), fw2b(0.0f), fw3a(0.0f), fw3b(0.0f);
  if constexpr (WRITE_BIAS) {
    z_s = *(const device float4*)(f32_slab + p.off_zln_s + ln_col);
    z_o = *(const device float4*)(f32_slab + p.off_zln_o + ln_col);
    const device bf16* wp = bf16_slab + p.off_feat_2d_w + ulong(ln_col) * 8ul;
    fw0a = m11_bf4_to_f4(*(const device bf16x4*)(wp + 0));
    fw0b = m11_bf4_to_f4(*(const device bf16x4*)(wp + 4));
    fw1a = m11_bf4_to_f4(*(const device bf16x4*)(wp + 8));
    fw1b = m11_bf4_to_f4(*(const device bf16x4*)(wp + 12));
    fw2a = m11_bf4_to_f4(*(const device bf16x4*)(wp + 16));
    fw2b = m11_bf4_to_f4(*(const device bf16x4*)(wp + 20));
    fw3a = m11_bf4_to_f4(*(const device bf16x4*)(wp + 24));
    fw3b = m11_bf4_to_f4(*(const device bf16x4*)(wp + 28));
  }

  auto tL = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      L_tg, dextents<int32_t, 2>(64, 64), array<int32_t, 2>{1, 64});
  constexpr auto d_mul = matmul2d_descriptor(
      32, 32, 64, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<d_mul, execution_simdgroup> op_mul;
  auto sL0 = tL.template slice<64, 32>(0, 0);
  auto sL1 = tL.template slice<64, 32>(0, 32);

  const ulong t_pair_off = t * M * 128ul;
  const ulong t_inv_off = (p.inv_norm_batched ? t : 0ul) * M;
  const ulong t_tmp_off = t * N_u * 8192ul;
  const bool al_i = (i0 + 64 <= N);

  for (int j = j0; j < j_end; ++j) {
    auto tT = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bf16*>(tmp_j + t_tmp_off + ulong(j) * 8192ul),
        dextents<int32_t, 2>(128, 64), array<int32_t, 2>{1, 128});
    auto sT = tT.template slice<32, 64>(z_c, 0);
    auto acc0 = op_mul.template get_destination_cooperative_tensor<decltype(sL0), decltype(sT), float>();
    auto acc1 = op_mul.template get_destination_cooperative_tensor<decltype(sL1), decltype(sT), float>();
    op_mul.run(sL0, sT, acc0);
    op_mul.run(sL1, sT, acc1);

    auto ep = [&](const thread decltype(acc0)& acc, int m_base) {
      auto write_4 = [&](ushort base, int r_off, int c_off, float4 b_out) {
        const int lr = m_base + sy + r_off;
        const int gi = i0 + lr;
        if (!al_i && gi >= N) return;
        const ulong row = ulong(gi) * N_u + ulong(j);
        const float inv_n = opm_inv_norm[t_inv_off + row];
        const float4 o_raw = m11_round_bf4(float4(
            acc[base + 0], acc[base + 1], acc[base + 2], acc[base + 3]));
        const float4 opm_d = m11_round_bf4((o_raw + b_out) * inv_n);
        const ulong off = t_pair_off + row * 128ul + ulong(z_c + c_off);
        const float4 p_in = m11_bf4_to_f4(*(const device bf16x4*)(pair_in + off));
        *(threadgroup bf16x4*)(C_tg + lr * 128 + z_c + c_off) = m11_f4_to_bf4(p_in + opm_d);
      };
      write_4(0, 0, sx, b_out0); write_4(8, 0, sx + 16, b_out1);
      write_4(4, 8, sx, b_out0); write_4(12, 8, sx + 16, b_out1);
      write_4(16, 16, sx, b_out0); write_4(24, 16, sx + 16, b_out1);
      write_4(20, 24, sx, b_out0); write_4(28, 24, sx + 16, b_out1);
    };
    ep(acc0, 0);
    ep(acc1, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
      const int lr = int(sg) * 16 + k;
      const int gi = i0 + lr;
      if (!al_i && gi >= N) break;
      const ulong row = ulong(gi) * N_u + ulong(j);
      const bf16x4 pv_bf = *(const threadgroup bf16x4*)(C_tg + lr * 128 + int(ln_col));
      *(device bf16x4*)(pair_out + t_pair_off + row * 128ul + ulong(ln_col)) = pv_bf;
      const float4 pv = m11_bf4_to_f4(pv_bf);
      const float sum = (pv[0] + pv[1]) + (pv[2] + pv[3]);
      const float mean = simd_sum(sum) * (1.0f / 128.0f);
      const float4 d = pv - mean;
      const float sq = (d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3]);
      const float rstd = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
      const float4 normed = d * rstd;
      *(device bf16x4*)(tm_out_ln + t_pair_off + row * 128ul + ulong(ln_col)) =
          m11_f4_to_bf4(normed * tm_s + tm_o);
      if constexpr (WRITE_BIAS) {
        const float4 zv = m11_round_bf4(normed * z_s + z_o);
        float4 acc_lo = zv[0] * fw0a + zv[1] * fw1a + zv[2] * fw2a + zv[3] * fw3a;
        float4 acc_hi = zv[0] * fw0b + zv[1] * fw1b + zv[2] * fw2b + zv[3] * fw3b;
        acc_lo = float4(simd_sum(acc_lo[0]), simd_sum(acc_lo[1]), simd_sum(acc_lo[2]), simd_sum(acc_lo[3]));
        acc_hi = float4(simd_sum(acc_hi[0]), simd_sum(acc_hi[1]), simd_sum(acc_hi[2]), simd_sum(acc_hi[3]));
        if (lane < 8u) {
          const float val = (lane < 4u) ? acc_lo[lane] : acc_hi[lane - 4u];
          msa_row_bias[(t * 8ul + ulong(lane)) * M + row] = bf16(val);
        }
      }
    }
    if (j + 1 < j_end) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void m11_opm_fwd_fused_0(
    const device bf16* opm_lr [[buffer(0)]],
    const device bf16* tmp_j [[buffer(1)]],
    const device bf16* pair_in [[buffer(2)]],
    const device float* opm_inv_norm [[buffer(3)]],
    const device bf16* bf16_slab [[buffer(4)]],
    const device float* f32_slab [[buffer(5)]],
    device bf16* pair_out [[buffer(6)]],
    device bf16* tm_out_ln [[buffer(7)]],
    device bf16* msa_row_bias [[buffer(8)]],
    constant M11OpmFwdFusedParams& p [[buffer(9)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bf16 L_tg[64 * 64];
  threadgroup bf16 C_tg[64 * 128];
  m11_opm_fwd_fused_impl<false>(opm_lr, tmp_j, pair_in, opm_inv_norm, bf16_slab, f32_slab,
                                       pair_out, tm_out_ln, msa_row_bias, p, L_tg, C_tg, tg_pos, sg, lane);
}

kernel void m11_opm_fwd_fused_1(
    const device bf16* opm_lr [[buffer(0)]],
    const device bf16* tmp_j [[buffer(1)]],
    const device bf16* pair_in [[buffer(2)]],
    const device float* opm_inv_norm [[buffer(3)]],
    const device bf16* bf16_slab [[buffer(4)]],
    const device float* f32_slab [[buffer(5)]],
    device bf16* pair_out [[buffer(6)]],
    device bf16* tm_out_ln [[buffer(7)]],
    device bf16* msa_row_bias [[buffer(8)]],
    constant M11OpmFwdFusedParams& p [[buffer(9)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bf16 L_tg[64 * 64];
  threadgroup bf16 C_tg[64 * 128];
  m11_opm_fwd_fused_impl<true>(opm_lr, tmp_j, pair_in, opm_inv_norm, bf16_slab, f32_slab,
                                      pair_out, tm_out_ln, msa_row_bias, p, L_tg, C_tg, tg_pos, sg, lane);
}

)MSL";

// ============================================================================
// Parameter structs matching MSL identically
// ============================================================================
struct OpmPostParams {
  int32_t N;
  int32_t T;
  int32_t inv_norm_batched;
  int32_t write_bias;
  float eps;
  float opm_denom;
  uint64_t off_opm_b_out;
  uint64_t off_zln_s;
  uint64_t off_zln_o;
  uint64_t off_tm_ln_s;
  uint64_t off_tm_ln_o;
  uint64_t off_feat_2d_w;
};

struct PairPostOpParams {
  int32_t N;
  int32_t T;
  int32_t mode;
  int32_t mask_batched;
  int32_t rng_batched;
  int32_t use_mask_u8;
  float drop_rate;
  float eps;
  uint64_t off_b_o;
  uint64_t off_b_go;
  uint64_t off_ln_s;
  uint64_t off_ln_o;
  uint64_t off_feat_2d_w;
  uint64_t rng_key_pair_idx;
};

struct MsaPostParams {
  int32_t S;
  int32_t N;
  int32_t T;
  int32_t mask_batched;
  int32_t rng_batched;
  int32_t use_mask_u8;
  float drop_rate;
  int32_t _pad;
  uint64_t off_b_o;
  uint64_t rng_key_pair_idx;
};

struct MsaColParams {
  int32_t N;
  int32_t T;
  int32_t mask_batched;
  int32_t _pad;
  uint64_t off_gb;
};

struct PtAddResParams {
  int32_t M;
  int32_t H;
  uint64_t off_w1;
  uint64_t off_b1;
  uint64_t off_w2;
  uint64_t off_b2;
};

struct M11OpmLnLrParams {
  int32_t T;
  int32_t S;
  int32_t N;
  int32_t mask_batched;
  float eps;
  int32_t _pad;
  uint64_t off_ln_s;
  uint64_t off_ln_o;
  uint64_t off_b_lr;
  uint64_t off_w_lr;
};

struct M11OpmRightEcfParams {
  int32_t T;
  int32_t N;
  int32_t ec_tiles;
  int32_t _pad;
  uint64_t off_w_ecf;
};

struct M11OpmFwdFusedParams {
  int32_t T;
  int32_t N;
  int32_t bj;
  int32_t inv_norm_batched;
  float eps;
  int32_t _pad;
  uint64_t off_opm_b_out;
  uint64_t off_zln_s;
  uint64_t off_zln_o;
  uint64_t off_tm_ln_s;
  uint64_t off_tm_ln_o;
  uint64_t off_feat_2d_w;
};

// Runtime offset()-alignment helper for ZeroCopyPrimitive inputs.
inline mx::array EnsureEncoderAligned(
    mlx::core::metal::CommandEncoder& enc,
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
    auto* copy_pso = GetOrCompileKernel(s, "evo_trunk_ops_v3", kTrunkMslSrc,
                                        "trunk_copy_bytes");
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

// ============================================================================
// ZeroCopyPrimitive wrappers
// ============================================================================

class OpmPostLnProj8Primitive : public ZeroCopyPrimitive {
 public:
  OpmPostLnProj8Primitive(mx::Stream s, OpmPostParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureEncoderAligned(enc, stream(), inputs[0], 8, temps);
    mx::array a1 = EnsureEncoderAligned(enc, stream(), inputs[1], 8, temps);
    mx::array a2 = EnsureEncoderAligned(enc, stream(), inputs[2], 4, temps);
    mx::array a3 = EnsureEncoderAligned(enc, stream(), inputs[3], 8, temps);
    mx::array a4 = EnsureEncoderAligned(enc, stream(), inputs[4], 16, temps);
    auto* pso = GetOrCompileKernel(stream(), "evo_trunk_ops_v3", kTrunkMslSrc,
                                   "trunk_opm_post_ln_proj8");
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_input_array(a2, 2);
    enc.set_input_array(a3, 3);
    enc.set_input_array(a4, 4);
    enc.set_output_array(outputs[0], 5);
    enc.set_output_array(outputs[1], 6);
    if (p_.write_bias) {
      enc.set_output_array(outputs[2], 7);
    } else {
      mx::array dummy_out = ZeroCopyPrimitive::AllocTemp({8}, mx::bfloat16);
      enc.set_output_array(dummy_out, 7);
      temps.push_back(std::move(dummy_out));
    }
    SetBytes(enc, &p_, sizeof(p_), 8);
    const unsigned long M =
        static_cast<unsigned long>(p_.N) * static_cast<unsigned long>(p_.N);
    DispatchThreadgroups(enc, (M + 7ul) / 8ul, 1,
                         static_cast<unsigned long>(p_.T), 256, 1, 1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TrunkOpmPostLnProj8V3"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const OpmPostLnProj8Primitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  OpmPostParams p_;
};

class PairLnProj8Primitive : public ZeroCopyPrimitive {
 public:
  PairLnProj8Primitive(mx::Stream s, OpmPostParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureEncoderAligned(enc, stream(), inputs[0], 8, temps);
    mx::array a1 = EnsureEncoderAligned(enc, stream(), inputs[1], 8, temps);
    mx::array a2 = EnsureEncoderAligned(enc, stream(), inputs[2], 16, temps);
    auto* pso = GetOrCompileKernel(stream(), "evo_trunk_ops_v3", kTrunkMslSrc,
                                   "trunk_pair_ln_proj8");
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_input_array(a2, 2);
    enc.set_output_array(outputs[0], 3);
    SetBytes(enc, &p_, sizeof(p_), 4);
    const unsigned long M =
        static_cast<unsigned long>(p_.N) * static_cast<unsigned long>(p_.N);
    DispatchThreadgroups(enc, (M + 7ul) / 8ul, 1,
                         static_cast<unsigned long>(p_.T), 256, 1, 1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TrunkPairLnProj8V3"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const PairLnProj8Primitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  OpmPostParams p_;
};

class PairOnlyOpmBiasLnPrimitive : public ZeroCopyPrimitive {
 public:
  PairOnlyOpmBiasLnPrimitive(mx::Stream s, OpmPostParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureEncoderAligned(enc, stream(), inputs[0], 8, temps);
    mx::array a1 = EnsureEncoderAligned(enc, stream(), inputs[1], 16, temps);
    auto* pso = GetOrCompileKernel(stream(), "evo_trunk_ops_v3", kTrunkMslSrc,
                                   "trunk_pair_only_opm_bias_ln");
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_output_array(outputs[0], 2);
    enc.set_output_array(outputs[1], 3);
    SetBytes(enc, &p_, sizeof(p_), 4);
    const unsigned long M =
        static_cast<unsigned long>(p_.N) * static_cast<unsigned long>(p_.N);
    DispatchThreadgroups(enc, (M + 7ul) / 8ul, 1,
                         static_cast<unsigned long>(p_.T), 256, 1, 1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TrunkPairOnlyOpmBiasLnV3"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const PairOnlyOpmBiasLnPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  OpmPostParams p_;
};

class PairPostOpPrimitive : public ZeroCopyPrimitive {
 public:
  PairPostOpPrimitive(mx::Stream s, PairPostOpParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureEncoderAligned(enc, stream(), inputs[0], 8, temps);
    mx::array a1 = EnsureEncoderAligned(enc, stream(), inputs[1], 8, temps);
    mx::array a2 = EnsureEncoderAligned(enc, stream(), inputs[2], 8, temps);
    mx::array a3 = EnsureEncoderAligned(enc, stream(), inputs[3], 2, temps);
    mx::array a4 = EnsureEncoderAligned(enc, stream(), inputs[4], 8, temps);
    mx::array a5 = EnsureEncoderAligned(enc, stream(), inputs[5], 16, temps);
    mx::array a6 = EnsureEncoderAligned(enc, stream(), inputs[6], 4, temps);
    const char* kname = p_.mode == 0   ? "trunk_pair_post_m0"
                        : p_.mode == 1 ? "trunk_pair_post_m1"
                        : p_.mode == 2 ? "trunk_pair_post_m2"
                                       : "trunk_pair_post_m3";
    auto* pso =
        GetOrCompileKernel(stream(), "evo_trunk_ops_v4", kTrunkMslSrc, kname);
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_input_array(a2, 2);
    enc.set_input_array(a3, 3);
    enc.set_input_array(a4, 4);
    enc.set_input_array(a5, 5);
    enc.set_input_array(a6, 6);
    enc.set_output_array(outputs[0], 7);
    enc.set_output_array(outputs[1], 8);
    if (p_.mode == 1 || p_.mode == 2) {
      enc.set_output_array(outputs[2], 9);
      SetBytes(enc, &p_, sizeof(p_), 10);
    } else {
      SetBytes(enc, &p_, sizeof(p_), 9);
    }
    if (p_.mode == 2 || p_.mode == 3) {
      // 2D 8x8 tiled (i, j) launch.
      const unsigned long tiles_n =
          (static_cast<unsigned long>(p_.N) + 7ul) / 8ul;
      DispatchThreadgroups(enc, tiles_n, tiles_n,
                           static_cast<unsigned long>(p_.T), 256, 1, 1);
    } else {
      const unsigned long M =
          static_cast<unsigned long>(p_.N) * static_cast<unsigned long>(p_.N);
      DispatchThreadgroups(enc, (M + 7ul) / 8ul, 1,
                           static_cast<unsigned long>(p_.T), 256, 1, 1);
    }
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TrunkPairPostOpV4"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const PairPostOpPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  PairPostOpParams p_;
};

class MsaDropResAddPrimitive : public ZeroCopyPrimitive {
 public:
  MsaDropResAddPrimitive(mx::Stream s, MsaPostParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureEncoderAligned(enc, stream(), inputs[0], 8, temps);
    mx::array a1 = EnsureEncoderAligned(enc, stream(), inputs[1], 8, temps);
    mx::array a2 = EnsureEncoderAligned(enc, stream(), inputs[2], 2, temps);
    mx::array a3 = EnsureEncoderAligned(enc, stream(), inputs[3], 16, temps);
    mx::array a4 = EnsureEncoderAligned(enc, stream(), inputs[4], 4, temps);
    auto* pso = GetOrCompileKernel(stream(), "evo_trunk_ops_v3", kTrunkMslSrc,
                                   "trunk_msa_drop_res_add");
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_input_array(a2, 2);
    enc.set_input_array(a3, 3);
    enc.set_input_array(a4, 4);
    enc.set_output_array(outputs[0], 5);
    SetBytes(enc, &p_, sizeof(p_), 6);
    const unsigned long work = static_cast<unsigned long>(p_.S) *
                               static_cast<unsigned long>(p_.N) * 64ul;
    DispatchThreadgroups(enc, (work + 255ul) / 256ul, 1,
                         static_cast<unsigned long>(p_.T), 256, 1, 1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TrunkMsaDropResAddV3"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const MsaDropResAddPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  MsaPostParams p_;
};

class MsaCol1GatePrimitive : public ZeroCopyPrimitive {
 public:
  MsaCol1GatePrimitive(mx::Stream s, MsaColParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureEncoderAligned(enc, stream(), inputs[0], 8, temps);
    mx::array a1 = EnsureEncoderAligned(enc, stream(), inputs[1], 8, temps);
    auto* pso = GetOrCompileKernel(stream(), "evo_trunk_ops_v3", kTrunkMslSrc,
                                   "trunk_msa_col1_gate");
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_output_array(outputs[0], 2);
    SetBytes(enc, &p_, sizeof(p_), 3);
    const unsigned long work = static_cast<unsigned long>(p_.N) * 64ul;
    DispatchThreadgroups(enc, (work + 255ul) / 256ul, 1,
                         static_cast<unsigned long>(p_.T), 256, 1, 1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TrunkMsaCol1GateV3"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const MsaCol1GatePrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  MsaColParams p_;
};

class MsaCol2CollapsePrimitive : public ZeroCopyPrimitive {
 public:
  MsaCol2CollapsePrimitive(mx::Stream s, MsaColParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureEncoderAligned(enc, stream(), inputs[0], 2, temps);
    mx::array a1 = EnsureEncoderAligned(enc, stream(), inputs[1], 2, temps);
    mx::array a2 = EnsureEncoderAligned(enc, stream(), inputs[2], 2, temps);
    auto* pso = GetOrCompileKernel(stream(), "evo_trunk_ops_v3", kTrunkMslSrc,
                                   "trunk_msa_col2_collapse");
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_input_array(a2, 2);
    enc.set_output_array(outputs[0], 3);
    SetBytes(enc, &p_, sizeof(p_), 4);
    const unsigned long total = static_cast<unsigned long>(p_.N) * 8ul;
    DispatchThreadgroups(enc, (total + 7ul) / 8ul, 1,
                         static_cast<unsigned long>(p_.T), 256, 1, 1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TrunkMsaCol2CollapseV3"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const MsaCol2CollapsePrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  MsaColParams p_;
};

class PairTransAddResC128Primitive : public ZeroCopyPrimitive {
 public:
  PairTransAddResC128Primitive(mx::Stream s, PtAddResParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureEncoderAligned(enc, stream(), inputs[0], 8, temps);
    mx::array a1 = EnsureEncoderAligned(enc, stream(), inputs[1], 8, temps);
    mx::array a2 = EnsureEncoderAligned(enc, stream(), inputs[2], 8, temps);
    const bool align_m = ((p_.M & 63) == 0);
    auto* pso = GetOrCompileKernel(
        stream(), "evo_trunk_pt_addres_v1", kNaxPtAddResSrc,
        align_m ? "trunk_pt_addres_c128_am" : "trunk_pt_addres_c128");
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_input_array(a2, 2);
    enc.set_output_array(outputs[0], 3);
    SetBytes(enc, &p_, sizeof(p_), 4);
    const unsigned long tiles_m =
        static_cast<unsigned long>((p_.M + 63) / 64);
    DispatchThreadgroups(enc, tiles_m, 1, 1, 128, 1, 1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "TrunkPairTransAddResC128"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const PairTransAddResC128Primitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  PtAddResParams p_;
};

class M11OpmLnLrMaskPrimitive : public ZeroCopyPrimitive {
 public:
  M11OpmLnLrMaskPrimitive(mx::Stream s, M11OpmLnLrParams p, bool save_ln)
      : ZeroCopyPrimitive(s), p_(p), save_ln_(save_ln) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureEncoderAligned(enc, stream(), inputs[0], 8, temps);
    mx::array a1 = EnsureEncoderAligned(enc, stream(), inputs[1], 2, temps);
    mx::array a2 = EnsureEncoderAligned(enc, stream(), inputs[2], 8, temps);
    mx::array a3 = EnsureEncoderAligned(enc, stream(), inputs[3], 16, temps);
    auto* pso = GetOrCompileKernel(
        stream(), "evo_m11_opm_fwd_v3", kM11MsaOpmFwdMslSrc,
        save_ln_ ? "m11_opm_ln_lr_mask_1" : "m11_opm_ln_lr_mask_0");
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_input_array(a2, 2);
    enc.set_input_array(a3, 3);
    enc.set_output_array(outputs[0], 4);
    if (save_ln_) {
      enc.set_output_array(outputs[1], 5);
    } else {
      mx::array dummy = ZeroCopyPrimitive::AllocTemp({8}, mx::bfloat16);
      enc.set_output_array(dummy, 5);
      temps.push_back(std::move(dummy));
    }
    SetBytes(enc, &p_, sizeof(p_), 6);
    const unsigned long rows = static_cast<unsigned long>(p_.T) *
                               static_cast<unsigned long>(p_.S) *
                               static_cast<unsigned long>(p_.N);
    DispatchThreadgroups(enc, (rows + 31ul) / 32ul, 1, 1, 128, 1, 1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "M11OpmLnLrMask"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const M11OpmLnLrMaskPrimitive*>(&other);
    return o && save_ln_ == o->save_ln_ &&
           std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  M11OpmLnLrParams p_;
  bool save_ln_;
};

class M11OpmRightEcfTPrimitive : public ZeroCopyPrimitive {
 public:
  M11OpmRightEcfTPrimitive(mx::Stream s, M11OpmRightEcfParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureEncoderAligned(enc, stream(), inputs[0], 8, temps);
    mx::array a1 = EnsureEncoderAligned(enc, stream(), inputs[1], 8, temps);
    auto* pso = GetOrCompileKernel(stream(), "evo_m11_opm_fwd_v3",
                                   kM11MsaOpmFwdMslSrc, "m11_opm_right_ecf_t");
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_output_array(outputs[0], 2);
    SetBytes(enc, &p_, sizeof(p_), 3);
    const unsigned long j_tiles = (static_cast<unsigned long>(p_.N) + 31ul) / 32ul;
    const unsigned long gx = 32ul / static_cast<unsigned long>(p_.ec_tiles);
    DispatchThreadgroups(enc, gx, j_tiles,
                         static_cast<unsigned long>(p_.T) * 2ul, 128, 1, 1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "M11OpmRightEcfT"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const M11OpmRightEcfTPrimitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  M11OpmRightEcfParams p_;
};

class M11OpmFwdFusedPrimitive : public ZeroCopyPrimitive {
 public:
  M11OpmFwdFusedPrimitive(mx::Stream s, M11OpmFwdFusedParams p, bool write_bias)
      : ZeroCopyPrimitive(s), p_(p), write_bias_(write_bias) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureEncoderAligned(enc, stream(), inputs[0], 8, temps);
    mx::array a1 = EnsureEncoderAligned(enc, stream(), inputs[1], 8, temps);
    mx::array a2 = EnsureEncoderAligned(enc, stream(), inputs[2], 8, temps);
    mx::array a3 = EnsureEncoderAligned(enc, stream(), inputs[3], 4, temps);
    mx::array a4 = EnsureEncoderAligned(enc, stream(), inputs[4], 8, temps);
    mx::array a5 = EnsureEncoderAligned(enc, stream(), inputs[5], 16, temps);
    auto* pso = GetOrCompileKernel(
        stream(), "evo_m11_opm_fwd_v3", kM11MsaOpmFwdMslSrc,
        write_bias_ ? "m11_opm_fwd_fused_1" : "m11_opm_fwd_fused_0");
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_input_array(a2, 2);
    enc.set_input_array(a3, 3);
    enc.set_input_array(a4, 4);
    enc.set_input_array(a5, 5);
    enc.set_output_array(outputs[0], 6);
    enc.set_output_array(outputs[1], 7);
    if (write_bias_) {
      enc.set_output_array(outputs[2], 8);
    } else {
      mx::array dummy = ZeroCopyPrimitive::AllocTemp({8}, mx::bfloat16);
      enc.set_output_array(dummy, 8);
      temps.push_back(std::move(dummy));
    }
    SetBytes(enc, &p_, sizeof(p_), 9);
    const unsigned long gx =
        (static_cast<unsigned long>(p_.N) + static_cast<unsigned long>(p_.bj) - 1ul) /
        static_cast<unsigned long>(p_.bj);
    const unsigned long gy = (static_cast<unsigned long>(p_.N) + 63ul) / 64ul;
    DispatchThreadgroups(enc, gx, gy, static_cast<unsigned long>(p_.T),
                         128, 1, 1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "M11OpmFwdFused"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const M11OpmFwdFusedPrimitive*>(&other);
    return o && write_bias_ == o->write_bias_ &&
           std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  M11OpmFwdFusedParams p_;
  bool write_bias_;
};

mx::Shape PairShape(bool batched, int T, int N) {
  return batched ? mx::Shape{T, N, N, kEvoTrunkCz}
                 : mx::Shape{N, N, kEvoTrunkCz};
}
inline mx::Shape MsaShape(bool batched, int T, int S, int N) {
  return batched ? mx::Shape{T, S, N, kEvoTrunkCm}
                 : mx::Shape{S, N, kEvoTrunkCm};
}
inline mx::Shape BiasShape(bool batched, int T, int H, int N) {
  return batched ? mx::Shape{T, H, N, N} : mx::Shape{H, N, N};
}

inline bool IsBatchedLeadingGt1(const mx::array& a, int expected_batched_ndim) {
  return a.ndim() == static_cast<size_t>(expected_batched_ndim) &&
         a.shape(0) > 1;
}

inline bool IsRngBatched(const mx::array& rng_b) {
  return rng_b.ndim() == 3 && rng_b.shape(0) > 1;
}

std::vector<mx::array> RunOpmPost(const mx::array& pair_in,
                                  const mx::array& opm_raw,
                                  const mx::array& opm_inv_norm,
                                  const mx::array& bf16_slab,
                                  const mx::array& f32_slab,
                                  bool batched, int T, int N, float eps,
                                  int64_t b_bf16, int64_t b_f32,
                                  bool write_bias) {
  OpmPostParams p{};
  p.N = N;
  p.T = T;
  p.inv_norm_batched =
      (batched && opm_inv_norm.ndim() == 3 && opm_inv_norm.shape(0) > 1) ? 1 : 0;
  p.write_bias = write_bias ? 1 : 0;
  p.eps = eps;
  p.opm_denom = 1e-3f;
  p.off_opm_b_out = static_cast<uint64_t>(b_f32 + kEvoF32Off.opm_b_out);
  p.off_zln_s = static_cast<uint64_t>(b_f32 + kEvoF32Off.msa_row_zln_s);
  p.off_zln_o = static_cast<uint64_t>(b_f32 + kEvoF32Off.msa_row_zln_o);
  p.off_tm_ln_s = static_cast<uint64_t>(b_f32 + kEvoF32Off.tm_out_in_ln_s);
  p.off_tm_ln_o = static_cast<uint64_t>(b_f32 + kEvoF32Off.tm_out_in_ln_o);
  p.off_feat_2d_w =
      static_cast<uint64_t>(b_bf16 + kEvoBf16Off.msa_row_feat_2d_w);
  auto stream = mx::default_stream(mx::Device::gpu);
  auto ps = PairShape(batched, T, N);
  if (write_bias) {
    return mx::array::make_arrays(
        {ps, ps, BiasShape(batched, T, kEvoTrunkHmsa, N)},
        {mx::bfloat16, mx::bfloat16, mx::bfloat16},
        std::make_shared<OpmPostLnProj8Primitive>(stream, p),
        {mx::contiguous(pair_in), mx::contiguous(opm_raw),
         mx::contiguous(opm_inv_norm), bf16_slab, f32_slab});
  }
  return mx::array::make_arrays(
      {ps, ps}, {mx::bfloat16, mx::bfloat16},
      std::make_shared<OpmPostLnProj8Primitive>(stream, p),
      {mx::contiguous(pair_in), mx::contiguous(opm_raw),
       mx::contiguous(opm_inv_norm), bf16_slab, f32_slab});
}

mx::array RunPairLnProj8(const mx::array& pair_in,
                         const mx::array& bf16_slab,
                         const mx::array& f32_slab,
                         bool batched, int T, int N, float eps,
                         int64_t b_bf16, int64_t b_f32) {
  OpmPostParams p{};
  p.N = N;
  p.T = T;
  p.eps = eps;
  p.off_zln_s = static_cast<uint64_t>(b_f32 + kEvoF32Off.msa_row_zln_s);
  p.off_zln_o = static_cast<uint64_t>(b_f32 + kEvoF32Off.msa_row_zln_o);
  p.off_feat_2d_w =
      static_cast<uint64_t>(b_bf16 + kEvoBf16Off.msa_row_feat_2d_w);
  auto stream = mx::default_stream(mx::Device::gpu);
  return mx::array::make_arrays(
      {BiasShape(batched, T, kEvoTrunkHmsa, N)}, {mx::bfloat16},
      std::make_shared<PairLnProj8Primitive>(stream, p),
      {mx::contiguous(pair_in), bf16_slab, f32_slab})[0];
}

std::vector<mx::array> RunPairOnlyOpmBiasLn(const mx::array& pair_in,
                                            const mx::array& f32_slab,
                                            bool batched, int T, int N,
                                            float eps, float opm_denom,
                                            int64_t b_f32) {
  OpmPostParams p{};
  p.N = N;
  p.T = T;
  p.eps = eps;
  p.opm_denom = opm_denom;
  p.off_opm_b_out = static_cast<uint64_t>(b_f32 + kEvoF32Off.opm_b_out);
  p.off_tm_ln_s = static_cast<uint64_t>(b_f32 + kEvoF32Off.tm_out_in_ln_s);
  p.off_tm_ln_o = static_cast<uint64_t>(b_f32 + kEvoF32Off.tm_out_in_ln_o);
  auto stream = mx::default_stream(mx::Device::gpu);
  auto ps = PairShape(batched, T, N);
  return mx::array::make_arrays(
      {ps, ps}, {mx::bfloat16, mx::bfloat16},
      std::make_shared<PairOnlyOpmBiasLnPrimitive>(stream, p),
      {mx::contiguous(pair_in), f32_slab});
}

std::vector<mx::array> RunPairPost(
    int mode, bool batched, int T, int N, float drop_rate, float eps,
    const mx::array& pair_in, const mx::array& out_pre,
    const mx::array& gate_pre, const mx::array& row_valid,
    const mx::array& bf16_slab, const mx::array& f32_slab,
    const mx::array& rng_or_mask, bool use_mask_u8, uint64_t off_b_o,
    uint64_t off_b_go, uint64_t off_ln_s, uint64_t off_ln_o,
    uint64_t off_feat_2d_w, uint64_t slot_idx) {
  PairPostOpParams p{};
  p.N = N;
  p.T = T;
  p.mode = mode;
  p.mask_batched = (batched && IsBatchedLeadingGt1(row_valid, 2)) ? 1 : 0;
  p.rng_batched = (!use_mask_u8 && batched && IsRngBatched(rng_or_mask)) ? 1 : 0;
  p.use_mask_u8 = use_mask_u8 ? 1 : 0;
  p.drop_rate = drop_rate;
  p.eps = eps;
  p.off_b_o = off_b_o;
  p.off_b_go = off_b_go;
  p.off_ln_s = off_ln_s;
  p.off_ln_o = off_ln_o;
  p.off_feat_2d_w = off_feat_2d_w;
  p.rng_key_pair_idx = slot_idx;
  auto stream = mx::default_stream(mx::Device::gpu);
  auto ps = PairShape(batched, T, N);
  mx::array rng_c = mx::contiguous(rng_or_mask);
  if (mode == 1 || mode == 2) {
    return mx::array::make_arrays(
        {ps, ps, BiasShape(batched, T, kEvoTrunkHtri, N)},
        {mx::bfloat16, mx::bfloat16, mx::bfloat16},
        std::make_shared<PairPostOpPrimitive>(stream, p),
        {mx::contiguous(pair_in), mx::contiguous(out_pre),
         mx::contiguous(gate_pre), mx::contiguous(row_valid), bf16_slab,
         f32_slab, rng_c});
  }
  return mx::array::make_arrays(
      {ps, ps}, {mx::bfloat16, mx::bfloat16},
      std::make_shared<PairPostOpPrimitive>(stream, p),
      {mx::contiguous(pair_in), mx::contiguous(out_pre),
       mx::contiguous(gate_pre), mx::contiguous(row_valid), bf16_slab,
       f32_slab, rng_c});
}

inline mx::array SlicePairDropMaskSite(const mx::array& masks_u8, int T, int N,
                                       int site) {
  return mx::contiguous(mx::reshape(
      mx::slice(masks_u8, {0, site, 0, 0}, {T, site + 1, N, 128}),
      {T, N, 128}));
}

inline mx::array SliceRngKeySite(const mx::array& rng_b, int T, bool batched,
                                 int slot) {
  if (rng_b.size() < 20u) {
    return mx::zeros(batched ? mx::Shape{T, 2} : mx::Shape{2}, mx::uint32);
  }
  if (batched && IsRngBatched(rng_b)) {
    return mx::contiguous(mx::reshape(
        mx::slice(rng_b, {0, slot, 0}, {T, slot + 1, 2}), {T, 2}));
  }
  if (rng_b.ndim() == 3) {
    return mx::contiguous(mx::reshape(
        mx::slice(rng_b, {0, slot, 0}, {1, slot + 1, 2}), {2}));
  }
  if (rng_b.ndim() == 2) {
    return mx::contiguous(mx::reshape(
        mx::slice(rng_b, {slot, 0}, {slot + 1, 2}), {2}));
  }
  mx::array flat = mx::reshape(rng_b, {static_cast<mx::ShapeElem>(rng_b.size())});
  return mx::contiguous(
      mx::slice(flat, {slot * 2}, {slot * 2 + 2}));
}

struct TrunkLoopScratch {
  std::optional<mx::array> dummy_bf16;
  std::optional<mx::array> dummy_u32;
  std::optional<mx::array> empty_bf16;
  std::optional<mx::array> zero_bf16_scalar;
  std::optional<mx::array> mc_zero_bias;
  std::optional<mx::array> opm_b_lr_all;
  std::optional<mx::array> mc_b_o_all;
};

mx::array RunMsaDropResAdd(bool batched, int T, int S, int N, float drop_rate,
                           const mx::array& msa_in, const mx::array& out_pre,
                           const mx::array& row_valid,
                           const mx::array& f32_slab,
                           const mx::array& rng_or_mask, uint64_t off_b_o,
                           uint64_t slot_idx, bool use_mask_u8 = false) {
  MsaPostParams p{};
  p.S = S;
  p.N = N;
  p.T = T;
  p.mask_batched = (batched && IsBatchedLeadingGt1(row_valid, 2)) ? 1 : 0;
  p.rng_batched = (!use_mask_u8 && batched && IsRngBatched(rng_or_mask)) ? 1 : 0;
  p.use_mask_u8 = use_mask_u8 ? 1 : 0;
  p.drop_rate = drop_rate;
  p.off_b_o = off_b_o;
  p.rng_key_pair_idx = slot_idx;
  auto stream = mx::default_stream(mx::Device::gpu);
  return mx::array::make_arrays(
      {MsaShape(batched, T, S, N)}, {mx::bfloat16},
      std::make_shared<MsaDropResAddPrimitive>(stream, p),
      {mx::contiguous(msa_in), mx::contiguous(out_pre),
       mx::contiguous(row_valid), f32_slab, mx::contiguous(rng_or_mask)})[0];
}

mx::array RunMsaCol1Gate(bool batched, int T, int N, const mx::array& qkvg,
                         const mx::array& bf16_slab, uint64_t off_gb) {
  MsaColParams p{N, T, 0, 0, off_gb};
  auto stream = mx::default_stream(mx::Device::gpu);
  return mx::array::make_arrays(
      {MsaShape(batched, T, 1, N)}, {mx::bfloat16},
      std::make_shared<MsaCol1GatePrimitive>(stream, p),
      {mx::contiguous(qkvg), bf16_slab})[0];
}

mx::array RunMsaCol2Collapse(bool batched, int T, int N, const mx::array& qkvg,
                             const mx::array& msa_mask_bf16,
                             const mx::array& bf16_slab, uint64_t off_gb) {
  MsaColParams p{};
  p.N = N;
  p.T = T;
  p.mask_batched = (batched && IsBatchedLeadingGt1(msa_mask_bf16, 3)) ? 1 : 0;
  p.off_gb = off_gb;
  auto stream = mx::default_stream(mx::Device::gpu);
  return mx::array::make_arrays(
      {MsaShape(batched, T, 2, N)}, {mx::bfloat16},
      std::make_shared<MsaCol2CollapsePrimitive>(stream, p),
      {mx::contiguous(qkvg), mx::contiguous(msa_mask_bf16), bf16_slab})[0];
}

mx::array RunPairTransAddResC128(bool batched, int T, int N,
                                 const mx::array& pt_ln,
                                 const mx::array& bf16_slab,
                                 const mx::array& pair_in, int64_t b_bf16) {
  PtAddResParams p{};
  p.M = T * N * N;
  p.H = kEvoTrunkHpt;
  p.off_w1 = static_cast<uint64_t>(b_bf16 + kEvoBf16Off.pair_trans_w1);
  p.off_b1 = static_cast<uint64_t>(b_bf16 + kEvoBf16Off.pair_trans_b1);
  p.off_w2 = static_cast<uint64_t>(b_bf16 + kEvoBf16Off.pair_trans_w2);
  p.off_b2 = static_cast<uint64_t>(b_bf16 + kEvoBf16Off.pair_trans_b2);
  auto stream = mx::default_stream(mx::Device::gpu);
  auto out2d = mx::array::make_arrays(
      {mx::Shape{p.M, kEvoTrunkCz}}, {mx::bfloat16},
      std::make_shared<PairTransAddResC128Primitive>(stream, p),
      {mx::contiguous(mx::reshape(pt_ln, {p.M, kEvoTrunkCz})), bf16_slab,
       mx::contiguous(mx::reshape(pair_in, {p.M, kEvoTrunkCz}))})[0];
  return mx::reshape(out2d, PairShape(batched, T, N));
}

// Wave M11-1 helpers (S=2 lossless fused OPM fwd and MC2+MT fwd).
std::vector<mx::array> RunM11OpmFwdS2(
    const mx::array& msa, const mx::array& pair_in,
    const mx::array& msa_mask_bf16, const mx::array& opm_inv_norm,
    const mx::array& bf16_slab, const mx::array& f32_slab,
    bool batched, int T, int N, float eps, int64_t b_bf16, int64_t b_f32,
    bool write_bias, bool save_tape) {
  auto stream = mx::default_stream(mx::Device::gpu);
  const bool mask_batched =
      (batched && IsBatchedLeadingGt1(msa_mask_bf16, 3));
  M11OpmLnLrParams lp{};
  lp.T = T;
  lp.S = 2;
  lp.N = N;
  lp.mask_batched = mask_batched ? 1 : 0;
  lp.eps = eps;
  lp.off_ln_s = static_cast<uint64_t>(b_f32 + kEvoF32Off.opm_ln_s);
  lp.off_ln_o = static_cast<uint64_t>(b_f32 + kEvoF32Off.opm_ln_o);
  lp.off_b_lr = static_cast<uint64_t>(b_f32 + kEvoF32Off.opm_b_lr);
  lp.off_w_lr = static_cast<uint64_t>(b_bf16 + kEvoBf16Off.opm_w_lr);
  mx::Shape lr_shape = batched ? mx::Shape{T, 2, N, 2 * kEvoTrunkCopm}
                               : mx::Shape{2, N, 2 * kEvoTrunkCopm};
  mx::Shape ln_shape = MsaShape(batched, T, 2, N);
  auto lr_out = mx::array::make_arrays(
      save_tape ? std::vector<mx::Shape>{lr_shape, ln_shape}
                : std::vector<mx::Shape>{lr_shape},
      save_tape ? std::vector<mx::Dtype>{mx::bfloat16, mx::bfloat16}
                : std::vector<mx::Dtype>{mx::bfloat16},
      std::make_shared<M11OpmLnLrMaskPrimitive>(stream, lp, save_tape),
      {mx::contiguous(msa), mx::contiguous(msa_mask_bf16), bf16_slab, f32_slab});
  mx::array opm_lr = lr_out[0];

  M11OpmRightEcfParams rp{};
  rp.T = T;
  rp.N = N;
  rp.ec_tiles = M11OpmRightEcTiles();
  rp.off_w_ecf = static_cast<uint64_t>(b_bf16 + kEvoBf16Off.opm_out_w_ecf);
  mx::array tmp_j = mx::array::make_arrays(
      {mx::Shape{T, N, 2 * kEvoTrunkCopm, kEvoTrunkCz}}, {mx::bfloat16},
      std::make_shared<M11OpmRightEcfTPrimitive>(stream, rp),
      {opm_lr, bf16_slab})[0];

  M11OpmFwdFusedParams fp{};
  fp.T = T;
  fp.N = N;
  fp.bj = M11OpmFwdBj(T, N);
  fp.inv_norm_batched =
      (batched && opm_inv_norm.ndim() == 3 && opm_inv_norm.shape(0) > 1) ? 1 : 0;
  fp.eps = eps;
  fp.off_opm_b_out = static_cast<uint64_t>(b_f32 + kEvoF32Off.opm_b_out);
  fp.off_zln_s = static_cast<uint64_t>(b_f32 + kEvoF32Off.msa_row_zln_s);
  fp.off_zln_o = static_cast<uint64_t>(b_f32 + kEvoF32Off.msa_row_zln_o);
  fp.off_tm_ln_s = static_cast<uint64_t>(b_f32 + kEvoF32Off.tm_out_in_ln_s);
  fp.off_tm_ln_o = static_cast<uint64_t>(b_f32 + kEvoF32Off.tm_out_in_ln_o);
  fp.off_feat_2d_w =
      static_cast<uint64_t>(b_bf16 + kEvoBf16Off.msa_row_feat_2d_w);
  auto ps = PairShape(batched, T, N);
  auto opm_out = mx::array::make_arrays(
      write_bias
          ? std::vector<mx::Shape>{ps, ps, BiasShape(batched, T, kEvoTrunkHmsa, N)}
          : std::vector<mx::Shape>{ps, ps},
      write_bias ? std::vector<mx::Dtype>{mx::bfloat16, mx::bfloat16, mx::bfloat16}
                 : std::vector<mx::Dtype>{mx::bfloat16, mx::bfloat16},
      std::make_shared<M11OpmFwdFusedPrimitive>(stream, fp, write_bias),
      {opm_lr, tmp_j, mx::contiguous(pair_in), mx::contiguous(opm_inv_norm),
       bf16_slab, f32_slab});
  // Returns {pair_out, tm_out_ln, [msa_row_bias,] opm_lr, [ln_msa_opm]}
  std::vector<mx::array> res;
  res.push_back(opm_out[0]);
  res.push_back(opm_out[1]);
  if (write_bias) res.push_back(opm_out[2]);
  res.push_back(opm_lr);
  if (save_tape) res.push_back(lr_out[1]);
  return res;
}

// Bilinear OPM contraction supporting unbatched [S, N, 256] and batched
// [T, S, N, 256]. Returns (opm_raw, lr_masked).
std::pair<mx::array, mx::array> ComputeOpmRaw(
    const mx::array& ln_msa, const mx::array& msa_mask_bf16,
    const mx::array& bf16_slab, const mx::array& f32_slab,
    bool batched, int T, int S, int N, int64_t block_idx, int64_t b_bf16,
    int64_t b_f32, const TrunkLoopScratch* scratch) {
  mx::array w_lr = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.opm_w_lr,
                             {kEvoTrunkCm, 2 * kEvoTrunkCopm});
  mx::array b_lr =
      (scratch && scratch->opm_b_lr_all.has_value())
          ? mx::reshape(
                mx::slice(*scratch->opm_b_lr_all,
                          {static_cast<mx::ShapeElem>(block_idx), 0},
                          {static_cast<mx::ShapeElem>(block_idx + 1),
                           2 * kEvoTrunkCopm}),
                {2 * kEvoTrunkCopm})
          : mx::astype(
                SliceF32(f32_slab, b_f32, kEvoF32Off.opm_b_lr,
                         {2 * kEvoTrunkCopm}),
                mx::bfloat16);
  mx::array w_ecf =
      SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.opm_out_w_ecf,
                {kEvoTrunkCopm, kEvoTrunkCopm * kEvoTrunkCz});

  const int total_sn = T * S * N;
  mx::array lr = mx::addmm(
      b_lr, mx::reshape(ln_msa, {total_sn, kEvoTrunkCm}), w_lr, 1.0f, 1.0f);
  const int mask_t =
      (batched && msa_mask_bf16.ndim() == 3) ? msa_mask_bf16.shape(0) : 1;
  mx::array lr_4d = mx::multiply(
      mx::reshape(lr, {T, S, N, 2 * kEvoTrunkCopm}),
      mx::reshape(msa_mask_bf16, {mask_t, S, N, 1}));
  mx::array lr_out =
      batched ? lr_4d : mx::reshape(lr_4d, {S, N, 2 * kEvoTrunkCopm});

  mx::array left = mx::slice(lr_4d, {0, 0, 0, 0}, {T, S, N, kEvoTrunkCopm});
  mx::array right =
      mx::slice(lr_4d, {0, 0, 0, kEvoTrunkCopm}, {T, S, N, 2 * kEvoTrunkCopm});

  if (S <= 8) {
    mx::array tmp = mx::matmul(
        mx::reshape(right, {total_sn, kEvoTrunkCopm}), w_ecf);
    tmp = mx::reshape(tmp, {T, S, N, kEvoTrunkCopm, kEvoTrunkCz});
    if (T == 1) {
      mx::array tmp_2d = mx::reshape(
          mx::transpose(tmp, {0, 1, 3, 2, 4}),
          {static_cast<int>(S * kEvoTrunkCopm),
           static_cast<int>(N * kEvoTrunkCz)});
      mx::array left_2d =
          (S == 1) ? mx::reshape(left, {N, kEvoTrunkCopm})
                   : mx::reshape(mx::transpose(left, {0, 2, 1, 3}),
                                 {N, static_cast<int>(S * kEvoTrunkCopm)});
      mx::array raw = mx::matmul(left_2d, tmp_2d);
      return {mx::reshape(raw, PairShape(batched, 1, N)), lr_out};
    }
    mx::array tmp_3d = mx::reshape(
        mx::transpose(tmp, {0, 1, 3, 2, 4}),
        {T, static_cast<int>(S * kEvoTrunkCopm),
         static_cast<int>(N * kEvoTrunkCz)});
    mx::array left_3d =
        (S == 1) ? mx::reshape(left, {T, N, kEvoTrunkCopm})
                 : mx::reshape(mx::transpose(left, {0, 2, 1, 3}),
                               {T, N, static_cast<int>(S * kEvoTrunkCopm)});
    mx::array raw = mx::matmul(left_3d, tmp_3d);
    return {mx::reshape(raw, {T, N, N, kEvoTrunkCz}), lr_out};
  }

  // General S > 8 chunked outer-product mean: [N_i, 32, S] @ [S, N_j, 32]
  mx::array w_flat = mx::reshape(
      mx::transpose(mx::reshape(w_ecf, {kEvoTrunkCopm, kEvoTrunkCopm, kEvoTrunkCz}),
                    {1, 0, 2}),
      {kEvoTrunkCopm * kEvoTrunkCopm, kEvoTrunkCz});
  mx::array r_3d = mx::reshape(right, {T, S, static_cast<int>(N * kEvoTrunkCopm)});
  std::vector<mx::array> chunks;
  for (int i0 = 0; i0 < N; i0 += 64) {
    int i1 = std::min(i0 + 64, N);
    int ni = i1 - i0;
    mx::array lc = mx::slice(left, {0, 0, i0, 0}, {T, S, i1, kEvoTrunkCopm});
    mx::array l_3d = mx::reshape(mx::transpose(lc, {0, 2, 3, 1}),
                                 {T, static_cast<int>(ni * kEvoTrunkCopm), S});
    mx::array outer = mx::matmul(l_3d, r_3d);  // [T, ni * 32, N * 32]
    outer = mx::reshape(
        mx::transpose(mx::reshape(outer, {T, ni, kEvoTrunkCopm, N, kEvoTrunkCopm}),
                      {0, 1, 3, 2, 4}),
        {T * ni * N, kEvoTrunkCopm * kEvoTrunkCopm});
    chunks.push_back(mx::reshape(mx::matmul(outer, w_flat),
                                 {T, ni, N, kEvoTrunkCz}));
  }
  mx::array raw4 = chunks.size() == 1 ? chunks[0] : mx::concatenate(chunks, 1);
  return {batched ? raw4 : mx::reshape(raw4, {N, N, kEvoTrunkCz}), lr_out};
}

std::vector<mx::array> RunFlashQkvg(bool batched, const mx::array& qkvg,
                                    const mx::array& gb,
                                    const mx::array& safe_mask_bias,
                                    const mx::array& pair_bias) {
  if (batched) {
    return FlashTriAttnQkvgBatchedForward(
        {qkvg, gb, safe_mask_bias, pair_bias});
  }
  return FlashTriAttnQkvgForward({qkvg, gb, safe_mask_bias, pair_bias});
}

void RunMsaRowSublayer(const EvoTrunkBlockContext& ctx,
                       mx::array& msa,
                       const mx::array& msa_row_bias,
                       const mx::array& dummy_u32,
                       EvoTapeTier save_tier,
                       EvoTrunkBlockTape* tape_out) {
  const bool batched = ctx.batched;
  const int T = static_cast<int>(ctx.T);
  const int S = static_cast<int>(ctx.S);
  const int N = static_cast<int>(ctx.N);
  const int64_t b_bf16 = ctx.bf16_block_base;
  const int64_t b_f32 = ctx.f32_block_base;
  const auto& bf16_slab = *ctx.bf16_slab;
  const auto& f32_slab = *ctx.f32_slab;
  const auto& eps_arr = *ctx.eps_arr;
  const mx::array& rng_b = ctx.rng_b.has_value() ? *ctx.rng_b : dummy_u32;
  const uint64_t slot_mr = static_cast<uint64_t>(
      ctx.opm_first ? kEvoSlotMsaRow : (kEvoSlotMsaRow - 1));

  mx::array mr_qln_s = EnsureZeroOffsetIfMisaligned(
      SliceF32(f32_slab, b_f32, kEvoF32Off.msa_row_qln_s, {kEvoTrunkCm}), 16);
  mx::array mr_qln_o = EnsureZeroOffsetIfMisaligned(
      SliceF32(f32_slab, b_f32, kEvoF32Off.msa_row_qln_o, {kEvoTrunkCm}), 16);
  mx::array ln_mr = HaikuLayerNormForward(
      {EnsureZeroOffsetIfMisaligned(msa, 8), mr_qln_s, mr_qln_o, eps_arr})[0];
  mx::array mr_w_qkvg = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_row_w_qkvg,
                                  {kEvoTrunkCm, 4 * kEvoTrunkCm});
  mx::array mr_gb = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_row_gb,
                              {kEvoTrunkHmsa, kEvoTrunkDmsa});
  mx::array mr_w_o = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_row_w_o,
                               {kEvoTrunkCm, kEvoTrunkCm});

  mx::Shape qkvg_shape = batched
                             ? mx::Shape{T, S, N, 4, kEvoTrunkHmsa, kEvoTrunkDmsa}
                             : mx::Shape{S, N, 4, kEvoTrunkHmsa, kEvoTrunkDmsa};
  mx::array mr_qkvg = mx::reshape(
      mx::matmul(mx::reshape(ln_mr, {T * S * N, kEvoTrunkCm}), mr_w_qkvg),
      qkvg_shape);
  auto mr_res = RunFlashQkvg(batched, mr_qkvg, mr_gb, *ctx.safe_msa_row_bias,
                             msa_row_bias);
  mx::array mr_attn = mr_res[0];
  mx::array mr_out = mx::reshape(
      mx::matmul(mx::reshape(mr_attn, {T * S * N, kEvoTrunkCm}), mr_w_o),
      MsaShape(batched, T, S, N));
  const bool use_indexed_msa_drop =
      ctx.orig_idx.has_value() && ctx.eff_dr_msa > 0.0f &&
      ctx.eff_dr_msa < 1.0f;
  mx::array msa_rng_or_mask =
      use_indexed_msa_drop
          ? GenerateBlockMsaRowKeepMaskIndexed(
                T, N,
                SliceRngKeySite(rng_b, T, batched, static_cast<int>(slot_mr)),
                ctx.eff_dr_msa, /*use_dropout=*/true, *ctx.orig_idx)
          : rng_b;
  msa = RunMsaDropResAdd(
      batched, T, S, N, ctx.eff_dr_msa, msa, mr_out, *ctx.msa_row_valid,
      f32_slab, msa_rng_or_mask,
      static_cast<uint64_t>(b_f32 + kEvoF32Off.msa_row_b_o), slot_mr,
      use_indexed_msa_drop);
  if (tape_out && EvoTapeTierRank(save_tier) >= EvoTapeTierRank(EvoTapeTier::kT2)) {
    tape_out->msa_row_qkvg = mr_qkvg;
    if (tape_out->keep_full_pair_tape || !UseSlimTapeTa() ||
        EvoTapeTierRank(save_tier) >= EvoTapeTierRank(EvoTapeTier::kT4)) {
      tape_out->msa_row_bias = msa_row_bias;
    }
    tape_out->msa_row_out = mr_attn;
    tape_out->msa_row_lse = mr_res[1];
    tape_out->msa_after_row = msa;
  }
}

void RunMsaColSublayer(const EvoTrunkBlockContext& ctx,
                       mx::array& msa,
                       const mx::array& msa_mask_bf16,
                       const mx::array& zero_bf16_scalar,
                       EvoTapeTier save_tier,
                       EvoTrunkBlockTape* tape_out,
                       const TrunkLoopScratch* scratch) {
  const bool batched = ctx.batched;
  const int T = static_cast<int>(ctx.T);
  const int S = static_cast<int>(ctx.S);
  const int N = static_cast<int>(ctx.N);
  const int64_t b_bf16 = ctx.bf16_block_base;
  const int64_t b_f32 = ctx.f32_block_base;
  const auto& bf16_slab = *ctx.bf16_slab;
  const auto& f32_slab = *ctx.f32_slab;
  const auto& eps_arr = *ctx.eps_arr;

  mx::array mc_qln_s = EnsureZeroOffsetIfMisaligned(
      SliceF32(f32_slab, b_f32, kEvoF32Off.msa_col_qln_s, {kEvoTrunkCm}), 16);
  mx::array mc_qln_o = EnsureZeroOffsetIfMisaligned(
      SliceF32(f32_slab, b_f32, kEvoF32Off.msa_col_qln_o, {kEvoTrunkCm}), 16);
  mx::array mc_w_qkvg = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_col_w_qkvg,
                                  {kEvoTrunkCm, 4 * kEvoTrunkCm});
  mx::array mc_w_o = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_col_w_o,
                               {kEvoTrunkCm, kEvoTrunkCm});
  mx::array mc_b_o =
      (scratch && scratch->mc_b_o_all.has_value())
          ? mx::reshape(
                mx::slice(*scratch->mc_b_o_all,
                          {static_cast<mx::ShapeElem>(ctx.block_idx), 0},
                          {static_cast<mx::ShapeElem>(ctx.block_idx + 1),
                           kEvoTrunkCm}),
                {kEvoTrunkCm})
          : mx::astype(
                SliceF32(f32_slab, b_f32, kEvoF32Off.msa_col_b_o, {kEvoTrunkCm}),
                mx::bfloat16);

  if (S == 1) {
    mx::array ln_mc = HaikuLayerNormForward(
        {EnsureZeroOffsetIfMisaligned(msa, 8), mc_qln_s, mc_qln_o, eps_arr})[0];
    mx::Shape qkvg_shape = batched
                               ? mx::Shape{T, 1, N, 4, kEvoTrunkHmsa, kEvoTrunkDmsa}
                               : mx::Shape{1, N, 4, kEvoTrunkHmsa, kEvoTrunkDmsa};
    mx::array mc_qkvg = mx::reshape(
        mx::matmul(mx::reshape(ln_mc, {T * N, kEvoTrunkCm}), mc_w_qkvg),
        qkvg_shape);
    mx::array mc_wa = RunMsaCol1Gate(
        batched, T, N, mc_qkvg, bf16_slab,
        static_cast<uint64_t>(b_bf16 + kEvoBf16Off.msa_col_gb));
    mx::array mc_out = mx::reshape(
        mx::addmm(mc_b_o, mx::reshape(mc_wa, {T * N, kEvoTrunkCm}), mc_w_o,
                  1.0f, 1.0f),
        MsaShape(batched, T, 1, N));
    msa = mx::add(msa, mc_out);
    if (tape_out && EvoTapeTierRank(save_tier) >= EvoTapeTierRank(EvoTapeTier::kT2)) {
      tape_out->msa_col_qkvg = mc_qkvg;
      tape_out->msa_after_col = msa;
    }
  } else if (S == 2) {
    mx::Shape mask_bcast_shape =
        (batched && ctx.msa_mask_s2_sanitized->ndim() == 3)
            ? mx::Shape{ctx.msa_mask_s2_sanitized->shape(0), 2, N, 1}
            : mx::Shape{2, N, 1};
    mx::array sanitized = mx::where(
        mx::logical_or(mx::reshape(*ctx.msa_mask_s2_sanitized, mask_bcast_shape),
                       mx::isfinite(msa)),
        msa, zero_bf16_scalar);
    mx::array ln_mc =
        HaikuLayerNormForward({sanitized, mc_qln_s, mc_qln_o, eps_arr})[0];
    mx::Shape qkvg_shape = batched
                               ? mx::Shape{T, 2, N, 4, kEvoTrunkHmsa, kEvoTrunkDmsa}
                               : mx::Shape{2, N, 4, kEvoTrunkHmsa, kEvoTrunkDmsa};
    mx::array mc_qkvg = mx::reshape(
        mx::matmul(mx::reshape(ln_mc, {T * 2 * N, kEvoTrunkCm}), mc_w_qkvg),
        qkvg_shape);
    mx::array mc_wa = RunMsaCol2Collapse(
        batched, T, N, mc_qkvg, msa_mask_bf16, bf16_slab,
        static_cast<uint64_t>(b_bf16 + kEvoBf16Off.msa_col_gb));
    mx::array mc_out = mx::reshape(
        mx::addmm(mc_b_o, mx::reshape(mc_wa, {T * 2 * N, kEvoTrunkCm}), mc_w_o,
                  1.0f, 1.0f),
        MsaShape(batched, T, 2, N));
    msa = mx::add(msa, mc_out);
    if (tape_out && EvoTapeTierRank(save_tier) >= EvoTapeTierRank(EvoTapeTier::kT2)) {
      tape_out->msa_col_qkvg = mc_qkvg;
      tape_out->msa_after_col = msa;
    }
  } else {
    mx::array msa_t = batched ? mx::swapaxes(msa, 1, 2) : mx::swapaxes(msa, 0, 1);
    mx::array ln_mc = HaikuLayerNormForward({msa_t, mc_qln_s, mc_qln_o, eps_arr})[0];
    mx::Shape qkvg_shape = batched
                               ? mx::Shape{T, N, S, 4, kEvoTrunkHmsa, kEvoTrunkDmsa}
                               : mx::Shape{N, S, 4, kEvoTrunkHmsa, kEvoTrunkDmsa};
    mx::array mc_qkvg = mx::reshape(
        mx::matmul(mx::reshape(ln_mc, {T * N * S, kEvoTrunkCm}), mc_w_qkvg),
        qkvg_shape);
    mx::array mc_qkvg_scaled =
        batched
            ? mx::concatenate(
                  {mx::multiply(
                       mx::slice(mc_qkvg, {0, 0, 0, 0, 0, 0},
                                 {T, N, S, 1, kEvoTrunkHmsa, kEvoTrunkDmsa}),
                       mx::array(0.1767578125f, mx::bfloat16)),
                   mx::slice(mc_qkvg, {0, 0, 0, 1, 0, 0},
                             {T, N, S, 4, kEvoTrunkHmsa, kEvoTrunkDmsa})},
                  3)
            : mx::concatenate(
                  {mx::multiply(
                       mx::slice(mc_qkvg, {0, 0, 0, 0, 0},
                                 {N, S, 1, kEvoTrunkHmsa, kEvoTrunkDmsa}),
                       mx::array(0.1767578125f, mx::bfloat16)),
                   mx::slice(mc_qkvg, {0, 0, 1, 0, 0},
                             {N, S, 4, kEvoTrunkHmsa, kEvoTrunkDmsa})},
                  2);
    mx::array mc_gb = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_col_gb,
                                {kEvoTrunkHmsa, kEvoTrunkDmsa});
    mx::array mc_zero_bias =
        (scratch && scratch->mc_zero_bias.has_value())
            ? *scratch->mc_zero_bias
            : (batched ? mx::zeros({1, kEvoTrunkHmsa, S, S}, mx::bfloat16)
                       : mx::zeros({kEvoTrunkHmsa, S, S}, mx::bfloat16));
    mx::array mc_wa = RunFlashQkvg(batched, mc_qkvg_scaled, mc_gb,
                                   *ctx.msa_col_raw_bias, mc_zero_bias)[0];
    mx::Shape out_t_shape = batched ? mx::Shape{T, N, S, kEvoTrunkCm}
                                    : mx::Shape{N, S, kEvoTrunkCm};
    mx::array mc_out = mx::reshape(
        mx::addmm(mc_b_o, mx::reshape(mc_wa, {T * N * S, kEvoTrunkCm}), mc_w_o,
                  1.0f, 1.0f),
        out_t_shape);
    msa = mx::add(msa, batched ? mx::swapaxes(mc_out, 1, 2)
                               : mx::swapaxes(mc_out, 0, 1));
    if (tape_out && EvoTapeTierRank(save_tier) >= EvoTapeTierRank(EvoTapeTier::kT2)) {
      tape_out->msa_col_qkvg = mc_qkvg;
      tape_out->msa_after_col = msa;
    }
  }
}

void RunMsaTransSublayer(const EvoTrunkBlockContext& ctx,
                         mx::array& msa,
                         EvoTapeTier save_tier,
                         EvoTrunkBlockTape* tape_out) {
  const int64_t b_bf16 = ctx.bf16_block_base;
  const int64_t b_f32 = ctx.f32_block_base;
  const auto& bf16_slab = *ctx.bf16_slab;
  const auto& f32_slab = *ctx.f32_slab;
  const auto& eps_arr = *ctx.eps_arr;
  const bool need_mask =
      (tape_out != nullptr &&
       EvoTapeTierRank(save_tier) >= EvoTapeTierRank(EvoTapeTier::kT2));

  mx::array mt_ln_s = EnsureZeroOffsetIfMisaligned(
      SliceF32(f32_slab, b_f32, kEvoF32Off.msa_trans_ln_s, {kEvoTrunkCm}), 16);
  mx::array mt_ln_o = EnsureZeroOffsetIfMisaligned(
      SliceF32(f32_slab, b_f32, kEvoF32Off.msa_trans_ln_o, {kEvoTrunkCm}), 16);
  mx::array ln_mt = HaikuLayerNormForward(
      {EnsureZeroOffsetIfMisaligned(msa, 8), mt_ln_s, mt_ln_o, eps_arr})[0];
  mx::array mt_w1 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_trans_w1,
                              {kEvoTrunkCm, kEvoTrunkHmt});
  mx::array mt_b1 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_trans_b1,
                              {kEvoTrunkHmt});
  mx::array mt_w2 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_trans_w2,
                              {kEvoTrunkHmt, kEvoTrunkCm});
  mx::array mt_b2 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.msa_trans_b2,
                              {kEvoTrunkCm});
  auto mt_res = PairTransitionForward({ln_mt, mt_w1, mt_b1, mt_w2, mt_b2},
                                      /*add_residual=*/false, need_mask);
  msa = mx::add(msa, mt_res[0]);
  if (need_mask) {
    tape_out->msa_trans_h = mt_res[1];
  }
}

uint64_t EstimateBlockTapeBytes(int T, int S, int N, EvoTapeTier tier,
                                bool pair_only) {
  if (tier == EvoTapeTier::kT0) return 0ULL;
  const uint64_t M = static_cast<uint64_t>(T) * static_cast<uint64_t>(N) *
                     static_cast<uint64_t>(N);
  const uint64_t SN = static_cast<uint64_t>(T) * static_cast<uint64_t>(S) *
                      static_cast<uint64_t>(N);
  const uint64_t pair_bf16 = M * 128ULL * 2ULL;          // 256 * M
  const uint64_t msa_bf16 = pair_only ? 0ULL : SN * 512ULL;  // 256 * 2B * SN

  // T1: block inputs.
  uint64_t bytes = pair_bf16 + msa_bf16;
  if (tier == EvoTapeTier::kT1) return bytes;

  // T2: 5 pair boundaries + 2*(ta_out + ta_lse) + pt_relu_mask_u32 + MSA track.
  bytes += 5ULL * pair_bf16;          // 1280 * M
  bytes += 2ULL * pair_bf16;          // ta_start_out + ta_end_out (512 * M)
  bytes += 2ULL * (M * 4ULL * 2ULL * 4ULL);  // ta_start_lse + ta_end_lse (64 * M)
  bytes += M * 16ULL * 4ULL;          // pt_relu_mask_u32 (64 * M)
  if (!pair_only) {
    bytes += 2ULL * msa_bf16;         // msa_after_row + msa_after_col
    bytes += msa_bf16;                // msa_row_out
    bytes += SN * 8ULL * 2ULL * 4ULL; // msa_row_lse
    bytes += 4ULL * msa_bf16;         // msa_row_qkvg
    bytes += M * 8ULL * 2ULL;         // msa_row_bias (16 * M)
    bytes += 4ULL * msa_bf16;         // msa_col_qkvg
    bytes += SN * 32ULL * 4ULL;       // msa_trans_h (relu_mask_u32)
    bytes += msa_bf16;                // opm_ln_msa
    bytes += SN * 64ULL * 2ULL;       // opm_lr
  }
  if (tier == EvoTapeTier::kT2) return bytes;

  // T2.5_YT: 2 * (Yt, ln_stats) = 528 * M (At/Bt rebuilt on backward replay).
  bytes += 2ULL * (pair_bf16 + M * 2ULL * 4ULL);  // 528 * M
  if (tier == EvoTapeTier::kT25Yt) return bytes;

  // T3_TM: adds 2 * (At, Bt) = 1024 * M on top of T2.5_YT.
  bytes += 2ULL * (2ULL * pair_bf16);  // 1024 * M
  if (tier == EvoTapeTier::kT3Tm) return bytes;

  // T4: 2 * (ta_qkvg + ta_bias) + 2 ln_in (tmo_ln_in + tmi_ln_in; pruned
  // ta_start_ln_in, ta_end_ln_in, pt_ln_in).
  bytes += 2ULL * (4ULL * pair_bf16 + M * 4ULL * 2ULL);  // 2064 * M
  bytes += 2ULL * pair_bf16;                             // 512 * M
  return bytes;
}

}  // namespace

// ============================================================================
// EvoTrunkTapeStore implementation
// ============================================================================

uint64_t EvoTrunkTapeStore::BeginExecScope() noexcept {
  const uint64_t id = next_scope_id_.fetch_add(1, std::memory_order_relaxed);
  try {
    t_exec_scope_stack.push_back(id);
  } catch (...) {
    return 0;
  }
  return id;
}

void EvoTrunkTapeStore::EndExecScope(uint64_t scope_id) noexcept {
  if (scope_id == 0) return;
  if (!t_exec_scope_stack.empty() && t_exec_scope_stack.back() == scope_id) {
    t_exec_scope_stack.pop_back();
  } else {
    auto it = std::find(t_exec_scope_stack.begin(), t_exec_scope_stack.end(),
                        scope_id);
    if (it != t_exec_scope_stack.end()) t_exec_scope_stack.erase(it);
  }
  if (live_consume_once_count_.load(std::memory_order_acquire) == 0) return;

  try {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto it = entries_.begin(); it != entries_.end();) {
      const auto& e = it->second;
      if (e && e->consume_once && e->exec_scope_id == scope_id) {
        const uint64_t bytes = e->total_bytes;
        total_tracked_bytes_ -= std::min(bytes, total_tracked_bytes_);
        live_consume_once_count_.fetch_sub(1, std::memory_order_relaxed);
        it = entries_.erase(it);
      } else {
        ++it;
      }
    }
  } catch (...) {
  }
}

uint64_t EvoTrunkTapeStore::CurrentExecScope() const noexcept {
  return t_exec_scope_stack.empty() ? 0 : t_exec_scope_stack.back();
}

std::pair<uint64_t, uint64_t> EvoTrunkTapeStore::Register(
    EvoTrunkTapeEntry&& entry) {
  const uint64_t tape_id = next_tape_id_.fetch_add(1, std::memory_order_relaxed);
  const uint64_t epoch = next_epoch_.fetch_add(1, std::memory_order_relaxed);
  auto ptr = std::make_shared<EvoTrunkTapeEntry>(std::move(entry));
  ptr->tape_id = tape_id;
  ptr->epoch = epoch;
  if (ptr->exec_scope_id == 0) {
    ptr->exec_scope_id = CurrentExecScope();
  }
  if (ptr->total_bytes == 0) {
    uint64_t sum = 0;
    for (const auto& blk : ptr->blocks) sum += blk.approx_bytes;
    ptr->total_bytes = sum;
  }

  std::lock_guard<std::mutex> lock(mu_);
  total_tracked_bytes_ += ptr->total_bytes;
  if (ptr->consume_once) {
    live_consume_once_count_.fetch_add(1, std::memory_order_release);
  } else {
    non_consume_lru_.push_back(tape_id);
    while (non_consume_lru_.size() > kMaxRetainedNonConsume) {
      const uint64_t evict_id = non_consume_lru_.front();
      non_consume_lru_.pop_front();
      auto ev = entries_.find(evict_id);
      if (ev != entries_.end()) {
        const uint64_t bytes = ev->second ? ev->second->total_bytes : 0ULL;
        total_tracked_bytes_ -= std::min(bytes, total_tracked_bytes_);
        entries_.erase(ev);
      }
    }
  }
  entries_.emplace(tape_id, std::move(ptr));
  return {tape_id, epoch};
}

std::shared_ptr<EvoTrunkTapeEntry> EvoTrunkTapeStore::Acquire(uint64_t tape_id,
                                                              uint64_t epoch) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = entries_.find(tape_id);
  if (it == entries_.end() || !it->second) {
    throw std::runtime_error(
        "EvoTrunkTapeStore::Acquire: missing tape token");
  }
  if (it->second->epoch != epoch) {
    throw std::runtime_error(
        "EvoTrunkTapeStore::Acquire: stale tape token epoch");
  }
  if (it->second->consume_once) {
    std::shared_ptr<EvoTrunkTapeEntry> claimed = std::move(it->second);
    const uint64_t bytes = claimed->total_bytes;
    total_tracked_bytes_ -= std::min(bytes, total_tracked_bytes_);
    live_consume_once_count_.fetch_sub(1, std::memory_order_relaxed);
    entries_.erase(it);
    return claimed;
  }
  auto lru_it =
      std::find(non_consume_lru_.begin(), non_consume_lru_.end(), tape_id);
  if (lru_it != non_consume_lru_.end()) {
    non_consume_lru_.erase(lru_it);
    non_consume_lru_.push_back(tape_id);
  }
  return it->second;
}

void EvoTrunkTapeStore::ReleaseBlock(
    const std::shared_ptr<EvoTrunkTapeEntry>& entry, int block_idx) {
  if (!entry || !entry->consume_once) return;
  if (block_idx < 0 || block_idx >= static_cast<int>(entry->blocks.size())) {
    return;
  }
  std::lock_guard<std::mutex> lock(mu_);
  auto& blk = entry->blocks[static_cast<size_t>(block_idx)];
  const uint64_t freed = blk.approx_bytes;
  blk.Clear();
  const uint64_t dec = std::min(freed, entry->total_bytes);
  entry->total_bytes -= dec;
  auto it = entries_.find(entry->tape_id);
  if (it != entries_.end() && it->second.get() == entry.get()) {
    total_tracked_bytes_ -= std::min(dec, total_tracked_bytes_);
  }
}

void EvoTrunkTapeStore::Release(uint64_t tape_id, uint64_t epoch) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = entries_.find(tape_id);
  if (it == entries_.end() || !it->second || it->second->epoch != epoch) return;
  const uint64_t bytes = it->second->total_bytes;
  total_tracked_bytes_ -= std::min(bytes, total_tracked_bytes_);
  if (it->second->consume_once) {
    live_consume_once_count_.fetch_sub(1, std::memory_order_relaxed);
  } else {
    auto lru_it =
        std::find(non_consume_lru_.begin(), non_consume_lru_.end(), tape_id);
    if (lru_it != non_consume_lru_.end()) non_consume_lru_.erase(lru_it);
  }
  entries_.erase(it);
}

uint64_t EvoTrunkTapeStore::TotalTrackedBytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return total_tracked_bytes_;
}

EvoTrunkTapeStore& GlobalEvoTrunkTapeStore() {
  static EvoTrunkTapeStore* kStore = new EvoTrunkTapeStore();
  return *kStore;
}

// ============================================================================
// MetalTapePlanner: footprint-aware graded tier planner (T0..T4 / AUTO)
// ============================================================================

std::vector<EvoTapeTier> PlanEvoTrunkTiers(int num_blocks,
                                           int T,
                                           int S,
                                           int N,
                                           EvoTapeTier requested,
                                           bool pair_only,
                                           uint64_t target_phys_bytes) {
  if (num_blocks <= 0) return {};
  if (requested != EvoTapeTier::kAuto) {
    return std::vector<EvoTapeTier>(static_cast<size_t>(num_blocks), requested);
  }
  if (T <= 0 || N <= 0) {
    return std::vector<EvoTapeTier>(static_cast<size_t>(num_blocks),
                                    EvoTapeTier::kT1);
  }
  const int64_t live_signed = ri_phys_footprint_now();
  const uint64_t live =
      live_signed > 0 ? static_cast<uint64_t>(live_signed) : 0ULL;
  const uint64_t nb = static_cast<uint64_t>(num_blocks);
  const uint64_t t1_total =
      nb * EstimateBlockTapeBytes(T, std::max(S, 1), N, EvoTapeTier::kT1,
                                  pair_only);
  auto warn_t1_over_budget = [&]() {
    if (live > target_phys_bytes || t1_total > target_phys_bytes - live) {
      std::fprintf(stderr,
                   "[MetalTapePlanner] WARNING: T1 minimum tape (%.2f GiB) + "
                   "live footprint (%.2f GiB) exceeds target %.2f GiB "
                   "(B=%d T=%d S=%d N=%d pair_only=%d); keeping T1\n",
                   static_cast<double>(t1_total) / static_cast<double>(1ULL << 30),
                   static_cast<double>(live) / static_cast<double>(1ULL << 30),
                   static_cast<double>(target_phys_bytes) / static_cast<double>(1ULL << 30),
                   num_blocks, T, S, N, pair_only ? 1 : 0);
    }
  };
  // At >= 1152 full-width proteins, keep uniform T1 to guarantee strict
  // pageouts_delta == 0 headroom for backward recomputation and Flash dBslab.
  if (!pair_only && N >= 1152) {
    warn_t1_over_budget();
    return std::vector<EvoTapeTier>(static_cast<size_t>(num_blocks),
                                    EvoTapeTier::kT1);
  }

  const uint64_t M = static_cast<uint64_t>(T) * static_cast<uint64_t>(N) *
                     static_cast<uint64_t>(N);
  // Reserve headroom for 1-block backward workspace + Flash dBslab + MLX pool.
  const uint64_t transient_reserve =
      8ULL * 1024ULL * 1024ULL * 1024ULL + M * 2048ULL;
  const uint64_t available =
      (live < target_phys_bytes &&
       transient_reserve < target_phys_bytes - live)
          ? (target_phys_bytes - live - transient_reserve)
          : 0ULL;

  const EvoTapeTier ladder[4] = {EvoTapeTier::kT4, EvoTapeTier::kT3Tm,
                                 EvoTapeTier::kT2, EvoTapeTier::kT1};
  uint64_t per_blk[4];
  for (int i = 0; i < 4; ++i) {
    per_blk[i] = EstimateBlockTapeBytes(T, std::max(S, 1), N, ladder[i],
                                        pair_only);
  }

  if (nb * per_blk[0] <= available) {
    return std::vector<EvoTapeTier>(static_cast<size_t>(num_blocks),
                                    EvoTapeTier::kT4);
  }
  if (t1_total >= available) {
    warn_t1_over_budget();
    return std::vector<EvoTapeTier>(static_cast<size_t>(num_blocks),
                                    EvoTapeTier::kT1);
  }

  for (int i = 1; i < 4; ++i) {
    const uint64_t base_total = nb * per_blk[i];
    if (base_total <= available) {
      std::vector<EvoTapeTier> plan(static_cast<size_t>(num_blocks), ladder[i]);
      const uint64_t delta =
          per_blk[i - 1] > per_blk[i] ? (per_blk[i - 1] - per_blk[i]) : 1ULL;
      const uint64_t upgrade_cnt =
          std::min(nb, (available - base_total) / delta);
      // Upgrade from the LAST block backwards so backward LIFO consumes and
      // frees the heaviest buffers first, lowering peak memory monotonically.
      for (uint64_t k = 0; k < upgrade_cnt; ++k) {
        plan[static_cast<size_t>(nb - 1ULL - k)] = ladder[i - 1];
      }
      return plan;
    }
  }
  return std::vector<EvoTapeTier>(static_cast<size_t>(num_blocks),
                                  EvoTapeTier::kT1);
}

// ============================================================================
// Shared Evoformer Block Forward (used by both T0 and GradForward)
// ============================================================================

void RunEvoBlockForwardImpl(
    const EvoTrunkBlockContext& ctx,
    mx::array& msa,
    mx::array& pair,
    const mx::array& msa_mask,
    const mx::array& pair_mask,
    EvoTapeTier save_tier,
    EvoTrunkBlockTape* tape_out,
    const TrunkLoopScratch* scratch,
    std::optional<mx::array>* precomputed_msa_row_bias_io = nullptr,
    int64_t next_bf16_block_base = -1,
    int64_t next_f32_block_base = -1) {
  const bool batched = ctx.batched;
  const int T = static_cast<int>(ctx.T);
  const int S = static_cast<int>(ctx.S);
  const int N = static_cast<int>(ctx.N);
  const int M = N * N;
  const int64_t b_bf16 = ctx.bf16_block_base;
  const int64_t b_f32 = ctx.f32_block_base;
  const auto& bf16_slab = *ctx.bf16_slab;
  const auto& f32_slab = *ctx.f32_slab;
  const auto& eps_arr = *ctx.eps_arr;
  const bool use_nax_pt = Metal4NaxAvailable() && (T * M >= 16);

  const bool keep_full_pair_tape =
      (tape_out != nullptr && tape_out->keep_full_pair_tape);
  const bool save_slim_ta =
      (tape_out != nullptr && !keep_full_pair_tape && UseSlimTapeTa() &&
       EvoTapeTierRank(save_tier) >= EvoTapeTierRank(EvoTapeTier::kT2) &&
       EvoTapeTierRank(save_tier) < EvoTapeTierRank(EvoTapeTier::kT4));
  const bool save_slim_tm =
      (save_slim_ta && UseSlimTapeTm(save_tier));
  if (tape_out) {
    tape_out->Clear();
    tape_out->keep_full_pair_tape = keep_full_pair_tape;
    tape_out->tier = save_tier;
    if (EvoTapeTierRank(save_tier) >= EvoTapeTierRank(EvoTapeTier::kT1)) {
      if (!ctx.pair_only) tape_out->msa_in = msa;
      if (ShouldSavePairIn(ctx.opm_first, save_tier)) {
        tape_out->pair_in = pair;
      }
    }
  }

  mx::array dummy_bf16 = (scratch && scratch->dummy_bf16.has_value())
                             ? *scratch->dummy_bf16
                             : mx::zeros({8}, mx::bfloat16);
  mx::array dummy_u32 = (scratch && scratch->dummy_u32.has_value())
                            ? *scratch->dummy_u32
                            : mx::zeros({4}, mx::uint32);
  mx::array zero_bf16_scalar = (scratch && scratch->zero_bf16_scalar.has_value())
                                   ? *scratch->zero_bf16_scalar
                                   : mx::array(0.0f, mx::bfloat16);
  const mx::array& rng_b = ctx.rng_b.has_value() ? *ctx.rng_b : dummy_u32;
  const bool use_indexed_drop = ctx.orig_idx.has_value();
  const bool use_drop_masks =
      (ctx.eff_dr_pair > 0.0f && ctx.eff_dr_pair < 1.0f &&
       (use_indexed_drop || UseTrunkDropoutMasks()));
  const mx::array pair_rng_or_mask =
      use_drop_masks
          ? (use_indexed_drop
                 ? GenerateBlockPairKeepMasksIndexed(
                       T, N, rng_b, ctx.eff_dr_pair, /*use_dropout=*/true,
                       *ctx.orig_idx)
                 : GenerateBlockPairKeepMasks(T, N, rng_b, ctx.eff_dr_pair,
                                              /*use_dropout=*/true))
          : rng_b;
  const bool use_kv_only = UseTrunkKvOnly(save_tier, N);
  const bool use_tm_out_post = UseTriMulOutPost();
  const bool use_ta_out_post = UseTriAttnOutPost();
  const mx::array empty_bf16 = (scratch && scratch->empty_bf16.has_value())
                                   ? *scratch->empty_bf16
                                   : mx::zeros({0}, mx::bfloat16);

  mx::array pair_mask_bf16 = pair_mask.dtype() == mx::bfloat16
                                 ? pair_mask
                                 : mx::astype(pair_mask, mx::bfloat16);
  mx::array msa_mask_bf16 = msa_mask.dtype() == mx::bfloat16
                                ? msa_mask
                                : mx::astype(msa_mask, mx::bfloat16);

  mx::array tm_out_ln = pair;

  // ------------------------------------------------------------------------
  // MSA & OPM Track (pair_only / opm_first=True / opm_first=False)
  // ------------------------------------------------------------------------
  if (ctx.pair_only) {
    // modules.py:1928-1930: opm_denom = jnp.asarray(1e-3, dtype=msa_mask.dtype)
    const float opm_denom = (msa_mask.dtype() == mx::bfloat16)
                                ? RoundF32ToBf16Float(1e-3f)
                                : 1e-3f;
    auto bias_ln = RunPairOnlyOpmBiasLn(pair, f32_slab, batched, T, N, ctx.eps,
                                        opm_denom, b_f32);
    pair = bias_ln[0];
    tm_out_ln = bias_ln[1];
    if (tape_out && EvoTapeTierRank(save_tier) >= EvoTapeTierRank(EvoTapeTier::kT2)) {
      tape_out->pair_after_opm = pair;
    }
  } else if (ctx.opm_first) {
    // AF2-Multimer v3: OPM -> MSA Row -> MSA Col -> MSA Trans
    const bool save_opm_tape =
        (tape_out != nullptr &&
         EvoTapeTierRank(save_tier) >= EvoTapeTierRank(EvoTapeTier::kT2));
    mx::array msa_row_bias = dummy_bf16;
    if (S == 2 && UseM11OpmFwd() && ctx.opm_inv_norm.has_value()) {
      auto opm_r = RunM11OpmFwdS2(
          msa, pair, msa_mask_bf16, *ctx.opm_inv_norm, bf16_slab, f32_slab,
          batched, T, N, ctx.eps, b_bf16, b_f32, /*write_bias=*/true,
          save_opm_tape);
      pair = opm_r[0];
      tm_out_ln = opm_r[1];
      msa_row_bias = opm_r[2];
      if (save_opm_tape) {
        tape_out->opm_lr = opm_r[3];
        tape_out->opm_ln_msa = opm_r[4];
        tape_out->pair_after_opm = pair;
      }
    } else {
      mx::array opm_ln_s = EnsureZeroOffsetIfMisaligned(
          SliceF32(f32_slab, b_f32, kEvoF32Off.opm_ln_s, {kEvoTrunkCm}), 16);
      mx::array opm_ln_o = EnsureZeroOffsetIfMisaligned(
          SliceF32(f32_slab, b_f32, kEvoF32Off.opm_ln_o, {kEvoTrunkCm}), 16);
      mx::array ln_msa_opm = HaikuLayerNormForward(
          {EnsureZeroOffsetIfMisaligned(msa, 8), opm_ln_s, opm_ln_o, eps_arr})[0];
      auto [opm_raw, opm_lr] = ComputeOpmRaw(
          ln_msa_opm, msa_mask_bf16, bf16_slab, f32_slab, batched, T, S, N,
          ctx.block_idx, b_bf16, b_f32, scratch);
      auto opm_post = RunOpmPost(pair, opm_raw, *ctx.opm_inv_norm, bf16_slab,
                                 f32_slab, batched, T, N, ctx.eps, b_bf16, b_f32,
                                 /*write_bias=*/true);
      pair = opm_post[0];
      tm_out_ln = opm_post[1];
      msa_row_bias = opm_post[2];
      if (save_opm_tape) {
        tape_out->opm_ln_msa = ln_msa_opm;
        tape_out->opm_lr = opm_lr;
        tape_out->pair_after_opm = pair;
      }
    }

    RunMsaRowSublayer(ctx, msa, msa_row_bias, dummy_u32, save_tier, tape_out);
    RunMsaColSublayer(ctx, msa, msa_mask_bf16, zero_bf16_scalar, save_tier,
                      tape_out, scratch);
    RunMsaTransSublayer(ctx, msa, save_tier, tape_out);
  } else {
    // AF2-Monomer: MSA Row (pre-OPM pair) -> MSA Col -> MSA Trans -> OPM
    mx::array msa_row_bias = dummy_bf16;
    if (precomputed_msa_row_bias_io &&
        precomputed_msa_row_bias_io->has_value()) {
      msa_row_bias = std::move(**precomputed_msa_row_bias_io);
      precomputed_msa_row_bias_io->reset();
    } else {
      msa_row_bias = RunPairLnProj8(pair, bf16_slab, f32_slab, batched,
                                    T, N, ctx.eps, b_bf16, b_f32);
    }
    RunMsaRowSublayer(ctx, msa, msa_row_bias, dummy_u32, save_tier, tape_out);
    RunMsaColSublayer(ctx, msa, msa_mask_bf16, zero_bf16_scalar, save_tier,
                      tape_out, scratch);
    RunMsaTransSublayer(ctx, msa, save_tier, tape_out);

    const bool save_opm_tape =
        (tape_out != nullptr &&
         EvoTapeTierRank(save_tier) >= EvoTapeTierRank(EvoTapeTier::kT2));
    if (S == 2 && UseM11OpmFwd() && ctx.opm_inv_norm.has_value()) {
      auto opm_r = RunM11OpmFwdS2(
          msa, pair, msa_mask_bf16, *ctx.opm_inv_norm, bf16_slab, f32_slab,
          batched, T, N, ctx.eps, b_bf16, b_f32, /*write_bias=*/false,
          save_opm_tape);
      pair = opm_r[0];
      tm_out_ln = opm_r[1];
      if (save_opm_tape) {
        tape_out->opm_lr = opm_r[2];
        tape_out->opm_ln_msa = opm_r[3];
        tape_out->pair_after_opm = pair;
      }
    } else {
      mx::array opm_ln_s = EnsureZeroOffsetIfMisaligned(
          SliceF32(f32_slab, b_f32, kEvoF32Off.opm_ln_s, {kEvoTrunkCm}), 16);
      mx::array opm_ln_o = EnsureZeroOffsetIfMisaligned(
          SliceF32(f32_slab, b_f32, kEvoF32Off.opm_ln_o, {kEvoTrunkCm}), 16);
      mx::array ln_msa_opm = HaikuLayerNormForward(
          {EnsureZeroOffsetIfMisaligned(msa, 8), opm_ln_s, opm_ln_o, eps_arr})[0];
      auto [opm_raw, opm_lr] = ComputeOpmRaw(
          ln_msa_opm, msa_mask_bf16, bf16_slab, f32_slab, batched, T, S, N,
          ctx.block_idx, b_bf16, b_f32, scratch);
      auto opm_post = RunOpmPost(pair, opm_raw, *ctx.opm_inv_norm, bf16_slab,
                                 f32_slab, batched, T, N, ctx.eps, b_bf16, b_f32,
                                 /*write_bias=*/false);
      pair = opm_post[0];
      tm_out_ln = opm_post[1];
      if (save_opm_tape) {
        tape_out->opm_ln_msa = ln_msa_opm;
        tape_out->opm_lr = opm_lr;
        tape_out->pair_after_opm = pair;
      }
    }
  }

  const bool tm_nosave =
      (tape_out == nullptr ||
       EvoTapeTierRank(save_tier) < EvoTapeTierRank(EvoTapeTier::kT25Yt));
  const bool use_fuse_yt_fwd = use_tm_out_post && UseFuseYtFwd();
  const bool use_m8_zero_stats_yt = use_fuse_yt_fwd && UseM8ZeroStatsYt();
  const auto pshape = PairShape(batched, T, N);

  // ------------------------------------------------------------------------
  // 5. TriangleMultiplicationOutgoing (TriMulV2Forward, bcast=2, slot=5)
  // ------------------------------------------------------------------------
  mx::array tmo_w_pg4 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.tm_out_w_pg4,
                                  {kEvoTrunkCz, 4 * kEvoTrunkCz});
  mx::array tmo_b_pg4 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.tm_out_b_pg4,
                                  {4 * kEvoTrunkCz});
  mx::array tmo_w_o = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.tm_out_w_o,
                                {kEvoTrunkCz, kEvoTrunkCz});
  mx::array tmo_w_go = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.tm_out_w_go,
                                 {kEvoTrunkCz, kEvoTrunkCz});
  mx::array tmo_c_s = SliceF32(f32_slab, b_f32, kEvoF32Off.tm_out_c_ln_s, {kEvoTrunkCz});
  mx::array tmo_c_o = SliceF32(f32_slab, b_f32, kEvoF32Off.tm_out_c_ln_o, {kEvoTrunkCz});

  auto tmo_res =
      use_m8_zero_stats_yt
          ? TriMulV2ForwardV3ZeroStats(
                {tm_out_ln, pair_mask_bf16, tmo_w_pg4, tmo_b_pg4, tmo_c_s,
                 tmo_c_o},
                /*incoming=*/false, /*has_b_pg4=*/true, /*has_ln_offset=*/true,
                ctx.eps, tm_nosave)
          : (use_fuse_yt_fwd
                 ? TriMulV2ForwardV3(
                       {tm_out_ln, pair_mask_bf16, tmo_w_pg4, tmo_b_pg4,
                        tmo_c_s, tmo_c_o},
                       /*incoming=*/false, /*has_b_pg4=*/true,
                       /*has_ln_offset=*/true, ctx.eps, tm_nosave,
                       /*skip_y_ln=*/true)
                 : TriMulV2Forward(
                       {tm_out_ln, pair_mask_bf16, tmo_w_pg4, tmo_b_pg4,
                        tmo_c_s, tmo_c_o},
                       /*incoming=*/false, /*has_b_pg4=*/true,
                       /*has_ln_offset=*/true, ctx.eps, tm_nosave));
  mx::array tmo_yln = tmo_res[0];
  mx::array tm_in_ln = pair;
  if (use_tm_out_post) {
    mx::array tmo_b_o =
        SliceF32(f32_slab, b_f32, kEvoF32Off.tm_out_b_o, {kEvoTrunkCz});
    mx::array tmo_b_go =
        SliceF32(f32_slab, b_f32, kEvoF32Off.tm_out_b_go, {kEvoTrunkCz});
    mx::array tmi_in_s =
        SliceF32(f32_slab, b_f32, kEvoF32Off.tm_in_in_ln_s, {kEvoTrunkCz});
    mx::array tmi_in_o =
        SliceF32(f32_slab, b_f32, kEvoF32Off.tm_in_in_ln_o, {kEvoTrunkCz});
    const bool do_pair_drop =
        (ctx.eff_dr_pair > 0.0f && ctx.eff_dr_pair < 1.0f);
    mx::array mask_or_rng =
        !do_pair_drop
            ? empty_bf16
            : (use_drop_masks
                   ? SlicePairDropMaskSite(pair_rng_or_mask, T, N, 0)
                   : SliceRngKeySite(rng_b, T, batched,
                                     static_cast<int>(kEvoSlotTmOut)));
    auto post_tmo =
        use_fuse_yt_fwd
            ? TriMulV2OutPostForwardEx(
                  {pair, tmo_res[3], tm_out_ln, tmo_w_o, tmo_b_o, tmo_w_go,
                   tmo_b_go, tmi_in_s, tmi_in_o, mask_or_rng, tmo_c_s, tmo_c_o,
                   tmo_res[4]},
                  /*has_next_ln=*/true, /*write_proj4=*/false,
                  /*use_precomputed_mask=*/use_drop_masks,
                  /*fuse_yt_transpose=*/true, ctx.eff_dr_pair, ctx.eps)
            : TriMulV2OutPostForward(
                  {pair, tmo_yln, tm_out_ln, tmo_w_o, tmo_b_o, tmo_w_go,
                   tmo_b_go, tmi_in_s, tmi_in_o, mask_or_rng},
                  /*has_next_ln=*/true, /*write_proj4=*/false,
                  /*use_precomputed_mask=*/use_drop_masks, ctx.eff_dr_pair,
                  ctx.eps);
    pair = post_tmo[0];
    tm_in_ln = post_tmo[1];
  } else {
    mx::array tmo_out_pre = mx::reshape(
        mx::matmul(mx::reshape(tmo_yln, {T * M, kEvoTrunkCz}), tmo_w_o), pshape);
    mx::array tmo_gate_pre = mx::reshape(
        mx::matmul(mx::reshape(tm_out_ln, {T * M, kEvoTrunkCz}), tmo_w_go), pshape);
    auto post_tmo = RunPairPost(
        /*mode=*/0, batched, T, N, ctx.eff_dr_pair, ctx.eps, pair, tmo_out_pre,
        tmo_gate_pre, dummy_bf16, bf16_slab, f32_slab, pair_rng_or_mask,
        use_drop_masks,
        static_cast<uint64_t>(b_f32 + kEvoF32Off.tm_out_b_o),
        static_cast<uint64_t>(b_f32 + kEvoF32Off.tm_out_b_go),
        static_cast<uint64_t>(b_f32 + kEvoF32Off.tm_in_in_ln_s),
        static_cast<uint64_t>(b_f32 + kEvoF32Off.tm_in_in_ln_o),
        0, static_cast<uint64_t>(kEvoSlotTmOut));
    pair = post_tmo[0];
    tm_in_ln = post_tmo[1];
  }
  if (tape_out) {
    const int save_rank = EvoTapeTierRank(save_tier);
    if (save_rank >= EvoTapeTierRank(EvoTapeTier::kT2) && !save_slim_tm) {
      tape_out->pair_after_tmo = pair;
    }
    if (save_rank >= EvoTapeTierRank(EvoTapeTier::kT25Yt)) {
      tape_out->tmo_yt = tmo_res[3];
      if (tmo_res[4].size() > 0) tape_out->tmo_ln_stats = tmo_res[4];
    }
    if (save_rank >= EvoTapeTierRank(EvoTapeTier::kT3Tm)) {
      tape_out->tmo_at = tmo_res[1];
      tape_out->tmo_bt = tmo_res[2];
    }
    if (save_rank >= EvoTapeTierRank(EvoTapeTier::kT4)) tape_out->tmo_ln_in = tm_out_ln;
  }

  // ------------------------------------------------------------------------
  // 6. TriangleMultiplicationIncoming (TriMulV2Forward, bcast=2, slot=6)
  // ------------------------------------------------------------------------
  mx::array tmi_w_pg4 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.tm_in_w_pg4,
                                  {kEvoTrunkCz, 4 * kEvoTrunkCz});
  mx::array tmi_b_pg4 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.tm_in_b_pg4,
                                  {4 * kEvoTrunkCz});
  mx::array tmi_w_o = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.tm_in_w_o,
                                {kEvoTrunkCz, kEvoTrunkCz});
  mx::array tmi_w_go = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.tm_in_w_go,
                                 {kEvoTrunkCz, kEvoTrunkCz});
  mx::array tmi_c_s = SliceF32(f32_slab, b_f32, kEvoF32Off.tm_in_c_ln_s, {kEvoTrunkCz});
  mx::array tmi_c_o = SliceF32(f32_slab, b_f32, kEvoF32Off.tm_in_c_ln_o, {kEvoTrunkCz});

  auto tmi_res =
      use_m8_zero_stats_yt
          ? TriMulV2ForwardV3ZeroStats(
                {tm_in_ln, pair_mask_bf16, tmi_w_pg4, tmi_b_pg4, tmi_c_s,
                 tmi_c_o},
                /*incoming=*/true, /*has_b_pg4=*/true, /*has_ln_offset=*/true,
                ctx.eps, tm_nosave)
          : (use_fuse_yt_fwd
                 ? TriMulV2ForwardV3(
                       {tm_in_ln, pair_mask_bf16, tmi_w_pg4, tmi_b_pg4,
                        tmi_c_s, tmi_c_o},
                       /*incoming=*/true, /*has_b_pg4=*/true,
                       /*has_ln_offset=*/true, ctx.eps, tm_nosave,
                       /*skip_y_ln=*/true)
                 : TriMulV2Forward(
                       {tm_in_ln, pair_mask_bf16, tmi_w_pg4, tmi_b_pg4,
                        tmi_c_s, tmi_c_o},
                       /*incoming=*/true, /*has_b_pg4=*/true,
                       /*has_ln_offset=*/true, ctx.eps, tm_nosave));
  mx::array tmi_yln = tmi_res[0];
  mx::array tas_ln = pair;
  mx::array tas_bias = dummy_bf16;
  if (use_tm_out_post) {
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
    const bool do_pair_drop =
        (ctx.eff_dr_pair > 0.0f && ctx.eff_dr_pair < 1.0f);
    mx::array mask_or_rng =
        !do_pair_drop
            ? empty_bf16
            : (use_drop_masks
                   ? SlicePairDropMaskSite(pair_rng_or_mask, T, N, 1)
                   : SliceRngKeySite(rng_b, T, batched,
                                     static_cast<int>(kEvoSlotTmIn)));
    auto post_tmi =
        use_fuse_yt_fwd
            ? TriMulV2OutPostForwardEx(
                  {pair, tmi_res[3], tm_in_ln, tmi_w_o, tmi_b_o, tmi_w_go,
                   tmi_b_go, tas_ln_s, tas_ln_o, tas_feat_2d_w, mask_or_rng,
                   tmi_c_s, tmi_c_o, tmi_res[4]},
                  /*has_next_ln=*/true, /*write_proj4=*/true,
                  /*use_precomputed_mask=*/use_drop_masks,
                  /*fuse_yt_transpose=*/true, ctx.eff_dr_pair, ctx.eps)
            : TriMulV2OutPostForward(
                  {pair, tmi_yln, tm_in_ln, tmi_w_o, tmi_b_o, tmi_w_go,
                   tmi_b_go, tas_ln_s, tas_ln_o, tas_feat_2d_w, mask_or_rng},
                  /*has_next_ln=*/true, /*write_proj4=*/true,
                  /*use_precomputed_mask=*/use_drop_masks, ctx.eff_dr_pair,
                  ctx.eps);
    pair = post_tmi[0];
    tas_ln = post_tmi[1];
    tas_bias = post_tmi[2];
  } else {
    mx::array tmi_out_pre = mx::reshape(
        mx::matmul(mx::reshape(tmi_yln, {T * M, kEvoTrunkCz}), tmi_w_o), pshape);
    mx::array tmi_gate_pre = mx::reshape(
        mx::matmul(mx::reshape(tm_in_ln, {T * M, kEvoTrunkCz}), tmi_w_go), pshape);
    auto post_tmi = RunPairPost(
        /*mode=*/1, batched, T, N, ctx.eff_dr_pair, ctx.eps, pair, tmi_out_pre,
        tmi_gate_pre, dummy_bf16, bf16_slab, f32_slab, pair_rng_or_mask,
        use_drop_masks,
        static_cast<uint64_t>(b_f32 + kEvoF32Off.tm_in_b_o),
        static_cast<uint64_t>(b_f32 + kEvoF32Off.tm_in_b_go),
        static_cast<uint64_t>(b_f32 + kEvoF32Off.ta_start_ln_s),
        static_cast<uint64_t>(b_f32 + kEvoF32Off.ta_start_ln_o),
        static_cast<uint64_t>(b_bf16 + kEvoBf16Off.ta_start_feat_2d_w),
        static_cast<uint64_t>(kEvoSlotTmIn));
    pair = post_tmi[0];
    tas_ln = post_tmi[1];
    tas_bias = post_tmi[2];
  }
  if (tape_out) {
    const int save_rank = EvoTapeTierRank(save_tier);
    if (save_rank >= EvoTapeTierRank(EvoTapeTier::kT2) && !save_slim_tm) {
      tape_out->pair_after_tmi = pair;
    }
    if (save_rank >= EvoTapeTierRank(EvoTapeTier::kT25Yt)) {
      tape_out->tmi_yt = tmi_res[3];
      if (tmi_res[4].size() > 0) tape_out->tmi_ln_stats = tmi_res[4];
    }
    if (save_rank >= EvoTapeTierRank(EvoTapeTier::kT3Tm)) {
      tape_out->tmi_at = tmi_res[1];
      tape_out->tmi_bt = tmi_res[2];
    }
    if (save_rank >= EvoTapeTierRank(EvoTapeTier::kT4)) tape_out->tmi_ln_in = tm_in_ln;
  }

  // ------------------------------------------------------------------------
  // 7. TriangleAttentionStartingNode (8x8 tiled transpose, bcast=2, slot=7)
  // ------------------------------------------------------------------------
  mx::array tas_w_qkvg = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.ta_start_w_qkvg,
                                   {kEvoTrunkCz, 4 * kEvoTrunkCz});
  mx::array tas_gb = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.ta_start_gb,
                               {kEvoTrunkHtri, kEvoTrunkDtri});
  mx::array tas_w_o = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.ta_start_w_o,
                                {kEvoTrunkCz, kEvoTrunkCz});

  mx::Shape tri_qkvg_shape = batched
                                 ? mx::Shape{T, N, N, 4, kEvoTrunkHtri, kEvoTrunkDtri}
                                 : mx::Shape{N, N, 4, kEvoTrunkHtri, kEvoTrunkDtri};
  mx::Shape tri_kv_shape = batched
                               ? mx::Shape{T, N, N, 2, kEvoTrunkHtri, kEvoTrunkDtri}
                               : mx::Shape{N, N, 2, kEvoTrunkHtri, kEvoTrunkDtri};
  mx::array tas_attn = dummy_bf16;
  mx::array tas_qkvg = dummy_bf16;
  mx::array tas_lse = dummy_bf16;
  const bool kv_save_lse =
      (tape_out != nullptr &&
       EvoTapeTierRank(save_tier) >= EvoTapeTierRank(EvoTapeTier::kT2));
  const bool use_kv_coop =
      UseM8TrunkKvOnlyCoop() &&
      TriAttnKvOnlyCoopEligible(T, N, static_cast<int>(kEvoTrunkHtri),
                                static_cast<int>(kEvoTrunkDtri));
  if (use_kv_only) {
    mx::array w_q = mx::slice(tas_w_qkvg, {0, 0}, {kEvoTrunkCz, kEvoTrunkCz});
    mx::array w_kv =
        mx::slice(tas_w_qkvg, {0, kEvoTrunkCz}, {kEvoTrunkCz, 3 * kEvoTrunkCz});
    mx::array w_g =
        mx::slice(tas_w_qkvg, {0, 3 * kEvoTrunkCz}, {kEvoTrunkCz, 4 * kEvoTrunkCz});
    mx::array kv = mx::reshape(
        mx::matmul(mx::reshape(tas_ln, {T * M, kEvoTrunkCz}), w_kv),
        tri_kv_shape);
    // _metal_trunk.py already prescales w_q by bf16(32^-0.5) -> pass scale=1.0f.
    auto tas_res =
        use_kv_coop
            ? FlashTriAttnKvOnlyCoopForward(
                  {tas_ln, kv, w_q, w_g, tas_gb, *ctx.safe_pair_row_bias,
                   tas_bias},
                  static_cast<int>(kEvoTrunkHtri),
                  static_cast<int>(kEvoTrunkDtri), 1.0f, kv_save_lse)
            : FlashTriAttnKvOnlyForward(
                  {tas_ln, kv, w_q, w_g, tas_gb, *ctx.safe_pair_row_bias,
                   tas_bias},
                  static_cast<int>(kEvoTrunkHtri),
                  static_cast<int>(kEvoTrunkDtri), 1.0f, kv_save_lse);
    tas_attn = tas_res[0];
    if (kv_save_lse) tas_lse = tas_res[1];
  } else {
    tas_qkvg = mx::reshape(
        mx::matmul(mx::reshape(tas_ln, {T * M, kEvoTrunkCz}), tas_w_qkvg),
        tri_qkvg_shape);
    auto tas_res = RunFlashQkvg(batched, tas_qkvg, tas_gb,
                                *ctx.safe_pair_row_bias, tas_bias);
    tas_attn = tas_res[0];
    tas_lse = tas_res[1];
  }
  mx::array tae_ln_t = pair;
  mx::array tae_bias_t = dummy_bf16;
  if (use_ta_out_post) {
    mx::array tas_b_o =
        SliceF32(f32_slab, b_f32, kEvoF32Off.ta_start_b_o, {kEvoTrunkCz});
    mx::array tae_ln_s =
        SliceF32(f32_slab, b_f32, kEvoF32Off.ta_end_ln_s, {kEvoTrunkCz});
    mx::array tae_ln_o =
        SliceF32(f32_slab, b_f32, kEvoF32Off.ta_end_ln_o, {kEvoTrunkCz});
    mx::array tae_feat_2d_w =
        SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.ta_end_feat_2d_w,
                  {kEvoTrunkCz, kEvoTrunkHtri});
    const bool do_pair_drop =
        (ctx.eff_dr_pair > 0.0f && ctx.eff_dr_pair < 1.0f);
    mx::array mask_or_rng =
        !do_pair_drop
            ? empty_bf16
            : (use_drop_masks
                   ? SlicePairDropMaskSite(pair_rng_or_mask, T, N, 2)
                   : SliceRngKeySite(rng_b, T, batched,
                                     static_cast<int>(kEvoSlotTaStart)));
    auto post_tas = TriAttnOutPostForward(
        {pair, mx::reshape(tas_attn, pshape), tas_w_o, tas_b_o,
         *ctx.pair_row_valid, tae_ln_s, tae_ln_o, tae_feat_2d_w, mask_or_rng},
        /*mode=*/2, /*use_precomputed_mask=*/use_drop_masks,
        ctx.eff_dr_pair, ctx.eps);
    pair = post_tas[0];
    tae_ln_t = post_tas[1];
    tae_bias_t = post_tas[2];
  } else {
    mx::array tas_out_pre = mx::reshape(
        mx::matmul(mx::reshape(tas_attn, {T * M, kEvoTrunkCz}), tas_w_o),
        pshape);

    auto post_tas = RunPairPost(
        /*mode=*/2, batched, T, N, ctx.eff_dr_pair, ctx.eps, pair, tas_out_pre,
        dummy_bf16, *ctx.pair_row_valid, bf16_slab, f32_slab, pair_rng_or_mask,
        use_drop_masks,
        static_cast<uint64_t>(b_f32 + kEvoF32Off.ta_start_b_o), 0,
        static_cast<uint64_t>(b_f32 + kEvoF32Off.ta_end_ln_s),
        static_cast<uint64_t>(b_f32 + kEvoF32Off.ta_end_ln_o),
        static_cast<uint64_t>(b_bf16 + kEvoBf16Off.ta_end_feat_2d_w),
        static_cast<uint64_t>(kEvoSlotTaStart));
    pair = post_tas[0];
    tae_ln_t = post_tas[1];
    tae_bias_t = post_tas[2];
  }
  if (tape_out) {
    const int save_rank = EvoTapeTierRank(save_tier);
    if (save_rank >= EvoTapeTierRank(EvoTapeTier::kT2)) {
      if (!save_slim_ta) tape_out->pair_after_tas = pair;
      tape_out->ta_start_out = tas_attn;
      tape_out->ta_start_lse = tas_lse;
    }
    if (save_rank >= EvoTapeTierRank(EvoTapeTier::kT4)) {
      // ta_start_ln_in pruned (not needed for activation-only backward).
      tape_out->ta_start_qkvg = tas_qkvg;
      tape_out->ta_start_bias = tas_bias;
    }
  }

  // ------------------------------------------------------------------------
  // 8. TriangleAttentionEndingNode (8x8 tiled transpose, bcast=1, slot=8)
  // ------------------------------------------------------------------------
  mx::array tae_w_qkvg = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.ta_end_w_qkvg,
                                   {kEvoTrunkCz, 4 * kEvoTrunkCz});
  mx::array tae_gb = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.ta_end_gb,
                               {kEvoTrunkHtri, kEvoTrunkDtri});
  mx::array tae_w_o = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.ta_end_w_o,
                                {kEvoTrunkCz, kEvoTrunkCz});

  mx::array tae_attn_t = dummy_bf16;
  mx::array tae_qkvg = dummy_bf16;
  mx::array tae_lse = dummy_bf16;
  if (use_kv_only) {
    mx::array w_q = mx::slice(tae_w_qkvg, {0, 0}, {kEvoTrunkCz, kEvoTrunkCz});
    mx::array w_kv =
        mx::slice(tae_w_qkvg, {0, kEvoTrunkCz}, {kEvoTrunkCz, 3 * kEvoTrunkCz});
    mx::array w_g =
        mx::slice(tae_w_qkvg, {0, 3 * kEvoTrunkCz}, {kEvoTrunkCz, 4 * kEvoTrunkCz});
    mx::array kv = mx::reshape(
        mx::matmul(mx::reshape(tae_ln_t, {T * M, kEvoTrunkCz}), w_kv),
        tri_kv_shape);
    auto tae_res =
        use_kv_coop
            ? FlashTriAttnKvOnlyCoopForward(
                  {tae_ln_t, kv, w_q, w_g, tae_gb, *ctx.safe_pair_col_bias,
                   tae_bias_t},
                  static_cast<int>(kEvoTrunkHtri),
                  static_cast<int>(kEvoTrunkDtri), 1.0f, kv_save_lse)
            : FlashTriAttnKvOnlyForward(
                  {tae_ln_t, kv, w_q, w_g, tae_gb, *ctx.safe_pair_col_bias,
                   tae_bias_t},
                  static_cast<int>(kEvoTrunkHtri),
                  static_cast<int>(kEvoTrunkDtri), 1.0f, kv_save_lse);
    tae_attn_t = tae_res[0];
    if (kv_save_lse) tae_lse = tae_res[1];
  } else {
    tae_qkvg = mx::reshape(
        mx::matmul(mx::reshape(tae_ln_t, {T * M, kEvoTrunkCz}), tae_w_qkvg),
        tri_qkvg_shape);
    auto tae_res = RunFlashQkvg(batched, tae_qkvg, tae_gb,
                                *ctx.safe_pair_col_bias, tae_bias_t);
    tae_attn_t = tae_res[0];
    tae_lse = tae_res[1];
  }
  mx::array pt_ln = pair;
  if (use_ta_out_post) {
    mx::array tae_b_o =
        SliceF32(f32_slab, b_f32, kEvoF32Off.ta_end_b_o, {kEvoTrunkCz});
    mx::array pt_ln_s =
        SliceF32(f32_slab, b_f32, kEvoF32Off.pair_trans_ln_s, {kEvoTrunkCz});
    mx::array pt_ln_o =
        SliceF32(f32_slab, b_f32, kEvoF32Off.pair_trans_ln_o, {kEvoTrunkCz});
    const bool do_pair_drop =
        (ctx.eff_dr_pair > 0.0f && ctx.eff_dr_pair < 1.0f);
    mx::array mask_or_rng =
        !do_pair_drop
            ? empty_bf16
            : (use_drop_masks
                   ? SlicePairDropMaskSite(pair_rng_or_mask, T, N, 3)
                   : SliceRngKeySite(rng_b, T, batched,
                                     static_cast<int>(kEvoSlotTaEnd)));
    auto post_tae = TriAttnOutPostForward(
        {pair, mx::reshape(tae_attn_t, pshape), tae_w_o, tae_b_o,
         *ctx.pair_col_valid, pt_ln_s, pt_ln_o, empty_bf16, mask_or_rng},
        /*mode=*/3, /*use_precomputed_mask=*/use_drop_masks,
        ctx.eff_dr_pair, ctx.eps);
    pair = post_tae[0];
    pt_ln = post_tae[1];
  } else {
    mx::array tae_out_t = mx::reshape(
        mx::matmul(mx::reshape(tae_attn_t, {T * M, kEvoTrunkCz}), tae_w_o),
        pshape);

    auto post_tae = RunPairPost(
        /*mode=*/3, batched, T, N, ctx.eff_dr_pair, ctx.eps, pair, tae_out_t,
        dummy_bf16, *ctx.pair_col_valid, bf16_slab, f32_slab, pair_rng_or_mask,
        use_drop_masks,
        static_cast<uint64_t>(b_f32 + kEvoF32Off.ta_end_b_o), 0,
        static_cast<uint64_t>(b_f32 + kEvoF32Off.pair_trans_ln_s),
        static_cast<uint64_t>(b_f32 + kEvoF32Off.pair_trans_ln_o),
        0, static_cast<uint64_t>(kEvoSlotTaEnd));
    pair = post_tae[0];
    pt_ln = post_tae[1];
  }
  if (tape_out) {
    const int save_rank = EvoTapeTierRank(save_tier);
    if (save_rank >= EvoTapeTierRank(EvoTapeTier::kT2)) {
      if (!save_slim_ta) tape_out->pair_after_tae = pair;
      tape_out->ta_end_out = tae_attn_t;
      tape_out->ta_end_lse = tae_lse;
    }
    if (save_rank >= EvoTapeTierRank(EvoTapeTier::kT4)) {
      // ta_end_ln_in and pt_ln_in pruned (not needed for activation-only bwd).
      tape_out->ta_end_qkvg = tae_qkvg;
      tape_out->ta_end_bias = tae_bias_t;
    }
  }

  // ------------------------------------------------------------------------
  // 9. PairTransition (dropout_rate = 0.0)
  // ------------------------------------------------------------------------
  const bool need_pt_mask =
      (tape_out != nullptr &&
       EvoTapeTierRank(save_tier) >= EvoTapeTierRank(EvoTapeTier::kT2));
  if (need_pt_mask) {
    mx::array pt_w1 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.pair_trans_w1,
                                {kEvoTrunkCz, kEvoTrunkHpt});
    mx::array pt_b1 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.pair_trans_b1,
                                {kEvoTrunkHpt});
    mx::array pt_w2 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.pair_trans_w2,
                                {kEvoTrunkHpt, kEvoTrunkCz});
    mx::array pt_b2 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.pair_trans_b2,
                                {kEvoTrunkCz});
    auto pt_res = PairTransitionAddResForward(
        {pt_ln, pt_w1, pt_b1, pt_w2, pt_b2, pair}, /*need_mask=*/true);
    pair = pt_res[0];
    tape_out->pt_relu_mask_u32 = pt_res[1];
  } else if (!ctx.opm_first && !ctx.pair_only &&
             precomputed_msa_row_bias_io != nullptr &&
             next_bf16_block_base >= 0 && next_f32_block_base >= 0 &&
             use_nax_pt && UseM7MonomerEpilogueEnv()) {
    auto pt_ep = RunPairTransAddResLnProj8C128(
        batched, T, N, pt_ln, bf16_slab, f32_slab, pair, b_bf16, b_f32,
        next_bf16_block_base, next_f32_block_base,
        /*emit_next_ln=*/false, /*write_proj8=*/true, ctx.eps);
    pair = pt_ep[0];
    *precomputed_msa_row_bias_io = pt_ep[2];
  } else if (use_nax_pt) {
    pair = PairTransitionAddResC128FromSlab(
        pt_ln, bf16_slab, pair,
        b_bf16 + kEvoBf16Off.pair_trans_w1,
        b_bf16 + kEvoBf16Off.pair_trans_b1,
        b_bf16 + kEvoBf16Off.pair_trans_w2,
        b_bf16 + kEvoBf16Off.pair_trans_b2,
        static_cast<int>(kEvoTrunkHpt));
  } else {
    mx::array pt_w1 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.pair_trans_w1,
                                {kEvoTrunkCz, kEvoTrunkHpt});
    mx::array pt_b1 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.pair_trans_b1,
                                {kEvoTrunkHpt});
    mx::array pt_w2 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.pair_trans_w2,
                                {kEvoTrunkHpt, kEvoTrunkCz});
    mx::array pt_b2 = SliceBf16(bf16_slab, b_bf16, kEvoBf16Off.pair_trans_b2,
                                {kEvoTrunkCz});
    mx::array pt_delta = PairTransitionForward(
        {pt_ln, pt_w1, pt_b1, pt_w2, pt_b2},
        /*add_residual=*/false, /*need_mask=*/false)[0];
    pair = mx::add(pair, pt_delta);
  }

  if (tape_out) {
    tape_out->approx_bytes = tape_out->ComputeBytes();
  }
}

void RunEvoBlockForward(const EvoTrunkBlockContext& ctx,
                        mx::array& msa,
                        mx::array& pair,
                        const mx::array& msa_mask,
                        const mx::array& pair_mask,
                        EvoTapeTier save_tier,
                        EvoTrunkBlockTape* tape_out) {
  RunEvoBlockForwardImpl(ctx, msa, pair, msa_mask, pair_mask, save_tier,
                         tape_out, /*scratch=*/nullptr);
}

void RunEvoBlockForwardWithM7(
    const EvoTrunkBlockContext& ctx,
    mx::array& msa,
    mx::array& pair,
    const mx::array& msa_mask,
    const mx::array& pair_mask,
    EvoTapeTier save_tier,
    EvoTrunkBlockTape* tape_out,
    const M7T0TrunkScratch* m7_scratch,
    std::optional<mx::array>* precomputed_msa_row_bias_io,
    int64_t next_bf16_block_base,
    int64_t next_f32_block_base) {
  TrunkLoopScratch scratch;
  const TrunkLoopScratch* scratch_ptr = nullptr;
  if (m7_scratch != nullptr && m7_scratch->arrays.size() >= 7) {
    scratch.dummy_bf16 = m7_scratch->arrays[0];
    scratch.dummy_u32 = m7_scratch->arrays[1];
    scratch.empty_bf16 = m7_scratch->arrays[2];
    scratch.zero_bf16_scalar = m7_scratch->arrays[3];
    if (!m7_scratch->pair_only && m7_scratch->S > 2) {
      scratch.mc_zero_bias = m7_scratch->arrays[4];
    }
    if (!m7_scratch->pair_only && m7_scratch->num_blocks > 0) {
      scratch.opm_b_lr_all = m7_scratch->arrays[5];
      scratch.mc_b_o_all = m7_scratch->arrays[6];
    }
    scratch_ptr = &scratch;
  }
  RunEvoBlockForwardImpl(ctx, msa, pair, msa_mask, pair_mask, save_tier,
                         tape_out, scratch_ptr, precomputed_msa_row_bias_io,
                         next_bf16_block_base, next_f32_block_base);
}

// ============================================================================
// Differentiable Evoformer Trunk Forward & Release API
// ============================================================================

bool EvoTrunkGradAvailable() { return Metal4NaxAvailable(); }

std::vector<mx::array> EvoTrunkGradForward(const std::vector<mx::array>& xs,
                                           int64_t num_blocks,
                                           int requested_tier,
                                           bool pair_only,
                                           bool opm_first,
                                           bool consume_once,
                                           float dropout_rate_msa,
                                           float dropout_rate_pair,
                                           float eps) {
  if (xs.size() != 8) {
    throw std::invalid_argument("EvoTrunkGradForward: expected 8 inputs");
  }
  const mx::Dtype orig_msa_dt = xs[0].dtype();
  const mx::Dtype orig_pair_dt = xs[1].dtype();
  const mx::Dtype orig_msa_mask_dt = xs[2].dtype();

  mx::array msa_act = EnsureZeroOffsetIfMisaligned(
      xs[0].dtype() == mx::bfloat16
          ? xs[0]
          : mx::astype(xs[0], mx::bfloat16),
      8);
  mx::array pair_act = EnsureZeroOffsetIfMisaligned(
      xs[1].dtype() == mx::bfloat16
          ? xs[1]
          : mx::astype(xs[1], mx::bfloat16),
      8);
  mx::array msa_mask_in = mx::contiguous(xs[2]);
  mx::array pair_mask_f32 = xs[3].dtype() == mx::float32
                                ? mx::contiguous(xs[3])
                                : mx::contiguous(mx::astype(xs[3], mx::float32));
  mx::array bf16_slab = EnsureZeroOffsetIfMisaligned(xs[4], 8);
  mx::array f32_slab = EnsureZeroOffsetIfMisaligned(xs[5], 16);
  mx::array rng_keys = mx::contiguous(xs[6]);

  const bool batched = (msa_act.ndim() == 4);
  if ((!batched && msa_act.ndim() != 3) || pair_act.ndim() != msa_act.ndim()) {
    throw std::invalid_argument(
        "EvoTrunkGradForward: msa/pair must both be 3D or 4D");
  }
  const int lead = batched ? 1 : 0;
  const int T = batched ? msa_act.shape(0) : 1;
  const int S = msa_act.shape(lead + 0);
  int N = msa_act.shape(lead + 1);
  if (msa_act.shape(lead + 2) != kEvoTrunkCm ||
      (batched && pair_act.shape(0) != T) ||
      pair_act.shape(lead + 0) != N || pair_act.shape(lead + 1) != N ||
      pair_act.shape(lead + 2) != kEvoTrunkCz) {
    throw std::invalid_argument(
        "EvoTrunkGradForward: expected AF2 dims c_m=256, c_z=128");
  }
  if (bf16_slab.dtype() != mx::bfloat16 || f32_slab.dtype() != mx::float32 ||
      rng_keys.dtype() != mx::uint32) {
    throw std::invalid_argument("EvoTrunkGradForward: slab/rng dtype mismatch");
  }

  // Normalize masks for unbatched vs batched broadcast support.
  int Tm_msa = 1;
  mx::array msa_mask_f32 =
      msa_mask_in.dtype() == mx::float32
          ? msa_mask_in
          : mx::astype(msa_mask_in, mx::float32);
  if (batched) {
    if (msa_mask_f32.ndim() == 2 && msa_mask_f32.shape(0) == S &&
        msa_mask_f32.shape(1) == N) {
      msa_mask_f32 = mx::reshape(msa_mask_f32, {1, S, N});
      Tm_msa = 1;
    } else if (msa_mask_f32.ndim() == 3 &&
               (msa_mask_f32.shape(0) == 1 || msa_mask_f32.shape(0) == T) &&
               msa_mask_f32.shape(1) == S && msa_mask_f32.shape(2) == N) {
      Tm_msa = msa_mask_f32.shape(0);
    } else {
      throw std::invalid_argument("EvoTrunkGradForward: msa_mask shape mismatch");
    }
  } else if (msa_mask_f32.ndim() != 2 || msa_mask_f32.shape(0) != S ||
             msa_mask_f32.shape(1) != N) {
    throw std::invalid_argument("EvoTrunkGradForward: msa_mask shape mismatch");
  }

  int Tm_pair = 1;
  if (batched) {
    if (pair_mask_f32.ndim() == 2 && pair_mask_f32.shape(0) == N &&
        pair_mask_f32.shape(1) == N) {
      pair_mask_f32 = mx::reshape(pair_mask_f32, {1, N, N});
      Tm_pair = 1;
    } else if (pair_mask_f32.ndim() == 3 &&
               (pair_mask_f32.shape(0) == 1 || pair_mask_f32.shape(0) == T) &&
               pair_mask_f32.shape(1) == N && pair_mask_f32.shape(2) == N) {
      Tm_pair = pair_mask_f32.shape(0);
    } else {
      throw std::invalid_argument("EvoTrunkGradForward: pair_mask shape mismatch");
    }
  } else if (pair_mask_f32.ndim() != 2 || pair_mask_f32.shape(0) != N ||
             pair_mask_f32.shape(1) != N) {
    throw std::invalid_argument("EvoTrunkGradForward: pair_mask shape mismatch");
  }

  const bool rng_4d = (rng_keys.ndim() == 4);
  if ((!rng_4d && rng_keys.ndim() != 3) ||
      rng_keys.shape(rng_4d ? 1 : 0) < num_blocks ||
      rng_keys.shape(rng_4d ? 2 : 1) != 10 ||
      rng_keys.shape(rng_4d ? 3 : 2) != 2 ||
      (rng_4d && rng_keys.shape(0) != 1 && rng_keys.shape(0) != T)) {
    throw std::invalid_argument(
        "EvoTrunkGradForward: rng_keys must be [B,10,2] or [T,B,10,2]");
  }
  const bool rng_batched = (batched && rng_4d && rng_keys.shape(0) > 1);

  if (num_blocks <= 0 || N == 0 || (!pair_only && S == 0)) {
    EvoTrunkTapeEntry empty_entry;
    empty_entry.num_blocks = 0;
    empty_entry.pair_only = pair_only;
    empty_entry.opm_first = opm_first;
    empty_entry.consume_once = consume_once;
    auto [tid, ep] = GlobalEvoTrunkTapeStore().Register(std::move(empty_entry));
    mx::array tok = mx::array({tid, ep}, mx::uint64);
    return {orig_msa_dt == mx::bfloat16 ? msa_act : mx::astype(msa_act, orig_msa_dt),
            orig_pair_dt == mx::bfloat16 ? pair_act : mx::astype(pair_act, orig_pair_dt),
            tok};
  }

  if (bf16_slab.size() < static_cast<size_t>(num_blocks * kEvoBf16Off.stride) ||
      f32_slab.size() < static_cast<size_t>(num_blocks * kEvoF32Off.stride)) {
    throw std::invalid_argument("EvoTrunkGradForward: weight slab too small");
  }

  const bool use_dropout =
      ReadUseDropoutU8(xs[7], dropout_rate_msa, dropout_rate_pair);
  const float eff_dr_msa = use_dropout ? dropout_rate_msa : 0.0f;
  const float eff_dr_pair = use_dropout ? dropout_rate_pair : 0.0f;

  // Wave M7-2: analyze N_real compaction (default ON unless METALJAX_NREAL_COMPACT=0).
  const int N_full = N;
  mx::array msa_full_ref = msa_act;
  mx::array pair_full_ref = pair_act;
  NRealCompactionPlan compact_plan =
      AnalyzeNRealCompaction(pair_mask_f32, T, N_full);
  if (compact_plan.active && !pair_only) {
    if (!ValidateMsaMaskForCompaction(msa_mask_f32, compact_plan)) {
      compact_plan.active = false;
    }
  }
  std::optional<mx::array> orig_idx_opt;
  if (compact_plan.active) {
    if (pair_only) {
      mx::array dummy_msa_1 =
          batched ? mx::zeros({T, 1, N_full, kEvoTrunkCm}, mx::bfloat16)
                  : mx::zeros({1, N_full, kEvoTrunkCm}, mx::bfloat16);
      mx::array dummy_mm_1 =
          batched ? mx::zeros({1, 1, N_full}, mx::float32)
                  : mx::zeros({1, N_full}, mx::float32);
      auto gathered = GatherNRealInputs(
          {dummy_msa_1, pair_act, dummy_mm_1, pair_mask_f32}, compact_plan);
      pair_act = gathered[1];
      pair_mask_f32 = gathered[3];
    } else {
      auto gathered = GatherNRealInputs(
          {msa_act, pair_act, msa_mask_f32, pair_mask_f32}, compact_plan);
      msa_act = gathered[0];
      pair_act = gathered[1];
      msa_mask_f32 = gathered[2];
      pair_mask_f32 = gathered[3];
    }
    N = compact_plan.N_pad;
    orig_idx_opt = MakeOrigIdxIfNonIdentity(compact_plan);
  }

  const bool use_nax_pt = Metal4NaxAvailable() && (T * N * N >= 16);

  const EvoTapeTier req_tier = static_cast<EvoTapeTier>(requested_tier);
  if (req_tier != EvoTapeTier::kAuto &&
      !IsValidExplicitEvoTapeTier(static_cast<uint8_t>(req_tier))) {
    throw std::invalid_argument("EvoTrunkGradForward: invalid requested_tier");
  }
  const EvoTrunkBudgetPlan budget_plan = PlanEvoTrunkBudgeted(
      static_cast<int>(num_blocks), T, S, N, req_tier, pair_only,
      /*prune_t4_ln=*/true, opm_first);
  const std::vector<EvoTapeTier>& tier_plan = budget_plan.tiers;
  const bool plan_keep_full_pair_tape =
      (req_tier == EvoTapeTier::kAuto) &&
      IsEvoTrunkPlanFullPairTape(tier_plan, budget_plan.planned_tape_bytes,
                                 T, S, N, pair_only, /*prune_t4_ln=*/true,
                                 opm_first);
  const int eval_every = budget_plan.eval_every_fwd;
  const uint64_t pressure_sync_bytes =
      ResolveDynamicPressureSyncBytes(budget_plan);
  if (std::getenv("METALJAX_EVO_TRUNK_DEBUG_PLAN")) {
    int cnt[6] = {0, 0, 0, 0, 0, 0};
    for (auto t : tier_plan) {
      int idx = static_cast<int>(t);
      if (idx >= 0 && idx <= 5) ++cnt[idx];
    }
    const int64_t foot = ri_phys_footprint_now();
    std::fprintf(stderr,
                 "[MetalTapePlanner] B=%lld T=%d S=%d N=%d pair_only=%d req=%d "
                 "phys=%.2fGiB eval_fwd=%d psync=%.2fGiB "
                 "counts={T0:%d,T1:%d,T2:%d,T2.5_YT:%d,T3_TM:%d,T4:%d}\n",
                 static_cast<long long>(num_blocks), T, S, N,
                 pair_only ? 1 : 0, requested_tier,
                 static_cast<double>(foot) / static_cast<double>(1ULL << 30),
                 eval_every,
                 static_cast<double>(pressure_sync_bytes) /
                     static_cast<double>(1ULL << 30),
                 cnt[0], cnt[1], cnt[2], cnt[5], cnt[3], cnt[4]);
  }

  bf16_slab = mx::reshape(bf16_slab, {static_cast<mx::ShapeElem>(bf16_slab.size())});
  f32_slab = mx::reshape(f32_slab, {static_cast<mx::ShapeElem>(f32_slab.size())});

  mx::array eps_arr = mx::reshape(mx::array(eps, mx::float32), {1});
  mx::array pair_mask_bf16 = mx::astype(pair_mask_f32, mx::bfloat16);
  // Preserve original msa_mask dtype in pair_only so opm_denom matches modules.py:1928!
  mx::array msa_mask_for_blk =
      pair_only ? ((orig_msa_mask_dt == mx::bfloat16)
                       ? mx::astype(msa_mask_f32, mx::bfloat16)
                       : msa_mask_f32)
                : mx::astype(msa_mask_f32, mx::bfloat16);

  EvoTrunkBlockContext ctx;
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
  ctx.bf16_slab = bf16_slab;
  ctx.f32_slab = f32_slab;
  ctx.eps_arr = eps_arr;
  ctx.orig_idx = orig_idx_opt;

  auto [safe_pair_row_bias, pair_row_valid] =
      BuildSafeMaskBias(pair_mask_f32, Tm_pair, N, N, batched);
  mx::array pair_mask_t = batched ? mx::swapaxes(pair_mask_f32, 1, 2)
                                  : mx::transpose(pair_mask_f32);
  auto [safe_pair_col_bias, pair_col_valid] =
      BuildSafeMaskBias(pair_mask_t, Tm_pair, N, N, batched);
  ctx.safe_pair_row_bias = safe_pair_row_bias;
  ctx.pair_row_valid = pair_row_valid;
  ctx.safe_pair_col_bias = safe_pair_col_bias;
  ctx.pair_col_valid = pair_col_valid;

  if (!pair_only) {
    mx::array opm_norm =
        batched ? mx::matmul(mx::swapaxes(msa_mask_f32, 1, 2), msa_mask_f32)
                : mx::matmul(mx::transpose(msa_mask_f32), msa_mask_f32);
    ctx.opm_inv_norm = mx::divide(
        mx::array(1.0f, mx::float32),
        mx::add(opm_norm, mx::array(1.0e-3f, mx::float32)));
    auto [safe_msa_row_bias, msa_row_valid] =
        BuildSafeMaskBias(msa_mask_f32, Tm_msa, S, N, batched);
    ctx.safe_msa_row_bias = safe_msa_row_bias;
    ctx.msa_row_valid = msa_row_valid;
    if (S > 2) {
      mx::array m_t = batched ? mx::swapaxes(msa_mask_f32, 1, 2)
                              : mx::transpose(msa_mask_f32);
      mx::array raw = mx::astype(
          mx::multiply(mx::array(1.0e9f, mx::float32),
                       mx::subtract(m_t, mx::array(1.0f, mx::float32))),
          mx::bfloat16);
      ctx.msa_col_raw_bias = batched ? mx::reshape(raw, {Tm_msa, N, 1, 1, S})
                                     : mx::reshape(raw, {N, 1, 1, S});
    } else if (S == 2) {
      ctx.msa_mask_s2_sanitized =
          mx::greater(msa_mask_f32, mx::array(0.5f, mx::float32));
    }
  }

  EvoTrunkTapeEntry entry;
  entry.num_blocks = static_cast<int>(num_blocks);
  entry.pair_only = pair_only;
  entry.opm_first = opm_first;
  entry.consume_once = consume_once;
  entry.blocks.resize(static_cast<size_t>(num_blocks));
  entry.compact_plan = compact_plan;
  entry.compact_orig_idx = orig_idx_opt;

  const bool any_mask_batched = (Tm_msa > 1) || (Tm_pair > 1);
  const bool use_indexed_drop = orig_idx_opt.has_value();
  const bool use_drop_masks =
      (eff_dr_pair > 0.0f && eff_dr_pair < 1.0f &&
       (use_indexed_drop || UseTrunkDropoutMasks()));
  std::vector<mx::array> prev_eval;
  std::optional<mx::array> precomputed_msa_row_bias;
  const bool chain_monomer_epilogue =
      !opm_first && !pair_only && UseM7MonomerEpilogueEnv();

  // Hoist loop-invariant dummy/zero arrays and per-block f32->bf16 bias casts.
  TrunkLoopScratch scratch;
  scratch.dummy_bf16 = mx::zeros({8}, mx::bfloat16);
  scratch.dummy_u32 = mx::zeros({4}, mx::uint32);
  scratch.empty_bf16 = mx::zeros({0}, mx::bfloat16);
  scratch.zero_bf16_scalar = mx::array(0.0f, mx::bfloat16);
  if (!pair_only) {
    if (S > 2) {
      scratch.mc_zero_bias =
          batched ? mx::zeros({1, kEvoTrunkHmsa, S, S}, mx::bfloat16)
                  : mx::zeros({kEvoTrunkHmsa, S, S}, mx::bfloat16);
    }
    mx::array f32_2d = mx::reshape(
        mx::slice(f32_slab, {0},
                  {static_cast<mx::ShapeElem>(num_blocks * kEvoF32Off.stride)}),
        {static_cast<mx::ShapeElem>(num_blocks),
         static_cast<mx::ShapeElem>(kEvoF32Off.stride)});
    scratch.opm_b_lr_all = mx::astype(
        mx::slice(f32_2d, {0, static_cast<mx::ShapeElem>(kEvoF32Off.opm_b_lr)},
                  {static_cast<mx::ShapeElem>(num_blocks),
                   static_cast<mx::ShapeElem>(kEvoF32Off.opm_b_lr +
                                              2 * kEvoTrunkCopm)}),
        mx::bfloat16);
    scratch.mc_b_o_all = mx::astype(
        mx::slice(f32_2d, {0, static_cast<mx::ShapeElem>(kEvoF32Off.msa_col_b_o)},
                  {static_cast<mx::ShapeElem>(num_blocks),
                   static_cast<mx::ShapeElem>(kEvoF32Off.msa_col_b_o +
                                              kEvoTrunkCm)}),
        mx::bfloat16);
  }

  auto cur_handles = [&]() -> std::vector<mx::array> {
    if (pair_only) return {pair_act};
    if (precomputed_msa_row_bias.has_value()) {
      return {msa_act, pair_act, *precomputed_msa_row_bias};
    }
    return {msa_act, pair_act};
  };

  for (int64_t b = 0; b < num_blocks; ++b) {
    ctx.block_idx = b;
    ctx.bf16_block_base = b * kEvoBf16Off.stride;
    ctx.f32_block_base = b * kEvoF32Off.stride;
    if (rng_4d) {
      const int rt = rng_keys.shape(0);
      ctx.rng_b = mx::contiguous(mx::reshape(
          mx::slice(rng_keys, {0, static_cast<int>(b), 0, 0},
                    {rt, static_cast<int>(b + 1), 10, 2}),
          {rt, 10, 2}));
    } else {
      ctx.rng_b = mx::contiguous(mx::reshape(
          mx::slice(rng_keys, {static_cast<int>(b), 0, 0},
                    {static_cast<int>(b + 1), 10, 2}),
          {10, 2}));
    }

    const EvoTapeTier blk_tier = tier_plan[static_cast<size_t>(b)];
    EvoTrunkBlockTape* tape_ptr =
        (blk_tier == EvoTapeTier::kT0)
            ? nullptr
            : &entry.blocks[static_cast<size_t>(b)];
    if (tape_ptr != nullptr) {
      tape_ptr->keep_full_pair_tape = plan_keep_full_pair_tape;
    }
    const int64_t next_b_bf16 =
        (chain_monomer_epilogue && (b + 1 < num_blocks))
            ? ((b + 1) * kEvoBf16Off.stride)
            : -1;
    const int64_t next_b_f32 =
        (chain_monomer_epilogue && (b + 1 < num_blocks))
            ? ((b + 1) * kEvoF32Off.stride)
            : -1;
    RunEvoBlockForwardImpl(
        ctx, msa_act, pair_act, msa_mask_for_blk, pair_mask_bf16, blk_tier,
        tape_ptr, &scratch,
        chain_monomer_epilogue ? &precomputed_msa_row_bias : nullptr,
        next_b_bf16, next_b_f32);
    ctx.rng_b.reset();

    const bool used_monomer_epilogue =
        (next_b_bf16 >= 0 && next_b_f32 >= 0 && use_nax_pt &&
         UseM7MonomerEpilogueEnv());
    const bool m_align32 =
        ((static_cast<uint64_t>(T) * static_cast<uint64_t>(N) *
          static_cast<uint64_t>(N)) %
         32ULL) == 0ULL;
    const GradVariantKey vkey{
        MakeGradVariantKey(
            S, N, batched, pair_only, opm_first, blk_tier, eff_dr_msa > 0.0f,
            eff_dr_pair > 0.0f, use_nax_pt, any_mask_batched, rng_batched,
            use_drop_masks, UseTrunkKvOnly(blk_tier, N), UseTriAttnOutPost(),
            UseTriMulOutPost() && UseFuseYtFwd()) |
            (static_cast<uint64_t>(UseM8ZeroStatsYt() ? 1 : 0) << 19) |
            (static_cast<uint64_t>(UseM8TrunkKvOnlyCoop() ? 1 : 0) << 20) |
            (static_cast<uint64_t>(M9PairTransMppV2Available() ? 1 : 0) << 21) |
            (static_cast<uint64_t>(used_monomer_epilogue ? 1 : 0) << 22) |
            (static_cast<uint64_t>(m_align32 ? 1 : 0) << 23) |
            (static_cast<uint64_t>(plan_keep_full_pair_tape ? 1 : 0) << 28) |
            (static_cast<uint64_t>(UseM11OpmFwd() ? 1 : 0) << 29),
        EncodeGradShapeSelectors(T, N)};
    if (!IsGradVariantProven(vkey)) {
      mx::eval(cur_handles());
      prev_eval.clear();
      MarkGradVariantProven(vkey);
    } else if (eval_every > 0 && (((b + 1) % eval_every == 0) || (b + 1 == num_blocks))) {
      // True keep=1 async window: settle the previous chunk before submitting
      // the next so non-taped intermediate buffers are reclaimed immediately.
      if (!prev_eval.empty()) {
        mx::eval(prev_eval);
        prev_eval.clear();
      }
      auto handles = cur_handles();
      if (IsGovernorUnderMemoryPressure(pressure_sync_bytes)) {
        mx::eval(handles);
      } else {
        mx::async_eval(handles);
        if (b + 1 < num_blocks) prev_eval = std::move(handles);
      }
    }
  }
  if (!prev_eval.empty()) {
    mx::eval(prev_eval);
    prev_eval.clear();
  }

  uint64_t total_bytes = 0;
  for (const auto& blk : entry.blocks) total_bytes += blk.approx_bytes;
  entry.total_bytes = total_bytes;

  auto [tape_id, epoch] =
      GlobalEvoTrunkTapeStore().Register(std::move(entry));
  mx::array tape_token = mx::array({tape_id, epoch}, mx::uint64);

  if (compact_plan.active) {
    if (pair_only) {
      pair_act = ScatterNRealOutputs({pair_act}, {pair_full_ref}, compact_plan)[0];
    } else {
      auto scattered = ScatterNRealOutputs(
          {msa_act, pair_act}, {msa_full_ref, pair_full_ref}, compact_plan);
      msa_act = scattered[0];
      pair_act = scattered[1];
    }
  }

  if (orig_msa_dt != mx::bfloat16) msa_act = mx::astype(msa_act, orig_msa_dt);
  if (orig_pair_dt != mx::bfloat16) pair_act = mx::astype(pair_act, orig_pair_dt);
  return {msa_act, pair_act, tape_token};
}

std::vector<mx::array> EvoTrunkReleaseTape(const mx::array& tape_token) {
  if (tape_token.size() != 2) {
    throw std::invalid_argument(
        "EvoTrunkReleaseTape: expected [2] uint64 tape token");
  }
  mx::array tok = tape_token.dtype() == mx::uint64
                      ? mx::contiguous(tape_token)
                      : mx::contiguous(mx::astype(tape_token, mx::uint64));
  tok.eval();
  const uint64_t* p = tok.data<uint64_t>();
  GlobalEvoTrunkTapeStore().Release(p[0], p[1]);
  return {mx::zeros({1}, mx::uint8)};
}

}  // namespace metaljax

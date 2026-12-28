#include "m8_hooks.h"
#include "m10_hooks.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "flash_tri_attn.h"
#include "haiku_ln.h"
#include "mlx/mlx.h"
#include "mlx_metal_encoder.h"

// Wave M8-4: Fused Triangle Attention backward prep & dQKV+d_normed_g epilogue.
//
// Hard lossless 16-bit invariants:
//   - Exact BF16 x BF16 -> FP32 accumulation (MLX_ENABLE_TF32=0).
//   - Exact metal::precise::exp and metal::precise::log2 (zero fast/native exp).
//   - Exact BF16 rounding boundaries:
//       * RunDQkvAddNormedC128: bf16(float(bf16(mm_f32)) + float(d_normed_g))
//       * RunLnProj4QkvFgBwdPrep:
//           - lnv rounded to bf16 before proj4, W_qkv, and W_g matmuls
//           - G_pre rounded to bf16 before adding gb
//           - Drow accumulated in FP32 across D before G_attn / d_G_pre stores
//           - L_eff_D = float2(lm_eff, Drow) matching flash_tri_attn.cc:7976
//
// Positional ABI for RunLnProj4QkvFgBwdPrep(inputs, H, D, scale, eps):
//   inputs (10 or 11 arrays):
//     [0] pair_src   [T, N, N, 128] bf16 (or [N, N, 128] for T=1)
//     [1] ln_s       [128] f32
//     [2] ln_o       [128] f32
//     [3] feat_2d_w  [128, 4] bf16
//     [4] w_qkv      [128, 384] bf16
//     [5] w_g        [128, 128] bf16
//     [6] gb         [H, D] or [T, H, D] bf16
//     [7] d_attn     [T, N, N, H, D] bf16  (G_out)
//     [8] y_gated    [T, N, N, H, D] bf16  (Y_gated = saved attn out)
//     [9] lse        [T, N, H, N, 2] f32   (saved {lm, li})
//    [10] (optional) transpose_tag: empty (size()==0) -> ta_start (false),
//                    non-empty (size()>0) -> ta_end (true).
//                    Omitted (size()==10) -> ta_start (false).
//
// Opt-out env toggle: METALJAX_M8_TRIATTN_PREP=0.

namespace metaljax {

bool M8PrepTapeAvailable() { return true; }

namespace {

namespace mx = mlx::core;

constexpr int kC = 128;
constexpr int kH = 4;
constexpr int kD = 32;
constexpr int kQkvC = 3 * kC;  // 384

bool M8TriAttnPrepEnabled() {
  const char* s = std::getenv("METALJAX_M8_TRIATTN_PREP");
  return (!s || std::strcmp(s, "0") != 0) && Metal4NaxAvailable();
}

int M8DQkvVariant() {
  const char* s = std::getenv("METALJAX_M8_DQKV_VARIANT");
  if (!s || !*s) return 3;  // 3 = 4-SG static MPP matmul2d<32, 32, 64> (426.9 GB/s @ N=800)
  return std::atoi(s);
}

int M8PrepMode() {
  const char* s = std::getenv("METALJAX_M8_PREP_MODE");
  if (s && *s) {
    const int val = std::atoi(s);
    if (val == 5 && !M10PostOpsV4MppEnvEnabled()) return 3;
    return val;
  }
  const char* m = std::getenv("METALJAX_M8_PREP_MPP");
  if (m && *m) return (std::atoi(m) != 0) ? 1 : 0;
  return M10PostOpsV4MppEnvEnabled() ? 5 : 3;
}

inline mx::array AsContigBf16(const mx::array& a) {
  return (a.is_available() && a.dtype() == mx::bfloat16 &&
          a.flags().row_contiguous)
             ? a
             : mx::contiguous(a.dtype() == mx::bfloat16
                                  ? a
                                  : mx::astype(a, mx::bfloat16));
}

inline mx::array AsContigF32(const mx::array& a) {
  return (a.is_available() && a.dtype() == mx::float32 &&
          a.flags().row_contiguous)
             ? a
             : mx::contiguous(a.dtype() == mx::float32
                                  ? a
                                  : mx::astype(a, mx::float32));
}

inline mx::array RealignIfNeeded(const mx::array& a, size_t align_bytes) {
  if (!a.is_available() ||
      (static_cast<size_t>(a.offset()) & (align_bytes - 1)) != 0) {
    return mx::copy(a);
  }
  return a;
}

const std::string kM8PrepMslSrc = R"MSL(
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

constant float kM8Log2E = 1.4426950408889634f;

inline float4 m8_bf4_to_f4(bf16x4 v) {
  return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}
inline bf16x4 m8_f4_to_bf4(float4 v) {
  return bf16x4(bf16(v[0]), bf16(v[1]), bf16(v[2]), bf16(v[3]));
}
inline float4 m8_round_bf4(float4 v) {
  return m8_bf4_to_f4(m8_f4_to_bf4(v));
}

inline float m8_exact_sigmoid(float x) {
  const float e = metal::precise::exp(-fabs(x));
  const float d = 1.0f + e;
  return (x >= 0.0f) ? (1.0f / d) : (e / d);
}

inline short2 m8_nax_coord(ushort lane) {
  short qid = lane >> 2;
  short fm = ((qid & 4) | ((lane >> 1) & 3));
  short fn = ((qid & 2) | (lane & 1)) * 4;
  return short2(fn, fm);
}

inline void m8_load_frag_dev(thread frag_bf16& dst, const device bf16* src,
                             int row_off, int col_off, int ld, short2 sc) {
  const bf16x4 v0 = *(const device bf16x4*)(src + long(row_off + sc.y) * long(ld) + col_off + sc.x);
  const bf16x4 v1 = *(const device bf16x4*)(src + long(row_off + sc.y + 8) * long(ld) + col_off + sc.x);
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

inline void m8_load_frag_dev_rows(thread frag_bf16& dst, const device bf16* src,
                                  int row_off, int col_off, int max_rows, int ld, short2 sc) {
  const int r0 = row_off + sc.y;
  const int r1 = r0 + 8;
  const bf16x4 v0 = (r0 < max_rows)
      ? *(const device bf16x4*)(src + long(r0) * long(ld) + col_off + sc.x)
      : bf16x4(bf16(0.0f));
  const bf16x4 v1 = (r1 < max_rows)
      ? *(const device bf16x4*)(src + long(r1) * long(ld) + col_off + sc.x)
      : bf16x4(bf16(0.0f));
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

inline void m8_load_frag_tg(thread frag_bf16& dst, const threadgroup bf16* src,
                            int row_off, int col_off, int ld, short2 sc) {
  const bf16x4 v0 = *(const threadgroup bf16x4*)(src + (row_off + sc.y) * ld + col_off + sc.x);
  const bf16x4 v1 = *(const threadgroup bf16x4*)(src + (row_off + sc.y + 8) * ld + col_off + sc.x);
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

inline void m8_store_frag_dev_rows(const thread frag_f32& src, device bf16* dst,
                                   int row_off, int col_off, int max_rows, int ld, short2 sc) {
  const int r0 = row_off + sc.y;
  const int r1 = r0 + 8;
  if (r0 < max_rows) {
    *(device bf16x4*)(dst + long(r0) * long(ld) + col_off + sc.x) =
        bf16x4(bf16(src[0]), bf16(src[1]), bf16(src[2]), bf16(src[3]));
  }
  if (r1 < max_rows) {
    *(device bf16x4*)(dst + long(r1) * long(ld) + col_off + sc.x) =
        bf16x4(bf16(src[4]), bf16(src[5]), bf16(src[6]), bf16(src[7]));
  }
}

inline void m8_store_frag_f32_tg(const thread frag_f32& src, threadgroup bf16* dst,
                                 int row_off, int col_off, int ld, short2 sc) {
  *(threadgroup bf16x4*)(dst + (row_off + sc.y) * ld + col_off + sc.x) =
      bf16x4(bf16(src[0]), bf16(src[1]), bf16(src[2]), bf16(src[3]));
  *(threadgroup bf16x4*)(dst + (row_off + sc.y + 8) * ld + col_off + sc.x) =
      bf16x4(bf16(src[4]), bf16(src[5]), bf16(src[6]), bf16(src[7]));
}

template <bool trans_b>
inline void m8_nax_mma_16x32x16(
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

kernel void m8_copy_bytes(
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

// ============================================================================
// Part B1: Fused d_normed = bf16(bf16(d_qkv @ W) + d_normed_g)  (C = 128)
// Static tensor_inline MPP matmul2d (zero register spill, ~406 GB/s on M5 Max).
// ============================================================================
struct M8DQkvParams {
  int32_t M;
  int32_t w_ld;
};

template <bool TRANS_W, bool ALIGN_M32, int NSG, int M_PER_SG, int N_PER_SG, int K_STEP>
inline void m8_dqkv_mpp_impl(
    const device bf16* d_qkv,
    const device bf16* w_qkv,
    const device bf16* d_normed_g,
    device bf16* d_normed,
    constant M8DQkvParams& p,
    uint3 tg,
    uint sg) {
  const int M = p.M;
  const int w_ld = p.w_ld;
  constexpr int TG_N = NSG * N_PER_SG;
  const int m_base = int(tg.y) * M_PER_SG;
  const int n_base = int(tg.x) * TG_N + int(sg) * N_PER_SG;
  if (m_base >= M || n_base >= 128) return;

  auto tA = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(d_qkv), dextents<int32_t, 2>(384, M),
      array<int32_t, 2>{1, 384});
  auto tB = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_qkv),
      TRANS_W ? dextents<int32_t, 2>(384, 128) : dextents<int32_t, 2>(128, 384),
      array<int32_t, 2>{1, w_ld});

  constexpr auto desc_mul = matmul2d_descriptor(
      M_PER_SG, N_PER_SG, K_STEP, false, TRANS_W, false,
      matmul2d_descriptor::mode::multiply);
  constexpr auto desc_mac = matmul2d_descriptor(
      M_PER_SG, N_PER_SG, K_STEP, false, TRANS_W, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mul, execution_simdgroup> op_mul;
  matmul2d<desc_mac, execution_simdgroup> op_mac;

  if constexpr (ALIGN_M32) {
    auto sA0 = tA.template slice<K_STEP, M_PER_SG>(0, m_base);
    if constexpr (TRANS_W) {
      auto sB0 = tB.template slice<K_STEP, N_PER_SG>(0, n_base);
      auto acc = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
      op_mul.run(sA0, sB0, acc);
      #pragma unroll
      for (int k = K_STEP; k < 384; k += K_STEP) {
        auto sA = tA.template slice<K_STEP, M_PER_SG>(k, m_base);
        auto sB = tB.template slice<K_STEP, N_PER_SG>(k, n_base);
        op_mac.run(sA, sB, acc);
      }
      #pragma unroll
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          auto idx = acc.get_multidimensional_index(i);
          const long off = long(m_base + int(idx[1])) * 128L + long(n_base + int(idx[0]));
          d_normed[off] = bf16(float(bf16(acc[i])) + float(d_normed_g[off]));
        }
      }
    } else {
      auto sB0 = tB.template slice<N_PER_SG, K_STEP>(n_base, 0);
      auto acc = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
      op_mul.run(sA0, sB0, acc);
      #pragma unroll
      for (int k = K_STEP; k < 384; k += K_STEP) {
        auto sA = tA.template slice<K_STEP, M_PER_SG>(k, m_base);
        auto sB = tB.template slice<N_PER_SG, K_STEP>(n_base, k);
        op_mac.run(sA, sB, acc);
      }
      #pragma unroll
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          auto idx = acc.get_multidimensional_index(i);
          const long off = long(m_base + int(idx[1])) * 128L + long(n_base + int(idx[0]));
          d_normed[off] = bf16(float(bf16(acc[i])) + float(d_normed_g[off]));
        }
      }
    }
  } else {
    auto sA0 = tA.slice(0, m_base);
    if constexpr (TRANS_W) {
      auto sB0 = tB.slice(0, n_base);
      auto acc = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
      op_mul.run(sA0, sB0, acc);
      #pragma unroll
      for (int k = K_STEP; k < 384; k += K_STEP) {
        auto sA = tA.slice(k, m_base);
        auto sB = tB.slice(k, n_base);
        op_mac.run(sA, sB, acc);
      }
      #pragma unroll
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          auto idx = acc.get_multidimensional_index(i);
          const int r = m_base + int(idx[1]);
          if (r < M) {
            const long off = long(r) * 128L + long(n_base + int(idx[0]));
            d_normed[off] = bf16(float(bf16(acc[i])) + float(d_normed_g[off]));
          }
        }
      }
    } else {
      auto sB0 = tB.slice(n_base, 0);
      auto acc = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
      op_mul.run(sA0, sB0, acc);
      #pragma unroll
      for (int k = K_STEP; k < 384; k += K_STEP) {
        auto sA = tA.slice(k, m_base);
        auto sB = tB.slice(n_base, k);
        op_mac.run(sA, sB, acc);
      }
      #pragma unroll
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          auto idx = acc.get_multidimensional_index(i);
          const int r = m_base + int(idx[1]);
          if (r < M) {
            const long off = long(r) * 128L + long(n_base + int(idx[0]));
            d_normed[off] = bf16(float(bf16(acc[i])) + float(d_normed_g[off]));
          }
        }
      }
    }
  }
}

#define DEF_DQKV_MPP(NAME, TRANS_W, ALIGN_M32, NSG, MPS, NPS, KS) \
kernel void NAME(                                                 \
    const device bf16* d_qkv      [[buffer(0)]],                  \
    const device bf16* w_qkv      [[buffer(1)]],                  \
    const device bf16* d_normed_g [[buffer(2)]],                  \
    device bf16* d_normed         [[buffer(3)]],                  \
    constant M8DQkvParams& p      [[buffer(4)]],                  \
    uint3 tg [[threadgroup_position_in_grid]],                    \
    uint sg  [[simdgroup_index_in_threadgroup]]) {                \
  m8_dqkv_mpp_impl<TRANS_W, ALIGN_M32, NSG, MPS, NPS, KS>(        \
      d_qkv, w_qkv, d_normed_g, d_normed, p, tg, sg);             \
}

// v0: 2-SG static tensor_inline matmul2d<32, 32, 128> (TG=32x64)
DEF_DQKV_MPP(m8_dqkv_v0_tb0_am, false, true,  2, 32, 32, 128)
DEF_DQKV_MPP(m8_dqkv_v0_tb0_ua, false, false, 2, 32, 32, 128)
DEF_DQKV_MPP(m8_dqkv_v0_tb1_am, true,  true,  2, 32, 32, 128)
DEF_DQKV_MPP(m8_dqkv_v0_tb1_ua, true,  false, 2, 32, 32, 128)

// v1: 4-SG static tensor_inline matmul2d<32, 32, 128> (TG=32x128)
DEF_DQKV_MPP(m8_dqkv_v1_tb0_am, false, true,  4, 32, 32, 128)
DEF_DQKV_MPP(m8_dqkv_v1_tb0_ua, false, false, 4, 32, 32, 128)
DEF_DQKV_MPP(m8_dqkv_v1_tb1_am, true,  true,  4, 32, 32, 128)
DEF_DQKV_MPP(m8_dqkv_v1_tb1_ua, true,  false, 4, 32, 32, 128)

// v2: 2-SG static tensor_inline matmul2d<32, 64, 64> (TG=32x128)
DEF_DQKV_MPP(m8_dqkv_v2_tb0_am, false, true,  2, 32, 64, 64)
DEF_DQKV_MPP(m8_dqkv_v2_tb0_ua, false, false, 2, 32, 64, 64)
DEF_DQKV_MPP(m8_dqkv_v2_tb1_am, true,  true,  2, 32, 64, 64)
DEF_DQKV_MPP(m8_dqkv_v2_tb1_ua, true,  false, 2, 32, 64, 64)

// v3: 4-SG static tensor_inline matmul2d<32, 32, 64> (TG=32x128)
DEF_DQKV_MPP(m8_dqkv_v3_tb0_am, false, true,  4, 32, 32, 64)
DEF_DQKV_MPP(m8_dqkv_v3_tb0_ua, false, false, 4, 32, 32, 64)
DEF_DQKV_MPP(m8_dqkv_v3_tb1_am, true,  true,  4, 32, 32, 64)
DEF_DQKV_MPP(m8_dqkv_v3_tb1_ua, true,  false, 4, 32, 32, 64)

// v4: 2-SG static tensor_inline matmul2d<32, 64, 128> (TG=32x128)
DEF_DQKV_MPP(m8_dqkv_v4_tb0_am, false, true,  2, 32, 64, 128)
DEF_DQKV_MPP(m8_dqkv_v4_tb0_ua, false, false, 2, 32, 64, 128)
DEF_DQKV_MPP(m8_dqkv_v4_tb1_am, true,  true,  2, 32, 64, 128)
DEF_DQKV_MPP(m8_dqkv_v4_tb1_ua, true,  false, 2, 32, 64, 128)

// ============================================================================
// Part B2: Fused LN + proj4 + QkvFg backward prep bundle (C=128, H=4, D=32)
// Zero-spill design: EACH simdgroup owns its OWN 16 contiguous output rows
// in Phase 2, keeping ln_tg/dgp_tg strictly SG-private (0 cross-SG barriers
// inside Phase 2!), 100% L1 weight broadcast across all 4 SGs, and exact
// single-tile registers (zero stack spill!).
//   - ta_start: 64_M = 4 SGs x 16 rows (16 KiB SRAM, 1 TG barrier total!)
//   - ta_end:   16_i x 16_j in 4 chunks of 16_i x 4_j (16 KiB + 2 KiB b_tg,
//               4 TG barriers total vs 40 before, 4x contiguous j-burst read!)
// ============================================================================
struct M8PrepParams {
  int32_t T;
  int32_t N;
  int32_t N_pad;
  int32_t gb_t_one;
  int32_t w_qkv_ld;
  int32_t w_g_ld;
  float eps;
};

inline float4 m8_haiku_ln_proj4_row(
    float4 pv,
    const device float* ln_s,
    const device float* ln_o,
    const device bf16* feat_2d_w,
    float eps,
    uint col,
    thread float4& bias4_out) {
  const float sum = (pv[0] + pv[1]) + (pv[2] + pv[3]);
  const float mean = simd_sum(sum) * (1.0f / 128.0f);
  const float4 d = pv - mean;
  const float sq = (d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3]);
  const float rstd = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + eps);
  const float4 s4 = *(const device float4*)(ln_s + col);
  const float4 o4 = *(const device float4*)(ln_o + col);
  const float4 lnv = m8_round_bf4((d * rstd) * s4 + o4);

  const device bf16* wp = feat_2d_w + ulong(col) * 4ul;
  float4 acc = lnv[0] * m8_bf4_to_f4(*(const device bf16x4*)(wp + 0)) +
               lnv[1] * m8_bf4_to_f4(*(const device bf16x4*)(wp + 4)) +
               lnv[2] * m8_bf4_to_f4(*(const device bf16x4*)(wp + 8)) +
               lnv[3] * m8_bf4_to_f4(*(const device bf16x4*)(wp + 12));
  bias4_out = float4(simd_sum(acc[0]), simd_sum(acc[1]),
                     simd_sum(acc[2]), simd_sum(acc[3]));
  return lnv;
}

inline float m8_compute_lm_eff(float lm, float li) {
  if (li > 0.0f && fabs(lm) <= 4096.0f) {
    return fma(lm, kM8Log2E, -metal::precise::log2(li));
  }
  return !(li > 0.0f) ? INFINITY : NAN;
}

template <bool USE_MPP>
inline void m8_sg_phase2_16rows(
    threadgroup bf16* my_smem,  // [16][128] strictly owned by THIS simdgroup
    int dev_row_base,
    int max_dev_rows,
    int b_fixed,
    int n_start,
    int N,
    bool linear_row_idx,
    const device bf16* w_qkv,
    int w_qkv_ld,
    const device bf16* w_g,
    int w_g_ld,
    const device bf16* gb_t,
    const device bf16* d_attn_t,
    const device bf16* y_gated_t,
    const device float* lse_t,
    device bf16* qkv_t,
    device bf16* g_attn_t,
    device float2* l_eff_d_t,
    device bf16* d_normed_g_t,
    short2 sc) {
  const bool row_full = (dev_row_base + 16 <= max_dev_rows);

  // Phase 2a: QKV = my_smem[16, 128] @ w_qkv[128, 384] (12 tiles of 16x32).
  // All 4 SGs hit identical w_qkv columns in lockstep -> L1 broadcast!
  if constexpr (USE_MPP) {
    auto tLN = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
        my_smem, dextents<int32_t, 2>(128, 16), array<int32_t, 2>{1, 128});
    auto tWq = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bf16*>(w_qkv), dextents<int32_t, 2>(384, 128),
        array<int32_t, 2>{1, w_qkv_ld});
    auto tQkv = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
        qkv_t, dextents<int32_t, 2>(384, max_dev_rows), array<int32_t, 2>{1, 384});
    constexpr auto d_mul = matmul2d_descriptor(
        16, 32, 64, false, false, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d_mac = matmul2d_descriptor(
        16, 32, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_mul, execution_simdgroup> op_mul;
    matmul2d<d_mac, execution_simdgroup> op_mac;
    auto a0 = tLN.template slice<64, 16>(0, 0);
    auto a1 = tLN.template slice<64, 16>(64, 0);
    if (row_full) {
      for (int qcol = 0; qcol < 384; qcol += 32) {
        auto b0 = tWq.template slice<32, 64>(qcol, 0);
        auto b1 = tWq.template slice<32, 64>(qcol, 64);
        auto acc = op_mul.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        op_mul.run(a0, b0, acc);
        op_mac.run(a1, b1, acc);
        auto dst = tQkv.template slice<32, 16>(qcol, dev_row_base);
        // Convert f32 -> bf16 via cooperative tensor store helper.
        auto ct_out = op_mul.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), bf16>();
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
          if (acc.is_valid_element(i)) ct_out[i] = bf16(acc[i]);
        }
        ct_out.store(dst);
      }
    } else {
      for (int qcol = 0; qcol < 384; qcol += 32) {
        auto b0 = tWq.template slice<32, 64>(qcol, 0);
        auto b1 = tWq.template slice<32, 64>(qcol, 64);
        auto acc = op_mul.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        op_mul.run(a0, b0, acc);
        op_mac.run(a1, b1, acc);
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
          if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int r = dev_row_base + int(idx[1]);
            if (r < max_dev_rows) {
              qkv_t[long(r) * 384L + long(qcol + int(idx[0]))] = bf16(acc[i]);
            }
          }
        }
      }
    }
  } else {
    for (int qcol = 0; qcol < 384; qcol += 32) {
      frag_f32 c0 = frag_f32(0.0f), c1 = frag_f32(0.0f);
      for (int k0 = 0; k0 < 128; k0 += 16) {
        frag_bf16 xa, w0, w1;
        m8_load_frag_tg(xa, my_smem, 0, k0, 128, sc);
        m8_load_frag_dev(w0, w_qkv, k0, qcol, w_qkv_ld, sc);
        m8_load_frag_dev(w1, w_qkv, k0, qcol + 16, w_qkv_ld, sc);
        m8_nax_mma_16x32x16<false>(c0, c1, xa, w0, w1);
      }
      m8_store_frag_dev_rows(c0, qkv_t, dev_row_base, qcol, max_dev_rows, 384, sc);
      m8_store_frag_dev_rows(c1, qkv_t, dev_row_base, qcol + 16, max_dev_rows, 384, sc);
    }
  }

  // Phase 2b: G_pre = my_smem @ w_g + gb -> G_attn, L_eff_D, dgp (overwrite my_smem
  // IN-PLACE after looping all 4 heads — hold nothing large in regs? Wait:
  // reading my_smem during Phase 2b means we write d_G_pre to a second 4 KiB
  // buffer OR keep exact zero-extra-SRAM by writing dgp after saving head-0..3?
  // 16x128 bf16 per SG is 4 KiB! Wait: 4 SGs x 4 KiB = 16 KiB -> my_smem + dgp_sg = 32 KiB
  // — OR keep dgp_h in regs? Wait: 4 heads x 16 bf16 = 32 32-bit regs (fits with zero spill!).
  // Better: process 2 heads at a time? No, my_smem is 16 rows x 128 cols! If we write
  // d_G_pre into a compact [16][128] ONLY when we're done reading my_smem, 4 heads x 8 regs
  // = 32 regs total, ZERO extra TG SRAM, ZERO TG barrier (just simdgroup_barrier)!).
  frag_f32 gf0, gf1;
  uint4 dgp_pack[4];  // 4 heads x 4 uint32 = 16 regs (8 bf16 x 2 halves per lane)!
  // Pack bf16x4 for each (head, half=0/1) directly in uint32 pairs = 16 32-bit regs total!
  uint2 dgp_lo[4], dgp_hi[4];
  for (int h = 0; h < 4; ++h) {
    const int hcol = h * 32;
    gf0 = frag_f32(0.0f);
    gf1 = frag_f32(0.0f);
    for (int k0 = 0; k0 < 128; k0 += 16) {
      frag_bf16 xa, w0, w1;
      m8_load_frag_tg(xa, my_smem, 0, k0, 128, sc);
      m8_load_frag_dev(w0, w_g, k0, hcol, w_g_ld, sc);
      m8_load_frag_dev(w1, w_g, k0, hcol + 16, w_g_ld, sc);
      m8_nax_mma_16x32x16<false>(gf0, gf1, xa, w0, w1);
    }
    frag_bf16 go0, go1, yg0, yg1;
    if (row_full) {
      m8_load_frag_dev(go0, d_attn_t, dev_row_base, hcol, 128, sc);
      m8_load_frag_dev(go1, d_attn_t, dev_row_base, hcol + 16, 128, sc);
      m8_load_frag_dev(yg0, y_gated_t, dev_row_base, hcol, 128, sc);
      m8_load_frag_dev(yg1, y_gated_t, dev_row_base, hcol + 16, 128, sc);
    } else {
      m8_load_frag_dev_rows(go0, d_attn_t, dev_row_base, hcol, max_dev_rows, 128, sc);
      m8_load_frag_dev_rows(go1, d_attn_t, dev_row_base, hcol + 16, max_dev_rows, 128, sc);
      m8_load_frag_dev_rows(yg0, y_gated_t, dev_row_base, hcol, max_dev_rows, 128, sc);
      m8_load_frag_dev_rows(yg1, y_gated_t, dev_row_base, hcol + 16, max_dev_rows, 128, sc);
    }
    const bf16x4 gb0 = *(const device bf16x4*)(gb_t + hcol + sc.x);
    const bf16x4 gb1 = *(const device bf16x4*)(gb_t + hcol + 16 + sc.x);
    frag_f32 ga0, ga1;
    bf16x4 p0a, p0b, p1a, p1b;
    float dr[2] = {0.0f, 0.0f};
    for (short i = 0; i < 2; ++i) {
      float acc = 0.0f;
      for (short j = 0; j < 4; ++j) {
        short idx = i * 4 + j;
        const float go_0 = float(go0[idx]);
        const float yg_0 = float(yg0[idx]);
        const float x0 = float(bf16(gf0[idx])) + float(gb0[j]);
        const float sg0 = m8_exact_sigmoid(x0);
        const float pv0 = go_0 * yg_0;
        acc += pv0;
        ga0[idx] = go_0 * sg0;
        if (i == 0) p0a[j] = bf16(pv0 * (1.0f - sg0));
        else p0b[j] = bf16(pv0 * (1.0f - sg0));

        const float go_1 = float(go1[idx]);
        const float yg_1 = float(yg1[idx]);
        const float x1 = float(bf16(gf1[idx])) + float(gb1[j]);
        const float sg1 = m8_exact_sigmoid(x1);
        const float pv1 = go_1 * yg_1;
        acc += pv1;
        ga1[idx] = go_1 * sg1;
        if (i == 0) p1a[j] = bf16(pv1 * (1.0f - sg1));
        else p1b[j] = bf16(pv1 * (1.0f - sg1));
      }
      acc += simd_shuffle_xor(acc, ushort(1));
      acc += simd_shuffle_xor(acc, ushort(8));
      dr[i] = acc;
    }
    dgp_lo[h] = as_type<uint2>(p0a);
    dgp_hi[h] = as_type<uint2>(p0b);
    dgp_pack[h] = uint4(as_type<uint2>(p1a), as_type<uint2>(p1b));
    m8_store_frag_dev_rows(ga0, g_attn_t, dev_row_base, hcol, max_dev_rows, 128, sc);
    m8_store_frag_dev_rows(ga1, g_attn_t, dev_row_base, hcol + 16, max_dev_rows, 128, sc);
    if (sc.x == 0) {
      const int dr0 = dev_row_base + sc.y;
      const int dr1 = dr0 + 8;
      if (dr0 < max_dev_rows) {
        const int b0 = linear_row_idx ? (dr0 / N) : b_fixed;
        const int n0 = linear_row_idx ? (dr0 - b0 * N) : (n_start + sc.y);
        const long li0 = (long(b0) * 4L + long(h)) * long(N) + long(n0);
        l_eff_d_t[li0] = float2(m8_compute_lm_eff(lse_t[2L * li0], lse_t[2L * li0 + 1L]), dr[0]);
      }
      if (dr1 < max_dev_rows) {
        const int b1 = linear_row_idx ? (dr1 / N) : b_fixed;
        const int n1 = linear_row_idx ? (dr1 - b1 * N) : (n_start + sc.y + 8);
        const long li1 = (long(b1) * 4L + long(h)) * long(N) + long(n1);
        l_eff_d_t[li1] = float2(m8_compute_lm_eff(lse_t[2L * li1], lse_t[2L * li1 + 1L]), dr[1]);
      }
    }
  }

  // Strictly SG-private overwrite of my_smem (no TG barrier needed!).
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (int h = 0; h < 4; ++h) {
    const int hcol = h * 32;
    *(threadgroup bf16x4*)(my_smem + sc.y * 128 + hcol + sc.x) = as_type<bf16x4>(dgp_lo[h]);
    *(threadgroup bf16x4*)(my_smem + (sc.y + 8) * 128 + hcol + sc.x) = as_type<bf16x4>(dgp_hi[h]);
    *(threadgroup bf16x4*)(my_smem + sc.y * 128 + hcol + 16 + sc.x) = as_type<bf16x4>(dgp_pack[h].xy);
    *(threadgroup bf16x4*)(my_smem + (sc.y + 8) * 128 + hcol + 16 + sc.x) = as_type<bf16x4>(dgp_pack[h].zw);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2c: d_normed_g = my_smem[16, 128] @ w_g[128, 128]^T.
  // Note: use exact NAX MMA here in the looped 16_i x 16_j path to avoid the
  // Metal 4 MPP threadgroup-alias hazard observed in m8_prep_end_mpp (cos=0.993).
  if constexpr (false && USE_MPP) {
    auto tD = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
        my_smem, dextents<int32_t, 2>(128, 16), array<int32_t, 2>{1, 128});
    auto tWg = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bf16*>(w_g), dextents<int32_t, 2>(128, 128),
        array<int32_t, 2>{1, w_g_ld});
    auto tDn = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
        d_normed_g_t, dextents<int32_t, 2>(128, max_dev_rows), array<int32_t, 2>{1, 128});
    constexpr auto d_mul = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d_mac = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_mul, execution_simdgroup> op_mul;
    matmul2d<d_mac, execution_simdgroup> op_mac;
    auto a0 = tD.template slice<64, 16>(0, 0);
    auto a1 = tD.template slice<64, 16>(64, 0);
    if (row_full) {
      for (int c0 = 0; c0 < 128; c0 += 32) {
        auto b0 = tWg.template slice<64, 32>(0, c0);
        auto b1 = tWg.template slice<64, 32>(64, c0);
        auto acc = op_mul.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        op_mul.run(a0, b0, acc);
        op_mac.run(a1, b1, acc);
        auto dst = tDn.template slice<32, 16>(c0, dev_row_base);
        auto ct_out = op_mul.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), bf16>();
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
          if (acc.is_valid_element(i)) ct_out[i] = bf16(acc[i]);
        }
        ct_out.store(dst);
      }
    } else {
      for (int c0 = 0; c0 < 128; c0 += 32) {
        auto b0 = tWg.template slice<64, 32>(0, c0);
        auto b1 = tWg.template slice<64, 32>(64, c0);
        auto acc = op_mul.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        op_mul.run(a0, b0, acc);
        op_mac.run(a1, b1, acc);
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
          if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int r = dev_row_base + int(idx[1]);
            if (r < max_dev_rows) {
              d_normed_g_t[long(r) * 128L + long(c0 + int(idx[0]))] = bf16(acc[i]);
            }
          }
        }
      }
    }
  } else {
    for (int c0 = 0; c0 < 128; c0 += 32) {
      frag_f32 dn0 = frag_f32(0.0f), dn1 = frag_f32(0.0f);
      for (int k0 = 0; k0 < 128; k0 += 16) {
        frag_bf16 da, w0, w1;
        m8_load_frag_tg(da, my_smem, 0, k0, 128, sc);
        m8_load_frag_dev(w0, w_g, c0, k0, w_g_ld, sc);
        m8_load_frag_dev(w1, w_g, c0 + 16, k0, w_g_ld, sc);
        m8_nax_mma_16x32x16<true>(dn0, dn1, da, w0, w1);
      }
      m8_store_frag_dev_rows(dn0, d_normed_g_t, dev_row_base, c0, max_dev_rows, 128, sc);
      m8_store_frag_dev_rows(dn1, d_normed_g_t, dev_row_base, c0 + 16, max_dev_rows, 128, sc);
    }
  }
}

// ta_start: 64_M = 4 SGs x 16 rows (16 KiB tg_buf, ZERO TG barriers total!).
template <bool USE_MPP>
inline void m8_prep_start_64_impl(
    const device bf16* pair_src, const device float* ln_s,
    const device float* ln_o, const device bf16* feat_2d_w,
    const device bf16* w_qkv, const device bf16* w_g,
    const device bf16* gb, const device bf16* d_attn,
    const device bf16* y_gated, const device float* lse,
    device bf16* qkv, device bf16* bias,
    device bf16* bias_t, device bf16* g_attn,
    device float2* l_eff_d, device bf16* d_normed_g,
    constant M8PrepParams& p,
    uint3 tg, ushort sg, ushort lane,
    threadgroup bf16* my_smem) {
  const int N = p.N;
  const int Np = p.N_pad;
  const int M = N * N;
  const long M_l = long(M);
  const long t = long(tg.y);
  const int sg_m0 = (int(tg.x) * 4 + int(sg)) * 16;
  if (sg_m0 >= M) return;

  const uint col = uint(lane) * 4u;
  const long plane_p = M_l * 128L;
  const long plane_q = M_l * 384L;
  const long plane_b = 4L * M_l;
  const long plane_bt = 4L * long(N) * long(Np);
  const long plane_l = 4L * long(N) * long(N);

  const device bf16* pair_t = pair_src + t * plane_p;
  const device bf16* gb_t = gb + (p.gb_t_one ? 0L : t * 128L);
  const device bf16* d_attn_t = d_attn + t * plane_p;
  const device bf16* y_gated_t = y_gated + t * plane_p;
  const device float* lse_t = lse + t * plane_l * 2L;
  device bf16* qkv_t = qkv + t * plane_q;
  device bf16* bias_out_t = bias + t * plane_b;
  device bf16* biast_out_t = bias_t + t * plane_bt;
  device bf16* g_attn_t = g_attn + t * plane_p;
  device float2* l_eff_d_t = l_eff_d + t * plane_l;
  device bf16* d_normed_g_t = d_normed_g + t * plane_p;

  for (int r_loc = 0; r_loc < 16; ++r_loc) {
    const int row = sg_m0 + r_loc;
    if (row < M) {
      const float4 pv = m8_bf4_to_f4(*(const device bf16x4*)(pair_t + long(row) * 128L + col));
      float4 bias4;
      const float4 lnv = m8_haiku_ln_proj4_row(pv, ln_s, ln_o, feat_2d_w, p.eps, col, bias4);
      *(threadgroup bf16x4*)(my_smem + r_loc * 128 + col) = m8_f4_to_bf4(lnv);
      if (lane < 4u) {
        const bf16 bv = bf16(bias4[lane]);
        const int bi = row / N;
        const int bj = row - bi * N;
        bias_out_t[long(lane) * M_l + long(row)] = bv;
        biast_out_t[long(lane) * long(N) * long(Np) + long(bj) * long(Np) + long(bi)] = bv;
        if (bi == N - 1) {
          for (int pc = N; pc < Np; ++pc) {
            biast_out_t[long(lane) * long(N) * long(Np) + long(bj) * long(Np) + long(pc)] = bf16(0.0f);
          }
        }
      }
    } else {
      *(threadgroup bf16x4*)(my_smem + r_loc * 128 + col) = bf16x4(bf16(0.0f));
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  m8_sg_phase2_16rows<USE_MPP>(
      my_smem, sg_m0, M, 0, 0, N, /*linear_row_idx=*/true,
      w_qkv, p.w_qkv_ld, w_g, p.w_g_ld, gb_t, d_attn_t, y_gated_t, lse_t,
      qkv_t, g_attn_t, l_eff_d_t, d_normed_g_t, m8_nax_coord(lane));
}

// ta_end: 16_i x 16_j in 4 chunks of 16_i x 4_j (4 SGs each own 1 j-slice of 16 contiguous i rows!).
// Total barriers: 4 (down from 40!). ZERO barriers inside Phase 2!
template <bool USE_MPP>
inline void m8_prep_end_impl(
    const device bf16* pair_src, const device float* ln_s,
    const device float* ln_o, const device bf16* feat_2d_w,
    const device bf16* w_qkv, const device bf16* w_g,
    const device bf16* gb, const device bf16* d_attn,
    const device bf16* y_gated, const device float* lse,
    device bf16* qkv, device bf16* bias,
    device bf16* bias_t, device bf16* g_attn,
    device float2* l_eff_d, device bf16* d_normed_g,
    constant M8PrepParams& p,
    uint3 tg, ushort sg, ushort lane,
    threadgroup bf16* my_smem,
    threadgroup bf16 (*b_tg)[16][4]) {
  const int N = p.N;
  const int Np = p.N_pad;
  const int M = N * N;
  const long M_l = long(M);
  const long t = long(tg.z);
  const int i0 = int(tg.x) * 16;
  const int j0 = int(tg.y) * 16;
  if (i0 >= N || j0 >= N) return;

  const uint col = uint(lane) * 4u;
  const uint tid = uint(sg) * 32u + uint(lane);
  const short2 sc = m8_nax_coord(lane);

  const long plane_p = M_l * 128L;
  const long plane_q = M_l * 384L;
  const long plane_b = 4L * M_l;
  const long plane_bt = 4L * long(N) * long(Np);
  const long plane_l = 4L * long(N) * long(N);

  const device bf16* pair_t = pair_src + t * plane_p;
  const device bf16* gb_t = gb + (p.gb_t_one ? 0L : t * 128L);
  const device bf16* d_attn_t = d_attn + t * plane_p;
  const device bf16* y_gated_t = y_gated + t * plane_p;
  const device float* lse_t = lse + t * plane_l * 2L;
  device bf16* qkv_t = qkv + t * plane_q;
  device bf16* bias_out_t = bias + t * plane_b;
  device bf16* biast_out_t = bias_t + t * plane_bt;
  device bf16* g_attn_t = g_attn + t * plane_p;
  device float2* l_eff_d_t = l_eff_d + t * plane_l;
  device bf16* d_normed_g_t = d_normed_g + t * plane_p;

  for (int jj = 0; jj < 16; jj += 4) {
    const int j = j0 + jj + int(sg);
    if (j0 + jj >= N) break;
    // Phase 1: SG `sg` loads j = j0 + jj + sg for all 16 i's into its private my_smem!
    // All 4 SGs hit consecutive j's (1 KiB contiguous burst per i!).
    for (int li = 0; li < 16; ++li) {
      const int i = i0 + li;
      if (i < N && j < N) {
        const long in_row = long(i) * long(N) + long(j);
        const float4 pv = m8_bf4_to_f4(*(const device bf16x4*)(pair_t + in_row * 128L + col));
        float4 bias4;
        const float4 lnv = m8_haiku_ln_proj4_row(pv, ln_s, ln_o, feat_2d_w, p.eps, col, bias4);
        *(threadgroup bf16x4*)(my_smem + li * 128 + col) = m8_f4_to_bf4(lnv);
        if (lane < 4u) b_tg[li][jj + int(sg)][lane] = bf16(bias4[lane]);
      } else {
        *(threadgroup bf16x4*)(my_smem + li * 128 + col) = bf16x4(bf16(0.0f));
        if (lane < 4u) b_tg[li][jj + int(sg)][lane] = bf16(0.0f);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (j < N) {
      m8_sg_phase2_16rows<USE_MPP>(
          my_smem, j * N + i0, j * N + N, j, i0, N, /*linear_row_idx=*/false,
          w_qkv, p.w_qkv_ld, w_g, p.w_g_ld, gb_t, d_attn_t, y_gated_t, lse_t,
          qkv_t, g_attn_t, l_eff_d_t, d_normed_g_t, sc);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Single TG barrier before all 128 threads cooperatively write bias & bias_t coalesced!
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = int(tid); idx < 256; idx += 128) {
    const int li = idx & 15;
    const int lj = idx >> 4;
    const int i = i0 + li;
    const int j = j0 + lj;
    if (i < N && j < N) {
      const long out_pos = long(j) * long(N) + long(i);
      for (int h = 0; h < 4; ++h) {
        bias_out_t[long(h) * M_l + out_pos] = b_tg[li][lj][h];
      }
    }
    const int ct = j0 + li;
    const int rt = i0 + lj;
    if (rt < N && ct < Np) {
      const long out_bt = long(rt) * long(Np) + long(ct);
      for (int h = 0; h < 4; ++h) {
        biast_out_t[long(h) * long(N) * long(Np) + out_bt] =
            (ct < N) ? b_tg[lj][li][h] : bf16(0.0f);
      }
    }
  }
}

#define DEF_PREP_START_K(NAME, USE_MPP)                                        \
kernel void NAME(                                                              \
    const device bf16* pair_src [[buffer(0)]], const device float* ln_s [[buffer(1)]],\
    const device float* ln_o [[buffer(2)]], const device bf16* feat_2d_w [[buffer(3)]],\
    const device bf16* w_qkv [[buffer(4)]], const device bf16* w_g [[buffer(5)]],\
    const device bf16* gb [[buffer(6)]], const device bf16* d_attn [[buffer(7)]],\
    const device bf16* y_gated [[buffer(8)]], const device float* lse [[buffer(9)]],\
    device bf16* qkv [[buffer(10)]], device bf16* bias [[buffer(11)]],         \
    device bf16* bias_t [[buffer(12)]], device bf16* g_attn [[buffer(13)]],    \
    device float2* l_eff_d [[buffer(14)]], device bf16* d_normed_g [[buffer(15)]],\
    constant M8PrepParams& p [[buffer(16)]],                                   \
    uint3 tg [[threadgroup_position_in_grid]],                                 \
    ushort sg [[simdgroup_index_in_threadgroup]],                              \
    ushort lane [[thread_index_in_simdgroup]]) {                               \
  threadgroup bf16 tg_buf[4][16 * 128];                                        \
  m8_prep_start_64_impl<USE_MPP>(                                              \
      pair_src, ln_s, ln_o, feat_2d_w, w_qkv, w_g, gb, d_attn, y_gated, lse,   \
      qkv, bias, bias_t, g_attn, l_eff_d, d_normed_g, p, tg, sg, lane,         \
      &tg_buf[sg][0]);                                                         \
}

#define DEF_PREP_END_K(NAME, USE_MPP)                                          \
kernel void NAME(                                                              \
    const device bf16* pair_src [[buffer(0)]], const device float* ln_s [[buffer(1)]],\
    const device float* ln_o [[buffer(2)]], const device bf16* feat_2d_w [[buffer(3)]],\
    const device bf16* w_qkv [[buffer(4)]], const device bf16* w_g [[buffer(5)]],\
    const device bf16* gb [[buffer(6)]], const device bf16* d_attn [[buffer(7)]],\
    const device bf16* y_gated [[buffer(8)]], const device float* lse [[buffer(9)]],\
    device bf16* qkv [[buffer(10)]], device bf16* bias [[buffer(11)]],         \
    device bf16* bias_t [[buffer(12)]], device bf16* g_attn [[buffer(13)]],    \
    device float2* l_eff_d [[buffer(14)]], device bf16* d_normed_g [[buffer(15)]],\
    constant M8PrepParams& p [[buffer(16)]],                                   \
    uint3 tg [[threadgroup_position_in_grid]],                                 \
    ushort sg [[simdgroup_index_in_threadgroup]],                              \
    ushort lane [[thread_index_in_simdgroup]]) {                               \
  threadgroup bf16 tg_buf[4][16 * 128];                                        \
  threadgroup bf16 b_tg[16][16][4];                                            \
  m8_prep_end_impl<USE_MPP>(                                                   \
      pair_src, ln_s, ln_o, feat_2d_w, w_qkv, w_g, gb, d_attn, y_gated, lse,   \
      qkv, bias, bias_t, g_attn, l_eff_d, d_normed_g, p, tg, sg, lane,         \
      &tg_buf[sg][0], b_tg);                                                   \
}

DEF_PREP_START_K(m8_prep_start_nax, false)
DEF_PREP_START_K(m8_prep_start_mpp, true)
DEF_PREP_END_K(m8_prep_end_nax, false)
DEF_PREP_END_K(m8_prep_end_mpp, true)

// ============================================================================
// v4: 2-SG x 32-row zero-loop design (16 KiB tg_buf[2][32*128], 0 TG barriers)
// Uses exact static tensor_inline matmul2d<32, 32, 64> (same tile as DQkv v3
// @ 426.9 GB/s on M5 Max!) for QKV and d_normed_g, halving weight loads per row.
// For ta_end, tg.x indexes j_tile (innermost) so concurrent TGs stream
// contiguous pair_src[i, j0..j0+k] bursts through L2.
// ============================================================================
inline void m8_sg_phase2_32rows_mpp(
    threadgroup bf16* my_smem,  // [32][128] private to THIS simdgroup
    int dev_row_base,
    int max_dev_rows,
    int b_fixed,
    int n_start,
    int N,
    bool linear_row_idx,
    const device bf16* w_qkv,
    int w_qkv_ld,
    const device bf16* w_g,
    int w_g_ld,
    const device bf16* gb_t,
    const device bf16* d_attn_t,
    const device bf16* y_gated_t,
    const device float* lse_t,
    device bf16* qkv_t,
    device bf16* g_attn_t,
    device float2* l_eff_d_t,
    device bf16* d_normed_g_t,
    short2 sc) {
  const bool row_full32 = (dev_row_base + 32 <= max_dev_rows);

  // Phase 2a: QKV = my_smem[32, 128] @ w_qkv[128, 384] using matmul2d<32, 32, 64>.
  {
    auto tLN = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
        my_smem, dextents<int32_t, 2>(128, 32), array<int32_t, 2>{1, 128});
    auto tWq = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bf16*>(w_qkv), dextents<int32_t, 2>(384, 128),
        array<int32_t, 2>{1, w_qkv_ld});
    auto tQkv = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
        qkv_t, dextents<int32_t, 2>(384, max_dev_rows), array<int32_t, 2>{1, 384});
    constexpr auto d_mul = matmul2d_descriptor(
        32, 32, 64, false, false, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d_mac = matmul2d_descriptor(
        32, 32, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_mul, execution_simdgroup> op_mul;
    matmul2d<d_mac, execution_simdgroup> op_mac;
    auto a0 = tLN.template slice<64, 32>(0, 0);
    auto a1 = tLN.template slice<64, 32>(64, 0);
    if (row_full32) {
      for (int qcol = 0; qcol < 384; qcol += 32) {
        auto b0 = tWq.template slice<32, 64>(qcol, 0);
        auto b1 = tWq.template slice<32, 64>(qcol, 64);
        auto acc = op_mul.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        op_mul.run(a0, b0, acc);
        op_mac.run(a1, b1, acc);
        auto dst = tQkv.template slice<32, 32>(qcol, dev_row_base);
        auto ct_out = op_mul.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), bf16>();
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
          if (acc.is_valid_element(i)) ct_out[i] = bf16(acc[i]);
        }
        ct_out.store(dst);
      }
    } else {
      for (int qcol = 0; qcol < 384; qcol += 32) {
        auto b0 = tWq.template slice<32, 64>(qcol, 0);
        auto b1 = tWq.template slice<32, 64>(qcol, 64);
        auto acc = op_mul.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        op_mul.run(a0, b0, acc);
        op_mac.run(a1, b1, acc);
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
          if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int r = dev_row_base + int(idx[1]);
            if (r < max_dev_rows) {
              qkv_t[long(r) * 384L + long(qcol + int(idx[0]))] = bf16(acc[i]);
            }
          }
        }
      }
    }
  }

  // Phase 2b: process two 16-row halves sequentially, overwriting my_smem[sub*16..]
  // in place after all 4 heads for that half have finished reading it.
  for (int sub = 0; sub < 2; ++sub) {
    const int sub_row_base = dev_row_base + sub * 16;
    if (sub_row_base >= max_dev_rows) break;
    threadgroup bf16* sm = my_smem + sub * 16 * 128;
    const bool row_full16 = (sub_row_base + 16 <= max_dev_rows);
    uint2 dgp_lo[4], dgp_hi[4];
    uint4 dgp_pack[4];
    for (int h = 0; h < 4; ++h) {
      const int hcol = h * 32;
      frag_f32 gf0 = frag_f32(0.0f), gf1 = frag_f32(0.0f);
      for (int k0 = 0; k0 < 128; k0 += 16) {
        frag_bf16 xa, w0, w1;
        m8_load_frag_tg(xa, sm, 0, k0, 128, sc);
        m8_load_frag_dev(w0, w_g, k0, hcol, w_g_ld, sc);
        m8_load_frag_dev(w1, w_g, k0, hcol + 16, w_g_ld, sc);
        m8_nax_mma_16x32x16<false>(gf0, gf1, xa, w0, w1);
      }
      frag_bf16 go0, go1, yg0, yg1;
      if (row_full16) {
        m8_load_frag_dev(go0, d_attn_t, sub_row_base, hcol, 128, sc);
        m8_load_frag_dev(go1, d_attn_t, sub_row_base, hcol + 16, 128, sc);
        m8_load_frag_dev(yg0, y_gated_t, sub_row_base, hcol, 128, sc);
        m8_load_frag_dev(yg1, y_gated_t, sub_row_base, hcol + 16, 128, sc);
      } else {
        m8_load_frag_dev_rows(go0, d_attn_t, sub_row_base, hcol, max_dev_rows, 128, sc);
        m8_load_frag_dev_rows(go1, d_attn_t, sub_row_base, hcol + 16, max_dev_rows, 128, sc);
        m8_load_frag_dev_rows(yg0, y_gated_t, sub_row_base, hcol, max_dev_rows, 128, sc);
        m8_load_frag_dev_rows(yg1, y_gated_t, sub_row_base, hcol + 16, max_dev_rows, 128, sc);
      }
      const bf16x4 gb0 = *(const device bf16x4*)(gb_t + hcol + sc.x);
      const bf16x4 gb1 = *(const device bf16x4*)(gb_t + hcol + 16 + sc.x);
      frag_f32 ga0, ga1;
      bf16x4 p0a, p0b, p1a, p1b;
      float dr[2] = {0.0f, 0.0f};
      for (short i = 0; i < 2; ++i) {
        float acc = 0.0f;
        for (short j = 0; j < 4; ++j) {
          short idx = i * 4 + j;
          const float go_0 = float(go0[idx]);
          const float yg_0 = float(yg0[idx]);
          const float x0 = float(bf16(gf0[idx])) + float(gb0[j]);
          const float sg0 = m8_exact_sigmoid(x0);
          const float pv0 = go_0 * yg_0;
          acc += pv0;
          ga0[idx] = go_0 * sg0;
          if (i == 0) p0a[j] = bf16(pv0 * (1.0f - sg0));
          else p0b[j] = bf16(pv0 * (1.0f - sg0));

          const float go_1 = float(go1[idx]);
          const float yg_1 = float(yg1[idx]);
          const float x1 = float(bf16(gf1[idx])) + float(gb1[j]);
          const float sg1 = m8_exact_sigmoid(x1);
          const float pv1 = go_1 * yg_1;
          acc += pv1;
          ga1[idx] = go_1 * sg1;
          if (i == 0) p1a[j] = bf16(pv1 * (1.0f - sg1));
          else p1b[j] = bf16(pv1 * (1.0f - sg1));
        }
        acc += simd_shuffle_xor(acc, ushort(1));
        acc += simd_shuffle_xor(acc, ushort(8));
        dr[i] = acc;
      }
      dgp_lo[h] = as_type<uint2>(p0a);
      dgp_hi[h] = as_type<uint2>(p0b);
      dgp_pack[h] = uint4(as_type<uint2>(p1a), as_type<uint2>(p1b));
      m8_store_frag_dev_rows(ga0, g_attn_t, sub_row_base, hcol, max_dev_rows, 128, sc);
      m8_store_frag_dev_rows(ga1, g_attn_t, sub_row_base, hcol + 16, max_dev_rows, 128, sc);
      if (sc.x == 0) {
        const int dr0 = sub_row_base + sc.y;
        const int dr1 = dr0 + 8;
        if (dr0 < max_dev_rows) {
          const int b0 = linear_row_idx ? (dr0 / N) : b_fixed;
          const int n0 = linear_row_idx ? (dr0 - b0 * N) : (n_start + sub * 16 + sc.y);
          const long li0 = (long(b0) * 4L + long(h)) * long(N) + long(n0);
          l_eff_d_t[li0] = float2(m8_compute_lm_eff(lse_t[2L * li0], lse_t[2L * li0 + 1L]), dr[0]);
        }
        if (dr1 < max_dev_rows) {
          const int b1 = linear_row_idx ? (dr1 / N) : b_fixed;
          const int n1 = linear_row_idx ? (dr1 - b1 * N) : (n_start + sub * 16 + sc.y + 8);
          const long li1 = (long(b1) * 4L + long(h)) * long(N) + long(n1);
          l_eff_d_t[li1] = float2(m8_compute_lm_eff(lse_t[2L * li1], lse_t[2L * li1 + 1L]), dr[1]);
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int h = 0; h < 4; ++h) {
      const int hcol = h * 32;
      *(threadgroup bf16x4*)(sm + sc.y * 128 + hcol + sc.x) = as_type<bf16x4>(dgp_lo[h]);
      *(threadgroup bf16x4*)(sm + (sc.y + 8) * 128 + hcol + sc.x) = as_type<bf16x4>(dgp_hi[h]);
      *(threadgroup bf16x4*)(sm + sc.y * 128 + hcol + 16 + sc.x) = as_type<bf16x4>(dgp_pack[h].xy);
      *(threadgroup bf16x4*)(sm + (sc.y + 8) * 128 + hcol + 16 + sc.x) = as_type<bf16x4>(dgp_pack[h].zw);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Phase 2c: d_normed_g = my_smem[32, 128] @ w_g[128, 128]^T using matmul2d<32, 32, 64>.
  {
    auto tD = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
        my_smem, dextents<int32_t, 2>(128, 32), array<int32_t, 2>{1, 128});
    auto tWg = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bf16*>(w_g), dextents<int32_t, 2>(128, 128),
        array<int32_t, 2>{1, w_g_ld});
    auto tDn = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
        d_normed_g_t, dextents<int32_t, 2>(128, max_dev_rows), array<int32_t, 2>{1, 128});
    constexpr auto d_mul = matmul2d_descriptor(
        32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d_mac = matmul2d_descriptor(
        32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_mul, execution_simdgroup> op_mul;
    matmul2d<d_mac, execution_simdgroup> op_mac;
    auto a0 = tD.template slice<64, 32>(0, 0);
    auto a1 = tD.template slice<64, 32>(64, 0);
    if (row_full32) {
      for (int c0 = 0; c0 < 128; c0 += 32) {
        auto b0 = tWg.template slice<64, 32>(0, c0);
        auto b1 = tWg.template slice<64, 32>(64, c0);
        auto acc = op_mul.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        op_mul.run(a0, b0, acc);
        op_mac.run(a1, b1, acc);
        auto dst = tDn.template slice<32, 32>(c0, dev_row_base);
        auto ct_out = op_mul.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), bf16>();
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
          if (acc.is_valid_element(i)) ct_out[i] = bf16(acc[i]);
        }
        ct_out.store(dst);
      }
    } else {
      for (int c0 = 0; c0 < 128; c0 += 32) {
        auto b0 = tWg.template slice<64, 32>(0, c0);
        auto b1 = tWg.template slice<64, 32>(64, c0);
        auto acc = op_mul.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        op_mul.run(a0, b0, acc);
        op_mac.run(a1, b1, acc);
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
          if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int r = dev_row_base + int(idx[1]);
            if (r < max_dev_rows) {
              d_normed_g_t[long(r) * 128L + long(c0 + int(idx[0]))] = bf16(acc[i]);
            }
          }
        }
      }
    }
  }
}

kernel void m8_prep_start_mpp32(
    const device bf16* pair_src [[buffer(0)]], const device float* ln_s [[buffer(1)]],
    const device float* ln_o [[buffer(2)]], const device bf16* feat_2d_w [[buffer(3)]],
    const device bf16* w_qkv [[buffer(4)]], const device bf16* w_g [[buffer(5)]],
    const device bf16* gb [[buffer(6)]], const device bf16* d_attn [[buffer(7)]],
    const device bf16* y_gated [[buffer(8)]], const device float* lse [[buffer(9)]],
    device bf16* qkv [[buffer(10)]], device bf16* bias [[buffer(11)]],
    device bf16* bias_t [[buffer(12)]], device bf16* g_attn [[buffer(13)]],
    device float2* l_eff_d [[buffer(14)]], device bf16* d_normed_g [[buffer(15)]],
    constant M8PrepParams& p [[buffer(16)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup bf16 tg_buf[2][32 * 128];
  threadgroup bf16* my_smem = &tg_buf[sg][0];
  const int N = p.N;
  const int Np = p.N_pad;
  const int M = N * N;
  const long M_l = long(M);
  const long t = long(tg.y);
  const int sg_m0 = (int(tg.x) * 2 + int(sg)) * 32;
  if (sg_m0 >= M) return;

  const uint col = uint(lane) * 4u;
  const long plane_p = M_l * 128L;
  const long plane_q = M_l * 384L;
  const long plane_b = 4L * M_l;
  const long plane_bt = 4L * long(N) * long(Np);
  const long plane_l = 4L * long(N) * long(N);

  const device bf16* pair_t = pair_src + t * plane_p;
  const device bf16* gb_t = gb + (p.gb_t_one ? 0L : t * 128L);
  const device bf16* d_attn_t = d_attn + t * plane_p;
  const device bf16* y_gated_t = y_gated + t * plane_p;
  const device float* lse_t = lse + t * plane_l * 2L;
  device bf16* qkv_t = qkv + t * plane_q;
  device bf16* bias_out_t = bias + t * plane_b;
  device bf16* biast_out_t = bias_t + t * plane_bt;
  device bf16* g_attn_t = g_attn + t * plane_p;
  device float2* l_eff_d_t = l_eff_d + t * plane_l;
  device bf16* d_normed_g_t = d_normed_g + t * plane_p;

  for (int r_loc = 0; r_loc < 32; ++r_loc) {
    const int row = sg_m0 + r_loc;
    if (row < M) {
      const float4 pv = m8_bf4_to_f4(*(const device bf16x4*)(pair_t + long(row) * 128L + col));
      float4 bias4;
      const float4 lnv = m8_haiku_ln_proj4_row(pv, ln_s, ln_o, feat_2d_w, p.eps, col, bias4);
      *(threadgroup bf16x4*)(my_smem + r_loc * 128 + col) = m8_f4_to_bf4(lnv);
      if (lane < 4u) {
        const bf16 bv = bf16(bias4[lane]);
        const int bi = row / N;
        const int bj = row - bi * N;
        bias_out_t[long(lane) * M_l + long(row)] = bv;
        biast_out_t[long(lane) * long(N) * long(Np) + long(bj) * long(Np) + long(bi)] = bv;
        if (bi == N - 1) {
          for (int pc = N; pc < Np; ++pc) {
            biast_out_t[long(lane) * long(N) * long(Np) + long(bj) * long(Np) + long(pc)] = bf16(0.0f);
          }
        }
      }
    } else {
      *(threadgroup bf16x4*)(my_smem + r_loc * 128 + col) = bf16x4(bf16(0.0f));
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  m8_sg_phase2_32rows_mpp(
      my_smem, sg_m0, M, 0, 0, N, /*linear_row_idx=*/true,
      w_qkv, p.w_qkv_ld, w_g, p.w_g_ld, gb_t, d_attn_t, y_gated_t, lse_t,
      qkv_t, g_attn_t, l_eff_d_t, d_normed_g_t, m8_nax_coord(lane));
}

kernel void m8_prep_end_mpp32_flat(
    const device bf16* pair_src [[buffer(0)]], const device float* ln_s [[buffer(1)]],
    const device float* ln_o [[buffer(2)]], const device bf16* feat_2d_w [[buffer(3)]],
    const device bf16* w_qkv [[buffer(4)]], const device bf16* w_g [[buffer(5)]],
    const device bf16* gb [[buffer(6)]], const device bf16* d_attn [[buffer(7)]],
    const device bf16* y_gated [[buffer(8)]], const device float* lse [[buffer(9)]],
    device bf16* qkv [[buffer(10)]], device bf16* bias [[buffer(11)]],
    device bf16* bias_t [[buffer(12)]], device bf16* g_attn [[buffer(13)]],
    device float2* l_eff_d [[buffer(14)]], device bf16* d_normed_g [[buffer(15)]],
    constant M8PrepParams& p [[buffer(16)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  // tg.x = j_tile (innermost for L2 row-buffer hits across pair_src[i, j]!),
  // tg.y = i_tile (32 rows), tg.z = t. 2 SGs per TG (j = tg.x*2 + sg), 0 loops!
  threadgroup bf16 tg_buf[2][32 * 128];
  threadgroup bf16* my_smem = &tg_buf[sg][0];
  const int N = p.N;
  const int Np = p.N_pad;
  const int M = N * N;
  const long M_l = long(M);
  const long t = long(tg.z);
  const int j = int(tg.x) * 2 + int(sg);
  const int i0 = int(tg.y) * 32;
  if (j >= N || i0 >= N) return;

  const uint col = uint(lane) * 4u;
  const long plane_p = M_l * 128L;
  const long plane_q = M_l * 384L;
  const long plane_b = 4L * M_l;
  const long plane_bt = 4L * long(N) * long(Np);
  const long plane_l = 4L * long(N) * long(N);

  const device bf16* pair_t = pair_src + t * plane_p;
  const device bf16* gb_t = gb + (p.gb_t_one ? 0L : t * 128L);
  const device bf16* d_attn_t = d_attn + t * plane_p;
  const device bf16* y_gated_t = y_gated + t * plane_p;
  const device float* lse_t = lse + t * plane_l * 2L;
  device bf16* qkv_t = qkv + t * plane_q;
  device bf16* bias_out_t = bias + t * plane_b;
  device bf16* biast_out_t = bias_t + t * plane_bt;
  device bf16* g_attn_t = g_attn + t * plane_p;
  device float2* l_eff_d_t = l_eff_d + t * plane_l;
  device bf16* d_normed_g_t = d_normed_g + t * plane_p;

  for (int li = 0; li < 32; ++li) {
    const int i = i0 + li;
    if (i < N) {
      const long in_row = long(i) * long(N) + long(j);
      const float4 pv = m8_bf4_to_f4(*(const device bf16x4*)(pair_t + in_row * 128L + col));
      float4 bias4;
      const float4 lnv = m8_haiku_ln_proj4_row(pv, ln_s, ln_o, feat_2d_w, p.eps, col, bias4);
      *(threadgroup bf16x4*)(my_smem + li * 128 + col) = m8_f4_to_bf4(lnv);
      if (lane < 4u) {
        const bf16 bv = bf16(bias4[lane]);
        bias_out_t[long(lane) * M_l + long(j) * long(N) + long(i)] = bv;
        biast_out_t[long(lane) * long(N) * long(Np) + long(i) * long(Np) + long(j)] = bv;
        if (j == N - 1) {
          for (int pc = N; pc < Np; ++pc) {
            biast_out_t[long(lane) * long(N) * long(Np) + long(i) * long(Np) + long(pc)] = bf16(0.0f);
          }
        }
      }
    } else {
      *(threadgroup bf16x4*)(my_smem + li * 128 + col) = bf16x4(bf16(0.0f));
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  m8_sg_phase2_32rows_mpp(
      my_smem, j * N + i0, j * N + N, j, i0, N, /*linear_row_idx=*/false,
      w_qkv, p.w_qkv_ld, w_g, p.w_g_ld, gb_t, d_attn_t, y_gated_t, lse_t,
      qkv_t, g_attn_t, l_eff_d_t, d_normed_g_t, m8_nax_coord(lane));
}

kernel void m8_prep_end_mpp16_flat(
    const device bf16* pair_src [[buffer(0)]], const device float* ln_s [[buffer(1)]],
    const device float* ln_o [[buffer(2)]], const device bf16* feat_2d_w [[buffer(3)]],
    const device bf16* w_qkv [[buffer(4)]], const device bf16* w_g [[buffer(5)]],
    const device bf16* gb [[buffer(6)]], const device bf16* d_attn [[buffer(7)]],
    const device bf16* y_gated [[buffer(8)]], const device float* lse [[buffer(9)]],
    device bf16* qkv [[buffer(10)]], device bf16* bias [[buffer(11)]],
    device bf16* bias_t [[buffer(12)]], device bf16* g_attn [[buffer(13)]],
    device float2* l_eff_d [[buffer(14)]], device bf16* d_normed_g [[buffer(15)]],
    constant M8PrepParams& p [[buffer(16)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  // Flat 4-SG x 16-row hybrid MPP(QKV)+NAX(Wg, d_normed_g), tg.x = j_tile (4 consecutive j's).
  threadgroup bf16 tg_buf[4][16 * 128];
  threadgroup bf16* my_smem = &tg_buf[sg][0];
  const int N = p.N;
  const int Np = p.N_pad;
  const int M = N * N;
  const long M_l = long(M);
  const long t = long(tg.z);
  const int j = int(tg.x) * 4 + int(sg);
  const int i0 = int(tg.y) * 16;
  if (j >= N || i0 >= N) return;

  const uint col = uint(lane) * 4u;
  const long plane_p = M_l * 128L;
  const long plane_q = M_l * 384L;
  const long plane_b = 4L * M_l;
  const long plane_bt = 4L * long(N) * long(Np);
  const long plane_l = 4L * long(N) * long(N);

  const device bf16* pair_t = pair_src + t * plane_p;
  const device bf16* gb_t = gb + (p.gb_t_one ? 0L : t * 128L);
  const device bf16* d_attn_t = d_attn + t * plane_p;
  const device bf16* y_gated_t = y_gated + t * plane_p;
  const device float* lse_t = lse + t * plane_l * 2L;
  device bf16* qkv_t = qkv + t * plane_q;
  device bf16* bias_out_t = bias + t * plane_b;
  device bf16* biast_out_t = bias_t + t * plane_bt;
  device bf16* g_attn_t = g_attn + t * plane_p;
  device float2* l_eff_d_t = l_eff_d + t * plane_l;
  device bf16* d_normed_g_t = d_normed_g + t * plane_p;

  for (int li = 0; li < 16; ++li) {
    const int i = i0 + li;
    if (i < N) {
      const long in_row = long(i) * long(N) + long(j);
      const float4 pv = m8_bf4_to_f4(*(const device bf16x4*)(pair_t + in_row * 128L + col));
      float4 bias4;
      const float4 lnv = m8_haiku_ln_proj4_row(pv, ln_s, ln_o, feat_2d_w, p.eps, col, bias4);
      *(threadgroup bf16x4*)(my_smem + li * 128 + col) = m8_f4_to_bf4(lnv);
      if (lane < 4u) {
        const bf16 bv = bf16(bias4[lane]);
        bias_out_t[long(lane) * M_l + long(j) * long(N) + long(i)] = bv;
        biast_out_t[long(lane) * long(N) * long(Np) + long(i) * long(Np) + long(j)] = bv;
        if (j == N - 1) {
          for (int pc = N; pc < Np; ++pc) {
            biast_out_t[long(lane) * long(N) * long(Np) + long(i) * long(Np) + long(pc)] = bf16(0.0f);
          }
        }
      }
    } else {
      *(threadgroup bf16x4*)(my_smem + li * 128 + col) = bf16x4(bf16(0.0f));
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  m8_sg_phase2_16rows<true>(
      my_smem, j * N + i0, j * N + N, j, i0, N, /*linear_row_idx=*/false,
      w_qkv, p.w_qkv_ld, w_g, p.w_g_ld, gb_t, d_attn_t, y_gated_t, lse_t,
      qkv_t, g_attn_t, l_eff_d_t, d_normed_g_t, m8_nax_coord(lane));
}

kernel void m8_prep_start_mpp16_2sg(
    const device bf16* pair_src [[buffer(0)]], const device float* ln_s [[buffer(1)]],
    const device float* ln_o [[buffer(2)]], const device bf16* feat_2d_w [[buffer(3)]],
    const device bf16* w_qkv [[buffer(4)]], const device bf16* w_g [[buffer(5)]],
    const device bf16* gb [[buffer(6)]], const device bf16* d_attn [[buffer(7)]],
    const device bf16* y_gated [[buffer(8)]], const device float* lse [[buffer(9)]],
    device bf16* qkv [[buffer(10)]], device bf16* bias [[buffer(11)]],
    device bf16* bias_t [[buffer(12)]], device bf16* g_attn [[buffer(13)]],
    device float2* l_eff_d [[buffer(14)]], device bf16* d_normed_g [[buffer(15)]],
    constant M8PrepParams& p [[buffer(16)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup bf16 tg_buf[2][16 * 128];
  threadgroup bf16* my_smem = &tg_buf[sg][0];
  const int N = p.N;
  const int Np = p.N_pad;
  const int M = N * N;
  const long M_l = long(M);
  const long t = long(tg.y);
  const int sg_m0 = (int(tg.x) * 2 + int(sg)) * 16;
  if (sg_m0 >= M) return;

  const uint col = uint(lane) * 4u;
  const long plane_p = M_l * 128L;
  const long plane_q = M_l * 384L;
  const long plane_b = 4L * M_l;
  const long plane_bt = 4L * long(N) * long(Np);
  const long plane_l = 4L * long(N) * long(N);

  const device bf16* pair_t = pair_src + t * plane_p;
  const device bf16* gb_t = gb + (p.gb_t_one ? 0L : t * 128L);
  const device bf16* d_attn_t = d_attn + t * plane_p;
  const device bf16* y_gated_t = y_gated + t * plane_p;
  const device float* lse_t = lse + t * plane_l * 2L;
  device bf16* qkv_t = qkv + t * plane_q;
  device bf16* bias_out_t = bias + t * plane_b;
  device bf16* biast_out_t = bias_t + t * plane_bt;
  device bf16* g_attn_t = g_attn + t * plane_p;
  device float2* l_eff_d_t = l_eff_d + t * plane_l;
  device bf16* d_normed_g_t = d_normed_g + t * plane_p;

  for (int r_loc = 0; r_loc < 16; ++r_loc) {
    const int row = sg_m0 + r_loc;
    if (row < M) {
      const float4 pv = m8_bf4_to_f4(*(const device bf16x4*)(pair_t + long(row) * 128L + col));
      float4 bias4;
      const float4 lnv = m8_haiku_ln_proj4_row(pv, ln_s, ln_o, feat_2d_w, p.eps, col, bias4);
      *(threadgroup bf16x4*)(my_smem + r_loc * 128 + col) = m8_f4_to_bf4(lnv);
      if (lane < 4u) {
        const bf16 bv = bf16(bias4[lane]);
        const int bi = row / N;
        const int bj = row - bi * N;
        bias_out_t[long(lane) * M_l + long(row)] = bv;
        biast_out_t[long(lane) * long(N) * long(Np) + long(bj) * long(Np) + long(bi)] = bv;
        if (bi == N - 1) {
          for (int pc = N; pc < Np; ++pc) {
            biast_out_t[long(lane) * long(N) * long(Np) + long(bj) * long(Np) + long(pc)] = bf16(0.0f);
          }
        }
      }
    } else {
      *(threadgroup bf16x4*)(my_smem + r_loc * 128 + col) = bf16x4(bf16(0.0f));
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  m8_sg_phase2_16rows<true>(
      my_smem, sg_m0, M, 0, 0, N, /*linear_row_idx=*/true,
      w_qkv, p.w_qkv_ld, w_g, p.w_g_ld, gb_t, d_attn_t, y_gated_t, lse_t,
      qkv_t, g_attn_t, l_eff_d_t, d_normed_g_t, m8_nax_coord(lane));
}

kernel void m8_prep_end_mpp16_flat_2sg(
    const device bf16* pair_src [[buffer(0)]], const device float* ln_s [[buffer(1)]],
    const device float* ln_o [[buffer(2)]], const device bf16* feat_2d_w [[buffer(3)]],
    const device bf16* w_qkv [[buffer(4)]], const device bf16* w_g [[buffer(5)]],
    const device bf16* gb [[buffer(6)]], const device bf16* d_attn [[buffer(7)]],
    const device bf16* y_gated [[buffer(8)]], const device float* lse [[buffer(9)]],
    device bf16* qkv [[buffer(10)]], device bf16* bias [[buffer(11)]],
    device bf16* bias_t [[buffer(12)]], device bf16* g_attn [[buffer(13)]],
    device float2* l_eff_d [[buffer(14)]], device bf16* d_normed_g [[buffer(15)]],
    constant M8PrepParams& p [[buffer(16)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup bf16 tg_buf[2][16 * 128];
  threadgroup bf16* my_smem = &tg_buf[sg][0];
  const int N = p.N;
  const int Np = p.N_pad;
  const int M = N * N;
  const long M_l = long(M);
  const long t = long(tg.z);
  const int j = int(tg.x) * 2 + int(sg);
  const int i0 = int(tg.y) * 16;
  if (j >= N || i0 >= N) return;

  const uint col = uint(lane) * 4u;
  const long plane_p = M_l * 128L;
  const long plane_q = M_l * 384L;
  const long plane_b = 4L * M_l;
  const long plane_bt = 4L * long(N) * long(Np);
  const long plane_l = 4L * long(N) * long(N);

  const device bf16* pair_t = pair_src + t * plane_p;
  const device bf16* gb_t = gb + (p.gb_t_one ? 0L : t * 128L);
  const device bf16* d_attn_t = d_attn + t * plane_p;
  const device bf16* y_gated_t = y_gated + t * plane_p;
  const device float* lse_t = lse + t * plane_l * 2L;
  device bf16* qkv_t = qkv + t * plane_q;
  device bf16* bias_out_t = bias + t * plane_b;
  device bf16* biast_out_t = bias_t + t * plane_bt;
  device bf16* g_attn_t = g_attn + t * plane_p;
  device float2* l_eff_d_t = l_eff_d + t * plane_l;
  device bf16* d_normed_g_t = d_normed_g + t * plane_p;

  for (int li = 0; li < 16; ++li) {
    const int i = i0 + li;
    if (i < N) {
      const long in_row = long(i) * long(N) + long(j);
      const float4 pv = m8_bf4_to_f4(*(const device bf16x4*)(pair_t + in_row * 128L + col));
      float4 bias4;
      const float4 lnv = m8_haiku_ln_proj4_row(pv, ln_s, ln_o, feat_2d_w, p.eps, col, bias4);
      *(threadgroup bf16x4*)(my_smem + li * 128 + col) = m8_f4_to_bf4(lnv);
      if (lane < 4u) {
        const bf16 bv = bf16(bias4[lane]);
        bias_out_t[long(lane) * M_l + long(j) * long(N) + long(i)] = bv;
        biast_out_t[long(lane) * long(N) * long(Np) + long(i) * long(Np) + long(j)] = bv;
        if (j == N - 1) {
          for (int pc = N; pc < Np; ++pc) {
            biast_out_t[long(lane) * long(N) * long(Np) + long(i) * long(Np) + long(pc)] = bf16(0.0f);
          }
        }
      }
    } else {
      *(threadgroup bf16x4*)(my_smem + li * 128 + col) = bf16x4(bf16(0.0f));
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  m8_sg_phase2_16rows<true>(
      my_smem, j * N + i0, j * N + N, j, i0, N, /*linear_row_idx=*/false,
      w_qkv, p.w_qkv_ld, w_g, p.w_g_ld, gb_t, d_attn_t, y_gated_t, lse_t,
      qkv_t, g_attn_t, l_eff_d_t, d_normed_g_t, m8_nax_coord(lane));
}

// ============================================================================
// Wave M10-4 V4: Full Static-MPP (QKV + W_g + d_normed_g, relaxed_precision=false)
//   - mode 5: 2-SG x 16-row NON-ALIASED 16 KiB (tg_buf[2][16*128] + dgp_buf[2][16*128])
//     Completely eliminates the Metal 4 MPP threadgroup-alias hazard, frees
//     32 dgp_lo/hi/pack registers/thread, and keeps full 16 KiB occupancy!
// ============================================================================
inline void m8_sg_phase2_16rows_v4(
    threadgroup bf16* my_smem,  // [16][128] read-only after Phase 1
    threadgroup bf16* my_dgp,   // [16][128] strictly non-aliased d_G_pre buffer
    int dev_row_base,
    int max_dev_rows,
    int b_fixed,
    int n_start,
    int N,
    bool linear_row_idx,
    const device bf16* w_qkv,
    int w_qkv_ld,
    const device bf16* w_g,
    int w_g_ld,
    const device bf16* gb_t,
    const device bf16* d_attn_t,
    const device bf16* y_gated_t,
    const device float* lse_t,
    device bf16* qkv_t,
    device bf16* g_attn_t,
    device float2* l_eff_d_t,
    device bf16* d_normed_g_t,
    short2 sc) {
  const bool row_full = (dev_row_base + 16 <= max_dev_rows);
  auto tLN = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      my_smem, dextents<int32_t, 2>(128, 16), array<int32_t, 2>{1, 128});
  auto tWq = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_qkv), dextents<int32_t, 2>(384, 128),
      array<int32_t, 2>{1, w_qkv_ld});
  auto tWg = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w_g), dextents<int32_t, 2>(128, 128),
      array<int32_t, 2>{1, w_g_ld});
  constexpr auto d_nn = matmul2d_descriptor(
      16, 32, 128, false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_nt = matmul2d_descriptor(
      16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<d_nn, execution_simdgroup> op_nn;
  matmul2d<d_nt, execution_simdgroup> op_nt;

  auto a_ln = tLN.template slice<128, 16>(0, 0);

  // Phase 2a: QKV = my_smem[16, 128] @ w_qkv[128, 384] (1-pass K=128 MPP).
  {
    auto tQkv = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
        qkv_t, dextents<int32_t, 2>(384, max_dev_rows), array<int32_t, 2>{1, 384});
    if (row_full) {
      #pragma unroll
      for (int qcol = 0; qcol < 384; qcol += 32) {
        auto b = tWq.template slice<32, 128>(qcol, 0);
        auto acc = op_nn.template get_destination_cooperative_tensor<decltype(a_ln), decltype(b), float>();
        op_nn.run(a_ln, b, acc);
        auto dst = tQkv.template slice<32, 16>(qcol, dev_row_base);
        auto ct_out = op_nn.template get_destination_cooperative_tensor<decltype(a_ln), decltype(b), bf16>();
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) ct_out[i] = bf16(acc[i]);
        ct_out.store(dst);
      }
    } else {
      for (int qcol = 0; qcol < 384; qcol += 32) {
        auto b = tWq.template slice<32, 128>(qcol, 0);
        auto acc = op_nn.template get_destination_cooperative_tensor<decltype(a_ln), decltype(b), float>();
        op_nn.run(a_ln, b, acc);
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
          if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int r = dev_row_base + int(idx[1]);
            if (r < max_dev_rows) {
              qkv_t[long(r) * 384L + long(qcol + int(idx[0]))] = bf16(acc[i]);
            }
          }
        }
      }
    }
  }

  // Phase 2b: W_g = my_smem[16, 128] @ w_g[128, 128] (1-pass K=128 MPP!).
  {
    const int sx = int(sc.x), sy = int(sc.y);
    for (int h = 0; h < 4; ++h) {
      const int hcol = h * 32;
      auto b = tWg.template slice<32, 128>(hcol, 0);
      auto gf = op_nn.template get_destination_cooperative_tensor<decltype(a_ln), decltype(b), float>();
      op_nn.run(a_ln, b, gf);
      frag_bf16 go0, go1, yg0, yg1;
      if (row_full) {
        m8_load_frag_dev(go0, d_attn_t, dev_row_base, hcol, 128, sc);
        m8_load_frag_dev(go1, d_attn_t, dev_row_base, hcol + 16, 128, sc);
        m8_load_frag_dev(yg0, y_gated_t, dev_row_base, hcol, 128, sc);
        m8_load_frag_dev(yg1, y_gated_t, dev_row_base, hcol + 16, 128, sc);
      } else {
        m8_load_frag_dev_rows(go0, d_attn_t, dev_row_base, hcol, max_dev_rows, 128, sc);
        m8_load_frag_dev_rows(go1, d_attn_t, dev_row_base, hcol + 16, max_dev_rows, 128, sc);
        m8_load_frag_dev_rows(yg0, y_gated_t, dev_row_base, hcol, max_dev_rows, 128, sc);
        m8_load_frag_dev_rows(yg1, y_gated_t, dev_row_base, hcol + 16, max_dev_rows, 128, sc);
      }
      const bf16x4 gb0 = *(const device bf16x4*)(gb_t + hcol + sx);
      const bf16x4 gb1 = *(const device bf16x4*)(gb_t + hcol + 16 + sx);
      frag_f32 ga0, ga1;
      bf16x4 p0a, p0b, p1a, p1b;
      float dr[2] = {0.0f, 0.0f};
      for (short i = 0; i < 2; ++i) {
        float acc = 0.0f;
        for (short j = 0; j < 4; ++j) {
          short idx = i * 4 + j;
          const float go_0 = float(go0[idx]);
          const float yg_0 = float(yg0[idx]);
          const float x0 = float(bf16(gf[idx])) + float(gb0[j]);
          const float sg0 = m8_exact_sigmoid(x0);
          const float pv0 = go_0 * yg_0;
          acc += pv0;
          ga0[idx] = go_0 * sg0;
          if (i == 0) p0a[j] = bf16(pv0 * (1.0f - sg0));
          else p0b[j] = bf16(pv0 * (1.0f - sg0));

          const float go_1 = float(go1[idx]);
          const float yg_1 = float(yg1[idx]);
          const float x1 = float(bf16(gf[8 + idx])) + float(gb1[j]);
          const float sg1 = m8_exact_sigmoid(x1);
          const float pv1 = go_1 * yg_1;
          acc += pv1;
          ga1[idx] = go_1 * sg1;
          if (i == 0) p1a[j] = bf16(pv1 * (1.0f - sg1));
          else p1b[j] = bf16(pv1 * (1.0f - sg1));
        }
        acc += simd_shuffle_xor(acc, ushort(1));
        acc += simd_shuffle_xor(acc, ushort(8));
        dr[i] = acc;
      }
      *(threadgroup bf16x4*)(my_dgp + sy * 128 + hcol + sx) = p0a;
      *(threadgroup bf16x4*)(my_dgp + (sy + 8) * 128 + hcol + sx) = p0b;
      *(threadgroup bf16x4*)(my_dgp + sy * 128 + hcol + 16 + sx) = p1a;
      *(threadgroup bf16x4*)(my_dgp + (sy + 8) * 128 + hcol + 16 + sx) = p1b;
      m8_store_frag_dev_rows(ga0, g_attn_t, dev_row_base, hcol, max_dev_rows, 128, sc);
      m8_store_frag_dev_rows(ga1, g_attn_t, dev_row_base, hcol + 16, max_dev_rows, 128, sc);
      if (sx == 0) {
        const int dr0 = dev_row_base + sy;
        const int dr1 = dr0 + 8;
        if (dr0 < max_dev_rows) {
          const int b0 = linear_row_idx ? (dr0 / N) : b_fixed;
          const int n0 = linear_row_idx ? (dr0 - b0 * N) : (n_start + sy);
          const long li0 = (long(b0) * 4L + long(h)) * long(N) + long(n0);
          l_eff_d_t[li0] = float2(m8_compute_lm_eff(lse_t[2L * li0], lse_t[2L * li0 + 1L]), dr[0]);
        }
        if (dr1 < max_dev_rows) {
          const int b1 = linear_row_idx ? (dr1 / N) : b_fixed;
          const int n1 = linear_row_idx ? (dr1 - b1 * N) : (n_start + sy + 8);
          const long li1 = (long(b1) * 4L + long(h)) * long(N) + long(n1);
          l_eff_d_t[li1] = float2(m8_compute_lm_eff(lse_t[2L * li1], lse_t[2L * li1 + 1L]), dr[1]);
        }
      }
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2c: d_normed_g = my_dgp[16, 128] @ w_g[128, 128]^T (NON-ALIASED 1-pass K=128 MPP!).
  {
    auto tD = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
        my_dgp, dextents<int32_t, 2>(128, 16), array<int32_t, 2>{1, 128});
    auto tDn = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
        d_normed_g_t, dextents<int32_t, 2>(128, max_dev_rows), array<int32_t, 2>{1, 128});
    auto a_d = tD.template slice<128, 16>(0, 0);
    if (row_full) {
      #pragma unroll
      for (int c0 = 0; c0 < 128; c0 += 32) {
        auto b = tWg.template slice<128, 32>(0, c0);
        auto acc = op_nt.template get_destination_cooperative_tensor<decltype(a_d), decltype(b), float>();
        op_nt.run(a_d, b, acc);
        auto dst = tDn.template slice<32, 16>(c0, dev_row_base);
        auto ct_out = op_nt.template get_destination_cooperative_tensor<decltype(a_d), decltype(b), bf16>();
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) ct_out[i] = bf16(acc[i]);
        ct_out.store(dst);
      }
    } else {
      for (int c0 = 0; c0 < 128; c0 += 32) {
        auto b = tWg.template slice<128, 32>(0, c0);
        auto acc = op_nt.template get_destination_cooperative_tensor<decltype(a_d), decltype(b), float>();
        op_nt.run(a_d, b, acc);
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
          if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int r = dev_row_base + int(idx[1]);
            if (r < max_dev_rows) {
              d_normed_g_t[long(r) * 128L + long(c0 + int(idx[0]))] = bf16(acc[i]);
            }
          }
        }
      }
    }
  }
}

kernel void m8_prep_start_v4_16_2sg(
    const device bf16* pair_src [[buffer(0)]], const device float* ln_s [[buffer(1)]],
    const device float* ln_o [[buffer(2)]], const device bf16* feat_2d_w [[buffer(3)]],
    const device bf16* w_qkv [[buffer(4)]], const device bf16* w_g [[buffer(5)]],
    const device bf16* gb [[buffer(6)]], const device bf16* d_attn [[buffer(7)]],
    const device bf16* y_gated [[buffer(8)]], const device float* lse [[buffer(9)]],
    device bf16* qkv [[buffer(10)]], device bf16* bias [[buffer(11)]],
    device bf16* bias_t [[buffer(12)]], device bf16* g_attn [[buffer(13)]],
    device float2* l_eff_d [[buffer(14)]], device bf16* d_normed_g [[buffer(15)]],
    constant M8PrepParams& p [[buffer(16)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup bf16 tg_buf[2][16 * 128];
  threadgroup bf16 dgp_buf[2][16 * 128];
  const int N = p.N, Np = p.N_pad, M = N * N;
  const long M_l = long(M), t = long(tg.y);
  const int sg_m0 = (int(tg.x) * 2 + int(sg)) * 16;
  if (sg_m0 >= M) return;
  const uint col = uint(lane) * 4u;
  const device bf16* pair_t = pair_src + t * M_l * 128L;
  const device bf16* gb_t = gb + (p.gb_t_one ? 0L : t * 128L);
  const device bf16* d_attn_t = d_attn + t * M_l * 128L;
  const device bf16* y_gated_t = y_gated + t * M_l * 128L;
  const device float* lse_t = lse + t * 4L * M_l * 2L;
  device bf16* qkv_t = qkv + t * M_l * 384L;
  device bf16* bias_out_t = bias + t * 4L * M_l;
  device bf16* biast_out_t = bias_t + t * 4L * long(N) * long(Np);
  device bf16* g_attn_t = g_attn + t * M_l * 128L;
  device float2* l_eff_d_t = l_eff_d + t * 4L * M_l;
  device bf16* d_normed_g_t = d_normed_g + t * M_l * 128L;
  threadgroup bf16* my_smem = &tg_buf[sg][0];
  for (int r_loc = 0; r_loc < 16; ++r_loc) {
    const int row = sg_m0 + r_loc;
    if (row < M) {
      const float4 pv = m8_bf4_to_f4(*(const device bf16x4*)(pair_t + long(row) * 128L + col));
      float4 bias4;
      const float4 lnv = m8_haiku_ln_proj4_row(pv, ln_s, ln_o, feat_2d_w, p.eps, col, bias4);
      *(threadgroup bf16x4*)(my_smem + r_loc * 128 + col) = m8_f4_to_bf4(lnv);
      if (lane < 4u) {
        const bf16 bv = bf16(bias4[lane]);
        const int bi = row / N, bj = row - bi * N;
        bias_out_t[long(lane) * M_l + long(row)] = bv;
        biast_out_t[long(lane) * long(N) * long(Np) + long(bj) * long(Np) + long(bi)] = bv;
        if (bi == N - 1) {
          for (int pc = N; pc < Np; ++pc) {
            biast_out_t[long(lane) * long(N) * long(Np) + long(bj) * long(Np) + long(pc)] = bf16(0.0f);
          }
        }
      }
    } else {
      *(threadgroup bf16x4*)(my_smem + r_loc * 128 + col) = bf16x4(bf16(0.0f));
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  m8_sg_phase2_16rows_v4(
      my_smem, &dgp_buf[sg][0], sg_m0, M, 0, 0, N, true,
      w_qkv, p.w_qkv_ld, w_g, p.w_g_ld, gb_t, d_attn_t, y_gated_t, lse_t,
      qkv_t, g_attn_t, l_eff_d_t, d_normed_g_t, m8_nax_coord(lane));
}

kernel void m8_prep_end_v4_16_2sg_flat(
    const device bf16* pair_src [[buffer(0)]], const device float* ln_s [[buffer(1)]],
    const device float* ln_o [[buffer(2)]], const device bf16* feat_2d_w [[buffer(3)]],
    const device bf16* w_qkv [[buffer(4)]], const device bf16* w_g [[buffer(5)]],
    const device bf16* gb [[buffer(6)]], const device bf16* d_attn [[buffer(7)]],
    const device bf16* y_gated [[buffer(8)]], const device float* lse [[buffer(9)]],
    device bf16* qkv [[buffer(10)]], device bf16* bias [[buffer(11)]],
    device bf16* bias_t [[buffer(12)]], device bf16* g_attn [[buffer(13)]],
    device float2* l_eff_d [[buffer(14)]], device bf16* d_normed_g [[buffer(15)]],
    constant M8PrepParams& p [[buffer(16)]],
    uint3 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup bf16 tg_buf[2][16 * 128];
  threadgroup bf16 dgp_buf[2][16 * 128];
  const int N = p.N, Np = p.N_pad, M = N * N;
  const long M_l = long(M), t = long(tg.z);
  const int j = int(tg.x) * 2 + int(sg);
  const int i0 = int(tg.y) * 16;
  if (j >= N || i0 >= N) return;
  const uint col = uint(lane) * 4u;
  const device bf16* pair_t = pair_src + t * M_l * 128L;
  const device bf16* gb_t = gb + (p.gb_t_one ? 0L : t * 128L);
  const device bf16* d_attn_t = d_attn + t * M_l * 128L;
  const device bf16* y_gated_t = y_gated + t * M_l * 128L;
  const device float* lse_t = lse + t * 4L * M_l * 2L;
  device bf16* qkv_t = qkv + t * M_l * 384L;
  device bf16* bias_out_t = bias + t * 4L * M_l;
  device bf16* biast_out_t = bias_t + t * 4L * long(N) * long(Np);
  device bf16* g_attn_t = g_attn + t * M_l * 128L;
  device float2* l_eff_d_t = l_eff_d + t * 4L * M_l;
  device bf16* d_normed_g_t = d_normed_g + t * M_l * 128L;
  threadgroup bf16* my_smem = &tg_buf[sg][0];
  for (int li = 0; li < 16; ++li) {
    const int i = i0 + li;
    if (i < N) {
      const float4 pv = m8_bf4_to_f4(*(const device bf16x4*)(pair_t + (long(i) * long(N) + long(j)) * 128L + col));
      float4 bias4;
      const float4 lnv = m8_haiku_ln_proj4_row(pv, ln_s, ln_o, feat_2d_w, p.eps, col, bias4);
      *(threadgroup bf16x4*)(my_smem + li * 128 + col) = m8_f4_to_bf4(lnv);
      if (lane < 4u) {
        const bf16 bv = bf16(bias4[lane]);
        bias_out_t[long(lane) * M_l + long(j) * long(N) + long(i)] = bv;
        biast_out_t[long(lane) * long(N) * long(Np) + long(i) * long(Np) + long(j)] = bv;
        if (j == N - 1) {
          for (int pc = N; pc < Np; ++pc) {
            biast_out_t[long(lane) * long(N) * long(Np) + long(i) * long(Np) + long(pc)] = bf16(0.0f);
          }
        }
      }
    } else {
      *(threadgroup bf16x4*)(my_smem + li * 128 + col) = bf16x4(bf16(0.0f));
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  m8_sg_phase2_16rows_v4(
      my_smem, &dgp_buf[sg][0], j * N + i0, j * N + N, j, i0, N, false,
      w_qkv, p.w_qkv_ld, w_g, p.w_g_ld, gb_t, d_attn_t, y_gated_t, lse_t,
      qkv_t, g_attn_t, l_eff_d_t, d_normed_g_t, m8_nax_coord(lane));
}
)MSL";

struct M8DQkvParams {
  int32_t M;
  int32_t w_ld;
};

struct M8PrepParams {
  int32_t T;
  int32_t N;
  int32_t N_pad;
  int32_t gb_t_one;
  int32_t w_qkv_ld;
  int32_t w_g_ld;
  float eps;
};

inline mx::array EnsureM8Aligned(mlx::core::metal::CommandEncoder& enc,
                                 mx::Stream s,
                                 const mx::array& a,
                                 size_t align_bytes,
                                 std::vector<mx::array>& temps,
                                 bool* copied) {
  if ((static_cast<size_t>(a.offset()) & (align_bytes - 1)) == 0) {
    return a;
  }
  mx::array tmp = ZeroCopyPrimitive::AllocTemp(a.shape(), a.dtype());
  const uint64_t nbytes = static_cast<uint64_t>(a.nbytes());
  if (nbytes > 0) {
    auto* copy_pso = GetOrCompileKernel(s, "m8_triattn_prep_v7", kM8PrepMslSrc,
                                        "m8_copy_bytes");
    SetPso(enc, copy_pso);
    enc.set_input_array(a, 0);
    enc.set_output_array(tmp, 1);
    SetBytes(enc, &nbytes, sizeof(nbytes), 2);
    Dispatch1D(enc, static_cast<unsigned long>((nbytes + 3ul) / 4ul), 256);
    if (copied) *copied = true;
  }
  temps.push_back(tmp);
  return tmp;
}

inline mx::array PrepareWeightMatrix2D(const mx::array& w,
                                       int expect_rows,
                                       int expect_cols,
                                       const char* who,
                                       int* out_ld) {
  if (w.ndim() != 2 || w.shape(0) != expect_rows || w.shape(1) != expect_cols) {
    throw std::invalid_argument(std::string(who) + ": unexpected weight shape");
  }
  // Only accept row-strided bf16 column slices when already materialized;
  // never trust strides()/offset() on an unevaluated lazy view.
  if (w.is_available() && w.dtype() == mx::bfloat16 &&
      !w.flags().row_contiguous && w.strides()[1] == 1 &&
      w.strides()[0] >= expect_cols && (w.strides()[0] & 3) == 0 &&
      (w.offset() & 7) == 0) {
    *out_ld = static_cast<int>(w.strides()[0]);
    return w;
  }
  mx::array c = AsContigBf16(w);
  *out_ld = expect_cols;
  return c;
}

inline void ValidateMaterializedRowContig(const mx::array& a,
                                          mx::Dtype dt,
                                          const char* who) {
  if (a.dtype() != dt || !a.flags().row_contiguous) {
    throw std::invalid_argument(
        std::string(who) + ": expected materialized row-contiguous input");
  }
}

inline void ValidateMaterializedWeight2D(const mx::array& w,
                                         int expect_rows,
                                         int expect_cols,
                                         int expect_ld,
                                         const char* who) {
  if (w.dtype() != mx::bfloat16 || w.ndim() != 2 ||
      w.shape(0) != expect_rows || w.shape(1) != expect_cols) {
    throw std::invalid_argument(
        std::string(who) + ": unexpected materialized weight shape/dtype");
  }
  if (w.flags().row_contiguous) {
    if (expect_ld != expect_cols) {
      throw std::invalid_argument(
          std::string(who) + ": materialized weight stride mismatch");
    }
    return;
  }
  if (w.strides()[1] != 1 || w.strides()[0] != expect_ld ||
      expect_ld < expect_cols || (expect_ld & 3) != 0 ||
      (w.offset() & 7) != 0) {
    throw std::invalid_argument(
        std::string(who) + ": invalid materialized strided weight layout");
  }
}

class DQkvAddNormedC128Primitive : public ZeroCopyPrimitive {
 public:
  DQkvAddNormedC128Primitive(mx::Stream s, int M, int w_ld, bool trans_w,
                             int variant)
      : ZeroCopyPrimitive(s),
        M_(M),
        w_ld_(w_ld),
        trans_w_(trans_w),
        variant_(variant) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    if (M_ == 0) return;
    ValidateMaterializedRowContig(inputs[0], mx::bfloat16, "DQkv(d_qkv)");
    ValidateMaterializedWeight2D(inputs[1], trans_w_ ? kC : kQkvC,
                                 trans_w_ ? kQkvC : kC, w_ld_, "DQkv(w_qkv)");
    ValidateMaterializedRowContig(inputs[2], mx::bfloat16, "DQkv(d_normed_g)");
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool copied = false;
    mx::array dqkv = EnsureM8Aligned(enc, stream(), inputs[0], 8, temps, &copied);
    mx::array wqkv = EnsureM8Aligned(enc, stream(), inputs[1], 8, temps, &copied);
    mx::array dng = EnsureM8Aligned(enc, stream(), inputs[2], 8, temps, &copied);
    if (copied) enc.barrier();

    const bool am = (M_ % 32) == 0;
    const int v = (variant_ >= 0 && variant_ <= 4) ? variant_ : 1;
    static const char* kNames[5][2][2] = {
        {{"m8_dqkv_v0_tb0_ua", "m8_dqkv_v0_tb0_am"},
         {"m8_dqkv_v0_tb1_ua", "m8_dqkv_v0_tb1_am"}},
        {{"m8_dqkv_v1_tb0_ua", "m8_dqkv_v1_tb0_am"},
         {"m8_dqkv_v1_tb1_ua", "m8_dqkv_v1_tb1_am"}},
        {{"m8_dqkv_v2_tb0_ua", "m8_dqkv_v2_tb0_am"},
         {"m8_dqkv_v2_tb1_ua", "m8_dqkv_v2_tb1_am"}},
        {{"m8_dqkv_v3_tb0_ua", "m8_dqkv_v3_tb0_am"},
         {"m8_dqkv_v3_tb1_ua", "m8_dqkv_v3_tb1_am"}},
        {{"m8_dqkv_v4_tb0_ua", "m8_dqkv_v4_tb0_am"},
         {"m8_dqkv_v4_tb1_ua", "m8_dqkv_v4_tb1_am"}},
    };
    auto* pso = GetOrCompileKernel(stream(), "m8_triattn_prep_v7", kM8PrepMslSrc,
                                   kNames[v][trans_w_ ? 1 : 0][am ? 1 : 0]);
    const M8DQkvParams params{M_, w_ld_};
    SetPso(enc, pso);
    enc.set_input_array(dqkv, 0);
    enc.set_input_array(wqkv, 1);
    enc.set_input_array(dng, 2);
    enc.set_output_array(outputs[0], 3);
    SetBytes(enc, &params, sizeof(params), 4);
    if (v == 0) {
      DispatchThreadgroups(enc, 2, static_cast<unsigned long>((M_ + 31) / 32), 1,
                           64, 1, 1);
    } else if (v == 1 || v == 3) {
      DispatchThreadgroups(enc, 1, static_cast<unsigned long>((M_ + 31) / 32), 1,
                           128, 1, 1);
    } else {
      DispatchThreadgroups(enc, 1, static_cast<unsigned long>((M_ + 31) / 32), 1,
                           64, 1, 1);
    }
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "M8DQkvAddNormedC128"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const DQkvAddNormedC128Primitive*>(&other);
    return o && M_ == o->M_ && w_ld_ == o->w_ld_ && trans_w_ == o->trans_w_ &&
           variant_ == o->variant_;
  }

 private:
  int M_;
  int w_ld_;
  bool trans_w_;
  int variant_;
};

class LnProj4QkvFgBwdPrepPrimitive : public ZeroCopyPrimitive {
 public:
  LnProj4QkvFgBwdPrepPrimitive(mx::Stream s, M8PrepParams p, bool transpose_out,
                               int mode)
      : ZeroCopyPrimitive(s),
        p_(p),
        transpose_out_(transpose_out),
        mode_(mode) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    if (p_.T == 0 || p_.N == 0) return;
    ValidateMaterializedRowContig(inputs[0], mx::bfloat16, "Prep(pair_src)");
    ValidateMaterializedRowContig(inputs[1], mx::float32, "Prep(ln_s)");
    ValidateMaterializedRowContig(inputs[2], mx::float32, "Prep(ln_o)");
    ValidateMaterializedRowContig(inputs[3], mx::bfloat16, "Prep(feat_2d_w)");
    ValidateMaterializedWeight2D(inputs[4], kC, kQkvC, p_.w_qkv_ld, "Prep(w_qkv)");
    ValidateMaterializedWeight2D(inputs[5], kC, kC, p_.w_g_ld, "Prep(w_g)");
    ValidateMaterializedRowContig(inputs[6], mx::bfloat16, "Prep(gb)");
    ValidateMaterializedRowContig(inputs[7], mx::bfloat16, "Prep(d_attn)");
    ValidateMaterializedRowContig(inputs[8], mx::bfloat16, "Prep(y_gated)");
    ValidateMaterializedRowContig(inputs[9], mx::float32, "Prep(lse)");
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool copied = false;
    mx::array pair_src = EnsureM8Aligned(enc, stream(), inputs[0], 8, temps, &copied);
    mx::array ln_s = EnsureM8Aligned(enc, stream(), inputs[1], 16, temps, &copied);
    mx::array ln_o = EnsureM8Aligned(enc, stream(), inputs[2], 16, temps, &copied);
    mx::array feat_2d_w = EnsureM8Aligned(enc, stream(), inputs[3], 8, temps, &copied);
    mx::array w_qkv = EnsureM8Aligned(enc, stream(), inputs[4], 8, temps, &copied);
    mx::array w_g = EnsureM8Aligned(enc, stream(), inputs[5], 8, temps, &copied);
    mx::array gb = EnsureM8Aligned(enc, stream(), inputs[6], 8, temps, &copied);
    mx::array d_attn = EnsureM8Aligned(enc, stream(), inputs[7], 8, temps, &copied);
    mx::array y_gated = EnsureM8Aligned(enc, stream(), inputs[8], 8, temps, &copied);
    mx::array lse = EnsureM8Aligned(enc, stream(), inputs[9], 8, temps, &copied);
    if (copied) enc.barrier();

    int m = (mode_ >= 0 && mode_ <= 5) ? mode_ : 3;
    if (m == 5 && !M10PostOpsV4MppEnvEnabled()) m = 3;
    const char* kname = nullptr;
    if (transpose_out_) {
      static const char* kEnd[6] = {
          "m8_prep_end_nax",
          "m8_prep_end_mpp",
          "m8_prep_end_mpp32_flat",
          "m8_prep_end_mpp16_flat",
          "m8_prep_end_mpp16_flat_2sg",
          "m8_prep_end_v4_16_2sg_flat",
      };
      kname = kEnd[m];
    } else {
      static const char* kStart[6] = {
          "m8_prep_start_nax",
          "m8_prep_start_mpp",
          "m8_prep_start_mpp32",
          "m8_prep_start_mpp",
          "m8_prep_start_mpp16_2sg",
          "m8_prep_start_v4_16_2sg",
      };
      kname = kStart[m];
    }
    auto* pso = GetOrCompileKernel(stream(), "m8_triattn_prep_v9",
                                   kM8PrepMslSrc, kname);
    SetPso(enc, pso);
    enc.set_input_array(pair_src, 0);
    enc.set_input_array(ln_s, 1);
    enc.set_input_array(ln_o, 2);
    enc.set_input_array(feat_2d_w, 3);
    enc.set_input_array(w_qkv, 4);
    enc.set_input_array(w_g, 5);
    enc.set_input_array(gb, 6);
    enc.set_input_array(d_attn, 7);
    enc.set_input_array(y_gated, 8);
    enc.set_input_array(lse, 9);
    enc.set_output_array(outputs[0], 10);  // qkv
    enc.set_output_array(outputs[1], 11);  // bias
    enc.set_output_array(outputs[2], 12);  // bias_t
    enc.set_output_array(outputs[3], 13);  // g_attn
    enc.set_output_array(outputs[4], 14);  // l_eff_d
    enc.set_output_array(outputs[5], 15);  // d_normed_g
    SetBytes(enc, &p_, sizeof(p_), 16);
    if (transpose_out_) {
      if (m == 2) {
        DispatchThreadgroups(enc, static_cast<unsigned long>((p_.N + 1) / 2),
                             static_cast<unsigned long>((p_.N + 31) / 32),
                             static_cast<unsigned long>(p_.T), 64, 1, 1);
      } else if (m == 3) {
        DispatchThreadgroups(enc, static_cast<unsigned long>((p_.N + 3) / 4),
                             static_cast<unsigned long>((p_.N + 15) / 16),
                             static_cast<unsigned long>(p_.T), 128, 1, 1);
      } else if (m == 4 || m == 5) {
        DispatchThreadgroups(enc, static_cast<unsigned long>((p_.N + 1) / 2),
                             static_cast<unsigned long>((p_.N + 15) / 16),
                             static_cast<unsigned long>(p_.T), 64, 1, 1);
      } else {
        const unsigned long g = static_cast<unsigned long>((p_.N + 15) / 16);
        DispatchThreadgroups(enc, g, g, static_cast<unsigned long>(p_.T),
                             128, 1, 1);
      }
    } else {
      const unsigned long M =
          static_cast<unsigned long>(p_.N) * static_cast<unsigned long>(p_.N);
      if (m == 4 || m == 5) {
        DispatchThreadgroups(enc, (M + 31ul) / 32ul,
                             static_cast<unsigned long>(p_.T), 1, 64, 1, 1);
      } else {
        DispatchThreadgroups(enc, (M + 63ul) / 64ul,
                             static_cast<unsigned long>(p_.T), 1,
                             (m == 2) ? 64 : 128, 1, 1);
      }
    }
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "M8LnProj4QkvFgBwdPrep"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const LnProj4QkvFgBwdPrepPrimitive*>(&other);
    return o && transpose_out_ == o->transpose_out_ &&
           mode_ == o->mode_ &&
           std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  M8PrepParams p_;
  bool transpose_out_;
  int mode_;
};

TriAttnBwdPrepResult RunUnfusedFallback(
    int T,
    int N,
    bool unbatched,
    bool transpose_out,
    float eps,
    const mx::array& pair_4d,
    const mx::array& ln_s,
    const mx::array& ln_o,
    const mx::array& feat_2d_w,
    const mx::array& w_qkv,
    const mx::array& w_g,
    const mx::array& gb_3d,
    const mx::array& d_attn_5d,
    const mx::array& y_gated_5d,
    const mx::array& lse_5d) {
  const int M = N * N;
  const int N_pad = (N + 3) & ~3;
  mx::array eps_arr = mx::reshape(mx::array(eps, mx::float32), {1});
  mx::array pair_al = RealignIfNeeded(pair_4d, 8);
  mx::array ln_s_al = RealignIfNeeded(ln_s, 16);
  mx::array ln_o_al = RealignIfNeeded(ln_o, 16);
  mx::array ln_x =
      HaikuLayerNormForward({pair_al, ln_s_al, ln_o_al, eps_arr})[0];
  if (transpose_out) {
    ln_x = mx::contiguous(mx::transpose(ln_x, {0, 2, 1, 3}));
  }
  mx::array ln_2d = mx::reshape(ln_x, {T * M, kC});
  mx::array bias_raw = mx::reshape(
      mx::matmul(ln_2d, feat_2d_w), {T, N, N, kH});
  mx::array bias = mx::contiguous(mx::transpose(bias_raw, {0, 3, 1, 2}));
  mx::array bias_t = mx::contiguous(mx::transpose(bias, {0, 1, 3, 2}));
  if (N_pad != N) {
    bias_t = mx::pad(bias_t, {{0, 0}, {0, 0}, {0, 0}, {0, N_pad - N}});
  }
  mx::array qkv = mx::reshape(mx::matmul(ln_2d, w_qkv), {T, N, N, 3, kH, kD});
  mx::array gf = mx::reshape(mx::matmul(ln_2d, w_g), {T, N, N, kH, kD});
  mx::array gb_b = mx::reshape(
      gb_3d, {static_cast<int>(gb_3d.shape(0)), 1, 1, kH, kD});
  mx::array x_pre = mx::add(AsContigF32(gf), AsContigF32(gb_b));
  // Mirror fused kernel's exact branch-stable precise sigmoid (e.g. x_pre=17 parity).
  mx::array sig_e = mx::exp(mx::negative(mx::abs(x_pre)));
  mx::array sig_d = mx::add(mx::array(1.0f, mx::float32), sig_e);
  mx::array sg = mx::where(
      mx::greater_equal(x_pre, mx::array(0.0f, mx::float32)),
      mx::divide(mx::array(1.0f, mx::float32), sig_d),
      mx::divide(sig_e, sig_d));
  mx::array go = AsContigF32(d_attn_5d);
  mx::array yg = AsContigF32(y_gated_5d);
  mx::array g_attn = mx::astype(mx::multiply(go, sg), mx::bfloat16);
  mx::array pv = mx::multiply(go, yg);
  mx::array d_g_pre = mx::astype(
      mx::multiply(pv, mx::subtract(mx::array(1.0f, mx::float32), sg)),
      mx::bfloat16);
  mx::array d_normed_g = mx::reshape(
      mx::matmul(mx::reshape(d_g_pre, {T * M, kC}), mx::transpose(w_g)),
      {T, N, N, kC});
  mx::array d_row = mx::transpose(mx::sum(pv, /*axis=*/-1), {0, 1, 3, 2});
  mx::array lm = mx::reshape(
      mx::slice(lse_5d, {0, 0, 0, 0, 0}, {T, N, kH, N, 1}), {T, N, kH, N});
  mx::array li = mx::reshape(
      mx::slice(lse_5d, {0, 0, 0, 0, 1}, {T, N, kH, N, 2}), {T, N, kH, N});
  constexpr float kLog2E = 1.4426950408889634f;
  mx::array li_pos = mx::greater(li, mx::array(0.0f, mx::float32));
  mx::array valid = mx::logical_and(
      li_pos, mx::less_equal(mx::abs(lm), mx::array(4096.0f, mx::float32)));
  // Keep valid positive li (including subnormals) completely unclamped.
  mx::array li_valid_only = mx::where(valid, li, mx::array(1.0f, mx::float32));
  mx::array lm_eff = mx::where(
      valid,
      mx::subtract(mx::multiply(lm, mx::array(kLog2E, mx::float32)),
                   mx::log2(li_valid_only)),
      mx::where(mx::logical_not(li_pos),
                mx::array(INFINITY, mx::float32),
                mx::array(NAN, mx::float32)));
  mx::array l_eff_d = mx::stack({lm_eff, d_row}, /*axis=*/-1);
  if (unbatched) {
    return {mx::squeeze(qkv, 0), mx::squeeze(bias, 0), mx::squeeze(bias_t, 0),
            mx::squeeze(g_attn, 0), mx::squeeze(l_eff_d, 0),
            mx::squeeze(d_normed_g, 0)};
  }
  return {qkv, bias, bias_t, g_attn, l_eff_d, d_normed_g};
}

}  // namespace

mlx::core::array RunDQkvAddNormedC128(const mlx::core::array& d_qkv,
                                      const mlx::core::array& w_qkv,
                                      const mlx::core::array& d_normed_g,
                                      bool trans_w) {
  if (d_normed_g.size() % kC != 0 || d_qkv.size() % kQkvC != 0) {
    throw std::invalid_argument(
        "RunDQkvAddNormedC128: d_qkv/d_normed_g last dim must be 384/128");
  }
  const int64_t m_tot = static_cast<int64_t>(d_normed_g.size() / kC);
  if (static_cast<int64_t>(d_qkv.size() / kQkvC) != m_tot) {
    throw std::invalid_argument(
        "RunDQkvAddNormedC128: d_qkv and d_normed_g row counts disagree");
  }
  if (m_tot == 0) {
    return mx::zeros(d_normed_g.shape(), mx::bfloat16);
  }
  const int expect_rows = trans_w ? kC : kQkvC;
  const int expect_cols = trans_w ? kQkvC : kC;
  int w_ld = expect_cols;
  mx::array w_arg =
      PrepareWeightMatrix2D(w_qkv, expect_rows, expect_cols,
                            "RunDQkvAddNormedC128", &w_ld);
  mx::array dqkv_c = AsContigBf16(d_qkv);
  mx::array dng_c = AsContigBf16(d_normed_g);

  if (!M8TriAttnPrepEnabled() || m_tot > INT32_MAX) {
    mx::array mm = mx::matmul(
        mx::reshape(dqkv_c, {static_cast<mx::ShapeElem>(m_tot), kQkvC}),
        trans_w ? mx::transpose(w_arg) : w_arg);
    return mx::reshape(
        mx::add(mx::astype(mm, mx::bfloat16),
                mx::reshape(dng_c, {static_cast<mx::ShapeElem>(m_tot), kC})),
        d_normed_g.shape());
  }

  auto stream = mx::default_stream(mx::Device::gpu);
  return mx::array::make_arrays(
      {d_normed_g.shape()}, {mx::bfloat16},
      std::make_shared<DQkvAddNormedC128Primitive>(
          stream, static_cast<int>(m_tot), w_ld, trans_w, M8DQkvVariant()),
      {dqkv_c, w_arg, dng_c})[0];
}

TriAttnBwdPrepResult RunLnProj4QkvFgBwdPrep(
    const std::vector<mlx::core::array>& inputs,
    int num_heads,
    int head_dim,
    float scale,
    float eps) {
  if (inputs.size() < 10 || inputs.size() > 11) {
    throw std::invalid_argument(
        "RunLnProj4QkvFgBwdPrep: expected 10 or 11 inputs");
  }
  if (num_heads != kH || head_dim != kD) {
    throw std::invalid_argument(
        "RunLnProj4QkvFgBwdPrep: only H=4, D=32 (C=128) is supported");
  }
  if (!(std::isfinite(scale) && scale > 0.0f)) {
    throw std::invalid_argument("RunLnProj4QkvFgBwdPrep: scale must be positive");
  }
  const bool transpose_out = (inputs.size() == 11) && (inputs[10].size() > 0);
  const mx::array& pair_in = inputs[0];
  bool unbatched = false;
  int T = 0, N = 0;
  if (pair_in.ndim() == 4) {
    T = static_cast<int>(pair_in.shape(0));
    N = static_cast<int>(pair_in.shape(1));
    if (pair_in.shape(2) != N || pair_in.shape(3) != kC) {
      throw std::invalid_argument(
          "RunLnProj4QkvFgBwdPrep: pair_src must be [T, N, N, 128]");
    }
  } else if (pair_in.ndim() == 3) {
    unbatched = true;
    T = 1;
    N = static_cast<int>(pair_in.shape(0));
    if (pair_in.shape(1) != N || pair_in.shape(2) != kC) {
      throw std::invalid_argument(
          "RunLnProj4QkvFgBwdPrep: pair_src must be [N, N, 128]");
    }
  } else {
    throw std::invalid_argument(
        "RunLnProj4QkvFgBwdPrep: pair_src must be 3D or 4D");
  }
  const int N_pad = (N + 3) & ~3;
  mx::array pair_4d = mx::reshape(AsContigBf16(pair_in), {T, N, N, kC});
  mx::array ln_s = mx::reshape(AsContigF32(inputs[1]), {kC});
  mx::array ln_o = mx::reshape(AsContigF32(inputs[2]), {kC});
  mx::array feat_2d_w = mx::reshape(AsContigBf16(inputs[3]), {kC, kH});
  int w_qkv_ld = kQkvC;
  int w_g_ld = kC;
  mx::array w_qkv = PrepareWeightMatrix2D(inputs[4], kC, kQkvC,
                                          "RunLnProj4QkvFgBwdPrep(w_qkv)",
                                          &w_qkv_ld);
  mx::array w_g = PrepareWeightMatrix2D(inputs[5], kC, kC,
                                        "RunLnProj4QkvFgBwdPrep(w_g)",
                                        &w_g_ld);
  mx::array gb_c = AsContigBf16(inputs[6]);
  int gb_t = 1;
  if (gb_c.ndim() == 2 && gb_c.shape(0) == kH && gb_c.shape(1) == kD) {
    gb_t = 1;
  } else if (gb_c.ndim() == 3 && (gb_c.shape(0) == 1 || gb_c.shape(0) == T) &&
             gb_c.shape(1) == kH && gb_c.shape(2) == kD) {
    gb_t = static_cast<int>(gb_c.shape(0));
  } else {
    throw std::invalid_argument(
        "RunLnProj4QkvFgBwdPrep: gb must be [H, D] or [1|T, H, D]");
  }
  mx::array gb_3d = mx::reshape(gb_c, {gb_t, kH, kD});
  mx::array d_attn_5d = mx::reshape(AsContigBf16(inputs[7]), {T, N, N, kH, kD});
  mx::array y_gated_5d = mx::reshape(AsContigBf16(inputs[8]), {T, N, N, kH, kD});
  mx::array lse_5d = mx::reshape(AsContigF32(inputs[9]), {T, N, kH, N, 2});

  if (!M8TriAttnPrepEnabled() || T == 0 || N == 0) {
    return RunUnfusedFallback(T, N, unbatched, transpose_out, eps, pair_4d,
                              ln_s, ln_o, feat_2d_w, w_qkv, w_g, gb_3d,
                              d_attn_5d, y_gated_5d, lse_5d);
  }
  static const bool kPrepTrace = (std::getenv("METALJAX_M8_PREP_TRACE") != nullptr);
  if (kPrepTrace) {
    std::fprintf(stderr, "[M8PrepTrace] Prep T=%d N=%d transpose_out=%d\n",
                 T, N, transpose_out ? 1 : 0);
  }

  const M8PrepParams params{
      T, N, N_pad, (gb_t == 1) ? 1 : 0, w_qkv_ld, w_g_ld, eps};
  auto stream = mx::default_stream(mx::Device::gpu);
  auto outs = mx::array::make_arrays(
      {{T, N, N, 3, kH, kD},
       {T, kH, N, N},
       {T, kH, N, N_pad},
       {T, N, N, kH, kD},
       {T, N, kH, N, 2},
       {T, N, N, kC}},
      {mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::float32,
       mx::bfloat16},
      std::make_shared<LnProj4QkvFgBwdPrepPrimitive>(
          stream, params, transpose_out, M8PrepMode()),
      {pair_4d, ln_s, ln_o, feat_2d_w, w_qkv, w_g, gb_3d, d_attn_5d, y_gated_5d,
       lse_5d});
  if (unbatched) {
    return {mx::squeeze(outs[0], 0), mx::squeeze(outs[1], 0),
            mx::squeeze(outs[2], 0), mx::squeeze(outs[3], 0),
            mx::squeeze(outs[4], 0), mx::squeeze(outs[5], 0)};
  }
  return {outs[0], outs[1], outs[2], outs[3], outs[4], outs[5]};
}

}  // namespace metaljax

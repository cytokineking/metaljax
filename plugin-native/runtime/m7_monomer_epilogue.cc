#include "m7_hooks.h"
#include "m10_hooks.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "evo_trunk_metal.h"
#include "flash_tri_attn.h"
#include "haiku_ln.h"
#include "mlx/mlx.h"
#include "mlx_metal_encoder.h"
#include "pair_transition.h"

namespace metaljax {
namespace {

namespace mx = mlx::core;

bool UseM7MonomerEpilogue() {
  const char* s = std::getenv("METALJAX_M7_MONOMER_EPILOGUE");
  return (!s || std::strcmp(s, "0") != 0) && Metal4NaxAvailable();
}

bool UseM10PostOpsV4() {
  return Metal4NaxAvailable() && M10PostOpsV4MppEnvEnabled();
}

inline mx::Shape PairShape(bool batched, int T, int N) {
  return batched ? mx::Shape{T, N, N, static_cast<int>(kEvoTrunkCz)}
                 : mx::Shape{N, N, static_cast<int>(kEvoTrunkCz)};
}

inline mx::Shape BiasShape(bool batched, int T, int H, int N) {
  return batched ? mx::Shape{T, H, N, N} : mx::Shape{H, N, N};
}

struct PtEpilogueParams {
  int32_t M_tot;            // T * N * N
  int32_t M_nn;             // N * N
  int32_t T;                // batch count (>= 1)
  int32_t H;                // hidden dim (512, H % 64 == 0)
  float eps;                // LayerNorm eps
  int32_t _pad;             // align uint64_t fields to 8 bytes
  uint64_t off_w1;          // bf16 elems in bf16_slab
  uint64_t off_b1;          // bf16 elems in bf16_slab
  uint64_t off_w2;          // bf16 elems in bf16_slab
  uint64_t off_b2;          // bf16 elems in bf16_slab
  uint64_t off_next_zln_s;  // f32 elems in f32_slab
  uint64_t off_next_zln_o;  // f32 elems in f32_slab
  uint64_t off_next_w2d;    // bf16 elems in bf16_slab ([128, 8])
};
static_assert(sizeof(PtEpilogueParams) == 80, "PtEpilogueParams ABI mismatch");

// 4 KiB L1-resident 2-SG BF16 NAX PairTransition (C=128, H%64==0) fused with
// residual add, exact BF16 rounding before LayerNorm, exact FP32 Haiku
// LayerNorm, and exact trunk_pair_ln_proj8 8-head MSA row bias projection.
//
// Notes:
// - Uses only h_tg[2048] (4 KiB TG SRAM), matching M6-6 occupancy on M5 Max.
// - Reuses h_tg[2048] in two 16-row phases (16 * 128 bf16 = 2048) so each SG
//   reduces full 128-channel rows with the exact same simd_sum order as
//   evo_trunk_fwd.cc::trunk_pair_ln_proj8 (0-ULP parity, 0 fast::exp*).
// - pair_out and next_ln always have C=128 (bf16x4 row stride = 256 B);
//   msa_row_bias [T, 8, N, N] uses scalar bf16 stores, so arbitrary odd N
//   (e.g. N=179) and T >= 1 (including cross-batch tiles) work cleanly.
const std::string kM7PtEpilogueMslSrc = R"MSL(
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

inline short2 pt_nax_coord(ushort lane) {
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

inline void pt_load_frag_rows(thread frag_bf16& dst, const device bf16* src,
                              int row_off, int col_off, int max_rows, int ld, short2 sc) {
  int r0 = row_off + sc.y;
  int r1 = r0 + 8;
  bf16x4 v0 = (r0 < max_rows) ? *(const device bf16x4*)(src + ulong(r0) * ulong(ld) + col_off + sc.x) : bf16x4(bf16(0.0f));
  bf16x4 v1 = (r1 < max_rows) ? *(const device bf16x4*)(src + ulong(r1) * ulong(ld) + col_off + sc.x) : bf16x4(bf16(0.0f));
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

struct PtEpilogueParams {
  int32_t M_tot;
  int32_t M_nn;
  int32_t T;
  int32_t H;
  float eps;
  int32_t _pad;
  uint64_t off_w1;
  uint64_t off_b1;
  uint64_t off_w2;
  uint64_t off_b2;
  uint64_t off_next_zln_s;
  uint64_t off_next_zln_o;
  uint64_t off_next_w2d;
};

kernel void m7_copy_bytes(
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

template <bool align_m, bool stage_tg>
inline void store_res_pair16(
    frag_f32 f0,
    frag_f32 f1,
    const device bf16* b2,
    const device bf16* residual,
    device bf16* pair_out,
    threadgroup bf16* h_tg,
    int m0,
    int phase_row_off,
    int M_tot,
    int c_base,
    int c_off,
    short2 sc) {
  const float4 bv0 = bf4_to_f4(*(const device bf16x4*)(b2 + c_base + c_off + sc.x));
  const float4 bv1 = bf4_to_f4(*(const device bf16x4*)(b2 + c_base + c_off + 16 + sc.x));
  const int lr0 = int(sc.y);
  const int lr1 = lr0 + 8;
  const int gr0 = m0 + phase_row_off + lr0;
  const int gr1 = gr0 + 8;
  float4 v00 = float4(f0[0], f0[1], f0[2], f0[3]) + bv0;
  float4 v01 = float4(f1[0], f1[1], f1[2], f1[3]) + bv1;
  float4 v10 = float4(f0[4], f0[5], f0[6], f0[7]) + bv0;
  float4 v11 = float4(f1[4], f1[5], f1[6], f1[7]) + bv1;
  if (align_m || gr0 < M_tot) {
    const ulong o0 = ulong(gr0) * 128ul + c_base + c_off + sc.x;
    v00 += bf4_to_f4(*(const device bf16x4*)(residual + o0));
    v01 += bf4_to_f4(*(const device bf16x4*)(residual + o0 + 16));
    const bf16x4 q00 = f4_to_bf4(v00);
    const bf16x4 q01 = f4_to_bf4(v01);
    *(device bf16x4*)(pair_out + o0) = q00;
    *(device bf16x4*)(pair_out + o0 + 16) = q01;
    if (stage_tg) {
      *(threadgroup bf16x4*)(h_tg + lr0 * 128 + c_base + c_off + sc.x) = q00;
      *(threadgroup bf16x4*)(h_tg + lr0 * 128 + c_base + c_off + 16 + sc.x) = q01;
    }
  }
  if (align_m || gr1 < M_tot) {
    const ulong o1 = ulong(gr1) * 128ul + c_base + c_off + sc.x;
    v10 += bf4_to_f4(*(const device bf16x4*)(residual + o1));
    v11 += bf4_to_f4(*(const device bf16x4*)(residual + o1 + 16));
    const bf16x4 q10 = f4_to_bf4(v10);
    const bf16x4 q11 = f4_to_bf4(v11);
    *(device bf16x4*)(pair_out + o1) = q10;
    *(device bf16x4*)(pair_out + o1 + 16) = q11;
    if (stage_tg) {
      *(threadgroup bf16x4*)(h_tg + lr1 * 128 + c_base + c_off + sc.x) = q10;
      *(threadgroup bf16x4*)(h_tg + lr1 * 128 + c_base + c_off + 16 + sc.x) = q11;
    }
  }
}

template <bool align_m, bool emit_next_ln, bool write_proj8>
inline void run_ln_proj8_phase16(
    const threadgroup bf16* h_tg,
    float4 z_s,
    float4 z_o,
    bf16x4 w0a, bf16x4 w0b,
    bf16x4 w1a, bf16x4 w1b,
    bf16x4 w2a, bf16x4 w2b,
    bf16x4 w3a, bf16x4 w3b,
    device bf16* next_ln,
    device bf16* msa_row_bias,
    constant PtEpilogueParams& p,
    int m0,
    int phase_row_off,
    uint sg,
    uint lane) {
  const ulong M_nn = ulong(p.M_nn);
  const ulong M_tot = ulong(p.M_tot);
  const uint col = lane * 4u;
  const ulong m_start = ulong(m0 + phase_row_off + int(sg) * 8);
  if (!align_m && m_start >= M_tot) return;

  ulong t = 0ul;
  ulong row = m_start;
  if (write_proj8) {
    if (p.T > 1) {
      t = m_start / M_nn;
      row = m_start - t * M_nn;
    }
  }

  for (int k = 0; k < 8; ++k) {
    const int r_local = int(sg) * 8 + k;
    const ulong m_global = m_start + ulong(k);
    if (!align_m && m_global >= M_tot) break;

    const float4 pv = bf4_to_f4(*(const threadgroup bf16x4*)(h_tg + r_local * 128 + col));
    const float sum = (pv[0] + pv[1]) + (pv[2] + pv[3]);
    const float mean = simd_sum(sum) * (1.0f / 128.0f);
    const float4 d = pv - mean;
    const float sq = (d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3]);
    const float rstd = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
    const float4 zv = round_bf4((d * rstd) * z_s + z_o);

    if (emit_next_ln) {
      *(device bf16x4*)(next_ln + m_global * 128ul + col) = f4_to_bf4(zv);
    }
    if (write_proj8) {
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
        const float val = (lane < 4u) ? acc_lo[lane] : acc_hi[lane - 4u];
        // Scalar bf16 store supports arbitrary odd N (e.g. N=179).
        msa_row_bias[(t * 8ul + ulong(lane)) * M_nn + row] = bf16(val);
      }
      if (p.T > 1) {
        ++row;
        if (row == M_nn) {
          row = 0ul;
          ++t;
        }
      } else {
        ++row;
      }
    }
  }
}

template <bool align_m, bool emit_next_ln, bool write_proj8>
inline void m7_pt_addres_epilogue_impl(
    const device bf16* x,
    const device bf16* bf16_slab,
    const device float* f32_slab,
    const device bf16* residual,
    device bf16* pair_out,
    device bf16* next_ln,
    device bf16* msa_row_bias,
    constant PtEpilogueParams& p,
    threadgroup bf16* h_tg,
    uint tg_id,
    uint sg,
    uint lane) {
  const int M_tot = p.M_tot;
  const int H = p.H;
  const int m0 = int(tg_id) * 32;
  if (m0 >= M_tot) return;

  const device bf16* w1 = bf16_slab + p.off_w1;
  const device bf16* b1 = bf16_slab + p.off_b1;
  const device bf16* w2 = bf16_slab + p.off_w2;
  const device bf16* b2 = bf16_slab + p.off_b2;

  const short2 sc = pt_nax_coord(ushort(lane));
  const int h_c = int(sg) * 32;
  const int c_base = int(sg) * 64;

  frag_f32 y00 = frag_f32(0.0f), y01 = frag_f32(0.0f);
  frag_f32 y10 = frag_f32(0.0f), y11 = frag_f32(0.0f);
  frag_f32 y02 = frag_f32(0.0f), y03 = frag_f32(0.0f);
  frag_f32 y12 = frag_f32(0.0f), y13 = frag_f32(0.0f);

  const device bf16* x_row = align_m ? (x + ulong(m0) * 128ul) : x;
  for (int h0 = 0; h0 < H; h0 += 64) {
    frag_f32 h00 = frag_f32(0.0f), h01 = frag_f32(0.0f);
    frag_f32 h10 = frag_f32(0.0f), h11 = frag_f32(0.0f);
    #pragma unroll
    for (int kk = 0; kk < 128; kk += 16) {
      frag_bf16 a0, a1, wb0, wb1;
      if (align_m) {
        pt_load_frag_vec(a0, x_row, 0, kk, 128, sc);
        pt_load_frag_vec(a1, x_row, 16, kk, 128, sc);
      } else {
        pt_load_frag_rows(a0, x, m0, kk, M_tot, 128, sc);
        pt_load_frag_rows(a1, x, m0 + 16, kk, M_tot, 128, sc);
      }
      pt_load_frag_vec(wb0, w1, kk, h0 + h_c, H, sc);
      pt_load_frag_vec(wb1, w1, kk, h0 + h_c + 16, H, sc);
      pt_nax_mma_16x32x16(h00, h01, a0, wb0, wb1);
      pt_nax_mma_16x32x16(h10, h11, a1, wb0, wb1);
    }
    const float4 bv0 = bf4_to_f4(*(const device bf16x4*)(b1 + h0 + h_c + sc.x));
    const float4 bv1 = bf4_to_f4(*(const device bf16x4*)(b1 + h0 + h_c + 16 + sc.x));
    for (int pair_i = 0; pair_i < 2; ++pair_i) {
      const frag_f32 f0 = (pair_i == 0) ? h00 : h10;
      const frag_f32 f1 = (pair_i == 0) ? h01 : h11;
      const int lr0 = pair_i * 16 + int(sc.y);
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
        if (m0 + lr0 >= M_tot) { v00 = float4(0.0f); v01 = float4(0.0f); }
        if (m0 + lr1 >= M_tot) { v10 = float4(0.0f); v11 = float4(0.0f); }
      }
      *(threadgroup bf16x4*)(h_tg + lr0 * 64 + h_c + sc.x) = f4_to_bf4(v00);
      *(threadgroup bf16x4*)(h_tg + lr0 * 64 + h_c + 16 + sc.x) = f4_to_bf4(v01);
      *(threadgroup bf16x4*)(h_tg + lr1 * 64 + h_c + sc.x) = f4_to_bf4(v10);
      *(threadgroup bf16x4*)(h_tg + lr1 * 64 + h_c + 16 + sc.x) = f4_to_bf4(v11);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int kk = 0; kk < 64; kk += 16) {
      frag_bf16 ha0, ha1, wb0, wb1, wb2, wb3;
      pt_load_frag_tg(ha0, h_tg, 0, kk, 64, sc);
      pt_load_frag_tg(ha1, h_tg, 16, kk, 64, sc);
      pt_load_frag_vec(wb0, w2, h0 + kk, c_base, 128, sc);
      pt_load_frag_vec(wb1, w2, h0 + kk, c_base + 16, 128, sc);
      pt_nax_mma_16x32x16(y00, y01, ha0, wb0, wb1);
      pt_nax_mma_16x32x16(y10, y11, ha1, wb0, wb1);
      pt_load_frag_vec(wb2, w2, h0 + kk, c_base + 32, 128, sc);
      pt_load_frag_vec(wb3, w2, h0 + kk, c_base + 48, 128, sc);
      pt_nax_mma_16x32x16(y02, y03, ha0, wb2, wb3);
      pt_nax_mma_16x32x16(y12, y13, ha1, wb2, wb3);
    }
    if (h0 + 64 < H) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const bool need_epilogue = emit_next_ln || write_proj8;
  if (!need_epilogue) {
    store_res_pair16<align_m, false>(y00, y01, b2, residual, pair_out, h_tg, m0, 0, M_tot, c_base, 0, sc);
    store_res_pair16<align_m, false>(y02, y03, b2, residual, pair_out, h_tg, m0, 0, M_tot, c_base, 32, sc);
    store_res_pair16<align_m, false>(y10, y11, b2, residual, pair_out, h_tg, m0, 16, M_tot, c_base, 0, sc);
    store_res_pair16<align_m, false>(y12, y13, b2, residual, pair_out, h_tg, m0, 16, M_tot, c_base, 32, sc);
    return;
  }

  // Wait for both SGs to finish reading h_tg from the final h0 tile.
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Hoist next-block LN scale/offset and feat_2d_w out of the hot h0 loop.
  const uint col = uint(lane) * 4u;
  const float4 z_s = *(const device float4*)(f32_slab + p.off_next_zln_s + col);
  const float4 z_o = *(const device float4*)(f32_slab + p.off_next_zln_o + col);
  bf16x4 w0a = bf16x4(bf16(0.0f)), w0b = bf16x4(bf16(0.0f));
  bf16x4 w1a = bf16x4(bf16(0.0f)), w1b = bf16x4(bf16(0.0f));
  bf16x4 w2a = bf16x4(bf16(0.0f)), w2b = bf16x4(bf16(0.0f));
  bf16x4 w3a = bf16x4(bf16(0.0f)), w3b = bf16x4(bf16(0.0f));
  if (write_proj8) {
    const device bf16* wp = bf16_slab + p.off_next_w2d + ulong(col) * 8ul;
    w0a = *(const device bf16x4*)(wp + 0);
    w0b = *(const device bf16x4*)(wp + 4);
    w1a = *(const device bf16x4*)(wp + 8);
    w1b = *(const device bf16x4*)(wp + 12);
    w2a = *(const device bf16x4*)(wp + 16);
    w2b = *(const device bf16x4*)(wp + 20);
    w3a = *(const device bf16x4*)(wp + 24);
    w3b = *(const device bf16x4*)(wp + 28);
  }

  // Phase 0: rows [0..15] -> pair_out DRAM + h_tg[16, 128] -> LN (+ proj8).
  store_res_pair16<align_m, true>(y00, y01, b2, residual, pair_out, h_tg, m0, 0, M_tot, c_base, 0, sc);
  store_res_pair16<align_m, true>(y02, y03, b2, residual, pair_out, h_tg, m0, 0, M_tot, c_base, 32, sc);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  run_ln_proj8_phase16<align_m, emit_next_ln, write_proj8>(
      h_tg, z_s, z_o, w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b,
      next_ln, msa_row_bias, p, m0, 0, sg, uint(lane));

  if (!align_m && m0 + 16 >= M_tot) return;

  // Phase 1: rows [16..31] -> pair_out DRAM + h_tg[16, 128] -> LN (+ proj8).
  threadgroup_barrier(mem_flags::mem_threadgroup);
  store_res_pair16<align_m, true>(y10, y11, b2, residual, pair_out, h_tg, m0, 16, M_tot, c_base, 0, sc);
  store_res_pair16<align_m, true>(y12, y13, b2, residual, pair_out, h_tg, m0, 16, M_tot, c_base, 32, sc);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  run_ln_proj8_phase16<align_m, emit_next_ln, write_proj8>(
      h_tg, z_s, z_o, w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b,
      next_ln, msa_row_bias, p, m0, 16, sg, uint(lane));
}

#define DEFINE_M7_PT_KERNEL(NAME, ALIGN_M, EMIT_LN, WRITE_P8)                  \
  kernel void NAME(                                                            \
      const device bf16* x [[buffer(0)]],                                      \
      const device bf16* bf16_slab [[buffer(1)]],                              \
      const device float* f32_slab [[buffer(2)]],                              \
      const device bf16* residual [[buffer(3)]],                               \
      device bf16* pair_out [[buffer(4)]],                                     \
      device bf16* next_ln [[buffer(5)]],                                      \
      device bf16* msa_row_bias [[buffer(6)]],                                 \
      constant PtEpilogueParams& p [[buffer(7)]],                              \
      uint tg_id [[threadgroup_position_in_grid]],                             \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint lane [[thread_index_in_simdgroup]]) {                             \
    threadgroup bf16 h_tg[2048];                                               \
    m7_pt_addres_epilogue_impl<ALIGN_M, EMIT_LN, WRITE_P8>(                    \
        x, bf16_slab, f32_slab, residual, pair_out, next_ln, msa_row_bias,     \
        p, h_tg, tg_id, sg, lane);                                             \
  }

DEFINE_M7_PT_KERNEL(m7_pt_c128_000, false, false, false)
DEFINE_M7_PT_KERNEL(m7_pt_c128_100, true,  false, false)
DEFINE_M7_PT_KERNEL(m7_pt_c128_010, false, true,  false)
DEFINE_M7_PT_KERNEL(m7_pt_c128_110, true,  true,  false)
DEFINE_M7_PT_KERNEL(m7_pt_c128_001, false, false, true)
DEFINE_M7_PT_KERNEL(m7_pt_c128_101, true,  false, true)
DEFINE_M7_PT_KERNEL(m7_pt_c128_011, false, true,  true)
DEFINE_M7_PT_KERNEL(m7_pt_c128_111, true,  true,  true)

#undef DEFINE_M7_PT_KERNEL
)MSL";

// Wave M10-4 V4: Static tensor_inline Metal 4 MPP PairTransition + residual +
// Haiku LN + proj8 epilogue (C=128, BH=128, 4-SG, 16 KiB double-buffered h_tg).
// - 100% lossless BF16 x BF16 -> FP32 (relaxed_precision = false everywhere)
// - Zero volatile int compiler_barrier, zero is_valid_element scalar loops
// - Zero barrier between GEMM loop and h_prev staging (uses the idle double buffer)
// - Exact simd_sum order matching evo_trunk_fwd.cc::trunk_pair_ln_proj8
const std::string kM7PtV4MslSrc = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

using bf16 = bfloat;
using bf16x4 = vec<bf16, 4>;

inline bf16x4 m10_f4_to_bf4(float4 v) {
  return bf16x4(bf16(v[0]), bf16(v[1]), bf16(v[2]), bf16(v[3]));
}
inline float4 m10_bf4_to_f4(bf16x4 v) {
  return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}
inline float4 m10_round_bf4(float4 v) {
  return m10_bf4_to_f4(m10_f4_to_bf4(v));
}
inline bf16x4 m10_ld_bf4(const device bf16* p, bool aligned) {
  return aligned ? *(const device bf16x4*)p : bf16x4(p[0], p[1], p[2], p[3]);
}
inline void m10_st_bf4(device bf16* p, bf16x4 v, bool aligned) {
  if (aligned) {
    *(device bf16x4*)p = v;
  } else {
    p[0] = v[0]; p[1] = v[1]; p[2] = v[2]; p[3] = v[3];
  }
}
inline float4 m10_relu4(float4 v) {
  return select(v, float4(0.0f), v <= 0.0f);
}
inline short2 m10_ct32_coord(uint lane) {
  const ushort qid = ushort(lane) >> 2;
  const short sy = short((qid & 4) | ((lane >> 1) & 3));
  const short sx = short(((qid & 2) | (lane & 1)) * 4);
  return short2(sx, sy);
}

struct PtEpilogueParams {
  int32_t M_tot;
  int32_t M_nn;
  int32_t T;
  int32_t H;
  float eps;
  int32_t _pad;
  uint64_t off_w1;
  uint64_t off_b1;
  uint64_t off_w2;
  uint64_t off_b2;
  uint64_t off_next_zln_s;
  uint64_t off_next_zln_o;
  uint64_t off_next_w2d;
};

template <bool ALIGN_M, bool EMIT_LN, bool WRITE_P8>
inline void m7_pt_v4_c128_impl(
    const device bf16* x,
    const device bf16* bf16_slab,
    const device float* f32_slab,
    const device bf16* residual,
    device bf16* pair_out,
    device bf16* next_ln,
    device bf16* msa_row_bias,
    constant PtEpilogueParams& p,
    threadgroup bf16* h_tg,
    uint tg_id,
    uint sg,
    uint lane) {
  constexpr int C = 128;
  constexpr int BH = 128;
  constexpr int CN_SG = 32;
  const int M_tot = p.M_tot;
  const int H = p.H;
  const int m0 = int(tg_id) * 32;
  if (m0 >= M_tot) return;

  const device bf16* w1 = bf16_slab + p.off_w1;
  const device bf16* b1 = bf16_slab + p.off_b1;
  const device bf16* w2 = bf16_slab + p.off_w2;
  const device bf16* b2 = bf16_slab + p.off_b2;

  const short2 sc = m10_ct32_coord(lane);
  const int sx = int(sc.x), sy = int(sc.y);
  const int h_c = int(sg) * 32;
  const int c_c = int(sg) * CN_SG;

  auto tX = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(x + ulong(m0) * ulong(C)),
      dextents<int32_t, 2>(C, ALIGN_M ? 32 : (M_tot - m0)),
      array<int32_t, 2>{1, C});
  auto tW1 = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w1), dextents<int32_t, 2>(H, C),
      array<int32_t, 2>{1, H});
  auto tW2 = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w2), dextents<int32_t, 2>(C, H),
      array<int32_t, 2>{1, C});

  constexpr auto d1_mul = matmul2d_descriptor(
      32, 32, 128, false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d2_mul = matmul2d_descriptor(
      32, 32, 128, false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d2_mac = matmul2d_descriptor(
      32, 32, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d1_mul, execution_simdgroup> op1_mul;
  matmul2d<d2_mul, execution_simdgroup> op2_mul;
  matmul2d<d2_mac, execution_simdgroup> op2_mac;

  auto tH0 = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      h_tg, dextents<int32_t, 2>(BH, 32), array<int32_t, 2>{1, BH});
  auto sH_init = tH0.template slice<BH, 32>(0, 0);
  auto sW2_init = tW2.template slice<CN_SG, BH>(c_c, 0);
  auto y_acc = op2_mul.template get_destination_cooperative_tensor<decltype(sH_init), decltype(sW2_init), float>();

  const bool al_b1 = ((ulong(b1) & 7ul) == 0ul);
  int buf_id = 0;
  for (int h0 = 0; h0 < H; h0 += BH) {
    threadgroup bf16* h_cur = h_tg + buf_id * (32 * BH);
    buf_id ^= 1;
    auto sB = tW1.template slice<32, 128>(h0 + h_c, 0);
    if constexpr (ALIGN_M) {
      auto sA = tX.template slice<128, 32>(0, 0);
      auto h_acc = op1_mul.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
      op1_mul.run(sA, sB, h_acc);
      const bf16x4 bv0 = m10_ld_bf4(b1 + h0 + h_c + sx, al_b1);
      const bf16x4 bv1 = m10_ld_bf4(b1 + h0 + h_c + sx + 16, al_b1);
      auto st4 = [&](ushort base, int r_off, int c_off, bf16x4 bv) {
        const int lr = sy + r_off;
        float4 v(h_acc[base + 0] + float(bv[0]), h_acc[base + 1] + float(bv[1]),
                 h_acc[base + 2] + float(bv[2]), h_acc[base + 3] + float(bv[3]));
        *(threadgroup bf16x4*)(h_cur + lr * BH + h_c + c_off) = m10_f4_to_bf4(m10_relu4(v));
      };
      st4(0, 0, sx, bv0); st4(8, 0, sx + 16, bv1);
      st4(4, 8, sx, bv0); st4(12, 8, sx + 16, bv1);
      st4(16, 16, sx, bv0); st4(24, 16, sx + 16, bv1);
      st4(20, 24, sx, bv0); st4(28, 24, sx + 16, bv1);
    } else {
      auto sAd = tX.slice(0, 0);
      auto h_acc = op1_mul.template get_destination_cooperative_tensor<decltype(sAd), decltype(sB), float>();
      op1_mul.run(sAd, sB, h_acc);
      const bf16x4 bv0 = m10_ld_bf4(b1 + h0 + h_c + sx, al_b1);
      const bf16x4 bv1 = m10_ld_bf4(b1 + h0 + h_c + sx + 16, al_b1);
      auto st4 = [&](ushort base, int r_off, int c_off, bf16x4 bv) {
        const int lr = sy + r_off;
        if (m0 + lr >= M_tot) {
          *(threadgroup bf16x4*)(h_cur + lr * BH + h_c + c_off) = bf16x4(bf16(0.0f));
          return;
        }
        float4 v(h_acc[base + 0] + float(bv[0]), h_acc[base + 1] + float(bv[1]),
                 h_acc[base + 2] + float(bv[2]), h_acc[base + 3] + float(bv[3]));
        *(threadgroup bf16x4*)(h_cur + lr * BH + h_c + c_off) = m10_f4_to_bf4(m10_relu4(v));
      };
      st4(0, 0, sx, bv0); st4(8, 0, sx + 16, bv1);
      st4(4, 8, sx, bv0); st4(12, 8, sx + 16, bv1);
      st4(16, 16, sx, bv0); st4(24, 16, sx + 16, bv1);
      st4(20, 24, sx, bv0); st4(28, 24, sx + 16, bv1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tH = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
        h_cur, dextents<int32_t, 2>(BH, 32), array<int32_t, 2>{1, BH});
    auto sH = tH.template slice<BH, 32>(0, 0);
    auto sW = tW2.template slice<CN_SG, BH>(c_c, h0);
    if (h0 == 0) { op2_mul.run(sH, sW, y_acc); }
    else { op2_mac.run(sH, sW, y_acc); }
  }

  // `buf_id` points to the idle double buffer (guaranteed unread since before
  // the final iteration's threadgroup_barrier), so staging all 32x128 pair_out
  // rows into h_prev needs ZERO barrier before the writes.
  threadgroup bf16* h_prev = h_tg + buf_id * (32 * BH);
  const bool al_b2 = ((ulong(b2) & 7ul) == 0ul);
  const bool al_res = ((ulong(residual) & 7ul) == 0ul);
  const bool al_out = ((ulong(pair_out) & 7ul) == 0ul);
  const bf16x4 b2v0 = m10_ld_bf4(b2 + c_c + sx, al_b2);
  const bf16x4 b2v1 = m10_ld_bf4(b2 + c_c + sx + 16, al_b2);
  auto ys = [&](ushort base, int r_off, int c_off, bf16x4 bv) {
    const int lr = sy + r_off;
    const int row = m0 + lr;
    if (!ALIGN_M && row >= M_tot) return;
    const ulong off = ulong(row) * 128ul + ulong(c_c + c_off);
    float4 v(y_acc[base + 0] + float(bv[0]), y_acc[base + 1] + float(bv[1]),
             y_acc[base + 2] + float(bv[2]), y_acc[base + 3] + float(bv[3]));
    v += m10_bf4_to_f4(m10_ld_bf4(residual + off, al_res));
    const bf16x4 q = m10_f4_to_bf4(v);
    m10_st_bf4(pair_out + off, q, al_out);
    if constexpr (EMIT_LN || WRITE_P8) {
      *(threadgroup bf16x4*)(h_prev + lr * 128 + c_c + c_off) = q;
    }
  };
  ys(0, 0, sx, b2v0); ys(8, 0, sx + 16, b2v1);
  ys(4, 8, sx, b2v0); ys(12, 8, sx + 16, b2v1);
  ys(16, 16, sx, b2v0); ys(24, 16, sx + 16, b2v1);
  ys(20, 24, sx, b2v0); ys(28, 24, sx + 16, b2v1);

  if constexpr (!EMIT_LN && !WRITE_P8) return;

  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint col = lane * 4u;
  const float4 z_s = *(const device float4*)(f32_slab + p.off_next_zln_s + col);
  const float4 z_o = *(const device float4*)(f32_slab + p.off_next_zln_o + col);
  const bool al_ln = ((ulong(next_ln) & 7ul) == 0ul);
  float4 fw0a = float4(0.0f), fw0b = fw0a, fw1a = fw0a, fw1b = fw0a;
  float4 fw2a = fw0a, fw2b = fw0a, fw3a = fw0a, fw3b = fw0a;
  if constexpr (WRITE_P8) {
    const device bf16* wp = bf16_slab + p.off_next_w2d + ulong(col) * 8ul;
    const bool al_w2d = ((ulong(bf16_slab + p.off_next_w2d) & 7ul) == 0ul);
    fw0a = m10_bf4_to_f4(m10_ld_bf4(wp + 0, al_w2d));
    fw0b = m10_bf4_to_f4(m10_ld_bf4(wp + 4, al_w2d));
    fw1a = m10_bf4_to_f4(m10_ld_bf4(wp + 8, al_w2d));
    fw1b = m10_bf4_to_f4(m10_ld_bf4(wp + 12, al_w2d));
    fw2a = m10_bf4_to_f4(m10_ld_bf4(wp + 16, al_w2d));
    fw2b = m10_bf4_to_f4(m10_ld_bf4(wp + 20, al_w2d));
    fw3a = m10_bf4_to_f4(m10_ld_bf4(wp + 24, al_w2d));
    fw3b = m10_bf4_to_f4(m10_ld_bf4(wp + 28, al_w2d));
  }

  const ulong M_nn = ulong(p.M_nn);
  const ulong M_tot_u = ulong(M_tot);
  const ulong m_start = ulong(m0 + int(sg) * 8);
  if (!ALIGN_M && m_start >= M_tot_u) return;

  ulong t = 0ul;
  ulong row = m_start;
  if constexpr (WRITE_P8) {
    if (p.T > 1) {
      t = m_start / M_nn;
      row = m_start - t * M_nn;
    }
  }

  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int r_local = int(sg) * 8 + k;
    const ulong m_global = m_start + ulong(k);
    if (!ALIGN_M && m_global >= M_tot_u) break;

    const float4 pv = m10_bf4_to_f4(*(const threadgroup bf16x4*)(h_prev + r_local * 128 + col));
    const float sum = (pv[0] + pv[1]) + (pv[2] + pv[3]);
    const float mean = simd_sum(sum) * (1.0f / 128.0f);
    const float4 d = pv - mean;
    const float sq = (d[0] * d[0] + d[1] * d[1]) + (d[2] * d[2] + d[3] * d[3]);
    const float rstd = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + p.eps);
    const float4 zv = m10_round_bf4((d * rstd) * z_s + z_o);

    if constexpr (EMIT_LN) {
      m10_st_bf4(next_ln + m_global * 128ul + col, m10_f4_to_bf4(zv), al_ln);
    }
    if constexpr (WRITE_P8) {
      float4 acc_lo = zv[0] * fw0a + zv[1] * fw1a + zv[2] * fw2a + zv[3] * fw3a;
      float4 acc_hi = zv[0] * fw0b + zv[1] * fw1b + zv[2] * fw2b + zv[3] * fw3b;
      acc_lo[0] = simd_sum(acc_lo[0]);
      acc_lo[1] = simd_sum(acc_lo[1]);
      acc_lo[2] = simd_sum(acc_lo[2]);
      acc_lo[3] = simd_sum(acc_lo[3]);
      acc_hi[0] = simd_sum(acc_hi[0]);
      acc_hi[1] = simd_sum(acc_hi[1]);
      acc_hi[2] = simd_sum(acc_hi[2]);
      acc_hi[3] = simd_sum(acc_hi[3]);
      if (lane < 8u) {
        const float val = (lane < 4u) ? acc_lo[lane] : acc_hi[lane - 4u];
        msa_row_bias[(t * 8ul + ulong(lane)) * M_nn + row] = bf16(val);
      }
      if (p.T > 1) {
        ++row;
        if (row == M_nn) { row = 0ul; ++t; }
      } else {
        ++row;
      }
    }
  }
}

#define DEFINE_M7_PT_V4_KERNEL(NAME, ALIGN_M, EMIT_LN, WRITE_P8)               \
  kernel void NAME(                                                            \
      const device bf16* x [[buffer(0)]],                                      \
      const device bf16* bf16_slab [[buffer(1)]],                              \
      const device float* f32_slab [[buffer(2)]],                              \
      const device bf16* residual [[buffer(3)]],                               \
      device bf16* pair_out [[buffer(4)]],                                     \
      device bf16* next_ln [[buffer(5)]],                                      \
      device bf16* msa_row_bias [[buffer(6)]],                                 \
      constant PtEpilogueParams& p [[buffer(7)]],                              \
      uint tg_id [[threadgroup_position_in_grid]],                             \
      uint sg [[simdgroup_index_in_threadgroup]],                              \
      uint lane [[thread_index_in_simdgroup]]) {                             \
    threadgroup bf16 h_tg[2 * 32 * 128];                                       \
    m7_pt_v4_c128_impl<ALIGN_M, EMIT_LN, WRITE_P8>(                            \
        x, bf16_slab, f32_slab, residual, pair_out, next_ln, msa_row_bias,     \
        p, h_tg, tg_id, sg, lane);                                             \
  }

DEFINE_M7_PT_V4_KERNEL(m7_pt_v4_c128_000, false, false, false)
DEFINE_M7_PT_V4_KERNEL(m7_pt_v4_c128_100, true,  false, false)
DEFINE_M7_PT_V4_KERNEL(m7_pt_v4_c128_010, false, true,  false)
DEFINE_M7_PT_V4_KERNEL(m7_pt_v4_c128_110, true,  true,  false)
DEFINE_M7_PT_V4_KERNEL(m7_pt_v4_c128_001, false, false, true)
DEFINE_M7_PT_V4_KERNEL(m7_pt_v4_c128_101, true,  false, true)
DEFINE_M7_PT_V4_KERNEL(m7_pt_v4_c128_011, false, true,  true)
DEFINE_M7_PT_V4_KERNEL(m7_pt_v4_c128_111, true,  true,  true)

#undef DEFINE_M7_PT_V4_KERNEL
)MSL";

inline mx::array EnsureEncoderAlignedLocal(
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
    auto* copy_pso = GetOrCompileKernel(s, "m7_pt_epilogue_v2",
                                        kM7PtEpilogueMslSrc, "m7_copy_bytes");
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

class PairTransAddResLnProj8C128Primitive : public ZeroCopyPrimitive {
 public:
  PairTransAddResLnProj8C128Primitive(mx::Stream s,
                                      PtEpilogueParams p,
                                      bool emit_next_ln,
                                      bool write_proj8)
      : ZeroCopyPrimitive(s),
        p_(p),
        emit_next_ln_(emit_next_ln),
        write_proj8_(write_proj8) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    mx::array a0 = EnsureEncoderAlignedLocal(enc, stream(), inputs[0], 8, temps);
    mx::array a1 = EnsureEncoderAlignedLocal(enc, stream(), inputs[1], 8, temps);
    mx::array a2 = EnsureEncoderAlignedLocal(enc, stream(), inputs[2], 16, temps);
    mx::array a3 = EnsureEncoderAlignedLocal(enc, stream(), inputs[3], 8, temps);

    const bool align_m = ((p_.M_tot & 31) == 0);
    const bool use_v4 = UseM10PostOpsV4() && (p_.H >= 128) && ((p_.H & 127) == 0);
    const char* kname =
        use_v4
            ? (align_m ? (emit_next_ln_
                              ? (write_proj8_ ? "m7_pt_v4_c128_111" : "m7_pt_v4_c128_110")
                              : (write_proj8_ ? "m7_pt_v4_c128_101" : "m7_pt_v4_c128_100"))
                       : (emit_next_ln_
                              ? (write_proj8_ ? "m7_pt_v4_c128_011" : "m7_pt_v4_c128_010")
                              : (write_proj8_ ? "m7_pt_v4_c128_001" : "m7_pt_v4_c128_000")))
            : (align_m ? (emit_next_ln_
                              ? (write_proj8_ ? "m7_pt_c128_111" : "m7_pt_c128_110")
                              : (write_proj8_ ? "m7_pt_c128_101" : "m7_pt_c128_100"))
                       : (emit_next_ln_
                              ? (write_proj8_ ? "m7_pt_c128_011" : "m7_pt_c128_010")
                              : (write_proj8_ ? "m7_pt_c128_001" : "m7_pt_c128_000")));

    auto* pso = use_v4
                    ? GetOrCompileKernel(stream(), "m7_pt_epilogue_v4",
                                         kM7PtV4MslSrc, kname)
                    : GetOrCompileKernel(stream(), "m7_pt_epilogue_v2",
                                         kM7PtEpilogueMslSrc, kname);
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_input_array(a2, 2);
    enc.set_input_array(a3, 3);
    enc.set_output_array(outputs[0], 4);

    if (emit_next_ln_) {
      enc.set_output_array(outputs[1], 5);
    } else {
      // Metal §5.2: never alias distinct writable buffer slots.
      mx::array dummy_ln = ZeroCopyPrimitive::AllocTemp({8}, mx::bfloat16);
      enc.set_output_array(dummy_ln, 5);
      temps.push_back(std::move(dummy_ln));
    }
    if (write_proj8_) {
      enc.set_output_array(outputs[2], 6);
    } else {
      mx::array dummy_p8 = ZeroCopyPrimitive::AllocTemp({8}, mx::bfloat16);
      enc.set_output_array(dummy_p8, 6);
      temps.push_back(std::move(dummy_p8));
    }
    SetBytes(enc, &p_, sizeof(p_), 7);
    const unsigned long tiles_m =
        static_cast<unsigned long>((p_.M_tot + 31) / 32);
    DispatchThreadgroups(enc, tiles_m, 1, 1, use_v4 ? 128 : 64, 1, 1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override {
    return "M7PairTransAddResLnProj8C128";
  }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const PairTransAddResLnProj8C128Primitive*>(&other);
    return o && emit_next_ln_ == o->emit_next_ln_ &&
           write_proj8_ == o->write_proj8_ &&
           std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  PtEpilogueParams p_;
  bool emit_next_ln_;
  bool write_proj8_;
};

inline mx::array Slice1D(const mx::array& slab, int64_t off, int64_t count,
                         mx::Shape shape) {
  return mx::reshape(
      mx::slice(slab, {static_cast<mx::ShapeElem>(off)},
                {static_cast<mx::ShapeElem>(off + count)}),
      std::move(shape));
}

inline mx::array MaterializeZeroOffset(const mx::array& a) {
  // mx::contiguous can preserve a non-zero slice offset (and lazy slices report
  // offset() == 0 before eval); select(true, c, c) mirrors dtypes.cc:fresh_copy
  // to materialize an offset-0 aligned buffer (8B BF16 / 16B FP32) safely.
  mx::array c = mx::contiguous(a);
  return mx::where(mx::array(true), c, c);
}

std::vector<mx::array> RunPortableFallback(
    bool batched,
    int T,
    int N,
    const mx::array& pt_ln,
    const mx::array& bf16_slab,
    const mx::array& f32_slab,
    const mx::array& pair_in,
    int64_t b_bf16,
    int64_t b_f32,
    int64_t next_b_bf16,
    int64_t next_b_f32,
    bool emit_next_ln,
    bool write_proj8,
    float eps) {
  (void)b_f32;
  const int64_t cz = kEvoTrunkCz;
  const int64_t hpt = kEvoTrunkHpt;
  const int64_t hmsa = kEvoTrunkHmsa;
  const int M_nn = N * N;
  const int M_tot = T * M_nn;
  const mx::Shape ps = PairShape(batched, T, N);

  mx::array pt_ln_a = MaterializeZeroOffset(mx::reshape(pt_ln, ps));
  mx::array pair_in_a = MaterializeZeroOffset(mx::reshape(pair_in, ps));
  if (pair_in_a.dtype() != pt_ln_a.dtype()) {
    pair_in_a = mx::astype(pair_in_a, pt_ln_a.dtype());
  }
  mx::array w1 = MaterializeZeroOffset(
      Slice1D(bf16_slab, b_bf16 + kEvoBf16Off.pair_trans_w1,
              cz * hpt, {static_cast<int>(cz), static_cast<int>(hpt)}));
  mx::array b1 = MaterializeZeroOffset(
      Slice1D(bf16_slab, b_bf16 + kEvoBf16Off.pair_trans_b1,
              hpt, {static_cast<int>(hpt)}));
  mx::array w2 = MaterializeZeroOffset(
      Slice1D(bf16_slab, b_bf16 + kEvoBf16Off.pair_trans_w2,
              hpt * cz, {static_cast<int>(hpt), static_cast<int>(cz)}));
  mx::array b2 = MaterializeZeroOffset(
      Slice1D(bf16_slab, b_bf16 + kEvoBf16Off.pair_trans_b2,
              cz, {static_cast<int>(cz)}));
  // Single BF16 rounding after external residual add (matches evo_trunk_fwd.cc:1135-1138).
  mx::array pair_out = PairTransitionAddResForward(
      {pt_ln_a, w1, b1, w2, b2, pair_in_a}, /*need_mask=*/false)[0];
  if (pair_out.dtype() != mx::bfloat16) {
    pair_out = mx::astype(pair_out, mx::bfloat16);
  }
  pair_out = mx::reshape(pair_out, ps);

  if (!emit_next_ln && !write_proj8) {
    return {pair_out};
  }

  mx::array z_s = MaterializeZeroOffset(
      Slice1D(f32_slab, next_b_f32 + kEvoF32Off.msa_row_zln_s, cz,
              {static_cast<int>(cz)}));
  mx::array z_o = MaterializeZeroOffset(
      Slice1D(f32_slab, next_b_f32 + kEvoF32Off.msa_row_zln_o, cz,
              {static_cast<int>(cz)}));
  mx::array eps_arr = mx::reshape(mx::array(eps, mx::float32), {1});
  mx::array next_ln = HaikuLayerNormForward(
      {mx::reshape(pair_out, {M_tot, static_cast<int>(cz)}), z_s, z_o, eps_arr})[0];
  if (next_ln.dtype() != mx::bfloat16) {
    next_ln = mx::astype(next_ln, mx::bfloat16);
  }
  if (!write_proj8) {
    return {pair_out, mx::reshape(next_ln, ps)};
  }

  mx::array w2d = MaterializeZeroOffset(
      Slice1D(bf16_slab, next_b_bf16 + kEvoBf16Off.msa_row_feat_2d_w,
              cz * hmsa, {static_cast<int>(cz), static_cast<int>(hmsa)}));
  mx::array p8_flat = mx::matmul(next_ln, w2d);  // [T*M_nn, 8] bf16
  mx::array p8 = mx::reshape(p8_flat, {T, M_nn, static_cast<int>(hmsa)});
  p8 = mx::reshape(mx::swapaxes(p8, 1, 2), BiasShape(batched, T, static_cast<int>(hmsa), N));
  mx::array out_ln = emit_next_ln ? mx::reshape(next_ln, ps)
                                  : mx::zeros({0}, mx::bfloat16);
  return {pair_out, out_ln, p8};
}

}  // namespace

bool M7MonomerEpilogueAvailable() { return Metal4NaxAvailable(); }

std::vector<mx::array> RunPairTransAddResLnProj8C128(
    bool batched,
    int T,
    int N,
    const mx::array& pt_ln,
    const mx::array& bf16_slab,
    const mx::array& f32_slab,
    const mx::array& pair_in,
    int64_t b_bf16,
    int64_t b_f32,
    int64_t next_b_bf16,
    int64_t next_b_f32,
    bool emit_next_ln,
    bool write_proj8,
    float eps) {
  if (T <= 0 || N <= 0) {
    const mx::Shape ps = PairShape(batched, std::max(T, 0), std::max(N, 0));
    mx::array empty_p = mx::zeros(ps, mx::bfloat16);
    if (!emit_next_ln && !write_proj8) return {empty_p};
    if (!write_proj8) return {empty_p, mx::zeros(ps, mx::bfloat16)};
    mx::array out_ln = emit_next_ln ? mx::zeros(ps, mx::bfloat16)
                                    : mx::zeros({0}, mx::bfloat16);
    return {empty_p, out_ln,
            mx::zeros(BiasShape(batched, std::max(T, 0),
                                static_cast<int>(kEvoTrunkHmsa), std::max(N, 0)),
                      mx::bfloat16)};
  }

  const int64_t M_nn64 = static_cast<int64_t>(N) * static_cast<int64_t>(N);
  const int64_t M_tot64 = static_cast<int64_t>(T) * M_nn64;
  if (M_tot64 > std::numeric_limits<int32_t>::max()) {
    throw std::invalid_argument(
        "RunPairTransAddResLnProj8C128: T*N*N exceeds int32");
  }
  const int64_t expected_elems = M_tot64 * kEvoTrunkCz;
  if (static_cast<int64_t>(pt_ln.size()) != expected_elems ||
      static_cast<int64_t>(pair_in.size()) != expected_elems) {
    throw std::invalid_argument(
        "RunPairTransAddResLnProj8C128: pt_ln/pair_in size mismatch for C=128");
  }

  mx::array bf16_flat = mx::contiguous(
      mx::reshape(bf16_slab, {static_cast<mx::ShapeElem>(bf16_slab.size())}));
  mx::array f32_flat = mx::contiguous(
      mx::reshape(f32_slab, {static_cast<mx::ShapeElem>(f32_slab.size())}));

  const int64_t min_bf16 =
      b_bf16 + kEvoBf16Off.pair_trans_b2 + kEvoTrunkCz;
  if (b_bf16 < 0 || static_cast<int64_t>(bf16_flat.size()) < min_bf16) {
    throw std::invalid_argument(
        "RunPairTransAddResLnProj8C128: bf16_slab too small for block b");
  }
  if (emit_next_ln || write_proj8) {
    const int64_t min_f32 =
        next_b_f32 + kEvoF32Off.msa_row_zln_o + kEvoTrunkCz;
    if (next_b_f32 < 0 || static_cast<int64_t>(f32_flat.size()) < min_f32) {
      throw std::invalid_argument(
          "RunPairTransAddResLnProj8C128: f32_slab too small for next block");
    }
  }
  if (write_proj8) {
    const int64_t min_next_bf16 =
        next_b_bf16 + kEvoBf16Off.msa_row_feat_2d_w +
        kEvoTrunkCz * kEvoTrunkHmsa;
    if (next_b_bf16 < 0 ||
        static_cast<int64_t>(bf16_flat.size()) < min_next_bf16) {
      throw std::invalid_argument(
          "RunPairTransAddResLnProj8C128: bf16_slab too small for next block");
    }
  }

  const bool can_fused =
      UseM7MonomerEpilogue() &&
      pt_ln.dtype() == mx::bfloat16 &&
      pair_in.dtype() == mx::bfloat16 &&
      bf16_flat.dtype() == mx::bfloat16 &&
      (!emit_next_ln && !write_proj8 ? true : f32_flat.dtype() == mx::float32) &&
      (kEvoTrunkHpt >= 64) && ((kEvoTrunkHpt & 63) == 0) &&
      (M_tot64 >= 16);

  if (!can_fused) {
    return RunPortableFallback(batched, T, N, pt_ln, bf16_flat, f32_flat,
                               pair_in, b_bf16, b_f32, next_b_bf16, next_b_f32,
                               emit_next_ln, write_proj8, eps);
  }

  const int32_t M_tot = static_cast<int32_t>(M_tot64);
  const int32_t M_nn = static_cast<int32_t>(M_nn64);
  PtEpilogueParams p{};
  p.M_tot = M_tot;
  p.M_nn = M_nn;
  p.T = T;
  p.H = static_cast<int32_t>(kEvoTrunkHpt);
  p.eps = eps;
  p.off_w1 = static_cast<uint64_t>(b_bf16 + kEvoBf16Off.pair_trans_w1);
  p.off_b1 = static_cast<uint64_t>(b_bf16 + kEvoBf16Off.pair_trans_b1);
  p.off_w2 = static_cast<uint64_t>(b_bf16 + kEvoBf16Off.pair_trans_w2);
  p.off_b2 = static_cast<uint64_t>(b_bf16 + kEvoBf16Off.pair_trans_b2);
  if (emit_next_ln || write_proj8) {
    p.off_next_zln_s =
        static_cast<uint64_t>(next_b_f32 + kEvoF32Off.msa_row_zln_s);
    p.off_next_zln_o =
        static_cast<uint64_t>(next_b_f32 + kEvoF32Off.msa_row_zln_o);
  }
  if (write_proj8) {
    p.off_next_w2d =
        static_cast<uint64_t>(next_b_bf16 + kEvoBf16Off.msa_row_feat_2d_w);
  }

  // Ensure a valid f32 buffer is bound even when !emit_next_ln && !write_proj8.
  mx::array f32_in = (emit_next_ln || write_proj8)
                         ? f32_flat
                         : mx::zeros({4}, mx::float32);
  mx::array pt_ln_2d = mx::reshape(mx::contiguous(pt_ln),
                                   {M_tot, static_cast<int>(kEvoTrunkCz)});
  mx::array pair_in_2d = mx::reshape(mx::contiguous(pair_in),
                                     {M_tot, static_cast<int>(kEvoTrunkCz)});

  auto stream = mx::default_stream(mx::Device::gpu);
  const mx::Shape ps = PairShape(batched, T, N);
  const mx::Shape bs = BiasShape(batched, T, static_cast<int>(kEvoTrunkHmsa), N);
  const mx::Shape ln_shape = emit_next_ln
                                 ? mx::Shape{M_tot, static_cast<int>(kEvoTrunkCz)}
                                 : mx::Shape{0};
  const mx::Shape p8_shape = write_proj8 ? bs : mx::Shape{0};

  auto outs = mx::array::make_arrays(
      {{M_tot, static_cast<int>(kEvoTrunkCz)}, ln_shape, p8_shape},
      {mx::bfloat16, mx::bfloat16, mx::bfloat16},
      std::make_shared<PairTransAddResLnProj8C128Primitive>(
          stream, p, emit_next_ln, write_proj8),
      {pt_ln_2d, bf16_flat, f32_in, pair_in_2d});

  mx::array pair_out = mx::reshape(outs[0], ps);
  if (!emit_next_ln && !write_proj8) {
    return {pair_out};
  }
  if (!write_proj8) {
    return {pair_out, mx::reshape(outs[1], ps)};
  }
  mx::array out_ln = emit_next_ln ? mx::reshape(outs[1], ps) : outs[1];
  return {pair_out, out_ln, outs[2]};
}

// Slot layout of M7T0TrunkScratch::arrays (fixed 9-element bundle matching
// TrunkLoopScratch in evo_trunk_fwd.cc plus hoisted masks/empty_bf16):
//   [0] dummy_bf16       : [8] bf16 zeros
//   [1] dummy_u32        : [4] uint32 zeros
//   [2] empty_bf16       : [0] bf16 zeros
//   [3] zero_bf16_scalar : scalar bf16 0.0
//   [4] mc_zero_bias     : [1,8,S,S] (batched) or [8,S,S] bf16 when !pair_only && S>2, else [0]
//   [5] opm_b_lr_all     : [num_blocks, 64] bf16 pre-cast from f32_slab when !pair_only && B>0, else [0]
//   [6] mc_b_o_all       : [num_blocks, 256] bf16 pre-cast from f32_slab when !pair_only && B>0, else [0]
//   [7] msa_mask_for_blk : msa_mask (kept original dtype if pair_only, else cast to bf16)
//   [8] pair_mask_bf16   : pair_mask cast to bf16
M7T0TrunkScratch BuildT0TrunkScratch(
    const mx::array& msa_mask,
    const mx::array& pair_mask,
    const mx::array& bf16_slab,
    const mx::array& f32_slab,
    int64_t num_blocks,
    bool batched,
    int T,
    int S,
    int N,
    bool pair_only,
    bool opm_first) {
  (void)bf16_slab;
  if (num_blocks < 0) {
    throw std::invalid_argument("BuildT0TrunkScratch: num_blocks < 0");
  }

  M7T0TrunkScratch s;
  s.num_blocks = num_blocks;
  s.T = T;
  s.S = S;
  s.N = N;
  s.pair_only = pair_only;
  s.opm_first = opm_first;
  s.arrays.reserve(9);

  mx::array empty_bf16 = mx::zeros({0}, mx::bfloat16);
  s.arrays.push_back(mx::zeros({8}, mx::bfloat16));   // [0] dummy_bf16
  s.arrays.push_back(mx::zeros({4}, mx::uint32));     // [1] dummy_u32
  s.arrays.push_back(empty_bf16);                     // [2] empty_bf16
  s.arrays.push_back(mx::array(0.0f, mx::bfloat16));  // [3] zero_bf16_scalar

  if (!pair_only && S > 2) {
    s.arrays.push_back(
        batched ? mx::zeros({1, static_cast<int>(kEvoTrunkHmsa), S, S}, mx::bfloat16)
                : mx::zeros({static_cast<int>(kEvoTrunkHmsa), S, S}, mx::bfloat16));  // [4]
  } else {
    s.arrays.push_back(empty_bf16);  // [4]
  }

  if (!pair_only && num_blocks > 0) {
    const int64_t needed = num_blocks * kEvoF32Off.stride;
    if (static_cast<int64_t>(f32_slab.size()) < needed) {
      throw std::invalid_argument(
          "BuildT0TrunkScratch: f32_slab too small for num_blocks");
    }
    mx::array f32_flat =
        mx::reshape(f32_slab, {static_cast<mx::ShapeElem>(f32_slab.size())});
    mx::array f32_2d = mx::reshape(
        mx::slice(f32_flat, {0}, {static_cast<mx::ShapeElem>(needed)}),
        {static_cast<mx::ShapeElem>(num_blocks),
         static_cast<mx::ShapeElem>(kEvoF32Off.stride)});
    s.arrays.push_back(mx::astype(
        mx::slice(f32_2d, {0, static_cast<mx::ShapeElem>(kEvoF32Off.opm_b_lr)},
                  {static_cast<mx::ShapeElem>(num_blocks),
                   static_cast<mx::ShapeElem>(kEvoF32Off.opm_b_lr +
                                              2 * kEvoTrunkCopm)}),
        mx::bfloat16));  // [5] opm_b_lr_all
    s.arrays.push_back(mx::astype(
        mx::slice(f32_2d, {0, static_cast<mx::ShapeElem>(kEvoF32Off.msa_col_b_o)},
                  {static_cast<mx::ShapeElem>(num_blocks),
                   static_cast<mx::ShapeElem>(kEvoF32Off.msa_col_b_o +
                                              kEvoTrunkCm)}),
        mx::bfloat16));  // [6] mc_b_o_all
  } else {
    s.arrays.push_back(empty_bf16);  // [5]
    s.arrays.push_back(empty_bf16);  // [6]
  }

  // [7] msa_mask_for_blk: preserve original dtype in pair_only mode so
  // opm_denom rounding matches evo_trunk_metal.cc:253-257.
  s.arrays.push_back(
      (pair_only || msa_mask.dtype() == mx::bfloat16)
          ? msa_mask
          : mx::astype(msa_mask, mx::bfloat16));
  // [8] pair_mask_bf16
  s.arrays.push_back(
      pair_mask.dtype() == mx::bfloat16
          ? pair_mask
          : mx::astype(pair_mask, mx::bfloat16));
  return s;
}

bool M10PostOpsV4MppAvailable() {
  return Metal4NaxAvailable() && M10PostOpsV4MppEnvEnabled();
}

}  // namespace metaljax

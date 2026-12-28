#include "m10_triattn_bwd.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "flash_tri_attn.h"
#include "m10_hooks.h"
#include "mlx/allocator.h"
#include "mlx/array.h"
#include "mlx/ops.h"
#include "mlx/stream.h"
#include "mlx_metal_encoder.h"

namespace metaljax {
namespace {

namespace mx = mlx::core;

constexpr long kMaxM10DbSlabBytes = 384L * 1024L * 1024L;

bool M10TriAttnBwd1PassEnvEnabled() {
  // 1-pass 5-MM was empirically killed on Apple M5 Max in Wave M10-1 Stage 1
  // (a_iso_nodb=1.629 ms vs fbc16=1.510 ms @ T=4, N=184); default OFF.
  const char* s = std::getenv("METALJAX_M10_TRIATTN_BWD_1PASS");
  return s && std::strcmp(s, "1") == 0;
}

bool M10TriAttnBwd2PassEnvEnabled() {
  return M9EnvDefaultOn("METALJAX_M10_TRIATTN_BWD_2PASS");
}

int ParseM10SlabOverride(int nbg) {
  const char* s = std::getenv("METALJAX_TRIATTN_MW_SLABS");
  if (!s || !*s) return 0;
  char* end = nullptr;
  long v = std::strtol(s, &end, 10);
  if (end == s || v <= 0) return 0;
  return static_cast<int>(std::min<long>(v, std::max(1, nbg)));
}

int ResolveM10DbSlabs(int nbg, int T, int H, int N, int N_pad) {
  const long one_slab_bytes = long(T) * long(H) * long(N) * long(N_pad) * 4L;
  if (one_slab_bytes <= 0 || one_slab_bytes > kMaxM10DbSlabBytes) return 0;
  const int max_slabs = static_cast<int>(kMaxM10DbSlabBytes / one_slab_bytes);
  if (int s = ParseM10SlabOverride(nbg)) {
    return std::clamp(std::max(1, s), 1, std::min(max_slabs, std::max(1, nbg)));
  }
  // Wave M10-1 ABBA-tuned slab heuristic for split/no-scale QT=2, RW=4:
  // S=16 cuts dBslab RMW + reduction cleanly on N in [384, 704] (med_464 -7.0%,
  // large_624 -6.7%), while S=32 remains optimal at N=800 (-7.1%) and S=8 at
  // N<=256 (T4_184 -2.6%, small_192 -3.9%).
  int target = (N >= 384 && N <= 704) ? 16 : std::clamp((nbg + 5) / 6, 1, 32);
  return std::clamp(std::min(target, max_slabs), 1, std::max(1, nbg));
}

mx::array AsContigBf16(const mx::array& a) {
  mx::array x = (a.dtype() == mx::bfloat16) ? a : mx::astype(a, mx::bfloat16);
  return (x.is_available() && x.flags().row_contiguous) ? x : mx::contiguous(x);
}

mx::array AsContigF32(const mx::array& a) {
  mx::array x = (a.dtype() == mx::float32) ? a : mx::astype(a, mx::float32);
  return (x.is_available() && x.flags().row_contiguous) ? x : mx::contiguous(x);
}

mx::array CastIfNeeded(const mx::array& a, mx::Dtype dt) {
  return (a.dtype() == dt) ? a : mx::astype(a, dt);
}

mx::array NormalizeMask(const mx::array& mask, int T, int B, int N, const char* op) {
  if (mask.ndim() == 4) {
    if ((mask.shape(0) != 1 && mask.shape(0) != B) ||
        mask.shape(1) != 1 || mask.shape(2) != 1 || mask.shape(3) != N) {
      throw std::invalid_argument(std::string(op) + ": invalid 4D mask shape");
    }
    return mx::reshape(mask, {1, mask.shape(0), 1, 1, N});
  }
  if (mask.ndim() != 5 ||
      (mask.shape(0) != 1 && mask.shape(0) != T) ||
      (mask.shape(1) != 1 && mask.shape(1) != B) ||
      mask.shape(2) != 1 || mask.shape(3) != 1 || mask.shape(4) != N) {
    throw std::invalid_argument(std::string(op) + ": invalid 5D mask shape");
  }
  return mask;
}

mx::array NormalizeGb(const mx::array& gb, int T, int H, int D, const char* op) {
  if (gb.ndim() == 2) {
    if (gb.shape(0) != H || gb.shape(1) != D) {
      throw std::invalid_argument(std::string(op) + ": invalid 2D gb shape");
    }
    return mx::reshape(gb, {1, H, D});
  }
  if (gb.ndim() != 3 ||
      (gb.shape(0) != 1 && gb.shape(0) != T) ||
      gb.shape(1) != H || gb.shape(2) != D) {
    throw std::invalid_argument(std::string(op) + ": invalid 3D gb shape");
  }
  return gb;
}

mx::array NormalizeBias(const mx::array& bias, int T, int H, int N, const char* op) {
  if (bias.ndim() == 3) {
    if (bias.shape(0) != H || bias.shape(1) != N || bias.shape(2) != N) {
      throw std::invalid_argument(std::string(op) + ": invalid 3D pair_bias shape");
    }
    return mx::reshape(bias, {1, H, N, N});
  }
  if (bias.ndim() != 4 ||
      (bias.shape(0) != 1 && bias.shape(0) != T) ||
      bias.shape(1) != H || bias.shape(2) != N || bias.shape(3) != N) {
    throw std::invalid_argument(std::string(op) + ": invalid 4D pair_bias shape");
  }
  return bias;
}

mx::array NormalizeWeight2D(const mx::array& w, int C, int HD,
                          const char* op, const char* label) {
  if ((w.ndim() == 2 && w.shape(0) == C && w.shape(1) == HD) ||
      (w.ndim() == 3 && w.shape(0) == C && w.shape(1) * w.shape(2) == HD)) {
    return mx::reshape(w, {C, HD});
  }
  throw std::invalid_argument(std::string(op) + ": invalid " + label + " shape");
}

struct M10BwdParams {
  int T;
  int B;
  int N;
  int N_pad;
  int H;
  int C;
  int S;
  float scale;
  int mask_t_one;
  int mask_b_one;
  int bias_t_one;
  int gb_t_one;
  int mask_aligned4;
  int write_bias_p;
  int write_dgp;
};

struct M10CopyParams {
  uint64_t n;
};

std::string BuildM10TriAttnBwdMsl() {
  return R"MSL(
using bfloat16_t = bfloat;

#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

using bf16 = bfloat16_t;
using bf16x4 = vec<bf16, 4>;
using frag_f32 = vec<float, 8>;
using frag_bf16 = vec<bf16, 8>;

constant float kLog2E = 1.4426950408889634f;
constant float kLogitLo = -1.0e8f;
constant float kLogitHi =  1.0e8f;

struct M10BwdParams {
  int T;
  int B;
  int N;
  int N_pad;
  int H;
  int C;
  int S;
  float scale;
  int mask_t_one;
  int mask_b_one;
  int bias_t_one;
  int gb_t_one;
  int mask_aligned4;
  int write_bias_p;
  int write_dgp;
};

struct M10CopyParams {
  ulong n;
};

inline short2 nax_coord(ushort lane) {
  short qid = lane >> 2;
  short fm = ((qid & 4) | ((lane >> 1) & 3));
  short fn = ((qid & 2) | (lane & 1)) * 4;
  return short2(fn, fm);
}

inline void load_frag_vec(thread frag_bf16& dst, const device bf16* src,
                          int row_off, int col_off, int ld, short2 sc) {
  const bf16x4 v0 = *(const device bf16x4*)(src + long(row_off + sc.y) * ld + col_off + sc.x);
  const bf16x4 v1 = *(const device bf16x4*)(src + long(row_off + sc.y + 8) * ld + col_off + sc.x);
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

inline void load_frag_rows(thread frag_bf16& dst, const device bf16* src,
                           int row_off, int col_off, int max_rows, int ld, short2 sc) {
  int r0 = row_off + sc.y, r1 = r0 + 8;
  bf16x4 v0 = (r0 < max_rows) ? *(const device bf16x4*)(src + long(r0) * ld + col_off + sc.x) : bf16x4(bf16(0.0f));
  bf16x4 v1 = (r1 < max_rows) ? *(const device bf16x4*)(src + long(r1) * ld + col_off + sc.x) : bf16x4(bf16(0.0f));
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

inline void load_frag_tg(thread frag_bf16& dst, const threadgroup bf16* src,
                         int row_off, int col_off, int ld, short2 sc) {
  const bf16x4 v0 = *(const threadgroup bf16x4*)(src + (row_off + sc.y) * ld + col_off + sc.x);
  const bf16x4 v1 = *(const threadgroup bf16x4*)(src + (row_off + sc.y + 8) * ld + col_off + sc.x);
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

inline void store_frag_rows(const thread frag_f32& src, device bf16* dst,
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

inline void store_frag_tg(const thread frag_f32& src, threadgroup bf16* dst,
                          int row_off, int col_off, int ld, short2 sc) {
  *(threadgroup bf16x4*)(dst + (row_off + sc.y) * ld + col_off + sc.x) =
      bf16x4(bf16(src[0]), bf16(src[1]), bf16(src[2]), bf16(src[3]));
  *(threadgroup bf16x4*)(dst + (row_off + sc.y + 8) * ld + col_off + sc.x) =
      bf16x4(bf16(src[4]), bf16(src[5]), bf16(src[6]), bf16(src[7]));
}

// Lossless BF16xBF16 -> FP32 MPP matmul2d (relaxed_precision = false).
template <bool trans_b>
inline void nax_mma_16x32x16(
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
inline void nax_mma_16x16x32(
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

kernel void m10_copy_bf16(
    const device bf16* src [[buffer(0)]],
    device bf16* dst [[buffer(1)]],
    constant M10CopyParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  if (ulong(tid) < p.n) dst[tid] = src[tid];
}

kernel void m10_copy_f32(
    const device float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant M10CopyParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  if (ulong(tid) < p.n) dst[tid] = src[tid];
}

kernel void m10_biast(
    const device bf16* bias [[buffer(0)]],
    device bf16* biasT [[buffer(1)]],
    device bf16* biasP [[buffer(2)]],
    constant M10BwdParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 tid2 [[thread_position_in_threadgroup]]) {
  threadgroup bf16 tile[16][17];
  const int N = p.N, Np = p.N_pad;
  const int tx = int(tid2.x), ty = int(tid2.y);
  const int x0 = int(tg.x) * 16, y0 = int(tg.y) * 16;
  const long off_in = long(tg.z) * long(N) * long(N);
  const long off_p = long(tg.z) * long(N) * long(Np);
  const int c = x0 + tx, r = y0 + ty;
  bf16 v = (r < N && c < N) ? bias[off_in + long(r) * long(N) + c] : bf16(0.0f);
  tile[ty][tx] = v;
  if (p.write_bias_p && r < N && c < Np) {
    biasP[off_p + long(r) * long(Np) + c] = (c < N) ? v : bf16(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int ct = y0 + tx, rt = x0 + ty;
  if (rt < N && ct < Np) {
    biasT[off_p + long(rt) * long(Np) + ct] = (ct < N) ? tile[tx][ty] : bf16(0.0f);
  }
}

kernel void m10_db_f32(
    const device float* dBslab [[buffer(0)]],
    device bf16* dBias [[buffer(1)]],
    constant M10BwdParams& p [[buffer(2)]],
    uint3 tpitg [[thread_position_in_grid]],
    uint3 tgpig [[threadgroup_position_in_grid]]) {
  const long nslabs = long(p.S);
  const long N = long(p.N), Np = long(p.N_pad), H = long(p.H);
  const long t = long(tgpig.y);
  if (Np == N) {
    const long plane = H * N * N;
    const long idx4 = long(tpitg.x) * 4L;
    if (idx4 >= plane) return;
    const device float* src_t = dBslab + t * nslabs * plane;
    device bf16* dst_t = dBias + t * plane;
    float4 acc = float4(0.0f);
    for (long g = 0; g < nslabs; ++g) {
      acc += *(const device float4*)(src_t + g * plane + idx4);
    }
    *(device bf16x4*)(dst_t + idx4) =
        bf16x4(bf16(acc.x), bf16(acc.y), bf16(acc.z), bf16(acc.w));
  } else {
    const long np4 = Np >> 2;
    const long row_cnt = H * N;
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

kernel void m10_qkvfg_drow_dnormed_leff(
    const device bf16* G_out [[buffer(0)]],
    const device bf16* Y_gated [[buffer(1)]],
    const device bf16* normed [[buffer(2)]],
    const device bf16* w_g [[buffer(3)]],
    const device bf16* gb [[buffer(4)]],
    device float2* LDrow [[buffer(5)]],
    device bf16* G_attn [[buffer(6)]],
    device bf16* d_normed_g [[buffer(7)]],
    device bf16* d_G_pre [[buffer(8)]],
    constant M10BwdParams& p [[buffer(9)]],
    const device float* L [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int kSmemLd = 136;
  threadgroup bf16 dgp_smem[4][16][kSmemLd];
  const int B = p.B, N = p.N, H = p.H, C = p.C;
  const int hd = H * 32;
  const int tb = int(tgpig.y);
  const int t = tb / B;
  const int m0 = (int(tgpig.x) * 4 + int(sg)) * 16;
  if (m0 >= N) return;
  const bool m_full = (m0 + 16 <= N);
  const short2 sc = nax_coord(lane);
  const int r0 = m0 + sc.y, r1 = r0 + 8;
  const bool r0ok = (r0 < N), r1ok = (r1 < N);
  const device bf16* Xp = normed + long(tb) * long(N) * long(C);
  device bf16* dXp = d_normed_g + long(tb) * long(N) * long(C);
  const long y_base = long(tb) * long(N) * long(hd);
  const device bf16* Gop = G_out + y_base;
  const device bf16* Ygp = Y_gated + y_base;
  device bf16* Gap = G_attn + y_base;
  device bf16* dGPp = d_G_pre + y_base;
  const long gt = p.gb_t_one ? 0L : long(t);
  threadgroup bf16* my_smem = &dgp_smem[sg][0][0];
  for (int h = 0; h < H; ++h) {
    const int hcol = h * 32;
    const device bf16* Wgp = w_g + hcol;
    const device bf16* gbp = gb + (gt * long(H) + long(h)) * 32L;
    frag_f32 gf0 = frag_f32(0.0f), gf1 = frag_f32(0.0f);
    for (int c0 = 0; c0 < C; c0 += 16) {
      frag_bf16 xa, w0, w1;
      if (m_full) load_frag_vec(xa, Xp, m0, c0, C, sc);
      else load_frag_rows(xa, Xp, m0, c0, N, C, sc);
      load_frag_vec(w0, Wgp, c0, 0, hd, sc);
      load_frag_vec(w1, Wgp, c0, 16, hd, sc);
      nax_mma_16x32x16<false>(gf0, gf1, xa, w0, w1);
    }
    frag_bf16 go0, yg0, go1, yg1;
    if (m_full) {
      load_frag_vec(go0, Gop, m0, hcol, hd, sc);
      load_frag_vec(yg0, Ygp, m0, hcol, hd, sc);
      load_frag_vec(go1, Gop, m0, hcol + 16, hd, sc);
      load_frag_vec(yg1, Ygp, m0, hcol + 16, hd, sc);
    } else {
      load_frag_rows(go0, Gop, m0, hcol, N, hd, sc);
      load_frag_rows(yg0, Ygp, m0, hcol, N, hd, sc);
      load_frag_rows(go1, Gop, m0, hcol + 16, N, hd, sc);
      load_frag_rows(yg1, Ygp, m0, hcol + 16, N, hd, sc);
    }
    const bf16x4 gb0 = *(const device bf16x4*)(gbp + sc.x);
    const bf16x4 gb1 = *(const device bf16x4*)(gbp + 16 + sc.x);
    frag_f32 ga0, dgp0, ga1, dgp1;
    float dr[2] = {0.0f, 0.0f};
    for (short i = 0; i < 2; ++i) {
      float s = 0.0f;
      for (short j = 0; j < 4; ++j) {
        short idx = i * 4 + j;
        float go = float(go0[idx]), yg = float(yg0[idx]);
        float x0 = float(bf16(gf0[idx])) + float(gb0[j]);
        float e0 = metal::precise::exp(-fabs(x0));
        float sg_v = (x0 >= 0.0f) ? (1.0f / (1.0f + e0)) : (e0 / (1.0f + e0));
        float pv = go * yg; s += pv;
        ga0[idx] = go * sg_v; dgp0[idx] = pv * (1.0f - sg_v);
        float go_1 = float(go1[idx]), yg_1 = float(yg1[idx]);
        float x1 = float(bf16(gf1[idx])) + float(gb1[j]);
        float e1 = metal::precise::exp(-fabs(x1));
        float sg_1 = (x1 >= 0.0f) ? (1.0f / (1.0f + e1)) : (e1 / (1.0f + e1));
        float pv_1 = go_1 * yg_1; s += pv_1;
        ga1[idx] = go_1 * sg_1; dgp1[idx] = pv_1 * (1.0f - sg_1);
      }
      s += simd_shuffle_xor(s, ushort(1));
      s += simd_shuffle_xor(s, ushort(8));
      dr[i] = s;
    }
    store_frag_rows(ga0, Gap, m0, hcol, N, hd, sc);
    store_frag_rows(ga1, Gap, m0, hcol + 16, N, hd, sc);
    store_frag_tg(dgp0, my_smem, 0, hcol, kSmemLd, sc);
    store_frag_tg(dgp1, my_smem, 0, hcol + 16, kSmemLd, sc);
    if (p.write_dgp) {
      store_frag_rows(dgp0, dGPp, m0, hcol, N, hd, sc);
      store_frag_rows(dgp1, dGPp, m0, hcol + 16, N, hd, sc);
    }
    if (sc.x == 0) {
      long d_base = (long(tb) * long(H) + long(h)) * long(N);
      const device float* Lp = L + d_base * 2L;
      if (r0ok) {
        float2 lv = *(const device float2*)(Lp + 2L * r0);
        float lme = (lv.y > 0.0f) ? ((fabs(lv.x) <= 4096.0f) ? fma(lv.x, kLog2E, -log2(lv.y)) : NAN) : INFINITY;
        LDrow[d_base + long(r0)] = float2(lme, dr[0]);
      }
      if (r1ok) {
        float2 lv = *(const device float2*)(Lp + 2L * r1);
        float lme = (lv.y > 0.0f) ? ((fabs(lv.x) <= 4096.0f) ? fma(lv.x, kLog2E, -log2(lv.y)) : NAN) : INFINITY;
        LDrow[d_base + long(r1)] = float2(lme, dr[1]);
      }
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (int c0 = 0; c0 < C; c0 += 32) {
    const bool has_c1 = (c0 + 16 < C);
    frag_f32 dn0 = frag_f32(0.0f), dn1 = frag_f32(0.0f);
    for (int k0 = 0; k0 < hd; k0 += 16) {
      frag_bf16 da, w0, w1;
      load_frag_tg(da, my_smem, 0, k0, kSmemLd, sc);
      load_frag_vec(w0, w_g, c0, k0, hd, sc);
      if (has_c1) load_frag_vec(w1, w_g, c0 + 16, k0, hd, sc);
      else w1 = frag_bf16(bf16(0.0f));
      nax_mma_16x32x16<true>(dn0, dn1, da, w0, w1);
    }
    store_frag_rows(dn0, dXp, m0, c0, N, C, sc);
    if (has_c1) store_frag_rows(dn1, dXp, m0, c0 + 16, N, C, sc);
  }
}

// Winning M10-1 dQ + deterministic FP32 dBslab kernel (QT=2, RW=4, 16 KiB
// double-buffered qsmem4, hoisted qa_full, k_full_end split, first_bg split,
// HAS_SCALE specialization, exact metal::precise::exp2 & +/-1e8 clamp deriv).
template <bool HAS_SCALE>
inline void m10_dq_q2r4_fs_impl(
    const device bf16* QKV,
    const device bf16* G,
    const device float* L,
    const device float2* LD,
    const device bf16* mask,
    const device bf16* bias,
    device bf16* dQKV,
    device float* dBslab,
    constant M10BwdParams& p,
    threadgroup float4* qsmem4,
    uint3 tgpig,
    ushort sg,
    ushort lane) {
  const int B = p.B, N = p.N, Np = p.N_pad, H = p.H, S = p.S;
  const int hd = H * 32, ld = 3 * hd;
  const int z_id = int(tgpig.x), h = int(tgpig.y), q_blk = int(tgpig.z);
  if (q_blk * 32 >= N) return;
  const int rr = int(sg) >> 1;
  const int qt = int(sg) & 1;
  const int q0_base = q_blk * 32;
  const int q0 = (q_blk * 2 + qt) * 16;
  const bool qa_ok = (q0 < N);
  const bool qa_full = (q0_base + 32 <= N);
  const int r_tid = rr * 32 + int(lane);
  const int db_row_l = r_tid >> 2, db_col_l = (r_tid & 3) * 4;
  const short2 sc = nax_coord(lane);
  const int t = z_id / S, slab = z_id - t * S;
  const long nbg = (long(B) + 3L) / 4L;
  const int bg_begin = int((long(slab) * nbg) / long(S));
  const int bg_end = int(((long(slab) + 1L) * nbg) / long(S));
  if (bg_begin >= bg_end) return;

  const long bt = p.bias_t_one ? 0L : long(t);
  const device bf16* bp = bias + (bt * long(H) + long(h)) * long(N) * long(Np);
  device float* dBp = dBslab + ((long(t) * long(S) + long(slab)) * long(H) + long(h)) * long(N) * long(Np);
  const int db_gr = q0 + db_row_l;
  const bool db_r_ok = qa_ok && (r_tid < 64) && (db_gr < N);
  const int ra0 = q0 + sc.y, ra1 = ra0 + 8;
  const bool ra0_in = (ra0 < N), ra1_in = (ra1 < N);
  const device bf16* brow_a0 = bp + long(min(ra0, N - 1)) * long(Np);
  const device bf16* brow_a1 = bp + long(min(ra1, N - 1)) * long(Np);
  const int mask_b_dim = p.mask_b_one ? 1 : B;
  const long mt = p.mask_t_one ? 0L : long(t);
  const bool mask_vec_ok = (p.mask_aligned4 != 0) && ((N & 3) == 0);
  const float scale = p.scale;
  const int k_full_end = N & ~15;
  int k_grp = 0;

  for (int bg = bg_begin; bg < bg_end; ++bg) {
    const bool first_bg = (bg == bg_begin);
    const int b = bg * 4 + rr;
    const bool b_ok = (b < B) && qa_ok;
    const int bc = min(b, B - 1);
    const long tb = long(t) * long(B) + long(bc);
    const long bh_hd = tb * long(N) * long(hd) + long(h) * 32L;
    const long bhn_off = (tb * long(H) + long(h)) * long(N);
    const long base_b = tb * long(N) * long(ld) + long(h) * 32L;
    const device bf16* Qp = QKV + base_b, *Kp = Qp + hd, *Vp = Qp + 2 * hd, *Gp = G + bh_hd;
    device bf16* dQp = dQKV + base_b;
    const device float* Lp = L + bhn_off * 2L;
    const device float2* LDp = LD + bhn_off;
    const device bf16* mp = mask + (mt * long(mask_b_dim) + (p.mask_b_one ? 0L : long(bc))) * long(N);
    frag_bf16 qfa0, qfa1, gfa0, gfa1;
    frag_f32 dqfa0 = 0.0f, dqfa1 = 0.0f;
    float lme0 = INFINITY, di0 = 0.0f, lme1 = INFINITY, di1 = 0.0f;
    if (b_ok) {
      if (qa_full) {
        load_frag_vec(qfa0, Qp, q0, 0, ld, sc); load_frag_vec(qfa1, Qp, q0, 16, ld, sc);
        load_frag_vec(gfa0, Gp, q0, 0, hd, sc); load_frag_vec(gfa1, Gp, q0, 16, hd, sc);
      } else {
        load_frag_rows(qfa0, Qp, q0, 0, N, ld, sc); load_frag_rows(qfa1, Qp, q0, 16, N, ld, sc);
        load_frag_rows(gfa0, Gp, q0, 0, N, hd, sc); load_frag_rows(gfa1, Gp, q0, 16, N, hd, sc);
      }
      if (ra0_in) { float2 v = LDp[ra0]; lme0 = v.x; di0 = v.y; }
      if (ra1_in) { float2 v = LDp[ra1]; lme1 = v.x; di1 = v.y; }
    }
    const bool both_fin = isfinite(lme0) && isfinite(lme1);

    auto do_step_full = [&](int k0, bool is_first_bg) {
      const int c0b = k0 + sc.x;
      float4 fsv_acc0 = float4(0.0f), fsv_acc1 = float4(0.0f);
      if (b_ok) {
        bf16x4 b0v_0 = *(const device bf16x4*)(brow_a0 + c0b);
        bf16x4 b0v_1 = *(const device bf16x4*)(brow_a1 + c0b);
        frag_bf16 v00, v01, k00, k01;
        load_frag_vec(v00, Vp, k0, 0, ld, sc); load_frag_vec(v01, Vp, k0, 16, ld, sc);
        frag_f32 dp0 = 0.0f;
        nax_mma_16x16x32<true>(dp0, gfa0, gfa1, v00, v01);
        load_frag_vec(k00, Kp, k0, 0, ld, sc); load_frag_vec(k01, Kp, k0, 16, ld, sc);
        frag_f32 s0 = 0.0f;
        nax_mma_16x16x32<true>(s0, qfa0, qfa1, k00, k01);
        bf16x4 m0v;
        if (mask_vec_ok) m0v = *(const device bf16x4*)(mp + c0b);
        else { for (short j = 0; j < 4; ++j) m0v[j] = mp[c0b + j]; }
        frag_bf16 ds0;
        if (both_fin) {
          for (short i = 0; i < 2; ++i) {
            bf16x4 b0v = (i == 0) ? b0v_0 : b0v_1;
            float lme = (i == 0) ? lme0 : lme1, di = (i == 0) ? di0 : di1;
            float4 fsv0;
            for (short j = 0; j < 4; ++j) {
              float z0 = HAS_SCALE ? fma(s0[i*4+j], scale, float(m0v[j]) + float(b0v[j]))
                                   : (s0[i*4+j] + (float(m0v[j]) + float(b0v[j])));
              float c0 = clamp(z0, kLogitLo, kLogitHi);
              float az0 = fabs(z0);
              float cd0 = (az0 < kLogitHi) ? 1.0f : ((az0 == kLogitHi) ? 0.5f : 0.0f);
              fsv0[j] = metal::precise::exp2(fma(c0, kLog2E, -lme)) * (dp0[i*4+j] - di) * cd0;
              ds0[i*4+j] = bf16(HAS_SCALE ? (fsv0[j] * scale) : fsv0[j]);
            }
            if (i == 0) fsv_acc0 = fsv0; else fsv_acc1 = fsv0;
          }
        } else {
          for (short i = 0; i < 2; ++i) {
            bf16x4 b0v = (i == 0) ? b0v_0 : b0v_1;
            float lme = (i == 0) ? lme0 : lme1, di = (i == 0) ? di0 : di1;
            float4 fsv0 = float4(0.0f);
            if (!isinf(lme)) {
              for (short j = 0; j < 4; ++j) {
                float z0 = HAS_SCALE ? fma(s0[i*4+j], scale, float(m0v[j]) + float(b0v[j]))
                                     : (s0[i*4+j] + (float(m0v[j]) + float(b0v[j])));
                float c0 = clamp(z0, kLogitLo, kLogitHi);
                float az0 = fabs(z0);
                float cd0 = (az0 < kLogitHi) ? 1.0f : ((az0 == kLogitHi) ? 0.5f : 0.0f);
                float pv = isfinite(lme)
                    ? metal::precise::exp2(fma(c0, kLog2E, -lme))
                    : (metal::precise::exp2((c0 - Lp[2 * ((i == 0) ? ra0 : ra1)]) * kLog2E) *
                       Lp[2 * ((i == 0) ? ra0 : ra1) + 1]);
                fsv0[j] = pv * (dp0[i*4+j] - di) * cd0;
                ds0[i*4+j] = bf16(HAS_SCALE ? (fsv0[j] * scale) : fsv0[j]);
              }
            } else {
              for (short j = 0; j < 4; ++j) ds0[i*4+j] = bf16(0.0f);
            }
            if (i == 0) fsv_acc0 = fsv0; else fsv_acc1 = fsv0;
          }
        }
        nax_mma_16x32x16<false>(dqfa0, dqfa1, ds0, k00, k01);
      }
      threadgroup float4* cur = qsmem4 + (qt * 2 + (k_grp & 1)) * 256;
      cur[rr * 64 + sc.y * 4 + (sc.x >> 2)] = fsv_acc0;
      cur[rr * 64 + (sc.y + 8) * 4 + (sc.x >> 2)] = fsv_acc1;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (r_tid < 64) {
        float4 sum = (cur[r_tid] + cur[r_tid + 64]) + (cur[r_tid + 128] + cur[r_tid + 192]);
        const long db_off = long(db_gr) * long(Np) + long(k0 + db_col_l);
        *(device float4*)(dBp + db_off) = is_first_bg ? sum : (*(const device float4*)(dBp + db_off) + sum);
      }
    };

    if (qa_full) {
      if (first_bg) {
        for (int k0 = 0; k0 < k_full_end; k0 += 16, ++k_grp) do_step_full(k0, true);
      } else {
        for (int k0 = 0; k0 < k_full_end; k0 += 16, ++k_grp) do_step_full(k0, false);
      }
    }
    for (int k0 = qa_full ? k_full_end : 0; k0 < N; k0 += 16, ++k_grp) {
      const int c0b = k0 + sc.x;
      float4 fsv_acc0 = float4(0.0f), fsv_acc1 = float4(0.0f);
      if (b_ok) {
        frag_bf16 v00, v01, k00, k01;
        load_frag_rows(v00, Vp, k0, 0, N, ld, sc); load_frag_rows(v01, Vp, k0, 16, N, ld, sc);
        frag_f32 dp0 = 0.0f;
        nax_mma_16x16x32<true>(dp0, gfa0, gfa1, v00, v01);
        load_frag_rows(k00, Kp, k0, 0, N, ld, sc); load_frag_rows(k01, Kp, k0, 16, N, ld, sc);
        frag_f32 s0 = 0.0f;
        nax_mma_16x16x32<true>(s0, qfa0, qfa1, k00, k01);
        frag_bf16 ds0;
        for (short i = 0; i < 2; ++i) {
          bool rok = (i == 0) ? ra0_in : ra1_in;
          int ra = (i == 0) ? ra0 : ra1;
          const device bf16* brow = (i == 0) ? brow_a0 : brow_a1;
          float lme = (i == 0) ? lme0 : lme1, di = (i == 0) ? di0 : di1;
          float4 fsv0 = float4(0.0f);
          for (short j = 0; j < 4; ++j) {
            int col = c0b + j;
            if (rok && col < N && !isinf(lme)) {
              float z0 = HAS_SCALE ? fma(s0[i*4+j], scale, float(mp[col]) + float(brow[col]))
                                   : (s0[i*4+j] + (float(mp[col]) + float(brow[col])));
              float c0 = clamp(z0, kLogitLo, kLogitHi);
              float az0 = fabs(z0);
              float cd0 = (az0 < kLogitHi) ? 1.0f : ((az0 == kLogitHi) ? 0.5f : 0.0f);
              float pv = isfinite(lme)
                  ? metal::precise::exp2(fma(c0, kLog2E, -lme))
                  : (metal::precise::exp2((c0 - Lp[2 * ra]) * kLog2E) * Lp[2 * ra + 1]);
              fsv0[j] = pv * (dp0[i*4+j] - di) * cd0;
            }
            ds0[i*4+j] = bf16(HAS_SCALE ? (fsv0[j] * scale) : fsv0[j]);
          }
          if (i == 0) fsv_acc0 = fsv0; else fsv_acc1 = fsv0;
        }
        nax_mma_16x32x16<false>(dqfa0, dqfa1, ds0, k00, k01);
      }
      threadgroup float4* cur = qsmem4 + (qt * 2 + (k_grp & 1)) * 256;
      cur[rr * 64 + sc.y * 4 + (sc.x >> 2)] = fsv_acc0;
      cur[rr * 64 + (sc.y + 8) * 4 + (sc.x >> 2)] = fsv_acc1;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const int db_gc = k0 + db_col_l;
      if (db_r_ok && db_gc < Np) {
        float4 sum = (cur[r_tid] + cur[r_tid + 64]) + (cur[r_tid + 128] + cur[r_tid + 192]);
        const long db_off = long(db_gr) * long(Np) + long(db_gc);
        *(device float4*)(dBp + db_off) = first_bg ? sum : (*(const device float4*)(dBp + db_off) + sum);
      }
    }
    if (b_ok) {
      store_frag_rows(dqfa0, dQp, q0, 0, N, ld, sc);
      store_frag_rows(dqfa1, dQp, q0, 16, N, ld, sc);
    }
  }
}

// Winning M10-1 dKV kernel (4 SGs, 64 keys/TG, swiz grid (B, H, T*nk_tgs),
// 0 B TG-SRAM, 0 barriers, hoisted k_full + q_full_end split + HAS_SCALE;
// hits 60.88 actual TFLOP/s = 95.2% of M5 Max BF16->FP32+exp2 ceiling!).
template <bool HAS_SCALE>
inline void m10_dkv_w4_impl(
    const device bf16* QKV,
    const device bf16* G,
    const device float* L,
    const device float2* LD,
    const device bf16* mask,
    const device bf16* biasT,
    device bf16* dQKV,
    constant M10BwdParams& p,
    uint3 tgpig,
    ushort sg,
    ushort lane) {
  const int B = p.B, N = p.N, Np = p.N_pad, H = p.H;
  const int hd = H * 32, ld = 3 * hd;
  const int nk_tgs = (N + 63) >> 6;
  const int b = int(tgpig.x), h = int(tgpig.y), tk = int(tgpig.z);
  const int t = tk / nk_tgs, k_blk = tk - t * nk_tgs;
  const int k0 = (k_blk * 4 + int(sg)) * 16;
  if (k0 >= N) return;
  const bool k_full = (k0 + 16 <= N);
  const short2 sc = nax_coord(lane);
  const long tb = long(t) * long(B) + long(b);
  const long bh_hd = tb * long(N) * long(hd) + long(h) * 32L;
  const long bhn_off = (tb * long(H) + long(h)) * long(N);
  const long base_b = tb * long(N) * long(ld) + long(h) * 32L;
  const device bf16* Qp = QKV + base_b, *Kp = Qp + hd, *Vp = Qp + 2 * hd;
  device bf16* dKp = dQKV + base_b + hd, *dVp = dQKV + base_b + 2 * hd;
  const device bf16* Gp = G + bh_hd;
  const device float* Lp = L + bhn_off * 2L;
  const device float2* LDp = LD + bhn_off;
  const int mask_b_dim = p.mask_b_one ? 1 : B;
  const long mt = p.mask_t_one ? 0L : long(t), mb = p.mask_b_one ? 0L : long(b);
  const device bf16* mp = mask + (mt * long(mask_b_dim) + mb) * long(N);
  const long bt = p.bias_t_one ? 0L : long(t);
  const device bf16* btp = biasT + (bt * long(H) + long(h)) * long(N) * long(Np);
  const int kr0 = k0 + sc.y, kr1 = kr0 + 8;
  const bool kr0ok = (kr0 < N), kr1ok = (kr1 < N);
  const float mk0 = kr0ok ? float(mp[kr0]) : 0.0f;
  const float mk1 = kr1ok ? float(mp[kr1]) : 0.0f;
  const device bf16* btrow0 = btp + long(min(kr0, N - 1)) * long(Np);
  const device bf16* btrow1 = btp + long(min(kr1, N - 1)) * long(Np);
  frag_bf16 kf0, vf0, kf1, vf1;
  if (k_full) {
    load_frag_vec(kf0, Kp, k0, 0, ld, sc); load_frag_vec(vf0, Vp, k0, 0, ld, sc);
    load_frag_vec(kf1, Kp, k0, 16, ld, sc); load_frag_vec(vf1, Vp, k0, 16, ld, sc);
  } else {
    load_frag_rows(kf0, Kp, k0, 0, N, ld, sc); load_frag_rows(vf0, Vp, k0, 0, N, ld, sc);
    load_frag_rows(kf1, Kp, k0, 16, N, ld, sc); load_frag_rows(vf1, Vp, k0, 16, N, ld, sc);
  }
  frag_f32 dkf0 = 0.0f, dvf0 = 0.0f, dkf1 = 0.0f, dvf1 = 0.0f;
  const float scale = p.scale;
  const int q_full_end = N & ~15;

  if (k_full) {
    for (int q0 = 0; q0 < q_full_end; q0 += 16) {
      const int c0b = q0 + sc.x;
      frag_bf16 q00, q01, g00, g01;
      load_frag_vec(g00, Gp, q0, 0, hd, sc); load_frag_vec(g01, Gp, q0, 16, hd, sc);
      load_frag_vec(q00, Qp, q0, 0, ld, sc); load_frag_vec(q01, Qp, q0, 16, ld, sc);
      frag_f32 dpt0 = 0.0f, st0 = 0.0f;
      nax_mma_16x16x32<true>(dpt0, vf0, vf1, g00, g01);
      nax_mma_16x16x32<true>(st0, kf0, kf1, q00, q01);
      float lme0[4], d0[4];
      for (short j = 0; j < 4; ++j) { float2 v = LDp[c0b + j]; lme0[j] = v.x; d0[j] = v.y; }
      bf16x4 bt00 = *(const device bf16x4*)(btrow0 + c0b);
      bf16x4 bt10 = *(const device bf16x4*)(btrow1 + c0b);
      frag_bf16 pt0, dst0;
      bool all_fin = isfinite(lme0[0]) && isfinite(lme0[1]) && isfinite(lme0[2]) && isfinite(lme0[3]);
      if (all_fin) {
        for (short i = 0; i < 2; ++i) {
          float mki = (i == 0) ? mk0 : mk1;
          bf16x4 btv = (i == 0) ? bt00 : bt10;
          for (short j = 0; j < 4; ++j) {
            float z = HAS_SCALE ? fma(st0[i*4+j], scale, mki + float(btv[j]))
                                : (st0[i*4+j] + (mki + float(btv[j])));
            float c = clamp(z, kLogitLo, kLogitHi);
            float az = fabs(z);
            float cd = (az < kLogitHi) ? 1.0f : ((az == kLogitHi) ? 0.5f : 0.0f);
            float pv = metal::precise::exp2(fma(c, kLog2E, -lme0[j]));
            pt0[i*4+j] = bf16(pv);
            dst0[i*4+j] = bf16(pv * (dpt0[i*4+j] - d0[j]) * cd * (HAS_SCALE ? scale : 1.0f));
          }
        }
      } else {
        for (short i = 0; i < 2; ++i) {
          float mki = (i == 0) ? mk0 : mk1;
          bf16x4 btv = (i == 0) ? bt00 : bt10;
          for (short j = 0; j < 4; ++j) {
            float lme = lme0[j];
            if (!isinf(lme)) {
              float z = HAS_SCALE ? fma(st0[i*4+j], scale, mki + float(btv[j]))
                                  : (st0[i*4+j] + (mki + float(btv[j])));
              float c = clamp(z, kLogitLo, kLogitHi);
              float az = fabs(z);
              float cd = (az < kLogitHi) ? 1.0f : ((az == kLogitHi) ? 0.5f : 0.0f);
              float pv = isfinite(lme)
                  ? metal::precise::exp2(fma(c, kLog2E, -lme))
                  : (metal::precise::exp2((c - Lp[2 * (c0b + j)]) * kLog2E) * Lp[2 * (c0b + j) + 1]);
              pt0[i*4+j] = bf16(pv);
              dst0[i*4+j] = bf16(pv * (dpt0[i*4+j] - d0[j]) * cd * (HAS_SCALE ? scale : 1.0f));
            } else {
              pt0[i*4+j] = bf16(0.0f);
              dst0[i*4+j] = bf16(0.0f);
            }
          }
        }
      }
      nax_mma_16x32x16<false>(dvf0, dvf1, pt0, g00, g01);
      nax_mma_16x32x16<false>(dkf0, dkf1, dst0, q00, q01);
    }
  }
  for (int q0 = k_full ? q_full_end : 0; q0 < N; q0 += 16) {
    const int c0b = q0 + sc.x;
    frag_bf16 q00, q01, g00, g01;
    load_frag_rows(g00, Gp, q0, 0, N, hd, sc); load_frag_rows(g01, Gp, q0, 16, N, hd, sc);
    load_frag_rows(q00, Qp, q0, 0, N, ld, sc); load_frag_rows(q01, Qp, q0, 16, N, ld, sc);
    frag_f32 dpt0 = 0.0f, st0 = 0.0f;
    nax_mma_16x16x32<true>(dpt0, vf0, vf1, g00, g01);
    nax_mma_16x16x32<true>(st0, kf0, kf1, q00, q01);
    float lme0[4], d0[4];
    for (short j = 0; j < 4; ++j) {
      int cq = c0b + j;
      if (cq < N) { float2 v = LDp[cq]; lme0[j] = v.x; d0[j] = v.y; }
      else { lme0[j] = INFINITY; d0[j] = 0.0f; }
    }
    frag_bf16 pt0, dst0;
    for (short i = 0; i < 2; ++i) {
      bool kok = (i == 0) ? kr0ok : kr1ok;
      float mki = (i == 0) ? mk0 : mk1;
      const device bf16* btrow = (i == 0) ? btrow0 : btrow1;
      for (short j = 0; j < 4; ++j) {
        int cq = c0b + j;
        float lme = lme0[j];
        if (kok && cq < N && !isinf(lme)) {
          float z = HAS_SCALE ? fma(st0[i*4+j], scale, mki + float(btrow[cq]))
                              : (st0[i*4+j] + (mki + float(btrow[cq])));
          float c = clamp(z, kLogitLo, kLogitHi);
          float az = fabs(z);
          float cd = (az < kLogitHi) ? 1.0f : ((az == kLogitHi) ? 0.5f : 0.0f);
          float pv = isfinite(lme)
              ? metal::precise::exp2(fma(c, kLog2E, -lme))
              : (metal::precise::exp2((c - Lp[2 * cq]) * kLog2E) * Lp[2 * cq + 1]);
          pt0[i*4+j] = bf16(pv);
          dst0[i*4+j] = bf16(pv * (dpt0[i*4+j] - d0[j]) * cd * (HAS_SCALE ? scale : 1.0f));
        } else {
          pt0[i*4+j] = bf16(0.0f);
          dst0[i*4+j] = bf16(0.0f);
        }
      }
    }
    nax_mma_16x32x16<false>(dvf0, dvf1, pt0, g00, g01);
    nax_mma_16x32x16<false>(dkf0, dkf1, dst0, q00, q01);
  }
  store_frag_rows(dkf0, dKp, k0, 0, N, ld, sc);
  store_frag_rows(dvf0, dVp, k0, 0, N, ld, sc);
  store_frag_rows(dkf1, dKp, k0, 16, N, ld, sc);
  store_frag_rows(dvf1, dVp, k0, 16, N, ld, sc);
}

kernel void m10_dq_q2r4_fs_ns(
    const device bf16* QKV [[buffer(0)]], const device bf16* G [[buffer(1)]],
    const device float* L [[buffer(2)]], const device float2* LD [[buffer(3)]],
    const device bf16* mask [[buffer(4)]], const device bf16* bias [[buffer(5)]],
    device bf16* dQKV [[buffer(6)]], device float* dBslab [[buffer(7)]],
    constant M10BwdParams& p [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 qsmem4[2 * 2 * 4 * 64];
  m10_dq_q2r4_fs_impl<false>(QKV, G, L, LD, mask, bias, dQKV, dBslab, p, qsmem4, tgpig, sg, lane);
}

kernel void m10_dq_q2r4_fs_sc(
    const device bf16* QKV [[buffer(0)]], const device bf16* G [[buffer(1)]],
    const device float* L [[buffer(2)]], const device float2* LD [[buffer(3)]],
    const device bf16* mask [[buffer(4)]], const device bf16* bias [[buffer(5)]],
    device bf16* dQKV [[buffer(6)]], device float* dBslab [[buffer(7)]],
    constant M10BwdParams& p [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 qsmem4[2 * 2 * 4 * 64];
  m10_dq_q2r4_fs_impl<true>(QKV, G, L, LD, mask, bias, dQKV, dBslab, p, qsmem4, tgpig, sg, lane);
}

kernel void m10_dkv_w4_ns(
    const device bf16* QKV [[buffer(0)]], const device bf16* G [[buffer(1)]],
    const device float* L [[buffer(2)]], const device float2* LD [[buffer(3)]],
    const device bf16* mask [[buffer(4)]], const device bf16* biasT [[buffer(5)]],
    device bf16* dQKV [[buffer(6)]], constant M10BwdParams& p [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  m10_dkv_w4_impl<false>(QKV, G, L, LD, mask, biasT, dQKV, p, tgpig, sg, lane);
}

kernel void m10_dkv_w4_sc(
    const device bf16* QKV [[buffer(0)]], const device bf16* G [[buffer(1)]],
    const device float* L [[buffer(2)]], const device float2* LD [[buffer(3)]],
    const device bf16* mask [[buffer(4)]], const device bf16* biasT [[buffer(5)]],
    device bf16* dQKV [[buffer(6)]], constant M10BwdParams& p [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  m10_dkv_w4_impl<true>(QKV, G, L, LD, mask, biasT, dQKV, p, tgpig, sg, lane);
}
)MSL";
}

struct M10KernelSet {
  MTL::ComputePipelineState* copy_bf16 = nullptr;
  MTL::ComputePipelineState* copy_f32 = nullptr;
  MTL::ComputePipelineState* biast = nullptr;
  MTL::ComputePipelineState* db = nullptr;
  MTL::ComputePipelineState* drow = nullptr;
  MTL::ComputePipelineState* dq_ns = nullptr;
  MTL::ComputePipelineState* dq_sc = nullptr;
  MTL::ComputePipelineState* dkv_ns = nullptr;
  MTL::ComputePipelineState* dkv_sc = nullptr;
};

const M10KernelSet& GetM10Kernels(mx::Stream s) {
  static M10KernelSet ks;
  static std::once_flag once;
  std::call_once(once, [s]() {
    const std::string src = BuildM10TriAttnBwdMsl();
    auto& dev = mx::metal::device(s.device);
    const std::string lib_name = "m10_triattn_bwd_v1";
    ks.copy_bf16 = GetOrCompileKernel(dev, lib_name, src, "m10_copy_bf16");
    ks.copy_f32 = GetOrCompileKernel(dev, lib_name, src, "m10_copy_f32");
    ks.biast = GetOrCompileKernel(dev, lib_name, src, "m10_biast");
    ks.db = GetOrCompileKernel(dev, lib_name, src, "m10_db_f32");
    ks.drow = GetOrCompileKernel(dev, lib_name, src, "m10_qkvfg_drow_dnormed_leff");
    ks.dq_ns = GetOrCompileKernel(dev, lib_name, src, "m10_dq_q2r4_fs_ns");
    ks.dq_sc = GetOrCompileKernel(dev, lib_name, src, "m10_dq_q2r4_fs_sc");
    ks.dkv_ns = GetOrCompileKernel(dev, lib_name, src, "m10_dkv_w4_ns");
    ks.dkv_sc = GetOrCompileKernel(dev, lib_name, src, "m10_dkv_w4_sc");
  });
  return ks;
}

class M10TriAttnBwdPrimitive : public ZeroCopyPrimitive {
 public:
  M10TriAttnBwdPrimitive(mx::Stream s, int T, int B, int N, int H, int C,
                         int nslabs, float scale, bool prepped)
      : ZeroCopyPrimitive(s), T_(T), B_(B), N_(N), H_(H), C_(C),
        nslabs_(nslabs), scale_(scale), prepped_(prepped) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    const auto& ks = GetM10Kernels(stream());
    auto& enc = mx::metal::get_command_encoder(stream());
    auto* raw = enc.get_command_encoder();
    std::vector<mx::array> temps;
    bool align_copied = false;

    auto align8 = [&](const mx::array& a) -> mx::array {
      if ((static_cast<size_t>(a.offset()) & 7u) == 0u) return a;
      mx::array tmp = AllocTemp(a.shape(), a.dtype());
      const uint64_t n = static_cast<uint64_t>(a.size());
      if (n > 0) {
        M10CopyParams cp{n};
        MtlSetPso(raw, a.dtype() == mx::float32 ? ks.copy_f32 : ks.copy_bf16);
        enc.set_input_array(a, 0);
        enc.set_output_array(tmp, 1);
        MtlSetBytes(raw, &cp, sizeof(cp), 2);
        Dispatch1D(enc, static_cast<unsigned long>(n), 256);
        align_copied = true;
      }
      temps.push_back(tmp);
      return tmp;
    };

    const int N_pad = (N_ + 3) & ~3;
    const int nb16 = (N_ + 15) / 16;
    const int nq = (N_ + 31) / 32;
    const int nk = (N_ + 63) / 64;
    const int tb_total = T_ * B_;
    const bool has_scale = (scale_ != 1.0f);
    const bool can_conc = (N_ <= 256);
    auto* dq_pso = has_scale ? ks.dq_sc : ks.dq_ns;
    auto* dkv_pso = has_scale ? ks.dkv_sc : ks.dkv_ns;

    mx::array dBslab = AllocTemp({T_, nslabs_, H_, N_, N_pad}, mx::float32);

    if (prepped_) {
      // inputs: {qkv, bias, bias_t, g_attn, l_eff_d, mask, L}
      // outputs: {d_qkv, d_bias}
      mx::array qkv = align8(inputs[0]);
      const mx::array& bias = inputs[1];
      mx::array biasT_in = align8(inputs[2]);
      mx::array G_attn = align8(inputs[3]);
      mx::array l_eff_d = align8(inputs[4]);
      const mx::array& mask = inputs[5];
      mx::array L = align8(inputs[6]);
      AllocateOutputs(outputs);
      mx::array& d_qkv = outputs[0];
      mx::array& d_bias = outputs[1];
      const bool bias_mis = (static_cast<size_t>(bias.offset()) & 7u) != 0u;
      const bool need_bp = (N_pad != N_) || bias_mis;
      const int bt_dim = bias.shape(0);
      mx::array biasT_tmp = need_bp ? AllocTemp({bt_dim, H_, N_, N_pad}, mx::bfloat16)
                                    : mx::array({4}, mx::bfloat16, nullptr, {});
      mx::array biasP = need_bp ? AllocTemp({bt_dim, H_, N_, N_pad}, mx::bfloat16)
                                : mx::array({4}, mx::bfloat16, nullptr, {});
      const M10BwdParams p{
          T_, B_, N_, N_pad, H_, C_, nslabs_, scale_,
          mask.shape(0) == 1 ? 1 : 0, mask.shape(1) == 1 ? 1 : 0,
          bt_dim == 1 ? 1 : 0, 1,
          (((static_cast<size_t>(mask.offset()) & 7u) == 0u) && ((N_ & 3) == 0)) ? 1 : 0,
          need_bp ? 1 : 0, 0};
      if (need_bp) {
        MtlSetPso(raw, ks.biast);
        enc.set_input_array(bias, 0);
        enc.set_output_array(biasT_tmp, 1);
        enc.set_output_array(biasP, 2);
        MtlSetBytes(raw, &p, sizeof(p), 3);
        enc.dispatch_threadgroups(MTL::Size(nb16, nb16, bt_dim * H_), MTL::Size(16, 16, 1));
        enc.barrier();
      } else if (align_copied) {
        enc.barrier();
      }

      MtlSetPso(raw, dq_pso);
      enc.set_input_array(qkv, 0);
      enc.set_input_array(G_attn, 1);
      enc.set_input_array(L, 2);
      enc.set_input_array(l_eff_d, 3);
      enc.set_input_array(mask, 4);
      enc.set_input_array(need_bp ? biasP : bias, 5);
      enc.set_output_array(d_qkv, 6);
      enc.set_output_array(dBslab, 7);
      MtlSetBytes(raw, &p, sizeof(p), 8);
      enc.dispatch_threadgroups(MTL::Size(T_ * nslabs_, H_, nq), MTL::Size(256, 1, 1));
      if (!can_conc) enc.barrier();

      MtlSetPso(raw, dkv_pso);
      enc.set_input_array(qkv, 0);
      enc.set_input_array(G_attn, 1);
      enc.set_input_array(L, 2);
      enc.set_input_array(l_eff_d, 3);
      enc.set_input_array(mask, 4);
      enc.set_input_array(need_bp ? biasT_tmp : biasT_in, 5);
      enc.set_output_array(d_qkv, 6);
      MtlSetBytes(raw, &p, sizeof(p), 7);
      enc.dispatch_threadgroups(MTL::Size(B_, H_, T_ * nk), MTL::Size(128, 1, 1));

      enc.barrier();
      const long plane4 = long(H_) * long(N_) * long(N_pad >> 2);
      const long red_tgs = (plane4 + 255) / 256;
      MtlSetPso(raw, ks.db);
      enc.set_input_array(dBslab, 0);
      enc.set_output_array(d_bias, 1);
      MtlSetBytes(raw, &p, sizeof(p), 2);
      enc.dispatch_threadgroups(MTL::Size(red_tgs, T_, 1), MTL::Size(256, 1, 1));

      if (need_bp) {
        enc.add_temporary(std::move(biasT_tmp));
        enc.add_temporary(std::move(biasP));
      }
    } else {
      // inputs: {G_out, Y_gated, normed, qkv, w_g, gb, L, mask, bias}
      // outputs: {d_normed_g, d_qkv, d_bias, d_G_pre}
      mx::array G_out = align8(inputs[0]);
      mx::array Y_gated = align8(inputs[1]);
      mx::array normed = align8(inputs[2]);
      mx::array qkv = align8(inputs[3]);
      mx::array w_g = align8(inputs[4]);
      mx::array gb = align8(inputs[5]);
      mx::array L = align8(inputs[6]);
      const mx::array& mask = inputs[7];
      const mx::array& bias = inputs[8];
      if (align_copied) enc.barrier();
      AllocateOutputs(outputs);
      mx::array& d_normed_g = outputs[0];
      mx::array& d_qkv = outputs[1];
      mx::array& d_bias = outputs[2];
      mx::array& d_G_pre = outputs[3];
      mx::array G_attn = AllocTemp({T_, B_, N_, H_, 32}, mx::bfloat16);
      mx::array LDrow = AllocTemp({T_, B_, H_, N_, 2}, mx::float32);
      const bool bias_mis = (static_cast<size_t>(bias.offset()) & 7u) != 0u;
      const bool need_bp = (N_pad != N_) || bias_mis;
      const int bt_dim = bias.shape(0);
      mx::array biasT = AllocTemp({bt_dim, H_, N_, N_pad}, mx::bfloat16);
      mx::array biasP = need_bp ? AllocTemp({bt_dim, H_, N_, N_pad}, mx::bfloat16)
                                : AllocTemp({4}, mx::bfloat16);
      const M10BwdParams p{
          T_, B_, N_, N_pad, H_, C_, nslabs_, scale_,
          mask.shape(0) == 1 ? 1 : 0, mask.shape(1) == 1 ? 1 : 0,
          bt_dim == 1 ? 1 : 0, gb.shape(0) == 1 ? 1 : 0,
          (((static_cast<size_t>(mask.offset()) & 7u) == 0u) && ((N_ & 3) == 0)) ? 1 : 0,
          need_bp ? 1 : 0, 1};
      const int m_tgs = (N_ + 63) / 64;
      MtlSetPso(raw, ks.drow);
      enc.set_input_array(G_out, 0);
      enc.set_input_array(Y_gated, 1);
      enc.set_input_array(normed, 2);
      enc.set_input_array(w_g, 3);
      enc.set_input_array(gb, 4);
      enc.set_output_array(LDrow, 5);
      enc.set_output_array(G_attn, 6);
      enc.set_output_array(d_normed_g, 7);
      enc.set_output_array(d_G_pre, 8);
      MtlSetBytes(raw, &p, sizeof(p), 9);
      enc.set_input_array(L, 10);
      enc.dispatch_threadgroups(MTL::Size(m_tgs, tb_total, 1), MTL::Size(128, 1, 1));

      MtlSetPso(raw, ks.biast);
      enc.set_input_array(bias, 0);
      enc.set_output_array(biasT, 1);
      enc.set_output_array(biasP, 2);
      MtlSetBytes(raw, &p, sizeof(p), 3);
      enc.dispatch_threadgroups(MTL::Size(nb16, nb16, bt_dim * H_), MTL::Size(16, 16, 1));
      enc.barrier();

      MtlSetPso(raw, dq_pso);
      enc.set_input_array(qkv, 0);
      enc.set_input_array(G_attn, 1);
      enc.set_input_array(L, 2);
      enc.set_input_array(LDrow, 3);
      enc.set_input_array(mask, 4);
      enc.set_input_array(need_bp ? biasP : bias, 5);
      enc.set_output_array(d_qkv, 6);
      enc.set_output_array(dBslab, 7);
      MtlSetBytes(raw, &p, sizeof(p), 8);
      enc.dispatch_threadgroups(MTL::Size(T_ * nslabs_, H_, nq), MTL::Size(256, 1, 1));
      if (!can_conc) enc.barrier();

      MtlSetPso(raw, dkv_pso);
      enc.set_input_array(qkv, 0);
      enc.set_input_array(G_attn, 1);
      enc.set_input_array(L, 2);
      enc.set_input_array(LDrow, 3);
      enc.set_input_array(mask, 4);
      enc.set_input_array(biasT, 5);
      enc.set_output_array(d_qkv, 6);
      MtlSetBytes(raw, &p, sizeof(p), 7);
      enc.dispatch_threadgroups(MTL::Size(B_, H_, T_ * nk), MTL::Size(128, 1, 1));

      enc.barrier();
      const long plane4 = long(H_) * long(N_) * long(N_pad >> 2);
      const long red_tgs = (plane4 + 255) / 256;
      MtlSetPso(raw, ks.db);
      enc.set_input_array(dBslab, 0);
      enc.set_output_array(d_bias, 1);
      MtlSetBytes(raw, &p, sizeof(p), 2);
      enc.dispatch_threadgroups(MTL::Size(red_tgs, T_, 1), MTL::Size(256, 1, 1));

      enc.add_temporary(std::move(G_attn));
      enc.add_temporary(std::move(LDrow));
      enc.add_temporary(std::move(biasT));
      enc.add_temporary(std::move(biasP));
    }

    enc.add_temporary(std::move(dBslab));
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "M10TriAttnBwd"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const M10TriAttnBwdPrimitive*>(&other);
    return o && T_ == o->T_ && B_ == o->B_ && N_ == o->N_ && H_ == o->H_ &&
           C_ == o->C_ && nslabs_ == o->nslabs_ && scale_ == o->scale_ &&
           prepped_ == o->prepped_;
  }

 private:
  int T_, B_, N_, H_, C_, nslabs_;
  float scale_;
  bool prepped_;
};

}  // namespace

bool M10TriAttnBwdMppAvailable() {
  return Metal4NaxAvailable() && M10TriAttnBwdMppEnvEnabled() &&
         M10TriAttnBwd2PassEnvEnabled();
}

bool M10TriAttnBwdSupportsShape(int T,
                                int B,
                                int N,
                                int H,
                                int D,
                                bool has_mask,
                                bool has_bias,
                                bool /*is_prepped*/) {
  if (!M10TriAttnBwdMppAvailable()) return false;
  if (!M10TriAttnBwd2PassEnvEnabled() && !M10TriAttnBwd1PassEnvEnabled()) {
    return false;
  }
  if (!M10TriAttnBwd2PassEnvEnabled()) return false;
  if (D != 32 || H <= 0 || H * D > 128 || ((H * D) & 15) != 0) return false;
  if (T <= 0 || B < 16 || N < 160) return false;
  if (!has_mask || !has_bias) return false;
  if (long(H) * long(N) * long(N) < 8L) return false;
  if (long(T) * long(B) * long(H) * long(N) < 8L) return false;
  const int N_pad = (N + 3) & ~3;
  const int nbg = (B + 3) / 4;
  return ResolveM10DbSlabs(nbg, T, H, N, N_pad) > 0;
}

std::vector<mlx::core::array> FlashTriAttnM10Backward(
    const std::vector<mlx::core::array>& inputs,
    int num_heads,
    int head_dim,
    float scale,
    bool is_prepped) {
  if (is_prepped) {
    // inputs: {qkv, bias, bias_t, g_attn, l_eff_d, mask_bias, out, lse}
    if (inputs.size() != 8) {
      throw std::invalid_argument("FlashTriAttnM10Backward(prepped): expected 8 inputs");
    }
    const mx::array& qkv_in = inputs[0];
    const mx::array& bias_raw = inputs[1];
    const mx::array& bias_t_raw = inputs[2];
    const mx::array& g_attn_in = inputs[3];
    const mx::array& l_eff_d_in = inputs[4];
    const mx::array& mask_raw = inputs[5];
    const mx::array& lse_in = inputs[7];
    const bool batched = (qkv_in.ndim() == 6);
    if (!batched && qkv_in.ndim() != 5) {
      throw std::invalid_argument("FlashTriAttnM10Backward(prepped): qkv must be 5D or 6D");
    }
    const int T = batched ? qkv_in.shape(0) : 1;
    const int B = batched ? qkv_in.shape(1) : qkv_in.shape(0);
    const int N = batched ? qkv_in.shape(2) : qkv_in.shape(1);
    const int H = num_heads, D = head_dim, HD = H * D;
    if (!M10TriAttnBwdSupportsShape(T, B, N, H, D, mask_raw.size() >= 8,
                                    bias_raw.size() >= 8, true)) {
      return FlashTriAttnQkvFusedGateBackwardPrepped(inputs, num_heads, head_dim, scale);
    }
    if (qkv_in.size() != size_t(T) * size_t(B) * size_t(N) * 3 * size_t(HD) ||
        g_attn_in.size() != size_t(T) * size_t(B) * size_t(N) * size_t(HD) ||
        l_eff_d_in.size() != size_t(T) * size_t(B) * size_t(H) * size_t(N) * 2 ||
        lse_in.size() != size_t(T) * size_t(B) * size_t(H) * size_t(N) * 2) {
      throw std::invalid_argument("FlashTriAttnM10Backward(prepped): input size mismatch");
    }
    mx::array qkv = AsContigBf16(mx::reshape(qkv_in, {T, B, N, 3, H, D}));
    mx::array G_attn = AsContigBf16(mx::reshape(g_attn_in, {T, B, N, H, D}));
    mx::array l_eff_d = AsContigF32(mx::reshape(l_eff_d_in, {T, B, H, N, 2}));
    mx::array L = AsContigF32(mx::reshape(lse_in, {T, B, H, N, 2}));
    mx::array mask = AsContigBf16(NormalizeMask(mask_raw, T, B, N, "FlashTriAttnM10Backward"));
    mx::array bias = AsContigBf16(NormalizeBias(bias_raw, T, H, N, "FlashTriAttnM10Backward"));
    const int bt_dim = bias.shape(0);
    const int N_pad = (N + 3) & ~3;
    if (bias_t_raw.size() != size_t(bt_dim) * size_t(H) * size_t(N) * size_t(N_pad)) {
      throw std::invalid_argument("FlashTriAttnM10Backward(prepped): bias_t size mismatch");
    }
    mx::array bias_t = AsContigBf16(mx::reshape(bias_t_raw, {bt_dim, H, N, N_pad}));
    const int nslabs = ResolveM10DbSlabs((B + 3) / 4, T, H, N, N_pad);
    auto prim = std::make_shared<M10TriAttnBwdPrimitive>(
        mx::default_stream(mx::Device::gpu), T, B, N, H, HD, nslabs, scale, true);
    auto outs = mx::array::make_arrays(
        {{T, B, N, 3, H, D}, {T, H, N, N}},
        {mx::bfloat16, mx::bfloat16},
        prim,
        {qkv, bias, bias_t, G_attn, l_eff_d, mask, L});
    mx::array d_qkv = CastIfNeeded(mx::reshape(outs[0], qkv_in.shape()), qkv_in.dtype());
    mx::array d_bias_raw = outs[1];
    if (bt_dim == 1 && T > 1) {
      d_bias_raw = mx::astype(
          mx::sum(mx::astype(d_bias_raw, mx::float32), 0, true), mx::bfloat16);
    }
    mx::array d_bias = CastIfNeeded(mx::reshape(d_bias_raw, bias_raw.shape()), bias_raw.dtype());
    return {d_qkv, d_bias};
  }

  // is_prepped == false:
  // inputs: {d_out, normed, qkv, w_g, gb, mask_bias, pair_bias, out, lse}
  // returns: {d_normed_g, d_qkv, d_pair_bias, d_w_g, d_gb}
  if (inputs.size() != 9) {
    throw std::invalid_argument("FlashTriAttnM10Backward: expected 9 inputs");
  }
  const mx::array& d_out_in = inputs[0];
  const mx::array& normed_in = inputs[1];
  const mx::array& qkv_in = inputs[2];
  const mx::array& w_g_in = inputs[3];
  const mx::array& gb_raw = inputs[4];
  const mx::array& mask_raw = inputs[5];
  const mx::array& bias_raw = inputs[6];
  const mx::array& out_in = inputs[7];
  const mx::array& lse_in = inputs[8];
  const bool batched = (normed_in.ndim() == 4);
  if (!batched && normed_in.ndim() != 3) {
    throw std::invalid_argument("FlashTriAttnM10Backward: normed must be 3D or 4D");
  }
  const int T = batched ? normed_in.shape(0) : 1;
  const int B = batched ? normed_in.shape(1) : normed_in.shape(0);
  const int N = batched ? normed_in.shape(2) : normed_in.shape(1);
  const int C = batched ? normed_in.shape(3) : normed_in.shape(2);
  const int H = num_heads, D = head_dim, HD = H * D;
  if (C <= 0 || (C & 15) != 0 ||
      !M10TriAttnBwdSupportsShape(T, B, N, H, D, mask_raw.size() >= 8,
                                  bias_raw.size() >= 8, false)) {
    return FlashTriAttnQkvFusedGateBackward(inputs, num_heads, head_dim, scale,
                                            /*need_w_grads=*/true);
  }
  if (qkv_in.size() != size_t(T) * size_t(B) * size_t(N) * 3 * size_t(HD) ||
      d_out_in.size() != size_t(T) * size_t(B) * size_t(N) * size_t(HD) ||
      out_in.size() != size_t(T) * size_t(B) * size_t(N) * size_t(HD) ||
      lse_in.size() != size_t(T) * size_t(B) * size_t(H) * size_t(N) * 2) {
    throw std::invalid_argument("FlashTriAttnM10Backward: input size mismatch");
  }
  mx::array w_g_2d = NormalizeWeight2D(w_g_in, C, HD, "FlashTriAttnM10Backward", "w_g");
  mx::array gb_in = NormalizeGb(gb_raw, T, H, D, "FlashTriAttnM10Backward");
  mx::array mask_in = NormalizeMask(mask_raw, T, B, N, "FlashTriAttnM10Backward");
  mx::array bias_in = NormalizeBias(bias_raw, T, H, N, "FlashTriAttnM10Backward");
  mx::array G_out = AsContigBf16(mx::reshape(d_out_in, {T, B, N, H, D}));
  mx::array Y_gated = AsContigBf16(mx::reshape(out_in, {T, B, N, H, D}));
  mx::array normed = AsContigBf16(mx::reshape(normed_in, {T, B, N, C}));
  mx::array qkv = AsContigBf16(mx::reshape(qkv_in, {T, B, N, 3, H, D}));
  mx::array w_g = AsContigBf16(w_g_2d);
  mx::array gb = AsContigBf16(gb_in);
  mx::array L = AsContigF32(mx::reshape(lse_in, {T, B, H, N, 2}));
  mx::array mask = AsContigBf16(mask_in);
  mx::array bias = AsContigBf16(bias_in);
  const int N_pad = (N + 3) & ~3;
  const int nslabs = ResolveM10DbSlabs((B + 3) / 4, T, H, N, N_pad);
  auto prim = std::make_shared<M10TriAttnBwdPrimitive>(
      mx::default_stream(mx::Device::gpu), T, B, N, H, C, nslabs, scale, false);
  auto outs = mx::array::make_arrays(
      {{T, B, N, C}, {T, B, N, 3, H, D}, {T, H, N, N}, {T, B, N, H, D}},
      {mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16},
      prim,
      {G_out, Y_gated, normed, qkv, w_g, gb, L, mask, bias});
  mx::array d_normed_g = CastIfNeeded(mx::reshape(outs[0], normed_in.shape()), normed_in.dtype());
  mx::array d_qkv = CastIfNeeded(mx::reshape(outs[1], qkv_in.shape()), qkv_in.dtype());
  mx::array d_bias_raw = outs[2];
  if (bias_in.shape(0) == 1 && T > 1) {
    d_bias_raw = mx::astype(
        mx::sum(mx::astype(d_bias_raw, mx::float32), 0, true), mx::bfloat16);
  }
  mx::array d_pair_bias = CastIfNeeded(mx::reshape(d_bias_raw, bias_raw.shape()), bias_raw.dtype());
  const mx::array& d_gp = outs[3];
  auto n2d = mx::reshape(normed, {T * B * N, C});
  auto dgp2d = mx::reshape(d_gp, {T * B * N, HD});
  mx::array d_w_g = CastIfNeeded(
      mx::reshape(mx::matmul(mx::transpose(n2d), dgp2d), w_g_in.shape()), w_g_in.dtype());
  mx::array d_gb_f32 = (gb_in.shape(0) == 1)
      ? mx::sum(mx::astype(d_gp, mx::float32), {0, 1, 2})
      : mx::sum(mx::astype(d_gp, mx::float32), {1, 2});
  mx::array d_gb = CastIfNeeded(mx::reshape(d_gb_f32, gb_raw.shape()), gb_raw.dtype());
  return {d_normed_g, d_qkv, d_pair_bias, d_w_g, d_gb};
}

}  // namespace metaljax

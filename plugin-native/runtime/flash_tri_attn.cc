// Native M5 NAX Flash Triangle Attention (Forward + Deterministic Backward)
// using Metal 4 MPP mpp::tensor_ops::matmul2d (16x32x16 bfloat16 -> float).
// Operates directly on AF2's [B, N, H, 32] layout (zero transpose copies),
// scales cleanly past N=512, and compiles once per process for all shapes.
#include "flash_tri_attn.h"

#include <mutex>
#include <sstream>
#include <string>

#include "mlx/fast.h"

namespace metaljax {
namespace {

namespace mx = mlx::core;

constexpr int kFwdWarps = 4;
constexpr int kDkvWarps = 4;
constexpr int kBgWarps = 4;

const std::string kNaxHeader = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

using bf16 = bfloat16_t;
using frag_f32 = vec<float, 8>;
using frag_bf16 = vec<bf16, 8>;

constant float kLog2E = 1.4426950408889634f;

inline short2 nax_coord(ushort lane) {
  short qid = lane >> 2;
  short fm = ((qid & 4) | ((lane >> 1) & 3));
  short fn = ((qid & 2) | (lane & 1)) * 4;
  return short2(fn, fm);
}

inline void load_frag_fast(thread frag_bf16& dst, const device bf16* src,
                           int row_off, int col_off, int ld, short2 sc) {
  for (short i = 0; i < 2; ++i) {
    int r = row_off + sc.y + i * 8;
    const device bf16* p = src + long(r) * ld + col_off + sc.x;
    dst[i * 4 + 0] = p[0];
    dst[i * 4 + 1] = p[1];
    dst[i * 4 + 2] = p[2];
    dst[i * 4 + 3] = p[3];
  }
}

inline void load_frag_rows(thread frag_bf16& dst, const device bf16* src,
                           int row_off, int col_off, int max_rows, int ld, short2 sc) {
  for (short i = 0; i < 2; ++i) {
    int r = row_off + sc.y + i * 8;
    if (r < max_rows) {
      const device bf16* p = src + long(r) * ld + col_off + sc.x;
      dst[i * 4 + 0] = p[0];
      dst[i * 4 + 1] = p[1];
      dst[i * 4 + 2] = p[2];
      dst[i * 4 + 3] = p[3];
    } else {
      dst[i * 4 + 0] = bf16(0.0f);
      dst[i * 4 + 1] = bf16(0.0f);
      dst[i * 4 + 2] = bf16(0.0f);
      dst[i * 4 + 3] = bf16(0.0f);
    }
  }
}

inline void store_frag_rows(const thread frag_f32& src, device bf16* dst,
                            int row_off, int col_off, int max_rows, int ld, short2 sc) {
  for (short i = 0; i < 2; ++i) {
    int r = row_off + sc.y + i * 8;
    if (r < max_rows) {
      device bf16* p = dst + long(r) * ld + col_off + sc.x;
      p[0] = bf16(src[i * 4 + 0]);
      p[1] = bf16(src[i * 4 + 1]);
      p[2] = bf16(src[i * 4 + 2]);
      p[3] = bf16(src[i * 4 + 3]);
    }
  }
}

template <bool trans_b>
inline void nax_mma_16x32x16(
    thread frag_f32& c0, thread frag_f32& c1,
    const thread frag_bf16& a,
    const thread frag_bf16& b0, const thread frag_bf16& b1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, trans_b, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<bf16, bf16, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<bf16, bf16, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
  for (short i = 0; i < 8; ++i) ct_a[i] = a[i];
  for (short i = 0; i < 8; ++i) {
    ct_b[i] = b0[i];
    ct_b[8 + i] = b1[i];
  }
  for (short i = 0; i < 8; ++i) {
    ct_c[i] = c0[i];
    ct_c[8 + i] = c1[i];
  }
  op.run(ct_a, ct_b, ct_c);
  for (short i = 0; i < 8; ++i) {
    c0[i] = ct_c[i];
    c1[i] = ct_c[8 + i];
  }
}

inline void row_max_reduce(const thread frag_f32& f0, const thread frag_f32& f1, thread float m[2]) {
  for (short i = 0; i < 2; ++i) {
    float v0 = max(max(f0[i * 4 + 0], f0[i * 4 + 1]), max(f0[i * 4 + 2], f0[i * 4 + 3]));
    float v1 = max(max(f1[i * 4 + 0], f1[i * 4 + 1]), max(f1[i * 4 + 2], f1[i * 4 + 3]));
    float v = max(v0, v1);
    v = max(v, simd_shuffle_xor(v, ushort(1)));
    v = max(v, simd_shuffle_xor(v, ushort(8)));
    m[i] = max(m[i], v);
  }
}

inline void row_sum_reduce(const thread frag_f32& f0, const thread frag_f32& f1, thread float s[2]) {
  for (short i = 0; i < 2; ++i) {
    float v0 = (f0[i * 4 + 0] + f0[i * 4 + 1]) + (f0[i * 4 + 2] + f0[i * 4 + 3]);
    float v1 = (f1[i * 4 + 0] + f1[i * 4 + 1]) + (f1[i * 4 + 2] + f1[i * 4 + 3]);
    float v = v0 + v1;
    v += simd_shuffle_xor(v, ushort(1));
    v += simd_shuffle_xor(v, ushort(8));
    s[i] += v;
  }
}
)MSL";

std::string MakeFwdBody() {
  std::ostringstream ss;
  ss << "const int N = Q_shape[1], H = Q_shape[2];\n"
     << "const int ld = H * 32;\n"
     << "const int b = int(threadgroup_position_in_grid.z);\n"
     << "const int h = int(threadgroup_position_in_grid.y);\n"
     << "const int q_block = int(threadgroup_position_in_grid.x);\n"
     << "const ushort lane = thread_index_in_simdgroup;\n"
     << "const ushort sg = simdgroup_index_in_threadgroup;\n"
     << "const int q0 = (q_block * " << kFwdWarps << " + int(sg)) * 16;\n"
     << "if (q0 >= N) return;\n"
     << "const short2 sc = nax_coord(lane);\n"
     << "const long bh_off = long(b) * long(N) * long(ld) + long(h) * 32;\n"
     << "const device bf16* Qp = Q + bh_off;\n"
     << "const device bf16* Kp = K + bh_off;\n"
     << "const device bf16* Vp = V + bh_off;\n"
     << "device bf16* Yp = Y + bh_off;\n"
     << "device float* Lp = L + (long(b) * H + long(h)) * long(N);\n"
     << "const long mb = (mask_shape[0] == 1) ? 0 : long(b);\n"
     << "const device bf16* mp = mask + mb * long(N);\n"
     << "const device bf16* bp = bias + long(h) * long(N) * long(N);\n"
     << "frag_bf16 qf0, qf1;\n"
     << "const bool q_full = (q0 + 16 <= N);\n"
     << "if (q_full) {\n"
     << "  load_frag_fast(qf0, Qp, q0, 0, ld, sc); load_frag_fast(qf1, Qp, q0, 16, ld, sc);\n"
     << "} else {\n"
     << "  load_frag_rows(qf0, Qp, q0, 0, N, ld, sc); load_frag_rows(qf1, Qp, q0, 16, N, ld, sc);\n"
     << "}\n"
     << "frag_f32 of0 = frag_f32(0.0f), of1 = frag_f32(0.0f);\n"
     << "float row_m[2] = {-INFINITY, -INFINITY};\n"
     << "float row_l[2] = {0.0f, 0.0f};\n"
     << "const float lo = -1.0e8f, hi = 1.0e8f;\n"
     << "const int r0 = q0 + sc.y, r1 = r0 + 8;\n"
     << "const bool r0ok = (r0 < N), r1ok = (r1 < N);\n"
     << "const device bf16* brow0 = bp + long(r0ok ? r0 : 0) * long(N);\n"
     << "const device bf16* brow1 = bp + long(r1ok ? r1 : 0) * long(N);\n"
     << "for (int k0 = 0; k0 < N; k0 += 32) {\n"
     << "  const bool k_full = (k0 + 32 <= N);\n"
     << "  frag_bf16 k00, k01, k10, k11;\n"
     << "  if (k_full) {\n"
     << "    load_frag_fast(k00, Kp, k0, 0, ld, sc); load_frag_fast(k10, Kp, k0 + 16, 0, ld, sc);\n"
     << "    load_frag_fast(k01, Kp, k0, 16, ld, sc); load_frag_fast(k11, Kp, k0 + 16, 16, ld, sc);\n"
     << "  } else {\n"
     << "    load_frag_rows(k00, Kp, k0, 0, N, ld, sc); load_frag_rows(k10, Kp, k0 + 16, 0, N, ld, sc);\n"
     << "    load_frag_rows(k01, Kp, k0, 16, N, ld, sc); load_frag_rows(k11, Kp, k0 + 16, 16, N, ld, sc);\n"
     << "  }\n"
     << "  frag_f32 s0 = frag_f32(0.0f), s1 = frag_f32(0.0f);\n"
     << "  nax_mma_16x32x16<true>(s0, s1, qf0, k00, k10);\n"
     << "  nax_mma_16x32x16<true>(s0, s1, qf1, k01, k11);\n"
     << "  if (q_full && k_full) {\n"
     << "    const int c0b = k0 + sc.x, c1b = c0b + 16;\n"
     << "    for (short j = 0; j < 4; ++j) {\n"
     << "      float m0 = float(mp[c0b + j]), m1 = float(mp[c1b + j]);\n"
     << "      s0[0 + j] = clamp(s0[0 + j] + m0 + float(brow0[c0b + j]), lo, hi) * kLog2E;\n"
     << "      s0[4 + j] = clamp(s0[4 + j] + m0 + float(brow1[c0b + j]), lo, hi) * kLog2E;\n"
     << "      s1[0 + j] = clamp(s1[0 + j] + m1 + float(brow0[c1b + j]), lo, hi) * kLog2E;\n"
     << "      s1[4 + j] = clamp(s1[4 + j] + m1 + float(brow1[c1b + j]), lo, hi) * kLog2E;\n"
     << "    }\n"
     << "  } else {\n"
     << "    for (short j = 0; j < 4; ++j) {\n"
     << "      int c0 = k0 + sc.x + j, c1 = c0 + 16;\n"
     << "      float m0 = (c0 < N) ? float(mp[c0]) : 0.0f;\n"
     << "      float m1 = (c1 < N) ? float(mp[c1]) : 0.0f;\n"
     << "      s0[0 + j] = (r0ok && c0 < N) ? (clamp(s0[0 + j] + m0 + float(brow0[c0]), lo, hi) * kLog2E) : -INFINITY;\n"
     << "      s0[4 + j] = (r1ok && c0 < N) ? (clamp(s0[4 + j] + m0 + float(brow1[c0]), lo, hi) * kLog2E) : -INFINITY;\n"
     << "      s1[0 + j] = (r0ok && c1 < N) ? (clamp(s1[0 + j] + m1 + float(brow0[c1]), lo, hi) * kLog2E) : -INFINITY;\n"
     << "      s1[4 + j] = (r1ok && c1 < N) ? (clamp(s1[4 + j] + m1 + float(brow1[c1]), lo, hi) * kLog2E) : -INFINITY;\n"
     << "    }\n"
     << "  }\n"
     << "  float m_new[2] = {row_m[0], row_m[1]};\n"
     << "  row_max_reduce(s0, s1, m_new);\n"
     << "  float alpha[2];\n"
     << "  for (short i = 0; i < 2; ++i) {\n"
     << "    alpha[i] = isinf(m_new[i]) ? 0.0f : fast::exp2(row_m[i] - m_new[i]);\n"
     << "    row_m[i] = m_new[i];\n"
     << "    row_l[i] *= alpha[i];\n"
     << "  }\n"
     << "  frag_f32 p0, p1;\n"
     << "  frag_bf16 pb0, pb1;\n"
     << "  for (short i = 0; i < 2; ++i) {\n"
     << "    float mi = m_new[i], ai = alpha[i];\n"
     << "    for (short j = 0; j < 4; ++j) {\n"
     << "      of0[i * 4 + j] *= ai; of1[i * 4 + j] *= ai;\n"
     << "      float e0 = isinf(mi) ? 0.0f : fast::exp2(s0[i * 4 + j] - mi);\n"
     << "      float e1 = isinf(mi) ? 0.0f : fast::exp2(s1[i * 4 + j] - mi);\n"
     << "      p0[i * 4 + j] = e0; pb0[i * 4 + j] = bf16(e0);\n"
     << "      p1[i * 4 + j] = e1; pb1[i * 4 + j] = bf16(e1);\n"
     << "    }\n"
     << "  }\n"
     << "  row_sum_reduce(p0, p1, row_l);\n"
     << "  frag_bf16 v00, v01, v10, v11;\n"
     << "  if (k_full) {\n"
     << "    load_frag_fast(v00, Vp, k0, 0, ld, sc); load_frag_fast(v01, Vp, k0, 16, ld, sc);\n"
     << "    load_frag_fast(v10, Vp, k0 + 16, 0, ld, sc); load_frag_fast(v11, Vp, k0 + 16, 16, ld, sc);\n"
     << "  } else {\n"
     << "    load_frag_rows(v00, Vp, k0, 0, N, ld, sc); load_frag_rows(v01, Vp, k0, 16, N, ld, sc);\n"
     << "    load_frag_rows(v10, Vp, k0 + 16, 0, N, ld, sc); load_frag_rows(v11, Vp, k0 + 16, 16, N, ld, sc);\n"
     << "  }\n"
     << "  nax_mma_16x32x16<false>(of0, of1, pb0, v00, v01);\n"
     << "  nax_mma_16x32x16<false>(of0, of1, pb1, v10, v11);\n"
     << "}\n"
     << "for (short i = 0; i < 2; ++i) {\n"
     << "  float inv = (row_l[i] > 0.0f) ? (1.0f / row_l[i]) : 0.0f;\n"
     << "  for (short j = 0; j < 4; ++j) { of0[i * 4 + j] *= inv; of1[i * 4 + j] *= inv; }\n"
     << "  int r = q0 + sc.y + i * 8;\n"
     << "  if (sc.x == 0 && r < N) Lp[r] = (row_l[i] > 0.0f) ? (row_m[i] + log2(row_l[i])) : -INFINITY;\n"
     << "}\n"
     << "store_frag_rows(of0, Yp, q0, 0, N, ld, sc);\n"
     << "store_frag_rows(of1, Yp, q0, 16, N, ld, sc);\n";
  return ss.str();
}

const std::string kBwdDrowBody = R"MSL(
const uint B = uint(G_shape[0]), N = uint(G_shape[1]), H = uint(G_shape[2]);
const uint total = B * N * H;
const uint idx = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup;
if (idx >= total) return;
const uint lane = thread_index_in_simdgroup;
const long base = long(idx) * 32;
float v = float(G[base + lane]) * float(Y[base + lane]);
float s = simd_sum(v);
if (lane == 0) {
  uint h = idx % H;
  uint t = idx / H;
  uint n = t % N;
  uint b = t / N;
  D[(long(b) * H + long(h)) * long(N) + n] = s;
}
)MSL";

std::string MakeBwdDqBody() {
  std::ostringstream ss;
  ss << "const int B = Q_shape[0], N = Q_shape[1], H = Q_shape[2];\n"
     << "const int ld = H * 32;\n"
     << "const int q0 = int(threadgroup_position_in_grid.x) * 16;\n"
     << "const int h = int(threadgroup_position_in_grid.y);\n"
     << "const int bg = int(threadgroup_position_in_grid.z);\n"
     << "const ushort lane = thread_index_in_simdgroup;\n"
     << "const ushort sg = simdgroup_index_in_threadgroup;\n"
     << "const ushort tid = sg * 32 + lane;\n"
     << "const int b = bg * " << kBgWarps << " + int(sg);\n"
     << "const bool b_ok = (b < B);\n"
     << "const short2 sc = nax_coord(lane);\n"
     << "const int b_clamped = b_ok ? b : 0;\n"
     << "const long bh_off = long(b_clamped) * long(N) * long(ld) + long(h) * 32;\n"
     << "const long bhn_off = (long(b_clamped) * H + long(h)) * long(N);\n"
     << "const device bf16* Qp = Q + bh_off;\n"
     << "const device bf16* Kp = K + bh_off;\n"
     << "const device bf16* Vp = V + bh_off;\n"
     << "const device bf16* Gp = G + bh_off;\n"
     << "device bf16* dQp = dQ + bh_off;\n"
     << "const device float* Lp = L + bhn_off;\n"
     << "const device float* Dp = D + bhn_off;\n"
     << "const long mb = (mask_shape[0] == 1) ? 0 : long(b_clamped);\n"
     << "const device bf16* mp = mask + mb * long(N);\n"
     << "const device bf16* bp = bias + long(h) * long(N) * long(N);\n"
     << "device float* dBp = dBpart + (long(bg) * H + long(h)) * long(N) * long(N);\n"
     << "threadgroup float ds_smem[" << (kBgWarps * 512) << "];\n"
     << "frag_bf16 qf0, qf1, gf0, gf1;\n"
     << "const bool q_full = (q0 + 16 <= N);\n"
     << "if (b_ok) {\n"
     << "  if (q_full) {\n"
     << "    load_frag_fast(qf0, Qp, q0, 0, ld, sc); load_frag_fast(qf1, Qp, q0, 16, ld, sc);\n"
     << "    load_frag_fast(gf0, Gp, q0, 0, ld, sc); load_frag_fast(gf1, Gp, q0, 16, ld, sc);\n"
     << "  } else {\n"
     << "    load_frag_rows(qf0, Qp, q0, 0, N, ld, sc); load_frag_rows(qf1, Qp, q0, 16, N, ld, sc);\n"
     << "    load_frag_rows(gf0, Gp, q0, 0, N, ld, sc); load_frag_rows(gf1, Gp, q0, 16, N, ld, sc);\n"
     << "  }\n"
     << "}\n"
     << "const int r0 = q0 + sc.y, r1 = r0 + 8;\n"
     << "const bool r0ok = b_ok && (r0 < N), r1ok = b_ok && (r1 < N);\n"
     << "float l_row[2] = {r0ok ? Lp[r0] : -INFINITY, r1ok ? Lp[r1] : -INFINITY};\n"
     << "float d_row[2] = {r0ok ? Dp[r0] : 0.0f, r1ok ? Dp[r1] : 0.0f};\n"
     << "const device bf16* brow0 = bp + long(r0ok ? r0 : 0) * long(N);\n"
     << "const device bf16* brow1 = bp + long(r1ok ? r1 : 0) * long(N);\n"
     << "frag_f32 dqf0 = frag_f32(0.0f), dqf1 = frag_f32(0.0f);\n"
     << "const float lo = -1.0e8f, hi = 1.0e8f;\n"
     << "const int smem_base = int(sg) * 512;\n"
     << "for (int k0 = 0; k0 < N; k0 += 32) {\n"
     << "  const bool k_full = (k0 + 32 <= N);\n"
     << "  if (b_ok) {\n"
     << "    frag_bf16 k00, k01, k10, k11, v00, v01, v10, v11;\n"
     << "    if (k_full) {\n"
     << "      load_frag_fast(k00, Kp, k0, 0, ld, sc); load_frag_fast(k10, Kp, k0 + 16, 0, ld, sc);\n"
     << "      load_frag_fast(k01, Kp, k0, 16, ld, sc); load_frag_fast(k11, Kp, k0 + 16, 16, ld, sc);\n"
     << "      load_frag_fast(v00, Vp, k0, 0, ld, sc); load_frag_fast(v10, Vp, k0 + 16, 0, ld, sc);\n"
     << "      load_frag_fast(v01, Vp, k0, 16, ld, sc); load_frag_fast(v11, Vp, k0 + 16, 16, ld, sc);\n"
     << "    } else {\n"
     << "      load_frag_rows(k00, Kp, k0, 0, N, ld, sc); load_frag_rows(k10, Kp, k0 + 16, 0, N, ld, sc);\n"
     << "      load_frag_rows(k01, Kp, k0, 16, N, ld, sc); load_frag_rows(k11, Kp, k0 + 16, 16, N, ld, sc);\n"
     << "      load_frag_rows(v00, Vp, k0, 0, N, ld, sc); load_frag_rows(v10, Vp, k0 + 16, 0, N, ld, sc);\n"
     << "      load_frag_rows(v01, Vp, k0, 16, N, ld, sc); load_frag_rows(v11, Vp, k0 + 16, 16, N, ld, sc);\n"
     << "    }\n"
     << "    frag_f32 s0 = frag_f32(0.0f), s1 = frag_f32(0.0f);\n"
     << "    nax_mma_16x32x16<true>(s0, s1, qf0, k00, k10);\n"
     << "    nax_mma_16x32x16<true>(s0, s1, qf1, k01, k11);\n"
     << "    frag_f32 dp0 = frag_f32(0.0f), dp1 = frag_f32(0.0f);\n"
     << "    nax_mma_16x32x16<true>(dp0, dp1, gf0, v00, v10);\n"
     << "    nax_mma_16x32x16<true>(dp0, dp1, gf1, v01, v11);\n"
     << "    frag_bf16 ds0, ds1;\n"
     << "    for (short i = 0; i < 2; ++i) {\n"
     << "      bool rok = (i == 0) ? r0ok : r1ok;\n"
     << "      float li = l_row[i], di = d_row[i];\n"
     << "      const device bf16* brow = (i == 0) ? brow0 : brow1;\n"
     << "      int sr_off = smem_base + (sc.y + i * 8) * 32 + sc.x;\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        int c0 = k0 + sc.x + j, c1 = c0 + 16;\n"
     << "        float dsv0 = 0.0f, dsv1 = 0.0f;\n"
     << "        if (rok && c0 < N && !isinf(li)) {\n"
     << "          float z = s0[i * 4 + j] + float(mp[c0]) + float(brow[c0]);\n"
     << "          float c = clamp(z, lo, hi);\n"
     << "          float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "          dsv0 = fast::exp2(c * kLog2E - li) * (dp0[i * 4 + j] - di) * cd;\n"
     << "        }\n"
     << "        if (rok && c1 < N && !isinf(li)) {\n"
     << "          float z = s1[i * 4 + j] + float(mp[c1]) + float(brow[c1]);\n"
     << "          float c = clamp(z, lo, hi);\n"
     << "          float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "          dsv1 = fast::exp2(c * kLog2E - li) * (dp1[i * 4 + j] - di) * cd;\n"
     << "        }\n"
     << "        ds0[i * 4 + j] = bf16(dsv0);\n"
     << "        ds1[i * 4 + j] = bf16(dsv1);\n"
     << "        ds_smem[sr_off + j] = dsv0;\n"
     << "        ds_smem[sr_off + 16 + j] = dsv1;\n"
     << "      }\n"
     << "    }\n"
     << "    nax_mma_16x32x16<false>(dqf0, dqf1, ds0, k00, k01);\n"
     << "    nax_mma_16x32x16<false>(dqf0, dqf1, ds1, k10, k11);\n"
     << "  } else {\n"
     << "    for (short i = 0; i < 2; ++i) {\n"
     << "      int sr_off = smem_base + (sc.y + i * 8) * 32 + sc.x;\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        ds_smem[sr_off + j] = 0.0f;\n"
     << "        ds_smem[sr_off + 16 + j] = 0.0f;\n"
     << "      }\n"
     << "    }\n"
     << "  }\n"
     << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "  for (int idx = int(tid); idx < 512; idx += " << (kBgWarps * 32) << ") {\n"
     << "    float sum = 0.0f;\n"
     << "    for (int g = 0; g < " << kBgWarps << "; ++g) sum += ds_smem[g * 512 + idx];\n"
     << "    int gr = q0 + (idx >> 5), gc = k0 + (idx & 31);\n"
     << "    if (gr < N && gc < N) dBp[long(gr) * long(N) + gc] = sum;\n"
     << "  }\n"
     << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "}\n"
     << "if (b_ok) {\n"
     << "  store_frag_rows(dqf0, dQp, q0, 0, N, ld, sc);\n"
     << "  store_frag_rows(dqf1, dQp, q0, 16, N, ld, sc);\n"
     << "}\n";
  return ss.str();
}

const std::string kReduceBiasBody = R"MSL(
const long nbg = long(dBpart_shape[0]);
const long plane = long(dBpart_shape[1]) * long(dBpart_shape[2]) * long(dBpart_shape[3]);
const long idx = long(thread_position_in_grid.x);
if (idx >= plane) return;
float acc = 0.0f;
for (long g = 0; g < nbg; ++g) {
  acc += dBpart[g * plane + idx];
}
dBias[idx] = bfloat16_t(acc);
)MSL";

std::string MakeBwdDkvBody() {
  std::ostringstream ss;
  ss << "const int N = Q_shape[1], H = Q_shape[2];\n"
     << "const int ld = H * 32;\n"
     << "const int b = int(threadgroup_position_in_grid.z);\n"
     << "const int h = int(threadgroup_position_in_grid.y);\n"
     << "const int k_block = int(threadgroup_position_in_grid.x);\n"
     << "const ushort lane = thread_index_in_simdgroup;\n"
     << "const ushort sg = simdgroup_index_in_threadgroup;\n"
     << "const int k0 = (k_block * " << kDkvWarps << " + int(sg)) * 16;\n"
     << "if (k0 >= N) return;\n"
     << "const short2 sc = nax_coord(lane);\n"
     << "const long bh_off = long(b) * long(N) * long(ld) + long(h) * 32;\n"
     << "const long bhn_off = (long(b) * H + long(h)) * long(N);\n"
     << "const device bf16* Qp = Q + bh_off;\n"
     << "const device bf16* Kp = K + bh_off;\n"
     << "const device bf16* Vp = V + bh_off;\n"
     << "const device bf16* Gp = G + bh_off;\n"
     << "device bf16* dKp = dK + bh_off;\n"
     << "device bf16* dVp = dV + bh_off;\n"
     << "const device float* Lp = L + bhn_off;\n"
     << "const device float* Dp = D + bhn_off;\n"
     << "const long mb = (mask_shape[0] == 1) ? 0 : long(b);\n"
     << "const device bf16* mp = mask + mb * long(N);\n"
     << "const device bf16* btp = biasT + long(h) * long(N) * long(N);\n"
     << "frag_bf16 kf0, kf1, vf0, vf1;\n"
     << "const bool k_full = (k0 + 16 <= N);\n"
     << "if (k_full) {\n"
     << "  load_frag_fast(kf0, Kp, k0, 0, ld, sc); load_frag_fast(kf1, Kp, k0, 16, ld, sc);\n"
     << "  load_frag_fast(vf0, Vp, k0, 0, ld, sc); load_frag_fast(vf1, Vp, k0, 16, ld, sc);\n"
     << "} else {\n"
     << "  load_frag_rows(kf0, Kp, k0, 0, N, ld, sc); load_frag_rows(kf1, Kp, k0, 16, N, ld, sc);\n"
     << "  load_frag_rows(vf0, Vp, k0, 0, N, ld, sc); load_frag_rows(vf1, Vp, k0, 16, N, ld, sc);\n"
     << "}\n"
     << "const int kr0 = k0 + sc.y, kr1 = kr0 + 8;\n"
     << "const bool kr0ok = (kr0 < N), kr1ok = (kr1 < N);\n"
     << "float mk[2] = {kr0ok ? float(mp[kr0]) : -1.0e9f, kr1ok ? float(mp[kr1]) : -1.0e9f};\n"
     << "const device bf16* btrow0 = btp + long(kr0ok ? kr0 : 0) * long(N);\n"
     << "const device bf16* btrow1 = btp + long(kr1ok ? kr1 : 0) * long(N);\n"
     << "frag_f32 dkf0 = frag_f32(0.0f), dkf1 = frag_f32(0.0f);\n"
     << "frag_f32 dvf0 = frag_f32(0.0f), dvf1 = frag_f32(0.0f);\n"
     << "const float lo = -1.0e8f, hi = 1.0e8f;\n"
     << "for (int q0 = 0; q0 < N; q0 += 32) {\n"
     << "  const bool q_full = (q0 + 32 <= N);\n"
     << "  frag_bf16 q00, q01, q10, q11, g00, g01, g10, g11;\n"
     << "  if (q_full) {\n"
     << "    load_frag_fast(q00, Qp, q0, 0, ld, sc); load_frag_fast(q10, Qp, q0 + 16, 0, ld, sc);\n"
     << "    load_frag_fast(q01, Qp, q0, 16, ld, sc); load_frag_fast(q11, Qp, q0 + 16, 16, ld, sc);\n"
     << "    load_frag_fast(g00, Gp, q0, 0, ld, sc); load_frag_fast(g10, Gp, q0 + 16, 0, ld, sc);\n"
     << "    load_frag_fast(g01, Gp, q0, 16, ld, sc); load_frag_fast(g11, Gp, q0 + 16, 16, ld, sc);\n"
     << "  } else {\n"
     << "    load_frag_rows(q00, Qp, q0, 0, N, ld, sc); load_frag_rows(q10, Qp, q0 + 16, 0, N, ld, sc);\n"
     << "    load_frag_rows(q01, Qp, q0, 16, N, ld, sc); load_frag_rows(q11, Qp, q0 + 16, 16, N, ld, sc);\n"
     << "    load_frag_rows(g00, Gp, q0, 0, N, ld, sc); load_frag_rows(g10, Gp, q0 + 16, 0, N, ld, sc);\n"
     << "    load_frag_rows(g01, Gp, q0, 16, N, ld, sc); load_frag_rows(g11, Gp, q0 + 16, 16, N, ld, sc);\n"
     << "  }\n"
     << "  frag_f32 st0 = frag_f32(0.0f), st1 = frag_f32(0.0f);\n"
     << "  nax_mma_16x32x16<true>(st0, st1, kf0, q00, q10);\n"
     << "  nax_mma_16x32x16<true>(st0, st1, kf1, q01, q11);\n"
     << "  frag_f32 dpt0 = frag_f32(0.0f), dpt1 = frag_f32(0.0f);\n"
     << "  nax_mma_16x32x16<true>(dpt0, dpt1, vf0, g00, g10);\n"
     << "  nax_mma_16x32x16<true>(dpt0, dpt1, vf1, g01, g11);\n"
     << "  frag_bf16 pt0, pt1, dst0, dst1;\n"
     << "  float l0[4], d0[4], l1[4], d1[4];\n"
     << "  for (short j = 0; j < 4; ++j) {\n"
     << "    int cq0 = q0 + sc.x + j, cq1 = cq0 + 16;\n"
     << "    l0[j] = (cq0 < N) ? Lp[cq0] : -INFINITY;\n"
     << "    d0[j] = (cq0 < N) ? Dp[cq0] : 0.0f;\n"
     << "    l1[j] = (cq1 < N) ? Lp[cq1] : -INFINITY;\n"
     << "    d1[j] = (cq1 < N) ? Dp[cq1] : 0.0f;\n"
     << "  }\n"
     << "  for (short i = 0; i < 2; ++i) {\n"
     << "    bool kok = (i == 0) ? kr0ok : kr1ok;\n"
     << "    float mki = mk[i];\n"
     << "    const device bf16* btrow = (i == 0) ? btrow0 : btrow1;\n"
     << "    for (short j = 0; j < 4; ++j) {\n"
     << "      int cq0 = q0 + sc.x + j, cq1 = cq0 + 16;\n"
     << "      if (kok && cq0 < N && !isinf(l0[j])) {\n"
     << "        float z = st0[i * 4 + j] + mki + float(btrow[cq0]);\n"
     << "        float c = clamp(z, lo, hi);\n"
     << "        float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "        float p = fast::exp2(c * kLog2E - l0[j]);\n"
     << "        pt0[i * 4 + j] = bf16(p);\n"
     << "        dst0[i * 4 + j] = bf16(p * (dpt0[i * 4 + j] - d0[j]) * cd);\n"
     << "      } else { pt0[i * 4 + j] = bf16(0.0f); dst0[i * 4 + j] = bf16(0.0f); }\n"
     << "      if (kok && cq1 < N && !isinf(l1[j])) {\n"
     << "        float z = st1[i * 4 + j] + mki + float(btrow[cq1]);\n"
     << "        float c = clamp(z, lo, hi);\n"
     << "        float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "        float p = fast::exp2(c * kLog2E - l1[j]);\n"
     << "        pt1[i * 4 + j] = bf16(p);\n"
     << "        dst1[i * 4 + j] = bf16(p * (dpt1[i * 4 + j] - d1[j]) * cd);\n"
     << "      } else { pt1[i * 4 + j] = bf16(0.0f); dst1[i * 4 + j] = bf16(0.0f); }\n"
     << "    }\n"
     << "  }\n"
     << "  nax_mma_16x32x16<false>(dvf0, dvf1, pt0, g00, g01);\n"
     << "  nax_mma_16x32x16<false>(dvf0, dvf1, pt1, g10, g11);\n"
     << "  nax_mma_16x32x16<false>(dkf0, dkf1, dst0, q00, q01);\n"
     << "  nax_mma_16x32x16<false>(dkf0, dkf1, dst1, q10, q11);\n"
     << "}\n"
     << "store_frag_rows(dkf0, dKp, k0, 0, N, ld, sc);\n"
     << "store_frag_rows(dkf1, dKp, k0, 16, N, ld, sc);\n"
     << "store_frag_rows(dvf0, dVp, k0, 0, N, ld, sc);\n"
     << "store_frag_rows(dvf1, dVp, k0, 16, N, ld, sc);\n";
  return ss.str();
}

struct Kernels {
  mx::fast::CustomKernelFunction fwd, drow, dq, dkv, db;
};

const Kernels& GetKernels() {
  static Kernels* k = [] {
    auto* ks = new Kernels();
    ks->fwd = mx::fast::metal_kernel(
        "fbc_nax_flash_tri_fwd", {"Q", "K", "V", "mask", "bias"}, {"Y", "L"},
        MakeFwdBody(), kNaxHeader, true, false);
    ks->drow = mx::fast::metal_kernel(
        "fbc_nax_flash_tri_drow", {"G", "Y"}, {"D"},
        kBwdDrowBody, "", true, false);
    ks->dq = mx::fast::metal_kernel(
        "fbc_nax_flash_tri_bwd_dq",
        {"Q", "K", "V", "G", "L", "D", "mask", "bias"}, {"dQ", "dBpart"},
        MakeBwdDqBody(), kNaxHeader, true, false);
    ks->dkv = mx::fast::metal_kernel(
        "fbc_nax_flash_tri_bwd_dkv",
        {"Q", "K", "V", "G", "L", "D", "mask", "biasT"}, {"dK", "dV"},
        MakeBwdDkvBody(), kNaxHeader, true, false);
    ks->db = mx::fast::metal_kernel(
        "fbc_nax_flash_tri_bwd_db", {"dBpart"}, {"dBias"},
        kReduceBiasBody, "", true, false);
    return ks;
  }();
  return *k;
}

}  // namespace

std::vector<mx::array> FlashTriAttnForward(const std::vector<mx::array>& xs) {
  const auto& k = GetKernels();
  const mx::array& Q = xs[0];
  const int B = Q.shape(0), N = Q.shape(1), H = Q.shape(2), D = Q.shape(3);
  const int BQ = 16 * kFwdWarps;
  const int nblocks = (N + BQ - 1) / BQ;
  return k.fwd(xs, {{B, N, H, D}, {B, H, N}}, {mx::bfloat16, mx::float32},
               {nblocks * kFwdWarps * 32, H, B}, {kFwdWarps * 32, 1, 1},
               {}, std::nullopt, false, {});
}

std::vector<mx::array> FlashTriAttnBackward(const std::vector<mx::array>& xs) {
  const auto& k = GetKernels();
  // xs: Q, K, V, Y, L, G, mask, bias
  const mx::array& Q = xs[0];
  const mx::array& K = xs[1];
  const mx::array& V = xs[2];
  const mx::array& Y = xs[3];
  const mx::array& L = xs[4];
  const mx::array& G = xs[5];
  const mx::array& mask = xs[6];
  const mx::array& bias = xs[7];

  const int B = Q.shape(0), N = Q.shape(1), H = Q.shape(2), D = Q.shape(3);
  const int nblocks = (N + 16 * kDkvWarps - 1) / (16 * kDkvWarps);
  const int nq16 = (N + 15) / 16;
  const int nbg = (B + kBgWarps - 1) / kBgWarps;
  const int drow_tgs = (B * N * H + 7) / 8;
  const int plane = H * N * N;

  auto Drow = k.drow({G, Y}, {{B, H, N}}, {mx::float32},
                     {drow_tgs * 256, 1, 1}, {256, 1, 1},
                     {}, std::nullopt, false, {})[0];
  auto biasT = mx::contiguous(mx::swapaxes(bias, -1, -2));
  auto dq_db = k.dq({Q, K, V, G, L, Drow, mask, bias},
                    {{B, N, H, D}, {nbg, H, N, N}},
                    {mx::bfloat16, mx::float32},
                    {nq16 * kBgWarps * 32, H, nbg}, {kBgWarps * 32, 1, 1},
                    {}, std::nullopt, false, {});
  auto dkv = k.dkv({Q, K, V, G, L, Drow, mask, biasT},
                   {{B, N, H, D}, {B, N, H, D}},
                   {mx::bfloat16, mx::bfloat16},
                   {nblocks * kDkvWarps * 32, H, B}, {kDkvWarps * 32, 1, 1},
                   {}, std::nullopt, false, {});
  auto dBias = k.db({dq_db[1]}, {{H, N, N}}, {mx::bfloat16},
                    {((plane + 255) / 256) * 256, 1, 1}, {256, 1, 1},
                    {}, std::nullopt, false, {})[0];
  return {dq_db[0], dkv[0], dkv[1], dBias};
}

}  // namespace metaljax

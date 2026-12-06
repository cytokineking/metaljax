// Native M5 NAX Flash Triangle Attention v6 (Forward + Deterministic Backward)
// using Metal 4 MPP mpp::tensor_ops::matmul2d (bfloat16 -> float).
// Supports both D=32 (Evoformer/ExtraMSA) and D=16 (TemplateEmbedding),
// vectorized 64-bit bf16x4 loads/stores, BF16 dBpart + bf16 bias reduction,
// exact separate {row_m, inv_row_sum} normalizer (no ULP loss on all-masked rows),
// and fused QKVG + Sigmoid-Gate self-attention (1 GEMM fwd, 1 GEMM bwd).
#include "flash_tri_attn.h"

#include <cctype>
#include <cstdlib>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

#include <sys/utsname.h>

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
using bf16x4 = vec<bf16, 4>;
using frag_f32 = vec<float, 8>;
using frag_bf16 = vec<bf16, 8>;

constant float kLog2E = 1.4426950408889634f;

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
      16, 16, 32, false, trans_b, true,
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

// Forward body generator: qkvg=false takes Q,K,V[B,N,H,D]; qkvg=true takes QKVG[B,N,4,H,D] + gb[H,D]
std::string MakeFwdBody(int D, bool qkvg) {
  std::ostringstream ss;
  if (qkvg) {
    ss << "const int N = QKVG_shape[1], H = QKVG_shape[3];\n"
       << "const int hd = H * " << D << ";\n"
       << "const int ld = 4 * hd;\n";
  } else {
    ss << "const int N = Q_shape[1], H = Q_shape[2];\n"
       << "const int hd = H * " << D << ";\n"
       << "const int ld = hd;\n";
  }
  ss << "const int b = int(threadgroup_position_in_grid.z);\n"
     << "const int h = int(threadgroup_position_in_grid.y);\n"
     << "const int q_block = int(threadgroup_position_in_grid.x);\n"
     << "const ushort lane = thread_index_in_simdgroup;\n"
     << "const ushort sg = simdgroup_index_in_threadgroup;\n"
     << "const int q0 = (q_block * " << kFwdWarps << " + int(sg)) * 16;\n"
     << "if (q0 >= N) return;\n"
     << "const short2 sc = nax_coord(lane);\n";
  if (qkvg) {
    ss << "const long base_b = long(b) * long(N) * long(ld) + long(h) * " << D << ";\n"
       << "const device bf16* Qp = QKVG + base_b;\n"
       << "const device bf16* Kp = QKVG + base_b + hd;\n"
       << "const device bf16* Vp = QKVG + base_b + 2 * hd;\n"
       << "const device bf16* Gatep = QKVG + base_b + 3 * hd;\n"
       << "const device bf16* gbp = gb + long(h) * " << D << ";\n"
       << "device bf16* Yp = Y + long(b) * long(N) * long(hd) + long(h) * " << D << ";\n";
  } else {
    ss << "const long bh_off = long(b) * long(N) * long(ld) + long(h) * " << D << ";\n"
       << "const device bf16* Qp = Q + bh_off;\n"
       << "const device bf16* Kp = K + bh_off;\n"
       << "const device bf16* Vp = V + bh_off;\n"
       << "device bf16* Yp = Y + bh_off;\n";
  }
  ss << "device float* Lp = L + (long(b) * H + long(h)) * long(N) * 2;\n"
     << "const long mb = (mask_shape[0] == 1) ? 0 : long(b);\n"
     << "const device bf16* mp = mask + mb * long(N);\n"
     << "const device bf16* bp = bias + long(h) * long(N) * long(N);\n"
     << "frag_bf16 qf0" << (D == 32 ? ", qf1" : "") << ";\n"
     << "const bool q_full = (q0 + 16 <= N);\n"
     << "if (q_full) {\n"
     << "  load_frag_vec(qf0, Qp, q0, 0, ld, sc);\n"
     << (D == 32 ? "  load_frag_vec(qf1, Qp, q0, 16, ld, sc);\n" : "")
     << "} else {\n"
     << "  load_frag_rows(qf0, Qp, q0, 0, N, ld, sc);\n"
     << (D == 32 ? "  load_frag_rows(qf1, Qp, q0, 16, N, ld, sc);\n" : "")
     << "}\n"
     << "frag_f32 of0 = frag_f32(0.0f)" << (D == 32 ? ", of1 = frag_f32(0.0f)" : "") << ";\n"
     << "float row_m[2] = {-INFINITY, -INFINITY};\n"
     << "float row_l[2] = {0.0f, 0.0f};\n"
     << "const float lo = -1.0e8f, hi = 1.0e8f;\n"
     << "const int r0 = q0 + sc.y, r1 = r0 + 8;\n"
     << "const bool r0ok = (r0 < N), r1ok = (r1 < N);\n"
     << "const device bf16* brow0 = bp + long(r0ok ? r0 : 0) * long(N);\n"
     << "const device bf16* brow1 = bp + long(r1ok ? r1 : 0) * long(N);\n"
     << "for (int k0 = 0; k0 < N; k0 += 32) {\n"
     << "  const bool k_full = (k0 + 32 <= N);\n"
     << "  frag_bf16 k00, k10" << (D == 32 ? ", k01, k11" : "") << ";\n"
     << "  if (k_full) {\n"
     << "    load_frag_vec(k00, Kp, k0, 0, ld, sc); load_frag_vec(k10, Kp, k0 + 16, 0, ld, sc);\n"
     << (D == 32 ? "    load_frag_vec(k01, Kp, k0, 16, ld, sc); load_frag_vec(k11, Kp, k0 + 16, 16, ld, sc);\n" : "")
     << "  } else {\n"
     << "    load_frag_rows(k00, Kp, k0, 0, N, ld, sc); load_frag_rows(k10, Kp, k0 + 16, 0, N, ld, sc);\n"
     << (D == 32 ? "    load_frag_rows(k01, Kp, k0, 16, N, ld, sc); load_frag_rows(k11, Kp, k0 + 16, 16, N, ld, sc);\n" : "")
     << "  }\n"
     << "  frag_f32 s0 = frag_f32(0.0f), s1 = frag_f32(0.0f);\n"
     << "  nax_mma_16x32x16<true>(s0, s1, qf0, k00, k10);\n"
     << (D == 32 ? "  nax_mma_16x32x16<true>(s0, s1, qf1, k01, k11);\n" : "")
     << "  if (q_full && k_full) {\n"
     << "    const int c0b = k0 + sc.x, c1b = c0b + 16;\n"
     << "    for (short j = 0; j < 4; ++j) {\n"
     << "      float m0 = float(mp[c0b + j]), m1 = float(mp[c1b + j]);\n"
     << "      s0[0 + j] = clamp(s0[0 + j] + m0 + float(brow0[c0b + j]), lo, hi);\n"
     << "      s0[4 + j] = clamp(s0[4 + j] + m0 + float(brow1[c0b + j]), lo, hi);\n"
     << "      s1[0 + j] = clamp(s1[0 + j] + m1 + float(brow0[c1b + j]), lo, hi);\n"
     << "      s1[4 + j] = clamp(s1[4 + j] + m1 + float(brow1[c1b + j]), lo, hi);\n"
     << "    }\n"
     << "  } else {\n"
     << "    for (short j = 0; j < 4; ++j) {\n"
     << "      int c0 = k0 + sc.x + j, c1 = c0 + 16;\n"
     << "      float m0 = (c0 < N) ? float(mp[c0]) : 0.0f;\n"
     << "      float m1 = (c1 < N) ? float(mp[c1]) : 0.0f;\n"
     << "      s0[0 + j] = (r0ok && c0 < N) ? clamp(s0[0 + j] + m0 + float(brow0[c0]), lo, hi) : -INFINITY;\n"
     << "      s0[4 + j] = (r1ok && c0 < N) ? clamp(s0[4 + j] + m0 + float(brow1[c0]), lo, hi) : -INFINITY;\n"
     << "      s1[0 + j] = (r0ok && c1 < N) ? clamp(s1[0 + j] + m1 + float(brow0[c1]), lo, hi) : -INFINITY;\n"
     << "      s1[4 + j] = (r1ok && c1 < N) ? clamp(s1[4 + j] + m1 + float(brow1[c1]), lo, hi) : -INFINITY;\n"
     << "    }\n"
     << "  }\n"
     << "  float m_new[2] = {row_m[0], row_m[1]};\n"
     << "  row_max_reduce(s0, s1, m_new);\n"
     << "  float alpha[2];\n"
     << "  for (short i = 0; i < 2; ++i) {\n"
     << "    alpha[i] = (isinf(m_new[i]) || isinf(row_m[i])) ? 0.0f : fast::exp2((row_m[i] - m_new[i]) * kLog2E);\n"
     << "    row_m[i] = m_new[i]; row_l[i] *= alpha[i];\n"
     << "  }\n"
     << "  frag_f32 p0, p1; frag_bf16 pb0, pb1;\n"
     << "  for (short i = 0; i < 2; ++i) {\n"
     << "    float mi = m_new[i], ai = alpha[i];\n"
     << "    for (short j = 0; j < 4; ++j) {\n"
     << "      of0[i * 4 + j] *= ai;\n"
     << (D == 32 ? "      of1[i * 4 + j] *= ai;\n" : "")
     << "      float e0 = (isinf(mi) || isinf(s0[i * 4 + j])) ? 0.0f : fast::exp2((s0[i * 4 + j] - mi) * kLog2E);\n"
     << "      float e1 = (isinf(mi) || isinf(s1[i * 4 + j])) ? 0.0f : fast::exp2((s1[i * 4 + j] - mi) * kLog2E);\n"
     << "      p0[i * 4 + j] = e0; pb0[i * 4 + j] = bf16(e0);\n"
     << "      p1[i * 4 + j] = e1; pb1[i * 4 + j] = bf16(e1);\n"
     << "    }\n"
     << "  }\n"
     << "  row_sum_reduce(p0, p1, row_l);\n"
     << "  frag_bf16 v00, v10" << (D == 32 ? ", v01, v11" : "") << ";\n"
     << "  if (k_full) {\n"
     << "    load_frag_vec(v00, Vp, k0, 0, ld, sc); load_frag_vec(v10, Vp, k0 + 16, 0, ld, sc);\n"
     << (D == 32 ? "    load_frag_vec(v01, Vp, k0, 16, ld, sc); load_frag_vec(v11, Vp, k0 + 16, 16, ld, sc);\n" : "")
     << "  } else {\n"
     << "    load_frag_rows(v00, Vp, k0, 0, N, ld, sc); load_frag_rows(v10, Vp, k0 + 16, 0, N, ld, sc);\n"
     << (D == 32 ? "    load_frag_rows(v01, Vp, k0, 16, N, ld, sc); load_frag_rows(v11, Vp, k0 + 16, 16, N, ld, sc);\n" : "")
     << "  }\n";
  if (D == 32) {
    ss << "  nax_mma_16x32x16<false>(of0, of1, pb0, v00, v01);\n"
       << "  nax_mma_16x32x16<false>(of0, of1, pb1, v10, v11);\n";
  } else {
    ss << "  nax_mma_16x16x32<false>(of0, pb0, pb1, v00, v10);\n";
  }
  ss << "}\n";
  if (qkvg) {
    ss << "frag_bf16 gtf0" << (D == 32 ? ", gtf1" : "") << ";\n"
       << "if (q_full) {\n"
       << "  load_frag_vec(gtf0, Gatep, q0, 0, ld, sc);\n"
       << (D == 32 ? "  load_frag_vec(gtf1, Gatep, q0, 16, ld, sc);\n" : "")
       << "} else {\n"
       << "  load_frag_rows(gtf0, Gatep, q0, 0, N, ld, sc);\n"
       << (D == 32 ? "  load_frag_rows(gtf1, Gatep, q0, 16, N, ld, sc);\n" : "")
       << "}\n"
       << "const bf16x4 gb0 = *(const device bf16x4*)(gbp + sc.x);\n"
       << (D == 32 ? "const bf16x4 gb1 = *(const device bf16x4*)(gbp + 16 + sc.x);\n" : "")
       << "for (short i = 0; i < 2; ++i) {\n"
       << "  float inv = (row_l[i] > 0.0f) ? (1.0f / row_l[i]) : 0.0f;\n"
       << "  for (short j = 0; j < 4; ++j) {\n"
       << "    float s0 = 1.0f / (1.0f + exp(-(float(gtf0[i * 4 + j]) + float(gb0[j]))));\n"
       << "    of0[i * 4 + j] = (of0[i * 4 + j] * inv) * s0;\n"
       << (D == 32 ? "    float s1 = 1.0f / (1.0f + exp(-(float(gtf1[i * 4 + j]) + float(gb1[j]))));\n    of1[i * 4 + j] = (of1[i * 4 + j] * inv) * s1;\n" : "")
       << "  }\n"
       << "  int r = q0 + sc.y + i * 8;\n"
       << "  if (sc.x == 0 && r < N) {\n"
       << "    Lp[2 * r] = (row_l[i] > 0.0f) ? row_m[i] : -INFINITY;\n"
       << "    Lp[2 * r + 1] = inv;\n"
       << "  }\n"
       << "}\n";
  } else {
    ss << "for (short i = 0; i < 2; ++i) {\n"
       << "  float inv = (row_l[i] > 0.0f) ? (1.0f / row_l[i]) : 0.0f;\n"
       << "  for (short j = 0; j < 4; ++j) { of0[i * 4 + j] *= inv;" << (D == 32 ? " of1[i * 4 + j] *= inv;" : "") << " }\n"
       << "  int r = q0 + sc.y + i * 8;\n"
       << "  if (sc.x == 0 && r < N) {\n"
       << "    Lp[2 * r] = (row_l[i] > 0.0f) ? row_m[i] : -INFINITY;\n"
       << "    Lp[2 * r + 1] = inv;\n"
       << "  }\n"
       << "}\n";
  }
  ss << "store_frag_rows(of0, Yp, q0, 0, N, hd, sc);\n"
     << (D == 32 ? "store_frag_rows(of1, Yp, q0, 16, N, hd, sc);\n" : "");
  return ss.str();
}

std::string MakeBwdDrowBody(int D, bool qkvg) {
  std::ostringstream ss;
  if (!qkvg) {
    ss << "const uint B = uint(G_shape[0]), N = uint(G_shape[1]), H = uint(G_shape[2]);\n"
       << "const uint total = B * N * H;\n"
       << "const uint idx = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup;\n"
       << "if (idx >= total) return;\n"
       << "const uint lane = thread_index_in_simdgroup;\n"
       << "const long base = long(idx) * " << D << ";\n"
       << "float v = (lane < " << D << "u) ? (float(G[base + lane]) * float(Y[base + lane])) : 0.0f;\n"
       << "float s = simd_sum(v);\n"
       << "if (lane == 0) {\n"
       << "  uint h = idx % H; uint t = idx / H; uint n = t % N; uint b = t / N;\n"
       << "  D[(long(b) * H + long(h)) * long(N) + n] = s;\n"
       << "}\n";
  } else {
    ss << "const uint B = uint(G_out_shape[0]), N = uint(G_out_shape[1]), H = uint(G_out_shape[2]);\n"
       << "const uint total = B * N * H;\n"
       << "const uint idx = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup;\n"
       << "if (idx >= total) return;\n"
       << "const uint lane = thread_index_in_simdgroup;\n"
       << "const uint h = idx % H; const uint bn = idx / H;\n"
       << "const long base = long(idx) * " << D << ";\n"
       << "const long hd = long(H) * " << D << ";\n"
       << "const long g_off = long(bn) * 4 * hd + 3 * hd + long(h) * " << D << ";\n"
       << "float v = 0.0f;\n"
       << "if (lane < " << D << "u) {\n"
       << "  float go = float(G_out[base + lane]);\n"
       << "  float yg = float(Y_gated[base + lane]);\n"
       << "  float gt = float(QKVG[g_off + lane]) + float(gb[long(h) * " << D << " + lane]);\n"
       << "  float sg = 1.0f / (1.0f + exp(-gt));\n"
       << "  v = go * yg;\n"
       << "  G_attn[base + lane] = bfloat16_t(go * sg);\n"
       << "  dGate[base + lane] = bfloat16_t(v * (1.0f - sg));\n"
       << "}\n"
       << "float s = simd_sum(v);\n"
       << "if (lane == 0) {\n"
       << "  uint n = bn % N; uint b = bn / N;\n"
       << "  D[(long(b) * H + long(h)) * long(N) + n] = s;\n"
       << "}\n";
  }
  return ss.str();
}

std::string MakeBwdDqBody(int D, bool qkvg) {
  std::ostringstream ss;
  if (qkvg) {
    ss << "const int B = QKVG_shape[0], N = QKVG_shape[1], H = QKVG_shape[3];\n"
       << "const int hd = H * " << D << "; const int ld = 4 * hd;\n";
  } else {
    ss << "const int B = Q_shape[0], N = Q_shape[1], H = Q_shape[2];\n"
       << "const int hd = H * " << D << "; const int ld = hd;\n";
  }
  ss << "const int q0 = int(threadgroup_position_in_grid.x) * 16;\n"
     << "const int h = int(threadgroup_position_in_grid.y);\n"
     << "const int bg = int(threadgroup_position_in_grid.z);\n"
     << "const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = sg * 32 + lane;\n"
     << "const int b = bg * " << kBgWarps << " + int(sg);\n"
     << "const bool b_ok = (b < B);\n"
     << "const short2 sc = nax_coord(lane);\n"
     << "const int b_clamped = b_ok ? b : 0;\n"
     << "const long bh_hd = long(b_clamped) * long(N) * long(hd) + long(h) * " << D << ";\n"
     << "const long bhn_off = (long(b_clamped) * H + long(h)) * long(N);\n";
  if (qkvg) {
    ss << "const long base_b = long(b_clamped) * long(N) * long(ld) + long(h) * " << D << ";\n"
       << "const device bf16* Qp = QKVG + base_b;\n"
       << "const device bf16* Kp = QKVG + base_b + hd;\n"
       << "const device bf16* Vp = QKVG + base_b + 2 * hd;\n";
  } else {
    ss << "const device bf16* Qp = Q + bh_hd;\n"
       << "const device bf16* Kp = K + bh_hd;\n"
       << "const device bf16* Vp = V + bh_hd;\n";
  }
  ss << "const device bf16* Gp = G + bh_hd;\n"
     << "device bf16* dQp = dQ + bh_hd;\n"
     << "const device float* Lp = L + bhn_off * 2; const device float* Dp = D + bhn_off;\n"
     << "const long mb = (mask_shape[0] == 1) ? 0 : long(b_clamped);\n"
     << "const device bf16* mp = mask + mb * long(N);\n"
     << "const device bf16* bp = bias + long(h) * long(N) * long(N);\n"
     << "device bf16* dBp = dBpart + (long(bg) * H + long(h)) * long(N) * long(N);\n"
     << "threadgroup float ds_smem[" << (kBgWarps * 512) << "];\n"
     << "frag_bf16 qf0, gf0" << (D == 32 ? ", qf1, gf1" : "") << ";\n"
     << "const bool q_full = (q0 + 16 <= N);\n"
     << "if (b_ok) {\n"
     << "  if (q_full) {\n"
     << "    load_frag_vec(qf0, Qp, q0, 0, ld, sc); load_frag_vec(gf0, Gp, q0, 0, hd, sc);\n"
     << (D == 32 ? "    load_frag_vec(qf1, Qp, q0, 16, ld, sc); load_frag_vec(gf1, Gp, q0, 16, hd, sc);\n" : "")
     << "  } else {\n"
     << "    load_frag_rows(qf0, Qp, q0, 0, N, ld, sc); load_frag_rows(gf0, Gp, q0, 0, N, hd, sc);\n"
     << (D == 32 ? "    load_frag_rows(qf1, Qp, q0, 16, N, ld, sc); load_frag_rows(gf1, Gp, q0, 16, N, hd, sc);\n" : "")
     << "  }\n"
     << "}\n"
     << "const int r0 = q0 + sc.y, r1 = r0 + 8;\n"
     << "const bool r0ok = b_ok && (r0 < N), r1ok = b_ok && (r1 < N);\n"
     << "float lm_row[2] = {r0ok ? Lp[2 * r0] : -INFINITY, r1ok ? Lp[2 * r1] : -INFINITY};\n"
     << "float li_row[2] = {r0ok ? Lp[2 * r0 + 1] : 0.0f, r1ok ? Lp[2 * r1 + 1] : 0.0f};\n"
     << "float d_row[2] = {r0ok ? Dp[r0] : 0.0f, r1ok ? Dp[r1] : 0.0f};\n"
     << "const device bf16* brow0 = bp + long(r0ok ? r0 : 0) * long(N);\n"
     << "const device bf16* brow1 = bp + long(r1ok ? r1 : 0) * long(N);\n"
     << "frag_f32 dqf0 = frag_f32(0.0f)" << (D == 32 ? ", dqf1 = frag_f32(0.0f)" : "") << ";\n"
     << "const float lo = -1.0e8f, hi = 1.0e8f; const int smem_base = int(sg) * 512;\n"
     << "for (int k0 = 0; k0 < N; k0 += 32) {\n"
     << "  const bool k_full = (k0 + 32 <= N);\n"
     << "  if (b_ok) {\n"
     << "    frag_bf16 k00, k10, v00, v10" << (D == 32 ? ", k01, k11, v01, v11" : "") << ";\n"
     << "    if (k_full) {\n"
     << "      load_frag_vec(k00, Kp, k0, 0, ld, sc); load_frag_vec(k10, Kp, k0 + 16, 0, ld, sc);\n"
     << "      load_frag_vec(v00, Vp, k0, 0, ld, sc); load_frag_vec(v10, Vp, k0 + 16, 0, ld, sc);\n"
     << (D == 32 ? "      load_frag_vec(k01, Kp, k0, 16, ld, sc); load_frag_vec(k11, Kp, k0 + 16, 16, ld, sc);\n      load_frag_vec(v01, Vp, k0, 16, ld, sc); load_frag_vec(v11, Vp, k0 + 16, 16, ld, sc);\n" : "")
     << "    } else {\n"
     << "      load_frag_rows(k00, Kp, k0, 0, N, ld, sc); load_frag_rows(k10, Kp, k0 + 16, 0, N, ld, sc);\n"
     << "      load_frag_rows(v00, Vp, k0, 0, N, ld, sc); load_frag_rows(v10, Vp, k0 + 16, 0, N, ld, sc);\n"
     << (D == 32 ? "      load_frag_rows(k01, Kp, k0, 16, N, ld, sc); load_frag_rows(k11, Kp, k0 + 16, 16, N, ld, sc);\n      load_frag_rows(v01, Vp, k0, 16, N, ld, sc); load_frag_rows(v11, Vp, k0 + 16, 16, N, ld, sc);\n" : "")
     << "    }\n"
     << "    frag_f32 s0 = frag_f32(0.0f), s1 = frag_f32(0.0f);\n"
     << "    nax_mma_16x32x16<true>(s0, s1, qf0, k00, k10);\n"
     << (D == 32 ? "    nax_mma_16x32x16<true>(s0, s1, qf1, k01, k11);\n" : "")
     << "    frag_f32 dp0 = frag_f32(0.0f), dp1 = frag_f32(0.0f);\n"
     << "    nax_mma_16x32x16<true>(dp0, dp1, gf0, v00, v10);\n"
     << (D == 32 ? "    nax_mma_16x32x16<true>(dp0, dp1, gf1, v01, v11);\n" : "")
     << "    frag_bf16 ds0, ds1;\n"
     << "    for (short i = 0; i < 2; ++i) {\n"
     << "      bool rok = (i == 0) ? r0ok : r1ok; float lm = lm_row[i], li = li_row[i], di = d_row[i];\n"
     << "      const device bf16* brow = (i == 0) ? brow0 : brow1;\n"
     << "      int sr_off = smem_base + (sc.y + i * 8) * 32 + sc.x;\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        int c0 = k0 + sc.x + j, c1 = c0 + 16; float dsv0 = 0.0f, dsv1 = 0.0f;\n"
     << "        if (rok && c0 < N && li > 0.0f) {\n"
     << "          float z = s0[i * 4 + j] + float(mp[c0]) + float(brow[c0]); float c = clamp(z, lo, hi);\n"
     << "          float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "          dsv0 = (fast::exp2((c - lm) * kLog2E) * li) * (dp0[i * 4 + j] - di) * cd;\n"
     << "        }\n"
     << "        if (rok && c1 < N && li > 0.0f) {\n"
     << "          float z = s1[i * 4 + j] + float(mp[c1]) + float(brow[c1]); float c = clamp(z, lo, hi);\n"
     << "          float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "          dsv1 = (fast::exp2((c - lm) * kLog2E) * li) * (dp1[i * 4 + j] - di) * cd;\n"
     << "        }\n"
     << "        ds0[i * 4 + j] = bf16(dsv0); ds1[i * 4 + j] = bf16(dsv1);\n"
     << "        ds_smem[sr_off + j] = dsv0; ds_smem[sr_off + 16 + j] = dsv1;\n"
     << "      }\n"
     << "    }\n";
  if (D == 32) {
    ss << "    nax_mma_16x32x16<false>(dqf0, dqf1, ds0, k00, k01);\n"
       << "    nax_mma_16x32x16<false>(dqf0, dqf1, ds1, k10, k11);\n";
  } else {
    ss << "    nax_mma_16x16x32<false>(dqf0, ds0, ds1, k00, k10);\n";
  }
  ss << "  } else {\n"
     << "    for (short i = 0; i < 2; ++i) {\n"
     << "      int sr_off = smem_base + (sc.y + i * 8) * 32 + sc.x;\n"
     << "      for (short j = 0; j < 4; ++j) { ds_smem[sr_off + j] = 0.0f; ds_smem[sr_off + 16 + j] = 0.0f; }\n"
     << "    }\n"
     << "  }\n"
     << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "  for (int idx = int(tid); idx < 512; idx += " << (kBgWarps * 32) << ") {\n"
     << "    float sum = 0.0f;\n"
     << "    for (int g = 0; g < " << kBgWarps << "; ++g) sum += ds_smem[g * 512 + idx];\n"
     << "    int gr = q0 + (idx >> 5), gc = k0 + (idx & 31);\n"
     << "    if (gr < N && gc < N) dBp[long(gr) * long(N) + gc] = bf16(sum);\n"
     << "  }\n"
     << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "}\n"
     << "if (b_ok) {\n"
     << "  store_frag_rows(dqf0, dQp, q0, 0, N, hd, sc);\n"
     << (D == 32 ? "  store_frag_rows(dqf1, dQp, q0, 16, N, hd, sc);\n" : "")
     << "}\n";
  return ss.str();
}

std::string MakeBwdDkvBody(int D, bool qkvg) {
  std::ostringstream ss;
  if (qkvg) {
    ss << "const int N = QKVG_shape[1], H = QKVG_shape[3];\n"
       << "const int hd = H * " << D << "; const int ld = 4 * hd;\n";
  } else {
    ss << "const int N = Q_shape[1], H = Q_shape[2];\n"
       << "const int hd = H * " << D << "; const int ld = hd;\n";
  }
  ss << "const int b = int(threadgroup_position_in_grid.z), h = int(threadgroup_position_in_grid.y);\n"
     << "const int k_block = int(threadgroup_position_in_grid.x);\n"
     << "const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;\n"
     << "const int k0 = (k_block * " << kDkvWarps << " + int(sg)) * 16; if (k0 >= N) return;\n"
     << "const short2 sc = nax_coord(lane);\n"
     << "const long bh_hd = long(b) * long(N) * long(hd) + long(h) * " << D << ";\n"
     << "const long bhn_off = (long(b) * H + long(h)) * long(N);\n";
  if (qkvg) {
    ss << "const long base_b = long(b) * long(N) * long(ld) + long(h) * " << D << ";\n"
       << "const device bf16* Qp = QKVG + base_b;\n"
       << "const device bf16* Kp = QKVG + base_b + hd;\n"
       << "const device bf16* Vp = QKVG + base_b + 2 * hd;\n";
  } else {
    ss << "const device bf16* Qp = Q + bh_hd;\n"
       << "const device bf16* Kp = K + bh_hd;\n"
       << "const device bf16* Vp = V + bh_hd;\n";
  }
  ss << "const device bf16* Gp = G + bh_hd;\n"
     << "device bf16* dKp = dK + bh_hd; device bf16* dVp = dV + bh_hd;\n"
     << "const device float* Lp = L + bhn_off * 2; const device float* Dp = D + bhn_off;\n"
     << "const long mb = (mask_shape[0] == 1) ? 0 : long(b);\n"
     << "const device bf16* mp = mask + mb * long(N);\n"
     << "const device bf16* btp = biasT + long(h) * long(N) * long(N);\n"
     << "frag_bf16 kf0, vf0" << (D == 32 ? ", kf1, vf1" : "") << ";\n"
     << "const bool k_full = (k0 + 16 <= N);\n"
     << "if (k_full) {\n"
     << "  load_frag_vec(kf0, Kp, k0, 0, ld, sc); load_frag_vec(vf0, Vp, k0, 0, ld, sc);\n"
     << (D == 32 ? "  load_frag_vec(kf1, Kp, k0, 16, ld, sc); load_frag_vec(vf1, Vp, k0, 16, ld, sc);\n" : "")
     << "} else {\n"
     << "  load_frag_rows(kf0, Kp, k0, 0, N, ld, sc); load_frag_rows(vf0, Vp, k0, 0, N, ld, sc);\n"
     << (D == 32 ? "  load_frag_rows(kf1, Kp, k0, 16, N, ld, sc); load_frag_rows(vf1, Vp, k0, 16, N, ld, sc);\n" : "")
     << "}\n"
     << "const int kr0 = k0 + sc.y, kr1 = kr0 + 8; const bool kr0ok = (kr0 < N), kr1ok = (kr1 < N);\n"
     << "float mk[2] = {kr0ok ? float(mp[kr0]) : -1.0e9f, kr1ok ? float(mp[kr1]) : -1.0e9f};\n"
     << "const device bf16* btrow0 = btp + long(kr0ok ? kr0 : 0) * long(N);\n"
     << "const device bf16* btrow1 = btp + long(kr1ok ? kr1 : 0) * long(N);\n"
     << "frag_f32 dkf0 = frag_f32(0.0f), dvf0 = frag_f32(0.0f);\n"
     << (D == 32 ? "frag_f32 dkf1 = frag_f32(0.0f), dvf1 = frag_f32(0.0f);\n" : "")
     << "const float lo = -1.0e8f, hi = 1.0e8f;\n"
     << "for (int q0 = 0; q0 < N; q0 += 32) {\n"
     << "  const bool q_full = (q0 + 32 <= N);\n"
     << "  frag_bf16 q00, q10, g00, g10" << (D == 32 ? ", q01, q11, g01, g11" : "") << ";\n"
     << "  if (q_full) {\n"
     << "    load_frag_vec(q00, Qp, q0, 0, ld, sc); load_frag_vec(q10, Qp, q0 + 16, 0, ld, sc);\n"
     << "    load_frag_vec(g00, Gp, q0, 0, hd, sc); load_frag_vec(g10, Gp, q0 + 16, 0, hd, sc);\n"
     << (D == 32 ? "    load_frag_vec(q01, Qp, q0, 16, ld, sc); load_frag_vec(q11, Qp, q0 + 16, 16, ld, sc);\n    load_frag_vec(g01, Gp, q0, 16, hd, sc); load_frag_vec(g11, Gp, q0 + 16, 16, hd, sc);\n" : "")
     << "  } else {\n"
     << "    load_frag_rows(q00, Qp, q0, 0, N, ld, sc); load_frag_rows(q10, Qp, q0 + 16, 0, N, ld, sc);\n"
     << "    load_frag_rows(g00, Gp, q0, 0, N, hd, sc); load_frag_rows(g10, Gp, q0 + 16, 0, N, hd, sc);\n"
     << (D == 32 ? "    load_frag_rows(q01, Qp, q0, 16, N, ld, sc); load_frag_rows(q11, Qp, q0 + 16, 16, N, ld, sc);\n    load_frag_rows(g01, Gp, q0, 16, N, hd, sc); load_frag_rows(g11, Gp, q0 + 16, 16, N, hd, sc);\n" : "")
     << "  }\n"
     << "  frag_f32 st0 = frag_f32(0.0f), st1 = frag_f32(0.0f);\n"
     << "  nax_mma_16x32x16<true>(st0, st1, kf0, q00, q10);\n"
     << (D == 32 ? "  nax_mma_16x32x16<true>(st0, st1, kf1, q01, q11);\n" : "")
     << "  frag_f32 dpt0 = frag_f32(0.0f), dpt1 = frag_f32(0.0f);\n"
     << "  nax_mma_16x32x16<true>(dpt0, dpt1, vf0, g00, g10);\n"
     << (D == 32 ? "  nax_mma_16x32x16<true>(dpt0, dpt1, vf1, g01, g11);\n" : "")
     << "  frag_bf16 pt0, pt1, dst0, dst1;\n"
     << "  float lm0[4], li0[4], d0[4], lm1[4], li1[4], d1[4];\n"
     << "  for (short j = 0; j < 4; ++j) {\n"
     << "    int cq0 = q0 + sc.x + j, cq1 = cq0 + 16;\n"
     << "    lm0[j] = (cq0 < N) ? Lp[2 * cq0] : -INFINITY; li0[j] = (cq0 < N) ? Lp[2 * cq0 + 1] : 0.0f; d0[j] = (cq0 < N) ? Dp[cq0] : 0.0f;\n"
     << "    lm1[j] = (cq1 < N) ? Lp[2 * cq1] : -INFINITY; li1[j] = (cq1 < N) ? Lp[2 * cq1 + 1] : 0.0f; d1[j] = (cq1 < N) ? Dp[cq1] : 0.0f;\n"
     << "  }\n"
     << "  for (short i = 0; i < 2; ++i) {\n"
     << "    bool kok = (i == 0) ? kr0ok : kr1ok; float mki = mk[i];\n"
     << "    const device bf16* btrow = (i == 0) ? btrow0 : btrow1;\n"
     << "    for (short j = 0; j < 4; ++j) {\n"
     << "      int cq0 = q0 + sc.x + j, cq1 = cq0 + 16;\n"
     << "      if (kok && cq0 < N && li0[j] > 0.0f) {\n"
     << "        float z = st0[i * 4 + j] + mki + float(btrow[cq0]); float c = clamp(z, lo, hi);\n"
     << "        float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "        float p = fast::exp2((c - lm0[j]) * kLog2E) * li0[j];\n"
     << "        pt0[i * 4 + j] = bf16(p); dst0[i * 4 + j] = bf16(p * (dpt0[i * 4 + j] - d0[j]) * cd);\n"
     << "      } else { pt0[i * 4 + j] = bf16(0.0f); dst0[i * 4 + j] = bf16(0.0f); }\n"
     << "      if (kok && cq1 < N && li1[j] > 0.0f) {\n"
     << "        float z = st1[i * 4 + j] + mki + float(btrow[cq1]); float c = clamp(z, lo, hi);\n"
     << "        float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "        float p = fast::exp2((c - lm1[j]) * kLog2E) * li1[j];\n"
     << "        pt1[i * 4 + j] = bf16(p); dst1[i * 4 + j] = bf16(p * (dpt1[i * 4 + j] - d1[j]) * cd);\n"
     << "      } else { pt1[i * 4 + j] = bf16(0.0f); dst1[i * 4 + j] = bf16(0.0f); }\n"
     << "    }\n"
     << "  }\n";
  if (D == 32) {
    ss << "  nax_mma_16x32x16<false>(dvf0, dvf1, pt0, g00, g01); nax_mma_16x32x16<false>(dvf0, dvf1, pt1, g10, g11);\n"
       << "  nax_mma_16x32x16<false>(dkf0, dkf1, dst0, q00, q01); nax_mma_16x32x16<false>(dkf0, dkf1, dst1, q10, q11);\n";
  } else {
    ss << "  nax_mma_16x16x32<false>(dvf0, pt0, pt1, g00, g10);\n"
       << "  nax_mma_16x16x32<false>(dkf0, dst0, dst1, q00, q10);\n";
  }
  ss << "}\n"
     << "store_frag_rows(dkf0, dKp, k0, 0, N, hd, sc);\n"
     << "store_frag_rows(dvf0, dVp, k0, 0, N, hd, sc);\n"
     << (D == 32 ? "store_frag_rows(dkf1, dKp, k0, 16, N, hd, sc);\nstore_frag_rows(dvf1, dVp, k0, 16, N, hd, sc);\n" : "");
  return ss.str();
}

const std::string kReduceBiasBf16 = R"MSL(
const long nbg = long(dBpart_shape[0]);
const long plane = long(dBpart_shape[1]) * long(dBpart_shape[2]) * long(dBpart_shape[3]);
const long idx4 = long(thread_position_in_grid.x) * 4;
if (idx4 >= plane) return;
if (idx4 + 4 <= plane) {
  float4 acc = float4(0.0f);
  for (long g = 0; g < nbg; ++g) {
    const long off = g * plane + idx4;
    acc += float4(float(dBpart[off]), float(dBpart[off+1]), float(dBpart[off+2]), float(dBpart[off+3]));
  }
  dBias[idx4+0] = bfloat16_t(acc.x); dBias[idx4+1] = bfloat16_t(acc.y);
  dBias[idx4+2] = bfloat16_t(acc.z); dBias[idx4+3] = bfloat16_t(acc.w);
} else {
  for (long i = idx4; i < plane; ++i) {
    float acc = 0.0f; for (long g = 0; g < nbg; ++g) acc += float(dBpart[g * plane + i]);
    dBias[i] = bfloat16_t(acc);
  }
}
)MSL";

const std::string kPack4Body = R"MSL(
const uint M = uint(dQ_shape[0]), HD = uint(dQ_shape[1]);
const uint HD4 = HD >> 2;
const uint total_v = M * HD4;
const uint vi = thread_position_in_grid.x;
if (vi >= total_v) return;
const uint row = vi / HD4;
const uint c4 = (vi % HD4) * 4;
const ulong src_off = ulong(row) * ulong(HD) + c4;
const ulong dst_base = ulong(row) * ulong(4 * HD) + c4;
*(device vec<bfloat16_t, 4>*)(dQKVG + dst_base)          = *(const device vec<bfloat16_t, 4>*)(dQ + src_off);
*(device vec<bfloat16_t, 4>*)(dQKVG + dst_base + HD)     = *(const device vec<bfloat16_t, 4>*)(dK + src_off);
*(device vec<bfloat16_t, 4>*)(dQKVG + dst_base + 2 * HD) = *(const device vec<bfloat16_t, 4>*)(dV + src_off);
*(device vec<bfloat16_t, 4>*)(dQKVG + dst_base + 3 * HD) = *(const device vec<bfloat16_t, 4>*)(dGate + src_off);
)MSL";

struct Kernels {
  mx::fast::CustomKernelFunction fwd, drow, dq, dkv;
};

const mx::fast::CustomKernelFunction& GetDbKernel() {
  static auto* k = new mx::fast::CustomKernelFunction(
      mx::fast::metal_kernel("fbc_nax_flash_tri_bwd_db_bf16",
                             {"dBpart"}, {"dBias"}, kReduceBiasBf16, "", true, false));
  return *k;
}

const mx::fast::CustomKernelFunction& GetPack4Kernel() {
  static auto* k = new mx::fast::CustomKernelFunction(
      mx::fast::metal_kernel("fbc_nax_flash_pack4",
                             {"dQ", "dK", "dV", "dGate"}, {"dQKVG"}, kPack4Body, "", true, false));
  return *k;
}

Kernels* BuildKernelSet(int D, bool qkvg) {
  const std::string suf = (qkvg ? "_qkvg_d" : "_d") + std::to_string(D);
  auto* ks = new Kernels();
  if (!qkvg) {
    ks->fwd = mx::fast::metal_kernel(
        "fbc_nax_flash_fwd" + suf, {"Q", "K", "V", "mask", "bias"}, {"Y", "L"},
        MakeFwdBody(D, false), kNaxHeader, true, false);
    ks->drow = mx::fast::metal_kernel(
        "fbc_nax_flash_drow" + suf, {"G", "Y"}, {"D"},
        MakeBwdDrowBody(D, false), "", true, false);
    ks->dq = mx::fast::metal_kernel(
        "fbc_nax_flash_dq" + suf,
        {"Q", "K", "V", "G", "L", "D", "mask", "bias"}, {"dQ", "dBpart"},
        MakeBwdDqBody(D, false), kNaxHeader, true, false);
    ks->dkv = mx::fast::metal_kernel(
        "fbc_nax_flash_dkv" + suf,
        {"Q", "K", "V", "G", "L", "D", "mask", "biasT"}, {"dK", "dV"},
        MakeBwdDkvBody(D, false), kNaxHeader, true, false);
  } else {
    ks->fwd = mx::fast::metal_kernel(
        "fbc_nax_flash_fwd" + suf, {"QKVG", "gb", "mask", "bias"}, {"Y", "L"},
        MakeFwdBody(D, true), kNaxHeader, true, false);
    ks->drow = mx::fast::metal_kernel(
        "fbc_nax_flash_drow" + suf,
        {"G_out", "Y_gated", "QKVG", "gb"}, {"D", "G_attn", "dGate"},
        MakeBwdDrowBody(D, true), "", true, false);
    ks->dq = mx::fast::metal_kernel(
        "fbc_nax_flash_dq" + suf,
        {"QKVG", "G", "L", "D", "mask", "bias"}, {"dQ", "dBpart"},
        MakeBwdDqBody(D, true), kNaxHeader, true, false);
    ks->dkv = mx::fast::metal_kernel(
        "fbc_nax_flash_dkv" + suf,
        {"QKVG", "G", "L", "D", "mask", "biasT"}, {"dK", "dV"},
        MakeBwdDkvBody(D, true), kNaxHeader, true, false);
  }
  return ks;
}

const Kernels& GetKernels(int D, bool qkvg) {
  if (!qkvg && D == 32) {
    static Kernels* k = BuildKernelSet(32, false);
    return *k;
  }
  if (!qkvg && D == 16) {
    static Kernels* k = BuildKernelSet(16, false);
    return *k;
  }
  if (qkvg && D == 32) {
    static Kernels* k = BuildKernelSet(32, true);
    return *k;
  }
  if (qkvg && D == 16) {
    static Kernels* k = BuildKernelSet(16, true);
    return *k;
  }
  throw std::invalid_argument(
      "metaljax flash_tri_attn supports only head_dim in {16, 32}, got " +
      std::to_string(D));
}

std::pair<int, char> ParseAppleGpuArch(const std::string& arch) {
  auto pos = arch.find("_g");
  if (pos == std::string::npos) return {0, '\0'};
  size_t i = pos + 2;
  int gen = 0;
  while (i < arch.size() && std::isdigit(static_cast<unsigned char>(arch[i]))) {
    gen = gen * 10 + (arch[i] - '0');
    ++i;
  }
  char suffix = (i < arch.size())
      ? static_cast<char>(std::tolower(static_cast<unsigned char>(arch[i])))
      : '\0';
  return {gen, suffix};
}

bool ArchSupportsNax(const std::string& arch) {
  auto [gen, suffix] = ParseAppleGpuArch(arch);
  if (gen >= 18) return true;
  if (gen == 17) return suffix != 'p';  // Exclude phone-class g17p; allow M5 g17g/s/c/d.
  return false;
}

inline mx::array AsContigBf16(const mx::array& a) {
  mx::array b = (a.dtype() == mx::bfloat16) ? a : mx::astype(a, mx::bfloat16);
  return mx::contiguous(b);
}

inline mx::array AsContigF32(const mx::array& a) {
  mx::array b = (a.dtype() == mx::float32) ? a : mx::astype(a, mx::float32);
  return mx::contiguous(b);
}

void RequireNaxAndHeadDim(int D, const char* op) {
  if (!Metal4NaxAvailable()) {
    throw std::runtime_error(
        std::string(op) + " requires Metal 4 NAX (M5+ GPU on macOS 26.2+)");
  }
  if (D != 16 && D != 32) {
    throw std::invalid_argument(
        std::string(op) + " requires head_dim in {16, 32}, got " + std::to_string(D));
  }
}

}  // namespace

bool Metal4NaxAvailable() {
  // Metal 4 / MPP cooperative-tensor NAX requires macOS 26.2+ (Darwin 25.2+).
  struct utsname u {};
  if (::uname(&u) != 0) return false;
  int major = 0, minor = 0;
  const char* p = u.release;
  while (*p && std::isdigit(static_cast<unsigned char>(*p))) {
    major = major * 10 + (*p++ - '0');
  }
  if (*p == '.') {
    ++p;
    while (*p && std::isdigit(static_cast<unsigned char>(*p))) {
      minor = minor * 10 + (*p++ - '0');
    }
  }
  if (major < 25 || (major == 25 && minor < 2)) return false;
  // Honor explicit arch override (e.g. METALJAX_MATMUL_PRECISION=highest -> applegpu_g16g).
  if (const char* override_arch = std::getenv("MLX_METAL_GPU_ARCH")) {
    if (override_arch[0] != '\0' && !ArchSupportsNax(override_arch)) {
      return false;
    }
  }
  try {
    const auto& info = mx::device_info(mx::Device::gpu);
    auto it = info.find("architecture");
    if (it != info.end()) {
      if (const auto* arch = std::get_if<std::string>(&it->second)) {
        return ArchSupportsNax(*arch);
      }
    }
  } catch (...) {
    return false;
  }
  return false;
}

std::vector<mx::array> FlashTriAttnForward(const std::vector<mx::array>& xs) {
  mx::array Q = AsContigBf16(xs[0]);
  mx::array K = AsContigBf16(xs[1]);
  mx::array V = AsContigBf16(xs[2]);
  mx::array mask = AsContigBf16(xs[3]);
  mx::array bias = AsContigBf16(xs[4]);
  if (Q.ndim() != 4) throw std::invalid_argument("FlashTriAttnForward: Q must be 4D");
  const int B = Q.shape(0), N = Q.shape(1), H = Q.shape(2), D = Q.shape(3);
  RequireNaxAndHeadDim(D, "FlashTriAttnForward");
  if (B == 0 || N == 0 || H == 0) {
    return {mx::zeros({B, N, H, D}, mx::bfloat16), mx::zeros({B, H, N, 2}, mx::float32)};
  }
  const auto& k = GetKernels(D, /*qkvg=*/false);
  const int BQ = 16 * kFwdWarps;
  const int nblocks = (N + BQ - 1) / BQ;
  return k.fwd({Q, K, V, mask, bias}, {{B, N, H, D}, {B, H, N, 2}},
               {mx::bfloat16, mx::float32},
               {nblocks * kFwdWarps * 32, H, B}, {kFwdWarps * 32, 1, 1},
               {}, std::nullopt, false, {});
}

std::vector<mx::array> FlashTriAttnBackward(const std::vector<mx::array>& xs) {
  // xs: Q, K, V, Y, L[B,H,N,2], G, mask, bias
  mx::array Q = AsContigBf16(xs[0]);
  mx::array K = AsContigBf16(xs[1]);
  mx::array V = AsContigBf16(xs[2]);
  mx::array Y = AsContigBf16(xs[3]);
  mx::array L = AsContigF32(xs[4]);
  mx::array G = AsContigBf16(xs[5]);
  mx::array mask = AsContigBf16(xs[6]);
  mx::array bias = AsContigBf16(xs[7]);
  if (Q.ndim() != 4 || L.ndim() != 4 || L.shape(3) != 2) {
    throw std::invalid_argument("FlashTriAttnBackward: invalid Q or L[B,H,N,2] shape");
  }
  const int B = Q.shape(0), N = Q.shape(1), H = Q.shape(2), D = Q.shape(3);
  RequireNaxAndHeadDim(D, "FlashTriAttnBackward");
  if (B == 0 || N == 0 || H == 0) {
    return {mx::zeros({B, N, H, D}, mx::bfloat16),
            mx::zeros({B, N, H, D}, mx::bfloat16),
            mx::zeros({B, N, H, D}, mx::bfloat16),
            mx::zeros({H, N, N}, mx::bfloat16)};
  }
  const auto& k = GetKernels(D, /*qkvg=*/false);
  const int nblocks = (N + 16 * kDkvWarps - 1) / (16 * kDkvWarps);
  const int nq16 = (N + 15) / 16;
  const int nbg = (B + kBgWarps - 1) / kBgWarps;
  const int drow_tgs = (B * N * H + 7) / 8;
  const int plane4 = (H * N * N + 3) / 4;

  auto Drow = k.drow({G, Y}, {{B, H, N}}, {mx::float32},
                     {drow_tgs * 256, 1, 1}, {256, 1, 1},
                     {}, std::nullopt, false, {})[0];
  auto biasT = mx::contiguous(mx::swapaxes(bias, -1, -2));
  auto dq_db = k.dq({Q, K, V, G, L, Drow, mask, bias},
                    {{B, N, H, D}, {nbg, H, N, N}},
                    {mx::bfloat16, mx::bfloat16},
                    {nq16 * kBgWarps * 32, H, nbg}, {kBgWarps * 32, 1, 1},
                    {}, std::nullopt, false, {});
  auto dkv = k.dkv({Q, K, V, G, L, Drow, mask, biasT},
                   {{B, N, H, D}, {B, N, H, D}},
                   {mx::bfloat16, mx::bfloat16},
                   {nblocks * kDkvWarps * 32, H, B}, {kDkvWarps * 32, 1, 1},
                   {}, std::nullopt, false, {});
  auto dBias = GetDbKernel()({dq_db[1]}, {{H, N, N}}, {mx::bfloat16},
                             {((plane4 + 255) / 256) * 256, 1, 1}, {256, 1, 1},
                             {}, std::nullopt, false, {})[0];
  return {dq_db[0], dkv[0], dkv[1], dBias};
}

std::vector<mx::array> FlashTriAttnQkvgForward(const std::vector<mx::array>& xs) {
  // xs: QKVG[B,N,4,H,D], gb[H,D], mask[Bm,1,1,N], bias[H,N,N]
  mx::array QKVG = AsContigBf16(xs[0]);
  mx::array gb = AsContigBf16(xs[1]);
  mx::array mask = AsContigBf16(xs[2]);
  mx::array bias = AsContigBf16(xs[3]);
  if (QKVG.ndim() != 5 || QKVG.shape(2) != 4) {
    throw std::invalid_argument("FlashTriAttnQkvgForward: QKVG must be [B,N,4,H,D]");
  }
  const int B = QKVG.shape(0), N = QKVG.shape(1), H = QKVG.shape(3), D = QKVG.shape(4);
  RequireNaxAndHeadDim(D, "FlashTriAttnQkvgForward");
  if (B == 0 || N == 0 || H == 0) {
    return {mx::zeros({B, N, H, D}, mx::bfloat16), mx::zeros({B, H, N, 2}, mx::float32)};
  }
  const auto& k = GetKernels(D, /*qkvg=*/true);
  const int BQ = 16 * kFwdWarps;
  const int nblocks = (N + BQ - 1) / BQ;
  return k.fwd({QKVG, gb, mask, bias}, {{B, N, H, D}, {B, H, N, 2}},
               {mx::bfloat16, mx::float32},
               {nblocks * kFwdWarps * 32, H, B}, {kFwdWarps * 32, 1, 1},
               {}, std::nullopt, false, {});
}

std::vector<mx::array> FlashTriAttnQkvgBackward(const std::vector<mx::array>& xs) {
  // xs: QKVG, gb, Y_gated, L[B,H,N,2], G_out, mask, bias
  mx::array QKVG = AsContigBf16(xs[0]);
  mx::array gb = AsContigBf16(xs[1]);
  mx::array Y_gated = AsContigBf16(xs[2]);
  mx::array L = AsContigF32(xs[3]);
  mx::array G_out = AsContigBf16(xs[4]);
  mx::array mask = AsContigBf16(xs[5]);
  mx::array bias = AsContigBf16(xs[6]);
  if (QKVG.ndim() != 5 || QKVG.shape(2) != 4 || L.ndim() != 4 || L.shape(3) != 2) {
    throw std::invalid_argument("FlashTriAttnQkvgBackward: invalid QKVG or L[B,H,N,2] shape");
  }
  const int B = QKVG.shape(0), N = QKVG.shape(1), H = QKVG.shape(3), D = QKVG.shape(4);
  RequireNaxAndHeadDim(D, "FlashTriAttnQkvgBackward");
  if (B == 0 || N == 0 || H == 0) {
    return {mx::zeros({B, N, 4, H, D}, mx::bfloat16), mx::zeros({H, N, N}, mx::bfloat16)};
  }
  const int M = B * N, HD = H * D;
  const auto& k = GetKernels(D, /*qkvg=*/true);
  const int nblocks = (N + 16 * kDkvWarps - 1) / (16 * kDkvWarps);
  const int nq16 = (N + 15) / 16;
  const int nbg = (B + kBgWarps - 1) / kBgWarps;
  const int drow_tgs = (B * N * H + 7) / 8;
  const int plane4 = (H * N * N + 3) / 4;
  const int pack_grid = ((M * (HD / 4) + 255) / 256) * 256;

  auto dg = k.drow({G_out, Y_gated, QKVG, gb},
                   {{B, H, N}, {B, N, H, D}, {B, N, H, D}},
                   {mx::float32, mx::bfloat16, mx::bfloat16},
                   {drow_tgs * 256, 1, 1}, {256, 1, 1},
                   {}, std::nullopt, false, {});
  auto biasT = mx::contiguous(mx::swapaxes(bias, -1, -2));
  auto dq_db = k.dq({QKVG, dg[1], L, dg[0], mask, bias},
                    {{B, N, H, D}, {nbg, H, N, N}},
                    {mx::bfloat16, mx::bfloat16},
                    {nq16 * kBgWarps * 32, H, nbg}, {kBgWarps * 32, 1, 1},
                    {}, std::nullopt, false, {});
  auto dkv = k.dkv({QKVG, dg[1], L, dg[0], mask, biasT},
                   {{B, N, H, D}, {B, N, H, D}},
                   {mx::bfloat16, mx::bfloat16},
                   {nblocks * kDkvWarps * 32, H, B}, {kDkvWarps * 32, 1, 1},
                   {}, std::nullopt, false, {});
  auto dBias = GetDbKernel()({dq_db[1]}, {{H, N, N}}, {mx::bfloat16},
                             {((plane4 + 255) / 256) * 256, 1, 1}, {256, 1, 1},
                             {}, std::nullopt, false, {})[0];
  auto dQKVG_flat = GetPack4Kernel()(
      {mx::reshape(dq_db[0], {M, HD}), mx::reshape(dkv[0], {M, HD}),
       mx::reshape(dkv[1], {M, HD}), mx::reshape(dg[2], {M, HD})},
      {{M, 4 * HD}}, {mx::bfloat16},
      {pack_grid, 1, 1}, {256, 1, 1},
      {}, std::nullopt, false, {})[0];
  return {mx::reshape(dQKVG_flat, {B, N, 4, H, D}), dBias};
}

}  // namespace metaljax

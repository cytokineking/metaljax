// Flash Triangle Attention (Forward + Deterministic Backward):
// - M5+ Metal 4 NAX path using MPP mpp::tensor_ops::matmul2d (bfloat16 -> float),
//   with optional 32x32 query-blocked forward tile (METALJAX_FLASH_V3_TILE=1, N > 128).
// - Portable Apple7+ (M1-M5) simdgroup_matrix path using staged threadgroup K/V/Q/G
//   (simdgroup_half8x8 with exact power-of-2 FP16 grad scaling on M1/M2 g13-g14;
//    simdgroup_bfloat8x8 on M3+ g15+; forceable via METALJAX_FORCE_SIMDGROUP_FLASH=1).
// - Bounded O(N^2) deterministic FP32 slab reduction for dBias
//   (METALJAX_FLASH_DB_O_N2=1 default; =0 restores legacy fbc4 O(N^3) BF16 dBpart).
// - Supports D in {16, 32}, separate Q/K/V and fused QKVG + Sigmoid-Gate,
//   exact separate {row_m (natural units), inv_row_sum} normalizer L[B,H,N,2].
#include "flash_tri_attn.h"

#include <algorithm>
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
constexpr int kDefaultDbSlabs = 8;

bool EnvFlagDefault(const char* name, bool default_val) {
  const char* s = std::getenv(name);
  if (!s || s[0] == '\0') return default_val;
  if (s[0] == '0' && s[1] == '\0') return false;
  if (s[0] == '1' && s[1] == '\0') return true;
  return default_val;
}

bool UseDbON2() {
  return EnvFlagDefault("METALJAX_FLASH_DB_O_N2", true);
}

int MaxDbSlabs() {
  const char* s = std::getenv("METALJAX_FLASH_DB_SLABS");
  if (!s || s[0] == '\0') return kDefaultDbSlabs;
  char* end = nullptr;
  long v = std::strtol(s, &end, 10);
  if (end == s || *end != '\0' || v < 1) return kDefaultDbSlabs;
  return static_cast<int>(std::clamp<long>(v, 1, 64));
}

bool ForceSimdgroupFlash() {
  return EnvFlagDefault("METALJAX_FORCE_SIMDGROUP_FLASH", false);
}

bool UseFlashV3Tile() {
  return EnvFlagDefault("METALJAX_FLASH_V3_TILE", false);
}

// ============================================================================
// Metal 4 / M5 NAX Headers & Kernels
// ============================================================================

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

// Forward body generator (16x32 tile per simdgroup):
// qkvg=false takes Q,K,V[B,N,H,D]; qkvg=true takes QKVG[B,N,4,H,D] + gb[H,D]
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
     << "const auto mp = mask + mb * long(N);\n"
     << "const auto bp = bias + long(h) * long(N) * long(N);\n"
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
     << "const auto brow0 = bp + long(r0ok ? r0 : 0) * long(N);\n"
     << "const auto brow1 = bp + long(r1ok ? r1 : 0) * long(N);\n"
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

// Opt-in M5 NAX 32x32 forward tile (2x16 query blocking per simdgroup,
// halving K/V/mask device reads; gated behind METALJAX_FLASH_V3_TILE=1 for N > 128).
std::string MakeFwdV3Body(int D, bool qkvg) {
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
     << "const int q0 = (q_block * " << kFwdWarps << " + int(sg)) * 32;\n"
     << "if (q0 >= N) return;\n"
     << "const int q1 = q0 + 16;\n"
     << "const bool has_q1 = (q1 < N);\n"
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
     << "const auto mp = mask + mb * long(N);\n"
     << "const auto bp = bias + long(h) * long(N) * long(N);\n"
     << "frag_bf16 qfa0, qfb0" << (D == 32 ? ", qfa1, qfb1" : "") << ";\n"
     << "const bool q_full = (q0 + 32 <= N);\n"
     << "if (q_full) {\n"
     << "  load_frag_vec(qfa0, Qp, q0, 0, ld, sc); load_frag_vec(qfb0, Qp, q1, 0, ld, sc);\n"
     << (D == 32 ? "  load_frag_vec(qfa1, Qp, q0, 16, ld, sc); load_frag_vec(qfb1, Qp, q1, 16, ld, sc);\n" : "")
     << "} else {\n"
     << "  load_frag_rows(qfa0, Qp, q0, 0, N, ld, sc); load_frag_rows(qfb0, Qp, q1, 0, N, ld, sc);\n"
     << (D == 32 ? "  load_frag_rows(qfa1, Qp, q0, 16, N, ld, sc); load_frag_rows(qfb1, Qp, q1, 16, N, ld, sc);\n" : "")
     << "}\n"
     << "frag_f32 ofa0 = frag_f32(0.0f), ofb0 = frag_f32(0.0f)"
     << (D == 32 ? ", ofa1 = frag_f32(0.0f), ofb1 = frag_f32(0.0f)" : "") << ";\n"
     << "float row_ma[2] = {-INFINITY, -INFINITY}, row_la[2] = {0.0f, 0.0f};\n"
     << "float row_mb[2] = {-INFINITY, -INFINITY}, row_lb[2] = {0.0f, 0.0f};\n"
     << "const float lo = -1.0e8f, hi = 1.0e8f;\n"
     << "const int ra0 = q0 + sc.y, ra1 = ra0 + 8;\n"
     << "const int rb0 = q1 + sc.y, rb1 = rb0 + 8;\n"
     << "const bool ra0ok = (ra0 < N), ra1ok = (ra1 < N);\n"
     << "const bool rb0ok = (rb0 < N), rb1ok = (rb1 < N);\n"
     << "const auto brow_a0 = bp + long(ra0ok ? ra0 : 0) * long(N);\n"
     << "const auto brow_a1 = bp + long(ra1ok ? ra1 : 0) * long(N);\n"
     << "const auto brow_b0 = bp + long(rb0ok ? rb0 : 0) * long(N);\n"
     << "const auto brow_b1 = bp + long(rb1ok ? rb1 : 0) * long(N);\n"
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
     << "  frag_f32 sa0 = frag_f32(0.0f), sa1 = frag_f32(0.0f);\n"
     << "  nax_mma_16x32x16<true>(sa0, sa1, qfa0, k00, k10);\n"
     << (D == 32 ? "  nax_mma_16x32x16<true>(sa0, sa1, qfa1, k01, k11);\n" : "")
     << "  frag_f32 sb0 = frag_f32(0.0f), sb1 = frag_f32(0.0f);\n"
     << "  if (has_q1) {\n"
     << "    nax_mma_16x32x16<true>(sb0, sb1, qfb0, k00, k10);\n"
     << (D == 32 ? "    nax_mma_16x32x16<true>(sb0, sb1, qfb1, k01, k11);\n" : "")
     << "  }\n"
     << "  if (q_full && k_full) {\n"
     << "    const int c0b = k0 + sc.x, c1b = c0b + 16;\n"
     << "    for (short j = 0; j < 4; ++j) {\n"
     << "      float m0 = float(mp[c0b + j]), m1 = float(mp[c1b + j]);\n"
     << "      sa0[0 + j] = clamp(sa0[0 + j] + m0 + float(brow_a0[c0b + j]), lo, hi);\n"
     << "      sa0[4 + j] = clamp(sa0[4 + j] + m0 + float(brow_a1[c0b + j]), lo, hi);\n"
     << "      sa1[0 + j] = clamp(sa1[0 + j] + m1 + float(brow_a0[c1b + j]), lo, hi);\n"
     << "      sa1[4 + j] = clamp(sa1[4 + j] + m1 + float(brow_a1[c1b + j]), lo, hi);\n"
     << "      sb0[0 + j] = clamp(sb0[0 + j] + m0 + float(brow_b0[c0b + j]), lo, hi);\n"
     << "      sb0[4 + j] = clamp(sb0[4 + j] + m0 + float(brow_b1[c0b + j]), lo, hi);\n"
     << "      sb1[0 + j] = clamp(sb1[0 + j] + m1 + float(brow_b0[c1b + j]), lo, hi);\n"
     << "      sb1[4 + j] = clamp(sb1[4 + j] + m1 + float(brow_b1[c1b + j]), lo, hi);\n"
     << "    }\n"
     << "  } else {\n"
     << "    for (short j = 0; j < 4; ++j) {\n"
     << "      int c0 = k0 + sc.x + j, c1 = c0 + 16;\n"
     << "      float m0 = (c0 < N) ? float(mp[c0]) : 0.0f;\n"
     << "      float m1 = (c1 < N) ? float(mp[c1]) : 0.0f;\n"
     << "      sa0[0 + j] = (ra0ok && c0 < N) ? clamp(sa0[0 + j] + m0 + float(brow_a0[c0]), lo, hi) : -INFINITY;\n"
     << "      sa0[4 + j] = (ra1ok && c0 < N) ? clamp(sa0[4 + j] + m0 + float(brow_a1[c0]), lo, hi) : -INFINITY;\n"
     << "      sa1[0 + j] = (ra0ok && c1 < N) ? clamp(sa1[0 + j] + m1 + float(brow_a0[c1]), lo, hi) : -INFINITY;\n"
     << "      sa1[4 + j] = (ra1ok && c1 < N) ? clamp(sa1[4 + j] + m1 + float(brow_a1[c1]), lo, hi) : -INFINITY;\n"
     << "      sb0[0 + j] = (rb0ok && c0 < N) ? clamp(sb0[0 + j] + m0 + float(brow_b0[c0]), lo, hi) : -INFINITY;\n"
     << "      sb0[4 + j] = (rb1ok && c0 < N) ? clamp(sb0[4 + j] + m0 + float(brow_b1[c0]), lo, hi) : -INFINITY;\n"
     << "      sb1[0 + j] = (rb0ok && c1 < N) ? clamp(sb1[0 + j] + m1 + float(brow_b0[c1]), lo, hi) : -INFINITY;\n"
     << "      sb1[4 + j] = (rb1ok && c1 < N) ? clamp(sb1[4 + j] + m1 + float(brow_b1[c1]), lo, hi) : -INFINITY;\n"
     << "    }\n"
     << "  }\n"
     << "  float m_new_a[2] = {row_ma[0], row_ma[1]};\n"
     << "  row_max_reduce(sa0, sa1, m_new_a);\n"
     << "  float aa[2];\n"
     << "  for (short i = 0; i < 2; ++i) {\n"
     << "    aa[i] = (isinf(m_new_a[i]) || isinf(row_ma[i])) ? 0.0f : fast::exp2((row_ma[i] - m_new_a[i]) * kLog2E);\n"
     << "    row_ma[i] = m_new_a[i]; row_la[i] *= aa[i];\n"
     << "  }\n"
     << "  frag_f32 pa0, pa1; frag_bf16 pba0, pba1;\n"
     << "  for (short i = 0; i < 2; ++i) {\n"
     << "    float mi = m_new_a[i], ai = aa[i];\n"
     << "    for (short j = 0; j < 4; ++j) {\n"
     << "      ofa0[i * 4 + j] *= ai;\n"
     << (D == 32 ? "      ofa1[i * 4 + j] *= ai;\n" : "")
     << "      float e0 = (isinf(mi) || isinf(sa0[i * 4 + j])) ? 0.0f : fast::exp2((sa0[i * 4 + j] - mi) * kLog2E);\n"
     << "      float e1 = (isinf(mi) || isinf(sa1[i * 4 + j])) ? 0.0f : fast::exp2((sa1[i * 4 + j] - mi) * kLog2E);\n"
     << "      pa0[i * 4 + j] = e0; pba0[i * 4 + j] = bf16(e0);\n"
     << "      pa1[i * 4 + j] = e1; pba1[i * 4 + j] = bf16(e1);\n"
     << "    }\n"
     << "  }\n"
     << "  row_sum_reduce(pa0, pa1, row_la);\n"
     << "  frag_bf16 pbb0, pbb1;\n"
     << "  if (has_q1) {\n"
     << "    float m_new_b[2] = {row_mb[0], row_mb[1]};\n"
     << "    row_max_reduce(sb0, sb1, m_new_b);\n"
     << "    float ab[2];\n"
     << "    for (short i = 0; i < 2; ++i) {\n"
     << "      ab[i] = (isinf(m_new_b[i]) || isinf(row_mb[i])) ? 0.0f : fast::exp2((row_mb[i] - m_new_b[i]) * kLog2E);\n"
     << "      row_mb[i] = m_new_b[i]; row_lb[i] *= ab[i];\n"
     << "    }\n"
     << "    frag_f32 pb0, pb1;\n"
     << "    for (short i = 0; i < 2; ++i) {\n"
     << "      float mi = m_new_b[i], ai = ab[i];\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        ofb0[i * 4 + j] *= ai;\n"
     << (D == 32 ? "        ofb1[i * 4 + j] *= ai;\n" : "")
     << "        float e0 = (isinf(mi) || isinf(sb0[i * 4 + j])) ? 0.0f : fast::exp2((sb0[i * 4 + j] - mi) * kLog2E);\n"
     << "        float e1 = (isinf(mi) || isinf(sb1[i * 4 + j])) ? 0.0f : fast::exp2((sb1[i * 4 + j] - mi) * kLog2E);\n"
     << "        pb0[i * 4 + j] = e0; pbb0[i * 4 + j] = bf16(e0);\n"
     << "        pb1[i * 4 + j] = e1; pbb1[i * 4 + j] = bf16(e1);\n"
     << "      }\n"
     << "    }\n"
     << "    row_sum_reduce(pb0, pb1, row_lb);\n"
     << "  }\n"
     << "  frag_bf16 v00, v10" << (D == 32 ? ", v01, v11" : "") << ";\n"
     << "  if (k_full) {\n"
     << "    load_frag_vec(v00, Vp, k0, 0, ld, sc); load_frag_vec(v10, Vp, k0 + 16, 0, ld, sc);\n"
     << (D == 32 ? "    load_frag_vec(v01, Vp, k0, 16, ld, sc); load_frag_vec(v11, Vp, k0 + 16, 16, ld, sc);\n" : "")
     << "  } else {\n"
     << "    load_frag_rows(v00, Vp, k0, 0, N, ld, sc); load_frag_rows(v10, Vp, k0 + 16, 0, N, ld, sc);\n"
     << (D == 32 ? "    load_frag_rows(v01, Vp, k0, 16, N, ld, sc); load_frag_rows(v11, Vp, k0 + 16, 16, N, ld, sc);\n" : "")
     << "  }\n";
  if (D == 32) {
    ss << "  nax_mma_16x32x16<false>(ofa0, ofa1, pba0, v00, v01);\n"
       << "  nax_mma_16x32x16<false>(ofa0, ofa1, pba1, v10, v11);\n"
       << "  if (has_q1) {\n"
       << "    nax_mma_16x32x16<false>(ofb0, ofb1, pbb0, v00, v01);\n"
       << "    nax_mma_16x32x16<false>(ofb0, ofb1, pbb1, v10, v11);\n"
       << "  }\n";
  } else {
    ss << "  nax_mma_16x16x32<false>(ofa0, pba0, pba1, v00, v10);\n"
       << "  if (has_q1) {\n"
       << "    nax_mma_16x16x32<false>(ofb0, pbb0, pbb1, v00, v10);\n"
       << "  }\n";
  }
  ss << "}\n";
  if (qkvg) {
    ss << "const bf16x4 gb0 = *(const device bf16x4*)(gbp + sc.x);\n"
       << (D == 32 ? "const bf16x4 gb1 = *(const device bf16x4*)(gbp + 16 + sc.x);\n" : "")
       << "frag_bf16 gtfa0" << (D == 32 ? ", gtfa1" : "") << ";\n"
       << "load_frag_rows(gtfa0, Gatep, q0, 0, N, ld, sc);\n"
       << (D == 32 ? "load_frag_rows(gtfa1, Gatep, q0, 16, N, ld, sc);\n" : "")
       << "for (short i = 0; i < 2; ++i) {\n"
       << "  float inv = (row_la[i] > 0.0f) ? (1.0f / row_la[i]) : 0.0f;\n"
       << "  for (short j = 0; j < 4; ++j) {\n"
       << "    float s0 = 1.0f / (1.0f + exp(-(float(gtfa0[i * 4 + j]) + float(gb0[j]))));\n"
       << "    ofa0[i * 4 + j] = (ofa0[i * 4 + j] * inv) * s0;\n"
       << (D == 32 ? "    float s1 = 1.0f / (1.0f + exp(-(float(gtfa1[i * 4 + j]) + float(gb1[j]))));\n    ofa1[i * 4 + j] = (ofa1[i * 4 + j] * inv) * s1;\n" : "")
       << "  }\n"
       << "  int r = q0 + sc.y + i * 8;\n"
       << "  if (sc.x == 0 && r < N) { Lp[2 * r] = (row_la[i] > 0.0f) ? row_ma[i] : -INFINITY; Lp[2 * r + 1] = inv; }\n"
       << "}\n"
       << "store_frag_rows(ofa0, Yp, q0, 0, N, hd, sc);\n"
       << (D == 32 ? "store_frag_rows(ofa1, Yp, q0, 16, N, hd, sc);\n" : "")
       << "if (has_q1) {\n"
       << "  frag_bf16 gtfb0" << (D == 32 ? ", gtfb1" : "") << ";\n"
       << "  load_frag_rows(gtfb0, Gatep, q1, 0, N, ld, sc);\n"
       << (D == 32 ? "  load_frag_rows(gtfb1, Gatep, q1, 16, N, ld, sc);\n" : "")
       << "  for (short i = 0; i < 2; ++i) {\n"
       << "    float inv = (row_lb[i] > 0.0f) ? (1.0f / row_lb[i]) : 0.0f;\n"
       << "    for (short j = 0; j < 4; ++j) {\n"
       << "      float s0 = 1.0f / (1.0f + exp(-(float(gtfb0[i * 4 + j]) + float(gb0[j]))));\n"
       << "      ofb0[i * 4 + j] = (ofb0[i * 4 + j] * inv) * s0;\n"
       << (D == 32 ? "      float s1 = 1.0f / (1.0f + exp(-(float(gtfb1[i * 4 + j]) + float(gb1[j]))));\n      ofb1[i * 4 + j] = (ofb1[i * 4 + j] * inv) * s1;\n" : "")
       << "    }\n"
       << "    int r = q1 + sc.y + i * 8;\n"
       << "    if (sc.x == 0 && r < N) { Lp[2 * r] = (row_lb[i] > 0.0f) ? row_mb[i] : -INFINITY; Lp[2 * r + 1] = inv; }\n"
       << "  }\n"
       << "  store_frag_rows(ofb0, Yp, q1, 0, N, hd, sc);\n"
       << (D == 32 ? "  store_frag_rows(ofb1, Yp, q1, 16, N, hd, sc);\n" : "")
       << "}\n";
  } else {
    ss << "for (short i = 0; i < 2; ++i) {\n"
       << "  float inv = (row_la[i] > 0.0f) ? (1.0f / row_la[i]) : 0.0f;\n"
       << "  for (short j = 0; j < 4; ++j) { ofa0[i * 4 + j] *= inv;" << (D == 32 ? " ofa1[i * 4 + j] *= inv;" : "") << " }\n"
       << "  int r = q0 + sc.y + i * 8;\n"
       << "  if (sc.x == 0 && r < N) { Lp[2 * r] = (row_la[i] > 0.0f) ? row_ma[i] : -INFINITY; Lp[2 * r + 1] = inv; }\n"
       << "}\n"
       << "store_frag_rows(ofa0, Yp, q0, 0, N, hd, sc);\n"
       << (D == 32 ? "store_frag_rows(ofa1, Yp, q0, 16, N, hd, sc);\n" : "")
       << "if (has_q1) {\n"
       << "  for (short i = 0; i < 2; ++i) {\n"
       << "    float inv = (row_lb[i] > 0.0f) ? (1.0f / row_lb[i]) : 0.0f;\n"
       << "    for (short j = 0; j < 4; ++j) { ofb0[i * 4 + j] *= inv;" << (D == 32 ? " ofb1[i * 4 + j] *= inv;" : "") << " }\n"
       << "    int r = q1 + sc.y + i * 8;\n"
       << "    if (sc.x == 0 && r < N) { Lp[2 * r] = (row_lb[i] > 0.0f) ? row_mb[i] : -INFINITY; Lp[2 * r + 1] = inv; }\n"
       << "  }\n"
       << "  store_frag_rows(ofb0, Yp, q1, 0, N, hd, sc);\n"
       << (D == 32 ? "  store_frag_rows(ofb1, Yp, q1, 16, N, hd, sc);\n" : "")
       << "}\n";
  }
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

// NAX Backward dQ + dBias:
// db_o_n2=true:  bounded fixed-slab O(N^2) FP32 dBslab[S, H, N, N] via contiguous
//                batch-group loop per slab (zero atomics, 100% deterministic FP32).
// db_o_n2=false: legacy fbc4 O(N^3) BF16 dBpart[nbg, H, N, N] (1 bg per TG).
std::string MakeBwdDqBody(int D, bool qkvg, bool db_o_n2) {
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
     << "const int z_id = int(threadgroup_position_in_grid.z);\n"
     << "const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup, tid = sg * 32 + lane;\n"
     << "const short2 sc = nax_coord(lane);\n"
     << "const auto bp = bias + long(h) * long(N) * long(N);\n"
     << "const bool q_full = (q0 + 16 <= N);\n"
     << "const int r0 = q0 + sc.y, r1 = r0 + 8;\n"
     << "const bool r0_in = (r0 < N), r1_in = (r1 < N);\n"
     << "const auto brow0 = bp + long(r0_in ? r0 : 0) * long(N);\n"
     << "const auto brow1 = bp + long(r1_in ? r1 : 0) * long(N);\n"
     << "const float lo = -1.0e8f, hi = 1.0e8f; const int smem_base = int(sg) * 512;\n"
     << "threadgroup float ds_smem[" << (kBgWarps * 512) << "];\n";
  if (db_o_n2) {
    ss << "const int nbg = (B + " << (kBgWarps - 1) << ") / " << kBgWarps << ";\n"
       << "const int S = int(threadgroups_per_grid.z);\n"
       << "const int bg_begin = (z_id * nbg) / S;\n"
       << "const int bg_end = ((z_id + 1) * nbg) / S;\n"
       << "device float* dBp = dBslab + (long(z_id) * H + long(h)) * long(N) * long(N);\n";
  } else {
    ss << "const int bg_begin = z_id, bg_end = z_id + 1;\n"
       << "device bf16* dBp = dBpart + (long(z_id) * H + long(h)) * long(N) * long(N);\n";
  }
  ss << "for (int bg = bg_begin; bg < bg_end; ++bg) {\n";
  if (db_o_n2) {
    ss << "  const bool first_bg = (bg == bg_begin);\n";
  }
  ss << "  const int b = bg * " << kBgWarps << " + int(sg);\n"
     << "  const bool b_ok = (b < B);\n"
     << "  const int b_clamped = b_ok ? b : 0;\n"
     << "  const long bh_hd = long(b_clamped) * long(N) * long(hd) + long(h) * " << D << ";\n"
     << "  const long bhn_off = (long(b_clamped) * H + long(h)) * long(N);\n";
  if (qkvg) {
    ss << "  const long base_b = long(b_clamped) * long(N) * long(ld) + long(h) * " << D << ";\n"
       << "  const device bf16* Qp = QKVG + base_b;\n"
       << "  const device bf16* Kp = QKVG + base_b + hd;\n"
       << "  const device bf16* Vp = QKVG + base_b + 2 * hd;\n";
  } else {
    ss << "  const device bf16* Qp = Q + bh_hd;\n"
       << "  const device bf16* Kp = K + bh_hd;\n"
       << "  const device bf16* Vp = V + bh_hd;\n";
  }
  ss << "  const device bf16* Gp = G + bh_hd;\n"
     << "  device bf16* dQp = dQ + bh_hd;\n"
     << "  const auto Lp = L + bhn_off * 2; const auto Dp = D + bhn_off;\n"
     << "  const long mb = (mask_shape[0] == 1) ? 0 : long(b_clamped);\n"
     << "  const auto mp = mask + mb * long(N);\n"
     << "  frag_bf16 qf0, gf0" << (D == 32 ? ", qf1, gf1" : "") << ";\n"
     << "  if (b_ok) {\n"
     << "    if (q_full) {\n"
     << "      load_frag_vec(qf0, Qp, q0, 0, ld, sc); load_frag_vec(gf0, Gp, q0, 0, hd, sc);\n"
     << (D == 32 ? "      load_frag_vec(qf1, Qp, q0, 16, ld, sc); load_frag_vec(gf1, Gp, q0, 16, hd, sc);\n" : "")
     << "    } else {\n"
     << "      load_frag_rows(qf0, Qp, q0, 0, N, ld, sc); load_frag_rows(gf0, Gp, q0, 0, N, hd, sc);\n"
     << (D == 32 ? "      load_frag_rows(qf1, Qp, q0, 16, N, ld, sc); load_frag_rows(gf1, Gp, q0, 16, N, hd, sc);\n" : "")
     << "    }\n"
     << "  }\n"
     << "  const bool r0ok = b_ok && r0_in, r1ok = b_ok && r1_in;\n"
     << "  float lm_row[2] = {r0ok ? Lp[2 * r0] : -INFINITY, r1ok ? Lp[2 * r1] : -INFINITY};\n"
     << "  float li_row[2] = {r0ok ? Lp[2 * r0 + 1] : 0.0f, r1ok ? Lp[2 * r1 + 1] : 0.0f};\n"
     << "  float d_row[2] = {r0ok ? Dp[r0] : 0.0f, r1ok ? Dp[r1] : 0.0f};\n"
     << "  frag_f32 dqf0 = frag_f32(0.0f)" << (D == 32 ? ", dqf1 = frag_f32(0.0f)" : "") << ";\n"
     << "  for (int k0 = 0; k0 < N; k0 += 32) {\n"
     << "    const bool k_full = (k0 + 32 <= N);\n"
     << "    if (b_ok) {\n"
     << "      frag_bf16 k00, k10, v00, v10" << (D == 32 ? ", k01, k11, v01, v11" : "") << ";\n"
     << "      if (k_full) {\n"
     << "        load_frag_vec(k00, Kp, k0, 0, ld, sc); load_frag_vec(k10, Kp, k0 + 16, 0, ld, sc);\n"
     << "        load_frag_vec(v00, Vp, k0, 0, ld, sc); load_frag_vec(v10, Vp, k0 + 16, 0, ld, sc);\n"
     << (D == 32 ? "        load_frag_vec(k01, Kp, k0, 16, ld, sc); load_frag_vec(k11, Kp, k0 + 16, 16, ld, sc);\n        load_frag_vec(v01, Vp, k0, 16, ld, sc); load_frag_vec(v11, Vp, k0 + 16, 16, ld, sc);\n" : "")
     << "      } else {\n"
     << "        load_frag_rows(k00, Kp, k0, 0, N, ld, sc); load_frag_rows(k10, Kp, k0 + 16, 0, N, ld, sc);\n"
     << "        load_frag_rows(v00, Vp, k0, 0, N, ld, sc); load_frag_rows(v10, Vp, k0 + 16, 0, N, ld, sc);\n"
     << (D == 32 ? "        load_frag_rows(k01, Kp, k0, 16, N, ld, sc); load_frag_rows(k11, Kp, k0 + 16, 16, N, ld, sc);\n        load_frag_rows(v01, Vp, k0, 16, N, ld, sc); load_frag_rows(v11, Vp, k0 + 16, 16, N, ld, sc);\n" : "")
     << "      }\n"
     << "      frag_f32 s0 = frag_f32(0.0f), s1 = frag_f32(0.0f);\n"
     << "      nax_mma_16x32x16<true>(s0, s1, qf0, k00, k10);\n"
     << (D == 32 ? "      nax_mma_16x32x16<true>(s0, s1, qf1, k01, k11);\n" : "")
     << "      frag_f32 dp0 = frag_f32(0.0f), dp1 = frag_f32(0.0f);\n"
     << "      nax_mma_16x32x16<true>(dp0, dp1, gf0, v00, v10);\n"
     << (D == 32 ? "      nax_mma_16x32x16<true>(dp0, dp1, gf1, v01, v11);\n" : "")
     << "      frag_bf16 ds0, ds1;\n"
     << "      for (short i = 0; i < 2; ++i) {\n"
     << "        bool rok = (i == 0) ? r0ok : r1ok; float lm = lm_row[i], li = li_row[i], di = d_row[i];\n"
     << "        const auto brow = (i == 0) ? brow0 : brow1;\n"
     << "        int sr_off = smem_base + (sc.y + i * 8) * 32 + sc.x;\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          int c0 = k0 + sc.x + j, c1 = c0 + 16; float dsv0 = 0.0f, dsv1 = 0.0f;\n"
     << "          if (rok && c0 < N && li > 0.0f) {\n"
     << "            float z = s0[i * 4 + j] + float(mp[c0]) + float(brow[c0]); float c = clamp(z, lo, hi);\n"
     << "            float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "            dsv0 = (fast::exp2((c - lm) * kLog2E) * li) * (dp0[i * 4 + j] - di) * cd;\n"
     << "          }\n"
     << "          if (rok && c1 < N && li > 0.0f) {\n"
     << "            float z = s1[i * 4 + j] + float(mp[c1]) + float(brow[c1]); float c = clamp(z, lo, hi);\n"
     << "            float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "            dsv1 = (fast::exp2((c - lm) * kLog2E) * li) * (dp1[i * 4 + j] - di) * cd;\n"
     << "          }\n"
     << "          ds0[i * 4 + j] = bf16(dsv0); ds1[i * 4 + j] = bf16(dsv1);\n"
     << "          ds_smem[sr_off + j] = dsv0; ds_smem[sr_off + 16 + j] = dsv1;\n"
     << "        }\n"
     << "      }\n";
  if (D == 32) {
    ss << "      nax_mma_16x32x16<false>(dqf0, dqf1, ds0, k00, k01);\n"
       << "      nax_mma_16x32x16<false>(dqf0, dqf1, ds1, k10, k11);\n";
  } else {
    ss << "      nax_mma_16x16x32<false>(dqf0, ds0, ds1, k00, k10);\n";
  }
  ss << "    } else {\n"
     << "      for (short i = 0; i < 2; ++i) {\n"
     << "        int sr_off = smem_base + (sc.y + i * 8) * 32 + sc.x;\n"
     << "        for (short j = 0; j < 4; ++j) { ds_smem[sr_off + j] = 0.0f; ds_smem[sr_off + 16 + j] = 0.0f; }\n"
     << "      }\n"
     << "    }\n"
     << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "    for (int idx = int(tid); idx < 512; idx += " << (kBgWarps * 32) << ") {\n"
     << "      float sum = (ds_smem[idx] + ds_smem[512 + idx]) + (ds_smem[1024 + idx] + ds_smem[1536 + idx]);\n"
     << "      int gr = q0 + (idx >> 5), gc = k0 + (idx & 31);\n"
     << "      if (gr < N && gc < N) {\n"
     << "        const long off = long(gr) * long(N) + gc;\n";
  if (db_o_n2) {
    ss << "        if (first_bg) dBp[off] = sum; else dBp[off] += sum;\n";
  } else {
    ss << "        dBp[off] = bf16(sum);\n";
  }
  ss << "      }\n"
     << "    }\n"
     << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "  }\n"
     << "  if (b_ok) {\n"
     << "    store_frag_rows(dqf0, dQp, q0, 0, N, hd, sc);\n"
     << (D == 32 ? "    store_frag_rows(dqf1, dQp, q0, 16, N, hd, sc);\n" : "")
     << "  }\n"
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
     << "const auto Lp = L + bhn_off * 2; const auto Dp = D + bhn_off;\n"
     << "const long mb = (mask_shape[0] == 1) ? 0 : long(b);\n"
     << "const auto mp = mask + mb * long(N);\n"
     << "const auto btp = biasT + long(h) * long(N) * long(N);\n"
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
     << "const auto btrow0 = btp + long(kr0ok ? kr0 : 0) * long(N);\n"
     << "const auto btrow1 = btp + long(kr1ok ? kr1 : 0) * long(N);\n"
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
     << "    const auto btrow = (i == 0) ? btrow0 : btrow1;\n"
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

// ============================================================================
// Portable Apple7+ (M1-M5) simdgroup_matrix Headers & Kernels
// ============================================================================
// Rules from colabfold-metal METAL.md:
// - ALWAYS stage K/V/Q/G through threadgroup memory (NEVER direct device simdgroup_load).
// - ALWAYS fully unroll loops over simdgroup_matrix arrays (LF_UNROLL) so M1/M2 static
//   register allocation never spills to thread memory.
// - M1/M2 (g13-g14): simdgroup_half8x8 + exact power-of-2 FP16 grad scaling in backward
//   to prevent underflow/overflow across 60 orders of magnitude.
// - M3+ (g15+): simdgroup_bfloat8x8 with full FP32 exponent range.

std::string MakeSgHeader(bool use_bfloat) {
  std::ostringstream ss;
  ss << R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

#define LF_UNROLL _Pragma("clang loop unroll(full)")
using bf16 = bfloat16_t;
using bf16x2 = vec<bf16, 2>;
using bf16x4 = vec<bf16, 4>;
constant float kLog2E = 1.4426950408889634f;
)MSL";
  if (use_bfloat) {
    ss << R"MSL(
using mat_t = bfloat;
using mat2_t = vec<bfloat, 2>;
using mat4_t = vec<bfloat, 4>;
using sg_mat = simdgroup_bfloat8x8;
inline mat_t to_mat_f(float x) { return bfloat(x); }
inline mat_t to_mat_bf(bf16 x) { return bfloat(x); }
inline mat2_t to_mat2_bf(bf16x2 v) { return mat2_t(bfloat(v[0]), bfloat(v[1])); }
inline mat4_t to_mat4_bf(bf16x4 v) { return mat4_t(bfloat(v[0]), bfloat(v[1]), bfloat(v[2]), bfloat(v[3])); }
)MSL";
  } else {
    ss << R"MSL(
using mat_t = half;
using mat2_t = half2;
using mat4_t = half4;
using sg_mat = simdgroup_half8x8;
inline mat_t to_mat_f(float x) { return half(clamp(x, -65504.0f, 65504.0f)); }
inline mat_t to_mat_bf(bf16 x) { return to_mat_f(float(x)); }
inline mat2_t to_mat2_bf(bf16x2 v) { return half2(to_mat_bf(v[0]), to_mat_bf(v[1])); }
inline mat4_t to_mat4_bf(bf16x4 v) {
  return half4(to_mat_bf(v[0]), to_mat_bf(v[1]), to_mat_bf(v[2]), to_mat_bf(v[3]));
}
inline float2 compute_pow2_scale(float vmax) {
  if (!isfinite(vmax) || vmax <= 0.0f) return float2(1.0f, 1.0f);
  int e_max = int((as_type<uint>(vmax) >> 23) & 0xffu) - 127;
  int s_exp = clamp(5 - e_max, -100, 100);
  float sc = as_type<float>(uint(127 + s_exp) << 23);
  float inv_sc = as_type<float>(uint(127 - s_exp) << 23);
  return float2(sc, inv_sc);
}
)MSL";
  }
  return ss.str();
}

// Portable simdgroup_matrix Forward: QB=32 (4 simdgroups x 8 rows), KT=16, LD=D+8.
std::string MakeSgFwdBody(int D, bool qkvg) {
  const int DF = D / 8;
  const int LD = D + 8;
  std::ostringstream ss;
  if (qkvg) {
    ss << "const int N = QKVG_shape[1], H = QKVG_shape[3];\n"
       << "const int hd = H * " << D << "; const int ld = 4 * hd;\n";
  } else {
    ss << "const int N = Q_shape[1], H = Q_shape[2];\n"
       << "const int hd = H * " << D << "; const int ld = hd;\n";
  }
  ss << "const int b = int(threadgroup_position_in_grid.z);\n"
     << "const int h = int(threadgroup_position_in_grid.y);\n"
     << "const int q0 = int(threadgroup_position_in_grid.x) * 32;\n"
     << "if (q0 >= N) return;\n"
     << "const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;\n"
     << "const uint tid = uint(sg) * 32u + uint(lane);\n"
     << "constexpr int LD = " << LD << ", DF = " << DF << ";\n"
     << "threadgroup mat_t smem[32 * LD];\n"
     << "threadgroup mat_t* Qs = smem;\n"
     << "threadgroup mat_t* Ks = smem;\n"
     << "threadgroup mat_t* Vs = smem + 16 * LD;\n";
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
     << "const auto mp = mask + mb * long(N);\n"
     << "const auto bp = bias + long(h) * long(N) * long(N);\n"
     << "{\n"
     << "  const int qi = int(tid >> 2), q = q0 + qi;\n";
  if (D == 16) {
    ss << "  const int d = int(tid & 3u) * 4;\n"
       << "  bf16x4 v0 = (q < N) ? *(const device bf16x4*)(Qp + long(q) * ld + d) : bf16x4(bf16(0.0f));\n"
       << "  *(threadgroup mat4_t*)(Qs + qi * LD + d) = to_mat4_bf(v0);\n";
  } else {
    ss << "  const int d = int(tid & 3u) * 8;\n"
       << "  bf16x4 v0 = (q < N) ? *(const device bf16x4*)(Qp + long(q) * ld + d) : bf16x4(bf16(0.0f));\n"
       << "  bf16x4 v1 = (q < N) ? *(const device bf16x4*)(Qp + long(q) * ld + d + 4) : bf16x4(bf16(0.0f));\n"
       << "  *(threadgroup mat4_t*)(Qs + qi * LD + d) = to_mat4_bf(v0);\n"
       << "  *(threadgroup mat4_t*)(Qs + qi * LD + d + 4) = to_mat4_bf(v1);\n";
  }
  ss << "}\n"
     << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "sg_mat qf[DF];\n"
     << "LF_UNROLL for (int dk = 0; dk < DF; ++dk)\n"
     << "  simdgroup_load(qf[dk], Qs + (int(sg) * 8) * LD + dk * 8, LD);\n"
     << "simdgroup_float8x8 o[DF];\n"
     << "LF_UNROLL for (int c = 0; c < DF; ++c) o[c] = simdgroup_float8x8(0);\n"
     << "const int sm = int(lane / 16) * 4 + int(lane % 8) / 2;\n"
     << "const int sn = (int(lane / 8) % 2) * 4 + int(lane % 2) * 2;\n"
     << "const bool sg_active = (q0 + int(sg) * 8 < N);\n"
     << "const int q_row = q0 + int(sg) * 8 + sm;\n"
     << "const bool q_ok = (q_row < N);\n"
     << "const auto brow = bp + long(q_ok ? q_row : 0) * long(N);\n"
     << "float row_m = -INFINITY, row_l = 0.0f;\n"
     << "const float lo = -1.0e8f, hi = 1.0e8f;\n"
     << "for (int k0 = 0; k0 < N; k0 += 16) {\n"
     << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
  if (D == 16) {
    ss << "  {\n"
       << "    const int e = int(tid & 63u), ki = e >> 2, d = (e & 3) * 4, k = k0 + ki;\n"
       << "    const device bf16* src = (tid < 64u) ? Kp : Vp;\n"
       << "    bf16x4 v = (k < N) ? *(const device bf16x4*)(src + long(k) * ld + d) : bf16x4(bf16(0.0f));\n"
       << "    threadgroup mat_t* dst = ((tid < 64u) ? Ks : Vs) + ki * LD + d;\n"
       << "    *(threadgroup mat4_t*)dst = to_mat4_bf(v);\n"
       << "  }\n";
  } else {
    ss << "  {\n"
       << "    const int ki = int(tid >> 3), d = int(tid & 7u) * 4, k = k0 + ki;\n"
       << "    bf16x4 kv = (k < N) ? *(const device bf16x4*)(Kp + long(k) * ld + d) : bf16x4(bf16(0.0f));\n"
       << "    bf16x4 vv = (k < N) ? *(const device bf16x4*)(Vp + long(k) * ld + d) : bf16x4(bf16(0.0f));\n"
       << "    *(threadgroup mat4_t*)(Ks + ki * LD + d) = to_mat4_bf(kv);\n"
       << "    *(threadgroup mat4_t*)(Vs + ki * LD + d) = to_mat4_bf(vv);\n"
       << "  }\n";
  }
  ss << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "  if (!sg_active) continue;\n"
     << "  simdgroup_float8x8 s[2];\n"
     << "  s[0] = simdgroup_float8x8(0); s[1] = simdgroup_float8x8(0);\n"
     << "  LF_UNROLL for (int j = 0; j < 2; ++j) {\n"
     << "    LF_UNROLL for (int dk = 0; dk < DF; ++dk) {\n"
     << "      sg_mat kt;\n"
     << "      simdgroup_load(kt, Ks + (j * 8) * LD + dk * 8, LD, ulong2(0, 0), true);\n"
     << "      simdgroup_multiply_accumulate(s[j], qf[dk], kt, s[j]);\n"
     << "    }\n"
     << "  }\n"
     << "  float rmax = row_m;\n"
     << "  LF_UNROLL for (int j = 0; j < 2; ++j) {\n"
     << "    thread auto& e = s[j].thread_elements();\n"
     << "    LF_UNROLL for (int t = 0; t < 2; ++t) {\n"
     << "      int c = k0 + j * 8 + sn + t;\n"
     << "      float v = (q_ok && c < N) ? clamp(e[t] + float(mp[c]) + float(brow[c]), lo, hi) : -INFINITY;\n"
     << "      e[t] = v; rmax = max(rmax, v);\n"
     << "    }\n"
     << "  }\n"
     << "  rmax = max(rmax, simd_shuffle_xor(rmax, ushort(1)));\n"
     << "  rmax = max(rmax, simd_shuffle_xor(rmax, ushort(8)));\n"
     << "  float alpha = (isinf(rmax) || isinf(row_m)) ? 0.0f : fast::exp2((row_m - rmax) * kLog2E);\n"
     << "  row_m = rmax; row_l *= alpha;\n"
     << "  LF_UNROLL for (int c = 0; c < DF; ++c) {\n"
     << "    thread auto& oe = o[c].thread_elements(); oe[0] *= alpha; oe[1] *= alpha;\n"
     << "  }\n"
     << "  sg_mat p[2]; float rsum = 0.0f;\n"
     << "  LF_UNROLL for (int j = 0; j < 2; ++j) {\n"
     << "    thread auto& e = s[j].thread_elements();\n"
     << "    thread auto& pe = p[j].thread_elements();\n"
     << "    LF_UNROLL for (int t = 0; t < 2; ++t) {\n"
     << "      float pv = (isinf(rmax) || isinf(e[t])) ? 0.0f : fast::exp2((e[t] - rmax) * kLog2E);\n"
     << "      rsum += pv; pe[t] = to_mat_f(pv);\n"
     << "    }\n"
     << "  }\n"
     << "  rsum += simd_shuffle_xor(rsum, ushort(1));\n"
     << "  rsum += simd_shuffle_xor(rsum, ushort(8));\n"
     << "  row_l += rsum;\n"
     << "  LF_UNROLL for (int j = 0; j < 2; ++j) {\n"
     << "    LF_UNROLL for (int c = 0; c < DF; ++c) {\n"
     << "      sg_mat vf;\n"
     << "      simdgroup_load(vf, Vs + (j * 8) * LD + c * 8, LD);\n"
     << "      simdgroup_multiply_accumulate(o[c], p[j], vf, o[c]);\n"
     << "    }\n"
     << "  }\n"
     << "}\n"
     << "if (q_ok) {\n"
     << "  const float inv = (row_l > 0.0f) ? (1.0f / row_l) : 0.0f;\n"
     << "  if (sn == 0) {\n"
     << "    Lp[2 * q_row] = (row_l > 0.0f) ? row_m : -INFINITY;\n"
     << "    Lp[2 * q_row + 1] = inv;\n"
     << "  }\n";
  if (qkvg) {
    ss << "  const device bf16* gp_row = Gatep + long(q_row) * ld;\n"
       << "  device bf16* yp_row = Yp + long(q_row) * hd;\n"
       << "  LF_UNROLL for (int c = 0; c < DF; ++c) {\n"
       << "    thread auto& oe = o[c].thread_elements();\n"
       << "    const int d = c * 8 + sn;\n"
       << "    bf16x2 gv = *(const device bf16x2*)(gp_row + d);\n"
       << "    bf16x2 gbv = *(const device bf16x2*)(gbp + d);\n"
       << "    float s0 = 1.0f / (1.0f + exp(-(float(gv[0]) + float(gbv[0]))));\n"
       << "    float s1 = 1.0f / (1.0f + exp(-(float(gv[1]) + float(gbv[1]))));\n"
       << "    *(device bf16x2*)(yp_row + d) = bf16x2(bf16((oe[0] * inv) * s0), bf16((oe[1] * inv) * s1));\n"
       << "  }\n";
  } else {
    ss << "  device bf16* yp_row = Yp + long(q_row) * hd;\n"
       << "  LF_UNROLL for (int c = 0; c < DF; ++c) {\n"
       << "    thread auto& oe = o[c].thread_elements();\n"
       << "    const int d = c * 8 + sn;\n"
       << "    *(device bf16x2*)(yp_row + d) = bf16x2(bf16(oe[0] * inv), bf16(oe[1] * inv));\n"
       << "  }\n";
  }
  ss << "}\n";
  return ss.str();
}

// Portable simdgroup_matrix Backward dQ + dBias:
// BQ=8, KT=16, 4 simdgroups (each owns 1 batch b = bg*4 + sg with private staged
// Ks/Vs slice of 32*LD mat_t; shared 2 KB ds_smem reduces across the 4 batches).
std::string MakeSgBwdDqBody(int D, bool qkvg, bool use_bfloat, bool db_o_n2) {
  const int DF = D / 8;
  const int LD = D + 8;
  std::ostringstream ss;
  if (qkvg) {
    ss << "const int B = QKVG_shape[0], N = QKVG_shape[1], H = QKVG_shape[3];\n"
       << "const int hd = H * " << D << "; const int ld = 4 * hd;\n";
  } else {
    ss << "const int B = Q_shape[0], N = Q_shape[1], H = Q_shape[2];\n"
       << "const int hd = H * " << D << "; const int ld = hd;\n";
  }
  ss << "const int q0 = int(threadgroup_position_in_grid.x) * 8;\n"
     << "const int h = int(threadgroup_position_in_grid.y);\n"
     << "const int z_id = int(threadgroup_position_in_grid.z);\n"
     << "const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;\n"
     << "const uint tid = uint(sg) * 32u + uint(lane);\n"
     << "constexpr int LD = " << LD << ", DF = " << DF << ";\n"
     << "threadgroup mat_t smem[" << kBgWarps << " * 32 * LD];\n"
     << "threadgroup float ds_smem[" << (kBgWarps * 128) << "];\n"
     << "threadgroup mat_t* smem_sg = smem + int(sg) * (32 * LD);\n"
     << "threadgroup mat_t* Qs = smem_sg;\n"
     << "threadgroup mat_t* Gs = smem_sg + 8 * LD;\n"
     << "threadgroup mat_t* Ks = smem_sg;\n"
     << "threadgroup mat_t* Vs = smem_sg + 16 * LD;\n"
     << "const int sm = int(lane / 16) * 4 + int(lane % 8) / 2;\n"
     << "const int sn = (int(lane / 8) % 2) * 4 + int(lane % 2) * 2;\n"
     << "const int q_row = q0 + sm;\n"
     << "const bool q_in = (q_row < N);\n"
     << "const auto bp = bias + long(h) * long(N) * long(N);\n"
     << "const auto brow = bp + long(q_in ? q_row : 0) * long(N);\n"
     << "const float lo = -1.0e8f, hi = 1.0e8f;\n"
     << "const int smem_base = int(sg) * 128;\n";
  if (db_o_n2) {
    ss << "const int nbg = (B + " << (kBgWarps - 1) << ") / " << kBgWarps << ";\n"
       << "const int S = int(threadgroups_per_grid.z);\n"
       << "const int bg_begin = (z_id * nbg) / S;\n"
       << "const int bg_end = ((z_id + 1) * nbg) / S;\n"
       << "device float* dBp = dBslab + (long(z_id) * H + long(h)) * long(N) * long(N);\n";
  } else {
    ss << "const int bg_begin = z_id, bg_end = z_id + 1;\n"
       << "device bf16* dBp = dBpart + (long(z_id) * H + long(h)) * long(N) * long(N);\n";
  }
  ss << "for (int bg = bg_begin; bg < bg_end; ++bg) {\n";
  if (db_o_n2) {
    ss << "  const bool first_bg = (bg == bg_begin);\n";
  }
  ss << "  const int b = bg * " << kBgWarps << " + int(sg);\n"
     << "  const bool b_ok = (b < B);\n"
     << "  const int b_clamped = b_ok ? b : 0;\n"
     << "  const long bh_hd = long(b_clamped) * long(N) * long(hd) + long(h) * " << D << ";\n"
     << "  const long bhn_off = (long(b_clamped) * H + long(h)) * long(N);\n";
  if (qkvg) {
    ss << "  const long base_b = long(b_clamped) * long(N) * long(ld) + long(h) * " << D << ";\n"
       << "  const device bf16* Qp = QKVG + base_b;\n"
       << "  const device bf16* Kp = QKVG + base_b + hd;\n"
       << "  const device bf16* Vp = QKVG + base_b + 2 * hd;\n";
  } else {
    ss << "  const device bf16* Qp = Q + bh_hd;\n"
       << "  const device bf16* Kp = K + bh_hd;\n"
       << "  const device bf16* Vp = V + bh_hd;\n";
  }
  ss << "  const device bf16* Gp = G + bh_hd;\n"
     << "  device bf16* dQp = dQ + bh_hd;\n"
     << "  const auto Lp = L + bhn_off * 2; const auto Dp = D + bhn_off;\n"
     << "  const long mb = (mask_shape[0] == 1) ? 0 : long(b_clamped);\n"
     << "  const auto mp = mask + mb * long(N);\n"
     << "  sg_mat qf[DF], gf[DF];\n"
     << "  simdgroup_float8x8 dqf[DF];\n"
     << "  LF_UNROLL for (int c = 0; c < DF; ++c) dqf[c] = simdgroup_float8x8(0);\n";
  if (!use_bfloat) {
    ss << "  float g_scale = 1.0f, inv_g_scale = 1.0f;\n";
  }
  ss << "  if (b_ok) {\n"
     << "    const int qi = int(lane) >> 2, rq = q0 + qi;\n";
  if (D == 16) {
    ss << "    const int d = int(lane & 3u) * 4;\n"
       << "    bf16x4 qv0 = (rq < N) ? *(const device bf16x4*)(Qp + long(rq) * ld + d) : bf16x4(bf16(0.0f));\n"
       << "    bf16x4 gv0 = (rq < N) ? *(const device bf16x4*)(Gp + long(rq) * hd + d) : bf16x4(bf16(0.0f));\n"
       << "    *(threadgroup mat4_t*)(Qs + qi * LD + d) = to_mat4_bf(qv0);\n";
    if (use_bfloat) {
      ss << "    *(threadgroup mat4_t*)(Gs + qi * LD + d) = to_mat4_bf(gv0);\n";
    } else {
      ss << "    float4 gf0 = float4(float(gv0[0]), float(gv0[1]), float(gv0[2]), float(gv0[3]));\n"
         << "    float lmax = max(max(fabs(gf0.x), fabs(gf0.y)), max(fabs(gf0.z), fabs(gf0.w)));\n"
         << "    float2 sc = compute_pow2_scale(simd_max(lmax)); g_scale = sc.x; inv_g_scale = sc.y;\n"
         << "    gf0 *= g_scale;\n"
         << "    *(threadgroup half4*)(Gs + qi * LD + d) = half4(to_mat_f(gf0.x), to_mat_f(gf0.y), to_mat_f(gf0.z), to_mat_f(gf0.w));\n";
    }
  } else {
    ss << "    const int d = int(lane & 3u) * 8;\n"
       << "    bf16x4 qv0 = (rq < N) ? *(const device bf16x4*)(Qp + long(rq) * ld + d) : bf16x4(bf16(0.0f));\n"
       << "    bf16x4 qv1 = (rq < N) ? *(const device bf16x4*)(Qp + long(rq) * ld + d + 4) : bf16x4(bf16(0.0f));\n"
       << "    bf16x4 gv0 = (rq < N) ? *(const device bf16x4*)(Gp + long(rq) * hd + d) : bf16x4(bf16(0.0f));\n"
       << "    bf16x4 gv1 = (rq < N) ? *(const device bf16x4*)(Gp + long(rq) * hd + d + 4) : bf16x4(bf16(0.0f));\n"
       << "    *(threadgroup mat4_t*)(Qs + qi * LD + d) = to_mat4_bf(qv0);\n"
       << "    *(threadgroup mat4_t*)(Qs + qi * LD + d + 4) = to_mat4_bf(qv1);\n";
    if (use_bfloat) {
      ss << "    *(threadgroup mat4_t*)(Gs + qi * LD + d) = to_mat4_bf(gv0);\n"
         << "    *(threadgroup mat4_t*)(Gs + qi * LD + d + 4) = to_mat4_bf(gv1);\n";
    } else {
      ss << "    float4 gf0 = float4(float(gv0[0]), float(gv0[1]), float(gv0[2]), float(gv0[3]));\n"
         << "    float4 gf1 = float4(float(gv1[0]), float(gv1[1]), float(gv1[2]), float(gv1[3]));\n"
         << "    float lmax0 = max(max(fabs(gf0.x), fabs(gf0.y)), max(fabs(gf0.z), fabs(gf0.w)));\n"
         << "    float lmax1 = max(max(fabs(gf1.x), fabs(gf1.y)), max(fabs(gf1.z), fabs(gf1.w)));\n"
         << "    float2 sc = compute_pow2_scale(simd_max(max(lmax0, lmax1))); g_scale = sc.x; inv_g_scale = sc.y;\n"
         << "    gf0 *= g_scale; gf1 *= g_scale;\n"
         << "    *(threadgroup half4*)(Gs + qi * LD + d) = half4(to_mat_f(gf0.x), to_mat_f(gf0.y), to_mat_f(gf0.z), to_mat_f(gf0.w));\n"
         << "    *(threadgroup half4*)(Gs + qi * LD + d + 4) = half4(to_mat_f(gf1.x), to_mat_f(gf1.y), to_mat_f(gf1.z), to_mat_f(gf1.w));\n";
    }
  }
  ss << "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "    LF_UNROLL for (int dk = 0; dk < DF; ++dk) {\n"
     << "      simdgroup_load(qf[dk], Qs + dk * 8, LD);\n"
     << "      simdgroup_load(gf[dk], Gs + dk * 8, LD);\n"
     << "    }\n"
     << "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "  }\n"
     << "  const bool rok = b_ok && q_in;\n"
     << "  const float lm = rok ? Lp[2 * q_row] : -INFINITY;\n"
     << "  const float li = rok ? Lp[2 * q_row + 1] : 0.0f;\n"
     << "  const float di = rok ? (" << (use_bfloat ? "Dp[q_row]" : "Dp[q_row] * g_scale") << ") : 0.0f;\n"
     << "  for (int k0 = 0; k0 < N; k0 += 16) {\n"
     << "    if (b_ok) {\n";
  if (D == 16) {
    ss << "      LF_UNROLL for (int it = 0; it < 2; ++it) {\n"
       << "        const int e = int(lane) + it * 32, ki = e >> 2, d = (e & 3) * 4, k = k0 + ki;\n"
       << "        bf16x4 kv = (k < N) ? *(const device bf16x4*)(Kp + long(k) * ld + d) : bf16x4(bf16(0.0f));\n"
       << "        bf16x4 vv = (k < N) ? *(const device bf16x4*)(Vp + long(k) * ld + d) : bf16x4(bf16(0.0f));\n"
       << "        *(threadgroup mat4_t*)(Ks + ki * LD + d) = to_mat4_bf(kv);\n"
       << "        *(threadgroup mat4_t*)(Vs + ki * LD + d) = to_mat4_bf(vv);\n"
       << "      }\n";
  } else {
    ss << "      LF_UNROLL for (int it = 0; it < 4; ++it) {\n"
       << "        const int e = int(lane) + it * 32, ki = e >> 3, d = (e & 7) * 4, k = k0 + ki;\n"
       << "        bf16x4 kv = (k < N) ? *(const device bf16x4*)(Kp + long(k) * ld + d) : bf16x4(bf16(0.0f));\n"
       << "        bf16x4 vv = (k < N) ? *(const device bf16x4*)(Vp + long(k) * ld + d) : bf16x4(bf16(0.0f));\n"
       << "        *(threadgroup mat4_t*)(Ks + ki * LD + d) = to_mat4_bf(kv);\n"
       << "        *(threadgroup mat4_t*)(Vs + ki * LD + d) = to_mat4_bf(vv);\n"
       << "      }\n";
  }
  ss << "      simdgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "      simdgroup_float8x8 s[2], dp[2];\n"
     << "      s[0] = simdgroup_float8x8(0); s[1] = simdgroup_float8x8(0);\n"
     << "      dp[0] = simdgroup_float8x8(0); dp[1] = simdgroup_float8x8(0);\n"
     << "      LF_UNROLL for (int j = 0; j < 2; ++j) {\n"
     << "        LF_UNROLL for (int dk = 0; dk < DF; ++dk) {\n"
     << "          sg_mat kt, vt;\n"
     << "          simdgroup_load(kt, Ks + (j * 8) * LD + dk * 8, LD, ulong2(0, 0), true);\n"
     << "          simdgroup_multiply_accumulate(s[j], qf[dk], kt, s[j]);\n"
     << "          simdgroup_load(vt, Vs + (j * 8) * LD + dk * 8, LD, ulong2(0, 0), true);\n"
     << "          simdgroup_multiply_accumulate(dp[j], gf[dk], vt, dp[j]);\n"
     << "        }\n"
     << "      }\n"
     << "      sg_mat ds[2];\n"
     << "      LF_UNROLL for (int j = 0; j < 2; ++j) {\n"
     << "        thread auto& se = s[j].thread_elements();\n"
     << "        thread auto& dpe = dp[j].thread_elements();\n"
     << "        thread auto& dse = ds[j].thread_elements();\n"
     << "        LF_UNROLL for (int t = 0; t < 2; ++t) {\n"
     << "          const int col = j * 8 + sn + t;\n"
     << "          const int gc = k0 + col;\n"
     << "          float dsv = 0.0f;\n"
     << "          if (rok && gc < N && li > 0.0f) {\n"
     << "            float z = se[t] + float(mp[gc]) + float(brow[gc]);\n"
     << "            float c = clamp(z, lo, hi);\n"
     << "            float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "            dsv = (fast::exp2((c - lm) * kLog2E) * li) * (dpe[t] - di) * cd;\n"
     << "          }\n"
     << "          dse[t] = to_mat_f(dsv);\n"
     << "          ds_smem[smem_base + sm * 16 + col] = " << (use_bfloat ? "dsv" : "(dsv * inv_g_scale)") << ";\n"
     << "        }\n"
     << "      }\n"
     << "      LF_UNROLL for (int j = 0; j < 2; ++j) {\n"
     << "        LF_UNROLL for (int c = 0; c < DF; ++c) {\n"
     << "          sg_mat kf;\n"
     << "          simdgroup_load(kf, Ks + (j * 8) * LD + c * 8, LD);\n"
     << "          simdgroup_multiply_accumulate(dqf[c], ds[j], kf, dqf[c]);\n"
     << "        }\n"
     << "      }\n"
     << "      simdgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "    } else {\n"
     << "      ds_smem[smem_base + sm * 16 + sn] = 0.0f;\n"
     << "      ds_smem[smem_base + sm * 16 + sn + 1] = 0.0f;\n"
     << "      ds_smem[smem_base + sm * 16 + 8 + sn] = 0.0f;\n"
     << "      ds_smem[smem_base + sm * 16 + 8 + sn + 1] = 0.0f;\n"
     << "    }\n"
     << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "    {\n"
     << "      const float sum = (ds_smem[tid] + ds_smem[128u + tid]) + (ds_smem[256u + tid] + ds_smem[384u + tid]);\n"
     << "      const int gr = q0 + int(tid >> 4), gc = k0 + int(tid & 15u);\n"
     << "      if (gr < N && gc < N) {\n"
     << "        const long off = long(gr) * long(N) + gc;\n";
  if (db_o_n2) {
    ss << "        if (first_bg) dBp[off] = sum; else dBp[off] += sum;\n";
  } else {
    ss << "        dBp[off] = bf16(sum);\n";
  }
  ss << "      }\n"
     << "    }\n"
     << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "  }\n"
     << "  if (rok) {\n"
     << "    device bf16* dqp_row = dQp + long(q_row) * hd;\n"
     << "    LF_UNROLL for (int c = 0; c < DF; ++c) {\n"
     << "      thread auto& dqe = dqf[c].thread_elements();\n"
     << "      const int d = c * 8 + sn;\n";
  if (use_bfloat) {
    ss << "      *(device bf16x2*)(dqp_row + d) = bf16x2(bf16(dqe[0]), bf16(dqe[1]));\n";
  } else {
    ss << "      *(device bf16x2*)(dqp_row + d) = bf16x2(bf16(dqe[0] * inv_g_scale), bf16(dqe[1] * inv_g_scale));\n";
  }
  ss << "    }\n"
     << "  }\n"
     << "}\n";
  return ss.str();
}

// Portable simdgroup_matrix Backward dK + dV:
// BK=32 (4 simdgroups x 8 keys), QT=16, LD=D+8; all 4 simdgroups share staged Qs/Gs.
std::string MakeSgBwdDkvBody(int D, bool qkvg, bool use_bfloat) {
  const int DF = D / 8;
  const int LD = D + 8;
  std::ostringstream ss;
  if (qkvg) {
    ss << "const int N = QKVG_shape[1], H = QKVG_shape[3];\n"
       << "const int hd = H * " << D << "; const int ld = 4 * hd;\n";
  } else {
    ss << "const int N = Q_shape[1], H = Q_shape[2];\n"
       << "const int hd = H * " << D << "; const int ld = hd;\n";
  }
  ss << "const int b = int(threadgroup_position_in_grid.z), h = int(threadgroup_position_in_grid.y);\n"
     << "const int k0 = int(threadgroup_position_in_grid.x) * 32;\n"
     << "if (k0 >= N) return;\n"
     << "const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;\n"
     << "const uint tid = uint(sg) * 32u + uint(lane);\n"
     << "constexpr int LD = " << LD << ", DF = " << DF << ";\n"
     << "threadgroup mat_t smem[32 * LD];\n"
     << "threadgroup mat_t* Qs = smem;\n"
     << "threadgroup mat_t* Gs = smem + 16 * LD;\n";
  if (!use_bfloat) {
    ss << "threadgroup float gmax_smem[4];\n";
  }
  ss << "const long bh_hd = long(b) * long(N) * long(hd) + long(h) * " << D << ";\n"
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
     << "const auto Lp = L + bhn_off * 2; const auto Dp = D + bhn_off;\n"
     << "const long mb = (mask_shape[0] == 1) ? 0 : long(b);\n"
     << "const auto mp = mask + mb * long(N);\n"
     << "const auto btp = biasT + long(h) * long(N) * long(N);\n"
     << "// Stage K[k0..k0+31] and load kf\n"
     << "{\n"
     << "  const int ki = int(tid >> 2), k = k0 + ki;\n";
  if (D == 16) {
    ss << "  const int d = int(tid & 3u) * 4;\n"
       << "  bf16x4 kv = (k < N) ? *(const device bf16x4*)(Kp + long(k) * ld + d) : bf16x4(bf16(0.0f));\n"
       << "  *(threadgroup mat4_t*)(smem + ki * LD + d) = to_mat4_bf(kv);\n";
  } else {
    ss << "  const int d = int(tid & 3u) * 8;\n"
       << "  bf16x4 kv0 = (k < N) ? *(const device bf16x4*)(Kp + long(k) * ld + d) : bf16x4(bf16(0.0f));\n"
       << "  bf16x4 kv1 = (k < N) ? *(const device bf16x4*)(Kp + long(k) * ld + d + 4) : bf16x4(bf16(0.0f));\n"
       << "  *(threadgroup mat4_t*)(smem + ki * LD + d) = to_mat4_bf(kv0);\n"
       << "  *(threadgroup mat4_t*)(smem + ki * LD + d + 4) = to_mat4_bf(kv1);\n";
  }
  ss << "}\n"
     << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "sg_mat kf[DF], vf[DF];\n"
     << "LF_UNROLL for (int dk = 0; dk < DF; ++dk)\n"
     << "  simdgroup_load(kf[dk], smem + (int(sg) * 8) * LD + dk * 8, LD);\n"
     << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "// Stage V[k0..k0+31] and load vf\n"
     << "{\n"
     << "  const int ki = int(tid >> 2), k = k0 + ki;\n";
  if (D == 16) {
    ss << "  const int d = int(tid & 3u) * 4;\n"
       << "  bf16x4 vv = (k < N) ? *(const device bf16x4*)(Vp + long(k) * ld + d) : bf16x4(bf16(0.0f));\n"
       << "  *(threadgroup mat4_t*)(smem + ki * LD + d) = to_mat4_bf(vv);\n";
  } else {
    ss << "  const int d = int(tid & 3u) * 8;\n"
       << "  bf16x4 vv0 = (k < N) ? *(const device bf16x4*)(Vp + long(k) * ld + d) : bf16x4(bf16(0.0f));\n"
       << "  bf16x4 vv1 = (k < N) ? *(const device bf16x4*)(Vp + long(k) * ld + d + 4) : bf16x4(bf16(0.0f));\n"
       << "  *(threadgroup mat4_t*)(smem + ki * LD + d) = to_mat4_bf(vv0);\n"
       << "  *(threadgroup mat4_t*)(smem + ki * LD + d + 4) = to_mat4_bf(vv1);\n";
  }
  ss << "}\n"
     << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "LF_UNROLL for (int dk = 0; dk < DF; ++dk)\n"
     << "  simdgroup_load(vf[dk], smem + (int(sg) * 8) * LD + dk * 8, LD);\n"
     << "simdgroup_float8x8 dkf[DF], dvf[DF];\n"
     << "LF_UNROLL for (int c = 0; c < DF; ++c) { dkf[c] = simdgroup_float8x8(0); dvf[c] = simdgroup_float8x8(0); }\n"
     << "const int sm = int(lane / 16) * 4 + int(lane % 8) / 2;\n"
     << "const int sn = (int(lane / 8) % 2) * 4 + int(lane % 2) * 2;\n"
     << "const bool sg_active = (k0 + int(sg) * 8 < N);\n"
     << "const int kr = k0 + int(sg) * 8 + sm;\n"
     << "const bool kr_ok = (kr < N);\n"
     << "const float mk = kr_ok ? float(mp[kr]) : -1.0e9f;\n"
     << "const auto btrow = btp + long(kr_ok ? kr : 0) * long(N);\n"
     << "const float lo = -1.0e8f, hi = 1.0e8f;\n"
     << "for (int q0 = 0; q0 < N; q0 += 16) {\n"
     << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
  if (!use_bfloat) {
    ss << "  float g_scale = 1.0f, inv_g_scale = 1.0f;\n";
  }
  ss << "  {\n"
     << "    const int qi = int(tid >> 3), q = q0 + qi;\n";
  if (D == 16) {
    ss << "    const int d = int(tid & 7u) * 2;\n"
       << "    bf16x2 qv = (q < N) ? *(const device bf16x2*)(Qp + long(q) * ld + d) : bf16x2(bf16(0.0f));\n"
       << "    bf16x2 gv = (q < N) ? *(const device bf16x2*)(Gp + long(q) * hd + d) : bf16x2(bf16(0.0f));\n"
       << "    *(threadgroup mat2_t*)(Qs + qi * LD + d) = to_mat2_bf(qv);\n";
    if (use_bfloat) {
      ss << "    *(threadgroup mat2_t*)(Gs + qi * LD + d) = to_mat2_bf(gv);\n";
    } else {
      ss << "    float2 gf_v = float2(float(gv[0]), float(gv[1]));\n"
         << "    float smax = simd_max(max(fabs(gf_v.x), fabs(gf_v.y)));\n"
         << "    if (lane == 0) gmax_smem[sg] = smax;\n"
         << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         << "    float tmax = max(max(gmax_smem[0], gmax_smem[1]), max(gmax_smem[2], gmax_smem[3]));\n"
         << "    float2 sc = compute_pow2_scale(tmax); g_scale = sc.x; inv_g_scale = sc.y;\n"
         << "    gf_v *= g_scale;\n"
         << "    *(threadgroup half2*)(Gs + qi * LD + d) = half2(to_mat_f(gf_v.x), to_mat_f(gf_v.y));\n";
    }
  } else {
    ss << "    const int d = int(tid & 7u) * 4;\n"
       << "    bf16x4 qv = (q < N) ? *(const device bf16x4*)(Qp + long(q) * ld + d) : bf16x4(bf16(0.0f));\n"
       << "    bf16x4 gv = (q < N) ? *(const device bf16x4*)(Gp + long(q) * hd + d) : bf16x4(bf16(0.0f));\n"
       << "    *(threadgroup mat4_t*)(Qs + qi * LD + d) = to_mat4_bf(qv);\n";
    if (use_bfloat) {
      ss << "    *(threadgroup mat4_t*)(Gs + qi * LD + d) = to_mat4_bf(gv);\n";
    } else {
      ss << "    float4 gf_v = float4(float(gv[0]), float(gv[1]), float(gv[2]), float(gv[3]));\n"
         << "    float smax = simd_max(max(max(fabs(gf_v.x), fabs(gf_v.y)), max(fabs(gf_v.z), fabs(gf_v.w))));\n"
         << "    if (lane == 0) gmax_smem[sg] = smax;\n"
         << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
         << "    float tmax = max(max(gmax_smem[0], gmax_smem[1]), max(gmax_smem[2], gmax_smem[3]));\n"
         << "    float2 sc = compute_pow2_scale(tmax); g_scale = sc.x; inv_g_scale = sc.y;\n"
         << "    gf_v *= g_scale;\n"
         << "    *(threadgroup half4*)(Gs + qi * LD + d) = half4(to_mat_f(gf_v.x), to_mat_f(gf_v.y), to_mat_f(gf_v.z), to_mat_f(gf_v.w));\n";
    }
  }
  ss << "  }\n"
     << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "  if (!sg_active) continue;\n"
     << "  simdgroup_float8x8 st[2], dpt[2];\n"
     << "  st[0] = simdgroup_float8x8(0); st[1] = simdgroup_float8x8(0);\n"
     << "  dpt[0] = simdgroup_float8x8(0); dpt[1] = simdgroup_float8x8(0);\n"
     << "  LF_UNROLL for (int j = 0; j < 2; ++j) {\n"
     << "    LF_UNROLL for (int dk = 0; dk < DF; ++dk) {\n"
     << "      sg_mat qt, gt;\n"
     << "      simdgroup_load(qt, Qs + (j * 8) * LD + dk * 8, LD, ulong2(0, 0), true);\n"
     << "      simdgroup_multiply_accumulate(st[j], kf[dk], qt, st[j]);\n"
     << "      simdgroup_load(gt, Gs + (j * 8) * LD + dk * 8, LD, ulong2(0, 0), true);\n"
     << "      simdgroup_multiply_accumulate(dpt[j], vf[dk], gt, dpt[j]);\n"
     << "    }\n"
     << "  }\n"
     << "  sg_mat pt[2], dst[2];\n"
     << "  LF_UNROLL for (int j = 0; j < 2; ++j) {\n"
     << "    thread auto& ste = st[j].thread_elements();\n"
     << "    thread auto& dpte = dpt[j].thread_elements();\n"
     << "    thread auto& pte = pt[j].thread_elements();\n"
     << "    thread auto& dste = dst[j].thread_elements();\n"
     << "    LF_UNROLL for (int t = 0; t < 2; ++t) {\n"
     << "      const int cq = q0 + j * 8 + sn + t;\n"
     << "      if (kr_ok && cq < N) {\n"
     << "        const float li = Lp[2 * cq + 1];\n"
     << "        if (li > 0.0f) {\n"
     << "          const float lm = Lp[2 * cq];\n"
     << "          const float di = " << (use_bfloat ? "Dp[cq]" : "(Dp[cq] * g_scale)") << ";\n"
     << "          const float z = ste[t] + mk + float(btrow[cq]);\n"
     << "          const float c = clamp(z, lo, hi);\n"
     << "          const float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "          const float p = fast::exp2((c - lm) * kLog2E) * li;\n"
     << "          pte[t] = to_mat_f(p);\n"
     << "          dste[t] = to_mat_f(p * (dpte[t] - di) * cd);\n"
     << "        } else {\n"
     << "          pte[t] = mat_t(0); dste[t] = mat_t(0);\n"
     << "        }\n"
     << "      } else {\n"
     << "        pte[t] = mat_t(0); dste[t] = mat_t(0);\n"
     << "      }\n"
     << "    }\n"
     << "  }\n";
  if (use_bfloat) {
    ss << "  LF_UNROLL for (int j = 0; j < 2; ++j) {\n"
       << "    LF_UNROLL for (int c = 0; c < DF; ++c) {\n"
       << "      sg_mat gf_m, qf_m;\n"
       << "      simdgroup_load(gf_m, Gs + (j * 8) * LD + c * 8, LD);\n"
       << "      simdgroup_multiply_accumulate(dvf[c], pt[j], gf_m, dvf[c]);\n"
       << "      simdgroup_load(qf_m, Qs + (j * 8) * LD + c * 8, LD);\n"
       << "      simdgroup_multiply_accumulate(dkf[c], dst[j], qf_m, dkf[c]);\n"
       << "    }\n"
       << "  }\n";
  } else {
    ss << "  LF_UNROLL for (int c = 0; c < DF; ++c) {\n"
       << "    simdgroup_float8x8 dv_t = simdgroup_float8x8(0);\n"
       << "    simdgroup_float8x8 dk_t = simdgroup_float8x8(0);\n"
       << "    LF_UNROLL for (int j = 0; j < 2; ++j) {\n"
       << "      sg_mat gf_m, qf_m;\n"
       << "      simdgroup_load(gf_m, Gs + (j * 8) * LD + c * 8, LD);\n"
       << "      simdgroup_multiply_accumulate(dv_t, pt[j], gf_m, dv_t);\n"
       << "      simdgroup_load(qf_m, Qs + (j * 8) * LD + c * 8, LD);\n"
       << "      simdgroup_multiply_accumulate(dk_t, dst[j], qf_m, dk_t);\n"
       << "    }\n"
       << "    thread auto& dve = dvf[c].thread_elements();\n"
       << "    thread auto& dvte = dv_t.thread_elements();\n"
       << "    dve[0] += dvte[0] * inv_g_scale; dve[1] += dvte[1] * inv_g_scale;\n"
       << "    thread auto& dke = dkf[c].thread_elements();\n"
       << "    thread auto& dkte = dk_t.thread_elements();\n"
       << "    dke[0] += dkte[0] * inv_g_scale; dke[1] += dkte[1] * inv_g_scale;\n"
       << "  }\n";
  }
  ss << "}\n"
     << "if (kr_ok) {\n"
     << "  device bf16* dkp_row = dKp + long(kr) * hd;\n"
     << "  device bf16* dvp_row = dVp + long(kr) * hd;\n"
     << "  LF_UNROLL for (int c = 0; c < DF; ++c) {\n"
     << "    thread auto& dke = dkf[c].thread_elements();\n"
     << "    thread auto& dve = dvf[c].thread_elements();\n"
     << "    const int d = c * 8 + sn;\n"
     << "    *(device bf16x2*)(dkp_row + d) = bf16x2(bf16(dke[0]), bf16(dke[1]));\n"
     << "    *(device bf16x2*)(dvp_row + d) = bf16x2(bf16(dve[0]), bf16(dve[1]));\n"
     << "  }\n"
     << "}\n";
  return ss.str();
}

// ============================================================================
// Shared Reduction & Packing Kernels (Portable Apple7+ through M5+)
// ============================================================================

const std::string kReduceBiasF32 = R"MSL(
const long nslabs = long(dBslab_shape[0]);
const long plane = long(dBslab_shape[1]) * long(dBslab_shape[2]) * long(dBslab_shape[3]);
const long idx4 = long(thread_position_in_grid.x) * 4;
if (idx4 >= plane) return;
if (idx4 + 4 <= plane) {
  float4 acc = float4(0.0f);
  for (long g = 0; g < nslabs; ++g) {
    const long off = g * plane + idx4;
    acc += float4(dBslab[off], dBslab[off + 1], dBslab[off + 2], dBslab[off + 3]);
  }
  dBias[idx4 + 0] = bfloat16_t(acc.x); dBias[idx4 + 1] = bfloat16_t(acc.y);
  dBias[idx4 + 2] = bfloat16_t(acc.z); dBias[idx4 + 3] = bfloat16_t(acc.w);
} else {
  for (long i = idx4; i < plane; ++i) {
    float acc = 0.0f;
    for (long g = 0; g < nslabs; ++g) acc += dBslab[g * plane + i];
    dBias[i] = bfloat16_t(acc);
  }
}
)MSL";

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

// ============================================================================
// Lazy Kernel Registries (NAX kernels never compiled on M1-M4!)
// ============================================================================

const mx::fast::CustomKernelFunction& GetDbF32Kernel() {
  static auto* k = new mx::fast::CustomKernelFunction(
      mx::fast::metal_kernel("fbc_flash_tri_bwd_db_f32",
                             {"dBslab"}, {"dBias"}, kReduceBiasF32, "", true, false));
  return *k;
}

const mx::fast::CustomKernelFunction& GetDbBf16Kernel() {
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

const mx::fast::CustomKernelFunction& GetDrowKernel(int D, bool qkvg) {
  auto build = [](int d, bool q) {
    const std::string suf = (q ? "_qkvg_d" : "_d") + std::to_string(d);
    if (!q) {
      return new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
          "fbc_nax_flash_drow" + suf, {"G", "Y"}, {"D"},
          MakeBwdDrowBody(d, false), "", true, false));
    }
    return new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
        "fbc_nax_flash_drow" + suf, {"G_out", "Y_gated", "QKVG", "gb"},
        {"D", "G_attn", "dGate"}, MakeBwdDrowBody(d, true), "", true, false));
  };
  if (!qkvg && D == 32) { static auto* k = build(32, false); return *k; }
  if (!qkvg && D == 16) { static auto* k = build(16, false); return *k; }
  if (qkvg && D == 32)  { static auto* k = build(32, true);  return *k; }
  if (qkvg && D == 16)  { static auto* k = build(16, true);  return *k; }
  throw std::invalid_argument("metaljax flash_tri_attn supports only head_dim in {16, 32}");
}

struct NaxKernels {
  mx::fast::CustomKernelFunction fwd, dq_on2, dq_legacy, dkv;
};

NaxKernels* BuildNaxKernelSet(int D, bool qkvg) {
  const std::string suf = (qkvg ? "_qkvg_d" : "_d") + std::to_string(D);
  auto* ks = new NaxKernels();
  if (!qkvg) {
    ks->fwd = mx::fast::metal_kernel(
        "fbc_nax_flash_fwd" + suf, {"Q", "K", "V", "mask", "bias"}, {"Y", "L"},
        MakeFwdBody(D, false), kNaxHeader, true, false);
    ks->dq_on2 = mx::fast::metal_kernel(
        "fbc_nax_flash_dq_on2" + suf,
        {"Q", "K", "V", "G", "L", "D", "mask", "bias"}, {"dQ", "dBslab"},
        MakeBwdDqBody(D, false, true), kNaxHeader, true, false);
    ks->dq_legacy = mx::fast::metal_kernel(
        "fbc_nax_flash_dq" + suf,
        {"Q", "K", "V", "G", "L", "D", "mask", "bias"}, {"dQ", "dBpart"},
        MakeBwdDqBody(D, false, false), kNaxHeader, true, false);
    ks->dkv = mx::fast::metal_kernel(
        "fbc_nax_flash_dkv" + suf,
        {"Q", "K", "V", "G", "L", "D", "mask", "biasT"}, {"dK", "dV"},
        MakeBwdDkvBody(D, false), kNaxHeader, true, false);
  } else {
    ks->fwd = mx::fast::metal_kernel(
        "fbc_nax_flash_fwd" + suf, {"QKVG", "gb", "mask", "bias"}, {"Y", "L"},
        MakeFwdBody(D, true), kNaxHeader, true, false);
    ks->dq_on2 = mx::fast::metal_kernel(
        "fbc_nax_flash_dq_on2" + suf,
        {"QKVG", "G", "L", "D", "mask", "bias"}, {"dQ", "dBslab"},
        MakeBwdDqBody(D, true, true), kNaxHeader, true, false);
    ks->dq_legacy = mx::fast::metal_kernel(
        "fbc_nax_flash_dq" + suf,
        {"QKVG", "G", "L", "D", "mask", "bias"}, {"dQ", "dBpart"},
        MakeBwdDqBody(D, true, false), kNaxHeader, true, false);
    ks->dkv = mx::fast::metal_kernel(
        "fbc_nax_flash_dkv" + suf,
        {"QKVG", "G", "L", "D", "mask", "biasT"}, {"dK", "dV"},
        MakeBwdDkvBody(D, true), kNaxHeader, true, false);
  }
  return ks;
}

const NaxKernels& GetNaxKernels(int D, bool qkvg) {
  if (!qkvg && D == 32) { static NaxKernels* k = BuildNaxKernelSet(32, false); return *k; }
  if (!qkvg && D == 16) { static NaxKernels* k = BuildNaxKernelSet(16, false); return *k; }
  if (qkvg && D == 32)  { static NaxKernels* k = BuildNaxKernelSet(32, true);  return *k; }
  if (qkvg && D == 16)  { static NaxKernels* k = BuildNaxKernelSet(16, true);  return *k; }
  throw std::invalid_argument(
      "metaljax flash_tri_attn supports only head_dim in {16, 32}, got " +
      std::to_string(D));
}

const mx::fast::CustomKernelFunction& GetNaxFwdV3Kernel(int D, bool qkvg) {
  auto build = [](int d, bool q) {
    const std::string suf = (q ? "_qkvg_d" : "_d") + std::to_string(d);
    if (!q) {
      return new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
          "fbc_nax_flash_fwd_v3" + suf, {"Q", "K", "V", "mask", "bias"}, {"Y", "L"},
          MakeFwdV3Body(d, false), kNaxHeader, true, false));
    }
    return new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
        "fbc_nax_flash_fwd_v3" + suf, {"QKVG", "gb", "mask", "bias"}, {"Y", "L"},
        MakeFwdV3Body(d, true), kNaxHeader, true, false));
  };
  if (!qkvg && D == 32) { static auto* k = build(32, false); return *k; }
  if (!qkvg && D == 16) { static auto* k = build(16, false); return *k; }
  if (qkvg && D == 32)  { static auto* k = build(32, true);  return *k; }
  if (qkvg && D == 16)  { static auto* k = build(16, true);  return *k; }
  throw std::invalid_argument("metaljax flash_tri_attn supports only head_dim in {16, 32}");
}

struct SgKernels {
  mx::fast::CustomKernelFunction fwd, dq_on2, dq_legacy, dkv;
};

SgKernels* BuildSgKernelSet(int D, bool qkvg, bool use_bfloat) {
  const std::string hdr = MakeSgHeader(use_bfloat);
  const std::string dt = use_bfloat ? "_bf16" : "_fp16";
  const std::string suf = dt + (qkvg ? "_qkvg_d" : "_d") + std::to_string(D);
  auto* ks = new SgKernels();
  if (!qkvg) {
    ks->fwd = mx::fast::metal_kernel(
        "fbc_sg_flash_fwd" + suf, {"Q", "K", "V", "mask", "bias"}, {"Y", "L"},
        MakeSgFwdBody(D, false), hdr, true, false);
    ks->dq_on2 = mx::fast::metal_kernel(
        "fbc_sg_flash_dq_on2" + suf,
        {"Q", "K", "V", "G", "L", "D", "mask", "bias"}, {"dQ", "dBslab"},
        MakeSgBwdDqBody(D, false, use_bfloat, true), hdr, true, false);
    ks->dq_legacy = mx::fast::metal_kernel(
        "fbc_sg_flash_dq" + suf,
        {"Q", "K", "V", "G", "L", "D", "mask", "bias"}, {"dQ", "dBpart"},
        MakeSgBwdDqBody(D, false, use_bfloat, false), hdr, true, false);
    ks->dkv = mx::fast::metal_kernel(
        "fbc_sg_flash_dkv" + suf,
        {"Q", "K", "V", "G", "L", "D", "mask", "biasT"}, {"dK", "dV"},
        MakeSgBwdDkvBody(D, false, use_bfloat), hdr, true, false);
  } else {
    ks->fwd = mx::fast::metal_kernel(
        "fbc_sg_flash_fwd" + suf, {"QKVG", "gb", "mask", "bias"}, {"Y", "L"},
        MakeSgFwdBody(D, true), hdr, true, false);
    ks->dq_on2 = mx::fast::metal_kernel(
        "fbc_sg_flash_dq_on2" + suf,
        {"QKVG", "G", "L", "D", "mask", "bias"}, {"dQ", "dBslab"},
        MakeSgBwdDqBody(D, true, use_bfloat, true), hdr, true, false);
    ks->dq_legacy = mx::fast::metal_kernel(
        "fbc_sg_flash_dq" + suf,
        {"QKVG", "G", "L", "D", "mask", "bias"}, {"dQ", "dBpart"},
        MakeSgBwdDqBody(D, true, use_bfloat, false), hdr, true, false);
    ks->dkv = mx::fast::metal_kernel(
        "fbc_sg_flash_dkv" + suf,
        {"QKVG", "G", "L", "D", "mask", "biasT"}, {"dK", "dV"},
        MakeSgBwdDkvBody(D, true, use_bfloat), hdr, true, false);
  }
  return ks;
}

const SgKernels& GetSgKernels(int D, bool qkvg, bool use_bfloat) {
  if (use_bfloat) {
    if (!qkvg && D == 32) { static SgKernels* k = BuildSgKernelSet(32, false, true); return *k; }
    if (!qkvg && D == 16) { static SgKernels* k = BuildSgKernelSet(16, false, true); return *k; }
    if (qkvg && D == 32)  { static SgKernels* k = BuildSgKernelSet(32, true, true);  return *k; }
    if (qkvg && D == 16)  { static SgKernels* k = BuildSgKernelSet(16, true, true);  return *k; }
  } else {
    if (!qkvg && D == 32) { static SgKernels* k = BuildSgKernelSet(32, false, false); return *k; }
    if (!qkvg && D == 16) { static SgKernels* k = BuildSgKernelSet(16, false, false); return *k; }
    if (qkvg && D == 32)  { static SgKernels* k = BuildSgKernelSet(32, true, false);  return *k; }
    if (qkvg && D == 16)  { static SgKernels* k = BuildSgKernelSet(16, true, false);  return *k; }
  }
  throw std::invalid_argument(
      "metaljax flash_tri_attn supports only head_dim in {16, 32}, got " +
      std::to_string(D));
}

// ============================================================================
// GPU Architecture & Capability Detection
// ============================================================================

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

int DeviceAppleGpuGen() {
  try {
    const auto& info = mx::device_info(mx::Device::gpu);
    auto it = info.find("architecture");
    if (it != info.end()) {
      if (const auto* arch = std::get_if<std::string>(&it->second)) {
        return ParseAppleGpuArch(*arch).first;
      }
    }
  } catch (...) {
    return 0;
  }
  return 0;
}

bool SimdgroupBfloatAvailable() {
  if (const char* dt = std::getenv("METALJAX_SIMDGROUP_FLASH_DTYPE")) {
    std::string v(dt);
    for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (v == "fp16" || v == "half") return false;
    if (v == "bf16" || v == "bfloat") return true;
  }
  int gen = DeviceAppleGpuGen();
  if (const char* override_arch = std::getenv("MLX_METAL_GPU_ARCH")) {
    if (override_arch[0] != '\0') {
      int ogen = ParseAppleGpuArch(override_arch).first;
      if (ogen > 0) gen = std::min(gen, ogen);
    }
  }
  return gen >= 15;  // Apple9+ (M3 g15, M4 g16, M5 g17+) supports hardware simdgroup_bfloat8x8.
}

inline mx::array AsContigBf16(const mx::array& a) {
  mx::array b = (a.dtype() == mx::bfloat16) ? a : mx::astype(a, mx::bfloat16);
  return mx::contiguous(b);
}

inline mx::array AsContigF32(const mx::array& a) {
  mx::array b = (a.dtype() == mx::float32) ? a : mx::astype(a, mx::float32);
  return mx::contiguous(b);
}

// Returns true to use Metal 4 NAX, false to use portable simdgroup_matrix.
bool SelectFlashBackend(int D, const char* op) {
  if (D != 16 && D != 32) {
    throw std::invalid_argument(
        std::string(op) + " requires head_dim in {16, 32}, got " + std::to_string(D));
  }
  if (!ForceSimdgroupFlash() && Metal4NaxAvailable()) {
    return true;
  }
  if (SimdgroupFlashAvailable()) {
    return false;
  }
  throw std::runtime_error(
      std::string(op) + " requires Apple Silicon GPU (Apple7+ / M1+)");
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

bool SimdgroupFlashAvailable() {
  // Apple GPU Family 7+ (M1 g13+, M2 g14, M3 g15, M4 g16, M5 g17+).
  const int real_gen = DeviceAppleGpuGen();
  if (real_gen < 13) return false;
  if (const char* override_arch = std::getenv("MLX_METAL_GPU_ARCH")) {
    if (override_arch[0] != '\0' && ParseAppleGpuArch(override_arch).first < 13) {
      return false;
    }
  }
  return true;
}

std::vector<mx::array> FlashTriAttnForward(const std::vector<mx::array>& xs) {
  mx::array Q = AsContigBf16(xs[0]);
  mx::array K = AsContigBf16(xs[1]);
  mx::array V = AsContigBf16(xs[2]);
  mx::array mask = AsContigBf16(xs[3]);
  mx::array bias = AsContigBf16(xs[4]);
  if (Q.ndim() != 4) throw std::invalid_argument("FlashTriAttnForward: Q must be 4D");
  const int B = Q.shape(0), N = Q.shape(1), H = Q.shape(2), D = Q.shape(3);
  const bool use_nax = SelectFlashBackend(D, "FlashTriAttnForward");
  if (B == 0 || N == 0 || H == 0) {
    return {mx::zeros({B, N, H, D}, mx::bfloat16), mx::zeros({B, H, N, 2}, mx::float32)};
  }
  if (use_nax) {
    if (UseFlashV3Tile() && N > 128) {
      const auto& kf = GetNaxFwdV3Kernel(D, /*qkvg=*/false);
      const int BQ = 32 * kFwdWarps;
      const int nblocks = (N + BQ - 1) / BQ;
      return kf({Q, K, V, mask, bias}, {{B, N, H, D}, {B, H, N, 2}},
                {mx::bfloat16, mx::float32},
                {nblocks * kFwdWarps * 32, H, B}, {kFwdWarps * 32, 1, 1},
                {}, std::nullopt, false, {});
    }
    const auto& k = GetNaxKernels(D, /*qkvg=*/false);
    const int BQ = 16 * kFwdWarps;
    const int nblocks = (N + BQ - 1) / BQ;
    return k.fwd({Q, K, V, mask, bias}, {{B, N, H, D}, {B, H, N, 2}},
                 {mx::bfloat16, mx::float32},
                 {nblocks * kFwdWarps * 32, H, B}, {kFwdWarps * 32, 1, 1},
                 {}, std::nullopt, false, {});
  }
  const auto& k = GetSgKernels(D, /*qkvg=*/false, SimdgroupBfloatAvailable());
  const int nblocks = (N + 31) / 32;
  return k.fwd({Q, K, V, mask, bias}, {{B, N, H, D}, {B, H, N, 2}},
               {mx::bfloat16, mx::float32},
               {nblocks * 128, H, B}, {128, 1, 1},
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
  const bool use_nax = SelectFlashBackend(D, "FlashTriAttnBackward");
  if (B == 0 || N == 0 || H == 0) {
    return {mx::zeros({B, N, H, D}, mx::bfloat16),
            mx::zeros({B, N, H, D}, mx::bfloat16),
            mx::zeros({B, N, H, D}, mx::bfloat16),
            mx::zeros({H, N, N}, mx::bfloat16)};
  }
  const bool db_o_n2 = UseDbON2();
  const int nbg = (B + kBgWarps - 1) / kBgWarps;
  const int nslabs = std::min(MaxDbSlabs(), nbg);
  const int drow_tgs = (B * N * H + 7) / 8;
  const int plane4 = (H * N * N + 3) / 4;

  auto Drow = GetDrowKernel(D, /*qkvg=*/false)(
      {G, Y}, {{B, H, N}}, {mx::float32},
      {drow_tgs * 256, 1, 1}, {256, 1, 1},
      {}, std::nullopt, false, {})[0];
  auto biasT = mx::contiguous(mx::swapaxes(bias, -1, -2));

  std::vector<mx::array> dq_db, dkv;
  if (use_nax) {
    const auto& k = GetNaxKernels(D, /*qkvg=*/false);
    const int nblocks = (N + 16 * kDkvWarps - 1) / (16 * kDkvWarps);
    const int nq16 = (N + 15) / 16;
    if (db_o_n2) {
      dq_db = k.dq_on2({Q, K, V, G, L, Drow, mask, bias},
                       {{B, N, H, D}, {nslabs, H, N, N}},
                       {mx::bfloat16, mx::float32},
                       {nq16 * kBgWarps * 32, H, nslabs}, {kBgWarps * 32, 1, 1},
                       {}, std::nullopt, false, {});
    } else {
      dq_db = k.dq_legacy({Q, K, V, G, L, Drow, mask, bias},
                          {{B, N, H, D}, {nbg, H, N, N}},
                          {mx::bfloat16, mx::bfloat16},
                          {nq16 * kBgWarps * 32, H, nbg}, {kBgWarps * 32, 1, 1},
                          {}, std::nullopt, false, {});
    }
    dkv = k.dkv({Q, K, V, G, L, Drow, mask, biasT},
                {{B, N, H, D}, {B, N, H, D}},
                {mx::bfloat16, mx::bfloat16},
                {nblocks * kDkvWarps * 32, H, B}, {kDkvWarps * 32, 1, 1},
                {}, std::nullopt, false, {});
  } else {
    const auto& k = GetSgKernels(D, /*qkvg=*/false, SimdgroupBfloatAvailable());
    const int nq8 = (N + 7) / 8;
    const int nk32 = (N + 31) / 32;
    if (db_o_n2) {
      dq_db = k.dq_on2({Q, K, V, G, L, Drow, mask, bias},
                       {{B, N, H, D}, {nslabs, H, N, N}},
                       {mx::bfloat16, mx::float32},
                       {nq8 * 128, H, nslabs}, {128, 1, 1},
                       {}, std::nullopt, false, {});
    } else {
      dq_db = k.dq_legacy({Q, K, V, G, L, Drow, mask, bias},
                          {{B, N, H, D}, {nbg, H, N, N}},
                          {mx::bfloat16, mx::bfloat16},
                          {nq8 * 128, H, nbg}, {128, 1, 1},
                          {}, std::nullopt, false, {});
    }
    dkv = k.dkv({Q, K, V, G, L, Drow, mask, biasT},
                {{B, N, H, D}, {B, N, H, D}},
                {mx::bfloat16, mx::bfloat16},
                {nk32 * 128, H, B}, {128, 1, 1},
                {}, std::nullopt, false, {});
  }

  const auto& db_k = db_o_n2 ? GetDbF32Kernel() : GetDbBf16Kernel();
  auto dBias = db_k({dq_db[1]}, {{H, N, N}}, {mx::bfloat16},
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
  const bool use_nax = SelectFlashBackend(D, "FlashTriAttnQkvgForward");
  if (B == 0 || N == 0 || H == 0) {
    return {mx::zeros({B, N, H, D}, mx::bfloat16), mx::zeros({B, H, N, 2}, mx::float32)};
  }
  if (use_nax) {
    if (UseFlashV3Tile() && N > 128) {
      const auto& kf = GetNaxFwdV3Kernel(D, /*qkvg=*/true);
      const int BQ = 32 * kFwdWarps;
      const int nblocks = (N + BQ - 1) / BQ;
      return kf({QKVG, gb, mask, bias}, {{B, N, H, D}, {B, H, N, 2}},
                {mx::bfloat16, mx::float32},
                {nblocks * kFwdWarps * 32, H, B}, {kFwdWarps * 32, 1, 1},
                {}, std::nullopt, false, {});
    }
    const auto& k = GetNaxKernels(D, /*qkvg=*/true);
    const int BQ = 16 * kFwdWarps;
    const int nblocks = (N + BQ - 1) / BQ;
    return k.fwd({QKVG, gb, mask, bias}, {{B, N, H, D}, {B, H, N, 2}},
                 {mx::bfloat16, mx::float32},
                 {nblocks * kFwdWarps * 32, H, B}, {kFwdWarps * 32, 1, 1},
                 {}, std::nullopt, false, {});
  }
  const auto& k = GetSgKernels(D, /*qkvg=*/true, SimdgroupBfloatAvailable());
  const int nblocks = (N + 31) / 32;
  return k.fwd({QKVG, gb, mask, bias}, {{B, N, H, D}, {B, H, N, 2}},
               {mx::bfloat16, mx::float32},
               {nblocks * 128, H, B}, {128, 1, 1},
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
  const bool use_nax = SelectFlashBackend(D, "FlashTriAttnQkvgBackward");
  if (B == 0 || N == 0 || H == 0) {
    return {mx::zeros({B, N, 4, H, D}, mx::bfloat16), mx::zeros({H, N, N}, mx::bfloat16)};
  }
  const int M = B * N, HD = H * D;
  const bool db_o_n2 = UseDbON2();
  const int nbg = (B + kBgWarps - 1) / kBgWarps;
  const int nslabs = std::min(MaxDbSlabs(), nbg);
  const int drow_tgs = (B * N * H + 7) / 8;
  const int plane4 = (H * N * N + 3) / 4;
  const int pack_grid = ((M * (HD / 4) + 255) / 256) * 256;

  auto dg = GetDrowKernel(D, /*qkvg=*/true)(
      {G_out, Y_gated, QKVG, gb},
      {{B, H, N}, {B, N, H, D}, {B, N, H, D}},
      {mx::float32, mx::bfloat16, mx::bfloat16},
      {drow_tgs * 256, 1, 1}, {256, 1, 1},
      {}, std::nullopt, false, {});
  auto biasT = mx::contiguous(mx::swapaxes(bias, -1, -2));

  std::vector<mx::array> dq_db, dkv;
  if (use_nax) {
    const auto& k = GetNaxKernels(D, /*qkvg=*/true);
    const int nblocks = (N + 16 * kDkvWarps - 1) / (16 * kDkvWarps);
    const int nq16 = (N + 15) / 16;
    if (db_o_n2) {
      dq_db = k.dq_on2({QKVG, dg[1], L, dg[0], mask, bias},
                       {{B, N, H, D}, {nslabs, H, N, N}},
                       {mx::bfloat16, mx::float32},
                       {nq16 * kBgWarps * 32, H, nslabs}, {kBgWarps * 32, 1, 1},
                       {}, std::nullopt, false, {});
    } else {
      dq_db = k.dq_legacy({QKVG, dg[1], L, dg[0], mask, bias},
                          {{B, N, H, D}, {nbg, H, N, N}},
                          {mx::bfloat16, mx::bfloat16},
                          {nq16 * kBgWarps * 32, H, nbg}, {kBgWarps * 32, 1, 1},
                          {}, std::nullopt, false, {});
    }
    dkv = k.dkv({QKVG, dg[1], L, dg[0], mask, biasT},
                {{B, N, H, D}, {B, N, H, D}},
                {mx::bfloat16, mx::bfloat16},
                {nblocks * kDkvWarps * 32, H, B}, {kDkvWarps * 32, 1, 1},
                {}, std::nullopt, false, {});
  } else {
    const auto& k = GetSgKernels(D, /*qkvg=*/true, SimdgroupBfloatAvailable());
    const int nq8 = (N + 7) / 8;
    const int nk32 = (N + 31) / 32;
    if (db_o_n2) {
      dq_db = k.dq_on2({QKVG, dg[1], L, dg[0], mask, bias},
                       {{B, N, H, D}, {nslabs, H, N, N}},
                       {mx::bfloat16, mx::float32},
                       {nq8 * 128, H, nslabs}, {128, 1, 1},
                       {}, std::nullopt, false, {});
    } else {
      dq_db = k.dq_legacy({QKVG, dg[1], L, dg[0], mask, bias},
                          {{B, N, H, D}, {nbg, H, N, N}},
                          {mx::bfloat16, mx::bfloat16},
                          {nq8 * 128, H, nbg}, {128, 1, 1},
                          {}, std::nullopt, false, {});
    }
    dkv = k.dkv({QKVG, dg[1], L, dg[0], mask, biasT},
                {{B, N, H, D}, {B, N, H, D}},
                {mx::bfloat16, mx::bfloat16},
                {nk32 * 128, H, B}, {128, 1, 1},
                {}, std::nullopt, false, {});
  }

  const auto& db_k = db_o_n2 ? GetDbF32Kernel() : GetDbBf16Kernel();
  auto dBias = db_k({dq_db[1]}, {{H, N, N}}, {mx::bfloat16},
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

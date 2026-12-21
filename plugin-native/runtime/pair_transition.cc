// Fused PairTransition MLP forward & backward with packed 1-bit ReLU mask:
// - BF16 SRAM/tile-fused fast path (METALJAX_PAIR_TRANS_FUSED=1 default on M5+
//   Metal 4 NAX, BF16, C in {64, 128}, H%64==0, M>=16; bwd when need_wgrad=0):
//   single-kernel fc1 -> ReLU -> fc2 (and dY -> mask -> dX) keeping X/dY and
//   h/dh in threadgroup SRAM (zero [M, H] DRAM allocation or traffic!).
// - Two-pass NAX path (METALJAX_PAIR_TRANS_NAX=1 default on M5+ Metal 4 NAX,
//   BF16, C%64==0, H%64==0, M>=16): used when METALJAX_PAIR_TRANS_FUSED=0,
//   C > 128, or need_wgrad=1.
// - Portable fallback (non-M5, FP32, odd C/H, or tiny shapes):
//   mx::addmm / MLX dequant + packed uint32 ReLU mask kernel.
#include "pair_transition.h"

#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "flash_tri_attn.h"
#include "mlx/fast.h"

namespace metaljax {
namespace {

namespace mx = mlx::core;

bool UsePairTransNax() {
  const char* s = std::getenv("METALJAX_PAIR_TRANS_NAX");
  return !s || std::strcmp(s, "0") != 0;
}

bool UsePairTransFused() {
  const char* s = std::getenv("METALJAX_PAIR_TRANS_FUSED");
  return !s || std::strcmp(s, "0") != 0;
}

const std::string kNaxPtHeader = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

using bf16 = bfloat16_t;
using bf16x4 = vec<bf16, 4>;
using frag_f32 = vec<float, 8>;
using frag_bf16 = vec<bf16, 8>;

inline float4 bf4_to_f4(bf16x4 v) {
  return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}
inline bf16x4 f4_to_bf4(float4 v) {
  return bf16x4(bf16(v[0]), bf16(v[1]), bf16(v[2]), bf16(v[3]));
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

template <bool trans_b>
inline void pt_nax_mma_16x32x16(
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
)MSL";

const std::string kPortablePtHeader = R"MSL(
#include <metal_stdlib>
using namespace metal;
using bf16 = bfloat16_t;
using bf16x4 = vec<bf16, 4>;
)MSL";

// Emits the shared 64x64x64 NAX GEMM loop (WM=2, WN=2, SM=32, SN=32, BK=64)
// accumulating into c00, c01, c10, c11 (float8 each).
// Expects A [M, K], B [K, N] (trans_b=false) or [N, K] (trans_b=true), K%64==0, N%64==0.
void EmitGemmLoop64x64x64(std::ostringstream& ss,
                           const char* a_name,
                           const char* b_name,
                           const char* k_expr,
                           const char* n_expr,
                           bool trans_b,
                           bool align_m) {
  if (!align_m) {
    ss << "const uint M = uint(" << a_name << "_shape[0]);\n";
  }
  ss << "const int K = int(" << k_expr << ");\n"
     << "const int N = int(" << n_expr << ");\n"
     << "const uint sg = simdgroup_index_in_threadgroup;\n"
     << "const ushort lane = thread_index_in_simdgroup;\n"
     << "const short2 sc = pt_nax_coord(lane);\n"
     << "const int sg_m = int(sg >> 1);\n"
     << "const int sg_n = int(sg & 1);\n"
     << "const int r_sg = int(threadgroup_position_in_grid.y) * 64 + sg_m * 32;\n"
     << "const int c_sg = int(threadgroup_position_in_grid.x) * 64 + sg_n * 32;\n"
     << "frag_f32 c00 = frag_f32(0.0f), c01 = frag_f32(0.0f);\n"
     << "frag_f32 c10 = frag_f32(0.0f), c11 = frag_f32(0.0f);\n"
     << "for (int k = 0; k < K; k += 64) {\n"
     << "  threadgroup_barrier(mem_flags::mem_none);\n"
     << "  #pragma unroll\n"
     << "  for (int kk = 0; kk < 64; kk += 16) {\n"
     << "    volatile int compiler_barrier;\n"
     << "    const int gk = k + kk;\n"
     << "    frag_bf16 a0, a1, b0, b1;\n";
  if (align_m) {
    ss << "    pt_load_frag_vec(a0, " << a_name << ", r_sg, gk, K, sc);\n"
       << "    pt_load_frag_vec(a1, " << a_name << ", r_sg + 16, gk, K, sc);\n";
  } else {
    ss << "    pt_load_frag_rows(a0, " << a_name << ", r_sg, gk, int(M), K, sc);\n"
       << "    pt_load_frag_rows(a1, " << a_name << ", r_sg + 16, gk, int(M), K, sc);\n";
  }
  if (trans_b) {
    ss << "    pt_load_frag_vec(b0, " << b_name << ", c_sg, gk, K, sc);\n"
       << "    pt_load_frag_vec(b1, " << b_name << ", c_sg + 16, gk, K, sc);\n"
       << "    pt_nax_mma_16x32x16<true>(c00, c01, a0, b0, b1);\n"
       << "    pt_nax_mma_16x32x16<true>(c10, c11, a1, b0, b1);\n";
  } else {
    ss << "    pt_load_frag_vec(b0, " << b_name << ", gk, c_sg, N, sc);\n"
       << "    pt_load_frag_vec(b1, " << b_name << ", gk, c_sg + 16, N, sc);\n"
       << "    pt_nax_mma_16x32x16<false>(c00, c01, a0, b0, b1);\n"
       << "    pt_nax_mma_16x32x16<false>(c10, c11, a1, b0, b1);\n";
  }
  ss << "    (void)compiler_barrier;\n"
     << "  }\n"
     << "}\n";
}

// fc1: h = relu(x @ w1 + b1) + packed 1-bit uint32 relu_mask [M, H/32]
mx::fast::CustomKernelFunction BuildFc1BiasReluMaskNax(bool align_m) {
  std::ostringstream ss;
  EmitGemmLoop64x64x64(ss, "x", "w1", "x_shape[1]", "w1_shape[1]",
                       /*trans_b=*/false, align_m);
  ss << "const float4 bv0 = bf4_to_f4(*(const device bf16x4*)(b1 + c_sg + sc.x));\n"
     << "const float4 bv1 = bf4_to_f4(*(const device bf16x4*)(b1 + c_sg + 16 + sc.x));\n"
     << "const uint mask_words = uint(N >> 5);\n"
     << "const uint word_col = uint(c_sg >> 5);\n"
     << "const uint shift0 = uint(sc.x);\n"
     << "const uint shift1 = uint(16 + sc.x);\n"
     << "const bool write_mask = ((lane & 9u) == 0u);\n";

  auto emit_row_pair = [&](const char* f0, const char* f1, int m_off) {
    ss << "{\n"
       << "  const int r0 = r_sg + " << m_off << " + sc.y;\n"
       << "  const int r1 = r0 + 8;\n"
       << "  float4 v00 = float4(" << f0 << "[0], " << f0 << "[1], " << f0 << "[2], " << f0 << "[3]) + bv0;\n"
       << "  float4 v01 = float4(" << f1 << "[0], " << f1 << "[1], " << f1 << "[2], " << f1 << "[3]) + bv1;\n"
       << "  float4 v10 = float4(" << f0 << "[4], " << f0 << "[5], " << f0 << "[6], " << f0 << "[7]) + bv0;\n"
       << "  float4 v11 = float4(" << f1 << "[4], " << f1 << "[5], " << f1 << "[6], " << f1 << "[7]) + bv1;\n"
       << "  uint m0 = (((v00[0] > 0.0f) ? 1u : 0u) | ((v00[1] > 0.0f) ? 2u : 0u) |\n"
       << "             ((v00[2] > 0.0f) ? 4u : 0u) | ((v00[3] > 0.0f) ? 8u : 0u)) << shift0;\n"
       << "  m0 |= (((v01[0] > 0.0f) ? 1u : 0u) | ((v01[1] > 0.0f) ? 2u : 0u) |\n"
       << "         ((v01[2] > 0.0f) ? 4u : 0u) | ((v01[3] > 0.0f) ? 8u : 0u)) << shift1;\n"
       << "  uint m1 = (((v10[0] > 0.0f) ? 1u : 0u) | ((v10[1] > 0.0f) ? 2u : 0u) |\n"
       << "             ((v10[2] > 0.0f) ? 4u : 0u) | ((v10[3] > 0.0f) ? 8u : 0u)) << shift0;\n"
       << "  m1 |= (((v11[0] > 0.0f) ? 1u : 0u) | ((v11[1] > 0.0f) ? 2u : 0u) |\n"
       << "         ((v11[2] > 0.0f) ? 4u : 0u) | ((v11[3] > 0.0f) ? 8u : 0u)) << shift1;\n"
       << "  m0 |= simd_shuffle_xor(m0, ushort(1));\n"
       << "  m0 |= simd_shuffle_xor(m0, ushort(8));\n"
       << "  m1 |= simd_shuffle_xor(m1, ushort(1));\n"
       << "  m1 |= simd_shuffle_xor(m1, ushort(8));\n"
       << "  v00 = max(v00, float4(0.0f)); v01 = max(v01, float4(0.0f));\n"
       << "  v10 = max(v10, float4(0.0f)); v11 = max(v11, float4(0.0f));\n";
    if (align_m) {
      ss << "  const ulong o0 = ulong(r0) * ulong(N) + c_sg + sc.x;\n"
         << "  const ulong o1 = ulong(r1) * ulong(N) + c_sg + sc.x;\n"
         << "  *(device bf16x4*)(h + o0) = f4_to_bf4(v00);\n"
         << "  *(device bf16x4*)(h + o0 + 16) = f4_to_bf4(v01);\n"
         << "  *(device bf16x4*)(h + o1) = f4_to_bf4(v10);\n"
         << "  *(device bf16x4*)(h + o1 + 16) = f4_to_bf4(v11);\n"
         << "  if (write_mask) {\n"
         << "    relu_mask[ulong(r0) * ulong(mask_words) + word_col] = m0;\n"
         << "    relu_mask[ulong(r1) * ulong(mask_words) + word_col] = m1;\n"
         << "  }\n";
    } else {
      ss << "  if (uint(r0) < M) {\n"
         << "    const ulong o0 = ulong(r0) * ulong(N) + c_sg + sc.x;\n"
         << "    *(device bf16x4*)(h + o0) = f4_to_bf4(v00);\n"
         << "    *(device bf16x4*)(h + o0 + 16) = f4_to_bf4(v01);\n"
         << "    if (write_mask) relu_mask[ulong(r0) * ulong(mask_words) + word_col] = m0;\n"
         << "  }\n"
         << "  if (uint(r1) < M) {\n"
         << "    const ulong o1 = ulong(r1) * ulong(N) + c_sg + sc.x;\n"
         << "    *(device bf16x4*)(h + o1) = f4_to_bf4(v10);\n"
         << "    *(device bf16x4*)(h + o1 + 16) = f4_to_bf4(v11);\n"
         << "    if (write_mask) relu_mask[ulong(r1) * ulong(mask_words) + word_col] = m1;\n"
         << "  }\n";
    }
    ss << "}\n";
  };
  emit_row_pair("c00", "c01", 0);
  emit_row_pair("c10", "c11", 16);

  return mx::fast::metal_kernel(
      align_m ? "metaljax_pt_fc1_relu_mask_nax_am" : "metaljax_pt_fc1_relu_mask_nax",
      {"x", "w1", "b1"},
      {"h", "relu_mask"},
      ss.str(), kNaxPtHeader, /*ensure_row_contiguous=*/true);
}

// fc2: out = h @ w2 + b2 (+ res when add_res=true)
mx::fast::CustomKernelFunction BuildFc2BiasResNax(bool align_m, bool add_res) {
  std::ostringstream ss;
  EmitGemmLoop64x64x64(ss, "h", "w2", "h_shape[1]", "w2_shape[1]",
                       /*trans_b=*/false, align_m);
  ss << "const float4 bv0 = bf4_to_f4(*(const device bf16x4*)(b2 + c_sg + sc.x));\n"
     << "const float4 bv1 = bf4_to_f4(*(const device bf16x4*)(b2 + c_sg + 16 + sc.x));\n";

  auto emit_row_pair = [&](const char* f0, const char* f1, int m_off) {
    ss << "{\n"
       << "  const int r0 = r_sg + " << m_off << " + sc.y;\n"
       << "  const int r1 = r0 + 8;\n"
       << "  float4 v00 = float4(" << f0 << "[0], " << f0 << "[1], " << f0 << "[2], " << f0 << "[3]) + bv0;\n"
       << "  float4 v01 = float4(" << f1 << "[0], " << f1 << "[1], " << f1 << "[2], " << f1 << "[3]) + bv1;\n"
       << "  float4 v10 = float4(" << f0 << "[4], " << f0 << "[5], " << f0 << "[6], " << f0 << "[7]) + bv0;\n"
       << "  float4 v11 = float4(" << f1 << "[4], " << f1 << "[5], " << f1 << "[6], " << f1 << "[7]) + bv1;\n";
    if (align_m) {
      ss << "  const ulong o0 = ulong(r0) * ulong(N) + c_sg + sc.x;\n"
         << "  const ulong o1 = ulong(r1) * ulong(N) + c_sg + sc.x;\n";
      if (add_res) {
        ss << "  v00 += bf4_to_f4(*(const device bf16x4*)(res + o0));\n"
           << "  v01 += bf4_to_f4(*(const device bf16x4*)(res + o0 + 16));\n"
           << "  v10 += bf4_to_f4(*(const device bf16x4*)(res + o1));\n"
           << "  v11 += bf4_to_f4(*(const device bf16x4*)(res + o1 + 16));\n";
      }
      ss << "  *(device bf16x4*)(out + o0) = f4_to_bf4(v00);\n"
         << "  *(device bf16x4*)(out + o0 + 16) = f4_to_bf4(v01);\n"
         << "  *(device bf16x4*)(out + o1) = f4_to_bf4(v10);\n"
         << "  *(device bf16x4*)(out + o1 + 16) = f4_to_bf4(v11);\n";
    } else {
      ss << "  if (uint(r0) < M) {\n"
         << "    const ulong o0 = ulong(r0) * ulong(N) + c_sg + sc.x;\n";
      if (add_res) {
        ss << "    v00 += bf4_to_f4(*(const device bf16x4*)(res + o0));\n"
           << "    v01 += bf4_to_f4(*(const device bf16x4*)(res + o0 + 16));\n";
      }
      ss << "    *(device bf16x4*)(out + o0) = f4_to_bf4(v00);\n"
         << "    *(device bf16x4*)(out + o0 + 16) = f4_to_bf4(v01);\n"
         << "  }\n"
         << "  if (uint(r1) < M) {\n"
         << "    const ulong o1 = ulong(r1) * ulong(N) + c_sg + sc.x;\n";
      if (add_res) {
        ss << "    v10 += bf4_to_f4(*(const device bf16x4*)(res + o1));\n"
           << "    v11 += bf4_to_f4(*(const device bf16x4*)(res + o1 + 16));\n";
      }
      ss << "    *(device bf16x4*)(out + o1) = f4_to_bf4(v10);\n"
         << "    *(device bf16x4*)(out + o1 + 16) = f4_to_bf4(v11);\n"
         << "  }\n";
    }
    ss << "}\n";
  };
  emit_row_pair("c00", "c01", 0);
  emit_row_pair("c10", "c11", 16);

  std::vector<std::string> inputs = add_res
      ? std::vector<std::string>{"h", "w2", "b2", "res"}
      : std::vector<std::string>{"h", "w2", "b2"};
  std::string name = add_res ? "metaljax_pt_fc2_bias_res_nax" : "metaljax_pt_fc2_bias_nax";
  if (align_m) name += "_am";
  return mx::fast::metal_kernel(
      name, inputs, {"out"}, ss.str(), kNaxPtHeader, /*ensure_row_contiguous=*/true);
}

// bwd dh: dh = (dy @ w2^T) * unpack(relu_mask)
mx::fast::CustomKernelFunction BuildDhW2tMaskNax(bool align_m) {
  std::ostringstream ss;
  EmitGemmLoop64x64x64(ss, "dy", "w2", "dy_shape[1]", "w2_shape[0]",
                       /*trans_b=*/true, align_m);
  ss << "const uint mask_words = uint(N >> 5);\n"
     << "const uint word_col = uint(c_sg >> 5);\n"
     << "const uint shift0 = uint(sc.x);\n"
     << "const uint shift1 = uint(16 + sc.x);\n";

  auto emit_row_pair = [&](const char* f0, const char* f1, int m_off) {
    ss << "{\n"
       << "  const int r0 = r_sg + " << m_off << " + sc.y;\n"
       << "  const int r1 = r0 + 8;\n";
    if (!align_m) {
      ss << "  if (uint(r0) < M) {\n";
    }
    ss << "    const uint w0 = relu_mask[ulong(r0) * ulong(mask_words) + word_col];\n"
       << "    const uint m00 = (w0 >> shift0) & 0xFu;\n"
       << "    const uint m01 = (w0 >> shift1) & 0xFu;\n"
       << "    const float4 v00 = float4((m00 & 1u) ? " << f0 << "[0] : 0.0f,\n"
       << "                              (m00 & 2u) ? " << f0 << "[1] : 0.0f,\n"
       << "                              (m00 & 4u) ? " << f0 << "[2] : 0.0f,\n"
       << "                              (m00 & 8u) ? " << f0 << "[3] : 0.0f);\n"
       << "    const float4 v01 = float4((m01 & 1u) ? " << f1 << "[0] : 0.0f,\n"
       << "                              (m01 & 2u) ? " << f1 << "[1] : 0.0f,\n"
       << "                              (m01 & 4u) ? " << f1 << "[2] : 0.0f,\n"
       << "                              (m01 & 8u) ? " << f1 << "[3] : 0.0f);\n"
       << "    const ulong o0 = ulong(r0) * ulong(N) + c_sg + sc.x;\n"
       << "    *(device bf16x4*)(dh + o0) = f4_to_bf4(v00);\n"
       << "    *(device bf16x4*)(dh + o0 + 16) = f4_to_bf4(v01);\n";
    if (!align_m) {
      ss << "  }\n"
         << "  if (uint(r1) < M) {\n";
    }
    ss << "    const uint w1 = relu_mask[ulong(r1) * ulong(mask_words) + word_col];\n"
       << "    const uint m10 = (w1 >> shift0) & 0xFu;\n"
       << "    const uint m11 = (w1 >> shift1) & 0xFu;\n"
       << "    const float4 v10 = float4((m10 & 1u) ? " << f0 << "[4] : 0.0f,\n"
       << "                              (m10 & 2u) ? " << f0 << "[5] : 0.0f,\n"
       << "                              (m10 & 4u) ? " << f0 << "[6] : 0.0f,\n"
       << "                              (m10 & 8u) ? " << f0 << "[7] : 0.0f);\n"
       << "    const float4 v11 = float4((m11 & 1u) ? " << f1 << "[4] : 0.0f,\n"
       << "                              (m11 & 2u) ? " << f1 << "[5] : 0.0f,\n"
       << "                              (m11 & 4u) ? " << f1 << "[6] : 0.0f,\n"
       << "                              (m11 & 8u) ? " << f1 << "[7] : 0.0f);\n"
       << "    const ulong o1 = ulong(r1) * ulong(N) + c_sg + sc.x;\n"
       << "    *(device bf16x4*)(dh + o1) = f4_to_bf4(v10);\n"
       << "    *(device bf16x4*)(dh + o1 + 16) = f4_to_bf4(v11);\n";
    if (!align_m) {
      ss << "  }\n";
    }
    ss << "}\n";
  };
  emit_row_pair("c00", "c01", 0);
  emit_row_pair("c10", "c11", 16);

  return mx::fast::metal_kernel(
      align_m ? "metaljax_pt_dh_w2t_mask_nax_am" : "metaljax_pt_dh_w2t_mask_nax",
      {"dy", "w2", "relu_mask"},
      {"dh"},
      ss.str(), kNaxPtHeader, /*ensure_row_contiguous=*/true);
}

// bwd dx: dx = dh @ w1^T (+ dy when add_res=true)
mx::fast::CustomKernelFunction BuildDxW1tNax(bool align_m, bool add_res) {
  std::ostringstream ss;
  EmitGemmLoop64x64x64(ss, "dh", "w1", "dh_shape[1]", "w1_shape[0]",
                       /*trans_b=*/true, align_m);

  auto emit_row_pair = [&](const char* f0, const char* f1, int m_off) {
    ss << "{\n"
       << "  const int r0 = r_sg + " << m_off << " + sc.y;\n"
       << "  const int r1 = r0 + 8;\n"
       << "  float4 v00 = float4(" << f0 << "[0], " << f0 << "[1], " << f0 << "[2], " << f0 << "[3]);\n"
       << "  float4 v01 = float4(" << f1 << "[0], " << f1 << "[1], " << f1 << "[2], " << f1 << "[3]);\n"
       << "  float4 v10 = float4(" << f0 << "[4], " << f0 << "[5], " << f0 << "[6], " << f0 << "[7]);\n"
       << "  float4 v11 = float4(" << f1 << "[4], " << f1 << "[5], " << f1 << "[6], " << f1 << "[7]);\n";
    if (align_m) {
      ss << "  const ulong o0 = ulong(r0) * ulong(N) + c_sg + sc.x;\n"
         << "  const ulong o1 = ulong(r1) * ulong(N) + c_sg + sc.x;\n";
      if (add_res) {
        ss << "  v00 += bf4_to_f4(*(const device bf16x4*)(dy + o0));\n"
           << "  v01 += bf4_to_f4(*(const device bf16x4*)(dy + o0 + 16));\n"
           << "  v10 += bf4_to_f4(*(const device bf16x4*)(dy + o1));\n"
           << "  v11 += bf4_to_f4(*(const device bf16x4*)(dy + o1 + 16));\n";
      }
      ss << "  *(device bf16x4*)(dx + o0) = f4_to_bf4(v00);\n"
         << "  *(device bf16x4*)(dx + o0 + 16) = f4_to_bf4(v01);\n"
         << "  *(device bf16x4*)(dx + o1) = f4_to_bf4(v10);\n"
         << "  *(device bf16x4*)(dx + o1 + 16) = f4_to_bf4(v11);\n";
    } else {
      ss << "  if (uint(r0) < M) {\n"
         << "    const ulong o0 = ulong(r0) * ulong(N) + c_sg + sc.x;\n";
      if (add_res) {
        ss << "    v00 += bf4_to_f4(*(const device bf16x4*)(dy + o0));\n"
           << "    v01 += bf4_to_f4(*(const device bf16x4*)(dy + o0 + 16));\n";
      }
      ss << "    *(device bf16x4*)(dx + o0) = f4_to_bf4(v00);\n"
         << "    *(device bf16x4*)(dx + o0 + 16) = f4_to_bf4(v01);\n"
         << "  }\n"
         << "  if (uint(r1) < M) {\n"
         << "    const ulong o1 = ulong(r1) * ulong(N) + c_sg + sc.x;\n";
      if (add_res) {
        ss << "    v10 += bf4_to_f4(*(const device bf16x4*)(dy + o1));\n"
           << "    v11 += bf4_to_f4(*(const device bf16x4*)(dy + o1 + 16));\n";
      }
      ss << "    *(device bf16x4*)(dx + o1) = f4_to_bf4(v10);\n"
         << "    *(device bf16x4*)(dx + o1 + 16) = f4_to_bf4(v11);\n"
         << "  }\n";
    }
    ss << "}\n";
  };
  emit_row_pair("c00", "c01", 0);
  emit_row_pair("c10", "c11", 16);

  std::vector<std::string> inputs = add_res
      ? std::vector<std::string>{"dh", "w1", "dy"}
      : std::vector<std::string>{"dh", "w1"};
  std::string name = add_res ? "metaljax_pt_dx_w1t_res_nax" : "metaljax_pt_dx_w1t_nax";
  if (align_m) name += "_am";
  return mx::fast::metal_kernel(
      name, inputs, {"dx"}, ss.str(), kNaxPtHeader, /*ensure_row_contiguous=*/true);
}

// ----------------------------------------------------------------------------
// Part A: True SRAM/Tile-Fused BF16 NAX PairTransition (C in {64, 128})
// ----------------------------------------------------------------------------
// TG SRAM: x_tg[64, C] (8 or 16 KB) + h_tg[64, 64] (8 KB) = 16 or 24 KB.
// Zero [M, H] DRAM allocation, write, or read.
mx::fast::CustomKernelFunction BuildFusedFwdNax(
    int c_val, bool align_m, bool add_res, bool need_mask) {
  std::ostringstream ss;
  const int c_vecs = (64 * c_val) / 4;
  const int c_vec_cols = c_val / 4;
  const int c_half = c_val / 2;
  const bool c128 = (c_val == 128);
  ss << "const int M = int(x_shape[0]);\n"
     << "const int H = int(w1_shape[1]);\n"
     << "const int C = " << c_val << ";\n"
     << "const int m0 = int(threadgroup_position_in_grid.x) * 64;\n"
     << "if (m0 >= M) return;\n"
     << "const uint sg = simdgroup_index_in_threadgroup;\n"
     << "const ushort lane = thread_index_in_simdgroup;\n"
     << "const uint tid = thread_position_in_threadgroup.x;\n"
     << "const short2 sc = pt_nax_coord(lane);\n"
     << "const int sg_m = int(sg >> 1);\n"
     << "const int sg_n = int(sg & 1);\n"
     << "const int h_r = sg_m * 32;\n"
     << "const int h_c = sg_n * 32;\n"
     << "const int c_base = sg_n * " << c_half << ";\n"
     << "threadgroup bf16 x_tg[" << (64 * c_val) << "];\n"
     << "threadgroup bf16 h_tg[4096];\n"
     << "for (int idx = int(tid); idx < " << c_vecs << "; idx += 128) {\n"
     << "  const int rm = idx / " << c_vec_cols << ";\n"
     << "  const int rc = (idx % " << c_vec_cols << ") * 4;\n";
  if (align_m) {
    ss << "  const bf16x4 xv = *(const device bf16x4*)(x + ulong(m0 + rm) * ulong(C) + rc);\n";
  } else {
    ss << "  const bf16x4 xv = (m0 + rm < M) ? *(const device bf16x4*)(x + ulong(m0 + rm) * ulong(C) + rc) : bf16x4(bf16(0.0f));\n";
  }
  ss << "  *(threadgroup bf16x4*)(x_tg + rm * C + rc) = xv;\n"
     << "}\n"
     << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "frag_f32 y00 = frag_f32(0.0f), y01 = frag_f32(0.0f);\n"
     << "frag_f32 y10 = frag_f32(0.0f), y11 = frag_f32(0.0f);\n";
  if (c128) {
    ss << "frag_f32 y02 = frag_f32(0.0f), y03 = frag_f32(0.0f);\n"
       << "frag_f32 y12 = frag_f32(0.0f), y13 = frag_f32(0.0f);\n";
  }
  if (need_mask) {
    ss << "const uint mask_words = uint(H >> 5);\n"
       << "const uint shift0 = uint(sc.x);\n"
       << "const uint shift1 = uint(16 + sc.x);\n"
       << "const bool write_mask = ((lane & 9u) == 0u);\n";
  }
  ss << "for (int h0 = 0; h0 < H; h0 += 64) {\n"
     << "  frag_f32 h00 = frag_f32(0.0f), h01 = frag_f32(0.0f);\n"
     << "  frag_f32 h10 = frag_f32(0.0f), h11 = frag_f32(0.0f);\n"
     << "  #pragma unroll\n"
     << "  for (int kk = 0; kk < C; kk += 16) {\n"
     << "    volatile int compiler_barrier;\n"
     << "    frag_bf16 a0, a1, b0, b1;\n"
     << "    pt_load_frag_tg(a0, x_tg, h_r, kk, C, sc);\n"
     << "    pt_load_frag_tg(a1, x_tg, h_r + 16, kk, C, sc);\n"
     << "    pt_load_frag_vec(b0, w1, kk, h0 + h_c, H, sc);\n"
     << "    pt_load_frag_vec(b1, w1, kk, h0 + h_c + 16, H, sc);\n"
     << "    pt_nax_mma_16x32x16<false>(h00, h01, a0, b0, b1);\n"
     << "    pt_nax_mma_16x32x16<false>(h10, h11, a1, b0, b1);\n"
     << "    (void)compiler_barrier;\n"
     << "  }\n"
     << "  const float4 bv0 = bf4_to_f4(*(const device bf16x4*)(b1 + h0 + h_c + sc.x));\n"
     << "  const float4 bv1 = bf4_to_f4(*(const device bf16x4*)(b1 + h0 + h_c + 16 + sc.x));\n";
  if (need_mask) {
    ss << "  const uint word_col = uint((h0 + h_c) >> 5);\n";
  }
  auto emit_h_pair = [&](const char* f0, const char* f1, int m_off) {
    ss << "  {\n"
       << "    const int lr0 = h_r + " << m_off << " + sc.y;\n"
       << "    const int lr1 = lr0 + 8;\n"
       << "    float4 v00 = float4(" << f0 << "[0], " << f0 << "[1], " << f0 << "[2], " << f0 << "[3]) + bv0;\n"
       << "    float4 v01 = float4(" << f1 << "[0], " << f1 << "[1], " << f1 << "[2], " << f1 << "[3]) + bv1;\n"
       << "    float4 v10 = float4(" << f0 << "[4], " << f0 << "[5], " << f0 << "[6], " << f0 << "[7]) + bv0;\n"
       << "    float4 v11 = float4(" << f1 << "[4], " << f1 << "[5], " << f1 << "[6], " << f1 << "[7]) + bv1;\n";
    if (need_mask) {
      ss << "    uint m0w = (((v00[0] > 0.0f) ? 1u : 0u) | ((v00[1] > 0.0f) ? 2u : 0u) |\n"
         << "                ((v00[2] > 0.0f) ? 4u : 0u) | ((v00[3] > 0.0f) ? 8u : 0u)) << shift0;\n"
         << "    m0w |= (((v01[0] > 0.0f) ? 1u : 0u) | ((v01[1] > 0.0f) ? 2u : 0u) |\n"
         << "            ((v01[2] > 0.0f) ? 4u : 0u) | ((v01[3] > 0.0f) ? 8u : 0u)) << shift1;\n"
         << "    uint m1w = (((v10[0] > 0.0f) ? 1u : 0u) | ((v10[1] > 0.0f) ? 2u : 0u) |\n"
         << "                ((v10[2] > 0.0f) ? 4u : 0u) | ((v10[3] > 0.0f) ? 8u : 0u)) << shift0;\n"
         << "    m1w |= (((v11[0] > 0.0f) ? 1u : 0u) | ((v11[1] > 0.0f) ? 2u : 0u) |\n"
         << "            ((v11[2] > 0.0f) ? 4u : 0u) | ((v11[3] > 0.0f) ? 8u : 0u)) << shift1;\n"
         << "    m0w |= simd_shuffle_xor(m0w, ushort(1));\n"
         << "    m0w |= simd_shuffle_xor(m0w, ushort(8));\n"
         << "    m1w |= simd_shuffle_xor(m1w, ushort(1));\n"
         << "    m1w |= simd_shuffle_xor(m1w, ushort(8));\n";
    }
    ss << "    v00 = select(v00, float4(0.0f), v00 <= 0.0f);\n"
       << "    v01 = select(v01, float4(0.0f), v01 <= 0.0f);\n"
       << "    v10 = select(v10, float4(0.0f), v10 <= 0.0f);\n"
       << "    v11 = select(v11, float4(0.0f), v11 <= 0.0f);\n";
    if (!align_m) {
      ss << "    if (m0 + lr0 >= M) { v00 = float4(0.0f); v01 = float4(0.0f); }\n"
         << "    if (m0 + lr1 >= M) { v10 = float4(0.0f); v11 = float4(0.0f); }\n";
    }
    ss << "    *(threadgroup bf16x4*)(h_tg + lr0 * 64 + h_c + sc.x) = f4_to_bf4(v00);\n"
       << "    *(threadgroup bf16x4*)(h_tg + lr0 * 64 + h_c + 16 + sc.x) = f4_to_bf4(v01);\n"
       << "    *(threadgroup bf16x4*)(h_tg + lr1 * 64 + h_c + sc.x) = f4_to_bf4(v10);\n"
       << "    *(threadgroup bf16x4*)(h_tg + lr1 * 64 + h_c + 16 + sc.x) = f4_to_bf4(v11);\n";
    if (need_mask) {
      if (align_m) {
        ss << "    if (write_mask) {\n"
           << "      relu_mask[ulong(m0 + lr0) * ulong(mask_words) + word_col] = m0w;\n"
           << "      relu_mask[ulong(m0 + lr1) * ulong(mask_words) + word_col] = m1w;\n"
           << "    }\n";
      } else {
        ss << "    if (write_mask) {\n"
           << "      if (m0 + lr0 < M) relu_mask[ulong(m0 + lr0) * ulong(mask_words) + word_col] = m0w;\n"
           << "      if (m0 + lr1 < M) relu_mask[ulong(m0 + lr1) * ulong(mask_words) + word_col] = m1w;\n"
           << "    }\n";
      }
    }
    ss << "  }\n";
  };
  emit_h_pair("h00", "h01", 0);
  emit_h_pair("h10", "h11", 16);
  ss << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "  #pragma unroll\n"
     << "  for (int kk = 0; kk < 64; kk += 16) {\n"
     << "    volatile int compiler_barrier;\n"
     << "    frag_bf16 ha0, ha1, wb0, wb1;\n"
     << "    pt_load_frag_tg(ha0, h_tg, h_r, kk, 64, sc);\n"
     << "    pt_load_frag_tg(ha1, h_tg, h_r + 16, kk, 64, sc);\n"
     << "    pt_load_frag_vec(wb0, w2, h0 + kk, c_base, C, sc);\n"
     << "    pt_load_frag_vec(wb1, w2, h0 + kk, c_base + 16, C, sc);\n"
     << "    pt_nax_mma_16x32x16<false>(y00, y01, ha0, wb0, wb1);\n"
     << "    pt_nax_mma_16x32x16<false>(y10, y11, ha1, wb0, wb1);\n";
  if (c128) {
    ss << "    frag_bf16 wb2, wb3;\n"
       << "    pt_load_frag_vec(wb2, w2, h0 + kk, c_base + 32, C, sc);\n"
       << "    pt_load_frag_vec(wb3, w2, h0 + kk, c_base + 48, C, sc);\n"
       << "    pt_nax_mma_16x32x16<false>(y02, y03, ha0, wb2, wb3);\n"
       << "    pt_nax_mma_16x32x16<false>(y12, y13, ha1, wb2, wb3);\n";
  }
  ss << "    (void)compiler_barrier;\n"
     << "  }\n"
     << "  if (h0 + 64 < H) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "}\n";

  auto emit_y_store = [&](const char* f0, const char* f1, int m_off, int c_off) {
    ss << "{\n"
       << "  const float4 bv0 = bf4_to_f4(*(const device bf16x4*)(b2 + c_base + " << c_off << " + sc.x));\n"
       << "  const float4 bv1 = bf4_to_f4(*(const device bf16x4*)(b2 + c_base + " << (c_off + 16) << " + sc.x));\n"
       << "  const int lr0 = h_r + " << m_off << " + sc.y;\n"
       << "  const int lr1 = lr0 + 8;\n"
       << "  float4 v00 = float4(" << f0 << "[0], " << f0 << "[1], " << f0 << "[2], " << f0 << "[3]) + bv0;\n"
       << "  float4 v01 = float4(" << f1 << "[0], " << f1 << "[1], " << f1 << "[2], " << f1 << "[3]) + bv1;\n"
       << "  float4 v10 = float4(" << f0 << "[4], " << f0 << "[5], " << f0 << "[6], " << f0 << "[7]) + bv0;\n"
       << "  float4 v11 = float4(" << f1 << "[4], " << f1 << "[5], " << f1 << "[6], " << f1 << "[7]) + bv1;\n";
    if (add_res) {
      ss << "  v00 += bf4_to_f4(*(const threadgroup bf16x4*)(x_tg + lr0 * C + c_base + " << c_off << " + sc.x));\n"
         << "  v01 += bf4_to_f4(*(const threadgroup bf16x4*)(x_tg + lr0 * C + c_base + " << (c_off + 16) << " + sc.x));\n"
         << "  v10 += bf4_to_f4(*(const threadgroup bf16x4*)(x_tg + lr1 * C + c_base + " << c_off << " + sc.x));\n"
         << "  v11 += bf4_to_f4(*(const threadgroup bf16x4*)(x_tg + lr1 * C + c_base + " << (c_off + 16) << " + sc.x));\n";
    }
    if (align_m) {
      ss << "  const ulong o0 = ulong(m0 + lr0) * ulong(C) + c_base + " << c_off << " + sc.x;\n"
         << "  const ulong o1 = ulong(m0 + lr1) * ulong(C) + c_base + " << c_off << " + sc.x;\n"
         << "  *(device bf16x4*)(out + o0) = f4_to_bf4(v00);\n"
         << "  *(device bf16x4*)(out + o0 + 16) = f4_to_bf4(v01);\n"
         << "  *(device bf16x4*)(out + o1) = f4_to_bf4(v10);\n"
         << "  *(device bf16x4*)(out + o1 + 16) = f4_to_bf4(v11);\n";
    } else {
      ss << "  if (m0 + lr0 < M) {\n"
         << "    const ulong o0 = ulong(m0 + lr0) * ulong(C) + c_base + " << c_off << " + sc.x;\n"
         << "    *(device bf16x4*)(out + o0) = f4_to_bf4(v00);\n"
         << "    *(device bf16x4*)(out + o0 + 16) = f4_to_bf4(v01);\n"
         << "  }\n"
         << "  if (m0 + lr1 < M) {\n"
         << "    const ulong o1 = ulong(m0 + lr1) * ulong(C) + c_base + " << c_off << " + sc.x;\n"
         << "    *(device bf16x4*)(out + o1) = f4_to_bf4(v10);\n"
         << "    *(device bf16x4*)(out + o1 + 16) = f4_to_bf4(v11);\n"
         << "  }\n";
    }
    ss << "}\n";
  };
  emit_y_store("y00", "y01", 0, 0);
  emit_y_store("y10", "y11", 16, 0);
  if (c128) {
    emit_y_store("y02", "y03", 0, 32);
    emit_y_store("y12", "y13", 16, 32);
  }

  std::string name = "metaljax_pt_fused_fwd_c" + std::to_string(c_val) +
                     (align_m ? "_am" : "") +
                     (add_res ? "_res" : "") +
                     (need_mask ? "_m" : "");
  std::vector<std::string> outs = need_mask
      ? std::vector<std::string>{"out", "relu_mask"}
      : std::vector<std::string>{"out"};
  return mx::fast::metal_kernel(
      name, {"x", "w1", "b1", "w2", "b2"}, outs,
      ss.str(), kNaxPtHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildFusedBwdNax(
    int c_val, bool align_m, bool add_res) {
  std::ostringstream ss;
  const int c_vecs = (64 * c_val) / 4;
  const int c_vec_cols = c_val / 4;
  const int c_half = c_val / 2;
  const bool c128 = (c_val == 128);
  ss << "const int M = int(dy_shape[0]);\n"
     << "const int H = int(w1_shape[1]);\n"
     << "const int C = " << c_val << ";\n"
     << "const int m0 = int(threadgroup_position_in_grid.x) * 64;\n"
     << "if (m0 >= M) return;\n"
     << "const uint sg = simdgroup_index_in_threadgroup;\n"
     << "const ushort lane = thread_index_in_simdgroup;\n"
     << "const uint tid = thread_position_in_threadgroup.x;\n"
     << "const short2 sc = pt_nax_coord(lane);\n"
     << "const int sg_m = int(sg >> 1);\n"
     << "const int sg_n = int(sg & 1);\n"
     << "const int h_r = sg_m * 32;\n"
     << "const int h_c = sg_n * 32;\n"
     << "const int c_base = sg_n * " << c_half << ";\n"
     << "threadgroup bf16 dy_tg[" << (64 * c_val) << "];\n"
     << "threadgroup bf16 dh_tg[4096];\n"
     << "for (int idx = int(tid); idx < " << c_vecs << "; idx += 128) {\n"
     << "  const int rm = idx / " << c_vec_cols << ";\n"
     << "  const int rc = (idx % " << c_vec_cols << ") * 4;\n";
  if (align_m) {
    ss << "  const bf16x4 yv = *(const device bf16x4*)(dy + ulong(m0 + rm) * ulong(C) + rc);\n";
  } else {
    ss << "  const bf16x4 yv = (m0 + rm < M) ? *(const device bf16x4*)(dy + ulong(m0 + rm) * ulong(C) + rc) : bf16x4(bf16(0.0f));\n";
  }
  ss << "  *(threadgroup bf16x4*)(dy_tg + rm * C + rc) = yv;\n"
     << "}\n"
     << "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "frag_f32 dx00 = frag_f32(0.0f), dx01 = frag_f32(0.0f);\n"
     << "frag_f32 dx10 = frag_f32(0.0f), dx11 = frag_f32(0.0f);\n";
  if (c128) {
    ss << "frag_f32 dx02 = frag_f32(0.0f), dx03 = frag_f32(0.0f);\n"
       << "frag_f32 dx12 = frag_f32(0.0f), dx13 = frag_f32(0.0f);\n";
  }
  ss << "const uint mask_words = uint(H >> 5);\n"
     << "const uint shift0 = uint(sc.x);\n"
     << "const uint shift1 = uint(16 + sc.x);\n"
     << "for (int h0 = 0; h0 < H; h0 += 64) {\n"
     << "  frag_f32 dh00 = frag_f32(0.0f), dh01 = frag_f32(0.0f);\n"
     << "  frag_f32 dh10 = frag_f32(0.0f), dh11 = frag_f32(0.0f);\n"
     << "  #pragma unroll\n"
     << "  for (int kk = 0; kk < C; kk += 16) {\n"
     << "    volatile int compiler_barrier;\n"
     << "    frag_bf16 a0, a1, b0, b1;\n"
     << "    pt_load_frag_tg(a0, dy_tg, h_r, kk, C, sc);\n"
     << "    pt_load_frag_tg(a1, dy_tg, h_r + 16, kk, C, sc);\n"
     << "    pt_load_frag_vec(b0, w2, h0 + h_c, kk, C, sc);\n"
     << "    pt_load_frag_vec(b1, w2, h0 + h_c + 16, kk, C, sc);\n"
     << "    pt_nax_mma_16x32x16<true>(dh00, dh01, a0, b0, b1);\n"
     << "    pt_nax_mma_16x32x16<true>(dh10, dh11, a1, b0, b1);\n"
     << "    (void)compiler_barrier;\n"
     << "  }\n"
     << "  const uint word_col = uint((h0 + h_c) >> 5);\n";
  auto emit_dh_pair = [&](const char* f0, const char* f1, int m_off) {
    ss << "  {\n"
       << "    const int lr0 = h_r + " << m_off << " + sc.y;\n"
       << "    const int lr1 = lr0 + 8;\n"
       << "    float4 v00 = float4(0.0f), v01 = float4(0.0f), v10 = float4(0.0f), v11 = float4(0.0f);\n";
    if (!align_m) ss << "    if (m0 + lr0 < M) {\n";
    ss << "      const uint w0 = relu_mask[ulong(m0 + lr0) * ulong(mask_words) + word_col];\n"
       << "      const uint m00 = (w0 >> shift0) & 0xFu;\n"
       << "      const uint m01 = (w0 >> shift1) & 0xFu;\n"
       << "      v00 = float4((m00 & 1u) ? " << f0 << "[0] : 0.0f,\n"
       << "                   (m00 & 2u) ? " << f0 << "[1] : 0.0f,\n"
       << "                   (m00 & 4u) ? " << f0 << "[2] : 0.0f,\n"
       << "                   (m00 & 8u) ? " << f0 << "[3] : 0.0f);\n"
       << "      v01 = float4((m01 & 1u) ? " << f1 << "[0] : 0.0f,\n"
       << "                   (m01 & 2u) ? " << f1 << "[1] : 0.0f,\n"
       << "                   (m01 & 4u) ? " << f1 << "[2] : 0.0f,\n"
       << "                   (m01 & 8u) ? " << f1 << "[3] : 0.0f);\n";
    if (!align_m) ss << "    }\n    if (m0 + lr1 < M) {\n";
    ss << "      const uint w1m = relu_mask[ulong(m0 + lr1) * ulong(mask_words) + word_col];\n"
       << "      const uint m10 = (w1m >> shift0) & 0xFu;\n"
       << "      const uint m11 = (w1m >> shift1) & 0xFu;\n"
       << "      v10 = float4((m10 & 1u) ? " << f0 << "[4] : 0.0f,\n"
       << "                   (m10 & 2u) ? " << f0 << "[5] : 0.0f,\n"
       << "                   (m10 & 4u) ? " << f0 << "[6] : 0.0f,\n"
       << "                   (m10 & 8u) ? " << f0 << "[7] : 0.0f);\n"
       << "      v11 = float4((m11 & 1u) ? " << f1 << "[4] : 0.0f,\n"
       << "                   (m11 & 2u) ? " << f1 << "[5] : 0.0f,\n"
       << "                   (m11 & 4u) ? " << f1 << "[6] : 0.0f,\n"
       << "                   (m11 & 8u) ? " << f1 << "[7] : 0.0f);\n";
    if (!align_m) ss << "    }\n";
    ss << "    *(threadgroup bf16x4*)(dh_tg + lr0 * 64 + h_c + sc.x) = f4_to_bf4(v00);\n"
       << "    *(threadgroup bf16x4*)(dh_tg + lr0 * 64 + h_c + 16 + sc.x) = f4_to_bf4(v01);\n"
       << "    *(threadgroup bf16x4*)(dh_tg + lr1 * 64 + h_c + sc.x) = f4_to_bf4(v10);\n"
       << "    *(threadgroup bf16x4*)(dh_tg + lr1 * 64 + h_c + 16 + sc.x) = f4_to_bf4(v11);\n"
       << "  }\n";
  };
  emit_dh_pair("dh00", "dh01", 0);
  emit_dh_pair("dh10", "dh11", 16);
  ss << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "  #pragma unroll\n"
     << "  for (int kk = 0; kk < 64; kk += 16) {\n"
     << "    volatile int compiler_barrier;\n"
     << "    frag_bf16 ha0, ha1, wb0, wb1;\n"
     << "    pt_load_frag_tg(ha0, dh_tg, h_r, kk, 64, sc);\n"
     << "    pt_load_frag_tg(ha1, dh_tg, h_r + 16, kk, 64, sc);\n"
     << "    pt_load_frag_vec(wb0, w1, c_base, h0 + kk, H, sc);\n"
     << "    pt_load_frag_vec(wb1, w1, c_base + 16, h0 + kk, H, sc);\n"
     << "    pt_nax_mma_16x32x16<true>(dx00, dx01, ha0, wb0, wb1);\n"
     << "    pt_nax_mma_16x32x16<true>(dx10, dx11, ha1, wb0, wb1);\n";
  if (c128) {
    ss << "    frag_bf16 wb2, wb3;\n"
       << "    pt_load_frag_vec(wb2, w1, c_base + 32, h0 + kk, H, sc);\n"
       << "    pt_load_frag_vec(wb3, w1, c_base + 48, h0 + kk, H, sc);\n"
       << "    pt_nax_mma_16x32x16<true>(dx02, dx03, ha0, wb2, wb3);\n"
       << "    pt_nax_mma_16x32x16<true>(dx12, dx13, ha1, wb2, wb3);\n";
  }
  ss << "    (void)compiler_barrier;\n"
     << "  }\n"
     << "  if (h0 + 64 < H) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "}\n";

  auto emit_dx_store = [&](const char* f0, const char* f1, int m_off, int c_off) {
    ss << "{\n"
       << "  const int lr0 = h_r + " << m_off << " + sc.y;\n"
       << "  const int lr1 = lr0 + 8;\n"
       << "  float4 v00 = float4(" << f0 << "[0], " << f0 << "[1], " << f0 << "[2], " << f0 << "[3]);\n"
       << "  float4 v01 = float4(" << f1 << "[0], " << f1 << "[1], " << f1 << "[2], " << f1 << "[3]);\n"
       << "  float4 v10 = float4(" << f0 << "[4], " << f0 << "[5], " << f0 << "[6], " << f0 << "[7]);\n"
       << "  float4 v11 = float4(" << f1 << "[4], " << f1 << "[5], " << f1 << "[6], " << f1 << "[7]);\n";
    if (add_res) {
      ss << "  v00 += bf4_to_f4(*(const threadgroup bf16x4*)(dy_tg + lr0 * C + c_base + " << c_off << " + sc.x));\n"
         << "  v01 += bf4_to_f4(*(const threadgroup bf16x4*)(dy_tg + lr0 * C + c_base + " << (c_off + 16) << " + sc.x));\n"
         << "  v10 += bf4_to_f4(*(const threadgroup bf16x4*)(dy_tg + lr1 * C + c_base + " << c_off << " + sc.x));\n"
         << "  v11 += bf4_to_f4(*(const threadgroup bf16x4*)(dy_tg + lr1 * C + c_base + " << (c_off + 16) << " + sc.x));\n";
    }
    if (align_m) {
      ss << "  const ulong o0 = ulong(m0 + lr0) * ulong(C) + c_base + " << c_off << " + sc.x;\n"
         << "  const ulong o1 = ulong(m0 + lr1) * ulong(C) + c_base + " << c_off << " + sc.x;\n"
         << "  *(device bf16x4*)(dx + o0) = f4_to_bf4(v00);\n"
         << "  *(device bf16x4*)(dx + o0 + 16) = f4_to_bf4(v01);\n"
         << "  *(device bf16x4*)(dx + o1) = f4_to_bf4(v10);\n"
         << "  *(device bf16x4*)(dx + o1 + 16) = f4_to_bf4(v11);\n";
    } else {
      ss << "  if (m0 + lr0 < M) {\n"
         << "    const ulong o0 = ulong(m0 + lr0) * ulong(C) + c_base + " << c_off << " + sc.x;\n"
         << "    *(device bf16x4*)(dx + o0) = f4_to_bf4(v00);\n"
         << "    *(device bf16x4*)(dx + o0 + 16) = f4_to_bf4(v01);\n"
         << "  }\n"
         << "  if (m0 + lr1 < M) {\n"
         << "    const ulong o1 = ulong(m0 + lr1) * ulong(C) + c_base + " << c_off << " + sc.x;\n"
         << "    *(device bf16x4*)(dx + o1) = f4_to_bf4(v10);\n"
         << "    *(device bf16x4*)(dx + o1 + 16) = f4_to_bf4(v11);\n"
         << "  }\n";
    }
    ss << "}\n";
  };
  emit_dx_store("dx00", "dx01", 0, 0);
  emit_dx_store("dx10", "dx11", 16, 0);
  if (c128) {
    emit_dx_store("dx02", "dx03", 0, 32);
    emit_dx_store("dx12", "dx13", 16, 32);
  }

  std::string name = "metaljax_pt_fused_bwd_c" + std::to_string(c_val) +
                     (align_m ? "_am" : "") + (add_res ? "_res" : "");
  return mx::fast::metal_kernel(
      name, {"dy", "w1", "w2", "relu_mask"}, {"dx"},
      ss.str(), kNaxPtHeader, /*ensure_row_contiguous=*/true);
}

const mx::fast::CustomKernelFunction& GetFusedFwdNaxKernel(
    int c_val, bool align_m, bool add_res, bool need_mask) {
  static std::mutex mu;
  static std::unordered_map<std::string, mx::fast::CustomKernelFunction> cache;
  std::string key = std::to_string(c_val) + "_" + (align_m ? "1" : "0") + "_" +
                    (add_res ? "1" : "0") + "_" + (need_mask ? "1" : "0");
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  auto [ins, _] = cache.emplace(key, BuildFusedFwdNax(c_val, align_m, add_res, need_mask));
  return ins->second;
}

const mx::fast::CustomKernelFunction& GetFusedBwdNaxKernel(
    int c_val, bool align_m, bool add_res) {
  static std::mutex mu;
  static std::unordered_map<std::string, mx::fast::CustomKernelFunction> cache;
  std::string key = std::to_string(c_val) + "_" + (align_m ? "1" : "0") + "_" +
                    (add_res ? "1" : "0");
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  auto [ins, _] = cache.emplace(key, BuildFusedBwdNax(c_val, align_m, add_res));
  return ins->second;
}

// Portable ReLU + packed uint32 mask kernel (1 thread per 32 BF16/F32 elements, H % 32 == 0).
mx::fast::CustomKernelFunction BuildReluPackU32(bool is_bf16) {
  const std::string T = is_bf16 ? "bf16" : "float";
  const std::string body =
      "const uint total = uint(h_pre_shape[0]) * uint(h_pre_shape[1] >> 5);\n"
      "const uint idx = thread_position_in_grid.x;\n"
      "if (idx >= total) return;\n"
      "const ulong base = ulong(idx) * 32ul;\n"
      "uint word = 0u;\n"
      "for (uint i = 0; i < 32u; ++i) {\n"
      "  const float v = float(h_pre[base + i]);\n"
      "  const bool pos = (v > 0.0f);\n"
      "  if (pos) word |= (1u << i);\n"
      "  h[base + i] = " + T + "(pos ? v : 0.0f);\n"
      "}\n"
      "relu_mask[idx] = word;\n";
  return mx::fast::metal_kernel(
      is_bf16 ? "metaljax_pt_relu_pack_bf16" : "metaljax_pt_relu_pack_f32",
      {"h_pre"}, {"h", "relu_mask"}, body, kPortablePtHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildApplyMaskU32(bool is_bf16) {
  const std::string T = is_bf16 ? "bf16" : "float";
  const std::string body =
      "const uint total = uint(dh_pre_shape[0]) * uint(dh_pre_shape[1] >> 5);\n"
      "const uint idx = thread_position_in_grid.x;\n"
      "if (idx >= total) return;\n"
      "const ulong base = ulong(idx) * 32ul;\n"
      "const uint word = relu_mask[idx];\n"
      "for (uint i = 0; i < 32u; ++i) {\n"
      "  dh[base + i] = ((word >> i) & 1u) ? dh_pre[base + i] : " + T + "(0.0f);\n"
      "}\n";
  return mx::fast::metal_kernel(
      is_bf16 ? "metaljax_pt_apply_mask_bf16" : "metaljax_pt_apply_mask_f32",
      {"dh_pre", "relu_mask"}, {"dh"}, body, kPortablePtHeader, /*ensure_row_contiguous=*/true);
}

struct PtNaxKernels {
  mx::fast::CustomKernelFunction fc1_am;
  mx::fast::CustomKernelFunction fc1;
  mx::fast::CustomKernelFunction fc2_am;
  mx::fast::CustomKernelFunction fc2;
  mx::fast::CustomKernelFunction fc2_res_am;
  mx::fast::CustomKernelFunction fc2_res;
  mx::fast::CustomKernelFunction dh_am;
  mx::fast::CustomKernelFunction dh;
  mx::fast::CustomKernelFunction dx_am;
  mx::fast::CustomKernelFunction dx;
  mx::fast::CustomKernelFunction dx_res_am;
  mx::fast::CustomKernelFunction dx_res;
};

const PtNaxKernels& GetPtNaxKernels() {
  static std::once_flag once;
  static PtNaxKernels* k = nullptr;
  std::call_once(once, []() {
    k = new PtNaxKernels{
        BuildFc1BiasReluMaskNax(true),
        BuildFc1BiasReluMaskNax(false),
        BuildFc2BiasResNax(true, false),
        BuildFc2BiasResNax(false, false),
        BuildFc2BiasResNax(true, true),
        BuildFc2BiasResNax(false, true),
        BuildDhW2tMaskNax(true),
        BuildDhW2tMaskNax(false),
        BuildDxW1tNax(true, false),
        BuildDxW1tNax(false, false),
        BuildDxW1tNax(true, true),
        BuildDxW1tNax(false, true),
    };
  });
  return *k;
}

struct PtPortableKernels {
  mx::fast::CustomKernelFunction relu_pack_bf16;
  mx::fast::CustomKernelFunction relu_pack_f32;
  mx::fast::CustomKernelFunction apply_mask_bf16;
  mx::fast::CustomKernelFunction apply_mask_f32;
};

const PtPortableKernels& GetPtPortableKernels() {
  static std::once_flag once;
  static PtPortableKernels* k = nullptr;
  std::call_once(once, []() {
    k = new PtPortableKernels{
        BuildReluPackU32(true),
        BuildReluPackU32(false),
        BuildApplyMaskU32(true),
        BuildApplyMaskU32(false),
    };
  });
  return *k;
}

inline mx::array AsContigDtype(const mx::array& a, mx::Dtype dt) {
  return mx::contiguous((a.dtype() == dt) ? a : mx::astype(a, dt));
}

mx::array PackMaskMlx(const mx::array& h_pre, int M, int H, int mask_words) {
  mx::array active = mx::astype(mx::greater(h_pre, mx::array(0.0f, h_pre.dtype())), mx::uint32);
  const int padded_H = mask_words * 32;
  if (padded_H != H) {
    active = mx::pad(active, {{0, 0}, {0, padded_H - H}});
  }
  mx::array reshaped = mx::reshape(active, {M, mask_words, 32});
  std::vector<uint32_t> bits(32);
  for (int i = 0; i < 32; ++i) bits[i] = uint32_t(1) << i;
  mx::array weights(bits.data(), {1, 1, 32}, mx::uint32);
  return mx::sum(mx::multiply(reshaped, weights), /*axis=*/2);
}

mx::array ApplyMaskMlx(const mx::array& dh_pre, const mx::array& mask, int M, int H, int mask_words) {
  std::vector<uint32_t> bits(32);
  for (int i = 0; i < 32; ++i) bits[i] = uint32_t(1) << i;
  mx::array weights(bits.data(), {1, 1, 32}, mx::uint32);
  mx::array unpacked = mx::not_equal(
      mx::bitwise_and(mx::expand_dims(mask, /*axis=*/2), weights),
      mx::array(uint32_t(0), mx::uint32));
  mx::array flat = mx::reshape(unpacked, {M, mask_words * 32});
  if (mask_words * 32 != H) {
    flat = mx::slice(flat, {0, 0}, {M, H});
  }
  return mx::where(flat, dh_pre, mx::array(0.0f, dh_pre.dtype()));
}

void ValidatePtShapes(const mx::array& x, const mx::array& w1, const mx::array& b1,
                      const mx::array& w2, const mx::array& b2,
                      int64_t* out_M, int* out_C, int* out_H, mx::Shape* out_mask_shape) {
  const mx::Shape x_shape = x.shape();
  if (x_shape.empty()) {
    throw std::invalid_argument("PairTransition: x must have rank >= 1");
  }
  const int C = x_shape.back();
  int64_t M = 1;
  mx::Shape mask_shape;
  for (size_t i = 0; i + 1 < x_shape.size(); ++i) {
    M *= x_shape[i];
    mask_shape.push_back(x_shape[i]);
  }
  if (M > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("PairTransition: flattened M exceeds int32");
  }
  if (w1.ndim() != 2 || w1.shape(0) != C) {
    throw std::invalid_argument("PairTransition: w1 must have shape [C, H]");
  }
  const int H = w1.shape(1);
  if (b1.size() != static_cast<size_t>(H)) {
    throw std::invalid_argument("PairTransition: b1 must have H elements");
  }
  if (w2.ndim() != 2 || w2.shape(0) != H || w2.shape(1) != C) {
    throw std::invalid_argument("PairTransition: w2 must have shape [H, C]");
  }
  if (b2.size() != static_cast<size_t>(C)) {
    throw std::invalid_argument("PairTransition: b2 must have C elements");
  }
  mask_shape.push_back((H + 31) / 32);
  *out_M = M;
  *out_C = C;
  *out_H = H;
  *out_mask_shape = mask_shape;
}

}  // namespace

std::vector<mx::array> PairTransitionForward(const std::vector<mx::array>& xs,
                                             bool add_residual,
                                             bool need_mask) {
  if (xs.size() < 5) {
    throw std::invalid_argument("PairTransitionForward: expected 5 inputs");
  }
  int64_t M64 = 0;
  int C = 0, H = 0;
  mx::Shape mask_shape;
  ValidatePtShapes(xs[0], xs[1], xs[2], xs[3], xs[4], &M64, &C, &H, &mask_shape);
  const mx::Shape x_shape = xs[0].shape();
  const mx::Dtype orig_dt = xs[0].dtype();
  const int M = static_cast<int>(M64);
  const int mask_words = (H + 31) / 32;

  if (M == 0 || C == 0 || H == 0) {
    mx::array out = add_residual ? xs[0] : mx::zeros(x_shape, orig_dt);
    return {out, mx::zeros(mask_shape, mx::uint32)};
  }

  const bool is_bf16 = (orig_dt == mx::bfloat16);
  const mx::Dtype kdt = is_bf16 ? mx::bfloat16 : mx::float32;
  mx::array x2d = mx::reshape(AsContigDtype(xs[0], kdt), {M, C});
  mx::array w1 = AsContigDtype(xs[1], kdt);
  mx::array b1 = mx::reshape(AsContigDtype(xs[2], kdt), {H});
  mx::array w2 = AsContigDtype(xs[3], kdt);
  mx::array b2 = mx::reshape(AsContigDtype(xs[4], kdt), {C});

  const bool can_nax =
      UsePairTransNax() && Metal4NaxAvailable() && is_bf16 &&
      C >= 64 && H >= 64 && ((C & 63) == 0) && ((H & 63) == 0) && M >= 16;
  const bool can_fused =
      can_nax && UsePairTransFused() && (C == 64 || C == 128);

  mx::array out2d = x2d;
  mx::array mask2d = mx::zeros({M, mask_words}, mx::uint32);

  if (can_fused) {
    const bool align_m = ((M & 63) == 0);
    const int tiles_m = (M + 63) / 64;
    const auto& k = GetFusedFwdNaxKernel(C, align_m, add_residual, need_mask);
    if (need_mask) {
      auto outs = k(
          {x2d, w1, b1, w2, b2},
          {{M, C}, {M, mask_words}},
          {mx::bfloat16, mx::uint32},
          {tiles_m * 128, 1, 1}, {128, 1, 1},
          {}, std::nullopt, false, {});
      out2d = outs[0];
      mask2d = outs[1];
    } else {
      out2d = k(
          {x2d, w1, b1, w2, b2},
          {{M, C}}, {mx::bfloat16},
          {tiles_m * 128, 1, 1}, {128, 1, 1},
          {}, std::nullopt, false, {})[0];
    }
  } else if (can_nax) {
    const auto& k = GetPtNaxKernels();
    const bool align_m = ((M & 63) == 0);
    const int tiles_m = (M + 63) / 64;
    const int tiles_h = H / 64;
    const int tiles_c = C / 64;

    auto fc1_outs = (align_m ? k.fc1_am : k.fc1)(
        {x2d, w1, b1},
        {{M, H}, {M, mask_words}},
        {mx::bfloat16, mx::uint32},
        {tiles_h * 128, tiles_m, 1}, {128, 1, 1},
        {}, std::nullopt, false, {});
    mx::array h = fc1_outs[0];
    mask2d = fc1_outs[1];

    if (add_residual) {
      out2d = (align_m ? k.fc2_res_am : k.fc2_res)(
          {h, w2, b2, x2d},
          {{M, C}}, {mx::bfloat16},
          {tiles_c * 128, tiles_m, 1}, {128, 1, 1},
          {}, std::nullopt, false, {})[0];
    } else {
      out2d = (align_m ? k.fc2_am : k.fc2)(
          {h, w2, b2},
          {{M, C}}, {mx::bfloat16},
          {tiles_c * 128, tiles_m, 1}, {128, 1, 1},
          {}, std::nullopt, false, {})[0];
    }
  } else {
    mx::array h_pre = mx::addmm(b1, x2d, w1, 1.0f, 1.0f);
    mx::array h = h_pre;
    const bool can_pack_metal =
        H >= 32 && ((H & 31) == 0) &&
        static_cast<int64_t>(M) * H >= 8;
    if (can_pack_metal) {
      const auto& kp = GetPtPortableKernels();
      const int total_words = M * mask_words;
      const int grid_x = ((total_words + 255) / 256) * 256;
      auto pack_outs = (is_bf16 ? kp.relu_pack_bf16 : kp.relu_pack_f32)(
          {h_pre},
          {{M, H}, {M, mask_words}},
          {kdt, mx::uint32},
          {grid_x, 1, 1}, {256, 1, 1},
          {}, std::nullopt, false, {});
      h = pack_outs[0];
      mask2d = pack_outs[1];
    } else {
      h = mx::maximum(h_pre, mx::array(0.0f, kdt));
      mask2d = PackMaskMlx(h_pre, M, H, mask_words);
    }
    out2d = mx::addmm(b2, h, w2, 1.0f, 1.0f);
    if (add_residual) {
      out2d = mx::add(out2d, x2d);
    }
  }

  mx::array out = mx::reshape(out2d, x_shape);
  if (out.dtype() != orig_dt) out = mx::astype(out, orig_dt);
  return {out, mx::reshape(mask2d, mask_shape)};
}

std::vector<mx::array> PairTransitionBackward(const std::vector<mx::array>& xs,
                                              bool need_weight_grads,
                                              bool add_residual) {
  if (xs.size() < 7) {
    throw std::invalid_argument("PairTransitionBackward: expected 7 inputs");
  }
  int64_t M64 = 0;
  int C = 0, H = 0;
  mx::Shape mask_shape;
  ValidatePtShapes(xs[0], xs[1], xs[2], xs[3], xs[4], &M64, &C, &H, &mask_shape);
  const mx::Shape x_shape = xs[0].shape();
  const mx::Dtype orig_dt = xs[0].dtype();
  const int M = static_cast<int>(M64);
  const int mask_words = (H + 31) / 32;

  if (xs[5].size() != static_cast<size_t>(M) * static_cast<size_t>(mask_words)) {
    throw std::invalid_argument("PairTransitionBackward: relu_mask shape mismatch");
  }
  if (xs[6].size() != static_cast<size_t>(M) * static_cast<size_t>(C)) {
    throw std::invalid_argument("PairTransitionBackward: dy shape mismatch");
  }

  if (M == 0 || C == 0 || H == 0) {
    mx::array dx = add_residual ? xs[6] : mx::zeros(x_shape, orig_dt);
    return {dx,
            mx::zeros({C, H}, xs[1].dtype()),
            mx::zeros({H}, xs[2].dtype()),
            mx::zeros({H, C}, xs[3].dtype()),
            mx::zeros({C}, xs[4].dtype())};
  }

  const bool is_bf16 = (orig_dt == mx::bfloat16);
  const mx::Dtype kdt = is_bf16 ? mx::bfloat16 : mx::float32;
  mx::array w1 = AsContigDtype(xs[1], kdt);
  mx::array w2 = AsContigDtype(xs[3], kdt);
  mx::array mask2d = mx::reshape(
      mx::contiguous(xs[5].dtype() == mx::uint32 ? xs[5] : mx::astype(xs[5], mx::uint32)),
      {M, mask_words});
  mx::array dy2d = mx::reshape(AsContigDtype(xs[6], kdt), {M, C});

  const bool can_nax =
      UsePairTransNax() && Metal4NaxAvailable() && is_bf16 &&
      C >= 64 && H >= 64 && ((C & 63) == 0) && ((H & 63) == 0) && M >= 16;
  const bool can_fused_bwd =
      can_nax && !need_weight_grads && UsePairTransFused() && (C == 64 || C == 128);

  mx::array dh2d = dy2d;
  mx::array dx2d = dy2d;

  if (can_fused_bwd) {
    const bool align_m = ((M & 63) == 0);
    const int tiles_m = (M + 63) / 64;
    const auto& k = GetFusedBwdNaxKernel(C, align_m, add_residual);
    dx2d = k(
        {dy2d, w1, w2, mask2d},
        {{M, C}}, {mx::bfloat16},
        {tiles_m * 128, 1, 1}, {128, 1, 1},
        {}, std::nullopt, false, {})[0];
  } else if (can_nax) {
    const auto& k = GetPtNaxKernels();
    const bool align_m = ((M & 63) == 0);
    const int tiles_m = (M + 63) / 64;
    const int tiles_h = H / 64;
    const int tiles_c = C / 64;

    dh2d = (align_m ? k.dh_am : k.dh)(
        {dy2d, w2, mask2d},
        {{M, H}}, {mx::bfloat16},
        {tiles_h * 128, tiles_m, 1}, {128, 1, 1},
        {}, std::nullopt, false, {})[0];

    if (add_residual) {
      dx2d = (align_m ? k.dx_res_am : k.dx_res)(
          {dh2d, w1, dy2d},
          {{M, C}}, {mx::bfloat16},
          {tiles_c * 128, tiles_m, 1}, {128, 1, 1},
          {}, std::nullopt, false, {})[0];
    } else {
      dx2d = (align_m ? k.dx_am : k.dx)(
          {dh2d, w1},
          {{M, C}}, {mx::bfloat16},
          {tiles_c * 128, tiles_m, 1}, {128, 1, 1},
          {}, std::nullopt, false, {})[0];
    }
  } else {
    mx::array dh_pre = mx::matmul(dy2d, mx::transpose(w2));
    const bool can_mask_metal =
        H >= 32 && ((H & 31) == 0) &&
        static_cast<int64_t>(M) * H >= 8 &&
        mask2d.size() >= 8;
    if (can_mask_metal) {
      const auto& kp = GetPtPortableKernels();
      const int total_words = M * mask_words;
      const int grid_x = ((total_words + 255) / 256) * 256;
      dh2d = (is_bf16 ? kp.apply_mask_bf16 : kp.apply_mask_f32)(
          {dh_pre, mask2d},
          {{M, H}}, {kdt},
          {grid_x, 1, 1}, {256, 1, 1},
          {}, std::nullopt, false, {})[0];
    } else {
      dh2d = ApplyMaskMlx(dh_pre, mask2d, M, H, mask_words);
    }
    dx2d = mx::matmul(dh2d, mx::transpose(w1));
    if (add_residual) {
      dx2d = mx::add(dx2d, dy2d);
    }
  }

  mx::array dx = mx::reshape(dx2d, x_shape);
  if (dx.dtype() != orig_dt) dx = mx::astype(dx, orig_dt);

  if (!need_weight_grads) {
    return {dx,
            mx::zeros({C, H}, xs[1].dtype()),
            mx::zeros({H}, xs[2].dtype()),
            mx::zeros({H, C}, xs[3].dtype()),
            mx::zeros({C}, xs[4].dtype())};
  }

  mx::array x2d = mx::reshape(AsContigDtype(xs[0], kdt), {M, C});
  mx::array b1 = mx::reshape(AsContigDtype(xs[2], kdt), {H});
  mx::array h_recomp = mx::maximum(mx::addmm(b1, x2d, w1, 1.0f, 1.0f), mx::array(0.0f, kdt));
  mx::array dw1 = mx::matmul(mx::transpose(x2d), dh2d);
  mx::array db1 = mx::sum(dh2d, /*axis=*/0);
  mx::array dw2 = mx::matmul(mx::transpose(h_recomp), dy2d);
  mx::array db2 = mx::sum(dy2d, /*axis=*/0);
  if (dw1.dtype() != xs[1].dtype()) dw1 = mx::astype(dw1, xs[1].dtype());
  if (db1.dtype() != xs[2].dtype()) db1 = mx::astype(db1, xs[2].dtype());
  if (dw2.dtype() != xs[3].dtype()) dw2 = mx::astype(dw2, xs[3].dtype());
  if (db2.dtype() != xs[4].dtype()) db2 = mx::astype(db2, xs[4].dtype());
  return {dx, dw1, db1, dw2, db2};
}

}  // namespace metaljax

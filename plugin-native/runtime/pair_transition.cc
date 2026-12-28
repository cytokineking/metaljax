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
#include "m9_hooks.h"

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
#include "mlx_metal_encoder.h"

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

bool UsePairTransWResident() {
  const char* s = std::getenv("METALJAX_PT_W_RESIDENT");
  return (!s || std::strcmp(s, "0") != 0) && Metal4NaxAvailable();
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
    int c_val, bool align_m, bool add_res, bool need_mask, bool ext_res = false) {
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
    if (add_res && !ext_res) {
      ss << "  v00 += bf4_to_f4(*(const threadgroup bf16x4*)(x_tg + lr0 * C + c_base + " << c_off << " + sc.x));\n"
         << "  v01 += bf4_to_f4(*(const threadgroup bf16x4*)(x_tg + lr0 * C + c_base + " << (c_off + 16) << " + sc.x));\n"
         << "  v10 += bf4_to_f4(*(const threadgroup bf16x4*)(x_tg + lr1 * C + c_base + " << c_off << " + sc.x));\n"
         << "  v11 += bf4_to_f4(*(const threadgroup bf16x4*)(x_tg + lr1 * C + c_base + " << (c_off + 16) << " + sc.x));\n";
    }
    if (align_m) {
      ss << "  const ulong o0 = ulong(m0 + lr0) * ulong(C) + c_base + " << c_off << " + sc.x;\n"
         << "  const ulong o1 = ulong(m0 + lr1) * ulong(C) + c_base + " << c_off << " + sc.x;\n";
      if (ext_res) {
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
      ss << "  if (m0 + lr0 < M) {\n"
         << "    const ulong o0 = ulong(m0 + lr0) * ulong(C) + c_base + " << c_off << " + sc.x;\n";
      if (ext_res) {
        ss << "    v00 += bf4_to_f4(*(const device bf16x4*)(res + o0));\n"
           << "    v01 += bf4_to_f4(*(const device bf16x4*)(res + o0 + 16));\n";
      }
      ss << "    *(device bf16x4*)(out + o0) = f4_to_bf4(v00);\n"
         << "    *(device bf16x4*)(out + o0 + 16) = f4_to_bf4(v01);\n"
         << "  }\n"
         << "  if (m0 + lr1 < M) {\n"
         << "    const ulong o1 = ulong(m0 + lr1) * ulong(C) + c_base + " << c_off << " + sc.x;\n";
      if (ext_res) {
        ss << "    v10 += bf4_to_f4(*(const device bf16x4*)(res + o1));\n"
           << "    v11 += bf4_to_f4(*(const device bf16x4*)(res + o1 + 16));\n";
      }
      ss << "    *(device bf16x4*)(out + o1) = f4_to_bf4(v10);\n"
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
                     (ext_res ? "_extres" : (add_res ? "_res" : "")) +
                     (need_mask ? "_m" : "");
  std::vector<std::string> ins = ext_res
      ? std::vector<std::string>{"x", "w1", "b1", "w2", "b2", "res"}
      : std::vector<std::string>{"x", "w1", "b1", "w2", "b2"};
  std::vector<std::string> outs = need_mask
      ? std::vector<std::string>{"out", "relu_mask"}
      : std::vector<std::string>{"out"};
  return mx::fast::metal_kernel(
      name, ins, outs,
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
    int c_val, bool align_m, bool add_res, bool need_mask, bool ext_res = false) {
  static std::mutex mu;
  static std::unordered_map<std::string, mx::fast::CustomKernelFunction> cache;
  std::string key = std::to_string(c_val) + "_" + (align_m ? "1" : "0") + "_" +
                    (add_res ? "1" : "0") + "_" + (need_mask ? "1" : "0") + "_" +
                    (ext_res ? "1" : "0");
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  auto [ins, _] = cache.emplace(
      key, BuildFusedFwdNax(c_val, align_m, add_res, need_mask, ext_res));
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

// ----------------------------------------------------------------------------
// Part B: 4 KiB L1-Resident 2-SG BF16 NAX PairTransition (C == 128, H % 64 == 0)
//         Drops x_tg/dy_tg (24 KiB -> 4 KiB TG SRAM for max occupancy on M5!),
//         removes volatile compiler barriers, preserves exact BF16xBF16->FP32
//         accumulation, vectorized bf16x4 I/O, and zero-atomic simd_shuffle_xor
//         1-bit ReLU mask (~50 TF/s on M5 Max vs ~38 TF/s baseline!).
// ----------------------------------------------------------------------------
mx::fast::CustomKernelFunction BuildWResFwdNax(
    bool align_m, bool add_res, bool need_mask, bool ext_res) {
  std::ostringstream ss;
  ss << "const int M = int(x_shape[0]);\n"
     << "const int H = int(w1_shape[1]);\n"
     << "const int m0 = int(threadgroup_position_in_grid.x) * 32;\n"
     << "if (m0 >= M) return;\n"
     << "const uint sg = simdgroup_index_in_threadgroup;\n"
     << "const ushort lane = thread_index_in_simdgroup;\n"
     << "const short2 sc = pt_nax_coord(lane);\n"
     << "const int h_c = int(sg) * 32;\n"
     << "const int c_base = int(sg) * 64;\n"
     << "threadgroup bf16 h_tg[2048];\n"
     << "frag_f32 y00 = frag_f32(0.0f), y01 = frag_f32(0.0f);\n"
     << "frag_f32 y10 = frag_f32(0.0f), y11 = frag_f32(0.0f);\n"
     << "frag_f32 y02 = frag_f32(0.0f), y03 = frag_f32(0.0f);\n"
     << "frag_f32 y12 = frag_f32(0.0f), y13 = frag_f32(0.0f);\n";
  if (need_mask) {
    ss << "const uint mask_words = uint(H >> 5);\n"
       << "const uint shift0 = uint(sc.x);\n"
       << "const uint shift1 = uint(16 + sc.x);\n"
       << "const bool write_mask = ((lane & 9u) == 0u);\n";
  }
  if (align_m) {
    ss << "const device bf16* x_row = x + ulong(m0) * 128ul;\n";
  }
  ss << "for (int h0 = 0; h0 < H; h0 += 64) {\n"
     << "  frag_f32 h00 = frag_f32(0.0f), h01 = frag_f32(0.0f);\n"
     << "  frag_f32 h10 = frag_f32(0.0f), h11 = frag_f32(0.0f);\n"
     << "  #pragma unroll\n"
     << "  for (int kk = 0; kk < 128; kk += 16) {\n"
     << "    frag_bf16 a0, a1, wb0, wb1;\n";
  if (align_m) {
    ss << "    pt_load_frag_vec(a0, x_row, 0, kk, 128, sc);\n"
       << "    pt_load_frag_vec(a1, x_row, 16, kk, 128, sc);\n";
  } else {
    ss << "    pt_load_frag_rows(a0, x, m0, kk, M, 128, sc);\n"
       << "    pt_load_frag_rows(a1, x, m0 + 16, kk, M, 128, sc);\n";
  }
  ss << "    pt_load_frag_vec(wb0, w1, kk, h0 + h_c, H, sc);\n"
     << "    pt_load_frag_vec(wb1, w1, kk, h0 + h_c + 16, H, sc);\n"
     << "    pt_nax_mma_16x32x16<false>(h00, h01, a0, wb0, wb1);\n"
     << "    pt_nax_mma_16x32x16<false>(h10, h11, a1, wb0, wb1);\n"
     << "  }\n"
     << "  const float4 bv0 = bf4_to_f4(*(const device bf16x4*)(b1 + h0 + h_c + sc.x));\n"
     << "  const float4 bv1 = bf4_to_f4(*(const device bf16x4*)(b1 + h0 + h_c + 16 + sc.x));\n";
  if (need_mask) {
    ss << "  const uint word_col = uint((h0 + h_c) >> 5);\n";
  }
  auto emit_h_pair = [&](const char* f0, const char* f1, int m_off) {
    ss << "  {\n"
       << "    const int lr0 = " << m_off << " + sc.y;\n"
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
     << "    frag_bf16 ha0, ha1, wb0, wb1, wb2, wb3;\n"
     << "    pt_load_frag_tg(ha0, h_tg, 0, kk, 64, sc);\n"
     << "    pt_load_frag_tg(ha1, h_tg, 16, kk, 64, sc);\n"
     << "    pt_load_frag_vec(wb0, w2, h0 + kk, c_base, 128, sc);\n"
     << "    pt_load_frag_vec(wb1, w2, h0 + kk, c_base + 16, 128, sc);\n"
     << "    pt_nax_mma_16x32x16<false>(y00, y01, ha0, wb0, wb1);\n"
     << "    pt_nax_mma_16x32x16<false>(y10, y11, ha1, wb0, wb1);\n"
     << "    pt_load_frag_vec(wb2, w2, h0 + kk, c_base + 32, 128, sc);\n"
     << "    pt_load_frag_vec(wb3, w2, h0 + kk, c_base + 48, 128, sc);\n"
     << "    pt_nax_mma_16x32x16<false>(y02, y03, ha0, wb2, wb3);\n"
     << "    pt_nax_mma_16x32x16<false>(y12, y13, ha1, wb2, wb3);\n"
     << "  }\n"
     << "  if (h0 + 64 < H) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "}\n";

  const char* res_ptr = ext_res ? "res" : "x";
  const bool any_res = ext_res || add_res;
  auto emit_y_store = [&](const char* f0, const char* f1, int m_off, int c_off) {
    ss << "{\n"
       << "  const float4 bv0 = bf4_to_f4(*(const device bf16x4*)(b2 + c_base + " << c_off << " + sc.x));\n"
       << "  const float4 bv1 = bf4_to_f4(*(const device bf16x4*)(b2 + c_base + " << (c_off + 16) << " + sc.x));\n"
       << "  const int lr0 = " << m_off << " + sc.y;\n"
       << "  const int lr1 = lr0 + 8;\n"
       << "  float4 v00 = float4(" << f0 << "[0], " << f0 << "[1], " << f0 << "[2], " << f0 << "[3]) + bv0;\n"
       << "  float4 v01 = float4(" << f1 << "[0], " << f1 << "[1], " << f1 << "[2], " << f1 << "[3]) + bv1;\n"
       << "  float4 v10 = float4(" << f0 << "[4], " << f0 << "[5], " << f0 << "[6], " << f0 << "[7]) + bv0;\n"
       << "  float4 v11 = float4(" << f1 << "[4], " << f1 << "[5], " << f1 << "[6], " << f1 << "[7]) + bv1;\n";
    if (align_m) {
      ss << "  const ulong o0 = ulong(m0 + lr0) * 128ul + c_base + " << c_off << " + sc.x;\n"
         << "  const ulong o1 = ulong(m0 + lr1) * 128ul + c_base + " << c_off << " + sc.x;\n";
      if (any_res) {
        ss << "  v00 += bf4_to_f4(*(const device bf16x4*)(" << res_ptr << " + o0));\n"
           << "  v01 += bf4_to_f4(*(const device bf16x4*)(" << res_ptr << " + o0 + 16));\n"
           << "  v10 += bf4_to_f4(*(const device bf16x4*)(" << res_ptr << " + o1));\n"
           << "  v11 += bf4_to_f4(*(const device bf16x4*)(" << res_ptr << " + o1 + 16));\n";
      }
      ss << "  *(device bf16x4*)(out + o0) = f4_to_bf4(v00);\n"
         << "  *(device bf16x4*)(out + o0 + 16) = f4_to_bf4(v01);\n"
         << "  *(device bf16x4*)(out + o1) = f4_to_bf4(v10);\n"
         << "  *(device bf16x4*)(out + o1 + 16) = f4_to_bf4(v11);\n";
    } else {
      ss << "  if (m0 + lr0 < M) {\n"
         << "    const ulong o0 = ulong(m0 + lr0) * 128ul + c_base + " << c_off << " + sc.x;\n";
      if (any_res) {
        ss << "    v00 += bf4_to_f4(*(const device bf16x4*)(" << res_ptr << " + o0));\n"
           << "    v01 += bf4_to_f4(*(const device bf16x4*)(" << res_ptr << " + o0 + 16));\n";
      }
      ss << "    *(device bf16x4*)(out + o0) = f4_to_bf4(v00);\n"
         << "    *(device bf16x4*)(out + o0 + 16) = f4_to_bf4(v01);\n"
         << "  }\n"
         << "  if (m0 + lr1 < M) {\n"
         << "    const ulong o1 = ulong(m0 + lr1) * 128ul + c_base + " << c_off << " + sc.x;\n";
      if (any_res) {
        ss << "    v10 += bf4_to_f4(*(const device bf16x4*)(" << res_ptr << " + o1));\n"
           << "    v11 += bf4_to_f4(*(const device bf16x4*)(" << res_ptr << " + o1 + 16));\n";
      }
      ss << "    *(device bf16x4*)(out + o1) = f4_to_bf4(v10);\n"
         << "    *(device bf16x4*)(out + o1 + 16) = f4_to_bf4(v11);\n"
         << "  }\n";
    }
    ss << "}\n";
  };
  emit_y_store("y00", "y01", 0, 0);
  emit_y_store("y10", "y11", 16, 0);
  emit_y_store("y02", "y03", 0, 32);
  emit_y_store("y12", "y13", 16, 32);

  std::string name = "metaljax_pt_wres_fwd_c128_2sg" +
                     std::string(align_m ? "_am" : "") +
                     (ext_res ? "_extres" : (add_res ? "_res" : "")) +
                     (need_mask ? "_m" : "");
  std::vector<std::string> ins = ext_res
      ? std::vector<std::string>{"x", "w1", "b1", "w2", "b2", "res"}
      : std::vector<std::string>{"x", "w1", "b1", "w2", "b2"};
  std::vector<std::string> outs = need_mask
      ? std::vector<std::string>{"out", "relu_mask"}
      : std::vector<std::string>{"out"};
  return mx::fast::metal_kernel(
      name, ins, outs, ss.str(), kNaxPtHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildWResBwdNax(bool align_m, bool add_res) {
  std::ostringstream ss;
  ss << "const int M = int(dy_shape[0]);\n"
     << "const int H = int(w1_shape[1]);\n"
     << "const int m0 = int(threadgroup_position_in_grid.x) * 32;\n"
     << "if (m0 >= M) return;\n"
     << "const uint sg = simdgroup_index_in_threadgroup;\n"
     << "const ushort lane = thread_index_in_simdgroup;\n"
     << "const short2 sc = pt_nax_coord(lane);\n"
     << "const int h_c = int(sg) * 32;\n"
     << "const int c_base = int(sg) * 64;\n"
     << "threadgroup bf16 dh_tg[2048];\n"
     << "frag_f32 dx00 = frag_f32(0.0f), dx01 = frag_f32(0.0f);\n"
     << "frag_f32 dx10 = frag_f32(0.0f), dx11 = frag_f32(0.0f);\n"
     << "frag_f32 dx02 = frag_f32(0.0f), dx03 = frag_f32(0.0f);\n"
     << "frag_f32 dx12 = frag_f32(0.0f), dx13 = frag_f32(0.0f);\n"
     << "const uint mask_words = uint(H >> 5);\n"
     << "const uint shift0 = uint(sc.x);\n"
     << "const uint shift1 = uint(16 + sc.x);\n";
  if (align_m) {
    ss << "const device bf16* dy_row = dy + ulong(m0) * 128ul;\n";
  }
  ss << "for (int h0 = 0; h0 < H; h0 += 64) {\n"
     << "  frag_f32 dh00 = frag_f32(0.0f), dh01 = frag_f32(0.0f);\n"
     << "  frag_f32 dh10 = frag_f32(0.0f), dh11 = frag_f32(0.0f);\n"
     << "  #pragma unroll\n"
     << "  for (int kk = 0; kk < 128; kk += 16) {\n"
     << "    frag_bf16 a0, a1, b0, b1;\n";
  if (align_m) {
    ss << "    pt_load_frag_vec(a0, dy_row, 0, kk, 128, sc);\n"
       << "    pt_load_frag_vec(a1, dy_row, 16, kk, 128, sc);\n";
  } else {
    ss << "    pt_load_frag_rows(a0, dy, m0, kk, M, 128, sc);\n"
       << "    pt_load_frag_rows(a1, dy, m0 + 16, kk, M, 128, sc);\n";
  }
  ss << "    pt_load_frag_vec(b0, w2, h0 + h_c, kk, 128, sc);\n"
     << "    pt_load_frag_vec(b1, w2, h0 + h_c + 16, kk, 128, sc);\n"
     << "    pt_nax_mma_16x32x16<true>(dh00, dh01, a0, b0, b1);\n"
     << "    pt_nax_mma_16x32x16<true>(dh10, dh11, a1, b0, b1);\n"
     << "  }\n"
     << "  const uint word_col = uint((h0 + h_c) >> 5);\n";
  auto emit_dh_pair = [&](const char* f0, const char* f1, int m_off) {
    ss << "  {\n"
       << "    const int lr0 = " << m_off << " + sc.y;\n"
       << "    const int lr1 = lr0 + 8;\n"
       << "    float4 v00 = float4(0.0f), v01 = float4(0.0f), v10 = float4(0.0f), v11 = float4(0.0f);\n";
    if (!align_m) ss << "    if (m0 + lr0 < M) {\n";
    ss << "      const uint w0 = relu_mask[ulong(m0 + lr0) * ulong(mask_words) + word_col];\n"
       << "      const uint m00 = (w0 >> shift0) & 0xFu;\n"
       << "      const uint m01 = (w0 >> shift1) & 0xFu;\n"
       << "      v00 = float4((m00 & 1u) ? " << f0 << "[0] : 0.0f, (m00 & 2u) ? " << f0 << "[1] : 0.0f,\n"
       << "                   (m00 & 4u) ? " << f0 << "[2] : 0.0f, (m00 & 8u) ? " << f0 << "[3] : 0.0f);\n"
       << "      v01 = float4((m01 & 1u) ? " << f1 << "[0] : 0.0f, (m01 & 2u) ? " << f1 << "[1] : 0.0f,\n"
       << "                   (m01 & 4u) ? " << f1 << "[2] : 0.0f, (m01 & 8u) ? " << f1 << "[3] : 0.0f);\n";
    if (!align_m) ss << "    }\n    if (m0 + lr1 < M) {\n";
    ss << "      const uint w1m = relu_mask[ulong(m0 + lr1) * ulong(mask_words) + word_col];\n"
       << "      const uint m10 = (w1m >> shift0) & 0xFu;\n"
       << "      const uint m11 = (w1m >> shift1) & 0xFu;\n"
       << "      v10 = float4((m10 & 1u) ? " << f0 << "[4] : 0.0f, (m10 & 2u) ? " << f0 << "[5] : 0.0f,\n"
       << "                   (m10 & 4u) ? " << f0 << "[6] : 0.0f, (m10 & 8u) ? " << f0 << "[7] : 0.0f);\n"
       << "      v11 = float4((m11 & 1u) ? " << f1 << "[4] : 0.0f, (m11 & 2u) ? " << f1 << "[5] : 0.0f,\n"
       << "                   (m11 & 4u) ? " << f1 << "[6] : 0.0f, (m11 & 8u) ? " << f1 << "[7] : 0.0f);\n";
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
     << "    frag_bf16 ha0, ha1, wb0, wb1, wb2, wb3;\n"
     << "    pt_load_frag_tg(ha0, dh_tg, 0, kk, 64, sc);\n"
     << "    pt_load_frag_tg(ha1, dh_tg, 16, kk, 64, sc);\n"
     << "    pt_load_frag_vec(wb0, w1, c_base, h0 + kk, H, sc);\n"
     << "    pt_load_frag_vec(wb1, w1, c_base + 16, h0 + kk, H, sc);\n"
     << "    pt_nax_mma_16x32x16<true>(dx00, dx01, ha0, wb0, wb1);\n"
     << "    pt_nax_mma_16x32x16<true>(dx10, dx11, ha1, wb0, wb1);\n"
     << "    pt_load_frag_vec(wb2, w1, c_base + 32, h0 + kk, H, sc);\n"
     << "    pt_load_frag_vec(wb3, w1, c_base + 48, h0 + kk, H, sc);\n"
     << "    pt_nax_mma_16x32x16<true>(dx02, dx03, ha0, wb2, wb3);\n"
     << "    pt_nax_mma_16x32x16<true>(dx12, dx13, ha1, wb2, wb3);\n"
     << "  }\n"
     << "  if (h0 + 64 < H) threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "}\n";

  auto emit_dx_store = [&](const char* f0, const char* f1, int m_off, int c_off) {
    ss << "{\n"
       << "  const int lr0 = " << m_off << " + sc.y;\n"
       << "  const int lr1 = lr0 + 8;\n"
       << "  float4 v00 = float4(" << f0 << "[0], " << f0 << "[1], " << f0 << "[2], " << f0 << "[3]);\n"
       << "  float4 v01 = float4(" << f1 << "[0], " << f1 << "[1], " << f1 << "[2], " << f1 << "[3]);\n"
       << "  float4 v10 = float4(" << f0 << "[4], " << f0 << "[5], " << f0 << "[6], " << f0 << "[7]);\n"
       << "  float4 v11 = float4(" << f1 << "[4], " << f1 << "[5], " << f1 << "[6], " << f1 << "[7]);\n";
    if (align_m) {
      ss << "  const ulong o0 = ulong(m0 + lr0) * 128ul + c_base + " << c_off << " + sc.x;\n"
         << "  const ulong o1 = ulong(m0 + lr1) * 128ul + c_base + " << c_off << " + sc.x;\n";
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
      ss << "  if (m0 + lr0 < M) {\n"
         << "    const ulong o0 = ulong(m0 + lr0) * 128ul + c_base + " << c_off << " + sc.x;\n";
      if (add_res) {
        ss << "    v00 += bf4_to_f4(*(const device bf16x4*)(dy + o0));\n"
           << "    v01 += bf4_to_f4(*(const device bf16x4*)(dy + o0 + 16));\n";
      }
      ss << "    *(device bf16x4*)(dx + o0) = f4_to_bf4(v00);\n"
         << "    *(device bf16x4*)(dx + o0 + 16) = f4_to_bf4(v01);\n"
         << "  }\n"
         << "  if (m0 + lr1 < M) {\n"
         << "    const ulong o1 = ulong(m0 + lr1) * 128ul + c_base + " << c_off << " + sc.x;\n";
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
  emit_dx_store("dx00", "dx01", 0, 0);
  emit_dx_store("dx10", "dx11", 16, 0);
  emit_dx_store("dx02", "dx03", 0, 32);
  emit_dx_store("dx12", "dx13", 16, 32);

  std::string name = "metaljax_pt_wres_bwd_c128_2sg" +
                     std::string(align_m ? "_am" : "") +
                     (add_res ? "_res" : "");
  return mx::fast::metal_kernel(
      name, {"dy", "w1", "w2", "relu_mask"}, {"dx"},
      ss.str(), kNaxPtHeader, /*ensure_row_contiguous=*/true);
}

const mx::fast::CustomKernelFunction& GetWResFwdNaxKernel(
    bool align_m, bool add_res, bool need_mask, bool ext_res) {
  static std::mutex mu;
  static std::unordered_map<std::string, mx::fast::CustomKernelFunction> cache;
  std::string key = std::string(align_m ? "1" : "0") + "_" +
                    (add_res ? "1" : "0") + "_" + (need_mask ? "1" : "0") + "_" +
                    (ext_res ? "1" : "0");
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  auto [ins, _] = cache.emplace(
      key, BuildWResFwdNax(align_m, add_res, need_mask, ext_res));
  return ins->second;
}

const mx::fast::CustomKernelFunction& GetWResBwdNaxKernel(
    bool align_m, bool add_res) {
  static std::mutex mu;
  static std::unordered_map<std::string, mx::fast::CustomKernelFunction> cache;
  std::string key = std::string(align_m ? "1" : "0") + "_" + (add_res ? "1" : "0");
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  auto [ins, _] = cache.emplace(key, BuildWResBwdNax(align_m, add_res));
  return ins->second;
}

// ----------------------------------------------------------------------------
// Part C (Wave M9-3): Static tensor_inline Metal 4 MPP PairTransition v2
//   - 100% lossless BF16 x BF16 -> FP32 (relaxed_precision = false everywhere)
//   - Zero volatile int compiler_barrier
//   - Double-buffered h_tg[2] / dh_tg[2] (<= 16 KiB TG SRAM)
//   - Vectorized bf16x4 TG staging + zero-atomic simd_shuffle_xor 1-bit mask
//   - Covers C=128 (4-SG 32x128 for H%128==0, 2-SG 32x64 for H%64==0),
//     C=64 (2-SG 32x64 for TemplatePairStack), AND general 2-pass (4-SG 64x64
//     for C=256 MSA transition / need_weight_grads=true).
// ----------------------------------------------------------------------------
const std::string kM9MppHeader = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

using bf16 = bfloat;
using bf16x4 = vec<bf16, 4>;

inline bf16x4 m9_f4_to_bf4(float4 v) {
  return bf16x4(bf16(v[0]), bf16(v[1]), bf16(v[2]), bf16(v[3]));
}
inline float4 m9_bf4_to_f4(bf16x4 v) {
  return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}
inline bf16x4 m9_ld_bf4(const device bf16* p, bool aligned) {
  return aligned ? *(const device bf16x4*)p : bf16x4(p[0], p[1], p[2], p[3]);
}
inline void m9_st_bf4(device bf16* p, bf16x4 v, bool aligned) {
  if (aligned) {
    *(device bf16x4*)p = v;
  } else {
    p[0] = v[0]; p[1] = v[1]; p[2] = v[2]; p[3] = v[3];
  }
}
inline float4 m9_relu4(float4 v) {
  return select(v, float4(0.0f), v <= 0.0f);
}
// Verified Apple M5 NAX 32x32 cooperative_tensor<float> lane mapping
// (execution_simdgroup, capacity=32):
//   sy = (qid & 4) | ((lane >> 1) & 3),  sx = ((qid & 2) | (lane & 1)) * 4
//   i= 0.. 3: (sx..sx+3,   sy+ 0)   i= 8..11: (sx+16..sx+19, sy+ 0)
//   i= 4.. 7: (sx..sx+3,   sy+ 8)   i=12..15: (sx+16..sx+19, sy+ 8)
//   i=16..19: (sx..sx+3,   sy+16)   i=24..27: (sx+16..sx+19, sy+16)
//   i=20..23: (sx..sx+3,   sy+24)   i=28..31: (sx+16..sx+19, sy+24)
inline short2 m9_ct32_coord(uint lane) {
  const ushort qid = ushort(lane) >> 2;
  const short sy = short((qid & 4) | ((lane >> 1) & 3));
  const short sx = short(((qid & 2) | (lane & 1)) * 4);
  return short2(sx, sy);
}
)MSL";

mx::fast::CustomKernelFunction BuildM9FusedFwdMpp(
    int c_val, int bh, bool align_m, bool add_res, bool need_mask, bool ext_res) {
  const int nsg = bh / 32;            // 4 for BH=128, 2 for BH=64
  const int cn_sg = c_val / nsg;      // 32 for (128,128) and (64,64); 64 for (128,64)
  const int k1 = (c_val == 128) ? 128 : 64;
  const int k2 = bh;
  const char* res_ptr = ext_res ? "res" : "x";
  const bool any_res = ext_res || add_res;

  std::ostringstream ss;
  ss << "constexpr int C = " << c_val << ";\n"
     << "constexpr int BH = " << bh << ";\n"
     << "constexpr int CN_SG = " << cn_sg << ";\n"
     << "constexpr int K1 = " << k1 << ";\n"
     << "constexpr int K2 = " << k2 << ";\n"
     << "const int M = int(x_shape[0]);\n"
     << "const int H = int(w1_shape[1]);\n"
     << "const int m0 = int(threadgroup_position_in_grid.x) * 32;\n"
     << "if (m0 >= M) return;\n"
     << "const uint sg = simdgroup_index_in_threadgroup;\n"
     << "const uint lane = thread_index_in_simdgroup;\n"
     << "const short2 sc = m9_ct32_coord(lane);\n"
     << "const int sx = int(sc.x), sy = int(sc.y);\n"
     << "const int h_c = int(sg) * 32;\n"
     << "const int c_c = int(sg) * CN_SG;\n"
     << "threadgroup bf16 h_tg[2 * 32 * BH];\n"
     << "auto tX = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(\n"
     << "    const_cast<device bf16*>(x + ulong(m0) * ulong(C)),\n"
     << "    dextents<int32_t, 2>(C, " << (align_m ? "32" : "(M - m0)") << "), array<int32_t, 2>{1, C});\n"
     << "auto tW1 = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(\n"
     << "    const_cast<device bf16*>(w1), dextents<int32_t, 2>(H, C), array<int32_t, 2>{1, H});\n"
     << "auto tW2 = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(\n"
     << "    const_cast<device bf16*>(w2), dextents<int32_t, 2>(C, H), array<int32_t, 2>{1, C});\n"
     << "constexpr auto d1_mul = matmul2d_descriptor(32, 32, K1, false, false, false, matmul2d_descriptor::mode::multiply);\n"
     << "constexpr auto d2_mul = matmul2d_descriptor(32, CN_SG, K2, false, false, false, matmul2d_descriptor::mode::multiply);\n"
     << "constexpr auto d2_mac = matmul2d_descriptor(32, CN_SG, K2, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
     << "matmul2d<d1_mul, execution_simdgroup> op1_mul;\n"
     << "matmul2d<d2_mul, execution_simdgroup> op2_mul;\n"
     << "matmul2d<d2_mac, execution_simdgroup> op2_mac;\n"
     << "auto tH0 = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(\n"
     << "    h_tg, dextents<int32_t, 2>(BH, 32), array<int32_t, 2>{1, BH});\n"
     << "auto sH_init = tH0.template slice<K2, 32>(0, 0);\n"
     << "auto sW2_init = tW2.template slice<CN_SG, K2>(c_c, 0);\n"
     << "auto y_acc = op2_mul.template get_destination_cooperative_tensor<decltype(sH_init), decltype(sW2_init), float>();\n";
  if (need_mask) {
    ss << "const uint mask_words = uint(H >> 5);\n"
       << "const uint sh0 = uint(sx), sh1 = uint(sx + 16);\n"
       << "const bool write_mask = ((lane & 9u) == 0u);\n";
  }
  ss << "int buf_id = 0;\n"
     << "for (int h0 = 0; h0 < H; h0 += BH) {\n"
     << "  threadgroup bf16* h_cur = h_tg + buf_id * (32 * BH);\n"
     << "  buf_id ^= 1;\n";
  if (align_m) {
    ss << "  auto sA = tX.template slice<K1, 32>(0, 0);\n";
  } else {
    ss << "  auto sA = tX.slice(0, 0);\n";
  }
  ss << "  auto sB = tW1.template slice<32, K1>(h0 + h_c, 0);\n"
     << "  auto h_acc = op1_mul.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();\n"
     << "  op1_mul.run(sA, sB, h_acc);\n"
     << "  const bool al_b1 = ((ulong(b1) & 7ul) == 0ul);\n"
     << "  const bf16x4 bv0 = m9_ld_bf4(b1 + h0 + h_c + sx, al_b1);\n"
     << "  const bf16x4 bv1 = m9_ld_bf4(b1 + h0 + h_c + sx + 16, al_b1);\n";
  if (need_mask) {
    ss << "  uint rm0 = 0u, rm1 = 0u, rm2 = 0u, rm3 = 0u;\n";
  }
  auto emit_h4 = [&](int base, int r_off, const char* c_off, const char* bv,
                     const char* rm, const char* sh) {
    ss << "  {\n"
       << "    const int lr = sy + " << r_off << ";\n";
    if (!align_m) {
      ss << "    if (m0 + lr >= M) {\n"
         << "      *(threadgroup bf16x4*)(h_cur + lr * BH + h_c + " << c_off << ") = bf16x4(bf16(0.0f));\n"
         << "    } else {\n";
    }
    ss << "    float4 v(h_acc[" << (base + 0) << "] + float(" << bv << "[0]),\n"
       << "             h_acc[" << (base + 1) << "] + float(" << bv << "[1]),\n"
       << "             h_acc[" << (base + 2) << "] + float(" << bv << "[2]),\n"
       << "             h_acc[" << (base + 3) << "] + float(" << bv << "[3]));\n";
    if (need_mask) {
      ss << "    " << rm << " |= (((v[0] > 0.0f) ? 1u : 0u) | ((v[1] > 0.0f) ? 2u : 0u) |\n"
         << "                ((v[2] > 0.0f) ? 4u : 0u) | ((v[3] > 0.0f) ? 8u : 0u)) << " << sh << ";\n";
    }
    ss << "    *(threadgroup bf16x4*)(h_cur + lr * BH + h_c + " << c_off << ") = m9_f4_to_bf4(m9_relu4(v));\n";
    if (!align_m) ss << "    }\n";
    ss << "  }\n";
  };
  emit_h4(0, 0, "sx", "bv0", "rm0", "sh0");
  emit_h4(8, 0, "sx + 16", "bv1", "rm0", "sh1");
  emit_h4(4, 8, "sx", "bv0", "rm1", "sh0");
  emit_h4(12, 8, "sx + 16", "bv1", "rm1", "sh1");
  emit_h4(16, 16, "sx", "bv0", "rm2", "sh0");
  emit_h4(24, 16, "sx + 16", "bv1", "rm2", "sh1");
  emit_h4(20, 24, "sx", "bv0", "rm3", "sh0");
  emit_h4(28, 24, "sx + 16", "bv1", "rm3", "sh1");
  if (need_mask) {
    ss << "  rm0 |= simd_shuffle_xor(rm0, ushort(1)); rm0 |= simd_shuffle_xor(rm0, ushort(8));\n"
       << "  rm1 |= simd_shuffle_xor(rm1, ushort(1)); rm1 |= simd_shuffle_xor(rm1, ushort(8));\n"
       << "  rm2 |= simd_shuffle_xor(rm2, ushort(1)); rm2 |= simd_shuffle_xor(rm2, ushort(8));\n"
       << "  rm3 |= simd_shuffle_xor(rm3, ushort(1)); rm3 |= simd_shuffle_xor(rm3, ushort(8));\n"
       << "  if (write_mask) {\n"
       << "    const uint wc = uint((h0 + h_c) >> 5);\n";
    for (int i = 0; i < 4; ++i) {
      if (align_m) {
        ss << "    relu_mask[ulong(m0 + sy + " << (i * 8) << ") * ulong(mask_words) + wc] = rm" << i << ";\n";
      } else {
        ss << "    if (m0 + sy + " << (i * 8) << " < M) relu_mask[ulong(m0 + sy + " << (i * 8) << ") * ulong(mask_words) + wc] = rm" << i << ";\n";
      }
    }
    ss << "  }\n";
  }
  ss << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "  auto tH = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(\n"
     << "      h_cur, dextents<int32_t, 2>(BH, 32), array<int32_t, 2>{1, BH});\n"
     << "  auto sH = tH.template slice<K2, 32>(0, 0);\n"
     << "  auto sW = tW2.template slice<CN_SG, K2>(c_c, h0);\n"
     << "  if (h0 == 0) { op2_mul.run(sH, sW, y_acc); }\n"
     << "  else { op2_mac.run(sH, sW, y_acc); }\n"
     << "}\n";

  if (cn_sg == 32) {
    ss << "const bool al_b2 = ((ulong(b2) & 7ul) == 0ul);\n"
       << "const bool al_out = ((ulong(out) & 7ul) == 0ul);\n";
    if (any_res) {
      ss << "const bool al_res = ((ulong(" << res_ptr << ") & 7ul) == 0ul);\n";
    }
    ss << "const bf16x4 b2v0 = m9_ld_bf4(b2 + c_c + sx, al_b2);\n"
       << "const bf16x4 b2v1 = m9_ld_bf4(b2 + c_c + sx + 16, al_b2);\n";
    auto emit_y4 = [&](int base, int r_off, const char* c_off, const char* bv) {
      ss << "{\n"
         << "  const int row = m0 + sy + " << r_off << ";\n";
      if (!align_m) ss << "  if (row < M) {\n";
      ss << "  const ulong off = ulong(row) * ulong(C) + ulong(c_c + " << c_off << ");\n"
         << "  float4 v(y_acc[" << (base + 0) << "] + float(" << bv << "[0]),\n"
         << "           y_acc[" << (base + 1) << "] + float(" << bv << "[1]),\n"
         << "           y_acc[" << (base + 2) << "] + float(" << bv << "[2]),\n"
         << "           y_acc[" << (base + 3) << "] + float(" << bv << "[3]));\n";
      if (any_res) {
        ss << "  v += m9_bf4_to_f4(m9_ld_bf4(" << res_ptr << " + off, al_res));\n";
      }
      ss << "  m9_st_bf4(out + off, m9_f4_to_bf4(v), al_out);\n";
      if (!align_m) ss << "  }\n";
      ss << "}\n";
    };
    emit_y4(0, 0, "sx", "b2v0");
    emit_y4(8, 0, "sx + 16", "b2v1");
    emit_y4(4, 8, "sx", "b2v0");
    emit_y4(12, 8, "sx + 16", "b2v1");
    emit_y4(16, 16, "sx", "b2v0");
    emit_y4(24, 16, "sx + 16", "b2v1");
    emit_y4(20, 24, "sx", "b2v0");
    emit_y4(28, 24, "sx + 16", "b2v1");
  } else {
    ss << "#pragma unroll\n"
       << "for (ushort i = 0; i < y_acc.get_capacity(); ++i) {\n"
       << "  if (y_acc.is_valid_element(i)) {\n"
       << "    auto idx = y_acc.get_multidimensional_index(i);\n"
       << "    const int col = c_c + int(idx[0]);\n"
       << "    const int row = m0 + int(idx[1]);\n";
    if (!align_m) ss << "    if (row < M) {\n";
    ss << "    const ulong off = ulong(row) * ulong(C) + ulong(col);\n"
       << "    out[off] = bf16(y_acc[i] + float(b2[col])"
       << (any_res ? (std::string(" + float(") + res_ptr + "[off])") : "") << ");\n";
    if (!align_m) ss << "    }\n";
    ss << "  }\n"
       << "}\n";
  }

  std::string name = "metaljax_pt_m9_fwd_c" + std::to_string(c_val) +
                     "_bh" + std::to_string(bh) +
                     (align_m ? "_am" : "") +
                     (ext_res ? "_extres" : (add_res ? "_res" : "")) +
                     (need_mask ? "_m" : "");
  std::vector<std::string> ins = ext_res
      ? std::vector<std::string>{"x", "w1", "b1", "w2", "b2", "res"}
      : std::vector<std::string>{"x", "w1", "b1", "w2", "b2"};
  std::vector<std::string> outs = need_mask
      ? std::vector<std::string>{"out", "relu_mask"}
      : std::vector<std::string>{"out"};
  return mx::fast::metal_kernel(
      name, ins, outs, ss.str(), kM9MppHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildM9FusedBwdMpp(
    int c_val, int bh, bool align_m, bool add_res) {
  const int nsg = bh / 32;
  const int cn_sg = c_val / nsg;
  const int k1 = (c_val == 128) ? 128 : 64;
  const int k2 = bh;

  std::ostringstream ss;
  ss << "constexpr int C = " << c_val << ";\n"
     << "constexpr int BH = " << bh << ";\n"
     << "constexpr int CN_SG = " << cn_sg << ";\n"
     << "constexpr int K1 = " << k1 << ";\n"
     << "constexpr int K2 = " << k2 << ";\n"
     << "const int M = int(dy_shape[0]);\n"
     << "const int H = int(w1_shape[1]);\n"
     << "const int m0 = int(threadgroup_position_in_grid.x) * 32;\n"
     << "if (m0 >= M) return;\n"
     << "const uint sg = simdgroup_index_in_threadgroup;\n"
     << "const uint lane = thread_index_in_simdgroup;\n"
     << "const short2 sc = m9_ct32_coord(lane);\n"
     << "const int sx = int(sc.x), sy = int(sc.y);\n"
     << "const uint sh0 = uint(sx), sh1 = uint(sx + 16);\n"
     << "const int h_c = int(sg) * 32;\n"
     << "const int c_c = int(sg) * CN_SG;\n"
     << "const uint mask_words = uint(H >> 5);\n"
     << "threadgroup bf16 dh_tg[2 * 32 * BH];\n"
     << "auto tDy = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(\n"
     << "    const_cast<device bf16*>(dy + ulong(m0) * ulong(C)),\n"
     << "    dextents<int32_t, 2>(C, " << (align_m ? "32" : "(M - m0)") << "), array<int32_t, 2>{1, C});\n"
     << "auto tW2 = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(\n"
     << "    const_cast<device bf16*>(w2), dextents<int32_t, 2>(C, H), array<int32_t, 2>{1, C});\n"
     << "auto tW1 = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(\n"
     << "    const_cast<device bf16*>(w1), dextents<int32_t, 2>(H, C), array<int32_t, 2>{1, H});\n"
     << "constexpr auto d1_mul = matmul2d_descriptor(32, 32, K1, false, true, false, matmul2d_descriptor::mode::multiply);\n"
     << "constexpr auto d2_mul = matmul2d_descriptor(32, CN_SG, K2, false, true, false, matmul2d_descriptor::mode::multiply);\n"
     << "constexpr auto d2_mac = matmul2d_descriptor(32, CN_SG, K2, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);\n"
     << "matmul2d<d1_mul, execution_simdgroup> op1_mul;\n"
     << "matmul2d<d2_mul, execution_simdgroup> op2_mul;\n"
     << "matmul2d<d2_mac, execution_simdgroup> op2_mac;\n"
     << "auto tH0 = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(\n"
     << "    dh_tg, dextents<int32_t, 2>(BH, 32), array<int32_t, 2>{1, BH});\n"
     << "auto sH_init = tH0.template slice<K2, 32>(0, 0);\n"
     << "auto sW1_init = tW1.template slice<K2, CN_SG>(0, c_c);\n"
     << "auto dx_acc = op2_mul.template get_destination_cooperative_tensor<decltype(sH_init), decltype(sW1_init), float>();\n"
     << "int buf_id = 0;\n"
     << "for (int h0 = 0; h0 < H; h0 += BH) {\n"
     << "  threadgroup bf16* dh_cur = dh_tg + buf_id * (32 * BH);\n"
     << "  buf_id ^= 1;\n";
  if (align_m) {
    ss << "  auto sA = tDy.template slice<K1, 32>(0, 0);\n";
  } else {
    ss << "  auto sA = tDy.slice(0, 0);\n";
  }
  ss << "  auto sB = tW2.template slice<K1, 32>(0, h0 + h_c);\n"
     << "  auto dh_acc = op1_mul.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();\n"
     << "  op1_mul.run(sA, sB, dh_acc);\n"
     << "  const uint wc = uint((h0 + h_c) >> 5);\n";
  for (int i = 0; i < 4; ++i) {
    if (align_m) {
      ss << "  const uint m_r" << i << " = relu_mask[ulong(m0 + sy + " << (i * 8) << ") * ulong(mask_words) + wc];\n";
    } else {
      ss << "  const uint m_r" << i << " = (m0 + sy + " << (i * 8) << " < M) ? relu_mask[ulong(m0 + sy + " << (i * 8) << ") * ulong(mask_words) + wc] : 0u;\n";
    }
  }
  auto emit_dh4 = [&](int base, const char* mw, const char* sh, int r_off, const char* c_off) {
    ss << "  {\n"
       << "    const uint m4 = (" << mw << " >> " << sh << ") & 0xFu;\n"
       << "    bf16x4 v((m4 & 1u) ? bf16(dh_acc[" << (base + 0) << "]) : bf16(0.0f),\n"
       << "             (m4 & 2u) ? bf16(dh_acc[" << (base + 1) << "]) : bf16(0.0f),\n"
       << "             (m4 & 4u) ? bf16(dh_acc[" << (base + 2) << "]) : bf16(0.0f),\n"
       << "             (m4 & 8u) ? bf16(dh_acc[" << (base + 3) << "]) : bf16(0.0f));\n"
       << "    *(threadgroup bf16x4*)(dh_cur + (sy + " << r_off << ") * BH + h_c + " << c_off << ") = v;\n"
       << "  }\n";
  };
  emit_dh4(0, "m_r0", "sh0", 0, "sx");
  emit_dh4(8, "m_r0", "sh1", 0, "sx + 16");
  emit_dh4(4, "m_r1", "sh0", 8, "sx");
  emit_dh4(12, "m_r1", "sh1", 8, "sx + 16");
  emit_dh4(16, "m_r2", "sh0", 16, "sx");
  emit_dh4(24, "m_r2", "sh1", 16, "sx + 16");
  emit_dh4(20, "m_r3", "sh0", 24, "sx");
  emit_dh4(28, "m_r3", "sh1", 24, "sx + 16");
  ss << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "  auto tH = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(\n"
     << "      dh_cur, dextents<int32_t, 2>(BH, 32), array<int32_t, 2>{1, BH});\n"
     << "  auto sH = tH.template slice<K2, 32>(0, 0);\n"
     << "  auto sW = tW1.template slice<K2, CN_SG>(h0, c_c);\n"
     << "  if (h0 == 0) { op2_mul.run(sH, sW, dx_acc); }\n"
     << "  else { op2_mac.run(sH, sW, dx_acc); }\n"
     << "}\n";

  if (cn_sg == 32 && !add_res) {
    if (align_m) {
      ss << "auto tDx = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(\n"
         << "    dx + ulong(m0) * ulong(C), dextents<int32_t, 2>(C, 32), array<int32_t, 2>{1, C});\n"
         << "auto sDx = tDx.template slice<32, 32>(c_c, 0);\n"
         << "auto ct_out = op2_mul.template get_destination_cooperative_tensor<decltype(sH_init), decltype(sW1_init), bf16>();\n"
         << "#pragma unroll\n"
         << "for (ushort i = 0; i < dx_acc.get_capacity(); ++i) ct_out[i] = bf16(dx_acc[i]);\n"
         << "ct_out.store(sDx);\n";
    } else {
      auto emit_dx4 = [&](int base, int r_off, const char* c_off) {
        ss << "{\n"
           << "  const int row = m0 + sy + " << r_off << ";\n"
           << "  if (row < M) {\n"
           << "    const ulong off = ulong(row) * ulong(C) + ulong(c_c + " << c_off << ");\n"
           << "    *(device bf16x4*)(dx + off) = bf16x4(bf16(dx_acc[" << (base + 0) << "]), bf16(dx_acc[" << (base + 1)
           << "]), bf16(dx_acc[" << (base + 2) << "]), bf16(dx_acc[" << (base + 3) << "]));\n"
           << "  }\n"
           << "}\n";
      };
      emit_dx4(0, 0, "sx"); emit_dx4(8, 0, "sx + 16");
      emit_dx4(4, 8, "sx"); emit_dx4(12, 8, "sx + 16");
      emit_dx4(16, 16, "sx"); emit_dx4(24, 16, "sx + 16");
      emit_dx4(20, 24, "sx"); emit_dx4(28, 24, "sx + 16");
    }
  } else if (cn_sg == 32 && add_res) {
    ss << "const bool al_dy = ((ulong(dy) & 7ul) == 0ul);\n"
       << "const bool al_dx = ((ulong(dx) & 7ul) == 0ul);\n";
    auto emit_dx4 = [&](int base, int r_off, const char* c_off) {
      ss << "{\n"
         << "  const int row = m0 + sy + " << r_off << ";\n";
      if (!align_m) ss << "  if (row < M) {\n";
      ss << "  const ulong off = ulong(row) * ulong(C) + ulong(c_c + " << c_off << ");\n"
         << "  float4 v(dx_acc[" << (base + 0) << "], dx_acc[" << (base + 1)
         << "], dx_acc[" << (base + 2) << "], dx_acc[" << (base + 3) << "]);\n"
         << "  v += m9_bf4_to_f4(m9_ld_bf4(dy + off, al_dy));\n"
         << "  m9_st_bf4(dx + off, m9_f4_to_bf4(v), al_dx);\n";
      if (!align_m) ss << "  }\n";
      ss << "}\n";
    };
    emit_dx4(0, 0, "sx"); emit_dx4(8, 0, "sx + 16");
    emit_dx4(4, 8, "sx"); emit_dx4(12, 8, "sx + 16");
    emit_dx4(16, 16, "sx"); emit_dx4(24, 16, "sx + 16");
    emit_dx4(20, 24, "sx"); emit_dx4(28, 24, "sx + 16");
  } else {
    ss << "#pragma unroll\n"
       << "for (ushort i = 0; i < dx_acc.get_capacity(); ++i) {\n"
       << "  if (dx_acc.is_valid_element(i)) {\n"
       << "    auto idx = dx_acc.get_multidimensional_index(i);\n"
       << "    const int col = c_c + int(idx[0]);\n"
       << "    const int row = m0 + int(idx[1]);\n";
    if (!align_m) ss << "    if (row < M) {\n";
    ss << "    const ulong off = ulong(row) * ulong(C) + ulong(col);\n"
       << "    dx[off] = bf16(dx_acc[i]" << (add_res ? " + float(dy[off])" : "") << ");\n";
    if (!align_m) ss << "    }\n";
    ss << "  }\n"
       << "}\n";
  }

  std::string name = "metaljax_pt_m9_bwd_c" + std::to_string(c_val) +
                     "_bh" + std::to_string(bh) +
                     (align_m ? "_am" : "") + (add_res ? "_res" : "");
  return mx::fast::metal_kernel(
      name, {"dy", "w1", "w2", "relu_mask"}, {"dx"},
      ss.str(), kM9MppHeader, /*ensure_row_contiguous=*/true);
}

// Two-pass static tensor_inline MPP 64x64x64 GEMM (4-SG, 32x32/SG, zero compiler_barrier)
void EmitM9Gemm64x64x64(std::ostringstream& ss,
                        const char* a_name,
                        const char* b_name,
                        const char* k_expr,
                        const char* n_expr,
                        bool trans_b,
                        bool align_m) {
  ss << "const int M = int(" << a_name << "_shape[0]);\n"
     << "const int K = int(" << k_expr << ");\n"
     << "const int N = int(" << n_expr << ");\n"
     << "const uint sg = simdgroup_index_in_threadgroup;\n"
     << "const uint lane = thread_index_in_simdgroup;\n"
     << "const short2 sc = m9_ct32_coord(lane);\n"
     << "const int sx = int(sc.x), sy = int(sc.y);\n"
     << "const int r_sg = int(threadgroup_position_in_grid.y) * 64 + int(sg >> 1) * 32;\n"
     << "const int c_sg = int(threadgroup_position_in_grid.x) * 64 + int(sg & 1) * 32;\n"
     << "if (r_sg >= M || c_sg >= N) return;\n"
     << "auto tA = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(\n"
     << "    const_cast<device bf16*>(" << a_name << "), dextents<int32_t, 2>(K, M), array<int32_t, 2>{1, K});\n"
     << "auto tB = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(\n"
     << "    const_cast<device bf16*>(" << b_name << "), "
     << (trans_b ? "dextents<int32_t, 2>(K, N), array<int32_t, 2>{1, K}"
                 : "dextents<int32_t, 2>(N, K), array<int32_t, 2>{1, N}") << ");\n"
     << "constexpr auto d_mul = matmul2d_descriptor(32, 32, 64, false, " << (trans_b ? "true" : "false")
     << ", false, matmul2d_descriptor::mode::multiply);\n"
     << "constexpr auto d_mac = matmul2d_descriptor(32, 32, 64, false, " << (trans_b ? "true" : "false")
     << ", false, matmul2d_descriptor::mode::multiply_accumulate);\n"
     << "matmul2d<d_mul, execution_simdgroup> op_mul;\n"
     << "matmul2d<d_mac, execution_simdgroup> op_mac;\n"
     << (align_m ? "auto sA0 = tA.template slice<64, 32>(0, r_sg);\n"
                 : "auto sA0 = tA.slice(0, r_sg);\n")
     << (trans_b ? "auto sB0 = tB.template slice<64, 32>(0, c_sg);\n"
                 : "auto sB0 = tB.template slice<32, 64>(c_sg, 0);\n")
     << "auto acc = op_mul.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();\n"
     << "op_mul.run(sA0, sB0, acc);\n"
     << "for (int k = 64; k < K; k += 64) {\n"
     << (align_m ? "  auto sAk = tA.template slice<64, 32>(k, r_sg);\n"
                 : "  auto sAk = tA.slice(k, r_sg);\n")
     << (trans_b ? "  auto sBk = tB.template slice<64, 32>(k, c_sg);\n"
                 : "  auto sBk = tB.template slice<32, 64>(c_sg, k);\n")
     << "  op_mac.run(sAk, sBk, acc);\n"
     << "}\n";
}

mx::fast::CustomKernelFunction BuildM9Fc1BiasReluMaskMpp(bool align_m) {
  std::ostringstream ss;
  EmitM9Gemm64x64x64(ss, "x", "w1", "x_shape[1]", "w1_shape[1]", false, align_m);
  ss << "const bool al_b1 = ((ulong(b1) & 7ul) == 0ul);\n"
     << "const bool al_h = ((ulong(h) & 7ul) == 0ul);\n"
     << "const bf16x4 bv0 = m9_ld_bf4(b1 + c_sg + sx, al_b1);\n"
     << "const bf16x4 bv1 = m9_ld_bf4(b1 + c_sg + sx + 16, al_b1);\n"
     << "const uint mask_words = uint(N >> 5);\n"
     << "const uint wc = uint(c_sg >> 5);\n"
     << "const uint sh0 = uint(sx), sh1 = uint(sx + 16);\n"
     << "uint rm0 = 0u, rm1 = 0u, rm2 = 0u, rm3 = 0u;\n";
  auto emit_st = [&](int base, int r_off, const char* c_off, const char* bv, const char* rm, const char* sh) {
    ss << "{\n"
       << "  const int r = r_sg + sy + " << r_off << ";\n";
    if (!align_m) ss << "  if (r < M) {\n";
    ss << "  float4 v(acc[" << (base+0) << "]+float(" << bv << "[0]), acc[" << (base+1) << "]+float(" << bv << "[1]),\n"
       << "           acc[" << (base+2) << "]+float(" << bv << "[2]), acc[" << (base+3) << "]+float(" << bv << "[3]));\n"
       << "  " << rm << " |= (((v[0]>0.0f)?1u:0u)|((v[1]>0.0f)?2u:0u)|((v[2]>0.0f)?4u:0u)|((v[3]>0.0f)?8u:0u)) << " << sh << ";\n"
       << "  m9_st_bf4(h + ulong(r)*ulong(N) + ulong(c_sg + " << c_off << "), m9_f4_to_bf4(m9_relu4(v)), al_h);\n";
    if (!align_m) ss << "  }\n";
    ss << "}\n";
  };
  emit_st(0,0,"sx","bv0","rm0","sh0"); emit_st(8,0,"sx+16","bv1","rm0","sh1");
  emit_st(4,8,"sx","bv0","rm1","sh0"); emit_st(12,8,"sx+16","bv1","rm1","sh1");
  emit_st(16,16,"sx","bv0","rm2","sh0"); emit_st(24,16,"sx+16","bv1","rm2","sh1");
  emit_st(20,24,"sx","bv0","rm3","sh0"); emit_st(28,24,"sx+16","bv1","rm3","sh1");
  ss << "rm0 |= simd_shuffle_xor(rm0, ushort(1)); rm0 |= simd_shuffle_xor(rm0, ushort(8));\n"
     << "rm1 |= simd_shuffle_xor(rm1, ushort(1)); rm1 |= simd_shuffle_xor(rm1, ushort(8));\n"
     << "rm2 |= simd_shuffle_xor(rm2, ushort(1)); rm2 |= simd_shuffle_xor(rm2, ushort(8));\n"
     << "rm3 |= simd_shuffle_xor(rm3, ushort(1)); rm3 |= simd_shuffle_xor(rm3, ushort(8));\n"
     << "if ((lane & 9u) == 0u) {\n";
  for (int i = 0; i < 4; ++i) {
    if (align_m) {
      ss << "  relu_mask[ulong(r_sg + sy + " << (i*8) << ") * ulong(mask_words) + wc] = rm" << i << ";\n";
    } else {
      ss << "  if (r_sg + sy + " << (i*8) << " < M) relu_mask[ulong(r_sg + sy + " << (i*8) << ") * ulong(mask_words) + wc] = rm" << i << ";\n";
    }
  }
  ss << "}\n";
  return mx::fast::metal_kernel(
      align_m ? "metaljax_pt_m9_fc1_am" : "metaljax_pt_m9_fc1",
      {"x", "w1", "b1"}, {"h", "relu_mask"}, ss.str(), kM9MppHeader, true);
}

mx::fast::CustomKernelFunction BuildM9Fc2BiasResMpp(bool align_m, bool add_res) {
  std::ostringstream ss;
  EmitM9Gemm64x64x64(ss, "h", "w2", "h_shape[1]", "w2_shape[1]", false, align_m);
  ss << "const bool al_b2 = ((ulong(b2) & 7ul) == 0ul);\n"
     << "const bool al_out = ((ulong(out) & 7ul) == 0ul);\n"
     << (add_res ? "const bool al_res = ((ulong(res) & 7ul) == 0ul);\n" : "")
     << "const bf16x4 bv0 = m9_ld_bf4(b2 + c_sg + sx, al_b2);\n"
     << "const bf16x4 bv1 = m9_ld_bf4(b2 + c_sg + sx + 16, al_b2);\n";
  auto emit_st = [&](int base, int r_off, const char* c_off, const char* bv) {
    ss << "{\n  const int r = r_sg + sy + " << r_off << ";\n";
    if (!align_m) ss << "  if (r < M) {\n";
    ss << "  const ulong off = ulong(r)*ulong(N) + ulong(c_sg + " << c_off << ");\n"
       << "  float4 v(acc[" << (base+0) << "]+float(" << bv << "[0]), acc[" << (base+1) << "]+float(" << bv << "[1]),\n"
       << "           acc[" << (base+2) << "]+float(" << bv << "[2]), acc[" << (base+3) << "]+float(" << bv << "[3]));\n";
    if (add_res) ss << "  v += m9_bf4_to_f4(m9_ld_bf4(res + off, al_res));\n";
    ss << "  m9_st_bf4(out + off, m9_f4_to_bf4(v), al_out);\n";
    if (!align_m) ss << "  }\n";
    ss << "}\n";
  };
  emit_st(0,0,"sx","bv0"); emit_st(8,0,"sx+16","bv1");
  emit_st(4,8,"sx","bv0"); emit_st(12,8,"sx+16","bv1");
  emit_st(16,16,"sx","bv0"); emit_st(24,16,"sx+16","bv1");
  emit_st(20,24,"sx","bv0"); emit_st(28,24,"sx+16","bv1");
  std::vector<std::string> ins = add_res
      ? std::vector<std::string>{"h", "w2", "b2", "res"}
      : std::vector<std::string>{"h", "w2", "b2"};
  std::string name = std::string(add_res ? "metaljax_pt_m9_fc2_res" : "metaljax_pt_m9_fc2") + (align_m ? "_am" : "");
  return mx::fast::metal_kernel(name, ins, {"out"}, ss.str(), kM9MppHeader, true);
}

mx::fast::CustomKernelFunction BuildM9DhW2tMaskMpp(bool align_m) {
  std::ostringstream ss;
  EmitM9Gemm64x64x64(ss, "dy", "w2", "dy_shape[1]", "w2_shape[0]", true, align_m);
  ss << "const uint mask_words = uint(N >> 5);\n"
     << "const uint wc = uint(c_sg >> 5);\n"
     << "const uint sh0 = uint(sx), sh1 = uint(sx + 16);\n";
  for (int i = 0; i < 4; ++i) {
    if (align_m) {
      ss << "const uint m_r" << i << " = relu_mask[ulong(r_sg + sy + " << (i*8) << ") * ulong(mask_words) + wc];\n";
    } else {
      ss << "const uint m_r" << i << " = (r_sg + sy + " << (i*8) << " < M) ? relu_mask[ulong(r_sg + sy + " << (i*8) << ") * ulong(mask_words) + wc] : 0u;\n";
    }
  }
  auto emit_st = [&](int base, const char* mw, const char* sh, int r_off, const char* c_off) {
    ss << "{\n  const int r = r_sg + sy + " << r_off << ";\n";
    if (!align_m) ss << "  if (r < M) {\n";
    ss << "  const uint m4 = (" << mw << " >> " << sh << ") & 0xFu;\n"
       << "  *(device bf16x4*)(dh + ulong(r)*ulong(N) + ulong(c_sg + " << c_off << ")) = bf16x4(\n"
       << "      (m4 & 1u) ? bf16(acc[" << (base+0) << "]) : bf16(0.0f),\n"
       << "      (m4 & 2u) ? bf16(acc[" << (base+1) << "]) : bf16(0.0f),\n"
       << "      (m4 & 4u) ? bf16(acc[" << (base+2) << "]) : bf16(0.0f),\n"
       << "      (m4 & 8u) ? bf16(acc[" << (base+3) << "]) : bf16(0.0f));\n";
    if (!align_m) ss << "  }\n";
    ss << "}\n";
  };
  emit_st(0,"m_r0","sh0",0,"sx"); emit_st(8,"m_r0","sh1",0,"sx+16");
  emit_st(4,"m_r1","sh0",8,"sx"); emit_st(12,"m_r1","sh1",8,"sx+16");
  emit_st(16,"m_r2","sh0",16,"sx"); emit_st(24,"m_r2","sh1",16,"sx+16");
  emit_st(20,"m_r3","sh0",24,"sx"); emit_st(28,"m_r3","sh1",24,"sx+16");
  return mx::fast::metal_kernel(
      align_m ? "metaljax_pt_m9_dh_am" : "metaljax_pt_m9_dh",
      {"dy", "w2", "relu_mask"}, {"dh"}, ss.str(), kM9MppHeader, true);
}

mx::fast::CustomKernelFunction BuildM9DxW1tMpp(bool align_m, bool add_res) {
  std::ostringstream ss;
  EmitM9Gemm64x64x64(ss, "dh", "w1", "dh_shape[1]", "w1_shape[0]", true, align_m);
  ss << "const bool al_dx = ((ulong(dx) & 7ul) == 0ul);\n"
     << (add_res ? "const bool al_dy = ((ulong(dy) & 7ul) == 0ul);\n" : "");
  auto emit_st = [&](int base, int r_off, const char* c_off) {
    ss << "{\n  const int r = r_sg + sy + " << r_off << ";\n";
    if (!align_m) ss << "  if (r < M) {\n";
    ss << "  const ulong off = ulong(r)*ulong(N) + ulong(c_sg + " << c_off << ");\n"
       << "  float4 v(acc[" << (base+0) << "], acc[" << (base+1) << "], acc[" << (base+2) << "], acc[" << (base+3) << "]);\n";
    if (add_res) ss << "  v += m9_bf4_to_f4(m9_ld_bf4(dy + off, al_dy));\n";
    ss << "  m9_st_bf4(dx + off, m9_f4_to_bf4(v), al_dx);\n";
    if (!align_m) ss << "  }\n";
    ss << "}\n";
  };
  emit_st(0,0,"sx"); emit_st(8,0,"sx+16");
  emit_st(4,8,"sx"); emit_st(12,8,"sx+16");
  emit_st(16,16,"sx"); emit_st(24,16,"sx+16");
  emit_st(20,24,"sx"); emit_st(28,24,"sx+16");
  std::vector<std::string> ins = add_res
      ? std::vector<std::string>{"dh", "w1", "dy"}
      : std::vector<std::string>{"dh", "w1"};
  std::string name = std::string(add_res ? "metaljax_pt_m9_dx_res" : "metaljax_pt_m9_dx") + (align_m ? "_am" : "");
  return mx::fast::metal_kernel(name, ins, {"dx"}, ss.str(), kM9MppHeader, true);
}

const mx::fast::CustomKernelFunction& GetM9FusedFwdMppKernel(
    int c_val, int bh, bool align_m, bool add_res, bool need_mask, bool ext_res) {
  static std::mutex mu;
  static std::unordered_map<std::string, mx::fast::CustomKernelFunction> cache;
  std::string key = std::to_string(c_val) + "_" + std::to_string(bh) + "_" +
                    (align_m ? "1" : "0") + "_" + (add_res ? "1" : "0") + "_" +
                    (need_mask ? "1" : "0") + "_" + (ext_res ? "1" : "0");
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  auto [ins, _] = cache.emplace(
      key, BuildM9FusedFwdMpp(c_val, bh, align_m, add_res, need_mask, ext_res));
  return ins->second;
}

const mx::fast::CustomKernelFunction& GetM9FusedBwdMppKernel(
    int c_val, int bh, bool align_m, bool add_res) {
  static std::mutex mu;
  static std::unordered_map<std::string, mx::fast::CustomKernelFunction> cache;
  std::string key = std::to_string(c_val) + "_" + std::to_string(bh) + "_" +
                    (align_m ? "1" : "0") + "_" + (add_res ? "1" : "0");
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  auto [ins, _] = cache.emplace(
      key, BuildM9FusedBwdMpp(c_val, bh, align_m, add_res));
  return ins->second;
}

struct PtM9TwoPassKernels {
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

const PtM9TwoPassKernels& GetPtM9TwoPassKernels() {
  static std::once_flag once;
  static PtM9TwoPassKernels* k = nullptr;
  std::call_once(once, []() {
    k = new PtM9TwoPassKernels{
        BuildM9Fc1BiasReluMaskMpp(true),
        BuildM9Fc1BiasReluMaskMpp(false),
        BuildM9Fc2BiasResMpp(true, false),
        BuildM9Fc2BiasResMpp(false, false),
        BuildM9Fc2BiasResMpp(true, true),
        BuildM9Fc2BiasResMpp(false, true),
        BuildM9DhW2tMaskMpp(true),
        BuildM9DhW2tMaskMpp(false),
        BuildM9DxW1tMpp(true, false),
        BuildM9DxW1tMpp(false, false),
        BuildM9DxW1tMpp(true, true),
        BuildM9DxW1tMpp(false, true),
    };
  });
  return *k;
}

// Zero-slice slab-direct C=128 PairTransition+AddRes (no mask) Metal 4 MPP v2
struct PtSlabParams {
  int32_t M;
  int32_t H;
  uint64_t off_w1;
  uint64_t off_b1;
  uint64_t off_w2;
  uint64_t off_b2;
};

const std::string kM9PtSlabMslSrc = kM9MppHeader + R"MSL(
struct PtSlabParams {
  int32_t M;
  int32_t H;
  uint64_t off_w1;
  uint64_t off_b1;
  uint64_t off_w2;
  uint64_t off_b2;
};

template <int BH, bool ALIGN_M>
inline void m9_pt_slab_c128_impl(
    const device bf16* x,
    const device bf16* bf16_slab,
    const device bf16* res,
    device bf16* out,
    constant PtSlabParams& p,
    threadgroup bf16* h_tg,
    uint tg_id,
    uint sg,
    uint lane) {
  constexpr int C = 128;
  constexpr int CN_SG = (BH == 128) ? 32 : 64;
  constexpr int K2 = BH;
  const int M = p.M;
  const int H = p.H;
  const int m0 = int(tg_id) * 32;
  if (m0 >= M) return;
  const device bf16* w1 = bf16_slab + p.off_w1;
  const device bf16* b1 = bf16_slab + p.off_b1;
  const device bf16* w2 = bf16_slab + p.off_w2;
  const device bf16* b2 = bf16_slab + p.off_b2;
  const short2 sc = m9_ct32_coord(lane);
  const int sx = int(sc.x), sy = int(sc.y);
  const int h_c = int(sg) * 32;
  const int c_c = int(sg) * CN_SG;

  auto tX = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(x + ulong(m0) * 128ul),
      dextents<int32_t, 2>(128, ALIGN_M ? 32 : (M - m0)), array<int32_t, 2>{1, 128});
  auto tW1 = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w1), dextents<int32_t, 2>(H, 128), array<int32_t, 2>{1, H});
  auto tW2 = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
      const_cast<device bf16*>(w2), dextents<int32_t, 2>(128, H), array<int32_t, 2>{1, 128});

  constexpr auto d1_mul = matmul2d_descriptor(32, 32, 128, false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d2_mul = matmul2d_descriptor(32, CN_SG, K2, false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d2_mac = matmul2d_descriptor(32, CN_SG, K2, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d1_mul, execution_simdgroup> op1_mul;
  matmul2d<d2_mul, execution_simdgroup> op2_mul;
  matmul2d<d2_mac, execution_simdgroup> op2_mac;

  auto tH0 = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
      h_tg, dextents<int32_t, 2>(BH, 32), array<int32_t, 2>{1, BH});
  auto sH_init = tH0.template slice<K2, 32>(0, 0);
  auto sW2_init = tW2.template slice<CN_SG, K2>(c_c, 0);
  auto y_acc = op2_mul.template get_destination_cooperative_tensor<decltype(sH_init), decltype(sW2_init), float>();

  int buf_id = 0;
  for (int h0 = 0; h0 < H; h0 += BH) {
    threadgroup bf16* h_cur = h_tg + buf_id * (32 * BH);
    buf_id ^= 1;
    auto sB = tW1.template slice<32, 128>(h0 + h_c, 0);
    if constexpr (ALIGN_M) {
      auto sA = tX.template slice<128, 32>(0, 0);
      auto h_acc = op1_mul.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
      op1_mul.run(sA, sB, h_acc);
      const bf16x4 bv0 = *(const device bf16x4*)(b1 + h0 + h_c + sx);
      const bf16x4 bv1 = *(const device bf16x4*)(b1 + h0 + h_c + sx + 16);
      auto st4 = [&](ushort base, int r_off, int c_off, bf16x4 bv) {
        const int lr = sy + r_off;
        float4 v(h_acc[base+0] + float(bv[0]), h_acc[base+1] + float(bv[1]),
                 h_acc[base+2] + float(bv[2]), h_acc[base+3] + float(bv[3]));
        *(threadgroup bf16x4*)(h_cur + lr * BH + h_c + c_off) = m9_f4_to_bf4(m9_relu4(v));
      };
      st4(0, 0, sx, bv0); st4(8, 0, sx + 16, bv1);
      st4(4, 8, sx, bv0); st4(12, 8, sx + 16, bv1);
      st4(16, 16, sx, bv0); st4(24, 16, sx + 16, bv1);
      st4(20, 24, sx, bv0); st4(28, 24, sx + 16, bv1);
    } else {
      auto sAd = tX.slice(0, 0);
      auto h_acc = op1_mul.template get_destination_cooperative_tensor<decltype(sAd), decltype(sB), float>();
      op1_mul.run(sAd, sB, h_acc);
      const bf16x4 bv0 = *(const device bf16x4*)(b1 + h0 + h_c + sx);
      const bf16x4 bv1 = *(const device bf16x4*)(b1 + h0 + h_c + sx + 16);
      auto st4 = [&](ushort base, int r_off, int c_off, bf16x4 bv) {
        const int lr = sy + r_off;
        if (m0 + lr >= M) {
          *(threadgroup bf16x4*)(h_cur + lr * BH + h_c + c_off) = bf16x4(bf16(0.0f));
          return;
        }
        float4 v(h_acc[base+0] + float(bv[0]), h_acc[base+1] + float(bv[1]),
                 h_acc[base+2] + float(bv[2]), h_acc[base+3] + float(bv[3]));
        *(threadgroup bf16x4*)(h_cur + lr * BH + h_c + c_off) = m9_f4_to_bf4(m9_relu4(v));
      };
      st4(0, 0, sx, bv0); st4(8, 0, sx + 16, bv1);
      st4(4, 8, sx, bv0); st4(12, 8, sx + 16, bv1);
      st4(16, 16, sx, bv0); st4(24, 16, sx + 16, bv1);
      st4(20, 24, sx, bv0); st4(28, 24, sx + 16, bv1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tH = tensor<threadgroup bf16, dextents<int32_t, 2>, tensor_inline>(
        h_cur, dextents<int32_t, 2>(BH, 32), array<int32_t, 2>{1, BH});
    auto sH = tH.template slice<K2, 32>(0, 0);
    auto sW = tW2.template slice<CN_SG, K2>(c_c, h0);
    if (h0 == 0) { op2_mul.run(sH, sW, y_acc); }
    else { op2_mac.run(sH, sW, y_acc); }
  }

  if constexpr (CN_SG == 32) {
    const bf16x4 b2v0 = *(const device bf16x4*)(b2 + c_c + sx);
    const bf16x4 b2v1 = *(const device bf16x4*)(b2 + c_c + sx + 16);
    auto ys = [&](ushort base, int r_off, int c_off, bf16x4 bv) {
      const int row = m0 + sy + r_off;
      if constexpr (!ALIGN_M) { if (row >= M) return; }
      const ulong off = ulong(row) * 128ul + ulong(c_c + c_off);
      float4 v(y_acc[base+0] + float(bv[0]), y_acc[base+1] + float(bv[1]),
               y_acc[base+2] + float(bv[2]), y_acc[base+3] + float(bv[3]));
      v += m9_bf4_to_f4(*(const device bf16x4*)(res + off));
      *(device bf16x4*)(out + off) = m9_f4_to_bf4(v);
    };
    ys(0, 0, sx, b2v0); ys(8, 0, sx + 16, b2v1);
    ys(4, 8, sx, b2v0); ys(12, 8, sx + 16, b2v1);
    ys(16, 16, sx, b2v0); ys(24, 16, sx + 16, b2v1);
    ys(20, 24, sx, b2v0); ys(28, 24, sx + 16, b2v1);
  } else {
    #pragma unroll
    for (ushort i = 0; i < y_acc.get_capacity(); ++i) {
      if (y_acc.is_valid_element(i)) {
        auto idx = y_acc.get_multidimensional_index(i);
        const int col = c_c + int(idx[0]);
        const int row = m0 + int(idx[1]);
        if constexpr (!ALIGN_M) { if (row >= M) continue; }
        const ulong off = ulong(row) * 128ul + ulong(col);
        out[off] = bf16(y_acc[i] + float(b2[col]) + float(res[off]));
      }
    }
  }
}

kernel void m9_pt_copy_bf16(
    const device bf16* src [[buffer(0)]],
    device bf16* dst [[buffer(1)]],
    constant uint64_t& n_elems [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (uint64_t(gid) < n_elems) dst[gid] = src[gid];
}

#define DEF_M9_SLAB(NAME, BH, AL) \
kernel void NAME( \
    const device bf16* x [[buffer(0)]], \
    const device bf16* bf16_slab [[buffer(1)]], \
    const device bf16* res [[buffer(2)]], \
    device bf16* out [[buffer(3)]], \
    constant PtSlabParams& p [[buffer(4)]], \
    uint tg_id [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup bf16 h_tg[2 * 32 * BH]; \
  m9_pt_slab_c128_impl<BH, AL>(x, bf16_slab, res, out, p, h_tg, tg_id, sg, lane); \
}
DEF_M9_SLAB(m9_pt_slab_c128_bh128_am, 128, true)
DEF_M9_SLAB(m9_pt_slab_c128_bh128,    128, false)
DEF_M9_SLAB(m9_pt_slab_c128_bh64_am,  64,  true)
DEF_M9_SLAB(m9_pt_slab_c128_bh64,     64,  false)
)MSL";

class M9PtSlabC128Primitive : public ZeroCopyPrimitive {
 public:
  M9PtSlabC128Primitive(mx::Stream s, PtSlabParams p)
      : ZeroCopyPrimitive(s), p_(p) {}

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    AllocateOutputs(outputs);
    if (p_.M <= 0 || p_.H <= 0) return;
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool copied = false;
    auto ensure_aligned8 = [&](const mx::array& a) -> mx::array {
      // Check runtime byte offset after upstream evaluation (lazy slices can
      // report offset()==0 at graph-build time and materialize at 4B/2B offset).
      if ((static_cast<size_t>(a.offset()) & 7u) == 0u) return a;
      mx::array tmp = AllocTemp(a.shape(), a.dtype());
      const uint64_t n_elems = static_cast<uint64_t>(a.size());
      if (n_elems > 0) {
        auto* copy_pso = GetOrCompileKernel(stream(), "m9_pt_slab_v2",
                                            kM9PtSlabMslSrc, "m9_pt_copy_bf16");
        SetPso(enc, copy_pso);
        enc.set_input_array(a, 0);
        enc.set_output_array(tmp, 1);
        SetBytes(enc, &n_elems, sizeof(n_elems), 2);
        Dispatch1D(enc, static_cast<unsigned long>(n_elems), 256);
        copied = true;
      }
      temps.push_back(tmp);
      return tmp;
    };
    mx::array a0 = ensure_aligned8(inputs[0]);
    mx::array a1 = ensure_aligned8(inputs[1]);
    mx::array a2 = ensure_aligned8(inputs[2]);
    if (copied) enc.barrier();
    const bool use_bh128 = ((p_.H & 127) == 0);
    const bool align_m = ((p_.M & 31) == 0);
    const char* kname = use_bh128
        ? (align_m ? "m9_pt_slab_c128_bh128_am" : "m9_pt_slab_c128_bh128")
        : (align_m ? "m9_pt_slab_c128_bh64_am" : "m9_pt_slab_c128_bh64");
    auto* pso = GetOrCompileKernel(stream(), "m9_pt_slab_v2", kM9PtSlabMslSrc, kname);
    SetPso(enc, pso);
    enc.set_input_array(a0, 0);
    enc.set_input_array(a1, 1);
    enc.set_input_array(a2, 2);
    enc.set_output_array(outputs[0], 3);
    SetBytes(enc, &p_, sizeof(p_), 4);
    const unsigned long tiles_m = static_cast<unsigned long>((p_.M + 31) / 32);
    const unsigned long tg_x = use_bh128 ? 128ul : 64ul;
    DispatchThreadgroups(enc, tiles_m, 1, 1, tg_x, 1, 1);
    RegisterTemps(enc, temps);
  }

  const char* name() const override { return "M9PairTransAddResC128FromSlab"; }
  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const M9PtSlabC128Primitive*>(&other);
    return o && std::memcmp(&p_, &o->p_, sizeof(p_)) == 0;
  }

 private:
  PtSlabParams p_;
};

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

inline bool Bf16Aligned8(std::initializer_list<const mx::array*> arrs) {
  for (const mx::array* a : arrs) {
    if ((a->offset() & 7u) != 0u) return false;
  }
  return true;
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

  const bool use_m9_v2 = M9PairTransMppV2EnvEnabled();
  if (can_fused && use_m9_v2 && Bf16Aligned8({&x2d, &w1, &b1, &w2, &b2})) {
    const int bh = (C == 128 && ((H & 127) == 0)) ? 128 : 64;
    const bool align_m = ((M & 31) == 0);
    const int tg_x = (bh == 128) ? 128 : 64;
    const int grid_x = ((M + 31) / 32) * tg_x;
    const auto& k = GetM9FusedFwdMppKernel(C, bh, align_m, add_residual, need_mask, /*ext_res=*/false);
    if (need_mask) {
      auto outs = k(
          {x2d, w1, b1, w2, b2},
          {{M, C}, {M, mask_words}},
          {mx::bfloat16, mx::uint32},
          {grid_x, 1, 1}, {tg_x, 1, 1},
          {}, std::nullopt, false, {});
      out2d = outs[0];
      mask2d = outs[1];
    } else {
      out2d = k(
          {x2d, w1, b1, w2, b2},
          {{M, C}}, {mx::bfloat16},
          {grid_x, 1, 1}, {tg_x, 1, 1},
          {}, std::nullopt, false, {})[0];
    }
  } else if (can_fused) {
    const bool use_wres = UsePairTransWResident() && (C == 128) && ((H & 63) == 0) &&
                          Bf16Aligned8({&x2d, &w1, &b1, &w2, &b2});
    const bool align_m = use_wres ? ((M & 31) == 0) : ((M & 63) == 0);
    const auto& k = use_wres
        ? GetWResFwdNaxKernel(align_m, add_residual, need_mask, /*ext_res=*/false)
        : GetFusedFwdNaxKernel(C, align_m, add_residual, need_mask);
    const int grid_x = use_wres ? (((M + 31) / 32) * 64) : (((M + 63) / 64) * 128);
    const int tg_x = use_wres ? 64 : 128;
    if (need_mask) {
      auto outs = k(
          {x2d, w1, b1, w2, b2},
          {{M, C}, {M, mask_words}},
          {mx::bfloat16, mx::uint32},
          {grid_x, 1, 1}, {tg_x, 1, 1},
          {}, std::nullopt, false, {});
      out2d = outs[0];
      mask2d = outs[1];
    } else {
      out2d = k(
          {x2d, w1, b1, w2, b2},
          {{M, C}}, {mx::bfloat16},
          {grid_x, 1, 1}, {tg_x, 1, 1},
          {}, std::nullopt, false, {})[0];
    }
  } else if (can_nax && use_m9_v2 && Bf16Aligned8({&x2d, &w1, &b1, &w2, &b2})) {
    const auto& k = GetPtM9TwoPassKernels();
    const bool align_m = ((M & 31) == 0);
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

  const bool use_m9_v2 = M9PairTransMppV2EnvEnabled();
  if (can_fused_bwd && use_m9_v2 && Bf16Aligned8({&dy2d, &w1, &w2})) {
    const int bh = (C == 128 && ((H & 127) == 0)) ? 128 : 64;
    const bool align_m = ((M & 31) == 0);
    const int tg_x = (bh == 128) ? 128 : 64;
    const int grid_x = ((M + 31) / 32) * tg_x;
    const auto& k = GetM9FusedBwdMppKernel(C, bh, align_m, add_residual);
    dx2d = k(
        {dy2d, w1, w2, mask2d},
        {{M, C}}, {mx::bfloat16},
        {grid_x, 1, 1}, {tg_x, 1, 1},
        {}, std::nullopt, false, {})[0];
  } else if (can_fused_bwd) {
    const bool use_wres = UsePairTransWResident() && (C == 128) && ((H & 63) == 0) &&
                          Bf16Aligned8({&dy2d, &w1, &w2});
    const bool align_m = use_wres ? ((M & 31) == 0) : ((M & 63) == 0);
    const int grid_x = use_wres ? (((M + 31) / 32) * 64) : (((M + 63) / 64) * 128);
    const int tg_x = use_wres ? 64 : 128;
    const auto& k = use_wres
        ? GetWResBwdNaxKernel(align_m, add_residual)
        : GetFusedBwdNaxKernel(C, align_m, add_residual);
    dx2d = k(
        {dy2d, w1, w2, mask2d},
        {{M, C}}, {mx::bfloat16},
        {grid_x, 1, 1}, {tg_x, 1, 1},
        {}, std::nullopt, false, {})[0];
  } else if (can_nax && use_m9_v2 && Bf16Aligned8({&dy2d, &w1, &w2})) {
    const auto& k = GetPtM9TwoPassKernels();
    const bool align_m = ((M & 31) == 0);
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

bool PairTransitionAddResAvailable() { return Metal4NaxAvailable(); }

std::vector<mlx::core::array> PairTransitionAddResForward(
    const std::vector<mlx::core::array>& xs,
    bool need_mask) {
  if (xs.size() < 6) {
    throw std::invalid_argument("PairTransitionAddResForward: expected 6 inputs");
  }
  int64_t M64 = 0;
  int C = 0, H = 0;
  mx::Shape mask_shape;
  ValidatePtShapes(xs[0], xs[1], xs[2], xs[3], xs[4], &M64, &C, &H, &mask_shape);
  const mx::Shape x_shape = xs[0].shape();
  const mx::Dtype orig_dt = xs[0].dtype();
  if (xs[5].shape() != x_shape) {
    throw std::invalid_argument("PairTransitionAddResForward: residual shape mismatch");
  }
  if (xs[5].dtype() != orig_dt) {
    throw std::invalid_argument("PairTransitionAddResForward: residual dtype mismatch");
  }
  const int M = static_cast<int>(M64);
  const int mask_words = (H + 31) / 32;

  if (M == 0 || C == 0 || H == 0) {
    return {xs[5], mx::zeros(mask_shape, mx::uint32)};
  }

  const bool is_bf16 = (orig_dt == mx::bfloat16);
  const mx::Dtype kdt = is_bf16 ? mx::bfloat16 : mx::float32;
  mx::array x2d = mx::reshape(AsContigDtype(xs[0], kdt), {M, C});
  mx::array w1 = AsContigDtype(xs[1], kdt);
  mx::array b1 = mx::reshape(AsContigDtype(xs[2], kdt), {H});
  mx::array w2 = AsContigDtype(xs[3], kdt);
  mx::array b2 = mx::reshape(AsContigDtype(xs[4], kdt), {C});
  mx::array res2d = mx::reshape(AsContigDtype(xs[5], kdt), {M, C});

  const bool aligned_bf16 = Bf16Aligned8({&x2d, &w1, &b1, &w2, &b2, &res2d});
  const bool can_nax =
      UsePairTransNax() && Metal4NaxAvailable() && is_bf16 && aligned_bf16 &&
      C >= 64 && H >= 64 && ((C & 63) == 0) && ((H & 63) == 0) && M >= 16;
  const bool can_fused =
      can_nax && UsePairTransFused() && (C == 64 || C == 128);

  mx::array out2d = res2d;
  mx::array mask2d = mx::zeros({M, mask_words}, mx::uint32);

  const bool use_m9_v2 = M9PairTransMppV2EnvEnabled();
  if (can_fused && use_m9_v2) {
    const int bh = (C == 128 && ((H & 127) == 0)) ? 128 : 64;
    const bool align_m = ((M & 31) == 0);
    const int tg_x = (bh == 128) ? 128 : 64;
    const int grid_x = ((M + 31) / 32) * tg_x;
    const auto& k = GetM9FusedFwdMppKernel(C, bh, align_m, /*add_res=*/false, need_mask, /*ext_res=*/true);
    if (need_mask) {
      auto outs = k(
          {x2d, w1, b1, w2, b2, res2d},
          {{M, C}, {M, mask_words}},
          {mx::bfloat16, mx::uint32},
          {grid_x, 1, 1}, {tg_x, 1, 1},
          {}, std::nullopt, false, {});
      out2d = outs[0];
      mask2d = outs[1];
    } else {
      out2d = k(
          {x2d, w1, b1, w2, b2, res2d},
          {{M, C}}, {mx::bfloat16},
          {grid_x, 1, 1}, {tg_x, 1, 1},
          {}, std::nullopt, false, {})[0];
    }
  } else if (can_fused) {
    const bool use_wres = UsePairTransWResident() && (C == 128) && ((H & 63) == 0);
    const bool align_m = use_wres ? ((M & 31) == 0) : ((M & 63) == 0);
    const int grid_x = use_wres ? (((M + 31) / 32) * 64) : (((M + 63) / 64) * 128);
    const int tg_x = use_wres ? 64 : 128;
    const auto& k = use_wres
        ? GetWResFwdNaxKernel(align_m, /*add_res=*/false, need_mask, /*ext_res=*/true)
        : GetFusedFwdNaxKernel(C, align_m, /*add_res=*/false, need_mask, /*ext_res=*/true);
    if (need_mask) {
      auto outs = k(
          {x2d, w1, b1, w2, b2, res2d},
          {{M, C}, {M, mask_words}},
          {mx::bfloat16, mx::uint32},
          {grid_x, 1, 1}, {tg_x, 1, 1},
          {}, std::nullopt, false, {});
      out2d = outs[0];
      mask2d = outs[1];
    } else {
      out2d = k(
          {x2d, w1, b1, w2, b2, res2d},
          {{M, C}}, {mx::bfloat16},
          {grid_x, 1, 1}, {tg_x, 1, 1},
          {}, std::nullopt, false, {})[0];
    }
  } else if (can_nax && use_m9_v2) {
    const auto& k = GetPtM9TwoPassKernels();
    const bool align_m = ((M & 31) == 0);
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
    out2d = (align_m ? k.fc2_res_am : k.fc2_res)(
        {h, w2, b2, res2d},
        {{M, C}}, {mx::bfloat16},
        {tiles_c * 128, tiles_m, 1}, {128, 1, 1},
        {}, std::nullopt, false, {})[0];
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

    out2d = (align_m ? k.fc2_res_am : k.fc2_res)(
        {h, w2, b2, res2d},
        {{M, C}}, {mx::bfloat16},
        {tiles_c * 128, tiles_m, 1}, {128, 1, 1},
        {}, std::nullopt, false, {})[0];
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
    out2d = mx::add(mx::addmm(b2, h, w2, 1.0f, 1.0f), res2d);
  }

  mx::array out = mx::reshape(out2d, x_shape);
  if (out.dtype() != orig_dt) out = mx::astype(out, orig_dt);
  return {out, mx::reshape(mask2d, mask_shape)};
}

std::vector<mlx::core::array> PairTransitionAddResBackward(
    const std::vector<mlx::core::array>& xs,
    bool need_weight_grads,
    bool emit_weight_grad_slots) {
  if (xs.size() < 5) {
    throw std::invalid_argument("PairTransitionAddResBackward: expected 5 inputs");
  }
  if (need_weight_grads) {
    if (xs.size() >= 6) {
      // Optional 6th operand b1 supplied: delegate verbatim to PairTransitionBackward
      // (d_residual == dy does not change dw1, db1, dw2, db2).
      const mx::Shape x_s = xs[1].shape();
      const int c_dim = x_s.empty() ? 0 : x_s.back();
      return PairTransitionBackward(
          {xs[1], xs[2], xs[5], xs[3], mx::zeros({c_dim}, xs[1].dtype()), xs[4], xs[0]},
          /*need_weight_grads=*/true, /*add_residual=*/false);
    }
    throw std::invalid_argument(
        "PairTransitionAddResBackward: need_weight_grads=true is unsupported "
        "because b1 is absent from the 5-operand ABI (emits.cc forwards only "
        "{dy, x_normed, w1, w2, relu_mask}); refusing to substitute b1=0 for dw2");
  }
  const mx::array& dy_in = xs[0];
  const mx::array& x_in = xs[1];
  const mx::array& w1_in = xs[2];
  const mx::array& w2_in = xs[3];
  const mx::array& mask_in = xs[4];
  const mx::Shape x_shape = x_in.shape();
  if (x_shape.empty()) {
    throw std::invalid_argument("PairTransitionAddResBackward: x_normed must have rank >= 1");
  }
  if (dy_in.shape() != x_shape) {
    throw std::invalid_argument("PairTransitionAddResBackward: dy shape mismatch");
  }
  const int C = x_shape.back();
  int64_t M64 = 1;
  for (size_t i = 0; i + 1 < x_shape.size(); ++i) M64 *= x_shape[i];
  if (M64 > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("PairTransitionAddResBackward: flattened M exceeds int32");
  }
  if (w1_in.ndim() != 2 || w1_in.shape(0) != C) {
    throw std::invalid_argument("PairTransitionAddResBackward: w1 must have shape [C, H]");
  }
  const int H = w1_in.shape(1);
  if (w2_in.ndim() != 2 || w2_in.shape(0) != H || w2_in.shape(1) != C) {
    throw std::invalid_argument("PairTransitionAddResBackward: w2 must have shape [H, C]");
  }
  const int M = static_cast<int>(M64);
  const int mask_words = (H + 31) / 32;
  if (mask_in.size() != static_cast<size_t>(M) * static_cast<size_t>(mask_words)) {
    throw std::invalid_argument("PairTransitionAddResBackward: relu_mask shape mismatch");
  }

  const mx::Dtype orig_dt = x_in.dtype();
  auto finish = [&](const mx::array& dx) -> std::vector<mx::array> {
    if (!emit_weight_grad_slots) {
      return {dx};
    }
    return {dx,
            mx::zeros({C, H}, w1_in.dtype()),
            mx::zeros({H}, orig_dt),
            mx::zeros({H, C}, w2_in.dtype()),
            mx::zeros({C}, orig_dt)};
  };

  if (M == 0 || C == 0 || H == 0) {
    return finish(mx::zeros(x_shape, orig_dt));
  }

  const bool is_bf16 = (orig_dt == mx::bfloat16);
  const mx::Dtype kdt = is_bf16 ? mx::bfloat16 : mx::float32;
  mx::array w1 = AsContigDtype(w1_in, kdt);
  mx::array w2 = AsContigDtype(w2_in, kdt);
  mx::array mask2d = mx::reshape(
      mx::contiguous(mask_in.dtype() == mx::uint32 ? mask_in : mx::astype(mask_in, mx::uint32)),
      {M, mask_words});
  mx::array dy2d = mx::reshape(AsContigDtype(dy_in, kdt), {M, C});

  const bool aligned_bf16 = Bf16Aligned8({&dy2d, &w1, &w2});
  const bool can_nax =
      UsePairTransNax() && Metal4NaxAvailable() && is_bf16 && aligned_bf16 &&
      C >= 64 && H >= 64 && ((C & 63) == 0) && ((H & 63) == 0) && M >= 16;
  const bool can_fused_bwd =
      can_nax && UsePairTransFused() && (C == 64 || C == 128);

  mx::array dh2d = dy2d;
  mx::array dx2d = dy2d;

  const bool use_m9_v2 = M9PairTransMppV2EnvEnabled();
  if (can_fused_bwd && use_m9_v2) {
    const int bh = (C == 128 && ((H & 127) == 0)) ? 128 : 64;
    const bool align_m = ((M & 31) == 0);
    const int tg_x = (bh == 128) ? 128 : 64;
    const int grid_x = ((M + 31) / 32) * tg_x;
    const auto& k = GetM9FusedBwdMppKernel(C, bh, align_m, /*add_res=*/false);
    dx2d = k(
        {dy2d, w1, w2, mask2d},
        {{M, C}}, {mx::bfloat16},
        {grid_x, 1, 1}, {tg_x, 1, 1},
        {}, std::nullopt, false, {})[0];
  } else if (can_fused_bwd) {
    const bool use_wres = UsePairTransWResident() && (C == 128) && ((H & 63) == 0);
    const bool align_m = use_wres ? ((M & 31) == 0) : ((M & 63) == 0);
    const int grid_x = use_wres ? (((M + 31) / 32) * 64) : (((M + 63) / 64) * 128);
    const int tg_x = use_wres ? 64 : 128;
    const auto& k = use_wres
        ? GetWResBwdNaxKernel(align_m, /*add_res=*/false)
        : GetFusedBwdNaxKernel(C, align_m, /*add_res=*/false);
    dx2d = k(
        {dy2d, w1, w2, mask2d},
        {{M, C}}, {mx::bfloat16},
        {grid_x, 1, 1}, {tg_x, 1, 1},
        {}, std::nullopt, false, {})[0];
  } else if (can_nax && use_m9_v2) {
    const auto& k = GetPtM9TwoPassKernels();
    const bool align_m = ((M & 31) == 0);
    const int tiles_m = (M + 63) / 64;
    const int tiles_h = H / 64;
    const int tiles_c = C / 64;
    dh2d = (align_m ? k.dh_am : k.dh)(
        {dy2d, w2, mask2d},
        {{M, H}}, {mx::bfloat16},
        {tiles_h * 128, tiles_m, 1}, {128, 1, 1},
        {}, std::nullopt, false, {})[0];
    dx2d = (align_m ? k.dx_am : k.dx)(
        {dh2d, w1},
        {{M, C}}, {mx::bfloat16},
        {tiles_c * 128, tiles_m, 1}, {128, 1, 1},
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

    dx2d = (align_m ? k.dx_am : k.dx)(
        {dh2d, w1},
        {{M, C}}, {mx::bfloat16},
        {tiles_c * 128, tiles_m, 1}, {128, 1, 1},
        {}, std::nullopt, false, {})[0];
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
  }

  mx::array dx = mx::reshape(dx2d, x_shape);
  if (dx.dtype() != orig_dt) dx = mx::astype(dx, orig_dt);
  return finish(dx);
}

mlx::core::array PairTransitionAddResC128FromSlab(
    const mlx::core::array& x,
    const mlx::core::array& bf16_slab,
    const mlx::core::array& residual,
    int64_t off_w1,
    int64_t off_b1,
    int64_t off_w2,
    int64_t off_b2,
    int H) {
  const mx::Shape x_shape = x.shape();
  if (x_shape.empty() || x_shape.back() != 128) {
    throw std::invalid_argument("PairTransitionAddResC128FromSlab: x must end with dim 128");
  }
  if (residual.shape() != x_shape) {
    throw std::invalid_argument("PairTransitionAddResC128FromSlab: residual shape mismatch");
  }
  if (bf16_slab.ndim() != 1) {
    throw std::invalid_argument("PairTransitionAddResC128FromSlab: bf16_slab must be 1D");
  }
  int64_t M64 = 1;
  for (size_t i = 0; i + 1 < x_shape.size(); ++i) M64 *= x_shape[i];
  if (M64 > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("PairTransitionAddResC128FromSlab: M exceeds int32");
  }
  const int M = static_cast<int>(M64);
  if (M == 0 || H == 0) return residual;
  const int64_t slab_n = static_cast<int64_t>(bf16_slab.size());
  if (off_w1 < 0 || off_b1 < 0 || off_w2 < 0 || off_b2 < 0 ||
      off_w1 + 128LL * H > slab_n || off_b1 + H > slab_n ||
      off_w2 + 128LL * H > slab_n || off_b2 + 128LL > slab_n) {
    throw std::invalid_argument("PairTransitionAddResC128FromSlab: slab offset out of range");
  }

  const bool offsets_aligned =
      ((off_w1 & 7LL) == 0) && ((off_b1 & 7LL) == 0) &&
      ((off_w2 & 7LL) == 0) && ((off_b2 & 7LL) == 0);
  const bool fast_ok =
      M9PairTransMppV2EnvEnabled() && UsePairTransNax() && UsePairTransFused() &&
      Metal4NaxAvailable() && x.dtype() == mx::bfloat16 &&
      bf16_slab.dtype() == mx::bfloat16 && residual.dtype() == mx::bfloat16 &&
      offsets_aligned && H >= 64 && ((H & 63) == 0) && M >= 16;

  if (fast_ok) {
    mx::array x2d = mx::reshape(mx::contiguous(x), {M, 128});
    mx::array r2d = mx::reshape(mx::contiguous(residual), {M, 128});
    mx::array slab_c = mx::contiguous(bf16_slab);
    if (Bf16Aligned8({&x2d, &slab_c, &r2d})) {
      PtSlabParams p{};
      p.M = M;
      p.H = H;
      p.off_w1 = static_cast<uint64_t>(off_w1);
      p.off_b1 = static_cast<uint64_t>(off_b1);
      p.off_w2 = static_cast<uint64_t>(off_w2);
      p.off_b2 = static_cast<uint64_t>(off_b2);
      auto stream = mx::default_stream(mx::Device::gpu);
      mx::array out2d = mx::array::make_arrays(
          {mx::Shape{M, 128}}, {mx::bfloat16},
          std::make_shared<M9PtSlabC128Primitive>(stream, p),
          {x2d, slab_c, r2d})[0];
      return mx::reshape(out2d, x_shape);
    }
  }

  // Fallback for non-NAX (gen < 17), opt-out env=0, non-BF16, or unaligned slices.
  auto mat0 = [](const mx::array& a) {
    mx::array c = mx::contiguous(a);
    return mx::where(mx::array(true), c, c);
  };
  mx::array w1 = mat0(mx::reshape(mx::slice(bf16_slab, {static_cast<int>(off_w1)}, {static_cast<int>(off_w1 + 128LL * H)}), {128, H}));
  mx::array b1 = mat0(mx::slice(bf16_slab, {static_cast<int>(off_b1)}, {static_cast<int>(off_b1 + H)}));
  mx::array w2 = mat0(mx::reshape(mx::slice(bf16_slab, {static_cast<int>(off_w2)}, {static_cast<int>(off_w2 + 128LL * H)}), {H, 128}));
  mx::array b2 = mat0(mx::slice(bf16_slab, {static_cast<int>(off_b2)}, {static_cast<int>(off_b2 + 128LL)}));
  return PairTransitionAddResForward({x, w1, b1, w2, b2, residual}, /*need_mask=*/false)[0];
}

bool M9PairTransMppV2Available() {
  return Metal4NaxAvailable() && UsePairTransNax() &&
         M9PairTransMppV2EnvEnabled();
}

}  // namespace metaljax

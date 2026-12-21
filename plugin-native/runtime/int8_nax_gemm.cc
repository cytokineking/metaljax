// Experimental W8A8 INT8 NAX GEMM (Metal 4 MPP matmul2d: int8_t x int8_t -> int32_t).
// Strictly opt-in (METALJAX_INT8_LINEAR=0 default).
//
// SDK API verified against macOS 27.0 SDK headers:
//   MetalPerformancePrimitives.framework/Versions/A/Headers/MPPTensorOpsMatMul2d.h
//   .../__impl/MPPTensorOpsMatMul2dImpl.h
//   .../__impl/MPPTensorOpsTraits.h
// Key header constraints honored here:
//   - Element types for tensor/cooperative_tensor operands must be non-const
//     (MPP's __remove_addrspace_t does not strip const), so raw input pointers
//     from MLX fast::metal_kernel are cast to (device int8_t*).
//   - Tensor extents index_type must be int (metal::dextents<int, 2>).
//   - Metal tensor extents are innermost-first:
//       row-major A[M, K] -> dextents<int, 2>(K, M), slice(k0, m0)
//       row-major B[K, N] -> dextents<int, 2>(N, K), slice(n0, k0)   (NT=false)
//       row-major W[N, K] -> dextents<int, 2>(K, N), slice(k0, n0)   (NT=true)
//       row-major C[M, N] -> dextents<int, 2>(N, M), slice(n0, m0)
//   - cooperative_tensor destination layout is kept Apple-defined via
//     get_destination_cooperative_tensor + get_mask(i) + get_multidimensional_index(i)
//     (ids[0] = local col n, ids[1] = local row m).
//   - MLX fast::metal_kernel promotes buffers with size() < 8 to `constant`
//     address space; tiny tensors (M < 8 || N < 8 || K < 8) route to scalar /
//     MLX fallbacks without `device` pointer casts.
#include "int8_nax_gemm.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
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

constexpr int kSimdgroups = 4;
constexpr int kThreadsPerTg = kSimdgroups * 32;  // 128
// Max K before symmetric [-127, 127] dot product can exceed INT32_MAX:
// 127 * 127 * 133144 = 2,147,479,576 <= 2,147,483,647.
constexpr int kMaxSymmetricSafeK = 133144;

enum class Int8TileConfig {
  kDyn64x64,
  kDyn64x32,
  kDyn128x64,
  kK64_64x64,
  kK32_64x64,
  kK64_128x64,
};

struct TileParams {
  int bm;
  int bn;
  int bk;  // 0 means static_cast<int>(metal::dynamic_extent)
  const char* tag;
};

TileParams ParamsFor(Int8TileConfig cfg) {
  switch (cfg) {
    case Int8TileConfig::kDyn64x64:
      return {64, 64, 0, "dyn_64x64"};
    case Int8TileConfig::kDyn64x32:
      return {64, 32, 0, "dyn_64x32"};
    case Int8TileConfig::kDyn128x64:
      return {128, 64, 0, "dyn_128x64"};
    case Int8TileConfig::kK64_64x64:
      return {64, 64, 64, "k64_64x64"};
    case Int8TileConfig::kK32_64x64:
      return {64, 64, 32, "k32_64x64"};
    case Int8TileConfig::kK64_128x64:
      return {128, 64, 64, "k64_128x64"};
  }
  return {64, 64, 0, "dyn_64x64"};
}

std::string LowerEnv(const char* name) {
  const char* s = std::getenv(name);
  if (!s || s[0] == '\0') return {};
  std::string v(s);
  for (char& c : v) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return v;
}

Int8TileConfig SelectTileConfig(int M, int N, int K) {
  const std::string env = LowerEnv("METALJAX_INT8_TILE");
  auto fallback_dyn = [](Int8TileConfig cfg) {
    switch (cfg) {
      case Int8TileConfig::kK64_128x64:
        return Int8TileConfig::kDyn128x64;
      default:
        return Int8TileConfig::kDyn64x64;
    }
  };
  auto check_bk = [&](Int8TileConfig cfg) {
    const int bk = ParamsFor(cfg).bk;
    if (bk > 0 && (K % bk) != 0) return fallback_dyn(cfg);
    return cfg;
  };
  if (env == "dyn_64x64") return Int8TileConfig::kDyn64x64;
  if (env == "dyn_64x32") return Int8TileConfig::kDyn64x32;
  if (env == "dyn_128x64") return Int8TileConfig::kDyn128x64;
  if (env == "k64_64x64") return check_bk(Int8TileConfig::kK64_64x64);
  if (env == "k32_64x64") return check_bk(Int8TileConfig::kK32_64x64);
  if (env == "k64_128x64") return check_bk(Int8TileConfig::kK64_128x64);
  // Default auto heuristic: let Metal 4 MPP pick optimal internal K tiling
  // via dynamic_extent; use 64x32 for narrow outputs, 128x64 for large tiles.
  if (N < 64) return Int8TileConfig::kDyn64x32;
  if (M >= 512 && N >= 512) return Int8TileConfig::kDyn128x64;
  return Int8TileConfig::kDyn64x64;
}

mx::array AsContig(const mx::array& a) {
  return mx::contiguous(a);
}

mx::array AsContigF32(const mx::array& a) {
  return mx::contiguous(a.dtype() == mx::float32 ? a : mx::astype(a, mx::float32));
}

mx::array AsContigBf16(const mx::array& a) {
  return mx::contiguous(a.dtype() == mx::bfloat16 ? a : mx::astype(a, mx::bfloat16));
}

// ============================================================================
// MSL Headers & Kernel Generators
// ============================================================================

const std::string kQuantHeader = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

using bf16 = bfloat16_t;
using bf16x2 = vec<bf16, 2>;
using bf16x4 = vec<bf16, 4>;
using f16x2 = vec<half, 2>;
using f16x4 = vec<half, 4>;
using i8x2 = vec<int8_t, 2>;
using i8x4 = vec<int8_t, 4>;

inline float safe_inv_scale(float amax) {
  return (isfinite(amax) && amax > 0.0f) ? (127.0f / amax) : 0.0f;
}

inline float safe_scale(float amax) {
  return (isfinite(amax) && amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
}

inline int8_t quant_i8(float v, float inv_scale) {
  return int8_t(clamp(rint(v * inv_scale), -127.0f, 127.0f));
}

inline float2 load_f2(const device bf16* p) {
  bf16x2 v = *(const device bf16x2*)p;
  return float2(float(v[0]), float(v[1]));
}
inline float2 load_f2(const device half* p) {
  f16x2 v = *(const device f16x2*)p;
  return float2(float(v[0]), float(v[1]));
}
inline float2 load_f2(const device float* p) {
  return *(const device float2*)p;
}

inline float4 load_f4(const device bf16* p) {
  bf16x4 v = *(const device bf16x4*)p;
  return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}
inline float4 load_f4(const device half* p) {
  f16x4 v = *(const device f16x4*)p;
  return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}
inline float4 load_f4(const device float* p) {
  return *(const device float4*)p;
}

inline float f4_amax(float4 v) {
  return fmax(fmax(fabs(v[0]), fabs(v[1])), fmax(fabs(v[2]), fabs(v[3])));
}

inline i8x4 quant_f4(float4 v, float inv_scale) {
  return i8x4(
      quant_i8(v[0], inv_scale),
      quant_i8(v[1], inv_scale),
      quant_i8(v[2], inv_scale),
      quant_i8(v[3], inv_scale));
}
)MSL";

std::string MakeQuantRowVecBody(const char* msl_type) {
  std::ostringstream ss;
  ss << "const uint M = uint(x_shape[0]);\n"
     << "const uint K = uint(x_shape[1]);\n"
     << "const uint row = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;\n"
     << "if (row >= M) return;\n"
     << "const uint lane = thread_index_in_simdgroup;\n"
     << "const device " << msl_type << "* xr = x + ulong(row) * ulong(K);\n"
     << "device int8_t* qr = x_q + ulong(row) * ulong(K);\n"
     << "if (K == 64u) {\n"
     << "  const uint j = lane * 2u;\n"
     << "  float2 v = load_f2(xr + j);\n"
     << "  float amax = simd_max(fmax(fabs(v[0]), fabs(v[1])));\n"
     << "  float inv_s = safe_inv_scale(amax);\n"
     << "  *(device i8x2*)(qr + j) = i8x2(quant_i8(v[0], inv_s), quant_i8(v[1], inv_s));\n"
     << "  if (lane == 0u) x_scale[row] = safe_scale(amax);\n"
     << "  return;\n"
     << "}\n"
     << "if (K == 128u) {\n"
     << "  const uint j = lane * 4u;\n"
     << "  float4 v0 = load_f4(xr + j);\n"
     << "  float amax = simd_max(f4_amax(v0));\n"
     << "  float inv_s = safe_inv_scale(amax);\n"
     << "  *(device i8x4*)(qr + j) = quant_f4(v0, inv_s);\n"
     << "  if (lane == 0u) x_scale[row] = safe_scale(amax);\n"
     << "  return;\n"
     << "}\n"
     << "if (K == 256u) {\n"
     << "  const uint j0 = lane * 4u, j1 = j0 + 128u;\n"
     << "  float4 v0 = load_f4(xr + j0);\n"
     << "  float4 v1 = load_f4(xr + j1);\n"
     << "  float amax = simd_max(fmax(f4_amax(v0), f4_amax(v1)));\n"
     << "  float inv_s = safe_inv_scale(amax);\n"
     << "  *(device i8x4*)(qr + j0) = quant_f4(v0, inv_s);\n"
     << "  *(device i8x4*)(qr + j1) = quant_f4(v1, inv_s);\n"
     << "  if (lane == 0u) x_scale[row] = safe_scale(amax);\n"
     << "  return;\n"
     << "}\n"
     << "if (K == 384u) {\n"
     << "  const uint j0 = lane * 4u, j1 = j0 + 128u, j2 = j0 + 256u;\n"
     << "  float4 v0 = load_f4(xr + j0);\n"
     << "  float4 v1 = load_f4(xr + j1);\n"
     << "  float4 v2 = load_f4(xr + j2);\n"
     << "  float amax = simd_max(fmax(fmax(f4_amax(v0), f4_amax(v1)), f4_amax(v2)));\n"
     << "  float inv_s = safe_inv_scale(amax);\n"
     << "  *(device i8x4*)(qr + j0) = quant_f4(v0, inv_s);\n"
     << "  *(device i8x4*)(qr + j1) = quant_f4(v1, inv_s);\n"
     << "  *(device i8x4*)(qr + j2) = quant_f4(v2, inv_s);\n"
     << "  if (lane == 0u) x_scale[row] = safe_scale(amax);\n"
     << "  return;\n"
     << "}\n"
     << "if (K == 512u) {\n"
     << "  const uint j0 = lane * 4u, j1 = j0 + 128u, j2 = j0 + 256u, j3 = j0 + 384u;\n"
     << "  float4 v0 = load_f4(xr + j0);\n"
     << "  float4 v1 = load_f4(xr + j1);\n"
     << "  float4 v2 = load_f4(xr + j2);\n"
     << "  float4 v3 = load_f4(xr + j3);\n"
     << "  float amax = simd_max(fmax(fmax(f4_amax(v0), f4_amax(v1)), fmax(f4_amax(v2), f4_amax(v3))));\n"
     << "  float inv_s = safe_inv_scale(amax);\n"
     << "  *(device i8x4*)(qr + j0) = quant_f4(v0, inv_s);\n"
     << "  *(device i8x4*)(qr + j1) = quant_f4(v1, inv_s);\n"
     << "  *(device i8x4*)(qr + j2) = quant_f4(v2, inv_s);\n"
     << "  *(device i8x4*)(qr + j3) = quant_f4(v3, inv_s);\n"
     << "  if (lane == 0u) x_scale[row] = safe_scale(amax);\n"
     << "  return;\n"
     << "}\n"
     << "float local_max = 0.0f;\n"
     << "for (uint j = lane * 4u; j < K; j += 128u) {\n"
     << "  local_max = fmax(local_max, f4_amax(load_f4(xr + j)));\n"
     << "}\n"
     << "float amax = simd_max(local_max);\n"
     << "float inv_s = safe_inv_scale(amax);\n"
     << "for (uint j = lane * 4u; j < K; j += 128u) {\n"
     << "  *(device i8x4*)(qr + j) = quant_f4(load_f4(xr + j), inv_s);\n"
     << "}\n"
     << "if (lane == 0u) x_scale[row] = safe_scale(amax);\n";
  return ss.str();
}

std::string MakeQuantRowScalarBody() {
  return R"MSL(
const uint M = uint(x_shape[0]);
const uint K = uint(x_shape[1]);
const uint row = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
if (row >= M) return;
const uint lane = thread_index_in_simdgroup;
const ulong off = ulong(row) * ulong(K);
float local_max = 0.0f;
for (uint j = lane; j < K; j += 32u) {
  local_max = fmax(local_max, fabs(float(x[off + j])));
}
float amax = simd_max(local_max);
float inv_s = safe_inv_scale(amax);
for (uint j = lane; j < K; j += 32u) {
  x_q[off + j] = quant_i8(float(x[off + j]), inv_s);
}
if (lane == 0u) x_scale[row] = safe_scale(amax);
)MSL";
}

const std::string kInt8NaxHeader = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

using bf16 = bfloat16_t;
)MSL";

void EmitSliceA(std::ostringstream& ss, const char* var, bool interior, int bm, int bk, const char* k_expr) {
  if (interior) {
    if (bk == 0) {
      ss << "  auto " << var << " = tA_all.static_slice<metal::dynamic_extent, " << bm << ">(" << k_expr << ", m0);\n";
    } else {
      ss << "  auto " << var << " = tA_all.static_slice<" << bk << ", " << bm << ">(" << k_expr << ", m0);\n";
    }
  } else {
    ss << "  auto " << var << " = tA_all.slice(" << k_expr << ", m0);\n";
  }
}

void EmitSliceB(std::ostringstream& ss, const char* var, bool interior, int bn, int bk, bool trans_b, const char* k_expr) {
  if (interior) {
    if (trans_b) {
      if (bk == 0) {
        ss << "  auto " << var << " = tB_all.static_slice<metal::dynamic_extent, " << bn << ">(" << k_expr << ", n0);\n";
      } else {
        ss << "  auto " << var << " = tB_all.static_slice<" << bk << ", " << bn << ">(" << k_expr << ", n0);\n";
      }
    } else {
      if (bk == 0) {
        ss << "  auto " << var << " = tB_all.static_slice<" << bn << ", metal::dynamic_extent>(n0, " << k_expr << ");\n";
      } else {
        ss << "  auto " << var << " = tB_all.static_slice<" << bn << ", " << bk << ">(n0, " << k_expr << ");\n";
      }
    }
  } else {
    if (trans_b) {
      ss << "  auto " << var << " = tB_all.slice(" << k_expr << ", n0);\n";
    } else {
      ss << "  auto " << var << " = tB_all.slice(n0, " << k_expr << ");\n";
    }
  }
}

void EmitGemmBranch(
    std::ostringstream& ss,
    const TileParams& tp,
    bool trans_b,
    bool has_bias,
    bool apply_relu,
    bool interior) {
  if (tp.bk == 0) {
    EmitSliceA(ss, "tA", interior, tp.bm, 0, "0");
    EmitSliceB(ss, "tB", interior, tp.bn, 0, trans_b, "0");
    ss << "  auto cT = op.template get_destination_cooperative_tensor<\n"
       << "      metal::remove_addrspace_t<decltype(tA)>,\n"
       << "      metal::remove_addrspace_t<decltype(tB)>, int32_t>();\n"
       << "  #pragma unroll full\n"
       << "  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {\n"
       << "    if (cT.get_mask(i)) cT[i] = 0;\n"
       << "  }\n"
       << "  op.run(tA, tB, cT);\n";
  } else {
    EmitSliceA(ss, "tA0", interior, tp.bm, tp.bk, "0");
    EmitSliceB(ss, "tB0", interior, tp.bn, tp.bk, trans_b, "0");
    ss << "  auto cT = op.template get_destination_cooperative_tensor<\n"
       << "      metal::remove_addrspace_t<decltype(tA0)>,\n"
       << "      metal::remove_addrspace_t<decltype(tB0)>, int32_t>();\n"
       << "  #pragma unroll full\n"
       << "  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {\n"
       << "    if (cT.get_mask(i)) cT[i] = 0;\n"
       << "  }\n"
       << "  for (int k = 0; k < K; k += " << tp.bk << ") {\n";
    EmitSliceA(ss, "tA", interior, tp.bm, tp.bk, "k");
    EmitSliceB(ss, "tB", interior, tp.bn, tp.bk, trans_b, "k");
    ss << "    op.run(tA, tB, cT);\n"
       << "  }\n";
  }
  ss << "  if (int(tid) < " << tp.bm << ") {\n"
     << "    const int mr = m0 + int(tid);\n"
     << "    s_x[tid] = " << (interior ? "x_scale[mr]" : "(mr < M) ? x_scale[mr] : 0.0f") << ";\n"
     << "  }\n"
     << "  if (int(tid) < " << tp.bn << ") {\n"
     << "    const int nc = n0 + int(tid);\n"
     << "    s_w[tid] = " << (interior ? "w_scale[nc]" : "(nc < N) ? w_scale[nc] : 0.0f") << ";\n";
  if (has_bias) {
    ss << "    s_b[tid] = " << (interior ? "float(bias[nc])" : "(nc < N) ? float(bias[nc]) : 0.0f") << ";\n";
  }
  ss << "  }\n"
     << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "  #pragma unroll full\n"
     << "  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {\n"
     << "    if (cT.get_mask(i)) {\n"
     << "      auto ids = cT.get_multidimensional_index(i);\n"
     << "      const int n_loc = int(ids[0]);\n"
     << "      const int m_loc = int(ids[1]);\n";
  if (!interior) {
    ss << "      if ((m0 + m_loc) < M && (n0 + n_loc) < N) {\n";
  }
  ss << "      float v = float(cT[i]) * (s_x[m_loc] * s_w[n_loc]);\n";
  if (has_bias) {
    ss << "      v += s_b[n_loc];\n";
  }
  if (apply_relu) {
    ss << "      v = max(v, 0.0f);\n";
  }
  ss << "      out[long(m0 + m_loc) * long(N) + long(n0 + n_loc)] = bf16(v);\n";
  if (!interior) {
    ss << "      }\n";
  }
  ss << "    }\n"
     << "  }\n";
}

std::string MakeInt8NaxGemmBody(
    const TileParams& tp, bool trans_b, bool has_bias, bool apply_relu) {
  std::ostringstream ss;
  ss << "const int M = x_q_shape[0];\n"
     << "const int K = x_q_shape[1];\n"
     << "const int N = " << (trans_b ? "w_q_shape[0]" : "w_q_shape[1]") << ";\n"
     << "const int m0 = int(threadgroup_position_in_grid.y) * " << tp.bm << ";\n"
     << "const int n0 = int(threadgroup_position_in_grid.x) * " << tp.bn << ";\n"
     << "const uint tid = thread_position_in_threadgroup.x;\n"
     << "if (m0 >= M || n0 >= N) return;\n"
     << "threadgroup float s_x[" << tp.bm << "];\n"
     << "threadgroup float s_w[" << tp.bn << "];\n";
  if (has_bias) {
    ss << "threadgroup float s_b[" << tp.bn << "];\n";
  }
  ss << "constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(\n"
     << "    " << tp.bm << ", " << tp.bn << ", ";
  if (tp.bk == 0) {
    ss << "static_cast<int>(metal::dynamic_extent)";
  } else {
    ss << tp.bk;
  }
  ss << ", false, " << (trans_b ? "true" : "false") << ", false,\n"
     << "    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n"
     << "mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<" << kSimdgroups << ">> op;\n"
     << "using mat_i8_t = metal::tensor<device int8_t, metal::dextents<int, 2>, metal::tensor_inline>;\n"
     << "mat_i8_t tA_all((device int8_t*)x_q, metal::dextents<int, 2>(K, M));\n"
     << "mat_i8_t tB_all((device int8_t*)w_q, metal::dextents<int, 2>("
     << (trans_b ? "K, N" : "N, K") << "));\n"
     << "const bool interior = (m0 + " << tp.bm << " <= M) && (n0 + " << tp.bn << " <= N);\n"
     << "if (interior) {\n";
  EmitGemmBranch(ss, tp, trans_b, has_bias, apply_relu, /*interior=*/true);
  ss << "} else {\n";
  EmitGemmBranch(ss, tp, trans_b, has_bias, apply_relu, /*interior=*/false);
  ss << "}\n";
  return ss.str();
}

std::string MakeInt8NaxRawBody(const TileParams& tp, bool trans_b) {
  std::ostringstream ss;
  ss << "const int M = a_shape[0];\n"
     << "const int K = a_shape[1];\n"
     << "const int N = " << (trans_b ? "b_shape[0]" : "b_shape[1]") << ";\n"
     << "const int m0 = int(threadgroup_position_in_grid.y) * " << tp.bm << ";\n"
     << "const int n0 = int(threadgroup_position_in_grid.x) * " << tp.bn << ";\n"
     << "if (m0 >= M || n0 >= N) return;\n"
     << "using mat_i8_t = metal::tensor<device int8_t, metal::dextents<int, 2>, metal::tensor_inline>;\n"
     << "using mat_i32_t = metal::tensor<device int32_t, metal::dextents<int, 2>, metal::tensor_inline>;\n"
     << "mat_i8_t tA_all((device int8_t*)a, metal::dextents<int, 2>(K, M));\n"
     << "mat_i8_t tB_all((device int8_t*)b, metal::dextents<int, 2>("
     << (trans_b ? "K, N" : "N, K") << "));\n"
     << "mat_i32_t tC_all((device int32_t*)out, metal::dextents<int, 2>(N, M));\n"
     << "constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(\n"
     << "    " << tp.bm << ", " << tp.bn << ", ";
  if (tp.bk == 0) {
    ss << "static_cast<int>(metal::dynamic_extent)";
  } else {
    ss << tp.bk;
  }
  ss << ", false, " << (trans_b ? "true" : "false") << ", false,\n"
     << "    mpp::tensor_ops::matmul2d_descriptor::mode::"
     << (tp.bk == 0 ? "multiply" : "multiply_accumulate") << ");\n"
     << "mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<" << kSimdgroups << ">> op;\n"
     << "const bool interior = (m0 + " << tp.bm << " <= M) && (n0 + " << tp.bn << " <= N);\n"
     << "if (interior) {\n";
  if (tp.bk == 0) {
    EmitSliceA(ss, "tA", true, tp.bm, 0, "0");
    EmitSliceB(ss, "tB", true, tp.bn, 0, trans_b, "0");
    ss << "  auto tC = tC_all.static_slice<" << tp.bn << ", " << tp.bm << ">(n0, m0);\n"
       << "  op.run(tA, tB, tC);\n";
  } else {
    EmitSliceA(ss, "tA0", true, tp.bm, tp.bk, "0");
    EmitSliceB(ss, "tB0", true, tp.bn, tp.bk, trans_b, "0");
    ss << "  auto tC = tC_all.static_slice<" << tp.bn << ", " << tp.bm << ">(n0, m0);\n"
       << "  auto cT = op.template get_destination_cooperative_tensor<\n"
       << "      metal::remove_addrspace_t<decltype(tA0)>,\n"
       << "      metal::remove_addrspace_t<decltype(tB0)>, int32_t>();\n"
       << "  #pragma unroll full\n"
       << "  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {\n"
       << "    if (cT.get_mask(i)) cT[i] = 0;\n"
       << "  }\n"
       << "  for (int k = 0; k < K; k += " << tp.bk << ") {\n";
    EmitSliceA(ss, "tA", true, tp.bm, tp.bk, "k");
    EmitSliceB(ss, "tB", true, tp.bn, tp.bk, trans_b, "k");
    ss << "    op.run(tA, tB, cT);\n"
       << "  }\n"
       << "  cT.store(tC);\n";
  }
  ss << "} else {\n";
  if (tp.bk == 0) {
    EmitSliceA(ss, "tA", false, tp.bm, 0, "0");
    EmitSliceB(ss, "tB", false, tp.bn, 0, trans_b, "0");
    ss << "  auto tC = tC_all.slice(n0, m0);\n"
       << "  op.run(tA, tB, tC);\n";
  } else {
    EmitSliceA(ss, "tA0", false, tp.bm, tp.bk, "0");
    EmitSliceB(ss, "tB0", false, tp.bn, tp.bk, trans_b, "0");
    ss << "  auto tC = tC_all.slice(n0, m0);\n"
       << "  auto cT = op.template get_destination_cooperative_tensor<\n"
       << "      metal::remove_addrspace_t<decltype(tA0)>,\n"
       << "      metal::remove_addrspace_t<decltype(tB0)>, int32_t>();\n"
       << "  #pragma unroll full\n"
       << "  for (uint16_t i = 0; i < cT.get_capacity(); ++i) {\n"
       << "    if (cT.get_mask(i)) cT[i] = 0;\n"
       << "  }\n"
       << "  for (int k = 0; k < K; k += " << tp.bk << ") {\n";
    EmitSliceA(ss, "tA", false, tp.bm, tp.bk, "k");
    EmitSliceB(ss, "tB", false, tp.bn, tp.bk, trans_b, "k");
    ss << "    op.run(tA, tB, cT);\n"
       << "  }\n"
       << "  cT.store(tC);\n";
  }
  ss << "}\n";
  return ss.str();
}

std::string MakeScalarInt8RawBody(bool trans_b) {
  std::ostringstream ss;
  ss << "const int M = a_shape[0];\n"
     << "const int K = a_shape[1];\n"
     << "const int N = " << (trans_b ? "b_shape[0]" : "b_shape[1]") << ";\n"
     << "const int n = int(thread_position_in_grid.x);\n"
     << "const int m = int(thread_position_in_grid.y);\n"
     << "if (m >= M || n >= N) return;\n"
     << "int32_t acc = 0;\n"
     << "const long a_row = long(m) * long(K);\n";
  if (trans_b) {
    ss << "const long b_row = long(n) * long(K);\n"
       << "for (int k = 0; k < K; ++k) {\n"
       << "  acc += int32_t(a[a_row + k]) * int32_t(b[b_row + k]);\n"
       << "}\n";
  } else {
    ss << "for (int k = 0; k < K; ++k) {\n"
       << "  acc += int32_t(a[a_row + k]) * int32_t(b[long(k) * long(N) + n]);\n"
       << "}\n";
  }
  ss << "out[long(m) * long(N) + n] = acc;\n";
  return ss.str();
}

// ============================================================================
// Lazy Kernel Caches (NAX kernels never compiled on non-NAX GPUs)
// ============================================================================

const mx::fast::CustomKernelFunction& GetQuantRowVecKernel(mx::Dtype dt) {
  if (dt == mx::bfloat16) {
    static auto* k = new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
        "fbc_int8_quant_row_vec_bf16", {"x"}, {"x_q", "x_scale"},
        MakeQuantRowVecBody("bf16"), kQuantHeader, true, false));
    return *k;
  }
  if (dt == mx::float16) {
    static auto* k = new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
        "fbc_int8_quant_row_vec_f16", {"x"}, {"x_q", "x_scale"},
        MakeQuantRowVecBody("half"), kQuantHeader, true, false));
    return *k;
  }
  static auto* k = new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
      "fbc_int8_quant_row_vec_f32", {"x"}, {"x_q", "x_scale"},
      MakeQuantRowVecBody("float"), kQuantHeader, true, false));
  return *k;
}

const mx::fast::CustomKernelFunction& GetQuantRowScalarKernel(mx::Dtype dt) {
  if (dt == mx::bfloat16) {
    static auto* k = new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
        "fbc_int8_quant_row_scalar_bf16", {"x"}, {"x_q", "x_scale"},
        MakeQuantRowScalarBody(), kQuantHeader, true, false));
    return *k;
  }
  if (dt == mx::float16) {
    static auto* k = new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
        "fbc_int8_quant_row_scalar_f16", {"x"}, {"x_q", "x_scale"},
        MakeQuantRowScalarBody(), kQuantHeader, true, false));
    return *k;
  }
  static auto* k = new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
      "fbc_int8_quant_row_scalar_f32", {"x"}, {"x_q", "x_scale"},
      MakeQuantRowScalarBody(), kQuantHeader, true, false));
  return *k;
}

const mx::fast::CustomKernelFunction& GetInt8GemmKernel(
    Int8TileConfig cfg, bool trans_b, bool has_bias, bool apply_relu) {
  static std::mutex mu;
  static std::unordered_map<std::string, mx::fast::CustomKernelFunction> cache;
  const TileParams tp = ParamsFor(cfg);
  std::string name = std::string("fbc_nax_i8_gemm_") + tp.tag +
                     (trans_b ? "_nt" : "_nn") +
                     (has_bias ? "_b" : "") +
                     (apply_relu ? "_relu" : "");
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(name);
  if (it != cache.end()) return it->second;
  std::vector<std::string> inputs = {"x_q", "x_scale", "w_q", "w_scale"};
  if (has_bias) inputs.push_back("bias");
  auto [ins, _] = cache.emplace(
      name,
      mx::fast::metal_kernel(
          name, inputs, {"out"},
          MakeInt8NaxGemmBody(tp, trans_b, has_bias, apply_relu),
          kInt8NaxHeader, /*ensure_row_contiguous=*/true, /*atomic_outputs=*/false));
  return ins->second;
}

const mx::fast::CustomKernelFunction& GetInt8RawKernel(
    Int8TileConfig cfg, bool trans_b) {
  static std::mutex mu;
  static std::unordered_map<std::string, mx::fast::CustomKernelFunction> cache;
  const TileParams tp = ParamsFor(cfg);
  std::string name = std::string("fbc_nax_i8_raw_") + tp.tag +
                     (trans_b ? "_nt" : "_nn");
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(name);
  if (it != cache.end()) return it->second;
  auto [ins, _] = cache.emplace(
      name,
      mx::fast::metal_kernel(
          name, {"a", "b"}, {"out"},
          MakeInt8NaxRawBody(tp, trans_b),
          kInt8NaxHeader, /*ensure_row_contiguous=*/true, /*atomic_outputs=*/false));
  return ins->second;
}

const mx::fast::CustomKernelFunction& GetInt8RawScalarKernel(bool trans_b) {
  if (trans_b) {
    static auto* k = new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
        "fbc_i8_raw_scalar_nt", {"a", "b"}, {"out"},
        MakeScalarInt8RawBody(true), "", /*ensure_row_contiguous=*/true, false));
    return *k;
  }
  static auto* k = new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
      "fbc_i8_raw_scalar_nn", {"a", "b"}, {"out"},
      MakeScalarInt8RawBody(false), "", /*ensure_row_contiguous=*/true, false));
  return *k;
}

QuantizedActInt8 QuantizeRowMlxFallback(const mx::array& x) {
  mx::array xf = (x.dtype() == mx::float32) ? x : mx::astype(x, mx::float32);
  mx::array amax = mx::max(mx::abs(xf), /*axis=*/-1, /*keepdims=*/true);
  mx::array zero = mx::array(0.0f, mx::float32);
  mx::array k127 = mx::array(127.0f, mx::float32);
  mx::array valid = mx::logical_and(mx::isfinite(amax), mx::greater(amax, zero));
  mx::array scale = mx::where(
      valid, mx::multiply(amax, mx::array(1.0f / 127.0f, mx::float32)), zero);
  mx::array inv_scale = mx::where(valid, mx::divide(k127, amax), zero);
  mx::array q = mx::astype(
      mx::clip(mx::round(mx::multiply(xf, inv_scale)),
               mx::array(-127.0f, mx::float32), k127),
      mx::int8);
  return {mx::contiguous(q), mx::contiguous(mx::squeeze(scale, -1))};
}

}  // namespace

bool Int8LinearEnabled() {
  const char* s = std::getenv("METALJAX_INT8_LINEAR");
  if (!s || s[0] == '\0') return false;
  return (s[0] == '1' && s[1] == '\0');
}

bool Int8NaxSupported() {
  return Metal4NaxAvailable();
}

QuantizedActInt8 QuantizeActPerRowInt8(const mx::array& x_in) {
  if (x_in.ndim() != 2) {
    throw std::invalid_argument(
        "QuantizeActPerRowInt8 expects 2D [M, K] input");
  }
  const int M = x_in.shape(0);
  const int K = x_in.shape(1);
  if (M == 0 || K == 0) {
    return {mx::zeros({M, K}, mx::int8), mx::zeros({M}, mx::float32)};
  }
  const mx::Dtype dt = x_in.dtype();
  const bool supported_dt =
      (dt == mx::bfloat16 || dt == mx::float16 || dt == mx::float32);
  mx::array x = supported_dt ? AsContig(x_in) : AsContigF32(x_in);
  const mx::Dtype kdt = x.dtype();
  // Route tiny tensors away from Metal `constant` address-space promotion.
  if (M < 8 || K < 8) {
    return QuantizeRowMlxFallback(x);
  }
  const int n_tgs = (M + kSimdgroups - 1) / kSimdgroups;
  const bool use_vec4 = (K % 4 == 0);
  const auto& k = use_vec4 ? GetQuantRowVecKernel(kdt) : GetQuantRowScalarKernel(kdt);
  auto outs = k({x}, {{M, K}, {M}}, {mx::int8, mx::float32},
                {n_tgs * kThreadsPerTg, 1, 1}, {kThreadsPerTg, 1, 1},
                {}, std::nullopt, false, {});
  return {outs[0], outs[1]};
}

QuantizedWeightInt8 QuantizeWeightsPerChannelInt8(
    const mx::array& w, bool transpose_for_nt) {
  if (w.ndim() != 2) {
    throw std::invalid_argument(
        "QuantizeWeightsPerChannelInt8 expects 2D [K, N] weight");
  }
  const int K = w.shape(0);
  const int N = w.shape(1);
  if (K == 0 || N == 0) {
    mx::Shape q_shape = transpose_for_nt ? mx::Shape{N, K} : mx::Shape{K, N};
    return {mx::zeros(q_shape, mx::int8), mx::zeros({N}, mx::float32),
            transpose_for_nt};
  }
  // Transpose [K, N] -> [N, K] so each output channel is contiguous, reusing
  // the exact vectorized per-row quantization kernel.
  mx::array w_nk = mx::contiguous(mx::transpose(w));
  QuantizedActInt8 q = QuantizeActPerRowInt8(w_nk);
  if (transpose_for_nt) {
    return {q.x_q, q.x_scale, /*transposed=*/true};
  }
  return {mx::contiguous(mx::transpose(q.x_q)), q.x_scale, /*transposed=*/false};
}

mx::array Int8NaxGemm(
    const mx::array& x_q_in,
    const mx::array& x_scale_in,
    const mx::array& w_q_in,
    const mx::array& w_scale_in,
    const std::optional<mx::array>& bias_bf16,
    bool apply_relu,
    bool w_transposed) {
  if (x_q_in.ndim() != 2 || w_q_in.ndim() != 2) {
    throw std::invalid_argument("Int8NaxGemm expects 2D x_q and w_q");
  }
  if (x_q_in.dtype() != mx::int8 || w_q_in.dtype() != mx::int8) {
    throw std::invalid_argument("Int8NaxGemm expects int8 x_q and w_q");
  }
  const int M = x_q_in.shape(0);
  const int K = x_q_in.shape(1);
  const int N = w_transposed ? w_q_in.shape(0) : w_q_in.shape(1);
  const int wk = w_transposed ? w_q_in.shape(1) : w_q_in.shape(0);
  if (wk != K) {
    throw std::invalid_argument("Int8NaxGemm inner dimension K mismatch");
  }
  if (x_scale_in.ndim() != 1 || x_scale_in.shape(0) != M ||
      w_scale_in.ndim() != 1 || w_scale_in.shape(0) != N) {
    throw std::invalid_argument("Int8NaxGemm scale shape mismatch");
  }
  const bool has_bias = bias_bf16.has_value();
  if (has_bias && (bias_bf16->ndim() != 1 || bias_bf16->shape(0) != N)) {
    throw std::invalid_argument("Int8NaxGemm bias must have shape [N]");
  }
  if (K > kMaxSymmetricSafeK) {
    throw std::invalid_argument(
        "Int8NaxGemm K exceeds safe int32 accumulator limit (133144)");
  }
  if (M == 0 || N == 0) {
    return mx::zeros({M, N}, mx::bfloat16);
  }
  if (K == 0) {
    mx::array z = mx::zeros({M, N}, mx::float32);
    if (has_bias) {
      z = mx::add(z, mx::reshape(AsContigF32(AsContigBf16(*bias_bf16)), {1, N}));
    }
    if (apply_relu) z = mx::maximum(z, mx::array(0.0f, mx::float32));
    return mx::astype(z, mx::bfloat16);
  }

  mx::array x_q = AsContig(x_q_in);
  mx::array w_q = AsContig(w_q_in);
  mx::array x_scale = AsContigF32(x_scale_in);
  mx::array w_scale = AsContigF32(w_scale_in);

  // Route tiny shapes (MLX constant buffer promotion for size() < 8) or
  // non-NAX GPUs through an exact int32_t matmul + FP32 dequant fallback.
  const bool use_nax =
      Int8NaxSupported() && M >= 8 && N >= 8 && K >= 8;
  if (!use_nax) {
    mx::array acc_i32 = Int8NaxMatmulRaw(x_q, w_q, w_transposed);
    mx::array out_f32 = mx::multiply(
        mx::multiply(mx::astype(acc_i32, mx::float32),
                     mx::reshape(x_scale, {M, 1})),
        mx::reshape(w_scale, {1, N}));
    if (has_bias) {
      out_f32 = mx::add(out_f32,
                        mx::reshape(AsContigF32(AsContigBf16(*bias_bf16)), {1, N}));
    }
    if (apply_relu) {
      out_f32 = mx::maximum(out_f32, mx::array(0.0f, mx::float32));
    }
    return mx::contiguous(mx::astype(out_f32, mx::bfloat16));
  }

  const Int8TileConfig cfg = SelectTileConfig(M, N, K);
  const TileParams tp = ParamsFor(cfg);
  const int m_tiles = (M + tp.bm - 1) / tp.bm;
  const int n_tiles = (N + tp.bn - 1) / tp.bn;

  const auto& k = GetInt8GemmKernel(cfg, w_transposed, has_bias, apply_relu);
  std::vector<mx::array> inputs = {x_q, x_scale, w_q, w_scale};
  if (has_bias) {
    inputs.push_back(AsContigBf16(*bias_bf16));
  }
  return k(inputs, {{M, N}}, {mx::bfloat16},
           {n_tiles * kThreadsPerTg, m_tiles, 1}, {kThreadsPerTg, 1, 1},
           {}, std::nullopt, false, {})[0];
}

mx::array Int8NaxLinearPreQuant(
    const mx::array& x_bf16,
    const QuantizedWeightInt8& w_quant,
    const std::optional<mx::array>& bias_bf16,
    bool apply_relu) {
  QuantizedActInt8 x_q = QuantizeActPerRowInt8(x_bf16);
  return Int8NaxGemm(
      x_q.x_q, x_q.x_scale, w_quant.w_q, w_quant.w_scale,
      bias_bf16, apply_relu, w_quant.transposed);
}

mx::array Int8NaxLinear(
    const mx::array& x_bf16,
    const mx::array& w_bf16,
    const std::optional<mx::array>& bias_bf16,
    bool apply_relu) {
  QuantizedWeightInt8 w_q =
      QuantizeWeightsPerChannelInt8(w_bf16, /*transpose_for_nt=*/true);
  return Int8NaxLinearPreQuant(x_bf16, w_q, bias_bf16, apply_relu);
}

mx::array Int8NaxMatmulRaw(
    const mx::array& a_in,
    const mx::array& b_in,
    bool trans_b) {
  if (a_in.ndim() != 2 || b_in.ndim() != 2) {
    throw std::invalid_argument("Int8NaxMatmulRaw expects 2D matrices");
  }
  if (a_in.dtype() != mx::int8 || b_in.dtype() != mx::int8) {
    throw std::invalid_argument("Int8NaxMatmulRaw expects int8 inputs");
  }
  const int M = a_in.shape(0);
  const int K = a_in.shape(1);
  const int N = trans_b ? b_in.shape(0) : b_in.shape(1);
  const int bk = trans_b ? b_in.shape(1) : b_in.shape(0);
  if (bk != K) {
    throw std::invalid_argument("Int8NaxMatmulRaw inner dimension K mismatch");
  }
  if (M == 0 || N == 0 || K == 0) {
    return mx::zeros({M, N}, mx::int32);
  }
  mx::array a = AsContig(a_in);
  mx::array b = AsContig(b_in);

  const bool use_nax =
      Int8NaxSupported() && M >= 8 && N >= 8 && K >= 8;
  if (!use_nax) {
    const auto& k = GetInt8RawScalarKernel(trans_b);
    const int gx = ((N + 15) / 16) * 16;
    const int gy = ((M + 15) / 16) * 16;
    return k({a, b}, {{M, N}}, {mx::int32},
             {gx, gy, 1}, {16, 16, 1},
             {}, std::nullopt, false, {})[0];
  }

  const Int8TileConfig cfg = SelectTileConfig(M, N, K);
  const TileParams tp = ParamsFor(cfg);
  const int m_tiles = (M + tp.bm - 1) / tp.bm;
  const int n_tiles = (N + tp.bn - 1) / tp.bn;
  const auto& k = GetInt8RawKernel(cfg, trans_b);
  return k({a, b}, {{M, N}}, {mx::int32},
           {n_tiles * kThreadsPerTg, m_tiles, 1}, {kThreadsPerTg, 1, 1},
           {}, std::nullopt, false, {})[0];
}

}  // namespace metaljax

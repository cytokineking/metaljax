// Flash Triangle Attention (Forward + Deterministic Backward):
// - M5+ Metal 4 NAX path using MPP mpp::tensor_ops::matmul2d (bfloat16 -> float).
// - Portable Apple7+ (M1-M5) simdgroup_matrix path using staged threadgroup K/V/Q/G
//   (simdgroup_half8x8 with exact power-of-2 FP16 grad scaling on M1/M2 g13-g14;
//    simdgroup_bfloat8x8 on M3+ g15+; forceable via METALJAX_FORCE_SIMDGROUP_FLASH=1).
// - Deterministic O(N^2) FP32 dBias slab reduction (dBslab[S,H,N,N], zero atomics,
//   adaptive S, vectorized RMW + prefetch) with optional legacy BF16 dBpart cubic path
//   (METALJAX_FLASH_DB_MODE=auto|slab|cubic, METALJAX_FLASH_DB_SLABS=auto|1..64).
// - Tunable M5 NAX tile variants (METALJAX_FLASH_TILE_VARIANT=auto|base|v3|v3_all;
//   auto defaults to v3 for N > 128).
// - Direct-pack4 fused QKVG backward (METALJAX_FLASH_DIRECT_PACK4=auto|0|1;
//   auto enables for N <= 320):
//   single combined dq+dkv launch writing dQKVG slots {0,3} and {1,2} directly,
//   eliminating GetPack4Kernel() and separate dQ/dK/dV buffers.
// - Outer-batched T >= 1 entrypoints (FlashTriAttn*Batched*) with independent
//   mask[t], bias[t], gb[t], and dBslab[t,S,H,N,N] -> dBias[t,H,N,N] per trajectory.
// - Supports D in {16, 32}, separate Q/K/V and fused QKVG + Sigmoid-Gate,
//   exact separate {row_m (natural units), inv_row_sum} normalizer L[...,H,N,2].
#include "flash_tri_attn.h"
#include "m6_hooks.h"
#include "m8_hooks.h"
#include "m9_hooks.h"
#include "m10_hooks.h"
#include "m10_triattn_bwd.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <variant>

#include <objc/message.h>
#include <objc/runtime.h>
#include <sys/utsname.h>

#include "mlx/allocator.h"
#include "mlx/backend/common/metal_kernel.h"
#include "mlx/fast.h"
#include "mlx/primitives.h"

// Minimal metal-cpp / MLX Metal ABI declarations matching exported symbols in
// libmlx_metaljax.dylib (avoids adding external metal-cpp include dependencies).
namespace MTL {
class Library;
class Function;
class ComputePipelineState;
class ComputeCommandEncoder;
enum DataType : unsigned long {};
struct Size {
  unsigned long width;
  unsigned long height;
  unsigned long depth;
  Size(unsigned long w, unsigned long h, unsigned long d)
      : width(w), height(h), depth(d) {}
};
}  // namespace MTL

namespace mlx::core::metal {
using MTLFCList =
    std::vector<std::tuple<const void*, MTL::DataType, unsigned long>>;

class CommandEncoder {
 public:
  void set_input_array(const array& a, int idx, int64_t offset = 0);
  void set_output_array(array& a, int idx, int64_t offset = 0);
  void add_temporary(array arr);
  void dispatch_threadgroups(MTL::Size grid_dims, MTL::Size group_dims);
  void barrier();
  MTL::ComputeCommandEncoder* get_command_encoder();
};

class Device {
 public:
  MTL::Library* get_library(
      const std::string& name,
      const CompileOptions& compile_options,
      const std::function<std::string(void)>& builder);
  MTL::ComputePipelineState* get_kernel(
      const std::string& base_name,
      MTL::Library* mtl_lib,
      const std::string& hash_name = "",
      const MTLFCList& func_consts = {},
      const std::vector<MTL::Function*>& linked_functions = {});
};

Device& device(mlx::core::Device);
CommandEncoder& get_command_encoder(Stream s);
}  // namespace mlx::core::metal

namespace metaljax {
namespace {

namespace mx = mlx::core;

constexpr int kFwdWarps = 4;
constexpr int kDkvWarps = 4;
constexpr int kBgWarps = 4;
constexpr int kDefaultMaxDbSlabs = 8;
constexpr int kAutoTargetDqTgs = 512;
constexpr int kDirectPack4AutoMaxN = 320;

enum class DbMode { kSlab, kCubic };

enum class NaxTileVariant {
  kBase,   // 16x32 fwd (optimized), dq 4-warp, dkv (optimized)
  kV3,     // 32x32 fwd (reg-fixed) for N > 128, dq 4-warp, dkv
  kV3All,  // 32x32 fwd (reg-fixed) for all N, dq 4-warp, dkv
};

std::string LowerEnv(const char* name) {
  const char* s = std::getenv(name);
  if (!s || s[0] == '\0') return {};
  std::string v(s);
  for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return v;
}

bool EnvFlagDefault(const char* name, bool default_val) {
  const char* s = std::getenv(name);
  if (!s || s[0] == '\0') return default_val;
  if (s[0] == '0' && s[1] == '\0') return false;
  if (s[0] == '1' && s[1] == '\0') return true;
  return default_val;
}

DbMode ResolveDbMode() {
  const std::string mode = LowerEnv("METALJAX_FLASH_DB_MODE");
  if (mode == "slab" || mode == "on2" || mode == "o_n2") return DbMode::kSlab;
  if (mode == "cubic" || mode == "legacy" || mode == "bf16") return DbMode::kCubic;
  if (mode == "auto" || mode.empty()) {
    // Honor legacy flag if explicitly provided when DB_MODE is unset/auto.
    if (mode.empty() && std::getenv("METALJAX_FLASH_DB_O_N2") != nullptr) {
      return EnvFlagDefault("METALJAX_FLASH_DB_O_N2", true) ? DbMode::kSlab : DbMode::kCubic;
    }
    return DbMode::kSlab;
  }
  return DbMode::kSlab;
}

int ParseSlabOverride(const std::string& raw, int nbg) {
  if (raw.empty() || raw == "auto") return 0;
  char* end = nullptr;
  long v = std::strtol(raw.c_str(), &end, 10);
  if (end != raw.c_str() && *end == '\0' && v >= 1) {
    return std::min<int>(static_cast<int>(std::clamp<long>(v, 1, 64)), nbg);
  }
  return 0;
}

int ResolveDbSlabs(int nq_tiles, int H, int nbg, int T = 1, int N = 0) {
  if (T > 1) {
    if (int s = ParseSlabOverride(LowerEnv("METALJAX_FLASH_BATCHED_SLABS"), nbg)) {
      return s;
    }
  }
  if (int s = ParseSlabOverride(LowerEnv("METALJAX_FLASH_DB_SLABS"), nbg)) {
    return s;
  }
  // Adaptive power-of-2 slab count capped at 8, AND capped so FP32 dBslab stays
  // <= 24 MiB (and <= 4 slabs when 1 slab >= 4 MiB): balances TG wave hiding vs M5 Max SLC cliff.
  const long xy_tgs = long(T) * long(nq_tiles) * long(H);
  int slabs = kDefaultMaxDbSlabs;
  if (xy_tgs >= kAutoTargetDqTgs) {
    slabs = 1;
  } else if (xy_tgs * 2 >= kAutoTargetDqTgs) {
    slabs = 2;
  } else if (xy_tgs * 4 >= kAutoTargetDqTgs / 4 * 3) {
    // xy >= 96 -> S=4
    slabs = 4;
  }
  slabs = std::min(slabs, nbg);
  if (N > 0) {
    constexpr long kMaxDbSlabBytes = 48L * 1024L * 1024L;
    const long one_slab_bytes = long(T) * long(H) * long(N) * long(N) * 4L;
    if (one_slab_bytes >= 4L * 1024L * 1024L && slabs > 4) {
      slabs = 4;
    }
    while (slabs > 1 && one_slab_bytes > 0 &&
           long(slabs) * one_slab_bytes > kMaxDbSlabBytes) {
      slabs /= 2;
    }
  }
  return std::max(1, slabs);
}

bool ZeroCopyQkvgBwdEnabled() {
  return EnvFlagDefault("METALJAX_FLASH_ZERO_COPY", true);
}

// Runtime configurable threshold for unbatched QkvgBwdZeroCopy micro-check.
// Unlocked to N >= 160 after M5 Max 3-rep A/B verification (N=160: -33%, N=192: -5.3%, N=256: -7.8%).
int ZeroCopyMinN() {
  const char* s = std::getenv("METALJAX_FLASH_ZC_MIN_N");
  if (!s || s[0] == '\0') return 160;
  char* end = nullptr;
  long v = std::strtol(s, &end, 10);
  if (end != s && *end == '\0' && v >= 0) return static_cast<int>(v);
  return 160;
}

void LogPsoInfo(const char* label, MTL::ComputePipelineState* pso) {
  if (!EnvFlagDefault("METALJAX_FLASH_PSO_INFO", false) || !pso) return;
  static SEL sel_max = sel_registerName("maxTotalThreadsPerThreadgroup");
  static SEL sel_tew = sel_registerName("threadExecutionWidth");
  static SEL sel_tgm = sel_registerName("staticThreadgroupMemoryLength");
  auto get_u = [](void* obj, SEL sel) -> unsigned long {
    return reinterpret_cast<unsigned long (*)(void*, SEL)>(objc_msgSend)(obj, sel);
  };
  std::fprintf(stderr,
               "[flash_pso] %s maxThreads=%lu tew=%lu staticTgm=%lu\n",
               label, get_u(pso, sel_max), get_u(pso, sel_tew), get_u(pso, sel_tgm));
  std::fflush(stderr);
}

NaxTileVariant ResolveNaxTileVariant() {
  const std::string v = LowerEnv("METALJAX_FLASH_TILE_VARIANT");
  if (v == "base") return NaxTileVariant::kBase;
  if (v == "v3") return NaxTileVariant::kV3;
  if (v == "v3_all") return NaxTileVariant::kV3All;
  if (v.empty() && std::getenv("METALJAX_FLASH_V3_TILE") != nullptr) {
    return EnvFlagDefault("METALJAX_FLASH_V3_TILE", true)
               ? NaxTileVariant::kV3
               : NaxTileVariant::kBase;
  }
  return NaxTileVariant::kV3;
}

bool UseV3Fwd(NaxTileVariant tv, int N) {
  if (tv == NaxTileVariant::kV3All) return true;
  if (tv == NaxTileVariant::kV3) return N > 128;
  return false;
}

bool ForceSimdgroupFlash() {
  return EnvFlagDefault("METALJAX_FORCE_SIMDGROUP_FLASH", false);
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
using bf16x2 = vec<bf16, 2>;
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

inline void copy_tile_bf16_rows(const device bf16* src, device bf16* dst,
                                int row_off, int col_off, int max_rows,
                                int src_ld, int dst_ld, short2 sc) {
  int r0 = row_off + sc.y, r1 = r0 + 8;
  if (r0 < max_rows) {
    *(device bf16x4*)(dst + long(r0) * dst_ld + col_off + sc.x) =
        *(const device bf16x4*)(src + long(r0) * src_ld + col_off + sc.x);
  }
  if (r1 < max_rows) {
    *(device bf16x4*)(dst + long(r1) * dst_ld + col_off + sc.x) =
        *(const device bf16x4*)(src + long(r1) * src_ld + col_off + sc.x);
  }
}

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
// qkvg=false takes Q,K,V[T?,B,N,H,D]; qkvg=true takes QKVG[T?,B,N,4,H,D] + gb[Tg?,H,D]
std::string MakeFwdBody(int D, bool qkvg, bool batched = false) {
  std::ostringstream ss;
  if (batched) {
    if (qkvg) {
      ss << "const int B = QKVG_shape[1], N = QKVG_shape[2], H = QKVG_shape[4];\n"
         << "const int hd = H * " << D << ";\n"
         << "const int ld = 4 * hd;\n";
    } else {
      ss << "const int B = Q_shape[1], N = Q_shape[2], H = Q_shape[3];\n"
         << "const int hd = H * " << D << ";\n"
         << "const int ld = hd;\n";
    }
    ss << "const int tb = int(threadgroup_position_in_grid.z);\n"
       << "const int t = tb / B;\n"
       << "const int b = tb - t * B;\n";
  } else {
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
       << "const int tb = b;\n";
  }
  ss << "const int h = int(threadgroup_position_in_grid.y);\n"
     << "const int q_block = int(threadgroup_position_in_grid.x);\n"
     << "const ushort lane = thread_index_in_simdgroup;\n"
     << "const ushort sg = simdgroup_index_in_threadgroup;\n"
     << "const int q0 = (q_block * " << kFwdWarps << " + int(sg)) * 16;\n"
     << "if (q0 >= N) return;\n"
     << "const short2 sc = nax_coord(lane);\n";
  if (qkvg) {
    ss << "const long base_b = long(tb) * long(N) * long(ld) + long(h) * " << D << ";\n"
       << "const device bf16* Qp = QKVG + base_b;\n"
       << "const device bf16* Kp = QKVG + base_b + hd;\n"
       << "const device bf16* Vp = QKVG + base_b + 2 * hd;\n"
       << "const device bf16* Gatep = QKVG + base_b + 3 * hd;\n";
    if (batched) {
      ss << "const long gt = (gb_shape[0] == 1) ? 0 : long(t);\n"
         << "const device bf16* gbp = gb + (gt * long(H) + long(h)) * " << D << ";\n";
    } else {
      ss << "const device bf16* gbp = gb + long(h) * " << D << ";\n";
    }
    ss << "device bf16* Yp = Y + long(tb) * long(N) * long(hd) + long(h) * " << D << ";\n";
  } else {
    ss << "const long bh_off = long(tb) * long(N) * long(ld) + long(h) * " << D << ";\n"
       << "const device bf16* Qp = Q + bh_off;\n"
       << "const device bf16* Kp = K + bh_off;\n"
       << "const device bf16* Vp = V + bh_off;\n"
       << "device bf16* Yp = Y + bh_off;\n";
  }
  ss << "device float* Lp = L + (long(tb) * H + long(h)) * long(N) * 2;\n";
  if (batched) {
    ss << "const long mt = (mask_shape[0] == 1) ? 0 : long(t);\n"
       << "const long mb = (mask_shape[1] == 1) ? 0 : long(b);\n"
       << "const auto mp = mask + (mt * long(mask_shape[1]) + mb) * long(N);\n"
       << "const long bt = (bias_shape[0] == 1) ? 0 : long(t);\n"
       << "const auto bp = bias + (bt * long(H) + long(h)) * long(N) * long(N);\n";
  } else {
    ss << "const long mb = (mask_shape[0] == 1) ? 0 : long(b);\n"
       << "const auto mp = mask + mb * long(N);\n"
       << "const auto bp = bias + long(h) * long(N) * long(N);\n";
  }
  ss << "frag_bf16 qf0" << (D == 32 ? ", qf1" : "") << ";\n"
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
     << "const bool n_aligned4 = ((N & 3) == 0);\n"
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
     << "  // Overlap V load with mask/bias/softmax ALU (reusing K's dead registers).\n"
     << "  frag_bf16 v00, v10" << (D == 32 ? ", v01, v11" : "") << ";\n"
     << "  if (k_full) {\n"
     << "    load_frag_vec(v00, Vp, k0, 0, ld, sc); load_frag_vec(v10, Vp, k0 + 16, 0, ld, sc);\n"
     << (D == 32 ? "    load_frag_vec(v01, Vp, k0, 16, ld, sc); load_frag_vec(v11, Vp, k0 + 16, 16, ld, sc);\n" : "")
     << "  } else {\n"
     << "    load_frag_rows(v00, Vp, k0, 0, N, ld, sc); load_frag_rows(v10, Vp, k0 + 16, 0, N, ld, sc);\n"
     << (D == 32 ? "    load_frag_rows(v01, Vp, k0, 16, N, ld, sc); load_frag_rows(v11, Vp, k0 + 16, 16, N, ld, sc);\n" : "")
     << "  }\n"
     << "  frag_bf16 pb0, pb1;\n"
     << "  if (q_full && k_full) {\n"
     << "    const int c0b = k0 + sc.x, c1b = c0b + 16;\n"
     << "    if (n_aligned4) {\n"
     << "      const bf16x4 m0v = *(const device bf16x4*)(mp + c0b);\n"
     << "      const bf16x4 m1v = *(const device bf16x4*)(mp + c1b);\n"
     << "      const bf16x4 b00 = *(const device bf16x4*)(brow0 + c0b);\n"
     << "      const bf16x4 b10 = *(const device bf16x4*)(brow1 + c0b);\n"
     << "      const bf16x4 b01 = *(const device bf16x4*)(brow0 + c1b);\n"
     << "      const bf16x4 b11 = *(const device bf16x4*)(brow1 + c1b);\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        float m0 = float(m0v[j]), m1 = float(m1v[j]);\n"
     << "        s0[0 + j] = clamp(s0[0 + j] + m0 + float(b00[j]), lo, hi);\n"
     << "        s0[4 + j] = clamp(s0[4 + j] + m0 + float(b10[j]), lo, hi);\n"
     << "        s1[0 + j] = clamp(s1[0 + j] + m1 + float(b01[j]), lo, hi);\n"
     << "        s1[4 + j] = clamp(s1[4 + j] + m1 + float(b11[j]), lo, hi);\n"
     << "      }\n"
     << "    } else {\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        float m0 = float(mp[c0b + j]), m1 = float(mp[c1b + j]);\n"
     << "        s0[0 + j] = clamp(s0[0 + j] + m0 + float(brow0[c0b + j]), lo, hi);\n"
     << "        s0[4 + j] = clamp(s0[4 + j] + m0 + float(brow1[c0b + j]), lo, hi);\n"
     << "        s1[0 + j] = clamp(s1[0 + j] + m1 + float(brow0[c1b + j]), lo, hi);\n"
     << "        s1[4 + j] = clamp(s1[4 + j] + m1 + float(brow1[c1b + j]), lo, hi);\n"
     << "      }\n"
     << "    }\n"
     << "    float m_new[2] = {row_m[0], row_m[1]};\n"
     << "    row_max_reduce(s0, s1, m_new);\n"
     << "    for (short i = 0; i < 2; ++i) {\n"
     << "      float mi = m_new[i];\n"
     << "      float ai = isinf(row_m[i]) ? 0.0f : metal::precise::exp2((row_m[i] - mi) * kLog2E);\n"
     << "      row_m[i] = mi; row_l[i] *= ai;\n"
     << "      float ls = 0.0f;\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        of0[i * 4 + j] *= ai;\n"
     << (D == 32 ? "        of1[i * 4 + j] *= ai;\n" : "")
     << "        float e0 = metal::precise::exp2((s0[i * 4 + j] - mi) * kLog2E);\n"
     << "        float e1 = metal::precise::exp2((s1[i * 4 + j] - mi) * kLog2E);\n"
     << "        ls += e0 + e1;\n"
     << "        pb0[i * 4 + j] = bf16(e0); pb1[i * 4 + j] = bf16(e1);\n"
     << "      }\n"
     << "      ls += simd_shuffle_xor(ls, ushort(1));\n"
     << "      ls += simd_shuffle_xor(ls, ushort(8));\n"
     << "      row_l[i] += ls;\n"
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
     << "    float m_new[2] = {row_m[0], row_m[1]};\n"
     << "    row_max_reduce(s0, s1, m_new);\n"
     << "    for (short i = 0; i < 2; ++i) {\n"
     << "      float mi = m_new[i];\n"
     << "      float ai = (isinf(mi) || isinf(row_m[i])) ? 0.0f : metal::precise::exp2((row_m[i] - mi) * kLog2E);\n"
     << "      row_m[i] = mi; row_l[i] *= ai;\n"
     << "      float ls = 0.0f;\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        of0[i * 4 + j] *= ai;\n"
     << (D == 32 ? "        of1[i * 4 + j] *= ai;\n" : "")
     << "        float e0 = (isinf(mi) || isinf(s0[i * 4 + j])) ? 0.0f : metal::precise::exp2((s0[i * 4 + j] - mi) * kLog2E);\n"
     << "        float e1 = (isinf(mi) || isinf(s1[i * 4 + j])) ? 0.0f : metal::precise::exp2((s1[i * 4 + j] - mi) * kLog2E);\n"
     << "        ls += e0 + e1;\n"
     << "        pb0[i * 4 + j] = bf16(e0); pb1[i * 4 + j] = bf16(e1);\n"
     << "      }\n"
     << "      ls += simd_shuffle_xor(ls, ushort(1));\n"
     << "      ls += simd_shuffle_xor(ls, ushort(8));\n"
     << "      row_l[i] += ls;\n"
     << "    }\n"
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

// Register-tight M5 NAX 32x32 forward tile (2x16 query blocking per simdgroup):
// halves K/V/mask device reads while dropping cde33c8's live frag_f32 p arrays
// (~160 regs -> ~96 regs for D=32) and overlapping V loads with softmax ALU.
std::string MakeFwdV3Body(int D, bool qkvg, bool batched = false) {
  std::ostringstream ss;
  if (batched) {
    if (qkvg) {
      ss << "const int B = QKVG_shape[1], N = QKVG_shape[2], H = QKVG_shape[4];\n"
         << "const int hd = H * " << D << ";\n"
         << "const int ld = 4 * hd;\n";
    } else {
      ss << "const int B = Q_shape[1], N = Q_shape[2], H = Q_shape[3];\n"
         << "const int hd = H * " << D << ";\n"
         << "const int ld = hd;\n";
    }
    ss << "const int tb = int(threadgroup_position_in_grid.z);\n"
       << "const int t = tb / B;\n"
       << "const int b = tb - t * B;\n";
  } else {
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
       << "const int tb = b;\n";
  }
  ss << "const int h = int(threadgroup_position_in_grid.y);\n"
     << "const int q_block = int(threadgroup_position_in_grid.x);\n"
     << "const ushort lane = thread_index_in_simdgroup;\n"
     << "const ushort sg = simdgroup_index_in_threadgroup;\n"
     << "const int q0 = (q_block * " << kFwdWarps << " + int(sg)) * 32;\n"
     << "if (q0 >= N) return;\n"
     << "const int q1 = q0 + 16;\n"
     << "const bool has_q1 = (q1 < N);\n"
     << "const short2 sc = nax_coord(lane);\n";
  if (qkvg) {
    ss << "const long base_b = long(tb) * long(N) * long(ld) + long(h) * " << D << ";\n"
       << "const device bf16* Qp = QKVG + base_b;\n"
       << "const device bf16* Kp = QKVG + base_b + hd;\n"
       << "const device bf16* Vp = QKVG + base_b + 2 * hd;\n"
       << "const device bf16* Gatep = QKVG + base_b + 3 * hd;\n";
    if (batched) {
      ss << "const long gt = (gb_shape[0] == 1) ? 0 : long(t);\n"
         << "const device bf16* gbp = gb + (gt * long(H) + long(h)) * " << D << ";\n";
    } else {
      ss << "const device bf16* gbp = gb + long(h) * " << D << ";\n";
    }
    ss << "device bf16* Yp = Y + long(tb) * long(N) * long(hd) + long(h) * " << D << ";\n";
  } else {
    ss << "const long bh_off = long(tb) * long(N) * long(ld) + long(h) * " << D << ";\n"
       << "const device bf16* Qp = Q + bh_off;\n"
       << "const device bf16* Kp = K + bh_off;\n"
       << "const device bf16* Vp = V + bh_off;\n"
       << "device bf16* Yp = Y + bh_off;\n";
  }
  ss << "device float* Lp = L + (long(tb) * H + long(h)) * long(N) * 2;\n";
  if (batched) {
    ss << "const long mt = (mask_shape[0] == 1) ? 0 : long(t);\n"
       << "const long mb = (mask_shape[1] == 1) ? 0 : long(b);\n"
       << "const auto mp = mask + (mt * long(mask_shape[1]) + mb) * long(N);\n"
       << "const long bt = (bias_shape[0] == 1) ? 0 : long(t);\n"
       << "const auto bp = bias + (bt * long(H) + long(h)) * long(N) * long(N);\n";
  } else {
    ss << "const long mb = (mask_shape[0] == 1) ? 0 : long(b);\n"
       << "const auto mp = mask + mb * long(N);\n"
       << "const auto bp = bias + long(h) * long(N) * long(N);\n";
  }
  ss << "frag_bf16 qfa0, qfb0" << (D == 32 ? ", qfa1, qfb1" : "") << ";\n"
     << "const bool q_full = (q0 + 32 <= N);\n"
     << "const bool n_aligned4 = ((N & 3) == 0);\n"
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
     << "  frag_bf16 v00, v10" << (D == 32 ? ", v01, v11" : "") << ";\n"
     << "  if (k_full) {\n"
     << "    load_frag_vec(v00, Vp, k0, 0, ld, sc); load_frag_vec(v10, Vp, k0 + 16, 0, ld, sc);\n"
     << (D == 32 ? "    load_frag_vec(v01, Vp, k0, 16, ld, sc); load_frag_vec(v11, Vp, k0 + 16, 16, ld, sc);\n" : "")
     << "  } else {\n"
     << "    load_frag_rows(v00, Vp, k0, 0, N, ld, sc); load_frag_rows(v10, Vp, k0 + 16, 0, N, ld, sc);\n"
     << (D == 32 ? "    load_frag_rows(v01, Vp, k0, 16, N, ld, sc); load_frag_rows(v11, Vp, k0 + 16, 16, N, ld, sc);\n" : "")
     << "  }\n"
     << "  if (q_full && k_full) {\n"
     << "    const int c0b = k0 + sc.x, c1b = c0b + 16;\n"
     << "    float m0[4], m1[4];\n"
     << "    if (n_aligned4) {\n"
     << "      const bf16x4 m0v = *(const device bf16x4*)(mp + c0b);\n"
     << "      const bf16x4 m1v = *(const device bf16x4*)(mp + c1b);\n"
     << "      const bf16x4 ba00 = *(const device bf16x4*)(brow_a0 + c0b);\n"
     << "      const bf16x4 ba10 = *(const device bf16x4*)(brow_a1 + c0b);\n"
     << "      const bf16x4 ba01 = *(const device bf16x4*)(brow_a0 + c1b);\n"
     << "      const bf16x4 ba11 = *(const device bf16x4*)(brow_a1 + c1b);\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        m0[j] = float(m0v[j]); m1[j] = float(m1v[j]);\n"
     << "        sa0[0 + j] = clamp(sa0[0 + j] + m0[j] + float(ba00[j]), lo, hi);\n"
     << "        sa0[4 + j] = clamp(sa0[4 + j] + m0[j] + float(ba10[j]), lo, hi);\n"
     << "        sa1[0 + j] = clamp(sa1[0 + j] + m1[j] + float(ba01[j]), lo, hi);\n"
     << "        sa1[4 + j] = clamp(sa1[4 + j] + m1[j] + float(ba11[j]), lo, hi);\n"
     << "      }\n"
     << "    } else {\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        m0[j] = float(mp[c0b + j]); m1[j] = float(mp[c1b + j]);\n"
     << "        sa0[0 + j] = clamp(sa0[0 + j] + m0[j] + float(brow_a0[c0b + j]), lo, hi);\n"
     << "        sa0[4 + j] = clamp(sa0[4 + j] + m0[j] + float(brow_a1[c0b + j]), lo, hi);\n"
     << "        sa1[0 + j] = clamp(sa1[0 + j] + m1[j] + float(brow_a0[c1b + j]), lo, hi);\n"
     << "        sa1[4 + j] = clamp(sa1[4 + j] + m1[j] + float(brow_a1[c1b + j]), lo, hi);\n"
     << "      }\n"
     << "    }\n"
     << "    {\n"
     << "      float m_new[2] = {row_ma[0], row_ma[1]};\n"
     << "      row_max_reduce(sa0, sa1, m_new);\n"
     << "      frag_bf16 pba0, pba1;\n"
     << "      for (short i = 0; i < 2; ++i) {\n"
     << "        float mi = m_new[i];\n"
     << "        float ai = isinf(row_ma[i]) ? 0.0f : metal::precise::exp2((row_ma[i] - mi) * kLog2E);\n"
     << "        row_ma[i] = mi; row_la[i] *= ai;\n"
     << "        float ls = 0.0f;\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          ofa0[i * 4 + j] *= ai;\n"
     << (D == 32 ? "          ofa1[i * 4 + j] *= ai;\n" : "")
     << "          float e0 = metal::precise::exp2((sa0[i * 4 + j] - mi) * kLog2E);\n"
     << "          float e1 = metal::precise::exp2((sa1[i * 4 + j] - mi) * kLog2E);\n"
     << "          ls += e0 + e1;\n"
     << "          pba0[i * 4 + j] = bf16(e0); pba1[i * 4 + j] = bf16(e1);\n"
     << "        }\n"
     << "        ls += simd_shuffle_xor(ls, ushort(1));\n"
     << "        ls += simd_shuffle_xor(ls, ushort(8));\n"
     << "        row_la[i] += ls;\n"
     << "      }\n"
     << (D == 32
             ? "      nax_mma_16x32x16<false>(ofa0, ofa1, pba0, v00, v01);\n"
               "      nax_mma_16x32x16<false>(ofa0, ofa1, pba1, v10, v11);\n"
             : "      nax_mma_16x16x32<false>(ofa0, pba0, pba1, v00, v10);\n")
     << "    }\n"
     << "    if (n_aligned4) {\n"
     << "      const bf16x4 bb00 = *(const device bf16x4*)(brow_b0 + c0b);\n"
     << "      const bf16x4 bb10 = *(const device bf16x4*)(brow_b1 + c0b);\n"
     << "      const bf16x4 bb01 = *(const device bf16x4*)(brow_b0 + c1b);\n"
     << "      const bf16x4 bb11 = *(const device bf16x4*)(brow_b1 + c1b);\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        sb0[0 + j] = clamp(sb0[0 + j] + m0[j] + float(bb00[j]), lo, hi);\n"
     << "        sb0[4 + j] = clamp(sb0[4 + j] + m0[j] + float(bb10[j]), lo, hi);\n"
     << "        sb1[0 + j] = clamp(sb1[0 + j] + m1[j] + float(bb01[j]), lo, hi);\n"
     << "        sb1[4 + j] = clamp(sb1[4 + j] + m1[j] + float(bb11[j]), lo, hi);\n"
     << "      }\n"
     << "    } else {\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        sb0[0 + j] = clamp(sb0[0 + j] + m0[j] + float(brow_b0[c0b + j]), lo, hi);\n"
     << "        sb0[4 + j] = clamp(sb0[4 + j] + m0[j] + float(brow_b1[c0b + j]), lo, hi);\n"
     << "        sb1[0 + j] = clamp(sb1[0 + j] + m1[j] + float(brow_b0[c1b + j]), lo, hi);\n"
     << "        sb1[4 + j] = clamp(sb1[4 + j] + m1[j] + float(brow_b1[c1b + j]), lo, hi);\n"
     << "      }\n"
     << "    }\n"
     << "    {\n"
     << "      float m_new[2] = {row_mb[0], row_mb[1]};\n"
     << "      row_max_reduce(sb0, sb1, m_new);\n"
     << "      frag_bf16 pbb0, pbb1;\n"
     << "      for (short i = 0; i < 2; ++i) {\n"
     << "        float mi = m_new[i];\n"
     << "        float ai = isinf(row_mb[i]) ? 0.0f : metal::precise::exp2((row_mb[i] - mi) * kLog2E);\n"
     << "        row_mb[i] = mi; row_lb[i] *= ai;\n"
     << "        float ls = 0.0f;\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          ofb0[i * 4 + j] *= ai;\n"
     << (D == 32 ? "          ofb1[i * 4 + j] *= ai;\n" : "")
     << "          float e0 = metal::precise::exp2((sb0[i * 4 + j] - mi) * kLog2E);\n"
     << "          float e1 = metal::precise::exp2((sb1[i * 4 + j] - mi) * kLog2E);\n"
     << "          ls += e0 + e1;\n"
     << "          pbb0[i * 4 + j] = bf16(e0); pbb1[i * 4 + j] = bf16(e1);\n"
     << "        }\n"
     << "        ls += simd_shuffle_xor(ls, ushort(1));\n"
     << "        ls += simd_shuffle_xor(ls, ushort(8));\n"
     << "        row_lb[i] += ls;\n"
     << "      }\n"
     << (D == 32
             ? "      nax_mma_16x32x16<false>(ofb0, ofb1, pbb0, v00, v01);\n"
               "      nax_mma_16x32x16<false>(ofb0, ofb1, pbb1, v10, v11);\n"
             : "      nax_mma_16x16x32<false>(ofb0, pbb0, pbb1, v00, v10);\n")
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
     << "    {\n"
     << "      float m_new[2] = {row_ma[0], row_ma[1]};\n"
     << "      row_max_reduce(sa0, sa1, m_new);\n"
     << "      frag_bf16 pba0, pba1;\n"
     << "      for (short i = 0; i < 2; ++i) {\n"
     << "        float mi = m_new[i];\n"
     << "        float ai = (isinf(mi) || isinf(row_ma[i])) ? 0.0f : metal::precise::exp2((row_ma[i] - mi) * kLog2E);\n"
     << "        row_ma[i] = mi; row_la[i] *= ai;\n"
     << "        float ls = 0.0f;\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          ofa0[i * 4 + j] *= ai;\n"
     << (D == 32 ? "          ofa1[i * 4 + j] *= ai;\n" : "")
     << "          float e0 = (isinf(mi) || isinf(sa0[i * 4 + j])) ? 0.0f : metal::precise::exp2((sa0[i * 4 + j] - mi) * kLog2E);\n"
     << "          float e1 = (isinf(mi) || isinf(sa1[i * 4 + j])) ? 0.0f : metal::precise::exp2((sa1[i * 4 + j] - mi) * kLog2E);\n"
     << "          ls += e0 + e1;\n"
     << "          pba0[i * 4 + j] = bf16(e0); pba1[i * 4 + j] = bf16(e1);\n"
     << "        }\n"
     << "        ls += simd_shuffle_xor(ls, ushort(1));\n"
     << "        ls += simd_shuffle_xor(ls, ushort(8));\n"
     << "        row_la[i] += ls;\n"
     << "      }\n"
     << (D == 32
             ? "      nax_mma_16x32x16<false>(ofa0, ofa1, pba0, v00, v01);\n"
               "      nax_mma_16x32x16<false>(ofa0, ofa1, pba1, v10, v11);\n"
             : "      nax_mma_16x16x32<false>(ofa0, pba0, pba1, v00, v10);\n")
     << "    }\n"
     << "    if (has_q1) {\n"
     << "      float m_new[2] = {row_mb[0], row_mb[1]};\n"
     << "      row_max_reduce(sb0, sb1, m_new);\n"
     << "      frag_bf16 pbb0, pbb1;\n"
     << "      for (short i = 0; i < 2; ++i) {\n"
     << "        float mi = m_new[i];\n"
     << "        float ai = (isinf(mi) || isinf(row_mb[i])) ? 0.0f : metal::precise::exp2((row_mb[i] - mi) * kLog2E);\n"
     << "        row_mb[i] = mi; row_lb[i] *= ai;\n"
     << "        float ls = 0.0f;\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          ofb0[i * 4 + j] *= ai;\n"
     << (D == 32 ? "          ofb1[i * 4 + j] *= ai;\n" : "")
     << "          float e0 = (isinf(mi) || isinf(sb0[i * 4 + j])) ? 0.0f : metal::precise::exp2((sb0[i * 4 + j] - mi) * kLog2E);\n"
     << "          float e1 = (isinf(mi) || isinf(sb1[i * 4 + j])) ? 0.0f : metal::precise::exp2((sb1[i * 4 + j] - mi) * kLog2E);\n"
     << "          ls += e0 + e1;\n"
     << "          pbb0[i * 4 + j] = bf16(e0); pbb1[i * 4 + j] = bf16(e1);\n"
     << "        }\n"
     << "        ls += simd_shuffle_xor(ls, ushort(1));\n"
     << "        ls += simd_shuffle_xor(ls, ushort(8));\n"
     << "        row_lb[i] += ls;\n"
     << "      }\n"
     << (D == 32
             ? "      nax_mma_16x32x16<false>(ofb0, ofb1, pbb0, v00, v01);\n"
               "      nax_mma_16x32x16<false>(ofb0, ofb1, pbb1, v10, v11);\n"
             : "      nax_mma_16x16x32<false>(ofb0, pbb0, pbb1, v00, v10);\n")
     << "    }\n"
     << "  }\n"
     << "}\n";
  if (qkvg) {
    ss << "const bf16x4 gb0 = *(const device bf16x4*)(gbp + sc.x);\n"
       << (D == 32 ? "const bf16x4 gb1 = *(const device bf16x4*)(gbp + 16 + sc.x);\n" : "")
       << "frag_bf16 gtfa0" << (D == 32 ? ", gtfa1" : "") << ";\n"
       << "if (q_full) {\n"
       << "  load_frag_vec(gtfa0, Gatep, q0, 0, ld, sc);\n"
       << (D == 32 ? "  load_frag_vec(gtfa1, Gatep, q0, 16, ld, sc);\n" : "")
       << "} else {\n"
       << "  load_frag_rows(gtfa0, Gatep, q0, 0, N, ld, sc);\n"
       << (D == 32 ? "  load_frag_rows(gtfa1, Gatep, q0, 16, N, ld, sc);\n" : "")
       << "}\n"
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
       << "  if (q_full) {\n"
       << "    load_frag_vec(gtfb0, Gatep, q1, 0, ld, sc);\n"
       << (D == 32 ? "    load_frag_vec(gtfb1, Gatep, q1, 16, ld, sc);\n" : "")
       << "  } else {\n"
       << "    load_frag_rows(gtfb0, Gatep, q1, 0, N, ld, sc);\n"
       << (D == 32 ? "    load_frag_rows(gtfb1, Gatep, q1, 16, N, ld, sc);\n" : "")
       << "  }\n"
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

std::string MakeBwdDrowBody(int D, bool qkvg, bool batched = false) {
  std::ostringstream ss;
  if (!qkvg) {
    if (batched) {
      ss << "const uint T = uint(G_shape[0]), B = uint(G_shape[1]), N = uint(G_shape[2]), H = uint(G_shape[3]);\n"
         << "const uint total = T * B * N * H;\n"
         << "const uint idx = threadgroup_position_in_grid.x * 8u + simdgroup_index_in_threadgroup;\n"
         << "if (idx >= total) return;\n"
         << "const uint lane = thread_index_in_simdgroup;\n"
         << "const long base = long(idx) * " << D << ";\n"
         << "float v = (lane < " << D << "u) ? (float(G[base + lane]) * float(Y[base + lane])) : 0.0f;\n"
         << "float s = simd_sum(v);\n"
         << "if (lane == 0) {\n"
         << "  uint h = idx % H; uint tmp = idx / H; uint n = tmp % N; uint tb = tmp / N;\n"
         << "  D[(long(tb) * long(H) + long(h)) * long(N) + long(n)] = s;\n"
         << "}\n";
    } else {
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
    }
  } else {
    if (batched) {
      ss << "const uint T = uint(G_out_shape[0]), B = uint(G_out_shape[1]), N = uint(G_out_shape[2]), H = uint(G_out_shape[3]);\n"
         << "const uint total = T * B * N * H;\n"
         << "const uint idx = threadgroup_position_in_grid.x * 8u + simdgroup_index_in_threadgroup;\n"
         << "if (idx >= total) return;\n"
         << "const uint lane = thread_index_in_simdgroup;\n"
         << "const uint h = idx % H; const uint tbn = idx / H;\n"
         << "const uint n = tbn % N; const uint tb = tbn / N;\n"
         << "const uint gt = (gb_shape[0] == 1) ? 0u : (tb / B);\n"
         << "const long base = long(idx) * " << D << ";\n"
         << "const long hd = long(H) * " << D << ";\n"
         << "const long g_off = long(tbn) * 4 * hd + 3 * hd + long(h) * " << D << ";\n"
         << "const long gb_off = (long(gt) * long(H) + long(h)) * " << D << ";\n"
         << "float v = 0.0f;\n"
         << "if (lane < " << D << "u) {\n"
         << "  float go = float(G_out[base + lane]);\n"
         << "  float yg = float(Y_gated[base + lane]);\n"
         << "  float gt_v = float(QKVG[g_off + lane]) + float(gb[gb_off + lane]);\n"
         << "  float sg = 1.0f / (1.0f + metal::precise::exp(-gt_v));\n"
         << "  v = go * yg;\n"
         << "  G_attn[base + lane] = bfloat16_t(go * sg);\n"
         << "  dGate[base + lane] = bfloat16_t(v * (1.0f - sg));\n"
         << "}\n"
         << "float s = simd_sum(v);\n"
         << "if (lane == 0) {\n"
         << "  D[(long(tb) * long(H) + long(h)) * long(N) + long(n)] = s;\n"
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
         << "  float sg = 1.0f / (1.0f + metal::precise::exp(-gt));\n"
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
  }
  return ss.str();
}

// NAX Backward dQ + dBias:
// db_o_n2=true:  bounded fixed-slab O(N^2) FP32 dBslab[T?, S, H, N, N] via contiguous
//                batch-group loop per slab (zero atomics, 100% deterministic FP32),
//                with vectorized RMW + top-of-loop dBp prefetch.
// db_o_n2=false: legacy fbc4 O(N^3) BF16 dBpart[T?, nbg, H, N, N] (1 bg per TG, vectorized).
// batched=true adds outer trajectory axis T (independent mask[t], bias[t], dBslab[t]).
// direct_pack4=true (qkvg only) writes dQ into dQKVG slot 0 and copies dGate into slot 3.
std::string MakeBwdDqBody(int D, bool qkvg, bool db_o_n2,
                          bool batched = false, bool direct_pack4 = false,
                          bool emit_smem_decl = true) {
  constexpr int kVecN = 4;
  constexpr int kSmemVec4s = (kBgWarps * 512) / 4;
  const bool use_slabs_tpl = db_o_n2 && (batched || direct_pack4);
  std::ostringstream ss;
  if (batched) {
    if (qkvg) {
      ss << "const int T = QKVG_shape[0], B = QKVG_shape[1], N = QKVG_shape[2], H = QKVG_shape[4];\n"
         << "const int hd = H * " << D << "; const int ld = 4 * hd;\n";
    } else {
      ss << "const int T = Q_shape[0], B = Q_shape[1], N = Q_shape[2], H = Q_shape[3];\n"
         << "const int hd = H * " << D << "; const int ld = hd;\n";
    }
    ss << "(void)T;\n";
  } else {
    if (qkvg) {
      ss << "const int B = QKVG_shape[0], N = QKVG_shape[1], H = QKVG_shape[3];\n"
         << "const int hd = H * " << D << "; const int ld = 4 * hd;\n";
    } else {
      ss << "const int B = Q_shape[0], N = Q_shape[1], H = Q_shape[2];\n"
         << "const int hd = H * " << D << "; const int ld = hd;\n";
    }
  }
  ss << "const int q0 = int(threadgroup_position_in_grid.x) * 16;\n"
     << "const int h = int(threadgroup_position_in_grid.y);\n"
     << "const int z_id = int(threadgroup_position_in_grid.z);\n"
     << "const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;\n"
     << "const uint tid = uint(sg) * 32u + uint(lane);\n"
     << "const short2 sc = nax_coord(lane);\n";
  if (db_o_n2) {
    ss << "const long nbg = (long(B) + " << (kBgWarps - 1) << ") / " << kBgWarps << ";\n"
       << "const long S = " << (use_slabs_tpl ? "long(SLABS)" : "long(threadgroups_per_grid.z)") << ";\n";
    if (batched) {
      ss << "const int t = z_id / int(S);\n"
         << "const int slab = z_id - t * int(S);\n"
         << "const long bt = (bias_shape[0] == 1) ? 0 : long(t);\n"
         << "const auto bp = bias + (bt * long(H) + long(h)) * long(N) * long(N);\n"
         << "device float* dBp = dBslab + ((long(t) * S + long(slab)) * long(H) + long(h)) * long(N) * long(N);\n";
    } else {
      ss << "const int slab = z_id;\n"
         << "const auto bp = bias + long(h) * long(N) * long(N);\n"
         << "device float* dBp = dBslab + (long(slab) * long(H) + long(h)) * long(N) * long(N);\n";
    }
    ss << "const int bg_begin = int((long(slab) * nbg) / S);\n"
       << "const int bg_end = int(((long(slab) + 1) * nbg) / S);\n";
  } else {
    if (batched) {
      ss << "const long nbg = (long(B) + " << (kBgWarps - 1) << ") / " << kBgWarps << ";\n"
         << "const int t = z_id / int(nbg);\n"
         << "const int slab = z_id - t * int(nbg);\n"
         << "const long bt = (bias_shape[0] == 1) ? 0 : long(t);\n"
         << "const auto bp = bias + (bt * long(H) + long(h)) * long(N) * long(N);\n"
         << "device bf16* dBp = dBpart + ((long(t) * nbg + long(slab)) * long(H) + long(h)) * long(N) * long(N);\n";
    } else {
      ss << "const int slab = z_id;\n"
         << "const auto bp = bias + long(h) * long(N) * long(N);\n"
         << "device bf16* dBp = dBpart + (long(slab) * long(H) + long(h)) * long(N) * long(N);\n";
    }
    ss << "const int bg_begin = slab, bg_end = slab + 1;\n";
  }
  ss << "const bool q_full = (q0 + 16 <= N);\n"
     << "const bool n_aligned4 = ((N & 3) == 0);\n"
     << "const bool db_align_ok = n_aligned4;\n"
     << "const int r0 = q0 + sc.y, r1 = r0 + 8;\n"
     << "const bool r0_in = (r0 < N), r1_in = (r1 < N);\n"
     << "const auto brow0 = bp + long(r0_in ? r0 : 0) * long(N);\n"
     << "const auto brow1 = bp + long(r1_in ? r1 : 0) * long(N);\n"
     << "const float lo = -1.0e8f, hi = 1.0e8f; const int smem_base4 = int(sg) * 128;\n"
     << "const int db_row_l = int(tid >> 3);\n"
     << "const int db_col_l = int(tid & 7u) * 4;\n"
     << "const int db_gr = q0 + db_row_l;\n"
     << "const bool db_gr_ok = (db_gr < N);\n";
  if (emit_smem_decl) {
    ss << "threadgroup float4 ds_smem4[" << kSmemVec4s << "];\n";
  }
  ss << "for (int bg = bg_begin; bg < bg_end; ++bg) {\n";
  if (db_o_n2) {
    ss << "  const bool first_bg = (bg == bg_begin);\n";
  }
  ss << "  const int b = bg * " << kBgWarps << " + int(sg);\n"
     << "  const bool b_ok = (b < B);\n"
     << "  const int b_clamped = b_ok ? b : 0;\n";
  if (batched) {
    ss << "  const long tb = long(t) * long(B) + long(b_clamped);\n";
  } else {
    ss << "  const long tb = long(b_clamped);\n";
  }
  ss << "  const long bh_hd = tb * long(N) * long(hd) + long(h) * " << D << ";\n"
     << "  const long bhn_off = (tb * H + long(h)) * long(N);\n";
  if (qkvg) {
    ss << "  const long base_b = tb * long(N) * long(ld) + long(h) * " << D << ";\n"
       << "  const device bf16* Qp = QKVG + base_b;\n"
       << "  const device bf16* Kp = QKVG + base_b + hd;\n"
       << "  const device bf16* Vp = QKVG + base_b + 2 * hd;\n";
  } else {
    ss << "  const device bf16* Qp = Q + bh_hd;\n"
       << "  const device bf16* Kp = K + bh_hd;\n"
       << "  const device bf16* Vp = V + bh_hd;\n";
  }
  ss << "  const device bf16* Gp = G + bh_hd;\n";
  if (direct_pack4) {
    ss << "  device bf16* dQp = dQKVG + base_b;\n"
       << "  device bf16* dGp = dQKVG + base_b + 3 * hd;\n"
       << "  const device bf16* dGatep = dGate + bh_hd;\n";
  } else {
    ss << "  device bf16* dQp = dQ + bh_hd;\n";
  }
  ss << "  const auto Lp = L + bhn_off * 2; const auto Dp = D + bhn_off;\n";
  if (batched) {
    ss << "  const long mt = (mask_shape[0] == 1) ? 0 : long(t);\n"
       << "  const long mb = (mask_shape[1] == 1) ? 0 : long(b_clamped);\n"
       << "  const auto mp = mask + (mt * long(mask_shape[1]) + mb) * long(N);\n";
  } else {
    ss << "  const long mb = (mask_shape[0] == 1) ? 0 : long(b_clamped);\n"
       << "  const auto mp = mask + mb * long(N);\n";
  }
  ss << "  frag_bf16 qf0, gf0" << (D == 32 ? ", qf1, gf1" : "") << ";\n"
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
     << "    const int db_gc = k0 + db_col_l;\n"
     << "    const bool db_vec_ok = db_align_ok && k_full && db_gr_ok;\n"
     << "    const long db_off = long(db_gr) * long(N) + db_gc;\n";
  if (db_o_n2) {
    ss << "    // Prefetch previous slab value at top of tile to overlap DRAM/L2 read with MMAs.\n"
       << "    float4 db_prev = float4(0.0f);\n"
       << "    if (!first_bg && db_vec_ok) {\n"
       << "      db_prev = *(const device float4*)(dBp + db_off);\n"
       << "    }\n";
  }
  ss << "    if (b_ok) {\n"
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
     << "      if (q_full && k_full) {\n"
     << "        const int c0b = k0 + sc.x, c1b = c0b + 16;\n"
     << "        float m0[4], m1[4], b00f[4], b10f[4], b01f[4], b11f[4];\n"
     << "        if (n_aligned4) {\n"
     << "          const bf16x4 m0v = *(const device bf16x4*)(mp + c0b);\n"
     << "          const bf16x4 m1v = *(const device bf16x4*)(mp + c1b);\n"
     << "          const bf16x4 b00 = *(const device bf16x4*)(brow0 + c0b);\n"
     << "          const bf16x4 b10 = *(const device bf16x4*)(brow1 + c0b);\n"
     << "          const bf16x4 b01 = *(const device bf16x4*)(brow0 + c1b);\n"
     << "          const bf16x4 b11 = *(const device bf16x4*)(brow1 + c1b);\n"
     << "          for (short j = 0; j < 4; ++j) {\n"
     << "            m0[j] = float(m0v[j]); m1[j] = float(m1v[j]);\n"
     << "            b00f[j] = float(b00[j]); b10f[j] = float(b10[j]);\n"
     << "            b01f[j] = float(b01[j]); b11f[j] = float(b11[j]);\n"
     << "          }\n"
     << "        } else {\n"
     << "          for (short j = 0; j < 4; ++j) {\n"
     << "            m0[j] = float(mp[c0b + j]); m1[j] = float(mp[c1b + j]);\n"
     << "            b00f[j] = float(brow0[c0b + j]); b10f[j] = float(brow1[c0b + j]);\n"
     << "            b01f[j] = float(brow0[c1b + j]); b11f[j] = float(brow1[c1b + j]);\n"
     << "          }\n"
     << "        }\n"
     << "        for (short i = 0; i < 2; ++i) {\n"
     << "          float lm = lm_row[i], li = li_row[i], di = d_row[i];\n"
     << "          int sr_off4 = smem_base4 + (sc.y + i * 8) * 8 + (sc.x >> 2);\n"
     << "          float4 fsv0 = float4(0.0f), fsv1 = float4(0.0f);\n"
     << "          if (li > 0.0f) {\n"
     << "            for (short j = 0; j < 4; ++j) {\n"
     << "              float bv0 = (i == 0) ? b00f[j] : b10f[j];\n"
     << "              float bv1 = (i == 0) ? b01f[j] : b11f[j];\n"
     << "              float z0 = s0[i * 4 + j] + m0[j] + bv0; float c0 = clamp(z0, lo, hi);\n"
     << "              float cd0 = (z0 > lo && z0 < hi) ? 1.0f : ((z0 == lo || z0 == hi) ? 0.5f : 0.0f);\n"
     << "              fsv0[j] = (metal::precise::exp2((c0 - lm) * kLog2E) * li) * (dp0[i * 4 + j] - di) * cd0;\n"
     << "              float z1 = s1[i * 4 + j] + m1[j] + bv1; float c1 = clamp(z1, lo, hi);\n"
     << "              float cd1 = (z1 > lo && z1 < hi) ? 1.0f : ((z1 == lo || z1 == hi) ? 0.5f : 0.0f);\n"
     << "              fsv1[j] = (metal::precise::exp2((c1 - lm) * kLog2E) * li) * (dp1[i * 4 + j] - di) * cd1;\n"
     << "              ds0[i * 4 + j] = bf16(fsv0[j]); ds1[i * 4 + j] = bf16(fsv1[j]);\n"
     << "            }\n"
     << "          } else {\n"
     << "            for (short j = 0; j < 4; ++j) { ds0[i * 4 + j] = bf16(0.0f); ds1[i * 4 + j] = bf16(0.0f); }\n"
     << "          }\n"
     << "          ds_smem4[sr_off4] = fsv0;\n"
     << "          ds_smem4[sr_off4 + 4] = fsv1;\n"
     << "        }\n"
     << "      } else {\n"
     << "        for (short i = 0; i < 2; ++i) {\n"
     << "          bool rok = (i == 0) ? r0ok : r1ok; float lm = lm_row[i], li = li_row[i], di = d_row[i];\n"
     << "          const auto brow = (i == 0) ? brow0 : brow1;\n"
     << "          int sr_off4 = smem_base4 + (sc.y + i * 8) * 8 + (sc.x >> 2);\n"
     << "          float4 fsv0 = float4(0.0f), fsv1 = float4(0.0f);\n"
     << "          for (short j = 0; j < 4; ++j) {\n"
     << "            int c0 = k0 + sc.x + j, c1 = c0 + 16; float dsv0 = 0.0f, dsv1 = 0.0f;\n"
     << "            if (rok && c0 < N && li > 0.0f) {\n"
     << "              float z = s0[i * 4 + j] + float(mp[c0]) + float(brow[c0]); float c = clamp(z, lo, hi);\n"
     << "              float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "              dsv0 = (metal::precise::exp2((c - lm) * kLog2E) * li) * (dp0[i * 4 + j] - di) * cd;\n"
     << "            }\n"
     << "            if (rok && c1 < N && li > 0.0f) {\n"
     << "              float z = s1[i * 4 + j] + float(mp[c1]) + float(brow[c1]); float c = clamp(z, lo, hi);\n"
     << "              float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "              dsv1 = (metal::precise::exp2((c - lm) * kLog2E) * li) * (dp1[i * 4 + j] - di) * cd;\n"
     << "            }\n"
     << "            ds0[i * 4 + j] = bf16(dsv0); ds1[i * 4 + j] = bf16(dsv1);\n"
     << "            fsv0[j] = dsv0; fsv1[j] = dsv1;\n"
     << "          }\n"
     << "          ds_smem4[sr_off4] = fsv0;\n"
     << "          ds_smem4[sr_off4 + 4] = fsv1;\n"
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
     << "        int sr_off4 = smem_base4 + (sc.y + i * 8) * 8 + (sc.x >> 2);\n"
     << "        ds_smem4[sr_off4] = float4(0.0f);\n"
     << "        ds_smem4[sr_off4 + 4] = float4(0.0f);\n"
     << "      }\n"
     << "    }\n"
     << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "    const int d4 = int(tid);\n"
     << "    float4 sum = (ds_smem4[d4] + ds_smem4[d4 + 128]) + (ds_smem4[d4 + 256] + ds_smem4[d4 + 384]);\n"
     << "    if (db_vec_ok) {\n";
  if (db_o_n2) {
    ss << "      *(device float4*)(dBp + db_off) = first_bg ? sum : (db_prev + sum);\n";
  } else {
    ss << "      *(device bf16x4*)(dBp + db_off) = bf16x4(bf16(sum.x), bf16(sum.y), bf16(sum.z), bf16(sum.w));\n";
  }
  ss << "    } else if (db_gr_ok) {\n"
     << "      for (short j = 0; j < " << kVecN << "; ++j) {\n"
     << "        int gc = db_gc + j;\n"
     << "        if (gc < N) {\n"
     << "          const long off = long(db_gr) * long(N) + gc;\n";
  if (db_o_n2) {
    ss << "          if (first_bg) dBp[off] = sum[j]; else dBp[off] += sum[j];\n";
  } else {
    ss << "          dBp[off] = bf16(sum[j]);\n";
  }
  ss << "        }\n"
     << "      }\n"
     << "    }\n"
     << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
  ss << "  }\n"
     << "  if (b_ok) {\n"
     << "    store_frag_rows(dqf0, dQp, q0, 0, N, " << (direct_pack4 ? "ld" : "hd") << ", sc);\n"
     << (D == 32 ? (std::string("    store_frag_rows(dqf1, dQp, q0, 16, N, ") + (direct_pack4 ? "ld" : "hd") + ", sc);\n") : "");
  if (direct_pack4) {
    ss << "    copy_tile_bf16_rows(dGatep, dGp, q0, 0, N, hd, ld, sc);\n"
       << (D == 32 ? "    copy_tile_bf16_rows(dGatep, dGp, q0, 16, N, hd, ld, sc);\n" : "");
  }
  ss << "  }\n"
     << "}\n";
  return ss.str();
}

std::string MakeBwdDkvBody(int D, bool qkvg, bool batched = false,
                          bool direct_pack4 = false, int dkv_warps = kDkvWarps) {
  std::ostringstream ss;
  if (batched) {
    if (qkvg) {
      ss << "const int " << (direct_pack4 ? "T = QKVG_shape[0], " : "")
         << "B = QKVG_shape[1], N = QKVG_shape[2], H = QKVG_shape[4];\n"
         << "const int hd = H * " << D << "; const int ld = 4 * hd;\n";
    } else {
      ss << "const int B = Q_shape[1], N = Q_shape[2], H = Q_shape[3];\n"
         << "const int hd = H * " << D << "; const int ld = hd;\n";
    }
  } else {
    if (qkvg) {
      ss << "const int B = QKVG_shape[0], N = QKVG_shape[1], H = QKVG_shape[3];\n"
         << "const int hd = H * " << D << "; const int ld = 4 * hd;\n";
    } else {
      ss << "const int B = Q_shape[0], N = Q_shape[1], H = Q_shape[2];\n"
         << "const int hd = H * " << D << "; const int ld = hd;\n";
    }
  }
  ss << "const int h = int(threadgroup_position_in_grid.y);\n"
     << "const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;\n";
  if (direct_pack4) {
    ss << "const int nq16 = (N + 15) / 16;\n"
       << "const int dkv_z = int(threadgroup_position_in_grid.z) - gz_dq;\n"
       << "const int dkv_warp = (dkv_z * nq16 + int(threadgroup_position_in_grid.x)) * " << dkv_warps << " + int(sg);\n"
       << "const int tb_total = " << (batched ? "(T * B)" : "B") << ";\n"
       << "if (dkv_warp >= tb_total * nq16) return;\n"
       << "const int tb = dkv_warp / nq16;\n"
       << "const int k0 = (dkv_warp - tb * nq16) * 16;\n";
    if (batched) {
      ss << "const int t = tb / B;\n"
         << "const int b = tb - t * B;\n";
    } else {
      ss << "const int b = tb;\n";
    }
  } else {
    if (batched) {
      ss << "const int tb = int(threadgroup_position_in_grid.z);\n"
         << "const int t = tb / B;\n"
         << "const int b = tb - t * B;\n";
    } else {
      ss << "const int b = int(threadgroup_position_in_grid.z);\n"
         << "const int tb = b;\n"
         << "(void)B;\n";
    }
    ss << "const int k_block = int(threadgroup_position_in_grid.x);\n"
       << "const int k0 = (k_block * " << dkv_warps << " + int(sg)) * 16; if (k0 >= N) return;\n";
  }
  ss << "const short2 sc = nax_coord(lane);\n"
     << "const long bh_hd = long(tb) * long(N) * long(hd) + long(h) * " << D << ";\n"
     << "const long bhn_off = (long(tb) * H + long(h)) * long(N);\n";
  if (qkvg) {
    ss << "const long base_b = long(tb) * long(N) * long(ld) + long(h) * " << D << ";\n"
       << "const device bf16* Qp = QKVG + base_b;\n"
       << "const device bf16* Kp = QKVG + base_b + hd;\n"
       << "const device bf16* Vp = QKVG + base_b + 2 * hd;\n";
  } else {
    ss << "const device bf16* Qp = Q + bh_hd;\n"
       << "const device bf16* Kp = K + bh_hd;\n"
       << "const device bf16* Vp = V + bh_hd;\n";
  }
  ss << "const device bf16* Gp = G + bh_hd;\n";
  if (direct_pack4) {
    ss << "device bf16* dKp = dQKVG + base_b + hd;\n"
       << "device bf16* dVp = dQKVG + base_b + 2 * hd;\n";
  } else {
    ss << "device bf16* dKp = dK + bh_hd; device bf16* dVp = dV + bh_hd;\n";
  }
  ss << "const auto Lp = L + bhn_off * 2; const auto Dp = D + bhn_off;\n";
  if (batched) {
    ss << "const long mt = (mask_shape[0] == 1) ? 0 : long(t);\n"
       << "const long mb = (mask_shape[1] == 1) ? 0 : long(b);\n"
       << "const auto mp = mask + (mt * long(mask_shape[1]) + mb) * long(N);\n"
       << "const long bt = (biasT_shape[0] == 1) ? 0 : long(t);\n"
       << "const auto btp = biasT + (bt * long(H) + long(h)) * long(N) * long(N);\n";
  } else {
    ss << "const long mb = (mask_shape[0] == 1) ? 0 : long(b);\n"
       << "const auto mp = mask + mb * long(N);\n"
       << "const auto btp = biasT + long(h) * long(N) * long(N);\n";
  }
  ss << "frag_bf16 kf0, vf0" << (D == 32 ? ", kf1, vf1" : "") << ";\n"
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
     << "const bool n_aligned4 = ((N & 3) == 0);\n"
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
     << "  if (k_full && q_full) {\n"
     << "    const int c0b = q0 + sc.x, c1b = c0b + 16;\n"
     << "    float lm0[4], li0[4], d0[4], lm1[4], li1[4], d1[4];\n"
     << "    for (short j = 0; j < 4; ++j) {\n"
     << "      float2 lv0 = *(const device float2*)(Lp + 2 * (c0b + j));\n"
     << "      float2 lv1 = *(const device float2*)(Lp + 2 * (c1b + j));\n"
     << "      lm0[j] = lv0.x; li0[j] = lv0.y;\n"
     << "      lm1[j] = lv1.x; li1[j] = lv1.y;\n"
     << "    }\n"
     << "    float bt00f[4], bt10f[4], bt01f[4], bt11f[4];\n"
     << "    if (n_aligned4) {\n"
     << "      float4 dv0 = *(const device float4*)(Dp + c0b);\n"
     << "      float4 dv1 = *(const device float4*)(Dp + c1b);\n"
     << "      const bf16x4 bt00 = *(const device bf16x4*)(btrow0 + c0b);\n"
     << "      const bf16x4 bt10 = *(const device bf16x4*)(btrow1 + c0b);\n"
     << "      const bf16x4 bt01 = *(const device bf16x4*)(btrow0 + c1b);\n"
     << "      const bf16x4 bt11 = *(const device bf16x4*)(btrow1 + c1b);\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        d0[j] = dv0[j]; d1[j] = dv1[j];\n"
     << "        bt00f[j] = float(bt00[j]); bt10f[j] = float(bt10[j]);\n"
     << "        bt01f[j] = float(bt01[j]); bt11f[j] = float(bt11[j]);\n"
     << "      }\n"
     << "    } else {\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        d0[j] = Dp[c0b + j]; d1[j] = Dp[c1b + j];\n"
     << "        bt00f[j] = float(btrow0[c0b + j]); bt10f[j] = float(btrow1[c0b + j]);\n"
     << "        bt01f[j] = float(btrow0[c1b + j]); bt11f[j] = float(btrow1[c1b + j]);\n"
     << "      }\n"
     << "    }\n"
     << "    for (short i = 0; i < 2; ++i) {\n"
     << "      float mki = mk[i];\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        if (li0[j] > 0.0f) {\n"
     << "          float bv = (i == 0) ? bt00f[j] : bt10f[j];\n"
     << "          float z = st0[i * 4 + j] + mki + bv; float c = clamp(z, lo, hi);\n"
     << "          float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "          float p = metal::precise::exp2((c - lm0[j]) * kLog2E) * li0[j];\n"
     << "          pt0[i * 4 + j] = bf16(p); dst0[i * 4 + j] = bf16(p * (dpt0[i * 4 + j] - d0[j]) * cd);\n"
     << "        } else { pt0[i * 4 + j] = bf16(0.0f); dst0[i * 4 + j] = bf16(0.0f); }\n"
     << "        if (li1[j] > 0.0f) {\n"
     << "          float bv = (i == 0) ? bt01f[j] : bt11f[j];\n"
     << "          float z = st1[i * 4 + j] + mki + bv; float c = clamp(z, lo, hi);\n"
     << "          float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "          float p = metal::precise::exp2((c - lm1[j]) * kLog2E) * li1[j];\n"
     << "          pt1[i * 4 + j] = bf16(p); dst1[i * 4 + j] = bf16(p * (dpt1[i * 4 + j] - d1[j]) * cd);\n"
     << "        } else { pt1[i * 4 + j] = bf16(0.0f); dst1[i * 4 + j] = bf16(0.0f); }\n"
     << "      }\n"
     << "    }\n"
     << "  } else {\n"
     << "    float lm0[4], li0[4], d0[4], lm1[4], li1[4], d1[4];\n"
     << "    for (short j = 0; j < 4; ++j) {\n"
     << "      int cq0 = q0 + sc.x + j, cq1 = cq0 + 16;\n"
     << "      if (cq0 < N) { float2 lv0 = *(const device float2*)(Lp + 2 * cq0); lm0[j] = lv0.x; li0[j] = lv0.y; d0[j] = Dp[cq0]; }\n"
     << "      else { lm0[j] = -INFINITY; li0[j] = 0.0f; d0[j] = 0.0f; }\n"
     << "      if (cq1 < N) { float2 lv1 = *(const device float2*)(Lp + 2 * cq1); lm1[j] = lv1.x; li1[j] = lv1.y; d1[j] = Dp[cq1]; }\n"
     << "      else { lm1[j] = -INFINITY; li1[j] = 0.0f; d1[j] = 0.0f; }\n"
     << "    }\n"
     << "    for (short i = 0; i < 2; ++i) {\n"
     << "      bool kok = (i == 0) ? kr0ok : kr1ok; float mki = mk[i];\n"
     << "      const auto btrow = (i == 0) ? btrow0 : btrow1;\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        int cq0 = q0 + sc.x + j, cq1 = cq0 + 16;\n"
     << "        if (kok && cq0 < N && li0[j] > 0.0f) {\n"
     << "          float z = st0[i * 4 + j] + mki + float(btrow[cq0]); float c = clamp(z, lo, hi);\n"
     << "          float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "          float p = metal::precise::exp2((c - lm0[j]) * kLog2E) * li0[j];\n"
     << "          pt0[i * 4 + j] = bf16(p); dst0[i * 4 + j] = bf16(p * (dpt0[i * 4 + j] - d0[j]) * cd);\n"
     << "        } else { pt0[i * 4 + j] = bf16(0.0f); dst0[i * 4 + j] = bf16(0.0f); }\n"
     << "        if (kok && cq1 < N && li1[j] > 0.0f) {\n"
     << "          float z = st1[i * 4 + j] + mki + float(btrow[cq1]); float c = clamp(z, lo, hi);\n"
     << "          float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "          float p = metal::precise::exp2((c - lm1[j]) * kLog2E) * li1[j];\n"
     << "          pt1[i * 4 + j] = bf16(p); dst1[i * 4 + j] = bf16(p * (dpt1[i * 4 + j] - d1[j]) * cd);\n"
     << "        } else { pt1[i * 4 + j] = bf16(0.0f); dst1[i * 4 + j] = bf16(0.0f); }\n"
     << "      }\n"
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
     << "store_frag_rows(dkf0, dKp, k0, 0, N, " << (direct_pack4 ? "ld" : "hd") << ", sc);\n"
     << "store_frag_rows(dvf0, dVp, k0, 0, N, " << (direct_pack4 ? "ld" : "hd") << ", sc);\n"
     << (D == 32
             ? (std::string("store_frag_rows(dkf1, dKp, k0, 16, N, ") + (direct_pack4 ? "ld" : "hd") +
                ", sc);\nstore_frag_rows(dvf1, dVp, k0, 16, N, " + (direct_pack4 ? "ld" : "hd") + ", sc);\n")
             : "");
  return ss.str();
}

// Combined single-dispatch NAX QKVG backward writing dQKVG directly:
// tg_z < gz_dq runs dq writing dQKVG slots {0, 3} + dBslab/dBpart,
// and tg_z >= gz_dq runs dkv writing dQKVG slots {1, 2}.
// Slots {0, 3} and {1, 2} are 100% disjoint (>= 32 bytes apart), zero races,
// zero GetPack4Kernel(), zero separate dQ/dK/dV allocations.
std::string MakeNaxDirectPack4Body(int D, bool db_o_n2, bool batched) {
  constexpr int kSmemVec4s = (kBgWarps * 512) / 4;
  std::ostringstream ss;
  ss << "threadgroup float4 ds_smem4[" << kSmemVec4s << "];\n";
  if (batched) {
    ss << "const int T_top = QKVG_shape[0];\n";
  }
  if (db_o_n2) {
    ss << "const int gz_dq = " << (batched ? "(T_top * int(SLABS))" : "int(SLABS)") << ";\n";
  } else {
    ss << "const int B_top = " << (batched ? "QKVG_shape[1]" : "QKVG_shape[0]") << ";\n"
       << "const int nbg_top = (B_top + " << (kBgWarps - 1) << ") / " << kBgWarps << ";\n"
       << "const int gz_dq = " << (batched ? "(T_top * nbg_top)" : "nbg_top") << ";\n";
  }
  ss << "const int tg_z_top = int(threadgroup_position_in_grid.z);\n"
     << "if (tg_z_top < gz_dq) {\n"
     << MakeBwdDqBody(D, /*qkvg=*/true, db_o_n2, batched,
                      /*direct_pack4=*/true, /*emit_smem_decl=*/false)
     << "} else {\n"
     << MakeBwdDkvBody(D, /*qkvg=*/true, batched, /*direct_pack4=*/true, kBgWarps)
     << "}\n";
  return ss.str();
}

// ============================================================================
// Zero-Copy CommandEncoder QKVG Backward Primitive (M5+ Metal 4 NAX)
// ============================================================================
// Keeps Drow, biasT_tiled, dq_direct, dkv_direct, and dBias_reduce as SEPARATE
// lean-register Metal kernels on ONE CommandEncoder, writing disjoint slices of
// a single packed dQKVG[T?,B,N,4,H,D] output buffer:
//   - Drow_direct  -> dQKVG slot 3 (dGate) + G_attn + Drow
//   - biasT_tiled  -> biasT[Tb,H,N,N] (coalesced 16x16 tiled transpose)
//   - dq_direct    -> dQKVG slot 0 (dQ) + FP32 dBslab[T?,S,H,N,N]
//   - dkv_direct   -> dQKVG slots 1, 2 (dK, dV)
//   - dBias_reduce -> dBias[T?,H,N,N]
// Eliminates GetPack4Kernel (840 MB @ N=640), dGate temp (210 MB), dQ/dK/dV
// temps (315 MB), MLX biasT dispatch overhead, and direct_pack4 register bloat.

struct FlashBwdParams {
  int32_t T;
  int32_t B;
  int32_t N;
  int32_t N_pad;
  int32_t H;
  int32_t S;
  int32_t mask_t_one;
  int32_t mask_b_one;
  int32_t bias_t_one;
  int32_t gb_t_one;
  int32_t mask_aligned4;
  int32_t write_bias_p;
};

inline void MtlSetPso(MTL::ComputeCommandEncoder* raw,
                      MTL::ComputePipelineState* pso) {
  static SEL sel = sel_registerName("setComputePipelineState:");
  reinterpret_cast<void (*)(void*, SEL, void*)>(objc_msgSend)(raw, sel, pso);
}

inline void MtlSetBytes(MTL::ComputeCommandEncoder* raw, const void* data,
                        size_t len, unsigned long idx) {
  static SEL sel = sel_registerName("setBytes:length:atIndex:");
  reinterpret_cast<void (*)(void*, SEL, const void*, unsigned long,
                            unsigned long)>(objc_msgSend)(
      raw, sel, data, static_cast<unsigned long>(len), idx);
}

MTL::ComputePipelineState* GetFlashCopyPso(mx::Stream s, bool is_u32) {
  static MTL::ComputePipelineState* cache[2] = {};
  static std::mutex mu;
  const int idx = is_u32 ? 1 : 0;
  std::lock_guard<std::mutex> lock(mu);
  if (!cache[idx]) {
    auto& dev = mx::metal::device(s.device);
    static const char* kCopyMsl = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void fbc_copy_u16(const device ushort* src [[buffer(0)]],
                         device ushort* dst [[buffer(1)]],
                         constant ulong& count [[buffer(2)]],
                         uint tid [[thread_position_in_grid]]) {
  if (ulong(tid) < count) dst[tid] = src[tid];
}
kernel void fbc_copy_u32(const device uint* src [[buffer(0)]],
                         device uint* dst [[buffer(1)]],
                         constant ulong& count [[buffer(2)]],
                         uint tid [[thread_position_in_grid]]) {
  if (ulong(tid) < count) dst[tid] = src[tid];
}
)MSL";
    mx::CompileOptions opts;
    opts.math_mode = mx::MathMode::Safe;
    MTL::Library* lib = dev.get_library(
        "fbc_align_copy_v1", opts, []() { return std::string(kCopyMsl); });
    cache[0] = dev.get_kernel("fbc_copy_u16", lib);
    cache[1] = dev.get_kernel("fbc_copy_u32", lib);
  }
  return cache[idx];
}

// Runtime encoder-local alignment copy (handles MLX 0.32 lazy mx::copy keeping
// nonzero sliced buffer offsets). Fast path offset % align_bytes == 0 is a no-op.
mx::array AlignInEncoder(mx::metal::CommandEncoder& enc,
                         mx::Stream s,
                         const mx::array& a,
                         size_t align_bytes,
                         std::vector<mx::array>& temps,
                         bool* copied) {
  if ((static_cast<size_t>(a.offset()) & (align_bytes - 1)) == 0) return a;
  mx::array tmp(a.shape(), a.dtype(), nullptr, {});
  tmp.set_data(mx::allocator::malloc(tmp.nbytes()));
  const uint64_t count = static_cast<uint64_t>(a.size());
  if (count > 0) {
    const bool is_u32 = (a.itemsize() == 4);
    auto* raw = enc.get_command_encoder();
    MtlSetPso(raw, GetFlashCopyPso(s, is_u32));
    enc.set_input_array(a, 0);
    enc.set_output_array(tmp, 1);
    MtlSetBytes(raw, &count, sizeof(count), 2);
    const unsigned long tgs = static_cast<unsigned long>((count + 255ul) / 256ul);
    enc.dispatch_threadgroups(MTL::Size(tgs, 1, 1), MTL::Size(256, 1, 1));
    if (copied) *copied = true;
  }
  temps.push_back(tmp);
  return tmp;
}

std::string MakeZcLibrarySource(int D) {
  const int d_tiles = D / 16;
  const int kLanes = D / 4;          // 8 for D=32, 4 for D=16
  const int kRowsPerTg = 256 / kLanes;
  std::ostringstream ss;
  ss << "using bfloat16_t = bfloat;\n"
     << kNaxHeader << "\n"
     << R"MSL(
struct FlashBwdParams {
  int T;
  int B;
  int N;
  int N_pad;
  int H;
  int S;
  int mask_t_one;
  int mask_b_one;
  int bias_t_one;
  int gb_t_one;
  int mask_aligned4;
  int write_bias_p;
};

// Vectorized bf16x4 gated Drow: writes Drow, G_attn, and dQKVG slot 3 (dGate) directly.
kernel void fbc_zc_drow(
    const device bf16* G_out [[buffer(0)]],
    const device bf16* Y_gated [[buffer(1)]],
    const device bf16* QKVG [[buffer(2)]],
    const device bf16* gb [[buffer(3)]],
    device float* D [[buffer(4)]],
    device bf16* G_attn [[buffer(5)]],
    device bf16* dQKVG [[buffer(6)]],
    constant FlashBwdParams& p [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  const uint T = uint(p.T), B = uint(p.B), N = uint(p.N), H = uint(p.H);
  const uint total = T * B * N * H;
  const uint tid = uint(sg) * 32u + uint(lane);
)MSL"
     << "  const uint r_in_tg = tid / " << kLanes << "u;\n"
     << "  const uint rl = tid & " << (kLanes - 1) << "u;\n"
     << "  const uint idx = tgpig.x * " << kRowsPerTg << "u + r_in_tg;\n"
     << "  if (idx >= total) return;\n"
     << "  const uint h = idx % H;\n"
     << "  const uint tbn = idx / H;\n"
     << "  const uint n = tbn % N;\n"
     << "  const uint tb = tbn / N;\n"
     << "  const uint gt = p.gb_t_one ? 0u : (tb / B);\n"
     << "  const long col4 = long(rl) * 4L;\n"
     << "  const long base = long(idx) * " << D << " + col4;\n"
     << "  const long hd = long(H) * " << D << ";\n"
     << "  const long g_off = long(tbn) * 4L * hd + 3L * hd + long(h) * " << D << " + col4;\n"
     << "  const long gb_off = (long(gt) * long(H) + long(h)) * " << D << " + col4;\n"
     << "  bf16x4 go4 = *(const device bf16x4*)(G_out + base);\n"
     << "  bf16x4 yg4 = *(const device bf16x4*)(Y_gated + base);\n"
     << "  bf16x4 gq4 = *(const device bf16x4*)(QKVG + g_off);\n"
     << "  bf16x4 gb4 = *(const device bf16x4*)(gb + gb_off);\n"
     << "  bf16x4 ga4, dg4;\n"
     << "  float v = 0.0f;\n"
     << "  for (short j = 0; j < 4; ++j) {\n"
     << "    float go = float(go4[j]);\n"
     << "    float yg = float(yg4[j]);\n"
     << "    float gt_v = float(gq4[j]) + float(gb4[j]);\n"
     << "    float sg_v = 1.0f / (1.0f + metal::precise::exp2(-gt_v * kLog2E));\n"
     << "    float p_v = go * yg;\n"
     << "    v += p_v;\n"
     << "    ga4[j] = bf16(go * sg_v);\n"
     << "    dg4[j] = bf16(p_v * (1.0f - sg_v));\n"
     << "  }\n"
     << "  *(device bf16x4*)(G_attn + base) = ga4;\n"
     << "  *(device bf16x4*)(dQKVG + g_off) = dg4;\n"
     << "  v += simd_shuffle_xor(v, ushort(1));\n"
     << "  v += simd_shuffle_xor(v, ushort(2));\n"
     << (kLanes == 8 ? "  v += simd_shuffle_xor(v, ushort(4));\n" : "")
     << "  if (rl == 0u) {\n"
     << "    D[(long(tb) * long(H) + long(h)) * long(N) + long(n)] = v;\n"
     << "  }\n"
     << "}\n\n"
     << R"MSL(
kernel void fbc_zc_biast(
    const device bf16* bias [[buffer(0)]],
    device bf16* biasT [[buffer(1)]],
    device bf16* biasP [[buffer(2)]],
    constant FlashBwdParams& p [[buffer(3)]],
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

kernel void fbc_zc_db_f32(
    const device float* dBslab [[buffer(0)]],
    device bf16* dBias [[buffer(1)]],
    constant FlashBwdParams& p [[buffer(2)]],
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

// Lean 16x32 NAX dQ + deterministic FP32 dBslab kernel (writes dQKVG slot 0 directly).
kernel void fbc_zc_dq(
    const device bf16* QKVG [[buffer(0)]],
    const device bf16* G [[buffer(1)]],
    const device float* L [[buffer(2)]],
    const device float* D [[buffer(3)]],
    const device bf16* mask [[buffer(4)]],
    const device bf16* bias [[buffer(5)]],
    device bf16* dQKVG [[buffer(6)]],
    device float* dBslab [[buffer(7)]],
    constant FlashBwdParams& p [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  const int B = p.B, N = p.N, Np = p.N_pad, H = p.H;
)MSL"
     << "  const int hd = H * " << D << "; const int ld = 4 * hd;\n"
     << "  const int h = int(tgpig.x);\n"
     << "  const int q0 = int(tgpig.y) * 16;\n"
     << "  const int z_id = int(tgpig.z);\n"
     << "  const uint tid = uint(sg) * 32u + uint(lane);\n"
     << "  const short2 sc = nax_coord(lane);\n"
     << "  const long nbg = (long(B) + 3) / 4;\n"
     << "  const long S = long(p.S);\n"
     << "  const int t = z_id / int(S);\n"
     << "  const int slab = z_id - t * int(S);\n"
     << "  const long bt = p.bias_t_one ? 0 : long(t);\n"
     << "  const auto bp = bias + (bt * long(H) + long(h)) * long(N) * long(Np);\n"
     << "  device float* dBp = dBslab + ((long(t) * S + long(slab)) * long(H) + long(h)) * long(N) * long(Np);\n"
     << "  const int bg_begin = int((long(slab) * nbg) / S);\n"
     << "  const int bg_end = int(((long(slab) + 1) * nbg) / S);\n"
     << "  const bool qa_full = (q0 + 16 <= N);\n"
     << "  const int ra0 = q0 + sc.y, ra1 = ra0 + 8;\n"
     << "  const bool ra0_in = (ra0 < N), ra1_in = (ra1 < N);\n"
     << "  const auto brow_a0 = bp + long(ra0_in ? ra0 : 0) * long(Np);\n"
     << "  const auto brow_a1 = bp + long(ra1_in ? ra1 : 0) * long(Np);\n"
     << "  const float lo = -1.0e8f, hi = 1.0e8f;\n"
     << "  const int smem_base4 = int(sg) * 128;\n"
     << "  const int db_row_l = int(tid >> 3);\n"
     << "  const int db_col_l = int(tid & 7u) * 4;\n"
     << "  const int db_gr_a = q0 + db_row_l;\n"
     << "  const bool db_gr_a_ok = (db_gr_a < N);\n"
     << "  const int mask_b_dim = p.mask_b_one ? 1 : B;\n"
     << "  const long mt = p.mask_t_one ? 0 : long(t);\n"
     << "  threadgroup float4 ds_smem4[512];\n"
     << "  for (int bg = bg_begin; bg < bg_end; ++bg) {\n"
     << "    const bool first_bg = (bg == bg_begin);\n"
     << "    const int b = bg * 4 + int(sg);\n"
     << "    const bool b_ok = (b < B);\n"
     << "    const int bc = b_ok ? b : 0;\n"
     << "    const long tb = long(t) * long(B) + long(bc);\n"
     << "    const long bh_hd = tb * long(N) * long(hd) + long(h) * " << D << ";\n"
     << "    const long bhn_off = (tb * long(H) + long(h)) * long(N);\n"
     << "    const long base_b = tb * long(N) * long(ld) + long(h) * " << D << ";\n"
     << "    const device bf16* Qp = QKVG + base_b;\n"
     << "    const device bf16* Kp = QKVG + base_b + hd;\n"
     << "    const device bf16* Vp = QKVG + base_b + 2 * hd;\n"
     << "    const device bf16* Gp = G + bh_hd;\n"
     << "    device bf16* dQp = dQKVG + base_b;\n"
     << "    const auto Lp = L + bhn_off * 2; const auto Dp = D + bhn_off;\n"
     << "    const long mb = p.mask_b_one ? 0 : long(bc);\n"
     << "    const auto mp = mask + (mt * long(mask_b_dim) + mb) * long(N);\n"
     << "    const bool mask_vec_ok = p.mask_aligned4 && ((((long(mt) * long(mask_b_dim) + mb) * long(N)) & 3L) == 0L);\n"
     << "    frag_bf16 qfa0, gfa0" << (d_tiles == 2 ? ", qfa1, gfa1" : "") << ";\n"
     << "    if (b_ok) {\n"
     << "      if (qa_full) {\n"
     << "        load_frag_vec(qfa0, Qp, q0, 0, ld, sc); load_frag_vec(gfa0, Gp, q0, 0, hd, sc);\n"
     << (d_tiles == 2 ? "        load_frag_vec(qfa1, Qp, q0, 16, ld, sc); load_frag_vec(gfa1, Gp, q0, 16, hd, sc);\n" : "")
     << "      } else {\n"
     << "        load_frag_rows(qfa0, Qp, q0, 0, N, ld, sc); load_frag_rows(gfa0, Gp, q0, 0, N, hd, sc);\n"
     << (d_tiles == 2 ? "        load_frag_rows(qfa1, Qp, q0, 16, N, ld, sc); load_frag_rows(gfa1, Gp, q0, 16, N, hd, sc);\n" : "")
     << "      }\n"
     << "    }\n"
     << "    const bool ra0ok = b_ok && ra0_in, ra1ok = b_ok && ra1_in;\n"
     << "    float lma[2] = {ra0ok ? Lp[2 * ra0] : -INFINITY, ra1ok ? Lp[2 * ra1] : -INFINITY};\n"
     << "    float lia[2] = {ra0ok ? Lp[2 * ra0 + 1] : 0.0f, ra1ok ? Lp[2 * ra1 + 1] : 0.0f};\n"
     << "    float da[2] = {ra0ok ? Dp[ra0] : 0.0f, ra1ok ? Dp[ra1] : 0.0f};\n"
     << "    frag_f32 dqfa0 = frag_f32(0.0f)" << (d_tiles == 2 ? ", dqfa1 = frag_f32(0.0f)" : "") << ";\n"
     << "    for (int k0 = 0; k0 < N; k0 += 32) {\n"
     << "      const bool k_full = (k0 + 32 <= N);\n"
     << "      const int db_gc = k0 + db_col_l;\n"
     << "      const bool db_veca_ok = (db_gc < Np) && db_gr_a_ok;\n"
     << "      const long db_off_a = long(db_gr_a) * long(Np) + db_gc;\n"
     << "      float4 db_preva = float4(0.0f);\n"
     << "      if (!first_bg && db_veca_ok) db_preva = *(const device float4*)(dBp + db_off_a);\n"
     << "      frag_bf16 k00, k10, v00, v10" << (d_tiles == 2 ? ", k01, k11, v01, v11" : "") << ";\n"
     << "      if (b_ok) {\n"
     << "        if (k_full) {\n"
     << "          load_frag_vec(k00, Kp, k0, 0, ld, sc); load_frag_vec(k10, Kp, k0 + 16, 0, ld, sc);\n"
     << "          load_frag_vec(v00, Vp, k0, 0, ld, sc); load_frag_vec(v10, Vp, k0 + 16, 0, ld, sc);\n"
     << (d_tiles == 2 ? "          load_frag_vec(k01, Kp, k0, 16, ld, sc); load_frag_vec(k11, Kp, k0 + 16, 16, ld, sc);\n          load_frag_vec(v01, Vp, k0, 16, ld, sc); load_frag_vec(v11, Vp, k0 + 16, 16, ld, sc);\n" : "")
     << "        } else {\n"
     << "          load_frag_rows(k00, Kp, k0, 0, N, ld, sc); load_frag_rows(k10, Kp, k0 + 16, 0, N, ld, sc);\n"
     << "          load_frag_rows(v00, Vp, k0, 0, N, ld, sc); load_frag_rows(v10, Vp, k0 + 16, 0, N, ld, sc);\n"
     << (d_tiles == 2 ? "          load_frag_rows(k01, Kp, k0, 16, N, ld, sc); load_frag_rows(k11, Kp, k0 + 16, 16, N, ld, sc);\n          load_frag_rows(v01, Vp, k0, 16, N, ld, sc); load_frag_rows(v11, Vp, k0 + 16, 16, N, ld, sc);\n" : "")
     << "        }\n"
     << "        frag_f32 s0 = frag_f32(0.0f), s1 = frag_f32(0.0f);\n"
     << "        nax_mma_16x32x16<true>(s0, s1, qfa0, k00, k10);\n"
     << (d_tiles == 2 ? "        nax_mma_16x32x16<true>(s0, s1, qfa1, k01, k11);\n" : "")
     << "        frag_f32 dp0 = frag_f32(0.0f), dp1 = frag_f32(0.0f);\n"
     << "        nax_mma_16x32x16<true>(dp0, dp1, gfa0, v00, v10);\n"
     << (d_tiles == 2 ? "        nax_mma_16x32x16<true>(dp0, dp1, gfa1, v01, v11);\n" : "")
     << "        frag_bf16 ds0, ds1;\n"
     << "        if (qa_full && k_full) {\n"
     << "          const int c0b = k0 + sc.x, c1b = c0b + 16;\n"
     << "          bf16x4 m0v, m1v;\n"
     << "          if (mask_vec_ok) {\n"
     << "            m0v = *(const device bf16x4*)(mp + c0b);\n"
     << "            m1v = *(const device bf16x4*)(mp + c1b);\n"
     << "          } else {\n"
     << "            for (short j = 0; j < 4; ++j) { m0v[j] = mp[c0b + j]; m1v[j] = mp[c1b + j]; }\n"
     << "          }\n"
     << "          for (short i = 0; i < 2; ++i) {\n"
     << "            const auto brow = (i == 0) ? brow_a0 : brow_a1;\n"
     << "            bf16x4 b0v = *(const device bf16x4*)(brow + c0b);\n"
     << "            bf16x4 b1v = *(const device bf16x4*)(brow + c1b);\n"
     << "            float lm = lma[i], li = lia[i], di = da[i];\n"
     << "            int sr_off4 = smem_base4 + (sc.y + i * 8) * 8 + (sc.x >> 2);\n"
     << "            float4 fsv0 = float4(0.0f), fsv1 = float4(0.0f);\n"
     << "            if (li > 0.0f) {\n"
     << "              for (short j = 0; j < 4; ++j) {\n"
     << "                float z0 = s0[i * 4 + j] + float(m0v[j]) + float(b0v[j]); float c0 = clamp(z0, lo, hi);\n"
     << "                float az0 = fabs(z0); float cd0 = (az0 < hi) ? 1.0f : ((az0 == hi) ? 0.5f : 0.0f);\n"
     << "                fsv0[j] = (metal::precise::exp2((c0 - lm) * kLog2E) * li) * (dp0[i * 4 + j] - di) * cd0;\n"
     << "                float z1 = s1[i * 4 + j] + float(m1v[j]) + float(b1v[j]); float c1 = clamp(z1, lo, hi);\n"
     << "                float az1 = fabs(z1); float cd1 = (az1 < hi) ? 1.0f : ((az1 == hi) ? 0.5f : 0.0f);\n"
     << "                fsv1[j] = (metal::precise::exp2((c1 - lm) * kLog2E) * li) * (dp1[i * 4 + j] - di) * cd1;\n"
     << "                ds0[i * 4 + j] = bf16(fsv0[j]); ds1[i * 4 + j] = bf16(fsv1[j]);\n"
     << "              }\n"
     << "            } else {\n"
     << "              for (short j = 0; j < 4; ++j) { ds0[i * 4 + j] = bf16(0.0f); ds1[i * 4 + j] = bf16(0.0f); }\n"
     << "            }\n"
     << "            ds_smem4[sr_off4] = fsv0; ds_smem4[sr_off4 + 4] = fsv1;\n"
     << "          }\n"
     << "        } else {\n"
     << "          for (short i = 0; i < 2; ++i) {\n"
     << "            bool rok = (i == 0) ? ra0ok : ra1ok;\n"
     << "            float lm = lma[i], li = lia[i], di = da[i];\n"
     << "            const auto brow = (i == 0) ? brow_a0 : brow_a1;\n"
     << "            int sr_off4 = smem_base4 + (sc.y + i * 8) * 8 + (sc.x >> 2);\n"
     << "            float4 fsv0 = float4(0.0f), fsv1 = float4(0.0f);\n"
     << "            for (short j = 0; j < 4; ++j) {\n"
     << "              int c0 = k0 + sc.x + j, c1 = c0 + 16; float dsv0 = 0.0f, dsv1 = 0.0f;\n"
     << "              if (rok && c0 < N && li > 0.0f) {\n"
     << "                float z = s0[i * 4 + j] + float(mp[c0]) + float(brow[c0]); float c = clamp(z, lo, hi);\n"
     << "                float az = fabs(z); float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
     << "                dsv0 = (metal::precise::exp2((c - lm) * kLog2E) * li) * (dp0[i * 4 + j] - di) * cd;\n"
     << "              }\n"
     << "              if (rok && c1 < N && li > 0.0f) {\n"
     << "                float z = s1[i * 4 + j] + float(mp[c1]) + float(brow[c1]); float c = clamp(z, lo, hi);\n"
     << "                float az = fabs(z); float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
     << "                dsv1 = (metal::precise::exp2((c - lm) * kLog2E) * li) * (dp1[i * 4 + j] - di) * cd;\n"
     << "              }\n"
     << "              ds0[i * 4 + j] = bf16(dsv0); ds1[i * 4 + j] = bf16(dsv1);\n"
     << "              fsv0[j] = dsv0; fsv1[j] = dsv1;\n"
     << "            }\n"
     << "            ds_smem4[sr_off4] = fsv0; ds_smem4[sr_off4 + 4] = fsv1;\n"
     << "          }\n"
     << "        }\n"
     << (d_tiles == 2
         ? "        nax_mma_16x32x16<false>(dqfa0, dqfa1, ds0, k00, k01);\n        nax_mma_16x32x16<false>(dqfa0, dqfa1, ds1, k10, k11);\n"
         : "        nax_mma_16x16x32<false>(dqfa0, ds0, ds1, k00, k10);\n")
     << "      } else {\n"
     << "        for (short i = 0; i < 2; ++i) {\n"
     << "          int sr_off4 = smem_base4 + (sc.y + i * 8) * 8 + (sc.x >> 2);\n"
     << "          ds_smem4[sr_off4] = float4(0.0f); ds_smem4[sr_off4 + 4] = float4(0.0f);\n"
     << "        }\n"
     << "      }\n"
     << "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "      const int d4 = int(tid);\n"
     << "      float4 sum = (ds_smem4[d4] + ds_smem4[d4 + 128]) + (ds_smem4[d4 + 256] + ds_smem4[d4 + 384]);\n"
     << "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "      if (db_veca_ok) {\n"
     << "        *(device float4*)(dBp + db_off_a) = first_bg ? sum : (db_preva + sum);\n"
     << "      } else if (db_gr_a_ok) {\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          int gc = db_gc + j;\n"
     << "          if (gc < N) {\n"
     << "            const long off = long(db_gr_a) * long(Np) + gc;\n"
     << "            if (first_bg) dBp[off] = sum[j]; else dBp[off] += sum[j];\n"
     << "          }\n"
     << "        }\n"
     << "      }\n"
     << "    }\n"
     << "    if (b_ok) {\n"
     << "      store_frag_rows(dqfa0, dQp, q0, 0, N, ld, sc);\n"
     << (d_tiles == 2 ? "      store_frag_rows(dqfa1, dQp, q0, 16, N, ld, sc);\n" : "")
     << "    }\n"
     << "  }\n"
     << "}\n\n"
     << R"MSL(
// Lean 16x32 NAX dK/dV kernel (writes dQKVG slots 1 & 2 directly, coalesced biasT,
// grid completely decoupled from dQ tiling).
kernel void fbc_zc_dkv(
    const device bf16* QKVG [[buffer(0)]],
    const device bf16* G [[buffer(1)]],
    const device float* L [[buffer(2)]],
    const device float* D [[buffer(3)]],
    const device bf16* mask [[buffer(4)]],
    const device bf16* biasT [[buffer(5)]],
    device bf16* dQKVG [[buffer(6)]],
    constant FlashBwdParams& p [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  const int B = p.B, N = p.N, H = p.H;
)MSL"
     << "  const int hd = H * " << D << "; const int ld = 4 * hd;\n"
     << "  const int h = int(tgpig.x);\n"
     << "  const int k0 = (int(tgpig.y) * 4 + int(sg)) * 16;\n"
     << "  const int tb = int(tgpig.z);\n"
     << "  const int t = tb / B;\n"
     << "  const int b = tb - t * B;\n"
     << "  if (k0 >= N) return;\n"
     << "  const short2 sc = nax_coord(lane);\n"
     << "  const long bh_hd = long(tb) * long(N) * long(hd) + long(h) * " << D << ";\n"
     << "  const long bhn_off = (long(tb) * long(H) + long(h)) * long(N);\n"
     << "  const long base_b = long(tb) * long(N) * long(ld) + long(h) * " << D << ";\n"
     << "  const device bf16* Qp = QKVG + base_b;\n"
     << "  const device bf16* Kp = QKVG + base_b + hd;\n"
     << "  const device bf16* Vp = QKVG + base_b + 2 * hd;\n"
     << "  const device bf16* Gp = G + bh_hd;\n"
     << "  device bf16* dKp = dQKVG + base_b + hd;\n"
     << "  device bf16* dVp = dQKVG + base_b + 2 * hd;\n"
     << "  const auto Lp = L + bhn_off * 2; const auto Dp = D + bhn_off;\n"
     << "  const int mask_b_dim = p.mask_b_one ? 1 : B;\n"
     << "  const long mt = p.mask_t_one ? 0 : long(t);\n"
     << "  const long mb = p.mask_b_one ? 0 : long(b);\n"
     << "  const auto mp = mask + (mt * long(mask_b_dim) + mb) * long(N);\n"
     << "  const long bt = p.bias_t_one ? 0 : long(t);\n"
     << "  const int Np = p.N_pad;\n"
     << "  const auto btp = biasT + (bt * long(H) + long(h)) * long(N) * long(Np);\n"
     << "  const float lo = -1.0e8f, hi = 1.0e8f;\n"
     << "  const bool d_aligned4 = ((bhn_off & 3L) == 0L);\n"
     << "  frag_bf16 kf0, vf0" << (d_tiles == 2 ? ", kf1, vf1" : "") << ";\n"
     << "  const bool k_full = (k0 + 16 <= N);\n"
     << "  if (k_full) {\n"
     << "    load_frag_vec(kf0, Kp, k0, 0, ld, sc); load_frag_vec(vf0, Vp, k0, 0, ld, sc);\n"
     << (d_tiles == 2 ? "    load_frag_vec(kf1, Kp, k0, 16, ld, sc); load_frag_vec(vf1, Vp, k0, 16, ld, sc);\n" : "")
     << "  } else {\n"
     << "    load_frag_rows(kf0, Kp, k0, 0, N, ld, sc); load_frag_rows(vf0, Vp, k0, 0, N, ld, sc);\n"
     << (d_tiles == 2 ? "    load_frag_rows(kf1, Kp, k0, 16, N, ld, sc); load_frag_rows(vf1, Vp, k0, 16, N, ld, sc);\n" : "")
     << "  }\n"
     << "  const int kr0 = k0 + sc.y, kr1 = kr0 + 8; const bool kr0ok = (kr0 < N), kr1ok = (kr1 < N);\n"
     << "  float mk[2] = {kr0ok ? float(mp[kr0]) : -1.0e9f, kr1ok ? float(mp[kr1]) : -1.0e9f};\n"
     << "  const auto btrow0 = btp + long(kr0ok ? kr0 : 0) * long(Np);\n"
     << "  const auto btrow1 = btp + long(kr1ok ? kr1 : 0) * long(Np);\n"
     << "  frag_f32 dkf0 = frag_f32(0.0f), dvf0 = frag_f32(0.0f)"
     << (d_tiles == 2 ? ", dkf1 = frag_f32(0.0f), dvf1 = frag_f32(0.0f)" : "") << ";\n"
     << "  for (int q0 = 0; q0 < N; q0 += 32) {\n"
     << "    const bool q_full = (q0 + 32 <= N);\n"
     << "    frag_bf16 q00, q10, g00, g10" << (d_tiles == 2 ? ", q01, q11, g01, g11" : "") << ";\n"
     << "    if (q_full) {\n"
     << "      load_frag_vec(q00, Qp, q0, 0, ld, sc); load_frag_vec(q10, Qp, q0 + 16, 0, ld, sc);\n"
     << "      load_frag_vec(g00, Gp, q0, 0, hd, sc); load_frag_vec(g10, Gp, q0 + 16, 0, hd, sc);\n"
     << (d_tiles == 2 ? "      load_frag_vec(q01, Qp, q0, 16, ld, sc); load_frag_vec(q11, Qp, q0 + 16, 16, ld, sc);\n      load_frag_vec(g01, Gp, q0, 16, hd, sc); load_frag_vec(g11, Gp, q0 + 16, 16, hd, sc);\n" : "")
     << "    } else {\n"
     << "      load_frag_rows(q00, Qp, q0, 0, N, ld, sc); load_frag_rows(q10, Qp, q0 + 16, 0, N, ld, sc);\n"
     << "      load_frag_rows(g00, Gp, q0, 0, N, hd, sc); load_frag_rows(g10, Gp, q0 + 16, 0, N, hd, sc);\n"
     << (d_tiles == 2 ? "      load_frag_rows(q01, Qp, q0, 16, N, ld, sc); load_frag_rows(q11, Qp, q0 + 16, 16, N, ld, sc);\n      load_frag_rows(g01, Gp, q0, 16, N, hd, sc); load_frag_rows(g11, Gp, q0 + 16, 16, N, hd, sc);\n" : "")
     << "    }\n"
     << "    frag_f32 st0 = frag_f32(0.0f), st1 = frag_f32(0.0f);\n"
     << "    nax_mma_16x32x16<true>(st0, st1, kf0, q00, q10);\n"
     << (d_tiles == 2 ? "    nax_mma_16x32x16<true>(st0, st1, kf1, q01, q11);\n" : "")
     << "    frag_f32 dpt0 = frag_f32(0.0f), dpt1 = frag_f32(0.0f);\n"
     << "    nax_mma_16x32x16<true>(dpt0, dpt1, vf0, g00, g10);\n"
     << (d_tiles == 2 ? "    nax_mma_16x32x16<true>(dpt0, dpt1, vf1, g01, g11);\n" : "")
     << "    frag_bf16 pt0, pt1, dst0, dst1;\n"
     << "    if (k_full && q_full) {\n"
     << "      const int c0b = q0 + sc.x, c1b = c0b + 16;\n"
     << "      float lm0[4], li0[4], d0[4], lm1[4], li1[4], d1[4];\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        float2 lv0 = *(const device float2*)(Lp + 2 * (c0b + j));\n"
     << "        float2 lv1 = *(const device float2*)(Lp + 2 * (c1b + j));\n"
     << "        lm0[j] = lv0.x; li0[j] = lv0.y; lm1[j] = lv1.x; li1[j] = lv1.y;\n"
     << "      }\n"
     << "      bf16x4 bt00 = *(const device bf16x4*)(btrow0 + c0b);\n"
     << "      bf16x4 bt10 = *(const device bf16x4*)(btrow1 + c0b);\n"
     << "      bf16x4 bt01 = *(const device bf16x4*)(btrow0 + c1b);\n"
     << "      bf16x4 bt11 = *(const device bf16x4*)(btrow1 + c1b);\n"
     << "      if (d_aligned4) {\n"
     << "        float4 dv0 = *(const device float4*)(Dp + c0b); float4 dv1 = *(const device float4*)(Dp + c1b);\n"
     << "        for (short j = 0; j < 4; ++j) { d0[j] = dv0[j]; d1[j] = dv1[j]; }\n"
     << "      } else {\n"
     << "        for (short j = 0; j < 4; ++j) { d0[j] = Dp[c0b + j]; d1[j] = Dp[c1b + j]; }\n"
     << "      }\n"
     << "      for (short i = 0; i < 2; ++i) {\n"
     << "        float mki = mk[i];\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          if (li0[j] > 0.0f) {\n"
     << "            float z = st0[i * 4 + j] + mki + float((i == 0) ? bt00[j] : bt10[j]); float c = clamp(z, lo, hi);\n"
     << "            float az = fabs(z); float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
     << "            float p_v = metal::precise::exp2((c - lm0[j]) * kLog2E) * li0[j];\n"
     << "            pt0[i * 4 + j] = bf16(p_v); dst0[i * 4 + j] = bf16(p_v * (dpt0[i * 4 + j] - d0[j]) * cd);\n"
     << "          } else { pt0[i * 4 + j] = bf16(0.0f); dst0[i * 4 + j] = bf16(0.0f); }\n"
     << "          if (li1[j] > 0.0f) {\n"
     << "            float z = st1[i * 4 + j] + mki + float((i == 0) ? bt01[j] : bt11[j]); float c = clamp(z, lo, hi);\n"
     << "            float az = fabs(z); float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
     << "            float p_v = metal::precise::exp2((c - lm1[j]) * kLog2E) * li1[j];\n"
     << "            pt1[i * 4 + j] = bf16(p_v); dst1[i * 4 + j] = bf16(p_v * (dpt1[i * 4 + j] - d1[j]) * cd);\n"
     << "          } else { pt1[i * 4 + j] = bf16(0.0f); dst1[i * 4 + j] = bf16(0.0f); }\n"
     << "        }\n"
     << "      }\n"
     << "    } else {\n"
     << "      float lm0[4], li0[4], d0[4], lm1[4], li1[4], d1[4];\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        int cq0 = q0 + sc.x + j, cq1 = cq0 + 16;\n"
     << "        if (cq0 < N) { float2 lv0 = *(const device float2*)(Lp + 2 * cq0); lm0[j] = lv0.x; li0[j] = lv0.y; d0[j] = Dp[cq0]; }\n"
     << "        else { lm0[j] = -INFINITY; li0[j] = 0.0f; d0[j] = 0.0f; }\n"
     << "        if (cq1 < N) { float2 lv1 = *(const device float2*)(Lp + 2 * cq1); lm1[j] = lv1.x; li1[j] = lv1.y; d1[j] = Dp[cq1]; }\n"
     << "        else { lm1[j] = -INFINITY; li1[j] = 0.0f; d1[j] = 0.0f; }\n"
     << "      }\n"
     << "      for (short i = 0; i < 2; ++i) {\n"
     << "        bool kok = (i == 0) ? kr0ok : kr1ok; float mki = mk[i];\n"
     << "        const auto btrow = (i == 0) ? btrow0 : btrow1;\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          int cq0 = q0 + sc.x + j, cq1 = cq0 + 16;\n"
     << "          if (kok && cq0 < N && li0[j] > 0.0f) {\n"
     << "            float z = st0[i * 4 + j] + mki + float(btrow[cq0]); float c = clamp(z, lo, hi);\n"
     << "            float az = fabs(z); float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
     << "            float p_v = metal::precise::exp2((c - lm0[j]) * kLog2E) * li0[j];\n"
     << "            pt0[i * 4 + j] = bf16(p_v); dst0[i * 4 + j] = bf16(p_v * (dpt0[i * 4 + j] - d0[j]) * cd);\n"
     << "          } else { pt0[i * 4 + j] = bf16(0.0f); dst0[i * 4 + j] = bf16(0.0f); }\n"
     << "          if (kok && cq1 < N && li1[j] > 0.0f) {\n"
     << "            float z = st1[i * 4 + j] + mki + float(btrow[cq1]); float c = clamp(z, lo, hi);\n"
     << "            float az = fabs(z); float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
     << "            float p_v = metal::precise::exp2((c - lm1[j]) * kLog2E) * li1[j];\n"
     << "            pt1[i * 4 + j] = bf16(p_v); dst1[i * 4 + j] = bf16(p_v * (dpt1[i * 4 + j] - d1[j]) * cd);\n"
     << "          } else { pt1[i * 4 + j] = bf16(0.0f); dst1[i * 4 + j] = bf16(0.0f); }\n"
     << "        }\n"
     << "      }\n"
     << "    }\n"
     << (d_tiles == 2
         ? "    nax_mma_16x32x16<false>(dvf0, dvf1, pt0, g00, g01); nax_mma_16x32x16<false>(dvf0, dvf1, pt1, g10, g11);\n    nax_mma_16x32x16<false>(dkf0, dkf1, dst0, q00, q01); nax_mma_16x32x16<false>(dkf0, dkf1, dst1, q10, q11);\n"
         : "    nax_mma_16x16x32<false>(dvf0, pt0, pt1, g00, g10);\n    nax_mma_16x16x32<false>(dkf0, dst0, dst1, q00, q10);\n")
     << "  }\n"
     << "  store_frag_rows(dkf0, dKp, k0, 0, N, ld, sc);\n"
     << "  store_frag_rows(dvf0, dVp, k0, 0, N, ld, sc);\n"
     << (d_tiles == 2 ? "  store_frag_rows(dkf1, dKp, k0, 16, N, ld, sc);\n  store_frag_rows(dvf1, dVp, k0, 16, N, ld, sc);\n" : "")
     << "}\n";
  return ss.str();
}

struct ZcKernelSet {
  MTL::ComputePipelineState* drow = nullptr;
  MTL::ComputePipelineState* biast = nullptr;
  MTL::ComputePipelineState* dq = nullptr;
  MTL::ComputePipelineState* dkv = nullptr;
  MTL::ComputePipelineState* db = nullptr;
};

const ZcKernelSet& GetZcKernelSet(mx::Stream s, int D) {
  const int d_idx = (D == 32) ? 1 : ((D == 16) ? 0 : -1);
  if (d_idx < 0) {
    throw std::invalid_argument("metaljax flash_tri_attn supports only head_dim in {16, 32}");
  }
  static ZcKernelSet cache[2];
  static bool ready[2] = {};
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  if (!ready[d_idx]) {
    auto& dev = mx::metal::device(s.device);
    const std::string lib_name = "fbc_zc_qkvg_bwd_v4_d" + std::to_string(D);
    mx::CompileOptions opts;
    opts.math_mode = mx::MathMode::Safe;
    MTL::Library* lib = dev.get_library(
        lib_name, opts, [D]() { return MakeZcLibrarySource(D); });
    auto& ks = cache[d_idx];
    ks.drow = dev.get_kernel("fbc_zc_drow", lib);
    ks.biast = dev.get_kernel("fbc_zc_biast", lib);
    ks.dq = dev.get_kernel("fbc_zc_dq", lib);
    ks.dkv = dev.get_kernel("fbc_zc_dkv", lib);
    ks.db = dev.get_kernel("fbc_zc_db_f32", lib);
    ready[d_idx] = true;
  }
  return cache[d_idx];
}

class QkvgBwdZeroCopyPrimitive : public mx::Primitive {
 public:
  QkvgBwdZeroCopyPrimitive(mx::Stream s, int T, int B, int N, int H, int D, int nslabs)
      : mx::Primitive(s), T_(T), B_(B), N_(N), H_(H), D_(D), nslabs_(nslabs) {}

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("QkvgBwdZeroCopyPrimitive requires Metal GPU");
  }

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool align_copied = false;
    mx::array QKVG = AlignInEncoder(enc, stream(), inputs[0], 8, temps, &align_copied);
    mx::array gb = AlignInEncoder(enc, stream(), inputs[1], 8, temps, &align_copied);
    mx::array Y_gated = AlignInEncoder(enc, stream(), inputs[2], 8, temps, &align_copied);
    mx::array L = AlignInEncoder(enc, stream(), inputs[3], 8, temps, &align_copied);
    mx::array G_out = AlignInEncoder(enc, stream(), inputs[4], 8, temps, &align_copied);
    const auto& mask = inputs[5];
    const auto& bias = inputs[6];
    if (align_copied) enc.barrier();
    auto& dQKVG = outputs[0];
    auto& dBias = outputs[1];
    dQKVG.set_data(mx::allocator::malloc(dQKVG.nbytes()));
    dBias.set_data(mx::allocator::malloc(dBias.nbytes()));

    mx::array Drow({T_, B_, H_, N_}, mx::float32, nullptr, {});
    Drow.set_data(mx::allocator::malloc(Drow.nbytes()));
    mx::array G_attn({T_, B_, N_, H_, D_}, mx::bfloat16, nullptr, {});
    G_attn.set_data(mx::allocator::malloc(G_attn.nbytes()));
    const int N_pad = (N_ + 3) & ~3;
    const bool bias_misaligned = (bias.offset() & 7) != 0;
    const bool need_bias_pad = (N_pad != N_) || bias_misaligned;
    const bool mask_aligned4 = (mask.offset() & 7) == 0;
    mx::array dBslab({T_, nslabs_, H_, N_, N_pad}, mx::float32, nullptr, {});
    dBslab.set_data(mx::allocator::malloc(dBslab.nbytes()));
    const int bias_t_dim = bias.shape(0);
    mx::array biasT({bias_t_dim, H_, N_, N_pad}, mx::bfloat16, nullptr, {});
    biasT.set_data(mx::allocator::malloc(biasT.nbytes()));
    // Always allocate a distinct biasP buffer (tiny 4-elem dummy when unused)
    // to satisfy Metal §5.2 no-aliasing for writable buffer arguments.
    mx::array biasP = need_bias_pad
        ? mx::array({bias_t_dim, H_, N_, N_pad}, mx::bfloat16, nullptr, {})
        : mx::array({4}, mx::bfloat16, nullptr, {});
    biasP.set_data(mx::allocator::malloc(biasP.nbytes()));

    const auto& ks = GetZcKernelSet(stream(), D_);
    auto* raw = enc.get_command_encoder();

    const FlashBwdParams params{
        T_, B_, N_, N_pad, H_, nslabs_,
        mask.shape(0) == 1 ? 1 : 0,
        mask.shape(1) == 1 ? 1 : 0,
        bias_t_dim == 1 ? 1 : 0,
        gb.shape(0) == 1 ? 1 : 0,
        mask_aligned4 ? 1 : 0,
        need_bias_pad ? 1 : 0,
    };

    const int tb_total = T_ * B_;
    // 1. Vectorized Drow_direct -> Drow, G_attn, dQKVG slot 3 (dGate)
    MtlSetPso(raw, ks.drow);
    enc.set_input_array(G_out, 0);
    enc.set_input_array(Y_gated, 1);
    enc.set_input_array(QKVG, 2);
    enc.set_input_array(gb, 3);
    enc.set_output_array(Drow, 4);
    enc.set_output_array(G_attn, 5);
    enc.set_output_array(dQKVG, 6);
    MtlSetBytes(raw, &params, sizeof(params), 7);
    const long rows = long(tb_total) * long(N_) * long(H_);
    const long rows_per_tg = 256 / (D_ / 4);
    const long drow_tgs = (rows + rows_per_tg - 1) / rows_per_tg;
    enc.dispatch_threadgroups(MTL::Size(drow_tgs, 1, 1), MTL::Size(256, 1, 1));

    // 2. Coalesced 16x16 tiled biasT (+ biasP when N % 4 != 0)
    MtlSetPso(raw, ks.biast);
    enc.set_input_array(bias, 0);
    enc.set_output_array(biasT, 1);
    enc.set_output_array(biasP, 2);
    MtlSetBytes(raw, &params, sizeof(params), 3);
    const int nb16 = (N_pad + 15) / 16;
    enc.dispatch_threadgroups(
        MTL::Size(nb16, nb16, bias_t_dim * H_), MTL::Size(16, 16, 1));

    enc.barrier();

    // 3. Lean dq_direct -> dQKVG slot 0 (dQ) + deterministic FP32 dBslab
    const int nq16 = (N_ + 15) / 16;
    MtlSetPso(raw, ks.dq);
    enc.set_input_array(QKVG, 0);
    enc.set_input_array(G_attn, 1);
    enc.set_input_array(L, 2);
    enc.set_input_array(Drow, 3);
    enc.set_input_array(mask, 4);
    enc.set_input_array(need_bias_pad ? biasP : bias, 5);
    enc.set_output_array(dQKVG, 6);
    enc.set_output_array(dBslab, 7);
    MtlSetBytes(raw, &params, sizeof(params), 8);
    enc.dispatch_threadgroups(
        MTL::Size(H_, nq16, T_ * nslabs_), MTL::Size(kBgWarps * 32, 1, 1));

    enc.barrier();

    // 4. Lean dkv_direct -> dQKVG slots 1 & 2 (dK, dV)
    const int dkv_span = kDkvWarps * 16;
    const int nk_tgs = (N_ + dkv_span - 1) / dkv_span;
    MtlSetPso(raw, ks.dkv);
    enc.set_input_array(QKVG, 0);
    enc.set_input_array(G_attn, 1);
    enc.set_input_array(L, 2);
    enc.set_input_array(Drow, 3);
    enc.set_input_array(mask, 4);
    enc.set_input_array(biasT, 5);
    enc.set_output_array(dQKVG, 6);
    MtlSetBytes(raw, &params, sizeof(params), 7);
    enc.dispatch_threadgroups(
        MTL::Size(H_, nk_tgs, tb_total), MTL::Size(kDkvWarps * 32, 1, 1));

    enc.barrier();

    // 5. Vectorized FP32 slab reduction -> dBias
    const long plane4 = long(H_) * long(N_) * long(N_pad >> 2);
    const long red_tgs = (plane4 + 255) / 256;
    MtlSetPso(raw, ks.db);
    enc.set_input_array(dBslab, 0);
    enc.set_output_array(dBias, 1);
    MtlSetBytes(raw, &params, sizeof(params), 2);
    enc.dispatch_threadgroups(MTL::Size(red_tgs, T_, 1), MTL::Size(256, 1, 1));

    enc.add_temporary(std::move(Drow));
    enc.add_temporary(std::move(G_attn));
    enc.add_temporary(std::move(dBslab));
    enc.add_temporary(std::move(biasT));
    enc.add_temporary(std::move(biasP));
    for (auto& tmp : temps) {
      enc.add_temporary(std::move(tmp));
    }
  }

  const char* name() const override { return "FlashTriAttnQkvgBwdZeroCopy"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const QkvgBwdZeroCopyPrimitive*>(&other);
    return o && T_ == o->T_ && B_ == o->B_ && N_ == o->N_ && H_ == o->H_ &&
           D_ == o->D_ && nslabs_ == o->nslabs_;
  }

 private:
  int T_, B_, N_, H_, D_, nslabs_;
};

// ============================================================================
// Portable Apple7+ (M1-M5) simdgroup_matrix Headers & Kernels
// ============================================================================
// Rules from colabfold-metal METAL.md:
// - ALWAYS stage K/V/Q/G through threadgroup memory (NEVER direct device simdgroup_load).
// - ALWAYS fully unroll loops over simdgroup_matrix arrays (LF_UNROLL) so M1/M2 static
//   register allocation never spills to thread memory.
// - M1/M2 (g13-g14): simdgroup_float8x8 (lossless exact BF16->FP32 upcast, zero ±65504 clamp).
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
    // M1/M2 (gen < 15): simdgroup_float8x8 intentionally keeps exact FP32 intermediates
    // in to_mat_f (zero ±65504 clamp and no extra BF16 truncation on p/ds/dp).
    ss << R"MSL(
using mat_t = float;
using mat2_t = float2;
using mat4_t = float4;
using sg_mat = simdgroup_float8x8;
inline mat_t to_mat_f(float x) { return x; }
inline mat_t to_mat_bf(bf16 x) { return float(x); }
inline mat2_t to_mat2_bf(bf16x2 v) { return float2(float(v[0]), float(v[1])); }
inline mat4_t to_mat4_bf(bf16x4 v) {
  return float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
}
)MSL";
  }
  return ss.str();
}

// Portable simdgroup_matrix Forward: QB=32 (4 simdgroups x 8 rows), KT=16, LD=D+8.
std::string MakeSgFwdBody(int D, bool qkvg, bool batched = false) {
  const int DF = D / 8;
  const int LD = D + 8;
  std::ostringstream ss;
  if (batched) {
    if (qkvg) {
      ss << "const int B = QKVG_shape[1], N = QKVG_shape[2], H = QKVG_shape[4];\n"
         << "const int hd = H * " << D << "; const int ld = 4 * hd;\n";
    } else {
      ss << "const int B = Q_shape[1], N = Q_shape[2], H = Q_shape[3];\n"
         << "const int hd = H * " << D << "; const int ld = hd;\n";
    }
    ss << "const int tb = int(threadgroup_position_in_grid.z);\n"
       << "const int t = tb / B;\n"
       << "const int b = tb - t * B;\n";
  } else {
    if (qkvg) {
      ss << "const int N = QKVG_shape[1], H = QKVG_shape[3];\n"
         << "const int hd = H * " << D << "; const int ld = 4 * hd;\n";
    } else {
      ss << "const int N = Q_shape[1], H = Q_shape[2];\n"
         << "const int hd = H * " << D << "; const int ld = hd;\n";
    }
    ss << "const int b = int(threadgroup_position_in_grid.z);\n"
       << "const int tb = b;\n";
  }
  ss << "const int h = int(threadgroup_position_in_grid.y);\n"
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
    ss << "const long base_b = long(tb) * long(N) * long(ld) + long(h) * " << D << ";\n"
       << "const device bf16* Qp = QKVG + base_b;\n"
       << "const device bf16* Kp = QKVG + base_b + hd;\n"
       << "const device bf16* Vp = QKVG + base_b + 2 * hd;\n"
       << "const device bf16* Gatep = QKVG + base_b + 3 * hd;\n";
    if (batched) {
      ss << "const long gt = (gb_shape[0] == 1) ? 0 : long(t);\n"
         << "const device bf16* gbp = gb + (gt * long(H) + long(h)) * " << D << ";\n";
    } else {
      ss << "const device bf16* gbp = gb + long(h) * " << D << ";\n";
    }
    ss << "device bf16* Yp = Y + long(tb) * long(N) * long(hd) + long(h) * " << D << ";\n";
  } else {
    ss << "const long bh_off = long(tb) * long(N) * long(ld) + long(h) * " << D << ";\n"
       << "const device bf16* Qp = Q + bh_off;\n"
       << "const device bf16* Kp = K + bh_off;\n"
       << "const device bf16* Vp = V + bh_off;\n"
       << "device bf16* Yp = Y + bh_off;\n";
  }
  ss << "device float* Lp = L + (long(tb) * H + long(h)) * long(N) * 2;\n";
  if (batched) {
    ss << "const long mt = (mask_shape[0] == 1) ? 0 : long(t);\n"
       << "const long mb = (mask_shape[1] == 1) ? 0 : long(b);\n"
       << "const auto mp = mask + (mt * long(mask_shape[1]) + mb) * long(N);\n"
       << "const long bt = (bias_shape[0] == 1) ? 0 : long(t);\n"
       << "const auto bp = bias + (bt * long(H) + long(h)) * long(N) * long(N);\n";
  } else {
    ss << "const long mb = (mask_shape[0] == 1) ? 0 : long(b);\n"
       << "const auto mp = mask + mb * long(N);\n"
       << "const auto bp = bias + long(h) * long(N) * long(N);\n";
  }
  ss << "{\n"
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
     << "  float alpha = (isinf(rmax) || isinf(row_m)) ? 0.0f : metal::precise::exp2((row_m - rmax) * kLog2E);\n"
     << "  row_m = rmax; row_l *= alpha;\n"
     << "  LF_UNROLL for (int c = 0; c < DF; ++c) {\n"
     << "    thread auto& oe = o[c].thread_elements(); oe[0] *= alpha; oe[1] *= alpha;\n"
     << "  }\n"
     << "  sg_mat p[2]; float rsum = 0.0f;\n"
     << "  LF_UNROLL for (int j = 0; j < 2; ++j) {\n"
     << "    thread auto& e = s[j].thread_elements();\n"
     << "    thread auto& pe = p[j].thread_elements();\n"
     << "    LF_UNROLL for (int t = 0; t < 2; ++t) {\n"
     << "      float pv = (isinf(rmax) || isinf(e[t])) ? 0.0f : metal::precise::exp2((e[t] - rmax) * kLog2E);\n"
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
       << "    float s0 = 1.0f / (1.0f + metal::precise::exp(-(float(gv[0]) + float(gbv[0]))));\n"
       << "    float s1 = 1.0f / (1.0f + metal::precise::exp(-(float(gv[1]) + float(gbv[1]))));\n"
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
// db_o_n2=true:  writes bounded FP32 dBslab[T?, S, H, N, N] (zero atomics, deterministic).
// db_o_n2=false: writes legacy BF16 dBpart[T?, nbg, H, N, N].
std::string MakeSgBwdDqBody(int D, bool qkvg, bool use_bfloat, bool db_o_n2,
                            bool batched = false, bool direct_pack4 = false,
                            bool emit_smem_decl = true) {
  const int DF = D / 8;
  const int LD = D + 8;
  const bool use_slabs_tpl = db_o_n2 && (batched || direct_pack4);
  std::ostringstream ss;
  if (batched) {
    if (qkvg) {
      ss << "const int T = QKVG_shape[0], B = QKVG_shape[1], N = QKVG_shape[2], H = QKVG_shape[4];\n"
         << "const int hd = H * " << D << "; const int ld = 4 * hd;\n";
    } else {
      ss << "const int T = Q_shape[0], B = Q_shape[1], N = Q_shape[2], H = Q_shape[3];\n"
         << "const int hd = H * " << D << "; const int ld = hd;\n";
    }
    ss << "(void)T;\n";
  } else {
    if (qkvg) {
      ss << "const int B = QKVG_shape[0], N = QKVG_shape[1], H = QKVG_shape[3];\n"
         << "const int hd = H * " << D << "; const int ld = 4 * hd;\n";
    } else {
      ss << "const int B = Q_shape[0], N = Q_shape[1], H = Q_shape[2];\n"
         << "const int hd = H * " << D << "; const int ld = hd;\n";
    }
  }
  ss << "const int q0 = int(threadgroup_position_in_grid.x) * 8;\n"
     << "const int h = int(threadgroup_position_in_grid.y);\n"
     << "const int z_id = int(threadgroup_position_in_grid.z);\n"
     << "const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;\n"
     << "const uint tid = uint(sg) * 32u + uint(lane);\n"
     << "constexpr int LD = " << LD << ", DF = " << DF << ";\n";
  if (emit_smem_decl) {
    ss << "threadgroup mat_t smem[" << kBgWarps << " * 32 * LD];\n"
       << "threadgroup float ds_smem[" << (kBgWarps * 128) << "];\n";
  }
  ss << "threadgroup mat_t* smem_sg = smem + int(sg) * (32 * LD);\n"
     << "threadgroup mat_t* Qs = smem_sg;\n"
     << "threadgroup mat_t* Gs = smem_sg + 8 * LD;\n"
     << "threadgroup mat_t* Ks = smem_sg;\n"
     << "threadgroup mat_t* Vs = smem_sg + 16 * LD;\n"
     << "const int sm = int(lane / 16) * 4 + int(lane % 8) / 2;\n"
     << "const int sn = (int(lane / 8) % 2) * 4 + int(lane % 2) * 2;\n"
     << "const int q_row = q0 + sm;\n"
     << "const bool q_in = (q_row < N);\n";
  if (db_o_n2) {
    ss << "const long nbg = (long(B) + " << (kBgWarps - 1) << ") / " << kBgWarps << ";\n"
       << "const long S = " << (use_slabs_tpl ? "long(SLABS)" : "long(threadgroups_per_grid.z)") << ";\n";
    if (batched) {
      ss << "const int t = z_id / int(S);\n"
         << "const int slab = z_id - t * int(S);\n"
         << "const long bt = (bias_shape[0] == 1) ? 0 : long(t);\n"
         << "const auto bp = bias + (bt * long(H) + long(h)) * long(N) * long(N);\n"
         << "device float* dBp = dBslab + ((long(t) * S + long(slab)) * long(H) + long(h)) * long(N) * long(N);\n";
    } else {
      ss << "const int slab = z_id;\n"
         << "const auto bp = bias + long(h) * long(N) * long(N);\n"
         << "device float* dBp = dBslab + (long(slab) * long(H) + long(h)) * long(N) * long(N);\n";
    }
    ss << "const int bg_begin = int((long(slab) * nbg) / S);\n"
       << "const int bg_end = int(((long(slab) + 1) * nbg) / S);\n";
  } else {
    if (batched) {
      ss << "const long nbg = (long(B) + " << (kBgWarps - 1) << ") / " << kBgWarps << ";\n"
         << "const int t = z_id / int(nbg);\n"
         << "const int slab = z_id - t * int(nbg);\n"
         << "const long bt = (bias_shape[0] == 1) ? 0 : long(t);\n"
         << "const auto bp = bias + (bt * long(H) + long(h)) * long(N) * long(N);\n"
         << "device bf16* dBp = dBpart + ((long(t) * nbg + long(slab)) * long(H) + long(h)) * long(N) * long(N);\n";
    } else {
      ss << "const int slab = z_id;\n"
         << "const auto bp = bias + long(h) * long(N) * long(N);\n"
         << "device bf16* dBp = dBpart + (long(slab) * long(H) + long(h)) * long(N) * long(N);\n";
    }
    ss << "const int bg_begin = slab, bg_end = slab + 1;\n";
  }
  ss << "const auto brow = bp + long(q_in ? q_row : 0) * long(N);\n"
     << "const float lo = -1.0e8f, hi = 1.0e8f;\n"
     << "const int smem_base = int(sg) * 128;\n"
     << "for (int bg = bg_begin; bg < bg_end; ++bg) {\n";
  if (db_o_n2) {
    ss << "  const bool first_bg = (bg == bg_begin);\n";
  }
  ss << "  const int b = bg * " << kBgWarps << " + int(sg);\n"
     << "  const bool b_ok = (b < B);\n"
     << "  const int b_clamped = b_ok ? b : 0;\n";
  if (batched) {
    ss << "  const long tb = long(t) * long(B) + long(b_clamped);\n";
  } else {
    ss << "  const long tb = long(b_clamped);\n";
  }
  ss << "  const long bh_hd = tb * long(N) * long(hd) + long(h) * " << D << ";\n"
     << "  const long bhn_off = (tb * H + long(h)) * long(N);\n";
  if (qkvg) {
    ss << "  const long base_b = tb * long(N) * long(ld) + long(h) * " << D << ";\n"
       << "  const device bf16* Qp = QKVG + base_b;\n"
       << "  const device bf16* Kp = QKVG + base_b + hd;\n"
       << "  const device bf16* Vp = QKVG + base_b + 2 * hd;\n";
  } else {
    ss << "  const device bf16* Qp = Q + bh_hd;\n"
       << "  const device bf16* Kp = K + bh_hd;\n"
       << "  const device bf16* Vp = V + bh_hd;\n";
  }
  ss << "  const device bf16* Gp = G + bh_hd;\n";
  if (direct_pack4) {
    ss << "  device bf16* dQp = dQKVG + base_b;\n"
       << "  device bf16* dGp = dQKVG + base_b + 3 * hd;\n"
       << "  const device bf16* dGatep = dGate + bh_hd;\n";
  } else {
    ss << "  device bf16* dQp = dQ + bh_hd;\n";
  }
  ss << "  const auto Lp = L + bhn_off * 2; const auto Dp = D + bhn_off;\n";
  if (batched) {
    ss << "  const long mt = (mask_shape[0] == 1) ? 0 : long(t);\n"
       << "  const long mb = (mask_shape[1] == 1) ? 0 : long(b_clamped);\n"
       << "  const auto mp = mask + (mt * long(mask_shape[1]) + mb) * long(N);\n";
  } else {
    ss << "  const long mb = (mask_shape[0] == 1) ? 0 : long(b_clamped);\n"
       << "  const auto mp = mask + mb * long(N);\n";
  }
  ss << "  sg_mat qf[DF], gf[DF];\n"
     << "  simdgroup_float8x8 dqf[DF];\n"
     << "  LF_UNROLL for (int c = 0; c < DF; ++c) dqf[c] = simdgroup_float8x8(0);\n";
  (void)use_bfloat;
  ss << "  if (b_ok) {\n"
     << "    const int qi = int(lane) >> 2, rq = q0 + qi;\n";
  if (D == 16) {
    ss << "    const int d = int(lane & 3u) * 4;\n"
       << "    bf16x4 qv0 = (rq < N) ? *(const device bf16x4*)(Qp + long(rq) * ld + d) : bf16x4(bf16(0.0f));\n"
       << "    bf16x4 gv0 = (rq < N) ? *(const device bf16x4*)(Gp + long(rq) * hd + d) : bf16x4(bf16(0.0f));\n"
       << "    *(threadgroup mat4_t*)(Qs + qi * LD + d) = to_mat4_bf(qv0);\n"
       << "    *(threadgroup mat4_t*)(Gs + qi * LD + d) = to_mat4_bf(gv0);\n";
  } else {
    ss << "    const int d = int(lane & 3u) * 8;\n"
       << "    bf16x4 qv0 = (rq < N) ? *(const device bf16x4*)(Qp + long(rq) * ld + d) : bf16x4(bf16(0.0f));\n"
       << "    bf16x4 qv1 = (rq < N) ? *(const device bf16x4*)(Qp + long(rq) * ld + d + 4) : bf16x4(bf16(0.0f));\n"
       << "    bf16x4 gv0 = (rq < N) ? *(const device bf16x4*)(Gp + long(rq) * hd + d) : bf16x4(bf16(0.0f));\n"
       << "    bf16x4 gv1 = (rq < N) ? *(const device bf16x4*)(Gp + long(rq) * hd + d + 4) : bf16x4(bf16(0.0f));\n"
       << "    *(threadgroup mat4_t*)(Qs + qi * LD + d) = to_mat4_bf(qv0);\n"
       << "    *(threadgroup mat4_t*)(Qs + qi * LD + d + 4) = to_mat4_bf(qv1);\n"
       << "    *(threadgroup mat4_t*)(Gs + qi * LD + d) = to_mat4_bf(gv0);\n"
       << "    *(threadgroup mat4_t*)(Gs + qi * LD + d + 4) = to_mat4_bf(gv1);\n";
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
     << "  const float di = rok ? Dp[q_row] : 0.0f;\n"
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
     << "            dsv = (metal::precise::exp2((c - lm) * kLog2E) * li) * (dpe[t] - di) * cd;\n"
     << "          }\n"
     << "          dse[t] = to_mat_f(dsv);\n"
     << "          ds_smem[smem_base + sm * 16 + col] = dsv;\n"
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
     << "    device bf16* dqp_row = dQp + long(q_row) * " << (direct_pack4 ? "ld" : "hd") << ";\n";
  if (direct_pack4) {
    ss << "    device bf16* dgp_row = dGp + long(q_row) * ld;\n"
       << "    const device bf16* dgsrc_row = dGatep + long(q_row) * hd;\n";
  }
  ss << "    LF_UNROLL for (int c = 0; c < DF; ++c) {\n"
     << "      thread auto& dqe = dqf[c].thread_elements();\n"
     << "      const int d = c * 8 + sn;\n";
  ss << "      *(device bf16x2*)(dqp_row + d) = bf16x2(bf16(dqe[0]), bf16(dqe[1]));\n";
  if (direct_pack4) {
    ss << "      *(device bf16x2*)(dgp_row + d) = *(const device bf16x2*)(dgsrc_row + d);\n";
  }
  ss << "    }\n"
     << "  }\n"
     << "}\n";
  return ss.str();
}

// Portable simdgroup_matrix Backward dK + dV:
// BK=32 (4 simdgroups x 8 keys), QT=16, LD=D+8; all 4 simdgroups share staged Qs/Gs.
std::string MakeSgBwdDkvBody(int D, bool qkvg, bool use_bfloat,
                             bool batched = false, bool direct_pack4 = false,
                             bool emit_smem_decl = true) {
  const int DF = D / 8;
  const int LD = D + 8;
  std::ostringstream ss;
  if (batched) {
    if (qkvg) {
      ss << "const int " << (direct_pack4 ? "T = QKVG_shape[0], " : "")
         << "B = QKVG_shape[1], N = QKVG_shape[2], H = QKVG_shape[4];\n"
         << "const int hd = H * " << D << "; const int ld = 4 * hd;\n";
    } else {
      ss << "const int B = Q_shape[1], N = Q_shape[2], H = Q_shape[3];\n"
         << "const int hd = H * " << D << "; const int ld = hd;\n";
    }
  } else {
    if (qkvg) {
      ss << "const int B = QKVG_shape[0], N = QKVG_shape[1], H = QKVG_shape[3];\n"
         << "const int hd = H * " << D << "; const int ld = 4 * hd;\n";
    } else {
      ss << "const int B = Q_shape[0], N = Q_shape[1], H = Q_shape[2];\n"
         << "const int hd = H * " << D << "; const int ld = hd;\n";
    }
  }
  ss << "const int h = int(threadgroup_position_in_grid.y);\n";
  if (direct_pack4) {
    ss << "const int nk32 = (N + 31) / 32;\n"
       << "const int gx = int(threadgroups_per_grid.x);\n"
       << "const int local_tg = (int(threadgroup_position_in_grid.z) - gz_dq) * gx + int(threadgroup_position_in_grid.x);\n"
       << "const int tb_total = " << (batched ? "(T * B)" : "B") << ";\n"
       << "if (local_tg >= tb_total * nk32) return;\n"
       << "const int tb = local_tg / nk32;\n"
       << "const int k0 = (local_tg - tb * nk32) * 32;\n";
    if (batched) {
      ss << "const int t = tb / B;\n"
         << "const int b = tb - t * B;\n";
    } else {
      ss << "const int b = tb;\n";
    }
  } else {
    if (batched) {
      ss << "const int tb = int(threadgroup_position_in_grid.z);\n"
         << "const int t = tb / B;\n"
         << "const int b = tb - t * B;\n";
    } else {
      ss << "const int b = int(threadgroup_position_in_grid.z);\n"
         << "const int tb = b;\n"
         << "(void)B;\n";
    }
    ss << "const int k0 = int(threadgroup_position_in_grid.x) * 32;\n";
  }
  ss << "if (k0 >= N) return;\n"
     << "const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;\n"
     << "const uint tid = uint(sg) * 32u + uint(lane);\n"
     << "constexpr int LD = " << LD << ", DF = " << DF << ";\n";
  (void)use_bfloat;
  if (emit_smem_decl) {
    ss << "threadgroup mat_t smem[32 * LD];\n";
  }
  ss << "threadgroup mat_t* Qs = smem;\n"
     << "threadgroup mat_t* Gs = smem + 16 * LD;\n"
     << "const long bh_hd = long(tb) * long(N) * long(hd) + long(h) * " << D << ";\n"
     << "const long bhn_off = (long(tb) * H + long(h)) * long(N);\n";
  if (qkvg) {
    ss << "const long base_b = long(tb) * long(N) * long(ld) + long(h) * " << D << ";\n"
       << "const device bf16* Qp = QKVG + base_b;\n"
       << "const device bf16* Kp = QKVG + base_b + hd;\n"
       << "const device bf16* Vp = QKVG + base_b + 2 * hd;\n";
  } else {
    ss << "const device bf16* Qp = Q + bh_hd;\n"
       << "const device bf16* Kp = K + bh_hd;\n"
       << "const device bf16* Vp = V + bh_hd;\n";
  }
  ss << "const device bf16* Gp = G + bh_hd;\n";
  if (direct_pack4) {
    ss << "device bf16* dKp = dQKVG + base_b + hd;\n"
       << "device bf16* dVp = dQKVG + base_b + 2 * hd;\n";
  } else {
    ss << "device bf16* dKp = dK + bh_hd; device bf16* dVp = dV + bh_hd;\n";
  }
  ss << "const auto Lp = L + bhn_off * 2; const auto Dp = D + bhn_off;\n";
  if (batched) {
    ss << "const long mt = (mask_shape[0] == 1) ? 0 : long(t);\n"
       << "const long mb = (mask_shape[1] == 1) ? 0 : long(b);\n"
       << "const auto mp = mask + (mt * long(mask_shape[1]) + mb) * long(N);\n"
       << "const long bt = (biasT_shape[0] == 1) ? 0 : long(t);\n"
       << "const auto btp = biasT + (bt * long(H) + long(h)) * long(N) * long(N);\n";
  } else {
    ss << "const long mb = (mask_shape[0] == 1) ? 0 : long(b);\n"
       << "const auto mp = mask + mb * long(N);\n"
       << "const auto btp = biasT + long(h) * long(N) * long(N);\n";
  }
  ss << "// Stage K[k0..k0+31] and load kf\n"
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
     << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "  {\n"
     << "    const int qi = int(tid >> 3), q = q0 + qi;\n";
  if (D == 16) {
    ss << "    const int d = int(tid & 7u) * 2;\n"
       << "    bf16x2 qv = (q < N) ? *(const device bf16x2*)(Qp + long(q) * ld + d) : bf16x2(bf16(0.0f));\n"
       << "    bf16x2 gv = (q < N) ? *(const device bf16x2*)(Gp + long(q) * hd + d) : bf16x2(bf16(0.0f));\n"
       << "    *(threadgroup mat2_t*)(Qs + qi * LD + d) = to_mat2_bf(qv);\n"
       << "    *(threadgroup mat2_t*)(Gs + qi * LD + d) = to_mat2_bf(gv);\n";
  } else {
    ss << "    const int d = int(tid & 7u) * 4;\n"
       << "    bf16x4 qv = (q < N) ? *(const device bf16x4*)(Qp + long(q) * ld + d) : bf16x4(bf16(0.0f));\n"
       << "    bf16x4 gv = (q < N) ? *(const device bf16x4*)(Gp + long(q) * hd + d) : bf16x4(bf16(0.0f));\n"
       << "    *(threadgroup mat4_t*)(Qs + qi * LD + d) = to_mat4_bf(qv);\n"
       << "    *(threadgroup mat4_t*)(Gs + qi * LD + d) = to_mat4_bf(gv);\n";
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
     << "          const float di = Dp[cq];\n"
     << "          const float z = ste[t] + mk + float(btrow[cq]);\n"
     << "          const float c = clamp(z, lo, hi);\n"
     << "          const float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "          const float p = metal::precise::exp2((c - lm) * kLog2E) * li;\n"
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
  ss << "  LF_UNROLL for (int j = 0; j < 2; ++j) {\n"
     << "    LF_UNROLL for (int c = 0; c < DF; ++c) {\n"
     << "      sg_mat gf_m, qf_m;\n"
     << "      simdgroup_load(gf_m, Gs + (j * 8) * LD + c * 8, LD);\n"
     << "      simdgroup_multiply_accumulate(dvf[c], pt[j], gf_m, dvf[c]);\n"
     << "      simdgroup_load(qf_m, Qs + (j * 8) * LD + c * 8, LD);\n"
     << "      simdgroup_multiply_accumulate(dkf[c], dst[j], qf_m, dkf[c]);\n"
     << "    }\n"
     << "  }\n";
  ss << "}\n"
     << "if (kr_ok) {\n"
     << "  device bf16* dkp_row = dKp + long(kr) * " << (direct_pack4 ? "ld" : "hd") << ";\n"
     << "  device bf16* dvp_row = dVp + long(kr) * " << (direct_pack4 ? "ld" : "hd") << ";\n"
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

// Combined single-dispatch portable simdgroup_matrix QKVG backward writing dQKVG directly.
std::string MakeSgDirectPack4Body(int D, bool use_bfloat, bool db_o_n2, bool batched) {
  const int LD = D + 8;
  std::ostringstream ss;
  ss << "constexpr int LD_TOP = " << LD << ";\n"
     << "threadgroup mat_t smem[" << kBgWarps << " * 32 * LD_TOP];\n"
     << "threadgroup float ds_smem[" << (kBgWarps * 128) << "];\n";
  if (batched) {
    ss << "const int T_top = QKVG_shape[0];\n";
  }
  if (db_o_n2) {
    ss << "const int gz_dq = " << (batched ? "(T_top * int(SLABS))" : "int(SLABS)") << ";\n";
  } else {
    ss << "const int B_top = " << (batched ? "QKVG_shape[1]" : "QKVG_shape[0]") << ";\n"
       << "const int nbg_top = (B_top + " << (kBgWarps - 1) << ") / " << kBgWarps << ";\n"
       << "const int gz_dq = " << (batched ? "(T_top * nbg_top)" : "nbg_top") << ";\n";
  }
  ss << "const int tg_z_top = int(threadgroup_position_in_grid.z);\n"
     << "if (tg_z_top < gz_dq) {\n"
     << MakeSgBwdDqBody(D, /*qkvg=*/true, use_bfloat, db_o_n2, batched,
                        /*direct_pack4=*/true, /*emit_smem_decl=*/false)
     << "} else {\n"
     << MakeSgBwdDkvBody(D, /*qkvg=*/true, use_bfloat, batched,
                         /*direct_pack4=*/true, /*emit_smem_decl=*/false)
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
if ((plane & 3) == 0 && idx4 + 4 <= plane) {
  float4 acc = float4(0.0f);
  for (long g = 0; g < nslabs; ++g) {
    acc += *(const device float4*)(dBslab + g * plane + idx4);
  }
  *(device vec<bfloat16_t, 4>*)(dBias + idx4) =
      vec<bfloat16_t, 4>(bfloat16_t(acc.x), bfloat16_t(acc.y), bfloat16_t(acc.z), bfloat16_t(acc.w));
} else {
  for (long i = idx4; i < plane && i < idx4 + 4; ++i) {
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
if ((plane & 3) == 0 && idx4 + 4 <= plane) {
  float4 acc = float4(0.0f);
  for (long g = 0; g < nbg; ++g) {
    const vec<bfloat16_t, 4> v = *(const device vec<bfloat16_t, 4>*)(dBpart + g * plane + idx4);
    acc += float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
  }
  *(device vec<bfloat16_t, 4>*)(dBias + idx4) =
      vec<bfloat16_t, 4>(bfloat16_t(acc.x), bfloat16_t(acc.y), bfloat16_t(acc.z), bfloat16_t(acc.w));
} else {
  for (long i = idx4; i < plane && i < idx4 + 4; ++i) {
    float acc = 0.0f; for (long g = 0; g < nbg; ++g) acc += float(dBpart[g * plane + i]);
    dBias[i] = bfloat16_t(acc);
  }
}
)MSL";

const std::string kReduceBiasF32Batched = R"MSL(
const long nslabs = long(dBslab_shape[1]);
const long plane = long(dBslab_shape[2]) * long(dBslab_shape[3]) * long(dBslab_shape[4]);
const long t = long(threadgroup_position_in_grid.y);
const long idx4 = long(thread_position_in_grid.x) * 4;
if (idx4 >= plane) return;
const device float* src_t = dBslab + t * nslabs * plane;
device bfloat16_t* dst_t = dBias + t * plane;
if ((plane & 3) == 0 && idx4 + 4 <= plane) {
  float4 acc = float4(0.0f);
  for (long g = 0; g < nslabs; ++g) {
    acc += *(const device float4*)(src_t + g * plane + idx4);
  }
  *(device vec<bfloat16_t, 4>*)(dst_t + idx4) =
      vec<bfloat16_t, 4>(bfloat16_t(acc.x), bfloat16_t(acc.y), bfloat16_t(acc.z), bfloat16_t(acc.w));
} else {
  for (long i = idx4; i < plane && i < idx4 + 4; ++i) {
    float acc = 0.0f;
    for (long g = 0; g < nslabs; ++g) acc += src_t[g * plane + i];
    dst_t[i] = bfloat16_t(acc);
  }
}
)MSL";

const std::string kReduceBiasBf16Batched = R"MSL(
const long nbg = long(dBpart_shape[1]);
const long plane = long(dBpart_shape[2]) * long(dBpart_shape[3]) * long(dBpart_shape[4]);
const long t = long(threadgroup_position_in_grid.y);
const long idx4 = long(thread_position_in_grid.x) * 4;
if (idx4 >= plane) return;
const device bfloat16_t* src_t = dBpart + t * nbg * plane;
device bfloat16_t* dst_t = dBias + t * plane;
if ((plane & 3) == 0 && idx4 + 4 <= plane) {
  float4 acc = float4(0.0f);
  for (long g = 0; g < nbg; ++g) {
    const vec<bfloat16_t, 4> v = *(const device vec<bfloat16_t, 4>*)(src_t + g * plane + idx4);
    acc += float4(float(v[0]), float(v[1]), float(v[2]), float(v[3]));
  }
  *(device vec<bfloat16_t, 4>*)(dst_t + idx4) =
      vec<bfloat16_t, 4>(bfloat16_t(acc.x), bfloat16_t(acc.y), bfloat16_t(acc.z), bfloat16_t(acc.w));
} else {
  for (long i = idx4; i < plane && i < idx4 + 4; ++i) {
    float acc = 0.0f; for (long g = 0; g < nbg; ++g) acc += float(src_t[g * plane + i]);
    dst_t[i] = bfloat16_t(acc);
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

const mx::fast::CustomKernelFunction& GetDbF32BatchedKernel() {
  static auto* k = new mx::fast::CustomKernelFunction(
      mx::fast::metal_kernel("fbc_flash_tri_bwd_db_f32_batched",
                             {"dBslab"}, {"dBias"}, kReduceBiasF32Batched, "", true, false));
  return *k;
}

const mx::fast::CustomKernelFunction& GetDbBf16BatchedKernel() {
  static auto* k = new mx::fast::CustomKernelFunction(
      mx::fast::metal_kernel("fbc_nax_flash_tri_bwd_db_bf16_batched",
                             {"dBpart"}, {"dBias"}, kReduceBiasBf16Batched, "", true, false));
  return *k;
}

const mx::fast::CustomKernelFunction& GetPack4Kernel() {
  static auto* k = new mx::fast::CustomKernelFunction(
      mx::fast::metal_kernel("fbc_nax_flash_pack4",
                             {"dQ", "dK", "dV", "dGate"}, {"dQKVG"}, kPack4Body, "", true, false));
  return *k;
}

const mx::fast::CustomKernelFunction& GetDrowKernel(int D, bool qkvg, bool batched = false) {
  auto build = [](int d, bool q, bool b) {
    const std::string suf = (b ? "_batched" : "") + std::string(q ? "_qkvg_d" : "_d") + std::to_string(d);
    if (!q) {
      return new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
          "fbc_nax_flash_drow" + suf, {"G", "Y"}, {"D"},
          MakeBwdDrowBody(d, false, b), "", true, false));
    }
    return new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
        "fbc_nax_flash_drow" + suf, {"G_out", "Y_gated", "QKVG", "gb"},
        {"D", "G_attn", "dGate"}, MakeBwdDrowBody(d, true, b), "", true, false));
  };
  if (!batched) {
    if (!qkvg && D == 32) { static auto* k = build(32, false, false); return *k; }
    if (!qkvg && D == 16) { static auto* k = build(16, false, false); return *k; }
    if (qkvg && D == 32)  { static auto* k = build(32, true, false);  return *k; }
    if (qkvg && D == 16)  { static auto* k = build(16, true, false);  return *k; }
  } else {
    if (!qkvg && D == 32) { static auto* k = build(32, false, true); return *k; }
    if (!qkvg && D == 16) { static auto* k = build(16, false, true); return *k; }
    if (qkvg && D == 32)  { static auto* k = build(32, true, true);  return *k; }
    if (qkvg && D == 16)  { static auto* k = build(16, true, true);  return *k; }
  }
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
        MakeBwdDqBody(D, false, /*db_o_n2=*/true),
        kNaxHeader, true, false);
    ks->dq_legacy = mx::fast::metal_kernel(
        "fbc_nax_flash_dq" + suf,
        {"Q", "K", "V", "G", "L", "D", "mask", "bias"}, {"dQ", "dBpart"},
        MakeBwdDqBody(D, false, /*db_o_n2=*/false),
        kNaxHeader, true, false);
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
        MakeBwdDqBody(D, true, /*db_o_n2=*/true),
        kNaxHeader, true, false);
    ks->dq_legacy = mx::fast::metal_kernel(
        "fbc_nax_flash_dq" + suf,
        {"QKVG", "G", "L", "D", "mask", "bias"}, {"dQ", "dBpart"},
        MakeBwdDqBody(D, true, /*db_o_n2=*/false),
        kNaxHeader, true, false);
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

NaxKernels* BuildNaxBatchedKernelSet(int D, bool qkvg) {
  const std::string suf = "_batched" + std::string(qkvg ? "_qkvg_d" : "_d") + std::to_string(D);
  auto* ks = new NaxKernels();
  if (!qkvg) {
    ks->fwd = mx::fast::metal_kernel(
        "fbc_nax_flash_fwd" + suf, {"Q", "K", "V", "mask", "bias"}, {"Y", "L"},
        MakeFwdBody(D, false, /*batched=*/true), kNaxHeader, true, false);
    ks->dq_on2 = mx::fast::metal_kernel(
        "fbc_nax_flash_dq_on2" + suf,
        {"Q", "K", "V", "G", "L", "D", "mask", "bias"}, {"dQ", "dBslab"},
        MakeBwdDqBody(D, false, /*db_o_n2=*/true, /*batched=*/true),
        kNaxHeader, true, false);
    ks->dq_legacy = mx::fast::metal_kernel(
        "fbc_nax_flash_dq" + suf,
        {"Q", "K", "V", "G", "L", "D", "mask", "bias"}, {"dQ", "dBpart"},
        MakeBwdDqBody(D, false, /*db_o_n2=*/false, /*batched=*/true),
        kNaxHeader, true, false);
    ks->dkv = mx::fast::metal_kernel(
        "fbc_nax_flash_dkv" + suf,
        {"Q", "K", "V", "G", "L", "D", "mask", "biasT"}, {"dK", "dV"},
        MakeBwdDkvBody(D, false, /*batched=*/true), kNaxHeader, true, false);
  } else {
    ks->fwd = mx::fast::metal_kernel(
        "fbc_nax_flash_fwd" + suf, {"QKVG", "gb", "mask", "bias"}, {"Y", "L"},
        MakeFwdBody(D, true, /*batched=*/true), kNaxHeader, true, false);
    ks->dq_on2 = mx::fast::metal_kernel(
        "fbc_nax_flash_dq_on2" + suf,
        {"QKVG", "G", "L", "D", "mask", "bias"}, {"dQ", "dBslab"},
        MakeBwdDqBody(D, true, /*db_o_n2=*/true, /*batched=*/true),
        kNaxHeader, true, false);
    ks->dq_legacy = mx::fast::metal_kernel(
        "fbc_nax_flash_dq" + suf,
        {"QKVG", "G", "L", "D", "mask", "bias"}, {"dQ", "dBpart"},
        MakeBwdDqBody(D, true, /*db_o_n2=*/false, /*batched=*/true),
        kNaxHeader, true, false);
    ks->dkv = mx::fast::metal_kernel(
        "fbc_nax_flash_dkv" + suf,
        {"QKVG", "G", "L", "D", "mask", "biasT"}, {"dK", "dV"},
        MakeBwdDkvBody(D, true, /*batched=*/true), kNaxHeader, true, false);
  }
  return ks;
}

const NaxKernels& GetNaxBatchedKernels(int D, bool qkvg) {
  if (!qkvg && D == 32) { static NaxKernels* k = BuildNaxBatchedKernelSet(32, false); return *k; }
  if (!qkvg && D == 16) { static NaxKernels* k = BuildNaxBatchedKernelSet(16, false); return *k; }
  if (qkvg && D == 32)  { static NaxKernels* k = BuildNaxBatchedKernelSet(32, true);  return *k; }
  if (qkvg && D == 16)  { static NaxKernels* k = BuildNaxBatchedKernelSet(16, true);  return *k; }
  throw std::invalid_argument(
      "metaljax flash_tri_attn supports only head_dim in {16, 32}, got " +
      std::to_string(D));
}

const mx::fast::CustomKernelFunction& GetNaxFwdV3BatchedKernel(int D, bool qkvg) {
  auto build = [](int d, bool q) {
    const std::string suf = "_batched" + std::string(q ? "_qkvg_d" : "_d") + std::to_string(d);
    if (!q) {
      return new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
          "fbc_nax_flash_fwd_v3" + suf, {"Q", "K", "V", "mask", "bias"}, {"Y", "L"},
          MakeFwdV3Body(d, false, /*batched=*/true), kNaxHeader, true, false));
    }
    return new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
        "fbc_nax_flash_fwd_v3" + suf, {"QKVG", "gb", "mask", "bias"}, {"Y", "L"},
        MakeFwdV3Body(d, true, /*batched=*/true), kNaxHeader, true, false));
  };
  if (!qkvg && D == 32) { static auto* k = build(32, false); return *k; }
  if (!qkvg && D == 16) { static auto* k = build(16, false); return *k; }
  if (qkvg && D == 32)  { static auto* k = build(32, true);  return *k; }
  if (qkvg && D == 16)  { static auto* k = build(16, true);  return *k; }
  throw std::invalid_argument("metaljax flash_tri_attn supports only head_dim in {16, 32}");
}

const mx::fast::CustomKernelFunction& GetNaxDirectPack4Kernel(
    int D, bool db_o_n2, bool batched) {
  auto build = [](int d, bool on2, bool b) {
    const std::string tag = (on2 ? "_on2" : "_leg") +
                            std::string(b ? "_batched" : "") + "_d" + std::to_string(d);
    const std::string out_db = on2 ? "dBslab" : "dBpart";
    return new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
        "fbc_nax_flash_qkvg_dqkv_direct" + tag,
        {"QKVG", "G", "L", "D", "mask", "bias", "biasT", "dGate"},
        {"dQKVG", out_db},
        MakeNaxDirectPack4Body(d, on2, b),
        kNaxHeader, true, false));
  };
  const int d_idx = (D == 32) ? 1 : ((D == 16) ? 0 : -1);
  if (d_idx < 0) {
    throw std::invalid_argument("metaljax flash_tri_attn supports only head_dim in {16, 32}");
  }
  static mx::fast::CustomKernelFunction* cache[2][2][2] = {};
  const int on2_i = db_o_n2 ? 1 : 0;
  const int b_i = batched ? 1 : 0;
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  auto*& slot = cache[d_idx][on2_i][b_i];
  if (!slot) {
    slot = build(D, db_o_n2, batched);
  }
  return *slot;
}

struct SgKernels {
  mx::fast::CustomKernelFunction fwd, dq_on2, dq_legacy, dkv;
};

SgKernels* BuildSgKernelSet(int D, bool qkvg, bool use_bfloat) {
  const std::string hdr = MakeSgHeader(use_bfloat);
  const std::string dt = use_bfloat ? "_bf16" : "_fp32";
  const std::string suf = dt + (qkvg ? "_qkvg_d" : "_d") + std::to_string(D);
  auto* ks = new SgKernels();
  if (!qkvg) {
    ks->fwd = mx::fast::metal_kernel(
        "fbc_sg_flash_fwd" + suf, {"Q", "K", "V", "mask", "bias"}, {"Y", "L"},
        MakeSgFwdBody(D, false), hdr, true, false);
    ks->dq_on2 = mx::fast::metal_kernel(
        "fbc_sg_flash_dq_on2" + suf,
        {"Q", "K", "V", "G", "L", "D", "mask", "bias"}, {"dQ", "dBslab"},
        MakeSgBwdDqBody(D, false, use_bfloat, /*db_o_n2=*/true), hdr, true, false);
    ks->dq_legacy = mx::fast::metal_kernel(
        "fbc_sg_flash_dq" + suf,
        {"Q", "K", "V", "G", "L", "D", "mask", "bias"}, {"dQ", "dBpart"},
        MakeSgBwdDqBody(D, false, use_bfloat, /*db_o_n2=*/false), hdr, true, false);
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
        MakeSgBwdDqBody(D, true, use_bfloat, /*db_o_n2=*/true), hdr, true, false);
    ks->dq_legacy = mx::fast::metal_kernel(
        "fbc_sg_flash_dq" + suf,
        {"QKVG", "G", "L", "D", "mask", "bias"}, {"dQ", "dBpart"},
        MakeSgBwdDqBody(D, true, use_bfloat, /*db_o_n2=*/false), hdr, true, false);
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

SgKernels* BuildSgBatchedKernelSet(int D, bool qkvg, bool use_bfloat) {
  const std::string hdr = MakeSgHeader(use_bfloat);
  const std::string dt = use_bfloat ? "_bf16" : "_fp32";
  const std::string suf = dt + "_batched" + (qkvg ? "_qkvg_d" : "_d") + std::to_string(D);
  auto* ks = new SgKernels();
  if (!qkvg) {
    ks->fwd = mx::fast::metal_kernel(
        "fbc_sg_flash_fwd" + suf, {"Q", "K", "V", "mask", "bias"}, {"Y", "L"},
        MakeSgFwdBody(D, false, /*batched=*/true), hdr, true, false);
    ks->dq_on2 = mx::fast::metal_kernel(
        "fbc_sg_flash_dq_on2" + suf,
        {"Q", "K", "V", "G", "L", "D", "mask", "bias"}, {"dQ", "dBslab"},
        MakeSgBwdDqBody(D, false, use_bfloat, /*db_o_n2=*/true, /*batched=*/true),
        hdr, true, false);
    ks->dq_legacy = mx::fast::metal_kernel(
        "fbc_sg_flash_dq" + suf,
        {"Q", "K", "V", "G", "L", "D", "mask", "bias"}, {"dQ", "dBpart"},
        MakeSgBwdDqBody(D, false, use_bfloat, /*db_o_n2=*/false, /*batched=*/true),
        hdr, true, false);
    ks->dkv = mx::fast::metal_kernel(
        "fbc_sg_flash_dkv" + suf,
        {"Q", "K", "V", "G", "L", "D", "mask", "biasT"}, {"dK", "dV"},
        MakeSgBwdDkvBody(D, false, use_bfloat, /*batched=*/true), hdr, true, false);
  } else {
    ks->fwd = mx::fast::metal_kernel(
        "fbc_sg_flash_fwd" + suf, {"QKVG", "gb", "mask", "bias"}, {"Y", "L"},
        MakeSgFwdBody(D, true, /*batched=*/true), hdr, true, false);
    ks->dq_on2 = mx::fast::metal_kernel(
        "fbc_sg_flash_dq_on2" + suf,
        {"QKVG", "G", "L", "D", "mask", "bias"}, {"dQ", "dBslab"},
        MakeSgBwdDqBody(D, true, use_bfloat, /*db_o_n2=*/true, /*batched=*/true),
        hdr, true, false);
    ks->dq_legacy = mx::fast::metal_kernel(
        "fbc_sg_flash_dq" + suf,
        {"QKVG", "G", "L", "D", "mask", "bias"}, {"dQ", "dBpart"},
        MakeSgBwdDqBody(D, true, use_bfloat, /*db_o_n2=*/false, /*batched=*/true),
        hdr, true, false);
    ks->dkv = mx::fast::metal_kernel(
        "fbc_sg_flash_dkv" + suf,
        {"QKVG", "G", "L", "D", "mask", "biasT"}, {"dK", "dV"},
        MakeSgBwdDkvBody(D, true, use_bfloat, /*batched=*/true), hdr, true, false);
  }
  return ks;
}

const SgKernels& GetSgBatchedKernels(int D, bool qkvg, bool use_bfloat) {
  if (use_bfloat) {
    if (!qkvg && D == 32) { static SgKernels* k = BuildSgBatchedKernelSet(32, false, true); return *k; }
    if (!qkvg && D == 16) { static SgKernels* k = BuildSgBatchedKernelSet(16, false, true); return *k; }
    if (qkvg && D == 32)  { static SgKernels* k = BuildSgBatchedKernelSet(32, true, true);  return *k; }
    if (qkvg && D == 16)  { static SgKernels* k = BuildSgBatchedKernelSet(16, true, true);  return *k; }
  } else {
    if (!qkvg && D == 32) { static SgKernels* k = BuildSgBatchedKernelSet(32, false, false); return *k; }
    if (!qkvg && D == 16) { static SgKernels* k = BuildSgBatchedKernelSet(16, false, false); return *k; }
    if (qkvg && D == 32)  { static SgKernels* k = BuildSgBatchedKernelSet(32, true, false);  return *k; }
    if (qkvg && D == 16)  { static SgKernels* k = BuildSgBatchedKernelSet(16, true, false);  return *k; }
  }
  throw std::invalid_argument(
      "metaljax flash_tri_attn supports only head_dim in {16, 32}, got " +
      std::to_string(D));
}

const mx::fast::CustomKernelFunction& GetSgDirectPack4Kernel(
    int D, bool use_bfloat, bool db_o_n2, bool batched) {
  const int d_idx = (D == 32) ? 1 : ((D == 16) ? 0 : -1);
  if (d_idx < 0) {
    throw std::invalid_argument("metaljax flash_tri_attn supports only head_dim in {16, 32}");
  }
  static mx::fast::CustomKernelFunction* cache[2][2][2][2] = {};
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  auto*& slot = cache[d_idx][use_bfloat ? 1 : 0][db_o_n2 ? 1 : 0][batched ? 1 : 0];
  if (!slot) {
    const std::string hdr = MakeSgHeader(use_bfloat);
    const std::string tag = (use_bfloat ? "_bf16" : "_fp32") +
                            std::string(db_o_n2 ? "_on2" : "_leg") +
                            (batched ? "_batched" : "") + "_d" + std::to_string(D);
    slot = new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
        "fbc_sg_flash_qkvg_dqkv_direct" + tag,
        {"QKVG", "G", "L", "D", "mask", "bias", "biasT", "dGate"},
        {"dQKVG", db_o_n2 ? "dBslab" : "dBpart"},
        MakeSgDirectPack4Body(D, use_bfloat, db_o_n2, batched),
        hdr, true, false));
  }
  return *slot;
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
  int gen = DeviceAppleGpuGen();
  if (const char* override_arch = std::getenv("MLX_METAL_GPU_ARCH")) {
    if (override_arch[0] != '\0') {
      int ogen = ParseAppleGpuArch(override_arch).first;
      if (ogen > 0) gen = std::min(gen, ogen);
    }
  }
  // Apple9+ (M3 g15, M4 g16, M5 g17+) supports hardware simdgroup_bfloat8x8.
  const bool hw_supports_bf16 = (gen >= 15);
  if (const char* dt = std::getenv("METALJAX_SIMDGROUP_FLASH_DTYPE")) {
    std::string v(dt);
    for (char& c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (v == "fp16" || v == "half") return false;
    if (v == "bf16" || v == "bfloat") return hw_supports_bf16;
  }
  return hw_supports_bf16;
}

inline mx::array AsContigBf16(const mx::array& a) {
  mx::array b = (a.dtype() == mx::bfloat16) ? a : mx::astype(a, mx::bfloat16);
  return mx::contiguous(b);
}

inline mx::array AsContigF32(const mx::array& a) {
  mx::array b = (a.dtype() == mx::float32) ? a : mx::astype(a, mx::float32);
  return mx::contiguous(b);
}

inline mx::array CastIfNeeded(const mx::array& a, mx::Dtype dt) {
  return (a.dtype() == dt) ? a : mx::astype(a, dt);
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

bool FlashDbSlabEnabled() {
  return ResolveDbMode() == DbMode::kSlab;
}

bool FlashTriAttnQkvFgBwdFastEligible(int T, int B, int N, int H, int D, int C) {
  if (T <= 0 || B <= 0 || N <= 0 || H <= 0 || C <= 0) return false;
  if (D != 16 && D != 32) return false;
  const int HD = H * D;
  const long hnn = static_cast<long>(H) * static_cast<long>(N) * static_cast<long>(N);
  const long bn = static_cast<long>(B) * static_cast<long>(N);
  const long tbhn = static_cast<long>(T) * static_cast<long>(B) *
                    static_cast<long>(H) * static_cast<long>(N);
  return !ForceSimdgroupFlash() && Metal4NaxAvailable() &&
         (ResolveDbMode() == DbMode::kSlab) && ZeroCopyQkvgBwdEnabled() &&
         HD <= 128 && (C & 15) == 0 && (HD & 15) == 0 &&
         bn >= 8 && hnn >= 8 && tbhn >= 8;
}

bool FlashDirectPack4Enabled() {
  const std::string v = LowerEnv("METALJAX_FLASH_DIRECT_PACK4");
  if (v == "0") return false;
  return true;
}

bool FlashDirectPack4Enabled(int N, int /*T*/) {
  const std::string v = LowerEnv("METALJAX_FLASH_DIRECT_PACK4");
  if (v == "0") return false;
  if (v == "1") return true;
  return N <= kDirectPack4AutoMaxN;
}

namespace {

mx::array NormalizeBatchedMask(const mx::array& mask, int T, int B, int N, const char* op) {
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

mx::array NormalizeBatchedGb(const mx::array& gb, int T, int H, int D, const char* op) {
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

void ValidateBatchedBias(const mx::array& bias, int T, int H, int N, const char* op) {
  if (bias.ndim() != 4 ||
      (bias.shape(0) != 1 && bias.shape(0) != T) ||
      bias.shape(1) != H || bias.shape(2) != N || bias.shape(3) != N) {
    throw std::invalid_argument(std::string(op) + ": invalid bias[Tb,H,N,N] shape");
  }
}

void ValidateSameShape(const mx::array& a, const mx::array& b, const char* op, const char* label) {
  if (a.shape() != b.shape()) {
    throw std::invalid_argument(std::string(op) + ": " + label + " shape mismatch");
  }
}

}  // namespace

namespace {
bool TriAttnMwUseForShape(int T, int B, int N, int H, int D,
                          const mx::array& mask, const mx::array& bias,
                          bool bwd, long total_rows = 8);
thread_local bool g_in_mw_bwd_fallback = false;
thread_local bool g_in_kv_coop_fallback = false;
std::vector<mx::array> RunTriAttnMwFwdQkv(
    const mx::array& Q, const mx::array& K, const mx::array& V,
    const mx::array& mask, const mx::array& bias,
    int T, int B, int N, int H, int D, bool batched);
std::vector<mx::array> RunTriAttnMwFwdQkvg(
    const mx::array& QKVG, const mx::array& gb,
    const mx::array& mask, const mx::array& bias,
    int T, int B, int N, int H, int D, bool batched);
std::vector<mx::array> RunTriAttnMwBwdQkv(
    const mx::array& Q, const mx::array& K, const mx::array& V,
    const mx::array& Y, const mx::array& L, const mx::array& G,
    const mx::array& mask, const mx::array& bias,
    int T, int B, int N, int H, int D, bool batched);
std::vector<mx::array> RunTriAttnMwBwdQkvg(
    const mx::array& QKVG, const mx::array& gb,
    const mx::array& Y_gated, const mx::array& L, const mx::array& G_out,
    const mx::array& mask, const mx::array& bias,
    int T, int B, int N, int H, int D, bool batched);
}  // namespace

std::vector<mx::array> FlashTriAttnForward(const std::vector<mx::array>& xs) {
  const mx::Dtype q_dt = xs[0].dtype();
  mx::array Q = AsContigBf16(xs[0]);
  mx::array K = AsContigBf16(xs[1]);
  mx::array V = AsContigBf16(xs[2]);
  mx::array mask = AsContigBf16(xs[3]);
  mx::array bias = AsContigBf16(xs[4]);
  if (Q.ndim() != 4) throw std::invalid_argument("FlashTriAttnForward: Q must be 4D");
  const int B = Q.shape(0), N = Q.shape(1), H = Q.shape(2), D = Q.shape(3);
  // MLX fast::metal_kernel promotes input buffers with size() < 8 to `constant`;
  // NAX kernels cast mask/bias to `const device bf16x4*`, so route tiny inputs
  // through the scalar-indexed simdgroup kernels (zero fast-path overhead).
  const bool use_nax = SelectFlashBackend(D, "FlashTriAttnForward") &&
                       mask.size() >= 8 && bias.size() >= 8;
  if (B == 0 || N == 0 || H == 0) {
    return {mx::zeros({B, N, H, D}, q_dt), mx::zeros({B, H, N, 2}, mx::float32)};
  }
  std::vector<mx::array> outs;
  if (use_nax) {
    if (TriAttnMwUseForShape(1, B, N, H, D, mask, bias, /*bwd=*/false)) {
      auto mw = RunTriAttnMwFwdQkv(Q, K, V, mask, bias, 1, B, N, H, D, /*batched=*/false);
      mw[0] = CastIfNeeded(mw[0], q_dt);
      return mw;
    }
    const NaxTileVariant tv = ResolveNaxTileVariant();
    if (UseV3Fwd(tv, N)) {
      const auto& kf = GetNaxFwdV3Kernel(D, /*qkvg=*/false);
      const int BQ = 32 * kFwdWarps;
      const int nblocks = (N + BQ - 1) / BQ;
      outs = kf({Q, K, V, mask, bias}, {{B, N, H, D}, {B, H, N, 2}},
                {mx::bfloat16, mx::float32},
                {nblocks * kFwdWarps * 32, H, B}, {kFwdWarps * 32, 1, 1},
                {}, std::nullopt, false, {});
    } else {
      const auto& k = GetNaxKernels(D, /*qkvg=*/false);
      const int BQ = 16 * kFwdWarps;
      const int nblocks = (N + BQ - 1) / BQ;
      outs = k.fwd({Q, K, V, mask, bias}, {{B, N, H, D}, {B, H, N, 2}},
                   {mx::bfloat16, mx::float32},
                   {nblocks * kFwdWarps * 32, H, B}, {kFwdWarps * 32, 1, 1},
                   {}, std::nullopt, false, {});
    }
  } else {
    const auto& k = GetSgKernels(D, /*qkvg=*/false, SimdgroupBfloatAvailable());
    const int nblocks = (N + 31) / 32;
    outs = k.fwd({Q, K, V, mask, bias}, {{B, N, H, D}, {B, H, N, 2}},
                 {mx::bfloat16, mx::float32},
                 {nblocks * 128, H, B}, {128, 1, 1},
                 {}, std::nullopt, false, {});
  }
  outs[0] = CastIfNeeded(outs[0], q_dt);
  return outs;
}

std::vector<mx::array> FlashTriAttnBackward(const std::vector<mx::array>& xs) {
  // xs: Q, K, V, Y, L[B,H,N,2], G, mask, bias
  const mx::Dtype q_dt = xs[0].dtype();
  const mx::Dtype k_dt = xs[1].dtype();
  const mx::Dtype v_dt = xs[2].dtype();
  const mx::Dtype bias_dt = xs[7].dtype();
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
  // Route tiny inputs away from NAX `const device` vector casts (mask/bias/L/Drow).
  const bool use_nax = SelectFlashBackend(D, "FlashTriAttnBackward") &&
                       mask.size() >= 8 && bias.size() >= 8 &&
                       long(B) * long(H) * long(N) >= 8;
  if (B == 0 || N == 0 || H == 0) {
    return {mx::zeros({B, N, H, D}, q_dt),
            mx::zeros({B, N, H, D}, k_dt),
            mx::zeros({B, N, H, D}, v_dt),
            mx::zeros({H, N, N}, bias_dt)};
  }
  if (use_nax && TriAttnMwUseForShape(1, B, N, H, D, mask, bias, /*bwd=*/true, long(B) * long(H) * long(N))) {
    auto mw = RunTriAttnMwBwdQkv(Q, K, V, Y, L, G, mask, bias, 1, B, N, H, D, /*batched=*/false);
    return {CastIfNeeded(mw[0], q_dt),
            CastIfNeeded(mw[1], k_dt),
            CastIfNeeded(mw[2], v_dt),
            CastIfNeeded(mw[3], bias_dt)};
  }
  const DbMode db_mode = ResolveDbMode();
  const bool db_o_n2 = (db_mode == DbMode::kSlab);
  const int nbg = (B + kBgWarps - 1) / kBgWarps;
  const int drow_tgs = (B * N * H + 7) / 8;
  const long plane4 = (long(H) * long(N) * long(N) + 3) / 4;
  const int red_grid = static_cast<int>(((plane4 + 255) / 256) * 256);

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
      const int nslabs = ResolveDbSlabs(nq16, H, nbg, 1, N);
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
      const int nslabs = ResolveDbSlabs(nq8, H, nbg);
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
  const bool db_tiny = (long(H) * long(N) * long(N) < 8);
  auto dBias =
      db_tiny
          ? mx::astype(
                mx::sum(db_o_n2 ? dq_db[1] : mx::astype(dq_db[1], mx::float32),
                        0),
                mx::bfloat16)
          : db_k({dq_db[1]}, {{H, N, N}}, {mx::bfloat16},
                 {red_grid, 1, 1}, {256, 1, 1},
                 {}, std::nullopt, false, {})[0];
  return {CastIfNeeded(dq_db[0], q_dt),
          CastIfNeeded(dkv[0], k_dt),
          CastIfNeeded(dkv[1], v_dt),
          CastIfNeeded(dBias, bias_dt)};
}

std::vector<mx::array> FlashTriAttnQkvgForward(const std::vector<mx::array>& xs) {
  // xs: QKVG[B,N,4,H,D], gb[H,D], mask[Bm,1,1,N], bias[H,N,N]
  const mx::Dtype q_dt = xs[0].dtype();
  mx::array QKVG = AsContigBf16(xs[0]);
  mx::array gb = AsContigBf16(xs[1]);
  mx::array mask = AsContigBf16(xs[2]);
  mx::array bias = AsContigBf16(xs[3]);
  if (QKVG.ndim() != 5 || QKVG.shape(2) != 4) {
    throw std::invalid_argument("FlashTriAttnQkvgForward: QKVG must be [B,N,4,H,D]");
  }
  const int B = QKVG.shape(0), N = QKVG.shape(1), H = QKVG.shape(3), D = QKVG.shape(4);
  const bool use_nax = SelectFlashBackend(D, "FlashTriAttnQkvgForward") &&
                       mask.size() >= 8 && bias.size() >= 8;
  if (B == 0 || N == 0 || H == 0) {
    return {mx::zeros({B, N, H, D}, q_dt), mx::zeros({B, H, N, 2}, mx::float32)};
  }
  std::vector<mx::array> outs;
  if (use_nax) {
    if (TriAttnMwUseForShape(1, B, N, H, D, mask, bias, /*bwd=*/false)) {
      auto mw = RunTriAttnMwFwdQkvg(QKVG, gb, mask, bias, 1, B, N, H, D, /*batched=*/false);
      mw[0] = CastIfNeeded(mw[0], q_dt);
      return mw;
    }
    const NaxTileVariant tv = ResolveNaxTileVariant();
    if (UseV3Fwd(tv, N)) {
      const auto& kf = GetNaxFwdV3Kernel(D, /*qkvg=*/true);
      const int BQ = 32 * kFwdWarps;
      const int nblocks = (N + BQ - 1) / BQ;
      outs = kf({QKVG, gb, mask, bias}, {{B, N, H, D}, {B, H, N, 2}},
                {mx::bfloat16, mx::float32},
                {nblocks * kFwdWarps * 32, H, B}, {kFwdWarps * 32, 1, 1},
                {}, std::nullopt, false, {});
    } else {
      const auto& k = GetNaxKernels(D, /*qkvg=*/true);
      const int BQ = 16 * kFwdWarps;
      const int nblocks = (N + BQ - 1) / BQ;
      outs = k.fwd({QKVG, gb, mask, bias}, {{B, N, H, D}, {B, H, N, 2}},
                   {mx::bfloat16, mx::float32},
                   {nblocks * kFwdWarps * 32, H, B}, {kFwdWarps * 32, 1, 1},
                   {}, std::nullopt, false, {});
    }
  } else {
    const auto& k = GetSgKernels(D, /*qkvg=*/true, SimdgroupBfloatAvailable());
    const int nblocks = (N + 31) / 32;
    outs = k.fwd({QKVG, gb, mask, bias}, {{B, N, H, D}, {B, H, N, 2}},
                 {mx::bfloat16, mx::float32},
                 {nblocks * 128, H, B}, {128, 1, 1},
                 {}, std::nullopt, false, {});
  }
  outs[0] = CastIfNeeded(outs[0], q_dt);
  return outs;
}

std::vector<mx::array> FlashTriAttnQkvgBackward(const std::vector<mx::array>& xs) {
  // xs: QKVG, gb, Y_gated, L[B,H,N,2], G_out, mask, bias
  const mx::Dtype q_dt = xs[0].dtype();
  const mx::Dtype bias_dt = xs[6].dtype();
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
  const bool use_nax = SelectFlashBackend(D, "FlashTriAttnQkvgBackward") &&
                       mask.size() >= 8 && bias.size() >= 8 &&
                       long(B) * long(H) * long(N) >= 8;
  if (B == 0 || N == 0 || H == 0) {
    return {mx::zeros({B, N, 4, H, D}, q_dt), mx::zeros({H, N, N}, bias_dt)};
  }
  const int M = B * N, HD = H * D;
  const DbMode db_mode = ResolveDbMode();
  const bool db_o_n2 = (db_mode == DbMode::kSlab);
  if (use_nax && db_o_n2 &&
      TriAttnMwUseForShape(1, B, N, H, D, mask, bias, /*bwd=*/true, long(B) * long(H) * long(N))) {
    auto mw = RunTriAttnMwBwdQkvg(
        QKVG, gb, Y_gated, L, G_out, mask, bias, 1, B, N, H, D, /*batched=*/false);
    return {CastIfNeeded(mw[0], q_dt), CastIfNeeded(mw[1], bias_dt)};
  }
  const int nbg = (B + kBgWarps - 1) / kBgWarps;
  if (use_nax && db_o_n2 && ZeroCopyQkvgBwdEnabled() &&
      N >= ZeroCopyMinN() && long(H) * long(N) * long(N) >= 8) {
    const int nq16 = (N + 15) / 16;
    const int nslabs = ResolveDbSlabs(nq16, H, nbg, 1, N);
    auto qkvg5 = mx::reshape(QKVG, {1, B, N, 4, H, D});
    auto gb3 = mx::reshape(gb, {1, H, D});
    auto y5 = mx::reshape(Y_gated, {1, B, N, H, D});
    auto l5 = mx::reshape(L, {1, B, H, N, 2});
    auto g5 = mx::reshape(G_out, {1, B, N, H, D});
    auto m5 = mx::reshape(mask, {1, mask.shape(0), 1, 1, N});
    auto b4 = mx::reshape(bias, {1, H, N, N});
    auto prim = std::make_shared<QkvgBwdZeroCopyPrimitive>(
        mx::default_stream(mx::Device::gpu), 1, B, N, H, D, nslabs);
    auto outs = mx::array::make_arrays(
        {{B, N, 4, H, D}, {H, N, N}}, {mx::bfloat16, mx::bfloat16},
        prim, {qkvg5, gb3, y5, l5, g5, m5, b4});
    return {CastIfNeeded(outs[0], q_dt), CastIfNeeded(outs[1], bias_dt)};
  }
  const int drow_tgs = (B * N * H + 7) / 8;
  const long plane4 = (long(H) * long(N) * long(N) + 3) / 4;
  const int red_grid = static_cast<int>(((plane4 + 255) / 256) * 256);
  const bool direct_pack4 = FlashDirectPack4Enabled(N, 1);

  auto dg = GetDrowKernel(D, /*qkvg=*/true)(
      {G_out, Y_gated, QKVG, gb},
      {{B, H, N}, {B, N, H, D}, {B, N, H, D}},
      {mx::float32, mx::bfloat16, mx::bfloat16},
      {drow_tgs * 256, 1, 1}, {256, 1, 1},
      {}, std::nullopt, false, {});
  auto biasT = mx::contiguous(mx::swapaxes(bias, -1, -2));

  const auto& db_k = db_o_n2 ? GetDbF32Kernel() : GetDbBf16Kernel();
  const bool db_tiny = (long(H) * long(N) * long(N) < 8);
  if (direct_pack4) {
    std::vector<mx::array> combined;
    if (use_nax) {
      const int nq16 = (N + 15) / 16;
      const int nslabs = db_o_n2 ? ResolveDbSlabs(nq16, H, nbg) : nbg;
      const int gz_dq = nslabs;
      const int gz_dkv = nbg;
      const auto& ck = GetNaxDirectPack4Kernel(D, db_o_n2, /*batched=*/false);
      std::vector<std::pair<std::string, mx::fast::TemplateArg>> tpl;
      if (db_o_n2) tpl.push_back({"SLABS", nslabs});
      combined = ck({QKVG, dg[1], L, dg[0], mask, bias, biasT, dg[2]},
                    {{B, N, 4, H, D}, {nslabs, H, N, N}},
                    {mx::bfloat16, db_o_n2 ? mx::float32 : mx::bfloat16},
                    {nq16 * kBgWarps * 32, H, gz_dq + gz_dkv},
                    {kBgWarps * 32, 1, 1},
                    tpl, std::nullopt, false, {});
    } else {
      const int nq8 = (N + 7) / 8;
      const int nk32 = (N + 31) / 32;
      const int nslabs = db_o_n2 ? ResolveDbSlabs(nq8, H, nbg) : nbg;
      const int gz_dq = nslabs;
      const int gz_dkv = (B * nk32 + nq8 - 1) / nq8;
      const auto& ck = GetSgDirectPack4Kernel(
          D, SimdgroupBfloatAvailable(), db_o_n2, /*batched=*/false);
      std::vector<std::pair<std::string, mx::fast::TemplateArg>> tpl;
      if (db_o_n2) tpl.push_back({"SLABS", nslabs});
      combined = ck({QKVG, dg[1], L, dg[0], mask, bias, biasT, dg[2]},
                    {{B, N, 4, H, D}, {nslabs, H, N, N}},
                    {mx::bfloat16, db_o_n2 ? mx::float32 : mx::bfloat16},
                    {nq8 * 128, H, gz_dq + gz_dkv}, {128, 1, 1},
                    tpl, std::nullopt, false, {});
    }
    auto dBias =
        db_tiny
            ? mx::astype(
                  mx::sum(db_o_n2 ? combined[1] : mx::astype(combined[1], mx::float32),
                          0),
                  mx::bfloat16)
            : db_k({combined[1]}, {{H, N, N}}, {mx::bfloat16},
                   {red_grid, 1, 1}, {256, 1, 1},
                   {}, std::nullopt, false, {})[0];
    return {CastIfNeeded(combined[0], q_dt), CastIfNeeded(dBias, bias_dt)};
  }

  const int pack_grid = ((M * (HD / 4) + 255) / 256) * 256;
  std::vector<mx::array> dq_db, dkv;
  if (use_nax) {
    const auto& k = GetNaxKernels(D, /*qkvg=*/true);
    const int nblocks = (N + 16 * kDkvWarps - 1) / (16 * kDkvWarps);
    const int nq16 = (N + 15) / 16;
    if (db_o_n2) {
      const int nslabs = ResolveDbSlabs(nq16, H, nbg, 1, N);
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
      const int nslabs = ResolveDbSlabs(nq8, H, nbg);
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

  auto dBias =
      db_tiny
          ? mx::astype(
                mx::sum(db_o_n2 ? dq_db[1] : mx::astype(dq_db[1], mx::float32),
                        0),
                mx::bfloat16)
          : db_k({dq_db[1]}, {{H, N, N}}, {mx::bfloat16},
                 {red_grid, 1, 1}, {256, 1, 1},
                 {}, std::nullopt, false, {})[0];
  auto dQKVG_flat = GetPack4Kernel()(
      {mx::reshape(dq_db[0], {M, HD}), mx::reshape(dkv[0], {M, HD}),
       mx::reshape(dkv[1], {M, HD}), mx::reshape(dg[2], {M, HD})},
      {{M, 4 * HD}}, {mx::bfloat16},
      {pack_grid, 1, 1}, {256, 1, 1},
      {}, std::nullopt, false, {})[0];
  return {CastIfNeeded(mx::reshape(dQKVG_flat, {B, N, 4, H, D}), q_dt),
          CastIfNeeded(dBias, bias_dt)};
}

std::vector<mx::array> FlashTriAttnBatchedForward(const std::vector<mx::array>& xs) {
  if (xs.size() != 5) {
    throw std::invalid_argument("FlashTriAttnBatchedForward: expected 5 inputs");
  }
  if (xs[0].ndim() != 5) {
    throw std::invalid_argument("FlashTriAttnBatchedForward: Q must be 5D [T,B,N,H,D]");
  }
  const int T = xs[0].shape(0), B = xs[0].shape(1), N = xs[0].shape(2);
  const int H = xs[0].shape(3), D = xs[0].shape(4);
  ValidateSameShape(xs[1], xs[0], "FlashTriAttnBatchedForward", "K");
  ValidateSameShape(xs[2], xs[0], "FlashTriAttnBatchedForward", "V");
  mx::array mask_in = NormalizeBatchedMask(xs[3], T, B, N, "FlashTriAttnBatchedForward");
  ValidateBatchedBias(xs[4], T, H, N, "FlashTriAttnBatchedForward");
  if (T == 1) {
    auto outs = FlashTriAttnForward({
        mx::reshape(xs[0], {B, N, H, D}),
        mx::reshape(xs[1], {B, N, H, D}),
        mx::reshape(xs[2], {B, N, H, D}),
        mx::reshape(mask_in, {mask_in.shape(1), 1, 1, N}),
        mx::reshape(xs[4], {H, N, N}),
    });
    return {mx::reshape(outs[0], {1, B, N, H, D}),
            mx::reshape(outs[1], {1, B, H, N, 2})};
  }
  const mx::Dtype q_dt = xs[0].dtype();
  mx::array Q = AsContigBf16(xs[0]);
  mx::array K = AsContigBf16(xs[1]);
  mx::array V = AsContigBf16(xs[2]);
  mx::array mask = AsContigBf16(mask_in);
  mx::array bias = AsContigBf16(xs[4]);
  const bool use_nax = SelectFlashBackend(D, "FlashTriAttnBatchedForward") &&
                       mask.size() >= 8 && bias.size() >= 8;
  if (T == 0 || B == 0 || N == 0 || H == 0) {
    return {mx::zeros({T, B, N, H, D}, q_dt), mx::zeros({T, B, H, N, 2}, mx::float32)};
  }
  const int tb_total = T * B;
  std::vector<mx::array> outs;
  if (use_nax) {
    if (TriAttnMwUseForShape(T, B, N, H, D, mask, bias, /*bwd=*/false)) {
      auto mw = RunTriAttnMwFwdQkv(Q, K, V, mask, bias, T, B, N, H, D, /*batched=*/true);
      mw[0] = CastIfNeeded(mw[0], q_dt);
      return mw;
    }
    const NaxTileVariant tv = ResolveNaxTileVariant();
    if (UseV3Fwd(tv, N)) {
      const auto& kf = GetNaxFwdV3BatchedKernel(D, /*qkvg=*/false);
      const int BQ = 32 * kFwdWarps;
      const int nblocks = (N + BQ - 1) / BQ;
      outs = kf({Q, K, V, mask, bias}, {{T, B, N, H, D}, {T, B, H, N, 2}},
                {mx::bfloat16, mx::float32},
                {nblocks * kFwdWarps * 32, H, tb_total}, {kFwdWarps * 32, 1, 1},
                {}, std::nullopt, false, {});
    } else {
      const auto& k = GetNaxBatchedKernels(D, /*qkvg=*/false);
      const int BQ = 16 * kFwdWarps;
      const int nblocks = (N + BQ - 1) / BQ;
      outs = k.fwd({Q, K, V, mask, bias}, {{T, B, N, H, D}, {T, B, H, N, 2}},
                   {mx::bfloat16, mx::float32},
                   {nblocks * kFwdWarps * 32, H, tb_total}, {kFwdWarps * 32, 1, 1},
                   {}, std::nullopt, false, {});
    }
  } else {
    const auto& k = GetSgBatchedKernels(D, /*qkvg=*/false, SimdgroupBfloatAvailable());
    const int nblocks = (N + 31) / 32;
    outs = k.fwd({Q, K, V, mask, bias}, {{T, B, N, H, D}, {T, B, H, N, 2}},
                 {mx::bfloat16, mx::float32},
                 {nblocks * 128, H, tb_total}, {128, 1, 1},
                 {}, std::nullopt, false, {});
  }
  outs[0] = CastIfNeeded(outs[0], q_dt);
  return outs;
}

std::vector<mx::array> FlashTriAttnBatchedBackward(const std::vector<mx::array>& xs) {
  // xs: Q, K, V, Y, L[T,B,H,N,2], G, mask, bias
  if (xs.size() != 8) {
    throw std::invalid_argument("FlashTriAttnBatchedBackward: expected 8 inputs");
  }
  if (xs[0].ndim() != 5 || xs[4].ndim() != 5 || xs[4].shape(4) != 2) {
    throw std::invalid_argument("FlashTriAttnBatchedBackward: invalid Q or L[T,B,H,N,2] shape");
  }
  const int T = xs[0].shape(0), B = xs[0].shape(1), N = xs[0].shape(2);
  const int H = xs[0].shape(3), D = xs[0].shape(4);
  ValidateSameShape(xs[1], xs[0], "FlashTriAttnBatchedBackward", "K");
  ValidateSameShape(xs[2], xs[0], "FlashTriAttnBatchedBackward", "V");
  ValidateSameShape(xs[3], xs[0], "FlashTriAttnBatchedBackward", "Y");
  ValidateSameShape(xs[5], xs[0], "FlashTriAttnBatchedBackward", "G");
  if (xs[4].shape(0) != T || xs[4].shape(1) != B || xs[4].shape(2) != H || xs[4].shape(3) != N) {
    throw std::invalid_argument("FlashTriAttnBatchedBackward: L shape mismatch");
  }
  mx::array mask_in = NormalizeBatchedMask(xs[6], T, B, N, "FlashTriAttnBatchedBackward");
  ValidateBatchedBias(xs[7], T, H, N, "FlashTriAttnBatchedBackward");
  if (T == 1) {
    auto outs = FlashTriAttnBackward({
        mx::reshape(xs[0], {B, N, H, D}),
        mx::reshape(xs[1], {B, N, H, D}),
        mx::reshape(xs[2], {B, N, H, D}),
        mx::reshape(xs[3], {B, N, H, D}),
        mx::reshape(xs[4], {B, H, N, 2}),
        mx::reshape(xs[5], {B, N, H, D}),
        mx::reshape(mask_in, {mask_in.shape(1), 1, 1, N}),
        mx::reshape(xs[7], {H, N, N}),
    });
    return {mx::reshape(outs[0], {1, B, N, H, D}),
            mx::reshape(outs[1], {1, B, N, H, D}),
            mx::reshape(outs[2], {1, B, N, H, D}),
            mx::reshape(outs[3], {1, H, N, N})};
  }
  const mx::Dtype q_dt = xs[0].dtype();
  const mx::Dtype k_dt = xs[1].dtype();
  const mx::Dtype v_dt = xs[2].dtype();
  const mx::Dtype bias_dt = xs[7].dtype();
  mx::array Q = AsContigBf16(xs[0]);
  mx::array K = AsContigBf16(xs[1]);
  mx::array V = AsContigBf16(xs[2]);
  mx::array Y = AsContigBf16(xs[3]);
  mx::array L = AsContigF32(xs[4]);
  mx::array G = AsContigBf16(xs[5]);
  mx::array mask = AsContigBf16(mask_in);
  mx::array bias = AsContigBf16(xs[7]);
  const bool use_nax = SelectFlashBackend(D, "FlashTriAttnBatchedBackward") &&
                       mask.size() >= 8 && bias.size() >= 8 &&
                       long(T) * long(B) * long(H) * long(N) >= 8;
  if (T == 0 || B == 0 || N == 0 || H == 0) {
    return {mx::zeros({T, B, N, H, D}, q_dt),
            mx::zeros({T, B, N, H, D}, k_dt),
            mx::zeros({T, B, N, H, D}, v_dt),
            mx::zeros({T, H, N, N}, bias_dt)};
  }
  if (use_nax && TriAttnMwUseForShape(T, B, N, H, D, mask, bias, /*bwd=*/true, long(T) * long(B) * long(H) * long(N))) {
    auto mw = RunTriAttnMwBwdQkv(Q, K, V, Y, L, G, mask, bias, T, B, N, H, D, /*batched=*/true);
    return {CastIfNeeded(mw[0], q_dt),
            CastIfNeeded(mw[1], k_dt),
            CastIfNeeded(mw[2], v_dt),
            CastIfNeeded(mw[3], bias_dt)};
  }
  const DbMode db_mode = ResolveDbMode();
  const bool db_o_n2 = (db_mode == DbMode::kSlab);
  const int nbg = (B + kBgWarps - 1) / kBgWarps;
  const int tb_total = T * B;
  const long drow_tgs = (long(tb_total) * long(N) * long(H) + 7) / 8;
  const long plane4 = (long(H) * long(N) * long(N) + 3) / 4;
  const int red_grid = static_cast<int>(((plane4 + 255) / 256) * 256);

  auto Drow = GetDrowKernel(D, /*qkvg=*/false, /*batched=*/true)(
      {G, Y}, {{T, B, H, N}}, {mx::float32},
      {static_cast<int>(drow_tgs * 256), 1, 1}, {256, 1, 1},
      {}, std::nullopt, false, {})[0];
  auto biasT = mx::contiguous(mx::swapaxes(bias, -1, -2));

  std::vector<mx::array> dq_db, dkv;
  if (use_nax) {
    const auto& k = GetNaxBatchedKernels(D, /*qkvg=*/false);
    const int nblocks = (N + 16 * kDkvWarps - 1) / (16 * kDkvWarps);
    const int nq16 = (N + 15) / 16;
    if (db_o_n2) {
      const int nslabs = ResolveDbSlabs(nq16, H, nbg, T, N);
      dq_db = k.dq_on2({Q, K, V, G, L, Drow, mask, bias},
                       {{T, B, N, H, D}, {T, nslabs, H, N, N}},
                       {mx::bfloat16, mx::float32},
                       {nq16 * kBgWarps * 32, H, T * nslabs}, {kBgWarps * 32, 1, 1},
                       {{"SLABS", nslabs}}, std::nullopt, false, {});
    } else {
      dq_db = k.dq_legacy({Q, K, V, G, L, Drow, mask, bias},
                          {{T, B, N, H, D}, {T, nbg, H, N, N}},
                          {mx::bfloat16, mx::bfloat16},
                          {nq16 * kBgWarps * 32, H, T * nbg}, {kBgWarps * 32, 1, 1},
                          {}, std::nullopt, false, {});
    }
    dkv = k.dkv({Q, K, V, G, L, Drow, mask, biasT},
                {{T, B, N, H, D}, {T, B, N, H, D}},
                {mx::bfloat16, mx::bfloat16},
                {nblocks * kDkvWarps * 32, H, tb_total}, {kDkvWarps * 32, 1, 1},
                {}, std::nullopt, false, {});
  } else {
    const auto& k = GetSgBatchedKernels(D, /*qkvg=*/false, SimdgroupBfloatAvailable());
    const int nq8 = (N + 7) / 8;
    const int nk32 = (N + 31) / 32;
    if (db_o_n2) {
      const int nslabs = ResolveDbSlabs(nq8, H, nbg, T);
      dq_db = k.dq_on2({Q, K, V, G, L, Drow, mask, bias},
                       {{T, B, N, H, D}, {T, nslabs, H, N, N}},
                       {mx::bfloat16, mx::float32},
                       {nq8 * 128, H, T * nslabs}, {128, 1, 1},
                       {{"SLABS", nslabs}}, std::nullopt, false, {});
    } else {
      dq_db = k.dq_legacy({Q, K, V, G, L, Drow, mask, bias},
                          {{T, B, N, H, D}, {T, nbg, H, N, N}},
                          {mx::bfloat16, mx::bfloat16},
                          {nq8 * 128, H, T * nbg}, {128, 1, 1},
                          {}, std::nullopt, false, {});
    }
    dkv = k.dkv({Q, K, V, G, L, Drow, mask, biasT},
                {{T, B, N, H, D}, {T, B, N, H, D}},
                {mx::bfloat16, mx::bfloat16},
                {nk32 * 128, H, tb_total}, {128, 1, 1},
                {}, std::nullopt, false, {});
  }

  const auto& db_k = db_o_n2 ? GetDbF32BatchedKernel() : GetDbBf16BatchedKernel();
  const bool db_tiny = (long(H) * long(N) * long(N) < 8);
  auto dBias =
      db_tiny
          ? mx::astype(
                mx::sum(db_o_n2 ? dq_db[1] : mx::astype(dq_db[1], mx::float32),
                        1),
                mx::bfloat16)
          : db_k({dq_db[1]}, {{T, H, N, N}}, {mx::bfloat16},
                 {red_grid, T, 1}, {256, 1, 1},
                 {}, std::nullopt, false, {})[0];
  return {CastIfNeeded(dq_db[0], q_dt),
          CastIfNeeded(dkv[0], k_dt),
          CastIfNeeded(dkv[1], v_dt),
          CastIfNeeded(dBias, bias_dt)};
}

std::vector<mx::array> FlashTriAttnQkvgBatchedForward(const std::vector<mx::array>& xs) {
  // xs: QKVG[T,B,N,4,H,D], gb[Tg,H,D] (or [H,D]), mask[Tm,Bm,1,1,N] (or [Bm,1,1,N]), bias[Tb,H,N,N]
  if (xs.size() != 4) {
    throw std::invalid_argument("FlashTriAttnQkvgBatchedForward: expected 4 inputs");
  }
  if (xs[0].ndim() != 6 || xs[0].shape(3) != 4) {
    throw std::invalid_argument("FlashTriAttnQkvgBatchedForward: QKVG must be [T,B,N,4,H,D]");
  }
  const int T = xs[0].shape(0), B = xs[0].shape(1), N = xs[0].shape(2);
  const int H = xs[0].shape(4), D = xs[0].shape(5);
  mx::array gb_in = NormalizeBatchedGb(xs[1], T, H, D, "FlashTriAttnQkvgBatchedForward");
  mx::array mask_in = NormalizeBatchedMask(xs[2], T, B, N, "FlashTriAttnQkvgBatchedForward");
  ValidateBatchedBias(xs[3], T, H, N, "FlashTriAttnQkvgBatchedForward");
  if (T == 1) {
    auto outs = FlashTriAttnQkvgForward({
        mx::reshape(xs[0], {B, N, 4, H, D}),
        mx::reshape(gb_in, {H, D}),
        mx::reshape(mask_in, {mask_in.shape(1), 1, 1, N}),
        mx::reshape(xs[3], {H, N, N}),
    });
    return {mx::reshape(outs[0], {1, B, N, H, D}),
            mx::reshape(outs[1], {1, B, H, N, 2})};
  }
  const mx::Dtype q_dt = xs[0].dtype();
  mx::array QKVG = AsContigBf16(xs[0]);
  mx::array gb = AsContigBf16(gb_in);
  mx::array mask = AsContigBf16(mask_in);
  mx::array bias = AsContigBf16(xs[3]);
  const bool use_nax = SelectFlashBackend(D, "FlashTriAttnQkvgBatchedForward") &&
                       mask.size() >= 8 && bias.size() >= 8;
  if (T == 0 || B == 0 || N == 0 || H == 0) {
    return {mx::zeros({T, B, N, H, D}, q_dt), mx::zeros({T, B, H, N, 2}, mx::float32)};
  }
  const int tb_total = T * B;
  std::vector<mx::array> outs;
  if (use_nax) {
    if (TriAttnMwUseForShape(T, B, N, H, D, mask, bias, /*bwd=*/false)) {
      auto mw = RunTriAttnMwFwdQkvg(QKVG, gb, mask, bias, T, B, N, H, D, /*batched=*/true);
      mw[0] = CastIfNeeded(mw[0], q_dt);
      return mw;
    }
    const NaxTileVariant tv = ResolveNaxTileVariant();
    if (UseV3Fwd(tv, N)) {
      const auto& kf = GetNaxFwdV3BatchedKernel(D, /*qkvg=*/true);
      const int BQ = 32 * kFwdWarps;
      const int nblocks = (N + BQ - 1) / BQ;
      outs = kf({QKVG, gb, mask, bias}, {{T, B, N, H, D}, {T, B, H, N, 2}},
                {mx::bfloat16, mx::float32},
                {nblocks * kFwdWarps * 32, H, tb_total}, {kFwdWarps * 32, 1, 1},
                {}, std::nullopt, false, {});
    } else {
      const auto& k = GetNaxBatchedKernels(D, /*qkvg=*/true);
      const int BQ = 16 * kFwdWarps;
      const int nblocks = (N + BQ - 1) / BQ;
      outs = k.fwd({QKVG, gb, mask, bias}, {{T, B, N, H, D}, {T, B, H, N, 2}},
                   {mx::bfloat16, mx::float32},
                   {nblocks * kFwdWarps * 32, H, tb_total}, {kFwdWarps * 32, 1, 1},
                   {}, std::nullopt, false, {});
    }
  } else {
    const auto& k = GetSgBatchedKernels(D, /*qkvg=*/true, SimdgroupBfloatAvailable());
    const int nblocks = (N + 31) / 32;
    outs = k.fwd({QKVG, gb, mask, bias}, {{T, B, N, H, D}, {T, B, H, N, 2}},
                 {mx::bfloat16, mx::float32},
                 {nblocks * 128, H, tb_total}, {128, 1, 1},
                 {}, std::nullopt, false, {});
  }
  outs[0] = CastIfNeeded(outs[0], q_dt);
  return outs;
}

std::vector<mx::array> FlashTriAttnQkvgBatchedBackward(const std::vector<mx::array>& xs) {
  // xs: QKVG, gb, Y_gated, L[T,B,H,N,2], G_out, mask, bias
  if (xs.size() != 7) {
    throw std::invalid_argument("FlashTriAttnQkvgBatchedBackward: expected 7 inputs");
  }
  if (xs[0].ndim() != 6 || xs[0].shape(3) != 4 || xs[3].ndim() != 5 || xs[3].shape(4) != 2) {
    throw std::invalid_argument(
        "FlashTriAttnQkvgBatchedBackward: invalid QKVG or L[T,B,H,N,2] shape");
  }
  const int T = xs[0].shape(0), B = xs[0].shape(1), N = xs[0].shape(2);
  const int H = xs[0].shape(4), D = xs[0].shape(5);
  mx::array gb_in = NormalizeBatchedGb(xs[1], T, H, D, "FlashTriAttnQkvgBatchedBackward");
  const mx::Shape y_shape{T, B, N, H, D};
  if (xs[2].shape() != y_shape || xs[4].shape() != y_shape) {
    throw std::invalid_argument("FlashTriAttnQkvgBatchedBackward: Y_gated or G_out shape mismatch");
  }
  if (xs[3].shape(0) != T || xs[3].shape(1) != B || xs[3].shape(2) != H || xs[3].shape(3) != N) {
    throw std::invalid_argument("FlashTriAttnQkvgBatchedBackward: L shape mismatch");
  }
  mx::array mask_in = NormalizeBatchedMask(xs[5], T, B, N, "FlashTriAttnQkvgBatchedBackward");
  ValidateBatchedBias(xs[6], T, H, N, "FlashTriAttnQkvgBatchedBackward");
  if (T == 1) {
    auto outs = FlashTriAttnQkvgBackward({
        mx::reshape(xs[0], {B, N, 4, H, D}),
        mx::reshape(gb_in, {H, D}),
        mx::reshape(xs[2], {B, N, H, D}),
        mx::reshape(xs[3], {B, H, N, 2}),
        mx::reshape(xs[4], {B, N, H, D}),
        mx::reshape(mask_in, {mask_in.shape(1), 1, 1, N}),
        mx::reshape(xs[6], {H, N, N}),
    });
    return {mx::reshape(outs[0], {1, B, N, 4, H, D}),
            mx::reshape(outs[1], {1, H, N, N})};
  }
  const mx::Dtype q_dt = xs[0].dtype();
  const mx::Dtype bias_dt = xs[6].dtype();
  mx::array QKVG = AsContigBf16(xs[0]);
  mx::array gb = AsContigBf16(gb_in);
  mx::array Y_gated = AsContigBf16(xs[2]);
  mx::array L = AsContigF32(xs[3]);
  mx::array G_out = AsContigBf16(xs[4]);
  mx::array mask = AsContigBf16(mask_in);
  mx::array bias = AsContigBf16(xs[6]);
  const bool use_nax = SelectFlashBackend(D, "FlashTriAttnQkvgBatchedBackward") &&
                       mask.size() >= 8 && bias.size() >= 8 &&
                       long(T) * long(B) * long(H) * long(N) >= 8;
  if (T == 0 || B == 0 || N == 0 || H == 0) {
    return {mx::zeros({T, B, N, 4, H, D}, q_dt), mx::zeros({T, H, N, N}, bias_dt)};
  }
  const int tb_total = T * B;
  const int M = tb_total * N, HD = H * D;
  const DbMode db_mode = ResolveDbMode();
  const bool db_o_n2 = (db_mode == DbMode::kSlab);
  if (use_nax && db_o_n2 &&
      TriAttnMwUseForShape(T, B, N, H, D, mask, bias, /*bwd=*/true, long(T) * long(B) * long(H) * long(N))) {
    auto mw = RunTriAttnMwBwdQkvg(
        QKVG, gb, Y_gated, L, G_out, mask, bias, T, B, N, H, D, /*batched=*/true);
    return {CastIfNeeded(mw[0], q_dt), CastIfNeeded(mw[1], bias_dt)};
  }
  const int nbg = (B + kBgWarps - 1) / kBgWarps;
  if (use_nax && db_o_n2 && ZeroCopyQkvgBwdEnabled() &&
      (T > 1 || N >= ZeroCopyMinN()) && long(H) * long(N) * long(N) >= 8) {
    const int nq16 = (N + 15) / 16;
    const int nslabs = ResolveDbSlabs(nq16, H, nbg, T, N);
    auto prim = std::make_shared<QkvgBwdZeroCopyPrimitive>(
        mx::default_stream(mx::Device::gpu), T, B, N, H, D, nslabs);
    auto outs = mx::array::make_arrays(
        {{T, B, N, 4, H, D}, {T, H, N, N}}, {mx::bfloat16, mx::bfloat16},
        prim, {QKVG, gb, Y_gated, L, G_out, mask, bias});
    return {CastIfNeeded(outs[0], q_dt), CastIfNeeded(outs[1], bias_dt)};
  }
  const long drow_tgs = (long(tb_total) * long(N) * long(H) + 7) / 8;
  const long plane4 = (long(H) * long(N) * long(N) + 3) / 4;
  const int red_grid = static_cast<int>(((plane4 + 255) / 256) * 256);
  const bool direct_pack4 = FlashDirectPack4Enabled(N, T);

  auto dg = GetDrowKernel(D, /*qkvg=*/true, /*batched=*/true)(
      {G_out, Y_gated, QKVG, gb},
      {{T, B, H, N}, {T, B, N, H, D}, {T, B, N, H, D}},
      {mx::float32, mx::bfloat16, mx::bfloat16},
      {static_cast<int>(drow_tgs * 256), 1, 1}, {256, 1, 1},
      {}, std::nullopt, false, {});
  auto biasT = mx::contiguous(mx::swapaxes(bias, -1, -2));

  const auto& db_k = db_o_n2 ? GetDbF32BatchedKernel() : GetDbBf16BatchedKernel();
  const bool db_tiny = (long(H) * long(N) * long(N) < 8);
  if (direct_pack4) {
    std::vector<mx::array> combined;
    if (use_nax) {
      const int nq16 = (N + 15) / 16;
      const int nslabs = db_o_n2 ? ResolveDbSlabs(nq16, H, nbg, T) : nbg;
      const int gz_total = T * nslabs + (tb_total + kBgWarps - 1) / kBgWarps;
      const auto& ck = GetNaxDirectPack4Kernel(D, db_o_n2, /*batched=*/true);
      std::vector<std::pair<std::string, mx::fast::TemplateArg>> tpl;
      if (db_o_n2) tpl.push_back({"SLABS", nslabs});
      combined = ck({QKVG, dg[1], L, dg[0], mask, bias, biasT, dg[2]},
                    {{T, B, N, 4, H, D}, {T, nslabs, H, N, N}},
                    {mx::bfloat16, db_o_n2 ? mx::float32 : mx::bfloat16},
                    {nq16 * kBgWarps * 32, H, gz_total},
                    {kBgWarps * 32, 1, 1},
                    tpl, std::nullopt, false, {});
    } else {
      const int nq8 = (N + 7) / 8;
      const int nk32 = (N + 31) / 32;
      const int nslabs = db_o_n2 ? ResolveDbSlabs(nq8, H, nbg, T) : nbg;
      const int gz_dq = T * nslabs;
      const int gz_dkv = (tb_total * nk32 + nq8 - 1) / nq8;
      const auto& ck = GetSgDirectPack4Kernel(
          D, SimdgroupBfloatAvailable(), db_o_n2, /*batched=*/true);
      std::vector<std::pair<std::string, mx::fast::TemplateArg>> tpl;
      if (db_o_n2) tpl.push_back({"SLABS", nslabs});
      combined = ck({QKVG, dg[1], L, dg[0], mask, bias, biasT, dg[2]},
                    {{T, B, N, 4, H, D}, {T, nslabs, H, N, N}},
                    {mx::bfloat16, db_o_n2 ? mx::float32 : mx::bfloat16},
                    {nq8 * 128, H, gz_dq + gz_dkv}, {128, 1, 1},
                    tpl, std::nullopt, false, {});
    }
    auto dBias =
        db_tiny
            ? mx::astype(
                  mx::sum(db_o_n2 ? combined[1] : mx::astype(combined[1], mx::float32),
                          1),
                  mx::bfloat16)
            : db_k({combined[1]}, {{T, H, N, N}}, {mx::bfloat16},
                   {red_grid, T, 1}, {256, 1, 1},
                   {}, std::nullopt, false, {})[0];
    return {CastIfNeeded(combined[0], q_dt), CastIfNeeded(dBias, bias_dt)};
  }

  const int pack_grid = ((M * (HD / 4) + 255) / 256) * 256;
  std::vector<mx::array> dq_db, dkv;
  if (use_nax) {
    const auto& k = GetNaxBatchedKernels(D, /*qkvg=*/true);
    const int nblocks = (N + 16 * kDkvWarps - 1) / (16 * kDkvWarps);
    const int nq16 = (N + 15) / 16;
    if (db_o_n2) {
      const int nslabs = ResolveDbSlabs(nq16, H, nbg, T, N);
      dq_db = k.dq_on2({QKVG, dg[1], L, dg[0], mask, bias},
                       {{T, B, N, H, D}, {T, nslabs, H, N, N}},
                       {mx::bfloat16, mx::float32},
                       {nq16 * kBgWarps * 32, H, T * nslabs}, {kBgWarps * 32, 1, 1},
                       {{"SLABS", nslabs}}, std::nullopt, false, {});
    } else {
      dq_db = k.dq_legacy({QKVG, dg[1], L, dg[0], mask, bias},
                          {{T, B, N, H, D}, {T, nbg, H, N, N}},
                          {mx::bfloat16, mx::bfloat16},
                          {nq16 * kBgWarps * 32, H, T * nbg}, {kBgWarps * 32, 1, 1},
                          {}, std::nullopt, false, {});
    }
    dkv = k.dkv({QKVG, dg[1], L, dg[0], mask, biasT},
                {{T, B, N, H, D}, {T, B, N, H, D}},
                {mx::bfloat16, mx::bfloat16},
                {nblocks * kDkvWarps * 32, H, tb_total}, {kDkvWarps * 32, 1, 1},
                {}, std::nullopt, false, {});
  } else {
    const auto& k = GetSgBatchedKernels(D, /*qkvg=*/true, SimdgroupBfloatAvailable());
    const int nq8 = (N + 7) / 8;
    const int nk32 = (N + 31) / 32;
    if (db_o_n2) {
      const int nslabs = ResolveDbSlabs(nq8, H, nbg, T);
      dq_db = k.dq_on2({QKVG, dg[1], L, dg[0], mask, bias},
                       {{T, B, N, H, D}, {T, nslabs, H, N, N}},
                       {mx::bfloat16, mx::float32},
                       {nq8 * 128, H, T * nslabs}, {128, 1, 1},
                       {{"SLABS", nslabs}}, std::nullopt, false, {});
    } else {
      dq_db = k.dq_legacy({QKVG, dg[1], L, dg[0], mask, bias},
                          {{T, B, N, H, D}, {T, nbg, H, N, N}},
                          {mx::bfloat16, mx::bfloat16},
                          {nq8 * 128, H, T * nbg}, {128, 1, 1},
                          {}, std::nullopt, false, {});
    }
    dkv = k.dkv({QKVG, dg[1], L, dg[0], mask, biasT},
                {{T, B, N, H, D}, {T, B, N, H, D}},
                {mx::bfloat16, mx::bfloat16},
                {nk32 * 128, H, tb_total}, {128, 1, 1},
                {}, std::nullopt, false, {});
  }

  auto dBias =
      db_tiny
          ? mx::astype(
                mx::sum(db_o_n2 ? dq_db[1] : mx::astype(dq_db[1], mx::float32),
                        1),
                mx::bfloat16)
          : db_k({dq_db[1]}, {{T, H, N, N}}, {mx::bfloat16},
                 {red_grid, T, 1}, {256, 1, 1},
                 {}, std::nullopt, false, {})[0];
  auto dQKVG_flat = GetPack4Kernel()(
      {mx::reshape(dq_db[0], {M, HD}), mx::reshape(dkv[0], {M, HD}),
       mx::reshape(dkv[1], {M, HD}), mx::reshape(dg[2], {M, HD})},
      {{M, 4 * HD}}, {mx::bfloat16},
      {pack_grid, 1, 1}, {256, 1, 1},
      {}, std::nullopt, false, {})[0];
  return {CastIfNeeded(mx::reshape(dQKVG_flat, {T, B, N, 4, H, D}), q_dt),
          CastIfNeeded(dBias, bias_dt)};
}

namespace {

// ============================================================================
// Hybrid KV-Only Forward + QKV Fused-Gate Backward (Wave M3-4, M5+ NAX)
// ============================================================================

struct KvFwdParams {
  int32_t T;
  int32_t B;
  int32_t N;
  int32_t H;
  int32_t C;
  float scale;
  int32_t save_lse;
  int32_t mask_t_one;
  int32_t mask_b_one;
  int32_t bias_t_one;
  int32_t gb_t_one;
  int32_t mask_aligned4;
  int32_t bias_aligned4;
  int32_t normed_aligned4;
  int32_t wq_aligned4;
  int32_t wg_aligned4;
  int32_t gb_aligned4;
  int32_t kv_aligned4;
};

struct QkvFgBwdParams {
  int32_t T;
  int32_t B;
  int32_t N;
  int32_t N_pad;
  int32_t H;
  int32_t C;
  int32_t S;
  float scale;
  int32_t mask_t_one;
  int32_t mask_b_one;
  int32_t bias_t_one;
  int32_t gb_t_one;
  int32_t mask_aligned4;
  int32_t write_bias_p;
  int32_t write_dgp;
};

std::string MakeKvOnlyFwdLibrarySource(int D) {
  const bool d32 = (D == 32);
  std::ostringstream ss;
  ss << "using bfloat16_t = bfloat;\n"
     << kNaxHeader << "\n"
     << R"MSL(
struct KvFwdParams {
  int T;
  int B;
  int N;
  int H;
  int C;
  float scale;
  int save_lse;
  int mask_t_one;
  int mask_b_one;
  int bias_t_one;
  int gb_t_one;
  int mask_aligned4;
  int bias_aligned4;
  int normed_aligned4;
  int wq_aligned4;
  int wg_aligned4;
  int gb_aligned4;
  int kv_aligned4;
};

inline void load_frag_rc(thread frag_bf16& dst, const device bf16* src,
                         int row_off, int col_off, int max_rows, int max_cols,
                         int ld, short2 sc) {
  int r0 = row_off + sc.y, r1 = r0 + 8;
  for (short j = 0; j < 4; ++j) {
    int c = col_off + sc.x + j;
    dst[j] = (r0 < max_rows && c < max_cols) ? src[long(r0) * ld + c] : bf16(0.0f);
    dst[4 + j] = (r1 < max_rows && c < max_cols) ? src[long(r1) * ld + c] : bf16(0.0f);
  }
}

// (Note: Metal 4 NAX requires at least one of M, N, K to be 32.)

// Hybrid KV-only NAX 32x32 forward kernel:
// - Prologue computes Q = normed_tile @ W_q into existing Q fragment registers (zero k0 spill).
// - Main k0 loop reads K/V from kv [T,B,N,2,H,D] with exact MakeFwdV3Body structure.
// - Epilogue computes G = sigmoid(normed_tile @ W_g + gb) in-register after K/V regs die.
kernel void fbc_kv_fwd_v3(
    const device bf16* normed [[buffer(0)]],
    const device bf16* kv [[buffer(1)]],
    const device bf16* w_q [[buffer(2)]],
    const device bf16* w_g [[buffer(3)]],
    const device bf16* gb [[buffer(4)]],
    const device bf16* mask [[buffer(5)]],
    const device bf16* bias [[buffer(6)]],
    device bf16* Y [[buffer(7)]],
    device float* L [[buffer(8)]],
    constant KvFwdParams& p [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  const int B = p.B, N = p.N, H = p.H, C = p.C;
)MSL"
     << "  const int hd = H * " << D << ";\n"
     << "  const int ld = 2 * hd;\n"
     << "  const int tb = int(tgpig.z);\n"
     << "  const int t = tb / B;\n"
     << "  const int b = tb - t * B;\n"
     << "  const int h = int(tgpig.y);\n"
     << "  const int q_block = int(tgpig.x);\n"
     << "  const int q0 = (q_block * " << kFwdWarps << " + int(sg)) * 32;\n"
     << "  const bool row_valid = (q0 < N);\n"
     << "  const int q1 = q0 + 16;\n"
     << "  const bool has_q1 = (q1 < N);\n"
     << "  const bool q_full = (q0 + 32 <= N);\n"
     << "  const short2 sc = nax_coord(lane);\n"
     << "  const device bf16* Xp = normed + long(tb) * long(N) * long(C);\n"
     << "  const long kv_base = long(tb) * long(N) * long(ld) + long(h) * " << D << ";\n"
     << "  const device bf16* Kp = kv + kv_base;\n"
     << "  const device bf16* Vp = kv + kv_base + hd;\n"
     << "  const device bf16* Wqp = w_q + long(h) * " << D << ";\n"
     << "  const device bf16* Wgp = w_g + long(h) * " << D << ";\n"
     << "  const long gt = p.gb_t_one ? 0 : long(t);\n"
     << "  const device bf16* gbp = gb + (gt * long(H) + long(h)) * " << D << ";\n"
     << "  device bf16* Yp = Y + long(tb) * long(N) * long(hd) + long(h) * " << D << ";\n"
     << "  device float* Lp = L + (long(tb) * long(H) + long(h)) * long(N) * 2;\n"
     << "  const int mask_b_dim = p.mask_b_one ? 1 : B;\n"
     << "  const long mt = p.mask_t_one ? 0 : long(t);\n"
     << "  const long mb = p.mask_b_one ? 0 : long(b);\n"
     << "  const device bf16* mp = mask + (mt * long(mask_b_dim) + mb) * long(N);\n"
     << "  const long bt = p.bias_t_one ? 0 : long(t);\n"
     << "  const device bf16* bp = bias + (bt * long(H) + long(h)) * long(N) * long(N);\n"
     << "  const bool fast_q_x = (p.normed_aligned4 != 0);\n"
     << "  const bool fast_wq = (p.wq_aligned4 != 0);\n"
     << "  const bool fast_wg = (p.wg_aligned4 != 0);\n"
     << "  const bool fast_kv = (p.kv_aligned4 != 0);\n"
     << "  // ---- Prologue: Q = normed[q0:q0+32, :] @ W_q[:, h*D:(h+1)*D] ----\n"
     << "  frag_bf16 qfa0, qfb0" << (d32 ? ", qfa1, qfb1" : "") << ";\n"
     << "  if (row_valid) {\n"
     << "    frag_f32 qaf0 = frag_f32(0.0f), qbf0 = frag_f32(0.0f)"
     << (d32 ? ", qaf1 = frag_f32(0.0f), qbf1 = frag_f32(0.0f)" : "") << ";\n";
  if (d32) {
    ss << "    if (q_full && fast_q_x && fast_wq && ((C & 15) == 0)) {\n"
       << "      #pragma unroll 4\n"
       << "      for (int c0 = 0; c0 < C; c0 += 16) {\n"
       << "        frag_bf16 xa, xb, w0, w1;\n"
       << "        load_frag_vec(xa, Xp, q0, c0, C, sc);\n"
       << "        load_frag_vec(xb, Xp, q1, c0, C, sc);\n"
       << "        load_frag_vec(w0, Wqp, c0, 0, hd, sc);\n"
       << "        load_frag_vec(w1, Wqp, c0, 16, hd, sc);\n"
       << "        nax_mma_16x32x16<false>(qaf0, qaf1, xa, w0, w1);\n"
       << "        nax_mma_16x32x16<false>(qbf0, qbf1, xb, w0, w1);\n"
       << "      }\n"
       << "    } else {\n"
       << "      for (int c0 = 0; c0 < C; c0 += 16) {\n"
       << "        const bool c_full = (c0 + 16 <= C);\n"
       << "        frag_bf16 xa, xb, w0, w1;\n"
       << "        if (c_full && fast_q_x) {\n"
       << "          if (q_full) {\n"
       << "            load_frag_vec(xa, Xp, q0, c0, C, sc);\n"
       << "            load_frag_vec(xb, Xp, q1, c0, C, sc);\n"
       << "          } else {\n"
       << "            load_frag_rows(xa, Xp, q0, c0, N, C, sc);\n"
       << "            load_frag_rows(xb, Xp, q1, c0, N, C, sc);\n"
       << "          }\n"
       << "        } else {\n"
       << "          load_frag_rc(xa, Xp, q0, c0, N, C, C, sc);\n"
       << "          load_frag_rc(xb, Xp, q1, c0, N, C, C, sc);\n"
       << "        }\n"
       << "        if (c_full && fast_wq) {\n"
       << "          load_frag_vec(w0, Wqp, c0, 0, hd, sc);\n"
       << "          load_frag_vec(w1, Wqp, c0, 16, hd, sc);\n"
       << "        } else {\n"
       << "          load_frag_rc(w0, Wqp, c0, 0, C, 32, hd, sc);\n"
       << "          load_frag_rc(w1, Wqp, c0, 16, C, 32, hd, sc);\n"
       << "        }\n"
       << "        nax_mma_16x32x16<false>(qaf0, qaf1, xa, w0, w1);\n"
       << "        if (has_q1) nax_mma_16x32x16<false>(qbf0, qbf1, xb, w0, w1);\n"
       << "      }\n"
       << "    }\n";
  } else {
    ss << "    for (int c0 = 0; c0 < C; c0 += 32) {\n"
       << "      const bool c_full = (c0 + 32 <= C);\n"
       << "      frag_bf16 xa0, xa1, xb0, xb1, w0, w1;\n"
       << "      if (c_full && fast_q_x) {\n"
       << "        if (q_full) {\n"
       << "          load_frag_vec(xa0, Xp, q0, c0, C, sc); load_frag_vec(xa1, Xp, q0, c0 + 16, C, sc);\n"
       << "          load_frag_vec(xb0, Xp, q1, c0, C, sc); load_frag_vec(xb1, Xp, q1, c0 + 16, C, sc);\n"
       << "        } else {\n"
       << "          load_frag_rows(xa0, Xp, q0, c0, N, C, sc); load_frag_rows(xa1, Xp, q0, c0 + 16, N, C, sc);\n"
       << "          load_frag_rows(xb0, Xp, q1, c0, N, C, sc); load_frag_rows(xb1, Xp, q1, c0 + 16, N, C, sc);\n"
       << "        }\n"
       << "      } else {\n"
       << "        load_frag_rc(xa0, Xp, q0, c0, N, C, C, sc); load_frag_rc(xa1, Xp, q0, c0 + 16, N, C, C, sc);\n"
       << "        load_frag_rc(xb0, Xp, q1, c0, N, C, C, sc); load_frag_rc(xb1, Xp, q1, c0 + 16, N, C, C, sc);\n"
       << "      }\n"
       << "      if (c_full && fast_wq) {\n"
       << "        load_frag_vec(w0, Wqp, c0, 0, hd, sc); load_frag_vec(w1, Wqp, c0 + 16, 0, hd, sc);\n"
       << "      } else {\n"
       << "        load_frag_rc(w0, Wqp, c0, 0, C, 16, hd, sc); load_frag_rc(w1, Wqp, c0 + 16, 0, C, 16, hd, sc);\n"
       << "      }\n"
       << "      nax_mma_16x16x32<false>(qaf0, xa0, xa1, w0, w1);\n"
       << "      if (has_q1) nax_mma_16x16x32<false>(qbf0, xb0, xb1, w0, w1);\n"
       << "    }\n";
  }
  ss << "    for (short i = 0; i < 8; ++i) {\n"
     << "      qfa0[i] = bf16(qaf0[i]); qfb0[i] = bf16(qbf0[i]);\n"
     << (d32 ? "      qfa1[i] = bf16(qaf1[i]); qfb1[i] = bf16(qbf1[i]);\n" : "")
     << "    }\n"
     << "  }\n"
     << "  threadgroup_barrier(mem_flags::mem_none);\n"
     << "  // ---- Main k0 loop (identical live state to MakeFwdV3Body!) ----\n"
     << "  frag_f32 ofa0 = frag_f32(0.0f), ofb0 = frag_f32(0.0f)"
     << (d32 ? ", ofa1 = frag_f32(0.0f), ofb1 = frag_f32(0.0f)" : "") << ";\n"
     << "  float row_ma[2] = {-INFINITY, -INFINITY}, row_la[2] = {0.0f, 0.0f};\n"
     << "  float row_mb[2] = {-INFINITY, -INFINITY}, row_lb[2] = {0.0f, 0.0f};\n"
     << "  if (row_valid) {\n"
     << "  const float lo = -1.0e8f, hi = 1.0e8f;\n"
     << "  const float scale = p.scale;\n"
     << "  const bool fast_mb = (p.mask_aligned4 != 0) && (p.bias_aligned4 != 0);\n"
     << "  const int ra0 = q0 + sc.y, ra1 = ra0 + 8;\n"
     << "  const int rb0 = q1 + sc.y, rb1 = rb0 + 8;\n"
     << "  const bool ra0ok = (ra0 < N), ra1ok = (ra1 < N);\n"
     << "  const bool rb0ok = (rb0 < N), rb1ok = (rb1 < N);\n"
     << "  const device bf16* brow_a0 = bp + long(ra0ok ? ra0 : 0) * long(N);\n"
     << "  const device bf16* brow_a1 = bp + long(ra1ok ? ra1 : 0) * long(N);\n"
     << "  const device bf16* brow_b0 = bp + long(rb0ok ? rb0 : 0) * long(N);\n"
     << "  const device bf16* brow_b1 = bp + long(rb1ok ? rb1 : 0) * long(N);\n"
     << "  for (int k0 = 0; k0 < N; k0 += 32) {\n"
     << "    const bool k_full = (k0 + 32 <= N);\n"
     << "    frag_bf16 k00, k10" << (d32 ? ", k01, k11" : "") << ";\n"
     << "    if (k_full && fast_kv) {\n"
     << "      load_frag_vec(k00, Kp, k0, 0, ld, sc); load_frag_vec(k10, Kp, k0 + 16, 0, ld, sc);\n"
     << (d32 ? "      load_frag_vec(k01, Kp, k0, 16, ld, sc); load_frag_vec(k11, Kp, k0 + 16, 16, ld, sc);\n" : "")
     << "    } else if (fast_kv) {\n"
     << "      load_frag_rows(k00, Kp, k0, 0, N, ld, sc); load_frag_rows(k10, Kp, k0 + 16, 0, N, ld, sc);\n"
     << (d32 ? "      load_frag_rows(k01, Kp, k0, 16, N, ld, sc); load_frag_rows(k11, Kp, k0 + 16, 16, N, ld, sc);\n" : "")
     << "    } else {\n"
     << "      load_frag_rc(k00, Kp, k0, 0, N, " << D << ", ld, sc); load_frag_rc(k10, Kp, k0 + 16, 0, N, " << D << ", ld, sc);\n";
  if (d32) {
    ss << "      load_frag_rc(k01, Kp, k0, 16, N, " << D << ", ld, sc); load_frag_rc(k11, Kp, k0 + 16, 16, N, " << D << ", ld, sc);\n";
  }
  ss << "    }\n"
     << "    frag_f32 sa0 = frag_f32(0.0f), sa1 = frag_f32(0.0f);\n"
     << "    nax_mma_16x32x16<true>(sa0, sa1, qfa0, k00, k10);\n"
     << (d32 ? "    nax_mma_16x32x16<true>(sa0, sa1, qfa1, k01, k11);\n" : "")
     << "    frag_f32 sb0 = frag_f32(0.0f), sb1 = frag_f32(0.0f);\n"
     << "    if (has_q1) {\n"
     << "      nax_mma_16x32x16<true>(sb0, sb1, qfb0, k00, k10);\n"
     << (d32 ? "      nax_mma_16x32x16<true>(sb0, sb1, qfb1, k01, k11);\n" : "")
     << "    }\n"
     << "    frag_bf16 v00, v10" << (d32 ? ", v01, v11" : "") << ";\n"
     << "    if (k_full && fast_kv) {\n"
     << "      load_frag_vec(v00, Vp, k0, 0, ld, sc); load_frag_vec(v10, Vp, k0 + 16, 0, ld, sc);\n"
     << (d32 ? "      load_frag_vec(v01, Vp, k0, 16, ld, sc); load_frag_vec(v11, Vp, k0 + 16, 16, ld, sc);\n" : "")
     << "    } else if (fast_kv) {\n"
     << "      load_frag_rows(v00, Vp, k0, 0, N, ld, sc); load_frag_rows(v10, Vp, k0 + 16, 0, N, ld, sc);\n"
     << (d32 ? "      load_frag_rows(v01, Vp, k0, 16, N, ld, sc); load_frag_rows(v11, Vp, k0 + 16, 16, N, ld, sc);\n" : "")
     << "    } else {\n"
     << "      load_frag_rc(v00, Vp, k0, 0, N, " << D << ", ld, sc); load_frag_rc(v10, Vp, k0 + 16, 0, N, " << D << ", ld, sc);\n";
  if (d32) {
    ss << "      load_frag_rc(v01, Vp, k0, 16, N, " << D << ", ld, sc); load_frag_rc(v11, Vp, k0 + 16, 16, N, " << D << ", ld, sc);\n";
  }
  ss << "    }\n"
     << "    if (q_full && k_full) {\n"
     << "      const int c0b = k0 + sc.x, c1b = c0b + 16;\n"
     << "      float m0[4], m1[4];\n"
     << "      if (fast_mb) {\n"
     << "        const bf16x4 m0v = *(const device bf16x4*)(mp + c0b);\n"
     << "        const bf16x4 m1v = *(const device bf16x4*)(mp + c1b);\n"
     << "        const bf16x4 ba00 = *(const device bf16x4*)(brow_a0 + c0b);\n"
     << "        const bf16x4 ba10 = *(const device bf16x4*)(brow_a1 + c0b);\n"
     << "        const bf16x4 ba01 = *(const device bf16x4*)(brow_a0 + c1b);\n"
     << "        const bf16x4 ba11 = *(const device bf16x4*)(brow_a1 + c1b);\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          m0[j] = float(m0v[j]); m1[j] = float(m1v[j]);\n"
     << "          sa0[0 + j] = clamp(fma(sa0[0 + j], scale, m0[j] + float(ba00[j])), lo, hi);\n"
     << "          sa0[4 + j] = clamp(fma(sa0[4 + j], scale, m0[j] + float(ba10[j])), lo, hi);\n"
     << "          sa1[0 + j] = clamp(fma(sa1[0 + j], scale, m1[j] + float(ba01[j])), lo, hi);\n"
     << "          sa1[4 + j] = clamp(fma(sa1[4 + j], scale, m1[j] + float(ba11[j])), lo, hi);\n"
     << "        }\n"
     << "      } else {\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          m0[j] = float(mp[c0b + j]); m1[j] = float(mp[c1b + j]);\n"
     << "          sa0[0 + j] = clamp(fma(sa0[0 + j], scale, m0[j] + float(brow_a0[c0b + j])), lo, hi);\n"
     << "          sa0[4 + j] = clamp(fma(sa0[4 + j], scale, m0[j] + float(brow_a1[c0b + j])), lo, hi);\n"
     << "          sa1[0 + j] = clamp(fma(sa1[0 + j], scale, m1[j] + float(brow_a0[c1b + j])), lo, hi);\n"
     << "          sa1[4 + j] = clamp(fma(sa1[4 + j], scale, m1[j] + float(brow_a1[c1b + j])), lo, hi);\n"
     << "        }\n"
     << "      }\n"
     << "      {\n"
     << "        float m_new[2] = {row_ma[0], row_ma[1]};\n"
     << "        row_max_reduce(sa0, sa1, m_new);\n"
     << "        frag_bf16 pba0, pba1;\n"
     << "        for (short i = 0; i < 2; ++i) {\n"
     << "          float mi = m_new[i];\n"
     << "          float ai = isinf(row_ma[i]) ? 0.0f : metal::precise::exp2((row_ma[i] - mi) * kLog2E);\n"
     << "          row_ma[i] = mi; row_la[i] *= ai;\n"
     << "          float ls = 0.0f;\n"
     << "          for (short j = 0; j < 4; ++j) {\n"
     << "            ofa0[i * 4 + j] *= ai;\n"
     << (d32 ? "            ofa1[i * 4 + j] *= ai;\n" : "")
     << "            float e0 = metal::precise::exp2((sa0[i * 4 + j] - mi) * kLog2E);\n"
     << "            float e1 = metal::precise::exp2((sa1[i * 4 + j] - mi) * kLog2E);\n"
     << "            ls += e0 + e1;\n"
     << "            pba0[i * 4 + j] = bf16(e0); pba1[i * 4 + j] = bf16(e1);\n"
     << "          }\n"
     << "          ls += simd_shuffle_xor(ls, ushort(1));\n"
     << "          ls += simd_shuffle_xor(ls, ushort(8));\n"
     << "          row_la[i] += ls;\n"
     << "        }\n"
     << (d32
             ? "        nax_mma_16x32x16<false>(ofa0, ofa1, pba0, v00, v01);\n"
               "        nax_mma_16x32x16<false>(ofa0, ofa1, pba1, v10, v11);\n"
             : "        nax_mma_16x16x32<false>(ofa0, pba0, pba1, v00, v10);\n")
     << "      }\n"
     << "      if (fast_mb) {\n"
     << "        const bf16x4 bb00 = *(const device bf16x4*)(brow_b0 + c0b);\n"
     << "        const bf16x4 bb10 = *(const device bf16x4*)(brow_b1 + c0b);\n"
     << "        const bf16x4 bb01 = *(const device bf16x4*)(brow_b0 + c1b);\n"
     << "        const bf16x4 bb11 = *(const device bf16x4*)(brow_b1 + c1b);\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          sb0[0 + j] = clamp(fma(sb0[0 + j], scale, m0[j] + float(bb00[j])), lo, hi);\n"
     << "          sb0[4 + j] = clamp(fma(sb0[4 + j], scale, m0[j] + float(bb10[j])), lo, hi);\n"
     << "          sb1[0 + j] = clamp(fma(sb1[0 + j], scale, m1[j] + float(bb01[j])), lo, hi);\n"
     << "          sb1[4 + j] = clamp(fma(sb1[4 + j], scale, m1[j] + float(bb11[j])), lo, hi);\n"
     << "        }\n"
     << "      } else {\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          sb0[0 + j] = clamp(fma(sb0[0 + j], scale, m0[j] + float(brow_b0[c0b + j])), lo, hi);\n"
     << "          sb0[4 + j] = clamp(fma(sb0[4 + j], scale, m0[j] + float(brow_b1[c0b + j])), lo, hi);\n"
     << "          sb1[0 + j] = clamp(fma(sb1[0 + j], scale, m1[j] + float(brow_b0[c1b + j])), lo, hi);\n"
     << "          sb1[4 + j] = clamp(fma(sb1[4 + j], scale, m1[j] + float(brow_b1[c1b + j])), lo, hi);\n"
     << "        }\n"
     << "      }\n"
     << "      {\n"
     << "        float m_new[2] = {row_mb[0], row_mb[1]};\n"
     << "        row_max_reduce(sb0, sb1, m_new);\n"
     << "        frag_bf16 pbb0, pbb1;\n"
     << "        for (short i = 0; i < 2; ++i) {\n"
     << "          float mi = m_new[i];\n"
     << "          float ai = isinf(row_mb[i]) ? 0.0f : metal::precise::exp2((row_mb[i] - mi) * kLog2E);\n"
     << "          row_mb[i] = mi; row_lb[i] *= ai;\n"
     << "          float ls = 0.0f;\n"
     << "          for (short j = 0; j < 4; ++j) {\n"
     << "            ofb0[i * 4 + j] *= ai;\n"
     << (d32 ? "            ofb1[i * 4 + j] *= ai;\n" : "")
     << "            float e0 = metal::precise::exp2((sb0[i * 4 + j] - mi) * kLog2E);\n"
     << "            float e1 = metal::precise::exp2((sb1[i * 4 + j] - mi) * kLog2E);\n"
     << "            ls += e0 + e1;\n"
     << "            pbb0[i * 4 + j] = bf16(e0); pbb1[i * 4 + j] = bf16(e1);\n"
     << "          }\n"
     << "          ls += simd_shuffle_xor(ls, ushort(1));\n"
     << "          ls += simd_shuffle_xor(ls, ushort(8));\n"
     << "          row_lb[i] += ls;\n"
     << "        }\n"
     << (d32
             ? "        nax_mma_16x32x16<false>(ofb0, ofb1, pbb0, v00, v01);\n"
               "        nax_mma_16x32x16<false>(ofb0, ofb1, pbb1, v10, v11);\n"
             : "        nax_mma_16x16x32<false>(ofb0, pbb0, pbb1, v00, v10);\n")
     << "      }\n"
     << "    } else {\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        int c0 = k0 + sc.x + j, c1 = c0 + 16;\n"
     << "        float m0 = (c0 < N) ? float(mp[c0]) : 0.0f;\n"
     << "        float m1 = (c1 < N) ? float(mp[c1]) : 0.0f;\n"
     << "        sa0[0 + j] = (ra0ok && c0 < N) ? clamp(fma(sa0[0 + j], scale, m0 + float(brow_a0[c0])), lo, hi) : -INFINITY;\n"
     << "        sa0[4 + j] = (ra1ok && c0 < N) ? clamp(fma(sa0[4 + j], scale, m0 + float(brow_a1[c0])), lo, hi) : -INFINITY;\n"
     << "        sa1[0 + j] = (ra0ok && c1 < N) ? clamp(fma(sa1[0 + j], scale, m1 + float(brow_a0[c1])), lo, hi) : -INFINITY;\n"
     << "        sa1[4 + j] = (ra1ok && c1 < N) ? clamp(fma(sa1[4 + j], scale, m1 + float(brow_a1[c1])), lo, hi) : -INFINITY;\n"
     << "        sb0[0 + j] = (rb0ok && c0 < N) ? clamp(fma(sb0[0 + j], scale, m0 + float(brow_b0[c0])), lo, hi) : -INFINITY;\n"
     << "        sb0[4 + j] = (rb1ok && c0 < N) ? clamp(fma(sb0[4 + j], scale, m0 + float(brow_b1[c0])), lo, hi) : -INFINITY;\n"
     << "        sb1[0 + j] = (rb0ok && c1 < N) ? clamp(fma(sb1[0 + j], scale, m1 + float(brow_b0[c1])), lo, hi) : -INFINITY;\n"
     << "        sb1[4 + j] = (rb1ok && c1 < N) ? clamp(fma(sb1[4 + j], scale, m1 + float(brow_b1[c1])), lo, hi) : -INFINITY;\n"
     << "      }\n"
     << "      {\n"
     << "        float m_new[2] = {row_ma[0], row_ma[1]};\n"
     << "        row_max_reduce(sa0, sa1, m_new);\n"
     << "        frag_bf16 pba0, pba1;\n"
     << "        for (short i = 0; i < 2; ++i) {\n"
     << "          float mi = m_new[i];\n"
     << "          float ai = (isinf(mi) || isinf(row_ma[i])) ? 0.0f : metal::precise::exp2((row_ma[i] - mi) * kLog2E);\n"
     << "          row_ma[i] = mi; row_la[i] *= ai;\n"
     << "          float ls = 0.0f;\n"
     << "          for (short j = 0; j < 4; ++j) {\n"
     << "            ofa0[i * 4 + j] *= ai;\n"
     << (d32 ? "            ofa1[i * 4 + j] *= ai;\n" : "")
     << "            float e0 = (isinf(mi) || isinf(sa0[i * 4 + j])) ? 0.0f : metal::precise::exp2((sa0[i * 4 + j] - mi) * kLog2E);\n"
     << "            float e1 = (isinf(mi) || isinf(sa1[i * 4 + j])) ? 0.0f : metal::precise::exp2((sa1[i * 4 + j] - mi) * kLog2E);\n"
     << "            ls += e0 + e1;\n"
     << "            pba0[i * 4 + j] = bf16(e0); pba1[i * 4 + j] = bf16(e1);\n"
     << "          }\n"
     << "          ls += simd_shuffle_xor(ls, ushort(1));\n"
     << "          ls += simd_shuffle_xor(ls, ushort(8));\n"
     << "          row_la[i] += ls;\n"
     << "        }\n"
     << (d32
             ? "        nax_mma_16x32x16<false>(ofa0, ofa1, pba0, v00, v01);\n"
               "        nax_mma_16x32x16<false>(ofa0, ofa1, pba1, v10, v11);\n"
             : "        nax_mma_16x16x32<false>(ofa0, pba0, pba1, v00, v10);\n")
     << "      }\n"
     << "      if (has_q1) {\n"
     << "        float m_new[2] = {row_mb[0], row_mb[1]};\n"
     << "        row_max_reduce(sb0, sb1, m_new);\n"
     << "        frag_bf16 pbb0, pbb1;\n"
     << "        for (short i = 0; i < 2; ++i) {\n"
     << "          float mi = m_new[i];\n"
     << "          float ai = (isinf(mi) || isinf(row_mb[i])) ? 0.0f : metal::precise::exp2((row_mb[i] - mi) * kLog2E);\n"
     << "          row_mb[i] = mi; row_lb[i] *= ai;\n"
     << "          float ls = 0.0f;\n"
     << "          for (short j = 0; j < 4; ++j) {\n"
     << "            ofb0[i * 4 + j] *= ai;\n"
     << (d32 ? "            ofb1[i * 4 + j] *= ai;\n" : "")
     << "            float e0 = (isinf(mi) || isinf(sb0[i * 4 + j])) ? 0.0f : metal::precise::exp2((sb0[i * 4 + j] - mi) * kLog2E);\n"
     << "            float e1 = (isinf(mi) || isinf(sb1[i * 4 + j])) ? 0.0f : metal::precise::exp2((sb1[i * 4 + j] - mi) * kLog2E);\n"
     << "            ls += e0 + e1;\n"
     << "            pbb0[i * 4 + j] = bf16(e0); pbb1[i * 4 + j] = bf16(e1);\n"
     << "          }\n"
     << "          ls += simd_shuffle_xor(ls, ushort(1));\n"
     << "          ls += simd_shuffle_xor(ls, ushort(8));\n"
     << "          row_lb[i] += ls;\n"
     << "        }\n"
     << (d32
             ? "        nax_mma_16x32x16<false>(ofb0, ofb1, pbb0, v00, v01);\n"
               "        nax_mma_16x32x16<false>(ofb0, ofb1, pbb1, v10, v11);\n"
             : "        nax_mma_16x16x32<false>(ofb0, pbb0, pbb1, v00, v10);\n")
     << "      }\n"
     << "    }\n"
     << "  }\n"
     << "  }\n"
     << "  threadgroup_barrier(mem_flags::mem_none);\n"
     << "  // ---- Epilogue: G = sigmoid(normed[q0:q0+32, :] @ W_g[:, h*D:(h+1)*D] + gb) ----\n"
     << "  if (row_valid) {\n"
     << "  frag_f32 gaf0 = frag_f32(0.0f), gbf0 = frag_f32(0.0f)"
     << (d32 ? ", gaf1 = frag_f32(0.0f), gbf1 = frag_f32(0.0f)" : "") << ";\n";
  if (d32) {
    ss << "  if (q_full && fast_q_x && fast_wg && ((C & 15) == 0)) {\n"
       << "    #pragma unroll 4\n"
       << "    for (int c0 = 0; c0 < C; c0 += 16) {\n"
       << "      frag_bf16 xa, xb, w0, w1;\n"
       << "      load_frag_vec(xa, Xp, q0, c0, C, sc);\n"
       << "      load_frag_vec(xb, Xp, q1, c0, C, sc);\n"
       << "      load_frag_vec(w0, Wgp, c0, 0, hd, sc);\n"
       << "      load_frag_vec(w1, Wgp, c0, 16, hd, sc);\n"
       << "      nax_mma_16x32x16<false>(gaf0, gaf1, xa, w0, w1);\n"
       << "      nax_mma_16x32x16<false>(gbf0, gbf1, xb, w0, w1);\n"
       << "    }\n"
       << "  } else {\n"
       << "    for (int c0 = 0; c0 < C; c0 += 16) {\n"
       << "      const bool c_full = (c0 + 16 <= C);\n"
       << "      frag_bf16 xa, xb, w0, w1;\n"
       << "      if (c_full && fast_q_x) {\n"
       << "        if (q_full) {\n"
       << "          load_frag_vec(xa, Xp, q0, c0, C, sc);\n"
       << "          load_frag_vec(xb, Xp, q1, c0, C, sc);\n"
       << "        } else {\n"
       << "          load_frag_rows(xa, Xp, q0, c0, N, C, sc);\n"
       << "          load_frag_rows(xb, Xp, q1, c0, N, C, sc);\n"
       << "        }\n"
       << "      } else {\n"
       << "        load_frag_rc(xa, Xp, q0, c0, N, C, C, sc);\n"
       << "        load_frag_rc(xb, Xp, q1, c0, N, C, C, sc);\n"
       << "      }\n"
       << "      if (c_full && fast_wg) {\n"
       << "        load_frag_vec(w0, Wgp, c0, 0, hd, sc);\n"
       << "        load_frag_vec(w1, Wgp, c0, 16, hd, sc);\n"
       << "      } else {\n"
       << "        load_frag_rc(w0, Wgp, c0, 0, C, 32, hd, sc);\n"
       << "        load_frag_rc(w1, Wgp, c0, 16, C, 32, hd, sc);\n"
       << "      }\n"
       << "      nax_mma_16x32x16<false>(gaf0, gaf1, xa, w0, w1);\n"
       << "      if (has_q1) nax_mma_16x32x16<false>(gbf0, gbf1, xb, w0, w1);\n"
       << "    }\n"
       << "  }\n";
  } else {
    ss << "  for (int c0 = 0; c0 < C; c0 += 32) {\n"
       << "    const bool c_full = (c0 + 32 <= C);\n"
       << "    frag_bf16 xa0, xa1, xb0, xb1, w0, w1;\n"
       << "    if (c_full && fast_q_x) {\n"
       << "      if (q_full) {\n"
       << "        load_frag_vec(xa0, Xp, q0, c0, C, sc); load_frag_vec(xa1, Xp, q0, c0 + 16, C, sc);\n"
       << "        load_frag_vec(xb0, Xp, q1, c0, C, sc); load_frag_vec(xb1, Xp, q1, c0 + 16, C, sc);\n"
       << "      } else {\n"
       << "        load_frag_rows(xa0, Xp, q0, c0, N, C, sc); load_frag_rows(xa1, Xp, q0, c0 + 16, N, C, sc);\n"
       << "        load_frag_rows(xb0, Xp, q1, c0, N, C, sc); load_frag_rows(xb1, Xp, q1, c0 + 16, N, C, sc);\n"
       << "      }\n"
       << "    } else {\n"
       << "      load_frag_rc(xa0, Xp, q0, c0, N, C, C, sc); load_frag_rc(xa1, Xp, q0, c0 + 16, N, C, C, sc);\n"
       << "      load_frag_rc(xb0, Xp, q1, c0, N, C, C, sc); load_frag_rc(xb1, Xp, q1, c0 + 16, N, C, C, sc);\n"
       << "    }\n"
       << "    if (c_full && fast_wg) {\n"
       << "      load_frag_vec(w0, Wgp, c0, 0, hd, sc); load_frag_vec(w1, Wgp, c0 + 16, 0, hd, sc);\n"
       << "    } else {\n"
       << "      load_frag_rc(w0, Wgp, c0, 0, C, 16, hd, sc); load_frag_rc(w1, Wgp, c0 + 16, 0, C, 16, hd, sc);\n"
       << "    }\n"
       << "    nax_mma_16x16x32<false>(gaf0, xa0, xa1, w0, w1);\n"
       << "    if (has_q1) nax_mma_16x16x32<false>(gbf0, xb0, xb1, w0, w1);\n"
       << "  }\n";
  }
  ss << "  bf16x4 gb0" << (d32 ? ", gb1" : "") << ";\n"
     << "  if (p.gb_aligned4 != 0) {\n"
     << "    gb0 = *(const device bf16x4*)(gbp + sc.x);\n"
     << (d32 ? "    gb1 = *(const device bf16x4*)(gbp + 16 + sc.x);\n" : "")
     << "  } else {\n"
     << "    for (short j = 0; j < 4; ++j) {\n"
     << "      gb0[j] = gbp[sc.x + j];\n"
     << (d32 ? "      gb1[j] = gbp[16 + sc.x + j];\n" : "")
     << "    }\n"
     << "  }\n"
     << "  for (short i = 0; i < 2; ++i) {\n"
     << "    float inv = (row_la[i] > 0.0f) ? (1.0f / row_la[i]) : 0.0f;\n"
     << "    for (short j = 0; j < 4; ++j) {\n"
     << "      float s0 = 1.0f / (1.0f + metal::precise::exp2(-(float(bf16(gaf0[i * 4 + j])) + float(gb0[j])) * kLog2E));\n"
     << "      ofa0[i * 4 + j] = (ofa0[i * 4 + j] * inv) * s0;\n"
     << (d32 ? "      float s1 = 1.0f / (1.0f + metal::precise::exp2(-(float(bf16(gaf1[i * 4 + j])) + float(gb1[j])) * kLog2E));\n      ofa1[i * 4 + j] = (ofa1[i * 4 + j] * inv) * s1;\n" : "")
     << "    }\n"
     << "    int r = q0 + sc.y + i * 8;\n"
     << "    if (p.save_lse && sc.x == 0 && r < N) {\n"
     << "      Lp[2 * r] = (row_la[i] > 0.0f) ? row_ma[i] : -INFINITY;\n"
     << "      Lp[2 * r + 1] = inv;\n"
     << "    }\n"
     << "  }\n"
     << "  store_frag_rows(ofa0, Yp, q0, 0, N, hd, sc);\n"
     << (d32 ? "  store_frag_rows(ofa1, Yp, q0, 16, N, hd, sc);\n" : "")
     << "  if (has_q1) {\n"
     << "    for (short i = 0; i < 2; ++i) {\n"
     << "      float inv = (row_lb[i] > 0.0f) ? (1.0f / row_lb[i]) : 0.0f;\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        float s0 = 1.0f / (1.0f + metal::precise::exp2(-(float(bf16(gbf0[i * 4 + j])) + float(gb0[j])) * kLog2E));\n"
     << "        ofb0[i * 4 + j] = (ofb0[i * 4 + j] * inv) * s0;\n"
     << (d32 ? "        float s1 = 1.0f / (1.0f + metal::precise::exp2(-(float(bf16(gbf1[i * 4 + j])) + float(gb1[j])) * kLog2E));\n        ofb1[i * 4 + j] = (ofb1[i * 4 + j] * inv) * s1;\n" : "")
     << "      }\n"
     << "      int r = q1 + sc.y + i * 8;\n"
     << "      if (p.save_lse && sc.x == 0 && r < N) {\n"
     << "        Lp[2 * r] = (row_lb[i] > 0.0f) ? row_mb[i] : -INFINITY;\n"
     << "        Lp[2 * r + 1] = inv;\n"
     << "      }\n"
     << "    }\n"
     << "    store_frag_rows(ofb0, Yp, q1, 0, N, hd, sc);\n"
     << (d32 ? "    store_frag_rows(ofb1, Yp, q1, 16, N, hd, sc);\n" : "")
     << "  }\n"
     << "  }\n"
     << "}\n";
  return ss.str();
}

MTL::ComputePipelineState* GetKvFwdKernel(mx::Stream s, int D) {
  const int d_idx = (D == 32) ? 1 : ((D == 16) ? 0 : -1);
  if (d_idx < 0) {
    throw std::invalid_argument("metaljax flash_tri_attn_kv_only supports only head_dim in {16, 32}");
  }
  static MTL::ComputePipelineState* cache[2] = {};
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  if (!cache[d_idx]) {
    auto& dev = mx::metal::device(s.device);
    const std::string lib_name = "fbc_kv_fwd_v3_d" + std::to_string(D);
    mx::CompileOptions opts;
    opts.math_mode = mx::MathMode::Safe;
    MTL::Library* lib = dev.get_library(
        lib_name, opts, [D]() { return MakeKvOnlyFwdLibrarySource(D); });
    cache[d_idx] = dev.get_kernel("fbc_kv_fwd_v3", lib);
    LogPsoInfo((lib_name + ":fbc_kv_fwd_v3").c_str(), cache[d_idx]);
  }
  return cache[d_idx];
}

class KvOnlyFwdZeroCopyPrimitive : public mx::Primitive {
 public:
  KvOnlyFwdZeroCopyPrimitive(mx::Stream s, int T, int B, int N, int H, int D,
                             int C, float scale, bool save_lse)
      : mx::Primitive(s), T_(T), B_(B), N_(N), H_(H), D_(D), C_(C),
        scale_(scale), save_lse_(save_lse) {}

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("KvOnlyFwdZeroCopyPrimitive requires Metal GPU");
  }

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool align_copied = false;
    mx::array normed = AlignInEncoder(enc, stream(), inputs[0], 8, temps, &align_copied);
    mx::array kv = AlignInEncoder(enc, stream(), inputs[1], 8, temps, &align_copied);
    mx::array w_q = AlignInEncoder(enc, stream(), inputs[2], 8, temps, &align_copied);
    mx::array w_g = AlignInEncoder(enc, stream(), inputs[3], 8, temps, &align_copied);
    mx::array gb = AlignInEncoder(enc, stream(), inputs[4], 8, temps, &align_copied);
    const auto& mask = inputs[5];
    const auto& bias = inputs[6];
    if (align_copied) enc.barrier();
    auto& Y = outputs[0];
    Y.set_data(mx::allocator::malloc(Y.nbytes()));
    mx::array dummy_lse({4}, mx::float32, nullptr, {});
    mx::array* lse_ptr = &dummy_lse;
    if (save_lse_) {
      outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));
      lse_ptr = &outputs[1];
    } else {
      dummy_lse.set_data(mx::allocator::malloc(dummy_lse.nbytes()));
    }

    auto* pso = GetKvFwdKernel(stream(), D_);
    auto* raw = enc.get_command_encoder();

    const bool n_aligned4 = ((N_ & 3) == 0);
    const KvFwdParams params{
        T_, B_, N_, H_, C_, scale_, save_lse_ ? 1 : 0,
        mask.shape(0) == 1 ? 1 : 0,
        mask.shape(1) == 1 ? 1 : 0,
        bias.shape(0) == 1 ? 1 : 0,
        gb.shape(0) == 1 ? 1 : 0,
        (n_aligned4 && (mask.offset() & 7) == 0) ? 1 : 0,
        (n_aligned4 && (bias.offset() & 7) == 0) ? 1 : 0,
        (((C_ & 3) == 0) && (normed.offset() & 7) == 0) ? 1 : 0,
        (w_q.offset() & 7) == 0 ? 1 : 0,
        (w_g.offset() & 7) == 0 ? 1 : 0,
        (gb.offset() & 7) == 0 ? 1 : 0,
        (kv.offset() & 7) == 0 ? 1 : 0,
    };

    const int BQ = 32 * kFwdWarps;
    const int nblocks = (N_ + BQ - 1) / BQ;
    MtlSetPso(raw, pso);
    enc.set_input_array(normed, 0);
    enc.set_input_array(kv, 1);
    enc.set_input_array(w_q, 2);
    enc.set_input_array(w_g, 3);
    enc.set_input_array(gb, 4);
    enc.set_input_array(mask, 5);
    enc.set_input_array(bias, 6);
    enc.set_output_array(Y, 7);
    enc.set_output_array(*lse_ptr, 8);
    MtlSetBytes(raw, &params, sizeof(params), 9);
    enc.dispatch_threadgroups(
        MTL::Size(nblocks, H_, T_ * B_), MTL::Size(kFwdWarps * 32, 1, 1));
    if (!save_lse_) {
      enc.add_temporary(std::move(dummy_lse));
    }
    for (auto& tmp : temps) {
      enc.add_temporary(std::move(tmp));
    }
  }

  const char* name() const override { return "FlashTriAttnKvOnlyFwd"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const KvOnlyFwdZeroCopyPrimitive*>(&other);
    return o && T_ == o->T_ && B_ == o->B_ && N_ == o->N_ && H_ == o->H_ &&
           D_ == o->D_ && C_ == o->C_ && scale_ == o->scale_ &&
           save_lse_ == o->save_lse_;
  }

 private:
  int T_, B_, N_, H_, D_, C_;
  float scale_;
  bool save_lse_;
};

bool QkvFgBwdSwizEnabled() {
  return EnvFlagDefault("METALJAX_M8_QKVFG_SWIZ", true);
}

std::string MakeQkvFgBwdLibrarySource(int D, bool swiz) {
  const int d_tiles = D / 16;
  const bool d32 = (D == 32);
  std::ostringstream ss;
  ss << "using bfloat16_t = bfloat;\n"
     << kNaxHeader << "\n"
     << R"MSL(
struct QkvFgBwdParams {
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

// (Note: Metal 4 NAX requires at least one of M, N, K to be 32.)

inline void load_frag_tg(thread frag_bf16& dst, const threadgroup bf16* src,
                         int row_off, int col_off, int ld, short2 sc) {
  const bf16x4 v0 = *(const threadgroup bf16x4*)(src + (row_off + sc.y) * ld + col_off + sc.x);
  const bf16x4 v1 = *(const threadgroup bf16x4*)(src + (row_off + sc.y + 8) * ld + col_off + sc.x);
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

inline void store_frag_tg(const thread frag_f32& src, threadgroup bf16* dst,
                          int row_off, int col_off, int ld, short2 sc) {
  *(threadgroup bf16x4*)(dst + (row_off + sc.y) * ld + col_off + sc.x) =
      bf16x4(bf16(src[0]), bf16(src[1]), bf16(src[2]), bf16(src[3]));
  *(threadgroup bf16x4*)(dst + (row_off + sc.y + 8) * ld + col_off + sc.x) =
      bf16x4(bf16(src[4]), bf16(src[5]), bf16(src[6]), bf16(src[7]));
}

// Fused gate recompute + gated Drow + d_normed_g = d_G_pre @ W_g^T (zero d_G_pre DRAM
// when write_dgp == 0; optionally writes d_G_pre when need_w_grads == true).
// Requires C % 16 == 0, H * D <= 128, 8-byte aligned inputs.
kernel void fbc_qkvfg_drow_dnormed(
    const device bf16* G_out [[buffer(0)]],
    const device bf16* Y_gated [[buffer(1)]],
    const device bf16* normed [[buffer(2)]],
    const device bf16* w_g [[buffer(3)]],
    const device bf16* gb [[buffer(4)]],
    device float* Drow [[buffer(5)]],
    device bf16* G_attn [[buffer(6)]],
    device bf16* d_normed_g [[buffer(7)]],
    device bf16* d_G_pre [[buffer(8)]],
    constant QkvFgBwdParams& p [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int kSmemLd = 136;
  threadgroup bf16 dgp_smem[4][16][kSmemLd];
  const int B = p.B, N = p.N, H = p.H, C = p.C;
)MSL"
     << "  const int hd = H * " << D << ";\n"
     << "  const int tb = int(tgpig.y);\n"
     << "  const int t = tb / B;\n"
     << "  const int m0 = (int(tgpig.x) * 4 + int(sg)) * 16;\n"
     << "  if (m0 >= N) return;\n"
     << "  const bool m_full = (m0 + 16 <= N);\n"
     << "  const short2 sc = nax_coord(lane);\n"
     << "  const int r0 = m0 + sc.y, r1 = r0 + 8;\n"
     << "  const bool r0ok = (r0 < N), r1ok = (r1 < N);\n"
     << "  const device bf16* Xp = normed + long(tb) * long(N) * long(C);\n"
     << "  device bf16* dXp = d_normed_g + long(tb) * long(N) * long(C);\n"
     << "  const long y_base = long(tb) * long(N) * long(hd);\n"
     << "  const device bf16* Gop = G_out + y_base;\n"
     << "  const device bf16* Ygp = Y_gated + y_base;\n"
     << "  device bf16* Gap = G_attn + y_base;\n"
     << "  device bf16* dGPp = d_G_pre + y_base;\n"
     << "  const long gt = p.gb_t_one ? 0 : long(t);\n"
     << "  threadgroup bf16* my_smem = &dgp_smem[sg][0][0];\n"
     << "  // Pass 1: per-head G_pre = normed @ w_g + gb -> G_attn, Drow, dgp_smem (+ d_G_pre)\n"
     << "  for (int h = 0; h < H; ++h) {\n"
     << "    const int hcol = h * " << D << ";\n"
     << "    const device bf16* Wgp = w_g + hcol;\n"
     << "    const device bf16* gbp = gb + (gt * long(H) + long(h)) * " << D << ";\n"
     << "    frag_f32 gf0 = frag_f32(0.0f)" << (d32 ? ", gf1 = frag_f32(0.0f)" : "") << ";\n";
  if (d32) {
    ss << "    for (int c0 = 0; c0 < C; c0 += 16) {\n"
       << "      frag_bf16 xa, w0, w1;\n"
       << "      if (m_full) {\n"
       << "        load_frag_vec(xa, Xp, m0, c0, C, sc);\n"
       << "      } else {\n"
       << "        load_frag_rows(xa, Xp, m0, c0, N, C, sc);\n"
       << "      }\n"
       << "      load_frag_vec(w0, Wgp, c0, 0, hd, sc);\n"
       << "      load_frag_vec(w1, Wgp, c0, 16, hd, sc);\n"
       << "      nax_mma_16x32x16<false>(gf0, gf1, xa, w0, w1);\n"
       << "    }\n";
  } else {
    ss << "    for (int c0 = 0; c0 < C; c0 += 32) {\n"
       << "      const bool c_full = (c0 + 32 <= C);\n"
       << "      frag_bf16 xa0, xa1, w0, w1;\n"
       << "      if (m_full) {\n"
       << "        load_frag_vec(xa0, Xp, m0, c0, C, sc);\n"
       << "      } else {\n"
       << "        load_frag_rows(xa0, Xp, m0, c0, N, C, sc);\n"
       << "      }\n"
       << "      load_frag_vec(w0, Wgp, c0, 0, hd, sc);\n"
       << "      if (c_full) {\n"
       << "        if (m_full) load_frag_vec(xa1, Xp, m0, c0 + 16, C, sc);\n"
       << "        else load_frag_rows(xa1, Xp, m0, c0 + 16, N, C, sc);\n"
       << "        load_frag_vec(w1, Wgp, c0 + 16, 0, hd, sc);\n"
       << "      } else {\n"
       << "        xa1 = frag_bf16(bf16(0.0f));\n"
       << "        w1 = frag_bf16(bf16(0.0f));\n"
       << "      }\n"
       << "      nax_mma_16x16x32<false>(gf0, xa0, xa1, w0, w1);\n"
       << "    }\n";
  }
  ss << "    frag_bf16 go0, yg0" << (d32 ? ", go1, yg1" : "") << ";\n"
     << "    if (m_full) {\n"
     << "      load_frag_vec(go0, Gop, m0, hcol, hd, sc);\n"
     << "      load_frag_vec(yg0, Ygp, m0, hcol, hd, sc);\n"
     << (d32 ? "      load_frag_vec(go1, Gop, m0, hcol + 16, hd, sc);\n"
               "      load_frag_vec(yg1, Ygp, m0, hcol + 16, hd, sc);\n" : "")
     << "    } else {\n"
     << "      load_frag_rows(go0, Gop, m0, hcol, N, hd, sc);\n"
     << "      load_frag_rows(yg0, Ygp, m0, hcol, N, hd, sc);\n"
     << (d32 ? "      load_frag_rows(go1, Gop, m0, hcol + 16, N, hd, sc);\n"
               "      load_frag_rows(yg1, Ygp, m0, hcol + 16, N, hd, sc);\n" : "")
     << "    }\n"
     << "    const bf16x4 gb0 = *(const device bf16x4*)(gbp + sc.x);\n"
     << (d32 ? "    const bf16x4 gb1 = *(const device bf16x4*)(gbp + 16 + sc.x);\n" : "")
     << "    frag_f32 ga0, dgp0" << (d32 ? ", ga1, dgp1" : "") << ";\n"
     << "    float dr[2] = {0.0f, 0.0f};\n"
     << "    for (short i = 0; i < 2; ++i) {\n"
     << "      float s = 0.0f;\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        short idx = i * 4 + j;\n"
     << "        float go = float(go0[idx]);\n"
     << "        float yg = float(yg0[idx]);\n"
     << "        float x0 = float(bf16(gf0[idx])) + float(gb0[j]);\n"
     << "        float e0 = precise::exp(-fabs(x0));\n"
     << "        float sg_v = (x0 >= 0.0f) ? (1.0f / (1.0f + e0)) : (e0 / (1.0f + e0));\n"
     << "        float pv = go * yg;\n"
     << "        s += pv;\n"
     << "        ga0[idx] = go * sg_v;\n"
     << "        dgp0[idx] = pv * (1.0f - sg_v);\n"
     << (d32 ? "        float go_1 = float(go1[idx]);\n"
               "        float yg_1 = float(yg1[idx]);\n"
               "        float x1 = float(bf16(gf1[idx])) + float(gb1[j]);\n"
               "        float e1 = precise::exp(-fabs(x1));\n"
               "        float sg_1 = (x1 >= 0.0f) ? (1.0f / (1.0f + e1)) : (e1 / (1.0f + e1));\n"
               "        float pv_1 = go_1 * yg_1;\n"
               "        s += pv_1;\n"
               "        ga1[idx] = go_1 * sg_1;\n"
               "        dgp1[idx] = pv_1 * (1.0f - sg_1);\n" : "")
     << "      }\n"
     << "      s += simd_shuffle_xor(s, ushort(1));\n"
     << "      s += simd_shuffle_xor(s, ushort(8));\n"
     << "      dr[i] = s;\n"
     << "    }\n"
     << "    store_frag_rows(ga0, Gap, m0, hcol, N, hd, sc);\n"
     << (d32 ? "    store_frag_rows(ga1, Gap, m0, hcol + 16, N, hd, sc);\n" : "")
     << "    store_frag_tg(dgp0, my_smem, 0, hcol, kSmemLd, sc);\n"
     << (d32 ? "    store_frag_tg(dgp1, my_smem, 0, hcol + 16, kSmemLd, sc);\n" : "")
     << "    if (p.write_dgp) {\n"
     << "      store_frag_rows(dgp0, dGPp, m0, hcol, N, hd, sc);\n"
     << (d32 ? "      store_frag_rows(dgp1, dGPp, m0, hcol + 16, N, hd, sc);\n" : "")
     << "    }\n"
     << "    if (sc.x == 0) {\n"
     << "      long d_base = (long(tb) * long(H) + long(h)) * long(N);\n"
     << "      if (r0ok) Drow[d_base + long(r0)] = dr[0];\n"
     << "      if (r1ok) Drow[d_base + long(r1)] = dr[1];\n"
     << "    }\n"
     << "  }\n"
     << "  simdgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "  // Pass 2: d_normed_g = dgp_smem[16, HD] @ w_g[C, HD]^T\n"
     << "  for (int c0 = 0; c0 < C; c0 += 32) {\n"
     << "    const bool has_c1 = (c0 + 16 < C);\n"
     << "    frag_f32 dn0 = frag_f32(0.0f), dn1 = frag_f32(0.0f);\n"
     << "    for (int k0 = 0; k0 < hd; k0 += 16) {\n"
     << "      frag_bf16 da, w0, w1;\n"
     << "      load_frag_tg(da, my_smem, 0, k0, kSmemLd, sc);\n"
     << "      load_frag_vec(w0, w_g, c0, k0, hd, sc);\n"
     << "      if (has_c1) {\n"
     << "        load_frag_vec(w1, w_g, c0 + 16, k0, hd, sc);\n"
     << "      } else {\n"
     << "        w1 = frag_bf16(bf16(0.0f));\n"
     << "      }\n"
     << "      nax_mma_16x32x16<true>(dn0, dn1, da, w0, w1);\n"
     << "    }\n"
     << "    store_frag_rows(dn0, dXp, m0, c0, N, C, sc);\n"
     << "    if (has_c1) store_frag_rows(dn1, dXp, m0, c0 + 16, N, C, sc);\n"
     << "  }\n"
     << "}\n\n"
     << R"MSL(
// Same fused gate recompute + gated Drow + d_normed_g, but packs float2(lm_eff, Drow)
// into LDrow for Wave M8 TriAttn-MW Bwd v2 (zero extra launch, zero extra barrier).
kernel void fbc_qkvfg_drow_dnormed_leff(
    const device bf16* G_out [[buffer(0)]],
    const device bf16* Y_gated [[buffer(1)]],
    const device bf16* normed [[buffer(2)]],
    const device bf16* w_g [[buffer(3)]],
    const device bf16* gb [[buffer(4)]],
    device float2* LDrow [[buffer(5)]],
    device bf16* G_attn [[buffer(6)]],
    device bf16* d_normed_g [[buffer(7)]],
    device bf16* d_G_pre [[buffer(8)]],
    constant QkvFgBwdParams& p [[buffer(9)]],
    const device float* L [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int kSmemLd = 136;
  threadgroup bf16 dgp_smem[4][16][kSmemLd];
  const int B = p.B, N = p.N, H = p.H, C = p.C;
)MSL"
     << "  const int hd = H * " << D << ";\n"
     << "  const int tb = int(tgpig.y);\n"
     << "  const int t = tb / B;\n"
     << "  const int m0 = (int(tgpig.x) * 4 + int(sg)) * 16;\n"
     << "  if (m0 >= N) return;\n"
     << "  const bool m_full = (m0 + 16 <= N);\n"
     << "  const short2 sc = nax_coord(lane);\n"
     << "  const int r0 = m0 + sc.y, r1 = r0 + 8;\n"
     << "  const bool r0ok = (r0 < N), r1ok = (r1 < N);\n"
     << "  const device bf16* Xp = normed + long(tb) * long(N) * long(C);\n"
     << "  device bf16* dXp = d_normed_g + long(tb) * long(N) * long(C);\n"
     << "  const long y_base = long(tb) * long(N) * long(hd);\n"
     << "  const device bf16* Gop = G_out + y_base;\n"
     << "  const device bf16* Ygp = Y_gated + y_base;\n"
     << "  device bf16* Gap = G_attn + y_base;\n"
     << "  device bf16* dGPp = d_G_pre + y_base;\n"
     << "  const long gt = p.gb_t_one ? 0 : long(t);\n"
     << "  threadgroup bf16* my_smem = &dgp_smem[sg][0][0];\n"
     << "  for (int h = 0; h < H; ++h) {\n"
     << "    const int hcol = h * " << D << ";\n"
     << "    const device bf16* Wgp = w_g + hcol;\n"
     << "    const device bf16* gbp = gb + (gt * long(H) + long(h)) * " << D << ";\n"
     << "    frag_f32 gf0 = frag_f32(0.0f)" << (d32 ? ", gf1 = frag_f32(0.0f)" : "") << ";\n"
     << (d32 ? "    for (int c0 = 0; c0 < C; c0 += 16) {\n"
               "      frag_bf16 xa, w0, w1;\n"
               "      if (m_full) load_frag_vec(xa, Xp, m0, c0, C, sc);\n"
               "      else load_frag_rows(xa, Xp, m0, c0, N, C, sc);\n"
               "      load_frag_vec(w0, Wgp, c0, 0, hd, sc);\n"
               "      load_frag_vec(w1, Wgp, c0, 16, hd, sc);\n"
               "      nax_mma_16x32x16<false>(gf0, gf1, xa, w0, w1);\n"
               "    }\n"
             : "    for (int c0 = 0; c0 < C; c0 += 32) {\n"
               "      const bool c_full = (c0 + 32 <= C);\n"
               "      frag_bf16 xa0, xa1, w0, w1;\n"
               "      if (m_full) load_frag_vec(xa0, Xp, m0, c0, C, sc);\n"
               "      else load_frag_rows(xa0, Xp, m0, c0, N, C, sc);\n"
               "      load_frag_vec(w0, Wgp, c0, 0, hd, sc);\n"
               "      if (c_full) {\n"
               "        if (m_full) load_frag_vec(xa1, Xp, m0, c0 + 16, C, sc);\n"
               "        else load_frag_rows(xa1, Xp, m0, c0 + 16, N, C, sc);\n"
               "        load_frag_vec(w1, Wgp, c0 + 16, 0, hd, sc);\n"
               "      } else { xa1 = frag_bf16(bf16(0.0f)); w1 = frag_bf16(bf16(0.0f)); }\n"
               "      nax_mma_16x16x32<false>(gf0, xa0, xa1, w0, w1);\n"
               "    }\n")
     << "    frag_bf16 go0, yg0" << (d32 ? ", go1, yg1" : "") << ";\n"
     << "    if (m_full) {\n"
     << "      load_frag_vec(go0, Gop, m0, hcol, hd, sc);\n"
     << "      load_frag_vec(yg0, Ygp, m0, hcol, hd, sc);\n"
     << (d32 ? "      load_frag_vec(go1, Gop, m0, hcol + 16, hd, sc);\n"
               "      load_frag_vec(yg1, Ygp, m0, hcol + 16, hd, sc);\n" : "")
     << "    } else {\n"
     << "      load_frag_rows(go0, Gop, m0, hcol, N, hd, sc);\n"
     << "      load_frag_rows(yg0, Ygp, m0, hcol, N, hd, sc);\n"
     << (d32 ? "      load_frag_rows(go1, Gop, m0, hcol + 16, N, hd, sc);\n"
               "      load_frag_rows(yg1, Ygp, m0, hcol + 16, N, hd, sc);\n" : "")
     << "    }\n"
     << "    const bf16x4 gb0 = *(const device bf16x4*)(gbp + sc.x);\n"
     << (d32 ? "    const bf16x4 gb1 = *(const device bf16x4*)(gbp + 16 + sc.x);\n" : "")
     << "    frag_f32 ga0, dgp0" << (d32 ? ", ga1, dgp1" : "") << ";\n"
     << "    float dr[2] = {0.0f, 0.0f};\n"
     << "    for (short i = 0; i < 2; ++i) {\n"
     << "      float s = 0.0f;\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        short idx = i * 4 + j;\n"
     << "        float go = float(go0[idx]); float yg = float(yg0[idx]);\n"
     << "        float x0 = float(bf16(gf0[idx])) + float(gb0[j]);\n"
     << "        float e0 = precise::exp(-fabs(x0));\n"
     << "        float sg_v = (x0 >= 0.0f) ? (1.0f / (1.0f + e0)) : (e0 / (1.0f + e0));\n"
     << "        float pv = go * yg; s += pv;\n"
     << "        ga0[idx] = go * sg_v; dgp0[idx] = pv * (1.0f - sg_v);\n"
     << (d32 ? "        float go_1 = float(go1[idx]); float yg_1 = float(yg1[idx]);\n"
               "        float x1 = float(bf16(gf1[idx])) + float(gb1[j]);\n"
               "        float e1 = precise::exp(-fabs(x1));\n"
               "        float sg_1 = (x1 >= 0.0f) ? (1.0f / (1.0f + e1)) : (e1 / (1.0f + e1));\n"
               "        float pv_1 = go_1 * yg_1; s += pv_1;\n"
               "        ga1[idx] = go_1 * sg_1; dgp1[idx] = pv_1 * (1.0f - sg_1);\n" : "")
     << "      }\n"
     << "      s += simd_shuffle_xor(s, ushort(1)); s += simd_shuffle_xor(s, ushort(8));\n"
     << "      dr[i] = s;\n"
     << "    }\n"
     << "    store_frag_rows(ga0, Gap, m0, hcol, N, hd, sc);\n"
     << (d32 ? "    store_frag_rows(ga1, Gap, m0, hcol + 16, N, hd, sc);\n" : "")
     << "    store_frag_tg(dgp0, my_smem, 0, hcol, kSmemLd, sc);\n"
     << (d32 ? "    store_frag_tg(dgp1, my_smem, 0, hcol + 16, kSmemLd, sc);\n" : "")
     << "    if (p.write_dgp) {\n"
     << "      store_frag_rows(dgp0, dGPp, m0, hcol, N, hd, sc);\n"
     << (d32 ? "      store_frag_rows(dgp1, dGPp, m0, hcol + 16, N, hd, sc);\n" : "")
     << "    }\n"
     << "    if (sc.x == 0) {\n"
     << "      long d_base = (long(tb) * long(H) + long(h)) * long(N);\n"
     << "      const device float* Lp = L + d_base * 2;\n"
     << "      if (r0ok) {\n"
     << "        float2 lv = *(const device float2*)(Lp + 2 * r0);\n"
     << "        float lme = (lv.y > 0.0f) ? ((fabs(lv.x) <= 4096.0f) ? fma(lv.x, kLog2E, -log2(lv.y)) : NAN) : INFINITY;\n"
     << "        LDrow[d_base + long(r0)] = float2(lme, dr[0]);\n"
     << "      }\n"
     << "      if (r1ok) {\n"
     << "        float2 lv = *(const device float2*)(Lp + 2 * r1);\n"
     << "        float lme = (lv.y > 0.0f) ? ((fabs(lv.x) <= 4096.0f) ? fma(lv.x, kLog2E, -log2(lv.y)) : NAN) : INFINITY;\n"
     << "        LDrow[d_base + long(r1)] = float2(lme, dr[1]);\n"
     << "      }\n"
     << "    }\n"
     << "  }\n"
     << "  simdgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "  for (int c0 = 0; c0 < C; c0 += 32) {\n"
     << "    const bool has_c1 = (c0 + 16 < C);\n"
     << "    frag_f32 dn0 = frag_f32(0.0f), dn1 = frag_f32(0.0f);\n"
     << "    for (int k0 = 0; k0 < hd; k0 += 16) {\n"
     << "      frag_bf16 da, w0, w1;\n"
     << "      load_frag_tg(da, my_smem, 0, k0, kSmemLd, sc);\n"
     << "      load_frag_vec(w0, w_g, c0, k0, hd, sc);\n"
     << "      if (has_c1) load_frag_vec(w1, w_g, c0 + 16, k0, hd, sc);\n"
     << "      else w1 = frag_bf16(bf16(0.0f));\n"
     << "      nax_mma_16x32x16<true>(dn0, dn1, da, w0, w1);\n"
     << "    }\n"
     << "    store_frag_rows(dn0, dXp, m0, c0, N, C, sc);\n"
     << "    if (has_c1) store_frag_rows(dn1, dXp, m0, c0 + 16, N, C, sc);\n"
     << "  }\n"
     << "}\n\n"
     << R"MSL(
// Lean 16x32 NAX dQ + deterministic FP32 dBslab kernel for packed QKV [T,B,N,3,H,D].
kernel void fbc_qkvfg_dq(
    const device bf16* QKV [[buffer(0)]],
    const device bf16* G [[buffer(1)]],
    const device float* L [[buffer(2)]],
    const device float* D [[buffer(3)]],
    const device bf16* mask [[buffer(4)]],
    const device bf16* bias [[buffer(5)]],
    device bf16* dQKV [[buffer(6)]],
    device float* dBslab [[buffer(7)]],
    constant QkvFgBwdParams& p [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  const int B = p.B, N = p.N, Np = p.N_pad, H = p.H;
)MSL"
     << "  const int hd = H * " << D << "; const int ld = 3 * hd;\n"
     << "  const float scale = p.scale;\n"
     << (swiz ? "  const int h = int(tgpig.x);\n  const int q0 = int(tgpig.y) * 16;\n"
              : "  const int q0 = int(tgpig.x) * 16;\n  const int h = int(tgpig.y);\n")
     << "  const int z_id = int(tgpig.z);\n"
     << "  const uint tid = uint(sg) * 32u + uint(lane);\n"
     << "  const short2 sc = nax_coord(lane);\n"
     << "  const long nbg = (long(B) + 3) / 4;\n"
     << "  const long S = long(p.S);\n"
     << "  const int t = z_id / int(S);\n"
     << "  const int slab = z_id - t * int(S);\n"
     << "  const long bt = p.bias_t_one ? 0 : long(t);\n"
     << "  const auto bp = bias + (bt * long(H) + long(h)) * long(N) * long(Np);\n"
     << "  device float* dBp = dBslab + ((long(t) * S + long(slab)) * long(H) + long(h)) * long(N) * long(Np);\n"
     << "  const int bg_begin = int((long(slab) * nbg) / S);\n"
     << "  const int bg_end = int(((long(slab) + 1) * nbg) / S);\n"
     << "  const bool qa_full = (q0 + 16 <= N);\n"
     << "  const int ra0 = q0 + sc.y, ra1 = ra0 + 8;\n"
     << "  const bool ra0_in = (ra0 < N), ra1_in = (ra1 < N);\n"
     << "  const auto brow_a0 = bp + long(ra0_in ? ra0 : 0) * long(Np);\n"
     << "  const auto brow_a1 = bp + long(ra1_in ? ra1 : 0) * long(Np);\n"
     << "  const float lo = -1.0e8f, hi = 1.0e8f;\n"
     << "  const int smem_base4 = int(sg) * 128;\n"
     << "  const int db_row_l = int(tid >> 3);\n"
     << "  const int db_col_l = int(tid & 7u) * 4;\n"
     << "  const int db_gr_a = q0 + db_row_l;\n"
     << "  const bool db_gr_a_ok = (db_gr_a < N);\n"
     << "  const int mask_b_dim = p.mask_b_one ? 1 : B;\n"
     << "  const long mt = p.mask_t_one ? 0 : long(t);\n"
     << "  threadgroup float4 ds_smem4[512];\n"
     << "  for (int bg = bg_begin; bg < bg_end; ++bg) {\n"
     << "    const bool first_bg = (bg == bg_begin);\n"
     << "    const int b = bg * 4 + int(sg);\n"
     << "    const bool b_ok = (b < B);\n"
     << "    const int bc = b_ok ? b : 0;\n"
     << "    const long tb = long(t) * long(B) + long(bc);\n"
     << "    const long bh_hd = tb * long(N) * long(hd) + long(h) * " << D << ";\n"
     << "    const long bhn_off = (tb * long(H) + long(h)) * long(N);\n"
     << "    const long base_b = tb * long(N) * long(ld) + long(h) * " << D << ";\n"
     << "    const device bf16* Qp = QKV + base_b;\n"
     << "    const device bf16* Kp = QKV + base_b + hd;\n"
     << "    const device bf16* Vp = QKV + base_b + 2 * hd;\n"
     << "    const device bf16* Gp = G + bh_hd;\n"
     << "    device bf16* dQp = dQKV + base_b;\n"
     << "    const auto Lp = L + bhn_off * 2; const auto Dp = D + bhn_off;\n"
     << "    const long mb = p.mask_b_one ? 0 : long(bc);\n"
     << "    const auto mp = mask + (mt * long(mask_b_dim) + mb) * long(N);\n"
     << (swiz ? "    const bool mask_vec_ok = p.mask_aligned4 && ((((long(mt) * long(mask_b_dim) + mb) * long(N)) & 3L) == 0L);\n" : "")
     << "    frag_bf16 qfa0, gfa0" << (d_tiles == 2 ? ", qfa1, gfa1" : "") << ";\n"
     << "    if (b_ok) {\n"
     << "      if (qa_full) {\n"
     << "        load_frag_vec(qfa0, Qp, q0, 0, ld, sc); load_frag_vec(gfa0, Gp, q0, 0, hd, sc);\n"
     << (d_tiles == 2 ? "        load_frag_vec(qfa1, Qp, q0, 16, ld, sc); load_frag_vec(gfa1, Gp, q0, 16, hd, sc);\n" : "")
     << "      } else {\n"
     << "        load_frag_rows(qfa0, Qp, q0, 0, N, ld, sc); load_frag_rows(gfa0, Gp, q0, 0, N, hd, sc);\n"
     << (d_tiles == 2 ? "        load_frag_rows(qfa1, Qp, q0, 16, N, ld, sc); load_frag_rows(gfa1, Gp, q0, 16, N, hd, sc);\n" : "")
     << "      }\n"
     << "    }\n"
     << "    const bool ra0ok = b_ok && ra0_in, ra1ok = b_ok && ra1_in;\n"
     << "    float lma[2] = {ra0ok ? Lp[2 * ra0] : -INFINITY, ra1ok ? Lp[2 * ra1] : -INFINITY};\n"
     << "    float lia[2] = {ra0ok ? Lp[2 * ra0 + 1] : 0.0f, ra1ok ? Lp[2 * ra1 + 1] : 0.0f};\n"
     << "    float da[2] = {ra0ok ? Dp[ra0] : 0.0f, ra1ok ? Dp[ra1] : 0.0f};\n"
     << "    frag_f32 dqfa0 = frag_f32(0.0f)" << (d_tiles == 2 ? ", dqfa1 = frag_f32(0.0f)" : "") << ";\n"
     << "    for (int k0 = 0; k0 < N; k0 += 32) {\n"
     << "      const bool k_full = (k0 + 32 <= N);\n"
     << "      const int db_gc = k0 + db_col_l;\n"
     << "      const bool db_veca_ok = (db_gc < Np) && db_gr_a_ok;\n"
     << "      const long db_off_a = long(db_gr_a) * long(Np) + db_gc;\n"
     << "      float4 db_preva = float4(0.0f);\n"
     << "      if (!first_bg && db_veca_ok) db_preva = *(const device float4*)(dBp + db_off_a);\n"
     << "      frag_bf16 k00, k10, v00, v10" << (d_tiles == 2 ? ", k01, k11, v01, v11" : "") << ";\n"
     << "      if (b_ok) {\n"
     << "        if (k_full) {\n"
     << "          load_frag_vec(k00, Kp, k0, 0, ld, sc); load_frag_vec(k10, Kp, k0 + 16, 0, ld, sc);\n"
     << "          load_frag_vec(v00, Vp, k0, 0, ld, sc); load_frag_vec(v10, Vp, k0 + 16, 0, ld, sc);\n"
     << (d_tiles == 2 ? "          load_frag_vec(k01, Kp, k0, 16, ld, sc); load_frag_vec(k11, Kp, k0 + 16, 16, ld, sc);\n          load_frag_vec(v01, Vp, k0, 16, ld, sc); load_frag_vec(v11, Vp, k0 + 16, 16, ld, sc);\n" : "")
     << "        } else {\n"
     << "          load_frag_rows(k00, Kp, k0, 0, N, ld, sc); load_frag_rows(k10, Kp, k0 + 16, 0, N, ld, sc);\n"
     << "          load_frag_rows(v00, Vp, k0, 0, N, ld, sc); load_frag_rows(v10, Vp, k0 + 16, 0, N, ld, sc);\n"
     << (d_tiles == 2 ? "          load_frag_rows(k01, Kp, k0, 16, N, ld, sc); load_frag_rows(k11, Kp, k0 + 16, 16, N, ld, sc);\n          load_frag_rows(v01, Vp, k0, 16, N, ld, sc); load_frag_rows(v11, Vp, k0 + 16, 16, N, ld, sc);\n" : "")
     << "        }\n"
     << "        frag_f32 s0 = frag_f32(0.0f), s1 = frag_f32(0.0f);\n"
     << "        nax_mma_16x32x16<true>(s0, s1, qfa0, k00, k10);\n"
     << (d_tiles == 2 ? "        nax_mma_16x32x16<true>(s0, s1, qfa1, k01, k11);\n" : "")
     << "        frag_f32 dp0 = frag_f32(0.0f), dp1 = frag_f32(0.0f);\n"
     << "        nax_mma_16x32x16<true>(dp0, dp1, gfa0, v00, v10);\n"
     << (d_tiles == 2 ? "        nax_mma_16x32x16<true>(dp0, dp1, gfa1, v01, v11);\n" : "")
     << "        frag_bf16 ds0, ds1;\n"
     << "        if (qa_full && k_full) {\n"
     << "          const int c0b = k0 + sc.x, c1b = c0b + 16;\n"
     << "          bf16x4 m0v, m1v;\n"
     << (swiz ? "          if (mask_vec_ok) {\n"
              : "          if (p.mask_aligned4 && ((((long(mt) * long(mask_b_dim) + mb) * long(N)) & 3L) == 0L)) {\n")
     << "            m0v = *(const device bf16x4*)(mp + c0b);\n"
     << "            m1v = *(const device bf16x4*)(mp + c1b);\n"
     << "          } else {\n"
     << "            for (short j = 0; j < 4; ++j) { m0v[j] = mp[c0b + j]; m1v[j] = mp[c1b + j]; }\n"
     << "          }\n"
     << "          for (short i = 0; i < 2; ++i) {\n"
     << "            const auto brow = (i == 0) ? brow_a0 : brow_a1;\n"
     << "            bf16x4 b0v = *(const device bf16x4*)(brow + c0b);\n"
     << "            bf16x4 b1v = *(const device bf16x4*)(brow + c1b);\n"
     << "            float lm = lma[i], li = lia[i], di = da[i];\n"
     << "            int sr_off4 = smem_base4 + (sc.y + i * 8) * 8 + (sc.x >> 2);\n"
     << "            float4 fsv0 = float4(0.0f), fsv1 = float4(0.0f);\n"
     << "            if (li > 0.0f) {\n"
     << "              for (short j = 0; j < 4; ++j) {\n"
     << "                float z0 = fma(s0[i * 4 + j], scale, float(m0v[j]) + float(b0v[j])); float c0 = clamp(z0, lo, hi);\n"
     << "                float az0 = fabs(z0); float cd0 = (az0 < hi) ? 1.0f : ((az0 == hi) ? 0.5f : 0.0f);\n"
     << "                fsv0[j] = (precise::exp2((c0 - lm) * kLog2E) * li) * (dp0[i * 4 + j] - di) * cd0;\n"
     << "                float z1 = fma(s1[i * 4 + j], scale, float(m1v[j]) + float(b1v[j])); float c1 = clamp(z1, lo, hi);\n"
     << "                float az1 = fabs(z1); float cd1 = (az1 < hi) ? 1.0f : ((az1 == hi) ? 0.5f : 0.0f);\n"
     << "                fsv1[j] = (precise::exp2((c1 - lm) * kLog2E) * li) * (dp1[i * 4 + j] - di) * cd1;\n"
     << "                ds0[i * 4 + j] = bf16(fsv0[j] * scale); ds1[i * 4 + j] = bf16(fsv1[j] * scale);\n"
     << "              }\n"
     << "            } else {\n"
     << "              for (short j = 0; j < 4; ++j) { ds0[i * 4 + j] = bf16(0.0f); ds1[i * 4 + j] = bf16(0.0f); }\n"
     << "            }\n"
     << "            ds_smem4[sr_off4] = fsv0; ds_smem4[sr_off4 + 4] = fsv1;\n"
     << "          }\n"
     << "        } else {\n"
     << "          for (short i = 0; i < 2; ++i) {\n"
     << "            bool rok = (i == 0) ? ra0ok : ra1ok;\n"
     << "            float lm = lma[i], li = lia[i], di = da[i];\n"
     << "            const auto brow = (i == 0) ? brow_a0 : brow_a1;\n"
     << "            int sr_off4 = smem_base4 + (sc.y + i * 8) * 8 + (sc.x >> 2);\n"
     << "            float4 fsv0 = float4(0.0f), fsv1 = float4(0.0f);\n"
     << "            for (short j = 0; j < 4; ++j) {\n"
     << "              int c0 = k0 + sc.x + j, c1 = c0 + 16; float dsv0 = 0.0f, dsv1 = 0.0f;\n"
     << "              if (rok && c0 < N && li > 0.0f) {\n"
     << "                float z = fma(s0[i * 4 + j], scale, float(mp[c0]) + float(brow[c0])); float c = clamp(z, lo, hi);\n"
     << "                float az = fabs(z); float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
     << "                dsv0 = (precise::exp2((c - lm) * kLog2E) * li) * (dp0[i * 4 + j] - di) * cd;\n"
     << "              }\n"
     << "              if (rok && c1 < N && li > 0.0f) {\n"
     << "                float z = fma(s1[i * 4 + j], scale, float(mp[c1]) + float(brow[c1])); float c = clamp(z, lo, hi);\n"
     << "                float az = fabs(z); float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
     << "                dsv1 = (precise::exp2((c - lm) * kLog2E) * li) * (dp1[i * 4 + j] - di) * cd;\n"
     << "              }\n"
     << "              ds0[i * 4 + j] = bf16(dsv0 * scale); ds1[i * 4 + j] = bf16(dsv1 * scale);\n"
     << "              fsv0[j] = dsv0; fsv1[j] = dsv1;\n"
     << "            }\n"
     << "            ds_smem4[sr_off4] = fsv0; ds_smem4[sr_off4 + 4] = fsv1;\n"
     << "          }\n"
     << "        }\n"
     << (d_tiles == 2
             ? "        nax_mma_16x32x16<false>(dqfa0, dqfa1, ds0, k00, k01);\n        nax_mma_16x32x16<false>(dqfa0, dqfa1, ds1, k10, k11);\n"
             : "        nax_mma_16x16x32<false>(dqfa0, ds0, ds1, k00, k10);\n")
     << "      } else {\n"
     << "        for (short i = 0; i < 2; ++i) {\n"
     << "          int sr_off4 = smem_base4 + (sc.y + i * 8) * 8 + (sc.x >> 2);\n"
     << "          ds_smem4[sr_off4] = float4(0.0f); ds_smem4[sr_off4 + 4] = float4(0.0f);\n"
     << "        }\n"
     << "      }\n"
     << "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << (swiz ? "      const int d4 = int(tid);\n"
                "      float4 sum = (ds_smem4[d4] + ds_smem4[d4 + 128]) + (ds_smem4[d4 + 256] + ds_smem4[d4 + 384]);\n"
                "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                "      if (db_veca_ok) {\n"
                "        *(device float4*)(dBp + db_off_a) = first_bg ? sum : (db_preva + sum);\n"
                "      } else if (db_gr_a_ok) {\n"
                "        for (short j = 0; j < 4; ++j) {\n"
                "          int gc = db_gc + j;\n"
                "          if (gc < N) {\n"
                "            const long off = long(db_gr_a) * long(Np) + gc;\n"
                "            if (first_bg) dBp[off] = sum[j]; else dBp[off] += sum[j];\n"
                "          }\n"
                "        }\n"
                "      }\n"
              : "      {\n"
                "        const int d4 = int(tid);\n"
                "        float4 sum = (ds_smem4[d4] + ds_smem4[d4 + 128]) + (ds_smem4[d4 + 256] + ds_smem4[d4 + 384]);\n"
                "        if (db_veca_ok) {\n"
                "          *(device float4*)(dBp + db_off_a) = first_bg ? sum : (db_preva + sum);\n"
                "        } else if (db_gr_a_ok) {\n"
                "          for (short j = 0; j < 4; ++j) {\n"
                "            int gc = db_gc + j;\n"
                "            if (gc < N) {\n"
                "              const long off = long(db_gr_a) * long(Np) + gc;\n"
                "              if (first_bg) dBp[off] = sum[j]; else dBp[off] += sum[j];\n"
                "            }\n"
                "          }\n"
                "        }\n"
                "      }\n"
                "      threadgroup_barrier(mem_flags::mem_threadgroup);\n")
     << "    }\n"
     << "    if (b_ok) {\n"
     << "      store_frag_rows(dqfa0, dQp, q0, 0, N, ld, sc);\n"
     << (d_tiles == 2 ? "      store_frag_rows(dqfa1, dQp, q0, 16, N, ld, sc);\n" : "")
     << "    }\n"
     << "  }\n"
     << "}\n\n"
     << R"MSL(
// Lean 16x32 NAX dK/dV kernel for packed QKV [T,B,N,3,H,D].
kernel void fbc_qkvfg_dkv(
    const device bf16* QKV [[buffer(0)]],
    const device bf16* G [[buffer(1)]],
    const device float* L [[buffer(2)]],
    const device float* D [[buffer(3)]],
    const device bf16* mask [[buffer(4)]],
    const device bf16* biasT [[buffer(5)]],
    device bf16* dQKV [[buffer(6)]],
    constant QkvFgBwdParams& p [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  const int B = p.B, N = p.N, H = p.H;
)MSL"
     << "  const int hd = H * " << D << "; const int ld = 3 * hd;\n"
     << "  const float scale = p.scale;\n"
     << (swiz ? "  const int h = int(tgpig.x);\n"
                "  const int k0 = (int(tgpig.y) * 4 + int(sg)) * 16;\n"
                "  const int tb = int(tgpig.z);\n"
                "  const int t = tb / B;\n"
                "  const int b = tb - t * B;\n"
              : "  const int h = int(tgpig.y);\n"
                "  const int tb = int(tgpig.z);\n"
                "  const int t = tb / B;\n"
                "  const int b = tb - t * B;\n"
                "  const int k0 = (int(tgpig.x) * 4 + int(sg)) * 16;\n")
     << "  if (k0 >= N) return;\n"
     << "  const short2 sc = nax_coord(lane);\n"
     << "  const long bh_hd = long(tb) * long(N) * long(hd) + long(h) * " << D << ";\n"
     << "  const long bhn_off = (long(tb) * long(H) + long(h)) * long(N);\n"
     << "  const long base_b = long(tb) * long(N) * long(ld) + long(h) * " << D << ";\n"
     << "  const device bf16* Qp = QKV + base_b;\n"
     << "  const device bf16* Kp = QKV + base_b + hd;\n"
     << "  const device bf16* Vp = QKV + base_b + 2 * hd;\n"
     << "  const device bf16* Gp = G + bh_hd;\n"
     << "  device bf16* dKp = dQKV + base_b + hd;\n"
     << "  device bf16* dVp = dQKV + base_b + 2 * hd;\n"
     << "  const auto Lp = L + bhn_off * 2; const auto Dp = D + bhn_off;\n"
     << "  const int mask_b_dim = p.mask_b_one ? 1 : B;\n"
     << "  const long mt = p.mask_t_one ? 0 : long(t);\n"
     << "  const long mb = p.mask_b_one ? 0 : long(b);\n"
     << "  const auto mp = mask + (mt * long(mask_b_dim) + mb) * long(N);\n"
     << "  const long bt = p.bias_t_one ? 0 : long(t);\n"
     << "  const int Np = p.N_pad;\n"
     << "  const auto btp = biasT + (bt * long(H) + long(h)) * long(N) * long(Np);\n"
     << "  const float lo = -1.0e8f, hi = 1.0e8f;\n"
     << "  const bool d_aligned4 = ((bhn_off & 3L) == 0L);\n"
     << "  frag_bf16 kf0, vf0" << (d_tiles == 2 ? ", kf1, vf1" : "") << ";\n"
     << "  const bool k_full = (k0 + 16 <= N);\n"
     << "  if (k_full) {\n"
     << "    load_frag_vec(kf0, Kp, k0, 0, ld, sc); load_frag_vec(vf0, Vp, k0, 0, ld, sc);\n"
     << (d_tiles == 2 ? "    load_frag_vec(kf1, Kp, k0, 16, ld, sc); load_frag_vec(vf1, Vp, k0, 16, ld, sc);\n" : "")
     << "  } else {\n"
     << "    load_frag_rows(kf0, Kp, k0, 0, N, ld, sc); load_frag_rows(vf0, Vp, k0, 0, N, ld, sc);\n"
     << (d_tiles == 2 ? "    load_frag_rows(kf1, Kp, k0, 16, N, ld, sc); load_frag_rows(vf1, Vp, k0, 16, N, ld, sc);\n" : "")
     << "  }\n"
     << "  const int kr0 = k0 + sc.y, kr1 = kr0 + 8; const bool kr0ok = (kr0 < N), kr1ok = (kr1 < N);\n"
     << "  float mk[2] = {kr0ok ? float(mp[kr0]) : -1.0e9f, kr1ok ? float(mp[kr1]) : -1.0e9f};\n"
     << "  const auto btrow0 = btp + long(kr0ok ? kr0 : 0) * long(Np);\n"
     << "  const auto btrow1 = btp + long(kr1ok ? kr1 : 0) * long(Np);\n"
     << "  frag_f32 dkf0 = frag_f32(0.0f), dvf0 = frag_f32(0.0f)"
     << (d_tiles == 2 ? ", dkf1 = frag_f32(0.0f), dvf1 = frag_f32(0.0f)" : "") << ";\n"
     << "  for (int q0 = 0; q0 < N; q0 += 32) {\n"
     << "    const bool q_full = (q0 + 32 <= N);\n"
     << "    frag_bf16 q00, q10, g00, g10" << (d_tiles == 2 ? ", q01, q11, g01, g11" : "") << ";\n"
     << "    if (q_full) {\n"
     << "      load_frag_vec(q00, Qp, q0, 0, ld, sc); load_frag_vec(q10, Qp, q0 + 16, 0, ld, sc);\n"
     << "      load_frag_vec(g00, Gp, q0, 0, hd, sc); load_frag_vec(g10, Gp, q0 + 16, 0, hd, sc);\n"
     << (d_tiles == 2 ? "      load_frag_vec(q01, Qp, q0, 16, ld, sc); load_frag_vec(q11, Qp, q0 + 16, 16, ld, sc);\n      load_frag_vec(g01, Gp, q0, 16, hd, sc); load_frag_vec(g11, Gp, q0 + 16, 16, hd, sc);\n" : "")
     << "    } else {\n"
     << "      load_frag_rows(q00, Qp, q0, 0, N, ld, sc); load_frag_rows(q10, Qp, q0 + 16, 0, N, ld, sc);\n"
     << "      load_frag_rows(g00, Gp, q0, 0, N, hd, sc); load_frag_rows(g10, Gp, q0 + 16, 0, N, hd, sc);\n"
     << (d_tiles == 2 ? "      load_frag_rows(q01, Qp, q0, 16, N, ld, sc); load_frag_rows(q11, Qp, q0 + 16, 16, N, ld, sc);\n      load_frag_rows(g01, Gp, q0, 16, N, hd, sc); load_frag_rows(g11, Gp, q0 + 16, 16, N, hd, sc);\n" : "")
     << "    }\n"
     << "    frag_f32 st0 = frag_f32(0.0f), st1 = frag_f32(0.0f);\n"
     << "    nax_mma_16x32x16<true>(st0, st1, kf0, q00, q10);\n"
     << (d_tiles == 2 ? "    nax_mma_16x32x16<true>(st0, st1, kf1, q01, q11);\n" : "")
     << "    frag_f32 dpt0 = frag_f32(0.0f), dpt1 = frag_f32(0.0f);\n"
     << "    nax_mma_16x32x16<true>(dpt0, dpt1, vf0, g00, g10);\n"
     << (d_tiles == 2 ? "    nax_mma_16x32x16<true>(dpt0, dpt1, vf1, g01, g11);\n" : "")
     << "    frag_bf16 pt0, pt1, dst0, dst1;\n"
     << "    if (k_full && q_full) {\n"
     << "      const int c0b = q0 + sc.x, c1b = c0b + 16;\n"
     << "      float lm0[4], li0[4], d0[4], lm1[4], li1[4], d1[4];\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        float2 lv0 = *(const device float2*)(Lp + 2 * (c0b + j));\n"
     << "        float2 lv1 = *(const device float2*)(Lp + 2 * (c1b + j));\n"
     << "        lm0[j] = lv0.x; li0[j] = lv0.y; lm1[j] = lv1.x; li1[j] = lv1.y;\n"
     << "      }\n"
     << "      bf16x4 bt00 = *(const device bf16x4*)(btrow0 + c0b);\n"
     << "      bf16x4 bt10 = *(const device bf16x4*)(btrow1 + c0b);\n"
     << "      bf16x4 bt01 = *(const device bf16x4*)(btrow0 + c1b);\n"
     << "      bf16x4 bt11 = *(const device bf16x4*)(btrow1 + c1b);\n"
     << "      if (d_aligned4) {\n"
     << "        float4 dv0 = *(const device float4*)(Dp + c0b); float4 dv1 = *(const device float4*)(Dp + c1b);\n"
     << "        for (short j = 0; j < 4; ++j) { d0[j] = dv0[j]; d1[j] = dv1[j]; }\n"
     << "      } else {\n"
     << "        for (short j = 0; j < 4; ++j) { d0[j] = Dp[c0b + j]; d1[j] = Dp[c1b + j]; }\n"
     << "      }\n"
     << "      for (short i = 0; i < 2; ++i) {\n"
     << "        float mki = mk[i];\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          if (li0[j] > 0.0f) {\n"
     << "            float z = fma(st0[i * 4 + j], scale, mki + float((i == 0) ? bt00[j] : bt10[j])); float c = clamp(z, lo, hi);\n"
     << "            float az = fabs(z); float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
     << "            float p_v = precise::exp2((c - lm0[j]) * kLog2E) * li0[j];\n"
     << "            pt0[i * 4 + j] = bf16(p_v); dst0[i * 4 + j] = bf16(p_v * (dpt0[i * 4 + j] - d0[j]) * cd * scale);\n"
     << "          } else { pt0[i * 4 + j] = bf16(0.0f); dst0[i * 4 + j] = bf16(0.0f); }\n"
     << "          if (li1[j] > 0.0f) {\n"
     << "            float z = fma(st1[i * 4 + j], scale, mki + float((i == 0) ? bt01[j] : bt11[j])); float c = clamp(z, lo, hi);\n"
     << "            float az = fabs(z); float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
     << "            float p_v = precise::exp2((c - lm1[j]) * kLog2E) * li1[j];\n"
     << "            pt1[i * 4 + j] = bf16(p_v); dst1[i * 4 + j] = bf16(p_v * (dpt1[i * 4 + j] - d1[j]) * cd * scale);\n"
     << "          } else { pt1[i * 4 + j] = bf16(0.0f); dst1[i * 4 + j] = bf16(0.0f); }\n"
     << "        }\n"
     << "      }\n"
     << "    } else {\n"
     << "      float lm0[4], li0[4], d0[4], lm1[4], li1[4], d1[4];\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        int cq0 = q0 + sc.x + j, cq1 = cq0 + 16;\n"
     << "        if (cq0 < N) { float2 lv0 = *(const device float2*)(Lp + 2 * cq0); lm0[j] = lv0.x; li0[j] = lv0.y; d0[j] = Dp[cq0]; }\n"
     << "        else { lm0[j] = -INFINITY; li0[j] = 0.0f; d0[j] = 0.0f; }\n"
     << "        if (cq1 < N) { float2 lv1 = *(const device float2*)(Lp + 2 * cq1); lm1[j] = lv1.x; li1[j] = lv1.y; d1[j] = Dp[cq1]; }\n"
     << "        else { lm1[j] = -INFINITY; li1[j] = 0.0f; d1[j] = 0.0f; }\n"
     << "      }\n"
     << "      for (short i = 0; i < 2; ++i) {\n"
     << "        bool kok = (i == 0) ? kr0ok : kr1ok; float mki = mk[i];\n"
     << "        const auto btrow = (i == 0) ? btrow0 : btrow1;\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          int cq0 = q0 + sc.x + j, cq1 = cq0 + 16;\n"
     << "          if (kok && cq0 < N && li0[j] > 0.0f) {\n"
     << "            float z = fma(st0[i * 4 + j], scale, mki + float(btrow[cq0])); float c = clamp(z, lo, hi);\n"
     << "            float az = fabs(z); float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
     << "            float p_v = precise::exp2((c - lm0[j]) * kLog2E) * li0[j];\n"
     << "            pt0[i * 4 + j] = bf16(p_v); dst0[i * 4 + j] = bf16(p_v * (dpt0[i * 4 + j] - d0[j]) * cd * scale);\n"
     << "          } else { pt0[i * 4 + j] = bf16(0.0f); dst0[i * 4 + j] = bf16(0.0f); }\n"
     << "          if (kok && cq1 < N && li1[j] > 0.0f) {\n"
     << "            float z = fma(st1[i * 4 + j], scale, mki + float(btrow[cq1])); float c = clamp(z, lo, hi);\n"
     << "            float az = fabs(z); float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
     << "            float p_v = precise::exp2((c - lm1[j]) * kLog2E) * li1[j];\n"
     << "            pt1[i * 4 + j] = bf16(p_v); dst1[i * 4 + j] = bf16(p_v * (dpt1[i * 4 + j] - d1[j]) * cd * scale);\n"
     << "          } else { pt1[i * 4 + j] = bf16(0.0f); dst1[i * 4 + j] = bf16(0.0f); }\n"
     << "        }\n"
     << "      }\n"
     << "    }\n"
     << (d_tiles == 2
             ? "    nax_mma_16x32x16<false>(dvf0, dvf1, pt0, g00, g01); nax_mma_16x32x16<false>(dvf0, dvf1, pt1, g10, g11);\n    nax_mma_16x32x16<false>(dkf0, dkf1, dst0, q00, q01); nax_mma_16x32x16<false>(dkf0, dkf1, dst1, q10, q11);\n"
             : "    nax_mma_16x16x32<false>(dvf0, pt0, pt1, g00, g10);\n    nax_mma_16x16x32<false>(dkf0, dst0, dst1, q00, q10);\n")
     << "  }\n"
     << "  store_frag_rows(dkf0, dKp, k0, 0, N, ld, sc);\n"
     << "  store_frag_rows(dvf0, dVp, k0, 0, N, ld, sc);\n"
     << (d_tiles == 2 ? "  store_frag_rows(dkf1, dKp, k0, 16, N, ld, sc);\n  store_frag_rows(dvf1, dVp, k0, 16, N, ld, sc);\n" : "")
     << "}\n";
  return ss.str();
}

struct QkvFgBwdKernelSet {
  MTL::ComputePipelineState* drow_dn = nullptr;
  MTL::ComputePipelineState* drow_dn_leff = nullptr;
  MTL::ComputePipelineState* dq = nullptr;
  MTL::ComputePipelineState* dkv = nullptr;
};

const QkvFgBwdKernelSet& GetQkvFgBwdKernelSet(mx::Stream s, int D, bool swiz) {
  const int d_idx = (D == 32) ? 1 : ((D == 16) ? 0 : -1);
  if (d_idx < 0) {
    throw std::invalid_argument("metaljax flash_tri_attn_qkv_fg_bwd supports only head_dim in {16, 32}");
  }
  const int sw_idx = swiz ? 1 : 0;
  static QkvFgBwdKernelSet cache[2][2];
  static bool ready[2][2] = {};
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  if (!ready[d_idx][sw_idx]) {
    auto& dev = mx::metal::device(s.device);
    const std::string lib_name = "fbc_qkvfg_bwd_v3_d" + std::to_string(D) +
                                 (swiz ? "_sw1" : "_sw0");
    mx::CompileOptions opts;
    opts.math_mode = mx::MathMode::Safe;
    MTL::Library* lib = dev.get_library(
        lib_name, opts, [D, swiz]() { return MakeQkvFgBwdLibrarySource(D, swiz); });
    auto& ks = cache[d_idx][sw_idx];
    ks.drow_dn = dev.get_kernel("fbc_qkvfg_drow_dnormed", lib);
    ks.drow_dn_leff = dev.get_kernel("fbc_qkvfg_drow_dnormed_leff", lib);
    ks.dq = dev.get_kernel("fbc_qkvfg_dq", lib);
    ks.dkv = dev.get_kernel("fbc_qkvfg_dkv", lib);
    LogPsoInfo((lib_name + ":fbc_qkvfg_drow_dnormed").c_str(), ks.drow_dn);
    LogPsoInfo((lib_name + ":fbc_qkvfg_drow_dnormed_leff").c_str(), ks.drow_dn_leff);
    LogPsoInfo((lib_name + ":fbc_qkvfg_dq").c_str(), ks.dq);
    LogPsoInfo((lib_name + ":fbc_qkvfg_dkv").c_str(), ks.dkv);
    ready[d_idx][sw_idx] = true;
  }
  return cache[d_idx][sw_idx];
}

// Single-CommandEncoder zero-copy QKV + fused-gate backward primitive.
// Outputs: {d_normed_g, d_qkv, d_pair_bias_full [, d_G_pre when write_dgp=true]}.
// Reuses fbc_zc_biast and fbc_zc_db_f32 from GetZcKernelSet (identical layout).
class QkvFgBwdZeroCopyPrimitive : public mx::Primitive {
 public:
  QkvFgBwdZeroCopyPrimitive(mx::Stream s, int T, int B, int N, int H, int D,
                            int C, int nslabs, float scale, bool write_dgp)
      : mx::Primitive(s), T_(T), B_(B), N_(N), H_(H), D_(D), C_(C),
        nslabs_(nslabs), scale_(scale), write_dgp_(write_dgp) {}

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("QkvFgBwdZeroCopyPrimitive requires Metal GPU");
  }

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    // inputs: G_out, Y_gated, normed, qkv, w_g, gb, L, mask, bias
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool align_copied = false;
    mx::array G_out = AlignInEncoder(enc, stream(), inputs[0], 8, temps, &align_copied);
    mx::array Y_gated = AlignInEncoder(enc, stream(), inputs[1], 8, temps, &align_copied);
    mx::array normed = AlignInEncoder(enc, stream(), inputs[2], 8, temps, &align_copied);
    mx::array qkv = AlignInEncoder(enc, stream(), inputs[3], 8, temps, &align_copied);
    mx::array w_g = AlignInEncoder(enc, stream(), inputs[4], 8, temps, &align_copied);
    mx::array gb = AlignInEncoder(enc, stream(), inputs[5], 8, temps, &align_copied);
    mx::array L = AlignInEncoder(enc, stream(), inputs[6], 8, temps, &align_copied);
    const auto& mask = inputs[7];
    const auto& bias = inputs[8];
    if (align_copied) enc.barrier();

    auto& d_normed_g = outputs[0];
    auto& d_qkv = outputs[1];
    auto& d_bias = outputs[2];
    d_normed_g.set_data(mx::allocator::malloc(d_normed_g.nbytes()));
    d_qkv.set_data(mx::allocator::malloc(d_qkv.nbytes()));
    d_bias.set_data(mx::allocator::malloc(d_bias.nbytes()));

    mx::array dummy_dgp({4}, mx::bfloat16, nullptr, {});
    mx::array* dgp_ptr = &dummy_dgp;
    if (write_dgp_) {
      outputs[3].set_data(mx::allocator::malloc(outputs[3].nbytes()));
      dgp_ptr = &outputs[3];
    } else {
      dummy_dgp.set_data(mx::allocator::malloc(dummy_dgp.nbytes()));
    }

    mx::array Drow({T_, B_, H_, N_}, mx::float32, nullptr, {});
    Drow.set_data(mx::allocator::malloc(Drow.nbytes()));
    mx::array G_attn({T_, B_, N_, H_, D_}, mx::bfloat16, nullptr, {});
    G_attn.set_data(mx::allocator::malloc(G_attn.nbytes()));
    const int N_pad = (N_ + 3) & ~3;
    const bool bias_misaligned = (bias.offset() & 7) != 0;
    const bool need_bias_pad = (N_pad != N_) || bias_misaligned;
    const bool mask_aligned4 = (mask.offset() & 7) == 0;
    mx::array dBslab({T_, nslabs_, H_, N_, N_pad}, mx::float32, nullptr, {});
    dBslab.set_data(mx::allocator::malloc(dBslab.nbytes()));
    const int bias_t_dim = bias.shape(0);
    mx::array biasT({bias_t_dim, H_, N_, N_pad}, mx::bfloat16, nullptr, {});
    biasT.set_data(mx::allocator::malloc(biasT.nbytes()));
    mx::array biasP = need_bias_pad
        ? mx::array({bias_t_dim, H_, N_, N_pad}, mx::bfloat16, nullptr, {})
        : mx::array({4}, mx::bfloat16, nullptr, {});
    biasP.set_data(mx::allocator::malloc(biasP.nbytes()));

    const auto& zks = GetZcKernelSet(stream(), D_);
    const bool swiz = QkvFgBwdSwizEnabled();
    const auto& ks = GetQkvFgBwdKernelSet(stream(), D_, swiz);
    auto* raw = enc.get_command_encoder();

    const QkvFgBwdParams params{
        T_, B_, N_, N_pad, H_, C_, nslabs_, scale_,
        mask.shape(0) == 1 ? 1 : 0,
        mask.shape(1) == 1 ? 1 : 0,
        bias_t_dim == 1 ? 1 : 0,
        gb.shape(0) == 1 ? 1 : 0,
        mask_aligned4 ? 1 : 0,
        need_bias_pad ? 1 : 0,
        write_dgp_ ? 1 : 0,
    };
    const FlashBwdParams zparams{
        T_, B_, N_, N_pad, H_, nslabs_,
        params.mask_t_one, params.mask_b_one, params.bias_t_one, params.gb_t_one,
        params.mask_aligned4, params.write_bias_p,
    };

    const int tb_total = T_ * B_;
    // 1. Fused gate recompute + gated Drow + d_normed_g = d_G_pre @ W_g^T (+ optional d_G_pre)
    const int m_tgs = (N_ + 63) / 64;
    MtlSetPso(raw, ks.drow_dn);
    enc.set_input_array(G_out, 0);
    enc.set_input_array(Y_gated, 1);
    enc.set_input_array(normed, 2);
    enc.set_input_array(w_g, 3);
    enc.set_input_array(gb, 4);
    enc.set_output_array(Drow, 5);
    enc.set_output_array(G_attn, 6);
    enc.set_output_array(d_normed_g, 7);
    enc.set_output_array(*dgp_ptr, 8);
    MtlSetBytes(raw, &params, sizeof(params), 9);
    enc.dispatch_threadgroups(
        MTL::Size(m_tgs, tb_total, 1), MTL::Size(128, 1, 1));

    // 2. Coalesced 16x16 tiled biasT (+ biasP when needed)
    MtlSetPso(raw, zks.biast);
    enc.set_input_array(bias, 0);
    enc.set_output_array(biasT, 1);
    enc.set_output_array(biasP, 2);
    MtlSetBytes(raw, &zparams, sizeof(zparams), 3);
    const int nb16 = (N_pad + 15) / 16;
    enc.dispatch_threadgroups(
        MTL::Size(nb16, nb16, bias_t_dim * H_), MTL::Size(16, 16, 1));

    enc.barrier();

    // 3. Lean dq -> dQKV slot 0 + deterministic FP32 dBslab
    const int nq16 = (N_ + 15) / 16;
    MtlSetPso(raw, ks.dq);
    enc.set_input_array(qkv, 0);
    enc.set_input_array(G_attn, 1);
    enc.set_input_array(L, 2);
    enc.set_input_array(Drow, 3);
    enc.set_input_array(mask, 4);
    enc.set_input_array(need_bias_pad ? biasP : bias, 5);
    enc.set_output_array(d_qkv, 6);
    enc.set_output_array(dBslab, 7);
    MtlSetBytes(raw, &params, sizeof(params), 8);
    enc.dispatch_threadgroups(
        swiz ? MTL::Size(H_, nq16, T_ * nslabs_) : MTL::Size(nq16, H_, T_ * nslabs_),
        MTL::Size(kBgWarps * 32, 1, 1));

    enc.barrier();

    // 4. Lean dkv -> dQKV slots 1, 2
    const int dkv_span = kDkvWarps * 16;
    const int nk_tgs = (N_ + dkv_span - 1) / dkv_span;
    MtlSetPso(raw, ks.dkv);
    enc.set_input_array(qkv, 0);
    enc.set_input_array(G_attn, 1);
    enc.set_input_array(L, 2);
    enc.set_input_array(Drow, 3);
    enc.set_input_array(mask, 4);
    enc.set_input_array(biasT, 5);
    enc.set_output_array(d_qkv, 6);
    MtlSetBytes(raw, &params, sizeof(params), 7);
    enc.dispatch_threadgroups(
        swiz ? MTL::Size(H_, nk_tgs, tb_total) : MTL::Size(nk_tgs, H_, tb_total),
        MTL::Size(kDkvWarps * 32, 1, 1));

    enc.barrier();

    // 5. Vectorized FP32 slab reduction -> dBias
    const long plane4 = long(H_) * long(N_) * long(N_pad >> 2);
    const long red_tgs = (plane4 + 255) / 256;
    MtlSetPso(raw, zks.db);
    enc.set_input_array(dBslab, 0);
    enc.set_output_array(d_bias, 1);
    MtlSetBytes(raw, &zparams, sizeof(zparams), 2);
    enc.dispatch_threadgroups(MTL::Size(red_tgs, T_, 1), MTL::Size(256, 1, 1));

    if (!write_dgp_) {
      enc.add_temporary(std::move(dummy_dgp));
    }
    enc.add_temporary(std::move(Drow));
    enc.add_temporary(std::move(G_attn));
    enc.add_temporary(std::move(dBslab));
    enc.add_temporary(std::move(biasT));
    enc.add_temporary(std::move(biasP));
    for (auto& tmp : temps) {
      enc.add_temporary(std::move(tmp));
    }
  }

  const char* name() const override { return "FlashTriAttnQkvFgBwdZeroCopy"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const QkvFgBwdZeroCopyPrimitive*>(&other);
    return o && T_ == o->T_ && B_ == o->B_ && N_ == o->N_ && H_ == o->H_ &&
           D_ == o->D_ && C_ == o->C_ && nslabs_ == o->nslabs_ &&
           scale_ == o->scale_ && write_dgp_ == o->write_dgp_;
  }

 private:
  int T_, B_, N_, H_, D_, C_, nslabs_;
  float scale_;
  bool write_dgp_;
};

mx::array NormalizeBiasForTriAttn(const mx::array& bias, int T, int H, int N,
                                  const char* op) {
  if (bias.ndim() == 3) {
    if (bias.shape(0) != H || bias.shape(1) != N || bias.shape(2) != N) {
      throw std::invalid_argument(std::string(op) + ": invalid 3D pair_bias shape");
    }
    return mx::reshape(bias, {1, H, N, N});
  }
  ValidateBatchedBias(bias, T, H, N, op);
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

}  // namespace

bool FlashTriAttnKvOnlyAvailable() { return Metal4NaxAvailable(); }

std::vector<mx::array> FlashTriAttnKvOnlyForward(
    const std::vector<mx::array>& inputs,
    int num_heads,
    int head_dim,
    float scale,
    bool save_lse) {
  if (inputs.size() != 7) {
    throw std::invalid_argument("FlashTriAttnKvOnlyForward: expected 7 inputs");
  }
  if (num_heads <= 0 || (head_dim != 16 && head_dim != 32)) {
    throw std::invalid_argument("FlashTriAttnKvOnlyForward: invalid num_heads/head_dim");
  }
  const mx::array& normed_in = inputs[0];
  const bool batched = (normed_in.ndim() == 4);
  if (!batched && normed_in.ndim() != 3) {
    throw std::invalid_argument("FlashTriAttnKvOnlyForward: normed must be 3D or 4D");
  }
  const int T = batched ? normed_in.shape(0) : 1;
  const int B = batched ? normed_in.shape(1) : normed_in.shape(0);
  const int N = batched ? normed_in.shape(2) : normed_in.shape(1);
  const int C = batched ? normed_in.shape(3) : normed_in.shape(2);
  const int H = num_heads;
  const int D = head_dim;
  const int HD = H * D;
  const mx::Dtype out_dt = normed_in.dtype();

  if (inputs[1].size() != size_t(T) * size_t(B) * size_t(N) * 2 * size_t(HD)) {
    throw std::invalid_argument("FlashTriAttnKvOnlyForward: kv size mismatch");
  }
  mx::array w_q_2d = NormalizeWeight2D(inputs[2], C, HD, "FlashTriAttnKvOnlyForward", "w_q");
  mx::array w_g_2d = NormalizeWeight2D(inputs[3], C, HD, "FlashTriAttnKvOnlyForward", "w_g");
  mx::array gb_in = NormalizeBatchedGb(inputs[4], T, H, D, "FlashTriAttnKvOnlyForward");
  mx::array mask_in = NormalizeBatchedMask(inputs[5], T, B, N, "FlashTriAttnKvOnlyForward");
  mx::array bias_in = NormalizeBiasForTriAttn(inputs[6], T, H, N, "FlashTriAttnKvOnlyForward");

  const mx::Shape out_shape = batched ? mx::Shape{T, B, N, H, D} : mx::Shape{B, N, H, D};
  const mx::Shape lse_shape = batched ? mx::Shape{T, B, H, N, 2} : mx::Shape{B, H, N, 2};
  if (T == 0 || B == 0 || N == 0 || C == 0) {
    if (save_lse) {
      return {mx::zeros(out_shape, out_dt), mx::zeros(lse_shape, mx::float32)};
    }
    return {mx::zeros(out_shape, out_dt)};
  }

  mx::array normed = AsContigBf16(batched ? normed_in : mx::reshape(normed_in, {1, B, N, C}));
  mx::array kv = AsContigBf16(mx::reshape(inputs[1], {T, B, N, 2, H, D}));
  mx::array w_q = AsContigBf16(w_q_2d);
  mx::array w_g = AsContigBf16(w_g_2d);
  mx::array gb = AsContigBf16(gb_in);
  mx::array mask = AsContigBf16(mask_in);
  mx::array bias = AsContigBf16(bias_in);

  const bool use_nax = SelectFlashBackend(D, "FlashTriAttnKvOnlyForward") &&
                       mask.size() >= 8 && bias.size() >= 8 &&
                       C > 0 && long(T) * long(B) * long(N) >= 1;
  if (use_nax) {
    if (TriAttnKvOnlyCoopEligible(T, N, H, D) && C == 128 && !g_in_kv_coop_fallback) {
      return FlashTriAttnKvOnlyCoopForward(inputs, num_heads, head_dim, scale, save_lse);
    }
    if (TriAttnMwUseForShape(T, B, N, H, D, mask, bias, /*bwd=*/false)) {
      return FlashTriAttnMWForward(inputs, num_heads, head_dim, scale, save_lse);
    }
    auto prim = std::make_shared<KvOnlyFwdZeroCopyPrimitive>(
        mx::default_stream(mx::Device::gpu), T, B, N, H, D, C, scale, save_lse);
    if (save_lse) {
      auto outs = mx::array::make_arrays(
          {out_shape, lse_shape}, {mx::bfloat16, mx::float32},
          prim, {normed, kv, w_q, w_g, gb, mask, bias});
      return {CastIfNeeded(outs[0], out_dt), outs[1]};
    }
    auto outs = mx::array::make_arrays(
        {out_shape}, {mx::bfloat16},
        prim, {normed, kv, w_q, w_g, gb, mask, bias});
    return {CastIfNeeded(outs[0], out_dt)};
  }

  // Fallback (non-M5 or tiny mask/bias < 8 elements): exact MLX + FlashTriAttn.
  auto n2d = mx::reshape(normed, {T * B * N, C});
  auto q_scaled = mx::reshape(mx::multiply(mx::matmul(n2d, w_q), mx::array(scale, mx::bfloat16)),
                              {T, B, N, H, D});
  auto k = mx::contiguous(mx::slice(kv, {0, 0, 0, 0, 0, 0}, {T, B, N, 1, H, D}));
  auto v = mx::contiguous(mx::slice(kv, {0, 0, 0, 1, 0, 0}, {T, B, N, 2, H, D}));
  auto k5 = mx::reshape(k, {T, B, N, H, D});
  auto v5 = mx::reshape(v, {T, B, N, H, D});
  auto attn = FlashTriAttnBatchedForward({q_scaled, k5, v5, mask, bias});
  auto g_pre = mx::reshape(mx::matmul(n2d, w_g), {T, B, N, H, D}) +
               mx::reshape(gb, {gb.shape(0), 1, 1, H, D});
  auto gate = mx::sigmoid(mx::astype(g_pre, mx::float32));
  auto y = mx::astype(mx::multiply(mx::astype(attn[0], mx::float32), gate), out_dt);
  y = mx::reshape(y, out_shape);
  if (save_lse) {
    return {y, mx::reshape(attn[1], lse_shape)};
  }
  return {y};
}

std::vector<mx::array> FlashTriAttnQkvFusedGateBackward(
    const std::vector<mx::array>& inputs,
    int num_heads,
    int head_dim,
    float scale,
    bool need_w_grads) {
  // inputs: {d_out, normed, qkv, w_g, gb, mask_bias, pair_bias, out, lse}
  if (inputs.size() != 9) {
    throw std::invalid_argument("FlashTriAttnQkvFusedGateBackward: expected 9 inputs");
  }
  if (num_heads <= 0 || (head_dim != 16 && head_dim != 32)) {
    throw std::invalid_argument("FlashTriAttnQkvFusedGateBackward: invalid num_heads/head_dim");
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
    throw std::invalid_argument("FlashTriAttnQkvFusedGateBackward: normed must be 3D or 4D");
  }
  const int T = batched ? normed_in.shape(0) : 1;
  const int B = batched ? normed_in.shape(1) : normed_in.shape(0);
  const int N = batched ? normed_in.shape(2) : normed_in.shape(1);
  const int C = batched ? normed_in.shape(3) : normed_in.shape(2);
  const int H = num_heads;
  const int D = head_dim;
  const int HD = H * D;

  const mx::Dtype n_dt = normed_in.dtype();
  const mx::Dtype qkv_dt = qkv_in.dtype();
  const mx::Dtype bias_dt = bias_raw.dtype();
  const mx::Dtype wg_dt = w_g_in.dtype();
  const mx::Dtype gb_dt = gb_raw.dtype();

  if (qkv_in.size() != size_t(T) * size_t(B) * size_t(N) * 3 * size_t(HD)) {
    throw std::invalid_argument("FlashTriAttnQkvFusedGateBackward: qkv size mismatch");
  }
  if (d_out_in.size() != size_t(T) * size_t(B) * size_t(N) * size_t(HD) ||
      out_in.size() != size_t(T) * size_t(B) * size_t(N) * size_t(HD)) {
    throw std::invalid_argument("FlashTriAttnQkvFusedGateBackward: d_out/out size mismatch");
  }
  if (lse_in.size() != size_t(T) * size_t(B) * size_t(H) * size_t(N) * 2) {
    throw std::invalid_argument("FlashTriAttnQkvFusedGateBackward: lse size mismatch");
  }
  mx::array w_g_2d = NormalizeWeight2D(w_g_in, C, HD, "FlashTriAttnQkvFusedGateBackward", "w_g");
  mx::array gb_in = NormalizeBatchedGb(gb_raw, T, H, D, "FlashTriAttnQkvFusedGateBackward");
  mx::array mask_in = NormalizeBatchedMask(mask_raw, T, B, N, "FlashTriAttnQkvFusedGateBackward");
  mx::array bias_in = NormalizeBiasForTriAttn(bias_raw, T, H, N, "FlashTriAttnQkvFusedGateBackward");

  if (T == 0 || B == 0 || N == 0 || C == 0) {
    return {mx::zeros(normed_in.shape(), n_dt),
            mx::zeros(qkv_in.shape(), qkv_dt),
            mx::zeros(bias_raw.shape(), bias_dt),
            mx::zeros(w_g_in.shape(), wg_dt),
            mx::zeros(gb_raw.shape(), gb_dt)};
  }

  mx::array G_out = AsContigBf16(mx::reshape(d_out_in, {T, B, N, H, D}));
  mx::array Y_gated = AsContigBf16(mx::reshape(out_in, {T, B, N, H, D}));
  mx::array normed = AsContigBf16(mx::reshape(normed_in, {T, B, N, C}));
  mx::array qkv = AsContigBf16(mx::reshape(qkv_in, {T, B, N, 3, H, D}));
  mx::array w_g = AsContigBf16(w_g_2d);
  mx::array gb = AsContigBf16(gb_in);
  mx::array L = AsContigF32(mx::reshape(lse_in, {T, B, H, N, 2}));
  mx::array mask = AsContigBf16(mask_in);
  mx::array bias = AsContigBf16(bias_in);

  const DbMode db_mode = ResolveDbMode();
  const bool db_o_n2 = (db_mode == DbMode::kSlab);
  const bool use_zc = SelectFlashBackend(D, "FlashTriAttnQkvFusedGateBackward") &&
                      db_o_n2 && ZeroCopyQkvgBwdEnabled() &&
                      HD <= 128 && (C & 15) == 0 && (HD & 15) == 0 &&
                      mask.size() >= 8 && bias.size() >= 8 &&
                      long(H) * long(N) * long(N) >= 8 &&
                      long(T) * long(B) * long(H) * long(N) >= 8;

  if (use_zc) {
    if (!g_in_mw_bwd_fallback &&
        TriAttnMwUseForShape(T, B, N, H, D, mask, bias, /*bwd=*/true,
                             long(T) * long(B) * long(H) * long(N))) {
      return FlashTriAttnMWBackward(inputs, num_heads, head_dim, scale, need_w_grads);
    }
    // Input alignment is enforced inside eval_gpu via AlignInEncoder (safe even
    // when MLX 0.32 lazy mx::copy preserves nonzero sliced buffer offsets).
    const int nbg = (B + kBgWarps - 1) / kBgWarps;
    const int nq16 = (N + 15) / 16;
    const int nslabs = ResolveDbSlabs(nq16, H, nbg, T, N);
    auto prim = std::make_shared<QkvFgBwdZeroCopyPrimitive>(
        mx::default_stream(mx::Device::gpu), T, B, N, H, D, C, nslabs, scale,
        need_w_grads);
    std::vector<mx::Shape> out_shapes = {
        {T, B, N, C}, {T, B, N, 3, H, D}, {T, H, N, N}};
    std::vector<mx::Dtype> out_dtypes = {
        mx::bfloat16, mx::bfloat16, mx::bfloat16};
    if (need_w_grads) {
      out_shapes.push_back({T, B, N, H, D});
      out_dtypes.push_back(mx::bfloat16);
    }
    auto outs = mx::array::make_arrays(
        out_shapes, out_dtypes, prim,
        {G_out, Y_gated, normed, qkv, w_g, gb, L, mask, bias});

    mx::array d_normed_g = CastIfNeeded(mx::reshape(outs[0], normed_in.shape()), n_dt);
    mx::array d_qkv = CastIfNeeded(mx::reshape(outs[1], qkv_in.shape()), qkv_dt);
    mx::array d_bias_raw = outs[2];
    if (bias_in.shape(0) == 1 && T > 1) {
      d_bias_raw = mx::astype(mx::sum(mx::astype(d_bias_raw, mx::float32), 0, true), mx::bfloat16);
    }
    mx::array d_pair_bias = CastIfNeeded(mx::reshape(d_bias_raw, bias_raw.shape()), bias_dt);

    if (!need_w_grads) {
      return {d_normed_g, d_qkv, d_pair_bias,
              mx::zeros(w_g_in.shape(), wg_dt),
              mx::zeros(gb_raw.shape(), gb_dt)};
    }
    const mx::array& d_gp = outs[3];
    auto n2d = mx::reshape(normed, {T * B * N, C});
    auto dgp2d = mx::reshape(d_gp, {T * B * N, HD});
    mx::array d_w_g = CastIfNeeded(
        mx::reshape(mx::matmul(mx::transpose(n2d), dgp2d), w_g_in.shape()), wg_dt);
    mx::array d_gb_f32 = (gb_in.shape(0) == 1)
        ? mx::sum(mx::astype(d_gp, mx::float32), {0, 1, 2})
        : mx::sum(mx::astype(d_gp, mx::float32), {1, 2});
    mx::array d_gb = CastIfNeeded(mx::reshape(d_gb_f32, gb_raw.shape()), gb_dt);
    return {d_normed_g, d_qkv, d_pair_bias, d_w_g, d_gb};
  }

  // Fallback (non-M5, odd C, HD > 128, cubic dB mode, or tiny shapes).
  // Exact FP32 attention math so non-power-of-2 `scale` is applied AFTER Q@K^T
  // without pre-rounding Q * scale to BF16 (matches KvOnlyFwd saved `lse`).
  auto n2d = mx::reshape(normed, {T * B * N, C});
  auto g_pre_bf16 = mx::reshape(mx::matmul(n2d, w_g), {T, B, N, H, D});
  auto gb_f = mx::reshape(mx::astype(gb, mx::float32), {gb.shape(0), 1, 1, H, D});
  auto sg = mx::sigmoid(mx::astype(g_pre_bf16, mx::float32) + gb_f);
  auto go_f = mx::astype(G_out, mx::float32);
  auto yg_f = mx::astype(Y_gated, mx::float32);
  auto d_attn = mx::transpose(go_f * sg, {0, 1, 3, 2, 4});
  auto p_gy = go_f * yg_f;
  auto d_gp_f = p_gy * (mx::array(1.0f, mx::float32) - sg);
  auto d_gp = mx::astype(d_gp_f, mx::bfloat16);
  auto d_row = mx::transpose(mx::sum(p_gy, -1, true), {0, 1, 3, 2, 4});

  auto q_f = mx::transpose(
      mx::astype(mx::reshape(mx::slice(qkv, {0, 0, 0, 0, 0, 0}, {T, B, N, 1, H, D}),
                             {T, B, N, H, D}),
                 mx::float32),
      {0, 1, 3, 2, 4});
  auto k_f = mx::transpose(
      mx::astype(mx::reshape(mx::slice(qkv, {0, 0, 0, 1, 0, 0}, {T, B, N, 2, H, D}),
                             {T, B, N, H, D}),
                 mx::float32),
      {0, 1, 3, 2, 4});
  auto v_f = mx::transpose(
      mx::astype(mx::reshape(mx::slice(qkv, {0, 0, 0, 2, 0, 0}, {T, B, N, 3, H, D}),
                             {T, B, N, H, D}),
                 mx::float32),
      {0, 1, 3, 2, 4});
  mx::array scale_arr(scale, mx::float32);
  auto scores = mx::matmul(q_f, mx::swapaxes(k_f, -1, -2)) * scale_arr;
  auto mask_f = mx::astype(mask, mx::float32);
  auto bias_f = mx::reshape(mx::astype(bias, mx::float32), {bias.shape(0), 1, H, N, N});
  auto z = scores + mask_f + bias_f;
  constexpr float kLo = -1.0e8f, kHi = 1.0e8f;
  auto c = mx::clip(z, mx::array(kLo, mx::float32), mx::array(kHi, mx::float32));
  auto az = mx::abs(z);
  auto cd = mx::where(az < kHi, mx::array(1.0f, mx::float32),
                      mx::where(az == kHi, mx::array(0.5f, mx::float32),
                                mx::array(0.0f, mx::float32)));
  auto row_m = mx::slice(L, {0, 0, 0, 0, 0}, {T, B, H, N, 1});
  auto inv_l = mx::slice(L, {0, 0, 0, 0, 1}, {T, B, H, N, 2});
  auto live = inv_l > 0.0f;
  auto diff = mx::where(live, c - row_m, mx::array(0.0f, mx::float32));
  auto probs = mx::where(live, mx::exp(diff) * inv_l, mx::array(0.0f, mx::float32));
  auto dp = mx::matmul(d_attn, mx::swapaxes(v_f, -1, -2));
  auto ds = probs * (dp - d_row) * cd;
  auto d_bias_raw = mx::astype(mx::sum(ds, 1), mx::bfloat16);
  if (bias_in.shape(0) == 1 && T > 1) {
    d_bias_raw = mx::astype(mx::sum(mx::astype(d_bias_raw, mx::float32), 0, true), mx::bfloat16);
  }
  auto ds_qkt = ds * scale_arr;
  auto dq = mx::reshape(mx::astype(mx::transpose(mx::matmul(ds_qkt, k_f), {0, 1, 3, 2, 4}), mx::bfloat16),
                        {T, B, N, 1, H, D});
  auto dk = mx::reshape(
      mx::astype(mx::transpose(mx::matmul(mx::swapaxes(ds_qkt, -1, -2), q_f), {0, 1, 3, 2, 4}), mx::bfloat16),
      {T, B, N, 1, H, D});
  auto dv = mx::reshape(
      mx::astype(mx::transpose(mx::matmul(mx::swapaxes(probs, -1, -2), d_attn), {0, 1, 3, 2, 4}), mx::bfloat16),
      {T, B, N, 1, H, D});
  auto d_qkv = CastIfNeeded(mx::reshape(mx::concatenate({dq, dk, dv}, 3), qkv_in.shape()), qkv_dt);
  auto dgp2d = mx::reshape(d_gp, {T * B * N, HD});
  auto d_normed_g = CastIfNeeded(
      mx::reshape(mx::matmul(dgp2d, mx::transpose(w_g)), normed_in.shape()), n_dt);
  mx::array d_pair_bias = CastIfNeeded(mx::reshape(d_bias_raw, bias_raw.shape()), bias_dt);
  if (!need_w_grads) {
    return {d_normed_g, d_qkv, d_pair_bias,
            mx::zeros(w_g_in.shape(), wg_dt),
            mx::zeros(gb_raw.shape(), gb_dt)};
  }
  mx::array d_w_g = CastIfNeeded(
      mx::reshape(mx::matmul(mx::transpose(n2d), dgp2d), w_g_in.shape()), wg_dt);
  mx::array d_gb_f32 = (gb_in.shape(0) == 1)
      ? mx::sum(mx::astype(d_gp, mx::float32), {0, 1, 2})
      : mx::sum(mx::astype(d_gp, mx::float32), {1, 2});
  mx::array d_gb = CastIfNeeded(mx::reshape(d_gb_f32, gb_raw.shape()), gb_dt);
  return {d_normed_g, d_qkv, d_pair_bias, d_w_g, d_gb};
}

namespace {

// ============================================================================
// Wave M6-3: Multi-Warp Flash Triangle Attention (TriAttn-MW)
//
// Hardware-law-driven M5 Max / Metal 4 NAX design (100% lossless BF16xBF16->FP32,
// exact metal::precise::exp / metal::precise::exp2, zero global atomics):
//   - Forward: R=1 (4 warps x 32 rows = BQ=128 sharing K/V/mask in L1) +
//     SLC bias swizzle grid=(B, H, T*nq128) + speculative fixed-shift softmax
//     (kShift=48, exact power-of-2 bit-shift renorm, exact online-softmax fallback).
//     (R=4 rows/TG sharing bias in SRAM regressed 2.0-3.7x on M5 Max due to K/V L1 thrashing.)
//   - Backward: R_W=4, QT=2 (8 warps/TG), k0-step-16 nax_mma_16x16x32 v-first dQ
//     with fused deterministic FP32 dBslab (grid=(T*S, H, nq32), S up to 32 / <=384 MiB,
//     targeting ~6 bg/slab for optimal tail balance & SLC bias reuse),
//     plus coalesced biasT dKV with SLC swizzle grid=(B, H, T*nk64).
// ============================================================================

struct MwFwdParams {
  int T;
  int B;
  int N;
  int H;
  int C;
  float scale;
  int save_lse;
  int use_spec;
  int mask_t_one;
  int mask_b_one;
  int bias_t_one;
  int gb_t_one;
  int mask_aligned4;
  int bias_aligned4;
  int normed_aligned4;
  int wq_aligned4;
  int wg_aligned4;
  int gb_aligned4;
  int kv_aligned4;
};

struct MwBwdParams {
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
};

int ParseIntEnvClamp(const char* name, int default_val, int lo, int hi) {
  const char* s = std::getenv(name);
  if (!s || s[0] == '\0') return default_val;
  char* end = nullptr;
  long v = std::strtol(s, &end, 10);
  if (end != s && *end == '\0') {
    return static_cast<int>(std::clamp<long>(v, lo, hi));
  }
  return default_val;
}

bool MwFwdUse32() {
  return EnvFlagDefault("METALJAX_TRIATTN_MW_FWD_32", false);
}

bool MwFwdUseSpec() {
  // Retire speculative ceil()-shift softmax unconditionally by default;
  // METALJAX_TRIATTN_MW_SPEC=1 remains opt-in for A/B debug only.
  return EnvFlagDefault("METALJAX_TRIATTN_MW_SPEC", false);
}

int MwBwdDqVar() {
  // 0: QT=2, R_W=4, bk_red=16 double-buf (16 KB, 1 bar / 16 keys)
  // 1: QT=2, R_W=4, bk_red=32 double-buf (32 KB, 1 bar / 32 keys)
  // 2: QT=2, R_W=4, bk_red=32 single-buf (16 KB, 2 bars / 32 keys)
  // 3: QT=4, R_W=2, bk_red=16 double-buf (16 KB, 100% dB RMW thread util, 2-warp sum)
  return ParseIntEnvClamp("METALJAX_TRIATTN_MW_DQ_VAR", 0, 0, 3);
}

int MwBwdRw(int D, int dq_var) { return (D == 32 && dq_var == 3) ? 2 : 4; }
int MwBwdQt(int D, int dq_var) { return (D == 32 && dq_var == 3) ? 4 : 2; }

bool MwBwdDkvQ16() {
  return EnvFlagDefault("METALJAX_TRIATTN_MW_DKV_Q16", true);
}

bool MwBwdDkvSwiz() {
  return EnvFlagDefault("METALJAX_TRIATTN_MW_DKV_SWIZ", true);
}

bool MwBwdDkvW8() {
  return EnvFlagDefault("METALJAX_TRIATTN_MW_DKV_W8", false);
}

bool M9KvCoopStridedEnabled() {
  return M9TriAttnStridedDkvEnvEnabled() &&
         EnvFlagDefault("METALJAX_M9_KVCOOP_STRIDED", true);
}

constexpr long kMaxMwDbSlabBytes = 384L * 1024L * 1024L;

int TriAttnMwMinN() {
  return ParseIntEnvClamp("METALJAX_TRIATTN_MW_MIN_N", 320, 0, 1 << 20);
}

bool M8TriAttnMwV2Enabled() {
  return EnvFlagDefault("METALJAX_M8_TRIATTN_MW_V2", true);
}

int M8TriAttnMwRb() {
  return ParseIntEnvClamp("METALJAX_M8_TRIATTN_MW_RB", 2, 1, 2);
}

bool M8TriAttnMwConc() {
  return EnvFlagDefault("METALJAX_M8_TRIATTN_MW_CONC", true);
}

bool M8TriAttnMwDqSwiz() {
  return EnvFlagDefault("METALJAX_M8_TRIATTN_MW_DQ_SWIZ", false);
}

bool M8TriAttnMwDirectDb() {
  return EnvFlagDefault("METALJAX_M8_TRIATTN_MW_DIRECT_DB", true);
}

int M8TriAttnMwQt() {
  return ParseIntEnvClamp("METALJAX_M8_TRIATTN_MW_QT", 2, 1, 2);
}

bool M8KvOnlyCoopSpecEnabled() {
  // Retire speculative spec_mode=1 (diagonal rounding hazard) unconditionally
  // by default; METALJAX_M8_KVONLY_COOP_SPEC=1 remains opt-in for debug only.
  return EnvFlagDefault("METALJAX_M8_KVONLY_COOP_SPEC", false);
}

int ResolveMwV2DbSlabs(int nbg, int T, int H, int N, int N_pad) {
  const long one_slab_bytes = long(T) * long(H) * long(N) * long(N_pad) * 4L;
  if (one_slab_bytes <= 0 || one_slab_bytes > kMaxMwDbSlabBytes) {
    return 0;
  }
  const int max_slabs = static_cast<int>(kMaxMwDbSlabBytes / one_slab_bytes);
  if (int s = ParseSlabOverride(LowerEnv("METALJAX_TRIATTN_MW_SLABS"), nbg)) {
    return std::clamp(std::max(1, s), 1, std::min(max_slabs, std::max(1, nbg)));
  }
  // M5 Max optimum: ~6 bg/slab for QT=2/R_W=4 (N=480->20, 640->27, 800->32, T4_192->8);
  // for N<=256 with nbg<=8 and QT=1, S=1 uses zero-slab TG-SRAM direct BF16 dBias.
  const int qt_cnt = M8TriAttnMwQt();
  int target = (qt_cnt == 2) ? std::clamp((nbg + 5) / 6, 1, 32)
                             : std::clamp((nbg + 3) / 4, 1, 32);
  if (qt_cnt == 1 && N <= 256 && nbg <= 8 && M8TriAttnMwDirectDb()) {
    target = 1;
  }
  return std::clamp(std::min(target, max_slabs), 1, std::max(1, nbg));
}

int TriAttnMwMinNEff() {
  const int def_min_n = M8TriAttnMwV2Enabled() ? 160 : 320;
  return ParseIntEnvClamp("METALJAX_TRIATTN_MW_MIN_N", def_min_n, 0, 1 << 20);
}

int TriAttnMwMinB() {
  return ParseIntEnvClamp("METALJAX_TRIATTN_MW_MIN_B", 16, 0, 1 << 20);
}

bool MwDbSlabFits(int T, int H, int N, int N_pad) {
  const long one_slab_bytes = long(T) * long(H) * long(N) * long(N_pad) * 4L;
  return one_slab_bytes > 0 && one_slab_bytes <= kMaxMwDbSlabBytes;
}

int ResolveMwDbSlabs(int nbg, int T, int H, int N, int N_pad) {
  const long one_slab_bytes = long(T) * long(H) * long(N) * long(N_pad) * 4L;
  if (one_slab_bytes <= 0 || one_slab_bytes > kMaxMwDbSlabBytes) {
    return 0;
  }
  const int max_slabs = static_cast<int>(kMaxMwDbSlabBytes / one_slab_bytes);
  // M5 Max (40 cores) S-sweep optimum: ~6 bg/slab (N=480->20, 640->27, 800->32),
  // cutting dQ+db at N=800 by ~16.7% vs S=8 while staying <= 384 MiB transient.
  int slabs = std::clamp((nbg + 5) / 6, 1, 32);
  if (int s = ParseSlabOverride(LowerEnv("METALJAX_TRIATTN_MW_SLABS"), nbg)) {
    slabs = std::max(1, s);
  }
  slabs = std::min(slabs, max_slabs);
  return std::clamp(slabs, 1, std::max(1, nbg));
}

bool TriAttnMwUseForShape(int T, int B, int N, int H, int D,
                          const mx::array& mask, const mx::array& bias,
                          bool bwd, long total_rows) {
  if (!TriAttnMWEnabled()) return false;
  if (D != 16 && D != 32) return false;
  if (N < TriAttnMwMinNEff() || B < TriAttnMwMinB()) return false;
  if (mask.size() < 8 || bias.size() < 8) return false;
  if (bwd) {
    if (total_rows < 8) return false;
    if (!MwDbSlabFits(T, H, N, (N + 3) & ~3)) return false;
  }
  return true;
}

std::string MakeMwFwdLibrarySource(int D, int mode, bool use32) {
  // mode: 0=QKV, 1=QKVG, 2=KvOnly
  const bool d32 = (D == 32);
  const bool eff32 = use32 && d32;
  const bool has_scale = (mode == 2);
  std::ostringstream ss;
  ss << "using bfloat16_t = bfloat;\n"
     << kNaxHeader << "\n"
     << R"MSL(
constant float kMwLn2  = 0.6931471805599453f;
constant int   kMwShift = 48;
constant uint  kMwRnLo  = uint(127 - 48 - 20) << 23;
constant uint  kMwRnW   = 40u << 23;

struct MwFwdParams {
  int T;
  int B;
  int N;
  int H;
  int C;
  float scale;
  int save_lse;
  int use_spec;
  int mask_t_one;
  int mask_b_one;
  int bias_t_one;
  int gb_t_one;
  int mask_aligned4;
  int bias_aligned4;
  int normed_aligned4;
  int wq_aligned4;
  int wg_aligned4;
  int gb_aligned4;
  int kv_aligned4;
};

inline void mw_load_frag_rc(thread frag_bf16& dst, const device bf16* src,
                            int row_off, int col_off, int max_rows, int max_cols,
                            int ld, short2 sc) {
  int r0 = row_off + sc.y, r1 = r0 + 8;
  for (short j = 0; j < 4; ++j) {
    int c = col_off + sc.x + j;
    dst[j] = (r0 < max_rows && c < max_cols) ? src[long(r0) * ld + c] : bf16(0.0f);
    dst[4 + j] = (r1 < max_rows && c < max_cols) ? src[long(r1) * ld + c] : bf16(0.0f);
  }
}

inline float mw_row_tile_max(const thread frag_f32& f0, const thread frag_f32& f1, short i) {
  float v0 = max(max(f0[i * 4 + 0], f0[i * 4 + 1]), max(f0[i * 4 + 2], f0[i * 4 + 3]));
  float v1 = max(max(f1[i * 4 + 0], f1[i * 4 + 1]), max(f1[i * 4 + 2], f1[i * 4 + 3]));
  float v = max(v0, v1);
  v = max(v, simd_shuffle_xor(v, ushort(1)));
  v = max(v, simd_shuffle_xor(v, ushort(8)));
  return v;
}

inline float mw_sigmoid_precise(float x) {
  float e = precise::exp(-fabs(x));
  return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}

template <bool trans_b>
inline void mw_nax_mma_32x32x16(
    thread frag_f32& ca0, thread frag_f32& ca1,
    thread frag_f32& cb0, thread frag_f32& cb1,
    const thread frag_bf16& aa, const thread frag_bf16& ab,
    const thread frag_bf16& b0, const thread frag_bf16& b1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      32, 32, 16, false, trans_b, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<bf16, bf16, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<bf16, bf16, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
  for (short i = 0; i < 8; ++i) { ct_a[i] = aa[i]; ct_a[8 + i] = ab[i]; }
  for (short i = 0; i < 8; ++i) { ct_b[i] = b0[i]; ct_b[8 + i] = b1[i]; }
  for (short i = 0; i < 8; ++i) {
    ct_c[i] = ca0[i]; ct_c[8 + i] = ca1[i];
    ct_c[16 + i] = cb0[i]; ct_c[24 + i] = cb1[i];
  }
  op.run(ct_a, ct_b, ct_c);
  for (short i = 0; i < 8; ++i) {
    ca0[i] = ct_c[i]; ca1[i] = ct_c[8 + i];
    cb0[i] = ct_c[16 + i]; cb1[i] = ct_c[24 + i];
  }
}

inline void mw_store_frag_masked(const thread frag_f32& src, device bf16* dst,
                                 int row_off, int col_off, int ld, short2 sc,
                                 uint mask16) {
  if ((mask16 >> sc.y) & 1u) {
    *(device bf16x4*)(dst + long(row_off + sc.y) * ld + col_off + sc.x) =
        bf16x4(bf16(src[0]), bf16(src[1]), bf16(src[2]), bf16(src[3]));
  }
  if ((mask16 >> (sc.y + 8)) & 1u) {
    *(device bf16x4*)(dst + long(row_off + sc.y + 8) * ld + col_off + sc.x) =
        bf16x4(bf16(src[4]), bf16(src[5]), bf16(src[6]), bf16(src[7]));
  }
}

)MSL";
  // Emit clean split kernels:
  //   1. mw_fwd_reset: clears indirect dispatch args {1, 1, 0}
  //   2. mw_tri_fwd_spec: zero-fallback-bloat speculative loop (matches sweep_fwd2 58.5 TF/s);
  //      enqueues rare failed tiles into retry_list via atomic counter in retry_args[2].
  //   3. mw_fwd_exact_tile: shared exact online-softmax helper used by:
  //      - mw_tri_fwd_exact (odd/unaligned N or METALJAX_TRIATTN_MW_SPEC=0)
  //      - mw_tri_fwd_retry (indirect-dispatched, 0 TGs executed when retry_args[2]==0)
  auto emit_buf_args = [&](int m, bool with_retry, bool is_retry_list) {
    if (m == 0) {
      ss << "    const device bf16* Q [[buffer(0)]],\n"
         << "    const device bf16* K [[buffer(1)]],\n"
         << "    const device bf16* V [[buffer(2)]],\n"
         << "    const device bf16* mask [[buffer(3)]],\n"
         << "    const device bf16* bias [[buffer(4)]],\n"
         << "    device bf16* Y [[buffer(5)]],\n"
         << "    device float* L [[buffer(6)]],\n"
         << "    constant MwFwdParams& p [[buffer(7)]],\n";
      if (with_retry) {
        ss << "    device atomic_uint* retry_args [[buffer(8)]],\n"
           << "    device uint4* retry_list [[buffer(9)]],\n";
      } else if (is_retry_list) {
        ss << "    const device uint4* retry_list [[buffer(8)]],\n";
      }
    } else if (m == 1) {
      ss << "    const device bf16* QKVG [[buffer(0)]],\n"
         << "    const device bf16* gb [[buffer(1)]],\n"
         << "    const device bf16* mask [[buffer(2)]],\n"
         << "    const device bf16* bias [[buffer(3)]],\n"
         << "    device bf16* Y [[buffer(4)]],\n"
         << "    device float* L [[buffer(5)]],\n"
         << "    constant MwFwdParams& p [[buffer(6)]],\n";
      if (with_retry) {
        ss << "    device atomic_uint* retry_args [[buffer(7)]],\n"
           << "    device uint4* retry_list [[buffer(8)]],\n";
      } else if (is_retry_list) {
        ss << "    const device uint4* retry_list [[buffer(7)]],\n";
      }
    } else {
      ss << "    const device bf16* normed [[buffer(0)]],\n"
         << "    const device bf16* kv [[buffer(1)]],\n"
         << "    const device bf16* w_q [[buffer(2)]],\n"
         << "    const device bf16* w_g [[buffer(3)]],\n"
         << "    const device bf16* gb [[buffer(4)]],\n"
         << "    const device bf16* mask [[buffer(5)]],\n"
         << "    const device bf16* bias [[buffer(6)]],\n"
         << "    device bf16* Y [[buffer(7)]],\n"
         << "    device float* L [[buffer(8)]],\n"
         << "    constant MwFwdParams& p [[buffer(9)]],\n";
      if (with_retry) {
        ss << "    device atomic_uint* retry_args [[buffer(10)]],\n"
           << "    device uint4* retry_list [[buffer(11)]],\n";
      } else if (is_retry_list) {
        ss << "    const device uint4* retry_list [[buffer(10)]],\n";
      }
    }
  };
  auto emit_ptrs = [&](int m) {
    ss << "  const int B = p.B, N = p.N, H = p.H;\n"
       << "  const int hd = H * " << D << ";\n"
       << "  const int tb = t * B + b;\n"
       << "  const int q1 = q0 + 16;\n"
       << "  const bool has_q1 = (q1 < N);\n"
       << "  const bool q_full = (q0 + 32 <= N);\n"
       << "  const short2 sc = nax_coord(lane);\n"
       << "  const long bh_hd = long(tb) * long(N) * long(hd) + long(h) * " << D << ";\n";
    if (m == 0) {
      ss << "  const int ld = hd;\n"
         << "  const device bf16* Qp = Q + bh_hd, *Kp = K + bh_hd, *Vp = V + bh_hd;\n";
    } else if (m == 1) {
      ss << "  const int ld = 4 * hd;\n"
         << "  const long base = long(tb) * long(N) * long(ld) + long(h) * " << D << ";\n"
         << "  const device bf16* Qp = QKVG + base, *Kp = Qp + hd, *Vp = Qp + 2 * hd;\n"
         << "  const device bf16* Gp = Qp + 3 * hd;\n"
         << "  const long gt = p.gb_t_one ? 0 : long(t);\n"
         << "  const device bf16* gbp = gb + (gt * long(H) + long(h)) * " << D << ";\n";
    } else {
      ss << "  const int C = p.C;\n"
         << "  const int ld = 2 * hd;\n"
         << "  const device bf16* Xp = normed + long(tb) * long(N) * long(C);\n"
         << "  const long base = long(tb) * long(N) * long(ld) + long(h) * " << D << ";\n"
         << "  const device bf16* Kp = kv + base, *Vp = kv + base + hd;\n"
         << "  const device bf16* Wqp = w_q + long(h) * " << D << ";\n"
         << "  const device bf16* Wgp = w_g + long(h) * " << D << ";\n"
         << "  const long gt = p.gb_t_one ? 0 : long(t);\n"
         << "  const device bf16* gbp = gb + (gt * long(H) + long(h)) * " << D << ";\n";
    }
    ss << "  device bf16* Yp = Y + bh_hd;\n"
       << "  device float* Lp = L + (long(tb) * long(H) + long(h)) * long(N) * 2;\n"
       << "  const int mask_b_dim = p.mask_b_one ? 1 : B;\n"
       << "  const long mt = p.mask_t_one ? 0 : long(t);\n"
       << "  const long mb = p.mask_b_one ? 0 : long(b);\n"
       << "  const device bf16* mp = mask + (mt * long(mask_b_dim) + mb) * long(N);\n"
       << "  const long bt = p.bias_t_one ? 0 : long(t);\n"
       << "  const device bf16* bp = bias + (bt * long(H) + long(h)) * long(N) * long(N);\n"
       << "  const float lo = -1.0e8f, hi = 1.0e8f;\n"
       << (has_scale ? "  const float scale = p.scale;\n" : "");
  };
  auto emit_q_load = [&](int m, bool always_full) {
    ss << "  frag_bf16 qfa0, qfb0" << (d32 ? ", qfa1, qfb1" : "") << ";\n";
    if (m == 2) {
      ss << "  {\n"
         << "    const bool fast_q_x = (p.normed_aligned4 != 0);\n"
         << "    const bool fast_wq = (p.wq_aligned4 != 0);\n"
         << "    frag_f32 qaf0 = frag_f32(0.0f), qbf0 = frag_f32(0.0f)"
         << (d32 ? ", qaf1 = frag_f32(0.0f), qbf1 = frag_f32(0.0f)" : "") << ";\n";
      if (d32) {
        ss << "    if (q_full && fast_q_x && fast_wq && ((C & 15) == 0)) {\n"
           << "      #pragma unroll 4\n"
           << "      for (int c0 = 0; c0 < C; c0 += 16) {\n"
           << "        frag_bf16 xa, xb, w0, w1;\n"
           << "        load_frag_vec(xa, Xp, q0, c0, C, sc); load_frag_vec(xb, Xp, q1, c0, C, sc);\n"
           << "        load_frag_vec(w0, Wqp, c0, 0, hd, sc); load_frag_vec(w1, Wqp, c0, 16, hd, sc);\n"
           << "        nax_mma_16x32x16<false>(qaf0, qaf1, xa, w0, w1);\n"
           << "        nax_mma_16x32x16<false>(qbf0, qbf1, xb, w0, w1);\n"
           << "      }\n"
           << "    } else {\n"
           << "      for (int c0 = 0; c0 < C; c0 += 16) {\n"
           << "        const bool c_full = (c0 + 16 <= C);\n"
           << "        frag_bf16 xa, xb, w0, w1;\n"
           << "        if (c_full && fast_q_x) {\n"
           << "          if (q_full) { load_frag_vec(xa, Xp, q0, c0, C, sc); load_frag_vec(xb, Xp, q1, c0, C, sc); }\n"
           << "          else { load_frag_rows(xa, Xp, q0, c0, N, C, sc); load_frag_rows(xb, Xp, q1, c0, N, C, sc); }\n"
           << "        } else {\n"
           << "          mw_load_frag_rc(xa, Xp, q0, c0, N, C, C, sc); mw_load_frag_rc(xb, Xp, q1, c0, N, C, C, sc);\n"
           << "        }\n"
           << "        if (c_full && fast_wq) { load_frag_vec(w0, Wqp, c0, 0, hd, sc); load_frag_vec(w1, Wqp, c0, 16, hd, sc); }\n"
           << "        else { mw_load_frag_rc(w0, Wqp, c0, 0, C, 32, hd, sc); mw_load_frag_rc(w1, Wqp, c0, 16, C, 32, hd, sc); }\n"
           << "        nax_mma_16x32x16<false>(qaf0, qaf1, xa, w0, w1);\n"
           << "        if (has_q1) nax_mma_16x32x16<false>(qbf0, qbf1, xb, w0, w1);\n"
           << "      }\n"
           << "    }\n";
      } else {
        ss << "    for (int c0 = 0; c0 < C; c0 += 32) {\n"
           << "      const bool c_full = (c0 + 32 <= C);\n"
           << "      frag_bf16 xa0, xa1, xb0, xb1, w0, w1;\n"
           << "      if (c_full && fast_q_x) {\n"
           << "        if (q_full) {\n"
           << "          load_frag_vec(xa0, Xp, q0, c0, C, sc); load_frag_vec(xa1, Xp, q0, c0 + 16, C, sc);\n"
           << "          load_frag_vec(xb0, Xp, q1, c0, C, sc); load_frag_vec(xb1, Xp, q1, c0 + 16, C, sc);\n"
           << "        } else {\n"
           << "          load_frag_rows(xa0, Xp, q0, c0, N, C, sc); load_frag_rows(xa1, Xp, q0, c0 + 16, N, C, sc);\n"
           << "          load_frag_rows(xb0, Xp, q1, c0, N, C, sc); load_frag_rows(xb1, Xp, q1, c0 + 16, N, C, sc);\n"
           << "        }\n"
           << "      } else {\n"
           << "        mw_load_frag_rc(xa0, Xp, q0, c0, N, C, C, sc); mw_load_frag_rc(xa1, Xp, q0, c0 + 16, N, C, C, sc);\n"
           << "        mw_load_frag_rc(xb0, Xp, q1, c0, N, C, C, sc); mw_load_frag_rc(xb1, Xp, q1, c0 + 16, N, C, C, sc);\n"
           << "      }\n"
           << "      if (c_full && fast_wq) { load_frag_vec(w0, Wqp, c0, 0, hd, sc); load_frag_vec(w1, Wqp, c0 + 16, 0, hd, sc); }\n"
           << "      else { mw_load_frag_rc(w0, Wqp, c0, 0, C, 16, hd, sc); mw_load_frag_rc(w1, Wqp, c0 + 16, 0, C, 16, hd, sc); }\n"
           << "      nax_mma_16x16x32<false>(qaf0, xa0, xa1, w0, w1);\n"
           << "      if (has_q1) nax_mma_16x16x32<false>(qbf0, xb0, xb1, w0, w1);\n"
           << "    }\n";
      }
      ss << "    for (short i = 0; i < 8; ++i) {\n"
         << "      qfa0[i] = bf16(qaf0[i]); qfb0[i] = bf16(qbf0[i]);\n"
         << (d32 ? "      qfa1[i] = bf16(qaf1[i]); qfb1[i] = bf16(qbf1[i]);\n" : "")
         << "    }\n"
         << "  }\n";
    } else if (always_full) {
      ss << "  load_frag_vec(qfa0, Qp, q0, 0, ld, sc); load_frag_vec(qfb0, Qp, q1, 0, ld, sc);\n"
         << (d32 ? "  load_frag_vec(qfa1, Qp, q0, 16, ld, sc); load_frag_vec(qfb1, Qp, q1, 16, ld, sc);\n" : "");
    } else {
      ss << "  if (q_full) {\n"
         << "    load_frag_vec(qfa0, Qp, q0, 0, ld, sc); load_frag_vec(qfb0, Qp, q1, 0, ld, sc);\n"
         << (d32 ? "    load_frag_vec(qfa1, Qp, q0, 16, ld, sc); load_frag_vec(qfb1, Qp, q1, 16, ld, sc);\n" : "")
         << "  } else {\n"
         << "    load_frag_rows(qfa0, Qp, q0, 0, N, ld, sc); load_frag_rows(qfb0, Qp, q1, 0, N, ld, sc);\n"
         << (d32 ? "    load_frag_rows(qfa1, Qp, q0, 16, N, ld, sc); load_frag_rows(qfb1, Qp, q1, 16, N, ld, sc);\n" : "")
         << "  }\n";
    }
  };
  auto emit_gate_store = [&](int m, bool always_full, bool masked = false) {
    if (m == 1) {
      ss << "  {\n"
         << "    frag_bf16 ga0, gb0" << (d32 ? ", ga1, gb1" : "") << ";\n";
      if (always_full) {
        ss << "    load_frag_vec(ga0, Gp, q0, 0, ld, sc); load_frag_vec(gb0, Gp, q1, 0, ld, sc);\n"
           << (d32 ? "    load_frag_vec(ga1, Gp, q0, 16, ld, sc); load_frag_vec(gb1, Gp, q1, 16, ld, sc);\n" : "");
      } else {
        ss << "    if (q_full) {\n"
           << "      load_frag_vec(ga0, Gp, q0, 0, ld, sc); load_frag_vec(gb0, Gp, q1, 0, ld, sc);\n"
           << (d32 ? "      load_frag_vec(ga1, Gp, q0, 16, ld, sc); load_frag_vec(gb1, Gp, q1, 16, ld, sc);\n" : "")
           << "    } else {\n"
           << "      load_frag_rows(ga0, Gp, q0, 0, N, ld, sc); load_frag_rows(gb0, Gp, q1, 0, N, ld, sc);\n"
           << (d32 ? "      load_frag_rows(ga1, Gp, q0, 16, N, ld, sc); load_frag_rows(gb1, Gp, q1, 16, N, ld, sc);\n" : "")
           << "    }\n";
      }
      ss << "    bf16x4 gbb0 = *(const device bf16x4*)(gbp + sc.x);\n"
         << (d32 ? "    bf16x4 gbb1 = *(const device bf16x4*)(gbp + 16 + sc.x);\n" : "")
         << "    for (short i = 0; i < 2; ++i) {\n"
         << "      for (short j = 0; j < 4; ++j) {\n"
         << "        short idx = i * 4 + j;\n"
         << "        ofa0[idx] *= mw_sigmoid_precise(float(ga0[idx]) + float(gbb0[j]));\n"
         << "        ofb0[idx] *= mw_sigmoid_precise(float(gb0[idx]) + float(gbb0[j]));\n"
         << (d32 ? "        ofa1[idx] *= mw_sigmoid_precise(float(ga1[idx]) + float(gbb1[j]));\n"
                   "        ofb1[idx] *= mw_sigmoid_precise(float(gb1[idx]) + float(gbb1[j]));\n" : "")
         << "      }\n"
         << "    }\n"
         << "  }\n";
    } else if (m == 2) {
      ss << "  {\n"
         << "    const bool fast_g_x = (p.normed_aligned4 != 0);\n"
         << "    const bool fast_wg = (p.wg_aligned4 != 0);\n"
         << "    frag_f32 gaf0 = frag_f32(0.0f), gbf0 = frag_f32(0.0f)"
         << (d32 ? ", gaf1 = frag_f32(0.0f), gbf1 = frag_f32(0.0f)" : "") << ";\n";
      if (d32) {
        ss << "    if (q_full && fast_g_x && fast_wg && ((C & 15) == 0)) {\n"
           << "      #pragma unroll 4\n"
           << "      for (int c0 = 0; c0 < C; c0 += 16) {\n"
           << "        frag_bf16 xa, xb, w0, w1;\n"
           << "        load_frag_vec(xa, Xp, q0, c0, C, sc); load_frag_vec(xb, Xp, q1, c0, C, sc);\n"
           << "        load_frag_vec(w0, Wgp, c0, 0, hd, sc); load_frag_vec(w1, Wgp, c0, 16, hd, sc);\n"
           << "        nax_mma_16x32x16<false>(gaf0, gaf1, xa, w0, w1);\n"
           << "        nax_mma_16x32x16<false>(gbf0, gbf1, xb, w0, w1);\n"
           << "      }\n"
           << "    } else {\n"
           << "      for (int c0 = 0; c0 < C; c0 += 16) {\n"
           << "        const bool c_full = (c0 + 16 <= C);\n"
           << "        frag_bf16 xa, xb, w0, w1;\n"
           << "        if (c_full && fast_g_x) {\n"
           << "          if (q_full) { load_frag_vec(xa, Xp, q0, c0, C, sc); load_frag_vec(xb, Xp, q1, c0, C, sc); }\n"
           << "          else { load_frag_rows(xa, Xp, q0, c0, N, C, sc); load_frag_rows(xb, Xp, q1, c0, N, C, sc); }\n"
           << "        } else {\n"
           << "          mw_load_frag_rc(xa, Xp, q0, c0, N, C, C, sc); mw_load_frag_rc(xb, Xp, q1, c0, N, C, C, sc);\n"
           << "        }\n"
           << "        if (c_full && fast_wg) { load_frag_vec(w0, Wgp, c0, 0, hd, sc); load_frag_vec(w1, Wgp, c0, 16, hd, sc); }\n"
           << "        else { mw_load_frag_rc(w0, Wgp, c0, 0, C, 32, hd, sc); mw_load_frag_rc(w1, Wgp, c0, 16, C, 32, hd, sc); }\n"
           << "        nax_mma_16x32x16<false>(gaf0, gaf1, xa, w0, w1);\n"
           << "        if (has_q1) nax_mma_16x32x16<false>(gbf0, gbf1, xb, w0, w1);\n"
           << "      }\n"
           << "    }\n";
      } else {
        ss << "    for (int c0 = 0; c0 < C; c0 += 32) {\n"
           << "      const bool c_full = (c0 + 32 <= C);\n"
           << "      frag_bf16 xa0, xa1, xb0, xb1, w0, w1;\n"
           << "      if (c_full && fast_g_x) {\n"
           << "        if (q_full) {\n"
           << "          load_frag_vec(xa0, Xp, q0, c0, C, sc); load_frag_vec(xa1, Xp, q0, c0 + 16, C, sc);\n"
           << "          load_frag_vec(xb0, Xp, q1, c0, C, sc); load_frag_vec(xb1, Xp, q1, c0 + 16, C, sc);\n"
           << "        } else {\n"
           << "          load_frag_rows(xa0, Xp, q0, c0, N, C, sc); load_frag_rows(xa1, Xp, q0, c0 + 16, N, C, sc);\n"
           << "          load_frag_rows(xb0, Xp, q1, c0, N, C, sc); load_frag_rows(xb1, Xp, q1, c0 + 16, N, C, sc);\n"
           << "        }\n"
           << "      } else {\n"
           << "        mw_load_frag_rc(xa0, Xp, q0, c0, N, C, C, sc); mw_load_frag_rc(xa1, Xp, q0, c0 + 16, N, C, C, sc);\n"
           << "        mw_load_frag_rc(xb0, Xp, q1, c0, N, C, C, sc); mw_load_frag_rc(xb1, Xp, q1, c0 + 16, N, C, C, sc);\n"
           << "      }\n"
           << "      if (c_full && fast_wg) { load_frag_vec(w0, Wgp, c0, 0, hd, sc); load_frag_vec(w1, Wgp, c0 + 16, 0, hd, sc); }\n"
           << "      else { mw_load_frag_rc(w0, Wgp, c0, 0, C, 16, hd, sc); mw_load_frag_rc(w1, Wgp, c0 + 16, 0, C, 16, hd, sc); }\n"
           << "      nax_mma_16x16x32<false>(gaf0, xa0, xa1, w0, w1);\n"
           << "      if (has_q1) nax_mma_16x16x32<false>(gbf0, xb0, xb1, w0, w1);\n"
           << "    }\n";
      }
      ss << "    bf16x4 gbb0 = *(const device bf16x4*)(gbp + sc.x);\n"
         << (d32 ? "    bf16x4 gbb1 = *(const device bf16x4*)(gbp + 16 + sc.x);\n" : "")
         << "    for (short i = 0; i < 2; ++i) {\n"
         << "      for (short j = 0; j < 4; ++j) {\n"
         << "        short idx = i * 4 + j;\n"
         << "        ofa0[idx] *= mw_sigmoid_precise(float(bf16(gaf0[idx])) + float(gbb0[j]));\n"
         << "        ofb0[idx] *= mw_sigmoid_precise(float(bf16(gbf0[idx])) + float(gbb0[j]));\n"
         << (d32 ? "        ofa1[idx] *= mw_sigmoid_precise(float(bf16(gaf1[idx])) + float(gbb1[j]));\n"
                   "        ofb1[idx] *= mw_sigmoid_precise(float(bf16(gbf1[idx])) + float(gbb1[j]));\n" : "")
         << "      }\n"
         << "    }\n"
         << "  }\n";
    }
    if (masked) {
      ss << "  mw_store_frag_masked(ofa0, Yp, q0, 0, hd, sc, all_lo_mask & 0xffffu);\n"
         << (d32 ? "  mw_store_frag_masked(ofa1, Yp, q0, 16, hd, sc, all_lo_mask & 0xffffu);\n" : "")
         << "  mw_store_frag_masked(ofb0, Yp, q1, 0, hd, sc, all_lo_mask >> 16);\n"
         << (d32 ? "  mw_store_frag_masked(ofb1, Yp, q1, 16, hd, sc, all_lo_mask >> 16);\n" : "");
    } else {
      ss << "  store_frag_rows(ofa0, Yp, q0, 0, N, hd, sc);\n"
         << (d32 ? "  store_frag_rows(ofa1, Yp, q0, 16, N, hd, sc);\n" : "")
         << "  if (has_q1) {\n"
         << "    store_frag_rows(ofb0, Yp, q1, 0, N, hd, sc);\n"
         << (d32 ? "    store_frag_rows(ofb1, Yp, q1, 16, N, hd, sc);\n" : "")
         << "  }\n";
    }
  };

  // 1. mw_fwd_reset
  ss << "kernel void mw_fwd_reset(device uint* retry_args [[buffer(0)]]) {\n"
     << "  retry_args[0] = 1u; retry_args[1] = 1u; retry_args[2] = 0u; retry_args[3] = 0u;\n"
     << "}\n\n";

  // 2. mw_tri_fwd_spec: ultra-lean, ZERO fallback loop inside kernel!
  ss << "kernel void mw_tri_fwd_spec(\n";
  emit_buf_args(mode, /*with_retry=*/true, /*is_retry_list=*/false);
  ss << "    uint3 tgpig [[threadgroup_position_in_grid]],\n"
     << "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
     << "    ushort lane [[thread_index_in_simdgroup]]) {\n"
     << "  const int nblocks = (p.N + 127) >> 7;\n"
     << "  const int b = int(tgpig.x), h = int(tgpig.y), tq = int(tgpig.z);\n"
     << "  const int t = tq / nblocks;\n"
     << "  const int q_blk = tq - t * nblocks;\n"
     << "  const int q0 = (q_blk * 4 + int(sg)) * 32;\n"
     << "  if (q0 >= p.N) return;\n";
  emit_ptrs(mode);
  emit_q_load(mode, /*always_full=*/true);
  ss << "  frag_f32 ofa0 = frag_f32(0.0f), ofb0 = frag_f32(0.0f)"
     << (d32 ? ", ofa1 = frag_f32(0.0f), ofb1 = frag_f32(0.0f)" : "") << ";\n"
     << "  float row_ma[2] = {0.0f, 0.0f}, row_la[2] = {0.0f, 0.0f};\n"
     << "  float row_mb[2] = {0.0f, 0.0f}, row_lb[2] = {0.0f, 0.0f};\n"
     << "  uint seeded = 0u, all_lo = 15u;\n"
     << "  const auto brow_a0 = bp + long(q0 + sc.y) * N, brow_a1 = bp + long(q0 + sc.y + 8) * N;\n"
     << "  const auto brow_b0 = bp + long(q1 + sc.y) * N, brow_b1 = bp + long(q1 + sc.y + 8) * N;\n"
     << "  for (int k0 = 0; k0 < N; k0 += 32) {\n"
     << "    frag_bf16 k00, k10" << (d32 ? ", k01, k11" : "") << ";\n"
     << "    load_frag_vec(k00, Kp, k0, 0, ld, sc); load_frag_vec(k10, Kp, k0 + 16, 0, ld, sc);\n"
     << (d32 ? "    load_frag_vec(k01, Kp, k0, 16, ld, sc); load_frag_vec(k11, Kp, k0 + 16, 16, ld, sc);\n" : "")
     << "    frag_f32 sa0 = frag_f32(0.0f), sa1 = frag_f32(0.0f), sb0 = frag_f32(0.0f), sb1 = frag_f32(0.0f);\n";
  if (eff32) {
    ss << "    mw_nax_mma_32x32x16<true>(sa0, sa1, sb0, sb1, qfa0, qfb0, k00, k10);\n"
       << "    mw_nax_mma_32x32x16<true>(sa0, sa1, sb0, sb1, qfa1, qfb1, k01, k11);\n";
  } else {
    ss << "    nax_mma_16x32x16<true>(sa0, sa1, qfa0, k00, k10);\n"
       << (d32 ? "    nax_mma_16x32x16<true>(sa0, sa1, qfa1, k01, k11);\n" : "")
       << "    nax_mma_16x32x16<true>(sb0, sb1, qfb0, k00, k10);\n"
       << (d32 ? "    nax_mma_16x32x16<true>(sb0, sb1, qfb1, k01, k11);\n" : "");
  }
  ss << "    frag_bf16 v00, v10" << (d32 ? ", v01, v11" : "") << ";\n"
     << "    load_frag_vec(v00, Vp, k0, 0, ld, sc); load_frag_vec(v10, Vp, k0 + 16, 0, ld, sc);\n"
     << (d32 ? "    load_frag_vec(v01, Vp, k0, 16, ld, sc); load_frag_vec(v11, Vp, k0 + 16, 16, ld, sc);\n" : "")
     << "    const int c0b = k0 + sc.x, c1b = c0b + 16;\n"
     << "    const bf16x4 m0v = *(const device bf16x4*)(mp + c0b), m1v = *(const device bf16x4*)(mp + c1b);\n"
     << "    const bf16x4 ba00 = *(const device bf16x4*)(brow_a0 + c0b), ba10 = *(const device bf16x4*)(brow_a1 + c0b);\n"
     << "    const bf16x4 ba01 = *(const device bf16x4*)(brow_a0 + c1b), ba11 = *(const device bf16x4*)(brow_a1 + c1b);\n"
     << "    for (short j = 0; j < 4; ++j) {\n"
     << "      float m0 = float(m0v[j]), m1 = float(m1v[j]);\n";
  if (has_scale) {
    ss << "      sa0[j]   = clamp(fma(sa0[j],   scale, m0 + float(ba00[j])), lo, hi);\n"
       << "      sa0[4+j] = clamp(fma(sa0[4+j], scale, m0 + float(ba10[j])), lo, hi);\n"
       << "      sa1[j]   = clamp(fma(sa1[j],   scale, m1 + float(ba01[j])), lo, hi);\n"
       << "      sa1[4+j] = clamp(fma(sa1[4+j], scale, m1 + float(ba11[j])), lo, hi);\n";
  } else {
    ss << "      sa0[j]   = clamp(sa0[j]   + m0 + float(ba00[j]), lo, hi);\n"
       << "      sa0[4+j] = clamp(sa0[4+j] + m0 + float(ba10[j]), lo, hi);\n"
       << "      sa1[j]   = clamp(sa1[j]   + m1 + float(ba01[j]), lo, hi);\n"
       << "      sa1[4+j] = clamp(sa1[4+j] + m1 + float(ba11[j]), lo, hi);\n";
  }
  ss << "    }\n"
     << "    if (seeded != 15u) {\n"
     << "      for (short i = 0; i < 2; ++i) {\n"
     << "        if (!(seeded & (1u << i))) { float mx = mw_row_tile_max(sa0, sa1, i); if (mx > -1e7f && mx < 1e6f) { row_ma[i] = ceil(mx * kLog2E) + float(kMwShift); seeded |= (1u << i); } else if (mx != lo) { all_lo &= ~(1u << i); } }\n"
     << "      }\n"
     << "    }\n"
     << "    frag_bf16 pba0, pba1;\n"
     << "    for (short i = 0; i < 2; ++i) {\n"
     << "      float mia = row_ma[i], lsa = 0.0f;\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        float e0 = precise::exp2(fma(sa0[i*4+j], kLog2E, -mia)), e1 = precise::exp2(fma(sa1[i*4+j], kLog2E, -mia));\n"
     << "        lsa += e0 + e1; pba0[i*4+j] = bf16(e0); pba1[i*4+j] = bf16(e1);\n"
     << "      }\n"
     << "      lsa += simd_shuffle_xor(lsa, ushort(1)); lsa += simd_shuffle_xor(lsa, ushort(8)); row_la[i] += lsa;\n"
     << "    }\n"
     << "    const bf16x4 bb00 = *(const device bf16x4*)(brow_b0 + c0b), bb10 = *(const device bf16x4*)(brow_b1 + c0b);\n"
     << "    const bf16x4 bb01 = *(const device bf16x4*)(brow_b0 + c1b), bb11 = *(const device bf16x4*)(brow_b1 + c1b);\n"
     << "    for (short j = 0; j < 4; ++j) {\n"
     << "      float m0 = float(m0v[j]), m1 = float(m1v[j]);\n";
  if (has_scale) {
    ss << "      sb0[j]   = clamp(fma(sb0[j],   scale, m0 + float(bb00[j])), lo, hi);\n"
       << "      sb0[4+j] = clamp(fma(sb0[4+j], scale, m0 + float(bb10[j])), lo, hi);\n"
       << "      sb1[j]   = clamp(fma(sb1[j],   scale, m1 + float(bb01[j])), lo, hi);\n"
       << "      sb1[4+j] = clamp(fma(sb1[4+j], scale, m1 + float(bb11[j])), lo, hi);\n";
  } else {
    ss << "      sb0[j]   = clamp(sb0[j]   + m0 + float(bb00[j]), lo, hi);\n"
       << "      sb0[4+j] = clamp(sb0[4+j] + m0 + float(bb10[j]), lo, hi);\n"
       << "      sb1[j]   = clamp(sb1[j]   + m1 + float(bb01[j]), lo, hi);\n"
       << "      sb1[4+j] = clamp(sb1[4+j] + m1 + float(bb11[j]), lo, hi);\n";
  }
  ss << "    }\n"
     << "    if (seeded != 15u) {\n"
     << "      for (short i = 0; i < 2; ++i) {\n"
     << "        if (!(seeded & (1u << (2 + i)))) { float mx = mw_row_tile_max(sb0, sb1, i); if (mx > -1e7f && mx < 1e6f) { row_mb[i] = ceil(mx * kLog2E) + float(kMwShift); seeded |= (1u << (2 + i)); } else if (mx != lo) { all_lo &= ~(1u << (2 + i)); } }\n"
     << "      }\n"
     << "    }\n"
     << "    frag_bf16 pbb0, pbb1;\n"
     << "    for (short i = 0; i < 2; ++i) {\n"
     << "      float mib = row_mb[i], lsb = 0.0f;\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        float f0 = precise::exp2(fma(sb0[i*4+j], kLog2E, -mib)), f1 = precise::exp2(fma(sb1[i*4+j], kLog2E, -mib));\n"
     << "        lsb += f0 + f1; pbb0[i*4+j] = bf16(f0); pbb1[i*4+j] = bf16(f1);\n"
     << "      }\n"
     << "      lsb += simd_shuffle_xor(lsb, ushort(1)); lsb += simd_shuffle_xor(lsb, ushort(8)); row_lb[i] += lsb;\n"
     << "    }\n";
  if (eff32) {
    ss << "    mw_nax_mma_32x32x16<false>(ofa0, ofa1, ofb0, ofb1, pba0, pbb0, v00, v01);\n"
       << "    mw_nax_mma_32x32x16<false>(ofa0, ofa1, ofb0, ofb1, pba1, pbb1, v10, v11);\n";
  } else if (d32) {
    ss << "    nax_mma_16x32x16<false>(ofa0, ofa1, pba0, v00, v01); nax_mma_16x32x16<false>(ofa0, ofa1, pba1, v10, v11);\n"
       << "    nax_mma_16x32x16<false>(ofb0, ofb1, pbb0, v00, v01); nax_mma_16x32x16<false>(ofb0, ofb1, pbb1, v10, v11);\n";
  } else {
    ss << "    nax_mma_16x16x32<false>(ofa0, pba0, pba1, v00, v10);\n"
       << "    nax_mma_16x16x32<false>(ofb0, pbb0, pbb1, v00, v10);\n";
  }
  ss << "    bool rn = false;\n"
     << "    for (short i = 0; i < 2; ++i) {\n"
     << "      rn |= (row_la[i] > 0.0f) && ((as_type<uint>(row_la[i]) - kMwRnLo) > kMwRnW);\n"
     << "      rn |= (row_lb[i] > 0.0f) && ((as_type<uint>(row_lb[i]) - kMwRnLo) > kMwRnW);\n"
     << "    }\n"
     << "    if (simd_any(rn)) {\n"
     << "      for (short i = 0; i < 2; ++i) {\n"
     << "        float la = row_la[i];\n"
     << "        if (la > 0.0f && isfinite(la) && (as_type<uint>(la) - kMwRnLo) > kMwRnW) {\n"
     << "          int sh = clamp(int((as_type<uint>(la) >> 23) & 0xffu) - 127 + kMwShift, -126, 126);\n"
     << "          float c = as_type<float>(uint(127 - sh) << 23);\n"
     << "          row_ma[i] += float(sh); row_la[i] = la * c;\n"
     << "          for (short j = 0; j < 4; ++j) { ofa0[i*4+j] *= c;" << (d32 ? " ofa1[i*4+j] *= c;" : "") << " }\n"
     << "        }\n"
     << "        float lb = row_lb[i];\n"
     << "        if (lb > 0.0f && isfinite(lb) && (as_type<uint>(lb) - kMwRnLo) > kMwRnW) {\n"
     << "          int sh = clamp(int((as_type<uint>(lb) >> 23) & 0xffu) - 127 + kMwShift, -126, 126);\n"
     << "          float c = as_type<float>(uint(127 - sh) << 23);\n"
     << "          row_mb[i] += float(sh); row_lb[i] = lb * c;\n"
     << "          for (short j = 0; j < 4; ++j) { ofb0[i*4+j] *= c;" << (d32 ? " ofb1[i*4+j] *= c;" : "") << " }\n"
     << "        }\n"
     << "      }\n"
     << "    }\n"
     << "  }\n"
     << "  float lchk = (row_la[0] + row_la[1]) + (row_lb[0] + row_lb[1]);\n"
     << "  float ochk = 0.0f;\n"
     << "  for (short i = 0; i < 8; ++i) ochk += (ofa0[i] + ofb0[i])" << (d32 ? " + (ofa1[i] + ofb1[i])" : "") << ";\n"
     << "  const uint unseeded = (~seeded) & 15u;\n"
     << "  bool ok = isfinite(lchk) && isfinite(ochk) && ((unseeded & ~all_lo) == 0u) &&\n"
     << "            ((!(seeded & 1u) && row_la[0] == 0.0f) || (((seeded & 1u) != 0u) && row_la[0] > 1e-30f && row_la[0] < 1e30f && fabs(row_ma[0]) <= 16384.0f)) &&\n"
     << "            ((!(seeded & 2u) && row_la[1] == 0.0f) || (((seeded & 2u) != 0u) && row_la[1] > 1e-30f && row_la[1] < 1e30f && fabs(row_ma[1]) <= 16384.0f)) &&\n"
     << "            ((!(seeded & 4u) && row_lb[0] == 0.0f) || (((seeded & 4u) != 0u) && row_lb[0] > 1e-30f && row_lb[0] < 1e30f && fabs(row_mb[0]) <= 16384.0f)) &&\n"
     << "            ((!(seeded & 8u) && row_lb[1] == 0.0f) || (((seeded & 8u) != 0u) && row_lb[1] > 1e-30f && row_lb[1] < 1e30f && fabs(row_mb[1]) <= 16384.0f));\n"
     << "  if (!simd_all(ok)) {\n"
     << "    if (lane == 0u) {\n"
     << "      uint ri = atomic_fetch_add_explicit(retry_args + 2, 1u, memory_order_relaxed);\n"
     << "      retry_list[ri] = uint4(uint(tb) * uint(H) + uint(h), uint(q0), 0u, 0u);\n"
     << "    }\n"
     << "    return;\n"
     << "  }\n"
     << "  for (short i = 0; i < 2; ++i) {\n"
     << "    bool va = ((seeded & (1u << i)) != 0u) && (row_la[i] > 0.0f);\n"
     << "    float inva = va ? (1.0f / row_la[i]) : 0.0f;\n"
     << "    for (short j = 0; j < 4; ++j) { ofa0[i*4+j] *= inva;" << (d32 ? " ofa1[i*4+j] *= inva;" : "") << " }\n"
     << "    if (sc.x == 0 && (mode_write_lse)) {\n"
     << "      int r = q0 + sc.y + i * 8;\n"
     << "      if (va) {\n"
     << "        float sh = floor(log2(row_la[i]));\n"
     << "        Lp[2 * r] = (row_ma[i] + sh) * kMwLn2;\n"
     << "        Lp[2 * r + 1] = 1.0f / ldexp(row_la[i], -int(sh));\n"
     << "      } else {\n"
     << "        Lp[2 * r] = lo;\n"
     << "        Lp[2 * r + 1] = 1.0f / float(N);\n"
     << "      }\n"
     << "    }\n"
     << "    bool vb = ((seeded & (1u << (2 + i))) != 0u) && (row_lb[i] > 0.0f);\n"
     << "    float invb = vb ? (1.0f / row_lb[i]) : 0.0f;\n"
     << "    for (short j = 0; j < 4; ++j) { ofb0[i*4+j] *= invb;" << (d32 ? " ofb1[i*4+j] *= invb;" : "") << " }\n"
     << "    if (sc.x == 0 && (mode_write_lse)) {\n"
     << "      int r = q1 + sc.y + i * 8;\n"
     << "      if (vb) {\n"
     << "        float sh = floor(log2(row_lb[i]));\n"
     << "        Lp[2 * r] = (row_mb[i] + sh) * kMwLn2;\n"
     << "        Lp[2 * r + 1] = 1.0f / ldexp(row_lb[i], -int(sh));\n"
     << "      } else {\n"
     << "        Lp[2 * r] = lo;\n"
     << "        Lp[2 * r + 1] = 1.0f / float(N);\n"
     << "      }\n"
     << "    }\n"
     << "  }\n";
  emit_gate_store(mode, /*always_full=*/true, /*masked=*/false);
  ss << "  if (simd_any(unseeded != 0u)) {\n"
     << "    uint bit = 0u;\n"
     << "    if (sc.x == 0) {\n"
     << "      if (unseeded & 1u) bit |= (1u << sc.y);\n"
     << "      if (unseeded & 2u) bit |= (1u << (sc.y + 8));\n"
     << "      if (unseeded & 4u) bit |= (1u << (sc.y + 16));\n"
     << "      if (unseeded & 8u) bit |= (1u << (sc.y + 24));\n"
     << "    }\n"
     << "    uint mask32 = simd_sum(bit);\n"
     << "    if (lane == 0u && mask32 != 0u) {\n"
     << "      uint ri = atomic_fetch_add_explicit(retry_args + 2, 1u, memory_order_relaxed);\n"
     << "      retry_list[ri] = uint4(uint(tb) * uint(H) + uint(h), uint(q0), mask32, 0u);\n"
     << "    }\n"
     << "  }\n"
     << "}\n\n"
     << "inline void mw_fwd_allmask_tile(\n";
  emit_buf_args(mode, /*with_retry=*/false, /*is_retry_list=*/false);
  ss << "    int t, int b, int h, int q0, uint all_lo_mask, ushort lane) {\n"
     << "  if (q0 >= p.N) return;\n";
  emit_ptrs(mode);
  ss << "  frag_f32 vm0 = frag_f32(0.0f)" << (d32 ? ", vm1 = frag_f32(0.0f)" : "") << ";\n"
     << "  const frag_bf16 ones = frag_bf16(bf16(1.0f));\n"
     << "  for (int k0 = 0; k0 < N; k0 += 32) {\n"
     << "    frag_bf16 v00, v10" << (d32 ? ", v01, v11" : "") << ";\n"
     << "    load_frag_vec(v00, Vp, k0, 0, ld, sc); load_frag_vec(v10, Vp, k0 + 16, 0, ld, sc);\n"
     << (d32 ? "    load_frag_vec(v01, Vp, k0, 16, ld, sc); load_frag_vec(v11, Vp, k0 + 16, 16, ld, sc);\n"
               "    nax_mma_16x32x16<false>(vm0, vm1, ones, v00, v01);\n"
               "    nax_mma_16x32x16<false>(vm0, vm1, ones, v10, v11);\n"
             : "    nax_mma_16x16x32<false>(vm0, ones, ones, v00, v10);\n")
     << "  }\n"
     << "  const float inv_n = 1.0f / float(N);\n"
     << "  frag_f32 ofa0 = vm0 * inv_n, ofb0 = vm0 * inv_n"
     << (d32 ? ", ofa1 = vm1 * inv_n, ofb1 = vm1 * inv_n" : "") << ";\n";
  emit_gate_store(mode, /*always_full=*/true, /*masked=*/true);
  ss << "}\n\n";

  // 3. Shared exact online-softmax tile helper
  ss << "inline void mw_fwd_exact_tile(\n";
  emit_buf_args(mode, /*with_retry=*/false, /*is_retry_list=*/false);
  ss << "    int t, int b, int h, int q0, ushort lane) {\n"
     << "  if (q0 >= p.N) return;\n";
  emit_ptrs(mode);
  emit_q_load(mode, /*always_full=*/false);
  ss << "  frag_f32 ofa0 = frag_f32(0.0f), ofb0 = frag_f32(0.0f)"
     << (d32 ? ", ofa1 = frag_f32(0.0f), ofb1 = frag_f32(0.0f)" : "") << ";\n"
     << "  float row_ma[2] = {-INFINITY, -INFINITY}, row_la[2] = {0.0f, 0.0f};\n"
     << "  float row_mb[2] = {-INFINITY, -INFINITY}, row_lb[2] = {0.0f, 0.0f};\n"
     << "  const int ra0 = q0 + sc.y, ra1 = ra0 + 8, rb0 = q1 + sc.y, rb1 = rb0 + 8;\n"
     << "  const bool ra0ok = (ra0 < N), ra1ok = (ra1 < N), rb0ok = (rb0 < N), rb1ok = (rb1 < N);\n"
     << "  const auto brow_a0 = bp + long(min(ra0, N - 1)) * N, brow_a1 = bp + long(min(ra1, N - 1)) * N;\n"
     << "  const auto brow_b0 = bp + long(min(rb0, N - 1)) * N, brow_b1 = bp + long(min(rb1, N - 1)) * N;\n"
     << "  const bool fast_mb = (p.mask_aligned4 != 0) && (p.bias_aligned4 != 0);\n"
     << "  for (int k0 = 0; k0 < N; k0 += 32) {\n"
     << "    const bool k_full = (k0 + 32 <= N);\n"
     << "    frag_bf16 k00, k10, v00, v10" << (d32 ? ", k01, k11, v01, v11" : "") << ";\n"
     << "    if (k_full) {\n"
     << "      load_frag_vec(k00, Kp, k0, 0, ld, sc); load_frag_vec(k10, Kp, k0 + 16, 0, ld, sc);\n"
     << "      load_frag_vec(v00, Vp, k0, 0, ld, sc); load_frag_vec(v10, Vp, k0 + 16, 0, ld, sc);\n"
     << (d32 ? "      load_frag_vec(k01, Kp, k0, 16, ld, sc); load_frag_vec(k11, Kp, k0 + 16, 16, ld, sc);\n"
               "      load_frag_vec(v01, Vp, k0, 16, ld, sc); load_frag_vec(v11, Vp, k0 + 16, 16, ld, sc);\n" : "")
     << "    } else {\n"
     << "      load_frag_rows(k00, Kp, k0, 0, N, ld, sc); load_frag_rows(k10, Kp, k0 + 16, 0, N, ld, sc);\n"
     << "      load_frag_rows(v00, Vp, k0, 0, N, ld, sc); load_frag_rows(v10, Vp, k0 + 16, 0, N, ld, sc);\n"
     << (d32 ? "      load_frag_rows(k01, Kp, k0, 16, N, ld, sc); load_frag_rows(k11, Kp, k0 + 16, 16, N, ld, sc);\n"
               "      load_frag_rows(v01, Vp, k0, 16, N, ld, sc); load_frag_rows(v11, Vp, k0 + 16, 16, N, ld, sc);\n" : "")
     << "    }\n"
     << "    frag_f32 sa0 = frag_f32(0.0f), sa1 = frag_f32(0.0f), sb0 = frag_f32(0.0f), sb1 = frag_f32(0.0f);\n"
     << "    nax_mma_16x32x16<true>(sa0, sa1, qfa0, k00, k10);\n"
     << (d32 ? "    nax_mma_16x32x16<true>(sa0, sa1, qfa1, k01, k11);\n" : "")
     << "    if (has_q1) {\n"
     << "      nax_mma_16x32x16<true>(sb0, sb1, qfb0, k00, k10);\n"
     << (d32 ? "      nax_mma_16x32x16<true>(sb0, sb1, qfb1, k01, k11);\n" : "")
     << "    }\n"
     << "    const int c0b = k0 + sc.x, c1b = c0b + 16;\n"
     << "    if (k_full && fast_mb) {\n"
     << "      bf16x4 m0v = *(const device bf16x4*)(mp + c0b), m1v = *(const device bf16x4*)(mp + c1b);\n"
     << "      bf16x4 ba00 = *(const device bf16x4*)(brow_a0 + c0b), ba10 = *(const device bf16x4*)(brow_a1 + c0b);\n"
     << "      bf16x4 ba01 = *(const device bf16x4*)(brow_a0 + c1b), ba11 = *(const device bf16x4*)(brow_a1 + c1b);\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        float m0 = float(m0v[j]), m1 = float(m1v[j]);\n";
  if (has_scale) {
    ss << "        sa0[j]   = ra0ok ? clamp(fma(sa0[j],   scale, m0 + float(ba00[j])), lo, hi) : -INFINITY;\n"
       << "        sa0[4+j] = ra1ok ? clamp(fma(sa0[4+j], scale, m0 + float(ba10[j])), lo, hi) : -INFINITY;\n"
       << "        sa1[j]   = ra0ok ? clamp(fma(sa1[j],   scale, m1 + float(ba01[j])), lo, hi) : -INFINITY;\n"
       << "        sa1[4+j] = ra1ok ? clamp(fma(sa1[4+j], scale, m1 + float(ba11[j])), lo, hi) : -INFINITY;\n";
  } else {
    ss << "        sa0[j]   = ra0ok ? clamp(sa0[j]   + m0 + float(ba00[j]), lo, hi) : -INFINITY;\n"
       << "        sa0[4+j] = ra1ok ? clamp(sa0[4+j] + m0 + float(ba10[j]), lo, hi) : -INFINITY;\n"
       << "        sa1[j]   = ra0ok ? clamp(sa1[j]   + m1 + float(ba01[j]), lo, hi) : -INFINITY;\n"
       << "        sa1[4+j] = ra1ok ? clamp(sa1[4+j] + m1 + float(ba11[j]), lo, hi) : -INFINITY;\n";
  }
  ss << "      }\n"
     << "      if (has_q1) {\n"
     << "        bf16x4 bb00 = *(const device bf16x4*)(brow_b0 + c0b), bb10 = *(const device bf16x4*)(brow_b1 + c0b);\n"
     << "        bf16x4 bb01 = *(const device bf16x4*)(brow_b0 + c1b), bb11 = *(const device bf16x4*)(brow_b1 + c1b);\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          float m0 = float(m0v[j]), m1 = float(m1v[j]);\n";
  if (has_scale) {
    ss << "          sb0[j]   = rb0ok ? clamp(fma(sb0[j],   scale, m0 + float(bb00[j])), lo, hi) : -INFINITY;\n"
       << "          sb0[4+j] = rb1ok ? clamp(fma(sb0[4+j], scale, m0 + float(bb10[j])), lo, hi) : -INFINITY;\n"
       << "          sb1[j]   = rb0ok ? clamp(fma(sb1[j],   scale, m1 + float(bb01[j])), lo, hi) : -INFINITY;\n"
       << "          sb1[4+j] = rb1ok ? clamp(fma(sb1[4+j], scale, m1 + float(bb11[j])), lo, hi) : -INFINITY;\n";
  } else {
    ss << "          sb0[j]   = rb0ok ? clamp(sb0[j]   + m0 + float(bb00[j]), lo, hi) : -INFINITY;\n"
       << "          sb0[4+j] = rb1ok ? clamp(sb0[4+j] + m0 + float(bb10[j]), lo, hi) : -INFINITY;\n"
       << "          sb1[j]   = rb0ok ? clamp(sb1[j]   + m1 + float(bb01[j]), lo, hi) : -INFINITY;\n"
       << "          sb1[4+j] = rb1ok ? clamp(sb1[4+j] + m1 + float(bb11[j]), lo, hi) : -INFINITY;\n";
  }
  ss << "        }\n"
     << "      }\n"
     << "    } else {\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        int c0 = c0b + j, c1 = c1b + j;\n"
     << "        bool c0ok = (c0 < N), c1ok = (c1 < N);\n"
     << "        float m0 = c0ok ? float(mp[c0]) : 0.0f, m1 = c1ok ? float(mp[c1]) : 0.0f;\n";
  const char* sc_open = has_scale ? "fma(" : "(";
  const char* sc_mid = has_scale ? ", scale, " : " + ";
  ss << "        sa0[j]   = (ra0ok && c0ok) ? clamp(" << sc_open << "sa0[j]" << sc_mid << "m0 + float(brow_a0[c0])), lo, hi) : -INFINITY;\n"
     << "        sa0[4+j] = (ra1ok && c0ok) ? clamp(" << sc_open << "sa0[4+j]" << sc_mid << "m0 + float(brow_a1[c0])), lo, hi) : -INFINITY;\n"
     << "        sa1[j]   = (ra0ok && c1ok) ? clamp(" << sc_open << "sa1[j]" << sc_mid << "m1 + float(brow_a0[c1])), lo, hi) : -INFINITY;\n"
     << "        sa1[4+j] = (ra1ok && c1ok) ? clamp(" << sc_open << "sa1[4+j]" << sc_mid << "m1 + float(brow_a1[c1])), lo, hi) : -INFINITY;\n"
     << "        if (has_q1) {\n"
     << "          sb0[j]   = (rb0ok && c0ok) ? clamp(" << sc_open << "sb0[j]" << sc_mid << "m0 + float(brow_b0[c0])), lo, hi) : -INFINITY;\n"
     << "          sb0[4+j] = (rb1ok && c0ok) ? clamp(" << sc_open << "sb0[4+j]" << sc_mid << "m0 + float(brow_b1[c0])), lo, hi) : -INFINITY;\n"
     << "          sb1[j]   = (rb0ok && c1ok) ? clamp(" << sc_open << "sb1[j]" << sc_mid << "m1 + float(brow_b0[c1])), lo, hi) : -INFINITY;\n"
     << "          sb1[4+j] = (rb1ok && c1ok) ? clamp(" << sc_open << "sb1[4+j]" << sc_mid << "m1 + float(brow_b1[c1])), lo, hi) : -INFINITY;\n"
     << "        }\n"
     << "      }\n"
     << "    }\n"
     << "    {\n"
     << "      float m_new[2] = {row_ma[0], row_ma[1]};\n"
     << "      row_max_reduce(sa0, sa1, m_new);\n"
     << "      frag_bf16 pba0, pba1;\n"
     << "      for (short i = 0; i < 2; ++i) {\n"
     << "        float mi = m_new[i];\n"
     << "        float ai = (isinf(row_ma[i]) || isinf(mi)) ? 0.0f : precise::exp2((row_ma[i] - mi) * kLog2E);\n"
     << "        row_ma[i] = mi; row_la[i] *= ai;\n"
     << "        float ls = 0.0f;\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          ofa0[i*4+j] *= ai;" << (d32 ? " ofa1[i*4+j] *= ai;" : "") << "\n"
     << "          float e0 = isinf(sa0[i*4+j]) ? 0.0f : precise::exp2((sa0[i*4+j] - mi) * kLog2E);\n"
     << "          float e1 = isinf(sa1[i*4+j]) ? 0.0f : precise::exp2((sa1[i*4+j] - mi) * kLog2E);\n"
     << "          ls += e0 + e1; pba0[i*4+j] = bf16(e0); pba1[i*4+j] = bf16(e1);\n"
     << "        }\n"
     << "        ls += simd_shuffle_xor(ls, ushort(1)); ls += simd_shuffle_xor(ls, ushort(8)); row_la[i] += ls;\n"
     << "      }\n"
     << (d32
         ? "      nax_mma_16x32x16<false>(ofa0, ofa1, pba0, v00, v01); nax_mma_16x32x16<false>(ofa0, ofa1, pba1, v10, v11);\n"
         : "      nax_mma_16x16x32<false>(ofa0, pba0, pba1, v00, v10);\n")
     << "    }\n"
     << "    if (has_q1) {\n"
     << "      float m_new[2] = {row_mb[0], row_mb[1]};\n"
     << "      row_max_reduce(sb0, sb1, m_new);\n"
     << "      frag_bf16 pbb0, pbb1;\n"
     << "      for (short i = 0; i < 2; ++i) {\n"
     << "        float mi = m_new[i];\n"
     << "        float ai = (isinf(row_mb[i]) || isinf(mi)) ? 0.0f : precise::exp2((row_mb[i] - mi) * kLog2E);\n"
     << "        row_mb[i] = mi; row_lb[i] *= ai;\n"
     << "        float ls = 0.0f;\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          ofb0[i*4+j] *= ai;" << (d32 ? " ofb1[i*4+j] *= ai;" : "") << "\n"
     << "          float e0 = isinf(sb0[i*4+j]) ? 0.0f : precise::exp2((sb0[i*4+j] - mi) * kLog2E);\n"
     << "          float e1 = isinf(sb1[i*4+j]) ? 0.0f : precise::exp2((sb1[i*4+j] - mi) * kLog2E);\n"
     << "          ls += e0 + e1; pbb0[i*4+j] = bf16(e0); pbb1[i*4+j] = bf16(e1);\n"
     << "        }\n"
     << "        ls += simd_shuffle_xor(ls, ushort(1)); ls += simd_shuffle_xor(ls, ushort(8)); row_lb[i] += ls;\n"
     << "      }\n"
     << (d32
         ? "      nax_mma_16x32x16<false>(ofb0, ofb1, pbb0, v00, v01); nax_mma_16x32x16<false>(ofb0, ofb1, pbb1, v10, v11);\n"
         : "      nax_mma_16x16x32<false>(ofb0, pbb0, pbb1, v00, v10);\n")
     << "    }\n"
     << "  }\n"
     << "  for (short i = 0; i < 2; ++i) {\n"
     << "    float inva = (row_la[i] > 0.0f) ? (1.0f / row_la[i]) : 0.0f;\n"
     << "    for (short j = 0; j < 4; ++j) { ofa0[i*4+j] *= inva;" << (d32 ? " ofa1[i*4+j] *= inva;" : "") << " }\n"
     << "    if (sc.x == 0 && (mode_write_lse)) {\n"
     << "      int r = q0 + sc.y + i * 8;\n"
     << "      if (r < N) { Lp[2 * r] = row_ma[i]; Lp[2 * r + 1] = inva; }\n"
     << "    }\n"
     << "    if (has_q1) {\n"
     << "      float invb = (row_lb[i] > 0.0f) ? (1.0f / row_lb[i]) : 0.0f;\n"
     << "      for (short j = 0; j < 4; ++j) { ofb0[i*4+j] *= invb;" << (d32 ? " ofb1[i*4+j] *= invb;" : "") << " }\n"
     << "      if (sc.x == 0 && (mode_write_lse)) {\n"
     << "        int r = q1 + sc.y + i * 8;\n"
     << "        if (r < N) { Lp[2 * r] = row_mb[i]; Lp[2 * r + 1] = invb; }\n"
     << "      }\n"
     << "    }\n"
     << "  }\n";
  emit_gate_store(mode, /*always_full=*/false);
  ss << "}\n\n";

  // 4. mw_tri_fwd_exact (grid=(B,H,T*nblocks), tg=(128,1,1))
  auto emit_call_exact = [&]() {
    if (mode == 0) ss << "  mw_fwd_exact_tile(Q, K, V, mask, bias, Y, L, p, t, b, h, q0, lane);\n";
    else if (mode == 1) ss << "  mw_fwd_exact_tile(QKVG, gb, mask, bias, Y, L, p, t, b, h, q0, lane);\n";
    else ss << "  mw_fwd_exact_tile(normed, kv, w_q, w_g, gb, mask, bias, Y, L, p, t, b, h, q0, lane);\n";
  };
  ss << "kernel void mw_tri_fwd_exact(\n";
  emit_buf_args(mode, /*with_retry=*/false, /*is_retry_list=*/false);
  ss << "    uint3 tgpig [[threadgroup_position_in_grid]],\n"
     << "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
     << "    ushort lane [[thread_index_in_simdgroup]]) {\n"
     << "  const int nblocks = (p.N + 127) >> 7;\n"
     << "  const int b = int(tgpig.x), h = int(tgpig.y), tq = int(tgpig.z);\n"
     << "  const int t = tq / nblocks;\n"
     << "  const int q_blk = tq - t * nblocks;\n"
     << "  const int q0 = (q_blk * 4 + int(sg)) * 32;\n";
  emit_call_exact();
  ss << "}\n\n";

  // 5. mw_tri_fwd_retry (indirect grid={1,1,retry_args[2]}, tg=(32,1,1))
  auto emit_call_allmask = [&]() {
    if (mode == 0) ss << "    mw_fwd_allmask_tile(Q, K, V, mask, bias, Y, L, p, t, b, h, q0, e.z, lane);\n";
    else if (mode == 1) ss << "    mw_fwd_allmask_tile(QKVG, gb, mask, bias, Y, L, p, t, b, h, q0, e.z, lane);\n";
    else ss << "    mw_fwd_allmask_tile(normed, kv, w_q, w_g, gb, mask, bias, Y, L, p, t, b, h, q0, e.z, lane);\n";
  };
  ss << "kernel void mw_tri_fwd_retry(\n";
  emit_buf_args(mode, /*with_retry=*/false, /*is_retry_list=*/true);
  ss << "    uint3 tgpig [[threadgroup_position_in_grid]],\n"
     << "    ushort lane [[thread_index_in_simdgroup]]) {\n"
     << "  uint4 e = retry_list[tgpig.z];\n"
     << "  int tb = int(e.x) / p.H;\n"
     << "  int h = int(e.x) - tb * p.H;\n"
     << "  int t = tb / p.B;\n"
     << "  int b = tb - t * p.B;\n"
     << "  int q0 = int(e.y);\n"
     << "  if (e.z != 0u) {\n";
  emit_call_allmask();
  ss << "    return;\n"
     << "  }\n";
  emit_call_exact();
  ss << "}\n";
  std::string out = ss.str();
  const std::string needle = "mode_write_lse";
  const std::string repl = (mode == 2) ? "p.save_lse != 0" : "true";
  for (size_t pos = out.find(needle); pos != std::string::npos; pos = out.find(needle, pos + repl.size())) {
    out.replace(pos, needle.size(), repl);
  }
  return out;
}

struct MwFwdKernelSet {
  MTL::ComputePipelineState* reset = nullptr;
  MTL::ComputePipelineState* spec = nullptr;
  MTL::ComputePipelineState* exact = nullptr;
  MTL::ComputePipelineState* retry = nullptr;
};

const MwFwdKernelSet& GetMwFwdKernelSet(mx::Stream s, int D, int mode, bool use32) {
  const int d_idx = (D == 32) ? 1 : ((D == 16) ? 0 : -1);
  if (d_idx < 0) throw std::invalid_argument("TriAttnMWFwd: head_dim must be 16 or 32");
  const int u_idx = (use32 && D == 32) ? 1 : 0;
  static MwFwdKernelSet cache[2][3][2];
  static bool ready[2][3][2] = {};
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  if (!ready[d_idx][mode][u_idx]) {
    auto& dev = mx::metal::device(s.device);
    const std::string lib_name = "fbc_mw_fwd_v6_d" + std::to_string(D) +
                                 "_m" + std::to_string(mode) +
                                 "_u" + std::to_string(u_idx);
    mx::CompileOptions opts;
    opts.math_mode = mx::MathMode::Safe;
    MTL::Library* lib = dev.get_library(
        lib_name, opts, [D, mode, u_idx]() { return MakeMwFwdLibrarySource(D, mode, u_idx != 0); });
    auto& ks = cache[d_idx][mode][u_idx];
    ks.reset = dev.get_kernel("mw_fwd_reset", lib);
    ks.spec = dev.get_kernel("mw_tri_fwd_spec", lib);
    ks.exact = dev.get_kernel("mw_tri_fwd_exact", lib);
    ks.retry = dev.get_kernel("mw_tri_fwd_retry", lib);
    LogPsoInfo((lib_name + ":mw_tri_fwd_spec").c_str(), ks.spec);
    LogPsoInfo((lib_name + ":mw_tri_fwd_exact").c_str(), ks.exact);
    ready[d_idx][mode][u_idx] = true;
  }
  return cache[d_idx][mode][u_idx];
}

inline void MtlDispatchIndirect(MTL::ComputeCommandEncoder* raw,
                                const mx::array& indirect_buf,
                                MTL::Size tpg) {
  static SEL sel = sel_registerName(
      "dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:");
  reinterpret_cast<void (*)(void*, SEL, void*, unsigned long, MTL::Size)>(objc_msgSend)(
      raw, sel,
      const_cast<void*>(indirect_buf.buffer().ptr()),
      static_cast<unsigned long>(indirect_buf.offset()),
      tpg);
}

class TriAttnMwFwdPrimitive : public mx::Primitive {
 public:
  TriAttnMwFwdPrimitive(mx::Stream s, int mode, int T, int B, int N, int H, int D,
                        int C, float scale, bool save_lse, bool use32, bool use_spec)
      : mx::Primitive(s), mode_(mode), T_(T), B_(B), N_(N), H_(H), D_(D), C_(C),
        scale_(scale), save_lse_(save_lse), use32_(use32), use_spec_(use_spec) {}

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("TriAttnMwFwdPrimitive requires Metal GPU");
  }

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool align_copied = false;
    auto align8 = [&](const mx::array& a) {
      return AlignInEncoder(enc, stream(), a, 8, temps, &align_copied);
    };
    const bool n_aligned4 = ((N_ & 3) == 0);
    auto& Y = outputs[0];
    Y.set_data(mx::allocator::malloc(Y.nbytes()));
    mx::array dummy_lse({4}, mx::float32, nullptr, {});
    mx::array* lse_ptr = &dummy_lse;
    if (mode_ != 2 || save_lse_) {
      outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));
      lse_ptr = &outputs[1];
    } else {
      dummy_lse.set_data(mx::allocator::malloc(dummy_lse.nbytes()));
    }
    const auto& ks = GetMwFwdKernelSet(stream(), D_, mode_, use32_);
    auto* raw = enc.get_command_encoder();
    const int nblocks = (N_ + 127) / 128;

    auto dispatch_pair = [&](auto&& bind_common, int base_idx, bool spec_ok) {
      if (!spec_ok) {
        MtlSetPso(raw, ks.exact);
        bind_common();
        enc.dispatch_threadgroups(MTL::Size(B_, H_, T_ * nblocks), MTL::Size(128, 1, 1));
        return;
      }
      const long total_q32 = long(T_) * long(B_) * long(H_) * long((N_ + 31) / 32);
      mx::array retry_args({4}, mx::uint32, nullptr, {});
      retry_args.set_data(mx::allocator::malloc(retry_args.nbytes()));
      mx::array retry_list({static_cast<int>(total_q32 * 4)}, mx::uint32, nullptr, {});
      retry_list.set_data(mx::allocator::malloc(retry_list.nbytes()));
      MtlSetPso(raw, ks.reset);
      enc.set_output_array(retry_args, 0);
      enc.dispatch_threadgroups(MTL::Size(1, 1, 1), MTL::Size(1, 1, 1));
      enc.barrier();
      MtlSetPso(raw, ks.spec);
      bind_common();
      enc.set_output_array(retry_args, base_idx);
      enc.set_output_array(retry_list, base_idx + 1);
      enc.dispatch_threadgroups(MTL::Size(B_, H_, T_ * nblocks), MTL::Size(128, 1, 1));
      enc.barrier();
      MtlSetPso(raw, ks.retry);
      bind_common();
      enc.set_input_array(retry_list, base_idx);
      MtlDispatchIndirect(raw, retry_args, MTL::Size(32, 1, 1));
      temps.push_back(std::move(retry_args));
      temps.push_back(std::move(retry_list));
    };

    if (mode_ == 0) {
      mx::array Q = align8(inputs[0]), K = align8(inputs[1]), V = align8(inputs[2]);
      const auto& mask = inputs[3];
      const auto& bias = inputs[4];
      if (align_copied) enc.barrier();
      const bool ma4 = n_aligned4 && (mask.offset() & 7) == 0;
      const bool ba4 = n_aligned4 && (bias.offset() & 7) == 0;
      const bool spec_ok = use_spec_ && ((N_ & 31) == 0) && ma4 && ba4;
      const MwFwdParams p{
          T_, B_, N_, H_, 0, 1.0f, 1, spec_ok ? 1 : 0,
          mask.shape(0) == 1 ? 1 : 0, mask.shape(1) == 1 ? 1 : 0,
          bias.shape(0) == 1 ? 1 : 0, 1,
          ma4 ? 1 : 0, ba4 ? 1 : 0, 1, 1, 1, 1, 1};
      dispatch_pair([&]() {
        enc.set_input_array(Q, 0);
        enc.set_input_array(K, 1);
        enc.set_input_array(V, 2);
        enc.set_input_array(mask, 3);
        enc.set_input_array(bias, 4);
        enc.set_output_array(Y, 5);
        enc.set_output_array(*lse_ptr, 6);
        MtlSetBytes(raw, &p, sizeof(p), 7);
      }, 8, spec_ok);
    } else if (mode_ == 1) {
      mx::array QKVG = align8(inputs[0]), gb = align8(inputs[1]);
      const auto& mask = inputs[2];
      const auto& bias = inputs[3];
      if (align_copied) enc.barrier();
      const bool ma4 = n_aligned4 && (mask.offset() & 7) == 0;
      const bool ba4 = n_aligned4 && (bias.offset() & 7) == 0;
      const bool spec_ok = use_spec_ && ((N_ & 31) == 0) && ma4 && ba4;
      const MwFwdParams p{
          T_, B_, N_, H_, 0, 1.0f, 1, spec_ok ? 1 : 0,
          mask.shape(0) == 1 ? 1 : 0, mask.shape(1) == 1 ? 1 : 0,
          bias.shape(0) == 1 ? 1 : 0, gb.shape(0) == 1 ? 1 : 0,
          ma4 ? 1 : 0, ba4 ? 1 : 0, 1, 1, 1, 1, 1};
      dispatch_pair([&]() {
        enc.set_input_array(QKVG, 0);
        enc.set_input_array(gb, 1);
        enc.set_input_array(mask, 2);
        enc.set_input_array(bias, 3);
        enc.set_output_array(Y, 4);
        enc.set_output_array(*lse_ptr, 5);
        MtlSetBytes(raw, &p, sizeof(p), 6);
      }, 7, spec_ok);
    } else {
      mx::array normed = align8(inputs[0]), kv = align8(inputs[1]);
      mx::array w_q = align8(inputs[2]), w_g = align8(inputs[3]), gb = align8(inputs[4]);
      const auto& mask = inputs[5];
      const auto& bias = inputs[6];
      if (align_copied) enc.barrier();
      const bool ma4 = n_aligned4 && (mask.offset() & 7) == 0;
      const bool ba4 = n_aligned4 && (bias.offset() & 7) == 0;
      const bool spec_ok = use_spec_ && ((N_ & 31) == 0) && ma4 && ba4;
      const MwFwdParams p{
          T_, B_, N_, H_, C_, scale_, save_lse_ ? 1 : 0, spec_ok ? 1 : 0,
          mask.shape(0) == 1 ? 1 : 0, mask.shape(1) == 1 ? 1 : 0,
          bias.shape(0) == 1 ? 1 : 0, gb.shape(0) == 1 ? 1 : 0,
          ma4 ? 1 : 0, ba4 ? 1 : 0,
          (((C_ & 3) == 0) && (normed.offset() & 7) == 0) ? 1 : 0,
          (w_q.offset() & 7) == 0 ? 1 : 0,
          (w_g.offset() & 7) == 0 ? 1 : 0,
          (gb.offset() & 7) == 0 ? 1 : 0,
          (kv.offset() & 7) == 0 ? 1 : 0};
      dispatch_pair([&]() {
        enc.set_input_array(normed, 0);
        enc.set_input_array(kv, 1);
        enc.set_input_array(w_q, 2);
        enc.set_input_array(w_g, 3);
        enc.set_input_array(gb, 4);
        enc.set_input_array(mask, 5);
        enc.set_input_array(bias, 6);
        enc.set_output_array(Y, 7);
        enc.set_output_array(*lse_ptr, 8);
        MtlSetBytes(raw, &p, sizeof(p), 9);
      }, 10, spec_ok);
    }
    if (mode_ == 2 && !save_lse_) {
      enc.add_temporary(std::move(dummy_lse));
    }
    for (auto& tmp : temps) enc.add_temporary(std::move(tmp));
  }

  const char* name() const override { return "FlashTriAttnMwFwd"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const TriAttnMwFwdPrimitive*>(&other);
    return o && mode_ == o->mode_ && T_ == o->T_ && B_ == o->B_ && N_ == o->N_ &&
           H_ == o->H_ && D_ == o->D_ && C_ == o->C_ && scale_ == o->scale_ &&
           save_lse_ == o->save_lse_ && use32_ == o->use32_ && use_spec_ == o->use_spec_;
  }

 private:
  int mode_, T_, B_, N_, H_, D_, C_;
  float scale_;
  bool save_lse_, use32_, use_spec_;
};

std::string MakeMwBwdLibrarySource(int D, int mode, int dq_var, bool dkv_q16, bool dkv_w8) {
  // mode: 0=QKV, 1=QKVG, 2=QkvFgBwd
  const bool d32 = (D == 32);
  const bool eff_q16 = dkv_q16 && d32;
  const int eff_var = d32 ? dq_var : 1;  // D=16 always uses bk_red=32 (k0 step 32, NAX legal)
  const int rw = MwBwdRw(D, eff_var);
  const int qt_cnt = MwBwdQt(D, eff_var);
  const int bk_red = (eff_var == 0 || eff_var == 3) ? 16 : 32;
  const bool dbuf = (eff_var != 2);
  const int dkv_warps = dkv_w8 ? 8 : 4;
  const int dkv_span = dkv_warps * 16;
  const int dkv_shift = dkv_w8 ? 7 : 6;
  const int k_lanes = D / 4;
  const int rows_per_tg = 256 / k_lanes;
  const bool has_scale = (mode == 2);
  const int qkv_ld_mul = (mode == 0) ? 1 : ((mode == 1) ? 4 : 3);
  std::ostringstream ss;
  ss << "using bfloat16_t = bfloat;\n"
     << kNaxHeader << "\n"
     << R"MSL(
struct MwBwdParams {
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
};

inline float mw_sigmoid_precise_bwd(float x) {
  float e = precise::exp(-fabs(x));
  return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}

)MSL";
  if (mode == 0) {
    ss << "kernel void mw_bwd_drow(\n"
       << "    const device bf16* G_out [[buffer(0)]],\n"
       << "    const device bf16* Y [[buffer(1)]],\n"
       << "    device float* Drow [[buffer(2)]],\n"
       << "    constant MwBwdParams& p [[buffer(3)]],\n"
       << "    uint3 tgpig [[threadgroup_position_in_grid]],\n"
       << "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
       << "    ushort lane [[thread_index_in_simdgroup]]) {\n"
       << "  const uint T = uint(p.T), B = uint(p.B), N = uint(p.N), H = uint(p.H);\n"
       << "  const uint total = T * B * N * H;\n"
       << "  const uint tid = uint(sg) * 32u + uint(lane);\n"
       << "  const uint r_in_tg = tid / " << k_lanes << "u;\n"
       << "  const uint rl = tid & " << (k_lanes - 1) << "u;\n"
       << "  const uint idx = tgpig.x * " << rows_per_tg << "u + r_in_tg;\n"
       << "  if (idx >= total) return;\n"
       << "  const uint h = idx % H;\n"
       << "  const uint tbn = idx / H;\n"
       << "  const uint n = tbn % N;\n"
       << "  const uint tb = tbn / N;\n"
       << "  const long base = long(idx) * " << D << " + long(rl) * 4L;\n"
       << "  bf16x4 go4 = *(const device bf16x4*)(G_out + base);\n"
       << "  bf16x4 y4 = *(const device bf16x4*)(Y + base);\n"
       << "  float v = 0.0f;\n"
       << "  for (short j = 0; j < 4; ++j) v += float(go4[j]) * float(y4[j]);\n"
       << "  v += simd_shuffle_xor(v, ushort(1));\n"
       << "  v += simd_shuffle_xor(v, ushort(2));\n"
       << (k_lanes == 8 ? "  v += simd_shuffle_xor(v, ushort(4));\n" : "")
       << "  if (rl == 0u) Drow[(long(tb) * long(H) + long(h)) * long(N) + long(n)] = v;\n"
       << "}\n\n";
  } else if (mode == 1) {
    ss << "kernel void mw_bwd_drow(\n"
       << "    const device bf16* G_out [[buffer(0)]],\n"
       << "    const device bf16* Y_gated [[buffer(1)]],\n"
       << "    const device bf16* QKVG [[buffer(2)]],\n"
       << "    const device bf16* gb [[buffer(3)]],\n"
       << "    device float* Drow [[buffer(4)]],\n"
       << "    device bf16* G_attn [[buffer(5)]],\n"
       << "    device bf16* dQKVG [[buffer(6)]],\n"
       << "    constant MwBwdParams& p [[buffer(7)]],\n"
       << "    uint3 tgpig [[threadgroup_position_in_grid]],\n"
       << "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
       << "    ushort lane [[thread_index_in_simdgroup]]) {\n"
       << "  const uint T = uint(p.T), B = uint(p.B), N = uint(p.N), H = uint(p.H);\n"
       << "  const uint total = T * B * N * H;\n"
       << "  const uint tid = uint(sg) * 32u + uint(lane);\n"
       << "  const uint r_in_tg = tid / " << k_lanes << "u;\n"
       << "  const uint rl = tid & " << (k_lanes - 1) << "u;\n"
       << "  const uint idx = tgpig.x * " << rows_per_tg << "u + r_in_tg;\n"
       << "  if (idx >= total) return;\n"
       << "  const uint h = idx % H;\n"
       << "  const uint tbn = idx / H;\n"
       << "  const uint n = tbn % N;\n"
       << "  const uint tb = tbn / N;\n"
       << "  const uint gt = p.gb_t_one ? 0u : (tb / B);\n"
       << "  const long col4 = long(rl) * 4L;\n"
       << "  const long base = long(idx) * " << D << " + col4;\n"
       << "  const long hd = long(H) * " << D << ";\n"
       << "  const long g_off = long(tbn) * 4L * hd + 3L * hd + long(h) * " << D << " + col4;\n"
       << "  const long gb_off = (long(gt) * long(H) + long(h)) * " << D << " + col4;\n"
       << "  bf16x4 go4 = *(const device bf16x4*)(G_out + base);\n"
       << "  bf16x4 yg4 = *(const device bf16x4*)(Y_gated + base);\n"
       << "  bf16x4 gq4 = *(const device bf16x4*)(QKVG + g_off);\n"
       << "  bf16x4 gb4 = *(const device bf16x4*)(gb + gb_off);\n"
       << "  bf16x4 ga4, dg4;\n"
       << "  float v = 0.0f;\n"
       << "  for (short j = 0; j < 4; ++j) {\n"
       << "    float go = float(go4[j]), yg = float(yg4[j]);\n"
       << "    float sg_v = mw_sigmoid_precise_bwd(float(gq4[j]) + float(gb4[j]));\n"
       << "    float p_v = go * yg; v += p_v;\n"
       << "    ga4[j] = bf16(go * sg_v);\n"
       << "    dg4[j] = bf16(p_v * (1.0f - sg_v));\n"
       << "  }\n"
       << "  *(device bf16x4*)(G_attn + base) = ga4;\n"
       << "  *(device bf16x4*)(dQKVG + g_off) = dg4;\n"
       << "  v += simd_shuffle_xor(v, ushort(1));\n"
       << "  v += simd_shuffle_xor(v, ushort(2));\n"
       << (k_lanes == 8 ? "  v += simd_shuffle_xor(v, ushort(4));\n" : "")
       << "  if (rl == 0u) Drow[(long(tb) * long(H) + long(h)) * long(N) + long(n)] = v;\n"
       << "}\n\n";
  }

  // ---- mw_bwd_dq: R_W in {2,4}, QT in {4,2} (8 warps/TG), k0-step-16 v-first NAX dQ + deterministic FP32 dBslab ----
  const int smem_per_rr = (bk_red == 16) ? 64 : 128;
  const int smem_buf_sz = rw * smem_per_rr;
  const int smem_total = qt_cnt * (dbuf ? 2 : 1) * smem_buf_sz;
  const int q_blk_span = qt_cnt * 16;
  const int qt_mask = qt_cnt - 1;
  const int qt_shift = (qt_cnt == 4) ? 2 : 1;
  if (mode == 0) {
    ss << "kernel void mw_bwd_dq(\n"
       << "    const device bf16* Q [[buffer(0)]],\n"
       << "    const device bf16* K [[buffer(1)]],\n"
       << "    const device bf16* V [[buffer(2)]],\n"
       << "    const device bf16* G [[buffer(3)]],\n"
       << "    const device float* L [[buffer(4)]],\n"
       << "    const device float* D [[buffer(5)]],\n"
       << "    const device bf16* mask [[buffer(6)]],\n"
       << "    const device bf16* bias [[buffer(7)]],\n"
       << "    device bf16* dQ [[buffer(8)]],\n"
       << "    device float* dBslab [[buffer(9)]],\n"
       << "    constant MwBwdParams& p [[buffer(10)]],\n";
  } else {
    ss << "kernel void mw_bwd_dq(\n"
       << "    const device bf16* QKV [[buffer(0)]],\n"
       << "    const device bf16* G [[buffer(1)]],\n"
       << "    const device float* L [[buffer(2)]],\n"
       << "    const device float* D [[buffer(3)]],\n"
       << "    const device bf16* mask [[buffer(4)]],\n"
       << "    const device bf16* bias [[buffer(5)]],\n"
       << "    device bf16* dQKV [[buffer(6)]],\n"
       << "    device float* dBslab [[buffer(7)]],\n"
       << "    constant MwBwdParams& p [[buffer(8)]],\n";
  }
  ss << "    uint3 tgpig [[threadgroup_position_in_grid]],\n"
     << "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
     << "    ushort lane [[thread_index_in_simdgroup]]) {\n"
     << "  threadgroup float4 smem[" << smem_total << "];\n"
     << "  const int B = p.B, N = p.N, Np = p.N_pad, H = p.H, S = p.S;\n"
     << "  const int hd = H * " << D << ", ld = " << qkv_ld_mul << " * hd;\n"
     << "  const int z_id = int(tgpig.x), h = int(tgpig.y), q_blk = int(tgpig.z);\n"
     << "  if (q_blk * " << q_blk_span << " >= N) return;\n"
     << "  const int rr = int(sg) >> " << qt_shift << ", qt = int(sg) & " << qt_mask << ";\n"
     << "  const int q0 = (q_blk * " << qt_cnt << " + qt) * 16;\n"
     << "  const bool qa_ok = (q0 < N);\n"
     << "  const bool qa_full = (q0 + 16 <= N);\n"
     << "  const short2 sc = nax_coord(lane);\n"
     << "  const int t = z_id / S;\n"
     << "  const int slab = z_id - t * S;\n"
     << "  const long nbg = (long(B) + " << (rw - 1) << ") / " << rw << ";\n"
     << "  const long bt = p.bias_t_one ? 0 : long(t);\n"
     << "  const auto bp = bias + (bt * long(H) + long(h)) * long(N) * long(Np);\n"
     << "  device float* dBp = dBslab + ((long(t) * long(S) + long(slab)) * long(H) + long(h)) * long(N) * long(Np);\n"
     << "  const int bg_begin = int((long(slab) * nbg) / long(S));\n"
     << "  const int bg_end = int(((long(slab) + 1) * nbg) / long(S));\n"
     << "  const int ra0 = q0 + sc.y, ra1 = ra0 + 8;\n"
     << "  const bool ra0_in = (ra0 < N), ra1_in = (ra1 < N);\n"
     << "  const auto brow_a0 = bp + long(min(ra0, N - 1)) * long(Np);\n"
     << "  const auto brow_a1 = bp + long(min(ra1, N - 1)) * long(Np);\n"
     << "  const int mask_b_dim = p.mask_b_one ? 1 : B;\n"
     << "  const long mt = p.mask_t_one ? 0 : long(t);\n"
     << "  const bool mask_vec_ok = (p.mask_aligned4 != 0) && ((N & 3) == 0);\n"
     << "  const float lo = -1.0e8f, hi = 1.0e8f;\n"
     << (has_scale ? "  const float scale = p.scale;\n" : "")
     << "  const int r_tid = rr * 32 + int(lane);\n";
  if (bk_red == 16) {
    ss << "  const int db_row_l = r_tid >> 2, db_col_l = (r_tid & 3) * 4;\n";
  } else {
    ss << "  const int db_u = r_tid >> 6, db_sub = r_tid & 63;\n"
       << "  const int db_row_l = db_sub >> 2, db_col_l = (db_sub & 3) * 4;\n";
  }
  ss << "  int k_grp = 0;\n"
     << "  for (int bg = bg_begin; bg < bg_end; ++bg) {\n"
     << "    const bool first_bg = (bg == bg_begin);\n"
     << "    const int b = bg * " << rw << " + rr;\n"
     << "    const bool b_ok = (b < B) && qa_ok;\n"
     << "    const long tb = long(t) * long(B) + long(min(b, B - 1));\n"
     << "    const long bh_hd = tb * long(N) * long(hd) + long(h) * " << D << ";\n"
     << "    const long bhn_off = (tb * long(H) + long(h)) * long(N);\n"
     << "    const long base_b = tb * long(N) * long(ld) + long(h) * " << D << ";\n";
  if (mode == 0) {
    ss << "    const device bf16* Qp = Q + base_b, *Kp = K + base_b, *Vp = V + base_b;\n"
       << "    device bf16* dQp = dQ + base_b;\n";
  } else {
    ss << "    const device bf16* Qp = QKV + base_b, *Kp = Qp + hd, *Vp = Qp + 2 * hd;\n"
       << "    device bf16* dQp = dQKV + base_b;\n";
  }
  ss << "    const device bf16* Gp = G + bh_hd;\n"
     << "    const device float* Lp = L + bhn_off * 2;\n"
     << "    const device float* Dp = D + bhn_off;\n"
     << "    const long mb = p.mask_b_one ? 0 : long(min(b, B - 1));\n"
     << "    const device bf16* mp = mask + (mt * long(mask_b_dim) + mb) * long(N);\n"
     << "    frag_bf16 qfa0, gfa0" << (d32 ? ", qfa1, gfa1" : "") << ";\n"
     << "    if (b_ok) {\n"
     << "      if (qa_full) {\n"
     << "        load_frag_vec(qfa0, Qp, q0, 0, ld, sc); load_frag_vec(gfa0, Gp, q0, 0, hd, sc);\n"
     << (d32 ? "        load_frag_vec(qfa1, Qp, q0, 16, ld, sc); load_frag_vec(gfa1, Gp, q0, 16, hd, sc);\n" : "")
     << "      } else {\n"
     << "        load_frag_rows(qfa0, Qp, q0, 0, N, ld, sc); load_frag_rows(gfa0, Gp, q0, 0, N, hd, sc);\n"
     << (d32 ? "        load_frag_rows(qfa1, Qp, q0, 16, N, ld, sc); load_frag_rows(gfa1, Gp, q0, 16, N, hd, sc);\n" : "")
     << "      }\n"
     << "    }\n"
     << "    const bool r0ok = b_ok && ra0_in, r1ok = b_ok && ra1_in;\n"
     << "    float lma[2] = {r0ok ? Lp[2 * ra0] : -INFINITY, r1ok ? Lp[2 * ra1] : -INFINITY};\n"
     << "    float lia[2] = {r0ok ? Lp[2 * ra0 + 1] : 0.0f, r1ok ? Lp[2 * ra1 + 1] : 0.0f};\n"
     << "    bool use_lme[2] = {r0ok && lia[0] > 0.0f && fabs(lma[0]) <= 4096.0f,\n"
     << "                       r1ok && lia[1] > 0.0f && fabs(lma[1]) <= 4096.0f};\n"
     << "    float lm_eff[2] = {use_lme[0] ? fma(lma[0], kLog2E, -log2(lia[0])) : 0.0f,\n"
     << "                       use_lme[1] ? fma(lma[1], kLog2E, -log2(lia[1])) : 0.0f};\n"
     << "    float da[2]  = {r0ok ? Dp[ra0] : 0.0f, r1ok ? Dp[ra1] : 0.0f};\n"
     << "    frag_f32 dqfa0 = frag_f32(0.0f)" << (d32 ? ", dqfa1 = frag_f32(0.0f)" : "") << ";\n";

  if (d32) {
    const int n_sub = (bk_red == 16) ? 1 : 2;
    ss << "    for (int k0 = 0; k0 < N; k0 += " << bk_red << ", ++k_grp) {\n"
       << "      threadgroup float4* qsmem = smem + qt * " << ((dbuf ? 2 : 1) * smem_buf_sz)
       << (dbuf ? (" + (k_grp & 1) * " + std::to_string(smem_buf_sz)) : "") << ";\n";
    for (int u = 0; u < n_sub; ++u) {
      ss << "      {\n"
         << "        const int kc = k0 + " << (u * 16) << ";\n"
         << "        const bool k_sub_ok = (kc < N);\n"
         << "        const bool k_full = (kc + 16 <= N);\n"
         << "        if (b_ok && k_sub_ok) {\n"
         << "          frag_f32 dp0 = frag_f32(0.0f);\n"
         << "          {\n"
         << "            frag_bf16 v00, v01;\n"
         << "            if (k_full) { load_frag_vec(v00, Vp, kc, 0, ld, sc); load_frag_vec(v01, Vp, kc, 16, ld, sc); }\n"
         << "            else { load_frag_rows(v00, Vp, kc, 0, N, ld, sc); load_frag_rows(v01, Vp, kc, 16, N, ld, sc); }\n"
         << "            nax_mma_16x16x32<true>(dp0, gfa0, gfa1, v00, v01);\n"
         << "          }\n"
         << "          frag_bf16 k00, k01;\n"
         << "          if (k_full) { load_frag_vec(k00, Kp, kc, 0, ld, sc); load_frag_vec(k01, Kp, kc, 16, ld, sc); }\n"
         << "          else { load_frag_rows(k00, Kp, kc, 0, N, ld, sc); load_frag_rows(k01, Kp, kc, 16, N, ld, sc); }\n"
         << "          frag_f32 s0 = frag_f32(0.0f);\n"
         << "          nax_mma_16x16x32<true>(s0, qfa0, qfa1, k00, k01);\n"
         << "          frag_bf16 ds0;\n"
         << "          const int c0b = kc + sc.x;\n"
         << "          if (qa_full && k_full) {\n"
         << "            bf16x4 m0v;\n"
         << "            if (mask_vec_ok) m0v = *(const device bf16x4*)(mp + c0b);\n"
         << "            else { for (short j = 0; j < 4; ++j) m0v[j] = mp[c0b + j]; }\n"
         << "            for (short i = 0; i < 2; ++i) {\n"
         << "              const auto brow = (i == 0) ? brow_a0 : brow_a1;\n"
         << "              bf16x4 b0v = *(const device bf16x4*)(brow + c0b);\n"
         << "              float lme = lm_eff[i], li = lia[i], di = da[i], lmi = lma[i];\n"
         << "              bool ulme = use_lme[i];\n"
         << "              float4 fsv0 = float4(0.0f);\n"
         << "              if (li > 0.0f) {\n"
         << "                if (ulme) {\n"
         << "                  for (short j = 0; j < 4; ++j) {\n"
         << "                    float z0 = " << (has_scale ? "fma(s0[i*4+j], scale, float(m0v[j]) + float(b0v[j]))" : "(s0[i*4+j] + float(m0v[j]) + float(b0v[j]))") << ";\n"
         << "                    float c0 = clamp(z0, lo, hi);\n"
         << "                    float az0 = fabs(z0); float cd0 = (az0 < hi) ? 1.0f : ((az0 == hi) ? 0.5f : 0.0f);\n"
         << "                    fsv0[j] = precise::exp2(fma(c0, kLog2E, -lme)) * (dp0[i*4+j] - di) * cd0;\n"
         << "                    ds0[i*4+j] = bf16(" << (has_scale ? "fsv0[j] * scale" : "fsv0[j]") << ");\n"
         << "                  }\n"
         << "                } else {\n"
         << "                  for (short j = 0; j < 4; ++j) {\n"
         << "                    float z0 = " << (has_scale ? "fma(s0[i*4+j], scale, float(m0v[j]) + float(b0v[j]))" : "(s0[i*4+j] + float(m0v[j]) + float(b0v[j]))") << ";\n"
         << "                    float c0 = clamp(z0, lo, hi);\n"
         << "                    float az0 = fabs(z0); float cd0 = (az0 < hi) ? 1.0f : ((az0 == hi) ? 0.5f : 0.0f);\n"
         << "                    fsv0[j] = (precise::exp2((c0 - lmi) * kLog2E) * li) * (dp0[i*4+j] - di) * cd0;\n"
         << "                    ds0[i*4+j] = bf16(" << (has_scale ? "fsv0[j] * scale" : "fsv0[j]") << ");\n"
         << "                  }\n"
         << "                }\n"
         << "              } else { for (short j = 0; j < 4; ++j) ds0[i*4+j] = bf16(0.0f); }\n"
         << "              qsmem[rr * " << smem_per_rr << " + " << (u * 64) << " + (sc.y + i * 8) * 4 + (sc.x >> 2)] = fsv0;\n"
         << "            }\n"
         << "          } else {\n"
         << "            for (short i = 0; i < 2; ++i) {\n"
         << "              bool rok = (i == 0) ? r0ok : r1ok;\n"
         << "              const auto brow = (i == 0) ? brow_a0 : brow_a1;\n"
         << "              float lme = lm_eff[i], li = lia[i], di = da[i], lmi = lma[i];\n"
         << "              bool ulme = use_lme[i];\n"
         << "              float4 fsv0 = float4(0.0f);\n"
         << "              for (short j = 0; j < 4; ++j) {\n"
         << "                int col = c0b + j;\n"
         << "                if (rok && col < N && li > 0.0f) {\n"
         << "                  float z0 = " << (has_scale ? "fma(s0[i*4+j], scale, float(mp[col]) + float(brow[col]))" : "(s0[i*4+j] + float(mp[col]) + float(brow[col]))") << ";\n"
         << "                  float c0 = clamp(z0, lo, hi);\n"
         << "                  float az0 = fabs(z0); float cd0 = (az0 < hi) ? 1.0f : ((az0 == hi) ? 0.5f : 0.0f);\n"
         << "                  float pv;\n"
         << "                  if (ulme) pv = precise::exp2(fma(c0, kLog2E, -lme));\n"
         << "                  else pv = precise::exp2((c0 - lmi) * kLog2E) * li;\n"
         << "                  fsv0[j] = pv * (dp0[i*4+j] - di) * cd0;\n"
         << "                }\n"
         << "                ds0[i*4+j] = bf16(" << (has_scale ? "fsv0[j] * scale" : "fsv0[j]") << ");\n"
         << "              }\n"
         << "              qsmem[rr * " << smem_per_rr << " + " << (u * 64) << " + (sc.y + i * 8) * 4 + (sc.x >> 2)] = fsv0;\n"
         << "            }\n"
         << "          }\n"
         << "          nax_mma_16x32x16<false>(dqfa0, dqfa1, ds0, k00, k01);\n"
         << "        } else {\n"
         << "          qsmem[rr * " << smem_per_rr << " + " << (u * 64) << " + sc.y * 4 + (sc.x >> 2)] = float4(0.0f);\n"
         << "          qsmem[rr * " << smem_per_rr << " + " << (u * 64) << " + (sc.y + 8) * 4 + (sc.x >> 2)] = float4(0.0f);\n"
         << "        }\n"
         << "      }\n";
    }
    ss << "      threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    if (bk_red == 16 && rw == 2) {
      ss << "      if (qa_ok) {\n"
         << "        int db_gr = q0 + db_row_l, db_gc = k0 + db_col_l;\n"
         << "        if (db_gr < N && db_gc < Np) {\n"
         << "          float4 sum = qsmem[r_tid] + qsmem[r_tid + 64];\n"
         << "          long db_off = long(db_gr) * long(Np) + long(db_gc);\n"
         << "          *(device float4*)(dBp + db_off) = first_bg ? sum : (*(const device float4*)(dBp + db_off) + sum);\n"
         << "        }\n"
         << "      }\n";
    } else if (bk_red == 16) {
      ss << "      if (qa_ok && r_tid < 64) {\n"
         << "        int db_gr = q0 + db_row_l, db_gc = k0 + db_col_l;\n"
         << "        if (db_gr < N && db_gc < Np) {\n"
         << "          float4 sum = qsmem[r_tid] + qsmem[r_tid + 64] + qsmem[r_tid + 128] + qsmem[r_tid + 192];\n"
         << "          long db_off = long(db_gr) * long(Np) + long(db_gc);\n"
         << "          *(device float4*)(dBp + db_off) = first_bg ? sum : (*(const device float4*)(dBp + db_off) + sum);\n"
         << "        }\n"
         << "      }\n";
    } else {
      ss << "      if (qa_ok) {\n"
         << "        int db_gr = q0 + db_row_l, db_gc = k0 + db_u * 16 + db_col_l;\n"
         << "        if (db_gr < N && db_gc < Np) {\n"
         << "          float4 sum = qsmem[r_tid] + qsmem[r_tid + 128] + qsmem[r_tid + 256] + qsmem[r_tid + 384];\n"
         << "          long db_off = long(db_gr) * long(Np) + long(db_gc);\n"
         << "          *(device float4*)(dBp + db_off) = first_bg ? sum : (*(const device float4*)(dBp + db_off) + sum);\n"
         << "        }\n"
         << "      }\n";
    }
    if (!dbuf) {
      ss << "      threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    }
    ss << "    }\n";
  } else {
    // D=16: k0 step 32 (NAX legal: 16x32x16 for S/dP, 16x16x32 for dQ)
    ss << "    for (int k0 = 0; k0 < N; k0 += 32, ++k_grp) {\n"
       << "      threadgroup float4* qsmem = smem + qt * " << (2 * smem_buf_sz)
       << " + (k_grp & 1) * " << smem_buf_sz << ";\n"
       << "      const bool k_full = (k0 + 32 <= N);\n"
       << "      if (b_ok) {\n"
       << "        frag_bf16 k00, k10, v00, v10;\n"
       << "        if (k_full) {\n"
       << "          load_frag_vec(k00, Kp, k0, 0, ld, sc); load_frag_vec(k10, Kp, k0 + 16, 0, ld, sc);\n"
       << "          load_frag_vec(v00, Vp, k0, 0, ld, sc); load_frag_vec(v10, Vp, k0 + 16, 0, ld, sc);\n"
       << "        } else {\n"
       << "          load_frag_rows(k00, Kp, k0, 0, N, ld, sc); load_frag_rows(k10, Kp, k0 + 16, 0, N, ld, sc);\n"
       << "          load_frag_rows(v00, Vp, k0, 0, N, ld, sc); load_frag_rows(v10, Vp, k0 + 16, 0, N, ld, sc);\n"
       << "        }\n"
       << "        frag_f32 s0 = frag_f32(0.0f), s1 = frag_f32(0.0f);\n"
       << "        frag_f32 dp0 = frag_f32(0.0f), dp1 = frag_f32(0.0f);\n"
       << "        nax_mma_16x32x16<true>(s0, s1, qfa0, k00, k10);\n"
       << "        nax_mma_16x32x16<true>(dp0, dp1, gfa0, v00, v10);\n"
       << "        frag_bf16 ds0, ds1;\n"
       << "        const int c0b = k0 + sc.x, c1b = c0b + 16;\n"
       << "        for (short i = 0; i < 2; ++i) {\n"
       << "          bool rok = (i == 0) ? r0ok : r1ok;\n"
       << "          const auto brow = (i == 0) ? brow_a0 : brow_a1;\n"
       << "          float lm = lma[i], li = lia[i], di = da[i];\n"
       << "          float4 fsv0 = float4(0.0f), fsv1 = float4(0.0f);\n"
       << "          for (short j = 0; j < 4; ++j) {\n"
       << "            int c0 = c0b + j, c1 = c1b + j;\n"
       << "            if (rok && c0 < N && li > 0.0f) {\n"
       << "              float z0 = " << (has_scale ? "fma(s0[i*4+j], scale, float(mp[c0]) + float(brow[c0]))" : "(s0[i*4+j] + float(mp[c0]) + float(brow[c0]))") << ";\n"
       << "              float c_0 = clamp(z0, lo, hi); float az0 = fabs(z0);\n"
       << "              float cd0 = (az0 < hi) ? 1.0f : ((az0 == hi) ? 0.5f : 0.0f);\n"
       << "              fsv0[j] = (precise::exp2((c_0 - lm) * kLog2E) * li) * (dp0[i*4+j] - di) * cd0;\n"
       << "            }\n"
       << "            if (rok && c1 < N && li > 0.0f) {\n"
       << "              float z1 = " << (has_scale ? "fma(s1[i*4+j], scale, float(mp[c1]) + float(brow[c1]))" : "(s1[i*4+j] + float(mp[c1]) + float(brow[c1]))") << ";\n"
       << "              float c_1 = clamp(z1, lo, hi); float az1 = fabs(z1);\n"
       << "              float cd1 = (az1 < hi) ? 1.0f : ((az1 == hi) ? 0.5f : 0.0f);\n"
       << "              fsv1[j] = (precise::exp2((c_1 - lm) * kLog2E) * li) * (dp1[i*4+j] - di) * cd1;\n"
       << "            }\n"
       << "            ds0[i*4+j] = bf16(" << (has_scale ? "fsv0[j] * scale" : "fsv0[j]") << ");\n"
       << "            ds1[i*4+j] = bf16(" << (has_scale ? "fsv1[j] * scale" : "fsv1[j]") << ");\n"
       << "          }\n"
       << "          qsmem[rr * 128 + (sc.y + i * 8) * 4 + (sc.x >> 2)] = fsv0;\n"
       << "          qsmem[rr * 128 + 64 + (sc.y + i * 8) * 4 + (sc.x >> 2)] = fsv1;\n"
       << "        }\n"
       << "        nax_mma_16x16x32<false>(dqfa0, ds0, ds1, k00, k10);\n"
       << "      } else {\n"
       << "        qsmem[rr * 128 + sc.y * 4 + (sc.x >> 2)] = float4(0.0f);\n"
       << "        qsmem[rr * 128 + (sc.y + 8) * 4 + (sc.x >> 2)] = float4(0.0f);\n"
       << "        qsmem[rr * 128 + 64 + sc.y * 4 + (sc.x >> 2)] = float4(0.0f);\n"
       << "        qsmem[rr * 128 + 64 + (sc.y + 8) * 4 + (sc.x >> 2)] = float4(0.0f);\n"
       << "      }\n"
       << "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "      if (qa_ok) {\n"
       << "        int db_gr = q0 + db_row_l, db_gc = k0 + db_u * 16 + db_col_l;\n"
       << "        if (db_gr < N && db_gc < Np) {\n"
       << "          float4 sum = qsmem[r_tid] + qsmem[r_tid + 128] + qsmem[r_tid + 256] + qsmem[r_tid + 384];\n"
       << "          long db_off = long(db_gr) * long(Np) + long(db_gc);\n"
       << "          *(device float4*)(dBp + db_off) = first_bg ? sum : (*(const device float4*)(dBp + db_off) + sum);\n"
       << "        }\n"
       << "      }\n"
       << "    }\n";
  }
  ss << "    if (b_ok) {\n"
     << "      store_frag_rows(dqfa0, dQp, q0, 0, N, ld, sc);\n"
     << (d32 ? "      store_frag_rows(dqfa1, dQp, q0, 16, N, ld, sc);\n" : "")
     << "    }\n"
     << "  }\n"
     << "}\n\n";

  // ---- mw_bwd_dkv: coalesced biasT, precise::exp2, tunable q16 + SLC swizzle ----
  if (mode == 0) {
    ss << "kernel void mw_bwd_dkv(\n"
       << "    const device bf16* Q [[buffer(0)]],\n"
       << "    const device bf16* K [[buffer(1)]],\n"
       << "    const device bf16* V [[buffer(2)]],\n"
       << "    const device bf16* G [[buffer(3)]],\n"
       << "    const device float* L [[buffer(4)]],\n"
       << "    const device float* D [[buffer(5)]],\n"
       << "    const device bf16* mask [[buffer(6)]],\n"
       << "    const device bf16* biasT [[buffer(7)]],\n"
       << "    device bf16* dK [[buffer(8)]],\n"
       << "    device bf16* dV [[buffer(9)]],\n"
       << "    constant MwBwdParams& p [[buffer(10)]],\n";
  } else {
    ss << "kernel void mw_bwd_dkv(\n"
       << "    const device bf16* QKV [[buffer(0)]],\n"
       << "    const device bf16* G [[buffer(1)]],\n"
       << "    const device float* L [[buffer(2)]],\n"
       << "    const device float* D [[buffer(3)]],\n"
       << "    const device bf16* mask [[buffer(4)]],\n"
       << "    const device bf16* biasT [[buffer(5)]],\n"
       << "    device bf16* dQKV [[buffer(6)]],\n"
       << "    constant MwBwdParams& p [[buffer(7)]],\n";
  }
  ss << "    uint3 tgpig [[threadgroup_position_in_grid]],\n"
     << "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
     << "    ushort lane [[thread_index_in_simdgroup]]) {\n"
     << "  const int B = p.B, N = p.N, Np = p.N_pad, H = p.H;\n"
     << "  const int hd = H * " << D << ", ld = " << qkv_ld_mul << " * hd;\n"
     << "  const int nk_tgs = (N + " << (dkv_span - 1) << ") >> " << dkv_shift << ";\n"
     << "  int b, h, t, k_blk;\n"
     << "  if (/*SWIZ_PLACEHOLDER*/) {\n"
     << "    b = int(tgpig.x); h = int(tgpig.y); int tk = int(tgpig.z);\n"
     << "    t = tk / nk_tgs; k_blk = tk - t * nk_tgs;\n"
     << "  } else {\n"
     << "    k_blk = int(tgpig.x); h = int(tgpig.y); int tb_i = int(tgpig.z);\n"
     << "    t = tb_i / B; b = tb_i - t * B;\n"
     << "  }\n"
     << "  const int k0 = (k_blk * " << dkv_warps << " + int(sg)) * 16;\n"
     << "  if (k0 >= N) return;\n"
     << "  const bool k_full = (k0 + 16 <= N);\n"
     << "  const short2 sc = nax_coord(lane);\n"
     << "  const long tb = long(t) * long(B) + long(b);\n"
     << "  const long bh_hd = tb * long(N) * long(hd) + long(h) * " << D << ";\n"
     << "  const long bhn_off = (tb * long(H) + long(h)) * long(N);\n"
     << "  const long base_b = tb * long(N) * long(ld) + long(h) * " << D << ";\n";
  if (mode == 0) {
    ss << "  const device bf16* Qp = Q + base_b, *Kp = K + base_b, *Vp = V + base_b;\n"
       << "  device bf16* dKp = dK + base_b, *dVp = dV + base_b;\n";
  } else {
    ss << "  const device bf16* Qp = QKV + base_b, *Kp = Qp + hd, *Vp = Qp + 2 * hd;\n"
       << "  device bf16* dKp = dQKV + base_b + hd, *dVp = dQKV + base_b + 2 * hd;\n";
  }
  ss << "  const device bf16* Gp = G + bh_hd;\n"
     << "  const device float* Lp = L + bhn_off * 2;\n"
     << "  const device float* Dp = D + bhn_off;\n"
     << "  const int mask_b_dim = p.mask_b_one ? 1 : B;\n"
     << "  const long mt = p.mask_t_one ? 0 : long(t);\n"
     << "  const long mb = p.mask_b_one ? 0 : long(b);\n"
     << "  const device bf16* mp = mask + (mt * long(mask_b_dim) + mb) * long(N);\n"
     << "  const long bt = p.bias_t_one ? 0 : long(t);\n"
     << "  const auto btp = biasT + (bt * long(H) + long(h)) * long(N) * long(Np);\n"
     << "  const int kr0 = k0 + sc.y, kr1 = kr0 + 8;\n"
     << "  const bool kr0ok = (kr0 < N), kr1ok = (kr1 < N);\n"
     << "  float mk[2] = {kr0ok ? float(mp[kr0]) : 0.0f, kr1ok ? float(mp[kr1]) : 0.0f};\n"
     << "  const auto btrow0 = btp + long(min(kr0, N - 1)) * long(Np);\n"
     << "  const auto btrow1 = btp + long(min(kr1, N - 1)) * long(Np);\n"
     << "  frag_bf16 kf0, vf0" << (d32 ? ", kf1, vf1" : "") << ";\n"
     << "  if (k_full) {\n"
     << "    load_frag_vec(kf0, Kp, k0, 0, ld, sc); load_frag_vec(vf0, Vp, k0, 0, ld, sc);\n"
     << (d32 ? "    load_frag_vec(kf1, Kp, k0, 16, ld, sc); load_frag_vec(vf1, Vp, k0, 16, ld, sc);\n" : "")
     << "  } else {\n"
     << "    load_frag_rows(kf0, Kp, k0, 0, N, ld, sc); load_frag_rows(vf0, Vp, k0, 0, N, ld, sc);\n"
     << (d32 ? "    load_frag_rows(kf1, Kp, k0, 16, N, ld, sc); load_frag_rows(vf1, Vp, k0, 16, N, ld, sc);\n" : "")
     << "  }\n"
     << "  frag_f32 dkf0 = frag_f32(0.0f), dvf0 = frag_f32(0.0f)"
     << (d32 ? ", dkf1 = frag_f32(0.0f), dvf1 = frag_f32(0.0f)" : "") << ";\n"
     << "  const float lo = -1.0e8f, hi = 1.0e8f;\n"
     << (has_scale ? "  const float scale = p.scale;\n" : "");
  if (eff_q16) {
    ss << "  for (int q0 = 0; q0 < N; q0 += 16) {\n"
       << "    const bool q_full = (q0 + 16 <= N);\n"
       << "    frag_bf16 q00, q01, g00, g01;\n"
       << "    if (q_full) {\n"
       << "      load_frag_vec(g00, Gp, q0, 0, hd, sc); load_frag_vec(g01, Gp, q0, 16, hd, sc);\n"
       << "      load_frag_vec(q00, Qp, q0, 0, ld, sc); load_frag_vec(q01, Qp, q0, 16, ld, sc);\n"
       << "    } else {\n"
       << "      load_frag_rows(g00, Gp, q0, 0, N, hd, sc); load_frag_rows(g01, Gp, q0, 16, N, hd, sc);\n"
       << "      load_frag_rows(q00, Qp, q0, 0, N, ld, sc); load_frag_rows(q01, Qp, q0, 16, N, ld, sc);\n"
       << "    }\n"
       << "    frag_f32 dpt0 = frag_f32(0.0f), st0 = frag_f32(0.0f);\n"
       << "    nax_mma_16x16x32<true>(dpt0, vf0, vf1, g00, g01);\n"
       << "    nax_mma_16x16x32<true>(st0, kf0, kf1, q00, q01);\n"
       << "    frag_bf16 pt0, dst0;\n"
       << "    if (k_full && q_full) {\n"
       << "      const int c0b = q0 + sc.x;\n"
       << "      float lm0[4], li0[4], d0[4];\n"
       << "      for (short j = 0; j < 4; ++j) {\n"
       << "        int cq0 = c0b + j;\n"
       << "        float2 lv0 = *(const device float2*)(Lp + 2 * cq0);\n"
       << "        lm0[j] = lv0.x; li0[j] = lv0.y; d0[j] = Dp[cq0];\n"
       << "      }\n"
       << "      bf16x4 bt00 = *(const device bf16x4*)(btrow0 + c0b);\n"
       << "      bf16x4 bt10 = *(const device bf16x4*)(btrow1 + c0b);\n"
       << "      for (short i = 0; i < 2; ++i) {\n"
       << "        float mki = mk[i];\n"
       << "        bf16x4 btv = (i == 0) ? bt00 : bt10;\n"
       << "        for (short j = 0; j < 4; ++j) {\n"
       << "          if (li0[j] > 0.0f) {\n"
       << "            float z = " << (has_scale ? "fma(st0[i*4+j], scale, mki + float(btv[j]))" : "(st0[i*4+j] + mki + float(btv[j]))") << ";\n"
       << "            float c = clamp(z, lo, hi); float az = fabs(z);\n"
       << "            float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
       << "            float p_v = precise::exp2((c - lm0[j]) * kLog2E) * li0[j];\n"
       << "            pt0[i*4+j] = bf16(p_v);\n"
       << "            dst0[i*4+j] = bf16(p_v * (dpt0[i*4+j] - d0[j]) * cd" << (has_scale ? " * scale" : "") << ");\n"
       << "          } else { pt0[i*4+j] = bf16(0.0f); dst0[i*4+j] = bf16(0.0f); }\n"
       << "        }\n"
       << "      }\n"
       << "    } else {\n"
       << "      float lm0[4], li0[4], d0[4];\n"
       << "      for (short j = 0; j < 4; ++j) {\n"
       << "        int cq0 = q0 + sc.x + j;\n"
       << "        if (cq0 < N) { float2 lv0 = *(const device float2*)(Lp + 2 * cq0); lm0[j] = lv0.x; li0[j] = lv0.y; d0[j] = Dp[cq0]; }\n"
       << "        else { lm0[j] = -INFINITY; li0[j] = 0.0f; d0[j] = 0.0f; }\n"
       << "      }\n"
       << "      for (short i = 0; i < 2; ++i) {\n"
       << "        bool kok = (i == 0) ? kr0ok : kr1ok; float mki = mk[i];\n"
       << "        const auto btrow = (i == 0) ? btrow0 : btrow1;\n"
       << "        for (short j = 0; j < 4; ++j) {\n"
       << "          int cq0 = q0 + sc.x + j;\n"
       << "          if (kok && cq0 < N && li0[j] > 0.0f) {\n"
       << "            float z = " << (has_scale ? "fma(st0[i*4+j], scale, mki + float(btrow[cq0]))" : "(st0[i*4+j] + mki + float(btrow[cq0]))") << ";\n"
       << "            float c = clamp(z, lo, hi); float az = fabs(z);\n"
       << "            float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
       << "            float p_v = precise::exp2((c - lm0[j]) * kLog2E) * li0[j];\n"
       << "            pt0[i*4+j] = bf16(p_v);\n"
       << "            dst0[i*4+j] = bf16(p_v * (dpt0[i*4+j] - d0[j]) * cd" << (has_scale ? " * scale" : "") << ");\n"
       << "          } else { pt0[i*4+j] = bf16(0.0f); dst0[i*4+j] = bf16(0.0f); }\n"
       << "        }\n"
       << "      }\n"
       << "    }\n"
       << "    nax_mma_16x32x16<false>(dvf0, dvf1, pt0, g00, g01);\n"
       << "    nax_mma_16x32x16<false>(dkf0, dkf1, dst0, q00, q01);\n"
       << "  }\n";
  } else {
    ss << "  for (int q0 = 0; q0 < N; q0 += 32) {\n"
       << "    const bool q_full = (q0 + 32 <= N);\n"
       << "    frag_bf16 q00, q10, g00, g10" << (d32 ? ", q01, q11, g01, g11" : "") << ";\n"
       << "    if (q_full) {\n"
       << "      load_frag_vec(q00, Qp, q0, 0, ld, sc); load_frag_vec(q10, Qp, q0 + 16, 0, ld, sc);\n"
       << "      load_frag_vec(g00, Gp, q0, 0, hd, sc); load_frag_vec(g10, Gp, q0 + 16, 0, hd, sc);\n"
       << (d32 ? "      load_frag_vec(q01, Qp, q0, 16, ld, sc); load_frag_vec(q11, Qp, q0 + 16, 16, ld, sc);\n"
                 "      load_frag_vec(g01, Gp, q0, 16, hd, sc); load_frag_vec(g11, Gp, q0 + 16, 16, hd, sc);\n" : "")
       << "    } else {\n"
       << "      load_frag_rows(q00, Qp, q0, 0, N, ld, sc); load_frag_rows(q10, Qp, q0 + 16, 0, N, ld, sc);\n"
       << "      load_frag_rows(g00, Gp, q0, 0, N, hd, sc); load_frag_rows(g10, Gp, q0 + 16, 0, N, hd, sc);\n"
       << (d32 ? "      load_frag_rows(q01, Qp, q0, 16, N, ld, sc); load_frag_rows(q11, Qp, q0 + 16, 16, N, ld, sc);\n"
                 "      load_frag_rows(g01, Gp, q0, 16, N, hd, sc); load_frag_rows(g11, Gp, q0 + 16, 16, N, hd, sc);\n" : "")
       << "    }\n"
       << "    frag_f32 st0 = frag_f32(0.0f), st1 = frag_f32(0.0f), dpt0 = frag_f32(0.0f), dpt1 = frag_f32(0.0f);\n"
       << "    nax_mma_16x32x16<true>(st0, st1, kf0, q00, q10);\n"
       << "    nax_mma_16x32x16<true>(dpt0, dpt1, vf0, g00, g10);\n"
       << (d32 ? "    nax_mma_16x32x16<true>(st0, st1, kf1, q01, q11);\n"
                 "    nax_mma_16x32x16<true>(dpt0, dpt1, vf1, g01, g11);\n" : "")
       << "    frag_bf16 pt0, pt1, dst0, dst1;\n"
       << "    float lm0[4], li0[4], d0[4], lm1[4], li1[4], d1[4];\n"
       << "    if (k_full && q_full) {\n"
       << "      const int c0b = q0 + sc.x, c1b = c0b + 16;\n"
       << "      for (short j = 0; j < 4; ++j) {\n"
       << "        int cq0 = c0b + j, cq1 = c1b + j;\n"
       << "        float2 lv0 = *(const device float2*)(Lp + 2 * cq0); lm0[j] = lv0.x; li0[j] = lv0.y; d0[j] = Dp[cq0];\n"
       << "        float2 lv1 = *(const device float2*)(Lp + 2 * cq1); lm1[j] = lv1.x; li1[j] = lv1.y; d1[j] = Dp[cq1];\n"
       << "      }\n"
       << "      bf16x4 bt00 = *(const device bf16x4*)(btrow0 + c0b), bt01 = *(const device bf16x4*)(btrow0 + c1b);\n"
       << "      bf16x4 bt10 = *(const device bf16x4*)(btrow1 + c0b), bt11 = *(const device bf16x4*)(btrow1 + c1b);\n"
       << "      for (short i = 0; i < 2; ++i) {\n"
       << "        float mki = mk[i];\n"
       << "        for (short j = 0; j < 4; ++j) {\n"
       << "          if (li0[j] > 0.0f) {\n"
       << "            float z = " << (has_scale ? "fma(st0[i*4+j], scale, mki + float((i == 0) ? bt00[j] : bt10[j]))" : "(st0[i*4+j] + mki + float((i == 0) ? bt00[j] : bt10[j]))") << ";\n"
       << "            float c = clamp(z, lo, hi); float az = fabs(z);\n"
       << "            float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
       << "            float p_v = precise::exp2((c - lm0[j]) * kLog2E) * li0[j];\n"
       << "            pt0[i*4+j] = bf16(p_v); dst0[i*4+j] = bf16(p_v * (dpt0[i*4+j] - d0[j]) * cd" << (has_scale ? " * scale" : "") << ");\n"
       << "          } else { pt0[i*4+j] = bf16(0.0f); dst0[i*4+j] = bf16(0.0f); }\n"
       << "          if (li1[j] > 0.0f) {\n"
       << "            float z = " << (has_scale ? "fma(st1[i*4+j], scale, mki + float((i == 0) ? bt01[j] : bt11[j]))" : "(st1[i*4+j] + mki + float((i == 0) ? bt01[j] : bt11[j]))") << ";\n"
       << "            float c = clamp(z, lo, hi); float az = fabs(z);\n"
       << "            float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
       << "            float p_v = precise::exp2((c - lm1[j]) * kLog2E) * li1[j];\n"
       << "            pt1[i*4+j] = bf16(p_v); dst1[i*4+j] = bf16(p_v * (dpt1[i*4+j] - d1[j]) * cd" << (has_scale ? " * scale" : "") << ");\n"
       << "          } else { pt1[i*4+j] = bf16(0.0f); dst1[i*4+j] = bf16(0.0f); }\n"
       << "        }\n"
       << "      }\n"
       << "    } else {\n"
       << "      for (short j = 0; j < 4; ++j) {\n"
       << "        int cq0 = q0 + sc.x + j, cq1 = cq0 + 16;\n"
       << "        if (cq0 < N) { float2 lv0 = *(const device float2*)(Lp + 2 * cq0); lm0[j] = lv0.x; li0[j] = lv0.y; d0[j] = Dp[cq0]; }\n"
       << "        else { lm0[j] = -INFINITY; li0[j] = 0.0f; d0[j] = 0.0f; }\n"
       << "        if (cq1 < N) { float2 lv1 = *(const device float2*)(Lp + 2 * cq1); lm1[j] = lv1.x; li1[j] = lv1.y; d1[j] = Dp[cq1]; }\n"
       << "        else { lm1[j] = -INFINITY; li1[j] = 0.0f; d1[j] = 0.0f; }\n"
       << "      }\n"
       << "      for (short i = 0; i < 2; ++i) {\n"
       << "        bool kok = (i == 0) ? kr0ok : kr1ok; float mki = mk[i];\n"
       << "        const auto btrow = (i == 0) ? btrow0 : btrow1;\n"
       << "        for (short j = 0; j < 4; ++j) {\n"
       << "          int cq0 = q0 + sc.x + j, cq1 = cq0 + 16;\n"
       << "          if (kok && cq0 < N && li0[j] > 0.0f) {\n"
       << "            float z = " << (has_scale ? "fma(st0[i*4+j], scale, mki + float(btrow[cq0]))" : "(st0[i*4+j] + mki + float(btrow[cq0]))") << ";\n"
       << "            float c = clamp(z, lo, hi); float az = fabs(z);\n"
       << "            float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
       << "            float p_v = precise::exp2((c - lm0[j]) * kLog2E) * li0[j];\n"
       << "            pt0[i*4+j] = bf16(p_v); dst0[i*4+j] = bf16(p_v * (dpt0[i*4+j] - d0[j]) * cd" << (has_scale ? " * scale" : "") << ");\n"
       << "          } else { pt0[i*4+j] = bf16(0.0f); dst0[i*4+j] = bf16(0.0f); }\n"
       << "          if (kok && cq1 < N && li1[j] > 0.0f) {\n"
       << "            float z = " << (has_scale ? "fma(st1[i*4+j], scale, mki + float(btrow[cq1]))" : "(st1[i*4+j] + mki + float(btrow[cq1]))") << ";\n"
       << "            float c = clamp(z, lo, hi); float az = fabs(z);\n"
       << "            float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
       << "            float p_v = precise::exp2((c - lm1[j]) * kLog2E) * li1[j];\n"
       << "            pt1[i*4+j] = bf16(p_v); dst1[i*4+j] = bf16(p_v * (dpt1[i*4+j] - d1[j]) * cd" << (has_scale ? " * scale" : "") << ");\n"
       << "          } else { pt1[i*4+j] = bf16(0.0f); dst1[i*4+j] = bf16(0.0f); }\n"
       << "        }\n"
       << "      }\n"
       << "    }\n"
       << (d32
           ? "    nax_mma_16x32x16<false>(dvf0, dvf1, pt0, g00, g01); nax_mma_16x32x16<false>(dvf0, dvf1, pt1, g10, g11);\n"
             "    nax_mma_16x32x16<false>(dkf0, dkf1, dst0, q00, q01); nax_mma_16x32x16<false>(dkf0, dkf1, dst1, q10, q11);\n"
           : "    nax_mma_16x16x32<false>(dvf0, pt0, pt1, g00, g10);\n"
             "    nax_mma_16x16x32<false>(dkf0, dst0, dst1, q00, q10);\n")
       << "  }\n";
  }
  ss << "  store_frag_rows(dkf0, dKp, k0, 0, N, ld, sc);\n"
     << "  store_frag_rows(dvf0, dVp, k0, 0, N, ld, sc);\n"
     << (d32 ? "  store_frag_rows(dkf1, dKp, k0, 16, N, ld, sc);\n  store_frag_rows(dvf1, dVp, k0, 16, N, ld, sc);\n" : "")
     << "}\n";
  return ss.str();
}

struct MwBwdKernelSet {
  MTL::ComputePipelineState* drow = nullptr;
  MTL::ComputePipelineState* dq = nullptr;
  MTL::ComputePipelineState* dkv = nullptr;
};

const MwBwdKernelSet& GetMwBwdKernelSet(mx::Stream s, int D, int mode, int dq_var, bool dkv_q16, bool dkv_swiz, bool dkv_w8) {
  const int d_idx = (D == 32) ? 1 : ((D == 16) ? 0 : -1);
  if (d_idx < 0) throw std::invalid_argument("TriAttnMWBwd: head_dim must be 16 or 32");
  const int v_idx = std::clamp(dq_var, 0, 3);
  const int q_idx = dkv_q16 ? 1 : 0;
  const int sw_idx = dkv_swiz ? 1 : 0;
  const int w_idx = dkv_w8 ? 1 : 0;
  static MwBwdKernelSet cache[2][3][4][2][2][2];
  static bool ready[2][3][4][2][2][2] = {};
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  if (!ready[d_idx][mode][v_idx][q_idx][sw_idx][w_idx]) {
    auto& dev = mx::metal::device(s.device);
    const std::string lib_name = "fbc_mw_bwd_v3_d" + std::to_string(D) +
                                 "_m" + std::to_string(mode) +
                                 "_v" + std::to_string(v_idx) +
                                 "_q" + std::to_string(q_idx) +
                                 "_sw" + std::to_string(sw_idx) +
                                 "_w" + std::to_string(w_idx);
    mx::CompileOptions opts;
    opts.math_mode = mx::MathMode::Safe;
    MTL::Library* lib = dev.get_library(
        lib_name, opts, [D, mode, v_idx, q_idx, sw_idx, w_idx]() {
          std::string src = MakeMwBwdLibrarySource(D, mode, v_idx, q_idx != 0, w_idx != 0);
          const std::string ph = "/*SWIZ_PLACEHOLDER*/";
          const size_t pos = src.find(ph);
          if (pos != std::string::npos) src.replace(pos, ph.size(), sw_idx ? "true" : "false");
          return src;
        });
    auto& ks = cache[d_idx][mode][v_idx][q_idx][sw_idx][w_idx];
    if (mode != 2) ks.drow = dev.get_kernel("mw_bwd_drow", lib);
    ks.dq = dev.get_kernel("mw_bwd_dq", lib);
    ks.dkv = dev.get_kernel("mw_bwd_dkv", lib);
    LogPsoInfo((lib_name + ":mw_bwd_dq").c_str(), ks.dq);
    LogPsoInfo((lib_name + ":mw_bwd_dkv").c_str(), ks.dkv);
    ready[d_idx][mode][v_idx][q_idx][sw_idx][w_idx] = true;
  }
  return cache[d_idx][mode][v_idx][q_idx][sw_idx][w_idx];
}

class TriAttnMwBwdPrimitive : public mx::Primitive {
 public:
  TriAttnMwBwdPrimitive(mx::Stream s, int mode, int T, int B, int N, int H, int D,
                        int C, int nslabs, float scale, bool write_dgp,
                        int dq_var, bool dkv_q16, bool dkv_swiz, bool dkv_w8)
      : mx::Primitive(s), mode_(mode), T_(T), B_(B), N_(N), H_(H), D_(D), C_(C),
        nslabs_(nslabs), scale_(scale), write_dgp_(write_dgp),
        dq_var_(dq_var), dkv_q16_(dkv_q16), dkv_swiz_(dkv_swiz), dkv_w8_(dkv_w8) {}

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("TriAttnMwBwdPrimitive requires Metal GPU");
  }

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool align_copied = false;
    auto align8 = [&](const mx::array& a) {
      return AlignInEncoder(enc, stream(), a, 8, temps, &align_copied);
    };

    const int N_pad = (N_ + 3) & ~3;
    const auto& zks = GetZcKernelSet(stream(), D_);
    const auto& ks = GetMwBwdKernelSet(stream(), D_, mode_, dq_var_, dkv_q16_, dkv_swiz_, dkv_w8_);
    auto* raw = enc.get_command_encoder();

    mx::array Drow({T_, B_, H_, N_}, mx::float32, nullptr, {});
    Drow.set_data(mx::allocator::malloc(Drow.nbytes()));
    mx::array dBslab({T_, nslabs_, H_, N_, N_pad}, mx::float32, nullptr, {});
    dBslab.set_data(mx::allocator::malloc(dBslab.nbytes()));
    const int drow_rows = (256 / (D_ / 4));
    const long drow_tgs = (long(T_) * long(B_) * long(N_) * long(H_) + drow_rows - 1) / drow_rows;
    const int tb_total = T_ * B_;
    const int qt_span = MwBwdQt(D_, dq_var_) * 16;
    const int nq_blk = (N_ + qt_span - 1) / qt_span;
    const int dkv_span = dkv_w8_ ? 128 : 64;
    const int dkv_threads = dkv_w8_ ? 256 : 128;
    const int nk_tgs = (N_ + dkv_span - 1) / dkv_span;
    const int nb16 = (N_pad + 15) / 16;

    if (mode_ == 0) {
      // inputs: Q, K, V, Y, L, G, mask, bias; outputs: dQ, dK, dV, dBias
      mx::array Q = align8(inputs[0]), K = align8(inputs[1]), V = align8(inputs[2]);
      mx::array Y = align8(inputs[3]), L = align8(inputs[4]), G = align8(inputs[5]);
      const auto& mask = inputs[6];
      const auto& bias = inputs[7];
      if (align_copied) enc.barrier();
      auto& dQ = outputs[0]; auto& dK = outputs[1]; auto& dV = outputs[2]; auto& dBias = outputs[3];
      dQ.set_data(mx::allocator::malloc(dQ.nbytes()));
      dK.set_data(mx::allocator::malloc(dK.nbytes()));
      dV.set_data(mx::allocator::malloc(dV.nbytes()));
      dBias.set_data(mx::allocator::malloc(dBias.nbytes()));
      const bool bias_mis = (bias.offset() & 7) != 0;
      const bool need_bp = (N_pad != N_) || bias_mis;
      const int bt_dim = bias.shape(0);
      mx::array biasT({bt_dim, H_, N_, N_pad}, mx::bfloat16, nullptr, {});
      biasT.set_data(mx::allocator::malloc(biasT.nbytes()));
      mx::array biasP = need_bp ? mx::array({bt_dim, H_, N_, N_pad}, mx::bfloat16, nullptr, {})
                                : mx::array({4}, mx::bfloat16, nullptr, {});
      biasP.set_data(mx::allocator::malloc(biasP.nbytes()));
      const MwBwdParams p{
          T_, B_, N_, N_pad, H_, 0, nslabs_, 1.0f,
          mask.shape(0) == 1 ? 1 : 0, mask.shape(1) == 1 ? 1 : 0,
          bt_dim == 1 ? 1 : 0, 1,
          (mask.offset() & 7) == 0 ? 1 : 0, need_bp ? 1 : 0};
      const FlashBwdParams zp{
          T_, B_, N_, N_pad, H_, nslabs_,
          p.mask_t_one, p.mask_b_one, p.bias_t_one, p.gb_t_one,
          p.mask_aligned4, p.write_bias_p};

      MtlSetPso(raw, ks.drow);
      enc.set_input_array(G, 0);
      enc.set_input_array(Y, 1);
      enc.set_output_array(Drow, 2);
      MtlSetBytes(raw, &p, sizeof(p), 3);
      enc.dispatch_threadgroups(MTL::Size(drow_tgs, 1, 1), MTL::Size(256, 1, 1));

      MtlSetPso(raw, zks.biast);
      enc.set_input_array(bias, 0);
      enc.set_output_array(biasT, 1);
      enc.set_output_array(biasP, 2);
      MtlSetBytes(raw, &zp, sizeof(zp), 3);
      enc.dispatch_threadgroups(MTL::Size(nb16, nb16, bt_dim * H_), MTL::Size(16, 16, 1));
      enc.barrier();

      MtlSetPso(raw, ks.dq);
      enc.set_input_array(Q, 0);
      enc.set_input_array(K, 1);
      enc.set_input_array(V, 2);
      enc.set_input_array(G, 3);
      enc.set_input_array(L, 4);
      enc.set_input_array(Drow, 5);
      enc.set_input_array(mask, 6);
      enc.set_input_array(need_bp ? biasP : bias, 7);
      enc.set_output_array(dQ, 8);
      enc.set_output_array(dBslab, 9);
      MtlSetBytes(raw, &p, sizeof(p), 10);
      enc.dispatch_threadgroups(MTL::Size(T_ * nslabs_, H_, nq_blk), MTL::Size(256, 1, 1));
      enc.barrier();

      MtlSetPso(raw, ks.dkv);
      enc.set_input_array(Q, 0);
      enc.set_input_array(K, 1);
      enc.set_input_array(V, 2);
      enc.set_input_array(G, 3);
      enc.set_input_array(L, 4);
      enc.set_input_array(Drow, 5);
      enc.set_input_array(mask, 6);
      enc.set_input_array(biasT, 7);
      enc.set_output_array(dK, 8);
      enc.set_output_array(dV, 9);
      MtlSetBytes(raw, &p, sizeof(p), 10);
      enc.dispatch_threadgroups(
          dkv_swiz_ ? MTL::Size(B_, H_, T_ * nk_tgs) : MTL::Size(nk_tgs, H_, tb_total),
          MTL::Size(dkv_threads, 1, 1));
      enc.barrier();

      const long plane4 = long(H_) * long(N_) * long(N_pad >> 2);
      const long red_tgs = (plane4 + 255) / 256;
      MtlSetPso(raw, zks.db);
      enc.set_input_array(dBslab, 0);
      enc.set_output_array(dBias, 1);
      MtlSetBytes(raw, &zp, sizeof(zp), 2);
      enc.dispatch_threadgroups(MTL::Size(red_tgs, T_, 1), MTL::Size(256, 1, 1));
      enc.add_temporary(std::move(biasT));
      enc.add_temporary(std::move(biasP));
    } else if (mode_ == 1) {
      // inputs: QKVG, gb, Y_gated, L, G_out, mask, bias; outputs: dQKVG, dBias
      mx::array QKVG = align8(inputs[0]), gb = align8(inputs[1]);
      mx::array Y_gated = align8(inputs[2]), L = align8(inputs[3]), G_out = align8(inputs[4]);
      const auto& mask = inputs[5];
      const auto& bias = inputs[6];
      if (align_copied) enc.barrier();
      auto& dQKVG = outputs[0]; auto& dBias = outputs[1];
      dQKVG.set_data(mx::allocator::malloc(dQKVG.nbytes()));
      dBias.set_data(mx::allocator::malloc(dBias.nbytes()));
      mx::array G_attn({T_, B_, N_, H_, D_}, mx::bfloat16, nullptr, {});
      G_attn.set_data(mx::allocator::malloc(G_attn.nbytes()));
      const bool bias_mis = (bias.offset() & 7) != 0;
      const bool need_bp = (N_pad != N_) || bias_mis;
      const int bt_dim = bias.shape(0);
      mx::array biasT({bt_dim, H_, N_, N_pad}, mx::bfloat16, nullptr, {});
      biasT.set_data(mx::allocator::malloc(biasT.nbytes()));
      mx::array biasP = need_bp ? mx::array({bt_dim, H_, N_, N_pad}, mx::bfloat16, nullptr, {})
                                : mx::array({4}, mx::bfloat16, nullptr, {});
      biasP.set_data(mx::allocator::malloc(biasP.nbytes()));
      const MwBwdParams p{
          T_, B_, N_, N_pad, H_, 0, nslabs_, 1.0f,
          mask.shape(0) == 1 ? 1 : 0, mask.shape(1) == 1 ? 1 : 0,
          bt_dim == 1 ? 1 : 0, gb.shape(0) == 1 ? 1 : 0,
          (mask.offset() & 7) == 0 ? 1 : 0, need_bp ? 1 : 0};
      const FlashBwdParams zp{
          T_, B_, N_, N_pad, H_, nslabs_,
          p.mask_t_one, p.mask_b_one, p.bias_t_one, p.gb_t_one,
          p.mask_aligned4, p.write_bias_p};

      MtlSetPso(raw, ks.drow);
      enc.set_input_array(G_out, 0);
      enc.set_input_array(Y_gated, 1);
      enc.set_input_array(QKVG, 2);
      enc.set_input_array(gb, 3);
      enc.set_output_array(Drow, 4);
      enc.set_output_array(G_attn, 5);
      enc.set_output_array(dQKVG, 6);
      MtlSetBytes(raw, &p, sizeof(p), 7);
      enc.dispatch_threadgroups(MTL::Size(drow_tgs, 1, 1), MTL::Size(256, 1, 1));

      MtlSetPso(raw, zks.biast);
      enc.set_input_array(bias, 0);
      enc.set_output_array(biasT, 1);
      enc.set_output_array(biasP, 2);
      MtlSetBytes(raw, &zp, sizeof(zp), 3);
      enc.dispatch_threadgroups(MTL::Size(nb16, nb16, bt_dim * H_), MTL::Size(16, 16, 1));
      enc.barrier();

      MtlSetPso(raw, ks.dq);
      enc.set_input_array(QKVG, 0);
      enc.set_input_array(G_attn, 1);
      enc.set_input_array(L, 2);
      enc.set_input_array(Drow, 3);
      enc.set_input_array(mask, 4);
      enc.set_input_array(need_bp ? biasP : bias, 5);
      enc.set_output_array(dQKVG, 6);
      enc.set_output_array(dBslab, 7);
      MtlSetBytes(raw, &p, sizeof(p), 8);
      enc.dispatch_threadgroups(MTL::Size(T_ * nslabs_, H_, nq_blk), MTL::Size(256, 1, 1));
      enc.barrier();

      MtlSetPso(raw, ks.dkv);
      enc.set_input_array(QKVG, 0);
      enc.set_input_array(G_attn, 1);
      enc.set_input_array(L, 2);
      enc.set_input_array(Drow, 3);
      enc.set_input_array(mask, 4);
      enc.set_input_array(biasT, 5);
      enc.set_output_array(dQKVG, 6);
      MtlSetBytes(raw, &p, sizeof(p), 7);
      enc.dispatch_threadgroups(
          dkv_swiz_ ? MTL::Size(B_, H_, T_ * nk_tgs) : MTL::Size(nk_tgs, H_, tb_total),
          MTL::Size(dkv_threads, 1, 1));
      enc.barrier();

      const long plane4 = long(H_) * long(N_) * long(N_pad >> 2);
      const long red_tgs = (plane4 + 255) / 256;
      MtlSetPso(raw, zks.db);
      enc.set_input_array(dBslab, 0);
      enc.set_output_array(dBias, 1);
      MtlSetBytes(raw, &zp, sizeof(zp), 2);
      enc.dispatch_threadgroups(MTL::Size(red_tgs, T_, 1), MTL::Size(256, 1, 1));
      enc.add_temporary(std::move(G_attn));
      enc.add_temporary(std::move(biasT));
      enc.add_temporary(std::move(biasP));
    } else {
      // mode_ == 2 (QkvFgBwd): inputs G_out, Y_gated, normed, qkv, w_g, gb, L, mask, bias
      mx::array G_out = align8(inputs[0]), Y_gated = align8(inputs[1]);
      mx::array normed = align8(inputs[2]), qkv = align8(inputs[3]);
      mx::array w_g = align8(inputs[4]), gb = align8(inputs[5]), L = align8(inputs[6]);
      const auto& mask = inputs[7];
      const auto& bias = inputs[8];
      if (align_copied) enc.barrier();
      auto& d_normed_g = outputs[0]; auto& d_qkv = outputs[1]; auto& d_bias = outputs[2];
      d_normed_g.set_data(mx::allocator::malloc(d_normed_g.nbytes()));
      d_qkv.set_data(mx::allocator::malloc(d_qkv.nbytes()));
      d_bias.set_data(mx::allocator::malloc(d_bias.nbytes()));
      mx::array dummy_dgp({4}, mx::bfloat16, nullptr, {});
      mx::array* dgp_ptr = &dummy_dgp;
      if (write_dgp_) {
        outputs[3].set_data(mx::allocator::malloc(outputs[3].nbytes()));
        dgp_ptr = &outputs[3];
      } else {
        dummy_dgp.set_data(mx::allocator::malloc(dummy_dgp.nbytes()));
      }
      mx::array G_attn({T_, B_, N_, H_, D_}, mx::bfloat16, nullptr, {});
      G_attn.set_data(mx::allocator::malloc(G_attn.nbytes()));
      const bool bias_mis = (bias.offset() & 7) != 0;
      const bool need_bp = (N_pad != N_) || bias_mis;
      const int bt_dim = bias.shape(0);
      mx::array biasT({bt_dim, H_, N_, N_pad}, mx::bfloat16, nullptr, {});
      biasT.set_data(mx::allocator::malloc(biasT.nbytes()));
      mx::array biasP = need_bp ? mx::array({bt_dim, H_, N_, N_pad}, mx::bfloat16, nullptr, {})
                                : mx::array({4}, mx::bfloat16, nullptr, {});
      biasP.set_data(mx::allocator::malloc(biasP.nbytes()));
      const QkvFgBwdParams fp{
          T_, B_, N_, N_pad, H_, C_, nslabs_, scale_,
          mask.shape(0) == 1 ? 1 : 0, mask.shape(1) == 1 ? 1 : 0,
          bt_dim == 1 ? 1 : 0, gb.shape(0) == 1 ? 1 : 0,
          (mask.offset() & 7) == 0 ? 1 : 0, need_bp ? 1 : 0,
          write_dgp_ ? 1 : 0};
      const MwBwdParams p{
          T_, B_, N_, N_pad, H_, C_, nslabs_, scale_,
          fp.mask_t_one, fp.mask_b_one, fp.bias_t_one, fp.gb_t_one,
          fp.mask_aligned4, fp.write_bias_p};
      const FlashBwdParams zp{
          T_, B_, N_, N_pad, H_, nslabs_,
          p.mask_t_one, p.mask_b_one, p.bias_t_one, p.gb_t_one,
          p.mask_aligned4, p.write_bias_p};
      const auto& fg_ks = GetQkvFgBwdKernelSet(stream(), D_, QkvFgBwdSwizEnabled());
      const int m_tgs = (N_ + 63) / 64;
      MtlSetPso(raw, fg_ks.drow_dn);
      enc.set_input_array(G_out, 0);
      enc.set_input_array(Y_gated, 1);
      enc.set_input_array(normed, 2);
      enc.set_input_array(w_g, 3);
      enc.set_input_array(gb, 4);
      enc.set_output_array(Drow, 5);
      enc.set_output_array(G_attn, 6);
      enc.set_output_array(d_normed_g, 7);
      enc.set_output_array(*dgp_ptr, 8);
      MtlSetBytes(raw, &fp, sizeof(fp), 9);
      enc.dispatch_threadgroups(MTL::Size(m_tgs, tb_total, 1), MTL::Size(128, 1, 1));

      MtlSetPso(raw, zks.biast);
      enc.set_input_array(bias, 0);
      enc.set_output_array(biasT, 1);
      enc.set_output_array(biasP, 2);
      MtlSetBytes(raw, &zp, sizeof(zp), 3);
      enc.dispatch_threadgroups(MTL::Size(nb16, nb16, bt_dim * H_), MTL::Size(16, 16, 1));
      enc.barrier();

      MtlSetPso(raw, ks.dq);
      enc.set_input_array(qkv, 0);
      enc.set_input_array(G_attn, 1);
      enc.set_input_array(L, 2);
      enc.set_input_array(Drow, 3);
      enc.set_input_array(mask, 4);
      enc.set_input_array(need_bp ? biasP : bias, 5);
      enc.set_output_array(d_qkv, 6);
      enc.set_output_array(dBslab, 7);
      MtlSetBytes(raw, &p, sizeof(p), 8);
      enc.dispatch_threadgroups(MTL::Size(T_ * nslabs_, H_, nq_blk), MTL::Size(256, 1, 1));
      enc.barrier();

      MtlSetPso(raw, ks.dkv);
      enc.set_input_array(qkv, 0);
      enc.set_input_array(G_attn, 1);
      enc.set_input_array(L, 2);
      enc.set_input_array(Drow, 3);
      enc.set_input_array(mask, 4);
      enc.set_input_array(biasT, 5);
      enc.set_output_array(d_qkv, 6);
      MtlSetBytes(raw, &p, sizeof(p), 7);
      enc.dispatch_threadgroups(
          dkv_swiz_ ? MTL::Size(B_, H_, T_ * nk_tgs) : MTL::Size(nk_tgs, H_, tb_total),
          MTL::Size(dkv_threads, 1, 1));
      enc.barrier();

      const long plane4 = long(H_) * long(N_) * long(N_pad >> 2);
      const long red_tgs = (plane4 + 255) / 256;
      MtlSetPso(raw, zks.db);
      enc.set_input_array(dBslab, 0);
      enc.set_output_array(d_bias, 1);
      MtlSetBytes(raw, &zp, sizeof(zp), 2);
      enc.dispatch_threadgroups(MTL::Size(red_tgs, T_, 1), MTL::Size(256, 1, 1));
      if (!write_dgp_) enc.add_temporary(std::move(dummy_dgp));
      enc.add_temporary(std::move(G_attn));
      enc.add_temporary(std::move(biasT));
      enc.add_temporary(std::move(biasP));
    }

    enc.add_temporary(std::move(Drow));
    enc.add_temporary(std::move(dBslab));
    for (auto& tmp : temps) enc.add_temporary(std::move(tmp));
  }

  const char* name() const override { return "FlashTriAttnMwBwd"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const TriAttnMwBwdPrimitive*>(&other);
    return o && mode_ == o->mode_ && T_ == o->T_ && B_ == o->B_ && N_ == o->N_ &&
           H_ == o->H_ && D_ == o->D_ && C_ == o->C_ && nslabs_ == o->nslabs_ &&
           scale_ == o->scale_ && write_dgp_ == o->write_dgp_ &&
           dq_var_ == o->dq_var_ && dkv_q16_ == o->dkv_q16_ &&
           dkv_swiz_ == o->dkv_swiz_ && dkv_w8_ == o->dkv_w8_;
  }

 private:
  int mode_, T_, B_, N_, H_, D_, C_, nslabs_;
  float scale_;
  bool write_dgp_;
  int dq_var_;
  bool dkv_q16_, dkv_swiz_, dkv_w8_;
};

std::vector<mx::array> RunTriAttnMwFwdQkv(
    const mx::array& Q, const mx::array& K, const mx::array& V,
    const mx::array& mask, const mx::array& bias,
    int T, int B, int N, int H, int D, bool batched) {
  auto q5 = batched ? Q : mx::reshape(Q, {1, B, N, H, D});
  auto k5 = batched ? K : mx::reshape(K, {1, B, N, H, D});
  auto v5 = batched ? V : mx::reshape(V, {1, B, N, H, D});
  auto m5 = batched ? mask : mx::reshape(mask, {1, mask.shape(0), 1, 1, N});
  auto b4 = batched ? bias : mx::reshape(bias, {1, H, N, N});
  auto prim = std::make_shared<TriAttnMwFwdPrimitive>(
      mx::default_stream(mx::Device::gpu), /*mode=*/0, T, B, N, H, D, 0, 1.0f,
      true, MwFwdUse32(), MwFwdUseSpec());
  auto outs = mx::array::make_arrays(
      {{T, B, N, H, D}, {T, B, H, N, 2}}, {mx::bfloat16, mx::float32},
      prim, {q5, k5, v5, m5, b4});
  if (batched) return outs;
  return {mx::reshape(outs[0], {B, N, H, D}), mx::reshape(outs[1], {B, H, N, 2})};
}

std::vector<mx::array> RunTriAttnMwFwdQkvg(
    const mx::array& QKVG, const mx::array& gb,
    const mx::array& mask, const mx::array& bias,
    int T, int B, int N, int H, int D, bool batched) {
  auto q6 = batched ? QKVG : mx::reshape(QKVG, {1, B, N, 4, H, D});
  auto g3 = batched ? gb : mx::reshape(gb, {1, H, D});
  auto m5 = batched ? mask : mx::reshape(mask, {1, mask.shape(0), 1, 1, N});
  auto b4 = batched ? bias : mx::reshape(bias, {1, H, N, N});
  auto prim = std::make_shared<TriAttnMwFwdPrimitive>(
      mx::default_stream(mx::Device::gpu), /*mode=*/1, T, B, N, H, D, 0, 1.0f,
      true, MwFwdUse32(), MwFwdUseSpec());
  auto outs = mx::array::make_arrays(
      {{T, B, N, H, D}, {T, B, H, N, 2}}, {mx::bfloat16, mx::float32},
      prim, {q6, g3, m5, b4});
  if (batched) return outs;
  return {mx::reshape(outs[0], {B, N, H, D}), mx::reshape(outs[1], {B, H, N, 2})};
}

// ============================================================================
// Wave M8-2: TriAttn-MW Bwd v2 (D=32: R_W=8, R_B in {2,1}, QT=1, bk_red=16,
//   100% 256-thread scalar dB reduction, SLC-resident S=2 / zero-slab S=1
//   TG-SRAM direct BF16 dBias for N<=256, packed float2(lm_eff, Drow),
//   concurrent dQ || dKV when mode==0 or HD>=64).
// ============================================================================

std::string MakeMwBwdV2LibrarySource(int mode, int rb, int qt_cnt, bool direct_db,
                                     bool db_tg_192, bool dkv_q16,
                                     bool dkv_swiz, bool dkv_w8) {
  const bool has_scale = (mode == 2);
  const int qkv_ld_mul = (mode == 0) ? 1 : ((mode == 1) ? 4 : 3);
  const int rw = (qt_cnt == 2) ? 4 : 8;
  const int b_step = rw * rb;
  const int db_cols = db_tg_192 ? 192 : 256;
  const int dkv_warps = dkv_w8 ? 8 : 4;
  const int dkv_span = dkv_warps * 16;
  const int dkv_shift = dkv_w8 ? 7 : 6;
  const bool eff_direct_db = direct_db && (qt_cnt == 1);
  std::ostringstream ss;
  ss << "using bfloat16_t = bfloat;\n"
     << kNaxHeader << "\n"
     << R"MSL(
struct MwBwdParams {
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
};

inline float mw2_sigmoid_precise(float x) {
  float e = precise::exp(-fabs(x));
  return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}

inline float mw2_pack_lme(float lm, float li) {
  if (!(li > 0.0f)) return INFINITY;
  if (fabs(lm) <= 4096.0f) return fma(lm, kLog2E, -log2(li));
  return NAN;
}
)MSL";

  if (mode == 0) {
    ss << R"MSL(
kernel void mw_bwd_v2_drow(
    const device bf16* G_out [[buffer(0)]],
    const device bf16* Y [[buffer(1)]],
    const device float* L [[buffer(2)]],
    device float2* LDrow [[buffer(3)]],
    constant MwBwdParams& p [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  const uint T = uint(p.T), B = uint(p.B), N = uint(p.N), H = uint(p.H);
  const uint total = T * B * N * H;
  const uint tid = uint(sg) * 32u + uint(lane);
  const uint r_in_tg = tid / 8u;
  const uint rl = tid & 7u;
  const uint idx = tgpig.x * 32u + r_in_tg;
  if (idx >= total) return;
  const uint h = idx % H;
  const uint tbn = idx / H;
  const uint n = tbn % N;
  const uint tb = tbn / N;
  const long base = long(idx) * 32L + long(rl) * 4L;
  bf16x4 go4 = *(const device bf16x4*)(G_out + base);
  bf16x4 y4 = *(const device bf16x4*)(Y + base);
  float v = 0.0f;
  for (short j = 0; j < 4; ++j) v += float(go4[j]) * float(y4[j]);
  v += simd_shuffle_xor(v, ushort(1));
  v += simd_shuffle_xor(v, ushort(2));
  v += simd_shuffle_xor(v, ushort(4));
  if (rl == 0u) {
    long off = (long(tb) * long(H) + long(h)) * long(N) + long(n);
    float2 lv = *(const device float2*)(L + 2L * off);
    LDrow[off] = float2(mw2_pack_lme(lv.x, lv.y), v);
  }
}
)MSL";
  } else if (mode == 1) {
    ss << R"MSL(
kernel void mw_bwd_v2_drow(
    const device bf16* G_out [[buffer(0)]],
    const device bf16* Y_gated [[buffer(1)]],
    const device bf16* QKVG [[buffer(2)]],
    const device bf16* gb [[buffer(3)]],
    const device float* L [[buffer(4)]],
    device float2* LDrow [[buffer(5)]],
    device bf16* G_attn [[buffer(6)]],
    device bf16* dQKVG [[buffer(7)]],
    constant MwBwdParams& p [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  const uint T = uint(p.T), B = uint(p.B), N = uint(p.N), H = uint(p.H);
  const uint total = T * B * N * H;
  const uint tid = uint(sg) * 32u + uint(lane);
  const uint r_in_tg = tid / 8u;
  const uint rl = tid & 7u;
  const uint idx = tgpig.x * 32u + r_in_tg;
  if (idx >= total) return;
  const uint h = idx % H;
  const uint tbn = idx / H;
  const uint n = tbn % N;
  const uint tb = tbn / N;
  const uint gt = p.gb_t_one ? 0u : (tb / B);
  const long col4 = long(rl) * 4L;
  const long base = long(idx) * 32L + col4;
  const long hd = long(H) * 32L;
  const long g_off = long(tbn) * 4L * hd + 3L * hd + long(h) * 32L + col4;
  const long gb_off = (long(gt) * long(H) + long(h)) * 32L + col4;
  bf16x4 go4 = *(const device bf16x4*)(G_out + base);
  bf16x4 yg4 = *(const device bf16x4*)(Y_gated + base);
  bf16x4 gq4 = *(const device bf16x4*)(QKVG + g_off);
  bf16x4 gb4 = *(const device bf16x4*)(gb + gb_off);
  bf16x4 ga4, dg4;
  float v = 0.0f;
  for (short j = 0; j < 4; ++j) {
    float go = float(go4[j]), yg = float(yg4[j]);
    float sg_v = mw2_sigmoid_precise(float(gq4[j]) + float(gb4[j]));
    float p_v = go * yg; v += p_v;
    ga4[j] = bf16(go * sg_v);
    dg4[j] = bf16(p_v * (1.0f - sg_v));
  }
  *(device bf16x4*)(G_attn + base) = ga4;
  *(device bf16x4*)(dQKVG + g_off) = dg4;
  v += simd_shuffle_xor(v, ushort(1));
  v += simd_shuffle_xor(v, ushort(2));
  v += simd_shuffle_xor(v, ushort(4));
  if (rl == 0u) {
    long off = (long(tb) * long(H) + long(h)) * long(N) + long(n);
    float2 lv = *(const device float2*)(L + 2L * off);
    LDrow[off] = float2(mw2_pack_lme(lv.x, lv.y), v);
  }
}
)MSL";
  }

  if (mode == 0) {
    ss << "kernel void mw_bwd_v2_dq(\n"
       << "    const device bf16* Q [[buffer(0)]],\n"
       << "    const device bf16* K [[buffer(1)]],\n"
       << "    const device bf16* V [[buffer(2)]],\n"
       << "    const device bf16* G [[buffer(3)]],\n"
       << "    const device float* L [[buffer(4)]],\n"
       << "    const device float2* LD [[buffer(5)]],\n"
       << "    const device bf16* mask [[buffer(6)]],\n"
       << "    const device bf16* bias [[buffer(7)]],\n"
       << "    device bf16* dQ [[buffer(8)]],\n"
       << (eff_direct_db ? "    device bf16* dBias [[buffer(9)]],\n"
                         : "    device float* dBslab [[buffer(9)]],\n")
       << "    constant MwBwdParams& p [[buffer(10)]],\n";
  } else {
    ss << "kernel void mw_bwd_v2_dq(\n"
       << "    const device bf16* QKV [[buffer(0)]],\n"
       << "    const device bf16* G [[buffer(1)]],\n"
       << "    const device float* L [[buffer(2)]],\n"
       << "    const device float2* LD [[buffer(3)]],\n"
       << "    const device bf16* mask [[buffer(4)]],\n"
       << "    const device bf16* bias [[buffer(5)]],\n"
       << "    device bf16* dQKV [[buffer(6)]],\n"
       << (eff_direct_db ? "    device bf16* dBias [[buffer(7)]],\n"
                         : "    device float* dBslab [[buffer(7)]],\n")
       << "    constant MwBwdParams& p [[buffer(8)]],\n";
  }
  ss << "    uint3 tgpig [[threadgroup_position_in_grid]],\n"
     << "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
     << "    ushort lane [[thread_index_in_simdgroup]]) {\n";
  if (eff_direct_db) {
    ss << "  constexpr int kDbCols = " << db_cols << ";\n"
       << "  threadgroup float qsmem[2048];\n"
       << "  threadgroup float db_tg[16 * kDbCols];\n";
  } else if (qt_cnt == 2) {
    // 2 QT x 2 dbuf x 4 warps x 64 float4 = 16 KiB (exact same SRAM as v1!)
    ss << "  threadgroup float4 qsmem4[2][2][4 * 64];\n";
  } else {
    // 1 QT x 2 dbuf x 8 warps x 64 float4 = 16 KiB double-buffered!
    ss << "  threadgroup float4 qsmem4[2][8 * 64];\n";
  }
  ss << "  const int B = p.B, N = p.N, Np = p.N_pad, H = p.H, S = p.S;\n"
     << "  const int hd = H * 32, ld = " << qkv_ld_mul << " * hd;\n"
     << "  const int z_id = int(tgpig.x), h = int(tgpig.y), q_blk = int(tgpig.z);\n"
     << "  const int q_span = " << (qt_cnt * 16) << ";\n"
     << "  if (q_blk * q_span >= N) return;\n"
     << (qt_cnt == 2 ? "  const int rr = int(sg) >> 1, qt = int(sg) & 1;\n  const int q0 = (q_blk * 2 + qt) * 16;\n  const bool qa_ok = (q0 < N);\n"
                     : "  const int rr = int(sg);\n  const int q0 = q_blk * 16;\n  const bool qa_ok = true;\n")
     << "  const bool qa_full = (q0 + 16 <= N);\n"
     << "  const int r_tid = rr * 32 + int(lane);\n"
     << (eff_direct_db ? "  const int db_row_l = r_tid >> 4, db_col_l = r_tid & 15;\n"
                       : "  const int db_row_l = r_tid >> 2, db_col_l = (r_tid & 3) * 4;\n")
     << "  const short2 sc = nax_coord(lane);\n"
     << "  const int t = z_id / S;\n"
     << "  const int slab = z_id - t * S;\n"
     << "  const long nbg = (long(B) + " << (b_step - 1) << ") / " << b_step << ";\n"
     << "  const long bt = p.bias_t_one ? 0 : long(t);\n"
     << "  const auto bp = bias + (bt * long(H) + long(h)) * long(N) * long(Np);\n";
  if (!eff_direct_db) {
    ss << "  device float* dBp = dBslab + ((long(t) * long(S) + long(slab)) * long(H) + long(h)) * long(N) * long(Np);\n"
       << "  const int db_gr = q0 + db_row_l;\n"
       << "  const bool db_r_ok = qa_ok && (db_gr < N);\n";
  }
  ss << "  const int bg_begin = int((long(slab) * nbg) / long(S));\n"
     << "  const int bg_end = int(((long(slab) + 1) * nbg) / long(S));\n"
     << "  const int ra0 = q0 + sc.y, ra1 = ra0 + 8;\n"
     << "  const bool ra0_in = (ra0 < N), ra1_in = (ra1 < N);\n"
     << "  const auto brow_a0 = bp + long(min(ra0, N - 1)) * long(Np);\n"
     << "  const auto brow_a1 = bp + long(min(ra1, N - 1)) * long(Np);\n"
     << "  const int mask_b_dim = p.mask_b_one ? 1 : B;\n"
     << "  const long mt = p.mask_t_one ? 0 : long(t);\n"
     << "  const bool mask_vec_ok = (p.mask_aligned4 != 0) && ((N & 3) == 0);\n"
     << "  const float lo = -1.0e8f, hi = 1.0e8f;\n"
     << (has_scale ? "  const float scale = p.scale;\n" : "")
     << "  int k_grp = 0;\n"
     << "  for (int bg = bg_begin; bg < bg_end; ++bg) {\n"
     << "    const bool first_bg = (bg == bg_begin);\n"
     << "    bool b_ok[" << rb << "];\n"
     << "    const device bf16* Qp[" << rb << "], *Kp[" << rb << "], *Vp[" << rb << "], *Gp[" << rb << "], *mp[" << rb << "];\n"
     << "    device bf16* dQp[" << rb << "];\n"
     << "    const device float* Lp[" << rb << "];\n"
     << "    frag_bf16 qfa0[" << rb << "], qfa1[" << rb << "], gfa0[" << rb << "], gfa1[" << rb << "];\n"
     << "    frag_f32 dqfa0[" << rb << "], dqfa1[" << rb << "];\n"
     << "    float lme_a[" << rb << "][2], da_a[" << rb << "][2];\n"
     << "    for (short sl = 0; sl < " << rb << "; ++sl) {\n"
     << "      const int b = bg * " << b_step << " + int(sl) * " << rw << " + rr;\n"
     << "      b_ok[sl] = (b < B) && qa_ok;\n"
     << "      const int bc = min(b, B - 1);\n"
     << "      const long tb = long(t) * long(B) + long(bc);\n"
     << "      const long bh_hd = tb * long(N) * long(hd) + long(h) * 32;\n"
     << "      const long bhn_off = (tb * long(H) + long(h)) * long(N);\n"
     << "      const long base_b = tb * long(N) * long(ld) + long(h) * 32;\n";
  if (mode == 0) {
    ss << "      Qp[sl] = Q + base_b; Kp[sl] = K + base_b; Vp[sl] = V + base_b; dQp[sl] = dQ + base_b;\n";
  } else {
    ss << "      Qp[sl] = QKV + base_b; Kp[sl] = Qp[sl] + hd; Vp[sl] = Qp[sl] + 2 * hd; dQp[sl] = dQKV + base_b;\n";
  }
  ss << "      Gp[sl] = G + bh_hd;\n"
     << "      Lp[sl] = L + bhn_off * 2;\n"
     << "      const device float2* LDp = LD + bhn_off;\n"
     << "      const long mb = p.mask_b_one ? 0 : long(bc);\n"
     << "      mp[sl] = mask + (mt * long(mask_b_dim) + mb) * long(N);\n"
     << "      dqfa0[sl] = frag_f32(0.0f); dqfa1[sl] = frag_f32(0.0f);\n"
     << "      if (b_ok[sl]) {\n"
     << "        if (qa_full) {\n"
     << "          load_frag_vec(qfa0[sl], Qp[sl], q0, 0, ld, sc); load_frag_vec(qfa1[sl], Qp[sl], q0, 16, ld, sc);\n"
     << "          load_frag_vec(gfa0[sl], Gp[sl], q0, 0, hd, sc); load_frag_vec(gfa1[sl], Gp[sl], q0, 16, hd, sc);\n"
     << "        } else {\n"
     << "          load_frag_rows(qfa0[sl], Qp[sl], q0, 0, N, ld, sc); load_frag_rows(qfa1[sl], Qp[sl], q0, 16, N, ld, sc);\n"
     << "          load_frag_rows(gfa0[sl], Gp[sl], q0, 0, N, hd, sc); load_frag_rows(gfa1[sl], Gp[sl], q0, 16, N, hd, sc);\n"
     << "        }\n"
     << "      }\n"
     << "      if (b_ok[sl] && ra0_in) { float2 ld0 = LDp[ra0]; lme_a[sl][0] = ld0.x; da_a[sl][0] = ld0.y; }\n"
     << "      else { lme_a[sl][0] = INFINITY; da_a[sl][0] = 0.0f; }\n"
     << "      if (b_ok[sl] && ra1_in) { float2 ld1 = LDp[ra1]; lme_a[sl][1] = ld1.x; da_a[sl][1] = ld1.y; }\n"
     << "      else { lme_a[sl][1] = INFINITY; da_a[sl][1] = 0.0f; }\n"
     << "    }\n"
     << "    for (int k0 = 0; k0 < N; k0 += 16, ++k_grp) {\n";
  if (eff_direct_db) {
    ss << "      threadgroup float* cur_smem = qsmem;\n";
  } else if (qt_cnt == 2) {
    ss << "      threadgroup float4* cur_smem4 = &qsmem4[qt][k_grp & 1][0];\n";
  } else {
    ss << "      threadgroup float4* cur_smem4 = &qsmem4[k_grp & 1][0];\n";
  }
  if (!eff_direct_db) {
    ss << "      const int db_gc = k0 + db_col_l;\n"
       << "      const bool db_vec_ok = " << (qt_cnt == 1 ? "(r_tid < 64) && " : "")
       << "db_r_ok && (db_gc < Np);\n"
       << "      const long db_off = long(db_gr) * long(Np) + long(db_gc);\n";
  }
  ss << "      const bool k_full = (k0 + 16 <= N);\n"
     << "      const int c0b = k0 + sc.x;\n"
     << "      float4 fsv_acc0 = float4(0.0f), fsv_acc1 = float4(0.0f);\n"
     << "      bf16x4 b0v_0 = bf16x4(bf16(0.0f)), b0v_1 = bf16x4(bf16(0.0f));\n"
     << "      if (qa_full && k_full) {\n"
     << "        b0v_0 = *(const device bf16x4*)(brow_a0 + c0b);\n"
     << "        b0v_1 = *(const device bf16x4*)(brow_a1 + c0b);\n"
     << "      }\n"
     << "      for (short sl = 0; sl < " << rb << "; ++sl) {\n"
     << "        if (!b_ok[sl]) continue;\n"
     << "        frag_f32 dp0 = frag_f32(0.0f);\n"
     << "        {\n"
     << "          frag_bf16 v00, v01;\n"
     << "          if (k_full) { load_frag_vec(v00, Vp[sl], k0, 0, ld, sc); load_frag_vec(v01, Vp[sl], k0, 16, ld, sc); }\n"
     << "          else { load_frag_rows(v00, Vp[sl], k0, 0, N, ld, sc); load_frag_rows(v01, Vp[sl], k0, 16, N, ld, sc); }\n"
     << "          nax_mma_16x16x32<true>(dp0, gfa0[sl], gfa1[sl], v00, v01);\n"
     << "        }\n"
     << "        frag_bf16 k00, k01;\n"
     << "        if (k_full) { load_frag_vec(k00, Kp[sl], k0, 0, ld, sc); load_frag_vec(k01, Kp[sl], k0, 16, ld, sc); }\n"
     << "        else { load_frag_rows(k00, Kp[sl], k0, 0, N, ld, sc); load_frag_rows(k01, Kp[sl], k0, 16, N, ld, sc); }\n"
     << "        frag_f32 s0 = frag_f32(0.0f);\n"
     << "        nax_mma_16x16x32<true>(s0, qfa0[sl], qfa1[sl], k00, k01);\n"
     << "        frag_bf16 ds0;\n"
     << "        if (qa_full && k_full) {\n"
     << "          bf16x4 m0v;\n"
     << "          if (mask_vec_ok) m0v = *(const device bf16x4*)(mp[sl] + c0b);\n"
     << "          else { for (short j = 0; j < 4; ++j) m0v[j] = mp[sl][c0b + j]; }\n"
     << "          for (short i = 0; i < 2; ++i) {\n"
     << "            bf16x4 b0v = (i == 0) ? b0v_0 : b0v_1;\n"
     << "            float lme = lme_a[sl][i], di = da_a[sl][i];\n"
     << "            float4 fsv0 = float4(0.0f);\n"
     << "            if (isfinite(lme)) {\n"
     << "              for (short j = 0; j < 4; ++j) {\n"
     << "                float z0 = " << (has_scale ? "fma(s0[i*4+j], scale, float(m0v[j]) + float(b0v[j]))" : "(s0[i*4+j] + float(m0v[j]) + float(b0v[j]))") << ";\n"
     << "                float c0 = clamp(z0, lo, hi); float az0 = fabs(z0);\n"
     << "                float cd0 = (az0 < hi) ? 1.0f : ((az0 == hi) ? 0.5f : 0.0f);\n"
     << "                fsv0[j] = precise::exp2(fma(c0, kLog2E, -lme)) * (dp0[i*4+j] - di) * cd0;\n"
     << "                ds0[i*4+j] = bf16(" << (has_scale ? "fsv0[j] * scale" : "fsv0[j]") << ");\n"
     << "              }\n"
     << "            } else if (isnan(lme)) {\n"
     << "              float2 lv = *(const device float2*)(Lp[sl] + 2 * ((i == 0) ? ra0 : ra1));\n"
     << "              for (short j = 0; j < 4; ++j) {\n"
     << "                float z0 = " << (has_scale ? "fma(s0[i*4+j], scale, float(m0v[j]) + float(b0v[j]))" : "(s0[i*4+j] + float(m0v[j]) + float(b0v[j]))") << ";\n"
     << "                float c0 = clamp(z0, lo, hi); float az0 = fabs(z0);\n"
     << "                float cd0 = (az0 < hi) ? 1.0f : ((az0 == hi) ? 0.5f : 0.0f);\n"
     << "                fsv0[j] = (precise::exp2((c0 - lv.x) * kLog2E) * lv.y) * (dp0[i*4+j] - di) * cd0;\n"
     << "                ds0[i*4+j] = bf16(" << (has_scale ? "fsv0[j] * scale" : "fsv0[j]") << ");\n"
     << "              }\n"
     << "            } else {\n"
     << "              for (short j = 0; j < 4; ++j) ds0[i*4+j] = bf16(0.0f);\n"
     << "            }\n"
     << "            if (i == 0) fsv_acc0 += fsv0; else fsv_acc1 += fsv0;\n"
     << "          }\n"
     << "        } else {\n"
     << "          for (short i = 0; i < 2; ++i) {\n"
     << "            bool rok = (i == 0) ? ra0_in : ra1_in;\n"
     << "            int ra = (i == 0) ? ra0 : ra1;\n"
     << "            const auto brow = (i == 0) ? brow_a0 : brow_a1;\n"
     << "            float lme = lme_a[sl][i], di = da_a[sl][i];\n"
     << "            float4 fsv0 = float4(0.0f);\n"
     << "            for (short j = 0; j < 4; ++j) {\n"
     << "              int col = c0b + j;\n"
     << "              if (rok && col < N && !isinf(lme)) {\n"
     << "                float z0 = " << (has_scale ? "fma(s0[i*4+j], scale, float(mp[sl][col]) + float(brow[col]))" : "(s0[i*4+j] + float(mp[sl][col]) + float(brow[col]))") << ";\n"
     << "                float c0 = clamp(z0, lo, hi); float az0 = fabs(z0);\n"
     << "                float cd0 = (az0 < hi) ? 1.0f : ((az0 == hi) ? 0.5f : 0.0f);\n"
     << "                float pv = isfinite(lme) ? precise::exp2(fma(c0, kLog2E, -lme)) : (precise::exp2((c0 - Lp[sl][2*ra]) * kLog2E) * Lp[sl][2*ra+1]);\n"
     << "                fsv0[j] = pv * (dp0[i*4+j] - di) * cd0;\n"
     << "              }\n"
     << "              ds0[i*4+j] = bf16(" << (has_scale ? "fsv0[j] * scale" : "fsv0[j]") << ");\n"
     << "            }\n"
     << "            if (i == 0) fsv_acc0 += fsv0; else fsv_acc1 += fsv0;\n"
     << "          }\n"
     << "        }\n"
     << "        nax_mma_16x32x16<false>(dqfa0[sl], dqfa1[sl], ds0, k00, k01);\n"
     << "      }\n";
  if (eff_direct_db) {
    ss << "      {\n"
       << "        int off0 = rr * 256 + sc.y * 16 + sc.x;\n"
       << "        int off1 = off0 + 8 * 16;\n"
       << "        for (short j = 0; j < 4; ++j) {\n"
       << "          cur_smem[off0 + j] = fsv_acc0[j];\n"
       << "          cur_smem[off1 + j] = fsv_acc1[j];\n"
       << "        }\n"
       << "      }\n"
       << "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "      float s01 = cur_smem[r_tid] + cur_smem[r_tid + 256];\n"
       << "      float s23 = cur_smem[r_tid + 512] + cur_smem[r_tid + 768];\n"
       << "      float s45 = cur_smem[r_tid + 1024] + cur_smem[r_tid + 1280];\n"
       << "      float s67 = cur_smem[r_tid + 1536] + cur_smem[r_tid + 1792];\n"
       << "      float sum = (s01 + s23) + (s45 + s67);\n"
       << "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "      int gc = k0 + db_col_l;\n"
       << "      if (gc < N) {\n"
       << "        int tg_idx = db_row_l * kDbCols + gc;\n"
       << "        if (first_bg) db_tg[tg_idx] = sum; else db_tg[tg_idx] += sum;\n"
       << "      }\n";
  } else if (qt_cnt == 2) {
    ss << "      cur_smem4[rr * 64 + sc.y * 4 + (sc.x >> 2)] = fsv_acc0;\n"
       << "      cur_smem4[rr * 64 + (sc.y + 8) * 4 + (sc.x >> 2)] = fsv_acc1;\n"
       << "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "      if (r_tid < 64 && db_vec_ok) {\n"
       << "        float4 sum = (cur_smem4[r_tid] + cur_smem4[r_tid + 64]) + (cur_smem4[r_tid + 128] + cur_smem4[r_tid + 192]);\n"
       << "        *(device float4*)(dBp + db_off) = first_bg ? sum : (*(const device float4*)(dBp + db_off) + sum);\n"
       << "      }\n";
  } else {
    ss << "      cur_smem4[rr * 64 + sc.y * 4 + (sc.x >> 2)] = fsv_acc0;\n"
       << "      cur_smem4[rr * 64 + (sc.y + 8) * 4 + (sc.x >> 2)] = fsv_acc1;\n"
       << "      threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "      if (db_vec_ok) {\n"
       << "        float4 s01 = cur_smem4[r_tid] + cur_smem4[r_tid + 64];\n"
       << "        float4 s23 = cur_smem4[r_tid + 128] + cur_smem4[r_tid + 192];\n"
       << "        float4 s45 = cur_smem4[r_tid + 256] + cur_smem4[r_tid + 320];\n"
       << "        float4 s67 = cur_smem4[r_tid + 384] + cur_smem4[r_tid + 448];\n"
       << "        float4 sum = (s01 + s23) + (s45 + s67);\n"
       << "        *(device float4*)(dBp + db_off) = first_bg ? sum : (*(const device float4*)(dBp + db_off) + sum);\n"
       << "      }\n";
  }
  ss << "    }\n"
     << "    for (short sl = 0; sl < " << rb << "; ++sl) {\n"
     << "      if (b_ok[sl]) {\n"
     << "        store_frag_rows(dqfa0[sl], dQp[sl], q0, 0, N, ld, sc);\n"
     << "        store_frag_rows(dqfa1[sl], dQp[sl], q0, 16, N, ld, sc);\n"
     << "      }\n"
     << "    }\n"
     << "  }\n";
  if (eff_direct_db) {
    ss << "  int db_gr = q0 + db_row_l;\n"
       << "  if (db_gr < N) {\n"
       << "    device bf16* db_row = dBias + ((long(t) * long(H) + long(h)) * long(N) + long(db_gr)) * long(N);\n"
       << "    for (int k0 = 0; k0 < N; k0 += 16) {\n"
       << "      int gc = k0 + db_col_l;\n"
       << "      if (gc < N) db_row[gc] = bf16(db_tg[db_row_l * kDbCols + gc]);\n"
       << "    }\n"
       << "  }\n";
  }
  ss << "}\n\n";

  if (mode == 0) {
    ss << "kernel void mw_bwd_v2_dkv(\n"
       << "    const device bf16* Q [[buffer(0)]],\n"
       << "    const device bf16* K [[buffer(1)]],\n"
       << "    const device bf16* V [[buffer(2)]],\n"
       << "    const device bf16* G [[buffer(3)]],\n"
       << "    const device float* L [[buffer(4)]],\n"
       << "    const device float2* LD [[buffer(5)]],\n"
       << "    const device bf16* mask [[buffer(6)]],\n"
       << "    const device bf16* biasT [[buffer(7)]],\n"
       << "    device bf16* dK [[buffer(8)]],\n"
       << "    device bf16* dV [[buffer(9)]],\n"
       << "    constant MwBwdParams& p [[buffer(10)]],\n";
  } else {
    ss << "kernel void mw_bwd_v2_dkv(\n"
       << "    const device bf16* QKV [[buffer(0)]],\n"
       << "    const device bf16* G [[buffer(1)]],\n"
       << "    const device float* L [[buffer(2)]],\n"
       << "    const device float2* LD [[buffer(3)]],\n"
       << "    const device bf16* mask [[buffer(4)]],\n"
       << "    const device bf16* biasT [[buffer(5)]],\n"
       << "    device bf16* dQKV [[buffer(6)]],\n"
       << "    constant MwBwdParams& p [[buffer(7)]],\n";
  }
  ss << "    uint3 tgpig [[threadgroup_position_in_grid]],\n"
     << "    ushort sg [[simdgroup_index_in_threadgroup]],\n"
     << "    ushort lane [[thread_index_in_simdgroup]]) {\n"
     << "  const int B = p.B, N = p.N, Np = p.N_pad, H = p.H;\n"
     << "  const int hd = H * 32, ld = " << qkv_ld_mul << " * hd;\n"
     << "  const int nk_tgs = (N + " << (dkv_span - 1) << ") >> " << dkv_shift << ";\n"
     << (dkv_swiz ? "  int b = int(tgpig.x), h = int(tgpig.y), tk = int(tgpig.z);\n  int t = tk / nk_tgs, k_blk = tk - t * nk_tgs;\n"
                  : "  int k_blk = int(tgpig.x), h = int(tgpig.y), tb_i = int(tgpig.z);\n  int t = tb_i / B, b = tb_i - t * B;\n")
     << "  const int k0 = (k_blk * " << dkv_warps << " + int(sg)) * 16;\n"
     << "  if (k0 >= N) return;\n"
     << "  const bool k_full = (k0 + 16 <= N);\n"
     << "  const short2 sc = nax_coord(lane);\n"
     << "  const long tb = long(t) * long(B) + long(b);\n"
     << "  const long bh_hd = tb * long(N) * long(hd) + long(h) * 32;\n"
     << "  const long bhn_off = (tb * long(H) + long(h)) * long(N);\n"
     << "  const long base_b = tb * long(N) * long(ld) + long(h) * 32;\n";
  if (mode == 0) {
    ss << "  const device bf16* Qp = Q + base_b, *Kp = K + base_b, *Vp = V + base_b;\n"
       << "  device bf16* dKp = dK + base_b, *dVp = dV + base_b;\n";
  } else {
    ss << "  const device bf16* Qp = QKV + base_b, *Kp = Qp + hd, *Vp = Qp + 2 * hd;\n"
       << "  device bf16* dKp = dQKV + base_b + hd, *dVp = dQKV + base_b + 2 * hd;\n";
  }
  ss << "  const device bf16* Gp = G + bh_hd;\n"
     << "  const device float* Lp = L + bhn_off * 2;\n"
     << "  const device float2* LDp = LD + bhn_off;\n"
     << "  const int mask_b_dim = p.mask_b_one ? 1 : B;\n"
     << "  const long mt = p.mask_t_one ? 0 : long(t);\n"
     << "  const long mb = p.mask_b_one ? 0 : long(b);\n"
     << "  const device bf16* mp = mask + (mt * long(mask_b_dim) + mb) * long(N);\n"
     << "  const long bt = p.bias_t_one ? 0 : long(t);\n"
     << "  const auto btp = biasT + (bt * long(H) + long(h)) * long(N) * long(Np);\n"
     << "  const int kr0 = k0 + sc.y, kr1 = kr0 + 8;\n"
     << "  const bool kr0ok = (kr0 < N), kr1ok = (kr1 < N);\n"
     << "  float mk[2] = {kr0ok ? float(mp[kr0]) : 0.0f, kr1ok ? float(mp[kr1]) : 0.0f};\n"
     << "  const auto btrow0 = btp + long(min(kr0, N - 1)) * long(Np);\n"
     << "  const auto btrow1 = btp + long(min(kr1, N - 1)) * long(Np);\n"
     << "  frag_bf16 kf0, vf0, kf1, vf1;\n"
     << "  if (k_full) {\n"
     << "    load_frag_vec(kf0, Kp, k0, 0, ld, sc); load_frag_vec(vf0, Vp, k0, 0, ld, sc);\n"
     << "    load_frag_vec(kf1, Kp, k0, 16, ld, sc); load_frag_vec(vf1, Vp, k0, 16, ld, sc);\n"
     << "  } else {\n"
     << "    load_frag_rows(kf0, Kp, k0, 0, N, ld, sc); load_frag_rows(vf0, Vp, k0, 0, N, ld, sc);\n"
     << "    load_frag_rows(kf1, Kp, k0, 16, N, ld, sc); load_frag_rows(vf1, Vp, k0, 16, N, ld, sc);\n"
     << "  }\n"
     << "  frag_f32 dkf0 = frag_f32(0.0f), dvf0 = frag_f32(0.0f), dkf1 = frag_f32(0.0f), dvf1 = frag_f32(0.0f);\n"
     << "  const float lo = -1.0e8f, hi = 1.0e8f;\n"
     << (has_scale ? "  const float scale = p.scale;\n" : "");
  if (dkv_q16) {
    ss << "  for (int q0 = 0; q0 < N; q0 += 16) {\n"
       << "    const bool q_full = (q0 + 16 <= N);\n"
       << "    frag_bf16 q00, q01, g00, g01;\n"
       << "    if (q_full) {\n"
       << "      load_frag_vec(g00, Gp, q0, 0, hd, sc); load_frag_vec(g01, Gp, q0, 16, hd, sc);\n"
       << "      load_frag_vec(q00, Qp, q0, 0, ld, sc); load_frag_vec(q01, Qp, q0, 16, ld, sc);\n"
       << "    } else {\n"
       << "      load_frag_rows(g00, Gp, q0, 0, N, hd, sc); load_frag_rows(g01, Gp, q0, 16, N, hd, sc);\n"
       << "      load_frag_rows(q00, Qp, q0, 0, N, ld, sc); load_frag_rows(q01, Qp, q0, 16, N, ld, sc);\n"
       << "    }\n"
       << "    frag_f32 dpt0 = frag_f32(0.0f), st0 = frag_f32(0.0f);\n"
       << "    nax_mma_16x16x32<true>(dpt0, vf0, vf1, g00, g01);\n"
       << "    nax_mma_16x16x32<true>(st0, kf0, kf1, q00, q01);\n"
       << "    frag_bf16 pt0, dst0;\n"
       << "    const int c0b = q0 + sc.x;\n"
       << "    float lme0[4], d0[4];\n"
       << "    if (k_full && q_full) {\n"
       << "      for (short j = 0; j < 4; ++j) { float2 v = LDp[c0b + j]; lme0[j] = v.x; d0[j] = v.y; }\n"
       << "      bf16x4 bt00 = *(const device bf16x4*)(btrow0 + c0b);\n"
       << "      bf16x4 bt10 = *(const device bf16x4*)(btrow1 + c0b);\n"
       << "      bool all_fin = isfinite(lme0[0]) && isfinite(lme0[1]) && isfinite(lme0[2]) && isfinite(lme0[3]);\n"
       << "      if (all_fin) {\n"
       << "        for (short i = 0; i < 2; ++i) {\n"
       << "          float mki = mk[i]; bf16x4 btv = (i == 0) ? bt00 : bt10;\n"
       << "          for (short j = 0; j < 4; ++j) {\n"
       << "            float z = " << (has_scale ? "fma(st0[i*4+j], scale, mki + float(btv[j]))" : "(st0[i*4+j] + mki + float(btv[j]))") << ";\n"
       << "            float c = clamp(z, lo, hi); float az = fabs(z);\n"
       << "            float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
       << "            float pv = precise::exp2(fma(c, kLog2E, -lme0[j]));\n"
       << "            pt0[i*4+j] = bf16(pv); dst0[i*4+j] = bf16(pv * (dpt0[i*4+j] - d0[j]) * cd" << (has_scale ? " * scale" : "") << ");\n"
       << "          }\n"
       << "        }\n"
       << "      } else {\n"
       << "        for (short i = 0; i < 2; ++i) {\n"
       << "          float mki = mk[i]; bf16x4 btv = (i == 0) ? bt00 : bt10;\n"
       << "          for (short j = 0; j < 4; ++j) {\n"
       << "            float lme = lme0[j];\n"
       << "            if (!isinf(lme)) {\n"
       << "              float z = " << (has_scale ? "fma(st0[i*4+j], scale, mki + float(btv[j]))" : "(st0[i*4+j] + mki + float(btv[j]))") << ";\n"
       << "              float c = clamp(z, lo, hi); float az = fabs(z);\n"
       << "              float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
       << "              float pv = isfinite(lme) ? precise::exp2(fma(c, kLog2E, -lme)) : (precise::exp2((c - Lp[2*(c0b+j)]) * kLog2E) * Lp[2*(c0b+j)+1]);\n"
       << "              pt0[i*4+j] = bf16(pv); dst0[i*4+j] = bf16(pv * (dpt0[i*4+j] - d0[j]) * cd" << (has_scale ? " * scale" : "") << ");\n"
       << "            } else { pt0[i*4+j] = bf16(0.0f); dst0[i*4+j] = bf16(0.0f); }\n"
       << "          }\n"
       << "        }\n"
       << "      }\n"
       << "    } else {\n"
       << "      for (short j = 0; j < 4; ++j) {\n"
       << "        int cq0 = c0b + j;\n"
       << "        if (cq0 < N) { float2 v = LDp[cq0]; lme0[j] = v.x; d0[j] = v.y; }\n"
       << "        else { lme0[j] = INFINITY; d0[j] = 0.0f; }\n"
       << "      }\n"
       << "      for (short i = 0; i < 2; ++i) {\n"
       << "        bool kok = (i == 0) ? kr0ok : kr1ok; float mki = mk[i];\n"
       << "        const auto btrow = (i == 0) ? btrow0 : btrow1;\n"
       << "        for (short j = 0; j < 4; ++j) {\n"
       << "          int cq0 = c0b + j; float lme = lme0[j];\n"
       << "          if (kok && cq0 < N && !isinf(lme)) {\n"
       << "            float z = " << (has_scale ? "fma(st0[i*4+j], scale, mki + float(btrow[cq0]))" : "(st0[i*4+j] + mki + float(btrow[cq0]))") << ";\n"
       << "            float c = clamp(z, lo, hi); float az = fabs(z);\n"
       << "            float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
       << "            float pv;\n"
       << "            if (isfinite(lme)) pv = precise::exp2(fma(c, kLog2E, -lme));\n"
       << "            else { float2 lv = *(const device float2*)(Lp + 2 * cq0); pv = precise::exp2((c - lv.x) * kLog2E) * lv.y; }\n"
       << "            pt0[i*4+j] = bf16(pv); dst0[i*4+j] = bf16(pv * (dpt0[i*4+j] - d0[j]) * cd" << (has_scale ? " * scale" : "") << ");\n"
       << "          } else { pt0[i*4+j] = bf16(0.0f); dst0[i*4+j] = bf16(0.0f); }\n"
       << "        }\n"
       << "      }\n"
       << "    }\n"
       << "    nax_mma_16x32x16<false>(dvf0, dvf1, pt0, g00, g01);\n"
       << "    nax_mma_16x32x16<false>(dkf0, dkf1, dst0, q00, q01);\n"
       << "  }\n";
  } else {
    ss << "  for (int q0 = 0; q0 < N; q0 += 32) {\n"
       << "    const bool q_full = (q0 + 32 <= N);\n"
       << "    frag_bf16 q00, q10, g00, g10, q01, q11, g01, g11;\n"
       << "    if (q_full) {\n"
       << "      load_frag_vec(q00, Qp, q0, 0, ld, sc); load_frag_vec(q10, Qp, q0 + 16, 0, ld, sc);\n"
       << "      load_frag_vec(g00, Gp, q0, 0, hd, sc); load_frag_vec(g10, Gp, q0 + 16, 0, hd, sc);\n"
       << "      load_frag_vec(q01, Qp, q0, 16, ld, sc); load_frag_vec(q11, Qp, q0 + 16, 16, ld, sc);\n"
       << "      load_frag_vec(g01, Gp, q0, 16, hd, sc); load_frag_vec(g11, Gp, q0 + 16, 16, hd, sc);\n"
       << "    } else {\n"
       << "      load_frag_rows(q00, Qp, q0, 0, N, ld, sc); load_frag_rows(q10, Qp, q0 + 16, 0, N, ld, sc);\n"
       << "      load_frag_rows(g00, Gp, q0, 0, N, hd, sc); load_frag_rows(g10, Gp, q0 + 16, 0, N, hd, sc);\n"
       << "      load_frag_rows(q01, Qp, q0, 16, N, ld, sc); load_frag_rows(q11, Qp, q0 + 16, 16, N, ld, sc);\n"
       << "      load_frag_rows(g01, Gp, q0, 16, N, hd, sc); load_frag_rows(g11, Gp, q0 + 16, 16, N, hd, sc);\n"
       << "    }\n"
       << "    frag_f32 st0 = frag_f32(0.0f), st1 = frag_f32(0.0f), dpt0 = frag_f32(0.0f), dpt1 = frag_f32(0.0f);\n"
       << "    nax_mma_16x32x16<true>(st0, st1, kf0, q00, q10);\n"
       << "    nax_mma_16x32x16<true>(dpt0, dpt1, vf0, g00, g10);\n"
       << "    nax_mma_16x32x16<true>(st0, st1, kf1, q01, q11);\n"
       << "    nax_mma_16x32x16<true>(dpt0, dpt1, vf1, g01, g11);\n"
       << "    frag_bf16 pt0, pt1, dst0, dst1;\n"
       << "    const int c0b = q0 + sc.x, c1b = c0b + 16;\n"
       << "    float lme0[4], d0[4], lme1[4], d1[4];\n"
       << "    for (short j = 0; j < 4; ++j) {\n"
       << "      int cq0 = c0b + j, cq1 = c1b + j;\n"
       << "      if (cq0 < N) { float2 v = LDp[cq0]; lme0[j] = v.x; d0[j] = v.y; } else { lme0[j] = INFINITY; d0[j] = 0.0f; }\n"
       << "      if (cq1 < N) { float2 v = LDp[cq1]; lme1[j] = v.x; d1[j] = v.y; } else { lme1[j] = INFINITY; d1[j] = 0.0f; }\n"
       << "    }\n"
       << "    for (short i = 0; i < 2; ++i) {\n"
       << "      bool kok = (i == 0) ? kr0ok : kr1ok; float mki = mk[i];\n"
       << "      const auto btrow = (i == 0) ? btrow0 : btrow1;\n"
       << "      for (short j = 0; j < 4; ++j) {\n"
       << "        int cq0 = c0b + j, cq1 = c1b + j;\n"
       << "        if (kok && cq0 < N && !isinf(lme0[j])) {\n"
       << "          float z = " << (has_scale ? "fma(st0[i*4+j], scale, mki + float(btrow[cq0]))" : "(st0[i*4+j] + mki + float(btrow[cq0]))") << ";\n"
       << "          float c = clamp(z, lo, hi); float az = fabs(z); float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
       << "          float pv = isfinite(lme0[j]) ? precise::exp2(fma(c, kLog2E, -lme0[j])) : (precise::exp2((c - Lp[2*cq0]) * kLog2E) * Lp[2*cq0+1]);\n"
       << "          pt0[i*4+j] = bf16(pv); dst0[i*4+j] = bf16(pv * (dpt0[i*4+j] - d0[j]) * cd" << (has_scale ? " * scale" : "") << ");\n"
       << "        } else { pt0[i*4+j] = bf16(0.0f); dst0[i*4+j] = bf16(0.0f); }\n"
       << "        if (kok && cq1 < N && !isinf(lme1[j])) {\n"
       << "          float z = " << (has_scale ? "fma(st1[i*4+j], scale, mki + float(btrow[cq1]))" : "(st1[i*4+j] + mki + float(btrow[cq1]))") << ";\n"
       << "          float c = clamp(z, lo, hi); float az = fabs(z); float cd = (az < hi) ? 1.0f : ((az == hi) ? 0.5f : 0.0f);\n"
       << "          float pv = isfinite(lme1[j]) ? precise::exp2(fma(c, kLog2E, -lme1[j])) : (precise::exp2((c - Lp[2*cq1]) * kLog2E) * Lp[2*cq1+1]);\n"
       << "          pt1[i*4+j] = bf16(pv); dst1[i*4+j] = bf16(pv * (dpt1[i*4+j] - d1[j]) * cd" << (has_scale ? " * scale" : "") << ");\n"
       << "        } else { pt1[i*4+j] = bf16(0.0f); dst1[i*4+j] = bf16(0.0f); }\n"
       << "      }\n"
       << "    }\n"
       << "    nax_mma_16x32x16<false>(dvf0, dvf1, pt0, g00, g01); nax_mma_16x32x16<false>(dvf0, dvf1, pt1, g10, g11);\n"
       << "    nax_mma_16x32x16<false>(dkf0, dkf1, dst0, q00, q01); nax_mma_16x32x16<false>(dkf0, dkf1, dst1, q10, q11);\n"
       << "  }\n";
  }
  ss << "  store_frag_rows(dkf0, dKp, k0, 0, N, ld, sc);\n"
     << "  store_frag_rows(dvf0, dVp, k0, 0, N, ld, sc);\n"
     << "  store_frag_rows(dkf1, dKp, k0, 16, N, ld, sc);\n"
     << "  store_frag_rows(dvf1, dVp, k0, 16, N, ld, sc);\n"
     << "}\n";
  return ss.str();
}

struct MwBwdV2KernelSet {
  MTL::ComputePipelineState* drow = nullptr;
  MTL::ComputePipelineState* dq = nullptr;
  MTL::ComputePipelineState* dkv = nullptr;
  int eff_rb = 1;
};

const MwBwdV2KernelSet& GetMwBwdV2KernelSet(
    mx::Stream s, int mode, int req_rb, int qt_cnt, bool direct_db, bool db_tg_192,
    bool dkv_q16, bool dkv_swiz, bool dkv_w8) {
  const int r_idx = (req_rb == 2) ? 1 : 0;
  const int qt_idx = (qt_cnt == 2) ? 1 : 0;
  const bool eff_direct_db = direct_db && (qt_cnt == 1);
  const int d_idx = eff_direct_db ? (db_tg_192 ? 2 : 1) : 0;
  const int q_idx = dkv_q16 ? 1 : 0;
  const int sw_idx = dkv_swiz ? 1 : 0;
  const int w_idx = dkv_w8 ? 1 : 0;
  static MwBwdV2KernelSet cache[3][2][2][3][2][2][2];
  static bool ready[3][2][2][3][2][2][2] = {};
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  auto compile_one = [&](int rb, int ri) -> MwBwdV2KernelSet& {
    if (!ready[mode][ri][qt_idx][d_idx][q_idx][sw_idx][w_idx]) {
      auto& dev = mx::metal::device(s.device);
      const std::string lib_name = "fbc_mw_bwd_v6_m" + std::to_string(mode) +
                                   "_rb" + std::to_string(rb) +
                                   "_qt" + std::to_string(qt_cnt) +
                                   "_db" + std::to_string(d_idx) +
                                   "_q" + std::to_string(q_idx) +
                                   "_sw" + std::to_string(sw_idx) +
                                   "_w" + std::to_string(w_idx);
      mx::CompileOptions opts;
      opts.math_mode = mx::MathMode::Safe;
      MTL::Library* lib = dev.get_library(
          lib_name, opts,
          [mode, rb, qt_cnt, eff_direct_db, db_tg_192, dkv_q16, dkv_swiz, dkv_w8]() {
            return MakeMwBwdV2LibrarySource(
                mode, rb, qt_cnt, eff_direct_db, db_tg_192, dkv_q16, dkv_swiz, dkv_w8);
          });
      auto& ks = cache[mode][ri][qt_idx][d_idx][q_idx][sw_idx][w_idx];
      if (mode != 2) ks.drow = dev.get_kernel("mw_bwd_v2_drow", lib);
      ks.dq = dev.get_kernel("mw_bwd_v2_dq", lib);
      ks.dkv = dev.get_kernel("mw_bwd_v2_dkv", lib);
      ks.eff_rb = rb;
      LogPsoInfo((lib_name + ":mw_bwd_v2_dq").c_str(), ks.dq);
      LogPsoInfo((lib_name + ":mw_bwd_v2_dkv").c_str(), ks.dkv);
      ready[mode][ri][qt_idx][d_idx][q_idx][sw_idx][w_idx] = true;
    }
    return cache[mode][ri][qt_idx][d_idx][q_idx][sw_idx][w_idx];
  };
  auto& ks = compile_one(req_rb, r_idx);
  if (req_rb == 2 && ks.dq) {
    static SEL sel_max = sel_registerName("maxTotalThreadsPerThreadgroup");
    const unsigned long max_threads = reinterpret_cast<unsigned long (*)(void*, SEL)>(objc_msgSend)(
        const_cast<void*>(static_cast<const void*>(ks.dq)), sel_max);
    if (max_threads < 256) {
      std::fprintf(stderr,
                   "[m8_2] mw_bwd_v2_dq rb=2 maxThreads=%lu < 256 (mode=%d db=%d); falling back to rb=1\n",
                   max_threads, mode, d_idx);
      std::fflush(stderr);
      return compile_one(1, 0);
    }
  }
  return ks;
}

int EffectiveMwV2Rb(mx::Stream s, int mode, int req_rb, int qt_cnt, bool direct_db,
                    bool db_tg_192, bool dkv_q16, bool dkv_swiz, bool dkv_w8) {
  return GetMwBwdV2KernelSet(
             s, mode, req_rb, qt_cnt, direct_db, db_tg_192, dkv_q16, dkv_swiz, dkv_w8)
      .eff_rb;
}

class TriAttnMwBwdV2Primitive : public mx::Primitive {
 public:
  TriAttnMwBwdV2Primitive(mx::Stream s, int mode, int T, int B, int N, int H,
                          int C, int nslabs, float scale, bool write_dgp,
                          int rb, int qt_cnt, bool direct_db, bool dkv_q16,
                          bool dkv_swiz, bool dkv_w8, bool conc, bool dq_swiz,
                          bool prepped = false)
      : mx::Primitive(s), mode_(mode), T_(T), B_(B), N_(N), H_(H), C_(C),
        nslabs_(nslabs), scale_(scale), write_dgp_(write_dgp), rb_(rb),
        qt_cnt_(qt_cnt), direct_db_(direct_db && qt_cnt == 1), dkv_q16_(dkv_q16),
        dkv_swiz_(dkv_swiz), dkv_w8_(dkv_w8), conc_(conc), dq_swiz_(dq_swiz),
        prepped_(prepped) {}

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("TriAttnMwBwdV2Primitive requires Metal GPU");
  }

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    constexpr int D = 32;
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool align_copied = false;
    auto align8 = [&](const mx::array& a) {
      return AlignInEncoder(enc, stream(), a, 8, temps, &align_copied);
    };
    const int N_pad = (N_ + 3) & ~3;
    const bool db_tg_192 = (N_ <= 192);
    const auto& zks = GetZcKernelSet(stream(), D);
    const auto& ks = GetMwBwdV2KernelSet(
        stream(), mode_, rb_, qt_cnt_, direct_db_, db_tg_192, dkv_q16_, dkv_swiz_, dkv_w8_);
    auto* raw = enc.get_command_encoder();

    mx::array LDrow({4}, mx::float32, nullptr, {});
    if (!prepped_) {
      LDrow = mx::array({T_, B_, H_, N_, 2}, mx::float32, nullptr, {});
      LDrow.set_data(mx::allocator::malloc(LDrow.nbytes()));
    }
    mx::array dBslab = direct_db_
        ? mx::array({4}, mx::float32, nullptr, {})
        : mx::array({T_, nslabs_, H_, N_, N_pad}, mx::float32, nullptr, {});
    if (!direct_db_) dBslab.set_data(mx::allocator::malloc(dBslab.nbytes()));
    const long drow_tgs = (long(T_) * long(B_) * long(N_) * long(H_) + 31) / 32;
    const int tb_total = T_ * B_;
    const int q_span = qt_cnt_ * 16;
    const int nq_blk = (N_ + q_span - 1) / q_span;
    const int dkv_span = dkv_w8_ ? 128 : 64;
    const int dkv_threads = dkv_w8_ ? 256 : 128;
    const int nk_tgs = (N_ + dkv_span - 1) / dkv_span;
    const int nb16 = (N_pad + 15) / 16;
    const bool can_conc = conc_ && (mode_ == 0 || (H_ * D >= 64)) && (N_ <= 256);
    const MTL::Size dq_grid(T_ * nslabs_, H_, nq_blk);
    (void)dq_swiz_;

    if (mode_ == 0) {
      mx::array Q = align8(inputs[0]), K = align8(inputs[1]), V = align8(inputs[2]);
      mx::array Y = align8(inputs[3]), L = align8(inputs[4]), G = align8(inputs[5]);
      const auto& mask = inputs[6];
      const auto& bias = inputs[7];
      if (align_copied) enc.barrier();
      auto& dQ = outputs[0]; auto& dK = outputs[1]; auto& dV = outputs[2]; auto& dBias = outputs[3];
      dQ.set_data(mx::allocator::malloc(dQ.nbytes()));
      dK.set_data(mx::allocator::malloc(dK.nbytes()));
      dV.set_data(mx::allocator::malloc(dV.nbytes()));
      dBias.set_data(mx::allocator::malloc(dBias.nbytes()));
      const bool bias_mis = (bias.offset() & 7) != 0;
      const bool need_bp = (N_pad != N_) || bias_mis;
      const int bt_dim = bias.shape(0);
      mx::array biasT({bt_dim, H_, N_, N_pad}, mx::bfloat16, nullptr, {});
      biasT.set_data(mx::allocator::malloc(biasT.nbytes()));
      mx::array biasP = need_bp ? mx::array({bt_dim, H_, N_, N_pad}, mx::bfloat16, nullptr, {})
                                : mx::array({4}, mx::bfloat16, nullptr, {});
      biasP.set_data(mx::allocator::malloc(biasP.nbytes()));
      const MwBwdParams p{
          T_, B_, N_, N_pad, H_, 0, nslabs_, 1.0f,
          mask.shape(0) == 1 ? 1 : 0, mask.shape(1) == 1 ? 1 : 0,
          bt_dim == 1 ? 1 : 0, 1,
          (mask.offset() & 7) == 0 ? 1 : 0, need_bp ? 1 : 0};
      const FlashBwdParams zp{
          T_, B_, N_, N_pad, H_, nslabs_,
          p.mask_t_one, p.mask_b_one, p.bias_t_one, p.gb_t_one,
          p.mask_aligned4, p.write_bias_p};

      MtlSetPso(raw, ks.drow);
      enc.set_input_array(G, 0);
      enc.set_input_array(Y, 1);
      enc.set_input_array(L, 2);
      enc.set_output_array(LDrow, 3);
      MtlSetBytes(raw, &p, sizeof(p), 4);
      enc.dispatch_threadgroups(MTL::Size(drow_tgs, 1, 1), MTL::Size(256, 1, 1));

      MtlSetPso(raw, zks.biast);
      enc.set_input_array(bias, 0);
      enc.set_output_array(biasT, 1);
      enc.set_output_array(biasP, 2);
      MtlSetBytes(raw, &zp, sizeof(zp), 3);
      enc.dispatch_threadgroups(MTL::Size(nb16, nb16, bt_dim * H_), MTL::Size(16, 16, 1));
      enc.barrier();

      MtlSetPso(raw, ks.dq);
      enc.set_input_array(Q, 0);
      enc.set_input_array(K, 1);
      enc.set_input_array(V, 2);
      enc.set_input_array(G, 3);
      enc.set_input_array(L, 4);
      enc.set_input_array(LDrow, 5);
      enc.set_input_array(mask, 6);
      enc.set_input_array(need_bp ? biasP : bias, 7);
      enc.set_output_array(dQ, 8);
      enc.set_output_array(direct_db_ ? dBias : dBslab, 9);
      MtlSetBytes(raw, &p, sizeof(p), 10);
      enc.dispatch_threadgroups(dq_grid, MTL::Size(256, 1, 1));
      if (!can_conc) enc.barrier();

      MtlSetPso(raw, ks.dkv);
      enc.set_input_array(Q, 0);
      enc.set_input_array(K, 1);
      enc.set_input_array(V, 2);
      enc.set_input_array(G, 3);
      enc.set_input_array(L, 4);
      enc.set_input_array(LDrow, 5);
      enc.set_input_array(mask, 6);
      enc.set_input_array(biasT, 7);
      enc.set_output_array(dK, 8);
      enc.set_output_array(dV, 9);
      MtlSetBytes(raw, &p, sizeof(p), 10);
      enc.dispatch_threadgroups(
          dkv_swiz_ ? MTL::Size(B_, H_, T_ * nk_tgs) : MTL::Size(nk_tgs, H_, tb_total),
          MTL::Size(dkv_threads, 1, 1));
      if (!direct_db_) {
        enc.barrier();
        const long plane4 = long(H_) * long(N_) * long(N_pad >> 2);
        const long red_tgs = (plane4 + 255) / 256;
        MtlSetPso(raw, zks.db);
        enc.set_input_array(dBslab, 0);
        enc.set_output_array(dBias, 1);
        MtlSetBytes(raw, &zp, sizeof(zp), 2);
        enc.dispatch_threadgroups(MTL::Size(red_tgs, T_, 1), MTL::Size(256, 1, 1));
      }
      enc.add_temporary(std::move(biasT));
      enc.add_temporary(std::move(biasP));
    } else if (mode_ == 1) {
      mx::array QKVG = align8(inputs[0]), gb = align8(inputs[1]);
      mx::array Y_gated = align8(inputs[2]), L = align8(inputs[3]), G_out = align8(inputs[4]);
      const auto& mask = inputs[5];
      const auto& bias = inputs[6];
      if (align_copied) enc.barrier();
      auto& dQKVG = outputs[0]; auto& dBias = outputs[1];
      dQKVG.set_data(mx::allocator::malloc(dQKVG.nbytes()));
      dBias.set_data(mx::allocator::malloc(dBias.nbytes()));
      mx::array G_attn({T_, B_, N_, H_, D}, mx::bfloat16, nullptr, {});
      G_attn.set_data(mx::allocator::malloc(G_attn.nbytes()));
      const bool bias_mis = (bias.offset() & 7) != 0;
      const bool need_bp = (N_pad != N_) || bias_mis;
      const int bt_dim = bias.shape(0);
      mx::array biasT({bt_dim, H_, N_, N_pad}, mx::bfloat16, nullptr, {});
      biasT.set_data(mx::allocator::malloc(biasT.nbytes()));
      mx::array biasP = need_bp ? mx::array({bt_dim, H_, N_, N_pad}, mx::bfloat16, nullptr, {})
                                : mx::array({4}, mx::bfloat16, nullptr, {});
      biasP.set_data(mx::allocator::malloc(biasP.nbytes()));
      const MwBwdParams p{
          T_, B_, N_, N_pad, H_, 0, nslabs_, 1.0f,
          mask.shape(0) == 1 ? 1 : 0, mask.shape(1) == 1 ? 1 : 0,
          bt_dim == 1 ? 1 : 0, gb.shape(0) == 1 ? 1 : 0,
          (mask.offset() & 7) == 0 ? 1 : 0, need_bp ? 1 : 0};
      const FlashBwdParams zp{
          T_, B_, N_, N_pad, H_, nslabs_,
          p.mask_t_one, p.mask_b_one, p.bias_t_one, p.gb_t_one,
          p.mask_aligned4, p.write_bias_p};

      MtlSetPso(raw, ks.drow);
      enc.set_input_array(G_out, 0);
      enc.set_input_array(Y_gated, 1);
      enc.set_input_array(QKVG, 2);
      enc.set_input_array(gb, 3);
      enc.set_input_array(L, 4);
      enc.set_output_array(LDrow, 5);
      enc.set_output_array(G_attn, 6);
      enc.set_output_array(dQKVG, 7);
      MtlSetBytes(raw, &p, sizeof(p), 8);
      enc.dispatch_threadgroups(MTL::Size(drow_tgs, 1, 1), MTL::Size(256, 1, 1));

      MtlSetPso(raw, zks.biast);
      enc.set_input_array(bias, 0);
      enc.set_output_array(biasT, 1);
      enc.set_output_array(biasP, 2);
      MtlSetBytes(raw, &zp, sizeof(zp), 3);
      enc.dispatch_threadgroups(MTL::Size(nb16, nb16, bt_dim * H_), MTL::Size(16, 16, 1));
      enc.barrier();

      MtlSetPso(raw, ks.dq);
      enc.set_input_array(QKVG, 0);
      enc.set_input_array(G_attn, 1);
      enc.set_input_array(L, 2);
      enc.set_input_array(LDrow, 3);
      enc.set_input_array(mask, 4);
      enc.set_input_array(need_bp ? biasP : bias, 5);
      enc.set_output_array(dQKVG, 6);
      enc.set_output_array(direct_db_ ? dBias : dBslab, 7);
      MtlSetBytes(raw, &p, sizeof(p), 8);
      enc.dispatch_threadgroups(dq_grid, MTL::Size(256, 1, 1));
      if (!can_conc) enc.barrier();

      MtlSetPso(raw, ks.dkv);
      enc.set_input_array(QKVG, 0);
      enc.set_input_array(G_attn, 1);
      enc.set_input_array(L, 2);
      enc.set_input_array(LDrow, 3);
      enc.set_input_array(mask, 4);
      enc.set_input_array(biasT, 5);
      enc.set_output_array(dQKVG, 6);
      MtlSetBytes(raw, &p, sizeof(p), 7);
      enc.dispatch_threadgroups(
          dkv_swiz_ ? MTL::Size(B_, H_, T_ * nk_tgs) : MTL::Size(nk_tgs, H_, tb_total),
          MTL::Size(dkv_threads, 1, 1));
      if (!direct_db_) {
        enc.barrier();
        const long plane4 = long(H_) * long(N_) * long(N_pad >> 2);
        const long red_tgs = (plane4 + 255) / 256;
        MtlSetPso(raw, zks.db);
        enc.set_input_array(dBslab, 0);
        enc.set_output_array(dBias, 1);
        MtlSetBytes(raw, &zp, sizeof(zp), 2);
        enc.dispatch_threadgroups(MTL::Size(red_tgs, T_, 1), MTL::Size(256, 1, 1));
      }
      enc.add_temporary(std::move(G_attn));
      enc.add_temporary(std::move(biasT));
      enc.add_temporary(std::move(biasP));
    } else if (prepped_) {
      // Prepped mode 2: inputs = {qkv, bias, bias_t, G_attn, l_eff_d, mask, L}
      // outputs = {d_qkv, d_bias}. Skips drow_dn_leff and (when N%4==0 and bias
      // is 16B-aligned) skips fbc_zc_biast completely.
      mx::array qkv = align8(inputs[0]);
      const auto& bias = inputs[1];
      mx::array biasT_in = align8(inputs[2]);
      mx::array G_attn = align8(inputs[3]);
      mx::array l_eff_d = align8(inputs[4]);
      const auto& mask = inputs[5];
      mx::array L = align8(inputs[6]);
      auto& d_qkv = outputs[0];
      auto& d_bias = outputs[1];
      d_qkv.set_data(mx::allocator::malloc(d_qkv.nbytes()));
      d_bias.set_data(mx::allocator::malloc(d_bias.nbytes()));
      const bool bias_mis = (bias.offset() & 7) != 0;
      const bool need_bp = (N_pad != N_) || bias_mis;
      const int bt_dim = bias.shape(0);
      mx::array biasT_tmp = need_bp
          ? mx::array({bt_dim, H_, N_, N_pad}, mx::bfloat16, nullptr, {})
          : mx::array({4}, mx::bfloat16, nullptr, {});
      mx::array biasP = need_bp
          ? mx::array({bt_dim, H_, N_, N_pad}, mx::bfloat16, nullptr, {})
          : mx::array({4}, mx::bfloat16, nullptr, {});
      if (need_bp) {
        biasT_tmp.set_data(mx::allocator::malloc(biasT_tmp.nbytes()));
        biasP.set_data(mx::allocator::malloc(biasP.nbytes()));
      }
      const MwBwdParams p{
          T_, B_, N_, N_pad, H_, C_, nslabs_, scale_,
          mask.shape(0) == 1 ? 1 : 0, mask.shape(1) == 1 ? 1 : 0,
          bt_dim == 1 ? 1 : 0, 1,
          (mask.offset() & 7) == 0 ? 1 : 0, need_bp ? 1 : 0};
      const FlashBwdParams zp{
          T_, B_, N_, N_pad, H_, nslabs_,
          p.mask_t_one, p.mask_b_one, p.bias_t_one, p.gb_t_one,
          p.mask_aligned4, p.write_bias_p};
      if (need_bp) {
        MtlSetPso(raw, zks.biast);
        enc.set_input_array(bias, 0);
        enc.set_output_array(biasT_tmp, 1);
        enc.set_output_array(biasP, 2);
        MtlSetBytes(raw, &zp, sizeof(zp), 3);
        enc.dispatch_threadgroups(MTL::Size(nb16, nb16, bt_dim * H_), MTL::Size(16, 16, 1));
        enc.barrier();
      } else if (align_copied) {
        enc.barrier();
      }

      MtlSetPso(raw, ks.dq);
      enc.set_input_array(qkv, 0);
      enc.set_input_array(G_attn, 1);
      enc.set_input_array(L, 2);
      enc.set_input_array(l_eff_d, 3);
      enc.set_input_array(mask, 4);
      enc.set_input_array(need_bp ? biasP : bias, 5);
      enc.set_output_array(d_qkv, 6);
      enc.set_output_array(direct_db_ ? d_bias : dBslab, 7);
      MtlSetBytes(raw, &p, sizeof(p), 8);
      enc.dispatch_threadgroups(dq_grid, MTL::Size(256, 1, 1));
      if (!can_conc) enc.barrier();

      MtlSetPso(raw, ks.dkv);
      enc.set_input_array(qkv, 0);
      enc.set_input_array(G_attn, 1);
      enc.set_input_array(L, 2);
      enc.set_input_array(l_eff_d, 3);
      enc.set_input_array(mask, 4);
      enc.set_input_array(need_bp ? biasT_tmp : biasT_in, 5);
      enc.set_output_array(d_qkv, 6);
      MtlSetBytes(raw, &p, sizeof(p), 7);
      enc.dispatch_threadgroups(
          dkv_swiz_ ? MTL::Size(B_, H_, T_ * nk_tgs) : MTL::Size(nk_tgs, H_, tb_total),
          MTL::Size(dkv_threads, 1, 1));
      if (!direct_db_) {
        enc.barrier();
        const long plane4 = long(H_) * long(N_) * long(N_pad >> 2);
        const long red_tgs = (plane4 + 255) / 256;
        MtlSetPso(raw, zks.db);
        enc.set_input_array(dBslab, 0);
        enc.set_output_array(d_bias, 1);
        MtlSetBytes(raw, &zp, sizeof(zp), 2);
        enc.dispatch_threadgroups(MTL::Size(red_tgs, T_, 1), MTL::Size(256, 1, 1));
      }
      if (need_bp) {
        enc.add_temporary(std::move(biasT_tmp));
        enc.add_temporary(std::move(biasP));
      }
    } else {
      mx::array G_out = align8(inputs[0]), Y_gated = align8(inputs[1]);
      mx::array normed = align8(inputs[2]), qkv = align8(inputs[3]);
      mx::array w_g = align8(inputs[4]), gb = align8(inputs[5]), L = align8(inputs[6]);
      const auto& mask = inputs[7];
      const auto& bias = inputs[8];
      if (align_copied) enc.barrier();
      auto& d_normed_g = outputs[0]; auto& d_qkv = outputs[1]; auto& d_bias = outputs[2];
      d_normed_g.set_data(mx::allocator::malloc(d_normed_g.nbytes()));
      d_qkv.set_data(mx::allocator::malloc(d_qkv.nbytes()));
      d_bias.set_data(mx::allocator::malloc(d_bias.nbytes()));
      mx::array dummy_dgp({4}, mx::bfloat16, nullptr, {});
      mx::array* dgp_ptr = &dummy_dgp;
      if (write_dgp_) {
        outputs[3].set_data(mx::allocator::malloc(outputs[3].nbytes()));
        dgp_ptr = &outputs[3];
      } else {
        dummy_dgp.set_data(mx::allocator::malloc(dummy_dgp.nbytes()));
      }
      mx::array G_attn({T_, B_, N_, H_, D}, mx::bfloat16, nullptr, {});
      G_attn.set_data(mx::allocator::malloc(G_attn.nbytes()));
      const bool bias_mis = (bias.offset() & 7) != 0;
      const bool need_bp = (N_pad != N_) || bias_mis;
      const int bt_dim = bias.shape(0);
      mx::array biasT({bt_dim, H_, N_, N_pad}, mx::bfloat16, nullptr, {});
      biasT.set_data(mx::allocator::malloc(biasT.nbytes()));
      mx::array biasP = need_bp ? mx::array({bt_dim, H_, N_, N_pad}, mx::bfloat16, nullptr, {})
                                : mx::array({4}, mx::bfloat16, nullptr, {});
      biasP.set_data(mx::allocator::malloc(biasP.nbytes()));
      const QkvFgBwdParams fp{
          T_, B_, N_, N_pad, H_, C_, nslabs_, scale_,
          mask.shape(0) == 1 ? 1 : 0, mask.shape(1) == 1 ? 1 : 0,
          bt_dim == 1 ? 1 : 0, gb.shape(0) == 1 ? 1 : 0,
          (mask.offset() & 7) == 0 ? 1 : 0, need_bp ? 1 : 0,
          write_dgp_ ? 1 : 0};
      const MwBwdParams p{
          T_, B_, N_, N_pad, H_, C_, nslabs_, scale_,
          fp.mask_t_one, fp.mask_b_one, fp.bias_t_one, fp.gb_t_one,
          fp.mask_aligned4, fp.write_bias_p};
      const FlashBwdParams zp{
          T_, B_, N_, N_pad, H_, nslabs_,
          p.mask_t_one, p.mask_b_one, p.bias_t_one, p.gb_t_one,
          p.mask_aligned4, p.write_bias_p};
      const auto& fg_ks = GetQkvFgBwdKernelSet(stream(), D, QkvFgBwdSwizEnabled());
      const int m_tgs = (N_ + 63) / 64;
      MtlSetPso(raw, fg_ks.drow_dn_leff);
      enc.set_input_array(G_out, 0);
      enc.set_input_array(Y_gated, 1);
      enc.set_input_array(normed, 2);
      enc.set_input_array(w_g, 3);
      enc.set_input_array(gb, 4);
      enc.set_output_array(LDrow, 5);
      enc.set_output_array(G_attn, 6);
      enc.set_output_array(d_normed_g, 7);
      enc.set_output_array(*dgp_ptr, 8);
      MtlSetBytes(raw, &fp, sizeof(fp), 9);
      enc.set_input_array(L, 10);
      enc.dispatch_threadgroups(MTL::Size(m_tgs, tb_total, 1), MTL::Size(128, 1, 1));

      MtlSetPso(raw, zks.biast);
      enc.set_input_array(bias, 0);
      enc.set_output_array(biasT, 1);
      enc.set_output_array(biasP, 2);
      MtlSetBytes(raw, &zp, sizeof(zp), 3);
      enc.dispatch_threadgroups(MTL::Size(nb16, nb16, bt_dim * H_), MTL::Size(16, 16, 1));
      enc.barrier();

      MtlSetPso(raw, ks.dq);
      enc.set_input_array(qkv, 0);
      enc.set_input_array(G_attn, 1);
      enc.set_input_array(L, 2);
      enc.set_input_array(LDrow, 3);
      enc.set_input_array(mask, 4);
      enc.set_input_array(need_bp ? biasP : bias, 5);
      enc.set_output_array(d_qkv, 6);
      enc.set_output_array(direct_db_ ? d_bias : dBslab, 7);
      MtlSetBytes(raw, &p, sizeof(p), 8);
      enc.dispatch_threadgroups(dq_grid, MTL::Size(256, 1, 1));
      if (!can_conc) enc.barrier();

      MtlSetPso(raw, ks.dkv);
      enc.set_input_array(qkv, 0);
      enc.set_input_array(G_attn, 1);
      enc.set_input_array(L, 2);
      enc.set_input_array(LDrow, 3);
      enc.set_input_array(mask, 4);
      enc.set_input_array(biasT, 5);
      enc.set_output_array(d_qkv, 6);
      MtlSetBytes(raw, &p, sizeof(p), 7);
      enc.dispatch_threadgroups(
          dkv_swiz_ ? MTL::Size(B_, H_, T_ * nk_tgs) : MTL::Size(nk_tgs, H_, tb_total),
          MTL::Size(dkv_threads, 1, 1));
      if (!direct_db_) {
        enc.barrier();
        const long plane4 = long(H_) * long(N_) * long(N_pad >> 2);
        const long red_tgs = (plane4 + 255) / 256;
        MtlSetPso(raw, zks.db);
        enc.set_input_array(dBslab, 0);
        enc.set_output_array(d_bias, 1);
        MtlSetBytes(raw, &zp, sizeof(zp), 2);
        enc.dispatch_threadgroups(MTL::Size(red_tgs, T_, 1), MTL::Size(256, 1, 1));
      }
      if (!write_dgp_) enc.add_temporary(std::move(dummy_dgp));
      enc.add_temporary(std::move(G_attn));
      enc.add_temporary(std::move(biasT));
      enc.add_temporary(std::move(biasP));
    }

    if (!prepped_) enc.add_temporary(std::move(LDrow));
    if (!direct_db_) enc.add_temporary(std::move(dBslab));
    for (auto& tmp : temps) enc.add_temporary(std::move(tmp));
  }

  const char* name() const override { return "FlashTriAttnMwBwdV2"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const TriAttnMwBwdV2Primitive*>(&other);
    return o && mode_ == o->mode_ && T_ == o->T_ && B_ == o->B_ && N_ == o->N_ &&
           H_ == o->H_ && C_ == o->C_ && nslabs_ == o->nslabs_ &&
           scale_ == o->scale_ && write_dgp_ == o->write_dgp_ && rb_ == o->rb_ &&
           qt_cnt_ == o->qt_cnt_ && direct_db_ == o->direct_db_ &&
           dkv_q16_ == o->dkv_q16_ && dkv_swiz_ == o->dkv_swiz_ &&
           dkv_w8_ == o->dkv_w8_ && conc_ == o->conc_ && dq_swiz_ == o->dq_swiz_ &&
           prepped_ == o->prepped_;
  }

 private:
  int mode_, T_, B_, N_, H_, C_, nslabs_;
  float scale_;
  bool write_dgp_;
  int rb_, qt_cnt_;
  bool direct_db_, dkv_q16_, dkv_swiz_, dkv_w8_, conc_, dq_swiz_, prepped_;
};

// ============================================================================
// Wave M8-2 Part C: 4-Head-Cooperative KvOnly FlashTriAttn Forward
//   - 1 TG = 4 warps = 4 heads on SAME (t, b, q_blk), BQ=32 (0% dead warps!)
//   - Cooperative load of normed[q0:q0+32, 0:128] ONCE into 8 KiB TG-SRAM
//   - 1 dispatch, 0 mw_fwd_reset, 0 retry_list, 1 barrier total!
//   - Speculative fixed-shift softmax (kShift=48, exact precise::exp2) with
//     inline rare exact fallback + inline all-masked mean(V) handler!
//   - Clean bounds-checked exact kernel for non-32-aligned N (179/184/464/624).
// ============================================================================

std::string MakeKvOnlyCoopFwdLibrarySource(int spec_mode) {
  if (spec_mode == 2) {
    // Wave M10-2: Exact 0-ULP static tensor_inline MPP 32x32 KvOnlyCoopFwd
    //   - Zero TG-SRAM, zero threadgroup_barrier, zero compiler_barrier
    //   - relaxed_precision = false everywhere; metal::precise::exp2 everywhere
    //   - matmul2d<32,32,128> for Q & G projections (zero-copy strided w_q_ld / w_g_ld)
    //   - matmul2d<32,32,32> for S = Q@K^T & O += P@V with k0==0 peeled (mode::multiply)
    //   - Exact 0-ULP conditional rescale (only when mx[r] > row_m[r])
    //   - Compile-time extents<32,32> on interior tiles + dextents tail zero-padding
    return R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

using bf16 = bfloat;
using bf16x4 = vec<bf16, 4>;
constant float kLog2E = 1.4426950408889634f;

struct KvcFwdParams {
  int T;
  int B;
  int N;
  int H;
  int C;
  float scale;
  int save_lse;
  int mask_t_one;
  int mask_b_one;
  int bias_t_one;
  int gb_t_one;
  int mask_aligned4;
  int bias_aligned4;
  int normed_aligned8;
  int w_q_ld;
  int w_g_ld;
};

// Verified Apple M5 NAX 32x32 cooperative_tensor lane mapping (execution_simdgroup):
//   sy = (qid & 4) | ((lane >> 1) & 3),  sx = ((qid & 2) | (lane & 1)) * 4
//   r=0: b0= 0 (c0), b1= 8 (c16)   r=1: b0= 4 (c0), b1=12 (c16)
//   r=2: b0=16 (c0), b1=24 (c16)   r=3: b0=20 (c0), b1=28 (c16)
inline short2 m10_ct32_coord(ushort lane) {
  const ushort qid = lane >> 2;
  const short sy = short((qid & 4) | ((lane >> 1) & 3));
  const short sx = short(((qid & 2) | (lane & 1)) * 4);
  return short2(sx, sy);
}

inline float m10_kvc_sigmoid_precise(float x) {
  float e = metal::precise::exp(-fabs(x));
  return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}

// K_TAIL_KIND:
//   0 = none (N%32==0, a32)
//   1 = static 16-col tail (N%32==16: e.g. 464, 624)
//   2 = static 16+8-col tail (N%32==24: e.g. 184)
//   3 = vectorized dextents(32, k_rem) tail (N%4==0, other k_rem)
//   4 = generic scalar dextents(32, k_rem) tail (!FAST_MB: odd N / unaligned)
template <bool Q_FULL, bool FAST_MB, int K_TAIL_KIND, bool TAIL_QBLK_ONLY>
inline void m10_kvcoop_exact_impl(
    const device bf16* normed,
    const device bf16* kv,
    const device bf16* w_q,
    const device bf16* w_g,
    const device bf16* gb,
    const device bf16* mask,
    const device bf16* bias,
    device bf16* Y,
    device float* L,
    constant KvcFwdParams& p,
    uint3 tgpig,
    ushort sg,
    ushort lane) {
  constexpr bool HAS_K_TAIL = (K_TAIL_KIND != 0);
  const int B = p.B, N = p.N, H = p.H;
  const int n_full = N & ~31;
  const int nblocks = (FAST_MB && HAS_K_TAIL) ? ((N + 31) >> 5) : (n_full >> 5);
  const int b = int(tgpig.x);
  const int tq = int(tgpig.y);
  int t, q_blk;
  if constexpr (TAIL_QBLK_ONLY) {
    t = tq;
    q_blk = n_full >> 5;
  } else {
    t = tq / nblocks;
    q_blk = tq - t * nblocks;
  }
  const int q0_raw = q_blk * 32;
  const bool q_ovlp = (FAST_MB && HAS_K_TAIL && (q0_raw + 32 > N));
  const int q0 = q_ovlp ? (N - 32) : q0_raw;
  const int min_gr = q_ovlp ? q0_raw : 0;
  const int h = int(tgpig.z) * 4 + int(sg);
  const int tb = t * B + b;
  const int hd = H * 32;
  const int ld = 2 * hd;

  const device bf16* Xp = normed + long(tb) * long(N) * 128L + long(q0) * 128L;
  const device bf16* Kp = kv + long(tb) * long(N) * long(ld) + long(h) * 32;
  const device bf16* Vp = Kp + hd;
  const device bf16* Wqp = w_q + long(h) * 32;
  const device bf16* Wgp = w_g + long(h) * 32;
  const long gt = p.gb_t_one ? 0 : long(t);
  const device bf16* gbp = gb + (gt * long(H) + long(h)) * 32;
  device bf16* Yp = Y + long(tb) * long(N) * long(hd) + long(h) * 32;
  device float* Lp = L + (long(tb) * long(H) + long(h)) * long(N) * 2;
  const int mask_b_dim = p.mask_b_one ? 1 : B;
  const long mt = p.mask_t_one ? 0 : long(t);
  const long mb = p.mask_b_one ? 0 : long(b);
  const device bf16* mp = mask + (mt * long(mask_b_dim) + mb) * long(N);
  const long bt = p.bias_t_one ? 0 : long(t);
  const device bf16* bp = bias + (bt * long(H) + long(h)) * long(N) * long(N);

  constexpr auto d_proj = matmul2d_descriptor(32, 32, 128, false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_qk   = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_pv_m = matmul2d_descriptor(32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_pv_a = matmul2d_descriptor(32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_proj, execution_simdgroup> op_proj;
  matmul2d<d_qk, execution_simdgroup> op_qk;
  matmul2d<d_pv_m, execution_simdgroup> op_pv_m;
  matmul2d<d_pv_a, execution_simdgroup> op_pv_a;

  // Phase 1: Q = normed[q0:q0+32, 0:128] @ W_q[:, h*32:h*32+32]
  auto tWq = tensor<device bf16, extents<int32_t, 32, 128>, tensor_inline>(
      const_cast<device bf16*>(Wqp), extents<int32_t, 32, 128>(), array<int32_t, 2>{1, p.w_q_ld});
  auto ct_q = op_qk.template get_left_input_cooperative_tensor<bf16, bf16, float>();
  if constexpr (Q_FULL) {
    auto tX = tensor<device bf16, extents<int32_t, 128, 32>, tensor_inline>(
        const_cast<device bf16*>(Xp), extents<int32_t, 128, 32>(), array<int32_t, 2>{1, 128});
    auto q_acc = op_proj.template get_destination_cooperative_tensor<decltype(tX), decltype(tWq), float>();
    op_proj.run(tX, tWq, q_acc);
    #pragma unroll
    for (ushort i = 0; i < 32; ++i) ct_q[i] = bf16(q_acc[i]);
  } else {
    auto tX = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bf16*>(Xp), dextents<int32_t, 2>(128, N - q0), array<int32_t, 2>{1, 128});
    auto sX = tX.slice(0, 0);
    auto q_acc = op_proj.template get_destination_cooperative_tensor<decltype(sX), decltype(tWq), float>();
    op_proj.run(sX, tWq, q_acc);
    #pragma unroll
    for (ushort i = 0; i < 32; ++i) ct_q[i] = bf16(q_acc[i]);
  }

  auto tQd = tensor<device bf16, extents<int32_t, 32, 32>, tensor_inline>(
      nullptr, extents<int32_t, 32, 32>(), array<int32_t, 2>{1, 32});
  auto tKd = tensor<device bf16, extents<int32_t, 32, 32>, tensor_inline>(
      nullptr, extents<int32_t, 32, 32>(), array<int32_t, 2>{1, ld});
  auto ct_p = op_pv_m.template get_left_input_cooperative_tensor<bf16, bf16, float>();
  auto o_acc = op_pv_m.template get_destination_cooperative_tensor<decltype(tQd), decltype(tKd), float>();
  auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tQd), decltype(tKd), float>();

  const short2 sc = m10_ct32_coord(lane);
  const int sx = int(sc.x), sy = int(sc.y);
  const float lo = -1.0e8f, hi = 1.0e8f, scale = p.scale;
  const int r0 = q0 + sy, r1 = r0 + 8, r2 = r0 + 16, r3 = r0 + 24;
  const bool r0ok = Q_FULL ? true : (r0 < N);
  const bool r1ok = Q_FULL ? true : (r1 < N);
  const bool r2ok = Q_FULL ? true : (r2 < N);
  const bool r3ok = Q_FULL ? true : (r3 < N);
  const device bf16* br0 = bp + long(Q_FULL ? r0 : min(r0, N - 1)) * long(N) + sx;
  const device bf16* br1 = bp + long(Q_FULL ? r1 : min(r1, N - 1)) * long(N) + sx;
  const device bf16* br2 = bp + long(Q_FULL ? r2 : min(r2, N - 1)) * long(N) + sx;
  const device bf16* br3 = bp + long(Q_FULL ? r3 : min(r3, N - 1)) * long(N) + sx;
  const device bf16* mps = mp + sx;
  const device bf16* kptr = Kp;
  const device bf16* vptr = Vp;

  float row_m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float row_l[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  auto row_tile_max = [&](short b0) -> float {
    float v = max(max(max(s_acc[b0 + 0], s_acc[b0 + 1]), max(s_acc[b0 + 2], s_acc[b0 + 3])),
                  max(max(s_acc[b0 + 8], s_acc[b0 + 9]), max(s_acc[b0 + 10], s_acc[b0 + 11])));
    v = max(v, simd_shuffle_xor(v, ushort(1)));
    v = max(v, simd_shuffle_xor(v, ushort(8)));
    return v;
  };

  auto load_add_mask_bias_full = [&]() {
    if constexpr (FAST_MB) {
      const bf16x4 m0v = *(const device bf16x4*)(mps);
      const bf16x4 m1v = *(const device bf16x4*)(mps + 16);
      const bf16x4 b00 = *(const device bf16x4*)(br0), b01 = *(const device bf16x4*)(br0 + 16);
      const bf16x4 b10 = *(const device bf16x4*)(br1), b11 = *(const device bf16x4*)(br1 + 16);
      const bf16x4 b20 = *(const device bf16x4*)(br2), b21 = *(const device bf16x4*)(br2 + 16);
      const bf16x4 b30 = *(const device bf16x4*)(br3), b31 = *(const device bf16x4*)(br3 + 16);
      #pragma unroll
      for (short j = 0; j < 4; ++j) {
        const float m0 = float(m0v[j]), m1 = float(m1v[j]);
        if constexpr (Q_FULL) {
          s_acc[ 0 + j] = clamp(fma(s_acc[ 0 + j], scale, m0 + float(b00[j])), lo, hi);
          s_acc[ 8 + j] = clamp(fma(s_acc[ 8 + j], scale, m1 + float(b01[j])), lo, hi);
          s_acc[ 4 + j] = clamp(fma(s_acc[ 4 + j], scale, m0 + float(b10[j])), lo, hi);
          s_acc[12 + j] = clamp(fma(s_acc[12 + j], scale, m1 + float(b11[j])), lo, hi);
          s_acc[16 + j] = clamp(fma(s_acc[16 + j], scale, m0 + float(b20[j])), lo, hi);
          s_acc[24 + j] = clamp(fma(s_acc[24 + j], scale, m1 + float(b21[j])), lo, hi);
          s_acc[20 + j] = clamp(fma(s_acc[20 + j], scale, m0 + float(b30[j])), lo, hi);
          s_acc[28 + j] = clamp(fma(s_acc[28 + j], scale, m1 + float(b31[j])), lo, hi);
        } else {
          s_acc[ 0 + j] = r0ok ? clamp(fma(s_acc[ 0 + j], scale, m0 + float(b00[j])), lo, hi) : -INFINITY;
          s_acc[ 8 + j] = r0ok ? clamp(fma(s_acc[ 8 + j], scale, m1 + float(b01[j])), lo, hi) : -INFINITY;
          s_acc[ 4 + j] = r1ok ? clamp(fma(s_acc[ 4 + j], scale, m0 + float(b10[j])), lo, hi) : -INFINITY;
          s_acc[12 + j] = r1ok ? clamp(fma(s_acc[12 + j], scale, m1 + float(b11[j])), lo, hi) : -INFINITY;
          s_acc[16 + j] = r2ok ? clamp(fma(s_acc[16 + j], scale, m0 + float(b20[j])), lo, hi) : -INFINITY;
          s_acc[24 + j] = r2ok ? clamp(fma(s_acc[24 + j], scale, m1 + float(b21[j])), lo, hi) : -INFINITY;
          s_acc[20 + j] = r3ok ? clamp(fma(s_acc[20 + j], scale, m0 + float(b30[j])), lo, hi) : -INFINITY;
          s_acc[28 + j] = r3ok ? clamp(fma(s_acc[28 + j], scale, m1 + float(b31[j])), lo, hi) : -INFINITY;
        }
      }
    } else {
      #pragma unroll
      for (short j = 0; j < 4; ++j) {
        const float m0 = float(mps[j]), m1 = float(mps[16 + j]);
        s_acc[ 0 + j] = r0ok ? clamp(fma(s_acc[ 0 + j], scale, m0 + float(br0[j])), lo, hi) : -INFINITY;
        s_acc[ 8 + j] = r0ok ? clamp(fma(s_acc[ 8 + j], scale, m1 + float(br0[16 + j])), lo, hi) : -INFINITY;
        s_acc[ 4 + j] = r1ok ? clamp(fma(s_acc[ 4 + j], scale, m0 + float(br1[j])), lo, hi) : -INFINITY;
        s_acc[12 + j] = r1ok ? clamp(fma(s_acc[12 + j], scale, m1 + float(br1[16 + j])), lo, hi) : -INFINITY;
        s_acc[16 + j] = r2ok ? clamp(fma(s_acc[16 + j], scale, m0 + float(br2[j])), lo, hi) : -INFINITY;
        s_acc[24 + j] = r2ok ? clamp(fma(s_acc[24 + j], scale, m1 + float(br2[16 + j])), lo, hi) : -INFINITY;
        s_acc[20 + j] = r3ok ? clamp(fma(s_acc[20 + j], scale, m0 + float(br3[j])), lo, hi) : -INFINITY;
        s_acc[28 + j] = r3ok ? clamp(fma(s_acc[28 + j], scale, m1 + float(br3[16 + j])), lo, hi) : -INFINITY;
      }
    }
  };

  // Phase 2a: Peeled k0 == 0 full tile (N >= 160 guarantees n_full >= 160)
  // Zero rescale of O; uses mode::multiply directly into o_acc!
  {
    auto sK = tensor<device bf16, extents<int32_t, 32, 32>, tensor_inline>(
        const_cast<device bf16*>(kptr), extents<int32_t, 32, 32>(), array<int32_t, 2>{1, ld});
    op_qk.run(ct_q, sK, s_acc);
    load_add_mask_bias_full();
    row_m[0] = row_tile_max(0);
    row_m[1] = row_tile_max(4);
    row_m[2] = row_tile_max(16);
    row_m[3] = row_tile_max(20);
    #pragma unroll
    for (short r = 0; r < 4; ++r) {
      const float mi = row_m[r];
      const short b0 = (r == 0) ? 0 : (r == 1) ? 4 : (r == 2) ? 16 : 20;
      float ls = 0.0f;
      #pragma unroll
      for (short j = 0; j < 4; ++j) {
        float e0, e1;
        if constexpr (Q_FULL) {
          e0 = metal::precise::exp2((s_acc[b0 + j] - mi) * kLog2E);
          e1 = metal::precise::exp2((s_acc[b0 + 8 + j] - mi) * kLog2E);
        } else {
          e0 = isinf(s_acc[b0 + j]) ? 0.0f : metal::precise::exp2((s_acc[b0 + j] - mi) * kLog2E);
          e1 = isinf(s_acc[b0 + 8 + j]) ? 0.0f : metal::precise::exp2((s_acc[b0 + 8 + j] - mi) * kLog2E);
        }
        ls += e0 + e1;
        ct_p[b0 + j] = bf16(e0);
        ct_p[b0 + 8 + j] = bf16(e1);
      }
      ls += simd_shuffle_xor(ls, ushort(1));
      ls += simd_shuffle_xor(ls, ushort(8));
      row_l[r] = ls;
    }
    auto sV = tensor<device bf16, extents<int32_t, 32, 32>, tensor_inline>(
        const_cast<device bf16*>(vptr), extents<int32_t, 32, 32>(), array<int32_t, 2>{1, ld});
    op_pv_m.run(ct_p, sV, o_acc);
    kptr += 32 * ld;
    vptr += 32 * ld;
    mps += 32;
    br0 += 32; br1 += 32; br2 += 32; br3 += 32;
  }

  // Phase 2b: Interior full tiles (k0 = 32 .. n_full - 32)
  // Exact 0-ULP conditional rescale: skip exp2 and O*=ai whenever mx[r] <= row_m[r].
  for (int k0 = 32; k0 < n_full; k0 += 32) {
    auto sK = tensor<device bf16, extents<int32_t, 32, 32>, tensor_inline>(
        const_cast<device bf16*>(kptr), extents<int32_t, 32, 32>(), array<int32_t, 2>{1, ld});
    op_qk.run(ct_q, sK, s_acc);
    load_add_mask_bias_full();
    const float mx0 = row_tile_max(0);
    const float mx1 = row_tile_max(4);
    const float mx2 = row_tile_max(16);
    const float mx3 = row_tile_max(20);
    if (mx0 > row_m[0]) {
      float a = metal::precise::exp2((row_m[0] - mx0) * kLog2E);
      row_m[0] = mx0; row_l[0] *= a;
      #pragma unroll
      for (short j = 0; j < 4; ++j) { o_acc[ 0 + j] *= a; o_acc[ 8 + j] *= a; }
    }
    if (mx1 > row_m[1]) {
      float a = metal::precise::exp2((row_m[1] - mx1) * kLog2E);
      row_m[1] = mx1; row_l[1] *= a;
      #pragma unroll
      for (short j = 0; j < 4; ++j) { o_acc[ 4 + j] *= a; o_acc[12 + j] *= a; }
    }
    if (mx2 > row_m[2]) {
      float a = metal::precise::exp2((row_m[2] - mx2) * kLog2E);
      row_m[2] = mx2; row_l[2] *= a;
      #pragma unroll
      for (short j = 0; j < 4; ++j) { o_acc[16 + j] *= a; o_acc[24 + j] *= a; }
    }
    if (mx3 > row_m[3]) {
      float a = metal::precise::exp2((row_m[3] - mx3) * kLog2E);
      row_m[3] = mx3; row_l[3] *= a;
      #pragma unroll
      for (short j = 0; j < 4; ++j) { o_acc[20 + j] *= a; o_acc[28 + j] *= a; }
    }
    #pragma unroll
    for (short r = 0; r < 4; ++r) {
      const float mi = row_m[r];
      const short b0 = (r == 0) ? 0 : (r == 1) ? 4 : (r == 2) ? 16 : 20;
      float ls = 0.0f;
      #pragma unroll
      for (short j = 0; j < 4; ++j) {
        float e0, e1;
        if constexpr (Q_FULL) {
          e0 = metal::precise::exp2((s_acc[b0 + j] - mi) * kLog2E);
          e1 = metal::precise::exp2((s_acc[b0 + 8 + j] - mi) * kLog2E);
        } else {
          e0 = isinf(s_acc[b0 + j]) ? 0.0f : metal::precise::exp2((s_acc[b0 + j] - mi) * kLog2E);
          e1 = isinf(s_acc[b0 + 8 + j]) ? 0.0f : metal::precise::exp2((s_acc[b0 + 8 + j] - mi) * kLog2E);
        }
        ls += e0 + e1;
        ct_p[b0 + j] = bf16(e0);
        ct_p[b0 + 8 + j] = bf16(e1);
      }
      ls += simd_shuffle_xor(ls, ushort(1));
      ls += simd_shuffle_xor(ls, ushort(8));
      row_l[r] += ls;
    }
    auto sV = tensor<device bf16, extents<int32_t, 32, 32>, tensor_inline>(
        const_cast<device bf16*>(vptr), extents<int32_t, 32, 32>(), array<int32_t, 2>{1, ld});
    op_pv_a.run(ct_p, sV, o_acc);
    kptr += 32 * ld;
    vptr += 32 * ld;
    mps += 32;
    br0 += 32; br1 += 32; br2 += 32; br3 += 32;
  }

  // Phase 2c: Specialized partial K tail (N % 32 != 0).
  //   K_TAIL_KIND == 1: static extents<32,16> (zero dextents, zero register bloat: 464, 624)
  //   K_TAIL_KIND == 2: static extents<32,16> + overlapping 16 masked sx>=8 (184)
  //   K_TAIL_KIND == 3: vectorized bf16x4 dextents(32, k_rem) (all other N % 4 == 0)
  //   K_TAIL_KIND == 4: scalar bounds-checked dextents(32, k_rem) (odd N / unaligned)
  if constexpr (K_TAIL_KIND == 1 || K_TAIL_KIND == 2) {
    constexpr auto d_qk16 = matmul2d_descriptor(32, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d_pv16 = matmul2d_descriptor(32, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_qk16, execution_simdgroup> op_qk16;
    matmul2d<d_pv16, execution_simdgroup> op_pv16;
    auto cp16 = op_pv16.template get_left_input_cooperative_tensor<bf16, bf16, float>();
    auto row_tile_max16 = [&](const thread auto& s16, short b0) -> float {
      float v = max(max(s16[b0 + 0], s16[b0 + 1]), max(s16[b0 + 2], s16[b0 + 3]));
      v = max(v, simd_shuffle_xor(v, ushort(1)));
      v = max(v, simd_shuffle_xor(v, ushort(8)));
      return v;
    };
    if constexpr (K_TAIL_KIND == 1) {
      // Exact 16 cols [n_full, n_full + 16)
      auto sK = tensor<device bf16, extents<int32_t, 32, 16>, tensor_inline>(
          const_cast<device bf16*>(kptr), extents<int32_t, 32, 16>(), array<int32_t, 2>{1, ld});
      auto s16 = op_qk16.template get_destination_cooperative_tensor<decltype(tQd), decltype(sK), float>();
      op_qk16.run(ct_q, sK, s16);
      const bf16x4 m0v = *(const device bf16x4*)(mps);
      const bf16x4 b00 = *(const device bf16x4*)(br0);
      const bf16x4 b10 = *(const device bf16x4*)(br1);
      const bf16x4 b20 = *(const device bf16x4*)(br2);
      const bf16x4 b30 = *(const device bf16x4*)(br3);
      #pragma unroll
      for (short j = 0; j < 4; ++j) {
        const float m0 = float(m0v[j]);
        s16[ 0 + j] = clamp(fma(s16[ 0 + j], scale, m0 + float(b00[j])), lo, hi);
        s16[ 4 + j] = clamp(fma(s16[ 4 + j], scale, m0 + float(b10[j])), lo, hi);
        s16[ 8 + j] = clamp(fma(s16[ 8 + j], scale, m0 + float(b20[j])), lo, hi);
        s16[12 + j] = clamp(fma(s16[12 + j], scale, m0 + float(b30[j])), lo, hi);
      }
      const float mx0 = row_tile_max16(s16, 0), mx1 = row_tile_max16(s16, 4);
      const float mx2 = row_tile_max16(s16, 8), mx3 = row_tile_max16(s16, 12);
      if (mx0 > row_m[0]) { float a = metal::precise::exp2((row_m[0] - mx0) * kLog2E); row_m[0] = mx0; row_l[0] *= a; for (short j = 0; j < 4; ++j) { o_acc[ 0 + j] *= a; o_acc[ 8 + j] *= a; } }
      if (mx1 > row_m[1]) { float a = metal::precise::exp2((row_m[1] - mx1) * kLog2E); row_m[1] = mx1; row_l[1] *= a; for (short j = 0; j < 4; ++j) { o_acc[ 4 + j] *= a; o_acc[12 + j] *= a; } }
      if (mx2 > row_m[2]) { float a = metal::precise::exp2((row_m[2] - mx2) * kLog2E); row_m[2] = mx2; row_l[2] *= a; for (short j = 0; j < 4; ++j) { o_acc[16 + j] *= a; o_acc[24 + j] *= a; } }
      if (mx3 > row_m[3]) { float a = metal::precise::exp2((row_m[3] - mx3) * kLog2E); row_m[3] = mx3; row_l[3] *= a; for (short j = 0; j < 4; ++j) { o_acc[20 + j] *= a; o_acc[28 + j] *= a; } }
      #pragma unroll
      for (short r = 0; r < 4; ++r) {
        const float mi = row_m[r]; float ls = 0.0f; const short b0 = r * 4;
        #pragma unroll
        for (short j = 0; j < 4; ++j) {
          float e0 = metal::precise::exp2((s16[b0 + j] - mi) * kLog2E);
          ls += e0; cp16[b0 + j] = bf16(e0);
        }
        ls += simd_shuffle_xor(ls, ushort(1));
        ls += simd_shuffle_xor(ls, ushort(8));
        row_l[r] += ls;
      }
      auto sV = tensor<device bf16, extents<int32_t, 32, 16>, tensor_inline>(
          const_cast<device bf16*>(vptr), extents<int32_t, 32, 16>(), array<int32_t, 2>{1, ld});
      op_pv16.run(cp16, sV, o_acc);
    } else {
      // K_TAIL_KIND == 2: Shared-max 16+8 tail [n_full, n_full + 24).
      // Compute both subtiles before updating row_m, rescaling o_acc, or
      // rounding probabilities to BF16; pair row_l terms via xor-8 shuffle
      // to match kvc_exact_attn_32 0-ULP.
      auto sKa = tensor<device bf16, extents<int32_t, 32, 16>, tensor_inline>(
          const_cast<device bf16*>(kptr), extents<int32_t, 32, 16>(), array<int32_t, 2>{1, ld});
      auto s16a = op_qk16.template get_destination_cooperative_tensor<decltype(tQd), decltype(sKa), float>();
      op_qk16.run(ct_q, sKa, s16a);
      {
        const bf16x4 m0v = *(const device bf16x4*)(mps);
        const bf16x4 b00 = *(const device bf16x4*)(br0);
        const bf16x4 b10 = *(const device bf16x4*)(br1);
        const bf16x4 b20 = *(const device bf16x4*)(br2);
        const bf16x4 b30 = *(const device bf16x4*)(br3);
        #pragma unroll
        for (short j = 0; j < 4; ++j) {
          const float m0 = float(m0v[j]);
          s16a[ 0 + j] = clamp(fma(s16a[ 0 + j], scale, m0 + float(b00[j])), lo, hi);
          s16a[ 4 + j] = clamp(fma(s16a[ 4 + j], scale, m0 + float(b10[j])), lo, hi);
          s16a[ 8 + j] = clamp(fma(s16a[ 8 + j], scale, m0 + float(b20[j])), lo, hi);
          s16a[12 + j] = clamp(fma(s16a[12 + j], scale, m0 + float(b30[j])), lo, hi);
        }
      }
      const device bf16* kptr_b = kptr + 8 * ld;
      const device bf16* vptr_b = vptr + 8 * ld;
      auto sKb = tensor<device bf16, extents<int32_t, 32, 16>, tensor_inline>(
          const_cast<device bf16*>(kptr_b), extents<int32_t, 32, 16>(), array<int32_t, 2>{1, ld});
      auto s16b = op_qk16.template get_destination_cooperative_tensor<decltype(tQd), decltype(sKb), float>();
      op_qk16.run(ct_q, sKb, s16b);
      const bool ok0 = (sx >= 8);
      {
        const bf16x4 m0v = *(const device bf16x4*)(mps + 8);
        const bf16x4 b00 = *(const device bf16x4*)(br0 + 8);
        const bf16x4 b10 = *(const device bf16x4*)(br1 + 8);
        const bf16x4 b20 = *(const device bf16x4*)(br2 + 8);
        const bf16x4 b30 = *(const device bf16x4*)(br3 + 8);
        #pragma unroll
        for (short j = 0; j < 4; ++j) {
          const float m0 = float(m0v[j]);
          s16b[ 0 + j] = ok0 ? clamp(fma(s16b[ 0 + j], scale, m0 + float(b00[j])), lo, hi) : -INFINITY;
          s16b[ 4 + j] = ok0 ? clamp(fma(s16b[ 4 + j], scale, m0 + float(b10[j])), lo, hi) : -INFINITY;
          s16b[ 8 + j] = ok0 ? clamp(fma(s16b[ 8 + j], scale, m0 + float(b20[j])), lo, hi) : -INFINITY;
          s16b[12 + j] = ok0 ? clamp(fma(s16b[12 + j], scale, m0 + float(b30[j])), lo, hi) : -INFINITY;
        }
      }
      const float mx0 = max(row_tile_max16(s16a, 0),  row_tile_max16(s16b, 0));
      const float mx1 = max(row_tile_max16(s16a, 4),  row_tile_max16(s16b, 4));
      const float mx2 = max(row_tile_max16(s16a, 8),  row_tile_max16(s16b, 8));
      const float mx3 = max(row_tile_max16(s16a, 12), row_tile_max16(s16b, 12));
      if (mx0 > row_m[0]) { float a = metal::precise::exp2((row_m[0] - mx0) * kLog2E); row_m[0] = mx0; row_l[0] *= a; for (short j = 0; j < 4; ++j) { o_acc[ 0 + j] *= a; o_acc[ 8 + j] *= a; } }
      if (mx1 > row_m[1]) { float a = metal::precise::exp2((row_m[1] - mx1) * kLog2E); row_m[1] = mx1; row_l[1] *= a; for (short j = 0; j < 4; ++j) { o_acc[ 4 + j] *= a; o_acc[12 + j] *= a; } }
      if (mx2 > row_m[2]) { float a = metal::precise::exp2((row_m[2] - mx2) * kLog2E); row_m[2] = mx2; row_l[2] *= a; for (short j = 0; j < 4; ++j) { o_acc[16 + j] *= a; o_acc[24 + j] *= a; } }
      if (mx3 > row_m[3]) { float a = metal::precise::exp2((row_m[3] - mx3) * kLog2E); row_m[3] = mx3; row_l[3] *= a; for (short j = 0; j < 4; ++j) { o_acc[20 + j] *= a; o_acc[28 + j] *= a; } }
      auto cp16b = op_pv16.template get_left_input_cooperative_tensor<bf16, bf16, float>();
      #pragma unroll
      for (short r = 0; r < 4; ++r) {
        const float mi = row_m[r]; float ls = 0.0f; const short b0 = r * 4;
        #pragma unroll
        for (short j = 0; j < 4; ++j) {
          const float ea = metal::precise::exp2((s16a[b0 + j] - mi) * kLog2E);
          const float eb = ok0 ? metal::precise::exp2((s16b[b0 + j] - mi) * kLog2E) : 0.0f;
          const float eb_paired = simd_shuffle_xor(eb, ushort(8));
          const float e1 = (sx < 8) ? eb_paired : 0.0f;
          ls += ea + e1;
          cp16[b0 + j] = bf16(ea);
          cp16b[b0 + j] = bf16(eb);
        }
        ls += simd_shuffle_xor(ls, ushort(1));
        ls += simd_shuffle_xor(ls, ushort(8));
        row_l[r] += ls;
      }
      auto sVa = tensor<device bf16, extents<int32_t, 32, 16>, tensor_inline>(
          const_cast<device bf16*>(vptr), extents<int32_t, 32, 16>(), array<int32_t, 2>{1, ld});
      op_pv16.run(cp16, sVa, o_acc);
      auto sVb = tensor<device bf16, extents<int32_t, 32, 16>, tensor_inline>(
          const_cast<device bf16*>(vptr_b), extents<int32_t, 32, 16>(), array<int32_t, 2>{1, ld});
      op_pv16.run(cp16b, sVb, o_acc);
    }
  } else if constexpr (K_TAIL_KIND == 3) {
    const int k_rem = N - n_full;
    auto tKt = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bf16*>(kptr), dextents<int32_t, 2>(32, k_rem), array<int32_t, 2>{1, ld});
    auto sK = tKt.slice(0, 0);
    op_qk.run(ct_q, sK, s_acc);
    const bool ok0 = (sx < k_rem), ok1 = (sx + 16 < k_rem);
    const bf16x4 m0v = ok0 ? *(const device bf16x4*)(mps) : bf16x4(bf16(0.0f));
    const bf16x4 m1v = ok1 ? *(const device bf16x4*)(mps + 16) : bf16x4(bf16(0.0f));
    const bf16x4 b00 = ok0 ? *(const device bf16x4*)(br0) : bf16x4(bf16(0.0f));
    const bf16x4 b01 = ok1 ? *(const device bf16x4*)(br0 + 16) : bf16x4(bf16(0.0f));
    const bf16x4 b10 = ok0 ? *(const device bf16x4*)(br1) : bf16x4(bf16(0.0f));
    const bf16x4 b11 = ok1 ? *(const device bf16x4*)(br1 + 16) : bf16x4(bf16(0.0f));
    const bf16x4 b20 = ok0 ? *(const device bf16x4*)(br2) : bf16x4(bf16(0.0f));
    const bf16x4 b21 = ok1 ? *(const device bf16x4*)(br2 + 16) : bf16x4(bf16(0.0f));
    const bf16x4 b30 = ok0 ? *(const device bf16x4*)(br3) : bf16x4(bf16(0.0f));
    const bf16x4 b31 = ok1 ? *(const device bf16x4*)(br3 + 16) : bf16x4(bf16(0.0f));
    #pragma unroll
    for (short j = 0; j < 4; ++j) {
      const float m0 = float(m0v[j]), m1 = float(m1v[j]);
      s_acc[ 0 + j] = ok0 ? clamp(fma(s_acc[ 0 + j], scale, m0 + float(b00[j])), lo, hi) : -INFINITY;
      s_acc[ 8 + j] = ok1 ? clamp(fma(s_acc[ 8 + j], scale, m1 + float(b01[j])), lo, hi) : -INFINITY;
      s_acc[ 4 + j] = ok0 ? clamp(fma(s_acc[ 4 + j], scale, m0 + float(b10[j])), lo, hi) : -INFINITY;
      s_acc[12 + j] = ok1 ? clamp(fma(s_acc[12 + j], scale, m1 + float(b11[j])), lo, hi) : -INFINITY;
      s_acc[16 + j] = ok0 ? clamp(fma(s_acc[16 + j], scale, m0 + float(b20[j])), lo, hi) : -INFINITY;
      s_acc[24 + j] = ok1 ? clamp(fma(s_acc[24 + j], scale, m1 + float(b21[j])), lo, hi) : -INFINITY;
      s_acc[20 + j] = ok0 ? clamp(fma(s_acc[20 + j], scale, m0 + float(b30[j])), lo, hi) : -INFINITY;
      s_acc[28 + j] = ok1 ? clamp(fma(s_acc[28 + j], scale, m1 + float(b31[j])), lo, hi) : -INFINITY;
    }
    const float mx0 = row_tile_max(0), mx1 = row_tile_max(4);
    const float mx2 = row_tile_max(16), mx3 = row_tile_max(20);
    if (mx0 > row_m[0]) { float a = metal::precise::exp2((row_m[0] - mx0) * kLog2E); row_m[0] = mx0; row_l[0] *= a; for (short j = 0; j < 4; ++j) { o_acc[ 0 + j] *= a; o_acc[ 8 + j] *= a; } }
    if (mx1 > row_m[1]) { float a = metal::precise::exp2((row_m[1] - mx1) * kLog2E); row_m[1] = mx1; row_l[1] *= a; for (short j = 0; j < 4; ++j) { o_acc[ 4 + j] *= a; o_acc[12 + j] *= a; } }
    if (mx2 > row_m[2]) { float a = metal::precise::exp2((row_m[2] - mx2) * kLog2E); row_m[2] = mx2; row_l[2] *= a; for (short j = 0; j < 4; ++j) { o_acc[16 + j] *= a; o_acc[24 + j] *= a; } }
    if (mx3 > row_m[3]) { float a = metal::precise::exp2((row_m[3] - mx3) * kLog2E); row_m[3] = mx3; row_l[3] *= a; for (short j = 0; j < 4; ++j) { o_acc[20 + j] *= a; o_acc[28 + j] *= a; } }
    #pragma unroll
    for (short r = 0; r < 4; ++r) {
      const float mi = row_m[r]; float ls = 0.0f;
      const short b0 = (r == 0) ? 0 : (r == 1) ? 4 : (r == 2) ? 16 : 20;
      #pragma unroll
      for (short j = 0; j < 4; ++j) {
        const float e0 = ok0 ? metal::precise::exp2((s_acc[b0 + j] - mi) * kLog2E) : 0.0f;
        const float e1 = ok1 ? metal::precise::exp2((s_acc[b0 + 8 + j] - mi) * kLog2E) : 0.0f;
        ls += e0 + e1; ct_p[b0 + j] = bf16(e0); ct_p[b0 + 8 + j] = bf16(e1);
      }
      ls += simd_shuffle_xor(ls, ushort(1));
      ls += simd_shuffle_xor(ls, ushort(8));
      row_l[r] += ls;
    }
    auto tVt = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bf16*>(vptr), dextents<int32_t, 2>(32, k_rem), array<int32_t, 2>{1, ld});
    auto sV = tVt.slice(0, 0);
    op_pv_a.run(ct_p, sV, o_acc);
  } else if constexpr (K_TAIL_KIND == 4) {
  if (n_full < N) {
    const int k_rem = N - n_full;
    auto tKt = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bf16*>(kptr), dextents<int32_t, 2>(32, k_rem), array<int32_t, 2>{1, ld});
    auto sK = tKt.slice(0, 0);
    op_qk.run(ct_q, sK, s_acc);
    const device bf16* m_tail = mps - sx;
    const device bf16* b0_tail = br0 - sx;
    const device bf16* b1_tail = br1 - sx;
    const device bf16* b2_tail = br2 - sx;
    const device bf16* b3_tail = br3 - sx;
    #pragma unroll
    for (short j = 0; j < 4; ++j) {
      const int c0 = sx + int(j);
      const int c1 = c0 + 16;
      const bool c0ok = (c0 < k_rem);
      const bool c1ok = (c1 < k_rem);
      const float m0 = c0ok ? float(m_tail[c0]) : 0.0f;
      const float m1 = c1ok ? float(m_tail[c1]) : 0.0f;
      s_acc[ 0 + j] = (r0ok && c0ok) ? clamp(fma(s_acc[ 0 + j], scale, m0 + float(b0_tail[c0])), lo, hi) : -INFINITY;
      s_acc[ 8 + j] = (r0ok && c1ok) ? clamp(fma(s_acc[ 8 + j], scale, m1 + float(b0_tail[c1])), lo, hi) : -INFINITY;
      s_acc[ 4 + j] = (r1ok && c0ok) ? clamp(fma(s_acc[ 4 + j], scale, m0 + float(b1_tail[c0])), lo, hi) : -INFINITY;
      s_acc[12 + j] = (r1ok && c1ok) ? clamp(fma(s_acc[12 + j], scale, m1 + float(b1_tail[c1])), lo, hi) : -INFINITY;
      s_acc[16 + j] = (r2ok && c0ok) ? clamp(fma(s_acc[16 + j], scale, m0 + float(b2_tail[c0])), lo, hi) : -INFINITY;
      s_acc[24 + j] = (r2ok && c1ok) ? clamp(fma(s_acc[24 + j], scale, m1 + float(b2_tail[c1])), lo, hi) : -INFINITY;
      s_acc[20 + j] = (r3ok && c0ok) ? clamp(fma(s_acc[20 + j], scale, m0 + float(b3_tail[c0])), lo, hi) : -INFINITY;
      s_acc[28 + j] = (r3ok && c1ok) ? clamp(fma(s_acc[28 + j], scale, m1 + float(b3_tail[c1])), lo, hi) : -INFINITY;
    }
    const float mx0 = row_tile_max(0);
    const float mx1 = row_tile_max(4);
    const float mx2 = row_tile_max(16);
    const float mx3 = row_tile_max(20);
    if (mx0 > row_m[0]) {
      float a = isinf(row_m[0]) ? 0.0f : metal::precise::exp2((row_m[0] - mx0) * kLog2E);
      row_m[0] = mx0; row_l[0] *= a;
      #pragma unroll
      for (short j = 0; j < 4; ++j) { o_acc[ 0 + j] *= a; o_acc[ 8 + j] *= a; }
    }
    if (mx1 > row_m[1]) {
      float a = isinf(row_m[1]) ? 0.0f : metal::precise::exp2((row_m[1] - mx1) * kLog2E);
      row_m[1] = mx1; row_l[1] *= a;
      #pragma unroll
      for (short j = 0; j < 4; ++j) { o_acc[ 4 + j] *= a; o_acc[12 + j] *= a; }
    }
    if (mx2 > row_m[2]) {
      float a = isinf(row_m[2]) ? 0.0f : metal::precise::exp2((row_m[2] - mx2) * kLog2E);
      row_m[2] = mx2; row_l[2] *= a;
      #pragma unroll
      for (short j = 0; j < 4; ++j) { o_acc[16 + j] *= a; o_acc[24 + j] *= a; }
    }
    if (mx3 > row_m[3]) {
      float a = isinf(row_m[3]) ? 0.0f : metal::precise::exp2((row_m[3] - mx3) * kLog2E);
      row_m[3] = mx3; row_l[3] *= a;
      #pragma unroll
      for (short j = 0; j < 4; ++j) { o_acc[20 + j] *= a; o_acc[28 + j] *= a; }
    }
    #pragma unroll
    for (short r = 0; r < 4; ++r) {
      const float mi = row_m[r];
      const short b0 = (r == 0) ? 0 : (r == 1) ? 4 : (r == 2) ? 16 : 20;
      float ls = 0.0f;
      #pragma unroll
      for (short j = 0; j < 4; ++j) {
        float e0 = isinf(s_acc[b0 + j]) ? 0.0f : metal::precise::exp2((s_acc[b0 + j] - mi) * kLog2E);
        float e1 = isinf(s_acc[b0 + 8 + j]) ? 0.0f : metal::precise::exp2((s_acc[b0 + 8 + j] - mi) * kLog2E);
        ls += e0 + e1;
        ct_p[b0 + j] = bf16(e0);
        ct_p[b0 + 8 + j] = bf16(e1);
      }
      ls += simd_shuffle_xor(ls, ushort(1));
      ls += simd_shuffle_xor(ls, ushort(8));
      row_l[r] += ls;
    }
    auto tVt = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bf16*>(vptr), dextents<int32_t, 2>(32, k_rem), array<int32_t, 2>{1, ld});
    auto sV = tVt.slice(0, 0);
    op_pv_a.run(ct_p, sV, o_acc);
  }
  }

  // Normalize O and save exact natural-unit LSE {row_m, 1 / row_l}
  #pragma unroll
  for (short r = 0; r < 4; ++r) {
    const float inv = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;
    const short b0 = (r == 0) ? 0 : (r == 1) ? 4 : (r == 2) ? 16 : 20;
    #pragma unroll
    for (short j = 0; j < 4; ++j) { o_acc[b0 + j] *= inv; o_acc[b0 + 8 + j] *= inv; }
    if (p.save_lse != 0 && sx == 0) {
      const int gr = q0 + sy + int(r) * 8;
      if ((Q_FULL || gr < N) && (!(FAST_MB && HAS_K_TAIL) || gr >= min_gr)) {
        Lp[2 * gr] = row_m[r];
        Lp[2 * gr + 1] = inv;
      }
    }
  }

  // Phase 3: G = normed @ W_g -> Y = O * sigmoid(bf16(G) + gb)
  auto tWg = tensor<device bf16, extents<int32_t, 32, 128>, tensor_inline>(
      const_cast<device bf16*>(Wgp), extents<int32_t, 32, 128>(), array<int32_t, 2>{1, p.w_g_ld});
  auto g_acc = op_proj.template get_destination_cooperative_tensor<decltype(tWq), decltype(tWg), float>();
  if constexpr (Q_FULL) {
    auto tX = tensor<device bf16, extents<int32_t, 128, 32>, tensor_inline>(
        const_cast<device bf16*>(Xp), extents<int32_t, 128, 32>(), array<int32_t, 2>{1, 128});
    op_proj.run(tX, tWg, g_acc);
  } else {
    auto tX = tensor<device bf16, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bf16*>(Xp), dextents<int32_t, 2>(128, N - q0), array<int32_t, 2>{1, 128});
    auto sX = tX.slice(0, 0);
    op_proj.run(sX, tWg, g_acc);
  }

  const bf16x4 gb0 = *(const device bf16x4*)(gbp + sx);
  const bf16x4 gb1 = *(const device bf16x4*)(gbp + sx + 16);
  #pragma unroll
  for (short r = 0; r < 4; ++r) {
    const int gr = q0 + sy + int(r) * 8;
    if ((Q_FULL || gr < N) && (!(FAST_MB && HAS_K_TAIL) || gr >= min_gr)) {
      const short b0 = (r == 0) ? 0 : (r == 1) ? 4 : (r == 2) ? 16 : 20;
      *(device bf16x4*)(Yp + long(gr) * long(hd) + sx) = bf16x4(
          bf16(o_acc[b0 + 0] * m10_kvc_sigmoid_precise(float(bf16(g_acc[b0 + 0])) + float(gb0[0]))),
          bf16(o_acc[b0 + 1] * m10_kvc_sigmoid_precise(float(bf16(g_acc[b0 + 1])) + float(gb0[1]))),
          bf16(o_acc[b0 + 2] * m10_kvc_sigmoid_precise(float(bf16(g_acc[b0 + 2])) + float(gb0[2]))),
          bf16(o_acc[b0 + 3] * m10_kvc_sigmoid_precise(float(bf16(g_acc[b0 + 3])) + float(gb0[3]))));
      *(device bf16x4*)(Yp + long(gr) * long(hd) + sx + 16) = bf16x4(
          bf16(o_acc[b0 + 8] * m10_kvc_sigmoid_precise(float(bf16(g_acc[b0 + 8])) + float(gb1[0]))),
          bf16(o_acc[b0 + 9] * m10_kvc_sigmoid_precise(float(bf16(g_acc[b0 + 9])) + float(gb1[1]))),
          bf16(o_acc[b0 + 10] * m10_kvc_sigmoid_precise(float(bf16(g_acc[b0 + 10])) + float(gb1[2]))),
          bf16(o_acc[b0 + 11] * m10_kvc_sigmoid_precise(float(bf16(g_acc[b0 + 11])) + float(gb1[3]))));
    }
  }
}

kernel void fbc_kv_coop_fwd_m10_a32(
    const device bf16* normed [[buffer(0)]],
    const device bf16* kv [[buffer(1)]],
    const device bf16* w_q [[buffer(2)]],
    const device bf16* w_g [[buffer(3)]],
    const device bf16* gb [[buffer(4)]],
    const device bf16* mask [[buffer(5)]],
    const device bf16* bias [[buffer(6)]],
    device bf16* Y [[buffer(7)]],
    device float* L [[buffer(8)]],
    constant KvcFwdParams& p [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  m10_kvcoop_exact_impl<true, true, 0, false>(
      normed, kv, w_q, w_g, gb, mask, bias, Y, L, p, tgpig, sg, lane);
}

kernel void fbc_kv_coop_fwd_m10_st16(
    const device bf16* normed [[buffer(0)]],
    const device bf16* kv [[buffer(1)]],
    const device bf16* w_q [[buffer(2)]],
    const device bf16* w_g [[buffer(3)]],
    const device bf16* gb [[buffer(4)]],
    const device bf16* mask [[buffer(5)]],
    const device bf16* bias [[buffer(6)]],
    device bf16* Y [[buffer(7)]],
    device float* L [[buffer(8)]],
    constant KvcFwdParams& p [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  m10_kvcoop_exact_impl<true, true, 1, false>(
      normed, kv, w_q, w_g, gb, mask, bias, Y, L, p, tgpig, sg, lane);
}

kernel void fbc_kv_coop_fwd_m10_st24(
    const device bf16* normed [[buffer(0)]],
    const device bf16* kv [[buffer(1)]],
    const device bf16* w_q [[buffer(2)]],
    const device bf16* w_g [[buffer(3)]],
    const device bf16* gb [[buffer(4)]],
    const device bf16* mask [[buffer(5)]],
    const device bf16* bias [[buffer(6)]],
    device bf16* Y [[buffer(7)]],
    device float* L [[buffer(8)]],
    constant KvcFwdParams& p [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  m10_kvcoop_exact_impl<true, true, 2, false>(
      normed, kv, w_q, w_g, gb, mask, bias, Y, L, p, tgpig, sg, lane);
}

kernel void fbc_kv_coop_fwd_m10_dvec(
    const device bf16* normed [[buffer(0)]],
    const device bf16* kv [[buffer(1)]],
    const device bf16* w_q [[buffer(2)]],
    const device bf16* w_g [[buffer(3)]],
    const device bf16* gb [[buffer(4)]],
    const device bf16* mask [[buffer(5)]],
    const device bf16* bias [[buffer(6)]],
    device bf16* Y [[buffer(7)]],
    device float* L [[buffer(8)]],
    constant KvcFwdParams& p [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  m10_kvcoop_exact_impl<true, true, 3, false>(
      normed, kv, w_q, w_g, gb, mask, bias, Y, L, p, tgpig, sg, lane);
}

kernel void fbc_kv_coop_fwd_m10_gen_qfull(
    const device bf16* normed [[buffer(0)]],
    const device bf16* kv [[buffer(1)]],
    const device bf16* w_q [[buffer(2)]],
    const device bf16* w_g [[buffer(3)]],
    const device bf16* gb [[buffer(4)]],
    const device bf16* mask [[buffer(5)]],
    const device bf16* bias [[buffer(6)]],
    device bf16* Y [[buffer(7)]],
    device float* L [[buffer(8)]],
    constant KvcFwdParams& p [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  m10_kvcoop_exact_impl<true, false, 4, false>(
      normed, kv, w_q, w_g, gb, mask, bias, Y, L, p, tgpig, sg, lane);
}

kernel void fbc_kv_coop_fwd_m10_gen_qtail(
    const device bf16* normed [[buffer(0)]],
    const device bf16* kv [[buffer(1)]],
    const device bf16* w_q [[buffer(2)]],
    const device bf16* w_g [[buffer(3)]],
    const device bf16* gb [[buffer(4)]],
    const device bf16* mask [[buffer(5)]],
    const device bf16* bias [[buffer(6)]],
    device bf16* Y [[buffer(7)]],
    device float* L [[buffer(8)]],
    constant KvcFwdParams& p [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  m10_kvcoop_exact_impl<false, false, 4, true>(
      normed, kv, w_q, w_g, gb, mask, bias, Y, L, p, tgpig, sg, lane);
}
)MSL";
  }
  std::ostringstream ss;
  ss << "using bfloat16_t = bfloat;\n"
     << kNaxHeader << "\n"
     << R"MSL(
constant float kKvcLn2  = 0.6931471805599453f;
constant int   kKvcShift = 48;
constant uint  kKvcRnLo  = uint(127 - 48 - 20) << 23;
constant uint  kKvcRnW   = 40u << 23;
constant int   kKvcNormLd = 128;

struct KvcFwdParams {
  int T;
  int B;
  int N;
  int H;
  int C;
  float scale;
  int save_lse;
  int mask_t_one;
  int mask_b_one;
  int bias_t_one;
  int gb_t_one;
  int mask_aligned4;
  int bias_aligned4;
  int normed_aligned8;
  int w_q_ld;
  int w_g_ld;
};

inline void kvc_load_frag_tg(thread frag_bf16& dst,
                             const threadgroup bf16* src,
                             int row_off, int col_off, short2 sc) {
  const bf16x4 v0 = *(const threadgroup bf16x4*)(src + (row_off + sc.y) * kKvcNormLd + col_off + sc.x);
  const bf16x4 v1 = *(const threadgroup bf16x4*)(src + (row_off + sc.y + 8) * kKvcNormLd + col_off + sc.x);
  dst[0] = v0[0]; dst[1] = v0[1]; dst[2] = v0[2]; dst[3] = v0[3];
  dst[4] = v1[0]; dst[5] = v1[1]; dst[6] = v1[2]; dst[7] = v1[3];
}

inline float kvc_row_tile_max(const thread frag_f32& f0, const thread frag_f32& f1, short i) {
  float v0 = max(max(f0[i * 4 + 0], f0[i * 4 + 1]), max(f0[i * 4 + 2], f0[i * 4 + 3]));
  float v1 = max(max(f1[i * 4 + 0], f1[i * 4 + 1]), max(f1[i * 4 + 2], f1[i * 4 + 3]));
  float v = max(v0, v1);
  v = max(v, simd_shuffle_xor(v, ushort(1)));
  v = max(v, simd_shuffle_xor(v, ushort(8)));
  return v;
}

inline void kvc_row_max_reduce(const thread frag_f32& f0, const thread frag_f32& f1, thread float row_m[2]) {
  for (short i = 0; i < 2; ++i) {
    float v = kvc_row_tile_max(f0, f1, i);
    row_m[i] = max(row_m[i], v);
  }
}

inline float kvc_sigmoid_precise(float x) {
  float e = precise::exp(-fabs(x));
  return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}

inline void kvc_load_normed_tg(threadgroup bf16* normed_tg,
                               const device bf16* Xp,
                               int q0, int N, bool q_full, bool aligned8,
                               uint tid) {
  const int c8 = int(tid & 15u) * 8;
  const int r_base = int(tid >> 4);
  if (q_full && aligned8) {
    for (int s = 0; s < 4; ++s) {
      int r = r_base + s * 8;
      *(threadgroup uint4*)(normed_tg + r * kKvcNormLd + c8) =
          *(const device uint4*)(Xp + long(q0 + r) * 128L + c8);
    }
  } else {
    for (int s = 0; s < 4; ++s) {
      int r = r_base + s * 8;
      int gr = q0 + r;
      if (gr < N) {
        if (aligned8) {
          *(threadgroup uint4*)(normed_tg + r * kKvcNormLd + c8) =
              *(const device uint4*)(Xp + long(gr) * 128L + c8);
        } else {
          const device bf16* rowp = Xp + long(gr) * 128L + c8;
          threadgroup bf16* dstp = normed_tg + r * kKvcNormLd + c8;
          for (int j = 0; j < 8; ++j) dstp[j] = rowp[j];
        }
      } else {
        *(threadgroup uint4*)(normed_tg + r * kKvcNormLd + c8) = uint4(0u);
      }
    }
  }
}

inline void kvc_proj_from_tg(const threadgroup bf16* normed_tg,
                             const device bf16* Wp, int w_ld, short2 sc,
                             thread frag_f32& af0, thread frag_f32& af1,
                             thread frag_f32& bf0, thread frag_f32& bf1,
                             bool has_q1) {
  #pragma unroll 4
  for (int c0 = 0; c0 < 128; c0 += 16) {
    frag_bf16 xa, xb, w0, w1;
    kvc_load_frag_tg(xa, normed_tg, 0, c0, sc);
    kvc_load_frag_tg(xb, normed_tg, 16, c0, sc);
    load_frag_vec(w0, Wp, c0, 0, w_ld, sc);
    load_frag_vec(w1, Wp, c0, 16, w_ld, sc);
    nax_mma_16x32x16<false>(af0, af1, xa, w0, w1);
    if (has_q1) nax_mma_16x32x16<false>(bf0, bf1, xb, w0, w1);
  }
}

inline void kvc_gate_and_store(const threadgroup bf16* normed_tg,
                               const device bf16* Wgp,
                               int w_g_ld,
                               const device bf16* gbp,
                               device bf16* Yp,
                               int q0, int q1, int N, int hd,
                               bool has_q1, short2 sc,
                               thread frag_f32& ofa0, thread frag_f32& ofa1,
                               thread frag_f32& ofb0, thread frag_f32& ofb1) {
  frag_f32 gaf0 = frag_f32(0.0f), gaf1 = frag_f32(0.0f);
  frag_f32 gbf0 = frag_f32(0.0f), gbf1 = frag_f32(0.0f);
  kvc_proj_from_tg(normed_tg, Wgp, w_g_ld, sc, gaf0, gaf1, gbf0, gbf1, has_q1);
  const bf16x4 gb0 = *(const device bf16x4*)(gbp + sc.x);
  const bf16x4 gb1 = *(const device bf16x4*)(gbp + 16 + sc.x);
  for (short i = 0; i < 2; ++i) {
    for (short j = 0; j < 4; ++j) {
      short idx = i * 4 + j;
      ofa0[idx] *= kvc_sigmoid_precise(float(bf16(gaf0[idx])) + float(gb0[j]));
      ofa1[idx] *= kvc_sigmoid_precise(float(bf16(gaf1[idx])) + float(gb1[j]));
      if (has_q1) {
        ofb0[idx] *= kvc_sigmoid_precise(float(bf16(gbf0[idx])) + float(gb0[j]));
        ofb1[idx] *= kvc_sigmoid_precise(float(bf16(gbf1[idx])) + float(gb1[j]));
      }
    }
  }
  store_frag_rows(ofa0, Yp, q0, 0, N, hd, sc);
  store_frag_rows(ofa1, Yp, q0, 16, N, hd, sc);
  if (has_q1) {
    store_frag_rows(ofb0, Yp, q1, 0, N, hd, sc);
    store_frag_rows(ofb1, Yp, q1, 16, N, hd, sc);
  }
}

inline void kvc_exact_attn_32(
    const thread frag_bf16& qfa0, const thread frag_bf16& qfa1,
    const thread frag_bf16& qfb0, const thread frag_bf16& qfb1,
    const device bf16* Kp, const device bf16* Vp,
    const device bf16* mp, const device bf16* bp,
    device float* Lp, int q0, int q1, int N, int ld, float scale,
    bool has_q1, bool fast_mb, bool save_lse, short2 sc,
    thread frag_f32& ofa0, thread frag_f32& ofa1,
    thread frag_f32& ofb0, thread frag_f32& ofb1) {
  const float lo = -1.0e8f, hi = 1.0e8f;
  ofa0 = frag_f32(0.0f); ofa1 = frag_f32(0.0f);
  ofb0 = frag_f32(0.0f); ofb1 = frag_f32(0.0f);
  float row_ma[2] = {-INFINITY, -INFINITY}, row_la[2] = {0.0f, 0.0f};
  float row_mb[2] = {-INFINITY, -INFINITY}, row_lb[2] = {0.0f, 0.0f};
  const int ra0 = q0 + sc.y, ra1 = ra0 + 8, rb0 = q1 + sc.y, rb1 = rb0 + 8;
  const bool ra0ok = (ra0 < N), ra1ok = (ra1 < N), rb0ok = (rb0 < N), rb1ok = (rb1 < N);
  const auto brow_a0 = bp + long(min(ra0, N - 1)) * N, brow_a1 = bp + long(min(ra1, N - 1)) * N;
  const auto brow_b0 = bp + long(min(rb0, N - 1)) * N, brow_b1 = bp + long(min(rb1, N - 1)) * N;
  for (int k0 = 0; k0 < N; k0 += 32) {
    const bool k_full = (k0 + 32 <= N);
    frag_bf16 k00, k10, v00, v10, k01, k11, v01, v11;
    if (k_full) {
      load_frag_vec(k00, Kp, k0, 0, ld, sc); load_frag_vec(k10, Kp, k0 + 16, 0, ld, sc);
      load_frag_vec(v00, Vp, k0, 0, ld, sc); load_frag_vec(v10, Vp, k0 + 16, 0, ld, sc);
      load_frag_vec(k01, Kp, k0, 16, ld, sc); load_frag_vec(k11, Kp, k0 + 16, 16, ld, sc);
      load_frag_vec(v01, Vp, k0, 16, ld, sc); load_frag_vec(v11, Vp, k0 + 16, 16, ld, sc);
    } else {
      load_frag_rows(k00, Kp, k0, 0, N, ld, sc); load_frag_rows(k10, Kp, k0 + 16, 0, N, ld, sc);
      load_frag_rows(v00, Vp, k0, 0, N, ld, sc); load_frag_rows(v10, Vp, k0 + 16, 0, N, ld, sc);
      load_frag_rows(k01, Kp, k0, 16, N, ld, sc); load_frag_rows(k11, Kp, k0 + 16, 16, N, ld, sc);
      load_frag_rows(v01, Vp, k0, 16, N, ld, sc); load_frag_rows(v11, Vp, k0 + 16, 16, N, ld, sc);
    }
    frag_f32 sa0 = frag_f32(0.0f), sa1 = frag_f32(0.0f), sb0 = frag_f32(0.0f), sb1 = frag_f32(0.0f);
    nax_mma_16x32x16<true>(sa0, sa1, qfa0, k00, k10);
    nax_mma_16x32x16<true>(sa0, sa1, qfa1, k01, k11);
    if (has_q1) {
      nax_mma_16x32x16<true>(sb0, sb1, qfb0, k00, k10);
      nax_mma_16x32x16<true>(sb0, sb1, qfb1, k01, k11);
    }
    const int c0b = k0 + sc.x, c1b = c0b + 16;
    if (k_full && fast_mb) {
      bf16x4 m0v = *(const device bf16x4*)(mp + c0b), m1v = *(const device bf16x4*)(mp + c1b);
      bf16x4 ba00 = *(const device bf16x4*)(brow_a0 + c0b), ba10 = *(const device bf16x4*)(brow_a1 + c0b);
      bf16x4 ba01 = *(const device bf16x4*)(brow_a0 + c1b), ba11 = *(const device bf16x4*)(brow_a1 + c1b);
      for (short j = 0; j < 4; ++j) {
        float m0 = float(m0v[j]), m1 = float(m1v[j]);
        sa0[j]   = ra0ok ? clamp(fma(sa0[j],   scale, m0 + float(ba00[j])), lo, hi) : -INFINITY;
        sa0[4+j] = ra1ok ? clamp(fma(sa0[4+j], scale, m0 + float(ba10[j])), lo, hi) : -INFINITY;
        sa1[j]   = ra0ok ? clamp(fma(sa1[j],   scale, m1 + float(ba01[j])), lo, hi) : -INFINITY;
        sa1[4+j] = ra1ok ? clamp(fma(sa1[4+j], scale, m1 + float(ba11[j])), lo, hi) : -INFINITY;
      }
      if (has_q1) {
        bf16x4 bb00 = *(const device bf16x4*)(brow_b0 + c0b), bb10 = *(const device bf16x4*)(brow_b1 + c0b);
        bf16x4 bb01 = *(const device bf16x4*)(brow_b0 + c1b), bb11 = *(const device bf16x4*)(brow_b1 + c1b);
        for (short j = 0; j < 4; ++j) {
          float m0 = float(m0v[j]), m1 = float(m1v[j]);
          sb0[j]   = rb0ok ? clamp(fma(sb0[j],   scale, m0 + float(bb00[j])), lo, hi) : -INFINITY;
          sb0[4+j] = rb1ok ? clamp(fma(sb0[4+j], scale, m0 + float(bb10[j])), lo, hi) : -INFINITY;
          sb1[j]   = rb0ok ? clamp(fma(sb1[j],   scale, m1 + float(bb01[j])), lo, hi) : -INFINITY;
          sb1[4+j] = rb1ok ? clamp(fma(sb1[4+j], scale, m1 + float(bb11[j])), lo, hi) : -INFINITY;
        }
      }
    } else {
      for (short j = 0; j < 4; ++j) {
        int c0 = c0b + j, c1 = c1b + j;
        bool c0ok = (c0 < N), c1ok = (c1 < N);
        float m0 = c0ok ? float(mp[c0]) : 0.0f, m1 = c1ok ? float(mp[c1]) : 0.0f;
        sa0[j]   = (ra0ok && c0ok) ? clamp(fma(sa0[j],   scale, m0 + float(brow_a0[c0])), lo, hi) : -INFINITY;
        sa0[4+j] = (ra1ok && c0ok) ? clamp(fma(sa0[4+j], scale, m0 + float(brow_a1[c0])), lo, hi) : -INFINITY;
        sa1[j]   = (ra0ok && c1ok) ? clamp(fma(sa1[j],   scale, m1 + float(brow_a0[c1])), lo, hi) : -INFINITY;
        sa1[4+j] = (ra1ok && c1ok) ? clamp(fma(sa1[4+j], scale, m1 + float(brow_a1[c1])), lo, hi) : -INFINITY;
        if (has_q1) {
          sb0[j]   = (rb0ok && c0ok) ? clamp(fma(sb0[j],   scale, m0 + float(brow_b0[c0])), lo, hi) : -INFINITY;
          sb0[4+j] = (rb1ok && c0ok) ? clamp(fma(sb0[4+j], scale, m0 + float(brow_b1[c0])), lo, hi) : -INFINITY;
          sb1[j]   = (rb0ok && c1ok) ? clamp(fma(sb1[j],   scale, m1 + float(brow_b0[c1])), lo, hi) : -INFINITY;
          sb1[4+j] = (rb1ok && c1ok) ? clamp(fma(sb1[4+j], scale, m1 + float(brow_b1[c1])), lo, hi) : -INFINITY;
        }
      }
    }
    {
      float m_new[2] = {row_ma[0], row_ma[1]};
      kvc_row_max_reduce(sa0, sa1, m_new);
      frag_bf16 pba0, pba1;
      for (short i = 0; i < 2; ++i) {
        float mi = m_new[i];
        float ai = (isinf(row_ma[i]) || isinf(mi)) ? 0.0f : precise::exp2((row_ma[i] - mi) * kLog2E);
        row_ma[i] = mi; row_la[i] *= ai;
        float ls = 0.0f;
        for (short j = 0; j < 4; ++j) {
          ofa0[i*4+j] *= ai; ofa1[i*4+j] *= ai;
          float e0 = isinf(sa0[i*4+j]) ? 0.0f : precise::exp2((sa0[i*4+j] - mi) * kLog2E);
          float e1 = isinf(sa1[i*4+j]) ? 0.0f : precise::exp2((sa1[i*4+j] - mi) * kLog2E);
          ls += e0 + e1; pba0[i*4+j] = bf16(e0); pba1[i*4+j] = bf16(e1);
        }
        ls += simd_shuffle_xor(ls, ushort(1)); ls += simd_shuffle_xor(ls, ushort(8)); row_la[i] += ls;
      }
      nax_mma_16x32x16<false>(ofa0, ofa1, pba0, v00, v01);
      nax_mma_16x32x16<false>(ofa0, ofa1, pba1, v10, v11);
    }
    if (has_q1) {
      float m_new[2] = {row_mb[0], row_mb[1]};
      kvc_row_max_reduce(sb0, sb1, m_new);
      frag_bf16 pbb0, pbb1;
      for (short i = 0; i < 2; ++i) {
        float mi = m_new[i];
        float ai = (isinf(row_mb[i]) || isinf(mi)) ? 0.0f : precise::exp2((row_mb[i] - mi) * kLog2E);
        row_mb[i] = mi; row_lb[i] *= ai;
        float ls = 0.0f;
        for (short j = 0; j < 4; ++j) {
          ofb0[i*4+j] *= ai; ofb1[i*4+j] *= ai;
          float e0 = isinf(sb0[i*4+j]) ? 0.0f : precise::exp2((sb0[i*4+j] - mi) * kLog2E);
          float e1 = isinf(sb1[i*4+j]) ? 0.0f : precise::exp2((sb1[i*4+j] - mi) * kLog2E);
          ls += e0 + e1; pbb0[i*4+j] = bf16(e0); pbb1[i*4+j] = bf16(e1);
        }
        ls += simd_shuffle_xor(ls, ushort(1)); ls += simd_shuffle_xor(ls, ushort(8)); row_lb[i] += ls;
      }
      nax_mma_16x32x16<false>(ofb0, ofb1, pbb0, v00, v01);
      nax_mma_16x32x16<false>(ofb0, ofb1, pbb1, v10, v11);
    }
  }
  for (short i = 0; i < 2; ++i) {
    float inva = (row_la[i] > 0.0f) ? (1.0f / row_la[i]) : 0.0f;
    for (short j = 0; j < 4; ++j) { ofa0[i*4+j] *= inva; ofa1[i*4+j] *= inva; }
    if (save_lse && sc.x == 0) {
      int r = q0 + sc.y + i * 8;
      if (r < N) { Lp[2 * r] = row_ma[i]; Lp[2 * r + 1] = inva; }
    }
    if (has_q1) {
      float invb = (row_lb[i] > 0.0f) ? (1.0f / row_lb[i]) : 0.0f;
      for (short j = 0; j < 4; ++j) { ofb0[i*4+j] *= invb; ofb1[i*4+j] *= invb; }
      if (save_lse && sc.x == 0) {
        int r = q1 + sc.y + i * 8;
        if (r < N) { Lp[2 * r] = row_mb[i]; Lp[2 * r + 1] = invb; }
      }
    }
  }
}
)MSL";

  if (spec_mode == 1) {
    ss << R"MSL(
kernel void fbc_kv_coop_fwd_spec(
    const device bf16* normed [[buffer(0)]],
    const device bf16* kv [[buffer(1)]],
    const device bf16* w_q [[buffer(2)]],
    const device bf16* w_g [[buffer(3)]],
    const device bf16* gb [[buffer(4)]],
    const device bf16* mask [[buffer(5)]],
    const device bf16* bias [[buffer(6)]],
    device bf16* Y [[buffer(7)]],
    device float* L [[buffer(8)]],
    constant KvcFwdParams& p [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup bf16 normed_tg[32 * kKvcNormLd];
  const int B = p.B, N = p.N, H = p.H;
  const int nblocks = (N + 31) >> 5;
  const int b = int(tgpig.x);
  const int tq = int(tgpig.y);
  const int t = tq / nblocks;
  const int q_blk = tq - t * nblocks;
  const int q0 = q_blk * 32;
  const int q1 = q0 + 16;
  const int h = int(tgpig.z) * 4 + int(sg);
  const int tb = t * B + b;
  const uint tid = uint(sg) * 32u + uint(lane);
  const device bf16* Xp = normed + long(tb) * long(N) * 128L;
  kvc_load_normed_tg(normed_tg, Xp, q0, N, true, p.normed_aligned8 != 0, tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const short2 sc = nax_coord(lane);
  const int hd = H * 32;
  const int ld = 2 * hd;
  const long bh_hd = long(tb) * long(N) * long(hd) + long(h) * 32;
  const long base = long(tb) * long(N) * long(ld) + long(h) * 32;
  const device bf16* Kp = kv + base;
  const device bf16* Vp = Kp + hd;
  const device bf16* Wqp = w_q + long(h) * 32;
  const device bf16* Wgp = w_g + long(h) * 32;
  const long gt = p.gb_t_one ? 0 : long(t);
  const device bf16* gbp = gb + (gt * long(H) + long(h)) * 32;
  device bf16* Yp = Y + bh_hd;
  device float* Lp = L + (long(tb) * long(H) + long(h)) * long(N) * 2;
  const int mask_b_dim = p.mask_b_one ? 1 : B;
  const long mt = p.mask_t_one ? 0 : long(t);
  const long mb = p.mask_b_one ? 0 : long(b);
  const device bf16* mp = mask + (mt * long(mask_b_dim) + mb) * long(N);
  const long bt = p.bias_t_one ? 0 : long(t);
  const device bf16* bp = bias + (bt * long(H) + long(h)) * long(N) * long(N);
  const float lo = -1.0e8f, hi = 1.0e8f;
  const float scale = p.scale;

  frag_bf16 qfa0, qfa1, qfb0, qfb1;
  {
    frag_f32 qaf0 = frag_f32(0.0f), qaf1 = frag_f32(0.0f);
    frag_f32 qbf0 = frag_f32(0.0f), qbf1 = frag_f32(0.0f);
    kvc_proj_from_tg(normed_tg, Wqp, p.w_q_ld, sc, qaf0, qaf1, qbf0, qbf1, true);
    for (short i = 0; i < 8; ++i) {
      qfa0[i] = bf16(qaf0[i]); qfa1[i] = bf16(qaf1[i]);
      qfb0[i] = bf16(qbf0[i]); qfb1[i] = bf16(qbf1[i]);
    }
  }

  frag_f32 ofa0 = frag_f32(0.0f), ofa1 = frag_f32(0.0f);
  frag_f32 ofb0 = frag_f32(0.0f), ofb1 = frag_f32(0.0f);
  float row_ma[2] = {0.0f, 0.0f}, row_la[2] = {0.0f, 0.0f};
  float row_mb[2] = {0.0f, 0.0f}, row_lb[2] = {0.0f, 0.0f};
  uint seeded = 0u, all_lo = 15u;
  const auto brow_a0 = bp + long(q0 + sc.y) * N, brow_a1 = bp + long(q0 + sc.y + 8) * N;
  const auto brow_b0 = bp + long(q1 + sc.y) * N, brow_b1 = bp + long(q1 + sc.y + 8) * N;
  for (int k0 = 0; k0 < N; k0 += 32) {
    frag_bf16 k00, k10, k01, k11;
    load_frag_vec(k00, Kp, k0, 0, ld, sc); load_frag_vec(k10, Kp, k0 + 16, 0, ld, sc);
    load_frag_vec(k01, Kp, k0, 16, ld, sc); load_frag_vec(k11, Kp, k0 + 16, 16, ld, sc);
    frag_f32 sa0 = frag_f32(0.0f), sa1 = frag_f32(0.0f), sb0 = frag_f32(0.0f), sb1 = frag_f32(0.0f);
    nax_mma_16x32x16<true>(sa0, sa1, qfa0, k00, k10);
    nax_mma_16x32x16<true>(sa0, sa1, qfa1, k01, k11);
    nax_mma_16x32x16<true>(sb0, sb1, qfb0, k00, k10);
    nax_mma_16x32x16<true>(sb0, sb1, qfb1, k01, k11);
    frag_bf16 v00, v10, v01, v11;
    load_frag_vec(v00, Vp, k0, 0, ld, sc); load_frag_vec(v10, Vp, k0 + 16, 0, ld, sc);
    load_frag_vec(v01, Vp, k0, 16, ld, sc); load_frag_vec(v11, Vp, k0 + 16, 16, ld, sc);
    const int c0b = k0 + sc.x, c1b = c0b + 16;
    const bf16x4 m0v = *(const device bf16x4*)(mp + c0b), m1v = *(const device bf16x4*)(mp + c1b);
    const bf16x4 ba00 = *(const device bf16x4*)(brow_a0 + c0b), ba10 = *(const device bf16x4*)(brow_a1 + c0b);
    const bf16x4 ba01 = *(const device bf16x4*)(brow_a0 + c1b), ba11 = *(const device bf16x4*)(brow_a1 + c1b);
    for (short j = 0; j < 4; ++j) {
      float m0 = float(m0v[j]), m1 = float(m1v[j]);
      sa0[j]   = clamp(fma(sa0[j],   scale, m0 + float(ba00[j])), lo, hi);
      sa0[4+j] = clamp(fma(sa0[4+j], scale, m0 + float(ba10[j])), lo, hi);
      sa1[j]   = clamp(fma(sa1[j],   scale, m1 + float(ba01[j])), lo, hi);
      sa1[4+j] = clamp(fma(sa1[4+j], scale, m1 + float(ba11[j])), lo, hi);
    }
    if (seeded != 15u) {
      for (short i = 0; i < 2; ++i) {
        if (!(seeded & (1u << i))) {
          float mx = kvc_row_tile_max(sa0, sa1, i);
          if (mx > -1e7f && mx < 1e6f) { row_ma[i] = ceil(mx * kLog2E) + float(kKvcShift); seeded |= (1u << i); }
          else if (mx != lo) { all_lo &= ~(1u << i); }
        }
      }
    }
    frag_bf16 pba0, pba1;
    for (short i = 0; i < 2; ++i) {
      float mia = row_ma[i], lsa = 0.0f;
      for (short j = 0; j < 4; ++j) {
        float e0 = precise::exp2(fma(sa0[i*4+j], kLog2E, -mia));
        float e1 = precise::exp2(fma(sa1[i*4+j], kLog2E, -mia));
        lsa += e0 + e1; pba0[i*4+j] = bf16(e0); pba1[i*4+j] = bf16(e1);
      }
      lsa += simd_shuffle_xor(lsa, ushort(1)); lsa += simd_shuffle_xor(lsa, ushort(8)); row_la[i] += lsa;
    }
    const bf16x4 bb00 = *(const device bf16x4*)(brow_b0 + c0b), bb10 = *(const device bf16x4*)(brow_b1 + c0b);
    const bf16x4 bb01 = *(const device bf16x4*)(brow_b0 + c1b), bb11 = *(const device bf16x4*)(brow_b1 + c1b);
    for (short j = 0; j < 4; ++j) {
      float m0 = float(m0v[j]), m1 = float(m1v[j]);
      sb0[j]   = clamp(fma(sb0[j],   scale, m0 + float(bb00[j])), lo, hi);
      sb0[4+j] = clamp(fma(sb0[4+j], scale, m0 + float(bb10[j])), lo, hi);
      sb1[j]   = clamp(fma(sb1[j],   scale, m1 + float(bb01[j])), lo, hi);
      sb1[4+j] = clamp(fma(sb1[4+j], scale, m1 + float(bb11[j])), lo, hi);
    }
    if (seeded != 15u) {
      for (short i = 0; i < 2; ++i) {
        if (!(seeded & (1u << (2 + i)))) {
          float mx = kvc_row_tile_max(sb0, sb1, i);
          if (mx > -1e7f && mx < 1e6f) { row_mb[i] = ceil(mx * kLog2E) + float(kKvcShift); seeded |= (1u << (2 + i)); }
          else if (mx != lo) { all_lo &= ~(1u << (2 + i)); }
        }
      }
    }
    frag_bf16 pbb0, pbb1;
    for (short i = 0; i < 2; ++i) {
      float mib = row_mb[i], lsb = 0.0f;
      for (short j = 0; j < 4; ++j) {
        float f0 = precise::exp2(fma(sb0[i*4+j], kLog2E, -mib));
        float f1 = precise::exp2(fma(sb1[i*4+j], kLog2E, -mib));
        lsb += f0 + f1; pbb0[i*4+j] = bf16(f0); pbb1[i*4+j] = bf16(f1);
      }
      lsb += simd_shuffle_xor(lsb, ushort(1)); lsb += simd_shuffle_xor(lsb, ushort(8)); row_lb[i] += lsb;
    }
    nax_mma_16x32x16<false>(ofa0, ofa1, pba0, v00, v01); nax_mma_16x32x16<false>(ofa0, ofa1, pba1, v10, v11);
    nax_mma_16x32x16<false>(ofb0, ofb1, pbb0, v00, v01); nax_mma_16x32x16<false>(ofb0, ofb1, pbb1, v10, v11);
    bool rn = false;
    for (short i = 0; i < 2; ++i) {
      rn |= (row_la[i] > 0.0f) && ((as_type<uint>(row_la[i]) - kKvcRnLo) > kKvcRnW);
      rn |= (row_lb[i] > 0.0f) && ((as_type<uint>(row_lb[i]) - kKvcRnLo) > kKvcRnW);
    }
    if (simd_any(rn)) {
      for (short i = 0; i < 2; ++i) {
        float la = row_la[i];
        if (la > 0.0f && isfinite(la) && (as_type<uint>(la) - kKvcRnLo) > kKvcRnW) {
          int sh = clamp(int((as_type<uint>(la) >> 23) & 0xffu) - 127 + kKvcShift, -126, 126);
          float c = as_type<float>(uint(127 - sh) << 23);
          row_ma[i] += float(sh); row_la[i] = la * c;
          for (short j = 0; j < 4; ++j) { ofa0[i*4+j] *= c; ofa1[i*4+j] *= c; }
        }
        float lb = row_lb[i];
        if (lb > 0.0f && isfinite(lb) && (as_type<uint>(lb) - kKvcRnLo) > kKvcRnW) {
          int sh = clamp(int((as_type<uint>(lb) >> 23) & 0xffu) - 127 + kKvcShift, -126, 126);
          float c = as_type<float>(uint(127 - sh) << 23);
          row_mb[i] += float(sh); row_lb[i] = lb * c;
          for (short j = 0; j < 4; ++j) { ofb0[i*4+j] *= c; ofb1[i*4+j] *= c; }
        }
      }
    }
  }

  float lchk = (row_la[0] + row_la[1]) + (row_lb[0] + row_lb[1]);
  float ochk = 0.0f;
  for (short i = 0; i < 8; ++i) ochk += (ofa0[i] + ofb0[i]) + (ofa1[i] + ofb1[i]);
  const uint unseeded = (~seeded) & 15u;
  bool ok = isfinite(lchk) && isfinite(ochk) && ((unseeded & ~all_lo) == 0u) &&
            ((!(seeded & 1u) && row_la[0] == 0.0f) || (((seeded & 1u) != 0u) && row_la[0] > 1e-30f && row_la[0] < 1e30f && fabs(row_ma[0]) <= 16384.0f)) &&
            ((!(seeded & 2u) && row_la[1] == 0.0f) || (((seeded & 2u) != 0u) && row_la[1] > 1e-30f && row_la[1] < 1e30f && fabs(row_ma[1]) <= 16384.0f)) &&
            ((!(seeded & 4u) && row_lb[0] == 0.0f) || (((seeded & 4u) != 0u) && row_lb[0] > 1e-30f && row_lb[0] < 1e30f && fabs(row_mb[0]) <= 16384.0f)) &&
            ((!(seeded & 8u) && row_lb[1] == 0.0f) || (((seeded & 8u) != 0u) && row_lb[1] > 1e-30f && row_lb[1] < 1e30f && fabs(row_mb[1]) <= 16384.0f));
  if (!simd_all(ok)) {
    kvc_exact_attn_32(qfa0, qfa1, qfb0, qfb1, Kp, Vp, mp, bp, Lp,
                      q0, q1, N, ld, scale, true, true, p.save_lse != 0, sc,
                      ofa0, ofa1, ofb0, ofb1);
  } else {
    for (short i = 0; i < 2; ++i) {
      bool va = ((seeded & (1u << i)) != 0u) && (row_la[i] > 0.0f);
      float inva = va ? (1.0f / row_la[i]) : 0.0f;
      for (short j = 0; j < 4; ++j) { ofa0[i*4+j] *= inva; ofa1[i*4+j] *= inva; }
      if (sc.x == 0 && p.save_lse != 0) {
        int r = q0 + sc.y + i * 8;
        if (va) {
          float sh = floor(log2(row_la[i]));
          Lp[2 * r] = (row_ma[i] + sh) * kKvcLn2;
          Lp[2 * r + 1] = 1.0f / ldexp(row_la[i], -int(sh));
        } else {
          Lp[2 * r] = lo; Lp[2 * r + 1] = 1.0f / float(N);
        }
      }
      bool vb = ((seeded & (1u << (2 + i))) != 0u) && (row_lb[i] > 0.0f);
      float invb = vb ? (1.0f / row_lb[i]) : 0.0f;
      for (short j = 0; j < 4; ++j) { ofb0[i*4+j] *= invb; ofb1[i*4+j] *= invb; }
      if (sc.x == 0 && p.save_lse != 0) {
        int r = q1 + sc.y + i * 8;
        if (vb) {
          float sh = floor(log2(row_lb[i]));
          Lp[2 * r] = (row_mb[i] + sh) * kKvcLn2;
          Lp[2 * r + 1] = 1.0f / ldexp(row_lb[i], -int(sh));
        } else {
          Lp[2 * r] = lo; Lp[2 * r + 1] = 1.0f / float(N);
        }
      }
    }
    if (simd_any(unseeded != 0u)) {
      frag_f32 vm0 = frag_f32(0.0f), vm1 = frag_f32(0.0f);
      const frag_bf16 ones = frag_bf16(bf16(1.0f));
      for (int k0 = 0; k0 < N; k0 += 32) {
        frag_bf16 v00, v10, v01, v11;
        load_frag_vec(v00, Vp, k0, 0, ld, sc); load_frag_vec(v10, Vp, k0 + 16, 0, ld, sc);
        load_frag_vec(v01, Vp, k0, 16, ld, sc); load_frag_vec(v11, Vp, k0 + 16, 16, ld, sc);
        nax_mma_16x32x16<false>(vm0, vm1, ones, v00, v01);
        nax_mma_16x32x16<false>(vm0, vm1, ones, v10, v11);
      }
      const float inv_n = 1.0f / float(N);
      for (short i = 0; i < 2; ++i) {
        if (unseeded & (1u << i)) {
          for (short j = 0; j < 4; ++j) { ofa0[i*4+j] = vm0[i*4+j] * inv_n; ofa1[i*4+j] = vm1[i*4+j] * inv_n; }
        }
        if (unseeded & (1u << (2 + i))) {
          for (short j = 0; j < 4; ++j) { ofb0[i*4+j] = vm0[i*4+j] * inv_n; ofb1[i*4+j] = vm1[i*4+j] * inv_n; }
        }
      }
    }
  }
  kvc_gate_and_store(normed_tg, Wgp, p.w_g_ld, gbp, Yp, q0, q1, N, hd, true, sc,
                     ofa0, ofa1, ofb0, ofb1);
}
)MSL";
  } else {
    ss << R"MSL(
kernel void fbc_kvc_copy_w2d(
    const device bf16* src [[buffer(0)]],
    device bf16* dst [[buffer(1)]],
    constant int64_t* meta [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const int64_t rows = meta[0], cols = meta[1], s0 = meta[2], s1 = meta[3];
  const int64_t total = rows * cols;
  if (int64_t(gid) >= total) return;
  const int64_t r = int64_t(gid) / cols;
  const int64_t c = int64_t(gid) - r * cols;
  dst[gid] = src[r * s0 + c * s1];
}

kernel void fbc_kv_coop_fwd_exact(
    const device bf16* normed [[buffer(0)]],
    const device bf16* kv [[buffer(1)]],
    const device bf16* w_q [[buffer(2)]],
    const device bf16* w_g [[buffer(3)]],
    const device bf16* gb [[buffer(4)]],
    const device bf16* mask [[buffer(5)]],
    const device bf16* bias [[buffer(6)]],
    device bf16* Y [[buffer(7)]],
    device float* L [[buffer(8)]],
    constant KvcFwdParams& p [[buffer(9)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup bf16 normed_tg[32 * kKvcNormLd];
  const int B = p.B, N = p.N, H = p.H;
  const int nblocks = (N + 31) >> 5;
  const int b = int(tgpig.x);
  const int tq = int(tgpig.y);
  const int t = tq / nblocks;
  const int q_blk = tq - t * nblocks;
  const int q0 = q_blk * 32;
  const int q1 = q0 + 16;
  const bool q_full = (q0 + 32 <= N);
  const bool has_q1 = (q1 < N);
  const int h = int(tgpig.z) * 4 + int(sg);
  const int tb = t * B + b;
  const uint tid = uint(sg) * 32u + uint(lane);
  const device bf16* Xp = normed + long(tb) * long(N) * 128L;
  kvc_load_normed_tg(normed_tg, Xp, q0, N, q_full, p.normed_aligned8 != 0, tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const short2 sc = nax_coord(lane);
  const int hd = H * 32;
  const int ld = 2 * hd;
  const long bh_hd = long(tb) * long(N) * long(hd) + long(h) * 32;
  const long base = long(tb) * long(N) * long(ld) + long(h) * 32;
  const device bf16* Kp = kv + base;
  const device bf16* Vp = Kp + hd;
  const device bf16* Wqp = w_q + long(h) * 32;
  const device bf16* Wgp = w_g + long(h) * 32;
  const long gt = p.gb_t_one ? 0 : long(t);
  const device bf16* gbp = gb + (gt * long(H) + long(h)) * 32;
  device bf16* Yp = Y + bh_hd;
  device float* Lp = L + (long(tb) * long(H) + long(h)) * long(N) * 2;
  const int mask_b_dim = p.mask_b_one ? 1 : B;
  const long mt = p.mask_t_one ? 0 : long(t);
  const long mb = p.mask_b_one ? 0 : long(b);
  const device bf16* mp = mask + (mt * long(mask_b_dim) + mb) * long(N);
  const long bt = p.bias_t_one ? 0 : long(t);
  const device bf16* bp = bias + (bt * long(H) + long(h)) * long(N) * long(N);

  frag_bf16 qfa0, qfa1, qfb0, qfb1;
  {
    frag_f32 qaf0 = frag_f32(0.0f), qaf1 = frag_f32(0.0f);
    frag_f32 qbf0 = frag_f32(0.0f), qbf1 = frag_f32(0.0f);
    kvc_proj_from_tg(normed_tg, Wqp, p.w_q_ld, sc, qaf0, qaf1, qbf0, qbf1, has_q1);
    for (short i = 0; i < 8; ++i) {
      qfa0[i] = bf16(qaf0[i]); qfa1[i] = bf16(qaf1[i]);
      qfb0[i] = bf16(qbf0[i]); qfb1[i] = bf16(qbf1[i]);
    }
  }
  frag_f32 ofa0, ofa1, ofb0, ofb1;
  const bool fast_mb = (p.mask_aligned4 != 0) && (p.bias_aligned4 != 0);
  kvc_exact_attn_32(qfa0, qfa1, qfb0, qfb1, Kp, Vp, mp, bp, Lp,
                    q0, q1, N, ld, p.scale, has_q1, fast_mb, p.save_lse != 0, sc,
                    ofa0, ofa1, ofb0, ofb1);
  kvc_gate_and_store(normed_tg, Wgp, p.w_g_ld, gbp, Yp, q0, q1, N, hd, has_q1, sc,
                     ofa0, ofa1, ofb0, ofb1);
}
)MSL";
  }
  return ss.str();
}

MTL::ComputePipelineState* GetKvOnlyCoopFwdKernel(mx::Stream s, int spec_mode) {
  // 0: legacy exact, 1: legacy spec (opt-in debug only)
  // 2: m10 a32 (N%32==0, fast_mb)
  // 3: m10 st16 (N%32==16, fast_mb)
  // 4: m10 st24 (N%32==24, fast_mb)
  // 5: m10 dvec (other N%4==0, fast_mb)
  // 6: m10 gen_qfull (!fast_mb)
  // 7: m10 gen_qtail (!fast_mb)
  const int idx = std::clamp(spec_mode, 0, 7);
  static MTL::ComputePipelineState* cache[8] = {};
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  if (!cache[idx]) {
    auto& dev = mx::metal::device(s.device);
    static const char* kLibNames[8] = {
        "fbc_kv_coop_fwd_v2_exact",
        "fbc_kv_coop_fwd_v2_spec",
        "fbc_kv_coop_fwd_m10_mpp_v4",
        "fbc_kv_coop_fwd_m10_mpp_v4",
        "fbc_kv_coop_fwd_m10_mpp_v4",
        "fbc_kv_coop_fwd_m10_mpp_v4",
        "fbc_kv_coop_fwd_m10_mpp_v4",
        "fbc_kv_coop_fwd_m10_mpp_v4",
    };
    static const char* kNames[8] = {
        "fbc_kv_coop_fwd_exact",
        "fbc_kv_coop_fwd_spec",
        "fbc_kv_coop_fwd_m10_a32",
        "fbc_kv_coop_fwd_m10_st16",
        "fbc_kv_coop_fwd_m10_st24",
        "fbc_kv_coop_fwd_m10_dvec",
        "fbc_kv_coop_fwd_m10_gen_qfull",
        "fbc_kv_coop_fwd_m10_gen_qtail",
    };
    const int lib_mode = (idx >= 2) ? 2 : idx;
    mx::CompileOptions opts;
    opts.math_mode = mx::MathMode::Safe;
    MTL::Library* lib = dev.get_library(
        kLibNames[idx], opts, [lib_mode]() { return MakeKvOnlyCoopFwdLibrarySource(lib_mode); });
    cache[idx] = dev.get_kernel(kNames[idx], lib);
    LogPsoInfo((std::string(kLibNames[idx]) + ":" + kNames[idx]).c_str(), cache[idx]);
  }
  return cache[idx];
}

MTL::ComputePipelineState* GetKvCoopCopyW2dKernel(mx::Stream s) {
  static MTL::ComputePipelineState* pso = nullptr;
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  if (!pso) {
    auto& dev = mx::metal::device(s.device);
    mx::CompileOptions opts;
    opts.math_mode = mx::MathMode::Safe;
    MTL::Library* lib = dev.get_library(
        "fbc_kv_coop_fwd_v2_exact", opts, []() { return MakeKvOnlyCoopFwdLibrarySource(0); });
    pso = dev.get_kernel("fbc_kvc_copy_w2d", lib);
  }
  return pso;
}

mx::array PrepareKvCoopWeightInEncoder(mx::metal::CommandEncoder& enc,
                                       mx::Stream s,
                                       const mx::array& a,
                                       int rows,
                                       int cols,
                                       bool allow_strided,
                                       std::vector<mx::array>& temps,
                                       bool* copied,
                                       int* out_ld) {
  if (a.ndim() != 2 || a.shape(0) != rows || a.shape(1) != cols ||
      a.dtype() != mx::bfloat16) {
    throw std::invalid_argument("KvOnlyCoopFwd: unexpected weight layout/dtype");
  }
  if (a.flags().row_contiguous && (static_cast<size_t>(a.offset()) & 7u) == 0u) {
    *out_ld = cols;
    return a;
  }
  if (allow_strided && a.strides()[1] == 1 && a.strides()[0] >= cols &&
      (a.strides()[0] & 3) == 0 && (static_cast<size_t>(a.offset()) & 7u) == 0u) {
    *out_ld = static_cast<int>(a.strides()[0]);
    return a;
  }
  if (a.flags().row_contiguous) {
    *out_ld = cols;
    return AlignInEncoder(enc, s, a, 8, temps, copied);
  }
  mx::array tmp({rows, cols}, mx::bfloat16, nullptr, {});
  tmp.set_data(mx::allocator::malloc(tmp.nbytes()));
  const int64_t total = static_cast<int64_t>(rows) * static_cast<int64_t>(cols);
  if (total > 0) {
    const int64_t meta[4] = {
        static_cast<int64_t>(rows),
        static_cast<int64_t>(cols),
        static_cast<int64_t>(a.strides()[0]),
        static_cast<int64_t>(a.strides()[1]),
    };
    auto* raw = enc.get_command_encoder();
    MtlSetPso(raw, GetKvCoopCopyW2dKernel(s));
    enc.set_input_array(a, 0);
    enc.set_output_array(tmp, 1);
    MtlSetBytes(raw, meta, sizeof(meta), 2);
    const unsigned long tgs = static_cast<unsigned long>((total + 255) / 256);
    enc.dispatch_threadgroups(MTL::Size(tgs, 1, 1), MTL::Size(256, 1, 1));
    if (copied) *copied = true;
  }
  temps.push_back(tmp);
  *out_ld = cols;
  return tmp;
}

class KvOnlyCoopFwdPrimitive : public mx::Primitive {
 public:
  KvOnlyCoopFwdPrimitive(mx::Stream s, int T, int B, int N, int H, int C,
                         float scale, bool save_lse, bool use_spec,
                         bool use_m10_mpp)
      : mx::Primitive(s), T_(T), B_(B), N_(N), H_(H), C_(C),
        scale_(scale), save_lse_(save_lse), use_spec_(use_spec),
        use_m10_mpp_(use_m10_mpp) {}

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("KvOnlyCoopFwdPrimitive requires Metal GPU");
  }

  void eval_gpu(const std::vector<mx::array>& inputs,
                std::vector<mx::array>& outputs) override {
    auto& enc = mx::metal::get_command_encoder(stream());
    std::vector<mx::array> temps;
    bool align_copied = false;
    const int HD = H_ * 32;
    const bool allow_strided = M9KvCoopStridedEnabled();
    int w_q_ld = HD, w_g_ld = HD;
    mx::array normed = AlignInEncoder(enc, stream(), inputs[0], 16, temps, &align_copied);
    mx::array kv = AlignInEncoder(enc, stream(), inputs[1], 8, temps, &align_copied);
    mx::array w_q = PrepareKvCoopWeightInEncoder(
        enc, stream(), inputs[2], C_, HD, allow_strided, temps, &align_copied, &w_q_ld);
    mx::array w_g = PrepareKvCoopWeightInEncoder(
        enc, stream(), inputs[3], C_, HD, allow_strided, temps, &align_copied, &w_g_ld);
    mx::array gb = AlignInEncoder(enc, stream(), inputs[4], 8, temps, &align_copied);
    const auto& mask = inputs[5];
    const auto& bias = inputs[6];
    if (align_copied) enc.barrier();

    auto& Y = outputs[0];
    Y.set_data(mx::allocator::malloc(Y.nbytes()));
    mx::array dummy_lse({4}, mx::float32, nullptr, {});
    mx::array* lse_ptr = &dummy_lse;
    if (save_lse_) {
      outputs[1].set_data(mx::allocator::malloc(outputs[1].nbytes()));
      lse_ptr = &outputs[1];
    } else {
      dummy_lse.set_data(mx::allocator::malloc(dummy_lse.nbytes()));
    }

    const bool n_aligned4 = ((N_ & 3) == 0);
    const bool ma4 = n_aligned4 && (mask.offset() & 7) == 0;
    const bool ba4 = n_aligned4 && (bias.offset() & 7) == 0;
    const bool fast_mb = ma4 && ba4;
    const bool a32 = ((N_ & 31) == 0);
    const bool use_spec = use_spec_ && fast_mb && a32;
    auto* raw = enc.get_command_encoder();

    struct KvcFwdParamsHost {
      int T, B, N, H, C;
      float scale;
      int save_lse, mask_t_one, mask_b_one, bias_t_one, gb_t_one;
      int mask_aligned4, bias_aligned4, normed_aligned8;
      int w_q_ld, w_g_ld;
    } params{
        T_, B_, N_, H_, C_, scale_, save_lse_ ? 1 : 0,
        mask.shape(0) == 1 ? 1 : 0, mask.shape(1) == 1 ? 1 : 0,
        bias.shape(0) == 1 ? 1 : 0, gb.shape(0) == 1 ? 1 : 0,
        ma4 ? 1 : 0, ba4 ? 1 : 0, (normed.offset() & 15) == 0 ? 1 : 0,
        w_q_ld, w_g_ld};

    enc.set_input_array(normed, 0);
    enc.set_input_array(kv, 1);
    enc.set_input_array(w_q, 2);
    enc.set_input_array(w_g, 3);
    enc.set_input_array(gb, 4);
    enc.set_input_array(mask, 5);
    enc.set_input_array(bias, 6);
    enc.set_output_array(Y, 7);
    enc.set_output_array(*lse_ptr, 8);
    MtlSetBytes(raw, &params, sizeof(params), 9);

    if (use_spec || !use_m10_mpp_) {
      auto* pso = GetKvOnlyCoopFwdKernel(stream(), use_spec ? 1 : 0);
      const int nblocks = (N_ + 31) >> 5;
      MtlSetPso(raw, pso);
      enc.dispatch_threadgroups(
          MTL::Size(B_, T_ * nblocks, H_ / 4), MTL::Size(128, 1, 1));
    } else if (fast_mb) {
      const int k_rem = N_ & 31;
      const int pso_id = (k_rem == 0) ? 2 : ((k_rem == 16) ? 3 : ((k_rem == 24) ? 4 : 5));
      auto* pso = GetKvOnlyCoopFwdKernel(stream(), pso_id);
      const int nblocks = (N_ + 31) >> 5;
      MtlSetPso(raw, pso);
      enc.dispatch_threadgroups(
          MTL::Size(B_, T_ * nblocks, H_ / 4), MTL::Size(128, 1, 1));
    } else {
      const int nblocks_full = N_ >> 5;
      const bool has_qtail = ((N_ & 31) != 0);
      MtlSetPso(raw, GetKvOnlyCoopFwdKernel(stream(), 6));
      enc.dispatch_threadgroups(
          MTL::Size(B_, T_ * nblocks_full, H_ / 4), MTL::Size(128, 1, 1));
      if (has_qtail) {
        MtlSetPso(raw, GetKvOnlyCoopFwdKernel(stream(), 7));
        enc.dispatch_threadgroups(
            MTL::Size(B_, T_, H_ / 4), MTL::Size(128, 1, 1));
      }
    }

    if (!save_lse_) enc.add_temporary(std::move(dummy_lse));
    for (auto& tmp : temps) enc.add_temporary(std::move(tmp));
  }

  const char* name() const override { return "FlashTriAttnKvOnlyCoopFwd"; }

  bool is_equivalent(const mx::Primitive& other) const override {
    const auto* o = dynamic_cast<const KvOnlyCoopFwdPrimitive*>(&other);
    return o && T_ == o->T_ && B_ == o->B_ && N_ == o->N_ && H_ == o->H_ &&
           C_ == o->C_ && scale_ == o->scale_ && save_lse_ == o->save_lse_ &&
           use_spec_ == o->use_spec_ && use_m10_mpp_ == o->use_m10_mpp_;
  }

 private:
  int T_, B_, N_, H_, C_;
  float scale_;
  bool save_lse_, use_spec_, use_m10_mpp_;
};

std::vector<mx::array> RunTriAttnMwBwdQkv(
    const mx::array& Q, const mx::array& K, const mx::array& V,
    const mx::array& Y, const mx::array& L, const mx::array& G,
    const mx::array& mask, const mx::array& bias,
    int T, int B, int N, int H, int D, bool batched) {
  auto q5 = batched ? Q : mx::reshape(Q, {1, B, N, H, D});
  auto k5 = batched ? K : mx::reshape(K, {1, B, N, H, D});
  auto v5 = batched ? V : mx::reshape(V, {1, B, N, H, D});
  auto y5 = batched ? Y : mx::reshape(Y, {1, B, N, H, D});
  auto l5 = batched ? L : mx::reshape(L, {1, B, H, N, 2});
  auto g5 = batched ? G : mx::reshape(G, {1, B, N, H, D});
  auto m5 = batched ? mask : mx::reshape(mask, {1, mask.shape(0), 1, 1, N});
  auto b4 = batched ? bias : mx::reshape(bias, {1, H, N, N});
  const int N_pad = (N + 3) & ~3;
  if (D == 32 && M8TriAttnMwV2Enabled()) {
    const int qt_cnt = M8TriAttnMwQt();
    const int rw = (qt_cnt == 2) ? 4 : 8;
    const int req_rb = ParseIntEnvClamp("METALJAX_M8_TRIATTN_MW_RB", 1, 1, 2);
    const bool direct_db_cand = (qt_cnt == 1) && (N <= 256) && (((B + rw - 1) / rw) <= 8) && M8TriAttnMwDirectDb() &&
                                (ParseSlabOverride(LowerEnv("METALJAX_TRIATTN_MW_SLABS"), (B + rw - 1) / rw) == 0);
    const bool db_tg_192 = (N <= 192);
    const bool dkv_q16 = MwBwdDkvQ16();
    const bool dkv_swiz = MwBwdDkvSwiz();
    const bool dkv_w8 = MwBwdDkvW8();
    const int eff_rb = EffectiveMwV2Rb(
        mx::default_stream(mx::Device::gpu), /*mode=*/0, req_rb, qt_cnt,
        direct_db_cand, db_tg_192, dkv_q16, dkv_swiz, dkv_w8);
    const int b_step = rw * eff_rb;
    const int nbg = (B + b_step - 1) / b_step;
    const int nslabs = ResolveMwV2DbSlabs(nbg, T, H, N, N_pad);
    const bool direct_db = (qt_cnt == 1) && (nslabs == 1) && (N <= 256) && M8TriAttnMwDirectDb();
    if (nslabs > 0) {
      auto prim = std::make_shared<TriAttnMwBwdV2Primitive>(
          mx::default_stream(mx::Device::gpu), /*mode=*/0, T, B, N, H, 0,
          nslabs, 1.0f, false, eff_rb, qt_cnt, direct_db, dkv_q16, dkv_swiz, dkv_w8,
          M8TriAttnMwConc(), M8TriAttnMwDqSwiz());
      auto outs = mx::array::make_arrays(
          {{T, B, N, H, D}, {T, B, N, H, D}, {T, B, N, H, D}, {T, H, N, N}},
          {mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16},
          prim, {q5, k5, v5, y5, l5, g5, m5, b4});
      if (batched) return outs;
      return {mx::reshape(outs[0], {B, N, H, D}), mx::reshape(outs[1], {B, N, H, D}),
              mx::reshape(outs[2], {B, N, H, D}), mx::reshape(outs[3], {H, N, N})};
    }
  }
  const int dq_var = MwBwdDqVar();
  const int rw = MwBwdRw(D, dq_var);
  const int nbg = (B + rw - 1) / rw;
  const int nslabs = ResolveMwDbSlabs(nbg, T, H, N, N_pad);
  auto prim = std::make_shared<TriAttnMwBwdPrimitive>(
      mx::default_stream(mx::Device::gpu), /*mode=*/0, T, B, N, H, D, 0,
      nslabs, 1.0f, false, dq_var, MwBwdDkvQ16(), MwBwdDkvSwiz(), MwBwdDkvW8());
  auto outs = mx::array::make_arrays(
      {{T, B, N, H, D}, {T, B, N, H, D}, {T, B, N, H, D}, {T, H, N, N}},
      {mx::bfloat16, mx::bfloat16, mx::bfloat16, mx::bfloat16},
      prim, {q5, k5, v5, y5, l5, g5, m5, b4});
  if (batched) return outs;
  return {mx::reshape(outs[0], {B, N, H, D}), mx::reshape(outs[1], {B, N, H, D}),
          mx::reshape(outs[2], {B, N, H, D}), mx::reshape(outs[3], {H, N, N})};
}

std::vector<mx::array> RunTriAttnMwBwdQkvg(
    const mx::array& QKVG, const mx::array& gb,
    const mx::array& Y_gated, const mx::array& L, const mx::array& G_out,
    const mx::array& mask, const mx::array& bias,
    int T, int B, int N, int H, int D, bool batched) {
  auto q6 = batched ? QKVG : mx::reshape(QKVG, {1, B, N, 4, H, D});
  auto gb3 = batched ? gb : mx::reshape(gb, {1, H, D});
  auto y5 = batched ? Y_gated : mx::reshape(Y_gated, {1, B, N, H, D});
  auto l5 = batched ? L : mx::reshape(L, {1, B, H, N, 2});
  auto g5 = batched ? G_out : mx::reshape(G_out, {1, B, N, H, D});
  auto m5 = batched ? mask : mx::reshape(mask, {1, mask.shape(0), 1, 1, N});
  auto b4 = batched ? bias : mx::reshape(bias, {1, H, N, N});
  const int N_pad = (N + 3) & ~3;
  if (D == 32 && M8TriAttnMwV2Enabled()) {
    const int qt_cnt = M8TriAttnMwQt();
    const int rw = (qt_cnt == 2) ? 4 : 8;
    const int req_rb = ParseIntEnvClamp("METALJAX_M8_TRIATTN_MW_RB", 1, 1, 2);
    const bool direct_db_cand = (qt_cnt == 1) && (N <= 256) && (((B + rw - 1) / rw) <= 8) && M8TriAttnMwDirectDb() &&
                                (ParseSlabOverride(LowerEnv("METALJAX_TRIATTN_MW_SLABS"), (B + rw - 1) / rw) == 0);
    const bool db_tg_192 = (N <= 192);
    const bool dkv_q16 = MwBwdDkvQ16();
    const bool dkv_swiz = MwBwdDkvSwiz();
    const bool dkv_w8 = MwBwdDkvW8();
    const int eff_rb = EffectiveMwV2Rb(
        mx::default_stream(mx::Device::gpu), /*mode=*/1, req_rb, qt_cnt,
        direct_db_cand, db_tg_192, dkv_q16, dkv_swiz, dkv_w8);
    const int b_step = rw * eff_rb;
    const int nbg = (B + b_step - 1) / b_step;
    const int nslabs = ResolveMwV2DbSlabs(nbg, T, H, N, N_pad);
    const bool direct_db = (qt_cnt == 1) && (nslabs == 1) && (N <= 256) && M8TriAttnMwDirectDb();
    if (nslabs > 0) {
      auto prim = std::make_shared<TriAttnMwBwdV2Primitive>(
          mx::default_stream(mx::Device::gpu), /*mode=*/1, T, B, N, H, 0,
          nslabs, 1.0f, false, eff_rb, qt_cnt, direct_db, dkv_q16, dkv_swiz, dkv_w8,
          M8TriAttnMwConc(), M8TriAttnMwDqSwiz());
      auto outs = mx::array::make_arrays(
          {{T, B, N, 4, H, D}, {T, H, N, N}}, {mx::bfloat16, mx::bfloat16},
          prim, {q6, gb3, y5, l5, g5, m5, b4});
      if (batched) return outs;
      return {mx::reshape(outs[0], {B, N, 4, H, D}), mx::reshape(outs[1], {H, N, N})};
    }
  }
  const int dq_var = MwBwdDqVar();
  const int rw = MwBwdRw(D, dq_var);
  const int nbg = (B + rw - 1) / rw;
  const int nslabs = ResolveMwDbSlabs(nbg, T, H, N, N_pad);
  auto prim = std::make_shared<TriAttnMwBwdPrimitive>(
      mx::default_stream(mx::Device::gpu), /*mode=*/1, T, B, N, H, D, 0,
      nslabs, 1.0f, false, dq_var, MwBwdDkvQ16(), MwBwdDkvSwiz(), MwBwdDkvW8());
  auto outs = mx::array::make_arrays(
      {{T, B, N, 4, H, D}, {T, H, N, N}}, {mx::bfloat16, mx::bfloat16},
      prim, {q6, gb3, y5, l5, g5, m5, b4});
  if (batched) return outs;
  return {mx::reshape(outs[0], {B, N, 4, H, D}), mx::reshape(outs[1], {H, N, N})};
}

}  // namespace

bool TriAttnMWAvailable() { return Metal4NaxAvailable(); }

bool TriAttnMWEnabled() {
  return TriAttnMWAvailable() && EnvFlagDefault("METALJAX_TRIATTN_MW", true);
}

std::vector<mlx::core::array> FlashTriAttnMWForward(
    const std::vector<mlx::core::array>& inputs,
    int num_heads,
    int head_dim,
    float scale,
    bool save_lse) {
  if (inputs.size() != 7) {
    throw std::invalid_argument("FlashTriAttnMWForward: expected 7 inputs");
  }
  if (num_heads <= 0 || (head_dim != 16 && head_dim != 32)) {
    throw std::invalid_argument("FlashTriAttnMWForward: invalid num_heads/head_dim");
  }
  const mx::array& normed_in = inputs[0];
  const bool batched = (normed_in.ndim() == 4);
  if (!batched && normed_in.ndim() != 3) {
    throw std::invalid_argument("FlashTriAttnMWForward: normed must be 3D or 4D");
  }
  const int T = batched ? normed_in.shape(0) : 1;
  const int B = batched ? normed_in.shape(1) : normed_in.shape(0);
  const int N = batched ? normed_in.shape(2) : normed_in.shape(1);
  const int C = batched ? normed_in.shape(3) : normed_in.shape(2);
  const int H = num_heads, D = head_dim, HD = H * D;
  const mx::Dtype out_dt = normed_in.dtype();
  const mx::Shape out_shape = batched ? mx::Shape{T, B, N, H, D} : mx::Shape{B, N, H, D};
  const mx::Shape lse_shape = batched ? mx::Shape{T, B, H, N, 2} : mx::Shape{B, H, N, 2};
  if (T == 0 || B == 0 || N == 0 || C == 0) {
    if (save_lse) return {mx::zeros(out_shape, out_dt), mx::zeros(lse_shape, mx::float32)};
    return {mx::zeros(out_shape, out_dt)};
  }
  if (inputs[1].size() != size_t(T) * size_t(B) * size_t(N) * 2 * size_t(HD)) {
    throw std::invalid_argument("FlashTriAttnMWForward: kv size mismatch");
  }
  mx::array w_q = AsContigBf16(NormalizeWeight2D(inputs[2], C, HD, "FlashTriAttnMWForward", "w_q"));
  mx::array w_g = AsContigBf16(NormalizeWeight2D(inputs[3], C, HD, "FlashTriAttnMWForward", "w_g"));
  mx::array gb = AsContigBf16(NormalizeBatchedGb(inputs[4], T, H, D, "FlashTriAttnMWForward"));
  mx::array mask = AsContigBf16(NormalizeBatchedMask(inputs[5], T, B, N, "FlashTriAttnMWForward"));
  mx::array bias = AsContigBf16(NormalizeBiasForTriAttn(inputs[6], T, H, N, "FlashTriAttnMWForward"));
  mx::array normed = AsContigBf16(batched ? normed_in : mx::reshape(normed_in, {1, B, N, C}));
  mx::array kv = AsContigBf16(mx::reshape(inputs[1], {T, B, N, 2, H, D}));

  if (!TriAttnMwUseForShape(T, B, N, H, D, mask, bias, /*bwd=*/false)) {
    auto prim = std::make_shared<KvOnlyFwdZeroCopyPrimitive>(
        mx::default_stream(mx::Device::gpu), T, B, N, H, D, C, scale, save_lse);
    if (save_lse) {
      auto outs = mx::array::make_arrays(
          {out_shape, lse_shape}, {mx::bfloat16, mx::float32},
          prim, {normed, kv, w_q, w_g, gb, mask, bias});
      return {CastIfNeeded(outs[0], out_dt), outs[1]};
    }
    auto outs = mx::array::make_arrays(
        {out_shape}, {mx::bfloat16}, prim, {normed, kv, w_q, w_g, gb, mask, bias});
    return {CastIfNeeded(outs[0], out_dt)};
  }
  auto prim = std::make_shared<TriAttnMwFwdPrimitive>(
      mx::default_stream(mx::Device::gpu), /*mode=*/2, T, B, N, H, D, C, scale,
      save_lse, MwFwdUse32(), MwFwdUseSpec());
  if (save_lse) {
    auto outs = mx::array::make_arrays(
        {out_shape, lse_shape}, {mx::bfloat16, mx::float32},
        prim, {normed, kv, w_q, w_g, gb, mask, bias});
    return {CastIfNeeded(outs[0], out_dt), outs[1]};
  }
  auto outs = mx::array::make_arrays(
      {out_shape}, {mx::bfloat16}, prim, {normed, kv, w_q, w_g, gb, mask, bias});
  return {CastIfNeeded(outs[0], out_dt)};
}

std::vector<mlx::core::array> FlashTriAttnMWBackward(
    const std::vector<mlx::core::array>& inputs,
    int num_heads,
    int head_dim,
    float scale,
    bool need_w_grads) {
  if (inputs.size() != 9) {
    throw std::invalid_argument("FlashTriAttnMWBackward: expected 9 inputs");
  }
  if (num_heads <= 0 || (head_dim != 16 && head_dim != 32)) {
    throw std::invalid_argument("FlashTriAttnMWBackward: invalid num_heads/head_dim");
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
    throw std::invalid_argument("FlashTriAttnMWBackward: normed must be 3D or 4D");
  }
  const int T = batched ? normed_in.shape(0) : 1;
  const int B = batched ? normed_in.shape(1) : normed_in.shape(0);
  const int N = batched ? normed_in.shape(2) : normed_in.shape(1);
  const int C = batched ? normed_in.shape(3) : normed_in.shape(2);
  const int H = num_heads, D = head_dim, HD = H * D;
  const mx::Dtype n_dt = normed_in.dtype(), qkv_dt = qkv_in.dtype();
  const mx::Dtype bias_dt = bias_raw.dtype(), wg_dt = w_g_in.dtype(), gb_dt = gb_raw.dtype();
  if (qkv_in.size() != size_t(T) * size_t(B) * size_t(N) * 3 * size_t(HD) ||
      d_out_in.size() != size_t(T) * size_t(B) * size_t(N) * size_t(HD) ||
      out_in.size() != size_t(T) * size_t(B) * size_t(N) * size_t(HD) ||
      lse_in.size() != size_t(T) * size_t(B) * size_t(H) * size_t(N) * 2) {
    throw std::invalid_argument("FlashTriAttnMWBackward: input size mismatch");
  }
  mx::array w_g_2d = NormalizeWeight2D(w_g_in, C, HD, "FlashTriAttnMWBackward", "w_g");
  mx::array gb_in = NormalizeBatchedGb(gb_raw, T, H, D, "FlashTriAttnMWBackward");
  mx::array mask_in = NormalizeBatchedMask(mask_raw, T, B, N, "FlashTriAttnMWBackward");
  mx::array bias_in = NormalizeBiasForTriAttn(bias_raw, T, H, N, "FlashTriAttnMWBackward");
  if (T == 0 || B == 0 || N == 0 || C == 0) {
    return {mx::zeros(normed_in.shape(), n_dt), mx::zeros(qkv_in.shape(), qkv_dt),
            mx::zeros(bias_raw.shape(), bias_dt), mx::zeros(w_g_in.shape(), wg_dt),
            mx::zeros(gb_raw.shape(), gb_dt)};
  }
  static thread_local bool g_in_m10_bwd_dispatch = false;
  struct ScopedM10BwdGuard {
    bool& flag;
    bool prev;
    explicit ScopedM10BwdGuard(bool& f) : flag(f), prev(f) { flag = true; }
    ~ScopedM10BwdGuard() { flag = prev; }
  };
  if (!g_in_m10_bwd_dispatch && need_w_grads && (C & 15) == 0 &&
      M10TriAttnBwdSupportsShape(T, B, N, H, D, mask_raw.size() >= 8,
                                 bias_raw.size() >= 8, /*is_prepped=*/false)) {
    ScopedM10BwdGuard guard(g_in_m10_bwd_dispatch);
    return FlashTriAttnM10Backward(inputs, num_heads, head_dim, scale,
                                   /*is_prepped=*/false);
  }
  mx::array G_out = AsContigBf16(mx::reshape(d_out_in, {T, B, N, H, D}));
  mx::array Y_gated = AsContigBf16(mx::reshape(out_in, {T, B, N, H, D}));
  mx::array normed = AsContigBf16(mx::reshape(normed_in, {T, B, N, C}));
  mx::array qkv = AsContigBf16(mx::reshape(qkv_in, {T, B, N, 3, H, D}));
  mx::array w_g = AsContigBf16(w_g_2d);
  mx::array gb = AsContigBf16(gb_in);
  mx::array L = AsContigF32(mx::reshape(lse_in, {T, B, H, N, 2}));
  mx::array mask = AsContigBf16(mask_in);
  mx::array bias = AsContigBf16(bias_in);

  const bool mw_shape_ok = TriAttnMwUseForShape(
      T, B, N, H, D, mask, bias, /*bwd=*/true,
      long(T) * long(B) * long(H) * long(N));
  const bool mw_gate_ok =
      SelectFlashBackend(D, "FlashTriAttnMWBackward") &&
      (ResolveDbMode() == DbMode::kSlab) && ZeroCopyQkvgBwdEnabled() &&
      HD <= 128 && (C & 15) == 0 && (HD & 15) == 0 &&
      long(H) * long(N) * long(N) >= 8;
  const int N_pad = (N + 3) & ~3;
  const bool use_v2 = (D == 32) && M8TriAttnMwV2Enabled() && mw_shape_ok && mw_gate_ok;
  int nslabs = 0;
  std::shared_ptr<mx::Primitive> prim;
  if (use_v2) {
    const int qt_cnt = M8TriAttnMwQt();
    const int rw = (qt_cnt == 2) ? 4 : 8;
    const int req_rb = ParseIntEnvClamp("METALJAX_M8_TRIATTN_MW_RB", 1, 1, 2);
    const bool direct_db_cand = (qt_cnt == 1) && (N <= 256) && (((B + rw - 1) / rw) <= 8) && M8TriAttnMwDirectDb() &&
                                (ParseSlabOverride(LowerEnv("METALJAX_TRIATTN_MW_SLABS"), (B + rw - 1) / rw) == 0);
    const bool db_tg_192 = (N <= 192);
    const bool dkv_q16 = MwBwdDkvQ16();
    const bool dkv_swiz = MwBwdDkvSwiz();
    const bool dkv_w8 = MwBwdDkvW8();
    const int eff_rb = EffectiveMwV2Rb(
        mx::default_stream(mx::Device::gpu), /*mode=*/2, req_rb, qt_cnt,
        direct_db_cand, db_tg_192, dkv_q16, dkv_swiz, dkv_w8);
    const int b_step = rw * eff_rb;
    const int nbg = (B + b_step - 1) / b_step;
    nslabs = ResolveMwV2DbSlabs(nbg, T, H, N, N_pad);
    const bool direct_db = (qt_cnt == 1) && (nslabs == 1) && (N <= 256) && M8TriAttnMwDirectDb();
    if (nslabs > 0) {
      prim = std::make_shared<TriAttnMwBwdV2Primitive>(
          mx::default_stream(mx::Device::gpu), /*mode=*/2, T, B, N, H, C,
          nslabs, scale, need_w_grads, eff_rb, qt_cnt, direct_db, dkv_q16, dkv_swiz, dkv_w8,
          M8TriAttnMwConc(), M8TriAttnMwDqSwiz());
    }
  } else {
    const int dq_var = MwBwdDqVar();
    const int rw = MwBwdRw(D, dq_var);
    const int nbg = (B + rw - 1) / rw;
    nslabs = (mw_shape_ok && mw_gate_ok)
                 ? ResolveMwDbSlabs(nbg, T, H, N, N_pad)
                 : 0;
    if (nslabs > 0) {
      prim = std::make_shared<TriAttnMwBwdPrimitive>(
          mx::default_stream(mx::Device::gpu), /*mode=*/2, T, B, N, H, D, C,
          nslabs, scale, need_w_grads, dq_var, MwBwdDkvQ16(), MwBwdDkvSwiz(), MwBwdDkvW8());
    }
  }
  if (!prim) {
    struct ScopedFallback {
      bool& flag;
      bool prev;
      explicit ScopedFallback(bool& f) : flag(f), prev(f) { flag = true; }
      ~ScopedFallback() { flag = prev; }
    } guard(g_in_mw_bwd_fallback);
    return FlashTriAttnQkvFusedGateBackward(inputs, num_heads, head_dim, scale,
                                            need_w_grads);
  }
  std::vector<mx::Shape> out_shapes = {
      {T, B, N, C}, {T, B, N, 3, H, D}, {T, H, N, N}};
  std::vector<mx::Dtype> out_dtypes = {
      mx::bfloat16, mx::bfloat16, mx::bfloat16};
  if (need_w_grads) {
    out_shapes.push_back({T, B, N, H, D});
    out_dtypes.push_back(mx::bfloat16);
  }
  auto outs = mx::array::make_arrays(
      out_shapes, out_dtypes, prim,
      {G_out, Y_gated, normed, qkv, w_g, gb, L, mask, bias});

  mx::array d_normed_g = CastIfNeeded(mx::reshape(outs[0], normed_in.shape()), n_dt);
  mx::array d_qkv = CastIfNeeded(mx::reshape(outs[1], qkv_in.shape()), qkv_dt);
  mx::array d_bias_raw = outs[2];
  if (bias_in.shape(0) == 1 && T > 1) {
    d_bias_raw = mx::astype(mx::sum(mx::astype(d_bias_raw, mx::float32), 0, true), mx::bfloat16);
  }
  mx::array d_pair_bias = CastIfNeeded(mx::reshape(d_bias_raw, bias_raw.shape()), bias_dt);
  if (!need_w_grads) {
    return {d_normed_g, d_qkv, d_pair_bias,
            mx::zeros(w_g_in.shape(), wg_dt), mx::zeros(gb_raw.shape(), gb_dt)};
  }
  const mx::array& d_gp = outs[3];
  auto n2d = mx::reshape(normed, {T * B * N, C});
  auto dgp2d = mx::reshape(d_gp, {T * B * N, HD});
  mx::array d_w_g = CastIfNeeded(
      mx::reshape(mx::matmul(mx::transpose(n2d), dgp2d), w_g_in.shape()), wg_dt);
  mx::array d_gb_f32 = (gb_in.shape(0) == 1)
      ? mx::sum(mx::astype(d_gp, mx::float32), {0, 1, 2})
      : mx::sum(mx::astype(d_gp, mx::float32), {1, 2});
  mx::array d_gb = CastIfNeeded(mx::reshape(d_gb_f32, gb_raw.shape()), gb_dt);
  return {d_normed_g, d_qkv, d_pair_bias, d_w_g, d_gb};
}

bool M8TriAttnV2Available() { return Metal4NaxAvailable(); }

bool FlashTriAttnQkvFgBwdPreppedEligible(int T, int B, int N, int H, int D, int C) {
  if (D != 32 || !M8TriAttnMwV2Enabled() || !SelectFlashBackend(D, "FlashTriAttnQkvFgBwdPreppedEligible")) {
    return false;
  }
  if (ResolveDbMode() != DbMode::kSlab || !ZeroCopyQkvgBwdEnabled()) return false;
  if (H * D > 128 || (C & 15) != 0 || ((H * D) & 15) != 0 || long(H) * long(N) * long(N) < 8) {
    return false;
  }
  if (T <= 0 || B <= 0 || N <= 0 || H <= 0) return false;
  // Match TriAttnMwUseForShape (:6944-6956) directly with integer/shape checks;
  // never construct dummy mx::array({1, 1, ...}, dt) which MLX treats as 1D data.
  if (!TriAttnMWEnabled()) return false;
  if (N < TriAttnMwMinNEff() || B < TriAttnMwMinB()) return false;
  if (long(N) < 8 || long(H) * long(N) * long(N) < 8) return false;
  if (long(T) * long(B) * long(H) * long(N) < 8) return false;
  if (!MwDbSlabFits(T, H, N, (N + 3) & ~3)) return false;
  const int qt_cnt = M8TriAttnMwQt();
  const int rw = (qt_cnt == 2) ? 4 : 8;
  const int req_rb = ParseIntEnvClamp("METALJAX_M8_TRIATTN_MW_RB", 1, 1, 2);
  const bool direct_db_cand = (qt_cnt == 1) && (N <= 256) && (((B + rw - 1) / rw) <= 8) &&
                              M8TriAttnMwDirectDb() &&
                              (ParseSlabOverride(LowerEnv("METALJAX_TRIATTN_MW_SLABS"), (B + rw - 1) / rw) == 0);
  const bool db_tg_192 = (N <= 192);
  const int eff_rb = EffectiveMwV2Rb(
      mx::default_stream(mx::Device::gpu), /*mode=*/2, req_rb, qt_cnt,
      direct_db_cand, db_tg_192, MwBwdDkvQ16(), MwBwdDkvSwiz(), MwBwdDkvW8());
  const int nbg = (B + rw * eff_rb - 1) / (rw * eff_rb);
  const int N_pad = (N + 3) & ~3;
  return ResolveMwV2DbSlabs(nbg, T, H, N, N_pad) > 0;
}

std::vector<mlx::core::array> FlashTriAttnQkvFusedGateBackwardPrepped(
    const std::vector<mlx::core::array>& inputs,
    int num_heads,
    int head_dim,
    float scale) {
  // inputs: {qkv, bias, bias_t, g_attn, l_eff_d, mask_bias, out, lse}
  if (inputs.size() != 8) {
    throw std::invalid_argument("FlashTriAttnQkvFusedGateBackwardPrepped: expected 8 inputs");
  }
  if (num_heads <= 0 || head_dim != 32) {
    throw std::invalid_argument("FlashTriAttnQkvFusedGateBackwardPrepped: requires head_dim == 32");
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
    throw std::invalid_argument("FlashTriAttnQkvFusedGateBackwardPrepped: qkv must be 5D or 6D");
  }
  const int T = batched ? qkv_in.shape(0) : 1;
  const int B = batched ? qkv_in.shape(1) : qkv_in.shape(0);
  const int N = batched ? qkv_in.shape(2) : qkv_in.shape(1);
  const int H = num_heads, D = head_dim, HD = H * D;
  const int C = HD;
  const int N_pad = (N + 3) & ~3;
  if (qkv_in.size() != size_t(T) * size_t(B) * size_t(N) * 3 * size_t(HD) ||
      g_attn_in.size() != size_t(T) * size_t(B) * size_t(N) * size_t(HD) ||
      l_eff_d_in.size() != size_t(T) * size_t(B) * size_t(H) * size_t(N) * 2 ||
      lse_in.size() != size_t(T) * size_t(B) * size_t(H) * size_t(N) * 2) {
    throw std::invalid_argument("FlashTriAttnQkvFusedGateBackwardPrepped: input size mismatch");
  }
  if (T == 0 || B == 0 || N == 0) {
    return {mx::zeros(qkv_in.shape(), qkv_in.dtype()),
            mx::zeros(bias_raw.shape(), bias_raw.dtype())};
  }
  mx::array qkv = AsContigBf16(mx::reshape(qkv_in, {T, B, N, 3, H, D}));
  mx::array G_attn = AsContigBf16(mx::reshape(g_attn_in, {T, B, N, H, D}));
  mx::array l_eff_d = AsContigF32(mx::reshape(l_eff_d_in, {T, B, H, N, 2}));
  mx::array L = AsContigF32(mx::reshape(lse_in, {T, B, H, N, 2}));
  mx::array mask = AsContigBf16(NormalizeBatchedMask(mask_raw, T, B, N, "FlashTriAttnQkvFusedGateBackwardPrepped"));
  mx::array bias = AsContigBf16(NormalizeBiasForTriAttn(bias_raw, T, H, N, "FlashTriAttnQkvFusedGateBackwardPrepped"));
  const int bt_dim = bias.shape(0);
  if (bias_t_raw.size() != size_t(bt_dim) * size_t(H) * size_t(N) * size_t(N_pad)) {
    throw std::invalid_argument("FlashTriAttnQkvFusedGateBackwardPrepped: bias_t size mismatch");
  }
  mx::array bias_t = AsContigBf16(mx::reshape(bias_t_raw, {bt_dim, H, N, N_pad}));

  {
    static thread_local bool g_in_m10_bwd_prepped_dispatch = false;
    struct ScopedM10PreppedGuard {
      bool& flag;
      bool prev;
      explicit ScopedM10PreppedGuard(bool& f) : flag(f), prev(f) { flag = true; }
      ~ScopedM10PreppedGuard() { flag = prev; }
    };
    if (!g_in_m10_bwd_prepped_dispatch &&
        M10TriAttnBwdSupportsShape(T, B, N, H, D, mask_raw.size() >= 8,
                                   bias_raw.size() >= 8, /*is_prepped=*/true)) {
      ScopedM10PreppedGuard guard(g_in_m10_bwd_prepped_dispatch);
      return FlashTriAttnM10Backward(inputs, num_heads, head_dim, scale,
                                     /*is_prepped=*/true);
    }
  }

  if (!FlashTriAttnQkvFgBwdPreppedEligible(T, B, N, H, D, C)) {
    throw std::runtime_error("FlashTriAttnQkvFusedGateBackwardPrepped: shape/mode ineligible");
  }
  static const bool kPrepTrace = (std::getenv("METALJAX_M8_PREP_TRACE") != nullptr);
  if (kPrepTrace) {
    std::fprintf(stderr,
                 "[M8PrepTrace] PreppedBwd T=%d B=%d N=%d H=%d D=%d need_bp=%d\n",
                 T, B, N, H, D,
                 ((N_pad != N) || ((bias.offset() & 7) != 0)) ? 1 : 0);
  }
  const int qt_cnt = M8TriAttnMwQt();
  const int rw = (qt_cnt == 2) ? 4 : 8;
  const int req_rb = ParseIntEnvClamp("METALJAX_M8_TRIATTN_MW_RB", 1, 1, 2);
  const bool direct_db_cand = (qt_cnt == 1) && (N <= 256) && (((B + rw - 1) / rw) <= 8) &&
                              M8TriAttnMwDirectDb() &&
                              (ParseSlabOverride(LowerEnv("METALJAX_TRIATTN_MW_SLABS"), (B + rw - 1) / rw) == 0);
  const bool db_tg_192 = (N <= 192);
  const bool dkv_q16 = MwBwdDkvQ16();
  const bool dkv_swiz = MwBwdDkvSwiz();
  const bool dkv_w8 = MwBwdDkvW8();
  const int eff_rb = EffectiveMwV2Rb(
      mx::default_stream(mx::Device::gpu), /*mode=*/2, req_rb, qt_cnt,
      direct_db_cand, db_tg_192, dkv_q16, dkv_swiz, dkv_w8);
  const int b_step = rw * eff_rb;
  const int nbg = (B + b_step - 1) / b_step;
  const int nslabs = ResolveMwV2DbSlabs(nbg, T, H, N, N_pad);
  const bool direct_db = (qt_cnt == 1) && (nslabs == 1) && (N <= 256) && M8TriAttnMwDirectDb();
  auto prim = std::make_shared<TriAttnMwBwdV2Primitive>(
      mx::default_stream(mx::Device::gpu), /*mode=*/2, T, B, N, H, C,
      nslabs, scale, /*write_dgp=*/false, eff_rb, qt_cnt, direct_db, dkv_q16,
      dkv_swiz, dkv_w8, M8TriAttnMwConc(), M8TriAttnMwDqSwiz(),
      /*prepped=*/true);
  auto outs = mx::array::make_arrays(
      {{T, B, N, 3, H, D}, {T, H, N, N}},
      {mx::bfloat16, mx::bfloat16},
      prim,
      {qkv, bias, bias_t, G_attn, l_eff_d, mask, L});
  mx::array d_qkv = CastIfNeeded(mx::reshape(outs[0], qkv_in.shape()), qkv_in.dtype());
  mx::array d_bias_raw = outs[1];
  if (bt_dim == 1 && T > 1) {
    d_bias_raw = mx::astype(mx::sum(mx::astype(d_bias_raw, mx::float32), 0, true), mx::bfloat16);
  }
  mx::array d_bias = CastIfNeeded(mx::reshape(d_bias_raw, bias_raw.shape()), bias_raw.dtype());
  return {d_qkv, d_bias};
}

bool TriAttnKvOnlyCoopEligible(int T, int N, int H, int D) {
  return Metal4NaxAvailable() &&
         EnvFlagDefault("METALJAX_M8_KVONLY_COOP", true) &&
         T >= 1 && N >= 160 && H >= 4 && (H % 4) == 0 && D == 32;
}

std::vector<mx::array> FlashTriAttnKvOnlyCoopForward(
    const std::vector<mx::array>& inputs,
    int num_heads,
    int head_dim,
    float scale,
    bool save_lse) {
  if (inputs.size() != 7) {
    throw std::invalid_argument("FlashTriAttnKvOnlyCoopForward: expected 7 inputs");
  }
  if (num_heads <= 0 || (head_dim != 16 && head_dim != 32)) {
    throw std::invalid_argument("FlashTriAttnKvOnlyCoopForward: invalid num_heads/head_dim");
  }
  const mx::array& normed_in = inputs[0];
  const bool batched = (normed_in.ndim() == 4);
  if (!batched && normed_in.ndim() != 3) {
    throw std::invalid_argument("FlashTriAttnKvOnlyCoopForward: normed must be 3D or 4D");
  }
  const int T = batched ? normed_in.shape(0) : 1;
  const int B = batched ? normed_in.shape(1) : normed_in.shape(0);
  const int N = batched ? normed_in.shape(2) : normed_in.shape(1);
  const int C = batched ? normed_in.shape(3) : normed_in.shape(2);
  const int H = num_heads, D = head_dim, HD = H * D;
  const mx::Dtype out_dt = normed_in.dtype();
  const mx::Shape out_shape = batched ? mx::Shape{T, B, N, H, D} : mx::Shape{B, N, H, D};
  const mx::Shape lse_shape = batched ? mx::Shape{T, B, H, N, 2} : mx::Shape{B, H, N, 2};
  if (T == 0 || B == 0 || N == 0 || C == 0) {
    if (save_lse) return {mx::zeros(out_shape, out_dt), mx::zeros(lse_shape, mx::float32)};
    return {mx::zeros(out_shape, out_dt)};
  }
  if (!TriAttnKvOnlyCoopEligible(T, N, H, D) || C != 128 ||
      inputs[5].size() < 8 || inputs[6].size() < 8) {
    struct ScopedFallback {
      bool& flag;
      bool prev;
      explicit ScopedFallback(bool& f) : flag(f), prev(f) { flag = true; }
      ~ScopedFallback() { flag = prev; }
    } guard(g_in_kv_coop_fallback);
    return FlashTriAttnKvOnlyForward(inputs, num_heads, head_dim, scale, save_lse);
  }
  if (inputs[1].size() != size_t(T) * size_t(B) * size_t(N) * 2 * size_t(HD)) {
    throw std::invalid_argument("FlashTriAttnKvOnlyCoopForward: kv size mismatch");
  }
  auto prepare_kvc_w = [&](const mx::array& w, const char* label) -> mx::array {
    if (M9KvCoopStridedEnabled() && w.dtype() == mx::bfloat16) {
      if (w.ndim() == 2 && w.shape(0) == C && w.shape(1) == HD) return w;
      return NormalizeWeight2D(w, C, HD, "FlashTriAttnKvOnlyCoopForward", label);
    }
    return AsContigBf16(NormalizeWeight2D(w, C, HD, "FlashTriAttnKvOnlyCoopForward", label));
  };
  mx::array w_q = prepare_kvc_w(inputs[2], "w_q");
  mx::array w_g = prepare_kvc_w(inputs[3], "w_g");
  mx::array gb = AsContigBf16(NormalizeBatchedGb(inputs[4], T, H, D, "FlashTriAttnKvOnlyCoopForward"));
  mx::array mask = AsContigBf16(NormalizeBatchedMask(inputs[5], T, B, N, "FlashTriAttnKvOnlyCoopForward"));
  mx::array bias = AsContigBf16(NormalizeBiasForTriAttn(inputs[6], T, H, N, "FlashTriAttnKvOnlyCoopForward"));
  mx::array normed = AsContigBf16(batched ? normed_in : mx::reshape(normed_in, {1, B, N, C}));
  mx::array kv = AsContigBf16(mx::reshape(inputs[1], {T, B, N, 2, H, D}));

  auto prim = std::make_shared<KvOnlyCoopFwdPrimitive>(
      mx::default_stream(mx::Device::gpu), T, B, N, H, C, scale, save_lse,
      M8KvOnlyCoopSpecEnabled(), M10KvCoopExactMppAvailable());
  if (save_lse) {
    auto outs = mx::array::make_arrays(
        {out_shape, lse_shape}, {mx::bfloat16, mx::float32},
        prim, {normed, kv, w_q, w_g, gb, mask, bias});
    return {CastIfNeeded(outs[0], out_dt), outs[1]};
  }
  auto outs = mx::array::make_arrays(
      {out_shape}, {mx::bfloat16}, prim, {normed, kv, w_q, w_g, gb, mask, bias});
  return {CastIfNeeded(outs[0], out_dt)};
}

bool M9TriAttnStridedAndDkvSramAvailable() {
  return Metal4NaxAvailable() && M9TriAttnStridedDkvEnvEnabled() &&
         M9KvCoopStridedEnabled();
}

bool M10KvCoopExactMppAvailable() {
  return Metal4NaxAvailable() && M10KvCoopExactMppEnvEnabled();
}

}  // namespace metaljax

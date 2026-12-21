// Flash Triangle Attention (Forward + Deterministic Backward):
// - M5+ Metal 4 NAX path using MPP mpp::tensor_ops::matmul2d (bfloat16 -> float).
// - Portable Apple7+ (M1-M5) simdgroup_matrix path using staged threadgroup K/V/Q/G
//   (simdgroup_half8x8 with exact power-of-2 FP16 grad scaling on M1/M2 g13-g14;
//    simdgroup_bfloat8x8 on M3+ g15+; forceable via METALJAX_FORCE_SIMDGROUP_FLASH=1).
// - Deterministic O(N^2) FP32 dBias slab reduction (dBslab[S,H,N,N], zero atomics,
//   adaptive S, vectorized RMW + prefetch) with optional legacy BF16 dBpart cubic path
//   (METALJAX_FLASH_DB_MODE=auto|slab|cubic, METALJAX_FLASH_DB_SLABS=auto|1..64).
// - Tunable M5 NAX tile variants (METALJAX_FLASH_TILE_VARIANT=auto|base|v3|v3_all|dq8|v3_dq8|dq4_dbuf;
//   auto defaults to v3 for N > 128).
// - Direct-pack4 fused QKVG backward (METALJAX_FLASH_DIRECT_PACK4=auto|0|1;
//   auto enables for N <= 320):
//   single combined dq+dkv launch writing dQKVG slots {0,3} and {1,2} directly,
//   eliminating GetPack4Kernel() and separate dQ/dK/dV buffers.
// - Outer-batched T >= 1 entrypoints (FlashTriAttn*Batched*) with independent
//   mask[t], bias[t], gb[t], and dBslab[t,S,H,N,N] -> dBias[t,H,N,N] per trajectory
//   (METALJAX_FLASH_BATCHED_INTERLEAVE=0 default; =1 enables T-interleaving).
// - Wave 5 M5 NAX D=32 path (METALJAX_FLASH_V5_NAX=0 default -> fbc7.1; =1 opts in;
//   METALJAX_FLASH_V5_MMA=fast16|tensor32, METALJAX_FLASH_V5_DQ_WARPS=auto|4|8):
//   log2-domain online softmax + fast::exp2 sigmoid, mode::multiply / single-call
//   K=32 matmul2d, prefetched bf16x4 bias/mask, fused drow prologue in dq_on2,
//   vectorized bf16x4 drow for direct-pack4, dq w8 for large N, and TG-staged L/D/Q/G in dkv.
// - Supports D in {16, 32}, separate Q/K/V and fused QKVG + Sigmoid-Gate,
//   exact separate {row_m (natural units), inv_row_sum} normalizer L[...,H,N,2].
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
constexpr int kDefaultMaxDbSlabs = 8;
constexpr int kAutoTargetDqTgs = 512;
constexpr int kDirectPack4AutoMaxN = 320;

enum class DbMode { kSlab, kCubic };

enum class NaxTileVariant {
  kBase,     // 16x32 fwd (optimized), dq 4-warp, dkv (optimized)
  kV3,       // 32x32 fwd (reg-fixed) for N > 128, dq 4-warp, dkv
  kV3All,    // 32x32 fwd (reg-fixed) for all N, dq 4-warp, dkv
  kDq8,      // 16x32 fwd, dq 8-warp (halves dBslab RMW & bias reads), dkv
  kV3Dq8,    // 32x32 fwd for N > 128, dq 8-warp, dkv
  kDq4Dbuf,  // 16x32 fwd, dq 4-warp double-buffered ds_smem (1 barrier/tile), dkv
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

bool BatchedInterleaveEnabled() {
  return EnvFlagDefault("METALJAX_FLASH_BATCHED_INTERLEAVE", false);
}

enum class NaxV5MmaMode { kFast16, kTensor32 };

NaxV5MmaMode ResolveNaxV5MmaMode() {
  const std::string v = LowerEnv("METALJAX_FLASH_V5_MMA");
  if (v == "tensor32" || v == "k32" || v == "t32") {
    return NaxV5MmaMode::kTensor32;
  }
  return NaxV5MmaMode::kFast16;
}

int NaxDqWarps(NaxTileVariant tv, DbMode db_mode);

int ResolveNaxV5DqWarps(NaxTileVariant tv, DbMode db_mode, bool direct_pack4,
                        int B, int N) {
  if (db_mode != DbMode::kSlab) return kBgWarps;
  const std::string w = LowerEnv("METALJAX_FLASH_V5_DQ_WARPS");
  if (w == "4") return 4;
  if (w == "8") return 8;
  // Honor explicit TILE_VARIANT override when set.
  if (!LowerEnv("METALJAX_FLASH_TILE_VARIANT").empty()) {
    return NaxDqWarps(tv, db_mode);
  }
  // Auto: 8 warps halves dBslab RMW traffic and bias reads for large non-direct-pack4 backward.
  if (!direct_pack4 && N >= 256 && B >= 32) {
    return 8;
  }
  return kBgWarps;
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

int ResolveDbSlabs(int nq_tiles, int H, int nbg, int T = 1) {
  if (T > 1) {
    if (int s = ParseSlabOverride(LowerEnv("METALJAX_FLASH_BATCHED_SLABS"), nbg)) {
      return s;
    }
  }
  if (int s = ParseSlabOverride(LowerEnv("METALJAX_FLASH_DB_SLABS"), nbg)) {
    return s;
  }
  // Adaptive power-of-2 slab count capped at 8: keeps TGs >= ~512 to hide
  // latency on 40-core M5 Max while collapsing N>=1024 dBslab to 32-50 MiB.
  const long xy_tgs = long(T) * long(nq_tiles) * long(H);
  int slabs = kDefaultMaxDbSlabs;
  if (xy_tgs >= kAutoTargetDqTgs) {
    slabs = 1;
  } else if (xy_tgs * 2 >= kAutoTargetDqTgs) {
    slabs = 2;
  } else if (xy_tgs * 4 >= kAutoTargetDqTgs / 4 * 3) {
    // xy >= 96 -> S=4 (e.g. N=406/480/640, H=4 -> 416/480/640 TGs, 10-25 MiB)
    slabs = 4;
  }
  return std::min(slabs, nbg);
}

NaxTileVariant ResolveNaxTileVariant() {
  const std::string v = LowerEnv("METALJAX_FLASH_TILE_VARIANT");
  if (v == "base") return NaxTileVariant::kBase;
  if (v == "v3") return NaxTileVariant::kV3;
  if (v == "v3_all") return NaxTileVariant::kV3All;
  if (v == "dq8") return NaxTileVariant::kDq8;
  if (v == "v3_dq8") return NaxTileVariant::kV3Dq8;
  if (v == "dq4_dbuf" || v == "dbuf") return NaxTileVariant::kDq4Dbuf;
  if (v.empty() && std::getenv("METALJAX_FLASH_V3_TILE") != nullptr) {
    return EnvFlagDefault("METALJAX_FLASH_V3_TILE", true)
               ? NaxTileVariant::kV3
               : NaxTileVariant::kBase;
  }
  return NaxTileVariant::kV3;
}

bool UseV3Fwd(NaxTileVariant tv, int N) {
  if (tv == NaxTileVariant::kV3All) return true;
  if (tv == NaxTileVariant::kV3 || tv == NaxTileVariant::kV3Dq8) return N > 128;
  return false;
}

int NaxDqWarps(NaxTileVariant tv, DbMode db_mode) {
  if (db_mode == DbMode::kSlab &&
      (tv == NaxTileVariant::kDq8 || tv == NaxTileVariant::kV3Dq8)) {
    return 8;
  }
  return kBgWarps;
}

bool NaxDqDbuf(NaxTileVariant tv, DbMode db_mode) {
  return db_mode == DbMode::kSlab && tv == NaxTileVariant::kDq4Dbuf;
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
     << "      float ai = isinf(row_m[i]) ? 0.0f : fast::exp2((row_m[i] - mi) * kLog2E);\n"
     << "      row_m[i] = mi; row_l[i] *= ai;\n"
     << "      float ls = 0.0f;\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        of0[i * 4 + j] *= ai;\n"
     << (D == 32 ? "        of1[i * 4 + j] *= ai;\n" : "")
     << "        float e0 = fast::exp2((s0[i * 4 + j] - mi) * kLog2E);\n"
     << "        float e1 = fast::exp2((s1[i * 4 + j] - mi) * kLog2E);\n"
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
     << "      float ai = (isinf(mi) || isinf(row_m[i])) ? 0.0f : fast::exp2((row_m[i] - mi) * kLog2E);\n"
     << "      row_m[i] = mi; row_l[i] *= ai;\n"
     << "      float ls = 0.0f;\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        of0[i * 4 + j] *= ai;\n"
     << (D == 32 ? "        of1[i * 4 + j] *= ai;\n" : "")
     << "        float e0 = (isinf(mi) || isinf(s0[i * 4 + j])) ? 0.0f : fast::exp2((s0[i * 4 + j] - mi) * kLog2E);\n"
     << "        float e1 = (isinf(mi) || isinf(s1[i * 4 + j])) ? 0.0f : fast::exp2((s1[i * 4 + j] - mi) * kLog2E);\n"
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
     << "        float ai = isinf(row_ma[i]) ? 0.0f : fast::exp2((row_ma[i] - mi) * kLog2E);\n"
     << "        row_ma[i] = mi; row_la[i] *= ai;\n"
     << "        float ls = 0.0f;\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          ofa0[i * 4 + j] *= ai;\n"
     << (D == 32 ? "          ofa1[i * 4 + j] *= ai;\n" : "")
     << "          float e0 = fast::exp2((sa0[i * 4 + j] - mi) * kLog2E);\n"
     << "          float e1 = fast::exp2((sa1[i * 4 + j] - mi) * kLog2E);\n"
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
     << "        float ai = isinf(row_mb[i]) ? 0.0f : fast::exp2((row_mb[i] - mi) * kLog2E);\n"
     << "        row_mb[i] = mi; row_lb[i] *= ai;\n"
     << "        float ls = 0.0f;\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          ofb0[i * 4 + j] *= ai;\n"
     << (D == 32 ? "          ofb1[i * 4 + j] *= ai;\n" : "")
     << "          float e0 = fast::exp2((sb0[i * 4 + j] - mi) * kLog2E);\n"
     << "          float e1 = fast::exp2((sb1[i * 4 + j] - mi) * kLog2E);\n"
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
     << "        float ai = (isinf(mi) || isinf(row_ma[i])) ? 0.0f : fast::exp2((row_ma[i] - mi) * kLog2E);\n"
     << "        row_ma[i] = mi; row_la[i] *= ai;\n"
     << "        float ls = 0.0f;\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          ofa0[i * 4 + j] *= ai;\n"
     << (D == 32 ? "          ofa1[i * 4 + j] *= ai;\n" : "")
     << "          float e0 = (isinf(mi) || isinf(sa0[i * 4 + j])) ? 0.0f : fast::exp2((sa0[i * 4 + j] - mi) * kLog2E);\n"
     << "          float e1 = (isinf(mi) || isinf(sa1[i * 4 + j])) ? 0.0f : fast::exp2((sa1[i * 4 + j] - mi) * kLog2E);\n"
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
     << "        float ai = (isinf(mi) || isinf(row_mb[i])) ? 0.0f : fast::exp2((row_mb[i] - mi) * kLog2E);\n"
     << "        row_mb[i] = mi; row_lb[i] *= ai;\n"
     << "        float ls = 0.0f;\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          ofb0[i * 4 + j] *= ai;\n"
     << (D == 32 ? "          ofb1[i * 4 + j] *= ai;\n" : "")
     << "          float e0 = (isinf(mi) || isinf(sb0[i * 4 + j])) ? 0.0f : fast::exp2((sb0[i * 4 + j] - mi) * kLog2E);\n"
     << "          float e1 = (isinf(mi) || isinf(sb1[i * 4 + j])) ? 0.0f : fast::exp2((sb1[i * 4 + j] - mi) * kLog2E);\n"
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
         << "  float sg = 1.0f / (1.0f + exp(-gt_v));\n"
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
  }
  return ss.str();
}

// NAX Backward dQ + dBias:
// db_o_n2=true:  bounded fixed-slab O(N^2) FP32 dBslab[T?, S, H, N, N] via contiguous
//                batch-group loop per slab (zero atomics, 100% deterministic FP32),
//                with vectorized RMW + top-of-loop dBp prefetch.
// db_o_n2=false: legacy fbc4 O(N^3) BF16 dBpart[T?, nbg, H, N, N] (1 bg per TG, vectorized).
// bg_warps in {4, 8}; dbuf=true double-buffers ds_smem (allowed only for bg_warps=4).
// batched=true adds outer trajectory axis T (independent mask[t], bias[t], dBslab[t]).
// direct_pack4=true (qkvg only) writes dQ into dQKVG slot 0 and copies dGate into slot 3.
std::string MakeBwdDqBody(int D, bool qkvg, bool db_o_n2, int bg_warps, bool dbuf,
                          bool batched = false, bool direct_pack4 = false,
                          bool emit_smem_decl = true, bool interleave_t = false) {
  const bool use_vec4 = (bg_warps == 4);
  const char* db_vec_f = use_vec4 ? "float4" : "float2";
  const int db_vec_n = use_vec4 ? 4 : 2;
  const int smem_floats = bg_warps * 512;
  const int smem_vec4s = smem_floats / 4;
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
     << "const int h = int(threadgroup_position_in_grid.y);\n";
  if (!interleave_t) {
    ss << "const int z_id = int(threadgroup_position_in_grid.z);\n";
  }
  ss << "const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;\n"
     << "const uint tid = uint(sg) * 32u + uint(lane);\n"
     << "const short2 sc = nax_coord(lane);\n";
  if (db_o_n2) {
    ss << "const long nbg = (long(B) + " << (bg_warps - 1) << ") / " << bg_warps << ";\n"
       << "const long S = " << (use_slabs_tpl ? "long(SLABS)" : "long(threadgroups_per_grid.z)") << ";\n";
    if (batched) {
      if (interleave_t) {
        ss << "const int t = t_grp;\n"
           << "const int slab = z_in_t;\n";
      } else {
        ss << "const int t = z_id / int(S);\n"
           << "const int slab = z_id - t * int(S);\n";
      }
      ss << "const long bt = (bias_shape[0] == 1) ? 0 : long(t);\n"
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
      ss << "const long nbg = (long(B) + " << (bg_warps - 1) << ") / " << bg_warps << ";\n";
      if (interleave_t) {
        ss << "const int t = t_grp;\n"
           << "const int slab = z_in_t;\n";
      } else {
        ss << "const int t = z_id / int(nbg);\n"
           << "const int slab = z_id - t * int(nbg);\n";
      }
      ss << "const long bt = (bias_shape[0] == 1) ? 0 : long(t);\n"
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
     << "const bool db_align_ok = " << (use_vec4 ? "n_aligned4" : "((N & 1) == 0)") << ";\n"
     << "const int r0 = q0 + sc.y, r1 = r0 + 8;\n"
     << "const bool r0_in = (r0 < N), r1_in = (r1 < N);\n"
     << "const auto brow0 = bp + long(r0_in ? r0 : 0) * long(N);\n"
     << "const auto brow1 = bp + long(r1_in ? r1 : 0) * long(N);\n"
     << "const float lo = -1.0e8f, hi = 1.0e8f; const int smem_base4 = int(sg) * 128;\n"
     << "const int db_row_l = " << (use_vec4 ? "int(tid >> 3)" : "int(tid >> 4)") << ";\n"
     << "const int db_col_l = " << (use_vec4 ? "int(tid & 7u) * 4" : "int(tid & 15u) * 2") << ";\n"
     << "const int db_gr = q0 + db_row_l;\n"
     << "const bool db_gr_ok = (db_gr < N);\n";
  if (emit_smem_decl) {
    ss << "threadgroup float4 ds_smem4[" << (dbuf ? (2 * smem_vec4s) : smem_vec4s) << "];\n";
  }
  if (dbuf) {
    ss << "int buf_base4 = 0;\n";
  }
  ss << "for (int bg = bg_begin; bg < bg_end; ++bg) {\n";
  if (db_o_n2) {
    ss << "  const bool first_bg = (bg == bg_begin);\n";
  }
  ss << "  const int b = bg * " << bg_warps << " + int(sg);\n"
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
       << "    " << db_vec_f << " db_prev = " << db_vec_f << "(0.0f);\n"
       << "    if (!first_bg && db_vec_ok) {\n"
       << "      db_prev = *(const device " << db_vec_f << "*)(dBp + db_off);\n"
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
     << "          int sr_off4 = " << (dbuf ? "buf_base4 + " : "") << "smem_base4 + (sc.y + i * 8) * 8 + (sc.x >> 2);\n"
     << "          float4 fsv0 = float4(0.0f), fsv1 = float4(0.0f);\n"
     << "          if (li > 0.0f) {\n"
     << "            for (short j = 0; j < 4; ++j) {\n"
     << "              float bv0 = (i == 0) ? b00f[j] : b10f[j];\n"
     << "              float bv1 = (i == 0) ? b01f[j] : b11f[j];\n"
     << "              float z0 = s0[i * 4 + j] + m0[j] + bv0; float c0 = clamp(z0, lo, hi);\n"
     << "              float cd0 = (z0 > lo && z0 < hi) ? 1.0f : ((z0 == lo || z0 == hi) ? 0.5f : 0.0f);\n"
     << "              fsv0[j] = (fast::exp2((c0 - lm) * kLog2E) * li) * (dp0[i * 4 + j] - di) * cd0;\n"
     << "              float z1 = s1[i * 4 + j] + m1[j] + bv1; float c1 = clamp(z1, lo, hi);\n"
     << "              float cd1 = (z1 > lo && z1 < hi) ? 1.0f : ((z1 == lo || z1 == hi) ? 0.5f : 0.0f);\n"
     << "              fsv1[j] = (fast::exp2((c1 - lm) * kLog2E) * li) * (dp1[i * 4 + j] - di) * cd1;\n"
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
     << "          int sr_off4 = " << (dbuf ? "buf_base4 + " : "") << "smem_base4 + (sc.y + i * 8) * 8 + (sc.x >> 2);\n"
     << "          float4 fsv0 = float4(0.0f), fsv1 = float4(0.0f);\n"
     << "          for (short j = 0; j < 4; ++j) {\n"
     << "            int c0 = k0 + sc.x + j, c1 = c0 + 16; float dsv0 = 0.0f, dsv1 = 0.0f;\n"
     << "            if (rok && c0 < N && li > 0.0f) {\n"
     << "              float z = s0[i * 4 + j] + float(mp[c0]) + float(brow[c0]); float c = clamp(z, lo, hi);\n"
     << "              float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "              dsv0 = (fast::exp2((c - lm) * kLog2E) * li) * (dp0[i * 4 + j] - di) * cd;\n"
     << "            }\n"
     << "            if (rok && c1 < N && li > 0.0f) {\n"
     << "              float z = s1[i * 4 + j] + float(mp[c1]) + float(brow[c1]); float c = clamp(z, lo, hi);\n"
     << "              float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "              dsv1 = (fast::exp2((c - lm) * kLog2E) * li) * (dp1[i * 4 + j] - di) * cd;\n"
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
     << "        int sr_off4 = " << (dbuf ? "buf_base4 + " : "") << "smem_base4 + (sc.y + i * 8) * 8 + (sc.x >> 2);\n"
     << "        ds_smem4[sr_off4] = float4(0.0f);\n"
     << "        ds_smem4[sr_off4 + 4] = float4(0.0f);\n"
     << "      }\n"
     << "    }\n"
     << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
  if (use_vec4) {
    ss << "    const int d4 = " << (dbuf ? "buf_base4 + " : "") << "int(tid);\n"
       << "    float4 sum = (ds_smem4[d4] + ds_smem4[d4 + 128]) + (ds_smem4[d4 + 256] + ds_smem4[d4 + 384]);\n";
  } else {
    ss << "    const threadgroup float2* ds_p = (const threadgroup float2*)(ds_smem4) + int(tid);\n"
       << "    float2 s01 = ds_p[0] + ds_p[256];\n"
       << "    float2 s23 = ds_p[512] + ds_p[768];\n"
       << "    float2 s45 = ds_p[1024] + ds_p[1280];\n"
       << "    float2 s67 = ds_p[1536] + ds_p[1792];\n"
       << "    float2 sum = (s01 + s23) + (s45 + s67);\n";
  }
  ss << "    if (db_vec_ok) {\n";
  if (db_o_n2) {
    ss << "      *(device " << db_vec_f << "*)(dBp + db_off) = first_bg ? sum : (db_prev + sum);\n";
  } else {
    if (use_vec4) {
      ss << "      *(device bf16x4*)(dBp + db_off) = bf16x4(bf16(sum.x), bf16(sum.y), bf16(sum.z), bf16(sum.w));\n";
    } else {
      ss << "      *(device bf16x2*)(dBp + db_off) = bf16x2(bf16(sum.x), bf16(sum.y));\n";
    }
  }
  ss << "    } else if (db_gr_ok) {\n"
     << "      for (short j = 0; j < " << db_vec_n << "; ++j) {\n"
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
     << "    }\n";
  if (dbuf) {
    ss << "    buf_base4 ^= " << smem_vec4s << ";\n";
  } else {
    ss << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
  }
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
                          bool direct_pack4 = false, int dkv_warps = kDkvWarps,
                          bool interleave_t = false) {
  std::ostringstream ss;
  if (batched) {
    if (qkvg) {
      ss << "const int " << ((direct_pack4 && !interleave_t) ? "T = QKVG_shape[0], " : "")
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
    ss << "const int nq16 = (N + 15) / 16;\n";
    if (batched && interleave_t) {
      ss << "const int dkv_z = z_in_t - gz_dq_t;\n"
         << "const int dkv_warp = (dkv_z * nq16 + int(threadgroup_position_in_grid.x)) * " << dkv_warps << " + int(sg);\n"
         << "if (dkv_warp >= B * nq16) return;\n"
         << "const int b = dkv_warp / nq16;\n"
         << "const int k0 = (dkv_warp - b * nq16) * 16;\n"
         << "const int t = t_grp;\n"
         << "const int tb = t * B + b;\n";
    } else {
      ss << "const int dkv_z = int(threadgroup_position_in_grid.z) - gz_dq;\n"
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
     << "          float p = fast::exp2((c - lm0[j]) * kLog2E) * li0[j];\n"
     << "          pt0[i * 4 + j] = bf16(p); dst0[i * 4 + j] = bf16(p * (dpt0[i * 4 + j] - d0[j]) * cd);\n"
     << "        } else { pt0[i * 4 + j] = bf16(0.0f); dst0[i * 4 + j] = bf16(0.0f); }\n"
     << "        if (li1[j] > 0.0f) {\n"
     << "          float bv = (i == 0) ? bt01f[j] : bt11f[j];\n"
     << "          float z = st1[i * 4 + j] + mki + bv; float c = clamp(z, lo, hi);\n"
     << "          float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "          float p = fast::exp2((c - lm1[j]) * kLog2E) * li1[j];\n"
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
     << "          float p = fast::exp2((c - lm0[j]) * kLog2E) * li0[j];\n"
     << "          pt0[i * 4 + j] = bf16(p); dst0[i * 4 + j] = bf16(p * (dpt0[i * 4 + j] - d0[j]) * cd);\n"
     << "        } else { pt0[i * 4 + j] = bf16(0.0f); dst0[i * 4 + j] = bf16(0.0f); }\n"
     << "        if (kok && cq1 < N && li1[j] > 0.0f) {\n"
     << "          float z = st1[i * 4 + j] + mki + float(btrow[cq1]); float c = clamp(z, lo, hi);\n"
     << "          float cd = (z > lo && z < hi) ? 1.0f : ((z == lo || z == hi) ? 0.5f : 0.0f);\n"
     << "          float p = fast::exp2((c - lm1[j]) * kLog2E) * li1[j];\n"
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
// - When batched && interleave_t: tg_z is grouped by trajectory t
//   ([dq(t=0), dkv(t=0), dq(t=1), dkv(t=1), ...]) so QKVG[t], G[t], L[t], D[t],
//   and dQKVG[t] remain hot in SLC between dq(t) and dkv(t).
// - Otherwise: tg_z < gz_dq runs dq writing dQKVG slots {0, 3} + dBslab/dBpart,
//   and tg_z >= gz_dq runs dkv writing dQKVG slots {1, 2}.
// Slots {0, 3} and {1, 2} are 100% disjoint (>= 32 bytes apart), zero races,
// zero GetPack4Kernel(), zero separate dQ/dK/dV allocations.
std::string MakeNaxDirectPack4Body(int D, bool db_o_n2, int bg_warps, bool dbuf,
                                   bool batched, bool interleave_t = false) {
  const int smem_vec4s = (bg_warps * 512) / 4;
  std::ostringstream ss;
  ss << "threadgroup float4 ds_smem4[" << (dbuf ? (2 * smem_vec4s) : smem_vec4s) << "];\n";
  if (batched && interleave_t) {
    ss << "const int B_top = QKVG_shape[1];\n"
       << "const int gz_dkv_t = (B_top + " << (bg_warps - 1) << ") / " << bg_warps << ";\n";
    if (db_o_n2) {
      ss << "const int gz_dq_t = int(SLABS);\n";
    } else {
      ss << "const int gz_dq_t = gz_dkv_t;\n";
    }
    ss << "const int gz_per_t = gz_dq_t + gz_dkv_t;\n"
       << "const int tg_z_top = int(threadgroup_position_in_grid.z);\n"
       << "const int t_grp = tg_z_top / gz_per_t;\n"
       << "const int z_in_t = tg_z_top - t_grp * gz_per_t;\n"
       << "if (z_in_t < gz_dq_t) {\n"
       << MakeBwdDqBody(D, /*qkvg=*/true, db_o_n2, bg_warps, dbuf, /*batched=*/true,
                        /*direct_pack4=*/true, /*emit_smem_decl=*/false,
                        /*interleave_t=*/true)
       << "} else {\n"
       << MakeBwdDkvBody(D, /*qkvg=*/true, /*batched=*/true, /*direct_pack4=*/true,
                         bg_warps, /*interleave_t=*/true)
       << "}\n";
    return ss.str();
  }
  if (batched) {
    ss << "const int T_top = QKVG_shape[0];\n";
  }
  if (db_o_n2) {
    ss << "const int gz_dq = " << (batched ? "(T_top * int(SLABS))" : "int(SLABS)") << ";\n";
  } else {
    ss << "const int B_top = " << (batched ? "QKVG_shape[1]" : "QKVG_shape[0]") << ";\n"
       << "const int nbg_top = (B_top + " << (bg_warps - 1) << ") / " << bg_warps << ";\n"
       << "const int gz_dq = " << (batched ? "(T_top * nbg_top)" : "nbg_top") << ";\n";
  }
  ss << "const int tg_z_top = int(threadgroup_position_in_grid.z);\n"
     << "if (tg_z_top < gz_dq) {\n"
     << MakeBwdDqBody(D, /*qkvg=*/true, db_o_n2, bg_warps, dbuf, batched,
                      /*direct_pack4=*/true, /*emit_smem_decl=*/false)
     << "} else {\n"
     << MakeBwdDkvBody(D, /*qkvg=*/true, batched, /*direct_pack4=*/true, bg_warps)
     << "}\n";
  return ss.str();
}

// ============================================================================
// Wave 5 M5 NAX D=32 Kernels (METALJAX_FLASH_V5_NAX=0 default -> fbc7.1; =1 opts in)
// ============================================================================
// Two selectable MMA backends via METALJAX_FLASH_V5_MMA=fast16|tensor32:
// - fast16 (default): verified nax_coord register layout, mode::multiply on
//   first K-half (eliminating zero-init + ct_c copy-in), log2-domain online
//   softmax + fast::exp2 sigmoid, prefetched bf16x4 bias/mask (no float[4]
//   unpacking), fused drow prologue in dq_on2, vectorized bf16x4 drow, dq w8
//   for large N, and double-buffered TG-staged L/D in standalone dkv.
// - tensor32: zero-layout-assumption Metal 4 MPP matmul2d_descriptor(16, 32, 32)
//   directly on metal::tensor device/threadgroup views with reduce_rows and
//   get_multidimensional_index (single K=32 matmul2d call per dot product).

const std::string kNaxV5Header = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

using bf16 = bfloat16_t;
using bf16x2 = vec<bf16, 2>;
using bf16x4 = vec<bf16, 4>;
using frag_f32 = vec<float, 8>;
using frag_bf16 = vec<bf16, 8>;
using mat_dev_bf16 = metal::tensor<device bfloat, metal::dextents<int, 2>, metal::tensor_inline>;
using mat_tg_bf16 = metal::tensor<threadgroup bfloat, metal::dextents<int, 2>, metal::tensor_inline>;

constant float kLog2E = 1.4426950408889634f;
constant float kLn2 = 0.6931471805599453f;
constant float kLoNat = -1.0e8f;
constant float kHiNat = 1.0e8f;
constant float kLoL2 = -1.0e8f * 1.4426950408889634f;
constant float kHiL2 = 1.0e8f * 1.4426950408889634f;

inline float fast_sigmoid(float x) {
  return 1.0f / (1.0f + fast::exp2(-x * kLog2E));
}

inline float to_lm_l2(float lm) {
  return (lm <= kLoNat) ? kLoL2 : ((lm >= kHiNat) ? kHiL2 : (lm * kLog2E));
}

inline float from_lm_l2(float lm_l2) {
  return (lm_l2 <= kLoL2) ? kLoNat : ((lm_l2 >= kHiL2) ? kHiNat : (lm_l2 * kLn2));
}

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

inline void store_frag_bf16_rows(const thread frag_bf16& src, device bf16* dst,
                                 int row_off, int col_off, int max_rows, int ld, short2 sc) {
  int r0 = row_off + sc.y, r1 = r0 + 8;
  if (r0 < max_rows) {
    *(device bf16x4*)(dst + long(r0) * ld + col_off + sc.x) =
        bf16x4(src[0], src[1], src[2], src[3]);
  }
  if (r1 < max_rows) {
    *(device bf16x4*)(dst + long(r1) * ld + col_off + sc.x) =
        bf16x4(src[4], src[5], src[6], src[7]);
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
inline void nax_mma_16x32x16_mul(
    thread frag_f32& c0, thread frag_f32& c1,
    const thread frag_bf16& a,
    const thread frag_bf16& b0, const thread frag_bf16& b1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, false, trans_b, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<bf16, bf16, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<bf16, bf16, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
  for (short i = 0; i < 8; ++i) ct_a[i] = a[i];
  for (short i = 0; i < 8; ++i) { ct_b[i] = b0[i]; ct_b[8 + i] = b1[i]; }
  op.run(ct_a, ct_b, ct_c);
  for (short i = 0; i < 8; ++i) { c0[i] = ct_c[i]; c1[i] = ct_c[8 + i]; }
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
)MSL";

// Vectorized bf16x4 drow kernel for Wave 5 (used when direct_pack4 keeps a
// separate drow launch, e.g. N <= 320): 8 threads/row (4 rows/warp, 32 rows/TG)
// for D=32, 4 threads/row (8 rows/warp, 64 rows/TG) for D=16, fast::exp2 sigmoid.
std::string MakeBwdDrowV5Body(int D, bool qkvg, bool batched) {
  const int threads_per_row = D / 4;   // 8 for D=32, 4 for D=16
  const int rows_per_warp = 32 / threads_per_row;
  const int rows_per_tg = 8 * rows_per_warp;  // 256 threads/TG
  std::ostringstream ss;
  if (!qkvg) {
    if (batched) {
      ss << "const uint T = uint(G_shape[0]), B = uint(G_shape[1]), N = uint(G_shape[2]), H = uint(G_shape[3]);\n"
         << "const uint total = T * B * N * H;\n";
    } else {
      ss << "const uint B = uint(G_shape[0]), N = uint(G_shape[1]), H = uint(G_shape[2]);\n"
         << "const uint total = B * N * H;\n";
    }
  } else {
    if (batched) {
      ss << "const uint T = uint(G_out_shape[0]), B = uint(G_out_shape[1]), N = uint(G_out_shape[2]), H = uint(G_out_shape[3]);\n"
         << "const uint total = T * B * N * H;\n";
    } else {
      ss << "const uint B = uint(G_out_shape[0]), N = uint(G_out_shape[1]), H = uint(G_out_shape[2]);\n"
         << "const uint total = B * N * H;\n";
    }
  }
  ss << "const uint lane = thread_index_in_simdgroup;\n"
     << "const uint sub_id = lane / " << threads_per_row << "u;\n"
     << "const uint sub_lane = lane & " << (threads_per_row - 1) << "u;\n"
     << "const uint idx = threadgroup_position_in_grid.x * " << rows_per_tg
     << "u + simdgroup_index_in_threadgroup * " << rows_per_warp << "u + sub_id;\n"
     << "const bool active = (idx < total);\n"
     << "float v = 0.0f;\n"
     << "const uint d4 = sub_lane * 4u;\n"
     << "uint h = 0u, bn = 0u, n = 0u, tb = 0u;\n"
     << "if (active) {\n"
     << "  h = idx % H; bn = idx / H;\n"
     << "  n = bn % N; tb = bn / N;\n"
     << "  const long off = long(idx) * " << D << " + long(d4);\n";
  if (!qkvg) {
    ss << "  const bf16x4 gv = *(const device bf16x4*)(G + off);\n"
       << "  const bf16x4 yv = *(const device bf16x4*)(Y + off);\n"
       << "  v = (float(gv[0]) * float(yv[0]) + float(gv[1]) * float(yv[1])) +\n"
       << "      (float(gv[2]) * float(yv[2]) + float(gv[3]) * float(yv[3]));\n";
  } else {
    ss << "  const long hd = long(H) * " << D << ";\n"
       << "  const long g_off = long(bn) * 4 * hd + 3 * hd + long(h) * " << D << " + long(d4);\n";
    if (batched) {
      ss << "  const uint gt = (gb_shape[0] == 1) ? 0u : (tb / B);\n"
         << "  const long gb_off = (long(gt) * long(H) + long(h)) * " << D << " + long(d4);\n";
    } else {
      ss << "  const long gb_off = long(h) * " << D << " + long(d4);\n";
    }
    ss << "  const bf16x4 go = *(const device bf16x4*)(G_out + off);\n"
       << "  const bf16x4 yg = *(const device bf16x4*)(Y_gated + off);\n"
       << "  const bf16x4 gt_v = *(const device bf16x4*)(QKVG + g_off);\n"
       << "  const bf16x4 gb_v = *(const device bf16x4*)(gb + gb_off);\n"
       << "  bf16x4 ga_out, dg_out;\n"
       << "  #pragma unroll\n"
       << "  for (short j = 0; j < 4; ++j) {\n"
       << "    float gof = float(go[j]);\n"
       << "    float pv = gof * float(yg[j]);\n"
       << "    float sg = fast_sigmoid(float(gt_v[j]) + float(gb_v[j]));\n"
       << "    v += pv;\n"
       << "    ga_out[j] = bf16(gof * sg);\n"
       << "    dg_out[j] = bf16(pv * (1.0f - sg));\n"
       << "  }\n"
       << "  *(device bf16x4*)(G_attn + off) = ga_out;\n"
       << "  *(device bf16x4*)(dGate + off) = dg_out;\n";
  }
  ss << "}\n";
  // Sub-warp XOR reduction never crosses rows (threads_per_row is a power of 2).
  for (int mask = threads_per_row / 2; mask >= 1; mask >>= 1) {
    ss << "v += simd_shuffle_xor(v, ushort(" << mask << "));\n";
  }
  ss << "if (active && sub_lane == 0u) {\n"
     << "  D[(long(tb) * long(H) + long(h)) * long(N) + long(n)] = v;\n"
     << "}\n";
  return ss.str();
}

// Helper for emitting fused drow prologue inside D=32 dq_on2 fast16 (nax_coord layout).
// Computes d_row[2] (and for qkvg: writes G_attn, dGate and overwrites gf0/gf1 with bf16(G_attn)).
void EmitFusedDrowPrologueFast16(std::ostringstream& ss, bool qkvg) {
  if (!qkvg) {
    ss << "    frag_bf16 yf0, yf1;\n"
       << "    if (q_full) {\n"
       << "      load_frag_vec(yf0, Yp, q0, 0, hd, sc); load_frag_vec(yf1, Yp, q0, 16, hd, sc);\n"
       << "    } else {\n"
       << "      load_frag_rows(yf0, Yp, q0, 0, N, hd, sc); load_frag_rows(yf1, Yp, q0, 16, N, hd, sc);\n"
       << "    }\n"
       << "    #pragma unroll\n"
       << "    for (short i = 0; i < 2; ++i) {\n"
       << "      float s = 0.0f;\n"
       << "      #pragma unroll\n"
       << "      for (short j = 0; j < 4; ++j) {\n"
       << "        s += float(gf0[i * 4 + j]) * float(yf0[i * 4 + j]);\n"
       << "        s += float(gf1[i * 4 + j]) * float(yf1[i * 4 + j]);\n"
       << "      }\n"
       << "      s += simd_shuffle_xor(s, ushort(1));\n"
       << "      s += simd_shuffle_xor(s, ushort(8));\n"
       << "      d_row[i] = s;\n"
       << "      int r = q0 + sc.y + i * 8;\n"
       << "      if (sc.x == 0 && r < N) Dp[r] = s;\n"
       << "    }\n";
  } else {
    ss << "    frag_bf16 yf0, yf1, gtf0, gtf1, dg0, dg1;\n"
       << "    if (q_full) {\n"
       << "      load_frag_vec(yf0, Yp, q0, 0, hd, sc); load_frag_vec(yf1, Yp, q0, 16, hd, sc);\n"
       << "      load_frag_vec(gtf0, Gatep, q0, 0, ld, sc); load_frag_vec(gtf1, Gatep, q0, 16, ld, sc);\n"
       << "    } else {\n"
       << "      load_frag_rows(yf0, Yp, q0, 0, N, hd, sc); load_frag_rows(yf1, Yp, q0, 16, N, hd, sc);\n"
       << "      load_frag_rows(gtf0, Gatep, q0, 0, N, ld, sc); load_frag_rows(gtf1, Gatep, q0, 16, N, ld, sc);\n"
       << "    }\n"
       << "    const bf16x4 gb0 = *(const device bf16x4*)(gbp + sc.x);\n"
       << "    const bf16x4 gb1 = *(const device bf16x4*)(gbp + 16 + sc.x);\n"
       << "    #pragma unroll\n"
       << "    for (short i = 0; i < 2; ++i) {\n"
       << "      float s = 0.0f;\n"
       << "      #pragma unroll\n"
       << "      for (short j = 0; j < 4; ++j) {\n"
       << "        float go0 = float(gf0[i * 4 + j]);\n"
       << "        float pv0 = go0 * float(yf0[i * 4 + j]);\n"
       << "        float sg0 = fast_sigmoid(float(gtf0[i * 4 + j]) + float(gb0[j]));\n"
       << "        s += pv0;\n"
       << "        gf0[i * 4 + j] = bf16(go0 * sg0);\n"
       << "        dg0[i * 4 + j] = bf16(pv0 * (1.0f - sg0));\n"
       << "        float go1 = float(gf1[i * 4 + j]);\n"
       << "        float pv1 = go1 * float(yf1[i * 4 + j]);\n"
       << "        float sg1 = fast_sigmoid(float(gtf1[i * 4 + j]) + float(gb1[j]));\n"
       << "        s += pv1;\n"
       << "        gf1[i * 4 + j] = bf16(go1 * sg1);\n"
       << "        dg1[i * 4 + j] = bf16(pv1 * (1.0f - sg1));\n"
       << "      }\n"
       << "      s += simd_shuffle_xor(s, ushort(1));\n"
       << "      s += simd_shuffle_xor(s, ushort(8));\n"
       << "      d_row[i] = s;\n"
       << "      int r = q0 + sc.y + i * 8;\n"
       << "      if (sc.x == 0 && r < N) Dp[r] = s;\n"
       << "    }\n"
       << "    store_frag_bf16_rows(gf0, G_attnp, q0, 0, N, hd, sc);\n"
       << "    store_frag_bf16_rows(gf1, G_attnp, q0, 16, N, hd, sc);\n"
       << "    store_frag_bf16_rows(dg0, dGatep, q0, 0, N, hd, sc);\n"
       << "    store_frag_bf16_rows(dg1, dGatep, q0, 16, N, hd, sc);\n";
  }
}

// Forward V5 fast16 (D=32, 32x32 per simdgroup, 4 warps = 128 rows/TG):
// log2-domain online softmax, mode::multiply on first K-half, overlapped V + bias_a/bias_b
// bf16x4 loads, fast_sigmoid epilogue, natural-unit L output (ABI-compatible with fbc7.1).
std::string MakeFwdV5Fast16Body(bool qkvg, bool batched) {
  std::ostringstream ss;
  if (batched) {
    if (qkvg) {
      ss << "const int B = QKVG_shape[1], N = QKVG_shape[2], H = QKVG_shape[4];\n"
         << "const int hd = H * 32; const int ld = 4 * hd;\n";
    } else {
      ss << "const int B = Q_shape[1], N = Q_shape[2], H = Q_shape[3];\n"
         << "const int hd = H * 32; const int ld = hd;\n";
    }
    ss << "const int tb = int(threadgroup_position_in_grid.z);\n"
       << "const int t = tb / B;\n"
       << "const int b = tb - t * B;\n";
  } else {
    if (qkvg) {
      ss << "const int N = QKVG_shape[1], H = QKVG_shape[3];\n"
         << "const int hd = H * 32; const int ld = 4 * hd;\n";
    } else {
      ss << "const int N = Q_shape[1], H = Q_shape[2];\n"
         << "const int hd = H * 32; const int ld = hd;\n";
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
    ss << "const long base_b = long(tb) * long(N) * long(ld) + long(h) * 32;\n"
       << "const device bf16* Qp = QKVG + base_b;\n"
       << "const device bf16* Kp = QKVG + base_b + hd;\n"
       << "const device bf16* Vp = QKVG + base_b + 2 * hd;\n"
       << "const device bf16* Gatep = QKVG + base_b + 3 * hd;\n";
    if (batched) {
      ss << "const long gt = (gb_shape[0] == 1) ? 0 : long(t);\n"
         << "const device bf16* gbp = gb + (gt * long(H) + long(h)) * 32;\n";
    } else {
      ss << "const device bf16* gbp = gb + long(h) * 32;\n";
    }
    ss << "device bf16* Yp = Y + long(tb) * long(N) * long(hd) + long(h) * 32;\n";
  } else {
    ss << "const long bh_off = long(tb) * long(N) * long(ld) + long(h) * 32;\n"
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
  ss << "frag_bf16 qfa0, qfb0, qfa1, qfb1;\n"
     << "const bool q_full = (q0 + 32 <= N);\n"
     << "const bool n_aligned4 = ((N & 3) == 0);\n"
     << "if (q_full) {\n"
     << "  load_frag_vec(qfa0, Qp, q0, 0, ld, sc); load_frag_vec(qfb0, Qp, q1, 0, ld, sc);\n"
     << "  load_frag_vec(qfa1, Qp, q0, 16, ld, sc); load_frag_vec(qfb1, Qp, q1, 16, ld, sc);\n"
     << "} else {\n"
     << "  load_frag_rows(qfa0, Qp, q0, 0, N, ld, sc); load_frag_rows(qfb0, Qp, q1, 0, N, ld, sc);\n"
     << "  load_frag_rows(qfa1, Qp, q0, 16, N, ld, sc); load_frag_rows(qfb1, Qp, q1, 16, N, ld, sc);\n"
     << "}\n"
     << "frag_f32 ofa0 = frag_f32(0.0f), ofb0 = frag_f32(0.0f), ofa1 = frag_f32(0.0f), ofb1 = frag_f32(0.0f);\n"
     << "float row_ma[2] = {-INFINITY, -INFINITY}, row_la[2] = {0.0f, 0.0f};\n"
     << "float row_mb[2] = {-INFINITY, -INFINITY}, row_lb[2] = {0.0f, 0.0f};\n"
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
     << "  frag_bf16 k00, k10, k01, k11;\n"
     << "  if (k_full) {\n"
     << "    load_frag_vec(k00, Kp, k0, 0, ld, sc); load_frag_vec(k10, Kp, k0 + 16, 0, ld, sc);\n"
     << "    load_frag_vec(k01, Kp, k0, 16, ld, sc); load_frag_vec(k11, Kp, k0 + 16, 16, ld, sc);\n"
     << "  } else {\n"
     << "    load_frag_rows(k00, Kp, k0, 0, N, ld, sc); load_frag_rows(k10, Kp, k0 + 16, 0, N, ld, sc);\n"
     << "    load_frag_rows(k01, Kp, k0, 16, N, ld, sc); load_frag_rows(k11, Kp, k0 + 16, 16, N, ld, sc);\n"
     << "  }\n"
     << "  frag_f32 sa0, sa1;\n"
     << "  nax_mma_16x32x16_mul<true>(sa0, sa1, qfa0, k00, k10);\n"
     << "  nax_mma_16x32x16<true>(sa0, sa1, qfa1, k01, k11);\n"
     << "  frag_f32 sb0 = frag_f32(0.0f), sb1 = frag_f32(0.0f);\n"
     << "  if (has_q1) {\n"
     << "    nax_mma_16x32x16_mul<true>(sb0, sb1, qfb0, k00, k10);\n"
     << "    nax_mma_16x32x16<true>(sb0, sb1, qfb1, k01, k11);\n"
     << "  }\n"
     << "  // Overlap V load + mask/bias_a prefetch (reusing K's dead registers).\n"
     << "  frag_bf16 v00, v10, v01, v11;\n"
     << "  if (k_full) {\n"
     << "    load_frag_vec(v00, Vp, k0, 0, ld, sc); load_frag_vec(v10, Vp, k0 + 16, 0, ld, sc);\n"
     << "    load_frag_vec(v01, Vp, k0, 16, ld, sc); load_frag_vec(v11, Vp, k0 + 16, 16, ld, sc);\n"
     << "  } else {\n"
     << "    load_frag_rows(v00, Vp, k0, 0, N, ld, sc); load_frag_rows(v10, Vp, k0 + 16, 0, N, ld, sc);\n"
     << "    load_frag_rows(v01, Vp, k0, 16, N, ld, sc); load_frag_rows(v11, Vp, k0 + 16, 16, N, ld, sc);\n"
     << "  }\n"
     << "  if (q_full && k_full) {\n"
     << "    const int c0b = k0 + sc.x, c1b = c0b + 16;\n"
     << "    bf16x4 bb00, bb10, bb01, bb11;\n"
     << "    float m0_l2[4], m1_l2[4];\n"
     << "    if (n_aligned4) {\n"
     << "      const bf16x4 m0v = *(const device bf16x4*)(mp + c0b);\n"
     << "      const bf16x4 m1v = *(const device bf16x4*)(mp + c1b);\n"
     << "      const bf16x4 ba00 = *(const device bf16x4*)(brow_a0 + c0b);\n"
     << "      const bf16x4 ba10 = *(const device bf16x4*)(brow_a1 + c0b);\n"
     << "      const bf16x4 ba01 = *(const device bf16x4*)(brow_a0 + c1b);\n"
     << "      const bf16x4 ba11 = *(const device bf16x4*)(brow_a1 + c1b);\n"
     << "      bb00 = *(const device bf16x4*)(brow_b0 + c0b);\n"
     << "      bb10 = *(const device bf16x4*)(brow_b1 + c0b);\n"
     << "      bb01 = *(const device bf16x4*)(brow_b0 + c1b);\n"
     << "      bb11 = *(const device bf16x4*)(brow_b1 + c1b);\n"
     << "      #pragma unroll\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        m0_l2[j] = float(m0v[j]) * kLog2E; m1_l2[j] = float(m1v[j]) * kLog2E;\n"
     << "        sa0[0 + j] = clamp(fma(sa0[0 + j], kLog2E, fma(float(ba00[j]), kLog2E, m0_l2[j])), kLoL2, kHiL2);\n"
     << "        sa0[4 + j] = clamp(fma(sa0[4 + j], kLog2E, fma(float(ba10[j]), kLog2E, m0_l2[j])), kLoL2, kHiL2);\n"
     << "        sa1[0 + j] = clamp(fma(sa1[0 + j], kLog2E, fma(float(ba01[j]), kLog2E, m1_l2[j])), kLoL2, kHiL2);\n"
     << "        sa1[4 + j] = clamp(fma(sa1[4 + j], kLog2E, fma(float(ba11[j]), kLog2E, m1_l2[j])), kLoL2, kHiL2);\n"
     << "      }\n"
     << "    } else {\n"
     << "      #pragma unroll\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        m0_l2[j] = float(mp[c0b + j]) * kLog2E; m1_l2[j] = float(mp[c1b + j]) * kLog2E;\n"
     << "        sa0[0 + j] = clamp(fma(sa0[0 + j], kLog2E, fma(float(brow_a0[c0b + j]), kLog2E, m0_l2[j])), kLoL2, kHiL2);\n"
     << "        sa0[4 + j] = clamp(fma(sa0[4 + j], kLog2E, fma(float(brow_a1[c0b + j]), kLog2E, m0_l2[j])), kLoL2, kHiL2);\n"
     << "        sa1[0 + j] = clamp(fma(sa1[0 + j], kLog2E, fma(float(brow_a0[c1b + j]), kLog2E, m1_l2[j])), kLoL2, kHiL2);\n"
     << "        sa1[4 + j] = clamp(fma(sa1[4 + j], kLog2E, fma(float(brow_a1[c1b + j]), kLog2E, m1_l2[j])), kLoL2, kHiL2);\n"
     << "      }\n"
     << "    }\n"
     << "    {\n"
     << "      float m_new[2] = {row_ma[0], row_ma[1]};\n"
     << "      row_max_reduce(sa0, sa1, m_new);\n"
     << "      frag_bf16 pba0, pba1;\n"
     << "      #pragma unroll\n"
     << "      for (short i = 0; i < 2; ++i) {\n"
     << "        float mi = m_new[i];\n"
     << "        float ai = isinf(row_ma[i]) ? 0.0f : fast::exp2(row_ma[i] - mi);\n"
     << "        row_ma[i] = mi; row_la[i] *= ai;\n"
     << "        float ls = 0.0f;\n"
     << "        #pragma unroll\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          ofa0[i * 4 + j] *= ai; ofa1[i * 4 + j] *= ai;\n"
     << "          float e0 = fast::exp2(sa0[i * 4 + j] - mi);\n"
     << "          float e1 = fast::exp2(sa1[i * 4 + j] - mi);\n"
     << "          ls += e0 + e1;\n"
     << "          pba0[i * 4 + j] = bf16(e0); pba1[i * 4 + j] = bf16(e1);\n"
     << "        }\n"
     << "        ls += simd_shuffle_xor(ls, ushort(1));\n"
     << "        ls += simd_shuffle_xor(ls, ushort(8));\n"
     << "        row_la[i] += ls;\n"
     << "      }\n"
     << "      nax_mma_16x32x16<false>(ofa0, ofa1, pba0, v00, v01);\n"
     << "      nax_mma_16x32x16<false>(ofa0, ofa1, pba1, v10, v11);\n"
     << "    }\n"
     << "    if (n_aligned4) {\n"
     << "      #pragma unroll\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        sb0[0 + j] = clamp(fma(sb0[0 + j], kLog2E, fma(float(bb00[j]), kLog2E, m0_l2[j])), kLoL2, kHiL2);\n"
     << "        sb0[4 + j] = clamp(fma(sb0[4 + j], kLog2E, fma(float(bb10[j]), kLog2E, m0_l2[j])), kLoL2, kHiL2);\n"
     << "        sb1[0 + j] = clamp(fma(sb1[0 + j], kLog2E, fma(float(bb01[j]), kLog2E, m1_l2[j])), kLoL2, kHiL2);\n"
     << "        sb1[4 + j] = clamp(fma(sb1[4 + j], kLog2E, fma(float(bb11[j]), kLog2E, m1_l2[j])), kLoL2, kHiL2);\n"
     << "      }\n"
     << "    } else {\n"
     << "      #pragma unroll\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        sb0[0 + j] = clamp(fma(sb0[0 + j], kLog2E, fma(float(brow_b0[c0b + j]), kLog2E, m0_l2[j])), kLoL2, kHiL2);\n"
     << "        sb0[4 + j] = clamp(fma(sb0[4 + j], kLog2E, fma(float(brow_b1[c0b + j]), kLog2E, m0_l2[j])), kLoL2, kHiL2);\n"
     << "        sb1[0 + j] = clamp(fma(sb1[0 + j], kLog2E, fma(float(brow_b0[c1b + j]), kLog2E, m1_l2[j])), kLoL2, kHiL2);\n"
     << "        sb1[4 + j] = clamp(fma(sb1[4 + j], kLog2E, fma(float(brow_b1[c1b + j]), kLog2E, m1_l2[j])), kLoL2, kHiL2);\n"
     << "      }\n"
     << "    }\n"
     << "    {\n"
     << "      float m_new[2] = {row_mb[0], row_mb[1]};\n"
     << "      row_max_reduce(sb0, sb1, m_new);\n"
     << "      frag_bf16 pbb0, pbb1;\n"
     << "      #pragma unroll\n"
     << "      for (short i = 0; i < 2; ++i) {\n"
     << "        float mi = m_new[i];\n"
     << "        float ai = isinf(row_mb[i]) ? 0.0f : fast::exp2(row_mb[i] - mi);\n"
     << "        row_mb[i] = mi; row_lb[i] *= ai;\n"
     << "        float ls = 0.0f;\n"
     << "        #pragma unroll\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          ofb0[i * 4 + j] *= ai; ofb1[i * 4 + j] *= ai;\n"
     << "          float e0 = fast::exp2(sb0[i * 4 + j] - mi);\n"
     << "          float e1 = fast::exp2(sb1[i * 4 + j] - mi);\n"
     << "          ls += e0 + e1;\n"
     << "          pbb0[i * 4 + j] = bf16(e0); pbb1[i * 4 + j] = bf16(e1);\n"
     << "        }\n"
     << "        ls += simd_shuffle_xor(ls, ushort(1));\n"
     << "        ls += simd_shuffle_xor(ls, ushort(8));\n"
     << "        row_lb[i] += ls;\n"
     << "      }\n"
     << "      nax_mma_16x32x16<false>(ofb0, ofb1, pbb0, v00, v01);\n"
     << "      nax_mma_16x32x16<false>(ofb0, ofb1, pbb1, v10, v11);\n"
     << "    }\n"
     << "  } else {\n"
     << "    #pragma unroll\n"
     << "    for (short j = 0; j < 4; ++j) {\n"
     << "      int c0 = k0 + sc.x + j, c1 = c0 + 16;\n"
     << "      float m0_l2 = (c0 < N) ? (float(mp[c0]) * kLog2E) : 0.0f;\n"
     << "      float m1_l2 = (c1 < N) ? (float(mp[c1]) * kLog2E) : 0.0f;\n"
     << "      sa0[0 + j] = (ra0ok && c0 < N) ? clamp(fma(sa0[0 + j], kLog2E, fma(float(brow_a0[c0]), kLog2E, m0_l2)), kLoL2, kHiL2) : -INFINITY;\n"
     << "      sa0[4 + j] = (ra1ok && c0 < N) ? clamp(fma(sa0[4 + j], kLog2E, fma(float(brow_a1[c0]), kLog2E, m0_l2)), kLoL2, kHiL2) : -INFINITY;\n"
     << "      sa1[0 + j] = (ra0ok && c1 < N) ? clamp(fma(sa1[0 + j], kLog2E, fma(float(brow_a0[c1]), kLog2E, m1_l2)), kLoL2, kHiL2) : -INFINITY;\n"
     << "      sa1[4 + j] = (ra1ok && c1 < N) ? clamp(fma(sa1[4 + j], kLog2E, fma(float(brow_a1[c1]), kLog2E, m1_l2)), kLoL2, kHiL2) : -INFINITY;\n"
     << "      sb0[0 + j] = (rb0ok && c0 < N) ? clamp(fma(sb0[0 + j], kLog2E, fma(float(brow_b0[c0]), kLog2E, m0_l2)), kLoL2, kHiL2) : -INFINITY;\n"
     << "      sb0[4 + j] = (rb1ok && c0 < N) ? clamp(fma(sb0[4 + j], kLog2E, fma(float(brow_b1[c0]), kLog2E, m0_l2)), kLoL2, kHiL2) : -INFINITY;\n"
     << "      sb1[0 + j] = (rb0ok && c1 < N) ? clamp(fma(sb1[0 + j], kLog2E, fma(float(brow_b0[c1]), kLog2E, m1_l2)), kLoL2, kHiL2) : -INFINITY;\n"
     << "      sb1[4 + j] = (rb1ok && c1 < N) ? clamp(fma(sb1[4 + j], kLog2E, fma(float(brow_b1[c1]), kLog2E, m1_l2)), kLoL2, kHiL2) : -INFINITY;\n"
     << "    }\n"
     << "    {\n"
     << "      float m_new[2] = {row_ma[0], row_ma[1]};\n"
     << "      row_max_reduce(sa0, sa1, m_new);\n"
     << "      frag_bf16 pba0, pba1;\n"
     << "      #pragma unroll\n"
     << "      for (short i = 0; i < 2; ++i) {\n"
     << "        float mi = m_new[i];\n"
     << "        float ai = (isinf(mi) || isinf(row_ma[i])) ? 0.0f : fast::exp2(row_ma[i] - mi);\n"
     << "        row_ma[i] = mi; row_la[i] *= ai;\n"
     << "        float ls = 0.0f;\n"
     << "        #pragma unroll\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          ofa0[i * 4 + j] *= ai; ofa1[i * 4 + j] *= ai;\n"
     << "          float e0 = (isinf(mi) || isinf(sa0[i * 4 + j])) ? 0.0f : fast::exp2(sa0[i * 4 + j] - mi);\n"
     << "          float e1 = (isinf(mi) || isinf(sa1[i * 4 + j])) ? 0.0f : fast::exp2(sa1[i * 4 + j] - mi);\n"
     << "          ls += e0 + e1;\n"
     << "          pba0[i * 4 + j] = bf16(e0); pba1[i * 4 + j] = bf16(e1);\n"
     << "        }\n"
     << "        ls += simd_shuffle_xor(ls, ushort(1));\n"
     << "        ls += simd_shuffle_xor(ls, ushort(8));\n"
     << "        row_la[i] += ls;\n"
     << "      }\n"
     << "      nax_mma_16x32x16<false>(ofa0, ofa1, pba0, v00, v01);\n"
     << "      nax_mma_16x32x16<false>(ofa0, ofa1, pba1, v10, v11);\n"
     << "    }\n"
     << "    if (has_q1) {\n"
     << "      float m_new[2] = {row_mb[0], row_mb[1]};\n"
     << "      row_max_reduce(sb0, sb1, m_new);\n"
     << "      frag_bf16 pbb0, pbb1;\n"
     << "      #pragma unroll\n"
     << "      for (short i = 0; i < 2; ++i) {\n"
     << "        float mi = m_new[i];\n"
     << "        float ai = (isinf(mi) || isinf(row_mb[i])) ? 0.0f : fast::exp2(row_mb[i] - mi);\n"
     << "        row_mb[i] = mi; row_lb[i] *= ai;\n"
     << "        float ls = 0.0f;\n"
     << "        #pragma unroll\n"
     << "        for (short j = 0; j < 4; ++j) {\n"
     << "          ofb0[i * 4 + j] *= ai; ofb1[i * 4 + j] *= ai;\n"
     << "          float e0 = (isinf(mi) || isinf(sb0[i * 4 + j])) ? 0.0f : fast::exp2(sb0[i * 4 + j] - mi);\n"
     << "          float e1 = (isinf(mi) || isinf(sb1[i * 4 + j])) ? 0.0f : fast::exp2(sb1[i * 4 + j] - mi);\n"
     << "          ls += e0 + e1;\n"
     << "          pbb0[i * 4 + j] = bf16(e0); pbb1[i * 4 + j] = bf16(e1);\n"
     << "        }\n"
     << "        ls += simd_shuffle_xor(ls, ushort(1));\n"
     << "        ls += simd_shuffle_xor(ls, ushort(8));\n"
     << "        row_lb[i] += ls;\n"
     << "      }\n"
     << "      nax_mma_16x32x16<false>(ofb0, ofb1, pbb0, v00, v01);\n"
     << "      nax_mma_16x32x16<false>(ofb0, ofb1, pbb1, v10, v11);\n"
     << "    }\n"
     << "  }\n"
     << "}\n";
  if (qkvg) {
    ss << "const bf16x4 gb0 = *(const device bf16x4*)(gbp + sc.x);\n"
       << "const bf16x4 gb1 = *(const device bf16x4*)(gbp + 16 + sc.x);\n"
       << "frag_bf16 gtfa0, gtfa1;\n"
       << "if (q_full) {\n"
       << "  load_frag_vec(gtfa0, Gatep, q0, 0, ld, sc); load_frag_vec(gtfa1, Gatep, q0, 16, ld, sc);\n"
       << "} else {\n"
       << "  load_frag_rows(gtfa0, Gatep, q0, 0, N, ld, sc); load_frag_rows(gtfa1, Gatep, q0, 16, N, ld, sc);\n"
       << "}\n"
       << "#pragma unroll\n"
       << "for (short i = 0; i < 2; ++i) {\n"
       << "  float inv = (row_la[i] > 0.0f) ? (1.0f / row_la[i]) : 0.0f;\n"
       << "  #pragma unroll\n"
       << "  for (short j = 0; j < 4; ++j) {\n"
       << "    ofa0[i * 4 + j] = (ofa0[i * 4 + j] * inv) * fast_sigmoid(float(gtfa0[i * 4 + j]) + float(gb0[j]));\n"
       << "    ofa1[i * 4 + j] = (ofa1[i * 4 + j] * inv) * fast_sigmoid(float(gtfa1[i * 4 + j]) + float(gb1[j]));\n"
       << "  }\n"
       << "  int r = q0 + sc.y + i * 8;\n"
       << "  if (sc.x == 0 && r < N) { Lp[2 * r] = (row_la[i] > 0.0f) ? from_lm_l2(row_ma[i]) : -INFINITY; Lp[2 * r + 1] = inv; }\n"
       << "}\n"
       << "store_frag_rows(ofa0, Yp, q0, 0, N, hd, sc);\n"
       << "store_frag_rows(ofa1, Yp, q0, 16, N, hd, sc);\n"
       << "if (has_q1) {\n"
       << "  frag_bf16 gtfb0, gtfb1;\n"
       << "  if (q_full) {\n"
       << "    load_frag_vec(gtfb0, Gatep, q1, 0, ld, sc); load_frag_vec(gtfb1, Gatep, q1, 16, ld, sc);\n"
       << "  } else {\n"
       << "    load_frag_rows(gtfb0, Gatep, q1, 0, N, ld, sc); load_frag_rows(gtfb1, Gatep, q1, 16, N, ld, sc);\n"
       << "  }\n"
       << "  #pragma unroll\n"
       << "  for (short i = 0; i < 2; ++i) {\n"
       << "    float inv = (row_lb[i] > 0.0f) ? (1.0f / row_lb[i]) : 0.0f;\n"
       << "    #pragma unroll\n"
       << "    for (short j = 0; j < 4; ++j) {\n"
       << "      ofb0[i * 4 + j] = (ofb0[i * 4 + j] * inv) * fast_sigmoid(float(gtfb0[i * 4 + j]) + float(gb0[j]));\n"
       << "      ofb1[i * 4 + j] = (ofb1[i * 4 + j] * inv) * fast_sigmoid(float(gtfb1[i * 4 + j]) + float(gb1[j]));\n"
       << "    }\n"
       << "    int r = q1 + sc.y + i * 8;\n"
       << "    if (sc.x == 0 && r < N) { Lp[2 * r] = (row_lb[i] > 0.0f) ? from_lm_l2(row_mb[i]) : -INFINITY; Lp[2 * r + 1] = inv; }\n"
       << "  }\n"
       << "  store_frag_rows(ofb0, Yp, q1, 0, N, hd, sc);\n"
       << "  store_frag_rows(ofb1, Yp, q1, 16, N, hd, sc);\n"
       << "}\n";
  } else {
    ss << "#pragma unroll\n"
       << "for (short i = 0; i < 2; ++i) {\n"
       << "  float inv = (row_la[i] > 0.0f) ? (1.0f / row_la[i]) : 0.0f;\n"
       << "  #pragma unroll\n"
       << "  for (short j = 0; j < 4; ++j) { ofa0[i * 4 + j] *= inv; ofa1[i * 4 + j] *= inv; }\n"
       << "  int r = q0 + sc.y + i * 8;\n"
       << "  if (sc.x == 0 && r < N) { Lp[2 * r] = (row_la[i] > 0.0f) ? from_lm_l2(row_ma[i]) : -INFINITY; Lp[2 * r + 1] = inv; }\n"
       << "}\n"
       << "store_frag_rows(ofa0, Yp, q0, 0, N, hd, sc);\n"
       << "store_frag_rows(ofa1, Yp, q0, 16, N, hd, sc);\n"
       << "if (has_q1) {\n"
       << "  #pragma unroll\n"
       << "  for (short i = 0; i < 2; ++i) {\n"
       << "    float inv = (row_lb[i] > 0.0f) ? (1.0f / row_lb[i]) : 0.0f;\n"
       << "    #pragma unroll\n"
       << "    for (short j = 0; j < 4; ++j) { ofb0[i * 4 + j] *= inv; ofb1[i * 4 + j] *= inv; }\n"
       << "    int r = q1 + sc.y + i * 8;\n"
       << "    if (sc.x == 0 && r < N) { Lp[2 * r] = (row_lb[i] > 0.0f) ? from_lm_l2(row_mb[i]) : -INFINITY; Lp[2 * r + 1] = inv; }\n"
       << "  }\n"
       << "  store_frag_rows(ofb0, Yp, q1, 0, N, hd, sc);\n"
       << "  store_frag_rows(ofb1, Yp, q1, 16, N, hd, sc);\n"
       << "}\n";
  }
  return ss.str();
}

// Backward dq_on2 V5 fast16 (D=32, FP32 dBslab, bg_warps in {4, 8}):
// mode::multiply on first K-half, log2-domain softmax (lm_l2 hoisted outside k0 loop),
// bf16x4 bias/mask kept packed (saving 12 regs vs float[4] arrays), optional fused drow prologue.
std::string MakeBwdDqV5Fast16Body(bool qkvg, int bg_warps, bool batched,
                                  bool direct_pack4, bool fuse_drow,
                                  bool emit_smem_decl, bool interleave_t) {
  const bool use_vec4 = (bg_warps == 4);
  const char* db_vec_f = use_vec4 ? "float4" : "float2";
  const int db_vec_n = use_vec4 ? 4 : 2;
  const int smem_vec4s = (bg_warps * 512) / 4;
  std::ostringstream ss;
  if (batched) {
    if (qkvg) {
      ss << "const int T = QKVG_shape[0], B = QKVG_shape[1], N = QKVG_shape[2], H = QKVG_shape[4];\n"
         << "const int hd = H * 32; const int ld = 4 * hd;\n";
    } else {
      ss << "const int T = Q_shape[0], B = Q_shape[1], N = Q_shape[2], H = Q_shape[3];\n"
         << "const int hd = H * 32; const int ld = hd;\n";
    }
    ss << "(void)T;\n";
  } else {
    if (qkvg) {
      ss << "const int B = QKVG_shape[0], N = QKVG_shape[1], H = QKVG_shape[3];\n"
         << "const int hd = H * 32; const int ld = 4 * hd;\n";
    } else {
      ss << "const int B = Q_shape[0], N = Q_shape[1], H = Q_shape[2];\n"
         << "const int hd = H * 32; const int ld = hd;\n";
    }
  }
  ss << "const int q0 = int(threadgroup_position_in_grid.x) * 16;\n"
     << "const int h = int(threadgroup_position_in_grid.y);\n";
  if (!interleave_t) {
    ss << "const int z_id = int(threadgroup_position_in_grid.z);\n";
  }
  ss << "const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;\n"
     << "const uint tid = uint(sg) * 32u + uint(lane);\n"
     << "const short2 sc = nax_coord(lane);\n"
     << "const long nbg = (long(B) + " << (bg_warps - 1) << ") / " << bg_warps << ";\n"
     << "const long S = long(SLABS);\n";
  if (batched) {
    if (interleave_t) {
      ss << "const int t = t_grp;\n"
         << "const int slab = z_in_t;\n";
    } else {
      ss << "const int t = z_id / int(S);\n"
         << "const int slab = z_id - t * int(S);\n";
    }
    ss << "const long bt = (bias_shape[0] == 1) ? 0 : long(t);\n"
       << "const auto bp = bias + (bt * long(H) + long(h)) * long(N) * long(N);\n"
       << "device float* dBp = dBslab + ((long(t) * S + long(slab)) * long(H) + long(h)) * long(N) * long(N);\n";
  } else {
    ss << "const int slab = z_id;\n"
       << "const auto bp = bias + long(h) * long(N) * long(N);\n"
       << "device float* dBp = dBslab + (long(slab) * long(H) + long(h)) * long(N) * long(N);\n";
  }
  ss << "const int bg_begin = int((long(slab) * nbg) / S);\n"
     << "const int bg_end = int(((long(slab) + 1) * nbg) / S);\n"
     << "const bool q_full = (q0 + 16 <= N);\n"
     << "const bool n_aligned4 = ((N & 3) == 0);\n"
     << "const bool db_align_ok = " << (use_vec4 ? "n_aligned4" : "((N & 1) == 0)") << ";\n"
     << "const int r0 = q0 + sc.y, r1 = r0 + 8;\n"
     << "const bool r0_in = (r0 < N), r1_in = (r1 < N);\n"
     << "const auto brow0 = bp + long(r0_in ? r0 : 0) * long(N);\n"
     << "const auto brow1 = bp + long(r1_in ? r1 : 0) * long(N);\n"
     << "const int smem_base4 = int(sg) * 128;\n"
     << "const int db_row_l = " << (use_vec4 ? "int(tid >> 3)" : "int(tid >> 4)") << ";\n"
     << "const int db_col_l = " << (use_vec4 ? "int(tid & 7u) * 4" : "int(tid & 15u) * 2") << ";\n"
     << "const int db_gr = q0 + db_row_l;\n"
     << "const bool db_gr_ok = (db_gr < N);\n";
  if (emit_smem_decl) {
    ss << "threadgroup float4 ds_smem4[" << smem_vec4s << "];\n";
  }
  ss << "for (int bg = bg_begin; bg < bg_end; ++bg) {\n"
     << "  const bool first_bg = (bg == bg_begin);\n"
     << "  const int b = bg * " << bg_warps << " + int(sg);\n"
     << "  const bool b_ok = (b < B);\n"
     << "  const int b_clamped = b_ok ? b : 0;\n"
     << (batched ? "  const long tb = long(t) * long(B) + long(b_clamped);\n" : "  const long tb = long(b_clamped);\n")
     << "  const long bh_hd = tb * long(N) * long(hd) + long(h) * 32;\n"
     << "  const long bhn_off = (tb * H + long(h)) * long(N);\n";
  if (qkvg) {
    ss << "  const long base_b = tb * long(N) * long(ld) + long(h) * 32;\n"
       << "  const device bf16* Qp = QKVG + base_b;\n"
       << "  const device bf16* Kp = QKVG + base_b + hd;\n"
       << "  const device bf16* Vp = QKVG + base_b + 2 * hd;\n";
    if (fuse_drow) {
      ss << "  const device bf16* Gatep = QKVG + base_b + 3 * hd;\n"
         << "  const device bf16* Yp = Y_gated + bh_hd;\n"
         << "  const device bf16* Gp = G_out + bh_hd;\n"
         << "  device bf16* G_attnp = G_attn + bh_hd;\n"
         << "  device bf16* dGatep = dGate + bh_hd;\n";
      if (batched) {
        ss << "  const long gt = (gb_shape[0] == 1) ? 0 : long(t);\n"
           << "  const device bf16* gbp = gb + (gt * long(H) + long(h)) * 32;\n";
      } else {
        ss << "  const device bf16* gbp = gb + long(h) * 32;\n";
      }
    } else {
      ss << "  const device bf16* Gp = G + bh_hd;\n";
    }
  } else {
    ss << "  const device bf16* Qp = Q + bh_hd;\n"
       << "  const device bf16* Kp = K + bh_hd;\n"
       << "  const device bf16* Vp = V + bh_hd;\n"
       << "  const device bf16* Gp = G + bh_hd;\n";
    if (fuse_drow) {
      ss << "  const device bf16* Yp = Y + bh_hd;\n";
    }
  }
  if (direct_pack4) {
    ss << "  device bf16* dQp = dQKVG + base_b;\n"
       << "  device bf16* dGp = dQKVG + base_b + 3 * hd;\n"
       << "  const device bf16* dGatep = dGate + bh_hd;\n";
  } else {
    ss << "  device bf16* dQp = dQ + bh_hd;\n";
  }
  ss << "  const auto Lp = L + bhn_off * 2;\n"
     << "  " << (fuse_drow ? "device float* Dp = D + bhn_off;\n" : "const auto Dp = D + bhn_off;\n");
  if (batched) {
    ss << "  const long mt = (mask_shape[0] == 1) ? 0 : long(t);\n"
       << "  const long mb = (mask_shape[1] == 1) ? 0 : long(b_clamped);\n"
       << "  const auto mp = mask + (mt * long(mask_shape[1]) + mb) * long(N);\n";
  } else {
    ss << "  const long mb = (mask_shape[0] == 1) ? 0 : long(b_clamped);\n"
       << "  const auto mp = mask + mb * long(N);\n";
  }
  ss << "  frag_bf16 qf0, gf0, qf1, gf1;\n"
     << "  const bool r0ok = b_ok && r0_in, r1ok = b_ok && r1_in;\n"
     << "  float d_row[2] = {0.0f, 0.0f};\n"
     << "  if (b_ok) {\n"
     << "    if (q_full) {\n"
     << "      load_frag_vec(qf0, Qp, q0, 0, ld, sc); load_frag_vec(gf0, Gp, q0, 0, hd, sc);\n"
     << "      load_frag_vec(qf1, Qp, q0, 16, ld, sc); load_frag_vec(gf1, Gp, q0, 16, hd, sc);\n"
     << "    } else {\n"
     << "      load_frag_rows(qf0, Qp, q0, 0, N, ld, sc); load_frag_rows(gf0, Gp, q0, 0, N, hd, sc);\n"
     << "      load_frag_rows(qf1, Qp, q0, 16, N, ld, sc); load_frag_rows(gf1, Gp, q0, 16, N, hd, sc);\n"
     << "    }\n";
  if (fuse_drow) {
    EmitFusedDrowPrologueFast16(ss, qkvg);
  } else {
    ss << "    d_row[0] = r0ok ? Dp[r0] : 0.0f; d_row[1] = r1ok ? Dp[r1] : 0.0f;\n";
  }
  ss << "  }\n"
     << "  float lm_l2[2] = {r0ok ? to_lm_l2(Lp[2 * r0]) : kLoL2, r1ok ? to_lm_l2(Lp[2 * r1]) : kLoL2};\n"
     << "  float li_row[2] = {r0ok ? Lp[2 * r0 + 1] : 0.0f, r1ok ? Lp[2 * r1 + 1] : 0.0f};\n"
     << "  frag_f32 dqf0 = frag_f32(0.0f), dqf1 = frag_f32(0.0f);\n"
     << "  for (int k0 = 0; k0 < N; k0 += 32) {\n"
     << "    const bool k_full = (k0 + 32 <= N);\n"
     << "    const int db_gc = k0 + db_col_l;\n"
     << "    const bool db_vec_ok = db_align_ok && k_full && db_gr_ok;\n"
     << "    const long db_off = long(db_gr) * long(N) + db_gc;\n"
     << "    " << db_vec_f << " db_prev = " << db_vec_f << "(0.0f);\n"
     << "    if (!first_bg && db_vec_ok) {\n"
     << "      db_prev = *(const device " << db_vec_f << "*)(dBp + db_off);\n"
     << "    }\n"
     << "    if (b_ok) {\n"
     << "      frag_bf16 k00, k10, v00, v10, k01, k11, v01, v11;\n"
     << "      if (k_full) {\n"
     << "        load_frag_vec(k00, Kp, k0, 0, ld, sc); load_frag_vec(k10, Kp, k0 + 16, 0, ld, sc);\n"
     << "        load_frag_vec(k01, Kp, k0, 16, ld, sc); load_frag_vec(k11, Kp, k0 + 16, 16, ld, sc);\n"
     << "      } else {\n"
     << "        load_frag_rows(k00, Kp, k0, 0, N, ld, sc); load_frag_rows(k10, Kp, k0 + 16, 0, N, ld, sc);\n"
     << "        load_frag_rows(k01, Kp, k0, 16, N, ld, sc); load_frag_rows(k11, Kp, k0 + 16, 16, N, ld, sc);\n"
     << "      }\n"
     << "      frag_f32 s0, s1;\n"
     << "      nax_mma_16x32x16_mul<true>(s0, s1, qf0, k00, k10);\n"
     << "      nax_mma_16x32x16<true>(s0, s1, qf1, k01, k11);\n"
     << "      if (k_full) {\n"
     << "        load_frag_vec(v00, Vp, k0, 0, ld, sc); load_frag_vec(v10, Vp, k0 + 16, 0, ld, sc);\n"
     << "        load_frag_vec(v01, Vp, k0, 16, ld, sc); load_frag_vec(v11, Vp, k0 + 16, 16, ld, sc);\n"
     << "      } else {\n"
     << "        load_frag_rows(v00, Vp, k0, 0, N, ld, sc); load_frag_rows(v10, Vp, k0 + 16, 0, N, ld, sc);\n"
     << "        load_frag_rows(v01, Vp, k0, 16, N, ld, sc); load_frag_rows(v11, Vp, k0 + 16, 16, N, ld, sc);\n"
     << "      }\n"
     << "      bf16x4 m0v, m1v, b00, b10, b01, b11;\n"
     << "      const int c0b = k0 + sc.x, c1b = c0b + 16;\n"
     << "      if (q_full && k_full && n_aligned4) {\n"
     << "        m0v = *(const device bf16x4*)(mp + c0b);\n"
     << "        m1v = *(const device bf16x4*)(mp + c1b);\n"
     << "        b00 = *(const device bf16x4*)(brow0 + c0b);\n"
     << "        b10 = *(const device bf16x4*)(brow1 + c0b);\n"
     << "        b01 = *(const device bf16x4*)(brow0 + c1b);\n"
     << "        b11 = *(const device bf16x4*)(brow1 + c1b);\n"
     << "      }\n"
     << "      frag_f32 dp0, dp1;\n"
     << "      nax_mma_16x32x16_mul<true>(dp0, dp1, gf0, v00, v10);\n"
     << "      nax_mma_16x32x16<true>(dp0, dp1, gf1, v01, v11);\n"
     << "      frag_bf16 ds0, ds1;\n"
     << "      if (q_full && k_full) {\n"
     << "        float m0_l2[4], m1_l2[4];\n"
     << "        if (n_aligned4) {\n"
     << "          #pragma unroll\n"
     << "          for (short j = 0; j < 4; ++j) { m0_l2[j] = float(m0v[j]) * kLog2E; m1_l2[j] = float(m1v[j]) * kLog2E; }\n"
     << "        } else {\n"
     << "          #pragma unroll\n"
     << "          for (short j = 0; j < 4; ++j) {\n"
     << "            m0_l2[j] = float(mp[c0b + j]) * kLog2E; m1_l2[j] = float(mp[c1b + j]) * kLog2E;\n"
     << "            b00[j] = brow0[c0b + j]; b10[j] = brow1[c0b + j];\n"
     << "            b01[j] = brow0[c1b + j]; b11[j] = brow1[c1b + j];\n"
     << "          }\n"
     << "        }\n"
     << "        #pragma unroll\n"
     << "        for (short i = 0; i < 2; ++i) {\n"
     << "          float lm = lm_l2[i], li = li_row[i], di = d_row[i];\n"
     << "          int sr_off4 = smem_base4 + (sc.y + i * 8) * 8 + (sc.x >> 2);\n"
     << "          float4 fsv0 = float4(0.0f), fsv1 = float4(0.0f);\n"
     << "          if (li > 0.0f) {\n"
     << "            #pragma unroll\n"
     << "            for (short j = 0; j < 4; ++j) {\n"
     << "              float bv0 = float((i == 0) ? b00[j] : b10[j]);\n"
     << "              float bv1 = float((i == 0) ? b01[j] : b11[j]);\n"
     << "              float z0 = fma(s0[i * 4 + j], kLog2E, fma(bv0, kLog2E, m0_l2[j]));\n"
     << "              float c0 = clamp(z0, kLoL2, kHiL2);\n"
     << "              float cd0 = (z0 > kLoL2 && z0 < kHiL2) ? 1.0f : ((z0 == kLoL2 || z0 == kHiL2) ? 0.5f : 0.0f);\n"
     << "              fsv0[j] = (fast::exp2(c0 - lm) * li) * (dp0[i * 4 + j] - di) * cd0;\n"
     << "              float z1 = fma(s1[i * 4 + j], kLog2E, fma(bv1, kLog2E, m1_l2[j]));\n"
     << "              float c1 = clamp(z1, kLoL2, kHiL2);\n"
     << "              float cd1 = (z1 > kLoL2 && z1 < kHiL2) ? 1.0f : ((z1 == kLoL2 || z1 == kHiL2) ? 0.5f : 0.0f);\n"
     << "              fsv1[j] = (fast::exp2(c1 - lm) * li) * (dp1[i * 4 + j] - di) * cd1;\n"
     << "              ds0[i * 4 + j] = bf16(fsv0[j]); ds1[i * 4 + j] = bf16(fsv1[j]);\n"
     << "            }\n"
     << "          } else {\n"
     << "            #pragma unroll\n"
     << "            for (short j = 0; j < 4; ++j) { ds0[i * 4 + j] = bf16(0.0f); ds1[i * 4 + j] = bf16(0.0f); }\n"
     << "          }\n"
     << "          ds_smem4[sr_off4] = fsv0;\n"
     << "          ds_smem4[sr_off4 + 4] = fsv1;\n"
     << "        }\n"
     << "      } else {\n"
     << "        #pragma unroll\n"
     << "        for (short i = 0; i < 2; ++i) {\n"
     << "          bool rok = (i == 0) ? r0ok : r1ok; float lm = lm_l2[i], li = li_row[i], di = d_row[i];\n"
     << "          const auto brow = (i == 0) ? brow0 : brow1;\n"
     << "          int sr_off4 = smem_base4 + (sc.y + i * 8) * 8 + (sc.x >> 2);\n"
     << "          float4 fsv0 = float4(0.0f), fsv1 = float4(0.0f);\n"
     << "          #pragma unroll\n"
     << "          for (short j = 0; j < 4; ++j) {\n"
     << "            int c0 = k0 + sc.x + j, c1 = c0 + 16; float dsv0 = 0.0f, dsv1 = 0.0f;\n"
     << "            if (rok && c0 < N && li > 0.0f) {\n"
     << "              float z = fma(s0[i * 4 + j], kLog2E, fma(float(brow[c0]), kLog2E, float(mp[c0]) * kLog2E));\n"
     << "              float c = clamp(z, kLoL2, kHiL2);\n"
     << "              float cd = (z > kLoL2 && z < kHiL2) ? 1.0f : ((z == kLoL2 || z == kHiL2) ? 0.5f : 0.0f);\n"
     << "              dsv0 = (fast::exp2(c - lm) * li) * (dp0[i * 4 + j] - di) * cd;\n"
     << "            }\n"
     << "            if (rok && c1 < N && li > 0.0f) {\n"
     << "              float z = fma(s1[i * 4 + j], kLog2E, fma(float(brow[c1]), kLog2E, float(mp[c1]) * kLog2E));\n"
     << "              float c = clamp(z, kLoL2, kHiL2);\n"
     << "              float cd = (z > kLoL2 && z < kHiL2) ? 1.0f : ((z == kLoL2 || z == kHiL2) ? 0.5f : 0.0f);\n"
     << "              dsv1 = (fast::exp2(c - lm) * li) * (dp1[i * 4 + j] - di) * cd;\n"
     << "            }\n"
     << "            ds0[i * 4 + j] = bf16(dsv0); ds1[i * 4 + j] = bf16(dsv1);\n"
     << "            fsv0[j] = dsv0; fsv1[j] = dsv1;\n"
     << "          }\n"
     << "          ds_smem4[sr_off4] = fsv0;\n"
     << "          ds_smem4[sr_off4 + 4] = fsv1;\n"
     << "        }\n"
     << "      }\n"
     << "      nax_mma_16x32x16<false>(dqf0, dqf1, ds0, k00, k01);\n"
     << "      nax_mma_16x32x16<false>(dqf0, dqf1, ds1, k10, k11);\n"
     << "    } else {\n"
     << "      #pragma unroll\n"
     << "      for (short i = 0; i < 2; ++i) {\n"
     << "        int sr_off4 = smem_base4 + (sc.y + i * 8) * 8 + (sc.x >> 2);\n"
     << "        ds_smem4[sr_off4] = float4(0.0f);\n"
     << "        ds_smem4[sr_off4 + 4] = float4(0.0f);\n"
     << "      }\n"
     << "    }\n"
     << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
  if (use_vec4) {
    ss << "    const int d4 = int(tid);\n"
       << "    float4 sum = (ds_smem4[d4] + ds_smem4[d4 + 128]) + (ds_smem4[d4 + 256] + ds_smem4[d4 + 384]);\n";
  } else {
    ss << "    const threadgroup float2* ds_p = (const threadgroup float2*)(ds_smem4) + int(tid);\n"
       << "    float2 s01 = ds_p[0] + ds_p[256];\n"
       << "    float2 s23 = ds_p[512] + ds_p[768];\n"
       << "    float2 s45 = ds_p[1024] + ds_p[1280];\n"
       << "    float2 s67 = ds_p[1536] + ds_p[1792];\n"
       << "    float2 sum = (s01 + s23) + (s45 + s67);\n";
  }
  ss << "    if (db_vec_ok) {\n"
     << "      *(device " << db_vec_f << "*)(dBp + db_off) = first_bg ? sum : (db_prev + sum);\n"
     << "    } else if (db_gr_ok) {\n"
     << "      for (short j = 0; j < " << db_vec_n << "; ++j) {\n"
     << "        int gc = db_gc + j;\n"
     << "        if (gc < N) {\n"
     << "          const long off = long(db_gr) * long(N) + gc;\n"
     << "          if (first_bg) dBp[off] = sum[j]; else dBp[off] += sum[j];\n"
     << "        }\n"
     << "      }\n"
     << "    }\n"
     << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "  }\n"
     << "  if (b_ok) {\n"
     << "    store_frag_rows(dqf0, dQp, q0, 0, N, " << (direct_pack4 ? "ld" : "hd") << ", sc);\n"
     << "    store_frag_rows(dqf1, dQp, q0, 16, N, " << (direct_pack4 ? "ld" : "hd") << ", sc);\n";
  if (direct_pack4) {
    ss << "    copy_tile_bf16_rows(dGatep, dGp, q0, 0, N, hd, ld, sc);\n"
       << "    copy_tile_bf16_rows(dGatep, dGp, q0, 16, N, hd, ld, sc);\n";
  }
  ss << "  }\n"
     << "}\n";
  return ss.str();
}

// Backward dkv V5 fast16 (D=32):
// mode::multiply on first K-half, log2-domain softmax (mk_l2 hoisted outside q0 loop),
// bf16x4 biasT prefetch kept packed (saves 8 regs), double-buffered TG-staged L/D
// in standalone mode (1 barrier/tile, k_active safe), float4 L loads in direct_pack4.
std::string MakeBwdDkvV5Fast16Body(bool qkvg, bool batched, bool direct_pack4,
                                   int dkv_warps, bool interleave_t) {
  std::ostringstream ss;
  if (batched) {
    if (qkvg) {
      ss << "const int " << ((direct_pack4 && !interleave_t) ? "T = QKVG_shape[0], " : "")
         << "B = QKVG_shape[1], N = QKVG_shape[2], H = QKVG_shape[4];\n"
         << "const int hd = H * 32; const int ld = 4 * hd;\n";
    } else {
      ss << "const int B = Q_shape[1], N = Q_shape[2], H = Q_shape[3];\n"
         << "const int hd = H * 32; const int ld = hd;\n";
    }
  } else {
    if (qkvg) {
      ss << "const int B = QKVG_shape[0], N = QKVG_shape[1], H = QKVG_shape[3];\n"
         << "const int hd = H * 32; const int ld = 4 * hd;\n";
    } else {
      ss << "const int B = Q_shape[0], N = Q_shape[1], H = Q_shape[2];\n"
         << "const int hd = H * 32; const int ld = hd;\n";
    }
  }
  ss << "const int h = int(threadgroup_position_in_grid.y);\n"
     << "const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;\n";
  if (direct_pack4) {
    ss << "const int nq16 = (N + 15) / 16;\n";
    if (batched && interleave_t) {
      ss << "const int dkv_z = z_in_t - gz_dq_t;\n"
         << "const int dkv_warp = (dkv_z * nq16 + int(threadgroup_position_in_grid.x)) * " << dkv_warps << " + int(sg);\n"
         << "if (dkv_warp >= B * nq16) return;\n"
         << "const int b = dkv_warp / nq16;\n"
         << "const int k0 = (dkv_warp - b * nq16) * 16;\n"
         << "const int t = t_grp;\n"
         << "const int tb = t * B + b;\n"
         << "const bool k_active = true;\n";
    } else {
      ss << "const int dkv_z = int(threadgroup_position_in_grid.z) - gz_dq;\n"
         << "const int dkv_warp = (dkv_z * nq16 + int(threadgroup_position_in_grid.x)) * " << dkv_warps << " + int(sg);\n"
         << "const int tb_total = " << (batched ? "(T * B)" : "B") << ";\n"
         << "if (dkv_warp >= tb_total * nq16) return;\n"
         << "const int tb = dkv_warp / nq16;\n"
         << "const int k0 = (dkv_warp - tb * nq16) * 16;\n"
         << "const bool k_active = true;\n";
      if (batched) {
        ss << "const int t = tb / B;\n"
           << "const int b = tb - t * B;\n";
      } else {
        ss << "const int b = tb;\n";
      }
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
    ss << "const uint tid = uint(sg) * 32u + uint(lane);\n"
       << "const int k_block = int(threadgroup_position_in_grid.x);\n"
       << "const int k0 = (k_block * " << dkv_warps << " + int(sg)) * 16;\n"
       << "const bool k_active = (k0 < N);\n";
  }
  ss << "const short2 sc = nax_coord(lane);\n"
     << "const long bh_hd = long(tb) * long(N) * long(hd) + long(h) * 32;\n"
     << "const long bhn_off = (long(tb) * H + long(h)) * long(N);\n";
  if (qkvg) {
    ss << "const long base_b = long(tb) * long(N) * long(ld) + long(h) * 32;\n"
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
  ss << "frag_bf16 kf0, vf0, kf1, vf1;\n"
     << "const bool k_full = k_active && (k0 + 16 <= N);\n"
     << "if (k_active) {\n"
     << "  if (k_full) {\n"
     << "    load_frag_vec(kf0, Kp, k0, 0, ld, sc); load_frag_vec(vf0, Vp, k0, 0, ld, sc);\n"
     << "    load_frag_vec(kf1, Kp, k0, 16, ld, sc); load_frag_vec(vf1, Vp, k0, 16, ld, sc);\n"
     << "  } else {\n"
     << "    load_frag_rows(kf0, Kp, k0, 0, N, ld, sc); load_frag_rows(vf0, Vp, k0, 0, N, ld, sc);\n"
     << "    load_frag_rows(kf1, Kp, k0, 16, N, ld, sc); load_frag_rows(vf1, Vp, k0, 16, N, ld, sc);\n"
     << "  }\n"
     << "}\n"
     << "const int kr0 = k0 + sc.y, kr1 = kr0 + 8;\n"
     << "const bool kr0ok = k_active && (kr0 < N), kr1ok = k_active && (kr1 < N);\n"
     << "const float mk_l2[2] = {(kr0ok ? float(mp[kr0]) : -1.0e9f) * kLog2E, (kr1ok ? float(mp[kr1]) : -1.0e9f) * kLog2E};\n"
     << "const auto btrow0 = btp + long(kr0ok ? kr0 : 0) * long(N);\n"
     << "const auto btrow1 = btp + long(kr1ok ? kr1 : 0) * long(N);\n"
     << "frag_f32 dkf0 = frag_f32(0.0f), dvf0 = frag_f32(0.0f), dkf1 = frag_f32(0.0f), dvf1 = frag_f32(0.0f);\n"
     << "const bool n_aligned4 = ((N & 3) == 0);\n";
  if (!direct_pack4) {
    ss << "threadgroup float L_lm_s[2][32];\n"
       << "threadgroup float L_li_s[2][32];\n"
       << "threadgroup float D_s[2][32];\n"
       << "int ld_buf = 0;\n"
       << "if (tid < 32u) {\n"
       << "  int cq = int(tid);\n"
       << "  if (cq < N) { float2 lv = *(const device float2*)(Lp + 2 * cq); L_lm_s[0][tid] = to_lm_l2(lv.x); L_li_s[0][tid] = lv.y; D_s[0][tid] = Dp[cq]; }\n"
       << "  else { L_lm_s[0][tid] = kLoL2; L_li_s[0][tid] = 0.0f; D_s[0][tid] = 0.0f; }\n"
       << "}\n"
       << "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
  }
  ss << "for (int q0 = 0; q0 < N; q0 += 32) {\n";
  if (!direct_pack4) {
    ss << "  const int q_next = q0 + 32;\n"
       << "  if (q_next < N && tid < 32u) {\n"
       << "    int cq = q_next + int(tid);\n"
       << "    if (cq < N) { float2 lv = *(const device float2*)(Lp + 2 * cq); L_lm_s[ld_buf ^ 1][tid] = to_lm_l2(lv.x); L_li_s[ld_buf ^ 1][tid] = lv.y; D_s[ld_buf ^ 1][tid] = Dp[cq]; }\n"
       << "    else { L_lm_s[ld_buf ^ 1][tid] = kLoL2; L_li_s[ld_buf ^ 1][tid] = 0.0f; D_s[ld_buf ^ 1][tid] = 0.0f; }\n"
       << "  }\n"
       << "  if (k_active) {\n";
  }
  ss << "  const bool q_full = (q0 + 32 <= N);\n"
     << "  frag_bf16 q00, q10, g00, g10, q01, q11, g01, g11;\n"
     << "  if (q_full) {\n"
     << "    load_frag_vec(q00, Qp, q0, 0, ld, sc); load_frag_vec(q10, Qp, q0 + 16, 0, ld, sc);\n"
     << "    load_frag_vec(q01, Qp, q0, 16, ld, sc); load_frag_vec(q11, Qp, q0 + 16, 16, ld, sc);\n"
     << "  } else {\n"
     << "    load_frag_rows(q00, Qp, q0, 0, N, ld, sc); load_frag_rows(q10, Qp, q0 + 16, 0, N, ld, sc);\n"
     << "    load_frag_rows(q01, Qp, q0, 16, N, ld, sc); load_frag_rows(q11, Qp, q0 + 16, 16, N, ld, sc);\n"
     << "  }\n"
     << "  frag_f32 st0, st1;\n"
     << "  nax_mma_16x32x16_mul<true>(st0, st1, kf0, q00, q10);\n"
     << "  nax_mma_16x32x16<true>(st0, st1, kf1, q01, q11);\n"
     << "  if (q_full) {\n"
     << "    load_frag_vec(g00, Gp, q0, 0, hd, sc); load_frag_vec(g10, Gp, q0 + 16, 0, hd, sc);\n"
     << "    load_frag_vec(g01, Gp, q0, 16, hd, sc); load_frag_vec(g11, Gp, q0 + 16, 16, hd, sc);\n"
     << "  } else {\n"
     << "    load_frag_rows(g00, Gp, q0, 0, N, hd, sc); load_frag_rows(g10, Gp, q0 + 16, 0, N, hd, sc);\n"
     << "    load_frag_rows(g01, Gp, q0, 16, N, hd, sc); load_frag_rows(g11, Gp, q0 + 16, 16, N, hd, sc);\n"
     << "  }\n"
     << "  const int c0b = q0 + sc.x, c1b = c0b + 16;\n"
     << "  bf16x4 bt00, bt10, bt01, bt11;\n"
     << "  if (k_full && q_full && n_aligned4) {\n"
     << "    bt00 = *(const device bf16x4*)(btrow0 + c0b);\n"
     << "    bt10 = *(const device bf16x4*)(btrow1 + c0b);\n"
     << "    bt01 = *(const device bf16x4*)(btrow0 + c1b);\n"
     << "    bt11 = *(const device bf16x4*)(btrow1 + c1b);\n"
     << "  }\n"
     << "  frag_f32 dpt0, dpt1;\n"
     << "  nax_mma_16x32x16_mul<true>(dpt0, dpt1, vf0, g00, g10);\n"
     << "  nax_mma_16x32x16<true>(dpt0, dpt1, vf1, g01, g11);\n"
     << "  frag_bf16 pt0, pt1, dst0, dst1;\n"
     << "  if (k_full && q_full) {\n"
     << "    float lm0[4], li0[4], d0[4], lm1[4], li1[4], d1[4];\n";
  if (!direct_pack4) {
    ss << "    #pragma unroll\n"
       << "    for (short j = 0; j < 4; ++j) {\n"
       << "      int l0 = sc.x + j, l1 = l0 + 16;\n"
       << "      lm0[j] = L_lm_s[ld_buf][l0]; li0[j] = L_li_s[ld_buf][l0]; d0[j] = D_s[ld_buf][l0];\n"
       << "      lm1[j] = L_lm_s[ld_buf][l1]; li1[j] = L_li_s[ld_buf][l1]; d1[j] = D_s[ld_buf][l1];\n"
       << "    }\n";
  } else {
    ss << "    const float4 lv0a = *(const device float4*)(Lp + 2 * c0b);\n"
       << "    const float4 lv0b = *(const device float4*)(Lp + 2 * c0b + 4);\n"
       << "    const float4 lv1a = *(const device float4*)(Lp + 2 * c1b);\n"
       << "    const float4 lv1b = *(const device float4*)(Lp + 2 * c1b + 4);\n"
       << "    lm0[0] = to_lm_l2(lv0a.x); li0[0] = lv0a.y; lm0[1] = to_lm_l2(lv0a.z); li0[1] = lv0a.w;\n"
       << "    lm0[2] = to_lm_l2(lv0b.x); li0[2] = lv0b.y; lm0[3] = to_lm_l2(lv0b.z); li0[3] = lv0b.w;\n"
       << "    lm1[0] = to_lm_l2(lv1a.x); li1[0] = lv1a.y; lm1[1] = to_lm_l2(lv1a.z); li1[1] = lv1a.w;\n"
       << "    lm1[2] = to_lm_l2(lv1b.x); li1[2] = lv1b.y; lm1[3] = to_lm_l2(lv1b.z); li1[3] = lv1b.w;\n"
       << "    if (n_aligned4) {\n"
       << "      const float4 dv0 = *(const device float4*)(Dp + c0b);\n"
       << "      const float4 dv1 = *(const device float4*)(Dp + c1b);\n"
       << "      #pragma unroll\n"
       << "      for (short j = 0; j < 4; ++j) { d0[j] = dv0[j]; d1[j] = dv1[j]; }\n"
       << "    } else {\n"
       << "      #pragma unroll\n"
       << "      for (short j = 0; j < 4; ++j) { d0[j] = Dp[c0b + j]; d1[j] = Dp[c1b + j]; }\n"
       << "    }\n";
  }
  ss << "    if (!n_aligned4) {\n"
     << "      #pragma unroll\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        bt00[j] = btrow0[c0b + j]; bt10[j] = btrow1[c0b + j];\n"
     << "        bt01[j] = btrow0[c1b + j]; bt11[j] = btrow1[c1b + j];\n"
     << "      }\n"
     << "    }\n"
     << "    #pragma unroll\n"
     << "    for (short i = 0; i < 2; ++i) {\n"
     << "      float mki = mk_l2[i];\n"
     << "      #pragma unroll\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        if (li0[j] > 0.0f) {\n"
     << "          float bv = float((i == 0) ? bt00[j] : bt10[j]);\n"
     << "          float z = fma(st0[i * 4 + j], kLog2E, fma(bv, kLog2E, mki));\n"
     << "          float c = clamp(z, kLoL2, kHiL2);\n"
     << "          float cd = (z > kLoL2 && z < kHiL2) ? 1.0f : ((z == kLoL2 || z == kHiL2) ? 0.5f : 0.0f);\n"
     << "          float p = fast::exp2(c - lm0[j]) * li0[j];\n"
     << "          pt0[i * 4 + j] = bf16(p); dst0[i * 4 + j] = bf16(p * (dpt0[i * 4 + j] - d0[j]) * cd);\n"
     << "        } else { pt0[i * 4 + j] = bf16(0.0f); dst0[i * 4 + j] = bf16(0.0f); }\n"
     << "        if (li1[j] > 0.0f) {\n"
     << "          float bv = float((i == 0) ? bt01[j] : bt11[j]);\n"
     << "          float z = fma(st1[i * 4 + j], kLog2E, fma(bv, kLog2E, mki));\n"
     << "          float c = clamp(z, kLoL2, kHiL2);\n"
     << "          float cd = (z > kLoL2 && z < kHiL2) ? 1.0f : ((z == kLoL2 || z == kHiL2) ? 0.5f : 0.0f);\n"
     << "          float p = fast::exp2(c - lm1[j]) * li1[j];\n"
     << "          pt1[i * 4 + j] = bf16(p); dst1[i * 4 + j] = bf16(p * (dpt1[i * 4 + j] - d1[j]) * cd);\n"
     << "        } else { pt1[i * 4 + j] = bf16(0.0f); dst1[i * 4 + j] = bf16(0.0f); }\n"
     << "      }\n"
     << "    }\n"
     << "  } else {\n"
     << "    float lm0[4], li0[4], d0[4], lm1[4], li1[4], d1[4];\n";
  if (!direct_pack4) {
    ss << "    #pragma unroll\n"
       << "    for (short j = 0; j < 4; ++j) {\n"
       << "      int l0 = sc.x + j, l1 = l0 + 16;\n"
       << "      lm0[j] = L_lm_s[ld_buf][l0]; li0[j] = L_li_s[ld_buf][l0]; d0[j] = D_s[ld_buf][l0];\n"
       << "      lm1[j] = L_lm_s[ld_buf][l1]; li1[j] = L_li_s[ld_buf][l1]; d1[j] = D_s[ld_buf][l1];\n"
       << "    }\n";
  } else {
    ss << "    #pragma unroll\n"
       << "    for (short j = 0; j < 4; ++j) {\n"
       << "      int cq0 = q0 + sc.x + j, cq1 = cq0 + 16;\n"
       << "      if (cq0 < N) { float2 lv0 = *(const device float2*)(Lp + 2 * cq0); lm0[j] = to_lm_l2(lv0.x); li0[j] = lv0.y; d0[j] = Dp[cq0]; }\n"
       << "      else { lm0[j] = kLoL2; li0[j] = 0.0f; d0[j] = 0.0f; }\n"
       << "      if (cq1 < N) { float2 lv1 = *(const device float2*)(Lp + 2 * cq1); lm1[j] = to_lm_l2(lv1.x); li1[j] = lv1.y; d1[j] = Dp[cq1]; }\n"
       << "      else { lm1[j] = kLoL2; li1[j] = 0.0f; d1[j] = 0.0f; }\n"
       << "    }\n";
  }
  ss << "    #pragma unroll\n"
     << "    for (short i = 0; i < 2; ++i) {\n"
     << "      bool kok = (i == 0) ? kr0ok : kr1ok; float mki = mk_l2[i];\n"
     << "      const auto btrow = (i == 0) ? btrow0 : btrow1;\n"
     << "      #pragma unroll\n"
     << "      for (short j = 0; j < 4; ++j) {\n"
     << "        int cq0 = q0 + sc.x + j, cq1 = cq0 + 16;\n"
     << "        if (kok && cq0 < N && li0[j] > 0.0f) {\n"
     << "          float z = fma(st0[i * 4 + j], kLog2E, fma(float(btrow[cq0]), kLog2E, mki));\n"
     << "          float c = clamp(z, kLoL2, kHiL2);\n"
     << "          float cd = (z > kLoL2 && z < kHiL2) ? 1.0f : ((z == kLoL2 || z == kHiL2) ? 0.5f : 0.0f);\n"
     << "          float p = fast::exp2(c - lm0[j]) * li0[j];\n"
     << "          pt0[i * 4 + j] = bf16(p); dst0[i * 4 + j] = bf16(p * (dpt0[i * 4 + j] - d0[j]) * cd);\n"
     << "        } else { pt0[i * 4 + j] = bf16(0.0f); dst0[i * 4 + j] = bf16(0.0f); }\n"
     << "        if (kok && cq1 < N && li1[j] > 0.0f) {\n"
     << "          float z = fma(st1[i * 4 + j], kLog2E, fma(float(btrow[cq1]), kLog2E, mki));\n"
     << "          float c = clamp(z, kLoL2, kHiL2);\n"
     << "          float cd = (z > kLoL2 && z < kHiL2) ? 1.0f : ((z == kLoL2 || z == kHiL2) ? 0.5f : 0.0f);\n"
     << "          float p = fast::exp2(c - lm1[j]) * li1[j];\n"
     << "          pt1[i * 4 + j] = bf16(p); dst1[i * 4 + j] = bf16(p * (dpt1[i * 4 + j] - d1[j]) * cd);\n"
     << "        } else { pt1[i * 4 + j] = bf16(0.0f); dst1[i * 4 + j] = bf16(0.0f); }\n"
     << "      }\n"
     << "    }\n"
     << "  }\n"
     << "  nax_mma_16x32x16<false>(dvf0, dvf1, pt0, g00, g01); nax_mma_16x32x16<false>(dvf0, dvf1, pt1, g10, g11);\n"
     << "  nax_mma_16x32x16<false>(dkf0, dkf1, dst0, q00, q01); nax_mma_16x32x16<false>(dkf0, dkf1, dst1, q10, q11);\n";
  if (!direct_pack4) {
    ss << "  }\n"
       << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "  ld_buf ^= 1;\n";
  }
  ss << "}\n"
     << "if (k_active) {\n"
     << "  store_frag_rows(dkf0, dKp, k0, 0, N, " << (direct_pack4 ? "ld" : "hd") << ", sc);\n"
     << "  store_frag_rows(dvf0, dVp, k0, 0, N, " << (direct_pack4 ? "ld" : "hd") << ", sc);\n"
     << "  store_frag_rows(dkf1, dKp, k0, 16, N, " << (direct_pack4 ? "ld" : "hd") << ", sc);\n"
     << "  store_frag_rows(dvf1, dVp, k0, 16, N, " << (direct_pack4 ? "ld" : "hd") << ", sc);\n"
     << "}\n";
  return ss.str();
}

std::string MakeNaxDirectPack4V5Fast16Body(int bg_warps, bool batched, bool interleave_t) {
  const int smem_vec4s = (bg_warps * 512) / 4;
  std::ostringstream ss;
  ss << "threadgroup float4 ds_smem4[" << smem_vec4s << "];\n";
  if (batched && interleave_t) {
    ss << "const int B_top = QKVG_shape[1];\n"
       << "const int gz_dkv_t = (B_top + " << (bg_warps - 1) << ") / " << bg_warps << ";\n"
       << "const int gz_dq_t = int(SLABS);\n"
       << "const int gz_per_t = gz_dq_t + gz_dkv_t;\n"
       << "const int tg_z_top = int(threadgroup_position_in_grid.z);\n"
       << "const int t_grp = tg_z_top / gz_per_t;\n"
       << "const int z_in_t = tg_z_top - t_grp * gz_per_t;\n"
       << "if (z_in_t < gz_dq_t) {\n"
       << MakeBwdDqV5Fast16Body(/*qkvg=*/true, bg_warps, /*batched=*/true,
                               /*direct_pack4=*/true, /*fuse_drow=*/false,
                               /*emit_smem_decl=*/false, /*interleave_t=*/true)
       << "} else {\n"
       << MakeBwdDkvV5Fast16Body(/*qkvg=*/true, /*batched=*/true,
                                /*direct_pack4=*/true, bg_warps,
                                /*interleave_t=*/true)
       << "}\n";
    return ss.str();
  }
  if (batched) {
    ss << "const int T_top = QKVG_shape[0];\n";
  }
  ss << "const int gz_dq = " << (batched ? "(T_top * int(SLABS))" : "int(SLABS)") << ";\n"
     << "const int tg_z_top = int(threadgroup_position_in_grid.z);\n"
     << "if (tg_z_top < gz_dq) {\n"
     << MakeBwdDqV5Fast16Body(/*qkvg=*/true, bg_warps, batched,
                             /*direct_pack4=*/true, /*fuse_drow=*/false,
                             /*emit_smem_decl=*/false, /*interleave_t=*/false)
     << "} else {\n"
     << MakeBwdDkvV5Fast16Body(/*qkvg=*/true, batched,
                              /*direct_pack4=*/true, bg_warps,
                              /*interleave_t=*/false)
     << "}\n";
  return ss.str();
}

// ----------------------------------------------------------------------------
// Wave 5 tensor32 backend (METALJAX_FLASH_V5_MMA=tensor32):
// Zero-layout-assumption Metal 4 MPP matmul2d_descriptor(16, 32, 32) directly
// on device/threadgroup metal::tensor views (single K=32 op.run per dot product).
// ----------------------------------------------------------------------------

std::string MakeFwdV5Tensor32Body(bool qkvg, bool batched) {
  std::ostringstream ss;
  if (batched) {
    if (qkvg) {
      ss << "const int B = QKVG_shape[1], N = QKVG_shape[2], H = QKVG_shape[4];\n"
         << "const int hd = H * 32; const int ld = 4 * hd;\n";
    } else {
      ss << "const int B = Q_shape[1], N = Q_shape[2], H = Q_shape[3];\n"
         << "const int hd = H * 32; const int ld = hd;\n";
    }
    ss << "const int tb = int(threadgroup_position_in_grid.z);\n"
       << "const int t = tb / B;\n"
       << "const int b = tb - t * B;\n";
  } else {
    if (qkvg) {
      ss << "const int N = QKVG_shape[1], H = QKVG_shape[3];\n"
         << "const int hd = H * 32; const int ld = 4 * hd;\n";
    } else {
      ss << "const int N = Q_shape[1], H = Q_shape[2];\n"
         << "const int hd = H * 32; const int ld = hd;\n";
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
     << "const bool q_full = (q0 + 16 <= N);\n";
  if (qkvg) {
    ss << "const long tb_base = long(tb) * long(N) * long(ld);\n"
       << "mat_dev_bf16 tQ_all((device bfloat*)(QKVG + tb_base), metal::dextents<int, 2>(ld, N));\n"
       << "mat_dev_bf16 tK_all((device bfloat*)(QKVG + tb_base), metal::dextents<int, 2>(ld, N));\n"
       << "mat_dev_bf16 tV_all((device bfloat*)(QKVG + tb_base), metal::dextents<int, 2>(ld, N));\n"
       << "const int q_col = h * 32, k_col = hd + h * 32, v_col = 2 * hd + h * 32;\n"
       << "const device bf16* Gatep = QKVG + tb_base + 3 * hd + long(h) * 32;\n";
    if (batched) {
      ss << "const long gt = (gb_shape[0] == 1) ? 0 : long(t);\n"
         << "const device bf16* gbp = gb + (gt * long(H) + long(h)) * 32;\n";
    } else {
      ss << "const device bf16* gbp = gb + long(h) * 32;\n";
    }
    ss << "device bf16* Yp = Y + long(tb) * long(N) * long(hd) + long(h) * 32;\n";
  } else {
    ss << "const long tb_base = long(tb) * long(N) * long(ld);\n"
       << "mat_dev_bf16 tQ_all((device bfloat*)(Q + tb_base), metal::dextents<int, 2>(ld, N));\n"
       << "mat_dev_bf16 tK_all((device bfloat*)(K + tb_base), metal::dextents<int, 2>(ld, N));\n"
       << "mat_dev_bf16 tV_all((device bfloat*)(V + tb_base), metal::dextents<int, 2>(ld, N));\n"
       << "const int q_col = h * 32, k_col = h * 32, v_col = h * 32;\n"
       << "device bf16* Yp = Y + tb_base + long(h) * 32;\n";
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
  ss << "threadgroup bfloat P_s[" << kFwdWarps << " * 512];\n"
     << "threadgroup float rm_s[" << kFwdWarps << "][2][16];\n"
     << "threadgroup float rl_s[" << kFwdWarps << "][2][16];\n"
     << "threadgroup float alpha_s[" << kFwdWarps << "][16];\n"
     << "threadgroup bfloat* P_sg = P_s + int(sg) * 512;\n"
     << "mat_tg_bf16 tP_tg(P_sg, metal::dextents<int, 2>(32, 16));\n"
     << "int m_cur = 0, rl_cur = 0;\n"
     << "if (lane < 16u) { rm_s[sg][0][lane] = -INFINITY; rl_s[sg][0][lane] = 0.0f; }\n"
     << "simdgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "constexpr auto desc_s = mpp::tensor_ops::matmul2d_descriptor(\n"
     << "    16, 32, 32, false, true, true,\n"
     << "    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);\n"
     << "constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(\n"
     << "    16, 32, 32, false, false, true,\n"
     << "    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n"
     << "mpp::tensor_ops::matmul2d<desc_s, metal::execution_simdgroup> op_s;\n"
     << "mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroup> op_pv;\n"
     << "auto ct_q = op_s.get_left_input_cooperative_tensor<bfloat, bfloat, float>();\n"
     << "if (q_full) {\n"
     << "  auto tQ = tQ_all.slice<32, 16>(q_col, q0);\n"
     << "  ct_q.load(tQ);\n"
     << "}\n"
     << "auto ct_o = op_pv.get_destination_cooperative_tensor<decltype(tP_tg), decltype(tV_all), float>();\n"
     << "#pragma unroll\n"
     << "for (uint16_t i = 0; i < ct_o.get_capacity(); ++i) {\n"
     << "  if (ct_o.is_valid_element(i)) ct_o[i] = 0.0f;\n"
     << "}\n"
     << "for (int k0 = 0; k0 < N; k0 += 32) {\n"
     << "  const bool k_full = (k0 + 32 <= N);\n"
     << "  auto ct_s = op_s.get_destination_cooperative_tensor<decltype(tQ_all), decltype(tK_all), float>();\n"
     << "  if (q_full && k_full) {\n"
     << "    auto tK = tK_all.slice<32, 32>(k_col, k0);\n"
     << "    op_s.run(ct_q, tK, ct_s);\n"
     << "  } else if (q_full) {\n"
     << "    auto tK = tK_all.slice(k_col, k0);\n"
     << "    op_s.run(ct_q, tK, ct_s);\n"
     << "  } else {\n"
     << "    auto tQ = tQ_all.slice(q_col, q0);\n"
     << "    auto tK = tK_all.slice(k_col, k0);\n"
     << "    op_s.run(tQ, tK, ct_s);\n"
     << "  }\n"
     << "  if (q_full && k_full) {\n"
     << "    #pragma unroll\n"
     << "    for (uint16_t i = 0; i < ct_s.get_capacity(); ++i) {\n"
     << "      if (ct_s.is_valid_element(i)) {\n"
     << "        auto ids = ct_s.get_multidimensional_index(i);\n"
     << "        int lc = int(ids[0]), lr = int(ids[1]);\n"
     << "        float mv = float(mp[k0 + lc]) * kLog2E;\n"
     << "        float bv = float(bp[long(q0 + lr) * long(N) + long(k0 + lc)]);\n"
     << "        ct_s[i] = clamp(fma(ct_s[i], kLog2E, fma(bv, kLog2E, mv)), kLoL2, kHiL2);\n"
     << "      }\n"
     << "    }\n"
     << "  } else {\n"
     << "    #pragma unroll\n"
     << "    for (uint16_t i = 0; i < ct_s.get_capacity(); ++i) {\n"
     << "      if (ct_s.is_valid_element(i)) {\n"
     << "        auto ids = ct_s.get_multidimensional_index(i);\n"
     << "        int lc = int(ids[0]), lr = int(ids[1]);\n"
     << "        int gr = q0 + lr, gc = k0 + lc;\n"
     << "        if (gr < N && gc < N) {\n"
     << "          float mv = float(mp[gc]) * kLog2E;\n"
     << "          float bv = float(bp[long(gr) * long(N) + long(gc)]);\n"
     << "          ct_s[i] = clamp(fma(ct_s[i], kLog2E, fma(bv, kLog2E, mv)), kLoL2, kHiL2);\n"
     << "        } else {\n"
     << "          ct_s[i] = -INFINITY;\n"
     << "        }\n"
     << "      }\n"
     << "    }\n"
     << "  }\n"
     << "  auto ct_rmax = op_s.get_row_reduction_destination_cooperative_tensor<decltype(tQ_all), decltype(tK_all), float>();\n"
     << "  mpp::tensor_ops::reduce_rows(ct_s, ct_rmax, mpp::tensor_ops::reduction_operation::max, -INFINITY);\n"
     << "  #pragma unroll\n"
     << "  for (uint16_t i = 0; i < ct_rmax.get_capacity(); ++i) {\n"
     << "    if (ct_rmax.is_valid_element(i)) {\n"
     << "      int r = int(ct_rmax.get_multidimensional_index(i)[0]);\n"
     << "      float m_old = rm_s[sg][m_cur][r];\n"
     << "      float m_new = max(m_old, ct_rmax[i]);\n"
     << "      rm_s[sg][m_cur ^ 1][r] = m_new;\n"
     << "      alpha_s[sg][r] = (isinf(m_new) || isinf(m_old)) ? 0.0f : fast::exp2(m_old - m_new);\n"
     << "    }\n"
     << "  }\n"
     << "  simdgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "  m_cur ^= 1;\n"
     << "  #pragma unroll\n"
     << "  for (uint16_t i = 0; i < ct_s.get_capacity(); ++i) {\n"
     << "    if (ct_s.is_valid_element(i)) {\n"
     << "      auto ids = ct_s.get_multidimensional_index(i);\n"
     << "      int lc = int(ids[0]), lr = int(ids[1]);\n"
     << "      float mi = rm_s[sg][m_cur][lr];\n"
     << "      float sv = ct_s[i];\n"
     << "      float e = (isinf(mi) || isinf(sv)) ? 0.0f : fast::exp2(sv - mi);\n"
     << "      ct_s[i] = e;\n"
     << "      P_sg[lr * 32 + lc] = bfloat(e);\n"
     << "    }\n"
     << "  }\n"
     << "  auto ct_rsum = op_s.get_row_reduction_destination_cooperative_tensor<decltype(tQ_all), decltype(tK_all), float>();\n"
     << "  mpp::tensor_ops::reduce_rows(ct_s, ct_rsum, mpp::tensor_ops::reduction_operation::sum, 0.0f);\n"
     << "  #pragma unroll\n"
     << "  for (uint16_t i = 0; i < ct_rsum.get_capacity(); ++i) {\n"
     << "    if (ct_rsum.is_valid_element(i)) {\n"
     << "      int r = int(ct_rsum.get_multidimensional_index(i)[0]);\n"
     << "      rl_s[sg][rl_cur ^ 1][r] = rl_s[sg][rl_cur][r] * alpha_s[sg][r] + ct_rsum[i];\n"
     << "    }\n"
     << "  }\n"
     << "  #pragma unroll\n"
     << "  for (uint16_t i = 0; i < ct_o.get_capacity(); ++i) {\n"
     << "    if (ct_o.is_valid_element(i)) {\n"
     << "      int lr = int(ct_o.get_multidimensional_index(i)[1]);\n"
     << "      ct_o[i] *= alpha_s[sg][lr];\n"
     << "    }\n"
     << "  }\n"
     << "  simdgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "  rl_cur ^= 1;\n"
     << "  if (k_full) {\n"
     << "    auto tV = tV_all.slice<32, 32>(v_col, k0);\n"
     << "    op_pv.run(tP_tg, tV, ct_o);\n"
     << "  } else {\n"
     << "    auto tV = tV_all.slice(v_col, k0);\n"
     << "    op_pv.run(tP_tg, tV, ct_o);\n"
     << "  }\n"
     << "}\n"
     << "if (lane < 16u && q0 + int(lane) < N) {\n"
     << "  float rl = rl_s[sg][rl_cur][lane];\n"
     << "  float rm = rm_s[sg][m_cur][lane];\n"
     << "  int r = q0 + int(lane);\n"
     << "  Lp[2 * r] = (rl > 0.0f) ? from_lm_l2(rm) : -INFINITY;\n"
     << "  Lp[2 * r + 1] = (rl > 0.0f) ? (1.0f / rl) : 0.0f;\n"
     << "}\n"
     << "#pragma unroll\n"
     << "for (uint16_t i = 0; i < ct_o.get_capacity(); ++i) {\n"
     << "  if (ct_o.is_valid_element(i)) {\n"
     << "    auto ids = ct_o.get_multidimensional_index(i);\n"
     << "    int d = int(ids[0]), lr = int(ids[1]);\n"
     << "    int r = q0 + lr;\n"
     << "    if (r < N) {\n"
     << "      float rl = rl_s[sg][rl_cur][lr];\n"
     << "      float inv = (rl > 0.0f) ? (1.0f / rl) : 0.0f;\n"
     << "      float v = ct_o[i] * inv;\n";
  if (qkvg) {
    ss << "      v *= fast_sigmoid(float(Gatep[long(r) * ld + d]) + float(gbp[d]));\n";
  }
  ss << "      Yp[long(r) * hd + d] = bf16(v);\n"
     << "    }\n"
     << "  }\n"
     << "}\n";
  return ss.str();
}

// Backward dq_on2 V5 tensor32 (D=32, single-call matmul2d_descriptor(16, 32, 32)).
std::string MakeBwdDqV5Tensor32Body(bool qkvg, int bg_warps, bool batched,
                                    bool direct_pack4, bool fuse_drow,
                                    bool emit_smem_decl, bool interleave_t) {
  const bool use_vec4 = (bg_warps == 4);
  const char* db_vec_f = use_vec4 ? "float4" : "float2";
  const int db_vec_n = use_vec4 ? 4 : 2;
  const int smem_vec4s = (bg_warps * 512) / 4;
  std::ostringstream ss;
  if (batched) {
    if (qkvg) {
      ss << "const int T = QKVG_shape[0], B = QKVG_shape[1], N = QKVG_shape[2], H = QKVG_shape[4];\n"
         << "const int hd = H * 32; const int ld = 4 * hd;\n";
    } else {
      ss << "const int T = Q_shape[0], B = Q_shape[1], N = Q_shape[2], H = Q_shape[3];\n"
         << "const int hd = H * 32; const int ld = hd;\n";
    }
    ss << "(void)T;\n";
  } else {
    if (qkvg) {
      ss << "const int B = QKVG_shape[0], N = QKVG_shape[1], H = QKVG_shape[3];\n"
         << "const int hd = H * 32; const int ld = 4 * hd;\n";
    } else {
      ss << "const int B = Q_shape[0], N = Q_shape[1], H = Q_shape[2];\n"
         << "const int hd = H * 32; const int ld = hd;\n";
    }
  }
  ss << "const int q0 = int(threadgroup_position_in_grid.x) * 16;\n"
     << "const int h = int(threadgroup_position_in_grid.y);\n";
  if (!interleave_t) {
    ss << "const int z_id = int(threadgroup_position_in_grid.z);\n";
  }
  ss << "const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;\n"
     << "const uint tid = uint(sg) * 32u + uint(lane);\n"
     << "const short2 sc = nax_coord(lane);\n"
     << "const long nbg = (long(B) + " << (bg_warps - 1) << ") / " << bg_warps << ";\n"
     << "const long S = long(SLABS);\n";
  if (batched) {
    if (interleave_t) {
      ss << "const int t = t_grp;\n"
         << "const int slab = z_in_t;\n";
    } else {
      ss << "const int t = z_id / int(S);\n"
         << "const int slab = z_id - t * int(S);\n";
    }
    ss << "const long bt = (bias_shape[0] == 1) ? 0 : long(t);\n"
       << "const auto bp = bias + (bt * long(H) + long(h)) * long(N) * long(N);\n"
       << "device float* dBp = dBslab + ((long(t) * S + long(slab)) * long(H) + long(h)) * long(N) * long(N);\n";
  } else {
    ss << "const int slab = z_id;\n"
       << "const auto bp = bias + long(h) * long(N) * long(N);\n"
       << "device float* dBp = dBslab + (long(slab) * long(H) + long(h)) * long(N) * long(N);\n";
  }
  ss << "const int bg_begin = int((long(slab) * nbg) / S);\n"
     << "const int bg_end = int(((long(slab) + 1) * nbg) / S);\n"
     << "const bool q_full = (q0 + 16 <= N);\n"
     << "const bool n_aligned4 = ((N & 3) == 0);\n"
     << "const bool db_align_ok = " << (use_vec4 ? "n_aligned4" : "((N & 1) == 0)") << ";\n"
     << "const int smem_base4 = int(sg) * 128;\n"
     << "const int db_row_l = " << (use_vec4 ? "int(tid >> 3)" : "int(tid >> 4)") << ";\n"
     << "const int db_col_l = " << (use_vec4 ? "int(tid & 7u) * 4" : "int(tid & 15u) * 2") << ";\n"
     << "const int db_gr = q0 + db_row_l;\n"
     << "const bool db_gr_ok = (db_gr < N);\n";
  if (emit_smem_decl) {
    ss << "threadgroup float4 ds_smem4[" << smem_vec4s << "];\n"
       << "threadgroup bfloat ds_bf16_s[" << (bg_warps * 512) << "];\n";
  }
  ss << "threadgroup float* ds_f_sg = (threadgroup float*)ds_smem4 + int(sg) * 512;\n"
     << "threadgroup bfloat* ds_bf_sg = ds_bf16_s + int(sg) * 512;\n"
     << "mat_tg_bf16 tDs_tg(ds_bf_sg, metal::dextents<int, 2>(32, 16));\n"
     << "constexpr auto desc_s = mpp::tensor_ops::matmul2d_descriptor(\n"
     << "    16, 32, 32, false, true, true,\n"
     << "    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);\n"
     << "constexpr auto desc_dq = mpp::tensor_ops::matmul2d_descriptor(\n"
     << "    16, 32, 32, false, false, true,\n"
     << "    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n"
     << "mpp::tensor_ops::matmul2d<desc_s, metal::execution_simdgroup> op_s;\n"
     << "mpp::tensor_ops::matmul2d<desc_dq, metal::execution_simdgroup> op_dq;\n"
     << "for (int bg = bg_begin; bg < bg_end; ++bg) {\n"
     << "  const bool first_bg = (bg == bg_begin);\n"
     << "  const int b = bg * " << bg_warps << " + int(sg);\n"
     << "  const bool b_ok = (b < B);\n"
     << "  const int b_clamped = b_ok ? b : 0;\n"
     << (batched ? "  const long tb = long(t) * long(B) + long(b_clamped);\n" : "  const long tb = long(b_clamped);\n")
     << "  const long tb_hd = tb * long(N) * long(hd);\n"
     << "  const long bh_hd = tb_hd + long(h) * 32;\n"
     << "  const long bhn_off = (tb * H + long(h)) * long(N);\n";
  if (qkvg) {
    ss << "  const long tb_ld = tb * long(N) * long(ld);\n"
       << "  const long base_b = tb_ld + long(h) * 32;\n"
       << "  mat_dev_bf16 tQ_all((device bfloat*)(QKVG + tb_ld), metal::dextents<int, 2>(ld, N));\n"
       << "  mat_dev_bf16 tK_all((device bfloat*)(QKVG + tb_ld), metal::dextents<int, 2>(ld, N));\n"
       << "  mat_dev_bf16 tV_all((device bfloat*)(QKVG + tb_ld), metal::dextents<int, 2>(ld, N));\n"
       << "  const int q_col = h * 32, k_col = hd + h * 32, v_col = 2 * hd + h * 32;\n";
    if (fuse_drow) {
      ss << "  const device bf16* Gatep = QKVG + base_b + 3 * hd;\n"
         << "  const device bf16* Yp = Y_gated + bh_hd;\n"
         << "  const device bf16* Gp = G_out + bh_hd;\n"
         << "  device bf16* G_attnp = G_attn + bh_hd;\n"
         << "  device bf16* dGatep = dGate + bh_hd;\n";
      if (batched) {
        ss << "  const long gt = (gb_shape[0] == 1) ? 0 : long(t);\n"
           << "  const device bf16* gbp = gb + (gt * long(H) + long(h)) * 32;\n";
      } else {
        ss << "  const device bf16* gbp = gb + long(h) * 32;\n";
      }
      ss << "  mat_dev_bf16 tG_all((device bfloat*)(G_attn + tb_hd), metal::dextents<int, 2>(hd, N));\n";
    } else {
      ss << "  mat_dev_bf16 tG_all((device bfloat*)(G + tb_hd), metal::dextents<int, 2>(hd, N));\n";
    }
  } else {
    ss << "  const long tb_ld = tb_hd;\n"
       << "  mat_dev_bf16 tQ_all((device bfloat*)(Q + tb_ld), metal::dextents<int, 2>(ld, N));\n"
       << "  mat_dev_bf16 tK_all((device bfloat*)(K + tb_ld), metal::dextents<int, 2>(ld, N));\n"
       << "  mat_dev_bf16 tV_all((device bfloat*)(V + tb_ld), metal::dextents<int, 2>(ld, N));\n"
       << "  mat_dev_bf16 tG_all((device bfloat*)(G + tb_hd), metal::dextents<int, 2>(hd, N));\n"
       << "  const int q_col = h * 32, k_col = h * 32, v_col = h * 32;\n";
    if (fuse_drow) {
      ss << "  const device bf16* Gp = G + bh_hd;\n"
         << "  const device bf16* Yp = Y + bh_hd;\n";
    }
  }
  if (direct_pack4) {
    ss << "  device bf16* dQp = dQKVG + base_b;\n"
       << "  device bf16* dGp = dQKVG + base_b + 3 * hd;\n"
       << "  const device bf16* dGatep = dGate + bh_hd;\n";
  } else {
    ss << "  device bf16* dQp = dQ + bh_hd;\n";
  }
  ss << "  const auto Lp = L + bhn_off * 2;\n"
     << "  " << (fuse_drow ? "device float* Dp = D + bhn_off;\n" : "const auto Dp = D + bhn_off;\n");
  if (batched) {
    ss << "  const long mt = (mask_shape[0] == 1) ? 0 : long(t);\n"
       << "  const long mb = (mask_shape[1] == 1) ? 0 : long(b_clamped);\n"
       << "  const auto mp = mask + (mt * long(mask_shape[1]) + mb) * long(N);\n";
  } else {
    ss << "  const long mb = (mask_shape[0] == 1) ? 0 : long(b_clamped);\n"
       << "  const auto mp = mask + mb * long(N);\n";
  }
  if (fuse_drow) {
    ss << "  if (b_ok) {\n"
       << "    frag_bf16 gf0, gf1;\n"
       << "    float d_row[2];\n"
       << "    if (q_full) {\n"
       << "      load_frag_vec(gf0, Gp, q0, 0, hd, sc); load_frag_vec(gf1, Gp, q0, 16, hd, sc);\n"
       << "    } else {\n"
       << "      load_frag_rows(gf0, Gp, q0, 0, N, hd, sc); load_frag_rows(gf1, Gp, q0, 16, N, hd, sc);\n"
       << "    }\n";
    EmitFusedDrowPrologueFast16(ss, qkvg);
    // Ensure G_attn (qkvg) and D written by lane sc.x==0 are visible across the simdgroup.
    ss << "    simdgroup_barrier(mem_flags::mem_device);\n";
    ss << "  }\n";
  }
  ss << "  auto ct_q = op_s.get_left_input_cooperative_tensor<bfloat, bfloat, float>();\n"
     << "  auto ct_g = op_s.get_left_input_cooperative_tensor<bfloat, bfloat, float>();\n"
     << "  auto ct_dq = op_dq.get_destination_cooperative_tensor<decltype(tDs_tg), decltype(tK_all), float>();\n"
     << "  if (b_ok) {\n"
     << "    if (q_full) {\n"
     << "      auto tQ = tQ_all.slice<32, 16>(q_col, q0);\n"
     << "      auto tG = tG_all.slice<32, 16>(h * 32, q0);\n"
     << "      ct_q.load(tQ);\n"
     << "      ct_g.load(tG);\n"
     << "    }\n"
     << "    #pragma unroll\n"
     << "    for (uint16_t i = 0; i < ct_dq.get_capacity(); ++i) {\n"
     << "      if (ct_dq.is_valid_element(i)) ct_dq[i] = 0.0f;\n"
     << "    }\n"
     << "  }\n"
     << "  for (int k0 = 0; k0 < N; k0 += 32) {\n"
     << "    const bool k_full = (k0 + 32 <= N);\n"
     << "    const int db_gc = k0 + db_col_l;\n"
     << "    const bool db_vec_ok = db_align_ok && k_full && db_gr_ok;\n"
     << "    const long db_off = long(db_gr) * long(N) + db_gc;\n"
     << "    " << db_vec_f << " db_prev = " << db_vec_f << "(0.0f);\n"
     << "    if (!first_bg && db_vec_ok) {\n"
     << "      db_prev = *(const device " << db_vec_f << "*)(dBp + db_off);\n"
     << "    }\n"
     << "    if (b_ok) {\n"
     << "      auto ct_s = op_s.get_destination_cooperative_tensor<decltype(tQ_all), decltype(tK_all), float>();\n"
     << "      auto ct_dp = op_s.get_destination_cooperative_tensor<decltype(tG_all), decltype(tV_all), float>();\n"
     << "      if (q_full && k_full) {\n"
     << "        auto tK = tK_all.slice<32, 32>(k_col, k0);\n"
     << "        auto tV = tV_all.slice<32, 32>(v_col, k0);\n"
     << "        op_s.run(ct_q, tK, ct_s);\n"
     << "        op_s.run(ct_g, tV, ct_dp);\n"
     << "      } else if (q_full) {\n"
     << "        auto tK = tK_all.slice(k_col, k0);\n"
     << "        auto tV = tV_all.slice(v_col, k0);\n"
     << "        op_s.run(ct_q, tK, ct_s);\n"
     << "        op_s.run(ct_g, tV, ct_dp);\n"
     << "      } else {\n"
     << "        auto tQ = tQ_all.slice(q_col, q0);\n"
     << "        auto tG = tG_all.slice(h * 32, q0);\n"
     << "        auto tK = tK_all.slice(k_col, k0);\n"
     << "        auto tV = tV_all.slice(v_col, k0);\n"
     << "        op_s.run(tQ, tK, ct_s);\n"
     << "        op_s.run(tG, tV, ct_dp);\n"
     << "      }\n"
     << "      #pragma unroll\n"
     << "      for (uint16_t i = 0; i < ct_s.get_capacity(); ++i) {\n"
     << "        if (ct_s.is_valid_element(i)) {\n"
     << "          auto ids = ct_s.get_multidimensional_index(i);\n"
     << "          int lc = int(ids[0]), lr = int(ids[1]);\n"
     << "          int gr = q0 + lr, gc = k0 + lc;\n"
     << "          float dsv = 0.0f;\n"
     << "          if (gr < N && gc < N) {\n"
     << "            float li = Lp[2 * gr + 1];\n"
     << "            if (li > 0.0f) {\n"
     << "              float lm = to_lm_l2(Lp[2 * gr]);\n"
     << "              float di = Dp[gr];\n"
     << "              float z = fma(ct_s[i], kLog2E, fma(float(bp[long(gr) * long(N) + long(gc)]), kLog2E, float(mp[gc]) * kLog2E));\n"
     << "              float c = clamp(z, kLoL2, kHiL2);\n"
     << "              float cd = (z > kLoL2 && z < kHiL2) ? 1.0f : ((z == kLoL2 || z == kHiL2) ? 0.5f : 0.0f);\n"
     << "              dsv = (fast::exp2(c - lm) * li) * (ct_dp[i] - di) * cd;\n"
     << "            }\n"
     << "          }\n"
     << "          ds_f_sg[lr * 32 + lc] = dsv;\n"
     << "          ds_bf_sg[lr * 32 + lc] = bfloat(dsv);\n"
     << "        }\n"
     << "      }\n"
     << "      simdgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "      if (k_full) {\n"
     << "        auto tK = tK_all.slice<32, 32>(k_col, k0);\n"
     << "        op_dq.run(tDs_tg, tK, ct_dq);\n"
     << "      } else {\n"
     << "        auto tK = tK_all.slice(k_col, k0);\n"
     << "        op_dq.run(tDs_tg, tK, ct_dq);\n"
     << "      }\n"
     << "    } else {\n"
     << "      #pragma unroll\n"
     << "      for (short i = 0; i < 2; ++i) {\n"
     << "        int sr_off4 = smem_base4 + (sc.y + i * 8) * 8 + (sc.x >> 2);\n"
     << "        ds_smem4[sr_off4] = float4(0.0f);\n"
     << "        ds_smem4[sr_off4 + 4] = float4(0.0f);\n"
     << "      }\n"
     << "    }\n"
     << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n";
  if (use_vec4) {
    ss << "    const int d4 = int(tid);\n"
       << "    float4 sum = (ds_smem4[d4] + ds_smem4[d4 + 128]) + (ds_smem4[d4 + 256] + ds_smem4[d4 + 384]);\n";
  } else {
    ss << "    const threadgroup float2* ds_p = (const threadgroup float2*)(ds_smem4) + int(tid);\n"
       << "    float2 s01 = ds_p[0] + ds_p[256];\n"
       << "    float2 s23 = ds_p[512] + ds_p[768];\n"
       << "    float2 s45 = ds_p[1024] + ds_p[1280];\n"
       << "    float2 s67 = ds_p[1536] + ds_p[1792];\n"
       << "    float2 sum = (s01 + s23) + (s45 + s67);\n";
  }
  ss << "    if (db_vec_ok) {\n"
     << "      *(device " << db_vec_f << "*)(dBp + db_off) = first_bg ? sum : (db_prev + sum);\n"
     << "    } else if (db_gr_ok) {\n"
     << "      for (short j = 0; j < " << db_vec_n << "; ++j) {\n"
     << "        int gc = db_gc + j;\n"
     << "        if (gc < N) {\n"
     << "          const long off = long(db_gr) * long(N) + gc;\n"
     << "          if (first_bg) dBp[off] = sum[j]; else dBp[off] += sum[j];\n"
     << "        }\n"
     << "      }\n"
     << "    }\n"
     << "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     << "  }\n"
     << "  if (b_ok) {\n"
     << "    #pragma unroll\n"
     << "    for (uint16_t i = 0; i < ct_dq.get_capacity(); ++i) {\n"
     << "      if (ct_dq.is_valid_element(i)) {\n"
     << "        auto ids = ct_dq.get_multidimensional_index(i);\n"
     << "        int gr = q0 + int(ids[1]), dc = int(ids[0]);\n"
     << "        if (gr < N) dQp[long(gr) * " << (direct_pack4 ? "ld" : "hd") << " + dc] = bf16(ct_dq[i]);\n"
     << "      }\n"
     << "    }\n";
  if (direct_pack4) {
    ss << "    copy_tile_bf16_rows(dGatep, dGp, q0, 0, N, hd, ld, sc);\n"
       << "    copy_tile_bf16_rows(dGatep, dGp, q0, 16, N, hd, ld, sc);\n";
  }
  ss << "  }\n"
     << "}\n";
  return ss.str();
}

// Backward dkv V5 tensor32 (D=32, single-call matmul2d_descriptor(16, 32, 32)):
// Standalone mode cooperatively stages Q[32,32], G[32,32], L_lm_l2[32], L_li[32], D[32]
// in threadgroup memory (12.4 KB total, 4x fewer Q/G/L/D device loads, k_active safe).
// Direct-pack4 mode reuses ds_smem4 storage for pt_s/dst_s (0 extra TG memory).
std::string MakeBwdDkvV5Tensor32Body(bool qkvg, bool batched, bool direct_pack4,
                                    int dkv_warps, bool interleave_t) {
  std::ostringstream ss;
  if (batched) {
    if (qkvg) {
      ss << "const int " << ((direct_pack4 && !interleave_t) ? "T = QKVG_shape[0], " : "")
         << "B = QKVG_shape[1], N = QKVG_shape[2], H = QKVG_shape[4];\n"
         << "const int hd = H * 32; const int ld = 4 * hd;\n";
    } else {
      ss << "const int B = Q_shape[1], N = Q_shape[2], H = Q_shape[3];\n"
         << "const int hd = H * 32; const int ld = hd;\n";
    }
  } else {
    if (qkvg) {
      ss << "const int B = QKVG_shape[0], N = QKVG_shape[1], H = QKVG_shape[3];\n"
         << "const int hd = H * 32; const int ld = 4 * hd;\n";
    } else {
      ss << "const int B = Q_shape[0], N = Q_shape[1], H = Q_shape[2];\n"
         << "const int hd = H * 32; const int ld = hd;\n";
    }
  }
  ss << "const int h = int(threadgroup_position_in_grid.y);\n"
     << "const ushort lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;\n";
  if (direct_pack4) {
    ss << "const int nq16 = (N + 15) / 16;\n";
    if (batched && interleave_t) {
      ss << "const int dkv_z = z_in_t - gz_dq_t;\n"
         << "const int dkv_warp = (dkv_z * nq16 + int(threadgroup_position_in_grid.x)) * " << dkv_warps << " + int(sg);\n"
         << "if (dkv_warp >= B * nq16) return;\n"
         << "const int b = dkv_warp / nq16;\n"
         << "const int k0 = (dkv_warp - b * nq16) * 16;\n"
         << "const int t = t_grp;\n"
         << "const int tb = t * B + b;\n";
    } else {
      ss << "const int dkv_z = int(threadgroup_position_in_grid.z) - gz_dq;\n"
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
    }
    ss << "const bool k_active = true;\n";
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
    ss << "const uint tid = uint(sg) * 32u + uint(lane);\n"
       << "const int k_block = int(threadgroup_position_in_grid.x);\n"
       << "const int k0 = (k_block * " << dkv_warps << " + int(sg)) * 16;\n"
       << "const bool k_active = (k0 < N);\n";
  }
  ss << "const long tb_hd = long(tb) * long(N) * long(hd);\n"
     << "const long bh_hd = tb_hd + long(h) * 32;\n"
     << "const long bhn_off = (long(tb) * H + long(h)) * long(N);\n";
  if (qkvg) {
    ss << "const long tb_ld = long(tb) * long(N) * long(ld);\n"
       << "const long base_b = tb_ld + long(h) * 32;\n"
       << "const device bf16* Qp = QKVG + base_b;\n"
       << "mat_dev_bf16 tK_all((device bfloat*)(QKVG + tb_ld), metal::dextents<int, 2>(ld, N));\n"
       << "mat_dev_bf16 tV_all((device bfloat*)(QKVG + tb_ld), metal::dextents<int, 2>(ld, N));\n"
       << "const int k_col = hd + h * 32, v_col = 2 * hd + h * 32;\n";
    if (direct_pack4) {
      ss << "mat_dev_bf16 tQ_dev((device bfloat*)(QKVG + tb_ld), metal::dextents<int, 2>(ld, N));\n"
         << "mat_dev_bf16 tG_dev((device bfloat*)(G + tb_hd), metal::dextents<int, 2>(hd, N));\n";
    }
  } else {
    ss << "const long tb_ld = tb_hd;\n"
       << "const device bf16* Qp = Q + bh_hd;\n"
       << "mat_dev_bf16 tK_all((device bfloat*)(K + tb_ld), metal::dextents<int, 2>(ld, N));\n"
       << "mat_dev_bf16 tV_all((device bfloat*)(V + tb_ld), metal::dextents<int, 2>(ld, N));\n"
       << "const int k_col = h * 32, v_col = h * 32;\n";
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
  if (!direct_pack4) {
    ss << "threadgroup bfloat Q_s[32 * 32];\n"
       << "threadgroup bfloat G_s[32 * 32];\n"
       << "threadgroup float L_lm_s[32], L_li_s[32], D_s[32];\n"
       << "threadgroup bfloat pt_s[" << dkv_warps << " * 512];\n"
       << "threadgroup bfloat dst_s[" << dkv_warps << " * 512];\n"
       << "mat_tg_bf16 tQ_tg(Q_s, metal::dextents<int, 2>(32, 32));\n"
       << "mat_tg_bf16 tG_tg(G_s, metal::dextents<int, 2>(32, 32));\n"
       << "threadgroup bfloat* pt_sg = pt_s + int(sg) * 512;\n"
       << "threadgroup bfloat* dst_sg = dst_s + int(sg) * 512;\n";
  } else {
    // Reuse unused ds_smem4 storage (dkv_warps * 2048 B = 2 * dkv_warps * 512 bf16).
    ss << "threadgroup bfloat* pt_sg = (threadgroup bfloat*)ds_smem4 + int(sg) * 512;\n"
       << "threadgroup bfloat* dst_sg = (threadgroup bfloat*)ds_smem4 + (" << dkv_warps << " + int(sg)) * 512;\n";
  }
  ss << "mat_tg_bf16 tPt_tg(pt_sg, metal::dextents<int, 2>(32, 16));\n"
     << "mat_tg_bf16 tDst_tg(dst_sg, metal::dextents<int, 2>(32, 16));\n"
     << "constexpr auto desc_s = mpp::tensor_ops::matmul2d_descriptor(\n"
     << "    16, 32, 32, false, true, true,\n"
     << "    mpp::tensor_ops::matmul2d_descriptor::mode::multiply);\n"
     << "constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(\n"
     << "    16, 32, 32, false, false, true,\n"
     << "    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n"
     << "mpp::tensor_ops::matmul2d<desc_s, metal::execution_simdgroup> op_s;\n"
     << "mpp::tensor_ops::matmul2d<desc_acc, metal::execution_simdgroup> op_acc;\n"
     << "const bool k_full = k_active && (k0 + 16 <= N);\n"
     << "auto ct_k = op_s.get_left_input_cooperative_tensor<bfloat, bfloat, float>();\n"
     << "auto ct_v = op_s.get_left_input_cooperative_tensor<bfloat, bfloat, float>();\n"
     << "if (k_active && k_full) {\n"
     << "  auto tK = tK_all.slice<32, 16>(k_col, k0);\n"
     << "  auto tV = tV_all.slice<32, 16>(v_col, k0);\n"
     << "  ct_k.load(tK);\n"
     << "  ct_v.load(tV);\n"
     << "}\n"
     << "auto ct_dk = op_acc.get_destination_cooperative_tensor<decltype(tDst_tg), decltype(tK_all), float>();\n"
     << "auto ct_dv = op_acc.get_destination_cooperative_tensor<decltype(tPt_tg), decltype(tV_all), float>();\n"
     << "#pragma unroll\n"
     << "for (uint16_t i = 0; i < ct_dk.get_capacity(); ++i) {\n"
     << "  if (ct_dk.is_valid_element(i)) ct_dk[i] = 0.0f;\n"
     << "}\n"
     << "#pragma unroll\n"
     << "for (uint16_t i = 0; i < ct_dv.get_capacity(); ++i) {\n"
     << "  if (ct_dv.is_valid_element(i)) ct_dv[i] = 0.0f;\n"
     << "}\n"
     << "for (int q0 = 0; q0 < N; q0 += 32) {\n";
  if (!direct_pack4) {
    ss << "  #pragma unroll\n"
       << "  for (int it = 0; it < 2; ++it) {\n"
       << "    const int e = int(tid) + it * 128, qi = e >> 3, di = (e & 7) * 4, gq = q0 + qi;\n"
       << "    *(threadgroup bf16x4*)(Q_s + qi * 32 + di) = (gq < N) ? *(const device bf16x4*)(Qp + long(gq) * ld + di) : bf16x4(bf16(0.0f));\n"
       << "    *(threadgroup bf16x4*)(G_s + qi * 32 + di) = (gq < N) ? *(const device bf16x4*)(Gp + long(gq) * hd + di) : bf16x4(bf16(0.0f));\n"
       << "  }\n"
       << "  if (tid < 32u) {\n"
       << "    int gq = q0 + int(tid);\n"
       << "    if (gq < N) { float2 lv = *(const device float2*)(Lp + 2 * gq); L_lm_s[tid] = to_lm_l2(lv.x); L_li_s[tid] = lv.y; D_s[tid] = Dp[gq]; }\n"
       << "    else { L_lm_s[tid] = kLoL2; L_li_s[tid] = 0.0f; D_s[tid] = 0.0f; }\n"
       << "  }\n"
       << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "  if (k_active) {\n"
       << "    auto ct_st = op_s.get_destination_cooperative_tensor<decltype(tK_all), decltype(tQ_tg), float>();\n"
       << "    auto ct_dpt = op_s.get_destination_cooperative_tensor<decltype(tV_all), decltype(tG_tg), float>();\n"
       << "    if (k_full) {\n"
       << "      op_s.run(ct_k, tQ_tg, ct_st);\n"
       << "      op_s.run(ct_v, tG_tg, ct_dpt);\n"
       << "    } else {\n"
       << "      auto tK = tK_all.slice(k_col, k0);\n"
       << "      auto tV = tV_all.slice(v_col, k0);\n"
       << "      op_s.run(tK, tQ_tg, ct_st);\n"
       << "      op_s.run(tV, tG_tg, ct_dpt);\n"
       << "    }\n"
       << "    #pragma unroll\n"
       << "    for (uint16_t i = 0; i < ct_st.get_capacity(); ++i) {\n"
       << "      if (ct_st.is_valid_element(i)) {\n"
       << "        auto ids = ct_st.get_multidimensional_index(i);\n"
       << "        int lc = int(ids[0]), lr = int(ids[1]);\n"
       << "        int kr = k0 + lr, cq = q0 + lc;\n"
       << "        float pv = 0.0f, dsv = 0.0f;\n"
       << "        if (kr < N && cq < N) {\n"
       << "          float li = L_li_s[lc];\n"
       << "          if (li > 0.0f) {\n"
       << "            float z = fma(ct_st[i], kLog2E, fma(float(btp[long(kr) * long(N) + long(cq)]), kLog2E, float(mp[kr]) * kLog2E));\n"
       << "            float c = clamp(z, kLoL2, kHiL2);\n"
       << "            float cd = (z > kLoL2 && z < kHiL2) ? 1.0f : ((z == kLoL2 || z == kHiL2) ? 0.5f : 0.0f);\n"
       << "            pv = fast::exp2(c - L_lm_s[lc]) * li;\n"
       << "            dsv = pv * (ct_dpt[i] - D_s[lc]) * cd;\n"
       << "          }\n"
       << "        }\n"
       << "        pt_sg[lr * 32 + lc] = bfloat(pv);\n"
       << "        dst_sg[lr * 32 + lc] = bfloat(dsv);\n"
       << "      }\n"
       << "    }\n"
       << "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "    op_acc.run(tPt_tg, tG_tg, ct_dv);\n"
       << "    op_acc.run(tDst_tg, tQ_tg, ct_dk);\n"
       << "  }\n"
       << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
  } else {
    ss << "  const bool q_full = (q0 + 32 <= N);\n"
       << "  auto ct_st = op_s.get_destination_cooperative_tensor<decltype(tK_all), decltype(tQ_dev), float>();\n"
       << "  auto ct_dpt = op_s.get_destination_cooperative_tensor<decltype(tV_all), decltype(tG_dev), float>();\n"
       << "  if (k_full && q_full) {\n"
       << "    auto tQ = tQ_dev.slice<32, 32>(h * 32, q0);\n"
       << "    auto tG = tG_dev.slice<32, 32>(h * 32, q0);\n"
       << "    op_s.run(ct_k, tQ, ct_st);\n"
       << "    op_s.run(ct_v, tG, ct_dpt);\n"
       << "  } else if (k_full) {\n"
       << "    auto tQ = tQ_dev.slice(h * 32, q0);\n"
       << "    auto tG = tG_dev.slice(h * 32, q0);\n"
       << "    op_s.run(ct_k, tQ, ct_st);\n"
       << "    op_s.run(ct_v, tG, ct_dpt);\n"
       << "  } else {\n"
       << "    auto tK = tK_all.slice(k_col, k0);\n"
       << "    auto tV = tV_all.slice(v_col, k0);\n"
       << "    auto tQ = tQ_dev.slice(h * 32, q0);\n"
       << "    auto tG = tG_dev.slice(h * 32, q0);\n"
       << "    op_s.run(tK, tQ, ct_st);\n"
       << "    op_s.run(tV, tG, ct_dpt);\n"
       << "  }\n"
       << "  #pragma unroll\n"
       << "  for (uint16_t i = 0; i < ct_st.get_capacity(); ++i) {\n"
       << "    if (ct_st.is_valid_element(i)) {\n"
       << "      auto ids = ct_st.get_multidimensional_index(i);\n"
       << "      int lc = int(ids[0]), lr = int(ids[1]);\n"
       << "      int kr = k0 + lr, cq = q0 + lc;\n"
       << "      float pv = 0.0f, dsv = 0.0f;\n"
       << "      if (kr < N && cq < N) {\n"
       << "        float li = Lp[2 * cq + 1];\n"
       << "        if (li > 0.0f) {\n"
       << "          float lm = to_lm_l2(Lp[2 * cq]);\n"
       << "          float z = fma(ct_st[i], kLog2E, fma(float(btp[long(kr) * long(N) + long(cq)]), kLog2E, float(mp[kr]) * kLog2E));\n"
       << "          float c = clamp(z, kLoL2, kHiL2);\n"
       << "          float cd = (z > kLoL2 && z < kHiL2) ? 1.0f : ((z == kLoL2 || z == kHiL2) ? 0.5f : 0.0f);\n"
       << "          pv = fast::exp2(c - lm) * li;\n"
       << "          dsv = pv * (ct_dpt[i] - Dp[cq]) * cd;\n"
       << "        }\n"
       << "      }\n"
       << "      pt_sg[lr * 32 + lc] = bfloat(pv);\n"
       << "      dst_sg[lr * 32 + lc] = bfloat(dsv);\n"
       << "    }\n"
       << "  }\n"
       << "  simdgroup_barrier(mem_flags::mem_threadgroup);\n"
       << "  if (q_full) {\n"
       << "    auto tQ = tQ_dev.slice<32, 32>(h * 32, q0);\n"
       << "    auto tG = tG_dev.slice<32, 32>(h * 32, q0);\n"
       << "    op_acc.run(tPt_tg, tG, ct_dv);\n"
       << "    op_acc.run(tDst_tg, tQ, ct_dk);\n"
       << "  } else {\n"
       << "    auto tQ = tQ_dev.slice(h * 32, q0);\n"
       << "    auto tG = tG_dev.slice(h * 32, q0);\n"
       << "    op_acc.run(tPt_tg, tG, ct_dv);\n"
       << "    op_acc.run(tDst_tg, tQ, ct_dk);\n"
       << "  }\n"
       << "  simdgroup_barrier(mem_flags::mem_threadgroup);\n";
  }
  ss << "}\n"
     << "if (k_active) {\n"
     << "  #pragma unroll\n"
     << "  for (uint16_t i = 0; i < ct_dk.get_capacity(); ++i) {\n"
     << "    if (ct_dk.is_valid_element(i)) {\n"
     << "      auto ids = ct_dk.get_multidimensional_index(i);\n"
     << "      int gr = k0 + int(ids[1]), dc = int(ids[0]);\n"
     << "      if (gr < N) dKp[long(gr) * " << (direct_pack4 ? "ld" : "hd") << " + dc] = bf16(ct_dk[i]);\n"
     << "    }\n"
     << "  }\n"
     << "  #pragma unroll\n"
     << "  for (uint16_t i = 0; i < ct_dv.get_capacity(); ++i) {\n"
     << "    if (ct_dv.is_valid_element(i)) {\n"
     << "      auto ids = ct_dv.get_multidimensional_index(i);\n"
     << "      int gr = k0 + int(ids[1]), dc = int(ids[0]);\n"
     << "      if (gr < N) dVp[long(gr) * " << (direct_pack4 ? "ld" : "hd") << " + dc] = bf16(ct_dv[i]);\n"
     << "    }\n"
     << "  }\n"
     << "}\n";
  return ss.str();
}

std::string MakeNaxDirectPack4V5Tensor32Body(int bg_warps, bool batched, bool interleave_t) {
  const int smem_vec4s = (bg_warps * 512) / 4;
  std::ostringstream ss;
  ss << "threadgroup float4 ds_smem4[" << smem_vec4s << "];\n"
     << "threadgroup bfloat ds_bf16_s[" << (bg_warps * 512) << "];\n";
  if (batched && interleave_t) {
    ss << "const int B_top = QKVG_shape[1];\n"
       << "const int gz_dkv_t = (B_top + " << (bg_warps - 1) << ") / " << bg_warps << ";\n"
       << "const int gz_dq_t = int(SLABS);\n"
       << "const int gz_per_t = gz_dq_t + gz_dkv_t;\n"
       << "const int tg_z_top = int(threadgroup_position_in_grid.z);\n"
       << "const int t_grp = tg_z_top / gz_per_t;\n"
       << "const int z_in_t = tg_z_top - t_grp * gz_per_t;\n"
       << "if (z_in_t < gz_dq_t) {\n"
       << MakeBwdDqV5Tensor32Body(/*qkvg=*/true, bg_warps, /*batched=*/true,
                                 /*direct_pack4=*/true, /*fuse_drow=*/false,
                                 /*emit_smem_decl=*/false, /*interleave_t=*/true)
       << "} else {\n"
       << MakeBwdDkvV5Tensor32Body(/*qkvg=*/true, /*batched=*/true,
                                  /*direct_pack4=*/true, bg_warps,
                                  /*interleave_t=*/true)
       << "}\n";
    return ss.str();
  }
  if (batched) {
    ss << "const int T_top = QKVG_shape[0];\n";
  }
  ss << "const int gz_dq = " << (batched ? "(T_top * int(SLABS))" : "int(SLABS)") << ";\n"
     << "const int tg_z_top = int(threadgroup_position_in_grid.z);\n"
     << "if (tg_z_top < gz_dq) {\n"
     << MakeBwdDqV5Tensor32Body(/*qkvg=*/true, bg_warps, batched,
                               /*direct_pack4=*/true, /*fuse_drow=*/false,
                               /*emit_smem_decl=*/false, /*interleave_t=*/false)
     << "} else {\n"
     << MakeBwdDkvV5Tensor32Body(/*qkvg=*/true, batched,
                                /*direct_pack4=*/true, bg_warps,
                                /*interleave_t=*/false)
     << "}\n";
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
  int s_exp = clamp(3 - e_max, -100, 100);
  float sc = as_type<float>(uint(127 + s_exp) << 23);
  float inv_sc = as_type<float>(uint(127 - s_exp) << 23);
  return float2(sc, inv_sc);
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
     << "    device bf16* dqp_row = dQp + long(q_row) * " << (direct_pack4 ? "ld" : "hd") << ";\n";
  if (direct_pack4) {
    ss << "    device bf16* dgp_row = dGp + long(q_row) * ld;\n"
       << "    const device bf16* dgsrc_row = dGatep + long(q_row) * hd;\n";
  }
  ss << "    LF_UNROLL for (int c = 0; c < DF; ++c) {\n"
     << "      thread auto& dqe = dqf[c].thread_elements();\n"
     << "      const int d = c * 8 + sn;\n";
  if (use_bfloat) {
    ss << "      *(device bf16x2*)(dqp_row + d) = bf16x2(bf16(dqe[0]), bf16(dqe[1]));\n";
  } else {
    ss << "      *(device bf16x2*)(dqp_row + d) = bf16x2(bf16(dqe[0] * inv_g_scale), bf16(dqe[1] * inv_g_scale));\n";
  }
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
  if (emit_smem_decl) {
    ss << "threadgroup mat_t smem[32 * LD];\n";
    if (!use_bfloat) {
      ss << "threadgroup float gmax_smem[4];\n";
    }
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
  if (!use_bfloat) {
    ss << "threadgroup float gmax_smem[4];\n";
  }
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
        MakeBwdDqBody(D, false, /*db_o_n2=*/true, /*bg_warps=*/4, /*dbuf=*/false),
        kNaxHeader, true, false);
    ks->dq_legacy = mx::fast::metal_kernel(
        "fbc_nax_flash_dq" + suf,
        {"Q", "K", "V", "G", "L", "D", "mask", "bias"}, {"dQ", "dBpart"},
        MakeBwdDqBody(D, false, /*db_o_n2=*/false, /*bg_warps=*/4, /*dbuf=*/false),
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
        MakeBwdDqBody(D, true, /*db_o_n2=*/true, /*bg_warps=*/4, /*dbuf=*/false),
        kNaxHeader, true, false);
    ks->dq_legacy = mx::fast::metal_kernel(
        "fbc_nax_flash_dq" + suf,
        {"QKVG", "G", "L", "D", "mask", "bias"}, {"dQ", "dBpart"},
        MakeBwdDqBody(D, true, /*db_o_n2=*/false, /*bg_warps=*/4, /*dbuf=*/false),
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

const mx::fast::CustomKernelFunction& GetNaxDqOn2VariantKernel(
    int D, bool qkvg, int bg_warps, bool dbuf) {
  auto build = [](int d, bool q, int warps, bool use_dbuf) {
    const std::string tag = (warps == 8) ? "_w8" : (use_dbuf ? "_dbuf" : "");
    const std::string suf = (q ? "_qkvg_d" : "_d") + std::to_string(d);
    if (!q) {
      return new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
          "fbc_nax_flash_dq_on2" + tag + suf,
          {"Q", "K", "V", "G", "L", "D", "mask", "bias"}, {"dQ", "dBslab"},
          MakeBwdDqBody(d, false, /*db_o_n2=*/true, warps, use_dbuf),
          kNaxHeader, true, false));
    }
    return new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
        "fbc_nax_flash_dq_on2" + tag + suf,
        {"QKVG", "G", "L", "D", "mask", "bias"}, {"dQ", "dBslab"},
        MakeBwdDqBody(d, true, /*db_o_n2=*/true, warps, use_dbuf),
        kNaxHeader, true, false));
  };
  if (bg_warps == 8) {
    if (!qkvg && D == 32) { static auto* k = build(32, false, 8, false); return *k; }
    if (!qkvg && D == 16) { static auto* k = build(16, false, 8, false); return *k; }
    if (qkvg && D == 32)  { static auto* k = build(32, true, 8, false);  return *k; }
    if (qkvg && D == 16)  { static auto* k = build(16, true, 8, false);  return *k; }
  } else if (dbuf) {
    if (!qkvg && D == 32) { static auto* k = build(32, false, 4, true); return *k; }
    if (!qkvg && D == 16) { static auto* k = build(16, false, 4, true); return *k; }
    if (qkvg && D == 32)  { static auto* k = build(32, true, 4, true);  return *k; }
    if (qkvg && D == 16)  { static auto* k = build(16, true, 4, true);  return *k; }
  }
  return GetNaxKernels(D, qkvg).dq_on2;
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
        MakeBwdDqBody(D, false, /*db_o_n2=*/true, /*bg_warps=*/4, /*dbuf=*/false,
                      /*batched=*/true),
        kNaxHeader, true, false);
    ks->dq_legacy = mx::fast::metal_kernel(
        "fbc_nax_flash_dq" + suf,
        {"Q", "K", "V", "G", "L", "D", "mask", "bias"}, {"dQ", "dBpart"},
        MakeBwdDqBody(D, false, /*db_o_n2=*/false, /*bg_warps=*/4, /*dbuf=*/false,
                      /*batched=*/true),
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
        MakeBwdDqBody(D, true, /*db_o_n2=*/true, /*bg_warps=*/4, /*dbuf=*/false,
                      /*batched=*/true),
        kNaxHeader, true, false);
    ks->dq_legacy = mx::fast::metal_kernel(
        "fbc_nax_flash_dq" + suf,
        {"QKVG", "G", "L", "D", "mask", "bias"}, {"dQ", "dBpart"},
        MakeBwdDqBody(D, true, /*db_o_n2=*/false, /*bg_warps=*/4, /*dbuf=*/false,
                      /*batched=*/true),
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

const mx::fast::CustomKernelFunction& GetNaxDqOn2BatchedVariantKernel(
    int D, bool qkvg, int bg_warps, bool dbuf) {
  auto build = [](int d, bool q, int warps, bool use_dbuf) {
    const std::string tag = (warps == 8) ? "_w8" : (use_dbuf ? "_dbuf" : "");
    const std::string suf = "_batched" + std::string(q ? "_qkvg_d" : "_d") + std::to_string(d);
    if (!q) {
      return new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
          "fbc_nax_flash_dq_on2" + tag + suf,
          {"Q", "K", "V", "G", "L", "D", "mask", "bias"}, {"dQ", "dBslab"},
          MakeBwdDqBody(d, false, /*db_o_n2=*/true, warps, use_dbuf, /*batched=*/true),
          kNaxHeader, true, false));
    }
    return new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
        "fbc_nax_flash_dq_on2" + tag + suf,
        {"QKVG", "G", "L", "D", "mask", "bias"}, {"dQ", "dBslab"},
        MakeBwdDqBody(d, true, /*db_o_n2=*/true, warps, use_dbuf, /*batched=*/true),
        kNaxHeader, true, false));
  };
  if (bg_warps == 8) {
    if (!qkvg && D == 32) { static auto* k = build(32, false, 8, false); return *k; }
    if (!qkvg && D == 16) { static auto* k = build(16, false, 8, false); return *k; }
    if (qkvg && D == 32)  { static auto* k = build(32, true, 8, false);  return *k; }
    if (qkvg && D == 16)  { static auto* k = build(16, true, 8, false);  return *k; }
  } else if (dbuf) {
    if (!qkvg && D == 32) { static auto* k = build(32, false, 4, true); return *k; }
    if (!qkvg && D == 16) { static auto* k = build(16, false, 4, true); return *k; }
    if (qkvg && D == 32)  { static auto* k = build(32, true, 4, true);  return *k; }
    if (qkvg && D == 16)  { static auto* k = build(16, true, 4, true);  return *k; }
  }
  return GetNaxBatchedKernels(D, qkvg).dq_on2;
}

const mx::fast::CustomKernelFunction& GetNaxDirectPack4Kernel(
    int D, bool db_o_n2, int bg_warps, bool dbuf, bool batched, bool interleave_t = false) {
  auto build = [](int d, bool on2, int warps, bool use_dbuf, bool b, bool it) {
    const std::string tag = (on2 ? "_on2" : "_leg") +
                            std::string(warps == 8 ? "_w8" : (use_dbuf ? "_dbuf" : "")) +
                            (b ? (it ? "_batched_it" : "_batched") : "") + "_d" + std::to_string(d);
    const std::string out_db = on2 ? "dBslab" : "dBpart";
    return new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
        "fbc_nax_flash_qkvg_dqkv_direct" + tag,
        {"QKVG", "G", "L", "D", "mask", "bias", "biasT", "dGate"},
        {"dQKVG", out_db},
        MakeNaxDirectPack4Body(d, on2, warps, use_dbuf, b, it),
        kNaxHeader, true, false));
  };
  const int v = (bg_warps == 8) ? 2 : (dbuf ? 1 : 0);
  const int d_idx = (D == 32) ? 1 : ((D == 16) ? 0 : -1);
  if (d_idx < 0) {
    throw std::invalid_argument("metaljax flash_tri_attn supports only head_dim in {16, 32}");
  }
  static mx::fast::CustomKernelFunction* cache[2][2][3][3] = {};
  const int on2_i = db_o_n2 ? 1 : 0;
  const int b_mode = batched ? (interleave_t ? 2 : 1) : 0;
  const int vv = db_o_n2 ? v : 0;
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  auto*& slot = cache[d_idx][on2_i][vv][b_mode];
  if (!slot) {
    slot = build(D, db_o_n2, db_o_n2 ? bg_warps : kBgWarps, db_o_n2 && dbuf,
                 batched, batched && interleave_t);
  }
  return *slot;
}

// ----------------------------------------------------------------------------
// Wave 5 M5 NAX D=32 Kernel Registries (lazy compiled only when invoked on M5)
// ----------------------------------------------------------------------------

const mx::fast::CustomKernelFunction& GetDrowV5Kernel(int D, bool qkvg, bool batched) {
  auto build = [](int d, bool q, bool b) {
    const std::string suf = (b ? "_batched" : "") + std::string(q ? "_qkvg_d" : "_d") + std::to_string(d);
    if (!q) {
      return new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
          "fbc_nax_v5_flash_drow" + suf, {"G", "Y"}, {"D"},
          MakeBwdDrowV5Body(d, false, b), kNaxV5Header, true, false));
    }
    return new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
        "fbc_nax_v5_flash_drow" + suf, {"G_out", "Y_gated", "QKVG", "gb"},
        {"D", "G_attn", "dGate"}, MakeBwdDrowV5Body(d, true, b), kNaxV5Header, true, false));
  };
  const int d_idx = (D == 32) ? 1 : ((D == 16) ? 0 : -1);
  if (d_idx < 0) {
    throw std::invalid_argument("metaljax flash_tri_attn supports only head_dim in {16, 32}");
  }
  static mx::fast::CustomKernelFunction* cache[2][2][2] = {};
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  auto*& slot = cache[d_idx][qkvg ? 1 : 0][batched ? 1 : 0];
  if (!slot) slot = build(D, qkvg, batched);
  return *slot;
}

const mx::fast::CustomKernelFunction& GetNaxFwdV5Kernel(
    bool qkvg, bool batched, NaxV5MmaMode mode) {
  static mx::fast::CustomKernelFunction* cache[2][2][2] = {};
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  const int m_idx = (mode == NaxV5MmaMode::kTensor32) ? 1 : 0;
  auto*& slot = cache[qkvg ? 1 : 0][batched ? 1 : 0][m_idx];
  if (!slot) {
    const std::string tag = (m_idx ? "_t32" : "_f16") +
                            std::string(batched ? "_batched" : "") +
                            std::string(qkvg ? "_qkvg_d32" : "_d32");
    const std::string body = m_idx ? MakeFwdV5Tensor32Body(qkvg, batched)
                                   : MakeFwdV5Fast16Body(qkvg, batched);
    if (!qkvg) {
      slot = new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
          "fbc_nax_v5_flash_fwd" + tag, {"Q", "K", "V", "mask", "bias"}, {"Y", "L"},
          body, kNaxV5Header, true, false));
    } else {
      slot = new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
          "fbc_nax_v5_flash_fwd" + tag, {"QKVG", "gb", "mask", "bias"}, {"Y", "L"},
          body, kNaxV5Header, true, false));
    }
  }
  return *slot;
}

const mx::fast::CustomKernelFunction& GetNaxDqV5Kernel(
    bool qkvg, bool batched, int bg_warps, bool fuse_drow, NaxV5MmaMode mode) {
  static mx::fast::CustomKernelFunction* cache[2][2][2][2][2] = {};
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  const int w_idx = (bg_warps == 8) ? 1 : 0;
  const int m_idx = (mode == NaxV5MmaMode::kTensor32) ? 1 : 0;
  auto*& slot = cache[qkvg ? 1 : 0][batched ? 1 : 0][w_idx][fuse_drow ? 1 : 0][m_idx];
  if (!slot) {
    const std::string tag = (m_idx ? "_t32" : "_f16") +
                            std::string(w_idx ? "_w8" : "_w4") +
                            std::string(fuse_drow ? "_fd" : "") +
                            std::string(batched ? "_batched" : "") +
                            std::string(qkvg ? "_qkvg_d32" : "_d32");
    const std::string body =
        m_idx ? MakeBwdDqV5Tensor32Body(qkvg, w_idx ? 8 : 4, batched,
                                        /*direct_pack4=*/false, fuse_drow,
                                        /*emit_smem_decl=*/true, /*interleave_t=*/false)
              : MakeBwdDqV5Fast16Body(qkvg, w_idx ? 8 : 4, batched,
                                      /*direct_pack4=*/false, fuse_drow,
                                      /*emit_smem_decl=*/true, /*interleave_t=*/false);
    if (!qkvg) {
      if (fuse_drow) {
        slot = new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
            "fbc_nax_v5_flash_dq_on2" + tag,
            {"Q", "K", "V", "G", "Y", "L", "mask", "bias"}, {"dQ", "dBslab", "D"},
            body, kNaxV5Header, true, false));
      } else {
        slot = new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
            "fbc_nax_v5_flash_dq_on2" + tag,
            {"Q", "K", "V", "G", "L", "D", "mask", "bias"}, {"dQ", "dBslab"},
            body, kNaxV5Header, true, false));
      }
    } else {
      if (fuse_drow) {
        slot = new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
            "fbc_nax_v5_flash_dq_on2" + tag,
            {"QKVG", "gb", "Y_gated", "G_out", "L", "mask", "bias"},
            {"dQ", "dBslab", "D", "G_attn", "dGate"},
            body, kNaxV5Header, true, false));
      } else {
        slot = new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
            "fbc_nax_v5_flash_dq_on2" + tag,
            {"QKVG", "G", "L", "D", "mask", "bias"}, {"dQ", "dBslab"},
            body, kNaxV5Header, true, false));
      }
    }
  }
  return *slot;
}

const mx::fast::CustomKernelFunction& GetNaxDkvV5Kernel(
    bool qkvg, bool batched, NaxV5MmaMode mode) {
  static mx::fast::CustomKernelFunction* cache[2][2][2] = {};
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  const int m_idx = (mode == NaxV5MmaMode::kTensor32) ? 1 : 0;
  auto*& slot = cache[qkvg ? 1 : 0][batched ? 1 : 0][m_idx];
  if (!slot) {
    const std::string tag = (m_idx ? "_t32" : "_f16") +
                            std::string(batched ? "_batched" : "") +
                            std::string(qkvg ? "_qkvg_d32" : "_d32");
    const std::string body =
        m_idx ? MakeBwdDkvV5Tensor32Body(qkvg, batched, /*direct_pack4=*/false,
                                         kDkvWarps, /*interleave_t=*/false)
              : MakeBwdDkvV5Fast16Body(qkvg, batched, /*direct_pack4=*/false,
                                       kDkvWarps, /*interleave_t=*/false);
    if (!qkvg) {
      slot = new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
          "fbc_nax_v5_flash_dkv" + tag,
          {"Q", "K", "V", "G", "L", "D", "mask", "biasT"}, {"dK", "dV"},
          body, kNaxV5Header, true, false));
    } else {
      slot = new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
          "fbc_nax_v5_flash_dkv" + tag,
          {"QKVG", "G", "L", "D", "mask", "biasT"}, {"dK", "dV"},
          body, kNaxV5Header, true, false));
    }
  }
  return *slot;
}

const mx::fast::CustomKernelFunction& GetNaxDirectPack4V5Kernel(
    int bg_warps, bool batched, bool interleave_t, NaxV5MmaMode mode) {
  static mx::fast::CustomKernelFunction* cache[2][3][2] = {};
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  const int w_idx = (bg_warps == 8) ? 1 : 0;
  const int b_mode = batched ? (interleave_t ? 2 : 1) : 0;
  const int m_idx = (mode == NaxV5MmaMode::kTensor32) ? 1 : 0;
  auto*& slot = cache[w_idx][b_mode][m_idx];
  if (!slot) {
    const std::string tag = (m_idx ? "_t32" : "_f16") +
                            std::string(w_idx ? "_w8" : "_w4") +
                            (batched ? (interleave_t ? "_batched_it" : "_batched") : "") +
                            "_d32";
    const std::string body =
        m_idx ? MakeNaxDirectPack4V5Tensor32Body(w_idx ? 8 : 4, batched, batched && interleave_t)
              : MakeNaxDirectPack4V5Fast16Body(w_idx ? 8 : 4, batched, batched && interleave_t);
    slot = new mx::fast::CustomKernelFunction(mx::fast::metal_kernel(
        "fbc_nax_v5_flash_qkvg_dqkv_direct" + tag,
        {"QKVG", "G", "L", "D", "mask", "bias", "biasT", "dGate"},
        {"dQKVG", "dBslab"},
        body, kNaxV5Header, true, false));
  }
  return *slot;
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
  const std::string dt = use_bfloat ? "_bf16" : "_fp16";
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
    const std::string tag = (use_bfloat ? "_bf16" : "_fp16") +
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

bool FlashV5NaxEnabled() {
  return EnvFlagDefault("METALJAX_FLASH_V5_NAX", false);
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
    if (D == 32 && FlashV5NaxEnabled()) {
      const NaxV5MmaMode mma_mode = ResolveNaxV5MmaMode();
      const auto& kf = GetNaxFwdV5Kernel(/*qkvg=*/false, /*batched=*/false, mma_mode);
      const int BQ = (mma_mode == NaxV5MmaMode::kTensor32 ? 16 : 32) * kFwdWarps;
      const int nblocks = (N + BQ - 1) / BQ;
      outs = kf({Q, K, V, mask, bias}, {{B, N, H, D}, {B, H, N, 2}},
                {mx::bfloat16, mx::float32},
                {nblocks * kFwdWarps * 32, H, B}, {kFwdWarps * 32, 1, 1},
                {}, std::nullopt, false, {});
    } else {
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
  const DbMode db_mode = ResolveDbMode();
  const bool db_o_n2 = (db_mode == DbMode::kSlab);
  const NaxTileVariant tv = ResolveNaxTileVariant();
  const bool use_v5 = use_nax && D == 32 && db_o_n2 && FlashV5NaxEnabled();
  const int dq_warps =
      use_nax ? (use_v5 ? ResolveNaxV5DqWarps(tv, db_mode, /*direct_pack4=*/false, B, N)
                        : NaxDqWarps(tv, db_mode))
              : kBgWarps;
  const bool dq_dbuf = (use_nax && !use_v5) ? NaxDqDbuf(tv, db_mode) : false;
  const int nbg = (B + dq_warps - 1) / dq_warps;
  const long plane4 = (long(H) * long(N) * long(N) + 3) / 4;
  const int red_grid = static_cast<int>(((plane4 + 255) / 256) * 256);

  auto biasT = mx::contiguous(mx::swapaxes(bias, -1, -2));

  std::vector<mx::array> dq_db, dkv;
  if (use_v5) {
    const NaxV5MmaMode mma_mode = ResolveNaxV5MmaMode();
    const int nblocks = (N + 16 * kDkvWarps - 1) / (16 * kDkvWarps);
    const int nq16 = (N + 15) / 16;
    const int nslabs = ResolveDbSlabs(nq16, H, nbg);
    const auto& dq_k = GetNaxDqV5Kernel(/*qkvg=*/false, /*batched=*/false,
                                        dq_warps, /*fuse_drow=*/true, mma_mode);
    dq_db = dq_k({Q, K, V, G, Y, L, mask, bias},
                 {{B, N, H, D}, {nslabs, H, N, N}, {B, H, N}},
                 {mx::bfloat16, mx::float32, mx::float32},
                 {nq16 * dq_warps * 32, H, nslabs}, {dq_warps * 32, 1, 1},
                 {{"SLABS", nslabs}}, std::nullopt, false, {});
    const auto& dkv_k = GetNaxDkvV5Kernel(/*qkvg=*/false, /*batched=*/false, mma_mode);
    dkv = dkv_k({Q, K, V, G, L, dq_db[2], mask, biasT},
                {{B, N, H, D}, {B, N, H, D}},
                {mx::bfloat16, mx::bfloat16},
                {nblocks * kDkvWarps * 32, H, B}, {kDkvWarps * 32, 1, 1},
                {}, std::nullopt, false, {});
  } else {
    const int drow_tgs = (B * N * H + 7) / 8;
    auto Drow = GetDrowKernel(D, /*qkvg=*/false)(
        {G, Y}, {{B, H, N}}, {mx::float32},
        {drow_tgs * 256, 1, 1}, {256, 1, 1},
        {}, std::nullopt, false, {})[0];
    if (use_nax) {
      const auto& k = GetNaxKernels(D, /*qkvg=*/false);
      const int nblocks = (N + 16 * kDkvWarps - 1) / (16 * kDkvWarps);
      const int nq16 = (N + 15) / 16;
      if (db_o_n2) {
        const int nslabs = ResolveDbSlabs(nq16, H, nbg);
        const auto& dq_k = GetNaxDqOn2VariantKernel(D, /*qkvg=*/false, dq_warps, dq_dbuf);
        dq_db = dq_k({Q, K, V, G, L, Drow, mask, bias},
                     {{B, N, H, D}, {nslabs, H, N, N}},
                     {mx::bfloat16, mx::float32},
                     {nq16 * dq_warps * 32, H, nslabs}, {dq_warps * 32, 1, 1},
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
    if (D == 32 && FlashV5NaxEnabled()) {
      const NaxV5MmaMode mma_mode = ResolveNaxV5MmaMode();
      const auto& kf = GetNaxFwdV5Kernel(/*qkvg=*/true, /*batched=*/false, mma_mode);
      const int BQ = (mma_mode == NaxV5MmaMode::kTensor32 ? 16 : 32) * kFwdWarps;
      const int nblocks = (N + BQ - 1) / BQ;
      outs = kf({QKVG, gb, mask, bias}, {{B, N, H, D}, {B, H, N, 2}},
                {mx::bfloat16, mx::float32},
                {nblocks * kFwdWarps * 32, H, B}, {kFwdWarps * 32, 1, 1},
                {}, std::nullopt, false, {});
    } else {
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
  const NaxTileVariant tv = ResolveNaxTileVariant();
  const bool direct_pack4 = FlashDirectPack4Enabled(N, 1);
  const bool use_v5 = use_nax && D == 32 && db_o_n2 && FlashV5NaxEnabled();
  const int dq_warps =
      use_nax ? (use_v5 ? ResolveNaxV5DqWarps(tv, db_mode, direct_pack4, B, N)
                        : NaxDqWarps(tv, db_mode))
              : kBgWarps;
  const bool dq_dbuf = (use_nax && !use_v5) ? NaxDqDbuf(tv, db_mode) : false;
  const int nbg = (B + dq_warps - 1) / dq_warps;
  const long plane4 = (long(H) * long(N) * long(N) + 3) / 4;
  const int red_grid = static_cast<int>(((plane4 + 255) / 256) * 256);

  auto biasT = mx::contiguous(mx::swapaxes(bias, -1, -2));

  const auto& db_k = db_o_n2 ? GetDbF32Kernel() : GetDbBf16Kernel();
  const bool db_tiny = (long(H) * long(N) * long(N) < 8);
  if (use_v5 && !direct_pack4) {
    const NaxV5MmaMode mma_mode = ResolveNaxV5MmaMode();
    const int nblocks = (N + 16 * kDkvWarps - 1) / (16 * kDkvWarps);
    const int nq16 = (N + 15) / 16;
    const int nslabs = ResolveDbSlabs(nq16, H, nbg);
    const int pack_grid = ((M * (HD / 4) + 255) / 256) * 256;
    const auto& dq_k = GetNaxDqV5Kernel(/*qkvg=*/true, /*batched=*/false,
                                        dq_warps, /*fuse_drow=*/true, mma_mode);
    auto dq_db = dq_k({QKVG, gb, Y_gated, G_out, L, mask, bias},
                      {{B, N, H, D}, {nslabs, H, N, N}, {B, H, N}, {B, N, H, D}, {B, N, H, D}},
                      {mx::bfloat16, mx::float32, mx::float32, mx::bfloat16, mx::bfloat16},
                      {nq16 * dq_warps * 32, H, nslabs}, {dq_warps * 32, 1, 1},
                      {{"SLABS", nslabs}}, std::nullopt, false, {});
    const auto& dkv_k = GetNaxDkvV5Kernel(/*qkvg=*/true, /*batched=*/false, mma_mode);
    auto dkv = dkv_k({QKVG, dq_db[3], L, dq_db[2], mask, biasT},
                     {{B, N, H, D}, {B, N, H, D}},
                     {mx::bfloat16, mx::bfloat16},
                     {nblocks * kDkvWarps * 32, H, B}, {kDkvWarps * 32, 1, 1},
                     {}, std::nullopt, false, {});
    auto dBias =
        db_tiny
            ? mx::astype(mx::sum(dq_db[1], 0), mx::bfloat16)
            : db_k({dq_db[1]}, {{H, N, N}}, {mx::bfloat16},
                   {red_grid, 1, 1}, {256, 1, 1},
                   {}, std::nullopt, false, {})[0];
    auto dQKVG_flat = GetPack4Kernel()(
        {mx::reshape(dq_db[0], {M, HD}), mx::reshape(dkv[0], {M, HD}),
         mx::reshape(dkv[1], {M, HD}), mx::reshape(dq_db[4], {M, HD})},
        {{M, 4 * HD}}, {mx::bfloat16},
        {pack_grid, 1, 1}, {256, 1, 1},
        {}, std::nullopt, false, {})[0];
    return {CastIfNeeded(mx::reshape(dQKVG_flat, {B, N, 4, H, D}), q_dt),
            CastIfNeeded(dBias, bias_dt)};
  }

  std::vector<mx::array> dg;
  if (use_v5) {
    const int drow_tgs = (B * N * H + 31) / 32;  // D=32: 8 threads/row, 32 rows/TG
    dg = GetDrowV5Kernel(D, /*qkvg=*/true, /*batched=*/false)(
        {G_out, Y_gated, QKVG, gb},
        {{B, H, N}, {B, N, H, D}, {B, N, H, D}},
        {mx::float32, mx::bfloat16, mx::bfloat16},
        {drow_tgs * 256, 1, 1}, {256, 1, 1},
        {}, std::nullopt, false, {});
  } else {
    const int drow_tgs = (B * N * H + 7) / 8;
    dg = GetDrowKernel(D, /*qkvg=*/true)(
        {G_out, Y_gated, QKVG, gb},
        {{B, H, N}, {B, N, H, D}, {B, N, H, D}},
        {mx::float32, mx::bfloat16, mx::bfloat16},
        {drow_tgs * 256, 1, 1}, {256, 1, 1},
        {}, std::nullopt, false, {});
  }

  if (direct_pack4) {
    std::vector<mx::array> combined;
    if (use_nax) {
      const int nq16 = (N + 15) / 16;
      const int nslabs = db_o_n2 ? ResolveDbSlabs(nq16, H, nbg) : nbg;
      const int gz_dq = nslabs;
      const int gz_dkv = nbg;
      std::vector<std::pair<std::string, mx::fast::TemplateArg>> tpl;
      if (db_o_n2) tpl.push_back({"SLABS", nslabs});
      const auto& ck =
          use_v5 ? GetNaxDirectPack4V5Kernel(dq_warps, /*batched=*/false,
                                             /*interleave_t=*/false, ResolveNaxV5MmaMode())
                 : GetNaxDirectPack4Kernel(D, db_o_n2, dq_warps, dq_dbuf, /*batched=*/false);
      combined = ck({QKVG, dg[1], L, dg[0], mask, bias, biasT, dg[2]},
                    {{B, N, 4, H, D}, {nslabs, H, N, N}},
                    {mx::bfloat16, db_o_n2 ? mx::float32 : mx::bfloat16},
                    {nq16 * dq_warps * 32, H, gz_dq + gz_dkv},
                    {dq_warps * 32, 1, 1},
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
      const int nslabs = ResolveDbSlabs(nq16, H, nbg);
      const auto& dq_k = GetNaxDqOn2VariantKernel(D, /*qkvg=*/true, dq_warps, dq_dbuf);
      dq_db = dq_k({QKVG, dg[1], L, dg[0], mask, bias},
                   {{B, N, H, D}, {nslabs, H, N, N}},
                   {mx::bfloat16, mx::float32},
                   {nq16 * dq_warps * 32, H, nslabs}, {dq_warps * 32, 1, 1},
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
    if (D == 32 && FlashV5NaxEnabled()) {
      const NaxV5MmaMode mma_mode = ResolveNaxV5MmaMode();
      const auto& kf = GetNaxFwdV5Kernel(/*qkvg=*/false, /*batched=*/true, mma_mode);
      const int BQ = (mma_mode == NaxV5MmaMode::kTensor32 ? 16 : 32) * kFwdWarps;
      const int nblocks = (N + BQ - 1) / BQ;
      outs = kf({Q, K, V, mask, bias}, {{T, B, N, H, D}, {T, B, H, N, 2}},
                {mx::bfloat16, mx::float32},
                {nblocks * kFwdWarps * 32, H, tb_total}, {kFwdWarps * 32, 1, 1},
                {}, std::nullopt, false, {});
    } else {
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
  const DbMode db_mode = ResolveDbMode();
  const bool db_o_n2 = (db_mode == DbMode::kSlab);
  const NaxTileVariant tv = ResolveNaxTileVariant();
  const bool use_v5 = use_nax && D == 32 && db_o_n2 && FlashV5NaxEnabled();
  const int dq_warps =
      use_nax ? (use_v5 ? ResolveNaxV5DqWarps(tv, db_mode, /*direct_pack4=*/false, B, N)
                        : NaxDqWarps(tv, db_mode))
              : kBgWarps;
  const bool dq_dbuf = (use_nax && !use_v5) ? NaxDqDbuf(tv, db_mode) : false;
  const int nbg = (B + dq_warps - 1) / dq_warps;
  const int tb_total = T * B;
  const long plane4 = (long(H) * long(N) * long(N) + 3) / 4;
  const int red_grid = static_cast<int>(((plane4 + 255) / 256) * 256);

  auto biasT = mx::contiguous(mx::swapaxes(bias, -1, -2));

  std::vector<mx::array> dq_db, dkv;
  if (use_v5) {
    const NaxV5MmaMode mma_mode = ResolveNaxV5MmaMode();
    const int nblocks = (N + 16 * kDkvWarps - 1) / (16 * kDkvWarps);
    const int nq16 = (N + 15) / 16;
    const int nslabs = ResolveDbSlabs(nq16, H, nbg, T);
    const auto& dq_k = GetNaxDqV5Kernel(/*qkvg=*/false, /*batched=*/true,
                                        dq_warps, /*fuse_drow=*/true, mma_mode);
    dq_db = dq_k({Q, K, V, G, Y, L, mask, bias},
                 {{T, B, N, H, D}, {T, nslabs, H, N, N}, {T, B, H, N}},
                 {mx::bfloat16, mx::float32, mx::float32},
                 {nq16 * dq_warps * 32, H, T * nslabs}, {dq_warps * 32, 1, 1},
                 {{"SLABS", nslabs}}, std::nullopt, false, {});
    const auto& dkv_k = GetNaxDkvV5Kernel(/*qkvg=*/false, /*batched=*/true, mma_mode);
    dkv = dkv_k({Q, K, V, G, L, dq_db[2], mask, biasT},
                {{T, B, N, H, D}, {T, B, N, H, D}},
                {mx::bfloat16, mx::bfloat16},
                {nblocks * kDkvWarps * 32, H, tb_total}, {kDkvWarps * 32, 1, 1},
                {}, std::nullopt, false, {});
  } else {
    const long drow_tgs = (long(tb_total) * long(N) * long(H) + 7) / 8;
    auto Drow = GetDrowKernel(D, /*qkvg=*/false, /*batched=*/true)(
        {G, Y}, {{T, B, H, N}}, {mx::float32},
        {static_cast<int>(drow_tgs * 256), 1, 1}, {256, 1, 1},
        {}, std::nullopt, false, {})[0];
    if (use_nax) {
      const auto& k = GetNaxBatchedKernels(D, /*qkvg=*/false);
      const int nblocks = (N + 16 * kDkvWarps - 1) / (16 * kDkvWarps);
      const int nq16 = (N + 15) / 16;
      if (db_o_n2) {
        const int nslabs = ResolveDbSlabs(nq16, H, nbg, T);
        const auto& dq_k = GetNaxDqOn2BatchedVariantKernel(D, /*qkvg=*/false, dq_warps, dq_dbuf);
        dq_db = dq_k({Q, K, V, G, L, Drow, mask, bias},
                     {{T, B, N, H, D}, {T, nslabs, H, N, N}},
                     {mx::bfloat16, mx::float32},
                     {nq16 * dq_warps * 32, H, T * nslabs}, {dq_warps * 32, 1, 1},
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
    if (D == 32 && FlashV5NaxEnabled()) {
      const NaxV5MmaMode mma_mode = ResolveNaxV5MmaMode();
      const auto& kf = GetNaxFwdV5Kernel(/*qkvg=*/true, /*batched=*/true, mma_mode);
      const int BQ = (mma_mode == NaxV5MmaMode::kTensor32 ? 16 : 32) * kFwdWarps;
      const int nblocks = (N + BQ - 1) / BQ;
      outs = kf({QKVG, gb, mask, bias}, {{T, B, N, H, D}, {T, B, H, N, 2}},
                {mx::bfloat16, mx::float32},
                {nblocks * kFwdWarps * 32, H, tb_total}, {kFwdWarps * 32, 1, 1},
                {}, std::nullopt, false, {});
    } else {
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
  const NaxTileVariant tv = ResolveNaxTileVariant();
  const bool direct_pack4 = FlashDirectPack4Enabled(N, T);
  const bool use_v5 = use_nax && D == 32 && db_o_n2 && FlashV5NaxEnabled();
  const int dq_warps =
      use_nax ? (use_v5 ? ResolveNaxV5DqWarps(tv, db_mode, direct_pack4, B, N)
                        : NaxDqWarps(tv, db_mode))
              : kBgWarps;
  const bool dq_dbuf = (use_nax && !use_v5) ? NaxDqDbuf(tv, db_mode) : false;
  const int nbg = (B + dq_warps - 1) / dq_warps;
  const long plane4 = (long(H) * long(N) * long(N) + 3) / 4;
  const int red_grid = static_cast<int>(((plane4 + 255) / 256) * 256);

  auto biasT = mx::contiguous(mx::swapaxes(bias, -1, -2));

  const auto& db_k = db_o_n2 ? GetDbF32BatchedKernel() : GetDbBf16BatchedKernel();
  const bool db_tiny = (long(H) * long(N) * long(N) < 8);
  if (use_v5 && !direct_pack4) {
    const NaxV5MmaMode mma_mode = ResolveNaxV5MmaMode();
    const int nblocks = (N + 16 * kDkvWarps - 1) / (16 * kDkvWarps);
    const int nq16 = (N + 15) / 16;
    const int nslabs = ResolveDbSlabs(nq16, H, nbg, T);
    const int pack_grid = ((M * (HD / 4) + 255) / 256) * 256;
    const auto& dq_k = GetNaxDqV5Kernel(/*qkvg=*/true, /*batched=*/true,
                                        dq_warps, /*fuse_drow=*/true, mma_mode);
    auto dq_db = dq_k({QKVG, gb, Y_gated, G_out, L, mask, bias},
                      {{T, B, N, H, D}, {T, nslabs, H, N, N}, {T, B, H, N}, {T, B, N, H, D}, {T, B, N, H, D}},
                      {mx::bfloat16, mx::float32, mx::float32, mx::bfloat16, mx::bfloat16},
                      {nq16 * dq_warps * 32, H, T * nslabs}, {dq_warps * 32, 1, 1},
                      {{"SLABS", nslabs}}, std::nullopt, false, {});
    const auto& dkv_k = GetNaxDkvV5Kernel(/*qkvg=*/true, /*batched=*/true, mma_mode);
    auto dkv = dkv_k({QKVG, dq_db[3], L, dq_db[2], mask, biasT},
                     {{T, B, N, H, D}, {T, B, N, H, D}},
                     {mx::bfloat16, mx::bfloat16},
                     {nblocks * kDkvWarps * 32, H, tb_total}, {kDkvWarps * 32, 1, 1},
                     {}, std::nullopt, false, {});
    auto dBias =
        db_tiny
            ? mx::astype(mx::sum(dq_db[1], 1), mx::bfloat16)
            : db_k({dq_db[1]}, {{T, H, N, N}}, {mx::bfloat16},
                   {red_grid, T, 1}, {256, 1, 1},
                   {}, std::nullopt, false, {})[0];
    auto dQKVG_flat = GetPack4Kernel()(
        {mx::reshape(dq_db[0], {M, HD}), mx::reshape(dkv[0], {M, HD}),
         mx::reshape(dkv[1], {M, HD}), mx::reshape(dq_db[4], {M, HD})},
        {{M, 4 * HD}}, {mx::bfloat16},
        {pack_grid, 1, 1}, {256, 1, 1},
        {}, std::nullopt, false, {})[0];
    return {CastIfNeeded(mx::reshape(dQKVG_flat, {T, B, N, 4, H, D}), q_dt),
            CastIfNeeded(dBias, bias_dt)};
  }

  std::vector<mx::array> dg;
  if (use_v5) {
    const long drow_tgs = (long(tb_total) * long(N) * long(H) + 31) / 32;  // D=32: 8 threads/row, 32 rows/TG
    dg = GetDrowV5Kernel(D, /*qkvg=*/true, /*batched=*/true)(
        {G_out, Y_gated, QKVG, gb},
        {{T, B, H, N}, {T, B, N, H, D}, {T, B, N, H, D}},
        {mx::float32, mx::bfloat16, mx::bfloat16},
        {static_cast<int>(drow_tgs * 256), 1, 1}, {256, 1, 1},
        {}, std::nullopt, false, {});
  } else {
    const long drow_tgs = (long(tb_total) * long(N) * long(H) + 7) / 8;
    dg = GetDrowKernel(D, /*qkvg=*/true, /*batched=*/true)(
        {G_out, Y_gated, QKVG, gb},
        {{T, B, H, N}, {T, B, N, H, D}, {T, B, N, H, D}},
        {mx::float32, mx::bfloat16, mx::bfloat16},
        {static_cast<int>(drow_tgs * 256), 1, 1}, {256, 1, 1},
        {}, std::nullopt, false, {});
  }

  if (direct_pack4) {
    std::vector<mx::array> combined;
    if (use_nax) {
      const int nq16 = (N + 15) / 16;
      const int nslabs = db_o_n2 ? ResolveDbSlabs(nq16, H, nbg, T) : nbg;
      const bool interleave_t = BatchedInterleaveEnabled();
      const int gz_total = interleave_t
                               ? (T * (nslabs + nbg))
                               : (T * nslabs + (tb_total + dq_warps - 1) / dq_warps);
      std::vector<std::pair<std::string, mx::fast::TemplateArg>> tpl;
      if (db_o_n2) tpl.push_back({"SLABS", nslabs});
      const auto& ck =
          use_v5 ? GetNaxDirectPack4V5Kernel(dq_warps, /*batched=*/true,
                                             interleave_t, ResolveNaxV5MmaMode())
                 : GetNaxDirectPack4Kernel(D, db_o_n2, dq_warps, dq_dbuf,
                                           /*batched=*/true, interleave_t);
      combined = ck({QKVG, dg[1], L, dg[0], mask, bias, biasT, dg[2]},
                    {{T, B, N, 4, H, D}, {T, nslabs, H, N, N}},
                    {mx::bfloat16, db_o_n2 ? mx::float32 : mx::bfloat16},
                    {nq16 * dq_warps * 32, H, gz_total},
                    {dq_warps * 32, 1, 1},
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
      const int nslabs = ResolveDbSlabs(nq16, H, nbg, T);
      const auto& dq_k = GetNaxDqOn2BatchedVariantKernel(D, /*qkvg=*/true, dq_warps, dq_dbuf);
      dq_db = dq_k({QKVG, dg[1], L, dg[0], mask, bias},
                   {{T, B, N, H, D}, {T, nslabs, H, N, N}},
                   {mx::bfloat16, mx::float32},
                   {nq16 * dq_warps * 32, H, T * nslabs}, {dq_warps * 32, 1, 1},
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

}  // namespace metaljax

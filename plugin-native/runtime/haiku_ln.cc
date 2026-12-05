// Fused 1-dispatch Metal LayerNorm forward + backward matching Haiku's
// two-pass FP32 variance E[(x - mean)^2] for bfloat16 and float32 inputs.
#include "haiku_ln.h"

#include <mutex>
#include <sstream>
#include <string>

#include "mlx/fast.h"

namespace metaljax {
namespace {

namespace mx = mlx::core;

const std::string kLnHeader = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
using bf16 = bfloat16_t;
)MSL";

mx::fast::CustomKernelFunction BuildFwdKernel(bool is_bf16) {
  const std::string T = is_bf16 ? "bf16" : "float";
  std::ostringstream ss;
  ss << "const uint M = uint(x_shape[0]);\n"
     << "const uint C = uint(x_shape[1]);\n"
     << "const uint row = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;\n"
     << "if (row >= M) return;\n"
     << "const uint lane = thread_index_in_simdgroup;\n"
     << "const float eps_val = eps[0];\n"
     << "const device " << T << "* xr = x + ulong(row) * ulong(C);\n"
     << "device " << T << "* yr = y + ulong(row) * ulong(C);\n"
     << "if (C == 128) {\n"
     << "  const uint j = lane * 4;\n"
     << "  float v0 = float(xr[j + 0]), v1 = float(xr[j + 1]), v2 = float(xr[j + 2]), v3 = float(xr[j + 3]);\n"
     << "  float mean = simd_sum((v0 + v1) + (v2 + v3)) * (1.0f / 128.0f);\n"
     << "  float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean, d3 = v3 - mean;\n"
     << "  float var = simd_sum((d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3)) * (1.0f / 128.0f);\n"
     << "  float rstd = rsqrt(var + eps_val);\n"
     << "  yr[j + 0] = " << T << "(d0 * rstd * scale[j + 0] + offset[j + 0]);\n"
     << "  yr[j + 1] = " << T << "(d1 * rstd * scale[j + 1] + offset[j + 1]);\n"
     << "  yr[j + 2] = " << T << "(d2 * rstd * scale[j + 2] + offset[j + 2]);\n"
     << "  yr[j + 3] = " << T << "(d3 * rstd * scale[j + 3] + offset[j + 3]);\n"
     << "  if (lane == 0) { stats[ulong(row) * 2 + 0] = mean; stats[ulong(row) * 2 + 1] = rstd; }\n"
     << "  return;\n"
     << "}\n"
     << "if (C <= 512) {\n"
     << "  float vx[16];\n"
     << "  float s = 0.0f;\n"
     << "  uint k = 0;\n"
     << "  for (uint j = lane; j < C; j += 32, ++k) { float v = float(xr[j]); vx[k] = v; s += v; }\n"
     << "  float mean = simd_sum(s) / float(C);\n"
     << "  float vs = 0.0f;\n"
     << "  k = 0;\n"
     << "  for (uint j = lane; j < C; j += 32, ++k) { float d = vx[k] - mean; vx[k] = d; vs += d * d; }\n"
     << "  float rstd = rsqrt(simd_sum(vs) / float(C) + eps_val);\n"
     << "  k = 0;\n"
     << "  for (uint j = lane; j < C; j += 32, ++k) { yr[j] = " << T << "(vx[k] * rstd * scale[j] + offset[j]); }\n"
     << "  if (lane == 0) { stats[ulong(row) * 2 + 0] = mean; stats[ulong(row) * 2 + 1] = rstd; }\n"
     << "  return;\n"
     << "}\n"
     << "float s = 0.0f;\n"
     << "for (uint j = lane; j < C; j += 32) s += float(xr[j]);\n"
     << "float mean = simd_sum(s) / float(C);\n"
     << "float vs = 0.0f;\n"
     << "for (uint j = lane; j < C; j += 32) { float d = float(xr[j]) - mean; vs += d * d; }\n"
     << "float rstd = rsqrt(simd_sum(vs) / float(C) + eps_val);\n"
     << "for (uint j = lane; j < C; j += 32) yr[j] = " << T << "((float(xr[j]) - mean) * rstd * scale[j] + offset[j]);\n"
     << "if (lane == 0) { stats[ulong(row) * 2 + 0] = mean; stats[ulong(row) * 2 + 1] = rstd; }\n";
  return mx::fast::metal_kernel(
      is_bf16 ? "metaljax_haiku_ln_fwd_bf16" : "metaljax_haiku_ln_fwd_f32",
      {"x", "scale", "offset", "eps"},
      {"y", "stats"},
      ss.str(), kLnHeader, /*ensure_row_contiguous=*/true);
}

mx::fast::CustomKernelFunction BuildBwdDxKernel(bool is_bf16) {
  const std::string T = is_bf16 ? "bf16" : "float";
  std::ostringstream ss;
  ss << "const uint M = uint(x_shape[0]);\n"
     << "const uint C = uint(x_shape[1]);\n"
     << "const uint row = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;\n"
     << "if (row >= M) return;\n"
     << "const uint lane = thread_index_in_simdgroup;\n"
     << "const device " << T << "* xr = x + ulong(row) * ulong(C);\n"
     << "const device " << T << "* gyr = dy + ulong(row) * ulong(C);\n"
     << "device " << T << "* dxr = dx + ulong(row) * ulong(C);\n"
     << "const float mean = stats[ulong(row) * 2 + 0];\n"
     << "const float rstd = stats[ulong(row) * 2 + 1];\n"
     << "if (C == 128) {\n"
     << "  const uint j = lane * 4;\n"
     << "  float xh0 = (float(xr[j+0]) - mean) * rstd, xh1 = (float(xr[j+1]) - mean) * rstd;\n"
     << "  float xh2 = (float(xr[j+2]) - mean) * rstd, xh3 = (float(xr[j+3]) - mean) * rstd;\n"
     << "  float gs0 = float(gyr[j+0]) * scale[j+0], gs1 = float(gyr[j+1]) * scale[j+1];\n"
     << "  float gs2 = float(gyr[j+2]) * scale[j+2], gs3 = float(gyr[j+3]) * scale[j+3];\n"
     << "  float c1 = simd_sum((gs0 + gs1) + (gs2 + gs3)) * (1.0f / 128.0f);\n"
     << "  float c2 = simd_sum((gs0 * xh0 + gs1 * xh1) + (gs2 * xh2 + gs3 * xh3)) * (1.0f / 128.0f);\n"
     << "  dxr[j+0] = " << T << "(rstd * (gs0 - c1 - xh0 * c2));\n"
     << "  dxr[j+1] = " << T << "(rstd * (gs1 - c1 - xh1 * c2));\n"
     << "  dxr[j+2] = " << T << "(rstd * (gs2 - c1 - xh2 * c2));\n"
     << "  dxr[j+3] = " << T << "(rstd * (gs3 - c1 - xh3 * c2));\n"
     << "  return;\n"
     << "}\n"
     << "if (C <= 512) {\n"
     << "  float xh[16], gs[16];\n"
     << "  float s1 = 0.0f, s2 = 0.0f;\n"
     << "  uint k = 0;\n"
     << "  for (uint j = lane; j < C; j += 32, ++k) {\n"
     << "    float xhi = (float(xr[j]) - mean) * rstd;\n"
     << "    float gsi = float(gyr[j]) * scale[j];\n"
     << "    xh[k] = xhi; gs[k] = gsi; s1 += gsi; s2 += gsi * xhi;\n"
     << "  }\n"
     << "  float invC = 1.0f / float(C);\n"
     << "  float c1 = simd_sum(s1) * invC;\n"
     << "  float c2 = simd_sum(s2) * invC;\n"
     << "  k = 0;\n"
     << "  for (uint j = lane; j < C; j += 32, ++k) dxr[j] = " << T << "(rstd * (gs[k] - c1 - xh[k] * c2));\n"
     << "  return;\n"
     << "}\n"
     << "float s1 = 0.0f, s2 = 0.0f;\n"
     << "for (uint j = lane; j < C; j += 32) {\n"
     << "  float xhi = (float(xr[j]) - mean) * rstd;\n"
     << "  float gsi = float(gyr[j]) * scale[j];\n"
     << "  s1 += gsi; s2 += gsi * xhi;\n"
     << "}\n"
     << "float invC = 1.0f / float(C);\n"
     << "float c1 = simd_sum(s1) * invC;\n"
     << "float c2 = simd_sum(s2) * invC;\n"
     << "for (uint j = lane; j < C; j += 32) {\n"
     << "  float xhi = (float(xr[j]) - mean) * rstd;\n"
     << "  float gsi = float(gyr[j]) * scale[j];\n"
     << "  dxr[j] = " << T << "(rstd * (gsi - c1 - xhi * c2));\n"
     << "}\n";
  return mx::fast::metal_kernel(
      is_bf16 ? "metaljax_haiku_ln_bwd_dx_bf16" : "metaljax_haiku_ln_bwd_dx_f32",
      {"x", "scale", "stats", "dy"},
      {"dx"},
      ss.str(), kLnHeader, /*ensure_row_contiguous=*/true);
}

struct LnKernels {
  mx::fast::CustomKernelFunction fwd_bf16;
  mx::fast::CustomKernelFunction fwd_f32;
  mx::fast::CustomKernelFunction bwd_bf16;
  mx::fast::CustomKernelFunction bwd_f32;
};

const LnKernels& GetLnKernels() {
  static std::once_flag once;
  static LnKernels* k = nullptr;
  std::call_once(once, []() {
    k = new LnKernels{
        BuildFwdKernel(true),
        BuildFwdKernel(false),
        BuildBwdDxKernel(true),
        BuildBwdDxKernel(false),
    };
  });
  return *k;
}

}  // namespace

std::vector<mx::array> HaikuLayerNormForward(const std::vector<mx::array>& xs) {
  const auto& x_in = xs[0];
  const mx::Shape orig_shape = x_in.shape();
  const mx::Dtype dt = x_in.dtype();
  const int C = orig_shape.back();
  int64_t M = 1;
  mx::Shape stats_shape;
  for (size_t i = 0; i + 1 < orig_shape.size(); ++i) {
    M *= orig_shape[i];
    stats_shape.push_back(orig_shape[i]);
  }
  stats_shape.push_back(2);

  if (M == 0 || C == 0) {
    return {mx::zeros(orig_shape, dt), mx::zeros(stats_shape, mx::float32)};
  }

  const bool is_bf16 = (dt == mx::bfloat16);
  mx::array x2d = mx::reshape(
      mx::contiguous(is_bf16 ? x_in : mx::astype(x_in, mx::float32)),
      {static_cast<int>(M), C});
  mx::array scale = mx::contiguous(
      mx::reshape(xs[1].dtype() == mx::float32 ? xs[1] : mx::astype(xs[1], mx::float32), {C}));
  mx::array offset = mx::contiguous(
      mx::reshape(xs[2].dtype() == mx::float32 ? xs[2] : mx::astype(xs[2], mx::float32), {C}));
  mx::array eps = mx::contiguous(
      mx::reshape(xs[3].dtype() == mx::float32 ? xs[3] : mx::astype(xs[3], mx::float32), {1}));

  const auto& k = GetLnKernels();
  const int tgs = static_cast<int>((M + 3) / 4);
  auto outs = (is_bf16 ? k.fwd_bf16 : k.fwd_f32)(
      {x2d, scale, offset, eps},
      {{static_cast<int>(M), C}, {static_cast<int>(M), 2}},
      {is_bf16 ? mx::bfloat16 : mx::float32, mx::float32},
      {tgs * 128, 1, 1}, {128, 1, 1}, {}, std::nullopt, false, {});

  mx::array y = mx::reshape(outs[0], orig_shape);
  if (y.dtype() != dt) y = mx::astype(y, dt);
  return {y, mx::reshape(outs[1], stats_shape)};
}

std::vector<mx::array> HaikuLayerNormBackward(const std::vector<mx::array>& xs,
                                              bool need_param_grads) {
  const auto& x_in = xs[0];
  const mx::Shape orig_shape = x_in.shape();
  const mx::Dtype dt = x_in.dtype();
  const int C = orig_shape.back();
  int64_t M = 1;
  for (size_t i = 0; i + 1 < orig_shape.size(); ++i) M *= orig_shape[i];

  if (M == 0 || C == 0) {
    return {mx::zeros(orig_shape, dt), mx::zeros({C}, mx::float32),
            mx::zeros({C}, mx::float32)};
  }

  const bool is_bf16 = (dt == mx::bfloat16);
  mx::Dtype kdt = is_bf16 ? mx::bfloat16 : mx::float32;
  mx::array x2d = mx::reshape(
      mx::contiguous(x_in.dtype() == kdt ? x_in : mx::astype(x_in, kdt)),
      {static_cast<int>(M), C});
  mx::array scale = mx::contiguous(
      mx::reshape(xs[1].dtype() == mx::float32 ? xs[1] : mx::astype(xs[1], mx::float32), {C}));
  mx::array stats2d = mx::reshape(
      mx::contiguous(xs[2].dtype() == mx::float32 ? xs[2] : mx::astype(xs[2], mx::float32)),
      {static_cast<int>(M), 2});
  mx::array dy2d = mx::reshape(
      mx::contiguous(xs[3].dtype() == kdt ? xs[3] : mx::astype(xs[3], kdt)),
      {static_cast<int>(M), C});

  const auto& k = GetLnKernels();
  const int tgs = static_cast<int>((M + 3) / 4);
  auto dx_out = (is_bf16 ? k.bwd_bf16 : k.bwd_f32)(
      {x2d, scale, stats2d, dy2d},
      {{static_cast<int>(M), C}},
      {kdt},
      {tgs * 128, 1, 1}, {128, 1, 1}, {}, std::nullopt, false, {})[0];

  mx::array dx = mx::reshape(dx_out, orig_shape);
  if (dx.dtype() != dt) dx = mx::astype(dx, dt);

  mx::array dscale = mx::zeros({C}, mx::float32);
  mx::array doffset = mx::zeros({C}, mx::float32);
  if (need_param_grads) {
    mx::array xf = mx::astype(x2d, mx::float32);
    mx::array dyf = mx::astype(dy2d, mx::float32);
    mx::array mean = mx::slice(stats2d, {0, 0}, {static_cast<int>(M), 1});
    mx::array rstd = mx::slice(stats2d, {0, 1}, {static_cast<int>(M), 2});
    mx::array xhat = mx::multiply(mx::subtract(xf, mean), rstd);
    dscale = mx::sum(mx::multiply(dyf, xhat), 0);
    doffset = mx::sum(dyf, 0);
  }
  return {dx, dscale, doffset};
}

}  // namespace metaljax

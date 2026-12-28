#ifndef METALJAX_RUNTIME_MLX_METAL_ENCODER_H_
#define METALJAX_RUNTIME_MLX_METAL_ENCODER_H_

// Shared MLX Metal CommandEncoder / Library / Pipeline helpers for custom
// runtime Metal primitives (evo_post_op, pair_transition, tri_mul,
// evo_trunk_metal).  Mirrors the minimal metal-cpp / MLX ABI declarations used
// by flash_tri_attn.cc without requiring external metal-cpp headers or
// modifying flash_tri_attn.cc.

#include <cstdint>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <objc/message.h>
#include <objc/runtime.h>

#include "flash_tri_attn.h"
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

inline void SetPso(mlx::core::metal::CommandEncoder& enc,
                   MTL::ComputePipelineState* pso) {
  MtlSetPso(enc.get_command_encoder(), pso);
}

inline void SetBytes(mlx::core::metal::CommandEncoder& enc, const void* data,
                     size_t len, unsigned long idx) {
  MtlSetBytes(enc.get_command_encoder(), data, len, idx);
}

inline void DispatchThreadgroups(mlx::core::metal::CommandEncoder& enc,
                                 MTL::Size grid_dims, MTL::Size group_dims) {
  enc.dispatch_threadgroups(grid_dims, group_dims);
}

inline void DispatchThreadgroups(mlx::core::metal::CommandEncoder& enc,
                                 unsigned long gx, unsigned long gy,
                                 unsigned long gz, unsigned long tx,
                                 unsigned long ty, unsigned long tz) {
  enc.dispatch_threadgroups(MTL::Size(gx, gy, gz), MTL::Size(tx, ty, tz));
}

inline void Dispatch1D(mlx::core::metal::CommandEncoder& enc,
                       unsigned long num_threads, unsigned long tg_size) {
  if (num_threads == 0 || tg_size == 0) return;
  const unsigned long tgs = (num_threads + tg_size - 1) / tg_size;
  enc.dispatch_threadgroups(MTL::Size(tgs, 1, 1), MTL::Size(tg_size, 1, 1));
}

// Mutex-guarded cache for compiled MTL::Library and MTL::ComputePipelineState
// objects keyed by (lib_name, math_mode) and (lib_key, kernel_name).
inline MTL::Library* GetOrCompileLibrary(
    mlx::core::metal::Device& dev, const std::string& lib_name,
    const std::function<std::string()>& builder,
    mlx::core::MathMode math_mode = mlx::core::MathMode::Safe) {
  static std::mutex mu;
  static std::unordered_map<std::string, MTL::Library*> lib_cache;
  const std::string lib_key =
      lib_name + '|' + std::to_string(static_cast<int>(math_mode));
  std::lock_guard<std::mutex> lock(mu);
  auto it = lib_cache.find(lib_key);
  if (it != lib_cache.end()) return it->second;
  mlx::core::CompileOptions opts;
  opts.math_mode = math_mode;
  MTL::Library* lib = dev.get_library(lib_name, opts, builder);
  lib_cache.emplace(lib_key, lib);
  return lib;
}

// Implemented in m7_shader_cache.cc (persistent MTLBinaryArchive disk cache).
// Opt-in via METALJAX_SHADER_CACHE=1 (default OFF on macOS 27+ where Apple's
// built-in MTLCompilerService cache is 5.5x faster: 0.12s vs 0.66s).
bool M7ShaderCacheEnabled();
MTL::ComputePipelineState* M7GetOrCompileCachedKernel(
    mlx::core::metal::Device& dev, const std::string& lib_name,
    const std::string& msl_src, const std::string& kernel_name,
    mlx::core::MathMode math_mode, bool* out_cache_hit = nullptr);

inline MTL::ComputePipelineState* GetOrCompileKernel(
    mlx::core::metal::Device& dev, const std::string& lib_name,
    const std::function<std::string()>& builder,
    const std::string& kernel_name,
    mlx::core::MathMode math_mode = mlx::core::MathMode::Safe) {
  static std::mutex mu;
  static std::unordered_map<std::string, MTL::ComputePipelineState*> pso_cache;
  const std::string key = lib_name + '|' +
                          std::to_string(static_cast<int>(math_mode)) + '\0' +
                          kernel_name;
  {
    std::lock_guard<std::mutex> lock(mu);
    auto it = pso_cache.find(key);
    if (it != pso_cache.end()) return it->second;
  }
  if (M7ShaderCacheEnabled()) {
    const std::string src = builder();
    if (MTL::ComputePipelineState* cached = M7GetOrCompileCachedKernel(
            dev, lib_name, src, kernel_name, math_mode)) {
      std::lock_guard<std::mutex> lock(mu);
      auto [it, inserted] = pso_cache.emplace(key, cached);
      return it->second;
    }
    MTL::Library* lib =
        GetOrCompileLibrary(dev, lib_name, [&src]() { return src; }, math_mode);
    std::lock_guard<std::mutex> lock(mu);
    auto it = pso_cache.find(key);
    if (it != pso_cache.end()) return it->second;
    MTL::ComputePipelineState* pso = dev.get_kernel(kernel_name, lib);
    pso_cache.emplace(key, pso);
    return pso;
  }
  MTL::Library* lib = GetOrCompileLibrary(dev, lib_name, builder, math_mode);
  std::lock_guard<std::mutex> lock(mu);
  auto it = pso_cache.find(key);
  if (it != pso_cache.end()) return it->second;
  MTL::ComputePipelineState* pso = dev.get_kernel(kernel_name, lib);
  pso_cache.emplace(key, pso);
  return pso;
}

inline MTL::ComputePipelineState* GetOrCompileKernel(
    mlx::core::metal::Device& dev, const std::string& lib_name,
    const std::string& msl_src, const std::string& kernel_name,
    mlx::core::MathMode math_mode = mlx::core::MathMode::Safe) {
  return GetOrCompileKernel(
      dev, lib_name, [&msl_src]() { return msl_src; }, kernel_name, math_mode);
}

inline MTL::ComputePipelineState* GetOrCompileKernel(
    mlx::core::Stream s, const std::string& lib_name,
    const std::string& msl_src, const std::string& kernel_name,
    mlx::core::MathMode math_mode = mlx::core::MathMode::Safe) {
  return GetOrCompileKernel(mlx::core::metal::device(s.device), lib_name,
                            msl_src, kernel_name, math_mode);
}

// Base class for custom zero-copy Metal primitives that encode directly onto
// MLX's stream CommandEncoder (inputs passed to eval_gpu must already be
// contiguous).  Note Metal §5.2: never alias distinct writable buffer slots
// when encoding a dispatch.
class ZeroCopyPrimitive : public mlx::core::Primitive {
 public:
  using mlx::core::Primitive::Primitive;

  void eval_cpu(const std::vector<mlx::core::array>&,
                std::vector<mlx::core::array>&) override {
    throw std::runtime_error(std::string(name()) + " requires Metal GPU");
  }

  static void AllocateOutputs(std::vector<mlx::core::array>& outputs) {
    for (auto& out : outputs) {
      out.set_data(mlx::core::allocator::malloc(out.nbytes()));
    }
  }

  static mlx::core::array AllocTemp(mlx::core::Shape shape,
                                    mlx::core::Dtype dtype) {
    mlx::core::array tmp(std::move(shape), dtype, nullptr, {});
    tmp.set_data(mlx::core::allocator::malloc(tmp.nbytes()));
    return tmp;
  }

  static void RegisterTemps(mlx::core::metal::CommandEncoder& enc,
                            std::vector<mlx::core::array>& temps) {
    for (auto& tmp : temps) {
      enc.add_temporary(std::move(tmp));
    }
    temps.clear();
  }
};

}  // namespace metaljax

#endif  // METALJAX_RUNTIME_MLX_METAL_ENCODER_H_

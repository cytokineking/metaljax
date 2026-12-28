#pragma once

#include <cstdint>
#include <vector>

#include "mlx/mlx.h"

namespace metaljax {

// Static attributes for fused StructureModule loop FFI opcodes
// (metaljax_struct_module_fwd / metaljax_struct_module_bwd).
// Owned by M7-3a (struct_module_metal.{h,cc}).
struct StructModuleAttrs {
  int64_t num_layer = 8;
  int64_t num_heads = 12;
  int64_t c_scalar = 16;
  int64_t num_qk_points = 4;
  int64_t num_v_points = 8;
  float w_c = 1.0f;
  float w_l = 1.0f;
  float eps = 1e-5f;
  int64_t flags = 0;
};

// Runtime probe for M7-3a fused StructureModule loop (drives
// kCapM7StructModule = 1u << 29). Stubbed false at M7-ABI base.
bool M7StructModuleAvailable();

std::vector<mlx::core::array> StructModuleLoopForward(
    const std::vector<mlx::core::array>& inputs,
    const StructModuleAttrs& attrs);

std::vector<mlx::core::array> StructModuleLoopBackward(
    const std::vector<mlx::core::array>& inputs,
    const StructModuleAttrs& attrs);

}  // namespace metaljax

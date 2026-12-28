#include "struct_module_metal.h"

#include <stdexcept>

namespace metaljax {

bool M7StructModuleAvailable() { return false; }

std::vector<mlx::core::array> StructModuleLoopForward(
    const std::vector<mlx::core::array>& /*inputs*/,
    const StructModuleAttrs& /*attrs*/) {
  throw std::runtime_error("StructModuleLoopForward: not yet implemented");
}

std::vector<mlx::core::array> StructModuleLoopBackward(
    const std::vector<mlx::core::array>& /*inputs*/,
    const StructModuleAttrs& /*attrs*/) {
  throw std::runtime_error("StructModuleLoopBackward: not yet implemented");
}

}  // namespace metaljax

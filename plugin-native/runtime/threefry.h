#ifndef METALJAX_THREEFRY_H_
#define METALJAX_THREEFRY_H_

#include <vector>
#include <mlx/mlx.h>

namespace metaljax {

// Bit-exact 1-dispatch Threefry2x32 FFI kernel matching JAX's threefry2x32_p.
// xs = {k1, k2, x1, x2} (all same shape, uint32)
// Returns: {o1, o2} (same shape, uint32)
std::vector<mlx::core::array> Threefry2x32(
    const std::vector<mlx::core::array>& xs);

}  // namespace metaljax

#endif  // METALJAX_THREEFRY_H_

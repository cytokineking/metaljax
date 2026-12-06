#ifndef METALJAX_TRI_MUL_H_
#define METALJAX_TRI_MUL_H_

#include <vector>
#include <mlx/mlx.h>

namespace metaljax {

// Forward: xs = {proj [N, N, 2C] bf16, gate [N, N, 2C] bf16, mask [N, N] bf16/f32}
// Returns: {Y [N, N, C] bf16, At [C, N, N] bf16, Bt [C, N, N] bf16}
std::vector<mlx::core::array> TriMulCoreForward(
    const std::vector<mlx::core::array>& xs, bool incoming);

// Backward: xs = {proj [N, N, 2C], gate [N, N, 2C], mask [N, N],
//                 At [C, N, N], Bt [C, N, N], dY [N, N, C]}
// Returns: {dproj [N, N, 2C] bf16, dgate [N, N, 2C] bf16}
std::vector<mlx::core::array> TriMulCoreBackward(
    const std::vector<mlx::core::array>& xs, bool incoming);

// Zero-copy PG4 Forward: xs = {pg [N, N, 4C] bf16, bias [4C] bf16, mask [N, N]}
// Returns: {Y [N, N, C] bf16, At [C, N, N] bf16, Bt [C, N, N] bf16}
std::vector<mlx::core::array> TriMulPg4Forward(
    const std::vector<mlx::core::array>& xs, bool incoming);

// Zero-copy PG4 Backward: xs = {pg [N, N, 4C], bias [4C], mask [N, N],
//                               At [C, N, N], Bt [C, N, N], dY [N, N, C]}
// Returns: {dpg [N, N, 4C] bf16}
std::vector<mlx::core::array> TriMulPg4Backward(
    const std::vector<mlx::core::array>& xs, bool incoming);

}  // namespace metaljax

#endif  // METALJAX_TRI_MUL_H_

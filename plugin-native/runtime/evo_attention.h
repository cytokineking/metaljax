// Experimental bounded BF16 attention normalization; no GEMM replacement.
#pragma once
#include "program.h"
namespace metaljax {
bool EvoAttentionPrepare(int64_t width);
std::vector<mx::array> EvoAttentionForward(const std::vector<mx::array>& xs,
                                           bool logits);
mx::array EvoAttentionBackward(const std::vector<mx::array>& xs, bool logits);
}  // namespace metaljax

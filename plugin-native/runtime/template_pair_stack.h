#pragma once

#include <cstdint>
#include <vector>

#include "mlx/mlx.h"

namespace metaljax {

// Static attributes for fused TemplatePairStack FFI opcodes
// (metaljax_template_pair_stack_fwd / metaljax_template_pair_stack_bwd).
// Owned by M7-3b (template_pair_stack.{h,cc}).
struct TemplateStackAttrs {
  int64_t num_blocks = 2;
  int64_t num_heads = 4;
  int64_t head_dim = 16;
  int64_t c_t = 64;
  float dropout_rate = 0.0f;
  float eps = 1e-5f;
  int64_t flags = 0;
};

// Feature flags passed via TemplateStackAttrs::flags.
constexpr int64_t kTmplFlagApplyOutLn = 1LL << 0;  // apply output_layer_norm after final block
constexpr int64_t kTmplFlagSaveTape = 1LL << 1;    // allocate/register tape for backward
constexpr int64_t kTmplFlagConsumeOnce = 1LL << 2; // release tape on backward completion

// Fixed AF2-Multimer v3 TemplatePairStack dimensions (Cz=64, H=4, D=16, H_PT=128).
constexpr int64_t kTmplCt = 64;
constexpr int64_t kTmplHtri = 4;
constexpr int64_t kTmplDtri = 16;
constexpr int64_t kTmplHpt = 128;

// Exact raw PRNG slot layout matching modules_multimer.py:949:
//   safe_key, *sub_keys = prng.safe_split(safe_key, 20)
// Raw slot 0 is the carried `safe_key`; pair dropouts consume raw slots 1..4.
constexpr uint64_t kTmplRngSplitCount = 20ULL;
constexpr uint64_t kTmplSlotTmOut = 1ULL;
constexpr uint64_t kTmplSlotTmIn = 2ULL;
constexpr uint64_t kTmplSlotTaStart = 3ULL;
constexpr uint64_t kTmplSlotTaEnd = 4ULL;

constexpr int64_t TmplAlign128(int64_t n) { return ((n + 127) / 128) * 128; }
constexpr int64_t TmplAlign64(int64_t n) { return ((n + 63) / 64) * 64; }

// Per-block flat BF16 slab offsets (elements, 256B-aligned).
struct TmplBf16Offsets {
  int64_t tm_out_w_pg4 = 0;
  int64_t tm_out_b_pg4 = tm_out_w_pg4 + TmplAlign128(64 * 256);
  int64_t tm_out_w_o = tm_out_b_pg4 + TmplAlign128(256);
  int64_t tm_out_w_go = tm_out_w_o + TmplAlign128(64 * 64);
  int64_t tm_in_w_pg4 = tm_out_w_go + TmplAlign128(64 * 64);
  int64_t tm_in_b_pg4 = tm_in_w_pg4 + TmplAlign128(64 * 256);
  int64_t tm_in_w_o = tm_in_b_pg4 + TmplAlign128(256);
  int64_t tm_in_w_go = tm_in_w_o + TmplAlign128(64 * 64);
  int64_t ta_start_feat_2d_w = tm_in_w_go + TmplAlign128(64 * 64);
  int64_t ta_start_w_qkvg = ta_start_feat_2d_w + TmplAlign128(64 * 4);
  int64_t ta_start_w_o = ta_start_w_qkvg + TmplAlign128(64 * 256);
  int64_t ta_start_gb = ta_start_w_o + TmplAlign128(64 * 64);
  int64_t ta_end_feat_2d_w = ta_start_gb + TmplAlign128(64);
  int64_t ta_end_w_qkvg = ta_end_feat_2d_w + TmplAlign128(64 * 4);
  int64_t ta_end_w_o = ta_end_w_qkvg + TmplAlign128(64 * 256);
  int64_t ta_end_gb = ta_end_w_o + TmplAlign128(64 * 64);
  int64_t pair_trans_w1 = ta_end_gb + TmplAlign128(64);
  int64_t pair_trans_b1 = pair_trans_w1 + TmplAlign128(64 * 128);
  int64_t pair_trans_w2 = pair_trans_b1 + TmplAlign128(128);
  int64_t pair_trans_b2 = pair_trans_w2 + TmplAlign128(128 * 64);
  int64_t stride = pair_trans_b2 + TmplAlign128(64);
};

// Per-block flat F32 slab offsets (elements, 256B-aligned).
// When kTmplFlagApplyOutLn is set, output_layer_norm {scale[64], offset[64]}
// are appended at f32_slab[num_blocks * stride .. +128].
struct TmplF32Offsets {
  int64_t tm_out_in_ln_s = 0;
  int64_t tm_out_in_ln_o = tm_out_in_ln_s + TmplAlign64(64);
  int64_t tm_out_c_ln_s = tm_out_in_ln_o + TmplAlign64(64);
  int64_t tm_out_c_ln_o = tm_out_c_ln_s + TmplAlign64(64);
  int64_t tm_out_b_o = tm_out_c_ln_o + TmplAlign64(64);
  int64_t tm_out_b_go = tm_out_b_o + TmplAlign64(64);
  int64_t tm_in_in_ln_s = tm_out_b_go + TmplAlign64(64);
  int64_t tm_in_in_ln_o = tm_in_in_ln_s + TmplAlign64(64);
  int64_t tm_in_c_ln_s = tm_in_in_ln_o + TmplAlign64(64);
  int64_t tm_in_c_ln_o = tm_in_c_ln_s + TmplAlign64(64);
  int64_t tm_in_b_o = tm_in_c_ln_o + TmplAlign64(64);
  int64_t tm_in_b_go = tm_in_b_o + TmplAlign64(64);
  int64_t ta_start_ln_s = tm_in_b_go + TmplAlign64(64);
  int64_t ta_start_ln_o = ta_start_ln_s + TmplAlign64(64);
  int64_t ta_start_b_o = ta_start_ln_o + TmplAlign64(64);
  int64_t ta_end_ln_s = ta_start_b_o + TmplAlign64(64);
  int64_t ta_end_ln_o = ta_end_ln_s + TmplAlign64(64);
  int64_t ta_end_b_o = ta_end_ln_o + TmplAlign64(64);
  int64_t pair_trans_ln_s = ta_end_b_o + TmplAlign64(64);
  int64_t pair_trans_ln_o = pair_trans_ln_s + TmplAlign64(64);
  int64_t stride = pair_trans_ln_o + TmplAlign64(64);
};

constexpr TmplBf16Offsets kTmplBf16Off{};
constexpr TmplF32Offsets kTmplF32Off{};
static_assert(kTmplBf16Off.stride == 108032, "TmplBf16Offsets stride mismatch");
static_assert(kTmplF32Off.stride == 1280, "TmplF32Offsets stride mismatch");

// Runtime probe for M7-3b fused TemplatePairStack (drives
// kCapM7TemplateStack = 1u << 30).
bool M7TemplateStackAvailable();

// Drops all retained TemplateTapeStore entries under mutex without mutating
// any entry currently held by an in-flight backward via std::shared_ptr.
void ClearTemplateTapeStore();

// Forward inputs (6 arrays):
//   {pair_act [..., N, N, 64], pair_mask [..., N, N], bf16_slab, f32_slab,
//    rng_keys [B, 20, 2] or [T, B, 20, 2], use_dropout_u8 [1]}
// Forward outputs (2 arrays):
//   {pair_out [..., N, N, 64], tape_token uint64[2]}
std::vector<mlx::core::array> TemplatePairStackForward(
    const std::vector<mlx::core::array>& inputs,
    const TemplateStackAttrs& attrs);

// Backward inputs (7 arrays):
//   {d_pair_out [..., N, N, 64], pair_mask [..., N, N], bf16_slab, f32_slab,
//    rng_keys [B, 20, 2] or [T, B, 20, 2], use_dropout_u8 [1], tape_token uint64[2]}
// Backward outputs (1 array):
//   {d_pair_in [..., N, N, 64]}
std::vector<mlx::core::array> TemplatePairStackBackward(
    const std::vector<mlx::core::array>& inputs,
    const TemplateStackAttrs& attrs);

}  // namespace metaljax

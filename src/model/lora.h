// Native optional LoRA support for the qwen4exp gated-attention projections.
//
// The Harness Hub Qwen4-35B-A3B OpenCode adapter is a small F16 LoRA file: for each of the model's
// ten full-attention layers it carries a low-rank delta for the q, k, v and output projections. This
// module loads and validates that file and computes its low-rank delta on the CPU, the reference the
// GPU delta path is checked against. It is opt-in: with no adapter loaded the engine's behaviour is
// byte-for-byte unchanged.
//
// Validation is strict and fails closed (torch::Error). A missing key, a wrong architecture or adapter
// type, an unexpected or missing tensor, a wrong shape or dtype, an inconsistent rank, a non-finite
// value, or a layer that is not a full-attention layer is refused, never silently skipped.
//
// Orientation (matches src/model/weights.cpp and the adapter's GGUF shapes):
//   lora_a is [in, rank] and lora_b is [rank, out] in GGUF shape order, shape[0] contiguous.
//   The base projections are wq [2*D*n_head, E], wk/wv [D*n_head_kv, E], wo [E, D*n_head].
//   The delta of a projection is delta[out, in] = (lora_a @ lora_b)^T, applied as
//   y_delta = scaling * lora_b^T @ (lora_a^T @ x), scaling = alpha / rank.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gguf/gguf.h"
#include "model/config.h"

namespace torch::model {

// One projection's validated low-rank factors, exactly as the adapter file stores them.
//
// The factors are kept as F16 bits (little-endian), so a[i, r] is a[r * in + i] and b[r, o] is
// b[o * rank + r]; fp16_to_f32 (formats/dequant.h) converts them exactly.
struct LoraProjection {
    std::string name;  // e.g. "blk.3.attn_q", for messages
    int in = 0;        // input width: the base projection's cols (E for q/k/v, D * n_head for o)
    int out = 0;       // output width: the base projection's rows (2 * D * n_head for q, D * n_head_kv for k/v, E for o)
    int rank = 0;
    std::vector<uint16_t> a;  // in * rank F16 bits, GGUF order (shape[0] = in contiguous)
    std::vector<uint16_t> b;  // rank * out F16 bits, GGUF order (shape[0] = rank contiguous)
};

// One targeted full-attention layer's four projections.
struct LoraLayer {
    int layer = 0;  // the trunk layer index (blk.<layer>)
    LoraProjection q, k, v, o;
};

// A validated adapter: the rank, the alpha and its scaling, and the targeted layers in ascending order.
struct LoraAdapter {
    int rank = 0;
    float alpha = 0.0f;
    float scaling = 0.0f;  // alpha / rank
    std::vector<LoraLayer> layers;
    std::string origin;  // the file it was loaded from, for messages
};

// Loads and validates an adapter GGUF against the model's configuration. Throws torch::Error naming the
// first problem. `origin` is used only in messages. The adapter must be a single file opened with
// gguf::File::open (read() needs a file to read from).
LoraAdapter load_lora_adapter(const gguf::File& adapter, const Config& config, const std::string& origin);

// The CPU reference low-rank delta of one projection, in F32 (exact from the F16 factors):
//   y_delta[o] = scaling * sum_r b[r, o] * (sum_i a[i, r] * x[i]).
// x is [in], y_delta is [out]. This is the ground truth the GPU delta path is validated against.
void lora_delta_cpu(const LoraProjection& p, float scaling, const float* x, float* y_delta);

// The full delta matrix delta[o, in] = scaling * (a @ b)^T, row-major (delta[o * in + i]), for reference
// tests: lora_delta_cpu must equal delta @ x.
void lora_delta_matrix_cpu(const LoraProjection& p, float scaling, std::vector<float>& delta);

}  // namespace torch::model

// The low-rank LoRA delta of one gated-attention projection, added to its base output on the GPU.
//
// The adapter's factors are F16 exactly as the GGUF stores them; the kernel converts them to F32 with
// fp16_to_f32 (exact), so the delta is computed at full precision from the file's factors and added to
// the quantized base's F32 output. Nothing is requantized and the base weights are never touched.
//
//   y[o] += scaling * sum_r B[r, o] * (sum_i A[i, r] * x[i])
//
// A is lora_a [in, rank] and B is lora_b [rank, out] in GGUF shape order (shape[0] contiguous):
// A[i, r] is at A[r * in + i] and B[r, o] is at B[o * rank + r]. x is the projection's input [in] F32
// (the same c.mixed the base product reads, or c.attn for the output projection); y is the base output
// [out] F32, which the delta is added to in place. One column per block: a window's or chunk's columns
// are launched as one grid (blockIdx.x is the column), so prefill and decode share the kernel.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace torch::kernels {

// Adds the low-rank delta of one projection to `columns` columns of a base output, in place. Throws
// torch::Error when a launch fails. `columns` is 1 to the caller's window or chunk width.
//
// candidate-v4: phase 1 is parallel over the whole block (chunked partial dot products + a shared-
// memory reduction), so the accumulation order differs from candidate-v3's strictly serial chain at
// the F32-rounding level (~1e-7 relative); results match the CPU/double reference within the parity
// tolerance (1e-4). A is lora_a [in, rank], B is lora_b [rank, out], GGUF shape order (see above).
void lora_delta_add(const uint8_t* A, const uint8_t* B, int in, int out, int rank, float scaling, const float* x,
                    float* y, int columns, cudaStream_t stream);

// candidate-v4: the fused q/k/v delta of one layer in a single launch. The three projections share
// one input x [in] (the engine's c.mixed) and one `in`; each has its own B and output y (column
// stride out). Same per-column grid and same numerics as three lora_delta_add calls, minus the two
// extra launches and the redundant x reads. Throws torch::Error when a launch fails.
void lora_delta_add_qkv(const uint8_t* Aq, const uint8_t* Bq, int out_q, const uint8_t* Ak, const uint8_t* Bk, int out_k,
                        const uint8_t* Av, const uint8_t* Bv, int out_v, int in, int rank, float scaling, const float* x,
                        float* yq, float* yk, float* yv, int columns, cudaStream_t stream);

}  // namespace torch::kernels

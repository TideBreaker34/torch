// The low-rank LoRA delta of the gated-attention projections, added to their base outputs on the GPU.
//
// The factors are the adapter's F16 tensors exactly as the GGUF stores them; the kernel converts each to
// F32 with the engine's native device conversion lora_f16_to_f32 (__half2float, exact for every F16
// input), so the delta is computed at full precision and added to the quantized base's F32 output. The
// base weights are never read or changed, and nothing is requantized: with the adapter absent this file
// is never launched and the engine is unchanged.
//
// candidate-v4 (throughput). candidate-v3 measured a fixed ~7.0 ms/token of delta GPU time (24.6 ->
// 31.6 ms/token, stable over 85 positions): 40 single-block <<<1,256>>> launches per token, each with a
// phase 1 that used only `rank` threads (one warp) walking a 2048-4096 element serial chain. The factors
// are ~13.4 MB/token, far beyond the 4 MB L2, so nearly every factor load went to DRAM (~600 cycles);
// with one warp there were not enough outstanding loads to hide that latency, which - not instruction
// count (v2's vectorization) and not F16 storage - set the floor. candidate-v4 fixes the structure:
//
//   1. Phase 1 is parallel over the whole block: the input dimension is split into kChunk-element
//      chunks, every (projection, rank) pair's chunk partial sums are computed by a different thread
//      (8 warps issuing loads instead of 1, chains 8x shorter), and a shared-memory reduction combines
//      the chunks. This changes the F32 accumulation ORDER (chunk-serial, then chunk order), so results
//      differ from v3 at the F32-rounding level (~1e-7 relative); the parity tolerance (1e-4 vs the
//      double reference) and the CPU reference are unchanged and cover it.
//   2. q/k/v - the three projections that share one input (c.mixed) and one `in` - are fused into a
//      single launch per layer (40 -> 20 launches/token), reading x once per chunk task instead of
//      three times and sharing the phase-1 structure.
//   3. The output projection keeps its own launch (it depends on the attention output) but gets the
//      same parallel phase 1.
//
// The v3 serial kernel is retained verbatim as lora_delta_add_serial_kernel: a fallback for shapes whose
// parallel shared memory would not fit, and the A/B reference for the staged kernel microbenchmark.
//
//   y[o] += scaling * sum_r B[r, o] * (sum_i A[i, r] * x[i])
//
// A is lora_a [in, rank] and B is lora_b [rank, out] in GGUF shape order (shape[0] contiguous):
// A[i, r] is at A[r * in + i] and B[r, o] is at B[o * rank + r]. x is the projection's input [in] F32
// (the same c.mixed the base product reads, or c.attn for the output projection); y is the base output
// [out] F32, which the delta is added to in place. One column per block: a window's or chunk's columns
// are launched as one grid (blockIdx.x is the column), so prefill and decode share the kernels.
#include "kernels/gemv/lora_delta.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>  // __half2float / __ushort_as_half: the engine's native device F16->F32

#include <cstddef>
#include <cstdint>

#include "core/cuda_check.h"

namespace torch::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kChunk = 256;      // input elements per phase-1 task
constexpr size_t kMaxSmem = 48u * 1024u;  // default per-block static shared-memory limit

// True when p is 16-byte aligned, so a uint4/float4 load from it is legal and full-width.
__device__ __forceinline__ bool aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

// The engine's device F16->F32 conversion (identical to kernels/common.cuh f16_to_f32): CUDA's native
// half-to-float, exact for every input including subnormals, infinities and NaN.
//
// WHY this kernel does not use the host-side fp16_to_f32 (formats/dequant.h): that function reinterprets
// the constructed bits with std::bit_cast. It is exact on the host (the CPU reference and the double
// reference both use it and agree), but it is NOT the conversion any proven device kernel uses - gemv and
// gemm convert F16 on the device with the native __half2float below, and dequant.h's fp16_to_f32 has no
// other device caller (dequant8 is dead code). candidate-v2 used fp16_to_f32 here and the GPU delta came
// out uncorrelated on the device: the v2 acceptance kernel-parity gate failed every case - scalar and
// vector alike - at ~0.87-1.0 relative error, while the identical host code was correct at ~1e-6. The
// scalar path that failed contains no vectorization, which isolates the device F16 conversion as the
// cause. Using the same native conversion as every other device kernel makes device and host agree
// exactly for every F16 input (both are exact IEEE half-to-float), so the delta matches the CPU reference
// up to F32 accumulation order.
__device__ __forceinline__ float lora_f16_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

// --------------------------------------------------------------------------------------------
// candidate-v3 serial kernel (retained verbatim): one block per column, phase 1 uses only `rank`
// threads with a serial chain over `in`. Fallback for shapes whose parallel shared memory would not
// fit, and the A/B reference for the staged microbenchmark. Accumulation order: strictly serial in i
// and in r, as in v3.
// --------------------------------------------------------------------------------------------
__global__ void lora_delta_add_serial_kernel(const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, int in,
                                             int out, int rank, float scaling, const float* __restrict__ x,
                                             float* __restrict__ y, int columns) {
    const int col = blockIdx.x;
    if (col >= columns)
        return;
    const float* xc = x + static_cast<size_t>(col) * static_cast<size_t>(in);
    float* yc = y + static_cast<size_t>(col) * static_cast<size_t>(out);
    extern __shared__ float t[];  // the rank up-projected values of this column
    const int tid = threadIdx.x;
    const bool vec_a = (in % 8 == 0) && aligned16(A) && aligned16(x);
    const bool vec_b = (rank % 8 == 0) && aligned16(B);
    for (int r = tid; r < rank; r += blockDim.x) {
        float sum = 0.0f;
        const uint16_t* a_row = A + static_cast<size_t>(r) * static_cast<size_t>(in);
        if (vec_a) {
            const uint4* a4 = reinterpret_cast<const uint4*>(a_row);
            const float4* x4 = reinterpret_cast<const float4*>(xc);
            for (int c = 0, e = in >> 3; c < e; ++c) {
                const uint4 av = a4[c];             // F16 elements 8c .. 8c+7
                const float4 x0 = x4[2 * c];        // F32 elements 8c .. 8c+3
                const float4 x1 = x4[2 * c + 1];    // F32 elements 8c+4 .. 8c+7
                // Little-endian: av.x holds elements 8c (low half) and 8c+1 (high half), and so on.
                sum += lora_f16_to_f32(static_cast<uint16_t>(av.x & 0xFFFFu)) * x0.x;
                sum += lora_f16_to_f32(static_cast<uint16_t>(av.x >> 16)) * x0.y;
                sum += lora_f16_to_f32(static_cast<uint16_t>(av.y & 0xFFFFu)) * x0.z;
                sum += lora_f16_to_f32(static_cast<uint16_t>(av.y >> 16)) * x0.w;
                sum += lora_f16_to_f32(static_cast<uint16_t>(av.z & 0xFFFFu)) * x1.x;
                sum += lora_f16_to_f32(static_cast<uint16_t>(av.z >> 16)) * x1.y;
                sum += lora_f16_to_f32(static_cast<uint16_t>(av.w & 0xFFFFu)) * x1.z;
                sum += lora_f16_to_f32(static_cast<uint16_t>(av.w >> 16)) * x1.w;
            }
        } else {
            for (int i = 0; i < in; ++i)
                sum += lora_f16_to_f32(a_row[i]) * xc[i];
        }
        t[r] = sum;
    }
    __syncthreads();
    for (int o = tid; o < out; o += blockDim.x) {
        float sum = 0.0f;
        const uint16_t* b_row = B + static_cast<size_t>(o) * static_cast<size_t>(rank);
        if (vec_b) {
            const uint4* b4 = reinterpret_cast<const uint4*>(b_row);
            for (int c = 0, e = rank >> 3; c < e; ++c) {
                const uint4 bv = b4[c];  // F16 elements r0 .. r0+7 of this column's B row
                const int r0 = 8 * c;
                sum += lora_f16_to_f32(static_cast<uint16_t>(bv.x & 0xFFFFu)) * t[r0 + 0];
                sum += lora_f16_to_f32(static_cast<uint16_t>(bv.x >> 16)) * t[r0 + 1];
                sum += lora_f16_to_f32(static_cast<uint16_t>(bv.y & 0xFFFFu)) * t[r0 + 2];
                sum += lora_f16_to_f32(static_cast<uint16_t>(bv.y >> 16)) * t[r0 + 3];
                sum += lora_f16_to_f32(static_cast<uint16_t>(bv.z & 0xFFFFu)) * t[r0 + 4];
                sum += lora_f16_to_f32(static_cast<uint16_t>(bv.z >> 16)) * t[r0 + 5];
                sum += lora_f16_to_f32(static_cast<uint16_t>(bv.w & 0xFFFFu)) * t[r0 + 6];
                sum += lora_f16_to_f32(static_cast<uint16_t>(bv.w >> 16)) * t[r0 + 7];
            }
        } else {
            for (int r = 0; r < rank; ++r)
                sum += lora_f16_to_f32(b_row[r]) * t[r];
        }
        yc[o] += scaling * sum;
    }
}

// --------------------------------------------------------------------------------------------
// candidate-v4 phase 1 (parallel): split `in` into chunks of kChunk; task (p, c) computes the
// partial dot product of pair p's A row over chunk c. Every thread of the block works (8 warps
// issuing loads instead of v3's 1), chains are ~8x shorter, and the chunks are combined by a
// shared-memory reduction. `pairs` A rows are described by the caller's A[pair * in + ...] layout
// when they are contiguous (the fused kernel passes three separate pointers and selects per pair).
//
// On entry: partial = smem[0 .. pairs*chunks), t = smem[pairs*chunks .. pairs*(chunks+1)).
// On exit: t[p] holds the up-projected value of pair p (sum_i A[p][i] * x[i], chunk-serial order).
// --------------------------------------------------------------------------------------------
template <int PAIRS_MODE>  // 0 = single projection (A rows contiguous), 1 = fused q/k/v (three pointers)
__device__ void lora_phase1(const uint16_t* __restrict__ A, const uint16_t* __restrict__ Ak,
                            const uint16_t* __restrict__ Av, int in, int rank, const float* __restrict__ xc,
                            float* __restrict__ partial, float* __restrict__ t, int tid) {
    const int pairs = PAIRS_MODE == 0 ? rank : 3 * rank;
    const int chunks = (in + kChunk - 1) / kChunk;
    // in % 8 == 0 makes every A row (r * in halves = r * in * 2 bytes), every chunk start (a multiple
    // of kChunk halves) and every x column (col * in floats) 16-byte aligned once the bases are, so the
    // vector path is uniform for the whole launch. With in % 8 == 0 every chunk length is a multiple
    // of 8, so the vector loop has no tail.
    const bool vec_a = (in % 8 == 0) && aligned16(A) && aligned16(xc) &&
                       (PAIRS_MODE == 0 || (aligned16(Ak) && aligned16(Av)));
    for (int task = tid; task < pairs * chunks; task += kThreads) {
        const int p = task / chunks;
        const int c = task - p * chunks;
        const int start = c * kChunk;
        const int end = start + kChunk < in ? start + kChunk : in;
        const uint16_t* a_row;
        if (PAIRS_MODE == 0) {
            a_row = A + static_cast<size_t>(p) * static_cast<size_t>(in);
        } else {
            const int proj = p / rank;  // 0=q, 1=k, 2=v
            const int r = p - proj * rank;
            a_row = (proj == 0 ? A : (proj == 1 ? Ak : Av)) + static_cast<size_t>(r) * static_cast<size_t>(in);
        }
        float sum = 0.0f;
        if (vec_a) {
            const uint4* a4 = reinterpret_cast<const uint4*>(a_row + start);
            const float4* x4 = reinterpret_cast<const float4*>(xc + start);
            for (int i = 0, e = (end - start) >> 3; i < e; ++i) {
                const uint4 av = a4[i];             // F16 elements start+8i .. start+8i+7
                const float4 x0 = x4[2 * i];        // F32 elements start+8i .. start+8i+3
                const float4 x1 = x4[2 * i + 1];    // F32 elements start+8i+4 .. start+8i+7
                // Little-endian: av.x holds elements 8i (low half) and 8i+1 (high half), and so on.
                sum += lora_f16_to_f32(static_cast<uint16_t>(av.x & 0xFFFFu)) * x0.x;
                sum += lora_f16_to_f32(static_cast<uint16_t>(av.x >> 16)) * x0.y;
                sum += lora_f16_to_f32(static_cast<uint16_t>(av.y & 0xFFFFu)) * x0.z;
                sum += lora_f16_to_f32(static_cast<uint16_t>(av.y >> 16)) * x0.w;
                sum += lora_f16_to_f32(static_cast<uint16_t>(av.z & 0xFFFFu)) * x1.x;
                sum += lora_f16_to_f32(static_cast<uint16_t>(av.z >> 16)) * x1.y;
                sum += lora_f16_to_f32(static_cast<uint16_t>(av.w & 0xFFFFu)) * x1.z;
                sum += lora_f16_to_f32(static_cast<uint16_t>(av.w >> 16)) * x1.w;
            }
        } else {
            for (int i = start; i < end; ++i)
                sum += lora_f16_to_f32(a_row[i]) * xc[i];
        }
        partial[task] = sum;
    }
    __syncthreads();
    // Combine each pair's chunk partials, in chunk order. The loop stride keeps this correct for
    // pairs > kThreads (rank > 85), which the real adapter (rank 32) never reaches.
    for (int p = tid; p < pairs; p += kThreads) {
        float s = 0.0f;
        const float* row = partial + static_cast<size_t>(p) * chunks;
        for (int c = 0; c < chunks; ++c)
            s += row[c];
        t[p] = s;
    }
    __syncthreads();
}

// Phase 2 (down-projection), shared by both kernels: each output column's delta is the dot of its B
// row with the pair's up-projected values, added in place. Same serial-in-r order as v3, so given
// identical t this phase is bitwise identical to v3's.
template <int OUTS>  // 1 = single output, 3 = fused q/k/v
__device__ void lora_phase2(const uint16_t* __restrict__ Bq, const uint16_t* __restrict__ Bk,
                            const uint16_t* __restrict__ Bv, int out_q, int out_k, int out_v, int rank, float scaling,
                            const float* __restrict__ t, float* __restrict__ yq, float* __restrict__ yk,
                            float* __restrict__ yv, int col, int tid) {
    const bool vec_b = (rank % 8 == 0) && aligned16(Bq) && (OUTS == 1 || (aligned16(Bk) && aligned16(Bv)));
    const int total = OUTS == 1 ? out_q : out_q + out_k + out_v;
    for (int oo = tid; oo < total; oo += kThreads) {
        int o;
        const uint16_t* b_row;
        float* yc;
        const float* tp;
        if (OUTS == 1) {
            o = oo;
            b_row = Bq + static_cast<size_t>(o) * static_cast<size_t>(rank);
            yc = yq + static_cast<size_t>(col) * static_cast<size_t>(out_q);
            tp = t;
        } else {
            int proj;
            if (oo < out_q) {
                proj = 0;
                o = oo;
            } else if (oo < out_q + out_k) {
                proj = 1;
                o = oo - out_q;
            } else {
                proj = 2;
                o = oo - out_q - out_k;
            }
            const uint16_t* bp = proj == 0 ? Bq : (proj == 1 ? Bk : Bv);
            float* yp = proj == 0 ? yq : (proj == 1 ? yk : yv);
            const int out = proj == 0 ? out_q : (proj == 1 ? out_k : out_v);
            b_row = bp + static_cast<size_t>(o) * static_cast<size_t>(rank);
            yc = yp + static_cast<size_t>(col) * static_cast<size_t>(out);
            tp = t + proj * rank;
        }
        float sum = 0.0f;
        if (vec_b) {
            const uint4* b4 = reinterpret_cast<const uint4*>(b_row);
            for (int c = 0, e = rank >> 3; c < e; ++c) {
                const uint4 bv = b4[c];  // F16 elements r0 .. r0+7 of this column's B row
                const int r0 = 8 * c;
                sum += lora_f16_to_f32(static_cast<uint16_t>(bv.x & 0xFFFFu)) * tp[r0 + 0];
                sum += lora_f16_to_f32(static_cast<uint16_t>(bv.x >> 16)) * tp[r0 + 1];
                sum += lora_f16_to_f32(static_cast<uint16_t>(bv.y & 0xFFFFu)) * tp[r0 + 2];
                sum += lora_f16_to_f32(static_cast<uint16_t>(bv.y >> 16)) * tp[r0 + 3];
                sum += lora_f16_to_f32(static_cast<uint16_t>(bv.z & 0xFFFFu)) * tp[r0 + 4];
                sum += lora_f16_to_f32(static_cast<uint16_t>(bv.z >> 16)) * tp[r0 + 5];
                sum += lora_f16_to_f32(static_cast<uint16_t>(bv.w & 0xFFFFu)) * tp[r0 + 6];
                sum += lora_f16_to_f32(static_cast<uint16_t>(bv.w >> 16)) * tp[r0 + 7];
            }
        } else {
            for (int r = 0; r < rank; ++r)
                sum += lora_f16_to_f32(b_row[r]) * tp[r];
        }
        yc[o] += scaling * sum;
    }
}

// One block per column. candidate-v4 parallel phase 1 (whole block, chunked) + phase 2, single
// projection. Shared memory: partial[pairs*chunks] then t[pairs].
__global__ void lora_delta_add_kernel(const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, int in, int out,
                                      int rank, float scaling, const float* __restrict__ x, float* __restrict__ y,
                                      int columns) {
    const int col = blockIdx.x;
    if (col >= columns)
        return;
    const float* xc = x + static_cast<size_t>(col) * static_cast<size_t>(in);
    extern __shared__ float smem[];
    const int chunks = (in + kChunk - 1) / kChunk;
    float* partial = smem;
    float* t = smem + static_cast<size_t>(rank) * chunks;
    lora_phase1<0>(A, nullptr, nullptr, in, rank, xc, partial, t, threadIdx.x);
    lora_phase2<1>(B, nullptr, nullptr, out, 0, 0, rank, scaling, t, y, nullptr, nullptr, col, threadIdx.x);
}

// One block per column; the fused q/k/v delta of one layer in a single launch. q/k/v share `in`
// (structurally: all three read the same c.mixed) and the block's phase-1 structure; each output
// region keeps its own B and y.
__global__ void lora_delta_qkv_kernel(const uint16_t* __restrict__ Aq, const uint16_t* __restrict__ Bq, int out_q,
                                      const uint16_t* __restrict__ Ak, const uint16_t* __restrict__ Bk, int out_k,
                                      const uint16_t* __restrict__ Av, const uint16_t* __restrict__ Bv, int out_v,
                                      int in, int rank, float scaling, const float* __restrict__ x, float* __restrict__ yq,
                                      float* __restrict__ yk, float* __restrict__ yv, int columns) {
    const int col = blockIdx.x;
    if (col >= columns)
        return;
    const float* xc = x + static_cast<size_t>(col) * static_cast<size_t>(in);
    extern __shared__ float smem[];
    const int chunks = (in + kChunk - 1) / kChunk;
    float* partial = smem;
    float* t = smem + static_cast<size_t>(3 * rank) * chunks;
    lora_phase1<1>(Aq, Ak, Av, in, rank, xc, partial, t, threadIdx.x);
    lora_phase2<3>(Bq, Bk, Bv, out_q, out_k, out_v, rank, scaling, t, yq, yk, yv, col, threadIdx.x);
}

}  // namespace

void lora_delta_add(const uint8_t* A, const uint8_t* B, int in, int out, int rank, float scaling, const float* x,
                    float* y, int columns, cudaStream_t stream) {
    if (columns <= 0 || rank <= 0 || in <= 0 || out <= 0)
        return;  // nothing to add
    const int chunks = (in + kChunk - 1) / kChunk;
    const size_t smem = static_cast<size_t>(rank) * (chunks + 1) * sizeof(float);
    if (smem <= kMaxSmem) {
        lora_delta_add_kernel<<<columns, kThreads, smem, stream>>>(reinterpret_cast<const uint16_t*>(A),
                                                                   reinterpret_cast<const uint16_t*>(B), in, out, rank,
                                                                   scaling, x, y, columns);
    } else {
        // Pathological rank: the v3 serial kernel needs only rank floats of shared memory.
        lora_delta_add_serial_kernel<<<columns, kThreads, static_cast<size_t>(rank) * sizeof(float), stream>>>(
            reinterpret_cast<const uint16_t*>(A), reinterpret_cast<const uint16_t*>(B), in, out, rank, scaling, x, y,
            columns);
    }
    TORCH_CUDA_CHECK(cudaGetLastError());
}

void lora_delta_add_qkv(const uint8_t* Aq, const uint8_t* Bq, int out_q, const uint8_t* Ak, const uint8_t* Bk, int out_k,
                        const uint8_t* Av, const uint8_t* Bv, int out_v, int in, int rank, float scaling, const float* x,
                        float* yq, float* yk, float* yv, int columns, cudaStream_t stream) {
    if (columns <= 0 || rank <= 0 || in <= 0 || out_q <= 0 || out_k <= 0 || out_v <= 0)
        return;  // nothing to add
    const int chunks = (in + kChunk - 1) / kChunk;
    const size_t smem = static_cast<size_t>(3 * rank) * (chunks + 1) * sizeof(float);
    if (smem <= kMaxSmem) {
        lora_delta_qkv_kernel<<<columns, kThreads, smem, stream>>>(reinterpret_cast<const uint16_t*>(Aq),
                                                                   reinterpret_cast<const uint16_t*>(Bq), out_q,
                                                                   reinterpret_cast<const uint16_t*>(Ak),
                                                                   reinterpret_cast<const uint16_t*>(Bk), out_k,
                                                                   reinterpret_cast<const uint16_t*>(Av),
                                                                   reinterpret_cast<const uint16_t*>(Bv), out_v, in,
                                                                   rank, scaling, x, yq, yk, yv, columns);
    } else {
        // Pathological rank: three serial launches (the v3 kernel), same result.
        const size_t sm = static_cast<size_t>(rank) * sizeof(float);
        lora_delta_add_serial_kernel<<<columns, kThreads, sm, stream>>>(reinterpret_cast<const uint16_t*>(Aq),
                                                                        reinterpret_cast<const uint16_t*>(Bq), in,
                                                                        out_q, rank, scaling, x, yq, columns);
        lora_delta_add_serial_kernel<<<columns, kThreads, sm, stream>>>(reinterpret_cast<const uint16_t*>(Ak),
                                                                        reinterpret_cast<const uint16_t*>(Bk), in,
                                                                        out_k, rank, scaling, x, yk, columns);
        lora_delta_add_serial_kernel<<<columns, kThreads, sm, stream>>>(reinterpret_cast<const uint16_t*>(Av),
                                                                        reinterpret_cast<const uint16_t*>(Bv), in,
                                                                        out_v, rank, scaling, x, yv, columns);
    }
    TORCH_CUDA_CHECK(cudaGetLastError());
}

}  // namespace torch::kernels

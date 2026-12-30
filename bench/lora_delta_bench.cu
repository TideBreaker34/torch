// candidate-v4 LoRA delta kernel microbenchmark: v3-serial vs v4-parallel/fused, at the real adapter's
// shapes, on the real GPU. This is the overhead-localization instrument for the operator's exclusive
// window: it measures the GPU time of exactly the kernels the engine launches per token (10 targeted
// layers x {q,k,v,o}), so the ~7.0 ms/token v3 delta cost can be attributed and the v4 reduction
// measured directly, without a model load.
//
//   v3-serial : the candidate-v3 kernel (one launch per projection, phase 1 = `rank` threads with a
//               serial chain over `in`). Copied verbatim below from the preserved v3 tree
//               (var/work/torch-candidate-v3-20261229/src/kernels/gemv/lora_delta.cu) so the A/B is
//               against the exact reference that measured 22% overhead.
//   v4        : the candidate-v4 kernels via the engine API (lora_delta_add = parallel phase 1;
//               lora_delta_add_qkv = fused q/k/v in one launch), linked from torch_engine.
//
// Deterministic synthetic F16 factors (fixed seeds); no model, no adapter file, no network. A quick
// numerical check gates BOTH the v3-serial and v4 kernels against an INDEPENDENT CPU double reference
// (scale-aware, the parity test's metric) and checks every output is finite, before timing. The old
// v4-vs-v3 pointwise |v4-v3|/|ref| metric is retained only as a REPORTED statistic: it is
// ill-conditioned under near-zero F32 cancellation (see check_equivalence and lora_delta_bench_diag.cpp).
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "kernels/gemv/lora_delta.h"

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                   \
        cudaError_t s = (call);                                                            \
        if (s != cudaSuccess) {                                                            \
            std::fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__, #call,      \
                         cudaGetErrorString(s));                                           \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ bool aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ float bench_f16_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

// ---- verbatim candidate-v3 serial kernel (reference for the A/B; see the preserved v3 tree) ----
__global__ void v3_serial_kernel(const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, int in, int out,
                                 int rank, float scaling, const float* __restrict__ x, float* __restrict__ y,
                                 int columns) {
    const int col = blockIdx.x;
    if (col >= columns)
        return;
    const float* xc = x + static_cast<size_t>(col) * static_cast<size_t>(in);
    float* yc = y + static_cast<size_t>(col) * static_cast<size_t>(out);
    extern __shared__ float t[];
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
                const uint4 av = a4[c];
                const float4 x0 = x4[2 * c];
                const float4 x1 = x4[2 * c + 1];
                sum += bench_f16_to_f32(static_cast<uint16_t>(av.x & 0xFFFFu)) * x0.x;
                sum += bench_f16_to_f32(static_cast<uint16_t>(av.x >> 16)) * x0.y;
                sum += bench_f16_to_f32(static_cast<uint16_t>(av.y & 0xFFFFu)) * x0.z;
                sum += bench_f16_to_f32(static_cast<uint16_t>(av.y >> 16)) * x0.w;
                sum += bench_f16_to_f32(static_cast<uint16_t>(av.z & 0xFFFFu)) * x1.x;
                sum += bench_f16_to_f32(static_cast<uint16_t>(av.z >> 16)) * x1.y;
                sum += bench_f16_to_f32(static_cast<uint16_t>(av.w & 0xFFFFu)) * x1.z;
                sum += bench_f16_to_f32(static_cast<uint16_t>(av.w >> 16)) * x1.w;
            }
        } else {
            for (int i = 0; i < in; ++i)
                sum += bench_f16_to_f32(a_row[i]) * xc[i];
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
                const uint4 bv = b4[c];
                const int r0 = 8 * c;
                sum += bench_f16_to_f32(static_cast<uint16_t>(bv.x & 0xFFFFu)) * t[r0 + 0];
                sum += bench_f16_to_f32(static_cast<uint16_t>(bv.x >> 16)) * t[r0 + 1];
                sum += bench_f16_to_f32(static_cast<uint16_t>(bv.y & 0xFFFFu)) * t[r0 + 2];
                sum += bench_f16_to_f32(static_cast<uint16_t>(bv.y >> 16)) * t[r0 + 3];
                sum += bench_f16_to_f32(static_cast<uint16_t>(bv.z & 0xFFFFu)) * t[r0 + 4];
                sum += bench_f16_to_f32(static_cast<uint16_t>(bv.z >> 16)) * t[r0 + 5];
                sum += bench_f16_to_f32(static_cast<uint16_t>(bv.w & 0xFFFFu)) * t[r0 + 6];
                sum += bench_f16_to_f32(static_cast<uint16_t>(bv.w >> 16)) * t[r0 + 7];
            }
        } else {
            for (int r = 0; r < rank; ++r)
                sum += bench_f16_to_f32(b_row[r]) * t[r];
        }
        yc[o] += scaling * sum;
    }
}

uint16_t random_f16_bits(uint32_t& rng) {
    const uint32_t sign = (rng >> 31) & 1u;
    const uint32_t exponent = 10u + ((rng >> 16) & 0xFFFFu) % 7u;
    const uint32_t mantissa = rng & 0x3FFu;
    return static_cast<uint16_t>((sign << 15) | (exponent << 10) | mantissa);
}

std::vector<uint16_t> random_f16(size_t n, uint32_t seed) {
    uint32_t rng = seed | 1u;
    std::vector<uint16_t> v(n);
    for (uint16_t& bits : v) {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        bits = random_f16_bits(rng);
    }
    return v;
}

struct Proj {
    std::vector<uint16_t> a, b;
    int in = 0, out = 0, rank = 32;
};

Proj make_proj(int in, int out, int rank, uint32_t seed) {
    Proj p;
    p.in = in;
    p.out = out;
    p.rank = rank;
    p.a = random_f16(static_cast<size_t>(in) * rank, seed);
    p.b = random_f16(static_cast<size_t>(rank) * out, seed + 7919u);
    return p;
}

// Exact host-side F16 -> F32. The factors are normal F16 (exponent field 10..16), so this is exact for
// every F16 input (subnormals, inf/nan included) and matches the device __half2float conversion the
// kernels use. Used only by the CPU reference below, never by the timed kernels.
float host_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) & 1u;
    const uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t man = (uint32_t)h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign << 31;  // +-0
        } else {  // subnormal: value = man * 2^-24
            uint32_t m = man;
            int e = -1;
            while (!(m & 0x400)) {
                m <<= 1;
                e--;
            }
            m &= 0x3FF;
            bits = (sign << 31) | ((uint32_t)(127 + e - 1) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = (sign << 31) | 0x7F800000u | (man << 13);  // inf/nan
    } else {
        bits = (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Independent CPU double reference for ONE column of one projection:
//   y[o] = scaling * sum_r B[o,r] * (sum_i A[i,r] * x[i]),
// with A[i,r] at A[r*in+i] and B[r,o] at B[o*rank+r] (GGUF shape order, same as the kernels). Also
// computes the scale-aware magnitude scale[o] = scaling * sum_r |B[o,r]| * |t[r]| (the sum of
// |products| the parity test's worst_relative uses, tests/parity/device.h). This reference is NOT an
// emulation of either kernel's F32 accumulation order; it is the independent bound both are gated
// against. x points at the column's input slice (x + col*in), exactly what the kernel reads.
void cpu_reference(const Proj& p, float scaling, const float* x, std::vector<double>& want,
                   std::vector<double>& scale) {
    const int in = p.in, out = p.out, rank = p.rank;
    std::vector<double> t(rank, 0.0);
    for (int r = 0; r < rank; ++r) {
        double sum = 0.0;
        const uint16_t* a_row = p.a.data() + static_cast<size_t>(r) * in;
        for (int i = 0; i < in; ++i)
            sum += static_cast<double>(host_f16_to_f32(a_row[i])) * x[i];
        t[r] = sum;
    }
    want.assign(out, 0.0);
    scale.assign(out, 0.0);
    for (int o = 0; o < out; ++o) {
        double sum = 0.0, mag = 0.0;
        const uint16_t* b_row = p.b.data() + static_cast<size_t>(o) * rank;
        for (int r = 0; r < rank; ++r) {
            const double bv = host_f16_to_f32(b_row[r]);
            sum += bv * t[r];
            mag += std::fabs(bv) * std::fabs(t[r]);
        }
        want[o] = static_cast<double>(scaling) * sum;
        scale[o] = static_cast<double>(scaling) * mag;
    }
}

// Median of `rounds` timed rounds of `iters` launches; returns microseconds per launch.
double time_us(void (*launch)(void*), void* arg, int iters, int rounds) {
    std::vector<double> per_round;
    for (int r = 0; r < rounds; ++r) {
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaEventRecord(e0));
        for (int i = 0; i < iters; ++i)
            launch(arg);
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        per_round.push_back(static_cast<double>(ms) * 1000.0 / iters);
    }
    std::sort(per_round.begin(), per_round.end());
    return per_round[per_round.size() / 2];
}

struct BenchArgs {
    const Proj* q;
    const Proj* k;
    const Proj* v;
    const Proj* o;
    float scaling = 2.0f;
    int columns = 1;
    // device pointers (non-const for cudaMalloc/cudaMemcpy/cudaFree; the kernel APIs take const)
    uint16_t *dAq, *dBq, *dAk, *dBk, *dAv, *dBv, *dAo, *dBo;
    float *dx, *dyq, *dyk, *dyv, *dyo;
};

void launch_v3_q(void* p) {
    BenchArgs& b = *static_cast<BenchArgs*>(p);
    v3_serial_kernel<<<b.columns, kThreads, b.q->rank * sizeof(float), 0>>>(
        b.dAq, b.dBq, b.q->in, b.q->out, b.q->rank, b.scaling, b.dx, b.dyq, b.columns);
}
void launch_v3_k(void* p) {
    BenchArgs& b = *static_cast<BenchArgs*>(p);
    v3_serial_kernel<<<b.columns, kThreads, b.k->rank * sizeof(float), 0>>>(
        b.dAk, b.dBk, b.k->in, b.k->out, b.k->rank, b.scaling, b.dx, b.dyk, b.columns);
}
void launch_v3_v(void* p) {
    BenchArgs& b = *static_cast<BenchArgs*>(p);
    v3_serial_kernel<<<b.columns, kThreads, b.v->rank * sizeof(float), 0>>>(
        b.dAv, b.dBv, b.v->in, b.v->out, b.v->rank, b.scaling, b.dx, b.dyv, b.columns);
}
void launch_v3_o(void* p) {
    BenchArgs& b = *static_cast<BenchArgs*>(p);
    v3_serial_kernel<<<b.columns, kThreads, b.o->rank * sizeof(float), 0>>>(
        b.dAo, b.dBo, b.o->in, b.o->out, b.o->rank, b.scaling, b.dx, b.dyo, b.columns);
}
void launch_v4_single_q(void* p) {
    BenchArgs& b = *static_cast<BenchArgs*>(p);
    torch::kernels::lora_delta_add(reinterpret_cast<const uint8_t*>(b.dAq), reinterpret_cast<const uint8_t*>(b.dBq),
                                   b.q->in, b.q->out, b.q->rank, b.scaling, b.dx, b.dyq, b.columns, nullptr);
}
void launch_v4_single_k(void* p) {
    BenchArgs& b = *static_cast<BenchArgs*>(p);
    torch::kernels::lora_delta_add(reinterpret_cast<const uint8_t*>(b.dAk), reinterpret_cast<const uint8_t*>(b.dBk),
                                   b.k->in, b.k->out, b.k->rank, b.scaling, b.dx, b.dyk, b.columns, nullptr);
}
void launch_v4_single_v(void* p) {
    BenchArgs& b = *static_cast<BenchArgs*>(p);
    torch::kernels::lora_delta_add(reinterpret_cast<const uint8_t*>(b.dAv), reinterpret_cast<const uint8_t*>(b.dBv),
                                   b.v->in, b.v->out, b.v->rank, b.scaling, b.dx, b.dyv, b.columns, nullptr);
}
void launch_v4_single_o(void* p) {
    BenchArgs& b = *static_cast<BenchArgs*>(p);
    torch::kernels::lora_delta_add(reinterpret_cast<const uint8_t*>(b.dAo), reinterpret_cast<const uint8_t*>(b.dBo),
                                   b.o->in, b.o->out, b.o->rank, b.scaling, b.dx, b.dyo, b.columns, nullptr);
}
void launch_v4_qkv(void* p) {
    BenchArgs& b = *static_cast<BenchArgs*>(p);
    torch::kernels::lora_delta_add_qkv(reinterpret_cast<const uint8_t*>(b.dAq), reinterpret_cast<const uint8_t*>(b.dBq),
                                       b.q->out, reinterpret_cast<const uint8_t*>(b.dAk),
                                       reinterpret_cast<const uint8_t*>(b.dBk), b.k->out,
                                       reinterpret_cast<const uint8_t*>(b.dAv),
                                       reinterpret_cast<const uint8_t*>(b.dBv), b.v->out, b.q->in, b.q->rank,
                                       b.scaling, b.dx, b.dyq, b.dyk, b.dyv, b.columns, nullptr);
}

// One timed variant: warmup, then 3 rounds x 100 launches, median us/launch.
double bench(void (*launch)(void*), BenchArgs& b) {
    for (int i = 0; i < 20; ++i)
        launch(&b);
    CUDA_CHECK(cudaDeviceSynchronize());
    return time_us(launch, &b, 100, 3);
}

// Numerical equivalence gate: BOTH the v3-serial and v4 kernels must agree with an INDEPENDENT CPU
// double reference within the parity-test scale-aware tolerance (1e-4 of the sum of |products|), and
// every output must be finite. The v4-vs-v3 pointwise |v4-v3|/|ref| metric is retained only as a
// REPORTED statistic: it is ill-conditioned under near-zero F32 cancellation. A delta element can be
// ~1e6x below its term scale (cancellation) while BOTH F32 accumulation orders are correct to
// ~1e-7*scale, so |v4-v3|/|ref| blows up to O(1) with no kernel error. Evidence: the 2026-12-29 GPU
// window's worst pointwise 7.266e-01 is q col 0 idx 8153 with scale-aware |v4-v3|/scale = 2.06e-07
// and |ref|/scale = 2.60e-07 (see bench/lora_delta_bench_diag.cpp, the deterministic CPU regression).
// Near-zero samples are never skipped from the gate: scale is non-zero there, so the scale-aware
// bound applies to every element, including small absolute outputs.
int check_equivalence(BenchArgs& b, const std::vector<float>& x) {
    const int cols = b.columns;
    std::vector<float> yq3(static_cast<size_t>(cols) * b.q->out), yk3(static_cast<size_t>(cols) * b.k->out),
        yv3(static_cast<size_t>(cols) * b.v->out), yo3(static_cast<size_t>(cols) * b.o->out);
    CUDA_CHECK(cudaMemcpy(yq3.data(), b.dyq, yq3.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(yk3.data(), b.dyk, yk3.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(yv3.data(), b.dyv, yv3.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(yo3.data(), b.dyo, yo3.size() * sizeof(float), cudaMemcpyDeviceToHost));
    // Reset and run the v4 path.
    CUDA_CHECK(cudaMemset(b.dyq, 0, yq3.size() * sizeof(float)));
    CUDA_CHECK(cudaMemset(b.dyk, 0, yk3.size() * sizeof(float)));
    CUDA_CHECK(cudaMemset(b.dyv, 0, yv3.size() * sizeof(float)));
    CUDA_CHECK(cudaMemset(b.dyo, 0, yo3.size() * sizeof(float)));
    launch_v4_qkv(&b);
    launch_v4_single_o(&b);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> yq4(yq3.size()), yk4(yk3.size()), yv4(yv3.size()), yo4(yo3.size());
    CUDA_CHECK(cudaMemcpy(yq4.data(), b.dyq, yq4.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(yk4.data(), b.dyk, yk4.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(yv4.data(), b.dyv, yv4.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(yo4.data(), b.dyo, yo4.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Independent CPU double reference + scale-aware magnitude, per projection and column, using the
    // bench's exact factors, scaling and x (the same buffers the GPU kernels read).
    const Proj* projs[4] = {b.q, b.k, b.v, b.o};
    const char* names[4] = {"q 2048x8192", "k 2048x512", "v 2048x512", "o 4096x2048"};
    const std::vector<float>* refs[4] = {&yq3, &yk3, &yv3, &yo3};
    const std::vector<float>* gots[4] = {&yq4, &yk4, &yv4, &yo4};
    double worst_v3_ref = 0.0, worst_v4_ref = 0.0;  // scale-aware |v3-ref|/scale, |v4-ref|/scale (GATED)
    double worst_pointwise = 0.0;                   // |v4-v3|/|ref| over |ref|>1e-6 (REPORTED, ill-conditioned)
    double worst_v4_v3_scale = 0.0;                 // |v4-v3|/scale (REPORTED)
    int wp_proj = -1, wp_col = -1, wp_idx = -1;
    double wp_ref = 0.0, wp_v3 = 0.0, wp_v4 = 0.0, wp_scale = 0.0;
    bool finite_ok = true;
    for (int p = 0; p < 4; ++p) {
        const Proj& pr = *projs[p];
        for (int c = 0; c < cols; ++c) {
            std::vector<double> want, scale;
            cpu_reference(pr, b.scaling, x.data() + static_cast<size_t>(c) * pr.in, want, scale);
            for (int o = 0; o < pr.out; ++o) {
                const size_t i = static_cast<size_t>(c) * pr.out + o;
                const double ref = want[o], sc = scale[o];
                const double v3 = (*refs[p])[i], v4 = (*gots[p])[i];
                if (!std::isfinite(v3) || !std::isfinite(v4) || !std::isfinite(ref))
                    finite_ok = false;
                // GATE: scale-aware error of BOTH implementations vs the independent double reference.
                worst_v3_ref = std::fmax(worst_v3_ref, std::fabs(v3 - ref) / std::fmax(sc, 1e-30));
                worst_v4_ref = std::fmax(worst_v4_ref, std::fabs(v4 - ref) / std::fmax(sc, 1e-30));
                // REPORTED: the old pointwise metric (|ref|>1e-6 skip, as the original gate used, for
                // comparability with the 2026-12-29 FAIL) and the scale-aware |v4-v3|/scale.
                const double d = std::fabs(v4 - v3);
                worst_v4_v3_scale = std::fmax(worst_v4_v3_scale, d / std::fmax(sc, 1e-30));
                if (std::fabs(ref) > 1e-6) {
                    const double rel = d / std::fabs(ref);
                    if (rel > worst_pointwise) {
                        worst_pointwise = rel;
                        wp_proj = p;
                        wp_col = c;
                        wp_idx = o;
                        wp_ref = ref;
                        wp_v3 = v3;
                        wp_v4 = v4;
                        wp_scale = sc;
                    }
                }
            }
        }
    }
    std::printf("equivalence v4 vs v3-serial (columns=%d):\n", cols);
    std::printf("  GATE  scale-aware |v3-ref|/scale worst %.3e (tol 1e-4) %s\n", worst_v3_ref,
                worst_v3_ref <= 1e-4 ? "ok" : "FAIL");
    std::printf("  GATE  scale-aware |v4-ref|/scale worst %.3e (tol 1e-4) %s\n", worst_v4_ref,
                worst_v4_ref <= 1e-4 ? "ok" : "FAIL");
    std::printf("  GATE  finite outputs %s\n", finite_ok ? "ok" : "FAIL");
    std::printf("  STAT  worst pointwise |v4-v3|/|ref| (|ref|>1e-6) %.3e%s\n", worst_pointwise,
                wp_proj >= 0 ? "  [ill-conditioned: near-zero cancellation, see diag]" : "");
    std::printf("  STAT  worst scale-aware |v4-v3|/scale %.3e\n", worst_v4_v3_scale);
    if (wp_proj >= 0)
        std::printf("  STAT  worst pointwise element: %s col %d idx %d ref %.6e v3 %.6e v4 %.6e scale %.4f\n",
                    names[wp_proj], wp_col, wp_idx, wp_ref, wp_v3, wp_v4, wp_scale);
    const bool ok = worst_v3_ref <= 1e-4 && worst_v4_ref <= 1e-4 && finite_ok;
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const int columns = argc > 1 ? std::atoi(argv[1]) : 1;  // 1 = decode, 8 = prefill window
        std::printf("[lora_delta_bench] candidate-v4 kernel microbenchmark (columns=%d, rank=32, scaling=2)\n",
                    columns);
        std::printf("  shapes: q 2048x8192, k 2048x512, v 2048x512, o 4096x2048 (the real adapter)\n");

        Proj q = make_proj(2048, 8192, 32, 11u), k = make_proj(2048, 512, 32, 22u), v = make_proj(2048, 512, 32, 33u),
             o = make_proj(4096, 2048, 32, 44u);
        std::vector<float> x(static_cast<size_t>(columns) * 4096);  // o's in is the widest input
        {
            std::mt19937 rng(1234);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            for (float& f : x)
                f = dist(rng);
        }

        BenchArgs b;
        b.q = &q;
        b.k = &k;
        b.v = &v;
        b.o = &o;
        b.columns = columns;
        CUDA_CHECK(cudaMalloc(&b.dAq, q.a.size() * 2));
        CUDA_CHECK(cudaMalloc(&b.dBq, q.b.size() * 2));
        CUDA_CHECK(cudaMalloc(&b.dAk, k.a.size() * 2));
        CUDA_CHECK(cudaMalloc(&b.dBk, k.b.size() * 2));
        CUDA_CHECK(cudaMalloc(&b.dAv, v.a.size() * 2));
        CUDA_CHECK(cudaMalloc(&b.dBv, v.b.size() * 2));
        CUDA_CHECK(cudaMalloc(&b.dAo, o.a.size() * 2));
        CUDA_CHECK(cudaMalloc(&b.dBo, o.b.size() * 2));
        CUDA_CHECK(cudaMemcpy(b.dAq, q.a.data(), q.a.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(b.dBq, q.b.data(), q.b.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(b.dAk, k.a.data(), k.a.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(b.dBk, k.b.data(), k.b.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(b.dAv, v.a.data(), v.a.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(b.dBv, v.b.data(), v.b.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(b.dAo, o.a.data(), o.a.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(b.dBo, o.b.data(), o.b.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&b.dx, x.size() * 4));
        CUDA_CHECK(cudaMemcpy(b.dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&b.dyq, static_cast<size_t>(columns) * q.out * 4));
        CUDA_CHECK(cudaMalloc(&b.dyk, static_cast<size_t>(columns) * k.out * 4));
        CUDA_CHECK(cudaMalloc(&b.dyv, static_cast<size_t>(columns) * v.out * 4));
        CUDA_CHECK(cudaMalloc(&b.dyo, static_cast<size_t>(columns) * o.out * 4));

        // Numerical equivalence first: the timed kernels must compute the v3 delta.
        CUDA_CHECK(cudaMemset(b.dyq, 0, static_cast<size_t>(columns) * q.out * 4));
        CUDA_CHECK(cudaMemset(b.dyk, 0, static_cast<size_t>(columns) * k.out * 4));
        CUDA_CHECK(cudaMemset(b.dyv, 0, static_cast<size_t>(columns) * v.out * 4));
        CUDA_CHECK(cudaMemset(b.dyo, 0, static_cast<size_t>(columns) * o.out * 4));
        launch_v3_q(&b);
        launch_v3_k(&b);
        launch_v3_v(&b);
        launch_v3_o(&b);
        CUDA_CHECK(cudaDeviceSynchronize());
        if (check_equivalence(b, x) != 0) {
            std::printf("EQUIVALENCE FAIL\n");
            return 1;
        }

        // Per-launch timings (median of 3 rounds x 100 launches).
        const double v3q = bench(launch_v3_q, b), v3k = bench(launch_v3_k, b), v3v = bench(launch_v3_v, b),
                     v3o = bench(launch_v3_o, b);
        const double v4q = bench(launch_v4_single_q, b), v4k = bench(launch_v4_single_k, b),
                     v4v = bench(launch_v4_single_v, b), v4o = bench(launch_v4_single_o, b);
        const double v4qkv = bench(launch_v4_qkv, b);

        std::printf("\n  per-launch GPU time (median us, 3 rounds x 100):\n");
        std::printf("    projection   v3-serial    v4-parallel    speedup\n");
        std::printf("    q 2048x8192  %9.1f    %9.1f    %6.2fx\n", v3q, v4q, v3q / v4q);
        std::printf("    k 2048x512   %9.1f    %9.1f    %6.2fx\n", v3k, v4k, v3k / v4k);
        std::printf("    v 2048x512   %9.1f    %9.1f    %6.2fx\n", v3v, v4v, v3v / v4v);
        std::printf("    o 4096x2048  %9.1f    %9.1f    %6.2fx\n", v3o, v4o, v3o / v4o);
        std::printf("    qkv fused               %9.1f  (one launch)\n", v4qkv);

        // Per-token delta GPU time for the 10 targeted layers.
        const double v3_token = 10.0 * (v3q + v3k + v3v + v3o);
        const double v4_token = 10.0 * (v4qkv + v4o);
        std::printf("\n  PER-TOKEN DELTA GPU TIME (10 layers, columns=%d):\n", columns);
        std::printf("    v3-serial (40 launches): %8.1f us/token\n", v3_token);
        std::printf("    v4 fused+parallel (20 launches): %8.1f us/token\n", v4_token);
        std::printf("    reduction: %.2fx (%.1f%% of v3)\n", v3_token / v4_token, 100.0 * v4_token / v3_token);
        std::printf("    v3 measured overhead was ~7000 us/token end-to-end (24.6 -> 31.6 ms/token)\n");

        CUDA_CHECK(cudaFree(b.dAq));
        CUDA_CHECK(cudaFree(b.dBq));
        CUDA_CHECK(cudaFree(b.dAk));
        CUDA_CHECK(cudaFree(b.dBk));
        CUDA_CHECK(cudaFree(b.dAv));
        CUDA_CHECK(cudaFree(b.dBv));
        CUDA_CHECK(cudaFree(b.dAo));
        CUDA_CHECK(cudaFree(b.dBo));
        CUDA_CHECK(cudaFree(b.dx));
        CUDA_CHECK(cudaFree(b.dyq));
        CUDA_CHECK(cudaFree(b.dyk));
        CUDA_CHECK(cudaFree(b.dyv));
        CUDA_CHECK(cudaFree(b.dyo));
        std::printf("\nBENCH DONE\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[lora_delta_bench] exception: %s\n", e.what());
        return 1;
    }
}

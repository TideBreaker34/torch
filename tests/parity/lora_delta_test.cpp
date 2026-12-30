// Parity of the LoRA delta kernels (src/kernels/gemv/lora_delta.cu) with the CPU reference (src/model/lora.cpp):
// the low-rank delta the GPU adds to a base output must equal the reference delta, at the real adapter's shapes
// (decode = 1 column, prefill = several), on the vector path (in and rank multiples of 8, aligned buffers) and the
// scalar fallback (odd shapes), and at the real scaling. Synthetic finite F16 factors; no model and no adapter file
// are read.
//
// candidate-v4: phase 1 is parallel over the block (chunked partial dot products + a shared-memory reduction) and
// q/k/v are fused into one launch, so the F32 accumulation ORDER differs from candidate-v3's strictly serial chain.
// Results therefore match the double reference within F32 rounding (~1e-7 relative), not bitwise; the tolerance
// below is unchanged and covers it. The fused kernel is additionally checked against three separate single-
// projection launches (dispatch equivalence) and against a hand-computable known value (conversion canary).
//
// Tolerance: 1e-4 relative to the sum of |products|. That is ~100x tighter than the Q8_0 base output's own
// quantization noise (~1e-2), robust to F32 accumulation over the 4096-term o projection, and four or more orders
// of magnitude tighter than any real kernel bug (a wrong order, load or scaling is O(1), not 1e-4).
#include "kernels/gemv/lora_delta.h"
#include "model/lora.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../unit/check.h"
#include "device.h"
#include "formats/dequant.h"

using namespace torch;
using test::DeviceBuffer;

namespace {

// A finite, moderate F16 bit pattern written directly (no float->half conversion needed): random sign, exponent
// field 10..16 (values ~2^-5 .. 2^2, all normal and finite), random 10-bit mantissa. The reference and the kernel
// read these same bits through fp16_to_f32, so they agree on every value.
uint16_t random_f16_bits(uint32_t& rng) {
    const uint32_t sign = (rng >> 31) & 1u;
    const uint32_t exponent = 10u + ((rng >> 16) & 0xFFFFu) % 7u;
    const uint32_t mantissa = rng & 0x3FFu;
    return static_cast<uint16_t>((sign << 15) | (exponent << 10) | mantissa);
}

std::vector<uint16_t> random_f16(size_t n, uint32_t seed) {
    uint32_t rng = seed | 1u;  // xorshift state, never zero
    std::vector<uint16_t> v(n);
    for (uint16_t& bits : v) {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        bits = random_f16_bits(rng);
    }
    return v;
}

// A synthetic projection with the given shape and finite random F16 factors.
model::LoraProjection make_projection(int in, int out, int rank, uint32_t seed) {
    model::LoraProjection p;
    p.in = in;
    p.out = out;
    p.rank = rank;
    p.name = "synthetic";
    p.a = random_f16(static_cast<size_t>(in) * rank, seed);
    p.b = random_f16(static_cast<size_t>(rank) * out, seed + 7919u);
    return p;
}

// Double-precision reference delta and a robust magnitude scale (the sum of |products| per output), from the same
// F16 factors and input. Mirrors the gemv parity tests' reference.
void reference(const model::LoraProjection& p, float scaling, const float* x, std::vector<double>& want,
               std::vector<double>& scale) {
    const int in = p.in, out = p.out, rank = p.rank;
    std::vector<double> t(rank, 0.0);
    for (int r = 0; r < rank; ++r) {
        double sum = 0.0;
        const uint16_t* a_row = p.a.data() + static_cast<size_t>(r) * in;
        for (int i = 0; i < in; ++i)
            sum += static_cast<double>(fp16_to_f32(a_row[i])) * x[i];
        t[r] = sum;
    }
    want.assign(static_cast<size_t>(out), 0.0);
    scale.assign(static_cast<size_t>(out), 0.0);
    for (int o = 0; o < out; ++o) {
        double sum = 0.0, mag = 0.0;
        const uint16_t* b_row = p.b.data() + static_cast<size_t>(o) * rank;
        for (int r = 0; r < rank; ++r) {
            const double b = fp16_to_f32(b_row[r]);
            sum += b * t[r];
            mag += std::fabs(b) * std::fabs(t[r]);
        }
        want[static_cast<size_t>(o)] = static_cast<double>(scaling) * sum;
        scale[static_cast<size_t>(o)] = static_cast<double>(scaling) * mag;
    }
}

// One column: the GPU kernel (y starts at zero, the delta is added in place) and the engine's CPU reference must
// each match the double reference within tolerance.
void check_shape(int in, int out, int rank, float scaling, const char* label) {
    const model::LoraProjection p = make_projection(in, out, rank, 1000u + static_cast<uint32_t>(in * 31 + out + rank));
    std::vector<float> x(static_cast<size_t>(in));
    for (int i = 0; i < in; ++i)
        x[static_cast<size_t>(i)] = static_cast<float>((i * 37) % 101) / 50.0f - 1.0f;  // deterministic, [-1, 1]

    std::vector<double> want, scale;
    reference(p, scaling, x.data(), want, scale);

    std::vector<float> cpu(out, 0.0f);
    model::lora_delta_cpu(p, scaling, x.data(), cpu.data());
    CHECK(test::report((std::string(label) + " | cpu reference").c_str(),
                       test::worst_relative(cpu, want, scale), 1e-4));

    DeviceBuffer<uint16_t> dA(p.a), dB(p.b);
    DeviceBuffer<float> dx(x), dy(static_cast<size_t>(out));
    TORCH_CUDA_CHECK(cudaMemset(dy.get(), 0, dy.bytes()));
    kernels::lora_delta_add(reinterpret_cast<const uint8_t*>(dA.get()), reinterpret_cast<const uint8_t*>(dB.get()), in,
                            out, rank, scaling, dx.get(), dy.get(), 1, nullptr);
    const std::vector<float> got = dy.download();
    CHECK(test::report((std::string(label) + " | gpu kernel").c_str(), test::worst_relative(got, want, scale), 1e-4));
}

// A multi-column (prefill-width) launch: every column's delta must match the one-column reference for that column.
void check_columns(int in, int out, int rank, float scaling, int columns) {
    const model::LoraProjection p = make_projection(in, out, rank, 2000u + static_cast<uint32_t>(in * 31 + out + rank));
    std::vector<float> x(static_cast<size_t>(columns) * in);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = static_cast<float>((i * 41) % 101) / 50.0f - 1.0f;

    DeviceBuffer<uint16_t> dA(p.a), dB(p.b);
    DeviceBuffer<float> dx(x), dy(static_cast<size_t>(columns) * out);
    TORCH_CUDA_CHECK(cudaMemset(dy.get(), 0, dy.bytes()));
    kernels::lora_delta_add(reinterpret_cast<const uint8_t*>(dA.get()), reinterpret_cast<const uint8_t*>(dB.get()), in,
                            out, rank, scaling, dx.get(), dy.get(), columns, nullptr);
    const std::vector<float> got = dy.download();

    double worst = 0.0;
    for (int c = 0; c < columns; ++c) {
        std::vector<double> want, scale;
        reference(p, scaling, x.data() + static_cast<size_t>(c) * in, want, scale);
        const std::vector<float> col(got.begin() + static_cast<size_t>(c) * out,
                                     got.begin() + static_cast<size_t>(c + 1) * out);
        worst = std::fmax(worst, test::worst_relative(col, want, scale));
    }
    const std::string label = std::string("columns=") + std::to_string(columns) + " " + std::to_string(in) + "x" +
                              std::to_string(out) + " r" + std::to_string(rank);
    CHECK(test::report(label.c_str(), worst, 1e-4));
}

// A known-value canary for the device F16 conversion itself. in=rank=out=1, scaling=1, with
// A[0,0] = F16 1.0 (0x3C00), B[0,0] = F16 2.0 (0x4000), x[0] = 3.0, so the delta is exactly
// 1.0 * 2.0 * (1.0 * 3.0) = 6.0 and y (starting at 0) must be 6.0. This exercises the scalar route's
// F16->F32 conversion on both factors with values whose product is hand-computable: if the device
// conversion is wrong (the candidate-v2 defect: std::bit_cast in fp16_to_f32 on device), the result is
// garbage and this fails with an obvious number rather than a subtle relative error. The random checks
// below cover the vector route and many bit patterns; this one is the unambiguous conversion detector.
void check_conversion_canary() {
    model::LoraProjection p;
    p.name = "canary";
    p.in = 1;
    p.out = 1;
    p.rank = 1;
    p.a = {static_cast<uint16_t>(0x3C00)};  // F16 1.0
    p.b = {static_cast<uint16_t>(0x4000)};  // F16 2.0
    const float x = 3.0f;
    const float want = 6.0f;  // scaling(1) * B(2) * (A(1) * x(3))

    DeviceBuffer<uint16_t> dA(p.a), dB(p.b);
    DeviceBuffer<float> dx(1), dy(1);
    dx.upload(std::vector<float>{x});
    TORCH_CUDA_CHECK(cudaMemset(dy.get(), 0, dy.bytes()));
    kernels::lora_delta_add(reinterpret_cast<const uint8_t*>(dA.get()), reinterpret_cast<const uint8_t*>(dB.get()),
                            1, 1, 1, 1.0f, dx.get(), dy.get(), 1, nullptr);
    const float got = dy.download()[0];
    const bool ok = std::fabs(got - want) <= 1e-3f * std::fabs(want);
    std::printf("%-40s got %.6f want %.6f %s\n", "conversion canary 1*2*(1*3)", got, want, ok ? "ok" : "FAIL");
    CHECK(ok);
}

// candidate-v4 fused q/k/v kernel: one launch adds all three deltas. Each output is checked against the
// double reference for its projection, and the whole result against three separate single-projection
// launches (dispatch equivalence: fusion must not change what is computed, only how it is launched).
void check_qkv(int in, int out_q, int out_k, int out_v, int rank, float scaling, int columns, const char* label) {
    const model::LoraProjection pq =
        make_projection(in, out_q, rank, 3000u + static_cast<uint32_t>(in * 31 + out_q + rank));
    const model::LoraProjection pk =
        make_projection(in, out_k, rank, 3100u + static_cast<uint32_t>(in * 31 + out_k + rank));
    const model::LoraProjection pv =
        make_projection(in, out_v, rank, 3200u + static_cast<uint32_t>(in * 31 + out_v + rank));
    std::vector<float> x(static_cast<size_t>(columns) * in);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = static_cast<float>((i * 43) % 101) / 50.0f - 1.0f;  // deterministic, [-1, 1]

    DeviceBuffer<uint16_t> dAq(pq.a), dBq(pq.b), dAk(pk.a), dBk(pk.b), dAv(pv.a), dBv(pv.b);
    DeviceBuffer<float> dx(x);
    const size_t nq = static_cast<size_t>(columns) * out_q, nk = static_cast<size_t>(columns) * out_k,
                 nv = static_cast<size_t>(columns) * out_v;
    DeviceBuffer<float> dyq(nq), dyk(nk), dyv(nv);
    TORCH_CUDA_CHECK(cudaMemset(dyq.get(), 0, dyq.bytes()));
    TORCH_CUDA_CHECK(cudaMemset(dyk.get(), 0, dyk.bytes()));
    TORCH_CUDA_CHECK(cudaMemset(dyv.get(), 0, dyv.bytes()));
    kernels::lora_delta_add_qkv(reinterpret_cast<const uint8_t*>(dAq.get()), reinterpret_cast<const uint8_t*>(dBq.get()),
                                out_q, reinterpret_cast<const uint8_t*>(dAk.get()), reinterpret_cast<const uint8_t*>(dBk.get()),
                                out_k, reinterpret_cast<const uint8_t*>(dAv.get()), reinterpret_cast<const uint8_t*>(dBv.get()),
                                out_v, in, rank, scaling, dx.get(), dyq.get(), dyk.get(), dyv.get(), columns, nullptr);
    const std::vector<float> gotq = dyq.download(), gotk = dyk.download(), gotv = dyv.download();

    // Against the double reference, per projection and per column.
    double worst = 0.0;
    const model::LoraProjection* ps[3] = {&pq, &pk, &pv};
    const std::vector<float>* gots[3] = {&gotq, &gotk, &gotv};
    const int outs[3] = {out_q, out_k, out_v};
    for (int p = 0; p < 3; ++p) {
        for (int c = 0; c < columns; ++c) {
            std::vector<double> want, scale;
            reference(*ps[p], scaling, x.data() + static_cast<size_t>(c) * in, want, scale);
            const std::vector<float> col(gots[p]->begin() + static_cast<size_t>(c) * outs[p],
                                         gots[p]->begin() + static_cast<size_t>(c + 1) * outs[p]);
            worst = std::fmax(worst, test::worst_relative(col, want, scale));
        }
    }
    CHECK(test::report((std::string(label) + " | fused vs double reference").c_str(), worst, 1e-4));

    // Dispatch equivalence: three separate single-projection launches must produce the same deltas.
    DeviceBuffer<float> seqq(nq), seqk(nk), seqv(nv);
    TORCH_CUDA_CHECK(cudaMemset(seqq.get(), 0, seqq.bytes()));
    TORCH_CUDA_CHECK(cudaMemset(seqk.get(), 0, seqk.bytes()));
    TORCH_CUDA_CHECK(cudaMemset(seqv.get(), 0, seqv.bytes()));
    kernels::lora_delta_add(reinterpret_cast<const uint8_t*>(dAq.get()), reinterpret_cast<const uint8_t*>(dBq.get()), in,
                            out_q, rank, scaling, dx.get(), seqq.get(), columns, nullptr);
    kernels::lora_delta_add(reinterpret_cast<const uint8_t*>(dAk.get()), reinterpret_cast<const uint8_t*>(dBk.get()), in,
                            out_k, rank, scaling, dx.get(), seqk.get(), columns, nullptr);
    kernels::lora_delta_add(reinterpret_cast<const uint8_t*>(dAv.get()), reinterpret_cast<const uint8_t*>(dBv.get()), in,
                            out_v, rank, scaling, dx.get(), seqv.get(), columns, nullptr);
    const std::vector<float> seq[3] = {seqq.download(), seqk.download(), seqv.download()};
    double worst_seq = 0.0;
    for (int p = 0; p < 3; ++p) {
        for (int c = 0; c < columns; ++c) {
            std::vector<double> want, scale;
            reference(*ps[p], scaling, x.data() + static_cast<size_t>(c) * in, want, scale);
            for (int i = 0; i < outs[p]; ++i) {
                const size_t at = static_cast<size_t>(c) * outs[p] + i;
                const double d = std::fabs(static_cast<double>((*gots[p])[at]) - seq[p][at]);
                const double m = scale[static_cast<size_t>(i)];
                worst_seq = std::fmax(worst_seq, m > 0.0 ? d / m : d);
            }
        }
    }
    CHECK(test::report((std::string(label) + " | fused vs 3 separate launches").c_str(), worst_seq, 1e-4));
}

// The fused kernel's own known-value canary: q/k/v all 1x1x1, A=F16 1.0, B=F16 2.0, x=3.0, scaling 1,
// so every output must be exactly 6.0. An unambiguous detector for the fused path's conversion and
// pair mapping (a wrong proj/segment mapping shows up as a wrong value here).
void check_qkv_canary() {
    const std::vector<uint16_t> a{static_cast<uint16_t>(0x3C00)};  // F16 1.0
    const std::vector<uint16_t> b{static_cast<uint16_t>(0x4000)};  // F16 2.0
    DeviceBuffer<uint16_t> dA(a), dB(b);
    DeviceBuffer<float> dx(1), dyq(1), dyk(1), dyv(1);
    dx.upload(std::vector<float>{3.0f});
    TORCH_CUDA_CHECK(cudaMemset(dyq.get(), 0, dyq.bytes()));
    TORCH_CUDA_CHECK(cudaMemset(dyk.get(), 0, dyk.bytes()));
    TORCH_CUDA_CHECK(cudaMemset(dyv.get(), 0, dyv.bytes()));
    kernels::lora_delta_add_qkv(reinterpret_cast<const uint8_t*>(dA.get()), reinterpret_cast<const uint8_t*>(dB.get()), 1,
                                reinterpret_cast<const uint8_t*>(dA.get()), reinterpret_cast<const uint8_t*>(dB.get()), 1,
                                reinterpret_cast<const uint8_t*>(dA.get()), reinterpret_cast<const uint8_t*>(dB.get()), 1,
                                1, 1, 1.0f, dx.get(), dyq.get(), dyk.get(), dyv.get(), 1, nullptr);
    const std::vector<float> gq = dyq.download(), gk = dyk.download(), gv = dyv.download();
    const bool ok = gq[0] == 6.0f && gk[0] == 6.0f && gv[0] == 6.0f;
    std::printf("%-40s q %.6f k %.6f v %.6f %s\n", "fused canary 1*2*(1*3) x3", gq[0], gk[0], gv[0],
                ok ? "ok" : "FAIL");
    CHECK(ok);
}

}  // namespace

int main() {
    const int before = test::failures;
    try {
        std::printf("[lora_delta] GPU delta kernel vs CPU/double reference (synthetic finite F16 factors)\n");
        // The unambiguous device-conversion detector first: a hand-computable known value, so a broken
        // device F16->F32 conversion (the candidate-v2 defect) fails loudly here before any random check.
        check_conversion_canary();
        // The real adapter's shapes (Qwen4-35B-A3B): q/k/v in=2048, o in=4096, rank 32, scaling alpha/rank = 2.
        check_shape(2048, 8192, 32, 2.0f, "q 2048x8192 r32 s2");
        check_shape(2048, 512, 32, 2.0f, "k 2048x512 r32 s2");
        check_shape(2048, 512, 32, 2.0f, "v 2048x512 r32 s2");
        check_shape(4096, 2048, 32, 2.0f, "o 4096x2048 r32 s2");
        // Decode (one column) and prefill-width multi-column launches at the real shapes.
        check_columns(2048, 8192, 32, 2.0f, 1);
        check_columns(2048, 512, 32, 2.0f, 8);
        check_columns(4096, 2048, 32, 2.0f, 8);
        // Scalar fallback: in and rank neither a multiple of 8.
        check_shape(7, 5, 3, 1.0f, "scalar 7x5 r3");
        check_shape(13, 9, 5, 0.5f, "scalar 13x9 r5");
        // Mixed path selection: vector A with scalar B, and scalar A with vector B.
        check_shape(8, 6, 3, 1.0f, "vecA scalarB 8x6 r3");
        check_shape(7, 8, 8, 1.0f, "scalarA vecB 7x8 r8");
        // Another scaling.
        check_shape(2048, 512, 32, 1.0f, "scaling1 2048x512 r32");

        // candidate-v4 fused q/k/v kernel: the real adapter's shapes (q 2048x8192, k/v 2048x512,
        // shared in=2048, rank 32, scaling 2), decode and prefill-width columns.
        check_qkv_canary();
        check_qkv(2048, 8192, 512, 512, 32, 2.0f, 1, "qkv fused 2048x(8192+512+512) r32 s2");
        check_qkv(2048, 8192, 512, 512, 32, 2.0f, 8, "qkv fused columns=8");
        check_qkv(2048, 512, 512, 512, 32, 1.0f, 1, "qkv fused scaling1");
        // Degenerate fused shapes: rank 1 (pairs=3), odd in/out (scalar phase-1 and phase-2 paths),
        // and rank 100 (pairs=300 > 256 threads: exercises the strided reduction loop).
        check_qkv(1, 1, 1, 1, 1, 1.0f, 1, "qkv fused 1x1x1 r1");
        check_qkv(7, 5, 3, 9, 3, 0.5f, 1, "qkv fused scalar 7x(5+3+9) r3");
        check_qkv(2048, 64, 64, 64, 100, 2.0f, 1, "qkv fused rank100 (pairs>threads)");

        // The launcher's no-op guard: columns <= 0 leaves y untouched (nothing launched).
        {
            const model::LoraProjection p = make_projection(8, 4, 2, 42u);
            DeviceBuffer<uint16_t> dA(p.a), dB(p.b);
            DeviceBuffer<float> dx(4), dy(4);
            const std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f}, sentinel = {7.0f, 8.0f, 9.0f, 10.0f};
            dx.upload(x);
            dy.upload(sentinel);
            kernels::lora_delta_add(reinterpret_cast<const uint8_t*>(dA.get()), reinterpret_cast<const uint8_t*>(dB.get()),
                                    8, 4, 2, 2.0f, dx.get(), dy.get(), 0, nullptr);
            CHECK(dy.download() == sentinel);  // unchanged
            std::printf("%-40s %s\n", "columns=0 no-op leaves y", "ok");
        }
        // The fused launcher's no-op guard: columns <= 0 leaves all three outputs untouched.
        {
            const std::vector<uint16_t> a = make_projection(8, 4, 2, 42u).a;
            const std::vector<uint16_t> b = make_projection(8, 4, 2, 42u).b;
            DeviceBuffer<uint16_t> dA(a), dB(b);
            DeviceBuffer<float> dx(4), dyq(4), dyk(4), dyv(4);
            const std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f}, sentinel = {7.0f, 8.0f, 9.0f, 10.0f};
            dx.upload(x);
            dyq.upload(sentinel);
            dyk.upload(sentinel);
            dyv.upload(sentinel);
            kernels::lora_delta_add_qkv(reinterpret_cast<const uint8_t*>(dA.get()), reinterpret_cast<const uint8_t*>(dB.get()),
                                        4, reinterpret_cast<const uint8_t*>(dA.get()), reinterpret_cast<const uint8_t*>(dB.get()),
                                        4, reinterpret_cast<const uint8_t*>(dA.get()), reinterpret_cast<const uint8_t*>(dB.get()),
                                        4, 8, 2, 2.0f, dx.get(), dyq.get(), dyk.get(), dyv.get(), 0, nullptr);
            CHECK(dyq.download() == sentinel && dyk.download() == sentinel && dyv.download() == sentinel);
            std::printf("%-40s %s\n", "qkv columns=0 no-op leaves y", "ok");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[lora_delta] exception: %s\n", e.what());
        ++test::failures;
    }
    const int new_failures = test::failures - before;
    std::printf("[lora_delta] %s (%d new failure(s))\n", new_failures == 0 ? "ALL CHECKS PASSED" : "FAILURES",
                new_failures);
    return torch::test::test_exit_code();
}
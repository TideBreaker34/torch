// CPU root-cause diagnostic for the candidate-v4 bench equivalence FAIL (worst pointwise relative
// 7.266e-01, identical for columns=1 and 8). Reproduces the bench's EXACT random seeds, factor layouts,
// scaling and x (bench/lora_delta_bench.cu), computes an INDEPENDENT CPU double reference plus the
// scale-aware magnitude (sum of |products|, the metric the GPU parity test lora_delta_test.cpp uses and
// PASSED at these same shapes), emulates BOTH F32 accumulation orders (v3 single serial FMA chain vs v4
// 256-element chunked FMA chains + chunk-order reduction), and pinpoints the offending element.
//
// No GPU, no model, no adapter file, no network. Deterministic. Compile: g++ -O2 -std=c++17.
//
// WHY the bench metric is ill-conditioned: it gates on |v4-v3| / |v3| with a fixed absolute skip
// (|v3|>1e-6). The delta y is a sum of ~rank terms each of magnitude ~ the term scale S (here S ~
// hundreds), so y is typically O(S) but individual y elements can be arbitrarily close to zero through
// cancellation. At such an element |v3| is tiny while the F32 rounding difference between the two
// accumulation orders is ~1e-7*S (set by S, NOT by |y|), so |v4-v3|/|y| blows up to O(1) even though
// BOTH v3 and v4 are correct to ~1e-7*S against the double reference. The scale-aware metric
// |v4-v3|/S stays ~1e-7. This diagnostic proves exactly that at the offending element.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

// ---- exact F16 -> F32 (the factors are normal F16, exponent field 10..16; this is exact for them) ----
static float f16bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h >> 15) & 1u;
    const uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t man = (uint32_t)h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) { bits = sign << 31; }                       // +-0
        else {                                                       // subnormal: value = man * 2^-24
            uint32_t m = man; int e = -1;
            while (!(m & 0x400)) { m <<= 1; e--; }
            m &= 0x3FF;
            bits = (sign << 31) | ((uint32_t)(127 + e - 1) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = (sign << 31) | 0x7F800000u | (man << 13);            // inf/nan
    } else {
        bits = (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    __builtin_memcpy(&f, &bits, 4);
    return f;
}

// ---- verbatim from bench/lora_delta_bench.cu (same xorshift + bit layout) ----
static uint16_t random_f16_bits(uint32_t& rng) {
    const uint32_t sign = (rng >> 31) & 1u;
    const uint32_t exponent = 10u + ((rng >> 16) & 0xFFFFu) % 7u;
    const uint32_t mantissa = rng & 0x3FFu;
    return static_cast<uint16_t>((sign << 15) | (exponent << 10) | mantissa);
}
static std::vector<uint16_t> random_f16(size_t n, uint32_t seed) {
    uint32_t rng = seed | 1u;
    std::vector<uint16_t> v(n);
    for (uint16_t& bits : v) {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        bits = random_f16_bits(rng);
    }
    return v;
}
struct Proj { std::vector<uint16_t> a, b; int in = 0, out = 0, rank = 32; };
static Proj make_proj(int in, int out, int rank, uint32_t seed) {
    Proj p; p.in = in; p.out = out; p.rank = rank;
    p.a = random_f16(static_cast<size_t>(in) * rank, seed);
    p.b = random_f16(static_cast<size_t>(rank) * out, seed + 7919u);
    return p;
}

// ---- independent CPU double reference + scale-aware magnitude (mirrors lora_delta_test.cpp reference()) ----
// A[i,r] at A[r*in+i]; B[r,o] at B[o*rank+r]; y[o] = scaling * sum_r B[o,r] * (sum_i A[i,r]*x[i]).
static void reference(const Proj& p, float scaling, const float* x, std::vector<double>& want,
                      std::vector<double>& scale) {
    const int in = p.in, out = p.out, rank = p.rank;
    std::vector<double> t(rank, 0.0);
    for (int r = 0; r < rank; ++r) {
        double sum = 0.0;
        const uint16_t* a_row = p.a.data() + static_cast<size_t>(r) * in;
        for (int i = 0; i < in; ++i) sum += static_cast<double>(f16bits_to_f32(a_row[i])) * x[i];
        t[r] = sum;
    }
    want.assign(out, 0.0); scale.assign(out, 0.0);
    for (int o = 0; o < out; ++o) {
        double sum = 0.0, mag = 0.0;
        const uint16_t* b_row = p.b.data() + static_cast<size_t>(o) * rank;
        for (int r = 0; r < rank; ++r) {
            const double b = f16bits_to_f32(b_row[r]);
            sum += b * t[r];
            mag += std::fabs(b) * std::fabs(t[r]);
        }
        want[o] = static_cast<double>(scaling) * sum;
        scale[o] = static_cast<double>(scaling) * mag;   // sum of |products| (the parity-test scale)
    }
}

// ---- v3 F32 emulation: ONE serial FMA chain over all `in` terms (the protected v3 order) ----
static void v3_serial(const Proj& p, float scaling, const float* x, std::vector<float>& y) {
    const int in = p.in, out = p.out, rank = p.rank;
    std::vector<float> t(rank, 0.0f);
    for (int r = 0; r < rank; ++r) {
        float sum = 0.0f;
        const uint16_t* a_row = p.a.data() + static_cast<size_t>(r) * in;
        for (int i = 0; i < in; ++i) sum = std::fmaf(f16bits_to_f32(a_row[i]), x[i], sum);
        t[r] = sum;
    }
    y.assign(out, 0.0f);
    for (int o = 0; o < out; ++o) {
        float sum = 0.0f;
        const uint16_t* b_row = p.b.data() + static_cast<size_t>(o) * rank;
        for (int r = 0; r < rank; ++r) sum = std::fmaf(f16bits_to_f32(b_row[r]), t[r], sum);
        y[o] = static_cast<float>(scaling) * sum;   // scaling=2.0 is a power of two -> exact
    }
}

// ---- v4 F32 emulation: phase 1 = 256-element chunked FMA chains, combined by plain adds in chunk
// order; phase 2 = same serial-in-r FMA chain as v3 (identical order, different t). kChunk=256. ----
static void v4_parallel(const Proj& p, float scaling, const float* x, std::vector<float>& y) {
    const int in = p.in, out = p.out, rank = p.rank;
    const int kChunk = 256;
    const int chunks = (in + kChunk - 1) / kChunk;
    std::vector<float> t(rank, 0.0f);
    std::vector<float> partial(static_cast<size_t>(rank) * chunks, 0.0f);
    for (int r = 0; r < rank; ++r) {
        const uint16_t* a_row = p.a.data() + static_cast<size_t>(r) * in;
        for (int c = 0; c < chunks; ++c) {
            const int start = c * kChunk;
            const int end = std::min(start + kChunk, in);
            float sum = 0.0f;
            for (int i = start; i < end; ++i) sum = std::fmaf(f16bits_to_f32(a_row[i]), x[i], sum);
            partial[static_cast<size_t>(r) * chunks + c] = sum;
        }
        float s = 0.0f;   // combine chunk partials in chunk order (plain F32 adds, as the kernel does)
        for (int c = 0; c < chunks; ++c) s += partial[static_cast<size_t>(r) * chunks + c];
        t[r] = s;
    }
    y.assign(out, 0.0f);
    for (int o = 0; o < out; ++o) {
        float sum = 0.0f;
        const uint16_t* b_row = p.b.data() + static_cast<size_t>(o) * rank;
        for (int r = 0; r < rank; ++r) sum = std::fmaf(f16bits_to_f32(b_row[r]), t[r], sum);
        y[o] = static_cast<float>(scaling) * sum;
    }
}

int main() {
    // EXACT bench configuration: q 2048x8192 s11, k 2048x512 s22, v 2048x512 s33, o 4096x2048 s44,
    // rank 32, scaling 2.0, x = mt19937(1234) uniform(-1,1) over columns*4096. Column 0 is identical
    // for columns=1 and columns=8 (same PRNG prefix), which is why the GPU bench reported the SAME
    // worst 7.266e-01 for both. We diagnose column 0.
    const float scaling = 2.0f;
    Proj q = make_proj(2048, 8192, 32, 11u), k = make_proj(2048, 512, 32, 22u),
         v = make_proj(2048, 512, 32, 33u), o = make_proj(4096, 2048, 32, 44u);
    const int columns = 1;
    std::vector<float> x(static_cast<size_t>(columns) * 4096);
    { std::mt19937 rng(1234); std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
      for (float& f : x) f = dist(rng); }

    struct { const char* name; const Proj* p; const float* xcol; int in_stride; } P[4] = {
        {"q 2048x8192", &q, x.data(), 2048}, {"k 2048x512", &k, x.data(), 2048},
        {"v 2048x512", &v, x.data(), 2048}, {"o 4096x2048", &o, x.data(), 4096}};

    // Global accumulators for the regression gate and the reported statistics.
    double worst_v3_ref = 0.0, worst_v4_ref = 0.0;  // scale-aware |v3-ref|/scale, |v4-ref|/scale (GATE)
    double worst_pointwise = 0.0, worst_pointwise_scaleaware = 0.0;
    int wp_proj = -1, wp_idx = -1;
    double wp_ref = 0, wp_v3 = 0, wp_v4 = 0, wp_scale = 0;
    // Also track the element with the smallest |ref|/scale (the cancellation culprit, exact from double).
    double min_ratio = 1e300; int min_proj = -1, min_idx = -1;
    double min_ref = 0, min_scale = 0;
    // Finite-output check. Small absolute outputs are covered by the scale-aware gate (scale is
    // non-zero there, so the bound applies to every element); a non-finite output is a hard failure
    // regardless of magnitude.
    bool finite_ok = true;

    for (int pi = 0; pi < 4; ++pi) {
        const Proj& p = *P[pi].p;
        const float* xc = P[pi].xcol;   // column 0 -> x[0..in-1]
        std::vector<double> want, scale;
        reference(p, scaling, xc, want, scale);
        std::vector<float> y3, y4;
        v3_serial(p, scaling, xc, y3);
        v4_parallel(p, scaling, xc, y4);

        for (int i = 0; i < p.out; ++i) {
            const double ref = want[i], sc = scale[i];
            const double v3 = y3[i], v4 = y4[i];
            const double d = std::fabs(v4 - v3);                 // |v4 - v3| (the bench's difference)
            if (!std::isfinite(v3) || !std::isfinite(v4) || !std::isfinite(ref))
                finite_ok = false;
            // GATE: scale-aware error of BOTH F32 orders vs the independent double reference.
            worst_v3_ref = std::fmax(worst_v3_ref, std::fabs(v3 - ref) / std::fmax(sc, 1e-30));
            worst_v4_ref = std::fmax(worst_v4_ref, std::fabs(v4 - ref) / std::fmax(sc, 1e-30));
            // bench pointwise metric: d/|ref| with |ref|>1e-6 skip (REPORTED statistic only)
            if (std::fabs(ref) > 1e-6) {
                const double rel = d / std::fabs(ref);
                if (rel > worst_pointwise) {
                    worst_pointwise = rel; wp_proj = pi; wp_idx = i;
                    wp_ref = ref; wp_v3 = v3; wp_v4 = v4; wp_scale = sc;
                }
            }
            // scale-aware metric: d/scale (what the parity test gates on)
            const double sa = d / std::fmax(sc, 1e-30);
            if (sa > worst_pointwise_scaleaware) worst_pointwise_scaleaware = sa;
            // smallest |ref|/scale (exact cancellation culprit)
            const double ratio = std::fabs(ref) / std::fmax(sc, 1e-30);
            if (ratio < min_ratio) { min_ratio = ratio; min_proj = pi; min_idx = i; min_ref = ref; min_scale = sc; }
        }
        // per-projection sanity: both orders vs double, scale-aware
        double w3 = 0, w4 = 0;
        for (int i = 0; i < p.out; ++i) {
            w3 = std::fmax(w3, std::fabs((double)y3[i] - want[i]) / std::fmax(scale[i], 1e-30));
            w4 = std::fmax(w4, std::fabs((double)y4[i] - want[i]) / std::fmax(scale[i], 1e-30));
        }
        std::printf("%-14s  v3-vs-double(scale-aware)=%.3e  v4-vs-double(scale-aware)=%.3e  "
                    "max|scale|=%.1f  max|ref|=%.1f\n",
                    P[pi].name, w3, w4,
                    *std::max_element(scale.begin(), scale.end()),
                    *std::max_element(want.begin(), want.end(), [](double a, double b){return std::fabs(a)<std::fabs(b);}));
    }

    std::printf("\n=== OFFENDING ELEMENT (max bench pointwise |v4-v3|/|ref|, |ref|>1e-6) ===\n");
    std::printf("projection      : %s\n", P[wp_proj].name);
    std::printf("column          : 0\n");
    std::printf("index (o)       : %d\n", wp_idx);
    std::printf("expected (double ref)      : %.10e\n", wp_ref);
    std::printf("actual v3-serial (F32 emul): %.10e\n", (double)wp_v3);
    std::printf("actual v4-parallel(F32 emul): %.10e\n", (double)wp_v4);
    std::printf("absolute diff |v4-v3|      : %.10e\n", std::fabs(wp_v4 - wp_v3));
    std::printf("relative diff /|ref| (BENCH metric) : %.6e   <-- the 7.266e-01-style blowup\n",
                std::fabs(wp_v4 - wp_v3) / std::fabs(wp_ref));
    std::printf("scale-aware |v4-v3|/scale  : %.6e   (scale = sum|products| = %.4f)\n",
                std::fabs(wp_v4 - wp_v3) / wp_scale, wp_scale);
    std::printf("|ref|/scale (cancellation depth)    : %.6e   <-- ref is ~%.0e x below the term scale\n",
                std::fabs(wp_ref) / wp_scale, wp_scale / std::fmax(std::fabs(wp_ref), 1e-300));
    std::printf("v3 vs double /scale : %.6e\n", std::fabs((double)wp_v3 - wp_ref) / wp_scale);
    std::printf("v4 vs double /scale : %.6e\n", std::fabs((double)wp_v4 - wp_ref) / wp_scale);

    std::printf("\n=== SMALLEST |ref|/scale ELEMENT (exact cancellation culprit, from double) ===\n");
    std::printf("projection=%s index=%d  |ref|=%.6e  scale=%.6e  |ref|/scale=%.6e\n",
                P[min_proj].name, min_idx, std::fabs(min_ref), min_scale, min_ratio);

    std::printf("\n=== REGRESSION GATE (deterministic; exit 1 on failure) ===\n");
    std::printf("finite outputs (v3, v4, ref)     : %s\n", finite_ok ? "ok" : "FAIL");
    std::printf("scale-aware |v3-ref|/scale worst : %.6e (tol 1e-4) %s\n", worst_v3_ref,
                worst_v3_ref <= 1e-4 ? "ok" : "FAIL");
    std::printf("scale-aware |v4-ref|/scale worst : %.6e (tol 1e-4) %s\n", worst_v4_ref,
                worst_v4_ref <= 1e-4 ? "ok" : "FAIL");
    std::printf("worst bench pointwise |v4-v3|/|ref| (|ref|>1e-6) : %.6e  [REPORTED, ill-conditioned]\n",
                worst_pointwise);
    std::printf("worst scale-aware |v4-v3|/scale  : %.6e  [REPORTED]\n", worst_pointwise_scaleaware);
    const bool ok = finite_ok && worst_v3_ref <= 1e-4 && worst_v4_ref <= 1e-4;
    std::printf("VERDICT: %s\n",
                ok ? "PASS - both F32 orders agree with the independent double reference within the 1e-4 "
                    "scale-aware parity tolerance; the pointwise blowup is near-zero cancellation "
                    "(ill-conditioned metric), NOT a kernel error."
                   : "FAIL - a scale-aware error exceeds 1e-4 or an output is non-finite: investigate a "
                     "genuine numerical issue.");
    return ok ? 0 : 1;
}

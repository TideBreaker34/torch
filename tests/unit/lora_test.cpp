// Native LoRA loader/validator and CPU reference tests. CPU-only: they link torch_core (the GGUF reader,
// the type table) and the staged lora module, no CUDA. They cover the loader's fail-closed rejection of
// every incompatible input, the low-rank computation against the full-delta reference, F16 exactness, and
// (when given the path) the real Harness Hub adapter.
#include "model/lora.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>
#include <unistd.h>

#include "check.h"
#include "core/error.h"
#include "formats/dequant.h"
#include "gguf_writer.h"

using namespace torch;
using namespace torch::test;

namespace {

constexpr uint32_t kF16 = static_cast<uint32_t>(Type::F16);
constexpr uint32_t kF32 = static_cast<uint32_t>(Type::F32);

// A small model shape for the synthetic adapters: 4 layers, full attention every 2nd (layers 1 and 3),
// embedding 64, head dim 32, 2 query heads, 1 KV head, rank 8.
struct Shape {
    int n_layer = 4, interval = 2, embd = 64, head_dim = 32, n_head = 2, n_head_kv = 1, rank = 8;
    float alpha = 64.0f;
};

model::Config config_of(const Shape& s) {
    model::Config c;
    c.n_layer = s.n_layer;
    c.full_attention_interval = s.interval;
    c.n_embd = s.embd;
    c.head_dim = s.head_dim;
    c.n_head = s.n_head;
    c.n_head_kv = s.n_head_kv;
    return c;
}

// The mutation a rejection test asks for.
enum class Mut {
    None,
    WrongArch,
    NoArch,
    WrongAdapterType,
    NoAlpha,
    NanAlpha,
    NonPositiveAlpha,
    WrongDtype,
    WrongShape,
    InconsistentRank,
    MissingTensor,
    ExtraTensor,
    NonFiniteValue,
    FactorOnRecurrentLayer,
};

// One tensor to write: name, two dimensions, type, and the bytes to emit.
struct Spec {
    std::string name;
    int64_t d0 = 0, d1 = 0;
    uint32_t type = kF16;
    std::vector<uint8_t> data;
};

std::vector<uint8_t> f16_bytes(int64_t n, int seed) {
    static const uint16_t kPat[] = {0x3C00, 0xBC00, 0x3800, 0x0000, 0x4000};  // 1, -1, 0.5, 0, 2
    std::vector<uint8_t> out(static_cast<size_t>(n) * 2);
    for (int64_t i = 0; i < n; ++i) {
        const uint16_t v = kPat[static_cast<size_t>(i + seed) % 5];
        out[2 * i] = static_cast<uint8_t>(v & 0xFF);
        out[2 * i + 1] = static_cast<uint8_t>(v >> 8);
    }
    return out;
}

// Builds an adapter GGUF for the shape, applying `mut`. Returns the file's bytes.
std::vector<uint8_t> build_adapter(const Shape& s, Mut mut) {
    const int64_t E = s.embd, D = s.head_dim, H = s.n_head, HKV = s.n_head_kv;
    const int64_t pin[4] = {E, E, E, D * H};
    const int64_t pout[4] = {2 * D * H, D * HKV, D * HKV, E};
    const char* attn[4] = {"attn_q", "attn_k", "attn_v", "attn_output"};

    std::vector<int> full;
    for (int l = 0; l < s.n_layer; ++l)
        if ((l + 1) % s.interval == 0)
            full.push_back(l);

    std::vector<Spec> specs;
    int seed_i = 0;
    for (const int l : full) {
        for (int pi = 0; pi < 4; ++pi) {
            specs.push_back({"blk." + std::to_string(l) + "." + attn[pi] + ".weight.lora_a", pin[pi], s.rank, kF16,
                             f16_bytes(pin[pi] * s.rank, seed_i++)});
            specs.push_back({"blk." + std::to_string(l) + "." + attn[pi] + ".weight.lora_b", s.rank, pout[pi], kF16,
                             f16_bytes(s.rank * pout[pi], seed_i++)});
        }
    }

    // Apply the structural mutations to the tensor list before laying it out.
    switch (mut) {
        case Mut::WrongDtype:
            if (!specs.empty())
                specs[specs.size() / 2].type = kF32;  // the loader refuses a non-F16 factor
            break;
        case Mut::WrongShape:
            if (!specs.empty())
                specs[0].d0 += 1;  // a lora_a whose input width is wrong
            break;
        case Mut::InconsistentRank:
            if (specs.size() > 1)
                specs[1].d0 += 1;  // a lora_b whose rank differs from the first
            break;
        case Mut::MissingTensor:
            if (!specs.empty())
                specs.pop_back();
            break;
        case Mut::ExtraTensor:
            // Not a LoRA factor at all; the loader refuses it on its name before reading any data, so a
            // small shape keeps the test fast.
            specs.push_back({"token_embd.weight", 4, 4, kF16, f16_bytes(16, seed_i++)});
            break;
        case Mut::FactorOnRecurrentLayer:
            // layer 0 is a DeltaNet layer here ((0+1) % 2 != 0): a factor on it is unsupported.
            specs.push_back({"blk.0.attn_q.weight.lora_a", pin[0], s.rank, kF16, f16_bytes(pin[0] * s.rank, seed_i++)});
            break;
        default:
            break;
    }

    // Lay the tensors out back to back; the data section follows the header.
    uint64_t offset = 0;
    std::vector<uint8_t> all;
    for (Spec& sp : specs) {
        if (sp.type == kF16) {
            if (sp.data.empty())
                sp.data = f16_bytes(sp.d0 * sp.d1, seed_i++);
        } else {
            sp.data.assign(static_cast<size_t>(sp.d0) * sp.d1 * 4, 0);  // F32 placeholder bytes
        }
        sp.data.resize(static_cast<size_t>(sp.d0) * sp.d1 * (sp.type == kF16 ? 2 : 4));
        offset += sp.data.size();
        all.insert(all.end(), sp.data.begin(), sp.data.end());
    }
    // A non-finite value (infinity) in the second F16 value of the first tensor. The first tensor's
    // data sits at the front of `all`, so its second value is at bytes [2, 4).
    if (mut == Mut::NonFiniteValue && all.size() >= 4) {
        const uint16_t inf = 0x7C00;
        all[2] = static_cast<uint8_t>(inf & 0xFF);
        all[3] = static_cast<uint8_t>(inf >> 8);
    }

    // Count the metadata keys actually written.
    int keys = 0;
    if (mut != Mut::NoArch)
        ++keys;
    ++keys;  // general.type
    if (mut != Mut::WrongAdapterType)
        ++keys;
    if (mut != Mut::NoAlpha && mut != Mut::NanAlpha && mut != Mut::NonPositiveAlpha)
        ++keys;
    else if (mut == Mut::NanAlpha || mut == Mut::NonPositiveAlpha)
        ++keys;

    Writer w;
    w.header(specs.size(), static_cast<uint64_t>(keys));
    if (mut != Mut::NoArch)
        w.key_string("general.architecture", mut == Mut::WrongArch ? "llama" : "qwen4exp");
    w.key_string("general.type", "adapter");
    if (mut != Mut::WrongAdapterType)
        w.key_string("adapter.type", "lora");
    if (mut != Mut::NoAlpha) {
        float alpha = s.alpha;
        if (mut == Mut::NanAlpha)
            alpha = std::numeric_limits<float>::quiet_NaN();
        if (mut == Mut::NonPositiveAlpha)
            alpha = -1.0f;
        w.key_f32("adapter.lora.alpha", alpha);
    }

    offset = 0;
    for (const Spec& sp : specs) {
        w.tensor(sp.name, {sp.d0, sp.d1}, sp.type, offset);
        offset += sp.data.size();
    }
    w.data(all);

    std::vector<uint8_t> bytes = std::move(w.bytes);
    return bytes;
}

// Writes build_adapter's bytes to a unique temp file and opens it; the File owns the path until it dies.
gguf::File open_adapter(const std::vector<uint8_t>& bytes, const std::string& tag) {
    const auto path = std::filesystem::temp_directory_path() / ("lora_test_" + tag + "_" +
                                                                std::to_string(::getpid()) + ".gguf");
    {
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()),
                                                    std::ssize(bytes));
    }
    gguf::File f = gguf::File::open(path);
    std::filesystem::remove(path);
    return f;
}

bool throws(const std::vector<uint8_t>& bytes, const model::Config& cfg, const std::string& tag) {
    try {
        gguf::File f = open_adapter(bytes, tag);
        model::load_lora_adapter(f, cfg, tag);
        return false;
    } catch (const Error&) {
        return true;
    }
}

}  // namespace

// F16 -> F32 is exact for the values the adapter and the tests use.
static void test_f16_exact() {
    CHECK(fp16_to_f32(0x3C00) == 1.0f);
    CHECK(fp16_to_f32(0xBC00) == -1.0f);
    CHECK(fp16_to_f32(0x3800) == 0.5f);
    CHECK(fp16_to_f32(0x0000) == 0.0f);
    CHECK(fp16_to_f32(0x4000) == 2.0f);
    CHECK(std::isinf(fp16_to_f32(0x7C00)));
    CHECK(std::isnan(fp16_to_f32(0x7E00)));
}

// The low-rank delta equals the full delta matrix times x, for several shapes and scalings.
static void test_low_rank_matches_full_delta() {
    struct Case {
        int in, out, rank;
        float scaling;
    };
    const Case cases[] = {{4, 3, 2, 2.0f}, {8, 5, 3, 1.0f}, {6, 7, 4, 0.5f}, {2048, 512, 32, 2.0f}};
    for (const Case& c : cases) {
        model::LoraProjection p;
        p.in = c.in;
        p.out = c.out;
        p.rank = c.rank;
        p.a.assign(static_cast<size_t>(c.in) * c.rank, 0x3C00);  // 1.0
        p.b.assign(static_cast<size_t>(c.rank) * c.out, 0x3800);  // 0.5
        // vary a few entries so the product is not uniform
        for (int i = 0; i < c.in * c.rank; i += 7)
            p.a[i] = 0xBC00;  // -1.0
        for (int i = 0; i < c.rank * c.out; i += 5)
            p.b[i] = 0x4000;  // 2.0

        std::vector<float> x(c.in), y_low(c.out, 0.0f), delta;
        for (int i = 0; i < c.in; ++i)
            x[i] = static_cast<float>((i * 37) % 11) - 5.0f;

        model::lora_delta_cpu(p, c.scaling, x.data(), y_low.data());
        model::lora_delta_matrix_cpu(p, c.scaling, delta);

        // y_low must equal delta @ x.
        for (int o = 0; o < c.out; ++o) {
            float ref = 0.0f;
            for (int i = 0; i < c.in; ++i)
                ref += delta[static_cast<size_t>(o) * c.in + i] * x[i];
            if (std::fabs(y_low[o] - ref) > 1e-3f) {
                std::fprintf(stderr, "low-rank mismatch at o=%d: %f vs %f\n", o, y_low[o], ref);
                ++failures;
                break;
            }
        }
    }
}

// A hand-computed tiny case: in=2, rank=1, out=2, scaling=1.
//   a = [[1],[2]] (2x1), b = [[3,4]] (1x2), x = [1,1].
//   t[0] = 1*1 + 2*1 = 3; y[0] = 3*3 = 9, y[1] = 3*4 = 12.
static void test_low_rank_hand_computed() {
    model::LoraProjection p;
    p.in = 2;
    p.out = 2;
    p.rank = 1;
    // a[i, r] = p.a[r * in + i]: a[0,0]=1 -> p.a[0]=1.0; a[1,0]=2 -> p.a[1]=2.0
    p.a = {0x3C00, 0x4000};  // 1.0, 2.0
    // b[r, o] = p.b[o * rank + r]: b[0,0]=3 -> p.b[0]=3.0; b[0,1]=4 -> p.b[1]=4.0
    // F16 3.0 = 0x4200, 4.0 = 0x4400
    p.b = {0x4200, 0x4400};
    const float x[2] = {1.0f, 1.0f};
    float y[2] = {0.0f, 0.0f};
    model::lora_delta_cpu(p, 1.0f, x, y);
    CHECK(y[0] == 9.0f);
    CHECK(y[1] == 12.0f);
}

// The loader accepts a valid adapter and reports its rank, alpha, scaling, layers and shapes.
static void test_loader_accepts() {
    const Shape s;
    const model::Config cfg = config_of(s);
    gguf::File f = open_adapter(build_adapter(s, Mut::None), "valid");
    const model::LoraAdapter a = model::load_lora_adapter(f, cfg, "valid");
    CHECK(a.rank == s.rank);
    CHECK(a.alpha == s.alpha);
    CHECK(std::fabs(a.scaling - s.alpha / s.rank) < 1e-6f);
    CHECK(a.layers.size() == 2);  // layers 1 and 3
    CHECK(a.layers[0].layer == 1 && a.layers[1].layer == 3);
    // q: in=E=64, out=2*D*H=128; k/v: out=D*HKV=32; o: in=D*H=64, out=E=64
    CHECK(a.layers[0].q.in == 64 && a.layers[0].q.out == 128 && a.layers[0].q.rank == s.rank);
    CHECK(a.layers[0].k.in == 64 && a.layers[0].k.out == 32);
    CHECK(a.layers[0].v.in == 64 && a.layers[0].v.out == 32);
    CHECK(a.layers[0].o.in == 64 && a.layers[0].o.out == 64);
    CHECK(a.layers[0].q.a.size() == static_cast<size_t>(64) * s.rank);
    CHECK(a.layers[0].q.b.size() == static_cast<size_t>(s.rank) * 128);
}

// Every incompatible input is refused.
static void test_loader_rejects() {
    const Shape s;
    const model::Config cfg = config_of(s);
    struct {
        Mut mut;
        const char* tag;
    } bad[] = {
        {Mut::WrongArch, "wrong_arch"},           {Mut::NoArch, "no_arch"},
        {Mut::WrongAdapterType, "wrong_adapter"}, {Mut::NoAlpha, "no_alpha"},
        {Mut::NanAlpha, "nan_alpha"},             {Mut::NonPositiveAlpha, "neg_alpha"},
        {Mut::WrongDtype, "wrong_dtype"},         {Mut::WrongShape, "wrong_shape"},
        {Mut::InconsistentRank, "bad_rank"},      {Mut::MissingTensor, "missing"},
        {Mut::ExtraTensor, "extra"},              {Mut::NonFiniteValue, "nonfinite"},
        {Mut::FactorOnRecurrentLayer, "recurrent"},
    };
    for (const auto& b : bad) {
        if (!throws(build_adapter(s, b.mut), cfg, b.tag)) {
            std::fprintf(stderr, "loader accepted an invalid adapter: %s\n", b.tag);
            ++failures;
        }
    }
}

// The real Harness Hub adapter: 10 full-attention layers, rank 32, alpha 64, scaling 2.
static void test_real_adapter(const std::filesystem::path& path) {
    model::Config cfg;
    cfg.n_layer = 40;
    cfg.full_attention_interval = 4;
    cfg.n_embd = 2048;
    cfg.head_dim = 256;
    cfg.n_head = 16;
    cfg.n_head_kv = 2;
    gguf::File f = gguf::File::open(path);
    const model::LoraAdapter a = model::load_lora_adapter(f, cfg, path.string());
    CHECK(a.rank == 32);
    CHECK(a.alpha == 64.0f);
    CHECK(std::fabs(a.scaling - 2.0f) < 1e-6f);
    CHECK(a.layers.size() == 10);
    const int expected[10] = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39};
    for (size_t i = 0; i < a.layers.size(); ++i) {
        CHECK(a.layers[i].layer == expected[i]);
        CHECK(a.layers[i].q.in == 2048 && a.layers[i].q.out == 8192);
        CHECK(a.layers[i].k.in == 2048 && a.layers[i].k.out == 512);
        CHECK(a.layers[i].v.in == 2048 && a.layers[i].v.out == 512);
        CHECK(a.layers[i].o.in == 4096 && a.layers[i].o.out == 2048);
        CHECK(a.layers[i].q.rank == 32 && a.layers[i].o.rank == 32);
    }
}

int main(int argc, char** argv) {
    const int before = failures;
    std::printf("[lora_test] F16 exactness, low-rank vs full-delta, hand-computed delta\n");
    test_f16_exact();
    test_low_rank_matches_full_delta();
    test_low_rank_hand_computed();
    std::printf("[lora_test] loader accepts a valid adapter; refuses %d incompatible inputs\n", 13);
    test_loader_accepts();
    test_loader_rejects();
    if (argc > 1) {
        std::printf("[lora_test] real Harness Hub adapter: %s\n", argv[1]);
        test_real_adapter(argv[1]);
    } else {
        std::fprintf(stderr, "note: no adapter path given; skipping the real-adapter check\n");
    }
    std::printf("[lora_test] %s (%d new failure(s))\n", failures == before ? "ALL CHECKS PASSED" : "FAILURES",
                failures - before);
    return test_exit_code();
}

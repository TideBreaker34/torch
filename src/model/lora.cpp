// Native optional LoRA support: the adapter loader/validator and the CPU reference low-rank delta.
//
// The loader is strict and fails closed: every metadata key, tensor name, shape, dtype, rank and value
// is checked against the model's configuration before any factor is kept, and the first problem throws
// torch::Error. Nothing is silently skipped. The CPU reference (lora_delta_cpu) is the ground truth the
// GPU delta path is validated against; it computes the delta in F32 from the F16 factors exactly.
#include "model/lora.h"

#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "core/error.h"
#include "formats/dequant.h"

namespace torch::model {
namespace {

// The four gated-attention projections an adapter can carry, in the order the engine loads them.
enum class Proj { Q = 0, K, V, O, Count };

constexpr std::string_view kAttnName[static_cast<int>(Proj::Count)] = {"attn_q", "attn_k", "attn_v", "attn_output"};

// One expected tensor: which layer/projection/factor it is and the shape its two dimensions must have.
struct Expected {
    int layer = 0;
    Proj proj = Proj::Q;
    bool is_a = false;
    int64_t fixed = 0;  // lora_a: the input width (shape[0]); lora_b: the output width (shape[1])
};

[[noreturn]] void fail(const std::string& origin, const std::string& what) {
    throw Error(origin + ": " + what);
}

// Reads a whole F16 tensor as little-endian F16 bits, in file order.
std::vector<uint16_t> read_f16(const gguf::File& f, const gguf::TensorInfo& t, const std::string& origin) {
    if (t.nbytes % 2 != 0)
        fail(origin, "tensor " + t.name + " has an odd byte count for an F16 tensor");
    std::vector<uint8_t> raw(t.nbytes);
    f.read(t, 0, t.nbytes, raw.data());
    std::vector<uint16_t> out(raw.size() / 2);
    for (size_t k = 0; k < out.size(); ++k)
        out[k] = static_cast<uint16_t>(raw[2 * k] | (static_cast<uint16_t>(raw[2 * k + 1]) << 8));
    return out;
}

// True when every F16 value is finite (no NaN, no infinity).
bool all_finite(const std::vector<uint16_t>& v) {
    for (const uint16_t bits : v)
        if (!std::isfinite(fp16_to_f32(bits)))
            return false;
    return true;
}

}  // namespace

LoraAdapter load_lora_adapter(const gguf::File& adapter, const Config& config, const std::string& origin) {
    // --- metadata -----------------------------------------------------------------------------
    const std::optional<std::string> arch = adapter.get<std::string>("general.architecture");
    if (!arch || *arch != "qwen4exp")
        fail(origin, "general.architecture is missing or is not \"qwen4exp\"; this is not a qwen4exp adapter");
    const std::optional<std::string> type = adapter.get<std::string>("general.type");
    if (type && *type != "adapter")
        fail(origin, "general.type is \"" + *type + "\", not \"adapter\"; this file is not an adapter");
    const std::optional<std::string> adapter_type = adapter.get<std::string>("adapter.type");
    if (!adapter_type || *adapter_type != "lora")
        fail(origin, "adapter.type is missing or is not \"lora\"; only LoRA adapters are supported");
    const std::optional<float> alpha_opt = adapter.get<float>("adapter.lora.alpha");
    if (!alpha_opt)
        fail(origin, "adapter.lora.alpha is missing; the adapter's scaling is unknown");
    const float alpha = *alpha_opt;
    if (!std::isfinite(alpha) || alpha <= 0.0f)
        fail(origin, "adapter.lora.alpha is " + std::to_string(alpha) + "; it must be finite and positive");

    if (config.n_layer <= 0 || config.full_attention_interval <= 0)
        fail(origin, "the model configuration has no layers or no full-attention interval; cannot place the adapter");

    // --- the tensors the adapter must carry, derived from the model ----------------------------
    const int64_t E = config.n_embd;
    const int64_t D = config.head_dim;
    const int64_t H = config.n_head;
    const int64_t HKV = config.n_head_kv;
    // in/out per projection, matching src/model/weights.cpp's wq/wk/wv/wo.
    int64_t pin[static_cast<int>(Proj::Count)], pout[static_cast<int>(Proj::Count)];
    pin[static_cast<int>(Proj::Q)] = pin[static_cast<int>(Proj::K)] = pin[static_cast<int>(Proj::V)] = E;
    pin[static_cast<int>(Proj::O)] = D * H;
    pout[static_cast<int>(Proj::Q)] = 2 * D * H;
    pout[static_cast<int>(Proj::K)] = pout[static_cast<int>(Proj::V)] = D * HKV;
    pout[static_cast<int>(Proj::O)] = E;

    // The full-attention layers: (layer + 1) % interval == 0, the same test Config::recurrent inverts.
    std::vector<int> full_layers;
    for (int l = 0; l < config.n_layer; ++l)
        if ((l + 1) % config.full_attention_interval == 0)
            full_layers.push_back(l);
    if (full_layers.empty())
        fail(origin, "the model has no full-attention layers; an attention adapter cannot apply");

    std::map<std::string, Expected> expected;
    for (const int l : full_layers) {
        for (int pi = 0; pi < static_cast<int>(Proj::Count); ++pi) {
            const Proj proj = static_cast<Proj>(pi);
            for (const bool is_a : {true, false}) {
                std::string name = "blk." + std::to_string(l) + "." + std::string(kAttnName[pi]) +
                                   ".weight.lora_" + (is_a ? "a" : "b");
                expected.emplace(name, Expected{l, proj, is_a, is_a ? pin[pi] : pout[pi]});
            }
        }
    }

    // --- walk the file's tensors, checking each against what is expected -----------------------
    LoraAdapter out;
    out.origin = origin;
    out.alpha = alpha;
    int rank = -1;
    std::vector<bool> seen(expected.size(), false);
    std::map<std::string, size_t> index_of;
    {
        size_t i = 0;
        for (const auto& [name, _] : expected)
            index_of[name] = i++;
    }

    // Collect the factors by expected name so the layers can be assembled in ascending order.
    std::map<std::string, std::vector<uint16_t>> factors;
    std::map<std::string, int64_t> shapes0, shapes1;

    for (const gguf::TensorInfo& t : adapter.tensors()) {
        auto it = expected.find(t.name);
        if (it == expected.end())
            fail(origin, "tensor " + t.name + " is not a qwen4exp attention LoRA factor this engine supports");
        if (t.type != static_cast<uint32_t>(Type::F16))
            fail(origin, "tensor " + t.name + " is stored as " + std::string(type_info(t.type)->name) +
                             ", but LoRA factors must be F16");
        if (t.n_dims != 2)
            fail(origin, "tensor " + t.name + " has " + std::to_string(t.n_dims) + " dimensions; LoRA factors are 2-D");
        const int64_t d0 = t.shape[0], d1 = t.shape[1];
        if (d0 <= 0 || d1 <= 0)
            fail(origin, "tensor " + t.name + " has a non-positive dimension");
        const Expected& e = it->second;
        // The fixed dimension must match the projection; the other is the rank.
        const int64_t rank_here = e.is_a ? d1 : d0;
        const int64_t fixed_here = e.is_a ? d0 : d1;
        if (fixed_here != e.fixed)
            fail(origin, "tensor " + t.name + " has the shape [" + std::to_string(d0) + ", " + std::to_string(d1) +
                             "], but this projection is [" + std::to_string(e.is_a ? e.fixed : 0) + ", ...] with the " +
                             (e.is_a ? "input" : "output") + " width " + std::to_string(e.fixed));
        if (rank < 0)
            rank = static_cast<int>(rank_here);
        else if (rank_here != rank)
            fail(origin, "tensor " + t.name + " has rank " + std::to_string(rank_here) + ", but the adapter's rank is " +
                             std::to_string(rank));
        // The byte count must match the shape at F16.
        if (t.elements() != d0 * d1)
            fail(origin, "tensor " + t.name + " claims " + std::to_string(t.elements()) + " elements but its shape is [" +
                             std::to_string(d0) + ", " + std::to_string(d1) + "]");
        factors[t.name] = read_f16(adapter, t, origin);
        shapes0[t.name] = d0;
        shapes1[t.name] = d1;
        seen[index_of[t.name]] = true;
    }

    for (const auto& [name, e] : expected)
        if (!seen[index_of.at(name)])
            fail(origin, "tensor " + name + " is missing; the adapter does not cover every targeted projection");

    if (rank <= 0)
        fail(origin, "the adapter has no LoRA factors, so its rank is unknown");
    const float scaling = alpha / static_cast<float>(rank);
    if (!std::isfinite(scaling))
        fail(origin, "the adapter's scaling alpha / rank is " + std::to_string(scaling) + "; it is not finite");

    // --- assemble the layers in ascending order, checking every value is finite ----------------
    for (const int l : full_layers) {
        LoraLayer layer;
        layer.layer = l;
        LoraProjection* projs[static_cast<int>(Proj::Count)] = {&layer.q, &layer.k, &layer.v, &layer.o};
        for (int pi = 0; pi < static_cast<int>(Proj::Count); ++pi) {
            LoraProjection& p = *projs[pi];
            p.name = "blk." + std::to_string(l) + "." + std::string(kAttnName[pi]);
            p.in = static_cast<int>(pin[pi]);
            p.out = static_cast<int>(pout[pi]);
            p.rank = rank;
            const std::string a_name = p.name + ".weight.lora_a";
            const std::string b_name = p.name + ".weight.lora_b";
            p.a = std::move(factors.at(a_name));
            p.b = std::move(factors.at(b_name));
            if (!all_finite(p.a) || !all_finite(p.b))
                fail(origin, "tensor " + a_name + " or " + b_name + " holds a non-finite (NaN or infinite) value");
            if (static_cast<int64_t>(p.a.size()) != static_cast<int64_t>(p.in) * rank ||
                static_cast<int64_t>(p.b.size()) != static_cast<int64_t>(rank) * p.out)
                fail(origin, "tensor " + a_name + " or " + b_name + " has the wrong number of values for its shape");
        }
        out.layers.push_back(std::move(layer));
    }

    out.rank = rank;
    out.scaling = scaling;
    return out;
}

void lora_delta_cpu(const LoraProjection& p, float scaling, const float* x, float* y_delta) {
    const int in = p.in, out = p.out, rank = p.rank;
    // Up-project: t[r] = sum_i a[i, r] * x[i], with a[i, r] = p.a[r * in + i].
    std::vector<float> t(rank, 0.0f);
    for (int r = 0; r < rank; ++r) {
        float sum = 0.0f;
        const uint16_t* a_row = p.a.data() + static_cast<size_t>(r) * in;
        for (int i = 0; i < in; ++i)
            sum += fp16_to_f32(a_row[i]) * x[i];
        t[r] = sum;
    }
    // Down-project: y_delta[o] = scaling * sum_r b[r, o] * t[r], with b[r, o] = p.b[o * rank + r].
    for (int o = 0; o < out; ++o) {
        float sum = 0.0f;
        const uint16_t* b_col = p.b.data() + static_cast<size_t>(o) * rank;
        for (int r = 0; r < rank; ++r)
            sum += fp16_to_f32(b_col[r]) * t[r];
        y_delta[o] = scaling * sum;
    }
}

void lora_delta_matrix_cpu(const LoraProjection& p, float scaling, std::vector<float>& delta) {
    const int in = p.in, out = p.out, rank = p.rank;
    delta.assign(static_cast<size_t>(out) * static_cast<size_t>(in), 0.0f);
    for (int o = 0; o < out; ++o) {
        const uint16_t* b_col = p.b.data() + static_cast<size_t>(o) * rank;
        float* d_row = delta.data() + static_cast<size_t>(o) * in;
        for (int i = 0; i < in; ++i) {
            float sum = 0.0f;
            for (int r = 0; r < rank; ++r)
                sum += fp16_to_f32(p.a[static_cast<size_t>(r) * in + i]) * fp16_to_f32(b_col[r]);
            d_row[i] = scaling * sum;
        }
    }
}

}  // namespace torch::model

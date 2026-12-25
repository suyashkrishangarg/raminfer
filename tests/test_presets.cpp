// Recommended settings per model and the automatic context length. No model files needed.
#include "app/presets.hpp"

#include <cstdio>

using namespace winfer;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg);      \
            return 1;                                                                 \
        }                                                                             \
    } while (0)

static GGUFFile model(const char* arch, const char* name, uint64_t embd) {
    GGUFFile g;
    auto str = [&](const std::string& k, const char* v) { GGUFValue x; x.type = GGUFValType::STRING; x.str = v; g.kv[k] = x; };
    auto num = [&](const std::string& k, uint64_t v) { GGUFValue x; x.type = GGUFValType::UINT32; x.u64 = v; g.kv[k] = x; };
    str("general.architecture", arch);
    str("general.name", name);
    const std::string a = std::string(arch) + ".";
    num(a + "embedding_length", embd);
    num(a + "context_length", 262144);
    num(a + "block_count", 36);
    num(a + "attention.head_count", 32);
    num(a + "attention.head_count_kv", 8);
    num(a + "attention.key_length", 128);
    return g;
}
static void sampling_key(GGUFFile& g, const char* key, double v) {
    GGUFValue x;
    x.type = GGUFValType::FLOAT32;
    x.f64 = v;
    g.kv[std::string("general.sampling.") + key] = x;
}
static bool eq(float a, float b) { return a - b < 1e-6f && b - a < 1e-6f; }

int main() {
    const GGUFFile q4b = model("qwen35", "Qwen3.5-4B", 2560), q08 = model("qwen35", "Qwen3.5-0.8B", 1024);
    ModelPreset p = model_preset(q4b, "x.gguf", false);
    CHECK(eq(p.pick(true, false, false).temperature, 1.0f) && eq(p.pick(true, false, false).top_p, 0.95f), "4B thinking");
    CHECK(eq(p.pick(false, false, false).temperature, 0.7f) && eq(p.pick(false, false, false).presence_penalty, 1.5f), "4B plain");
    CHECK(eq(p.pick(true, true, false).temperature, 0.6f) && eq(p.pick(true, true, false).presence_penalty, 0.0f), "4B exact work");
    CHECK(eq(p.pick(false, true, false).presence_penalty, 0.0f), "no presence penalty with tools");
    ModelPreset s = model_preset(q08, "x.gguf", false);
    CHECK(eq(s.pick(false, false, false).temperature, 1.0f) && eq(s.pick(false, false, true).temperature, 0.7f), "0.8B text and pictures");
    CHECK(eq(model_preset(model("qwen35", "Ternary Bonsai 2.5 27B", 5120), "", true).pick(true, false, false).presence_penalty, 0.0f), "Bonsai by name");
    CHECK(eq(model_preset(model("qwen35", "", 5120), "Ternary-Bonsai-2.5-27B.packed", true).pick(true, false, false).presence_penalty, 0.0f), "Bonsai by file name");

    // The file's own values win over the card, for the default mode only.
    GGUFFile g = model("qwen3", "tuned", 2560);
    sampling_key(g, "temp", 0.25);
    ModelPreset t = model_preset(g, "", true);
    CHECK(eq(t.pick(true, false, false).temperature, 0.25f) && eq(t.pick(true, false, false).top_p, 0.95f), "GGUF value over the card");
    CHECK(eq(t.pick(false, false, false).temperature, 0.7f), "other mode keeps the card's value");

    // Explicit values win; temperature 0 switches preset penalties off, but not ones asked for.
    SamplingOverrides flags, req;
    CHECK(flags.parse_flag("--temp", "0.9") && flags.parse_flag("--top-k", "7") && !flags.parse_flag("--ctx", "1"), "flags");
    CHECK(eq(p.pick(false, false, false, flags).temperature, 0.9f) && p.pick(false, false, false, flags).top_k == 7, "flags over preset");
    req.temperature = 0.0f;
    const SamplingPreset z = p.pick(false, false, false, req.over(flags));
    CHECK(eq(z.temperature, 0.0f) && z.top_k == 7 && eq(z.presence_penalty, 0.0f), "request over flags; greedy stays greedy");
    req.presence_penalty = 0.5f;
    CHECK(eq(p.pick(false, false, false, req).presence_penalty, 0.5f), "explicit penalty kept");

    // Context: 36 layers x 8 heads x 128 x 2 (k, v) x 2 bytes = 147,456 bytes per token.
    const uint64_t GB = 1ull << 30;
    const GGUFFile big = model("qwen3", "8B", 4096);
    CHECK(auto_context(big, {16 * GB, 0, 5 * GB, 2}) == 7168, "16 GB: 1 GiB of cache");
    CHECK(auto_context(big, {128 * GB, 0, 5 * GB, 2}) == 32768, "capped");
    CHECK(auto_context(big, {128 * GB, 6 * GB, 5 * GB, 2}) == 4096, "a cache that would push the model out of VRAM");
    CHECK(auto_context(big, {16 * GB, 0, 12 * GB, 2}) == 4096, "a model that streams from disk keeps its RAM");
    CHECK(auto_context(q08, {16 * GB, 0, GB, 2}) > auto_context(big, {16 * GB, 0, 5 * GB, 2}), "hybrid models need less");
    std::printf("=== ALL PRESET TESTS PASSED ===\n");
    return 0;
}

#include "app/presets.hpp"

#include "gpu_cuda/cuda_driver.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>

namespace winfer {

namespace {

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// Model cards read 2026-12-25 on huggingface.co. {temperature, top_p, top_k, min_p, presence_penalty}
ModelPreset card_preset(const std::string& arch, const std::string& name, uint64_t n_embd) {
    ModelPreset p;
    auto set = [&](const char* source, SamplingPreset think, SamplingPreset plain) {
        p.source = source;
        p.known = true;
        p.thinking = p.thinking_exact = p.thinking_image = think;
        p.plain = p.plain_exact = p.plain_image = plain;
    };
    if (arch == "nanbeige") {
        // Nanbeige/Nanbeige4.3-3B: reasoning and chat 0.6 / 0.95, agentic and tool use 1.0 / 0.95; top_k 20 from
        // its generation_config.json. The card has no separate numbers for thinking off.
        set("Nanbeige4.3 model card", {0.6f, 0.95f, 20}, {0.6f, 0.95f, 20});
        p.thinking_exact = p.plain_exact = {1.0f, 0.95f, 20};
    } else if (arch == "inkling2" || arch == "inkling2_loop") {
        // thinkingmachines/Inkling-2-Mini, generation_config.json: temperature 1.0 and no truncation.
        set("Inkling 2 generation config", {1.0f, 1.0f, 0}, {1.0f, 1.0f, 0});
    } else if (arch == "qwen4exp") {
        // Qwen/Qwen4-35B-A3B
        set("Qwen4 model card", {1.0f, 0.95f, 20}, {0.7f, 0.8f, 20, 0.0f, 1.5f});
    } else if (arch == "qwen35" && name.find("bonsai") != std::string::npos) {
        // prism-ml/Ternary-Bonsai-2.5-27B-GGUF
        set("Ternary Bonsai 2.5 model card", {1.0f, 0.95f, 20}, {0.7f, 0.8f, 20, 0.0f, 1.5f});
    } else if (arch == "qwen35" && n_embd > 0 && n_embd <= 2048) {
        // Qwen/Qwen3.5-0.8B and -2B have their own numbers, also for pictures and exact work.
        set("Qwen3.5 (small) model card", {1.0f, 0.95f, 20, 0.0f, 1.5f}, {1.0f, 1.0f, 20, 0.0f, 2.0f});
        p.thinking_exact = p.thinking_image = {0.6f, 0.95f, 20};
        p.plain_image = {0.7f, 0.8f, 20, 0.0f, 1.5f};
        p.plain_exact = {0.7f, 0.8f, 20};
    } else if (arch == "qwen35" || arch == "qwen35moe") {
        // Qwen/Qwen3.5-4B, -9B and Qwen3.6-35B-A3B: the same numbers on each card.
        set("Qwen3.5 / Qwen3.6 model card", {1.0f, 0.95f, 20, 0.0f, 1.5f}, {0.7f, 0.8f, 20, 0.0f, 1.5f});
        p.thinking_exact = {0.6f, 0.95f, 20};
    } else if (arch == "qwen3" || arch == "qwen3moe") {
        // Qwen/Qwen3-0.6B, -8B, -30B-A3B
        set("Qwen3 model card", {0.6f, 0.95f, 20}, {0.7f, 0.8f, 20});
    }
    // Families that run on the llama.cpp fallback; numbers from their generation_config.json.
    else if (arch.starts_with("gemma")) {
        // google/gemma-3-*-it: top_k 64, top_p 0.95 (temperature left at 1.0)
        set("Gemma generation config", {1.0f, 0.95f, 64}, {1.0f, 0.95f, 64});
    } else if (arch == "llama" && (name.find("llama-3") != std::string::npos || name.find("llama 3") != std::string::npos)) {
        // meta-llama/Llama-3.1-8B-Instruct, Llama-3.2-1B-Instruct
        set("Llama 3 generation config", {0.6f, 0.9f, 0}, {0.6f, 0.9f, 0});
    }
    // Ours, not the cards': a presence penalty fights the repeated names of code, JSON and tool calls.
    p.thinking_exact.presence_penalty = p.plain_exact.presence_penalty = 0.0f;
    return p;
}

} // namespace

bool SamplingOverrides::parse_flag(const std::string& flag, const char* value) {
    const float f = value ? static_cast<float>(std::atof(value)) : 0.0f;
    if (flag == "--temp" || flag == "--temperature") temperature = f;
    else if (flag == "--top-p") top_p = f;
    else if (flag == "--top-k") top_k = static_cast<uint32_t>((std::max)(0, value ? std::atoi(value) : 0));
    else if (flag == "--min-p") min_p = f;
    else if (flag == "--presence-penalty") presence_penalty = f;
    else if (flag == "--repeat-penalty") repeat_penalty = f;
    else return false;
    return true;
}

SamplingOverrides SamplingOverrides::over(const SamplingOverrides& b) const {
    SamplingOverrides r = *this;
    if (!r.temperature) r.temperature = b.temperature;
    if (!r.top_p) r.top_p = b.top_p;
    if (!r.top_k) r.top_k = b.top_k;
    if (!r.min_p) r.min_p = b.min_p;
    if (!r.presence_penalty) r.presence_penalty = b.presence_penalty;
    if (!r.repeat_penalty) r.repeat_penalty = b.repeat_penalty;
    return r;
}

SamplingPreset ModelPreset::pick(bool thinks, bool exact, bool images, const SamplingOverrides& o) const {
    SamplingPreset s = exact ? (thinks ? thinking_exact : plain_exact)
                     : images ? (thinks ? thinking_image : plain_image)
                              : (thinks ? thinking : plain);
    // Temperature 0 asks for the model's most likely words: a preset's penalty must not change them.
    if (o.temperature && *o.temperature <= 0.0f) { s.presence_penalty = 0.0f; s.repeat_penalty = 1.0f; }
    s.temperature = o.temperature.value_or(s.temperature);
    s.top_p = o.top_p.value_or(s.top_p);
    s.top_k = o.top_k.value_or(s.top_k);
    s.min_p = o.min_p.value_or(s.min_p);
    s.presence_penalty = o.presence_penalty.value_or(s.presence_penalty);
    s.repeat_penalty = o.repeat_penalty.value_or(s.repeat_penalty);
    return s;
}

ModelPreset model_preset(const GGUFFile& gf, const std::string& file_name, bool think_by_default) {
    const std::string arch = gf.get_str("general.architecture").value_or("qwen3");
    const std::string name = lower(gf.get_str("general.name").value_or("") + " " + gf.get_str("general.basename").value_or("") +
                                   " " + file_name);
    ModelPreset p = card_preset(arch, name, gf.get_u64(arch + ".embedding_length").value_or(0));
    SamplingOverrides o;
    auto num = [&](const char* key) -> std::optional<float> {
        const std::string k = std::string("general.sampling.") + key;
        if (auto d = gf.get_f64(k)) return static_cast<float>(*d);
        if (auto u = gf.get_u64(k)) return static_cast<float>(*u);
        return std::nullopt;
    };
    o.temperature = num("temp");
    o.top_p = num("top_p");
    o.min_p = num("min_p");
    o.repeat_penalty = num("penalty_repeat");
    if (auto k = num("top_k"); k && *k >= 0) o.top_k = static_cast<uint32_t>(*k);
    if (o.temperature || o.top_p || o.min_p || o.repeat_penalty || o.top_k) {
        const SamplingPreset s = p.pick(think_by_default, false, false, o);
        (think_by_default ? p.thinking : p.plain) = s;
        p.source = "the model file, " + p.source;
    }
    return p;
}

uint32_t auto_context(const GGUFFile& gf, const AutoContextInput& in) {
    constexpr uint64_t kFloor = 4096, kCap = 32768;
    const std::string arch = gf.get_str("general.architecture").value_or("qwen3");
    auto u = [&](const char* key, uint64_t def) { return gf.get_u64(arch + "." + key).value_or(def); };
    const uint64_t trained = u("context_length", kFloor);
    if (trained <= kFloor) return static_cast<uint32_t>((std::max<uint64_t>)(trained, 512));
    // A model that streams from the SSD needs the RAM for its weights.
    if (in.ram_bytes == 0 || in.file_bytes > in.ram_bytes / 2) return kFloor;

    const uint64_t heads = (std::max<uint64_t>)(1, u("attention.head_count", 1));
    const uint64_t head_dim = u("attention.key_length", u("embedding_length", 4096) / heads);
    const uint64_t interval = (std::max<uint64_t>)(1, u("full_attention_interval", arch == "qwen35" || arch == "qwen35moe" ? 4 : 1));
    const uint64_t layers = (u("block_count", 48) + interval - 1) / interval * (std::max<uint64_t>)(1, u("num_loops", 1));
    const double per_token = 2.0 * static_cast<double>(layers * u("attention.head_count_kv", 8) * head_dim) * in.kv_elem_bytes;

    double budget = static_cast<double>(in.ram_bytes) / 16.0;
    if (in.vram_bytes > 0) {
        // What is left beside the weights and 1 GiB of work buffers and desktop use.
        const double left = 0.9 * static_cast<double>(in.vram_bytes) - static_cast<double>(in.file_bytes) - 1073741824.0;
        budget = (std::min)(budget, left);
    }
    const double fits = budget <= 0 ? 0.0 : budget / (std::max)(1.0, per_token);
    const uint64_t n = (std::min)({trained, kCap, static_cast<uint64_t>((std::min)(fits, 1e9))});
    return static_cast<uint32_t>((std::max)(kFloor, n / 1024 * 1024));
}

uint64_t cuda_total_vram() {
    std::string why;
    const cuda::DriverApi* api = cuda::load_driver(&why);
    if (!api || api->cuInit(0) != 0) return 0;
    int n = 0;
    if (api->cuDeviceGetCount(&n) != 0) return 0;
    uint64_t best = 0;
    for (int i = 0; i < n; ++i) {
        cuda::CUdevice d = 0;
        size_t b = 0;
        if (api->cuDeviceGet(&d, i) == 0 && api->cuDeviceTotalMem(&b, d) == 0) best = (std::max)(best, static_cast<uint64_t>(b));
    }
    return best;
}

} // namespace winfer

#pragma once
// The settings each model's makers recommend, applied unless a flag or a request says otherwise.
//
// Order, strongest first:
//   1. the request's own fields (temperature, top_p, ...) / the command-line flags
//   2. general.sampling.* in the GGUF, which describe the model's default mode
//   3. the model card's numbers (the table in presets.cpp)

#include "core/gguf.hpp"

#include <cstdint>
#include <optional>
#include <string>

namespace winfer {

struct SamplingPreset {
    float    temperature = 0.7f;
    float    top_p = 0.8f;
    uint32_t top_k = 20;
    float    min_p = 0.0f;
    float    presence_penalty = 0.0f;
    float    repeat_penalty = 1.0f;
};

// Values given explicitly (flags or request fields); everything else comes from the preset.
struct SamplingOverrides {
    std::optional<float>    temperature, top_p, min_p, presence_penalty, repeat_penalty;
    std::optional<uint32_t> top_k;
    // --temp, --top-p, --top-k, --min-p, --presence-penalty, --repeat-penalty. False: not one of these.
    bool parse_flag(const std::string& flag, const char* value);
    // Fields set here win over `base`'s.
    SamplingOverrides over(const SamplingOverrides& base) const;
};

struct ModelPreset {
    SamplingPreset thinking, plain;                 // general use, with thinking on / off
    SamplingPreset thinking_exact, plain_exact;     // tools, code agents and forced formats
    SamplingPreset thinking_image, plain_image;     // the prompt has pictures
    std::string    source = "general defaults";
    bool           known = false; // the table has this model family

    SamplingPreset pick(bool thinks, bool exact, bool images, const SamplingOverrides& o = {}) const;
};

// `think_by_default`: the mode general.sampling.* applies to. `file_name` helps when the GGUF has no name.
ModelPreset model_preset(const GGUFFile& gf, const std::string& file_name, bool think_by_default);

// Context length when none is asked for (--ctx): as long as the model was made for, up to 32768, while the
// conversation memory stays a small part of the computer's (1/16 of RAM) and does not push the model out of VRAM.
struct AutoContextInput {
    uint64_t ram_bytes = 0;      // total RAM
    uint64_t vram_bytes = 0;     // the CUDA GPU's memory, 0 = none in use
    uint64_t file_bytes = 0;     // model file
    double   kv_elem_bytes = 2;  // bytes per stored value: bf16 2, q8_0 1.125, q4_0 0.625
};
uint32_t auto_context(const GGUFFile& gf, const AutoContextInput& in);

uint64_t cuda_total_vram(); // 0: no usable NVIDIA GPU. Does not create a context.

} // namespace winfer

#pragma once

#include "app/presets.hpp"
#include "gpu_vk/vk_backend.hpp"
#include "jit_x86/cpu_probe.hpp"
#include "models/qwen35.hpp"

#include "app/share.hpp"

#include <cstdint>
#include <string>

namespace winfer {

struct ServeOptions {
    std::wstring  model_path;
    std::string   model_id = "raminfer";
    std::string   host = "127.0.0.1";
    uint16_t      port = 8080;
    uint32_t      max_context = 0; // 0 = sized for the model and this computer
    SamplingOverrides sampling;    // --temp etc.: instead of the model's preset, for requests that do not say
    uint32_t      threads = 0;
    bool          speculate = false;
    std::string   draft = "auto"; // draft model for speculative decoding: auto, off or a path
    std::string   mtp_head = "auto"; // the model's own draft head (<base>.mtp.safetensors): auto, off or a path
    std::string   dflash = "auto";   // DFlash block drafter (<base>-DFlash*.gguf or folder): auto, off or a path
    std::string   asr = "auto";      // speech-to-text model for /v1/audio/transcriptions: auto, off or a path
    uint32_t      cache_ram_mb = 2048; // other conversations' caches kept in RAM (0 = off)
    std::string   engine = "auto";     // auto, native or llama.cpp (see EngineOptions)
    std::string   mmproj = "auto";     // vision projector for image input: auto, off or a path
    std::string   cache_type = "bf16";   // KV cache precision: bf16, q8_0, q4_0
    std::string   prompt_cache;          // persistent prompt cache folder (--prompt-cache; empty = off)
    uint64_t      prompt_cache_mb = 8192;
    std::vector<std::string> loras;      // LoRA adapters, "path" or "path:scale"
    bool          pooling_last = false;  // embeddings: last token's state instead of the mean (--pooling last)
    int           parallel = -1;         // requests generated at once (-1 = auto: 4 where the model can)
    bool          open_browser = false;
    bool          allow_switch = true; // a request naming another model in the models folder loads it
    std::string   slot_save_path = "sessions"; // folder for saved conversations (POST /slots/0?action=save)
    IsaTier       max_isa = IsaTier::AVX10_2;
    Qwen35MemMode mem_mode = Qwen35MemMode::Auto;
    vk::GpuMode   gpu_mode = vk::GpuMode::Auto;
    std::string   api_key;               // needed for everything but the web page and /health (--api-key; empty = open)
    const ShareOptions* share = nullptr; // `raminfer share`: also start the remote gateway and tunnel
};

// Runs the OpenAI-compatible HTTP server (and chat web page) until the process is killed.
// Returns non-zero on startup failure.
int run_server(const ServeOptions& opt);

// `serve` (web = false) and `web` (web = true: also opens the browser) command lines.
// `share`: set by `raminfer share`.
int cmd_serve(int argc, char** argv, bool web, const ShareOptions* share = nullptr);

} // namespace winfer

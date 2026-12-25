#pragma once

#include "app/engine.hpp"

#include <optional>
#include <string>

namespace winfer {

struct ChatOptions {
    std::string   model_path; // empty: pick from the models folder
    EngineOptions engine;
    std::optional<Reasoning> reasoning; // not given: what the model does by default
    std::string   system_prompt;
    uint32_t      max_tokens = 0; // 0 = 2048, or as long as the context allows when the model thinks
    SamplerParams sampling;          // grammar, DRY, seed, ...; the values below come on top of the model's preset
    SamplingOverrides overrides;
    bool          seed_given = false;
    bool          color = true;
    bool          show_stats = true;
    bool          offer_download = false; // no model: offer to download one (double-click start)

    ChatOptions() { engine.max_context = 0; } // sized for the model and this computer
};

int run_chat(const ChatOptions& co);
int cmd_chat(int argc, char** argv, ChatOptions defaults = {});
bool launched_from_explorer(); // Windows: the .exe was double-clicked (it owns its console)

} // namespace winfer

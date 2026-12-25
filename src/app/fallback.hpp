#pragma once
// Models raminfer has no engine of its own for run on a pinned llama.cpp build (MIT, see THIRD_PARTY_NOTICES.md):
// its llama-server is downloaded the first time it is needed, checked against the SHA-256 below in fallback.cpp, and
// run as a child process on a private loopback port. raminfer's server and chat pass requests on to it.

#include "app/engine.hpp"

#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace winfer {

struct FallbackDelta {
    std::string thinking, content;
};
struct FallbackReply {
    std::string text, thinking;
    std::vector<ToolCall> calls;
    std::string finish = "stop"; // stop | length | tool_calls
    size_t prompt_tokens = 0, cached_tokens = 0, output_tokens = 0;
    double prompt_ms = 0.0, decode_ms = 0.0;
    bool   cut = false;          // ended by request_stop() or by on_delta
};

class LlamaFallback {
public:
    virtual ~LlamaFallback() = default;
    // One HTTP request to llama-server. on_head gets the status and content type once, then on_body the reply's
    // bytes as they arrive; returning false from either ends the request. So does `wanted`, asked twice a second.
    // Fails when no reply came.
    virtual Result<void> forward(const std::string& method, const std::string& path, const std::string& body,
                                 const std::function<bool(int, const std::string&)>& on_head,
                                 const std::function<bool(std::string_view)>& on_body,
                                 const std::function<bool()>& wanted = {}) = 0;
    // A chat completion (OpenAI request shape), streamed. on_delta returning false stops it.
    Result<FallbackReply> chat(JsonObject body, const std::function<bool(const FallbackDelta&)>& on_delta,
                               const std::function<bool()>& wanted = {});
    // The prompt's length in tokens for a chat request.
    Result<size_t> count_tokens(const JsonObject& body);
    virtual bool embeds() const = 0; // an embedding model: /v1/embeddings only
};

// Sampling values a chat request does not state: the flags', then the model's recommended ones where they are known
// (otherwise llama.cpp applies the model file's or its own).
void fallback_sampling(JsonObject& body, const ModelPreset& preset, const SamplingOverrides& flags, bool thinks);

// Starts the model on llama.cpp. `why` says why raminfer's own engine does not run it. The engine returned answers
// ChatEngine::fallback(); its generate() is not used.
Result<std::unique_ptr<ChatEngine>> load_fallback_engine(const EngineOptions& opt, const GGUFFile* gguf, const std::string& why);

// Splits an HTTP/1.1 body in chunked encoding; feed() appends the decoded bytes to `out`, false on a format error.
class ChunkedDecoder {
public:
    bool feed(std::string_view in, std::string& out);
    bool done() const { return state_ == State::Done; }
private:
    enum class State { Size, Data, DataEnd, Trailer, Done } state_ = State::Size;
    std::string line_;
    size_t left_ = 0;
};

} // namespace winfer

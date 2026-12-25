// The llama.cpp fallback. Without a model only the parsers are checked; with one (and llama-server) also real replies:
//   RI_FALLBACK_MODEL=file.gguf RAMINFER_LLAMA_SERVER=/path/llama-server test_fallback
#include "app/fallback.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <thread>

using namespace winfer;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg);      \
            return 1;                                                                 \
        }                                                                             \
    } while (0)

int main() {
    const std::string wire = "4\r\nWiki\r\n5;ext=1\r\npedia\r\nE\r\n in\r\n\r\nchunks.\r\n0\r\nTrailer: x\r\n\r\n";
    for (size_t step : {size_t(1), size_t(3), size_t(7), wire.size()}) {
        ChunkedDecoder d;
        std::string out;
        for (size_t i = 0; i < wire.size(); i += step) CHECK(d.feed(std::string_view(wire).substr(i, step), out), "valid chunks");
        CHECK(d.done() && out == "Wikipedia in\r\n\r\nchunks.", "chunked body, whatever the packet size");
    }
    { ChunkedDecoder d; std::string out; CHECK(!d.feed("zz\r\nab", out), "bad size is an error"); }

    ModelPreset known, unknown;
    known.known = true;
    known.plain.temperature = 0.4f;
    SamplingOverrides flags;
    flags.top_k = 5;
    JsonObject b;
    b["temperature"] = JsonValue{0.9};
    fallback_sampling(b, known, flags, false);
    CHECK(b["temperature"].as_double() == 0.9 && b["top_k"].as_int() == 5 && b.count("top_p"), "request, then flag, then preset");
    JsonObject u;
    fallback_sampling(u, unknown, flags, false);
    CHECK(u.size() == 1 && u.count("top_k"), "unknown family: llama.cpp keeps its own defaults");

    const char* model = std::getenv("RI_FALLBACK_MODEL");
    if (!model) { std::printf("SKIP: RI_FALLBACK_MODEL is not set\n=== FALLBACK TESTS PASSED ===\n"); return 0; }
    EngineOptions o;
    o.model_path = std::filesystem::path(model).wstring();
    o.gpu_mode = vk::GpuMode::Off;
    o.threads = 4;
    o.max_context = 0;
    o.engine = "native";
    CHECK(!load_chat_engine(o), "--engine native refuses");
    o.engine = "auto";
    auto e = load_chat_engine(o);
    if (!e) { std::fprintf(stderr, "[FAIL] %s\n", e.error().message.c_str()); return 1; }
    LlamaFallback* fb = (*e)->fallback();
    CHECK(fb, "runs on the fallback");
    std::printf("%s\n", (*e)->description().c_str());
    auto parsed = parse_json(R"({"temperature":0,"max_tokens":200,"messages":[{"role":"user","content":"Count from 1 to 50."}]})");
    CHECK(parsed && parsed->as_object(), "request");
    const JsonObject req = *parsed->as_object();
    size_t pieces = 0;
    auto r = fb->chat(req, [&](const FallbackDelta&) { ++pieces; return true; });
    CHECK(r && !r->text.empty() && pieces > 5 && r->prompt_tokens > 0 && r->output_tokens > 5 && !r->cut, "streamed reply with usage");
    auto n = fb->count_tokens(req);
    CHECK(n && *n == r->prompt_tokens, "token count matches the prompt");
    pieces = 0;
    auto c = fb->chat(req, [&](const FallbackDelta&) { return ++pieces < 3; });
    CHECK(c && c->cut && pieces == 3, "the caller can stop a reply");
    pieces = 0;
    auto k = fb->chat(req, [&](const FallbackDelta&) { if (++pieces == 3) (*e)->request_stop(); return true; });
    CHECK(k && k->cut && pieces < 60, "request_stop ends a reply");
    JsonObject bad = req;
    bad["messages"] = JsonValue{std::string("x")};
    auto x = fb->chat(bad, [](const FallbackDelta&) { return true; });
    CHECK(!x && !x.error().message.empty(), "errors come back as errors");
    std::printf("=== FALLBACK TESTS PASSED ===\n");
    return 0;
}

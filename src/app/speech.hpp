#pragma once
// Speech to text with Qwen3-ASR: the audio encoder (mmproj) turns 16 kHz sound into embeddings that the Qwen3
// decoder reads as part of its prompt; it answers "language <name><asr_text><transcript>".
#include "audio/audio_io.hpp"
#include "core/types.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>

namespace winfer {

struct AsrResult {
    std::string text;      // the transcript
    std::string language;  // as the model names it ("English"), empty when unknown
    double audio_seconds = 0.0;
    double mel_ms = 0.0, conv_ms = 0.0, encode_ms = 0.0, prefill_ms = 0.0, decode_ms = 0.0, total_ms = 0.0;
    size_t audio_tokens = 0, text_tokens = 0, segments = 0;
};

class SpeechRecognizer {
public:
    SpeechRecognizer();
    ~SpeechRecognizer();
    // model: the Qwen3-ASR language model (.gguf or .packed); mmproj: its audio encoder, empty = find it next to it.
    Result<void> load(const std::wstring& model, const std::wstring& mmproj = {}, uint32_t threads = 0);
    bool loaded() const;
    const std::wstring& model_path() const { return model_path_; }
    // language: "" = detect, or a name / code ("English", "en"). context: words the model should expect (names, terms).
    // on_text receives the transcript as it grows (whole text so far). Thread safe (one recording at a time).
    Result<AsrResult> transcribe(const AudioClip& clip, const std::string& language = {}, const std::string& context = {},
                                 const std::function<void(const std::string&)>& on_text = nullptr);

    // A Qwen3-ASR model and its audio encoder file next to it ("mmproj-<name>*.gguf").
    static std::wstring find_mmproj(const std::wstring& model);
    static bool looks_like_asr_model(const std::wstring& path);
    // A Qwen3-ASR model in models\audio or models (next to the working folder or the program), smallest first.
    static std::wstring find_default_model();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::wstring model_path_;
    std::mutex mu_;
};

} // namespace winfer

// Tests for speech to text: WAV decode/encode and resampling (no model needed), then Qwen3-ASR end to end on a
// committed 16 kHz recording when its model is present. The model tests skip cleanly on machines without it.
#include "test_paths.hpp"
#include "app/speech.hpp"
#include "audio/audio_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace winfer;
namespace fs = std::filesystem;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));    \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

namespace {

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool contains(const std::string& haystack, const std::string& needle) {
    return lower(haystack).find(lower(needle)) != std::string::npos;
}

std::vector<uint8_t> read_bytes(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

fs::path fixture_path() {
    for (const fs::path& p : {fs::path("tests/data/asr_test.wav"), fs::path("../tests/data/asr_test.wav")})
        if (fs::exists(p)) return p;
    return {};
}

void test_wav_roundtrip() {
    std::printf("[1] WAV encode / decode / resample...\n");
    std::vector<float> tone(16000);
    for (size_t i = 0; i < tone.size(); ++i)
        tone[i] = 0.5f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 16000.0f);

    const std::string wav = encode_wav_pcm16(tone.data(), tone.size(), 16000);
    CHECK(wav.size() > 44, "encoded WAV is too small");
    CHECK(wav.compare(0, 4, "RIFF") == 0 && wav.compare(8, 4, "WAVE") == 0, "WAV header");

    auto clip = decode_wav(reinterpret_cast<const uint8_t*>(wav.data()), wav.size());
    CHECK(static_cast<bool>(clip), "decode_wav failed");
    CHECK(clip->sample_rate == 16000, "sample rate");
    CHECK(clip->samples.size() == tone.size(), "sample count");
    CHECK(std::abs(clip->seconds() - 1.0) < 1e-9, "duration");

    double max_err = 0.0;
    for (size_t i = 0; i < tone.size(); ++i) max_err = (std::max)(max_err, double(std::abs(clip->samples[i] - tone[i])));
    CHECK(max_err < 2.0 / 32768.0, "PCM16 roundtrip error");

    // 48 kHz -> 16 kHz is an exact 3:1 ratio; the resampler must preserve length and a DC level.
    std::vector<float> dc(4800, 0.25f);
    auto down = resample_audio(dc, 48000, 16000);
    CHECK(std::abs(static_cast<long>(down.size()) - 1600) <= 2, "resample length");
    CHECK(std::abs(down[down.size() / 2] - 0.25f) < 1e-3f, "resample DC level");

    // A random buffer must fail, not crash.
    const uint8_t junk[16] = {0};
    CHECK(!decode_wav(junk, sizeof junk), "decode_wav accepted junk");
}

} // namespace

int main() {
    test_wav_roundtrip();

    std::printf("[2] Qwen3-ASR end to end...\n");
    std::wstring model;
    for (const wchar_t* name : {L"audio/Qwen3-ASR-0.6B-Q8_0.packed", L"audio/Qwen3-ASR-0.6B-Q8_0.gguf"}) {
        const std::wstring p = model_file(name);
        if (fs::exists(p)) { model = p; break; }
    }
    if (model.empty()) model = SpeechRecognizer::find_default_model();
    if (model.empty()) {
        std::printf("[2] SKIP: Qwen3-ASR model not found (run: raminfer pull qwen3-asr)\nPASS\n");
        return 0;
    }

    const fs::path fixture = fixture_path();
    CHECK(!fixture.empty(), "tests/data/asr_test.wav is missing");
    const std::vector<uint8_t> bytes = read_bytes(fixture);
    CHECK(!bytes.empty(), "could not read the test recording");
    auto clip = decode_audio(bytes.data(), bytes.size());
    CHECK(static_cast<bool>(clip), "could not decode the test recording");
    CHECK(clip->seconds() > 5.0 && clip->seconds() < 12.0, "test recording duration");

    const std::wstring mmproj = SpeechRecognizer::find_mmproj(model);
    CHECK(!mmproj.empty() && fs::exists(mmproj), "audio encoder (mmproj) not found next to the model");

    SpeechRecognizer asr;
    auto lr = asr.load(model, {}, 4);
    CHECK(static_cast<bool>(lr), "SpeechRecognizer::load failed");
    CHECK(asr.loaded(), "recognizer is not loaded");

    std::string streamed;
    auto r = asr.transcribe(*clip, {}, {}, [&](const std::string& text) { streamed = text; });
    CHECK(static_cast<bool>(r), "transcribe failed");
    CHECK(contains(r->text, "speech recognition"), "transcript missed 'speech recognition'");
    CHECK(contains(r->text, "quick brown fox"), "transcript missed 'quick brown fox'");
    CHECK(r->language == "English", "language detection was not English");
    CHECK(r->segments == 1, "short recording should be one segment");
    CHECK(r->audio_tokens > 50 && r->text_tokens > 10, "token counts look wrong");
    CHECK(r->total_ms > 0.0 && r->audio_seconds > 5.0, "timing fields look wrong");

    // Streaming must deliver the same transcript, and forcing the language must not change it.
    std::string trimmed = streamed;
    while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.front()))) trimmed.erase(trimmed.begin());
    while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.back()))) trimmed.pop_back();
    CHECK(trimmed == r->text, "streamed text differs from the final transcript");

    auto forced = asr.transcribe(*clip, "en");
    CHECK(static_cast<bool>(forced), "forced-language transcribe failed");
    CHECK(forced->language == "English", "forced language was not reported");
    CHECK(contains(forced->text, "quick brown fox"), "forced-language transcript missed the sentence");

    std::printf("  %.1f s audio -> \"%s\" (%s, %.0f ms)\n", r->audio_seconds, r->text.c_str(), r->language.c_str(),
                r->total_ms);
    std::printf("PASS\n");
    return 0;
}

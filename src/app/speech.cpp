#include "app/speech.hpp"

#include "core/sampling.hpp"
#include "models/audio_encoder.hpp"
#include "models/qwen35.hpp"

#include <algorithm>
#include <cctype>
#include <cwctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <map>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace winfer {

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Language names as Qwen3-ASR writes them, by ISO 639-1 code.
std::string language_name(const std::string& in) {
    static const std::map<std::string, std::string> names = {
        {"en", "English"}, {"zh", "Chinese"}, {"yue", "Cantonese"}, {"ar", "Arabic"}, {"de", "German"}, {"fr", "French"},
        {"es", "Spanish"}, {"pt", "Portuguese"}, {"id", "Indonesian"}, {"it", "Italian"}, {"ko", "Korean"},
        {"ru", "Russian"}, {"th", "Thai"}, {"vi", "Vietnamese"}, {"ja", "Japanese"}, {"tr", "Turkish"}, {"hi", "Hindi"},
        {"ms", "Malay"}, {"nl", "Dutch"}, {"sv", "Swedish"}, {"da", "Danish"}, {"fi", "Finnish"}, {"pl", "Polish"},
        {"cs", "Czech"}, {"fil", "Filipino"}, {"tl", "Filipino"}, {"fa", "Persian"}, {"el", "Greek"}, {"ro", "Romanian"},
        {"hu", "Hungarian"}, {"mk", "Macedonian"},
    };
    std::string low;
    for (char c : in) low += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (const auto it = names.find(low); it != names.end()) return it->second;
    if (low.empty()) return {};
    std::string out = low;
    out[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(out[0])));
    return out;
}

bool is_cjk_boundary(const std::string& s, bool at_end) {
    if (s.empty()) return false;
    // a 3-byte UTF-8 sequence in the CJK / kana / hangul ranges (lead bytes 0xE3..0xED)
    const unsigned char c = static_cast<unsigned char>(at_end ? s[s.size() >= 3 ? s.size() - 3 : 0] : s[0]);
    return c >= 0xE3 && c <= 0xED;
}

// Cuts at most max_s seconds, at the quietest 100 ms between min_s and max_s.
std::vector<std::pair<size_t, size_t>> segment(const std::vector<float>& x, uint32_t rate, double min_s, double max_s) {
    std::vector<std::pair<size_t, size_t>> out;
    const size_t step = rate / 10, lo = static_cast<size_t>(min_s * rate), hi = static_cast<size_t>(max_s * rate);
    size_t s = 0;
    while (x.size() - s > hi) {
        size_t best = s + hi;
        double best_e = 1e30;
        for (size_t p = s + lo; p + step <= s + hi; p += step / 2) {
            double e = 0.0;
            for (size_t i = p; i < p + step; ++i) e += double(x[i]) * x[i];
            if (e < best_e) { best_e = e; best = p + step / 2; }
        }
        out.push_back({s, best});
        s = best;
    }
    out.push_back({s, x.size()});
    return out;
}

} // namespace

struct SpeechRecognizer::Impl {
    Qwen35Model lm;
    AudioEncoder enc;
    std::vector<int32_t> pre, post, sys_pre, sys_post;
    int32_t pad = -1, asr_text = -1, im_end = -1;
};

SpeechRecognizer::SpeechRecognizer() = default;
SpeechRecognizer::~SpeechRecognizer() = default;

bool SpeechRecognizer::loaded() const { return impl_ && impl_->enc.loaded(); }

std::wstring SpeechRecognizer::find_mmproj(const std::wstring& model) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path mp(model);
    std::wstring stem = mp.stem().wstring();
    // drop the quantization suffix: Qwen3-ASR-0.6B-Q8_0 -> Qwen3-ASR-0.6B
    for (const wchar_t* q : {L"-Q8_0", L"-Q4_K_M", L"-Q4_0", L"-BF16", L"-F16", L"-Q6_K", L"-Q5_K_M"})
        if (stem.size() > wcslen(q) && stem.ends_with(q)) { stem.resize(stem.size() - wcslen(q)); break; }
    fs::path best;
    for (const auto& de : fs::directory_iterator(mp.parent_path().empty() ? fs::path(L".") : mp.parent_path(), ec)) {
        const std::wstring name = de.path().filename().wstring();
        if (!name.starts_with(L"mmproj") || de.path().extension() != L".gguf" || name.find(stem) == std::wstring::npos) continue;
        // prefer the same precision as the model, then any
        if (best.empty() || name.find(mp.stem().wstring().substr(stem.size())) != std::wstring::npos) best = de.path();
    }
    return best.wstring();
}

bool SpeechRecognizer::looks_like_asr_model(const std::wstring& path) {
    std::wstring low;
    for (wchar_t c : std::filesystem::path(path).filename().wstring()) low += static_cast<wchar_t>(std::towlower(c));
    return low.find(L"asr") != std::wstring::npos && low.find(L"mmproj") == std::wstring::npos;
}

// The speech model to use when none is named: a Qwen3-ASR file in models\audio or models (smallest first).
std::wstring SpeechRecognizer::find_default_model() {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path best;
    uintmax_t best_size = 0;
#ifdef _WIN32
    wchar_t exe[MAX_PATH] = {};
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    const fs::path here = fs::path(exe).parent_path();
#else
    const fs::path here = fs::read_symlink("/proc/self/exe", ec).parent_path();
#endif
    for (const fs::path dir : {fs::path(fs::path(L"models") / L"audio"), fs::path(L"models"), here / fs::path(L"models") / L"audio", here / L"models",
                               here.parent_path() / fs::path(L"models") / L"audio"}) {
        for (const auto& de : fs::directory_iterator(dir, ec)) {
            if (!de.is_regular_file(ec) || !looks_like_asr_model(de.path().wstring())) continue;
            const auto ext = de.path().extension();
            if (ext != L".gguf" && ext != L".packed") continue;
            const uintmax_t sz = de.file_size(ec);
            const bool packed = ext == L".packed";
            if (best.empty() || sz < best_size ||
                (packed && sz >= best_size && de.path().stem() == best.stem())) {
                best = de.path();
                best_size = sz;
            }
        }
        if (!best.empty()) break;
    }
    return best.wstring();
}

Result<void> SpeechRecognizer::load(const std::wstring& model, const std::wstring& mmproj, uint32_t threads) {
    std::lock_guard<std::mutex> lk(mu_);
    auto im = std::make_unique<Impl>();
    const std::wstring mm = mmproj.empty() ? find_mmproj(model) : mmproj;
    if (mm.empty()) return fail("no audio encoder (mmproj-*.gguf) next to the speech model");
    if (auto r = im->enc.load(mm); !r) return r.error();
    Qwen35RunConfig rc;
    rc.max_context = 2048; // one segment (<= 60 s = 780 audio tokens) and its transcript
    rc.threads = threads;
    rc.gpu_mode = vk::GpuMode::Off;
    if (auto r = im->lm.load(model, rc); !r) return r.error();
    if (im->lm.config().n_embd != im->enc.out_dim())
        return fail("the audio encoder does not match the speech model (" + std::to_string(im->enc.out_dim()) + " vs " +
                    std::to_string(im->lm.config().n_embd) + " wide)");
    const Tokenizer& tk = im->lm.tokenizer();
    auto one = [&](const char* s) { auto v = tk.encode(s, true); return v.size() == 1 ? v[0] : -1; };
    im->pad = one("<|audio_pad|>");
    im->asr_text = one("<asr_text>");
    im->im_end = tk.im_end_id();
    if (im->pad < 0) return fail("this model has no <|audio_pad|> token: not a speech recognition model");
    im->pre = tk.encode("<|im_start|>user\n<|audio_start|>", true);
    im->post = tk.encode("<|audio_end|><|im_end|>\n<|im_start|>assistant\n", true);
    impl_ = std::move(im);
    model_path_ = model;
    return {};
}

Result<AsrResult> SpeechRecognizer::transcribe(const AudioClip& clip, const std::string& language, const std::string& context,
                                               const std::function<void(const std::string&)>& on_text) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!impl_) return fail("no speech model loaded");
    Impl& im = *impl_;
    const double t_start = now_ms();
    AsrResult res;
    std::vector<float> pcm = resample_audio(clip.samples, clip.sample_rate, 16000);
    res.audio_seconds = double(pcm.size()) / 16000.0;
    if (pcm.size() < 1600) return fail("the recording is shorter than 0.1 s");
    const std::string lang = language_name(language);
    const Tokenizer& tk = im.lm.tokenizer();
    const auto segs = segment(pcm, 16000, 40.0, 60.0);
    res.segments = segs.size();
    std::string joined;
    for (const auto& [s0, s1] : segs) {
        auto er = im.enc.encode(pcm.data() + s0, s1 - s0, im.lm.pool(), im.lm.jit());
        if (!er) return er.error();
        res.mel_ms += er->mel_ms;
        res.conv_ms += er->conv_ms;
        res.encode_ms += er->encode_ms;
        res.audio_tokens += er->n_tokens;
        std::vector<int32_t> ids;
        if (!context.empty()) {
            ids = tk.encode("<|im_start|>system\n" + context + "<|im_end|>\n", true);
        }
        ids.insert(ids.end(), im.pre.begin(), im.pre.end());
        const size_t span_pos = ids.size();
        ids.insert(ids.end(), er->n_tokens, im.pad);
        ids.insert(ids.end(), im.post.begin(), im.post.end());
        if (!lang.empty()) {
            const auto forced = tk.encode("language " + lang + "<asr_text>", true);
            ids.insert(ids.end(), forced.begin(), forced.end());
        }
        Qwen35Model::ImageSpan span;
        span.pos = span_pos;
        span.gw = er->n_tokens;
        span.gh = 1;
        span.embd = std::move(er->embd);
        span.hash = er->hash ^ (uint64_t(s0) * 0x9E3779B97F4A7C15ull);
        span.audio = true;
        std::vector<Qwen35Model::ImageSpan> spans;
        spans.push_back(std::move(span));
        if (auto r = im.lm.set_images(std::move(spans)); !r) return r.error();
        std::vector<int32_t> out;
        bool in_text = !lang.empty();
        size_t text_from = 0;
        const std::string prefix = joined;
        auto on_tok = [&](int32_t t) {
            if (t == im.im_end || t == tk.eos_id()) return;
            out.push_back(t);
            if (!in_text && t == im.asr_text) { in_text = true; text_from = out.size(); return; }
            if (in_text && on_text) {
                std::string seg = tk.decode(std::vector<int32_t>(out.begin() + static_cast<ptrdiff_t>(text_from), out.end()));
                std::string all = prefix;
                if (!all.empty() && !seg.empty() && !is_cjk_boundary(all, true) && !is_cjk_boundary(seg, false)) all += ' ';
                on_text(all + seg);
            }
        };
        SamplerParams sp; // greedy
        const size_t max_new = 64 + static_cast<size_t>(15.0 * double(s1 - s0) / 16000.0);
        auto gr = im.lm.generate(ids, max_new, false, sp, on_tok);
        (void)im.lm.set_images({});
        if (!gr) return gr.error();
        res.prefill_ms += gr->prefill_ms;
        res.decode_ms += gr->decode_ms;
        res.text_tokens += out.size();
        std::string text;
        if (!lang.empty()) {
            text = tk.decode(out);
            res.language = lang;
        } else {
            const auto it = std::find(out.begin(), out.end(), im.asr_text);
            if (it != out.end()) {
                std::string head = tk.decode(std::vector<int32_t>(out.begin(), it));
                if (head.rfind("language ", 0) == 0) head = head.substr(9);
                if (head != "None") res.language = head;
                text = tk.decode(std::vector<int32_t>(it + 1, out.end()));
            } else {
                text = tk.decode(out);
            }
        }
        while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) text.erase(text.begin());
        while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) text.pop_back();
        if (!joined.empty() && !text.empty() && !is_cjk_boundary(joined, true) && !is_cjk_boundary(text, false)) joined += ' ';
        joined += text;
    }
    res.text = joined;
    res.total_ms = now_ms() - t_start;
    return res;
}

} // namespace winfer

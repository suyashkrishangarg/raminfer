#include "audio/audio_io.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

namespace winfer {

namespace {

constexpr double kPi = 3.14159265358979323846;

uint16_t rd16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
uint32_t rd32(const uint8_t* p) { return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24); }

double bessel_i0(double x) {
    double sum = 1.0, term = 1.0;
    for (int k = 1; k < 64; ++k) {
        term *= (x / (2.0 * k)) * (x / (2.0 * k));
        sum += term;
        if (term < sum * 1e-17) break;
    }
    return sum;
}

bool have_ffmpeg() {
    static std::atomic<int> cached{-1};
    int v = cached.load();
    if (v < 0) {
#ifdef _WIN32
        v = std::system("where ffmpeg >nul 2>nul") == 0 ? 1 : 0;
#else
        v = std::system("command -v ffmpeg >/dev/null 2>&1") == 0 ? 1 : 0;
#endif
        cached = v;
    }
    return v == 1;
}

} // namespace

Result<AudioClip> decode_wav(const uint8_t* d, size_t n) {
    if (n < 12 || std::memcmp(d, "RIFF", 4) != 0 || std::memcmp(d + 8, "WAVE", 4) != 0) return fail("not a WAV file");
    uint16_t fmt = 0, channels = 0, bits = 0;
    uint32_t rate = 0;
    const uint8_t* data = nullptr;
    size_t data_len = 0;
    for (size_t off = 12; off + 8 <= n;) {
        const uint8_t* ck = d + off;
        size_t len = rd32(ck + 4);
        const size_t body = off + 8;
        if (len > n - body) len = n - body; // streaming writers leave the size at 0xFFFFFFFF
        if (std::memcmp(ck, "fmt ", 4) == 0 && len >= 16) {
            fmt = rd16(d + body);
            channels = rd16(d + body + 2);
            rate = rd32(d + body + 4);
            bits = rd16(d + body + 14);
            if (fmt == 0xFFFE && len >= 26) fmt = rd16(d + body + 24); // WAVE_FORMAT_EXTENSIBLE: the sub-format GUID
        } else if (std::memcmp(ck, "data", 4) == 0) {
            data = d + body;
            data_len = len;
            if (fmt) break;
        }
        off = body + len + (len & 1);
    }
    if (!fmt || !data) return fail("the WAV file has no format or data chunk");
    if (channels == 0 || channels > 32 || rate < 1000 || rate > 768000) return fail("the WAV file has an odd format");
    const bool is_float = (fmt == 3);
    if (!(fmt == 1 || is_float) || (is_float && bits != 32 && bits != 64) || (!is_float && bits != 8 && bits != 16 && bits != 24 && bits != 32))
        return fail("unsupported WAV encoding (PCM 8/16/24/32-bit or 32/64-bit float are supported; other files need ffmpeg)");
    const size_t bps = bits / 8, frame = bps * channels;
    const size_t frames = data_len / frame;
    AudioClip clip;
    clip.sample_rate = rate;
    clip.samples.resize(frames);
    const float inv_ch = 1.0f / channels;
    for (size_t i = 0; i < frames; ++i) {
        float acc = 0.0f;
        for (uint16_t c = 0; c < channels; ++c) {
            const uint8_t* p = data + i * frame + c * bps;
            float v;
            if (is_float && bits == 32) { std::memcpy(&v, p, 4); }
            else if (is_float) { double dv; std::memcpy(&dv, p, 8); v = static_cast<float>(dv); }
            else if (bits == 8) v = (float(p[0]) - 128.0f) / 128.0f;
            else if (bits == 16) v = float(static_cast<int16_t>(rd16(p))) / 32768.0f;
            else if (bits == 24) v = float(static_cast<int32_t>((uint32_t(p[0]) << 8) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 24)) >> 8) / 8388608.0f;
            else v = float(static_cast<int32_t>(rd32(p))) / 2147483648.0f;
            acc += v;
        }
        clip.samples[i] = acc * inv_ch;
    }
    return clip;
}

Result<AudioClip> decode_audio(const uint8_t* data, size_t n) {
    if (n >= 12 && std::memcmp(data, "RIFF", 4) == 0) {
        auto r = decode_wav(data, n);
        if (r || !have_ffmpeg()) return r;
    }
    if (!have_ffmpeg())
        return fail("this audio format needs ffmpeg (install it and put it on PATH), or send a WAV file");
    namespace fs = std::filesystem;
    static std::atomic<uint64_t> seq{0};
    std::error_code ec;
    const fs::path dir = fs::temp_directory_path(ec);
    const std::string tag = "raminfer_audio_" + std::to_string(reinterpret_cast<uintptr_t>(&seq) ^ seq.fetch_add(1)) + "_" +
                            std::to_string(std::rand());
    const fs::path in = dir / (tag + ".in"), out = dir / (tag + ".f32");
    {
        std::ofstream f(in, std::ios::binary);
        f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n));
        if (!f) return fail("cannot write a temporary file for ffmpeg");
    }
    // Audio containers only: left to guess, ffmpeg also opens playlists, which can name other files on this computer.
    const std::string cmd = "ffmpeg -nostdin -loglevel error -y -protocol_whitelist file "
                            "-format_whitelist wav,mp3,flac,ogg,matroska,mov,aac,aiff,asf,amr,caf,ac3,w64,au -i \"" + in.string() + "\" -f f32le -ac 1 -ar 16000 \"" +
                            out.string() + "\"";
    const int rc = std::system(cmd.c_str());
    fs::remove(in, ec);
    AudioClip clip;
    clip.sample_rate = 16000;
    {
        std::ifstream f(out, std::ios::binary | std::ios::ate);
        if (rc != 0 || !f) { fs::remove(out, ec); return fail("ffmpeg could not decode this audio file"); }
        const auto bytes = static_cast<size_t>(f.tellg());
        clip.samples.resize(bytes / 4);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(clip.samples.data()), static_cast<std::streamsize>(clip.samples.size() * 4));
    }
    fs::remove(out, ec);
    if (clip.samples.empty()) return fail("the audio file holds no sound");
    return clip;
}

Result<AudioClip> load_audio_file(const std::wstring& path) {
    std::ifstream f(std::filesystem::path(path), std::ios::binary | std::ios::ate);
    if (!f) return fail("cannot open the audio file");
    const auto bytes = static_cast<size_t>(f.tellg());
    if (bytes > (size_t(2) << 30)) return fail("the audio file is too large");
    std::vector<uint8_t> buf(bytes);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(bytes));
    if (!f) return fail("cannot read the audio file");
    return decode_audio(buf.data(), buf.size());
}

std::vector<float> resample_audio(const std::vector<float>& in, uint32_t from_rate, uint32_t to_rate) {
    if (from_rate == to_rate || in.empty() || from_rate == 0 || to_rate == 0) return in;
    // Kaiser-windowed sinc, tabulated over kPhases sub-sample offsets and linearly interpolated between them.
    constexpr int kZeros = 24, kPhases = 512;
    constexpr double kBeta = 8.6;
    const double ratio = double(to_rate) / from_rate;
    const double cutoff = (std::min)(1.0, ratio) * 0.97; // a little below Nyquist of the lower rate
    const double half = kZeros / cutoff;                   // half width in input samples
    const int taps = static_cast<int>(std::ceil(half));
    std::vector<float> table(static_cast<size_t>(kZeros) * kPhases + 2);
    const double i0b = bessel_i0(kBeta);
    for (size_t i = 0; i < table.size(); ++i) {
        const double x = double(i) / kPhases; // in zero crossings of the filter
        if (x >= kZeros) { table[i] = 0.0f; continue; }
        const double sinc = x == 0.0 ? 1.0 : std::sin(kPi * x) / (kPi * x);
        const double r = x / kZeros;
        table[i] = static_cast<float>(sinc * bessel_i0(kBeta * std::sqrt((std::max)(0.0, 1.0 - r * r))) / i0b);
    }
    const size_t n_out = static_cast<size_t>(std::floor(double(in.size()) * ratio));
    std::vector<float> out(n_out);
    const long long n_in = static_cast<long long>(in.size());
    for (size_t o = 0; o < n_out; ++o) {
        const double t = double(o) / ratio;
        const long long c = static_cast<long long>(std::floor(t));
        double acc = 0.0, wsum = 0.0;
        for (long long j = c - taps + 1; j <= c + taps; ++j) {
            const double x = std::fabs(t - double(j)) * cutoff; // zero crossings
            if (x >= kZeros) continue;
            const double pos = x * kPhases;
            const size_t k = static_cast<size_t>(pos);
            const double f = pos - double(k);
            const double w = table[k] + (table[k + 1] - table[k]) * f;
            wsum += w;
            if (j >= 0 && j < n_in) acc += w * in[static_cast<size_t>(j)];
        }
        out[o] = static_cast<float>(wsum != 0.0 ? acc / wsum : 0.0); // unity gain at DC, edges included
    }
    return out;
}

std::string encode_wav_pcm16(const float* samples, size_t n, uint32_t sample_rate) {
    std::string w(44 + n * 2, '\0');
    auto put32 = [&](size_t off, uint32_t v) { for (int i = 0; i < 4; ++i) w[off + i] = static_cast<char>((v >> (8 * i)) & 0xFF); };
    auto put16 = [&](size_t off, uint16_t v) { w[off] = static_cast<char>(v & 0xFF); w[off + 1] = static_cast<char>(v >> 8); };
    std::memcpy(&w[0], "RIFF", 4);
    put32(4, static_cast<uint32_t>(36 + n * 2));
    std::memcpy(&w[8], "WAVEfmt ", 8);
    put32(16, 16);
    put16(20, 1);
    put16(22, 1);
    put32(24, sample_rate);
    put32(28, sample_rate * 2);
    put16(32, 2);
    put16(34, 16);
    std::memcpy(&w[36], "data", 4);
    put32(40, static_cast<uint32_t>(n * 2));
    for (size_t i = 0; i < n; ++i) {
        const float v = (std::max)(-1.0f, (std::min)(1.0f, samples[i]));
        put16(44 + i * 2, static_cast<uint16_t>(static_cast<int16_t>(std::lrint(v * 32767.0f))));
    }
    return w;
}

} // namespace winfer

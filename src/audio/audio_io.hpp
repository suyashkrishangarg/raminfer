#pragma once
// Audio in and out: WAV decoding (PCM 8/16/24/32-bit, IEEE float, WAVE_FORMAT_EXTENSIBLE), mixing to mono,
// windowed-sinc resampling, and WAV encoding. Other formats (mp3, m4a, ogg, webm, flac) are decoded through ffmpeg
// when it is installed.
#include "core/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace winfer {

struct AudioClip {
    std::vector<float> samples; // mono, -1..1
    uint32_t sample_rate = 0;
    double seconds() const { return sample_rate ? double(samples.size()) / sample_rate : 0.0; }
};

// Decodes a WAV file held in memory (any channel count is mixed down to mono).
Result<AudioClip> decode_wav(const uint8_t* data, size_t n);
// Decodes any audio file in memory: WAV directly, anything else through ffmpeg (if it is on PATH).
Result<AudioClip> decode_audio(const uint8_t* data, size_t n);
Result<AudioClip> load_audio_file(const std::wstring& path);
// Band-limited resampling (Kaiser-windowed sinc, ~90 dB stop band). Returns the input when the rates match.
std::vector<float> resample_audio(const std::vector<float>& in, uint32_t from_rate, uint32_t to_rate);
// 16-bit PCM mono WAV.
std::string encode_wav_pcm16(const float* samples, size_t n, uint32_t sample_rate);

} // namespace winfer

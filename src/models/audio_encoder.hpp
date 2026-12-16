#pragma once
// Speech encoder of Qwen3-ASR (mmproj "qwen3a"): 128-bin log-mel spectrogram -> three stride-2 3x3 convolutions per
// 100-frame chunk -> 18 transformer layers with attention inside 8 s windows -> a two-layer MLP into the language
// model's embedding space. Each 100 ms of audio (one 1 s chunk = 13 tokens) becomes about 1.3 tokens.
#include "core/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace winfer {

class ComputePool;
struct JitKernels;

struct AudioEmbedding {
    std::vector<float> embd; // n_tokens * out_dim
    uint32_t n_tokens = 0;
    uint64_t hash = 0;       // of the samples, so a cache never mixes up two recordings
    double   mel_ms = 0.0, conv_ms = 0.0, encode_ms = 0.0;
};

class AudioEncoder {
public:
    AudioEncoder();
    ~AudioEncoder();
    AudioEncoder(const AudioEncoder&) = delete;
    AudioEncoder& operator=(const AudioEncoder&) = delete;

    Result<void> load(const std::wstring& mmproj_path);
    bool loaded() const { return n_layer_ > 0; }
    uint32_t out_dim() const { return out_dim_; }
    uint32_t sample_rate() const { return 16000; }
    const std::wstring& path() const { return path_; }

    // 16 kHz mono samples -> embeddings for the language model.
    Result<AudioEmbedding> encode(const float* pcm, size_t n, ComputePool& pool, const JitKernels& jk) const;

    // Tokens the encoder makes from n mel frames (100 per second).
    static uint32_t tokens_for_frames(uint64_t n_frames);

private:
    struct Linear {
        uint32_t in = 0, out = 0;
        std::vector<uint8_t>  q8;    // Q8_0 RowPanel8 (int8 VNNI path), or
        std::vector<uint16_t> f16;   // F16 panels for enc::gemm
        std::vector<float>    bias;  // empty = none
    };
    struct Layer {
        Linear qkv, out, up, down;
        std::vector<float> ln1_w, ln1_b, ln2_w, ln2_b;
    };
    void linear(const Linear& L, const float* x, size_t M, float* y, ComputePool& pool, const JitKernels& jk) const;

    std::wstring path_;
    uint32_t d_ = 0, ffn_ = 0, heads_ = 0, n_layer_ = 0, n_mel_ = 128, conv_ch_ = 480, out_dim_ = 0;
    float eps_ = 1e-5f;
    std::vector<float> c1_w_, c1_b_;           // [ch][9], [ch]
    std::vector<uint16_t> c2_w_, c3_w_;        // F16 panels of [ch][9 * ch], columns (kh, kw, ic)
    std::vector<float> c2_b_, c3_b_;
    Linear conv_out_;                          // [d][16 * ch], columns (oh, oc)
    std::vector<float> pos_;                   // [13][d]
    std::vector<Layer> layers_;
    std::vector<float> post_w_, post_b_;
    Linear mm1_, mm2_;
    std::vector<float> mel_filters_;           // [n_mel][201]
    std::vector<float> dft_;                   // [402][400]: windowed cos rows, then sin rows
};

} // namespace winfer

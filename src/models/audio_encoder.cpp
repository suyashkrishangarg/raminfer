#include "models/audio_encoder.hpp"

#include "core/gguf.hpp"
#include "core/packed_format.hpp"
#include "core/thread_pool.hpp"
#include "jit_x86/jit_kernels.hpp"
#include "models/encoder_ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

#include "xxhash.h"

namespace winfer {

namespace {

using namespace enc;

constexpr uint32_t kFft = 400, kHop = 160, kBins = kFft / 2 + 1, kChunk = 100, kWindowFrames = 800;
constexpr double kPi = 3.14159265358979323846;

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Slaney-scale mel filterbank with area normalisation (librosa's default, what WhisperFeatureExtractor uses).
std::vector<float> mel_filterbank(uint32_t n_mel, uint32_t n_fft, uint32_t rate) {
    auto hz_to_mel = [](double f) { return f < 1000.0 ? f * 3.0 / 200.0 : 15.0 + std::log(f / 1000.0) / (std::log(6.4) / 27.0); };
    auto mel_to_hz = [](double m) { return m < 15.0 ? m * 200.0 / 3.0 : 1000.0 * std::exp((m - 15.0) * (std::log(6.4) / 27.0)); };
    const uint32_t bins = n_fft / 2 + 1;
    const double lo = hz_to_mel(0.0), hi = hz_to_mel(0.5 * rate);
    std::vector<double> hz(n_mel + 2);
    for (uint32_t i = 0; i < n_mel + 2; ++i) hz[i] = mel_to_hz(lo + (hi - lo) * double(i) / (n_mel + 1));
    std::vector<float> out(size_t(n_mel) * bins, 0.0f);
    for (uint32_t m = 0; m < n_mel; ++m) {
        const double l = hz[m], c = hz[m + 1], r = hz[m + 2];
        const double enorm = 2.0 / (std::max)(1e-30, r - l);
        for (uint32_t k = 0; k < bins; ++k) {
            const double f = k * double(rate) / n_fft;
            double w = 0.0;
            if (f >= l && f <= c) w = (f - l) / (std::max)(1e-30, c - l);
            else if (f > c && f <= r) w = (r - f) / (std::max)(1e-30, r - c);
            out[size_t(m) * bins + k] = static_cast<float>(w * enorm);
        }
    }
    return out;
}

void add_bias_rows(ComputePool& pool, float* y, size_t M, size_t N, const float* b) {
    pool.parallel_for_dynamic(M, 16, [&](uint64_t r0, uint64_t r1, uint32_t) {
        for (uint64_t r = r0; r < r1; ++r) {
            float* yr = y + r * N;
            size_t j = 0;
            for (; j + 8 <= N; j += 8) _mm256_storeu_ps(yr + j, _mm256_add_ps(_mm256_loadu_ps(yr + j), _mm256_loadu_ps(b + j)));
            for (; j < N; ++j) yr[j] += b[j];
        }
    }, true);
}

void add_rows(ComputePool& pool, float* x, const float* y, size_t n) {
    pool.parallel_for_dynamic((n + 8191) / 8192, 1, [&](uint64_t b, uint64_t e, uint32_t) {
        const size_t i1 = (std::min)(n, static_cast<size_t>(e) * 8192);
        size_t i = static_cast<size_t>(b) * 8192;
        for (; i + 8 <= i1; i += 8) _mm256_storeu_ps(x + i, _mm256_add_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
        for (; i < i1; ++i) x[i] += y[i];
    }, true);
}

// One stride-2, padding-1, 3x3 convolution over a channels-last [H][W][IC] map: im2col rows of (kh, kw, ic)
// against weights whose columns are in that order, then bias + GELU.
void conv3x3_s2(ComputePool& pool, const float* in, size_t H, size_t W, size_t IC, const uint16_t* w_panels,
                const float* bias, size_t OC, std::vector<float>& col, std::vector<float>& out, size_t& OH, size_t& OW) {
    OH = (H + 1) / 2;
    OW = (W + 1) / 2;
    const size_t K = 9 * IC, M = OH * OW;
    col.resize(M * K);
    pool.parallel_for_dynamic(M, 8, [&](uint64_t p0, uint64_t p1, uint32_t) {
        for (uint64_t p = p0; p < p1; ++p) {
            const size_t oh = p / OW, ow = p % OW;
            float* dst = &col[p * K];
            for (size_t kh = 0; kh < 3; ++kh) {
                const long long h = static_cast<long long>(2 * oh + kh) - 1;
                for (size_t kw = 0; kw < 3; ++kw, dst += IC) {
                    const long long w = static_cast<long long>(2 * ow + kw) - 1;
                    if (h < 0 || h >= static_cast<long long>(H) || w < 0 || w >= static_cast<long long>(W))
                        std::memset(dst, 0, IC * sizeof(float));
                    else
                        std::memcpy(dst, in + (size_t(h) * W + size_t(w)) * IC, IC * sizeof(float));
                }
            }
        }
    }, true);
    out.resize(M * OC);
    gemm(pool, col.data(), M, K, w_panels, bias, OC, out.data());
    gelu_erf(pool, out.data(), out.size());
}

} // namespace

AudioEncoder::AudioEncoder() = default;
AudioEncoder::~AudioEncoder() = default;

uint32_t AudioEncoder::tokens_for_frames(uint64_t n_frames) {
    const uint64_t full = n_frames / kChunk, tail = n_frames % kChunk;
    const uint64_t tail_tokens = tail == 0 ? 0 : (((tail + 1) / 2 + 1) / 2 + 1) / 2;
    return static_cast<uint32_t>(full * 13 + tail_tokens);
}

Result<void> AudioEncoder::load(const std::wstring& mmproj_path) {
    auto gf = GGUFFile::open(mmproj_path);
    if (!gf) return gf.error();
    const std::string ptype = gf->get_str("clip.audio.projector_type").value_or(gf->get_str("clip.projector_type").value_or(""));
    if (ptype != "qwen3a") return fail("unsupported audio projector '" + ptype + "' (supported: qwen3a, Qwen3-ASR)");
    d_ = static_cast<uint32_t>(gf->get_u64("clip.audio.embedding_length").value_or(0));
    ffn_ = static_cast<uint32_t>(gf->get_u64("clip.audio.feed_forward_length").value_or(0));
    heads_ = static_cast<uint32_t>(gf->get_u64("clip.audio.attention.head_count").value_or(0));
    const uint32_t n_layer = static_cast<uint32_t>(gf->get_u64("clip.audio.block_count").value_or(0));
    n_mel_ = static_cast<uint32_t>(gf->get_u64("clip.audio.num_mel_bins").value_or(128));
    eps_ = static_cast<float>(gf->get_f64("clip.audio.attention.layer_norm_epsilon").value_or(1e-5));
    if (!d_ || !ffn_ || !heads_ || !n_layer || d_ % heads_ || (d_ / heads_) % 16 || d_ % 32 || ffn_ % 32 || n_mel_ != 128)
        return fail("the audio projector has an unexpected shape");

    std::ifstream f(std::filesystem::path(mmproj_path), std::ios::binary);
    if (!f) return fail("cannot open the audio projector");
    std::string err;
    auto info = [&](const std::string& name, uint64_t expect) -> const GGUFTensorInfo* {
        const GGUFTensorInfo* t = gf->find_tensor(name);
        if (!t) { err = "missing tensor " + name; return nullptr; }
        uint64_t n = 1;
        for (uint32_t d = 0; d < t->ndims; ++d) n *= t->dims[d];
        if (n != expect) { err = "tensor " + name + " has an unexpected size"; return nullptr; }
        return t;
    };
    auto bytes = [&](const GGUFTensorInfo* t, size_t len, std::vector<uint8_t>& buf) {
        buf.resize(len);
        f.seekg(static_cast<std::streamoff>(t->file_offset));
        f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(len));
        if (!f) { err = "the audio projector file is truncated"; return false; }
        return true;
    };
    // Any supported type -> f32 values.
    auto values = [&](const std::string& name, uint64_t n, std::vector<float>& out) {
        const GGUFTensorInfo* t = info(name, n);
        if (!t) return false;
        std::vector<uint8_t> buf;
        out.resize(n);
        if (t->type == GGMLType::F32) {
            if (!bytes(t, n * 4, buf)) return false;
            std::memcpy(out.data(), buf.data(), n * 4);
        } else if (t->type == GGMLType::F16 || t->type == GGMLType::BF16) {
            if (!bytes(t, n * 2, buf)) return false;
            for (uint64_t i = 0; i < n; ++i) {
                uint16_t h; std::memcpy(&h, &buf[i * 2], 2);
                if (t->type == GGMLType::F16) out[i] = f16_to_f32(h);
                else { const uint32_t u = uint32_t(h) << 16; std::memcpy(&out[i], &u, 4); }
            }
        } else if (t->type == GGMLType::Q8_0 && n % 32 == 0) {
            if (!bytes(t, n / 32 * 34, buf)) return false;
            for (uint64_t b = 0; b < n / 32; ++b) {
                uint16_t h; std::memcpy(&h, &buf[b * 34], 2);
                const float d = f16_to_f32(h);
                for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * static_cast<int8_t>(buf[b * 34 + 2 + i]);
            }
        } else {
            err = "tensor " + name + " has an unsupported type";
            return false;
        }
        return true;
    };
    // Linear layer from one or more [in -> out_i] tensors stacked along the output (fused QKV).
    auto linear = [&](Linear& L, std::initializer_list<std::string> names, uint32_t in, uint32_t out_each, bool with_bias) {
        L.in = in;
        L.out = out_each * static_cast<uint32_t>(names.size());
        bool all_q8 = in % 32 == 0 && L.out % 8 == 0;
        for (const std::string& n : names) {
            const GGUFTensorInfo* t = info(n + ".weight", uint64_t(in) * out_each);
            if (!t) return false;
            all_q8 = all_q8 && t->type == GGMLType::Q8_0;
        }
        if (all_q8) {
            std::vector<uint8_t> raw, buf;
            for (const std::string& n : names) {
                if (!bytes(gf->find_tensor(n + ".weight"), uint64_t(in) * out_each / 32 * 34, buf)) return false;
                raw.insert(raw.end(), buf.begin(), buf.end());
            }
            L.q8.resize(rowpanel8_packed_bytes(GGMLType::Q8_0, in, L.out));
            pack_rowpanel8(raw.data(), L.q8.data(), in, L.out, GGMLType::Q8_0);
        } else {
            std::vector<uint16_t> h;
            std::vector<float> v;
            for (const std::string& n : names) {
                if (!values(n + ".weight", uint64_t(in) * out_each, v)) return false;
                for (float x : v) h.push_back(f32_to_f16(x));
            }
            L.f16 = panelize(h, L.out, in);
        }
        if (with_bias) {
            std::vector<float> v;
            for (const std::string& n : names) {
                if (!values(n + ".bias", out_each, v)) return false;
                L.bias.insert(L.bias.end(), v.begin(), v.end());
            }
        }
        return true;
    };

    const uint32_t C = conv_ch_, D = d_;
    std::vector<float> w;
    bool ok = values("a.conv2d.1.weight", 9ull * C, w);
    if (ok) { // [oc][kh][kw] -> [kh*3+kw][oc]
        c1_w_.assign(9ull * C, 0.0f);
        for (uint32_t oc = 0; oc < C; ++oc)
            for (uint32_t k = 0; k < 9; ++k) c1_w_[size_t(k) * C + oc] = w[size_t(oc) * 9 + k];
    }
    ok = ok && values("a.conv2d.1.bias", C, c1_b_);
    for (int li = 2; ok && li <= 3; ++li) { // [oc][ic][kh][kw] -> rows oc, columns (kh, kw, ic)
        ok = values("a.conv2d." + std::to_string(li) + ".weight", 9ull * C * C, w);
        if (!ok) break;
        std::vector<uint16_t> h(9ull * C * C);
        for (uint32_t oc = 0; oc < C; ++oc)
            for (uint32_t ic = 0; ic < C; ++ic)
                for (uint32_t k = 0; k < 9; ++k)
                    h[size_t(oc) * 9 * C + size_t(k) * C + ic] = f32_to_f16(w[(size_t(oc) * C + ic) * 9 + k]);
        (li == 2 ? c2_w_ : c3_w_) = panelize(h, C, 9ull * C);
        ok = values("a.conv2d." + std::to_string(li) + ".bias", C, li == 2 ? c2_b_ : c3_b_);
    }
    const uint32_t FH = 16; // mel bins after three halvings (128 -> 16)
    if (ok) { // conv_out: [d][oc*16 + oh] -> [d][oh*C + oc], so a token's input is its 16 rows of channels in order
        ok = values("a.conv_out.weight", uint64_t(FH) * C * D, w);
        if (ok) {
            std::vector<uint16_t> h(size_t(FH) * C * D);
            for (uint32_t d = 0; d < D; ++d)
                for (uint32_t oc = 0; oc < C; ++oc)
                    for (uint32_t oh = 0; oh < FH; ++oh)
                        h[size_t(d) * FH * C + size_t(oh) * C + oc] = f32_to_f16(w[size_t(d) * FH * C + size_t(oc) * FH + oh]);
            conv_out_.in = FH * C;
            conv_out_.out = D;
            conv_out_.f16 = panelize(h, D, size_t(FH) * C);
        }
    }
    const GGUFTensorInfo* pe = gf->find_tensor("a.position_embd.weight");
    if (ok && (!pe || pe->dims[0] != D || pe->dims[1] < 13)) { ok = false; err = "missing or odd a.position_embd.weight"; }
    if (ok) {
        std::vector<float> all;
        ok = values("a.position_embd.weight", uint64_t(D) * pe->dims[1], all);
        if (ok) pos_.assign(all.begin(), all.begin() + size_t(13) * D);
    }
    layers_.resize(n_layer);
    for (uint32_t i = 0; ok && i < n_layer; ++i) {
        Layer& L = layers_[i];
        const std::string p = "a.blk." + std::to_string(i) + ".";
        ok = linear(L.qkv, {p + "attn_q", p + "attn_k", p + "attn_v"}, D, D, true) &&
             linear(L.out, {p + "attn_out"}, D, D, true) && linear(L.up, {p + "ffn_up"}, D, ffn_, true) &&
             linear(L.down, {p + "ffn_down"}, ffn_, D, true) && values(p + "ln1.weight", D, L.ln1_w) &&
             values(p + "ln1.bias", D, L.ln1_b) && values(p + "ln2.weight", D, L.ln2_w) && values(p + "ln2.bias", D, L.ln2_b);
    }
    ok = ok && values("a.post_ln.weight", D, post_w_) && values("a.post_ln.bias", D, post_b_);
    if (ok) {
        const GGUFTensorInfo* m2 = gf->find_tensor("mm.a.mlp.2.weight");
        if (!m2 || m2->ndims != 2) { ok = false; err = "missing mm.a.mlp.2.weight"; }
        else out_dim_ = static_cast<uint32_t>(m2->dims[1]);
    }
    ok = ok && linear(mm1_, {"mm.a.mlp.1"}, D, D, true) && linear(mm2_, {"mm.a.mlp.2"}, D, out_dim_, true);
    if (!ok) { layers_.clear(); return fail(err.empty() ? "cannot load the audio projector" : err); }

    mel_filters_ = mel_filterbank(n_mel_, kFft, 16000);
    dft_.assign(size_t(2) * kBins * kFft, 0.0f);
    for (uint32_t k = 0; k < kBins; ++k)
        for (uint32_t j = 0; j < kFft; ++j) {
            const float win = static_cast<float>(0.5 * (1.0 - std::cos(2.0 * kPi * j / kFft)));
            const double th = 2.0 * kPi * double((uint64_t(j) * k) % kFft) / kFft;
            dft_[size_t(k) * kFft + j] = win * static_cast<float>(std::cos(th));
            dft_[size_t(k + kBins) * kFft + j] = win * static_cast<float>(std::sin(th));
        }
    n_layer_ = n_layer;
    path_ = mmproj_path;
    return {};
}

void AudioEncoder::linear(const Linear& L, const float* x, size_t M, float* y, ComputePool& pool, const JitKernels& jk) const {
    if (!L.q8.empty()) {
        Q8ActBatch act;
        prepare_q8_activations(x, M, L.in, act, &pool);
        matmul_q8_0_packed(jk, pool, L.q8.data(), act, y, L.in, L.out);
        if (!L.bias.empty()) add_bias_rows(pool, y, M, L.out, L.bias.data());
    } else {
        gemm(pool, x, M, L.in, L.f16.data(), L.bias.empty() ? nullptr : L.bias.data(), L.out, y);
    }
}

Result<AudioEmbedding> AudioEncoder::encode(const float* pcm, size_t n, ComputePool& pool, const JitKernels& jk) const {
    if (!loaded()) return fail("no audio encoder loaded");
    if (n < kHop) return fail("the recording is too short");
    AudioEmbedding out;
    out.hash = XXH3_64bits(pcm, n * sizeof(float));
    double t0 = now_ms();

    // Log-mel spectrogram (WhisperFeatureExtractor, truncation off): reflect-pad 200 samples on each side, one frame
    // per 160 samples, n / 160 frames kept, log10 clamped to 8 below the loudest value, then (x + 4) / 4.
    const size_t pad = kFft / 2;
    std::vector<float> padded(n + 2 * pad);
    for (size_t i = 0; i < pad; ++i) {
        padded[i] = (pad - i < n) ? pcm[pad - i] : 0.0f;
        const long long src = static_cast<long long>(n) - 2 - static_cast<long long>(i);
        padded[n + pad + i] = src >= 0 ? pcm[src] : 0.0f;
    }
    std::memcpy(padded.data() + pad, pcm, n * sizeof(float));
    const size_t T = n / kHop; // frames kept
    std::vector<float> frames(T * kFft), spec(T * 2 * kBins), power(T * kBins), mel(T * n_mel_);
    for (size_t t = 0; t < T; ++t) std::memcpy(&frames[t * kFft], &padded[t * kHop], kFft * sizeof(float));
    gemm(pool, frames.data(), T, kFft, dft_.data(), nullptr, 2 * kBins, spec.data());
    for (size_t t = 0; t < T; ++t)
        for (size_t k = 0; k < kBins; ++k) {
            const float re = spec[t * 2 * kBins + k], im = spec[t * 2 * kBins + kBins + k];
            power[t * kBins + k] = re * re + im * im;
        }
    gemm(pool, power.data(), T, kBins, mel_filters_.data(), nullptr, n_mel_, mel.data());
    float mx = -1e30f;
    for (float& v : mel) { v = std::log10((std::max)(v, 1e-10f)); mx = (std::max)(mx, v); }
    for (float& v : mel) v = ((std::max)(v, mx - 8.0f) + 4.0f) / 4.0f;
    out.mel_ms = now_ms() - t0;
    t0 = now_ms();

    // Convolutions, one 100-frame chunk at a time (an 8 s window holds 8 chunks; the last chunk is zero padded).
    const size_t C = conv_ch_, D = d_, FH = 16;
    std::vector<size_t> win_start, win_len; // in tokens
    std::vector<float> tok_in;              // [tokens][16 * C]
    std::vector<uint32_t> tok_pos;          // position inside its chunk (0..12)
    std::vector<float> img(size_t(n_mel_) * kChunk), c1(size_t(64) * 50 * C), col, c2, c3;
    size_t n_tok = 0;
    for (size_t w0 = 0; w0 < T; w0 += kWindowFrames) {
        const size_t wf = (std::min)(size_t(kWindowFrames), T - w0);
        const uint32_t wt = tokens_for_frames(wf);
        win_start.push_back(n_tok);
        win_len.push_back(wt);
        size_t kept = 0;
        for (size_t c0 = 0; c0 < wf; c0 += kChunk) {
            const size_t cf = (std::min)(size_t(kChunk), wf - c0);
            // [mel h][time w] input, zero past the end
            std::fill(img.begin(), img.end(), 0.0f);
            for (size_t t = 0; t < cf; ++t)
                for (size_t m = 0; m < n_mel_; ++m) img[m * kChunk + t] = mel[(w0 + c0 + t) * n_mel_ + m];
            // conv 1 (one input channel): 128 x 100 -> 64 x 50, channels last
            pool.parallel_for_dynamic(64 * 50, 16, [&](uint64_t p0, uint64_t p1, uint32_t) {
                for (uint64_t p = p0; p < p1; ++p) {
                    const size_t oh = p / 50, ow = p % 50;
                    float v[9];
                    for (size_t kh = 0; kh < 3; ++kh)
                        for (size_t kw = 0; kw < 3; ++kw) {
                            const long long h = static_cast<long long>(2 * oh + kh) - 1, w = static_cast<long long>(2 * ow + kw) - 1;
                            v[kh * 3 + kw] = (h < 0 || h >= 128 || w < 0 || w >= static_cast<long long>(kChunk)) ? 0.0f : img[size_t(h) * kChunk + size_t(w)];
                        }
                    float* o = &c1[p * C];
                    for (size_t oc = 0; oc < C; oc += 8) {
                        __m256 acc = _mm256_loadu_ps(&c1_b_[oc]);
                        for (size_t k = 0; k < 9; ++k) acc = _mm256_fmadd_ps(_mm256_set1_ps(v[k]), _mm256_loadu_ps(&c1_w_[k * C + oc]), acc);
                        _mm256_storeu_ps(o + oc, acc);
                    }
                }
            }, true);
            gelu_erf(pool, c1.data(), c1.size());
            size_t oh2, ow2, oh3, ow3;
            conv3x3_s2(pool, c1.data(), 64, 50, C, c2_w_.data(), c2_b_.data(), C, col, c2, oh2, ow2);
            conv3x3_s2(pool, c2.data(), oh2, ow2, C, c3_w_.data(), c3_b_.data(), C, col, c3, oh3, ow3);
            // token per output column; keep only the tokens this chunk's real frames produce
            const size_t keep = (std::min)(size_t(tokens_for_frames(cf)), ow3);
            tok_in.resize((n_tok + keep) * FH * C);
            for (size_t ow = 0; ow < keep; ++ow) {
                float* dst = &tok_in[(n_tok + ow) * FH * C];
                for (size_t oh = 0; oh < FH; ++oh) std::memcpy(dst + oh * C, &c3[(oh * ow3 + ow) * C], C * sizeof(float));
                tok_pos.push_back(static_cast<uint32_t>(ow));
            }
            n_tok += keep;
            kept += keep;
        }
        if (kept != wt) return fail("audio encoder: unexpected token count");
    }
    std::vector<float> x(n_tok * D);
    linear(conv_out_, tok_in.data(), n_tok, x.data(), pool, jk);
    for (size_t t = 0; t < n_tok; ++t)
        for (size_t d = 0; d < D; ++d) x[t * D + d] += pos_[size_t(tok_pos[t]) * D + d];
    out.conv_ms = now_ms() - t0;
    t0 = now_ms();

    // Transformer: linear layers over every token at once, attention inside each window.
    const size_t hd = D / heads_;
    std::vector<float> y(n_tok * D), qkv(n_tok * 3 * D), att(n_tok * D), ff(n_tok * ffn_);
    for (const Layer& L : layers_) {
        layer_norm(pool, x.data(), y.data(), n_tok, D, L.ln1_w.data(), L.ln1_b.data(), eps_);
        linear(L.qkv, y.data(), n_tok, qkv.data(), pool, jk);
        for (size_t w = 0; w < win_start.size(); ++w)
            attention(pool, qkv.data() + win_start[w] * 3 * D, att.data() + win_start[w] * D, win_len[w], heads_, hd);
        linear(L.out, att.data(), n_tok, y.data(), pool, jk);
        add_rows(pool, x.data(), y.data(), x.size());
        layer_norm(pool, x.data(), y.data(), n_tok, D, L.ln2_w.data(), L.ln2_b.data(), eps_);
        linear(L.up, y.data(), n_tok, ff.data(), pool, jk);
        gelu_erf(pool, ff.data(), ff.size());
        linear(L.down, ff.data(), n_tok, y.data(), pool, jk);
        add_rows(pool, x.data(), y.data(), x.size());
    }
    layer_norm(pool, x.data(), y.data(), n_tok, D, post_w_.data(), post_b_.data(), eps_);
    linear(mm1_, y.data(), n_tok, x.data(), pool, jk);
    gelu_erf(pool, x.data(), x.size());
    out.embd.resize(n_tok * out_dim_);
    linear(mm2_, x.data(), n_tok, out.embd.data(), pool, jk);
    out.n_tokens = static_cast<uint32_t>(n_tok);
    out.encode_ms = now_ms() - t0;
    return out;
}

} // namespace winfer

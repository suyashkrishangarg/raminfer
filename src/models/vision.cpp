#include "models/vision.hpp"

#include "core/gguf.hpp"
#include "core/thread_pool.hpp"
#include "models/encoder_ops.hpp"

#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <type_traits>

#include "xxhash.h"

#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_ONLY_TGA
#define STBI_NO_STDIO
#define STBI_MAX_DIMENSIONS 16384 // untrusted uploads: refuse absurd sizes before allocating
#define STB_IMAGE_IMPLEMENTATION
#if defined(_MSC_VER)
#pragma warning(push, 0)
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wall"
#pragma GCC diagnostic ignored "-Wextra"
#endif
#include "../../third_party/stb/stb_image.h"
#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace winfer {

namespace {

using namespace enc;

float bicubic(float x) {
    constexpr float a = -0.5f;
    x = std::fabs(x);
    if (x < 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return (((x - 5.0f) * x + 8.0f) * x - 4.0f) * a;
    return 0.0f;
}

struct Taps { std::vector<int> start, count; std::vector<float> w; size_t stride = 0; };

Taps make_taps(int in, int out) {
    Taps t;
    const double scale = double(in) / out, fs = (std::max)(scale, 1.0), support = 2.0 * fs;
    t.stride = static_cast<size_t>(std::ceil(support) * 2 + 1);
    t.start.resize(out); t.count.resize(out); t.w.assign(out * t.stride, 0.0f);
    for (int o = 0; o < out; ++o) {
        const double center = (o + 0.5) * scale;
        const int xmin = (std::max)(static_cast<int>(center - support + 0.5), 0);
        const int xmax = (std::min)(static_cast<int>(center + support + 0.5), in);
        double total = 0.0;
        const int n = (std::min)(xmax - xmin, static_cast<int>(t.stride));
        for (int x = 0; x < n; ++x) {
            const float w = bicubic(static_cast<float>((x + xmin - center + 0.5) / fs));
            t.w[o * t.stride + x] = w;
            total += w;
        }
        if (total != 0.0) for (int x = 0; x < n; ++x) t.w[o * t.stride + x] = static_cast<float>(t.w[o * t.stride + x] / total);
        t.start[o] = xmin; t.count[o] = n;
    }
    return t;
}

// RGB8 (w x h) -> RGB float (ow x oh), values 0..255 rounded like an 8-bit image.
std::vector<float> resize_rgb(const uint8_t* src, int w, int h, int ow, int oh) {
    std::vector<float> out(static_cast<size_t>(ow) * oh * 3);
    if (ow == w && oh == h) {
        for (size_t i = 0; i < out.size(); ++i) out[i] = src[i];
        return out;
    }
    const Taps tx = make_taps(w, ow), ty = make_taps(h, oh);
    std::vector<float> mid(static_cast<size_t>(ow) * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < ow; ++x)
            for (int c = 0; c < 3; ++c) {
                float s = 0.0f;
                for (int k = 0; k < tx.count[x]; ++k) s += tx.w[x * tx.stride + k] * src[(static_cast<size_t>(y) * w + tx.start[x] + k) * 3 + c];
                mid[(static_cast<size_t>(y) * ow + x) * 3 + c] = std::clamp(std::round(s), 0.0f, 255.0f);
            }
    for (int y = 0; y < oh; ++y)
        for (int x = 0; x < ow; ++x)
            for (int c = 0; c < 3; ++c) {
                float s = 0.0f;
                for (int k = 0; k < ty.count[y]; ++k) s += ty.w[y * ty.stride + k] * mid[(static_cast<size_t>(ty.start[y] + k) * ow + x) * 3 + c];
                out[(static_cast<size_t>(y) * ow + x) * 3 + c] = std::clamp(std::round(s), 0.0f, 255.0f);
            }
    return out;
}

} // namespace

VisionEncoder::VisionEncoder() = default;
VisionEncoder::~VisionEncoder() = default;

Result<void> VisionEncoder::load(const std::wstring& mmproj_path) {
    auto gf = GGUFFile::open(mmproj_path);
    if (!gf) return gf.error();
    const std::string ptype = gf->get_str("clip.projector_type").value_or("");
    if (ptype != "qwen3vl_merger")
        return fail("unsupported vision projector '" + ptype + "' (supported: qwen3vl_merger, the Qwen3.5 family)");
    hidden_ = static_cast<uint32_t>(gf->get_u64("clip.vision.embedding_length").value_or(0));
    ffn_ = static_cast<uint32_t>(gf->get_u64("clip.vision.feed_forward_length").value_or(0));
    heads_ = static_cast<uint32_t>(gf->get_u64("clip.vision.attention.head_count").value_or(0));
    patch_ = static_cast<uint32_t>(gf->get_u64("clip.vision.patch_size").value_or(16));
    merge_ = static_cast<uint32_t>(gf->get_u64("clip.vision.spatial_merge_size").value_or(2));
    out_dim_ = static_cast<uint32_t>(gf->get_u64("clip.vision.projection_dim").value_or(0));
    eps_ = static_cast<float>(gf->get_f64("clip.vision.attention.layer_norm_epsilon").value_or(1e-6));
    const uint32_t n_blocks = static_cast<uint32_t>(gf->get_u64("clip.vision.block_count").value_or(0));
    if (const GGUFValue* v = gf->find_kv("clip.vision.image_mean"); v && v->arr.size() == 3)
        for (int i = 0; i < 3; ++i) mean_[i] = static_cast<float>(v->arr[i].as_f64().value_or(0.5));
    if (const GGUFValue* v = gf->find_kv("clip.vision.image_std"); v && v->arr.size() == 3)
        for (int i = 0; i < 3; ++i) std_[i] = static_cast<float>(v->arr[i].as_f64().value_or(0.5));
    if (const GGUFValue* v = gf->find_kv("clip.vision.is_deepstack_layers"))
        for (const GGUFValue& x : v->arr)
            if (x.as_bool().value_or(false)) return fail("vision projectors with deepstack layers are not supported yet");
    if (!hidden_ || !ffn_ || !heads_ || !out_dim_ || !n_blocks || hidden_ % heads_ || (hidden_ / heads_) % 16 || merge_ != 2)
        return fail("vision projector has an unexpected shape");

    std::ifstream f(std::filesystem::path(mmproj_path), std::ios::binary);
    if (!f) return fail("cannot open the vision projector");
    std::string err;
    auto raw = [&](const std::string& name, uint64_t expect_elems, std::vector<float>* f32, std::vector<uint16_t>* f16) {
        const GGUFTensorInfo* t = gf->find_tensor(name);
        if (!t) { err = "missing tensor " + name; return false; }
        uint64_t n = 1;
        for (uint32_t d = 0; d < t->ndims; ++d) n *= t->dims[d];
        if (n != expect_elems) { err = "tensor " + name + " has an unexpected size"; return false; }
        const size_t esz = (t->type == GGMLType::F32) ? 4 : 2;
        if (t->type != GGMLType::F32 && t->type != GGMLType::F16 && t->type != GGMLType::BF16) {
            err = "tensor " + name + ": only F32 / F16 / BF16 vision projectors are supported"; return false;
        }
        std::vector<uint8_t> buf(n * esz);
        f.seekg(static_cast<std::streamoff>(t->file_offset));
        f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        if (!f) { err = "the vision projector file is truncated"; return false; }
        auto at = [&](uint64_t i) -> float {
            if (t->type == GGMLType::F32) { float v; std::memcpy(&v, &buf[i * 4], 4); return v; }
            uint16_t h; std::memcpy(&h, &buf[i * 2], 2);
            if (t->type == GGMLType::F16) return f16_to_f32(h);
            const uint32_t u = static_cast<uint32_t>(h) << 16; float v; std::memcpy(&v, &u, 4); return v;
        };
        if (f32) { f32->resize(n); for (uint64_t i = 0; i < n; ++i) (*f32)[i] = at(i); }
        if (f16) {
            f16->resize(n);
            if (t->type == GGMLType::F16) std::memcpy(f16->data(), buf.data(), n * 2);
            else for (uint64_t i = 0; i < n; ++i) (*f16)[i] = f32_to_f16(at(i));
        }
        return true;
    };
    const uint64_t H = hidden_, P = 3ull * patch_ * patch_;
    std::vector<float> pw0, pw1;
    bool ok = raw("v.patch_embd.weight", H * P, &pw0, nullptr) && raw("v.patch_embd.bias", H, &patch_b_, nullptr);
    if (ok && gf->find_tensor("v.patch_embd.weight.1")) { // second temporal frame: the image is fed twice, so add them
        ok = raw("v.patch_embd.weight.1", H * P, &pw1, nullptr);
        for (size_t i = 0; ok && i < pw0.size(); ++i) pw0[i] += pw1[i];
    }
    if (ok) { patch_w_.resize(pw0.size()); for (size_t i = 0; i < pw0.size(); ++i) patch_w_[i] = f32_to_f16(pw0[i]); }
    const GGUFTensorInfo* pe = gf->find_tensor("v.position_embd.weight");
    if (ok && (!pe || pe->dims[0] != H)) { ok = false; err = "missing or odd v.position_embd.weight"; }
    if (ok) {
        grid_ = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(pe->dims[1]))));
        ok = grid_ * grid_ == pe->dims[1] && raw("v.position_embd.weight", H * grid_ * grid_, &pos_embd_, nullptr);
        if (!ok && err.empty()) err = "the position embedding is not a square grid";
    }
    ok = ok && raw("v.post_ln.weight", H, &post_ln_w_, nullptr) && raw("v.post_ln.bias", H, &post_ln_b_, nullptr);
    const uint64_t MI = H * merge_ * merge_;
    ok = ok && raw("mm.0.weight", MI * MI, nullptr, &mm0_w_) && raw("mm.0.bias", MI, &mm0_b_, nullptr);
    ok = ok && raw("mm.2.weight", MI * out_dim_, nullptr, &mm2_w_) && raw("mm.2.bias", out_dim_, &mm2_b_, nullptr);
    blocks_.resize(n_blocks);
    for (uint32_t i = 0; ok && i < n_blocks; ++i) {
        Block& b = blocks_[i];
        const std::string p = "v.blk." + std::to_string(i) + ".";
        ok = raw(p + "attn_qkv.weight", H * 3 * H, nullptr, &b.qkv_w) && raw(p + "attn_qkv.bias", 3 * H, &b.qkv_b, nullptr) &&
             raw(p + "attn_out.weight", H * H, nullptr, &b.out_w) && raw(p + "attn_out.bias", H, &b.out_b, nullptr) &&
             raw(p + "ffn_up.weight", H * ffn_, nullptr, &b.up_w) && raw(p + "ffn_up.bias", ffn_, &b.up_b, nullptr) &&
             raw(p + "ffn_down.weight", ffn_ * H, nullptr, &b.down_w) && raw(p + "ffn_down.bias", H, &b.down_b, nullptr) &&
             raw(p + "ln1.weight", H, &b.ln1_w, nullptr) && raw(p + "ln1.bias", H, &b.ln1_b, nullptr) &&
             raw(p + "ln2.weight", H, &b.ln2_w, nullptr) && raw(p + "ln2.bias", H, &b.ln2_b, nullptr);
    }
    if (!ok) { blocks_.clear(); return fail("vision projector: " + err); }
    // Weights in the panel layout gemm() reads.
    patch_w_ = panelize(patch_w_, H, P);
    mm0_w_ = panelize(mm0_w_, MI, MI);
    mm2_w_ = panelize(mm2_w_, out_dim_, MI);
    for (Block& b : blocks_) {
        b.qkv_w = panelize(b.qkv_w, 3 * H, H);
        b.out_w = panelize(b.out_w, H, H);
        b.up_w = panelize(b.up_w, ffn_, H);
        b.down_w = panelize(b.down_w, H, ffn_);
    }
    path_ = mmproj_path;
    return {};
}

Result<VisionImage> VisionEncoder::encode_file(const uint8_t* data, size_t n, ComputePool& pool) const {
    if (n == 0 || n > (1u << 30)) return fail("empty or too large image");
    int w = 0, h = 0, ch = 0;
    uint8_t* px = stbi_load_from_memory(data, static_cast<int>(n), &w, &h, &ch, 3);
    if (!px) return fail(std::string("cannot read the image (") + (stbi_failure_reason() ? stbi_failure_reason() : "unknown format") +
                         "); PNG, JPEG, BMP, GIF and TGA are supported");
    auto r = encode_rgb(px, w, h, pool);
    stbi_image_free(px);
    if (r) r->hash = XXH3_64bits(data, n);
    return r;
}

Result<VisionImage> VisionEncoder::encode_rgb(const uint8_t* rgb, int w, int h, ComputePool& pool) const {
    if (!loaded()) return fail("no vision projector loaded");
    if (w < 1 || h < 1 || w > 16384 || h > 16384) return fail("image size out of range");
    const auto t0 = std::chrono::steady_clock::now();
    // Qwen's smart_resize: both sides a multiple of patch * merge, area within [min, max] pixels, shape kept.
    const double factor = static_cast<double>(patch_) * merge_;
    const double min_px = factor * factor * 4, max_px = (std::max)(static_cast<double>(max_pixels_), min_px);
    double hb = (std::max)(factor, std::round(h / factor) * factor), wb = (std::max)(factor, std::round(w / factor) * factor);
    if (hb * wb > max_px) {
        const double beta = std::sqrt(double(h) * w / max_px);
        hb = (std::max)(factor, std::floor(h / beta / factor) * factor);
        wb = (std::max)(factor, std::floor(w / beta / factor) * factor);
    } else if (hb * wb < min_px) {
        const double beta = std::sqrt(min_px / (double(h) * w));
        hb = std::ceil(h * beta / factor) * factor;
        wb = std::ceil(w * beta / factor) * factor;
    }
    const int oh = static_cast<int>(hb), ow = static_cast<int>(wb);
    const std::vector<float> img = resize_rgb(rgb, w, h, ow, oh);

    const size_t ph = static_cast<size_t>(oh) / patch_, pw = static_cast<size_t>(ow) / patch_, Np = ph * pw;
    const size_t H = hidden_, P = 3ull * patch_ * patch_, hd = H / heads_;
    // Patches in merge order (each 2x2 block contiguous), flattened as [channel][y][x] to match the conv weight.
    std::vector<uint32_t> py(Np), px(Np);
    {
        size_t i = 0;
        for (size_t by = 0; by < ph / 2; ++by)
            for (size_t bx = 0; bx < pw / 2; ++bx)
                for (size_t iy = 0; iy < 2; ++iy)
                    for (size_t ix = 0; ix < 2; ++ix, ++i) { py[i] = static_cast<uint32_t>(2 * by + iy); px[i] = static_cast<uint32_t>(2 * bx + ix); }
    }
    std::vector<float> patches(Np * P);
    for (size_t i = 0; i < Np; ++i)
        for (size_t c = 0; c < 3; ++c)
            for (size_t y = 0; y < patch_; ++y)
                for (size_t x = 0; x < patch_; ++x) {
                    const float v = img[((py[i] * patch_ + y) * static_cast<size_t>(ow) + px[i] * patch_ + x) * 3 + c];
                    patches[i * P + (c * patch_ + y) * patch_ + x] = (v / 255.0f - mean_[c]) / std_[c];
                }
    std::vector<float> X(Np * H), Y(Np * H), qkv(Np * 3 * H), att(Np * H), up(Np * ffn_);
    gemm(pool, patches.data(), Np, P, patch_w_.data(), patch_b_.data(), H, X.data());

    // Learned position embedding on a grid_ x grid_ lattice, bilinearly resampled to ph x pw (align-corners).
    {
        auto axis = [&](size_t n, size_t i, size_t& lo, size_t& hi, float& f) {
            const double v = (n > 1) ? double(i) * double(grid_ - 1) / double(n - 1) : 0.0;
            lo = static_cast<size_t>(v);
            hi = (std::min)(lo + 1, static_cast<size_t>(grid_ - 1));
            f = static_cast<float>(v - double(lo));
        };
        for (size_t i = 0; i < Np; ++i) {
            size_t y0, y1, x0, x1;
            float fy, fx;
            axis(ph, py[i], y0, y1, fy);
            axis(pw, px[i], x0, x1, fx);
            const float w00 = (1 - fy) * (1 - fx), w01 = (1 - fy) * fx, w10 = fy * (1 - fx), w11 = fy * fx;
            const float* e00 = &pos_embd_[(y0 * grid_ + x0) * H];
            const float* e01 = &pos_embd_[(y0 * grid_ + x1) * H];
            const float* e10 = &pos_embd_[(y1 * grid_ + x0) * H];
            const float* e11 = &pos_embd_[(y1 * grid_ + x1) * H];
            float* xr = &X[i * H];
            for (size_t d = 0; d < H; ++d) xr[d] += w00 * e00[d] + w01 * e01[d] + w10 * e10[d] + w11 * e11[d];
        }
    }
    // 2D rotary embedding: the first quarter of each head's pairs rotates by the patch row, the next by its column.
    const size_t half = hd / 2, quarter = hd / 4;
    std::vector<float> rc(Np * half), rs(Np * half);
    for (size_t i = 0; i < Np; ++i)
        for (size_t j = 0; j < half; ++j) {
            const size_t f = j % quarter;
            const double inv = std::pow(10000.0, -2.0 * double(f) / double(half));
            const double ang = double(j < quarter ? py[i] : px[i]) * inv;
            rc[i * half + j] = static_cast<float>(std::cos(ang));
            rs[i * half + j] = static_cast<float>(std::sin(ang));
        }

    static const bool prof = std::getenv("RI_VISION_PROF") != nullptr;
    double pt[8] = {};
    auto tp = std::chrono::steady_clock::now();
    auto lap = [&](int k) {
        if (!prof) return;
        const auto n = std::chrono::steady_clock::now();
        pt[k] += std::chrono::duration<double, std::milli>(n - tp).count();
        tp = n;
    };
    lap(7);
    for (const Block& b : blocks_) {
        layer_norm(pool, X.data(), Y.data(), Np, H, b.ln1_w.data(), b.ln1_b.data(), eps_);
        lap(0);
        gemm(pool, Y.data(), Np, H, b.qkv_w.data(), b.qkv_b.data(), 3 * H, qkv.data());
        lap(1);
        pool.parallel_for_dynamic(Np, 64, [&](uint64_t rb, uint64_t re, uint32_t) {
            for (uint64_t i = rb; i < re; ++i)
                for (size_t part = 0; part < 2; ++part) // q, k
                    for (size_t hh = 0; hh < heads_; ++hh) {
                        float* v = &qkv[i * 3 * H + part * H + hh * hd];
                        const float* c = &rc[i * half];
                        const float* s = &rs[i * half];
                        for (size_t j = 0; j < half; ++j) {
                            const float x0 = v[j], x1 = v[j + half];
                            v[j] = x0 * c[j] - x1 * s[j];
                            v[j + half] = x0 * s[j] + x1 * c[j];
                        }
                    }
        }, true);
        lap(2);
        attention(pool, qkv.data(), att.data(), Np, heads_, hd);
        lap(3);
        gemm(pool, att.data(), Np, H, b.out_w.data(), b.out_b.data(), H, Y.data());
        lap(1);
        add_inplace(pool, X.data(), Y.data(), Np * H);
        layer_norm(pool, X.data(), Y.data(), Np, H, b.ln2_w.data(), b.ln2_b.data(), eps_);
        lap(0);
        gemm(pool, Y.data(), Np, H, b.up_w.data(), b.up_b.data(), ffn_, up.data());
        lap(4);
        gelu_tanh(pool, up.data(), up.size());
        lap(5);
        gemm(pool, up.data(), Np, ffn_, b.down_w.data(), b.down_b.data(), H, Y.data());
        lap(4);
        add_inplace(pool, X.data(), Y.data(), Np * H);
        lap(0);
    }
    if (prof)
        std::fprintf(stderr, "[vision] %zu patches: prep %.0f  norm/add %.0f  qkv+out %.0f  rope %.0f  attn %.0f  ffn %.0f  gelu %.0f ms\n",
                     Np, pt[7], pt[0], pt[1], pt[2], pt[3], pt[4], pt[5]);
    layer_norm(pool, X.data(), Y.data(), Np, H, post_ln_w_.data(), post_ln_b_.data(), eps_);
    // Merger: each 2x2 block (4 consecutive patches) -> one embedding.
    const size_t Nm = Np / 4, MI = 4 * H;
    std::vector<float> mid(Nm * MI);
    gemm(pool, Y.data(), Nm, MI, mm0_w_.data(), mm0_b_.data(), MI, mid.data());
    gelu_erf(pool, mid.data(), mid.size());
    VisionImage out;
    out.embd.resize(Nm * out_dim_);
    gemm(pool, mid.data(), Nm, MI, mm2_w_.data(), mm2_b_.data(), out_dim_, out.embd.data());
    out.gw = static_cast<uint32_t>(pw / 2);
    out.gh = static_cast<uint32_t>(ph / 2);
    out.hash = XXH3_64bits(rgb, static_cast<size_t>(w) * h * 3) ^ (static_cast<uint64_t>(w) << 32 | static_cast<uint32_t>(h));
    out.encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

} // namespace winfer

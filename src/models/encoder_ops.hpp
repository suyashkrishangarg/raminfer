#pragma once
// Dense-encoder building blocks shared by the vision and audio encoders: an AVX2 GEMM over F16 weight panels or
// FP32 weights, LayerNorm, GELU and bidirectional attention. All of them split work over a ComputePool.
#include "core/thread_pool.hpp"

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace winfer::enc {

inline uint16_t f32_to_f16(float f) {
    return static_cast<uint16_t>(_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT), 0));
}
inline float f16_to_f32(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }

constexpr size_t kPanel = 16; // output columns per weight panel

// [N][K] row-major F16 -> panels [ceil(N/16)][K][16] (zero padded), the layout gemm() reads F16 weights in.
inline std::vector<uint16_t> panelize(const std::vector<uint16_t>& w, size_t N, size_t K) {
    const size_t nbn = (N + kPanel - 1) / kPanel;
    std::vector<uint16_t> out(nbn * K * kPanel, 0);
    for (size_t n = 0; n < N; ++n)
        for (size_t k = 0; k < K; ++k) out[((n / kPanel) * K + k) * kPanel + n % kPanel] = w[n * K + k];
    return out;
}

inline __m256 ld8(const float* p) { return _mm256_loadu_ps(p); }
inline __m256 ld8(const uint16_t* p) { return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))); }

// C[M x N] = A[M x K] * W^T + bias. F16 weights come as panels (see panelize); FP32 weights are row-major [N][K]
// and each 16-column tile is transposed to [K][16] here. Work items are 16 columns x 64 rows.
template <class WT, bool kPanels = std::is_same_v<WT, uint16_t>>
inline void gemm(ComputePool& pool, const float* A, size_t M, size_t K, const WT* W, const float* bias, size_t N, float* C) {
    constexpr size_t NB = kPanel, MB = 64;
    const size_t nbn = (N + NB - 1) / NB, nbm = (M + MB - 1) / MB;
    pool.parallel_for_dynamic(nbn * nbm, 1, [&](uint64_t b, uint64_t e, uint32_t) {
        std::vector<float> wt(kPanels ? 0 : K * NB + 8);
        alignas(32) float bt[NB];
        alignas(32) float tmp[4 * NB];
        size_t packed = SIZE_MAX;
        for (uint64_t it = b; it < e; ++it) {
            const size_t bn = static_cast<size_t>(it / nbm), bm = static_cast<size_t>(it % nbm);
            const size_t n0 = bn * NB, nn = (std::min)(NB, N - n0);
            const WT* wbase;
            if constexpr (kPanels) {
                wbase = W + bn * K * NB;
            } else {
                if (packed != bn) {
                    std::fill(wt.begin(), wt.end(), 0.0f);
                    for (size_t j = 0; j < nn; ++j) {
                        const float* src = W + (n0 + j) * K;
                        for (size_t k = 0; k < K; ++k) wt[k * NB + j] = src[k];
                    }
                    packed = bn;
                }
                wbase = wt.data();
            }
            for (size_t j = 0; j < NB; ++j) bt[j] = (bias && j < nn) ? bias[n0 + j] : 0.0f;
            const size_t m0 = bm * MB, m1 = (std::min)(M, m0 + MB);
            const __m256 b0 = _mm256_load_ps(bt), b1 = _mm256_load_ps(bt + 8);
            size_t m = m0;
            for (; m + 4 <= m1; m += 4) {
                const float* a0 = A + m * K;
                const float* a1 = a0 + K;
                const float* a2 = a1 + K;
                const float* a3 = a2 + K;
                __m256 c00 = b0, c01 = b1, c10 = b0, c11 = b1, c20 = b0, c21 = b1, c30 = b0, c31 = b1;
                const WT* wp = wbase;
                for (size_t k = 0; k < K; ++k, wp += NB) {
                    const __m256 w0 = ld8(wp), w1 = ld8(wp + 8);
                    __m256 x = _mm256_broadcast_ss(a0 + k);
                    c00 = _mm256_fmadd_ps(x, w0, c00); c01 = _mm256_fmadd_ps(x, w1, c01);
                    x = _mm256_broadcast_ss(a1 + k);
                    c10 = _mm256_fmadd_ps(x, w0, c10); c11 = _mm256_fmadd_ps(x, w1, c11);
                    x = _mm256_broadcast_ss(a2 + k);
                    c20 = _mm256_fmadd_ps(x, w0, c20); c21 = _mm256_fmadd_ps(x, w1, c21);
                    x = _mm256_broadcast_ss(a3 + k);
                    c30 = _mm256_fmadd_ps(x, w0, c30); c31 = _mm256_fmadd_ps(x, w1, c31);
                }
                if (nn == NB) {
                    float* c = C + m * N + n0;
                    _mm256_storeu_ps(c, c00); _mm256_storeu_ps(c + 8, c01); c += N;
                    _mm256_storeu_ps(c, c10); _mm256_storeu_ps(c + 8, c11); c += N;
                    _mm256_storeu_ps(c, c20); _mm256_storeu_ps(c + 8, c21); c += N;
                    _mm256_storeu_ps(c, c30); _mm256_storeu_ps(c + 8, c31);
                } else {
                    _mm256_store_ps(tmp, c00); _mm256_store_ps(tmp + 8, c01);
                    _mm256_store_ps(tmp + 16, c10); _mm256_store_ps(tmp + 24, c11);
                    _mm256_store_ps(tmp + 32, c20); _mm256_store_ps(tmp + 40, c21);
                    _mm256_store_ps(tmp + 48, c30); _mm256_store_ps(tmp + 56, c31);
                    for (size_t r = 0; r < 4; ++r) std::memcpy(C + (m + r) * N + n0, tmp + r * NB, nn * sizeof(float));
                }
            }
            for (; m < m1; ++m) {
                const float* a0 = A + m * K;
                __m256 c00 = b0, c01 = b1;
                const WT* wp = wbase;
                for (size_t k = 0; k < K; ++k, wp += NB) {
                    const __m256 x = _mm256_broadcast_ss(a0 + k);
                    c00 = _mm256_fmadd_ps(x, ld8(wp), c00);
                    c01 = _mm256_fmadd_ps(x, ld8(wp + 8), c01);
                }
                _mm256_store_ps(tmp, c00); _mm256_store_ps(tmp + 8, c01);
                std::memcpy(C + m * N + n0, tmp, nn * sizeof(float));
            }
        }
    }, true);
}

inline void layer_norm(ComputePool& pool, const float* x, float* y, size_t M, size_t D, const float* w, const float* b, float eps) {
    pool.parallel_for_dynamic(M, 16, [&](uint64_t rb, uint64_t re, uint32_t) {
        for (uint64_t r = rb; r < re; ++r) {
            const float* xr = x + r * D;
            float* yr = y + r * D;
            double s = 0.0, s2 = 0.0;
            for (size_t i = 0; i < D; ++i) { s += xr[i]; s2 += double(xr[i]) * xr[i]; }
            const double mean = s / double(D);
            const double var = (std::max)(0.0, s2 / double(D) - mean * mean);
            const float inv = static_cast<float>(1.0 / std::sqrt(var + eps));
            const float mf = static_cast<float>(mean);
            for (size_t i = 0; i < D; ++i) yr[i] = (xr[i] - mf) * inv * w[i] + b[i];
        }
    }, true);
}

// Cephes-style AVX2 exp(x) (~1 ulp); x below -88 gives 0.
inline __m256 vexp8(__m256 x) {
    const __m256 zero_mask = _mm256_cmp_ps(x, _mm256_set1_ps(-88.0f), _CMP_LT_OQ);
    const __m256 cx = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3365447504044f)), _mm256_set1_ps(88.3762626647949f));
    const __m256 fx = _mm256_round_ps(_mm256_fmadd_ps(cx, _mm256_set1_ps(1.44269504088896341f), _mm256_set1_ps(0.5f)),
                                      _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    __m256 z = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), cx);
    z = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), z);
    const __m256 z2 = _mm256_mul_ps(z, z);
    __m256 y = _mm256_fmadd_ps(_mm256_set1_ps(1.9875691500e-4f), z, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_add_ps(_mm256_fmadd_ps(y, z2, z), _mm256_set1_ps(1.0f));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(0x7f)), 23);
    return _mm256_andnot_ps(zero_mask, _mm256_mul_ps(y, _mm256_castsi256_ps(e)));
}

// GELU (tanh form): 0.5 v (1 + tanh(u)) = v / (1 + exp(-2u)), u = 0.79788456 (v + 0.044715 v^3).
inline void gelu_tanh(ComputePool& pool, float* x, size_t n) {
    pool.parallel_for_dynamic((n + 4095) / 4096, 1, [&](uint64_t b, uint64_t e, uint32_t) {
        const size_t i0 = static_cast<size_t>(b) * 4096, i1 = (std::min)(n, static_cast<size_t>(e) * 4096);
        size_t i = i0;
        const __m256 c0 = _mm256_set1_ps(-2.0f * 0.7978845608f), c1 = _mm256_set1_ps(0.044715f), one = _mm256_set1_ps(1.0f);
        for (; i + 8 <= i1; i += 8) {
            const __m256 v = _mm256_loadu_ps(x + i);
            const __m256 u = _mm256_mul_ps(c0, _mm256_fmadd_ps(_mm256_mul_ps(c1, v), _mm256_mul_ps(v, v), v));
            _mm256_storeu_ps(x + i, _mm256_div_ps(v, _mm256_add_ps(one, vexp8(u))));
        }
        for (; i < i1; ++i) {
            const float v = x[i];
            x[i] = 0.5f * v * (1.0f + std::tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
        }
    }, true);
}

inline void add_inplace(ComputePool& pool, float* x, const float* y, size_t n) {
    pool.parallel_for_dynamic((n + 8191) / 8192, 1, [&](uint64_t b, uint64_t e, uint32_t) {
        const size_t i1 = (std::min)(n, static_cast<size_t>(e) * 8192);
        for (size_t i = static_cast<size_t>(b) * 8192; i < i1; ++i) x[i] += y[i];
    }, true);
}

// erf(x) to ~1.5e-7 (Abramowitz-Stegun 7.1.26 with the exact exp), eight lanes at a time.
inline __m256 verf8(__m256 x) {
    const __m256 sign = _mm256_and_ps(x, _mm256_set1_ps(-0.0f));
    const __m256 ax = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
    const __m256 t = _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_fmadd_ps(_mm256_set1_ps(0.3275911f), ax, _mm256_set1_ps(1.0f)));
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(1.061405429f), t, _mm256_set1_ps(-1.453152027f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.421413741f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.284496736f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.254829592f));
    p = _mm256_mul_ps(p, t);
    const __m256 e = vexp8(_mm256_sub_ps(_mm256_setzero_ps(), _mm256_mul_ps(ax, ax)));
    const __m256 y = _mm256_fnmadd_ps(p, e, _mm256_set1_ps(1.0f));
    return _mm256_or_ps(y, sign);
}

// GELU (erf form): 0.5 v (1 + erf(v / sqrt 2)).
inline void gelu_erf(ComputePool& pool, float* x, size_t n) {
    pool.parallel_for_dynamic((n + 4095) / 4096, 1, [&](uint64_t b, uint64_t e, uint32_t) {
        const size_t i0 = static_cast<size_t>(b) * 4096, i1 = (std::min)(n, static_cast<size_t>(e) * 4096);
        size_t i = i0;
        const __m256 half = _mm256_set1_ps(0.5f), one = _mm256_set1_ps(1.0f), r2 = _mm256_set1_ps(0.70710678118654752f);
        for (; i + 8 <= i1; i += 8) {
            const __m256 v = _mm256_loadu_ps(x + i);
            _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_mul_ps(half, v), _mm256_add_ps(one, verf8(_mm256_mul_ps(v, r2)))));
        }
        for (; i < i1; ++i) x[i] = 0.5f * x[i] * (1.0f + std::erf(x[i] * 0.70710678f));
    }, true);
}

// Bidirectional attention over all patches of one image. qkv rows: [q | k | v], each heads x hd.
// Per head: S = Q K^T and O = P V as GEMMs (the same kernel as the linear layers), softmax in between.
inline void attention(ComputePool& pool, const float* qkv, float* out, size_t Np, size_t H, size_t hd) {
    const size_t hid = H * hd;
    // K and V^T are written straight into gemm's panel layout ([N/16][K][16], zero padded).
    const size_t npan = (Np + kPanel - 1) / kPanel;
    std::vector<float> Q(Np * hd), K(npan * kPanel * hd, 0.0f), Vt(hd * Np), S(Np * Np), O(Np * hd);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (size_t h = 0; h < H; ++h) {
        for (size_t i = 0; i < Np; ++i) {
            const float* r = qkv + i * 3 * hid + h * hd;
            std::memcpy(&Q[i * hd], r, hd * sizeof(float));
            float* kp = &K[(i / kPanel) * hd * kPanel + i % kPanel];
            for (size_t d = 0; d < hd; ++d) kp[d * kPanel] = r[hid + d];
            float* vp = &Vt[i * kPanel]; // hd is a multiple of 16: panel d/16 holds rows i of 16 values
            for (size_t d = 0; d < hd; ++d) vp[(d / kPanel) * Np * kPanel + d % kPanel] = r[2 * hid + d];
        }
        gemm<float, true>(pool, Q.data(), Np, hd, K.data(), nullptr, Np, S.data());
        pool.parallel_for_dynamic(Np, 8, [&](uint64_t rb, uint64_t re, uint32_t) {
            const __m256 vs = _mm256_set1_ps(scale);
            for (uint64_t r = rb; r < re; ++r) {
                float* sr = &S[r * Np];
                float mx = -INFINITY;
                for (size_t j = 0; j < Np; ++j) mx = (std::max)(mx, sr[j]);
                const __m256 vm = _mm256_set1_ps(mx * scale);
                __m256 acc = _mm256_setzero_ps();
                size_t j = 0;
                for (; j + 8 <= Np; j += 8) {
                    const __m256 e = vexp8(_mm256_fmsub_ps(_mm256_loadu_ps(sr + j), vs, vm));
                    _mm256_storeu_ps(sr + j, e);
                    acc = _mm256_add_ps(acc, e);
                }
                alignas(32) float t[8];
                _mm256_store_ps(t, acc);
                double sum = double(t[0]) + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
                for (; j < Np; ++j) { sr[j] = std::exp(sr[j] * scale - mx * scale); sum += sr[j]; }
                const float inv = static_cast<float>(1.0 / sum);
                for (j = 0; j < Np; ++j) sr[j] *= inv;
            }
        }, true);
        gemm<float, true>(pool, S.data(), Np, Np, Vt.data(), nullptr, hd, O.data());
        for (size_t i = 0; i < Np; ++i) std::memcpy(out + i * hid + h * hd, &O[i * hd], hd * sizeof(float));
    }
}

} // namespace winfer::enc

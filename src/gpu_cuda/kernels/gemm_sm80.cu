// Ampere/Ada/Hopper/Blackwell (compute_80+) prompt GEMM for Q8_0 weights in the P_ROWPANEL8 layout (no second copy of the
// weights): Y[M x N] = X[M x K] W^T, 64 tokens x 64 rows per 128-thread block, asynchronous double-buffered loads.
//
// q8_quant_act quantizes the activations once per GEMM (the older q8p8_gemm_tc did it again for every 64 output rows).
// Results are bit-identical to q8p8_gemm_tc: exact int32 block sums, scaled and accumulated in K order.
//
// The int32 -> float conversion through a 1.5 * 2^23 accumulator bias follows Basalt's prefill GEMM (MIT, see
// THIRD_PARTY_NOTICES.md).

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define MMA_BIAS 0x4B400000 // 1.5 * 2^23 as float bits: a sum |c| < 2^22 added to it lands in the mantissa

__device__ __forceinline__ float h2f(u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ u32 smem_addr(const void* p) {
    u64 s;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(s) : "l"(p));
    return static_cast<u32>(s);
}
__device__ __forceinline__ void cp16s(u32 dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int LEFT>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(LEFT) : "memory"); }

__device__ __forceinline__ void ldsm2(u32& r0, u32& r1, u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ldsm4(u32& r0, u32& r1, u32& r2, u32& r3, u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

// X [M][K] f32 -> codes [M][K] s8 + per 32-value block D [K / 32][M rounded up to 2] = {scale, sum bias}. The weights are
// stored as code + 128 and multiplied as u8, so a block sum is too large by 128 * sum(q); the second float removes that
// together with the accumulator bias (exact: every value is an integer below 2^24).
// One thread per 8 values, one warp per token and 256 values. grid = (ceil(K / 256), M).
extern "C" __global__ void __launch_bounds__(32)
q8_quant_act(const float* __restrict__ X, signed char* __restrict__ Q, float2* __restrict__ D, u32 M, u32 K) {
    const u32 lane = threadIdx.x, k0 = blockIdx.x * 256u + lane * 8u, m = blockIdx.y;
    const u32 mp = (M + 1u) & ~1u;
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f), b = a;
    if (k0 < K) {
        const float4* xp = reinterpret_cast<const float4*>(X + (u64)m * K + k0);
        a = xp[0];
        b = xp[1];
    }
    float lm = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
    lm = fmaxf(lm, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
    lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 1u));
    lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 2u));
    float inv = 0.0f;
    if (lm > 0.0f) asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(lm));
    const float s = 127.0f * inv;
    int sum = 0;
    auto q1 = [&](float v) -> u32 {
        int q = __float2int_rn(v * s);
        q = q > 127 ? 127 : q < -127 ? -127 : q;
        sum += q;
        return static_cast<u32>(q) & 0xffu;
    };
    auto q4 = [&](float4 v) -> u32 {
        const u32 w0 = q1(v.x), w1 = q1(v.y), w2 = q1(v.z), w3 = q1(v.w);
        return w0 | (w1 << 8) | (w2 << 16) | (w3 << 24);
    };
    const u32 lo = q4(a), hi = q4(b);
    sum += __shfl_xor_sync(0xffffffffu, sum, 1u);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2u);
    if (k0 >= K) return;
    *reinterpret_cast<uint2*>(Q + (u64)m * K + k0) = make_uint2(lo, hi);
    if ((lane & 3u) == 0u)
        D[(u64)(k0 >> 5) * mp + m] = make_float2(lm * (1.0f / 127.0f), 12582912.0f + 128.0f * static_cast<float>(sum));
}

#define BM 64u  // tokens per block
#define BP 8u   // panels (8 rows each) per block
#define SKB 4u  // 32-value K blocks per pipeline stage
#define STAGES 2u

extern "C" __global__ void __launch_bounds__(128)
q8p8_gemm_async(const signed char* __restrict__ Q, const float2* __restrict__ D, const u8* __restrict__ W,
                float* __restrict__ Y, u32 M, u32 N, u32 K) {
    // Both operands keep 32-byte rows split in two 16-byte halves; the halves of rows 4..7 (mod 8) are swapped so operand
    // loads never hit the same shared memory bank twice.
    __shared__ __align__(16) u32 Xs[STAGES][SKB][BM][8];
    __shared__ __align__(16) u32 Ws[STAGES][SKB][BP][68]; // 8 FP16 row scales, then 8 rows x 32 codes: as in VRAM
    __shared__ __align__(16) float2 Ds[STAGES][SKB][BM];

    const u32 tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u;
    // x = tokens: blocks that share weights run together, so the weights are read from VRAM once and then hit L2.
    const u32 m0 = blockIdx.x * BM, p0 = blockIdx.y * BP, n_panels = N >> 3, n_kb = K >> 5;
    if (m0 >= M || p0 >= n_panels) return;
    const u32 mp = (M + 1u) & ~1u, mc = (mp - m0 < BM) ? (mp - m0) : BM;
    const u32 pc = (n_panels - p0 < BP) ? (n_panels - p0) : BP;
    const u32 n_stage = (n_kb + SKB - 1u) / SKB;

    // Every thread copies the same chunks of each stage, so sources and destinations are worked out once.
    // Activations: 4 copies of 16 rows apart; a thread's chunk = (row, K block, half).
    const u32 xh = tid & 1u, xk = (tid >> 1) & 3u, xr = tid >> 3;
    const signed char* xsrc = Q + (u64)(m0 + xr) * K + xk * 32u + xh * 16u;
    const u64 xstep = (u64)16u * K;
    const u32 xdst = smem_addr(&Xs[0][xk][xr][(xh ^ ((xr >> 2) & 1u)) * 4u]);
    // Weight codes: 4 copies, one per K block; a thread's chunk = (panel, row, half).
    const u32 wh = tid & 1u, wrow = (tid >> 1) & 7u, wp = tid >> 4;
    const u8* wsrc = W + (u64)(p0 + wp) * n_kb * 272u + 16u + wrow * 32u + wh * 16u;
    const u32 wdst = smem_addr(&Ws[0][0][wp][4u + wrow * 8u + (wh ^ ((wrow >> 2) & 1u)) * 4u]);
    // Scales: 2 copies for the tokens (32 pairs x 4 K blocks), and one per (panel, K block) by warp 0.
    const u32 dk = wid, dg = lane * 2u;
    const float2* dsrc = D + (u64)dk * mp + m0 + dg;
    const u32 ddst = smem_addr(&Ds[0][dk][dg]);
    const u32 sk = tid & 3u, sp = tid >> 2;
    const u8* ssrc = W + ((u64)(p0 + sp) * n_kb + sk) * 272u;
    const u32 sdst = smem_addr(&Ws[0][sk][sp % BP][0]);

    auto fetch = [&](u32 st) {
        if (st < n_stage) {
            const u32 sl = st & 1u, left = n_kb - st * SKB;
            const u32 xd = xdst + sl * sizeof(Xs[0]), wd = wdst + sl * sizeof(Ws[0]);
            if (xk < left) {
                const signed char* q = xsrc + st * 128u;
#pragma unroll
                for (u32 i = 0; i < 4u; ++i) {
                    if (m0 + xr + i * 16u < M) cp16s(xd + i * 512u, q);
                    q += xstep;
                }
            }
            if (wp < pc) {
                const u8* w = wsrc + (u64)st * (272u * SKB);
#pragma unroll
                for (u32 i = 0; i < SKB; ++i)
                    if (i < left) cp16s(wd + i * static_cast<u32>(sizeof(Ws[0][0])), w + i * 272u);
            }
            if (dk < left && dg < mc) cp16s(ddst + sl * sizeof(Ds[0]), dsrc + (u64)(st * SKB) * mp);
            if (tid < 32u && sk < left && sp < pc) cp16s(sdst + sl * sizeof(Ws[0]), ssrc + (u64)st * (272u * SKB));
        }
        cp_commit();
    };

    // Warp = 32 tokens x 4 panels. Lane = token rows g, g + 8 (mod 16) and output columns c, c + 1 (mod 8).
    const u32 tw = (wid >> 1) * 32u, pw = (wid & 1u) * 4u;
    const u32 g = lane >> 2, c4 = lane & 3u;
    const bool active = tw < mc && pw < pc;
    // ldmatrix: every lane names one 16-byte row of an 8 x 8 (x 2 bytes) matrix.
    const u32 lr = lane & 7u, lm = lane >> 3, sw = lr >> 2;
    const u32 a_off = smem_addr(&Xs[0][0][tw + lr + (lm & 1u) * 8u][((lm >> 1) ^ sw) * 4u]);
    const u32 b_off = smem_addr(&Ws[0][0][pw][4u + lr * 8u + ((lm & 1u) ^ sw) * 4u]);

    float acc[2][4][4];
#pragma unroll
    for (u32 i = 0; i < 2; ++i)
#pragma unroll
        for (u32 j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    fetch(0u);
    for (u32 st = 0; st < n_stage; ++st) {
        fetch(st + 1u);
        cp_wait<1>();
        __syncthreads();
        const u32 sl = st & 1u;
        if (active) {
            const u32 nks = (n_kb - st * SKB < SKB) ? (n_kb - st * SKB) : SKB;
#pragma unroll
            for (u32 ks = 0; ks < SKB; ++ks) {
                if (ks >= nks) break;
                const u32 ao = a_off + (sl * SKB + ks) * static_cast<u32>(sizeof(Xs[0][0]));
                const u32 bo = b_off + (sl * SKB + ks) * static_cast<u32>(sizeof(Ws[0][0]));
                u32 a[2][4], b[4][2];
                float2 da[2][2], db[4];
#pragma unroll
                for (u32 i = 0; i < 2; ++i) {
                    ldsm4(a[i][0], a[i][1], a[i][2], a[i][3], ao + i * 512u);
                    da[i][0] = Ds[sl][ks][tw + i * 16u + g];
                    da[i][1] = Ds[sl][ks][tw + i * 16u + g + 8u];
                }
#pragma unroll
                for (u32 j = 0; j < 4; ++j) {
                    ldsm2(b[j][0], b[j][1], bo + j * 272u);
                    const u32 sc = Ws[sl][ks][pw + j][c4];
                    db[j] = make_float2(h2f(static_cast<u16>(sc)), h2f(static_cast<u16>(sc >> 16)));
                }
#pragma unroll
                for (u32 i = 0; i < 2; ++i) {
#pragma unroll
                    for (u32 j = 0; j < 4; ++j) {
                        int s0, s1, s2, s3;
                        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                            "{%10,%10,%10,%10};"
                            : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3)
                            : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]), "r"(b[j][0]), "r"(b[j][1]), "r"(MMA_BIAS));
                        acc[i][j][0] = fmaf(__int_as_float(s0) - da[i][0].y, da[i][0].x * db[j].x, acc[i][j][0]);
                        acc[i][j][1] = fmaf(__int_as_float(s1) - da[i][0].y, da[i][0].x * db[j].y, acc[i][j][1]);
                        acc[i][j][2] = fmaf(__int_as_float(s2) - da[i][1].y, da[i][1].x * db[j].x, acc[i][j][2]);
                        acc[i][j][3] = fmaf(__int_as_float(s3) - da[i][1].y, da[i][1].x * db[j].y, acc[i][j][3]);
                    }
                }
            }
        }
        __syncthreads(); // the next fetch overwrites this stage
    }

    if (!active) return;
#pragma unroll
    for (u32 i = 0; i < 2; ++i) {
        const u32 t = m0 + tw + i * 16u + g;
#pragma unroll
        for (u32 j = 0; j < 4; ++j) {
            if (pw + j >= pc) continue;
            const u32 n = (p0 + pw + j) * 8u + c4 * 2u;
            if (t < M) *reinterpret_cast<float2*>(Y + (u64)t * N + n) = make_float2(acc[i][j][0], acc[i][j][1]);
            if (t + 8u < M) *reinterpret_cast<float2*>(Y + (u64)(t + 8u) * N + n) = make_float2(acc[i][j][2], acc[i][j][3]);
        }
    }
}

// ---- K-quants (Q4_K / Q5_K / Q6_K panels, see kquant_index.hpp) ---------------------------------------------------------
// Same pipeline; a stage is 128 K values (half a superblock). The packed codes go to shared memory as they are and are
// unpacked in registers: the panel layout already groups 4 consecutive K values of a row in one word, which is what a
// tensor core operand wants. All sums within a superblock are integers, so results are bit-identical to q*k_gemm_tc.

// Per superblock and token: sums of the codes over 32 (or 16, for Q6_K) K values, and the activation scale.
//   S [nsb][M][G] s16 (G = 8 or 16), DT [nsb][M rounded up to 4] f32.   Grid = (nsb, M), block = 32.
extern "C" __global__ void __launch_bounds__(32)
q8k_block_sums(const signed char* __restrict__ Q, const float* __restrict__ D, short* __restrict__ S,
               float* __restrict__ DT, u32 M, u32 K, u32 G) {
    const u32 sb = blockIdx.x, m = blockIdx.y, lane = threadIdx.x, nsb = K >> 8;
    const uint2 v = *reinterpret_cast<const uint2*>(Q + (u64)m * K + sb * 256u + lane * 8u);
    int s;
    asm("dp4a.u32.s32 %0, 0x01010101, %1, 0;" : "=r"(s) : "r"(v.x));
    asm("dp4a.u32.s32 %0, 0x01010101, %1, %0;" : "+r"(s) : "r"(v.y));
    s += __shfl_xor_sync(0xffffffffu, s, 1u);
    if (G == 8u) s += __shfl_xor_sync(0xffffffffu, s, 2u);
    const u32 per = 32u / G;
    if (lane % per == 0u) S[((u64)sb * M + m) * G + lane / per] = static_cast<short>(s);
    if (lane == 0u) DT[(u64)sb * ((M + 3u) & ~3u) + m] = D[(u64)m * nsb + sb];
}

template <u32 T>
__device__ __forceinline__ void kq_gemm_async_impl(const signed char* __restrict__ Q, const short* __restrict__ S,
                                                   const float* __restrict__ DT, const u8* __restrict__ W,
                                                   float* __restrict__ Y, u32 M, u32 N, u32 K) {
    constexpr u32 PB = T == 6u ? 1680u : T == 5u ? 1440u : 1184u; // bytes of a panel superblock
    constexpr u32 HDR = T == 6u ? 144u : 160u;                    // row scales, block scales (and mins)
    constexpr u32 HI = T == 6u ? 256u : T == 5u ? 128u : 16u;     // high code bits per stage (Q4_K: unused)
    constexpr u32 G = T == 6u ? 16u : 8u;                         // code sums per superblock
    __shared__ __align__(16) u32 Xs[2][4][BM][8];
    __shared__ __align__(16) u32 Lo[2][BP][16][8]; // low 4 bits: [j * 4 + group / 2][row]
    __shared__ __align__(16) u32 Hs[2][BP][HI / 4u];
    __shared__ __align__(16) u8 Hd[2][BP][HDR];
    __shared__ __align__(16) short Ss[2][BM][G];
    __shared__ __align__(16) float Ds[2][BM];

    const u32 tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u;
    const u32 m0 = blockIdx.x * BM, p0 = blockIdx.y * BP, n_panels = N >> 3, nsb = K >> 8;
    if (m0 >= M || p0 >= n_panels) return;
    const u32 mc = (M - m0 < BM) ? (M - m0) : BM;
    const u32 pc = (n_panels - p0 < BP) ? (n_panels - p0) : BP;
    const u32 n_stage = nsb * 2u;

    const u32 xh = tid & 1u, xk = (tid >> 1) & 3u, xr = tid >> 3;
    const signed char* xsrc = Q + (u64)(m0 + xr) * K + xk * 32u + xh * 16u;
    const u64 xstep = (u64)16u * K;
    const u32 xdst = smem_addr(&Xs[0][xk][xr][(xh ^ ((xr >> 2) & 1u)) * 4u]);
    const u32 wp = tid >> 4, wc = tid & 15u; // low bits: 2 copies of 16 chunks per panel
    const u8* wsrc = W + (u64)(p0 + wp) * nsb * PB + HDR + wc * 16u;
    const u32 wdst = smem_addr(&Lo[0][wp][0][0]) + wc * 16u;
    const u32 hc = HI / 16u, hp = tid / hc;
    const u8* hsrc = W + (u64)(p0 + hp) * nsb * PB + HDR + 1024u + (tid % hc) * 16u;
    const u32 hdst = smem_addr(&Hs[0][hp % BP][0]) + (tid % hc) * 16u;
    const u32 dc = HDR / 16u, dp = tid / dc;
    const u8* dsrc = W + (u64)(p0 + dp) * nsb * PB + (tid % dc) * 16u;
    const u32 ddst = smem_addr(&Hd[0][dp % BP][0]) + (tid % dc) * 16u;
    const u32 st_tok = tid / (G / 8u), st_c = tid % (G / 8u); // code sums: one chunk per 8 of them

    auto fetch = [&](u32 st) {
        if (st < n_stage) {
            const u32 sl = st & 1u, sb = st >> 1, half = st & 1u;
            const signed char* q = xsrc + st * 128u;
#pragma unroll
            for (u32 i = 0; i < 4u; ++i) {
                if (xr + i * 16u < mc) cp16s(xdst + sl * sizeof(Xs[0]) + i * 512u, q);
                q += xstep;
            }
            const u64 wo = (u64)sb * PB;
            if (wp < pc) {
                cp16s(wdst + sl * sizeof(Lo[0]), wsrc + wo + half * 512u);
                cp16s(wdst + sl * sizeof(Lo[0]) + 256u, wsrc + wo + half * 512u + 256u);
            }
            if (T != 4u && hp < pc) cp16s(hdst + sl * sizeof(Hs[0]), hsrc + wo + half * HI);
            if (half == 0u) { // once per superblock
                const u32 ss = sb & 1u;
                if (dp < pc) cp16s(ddst + ss * sizeof(Hd[0]), dsrc + wo);
                if (st_tok < mc)
                    cp16s(smem_addr(&Ss[ss][st_tok % BM][st_c * 8u]), S + ((u64)sb * M + m0 + st_tok) * G + st_c * 8u);
                if (tid < 16u && tid * 4u < mc) cp16s(smem_addr(&Ds[ss][tid * 4u]), DT + (u64)sb * ((M + 3u) & ~3u) + m0 + tid * 4u);
            }
        }
        cp_commit();
    };

    const u32 tw = (wid >> 1) * 32u, pw = (wid & 1u) * 4u;
    const u32 g = lane >> 2, c4 = lane & 3u, c0 = c4 * 2u;
    const bool active = tw < mc && pw < pc;
    const u32 lr = lane & 7u, lm = lane >> 3, sw = lr >> 2;
    const u32 a_off = smem_addr(&Xs[0][0][tw + lr + (lm & 1u) * 8u][((lm >> 1) ^ sw) * 4u]);

    float acc[2][4][4];
    int si[2][4][4];
#pragma unroll
    for (u32 i = 0; i < 2; ++i)
#pragma unroll
        for (u32 j = 0; j < 4; ++j)
#pragma unroll
            for (u32 e = 0; e < 4; ++e) { acc[i][j][e] = 0.0f; si[i][j][e] = 0; }

    fetch(0u);
    for (u32 st = 0; st < n_stage; ++st) {
        fetch(st + 1u);
        cp_wait<1>();
        __syncthreads();
        const u32 sl = st & 1u, ss = (st >> 1) & 1u, half = st & 1u;
        if (active) {
#pragma unroll
            for (u32 ks = 0; ks < 4u; ++ks) {
                const u32 j = half * 4u + ks; // 32-value block of the superblock
                u32 a[2][4];
#pragma unroll
                for (u32 i = 0; i < 2; ++i)
                    ldsm4(a[i][0], a[i][1], a[i][2], a[i][3], a_off + (sl * 4u + ks) * static_cast<u32>(sizeof(Xs[0][0])) + i * 512u);
#pragma unroll
                for (u32 p = 0; p < 4; ++p) {
                    const u32 sh = (c4 & 1u) * 4u;
                    u32 b0 = (Lo[sl][pw + p][ks * 4u + (c4 >> 1)][g] >> sh) & 0x0f0f0f0fu;
                    u32 b1 = (Lo[sl][pw + p][ks * 4u + 2u + (c4 >> 1)][g] >> sh) & 0x0f0f0f0fu;
                    if (T == 5u) {
                        const u32 h = Hs[sl][pw + p][ks * 8u + g] >> c4;
                        b0 |= (h & 0x01010101u) << 4;
                        b1 |= h & 0x10101010u;
                    }
                    if (T == 6u) {
                        b0 |= ((Hs[sl][pw + p][(ks * 16u + g) % (HI / 4u)] >> (2u * c4)) & 0x03030303u) << 4;
                        b1 |= ((Hs[sl][pw + p][(ks * 16u + 8u + g) % (HI / 4u)] >> (2u * c4)) & 0x03030303u) << 4;
                    }
#pragma unroll
                    for (u32 e = 0; e < (T == 6u ? 2u : 1u); ++e) { // Q6_K has a scale per 16 values: one half at a time
                        const u32 bl = (T == 6u && e == 1u) ? 0u : b0, bh = (T == 6u && e == 0u) ? 0u : b1;
                        int sc0, sc1;
                        if (T == 6u) {
                            const short sc = *reinterpret_cast<const short*>(&Hd[ss][pw + p][(16u + (2u * j + e) * 8u + c0) % HDR]);
                            sc0 = static_cast<signed char>(sc & 0xff);
                            sc1 = sc >> 8;
                        } else {
                            const u16 sc = *reinterpret_cast<const u16*>(&Hd[ss][pw + p][32u + j * 8u + c0]);
                            sc0 = sc & 0xff;
                            sc1 = sc >> 8;
                        }
#pragma unroll
                        for (u32 i = 0; i < 2; ++i) {
                            int z0 = 0, z1 = 0; // Q6_K codes are stored + 32: start the sums at -32 * sum(activations)
                            if (T == 6u) {
                                z0 = -32 * static_cast<int>(Ss[ss][tw + i * 16u + g][(2u * j + e) % G]);
                                z1 = -32 * static_cast<int>(Ss[ss][tw + i * 16u + g + 8u][(2u * j + e) % G]);
                            }
                            int d0, d1, d2, d3;
                            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                                "{%10,%10,%11,%11};"
                                : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                                : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]), "r"(bl), "r"(bh), "r"(z0), "r"(z1));
                            si[i][p][0] += sc0 * d0;
                            si[i][p][1] += sc1 * d1;
                            si[i][p][2] += sc0 * d2;
                            si[i][p][3] += sc1 * d3;
                        }
                    }
                }
            }
            if (half == 1u) { // superblock complete
#pragma unroll
                for (u32 i = 0; i < 2; ++i) {
                    const u32 r = tw + i * 16u + g;
                    const float dx0 = Ds[ss][r], dx1 = Ds[ss][r + 8u];
#pragma unroll
                    for (u32 p = 0; p < 4; ++p) {
                        const u32 dd = *reinterpret_cast<const u32*>(&Hd[ss][pw + p][c0 * 2u]);
                        const float d0 = h2f(static_cast<u16>(dd)), d1 = h2f(static_cast<u16>(dd >> 16));
                        acc[i][p][0] = fmaf(d0 * dx0, static_cast<float>(si[i][p][0]), acc[i][p][0]);
                        acc[i][p][1] = fmaf(d1 * dx0, static_cast<float>(si[i][p][1]), acc[i][p][1]);
                        acc[i][p][2] = fmaf(d0 * dx1, static_cast<float>(si[i][p][2]), acc[i][p][2]);
                        acc[i][p][3] = fmaf(d1 * dx1, static_cast<float>(si[i][p][3]), acc[i][p][3]);
                        si[i][p][0] = si[i][p][1] = si[i][p][2] = si[i][p][3] = 0;
                        if (T != 6u) {
                            int n0 = 0, n1 = 0, n2 = 0, n3 = 0;
#pragma unroll
                            for (u32 j = 0; j < 8u; ++j) {
                                const u16 mn = *reinterpret_cast<const u16*>(&Hd[ss][pw + p][(96u + j * 8u + c0) % HDR]);
                                const int mn0 = mn & 0xff, mn1 = mn >> 8;
                                const int s0 = Ss[ss][r][j], s1 = Ss[ss][r + 8u][j];
                                n0 += mn0 * s0;
                                n1 += mn1 * s0;
                                n2 += mn0 * s1;
                                n3 += mn1 * s1;
                            }
                            const u32 dm = *reinterpret_cast<const u32*>(&Hd[ss][pw + p][16u + c0 * 2u]);
                            const float e0 = -h2f(static_cast<u16>(dm)), e1 = -h2f(static_cast<u16>(dm >> 16));
                            acc[i][p][0] = fmaf(e0 * dx0, static_cast<float>(n0), acc[i][p][0]);
                            acc[i][p][1] = fmaf(e1 * dx0, static_cast<float>(n1), acc[i][p][1]);
                            acc[i][p][2] = fmaf(e0 * dx1, static_cast<float>(n2), acc[i][p][2]);
                            acc[i][p][3] = fmaf(e1 * dx1, static_cast<float>(n3), acc[i][p][3]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!active) return;
#pragma unroll
    for (u32 i = 0; i < 2; ++i) {
        const u32 t = m0 + tw + i * 16u + g;
#pragma unroll
        for (u32 j = 0; j < 4; ++j) {
            if (pw + j >= pc) continue;
            const u32 n = (p0 + pw + j) * 8u + c0;
            if (t < M) *reinterpret_cast<float2*>(Y + (u64)t * N + n) = make_float2(acc[i][j][0], acc[i][j][1]);
            if (t + 8u < M) *reinterpret_cast<float2*>(Y + (u64)(t + 8u) * N + n) = make_float2(acc[i][j][2], acc[i][j][3]);
        }
    }
}

#define KQ_ASYNC(name, T)                                                                                            \
    extern "C" __global__ void __launch_bounds__(128)                                                                 \
    name(const signed char* Q, const short* S, const float* DT, const u8* W, float* Y, u32 M, u32 N, u32 K) {         \
        kq_gemm_async_impl<T>(Q, S, DT, W, Y, M, N, K);                                                               \
    }
KQ_ASYNC(q4k_gemm_async, 4u)
KQ_ASYNC(q5k_gemm_async, 5u)
KQ_ASYNC(q6k_gemm_async, 6u)

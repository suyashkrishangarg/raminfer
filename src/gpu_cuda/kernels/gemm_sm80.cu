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

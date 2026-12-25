// Ampere/Ada/Hopper/Blackwell (compute_80+) Tensor Core prompt attention: causal softmax(Q K^T) V for one head and
// 16 query tokens per warp in each block, streaming over the KV cache in tiles ("flash" attention: O(1) memory, exact softmax).
//
// Scores S = Q K^T and values P V are both m16n8k16 FP16 -> FP32
// multiply-accumulates. BF16 cache entries are widened to FP16 (more mantissa bits; exact in FP16's normal range) once
// per tile when they enter shared memory. The block size is chosen by the host (32 * warps threads, 16 query rows per
// warp), so models with few heads still fill large GPUs.

typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define NEG_INF __uint_as_float(0xff800000u)

__device__ __forceinline__ float bf2f(u16 h) { return __uint_as_float(static_cast<u32>(h) << 16); }

__device__ __forceinline__ u16 f2h(float f) {
    u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ u32 pack2h(float lo, float hi) {
    return static_cast<u32>(f2h(lo)) | (static_cast<u32>(f2h(hi)) << 16);
}

// two packed BF16 values -> two packed FP16 values
__device__ __forceinline__ u32 widen2(u32 w) { return pack2h(bf2f(w & 0xffffu), bf2f(w >> 16)); }

// c += A(16 x 16, FP16) * B(16 x 8, FP16)
__device__ __forceinline__ void mma16816(float (&c)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

extern __shared__ u16 dyn_sh[]; // queries: 16 * warps rows of HD values (the host passes the size at launch)

// HD: head width. NK: KV positions per tile (multiple of 16).
template <u32 HD, u32 NK>
__device__ __forceinline__ void attn_tc_impl(const float* __restrict__ q, const u16* __restrict__ k_cache,
                                             const u16* __restrict__ v_cache, float* __restrict__ out,
                                             const u32* __restrict__ pos_p, u32 m, u32 n_head, u32 n_kv, u32 max_ctx,
                                             float scale) {
    u16(*Q_sh)[HD] = reinterpret_cast<u16(*)[HD]>(dyn_sh); // [query][dim]
    __shared__ u16 K_sh[NK][HD];          // [key][dim]
    __shared__ u16 V_sh[NK / 2][HD][2];   // [key pair][dim][key & 1]: the MMA wants consecutive keys side by side

    const u32 tid = threadIdx.x, wid = tid >> 5, lane = tid & 31u, nthr = blockDim.x;
    const u32 bq = (nthr >> 5) * 16u; // query tokens per block
    const u32 h = blockIdx.x, kh = h / (n_head / n_kv);
    const u32 t_base = blockIdx.y * bq;
    if (t_base >= m) return;
    const u32 pos0 = *pos_p;
    const u32 rows = (m - t_base < bq) ? (m - t_base) : bq;
    const u32 p_max = pos0 + t_base + rows; // keys visible to the block's last query
    const u32 q_stride = (n_head + 2u * n_kv) * HD;

    for (u32 i = tid; i < bq * HD; i += nthr) {
        const u32 r = i / HD, d = i % HD;
        Q_sh[r][d] = (r < rows) ? f2h(q[(u64)(t_base + r) * q_stride + h * HD + d] * scale) : static_cast<u16>(0);
    }

    // Per-thread MMA coordinates: this lane holds rows r0 / r0 + 8 and columns c0, c0 + 1 of every 16 x 8 result tile.
    const u32 r0 = lane >> 2, c0 = (lane & 3u) * 2u;
    const u32 wr = wid * 16u;
    const u32 lim0 = pos0 + t_base + wr + r0 + 1u, lim1 = lim0 + 8u; // keys [0, lim) are visible to the two rows

    float acc[HD / 8][4];
    float mx0 = NEG_INF, mx1 = NEG_INF, l0 = 0.0f, l1 = 0.0f;
#pragma unroll
    for (u32 j = 0; j < HD / 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    const u16* kb = k_cache + (u64)kh * max_ctx * HD;
    const u16* vb = v_cache + (u64)kh * max_ctx * HD;

    for (u32 p0 = 0u; p0 < p_max; p0 += NK) {
        const u32 nk = (p_max - p0 < NK) ? (p_max - p0) : NK;
        __syncthreads();
        // Load and widen the tile. Each thread first issues a batch of independent 16-byte loads, then converts, so the
        // memory latency is paid once per batch.
        for (u32 i = tid; i < NK * HD / 8u; i += 4u * nthr) {
            uint4 kw[4], vw[4];
#pragma unroll
            for (u32 b = 0; b < 4; ++b) {
                const u32 ib = i + b * nthr, kp = ib / (HD / 8u), d = (ib % (HD / 8u)) * 8u;
                kw[b] = vw[b] = make_uint4(0u, 0u, 0u, 0u); // past the end: finite filler, masked below
                if (kp < nk) {
                    kw[b] = *reinterpret_cast<const uint4*>(kb + (u64)(p0 + kp) * HD + d);
                    vw[b] = *reinterpret_cast<const uint4*>(vb + (u64)(p0 + kp) * HD + d);
                }
            }
#pragma unroll
            for (u32 b = 0; b < 4; ++b) {
                const u32 ib = i + b * nthr, kp = ib / (HD / 8u), d = (ib % (HD / 8u)) * 8u;
                if (kp >= NK) break;
                *reinterpret_cast<uint4*>(&K_sh[kp][d]) =
                    make_uint4(widen2(kw[b].x), widen2(kw[b].y), widen2(kw[b].z), widen2(kw[b].w));
                const u32 v[4] = {vw[b].x, vw[b].y, vw[b].z, vw[b].w};
#pragma unroll
                for (u32 e = 0; e < 4; ++e) {
                    V_sh[kp >> 1][d + 2 * e][kp & 1u] = f2h(bf2f(v[e] & 0xffffu));
                    V_sh[kp >> 1][d + 2 * e + 1][kp & 1u] = f2h(bf2f(v[e] >> 16));
                }
            }
        }
        __syncthreads();
        if (wr >= rows) continue;

        // S = Q K^T
        float s[NK / 8][4];
#pragma unroll
        for (u32 j = 0; j < NK / 8; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
        for (u32 d = 0; d < HD; d += 16u) {
            const u32 a[4] = {*reinterpret_cast<const u32*>(&Q_sh[wr + r0][d + c0]),
                              *reinterpret_cast<const u32*>(&Q_sh[wr + r0 + 8u][d + c0]),
                              *reinterpret_cast<const u32*>(&Q_sh[wr + r0][d + c0 + 8u]),
                              *reinterpret_cast<const u32*>(&Q_sh[wr + r0 + 8u][d + c0 + 8u])};
#pragma unroll
            for (u32 j = 0; j < NK / 8; ++j) {
                const u16* kr = K_sh[j * 8u + r0]; // B column = lane >> 2, rows as A's columns
                mma16816(s[j], a, *reinterpret_cast<const u32*>(kr + d + c0), *reinterpret_cast<const u32*>(kr + d + c0 + 8u));
            }
        }

        // Causal mask, then rescale the running sums to the new per-row maximum.
        const u32 p_end = p0 + NK;
        if (p_end > pos0 + t_base + wr) {
#pragma unroll
            for (u32 j = 0; j < NK / 8; ++j) {
                const u32 p = p0 + j * 8u + c0;
                if (p >= lim0) s[j][0] = NEG_INF;
                if (p + 1u >= lim0) s[j][1] = NEG_INF;
                if (p >= lim1) s[j][2] = NEG_INF;
                if (p + 1u >= lim1) s[j][3] = NEG_INF;
            }
        }
        float n0 = mx0, n1 = mx1;
#pragma unroll
        for (u32 j = 0; j < NK / 8; ++j) {
            n0 = fmaxf(n0, fmaxf(s[j][0], s[j][1]));
            n1 = fmaxf(n1, fmaxf(s[j][2], s[j][3]));
        }
#pragma unroll
        for (u32 x = 1; x <= 2; x <<= 1) { // the four lanes of a quad share the rows
            n0 = fmaxf(n0, __shfl_xor_sync(0xffffffffu, n0, x));
            n1 = fmaxf(n1, __shfl_xor_sync(0xffffffffu, n1, x));
        }
        const float f0 = __expf(mx0 - n0), f1 = __expf(mx1 - n1);
        mx0 = n0;
        mx1 = n1;
        l0 *= f0;
        l1 *= f1;
#pragma unroll
        for (u32 j = 0; j < HD / 8; ++j) {
            acc[j][0] *= f0;
            acc[j][1] *= f0;
            acc[j][2] *= f1;
            acc[j][3] *= f1;
        }

        // P V: two neighbouring score tiles form one 16 x 16 A operand in exactly the MMA register layout.
#pragma unroll
        for (u32 k = 0; k < NK / 16; ++k) {
            float e[8];
#pragma unroll
            for (u32 i = 0; i < 4; ++i) {
                e[i] = __expf(s[2 * k][i] - (i < 2 ? n0 : n1));
                e[4 + i] = __expf(s[2 * k + 1][i] - (i < 2 ? n0 : n1));
            }
            l0 += e[0] + e[1] + e[4] + e[5];
            l1 += e[2] + e[3] + e[6] + e[7];
            const u32 a[4] = {pack2h(e[0], e[1]), pack2h(e[2], e[3]), pack2h(e[4], e[5]), pack2h(e[6], e[7])};
            const u32 kp = k * 8u + (lane & 3u);
#pragma unroll
            for (u32 j = 0; j < HD / 8; ++j)
                mma16816(acc[j], a, *reinterpret_cast<const u32*>(V_sh[kp][j * 8u + r0]),
                         *reinterpret_cast<const u32*>(V_sh[kp + 4u][j * 8u + r0]));
        }
    }

    if (wr >= rows) return;
#pragma unroll
    for (u32 x = 1; x <= 2; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    const bool w0 = wr + r0 < rows, w1 = wr + r0 + 8u < rows;
    float* o = out + ((u64)(t_base + wr + r0) * n_head + h) * HD + c0;
    float* o8 = o + (u64)8u * n_head * HD;
#pragma unroll
    for (u32 j = 0; j < HD / 8; ++j) {
        if (w0) *reinterpret_cast<float2*>(o + j * 8u) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
        if (w1) *reinterpret_cast<float2*>(o8 + j * 8u) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
    }
}

extern "C" __global__ void
attn_prefill_tc_hd64(const float* q, const u16* k, const u16* v, float* o, const u32* pos_p, u32 m, u32 n_head, u32 n_kv,
                     u32 max_ctx, float scale) {
    attn_tc_impl<64, 64>(q, k, v, o, pos_p, m, n_head, n_kv, max_ctx, scale);
}
extern "C" __global__ void
attn_prefill_tc_hd128(const float* q, const u16* k, const u16* v, float* o, const u32* pos_p, u32 m, u32 n_head, u32 n_kv,
                      u32 max_ctx, float scale) {
    attn_tc_impl<128, 64>(q, k, v, o, pos_p, m, n_head, n_kv, max_ctx, scale);
}
extern "C" __global__ void
attn_prefill_tc_hd256(const float* q, const u16* k, const u16* v, float* o, const u32* pos_p, u32 m, u32 n_head, u32 n_kv,
                      u32 max_ctx, float scale) {
    attn_tc_impl<256, 32>(q, k, v, o, pos_p, m, n_head, n_kv, max_ctx, scale);
}

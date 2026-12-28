// v15 recurrence of the gated delta net (spec/v15/arithmetic.md, 5.4) over prepared rows. As in v14, the end of token t
// (S += k delta, o = S q) and the start of token t + 1 (S *= alpha, u = S k) run as one loop over the keys i. The sums over i have 8 lanes of 16 terms
// instead of one chain of 128, so they can be cut between P warps: warp w owns the lanes l with l % P = w and their
// part of the state. The parts meet once per token in shared memory.
#pragma once
#include "unit15.cuh"

namespace v15 {
#ifndef V15_EMU
__device__ __forceinline__ void copy16(void* s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(unsigned(__cvta_generic_to_shared(s))), "l"(g) : "memory"); }
__device__ __forceinline__ void copy8(void* s, const void* g) { asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(unsigned(__cvta_generic_to_shared(s))), "l"(g) : "memory"); }
__device__ __forceinline__ void copy_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void copy_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
#endif
struct alignas(16) RecRow { float q[128], k[128]; bf16 v[32]; float ab[2]; };

// lanes[] of this warp to one part: distances 4, 2, 1 as far as its own lanes go
template <int L> __device__ __forceinline__ float rec_part(float (&a)[L]) {
#pragma unroll
    for (int e = L / 2; e; e /= 2)
#pragma unroll
        for (int l = 0; l < e; l++) a[l] = __fadd_rn(a[l], a[l + e]);
    return a[0];
}
// Same inputs as k_gdn_recurrent_prep<-1>. grid (value heads, 4, segments), 32 * P threads.
template <int P, bool Faulty = false>
__global__ void __launch_bounds__(32 * P) k15_gdn_rec(const bf16* __restrict__ xc, const float* __restrict__ qk, const float* __restrict__ ab,
        float* __restrict__ state, bf16* __restrict__ o, int KH, const int* __restrict__ seg, int fault) {
    pdl_enter();
    static_assert(P == 1 || P == 2 || P == 4, "8 lanes");
    if (!Faulty) fault = 0;
    constexpr int L = 8 / P, W = 4 * L;                       // lanes of this warp; terms of a group of 32 it owns
    const int h = blockIdx.x, lane = threadIdx.x % 32, w = threadIdx.x / 32, v = blockIdx.y * 32 + lane, VH = gridDim.x;
    const int r0 = seg[3 * blockIdx.z], T = seg[3 * blockIdx.z + 1], sl = seg[3 * blockIdx.z + 2];
    if (T == 0) return;
    state += (size_t(sl) * VH + h) * 128 * 128 + v;
    xc += (size_t(r0) * 4 * KH + 2 * KH + h) * 128 + blockIdx.y * 32;
    qk += (size_t(r0) * 2 * KH + h / 2) * 128; ab += (size_t(r0) * VH + h) * 2; o += (size_t(r0) * VH + h) * 128 + v;
    __shared__ RecRow row[4];                                 // token t in row[t % 4]
    __shared__ float part[2][P][2][32];                       // [token parity][warp][u, out]
    auto fetch = [&](int t) {                                 // one warp copies, all wait at the barrier that follows
        if (w) return;
        if (t < T) {
            RecRow& r = row[t & 3];
            copy16(r.q + 4 * lane, qk + size_t(t) * 2 * KH * 128 + 4 * lane);
            copy16(r.k + 4 * lane, qk + (size_t(t) * 2 * KH + KH) * 128 + 4 * lane);
            if (lane < 4) copy16(r.v + 8 * lane, xc + size_t(t) * 4 * KH * 128 + 8 * lane);
            else if (lane == 4) copy8(r.ab, ab + size_t(t) * VH * 2);
        }
        copy_commit();
    };
    auto term = [&](int x) { return x / W * 32 + (x % W / 4 * P + w) * 4 + x % 4; };  // key of term x of this warp; lane x % W / 4
    constexpr int N = 128 / P;
    float S[N];
    fetch(0); fetch(1); fetch(2);
#pragma unroll
    for (int x = 0; x < N; x++) S[x] = state[term(x) * 128];
    if (!w) copy_wait<1>();
    __syncthreads();
    // u of token t from the parts: a0 + a1 for two, (a0 + a2) + (a1 + a3) for four
    auto meet = [&](const float (&p)[P][2][32], int what) {
        if constexpr (P == 1) return p[0][what][lane];
        else if constexpr (P == 2) return __fadd_rn(p[0][what][lane], p[1][what][lane]);
        else if (fault == 1) return __fadd_rn(__fadd_rn(p[0][what][lane], p[1][what][lane]), __fadd_rn(p[2][what][lane], p[3][what][lane]));
        else return __fadd_rn(__fadd_rn(p[0][what][lane], p[2][what][lane]), __fadd_rn(p[1][what][lane], p[3][what][lane]));
    };
    float u;
    {
        const float a0 = row[0].ab[0]; float un[L] = {};
#pragma unroll
        for (int x = 0; x < N; x++) { S[x] = __fmul_rn(S[x], a0); un[x % W / 4] = __fmaf_rn(S[x], row[0].k[term(x)], un[x % W / 4]); }
        u = rec_part(un);
        if (P > 1) { part[0][w][0][lane] = u; __syncthreads(); u = meet(part[0], 0); }
    }
#pragma unroll 1
    for (int t = 0; t < T; t++) {
        fetch(t + 3);                                         // into the row of token t - 1, which every thread has left
        const RecRow &c = row[t & 3], &n = row[(t + 1) & 3];
        const float delta = __fmul_rn(c.ab[1], __fadd_rn(__bfloat162float(c.v[lane]), -u)), an = t + 1 < T ? n.ab[0] : 1.f;
        float out[L] = {}, un[L] = {};
        const bool more = t + 1 < T;
#pragma unroll
        for (int x0 = 0; x0 < N; x0 += 4) {
            const int i = term(x0), l = x0 % W / 4;
            const float4 kk = *reinterpret_cast<const float4*>(c.k + i), qq = *reinterpret_cast<const float4*>(c.q + i), kn = *reinterpret_cast<const float4*>(n.k + i);
            const float ka[4] = {kk.x, kk.y, kk.z, kk.w}, qa[4] = {qq.x, qq.y, qq.z, qq.w}, na[4] = {kn.x, kn.y, kn.z, kn.w};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float z = __fmaf_rn(delta, ka[j], S[x0 + j]);
                out[l] = __fmaf_rn(z, qa[j], out[l]);
                S[x0 + j] = more ? __fmul_rn(z, an) : z;      // after the last token the state stays as it is
                un[l] = __fmaf_rn(S[x0 + j], na[j], un[l]);   // not used after the last token
            }
        }
        const float po = rec_part(out), pu = rec_part(un);
        if constexpr (P == 1) {
            o[size_t(t) * VH * 128] = __float2bfloat16_rn(po); u = pu;
            copy_wait<1>();
            __syncthreads();
        } else {
            float (&p)[P][2][32] = part[(t + 1) & 1];         // the other half may still be read by a slower warp
            p[w][0][lane] = pu; p[w][1][lane] = po;
            if (!w) copy_wait<1>();                           // token t + 2 is in; t + 3 may still be in flight
            __syncthreads();
            u = meet(p, 0);
            if (!w) o[size_t(t) * VH * 128] = __float2bfloat16_rn(meet(p, 1));
        }
    }
#pragma unroll
    for (int x = 0; x < N; x++) state[term(x) * 128] = S[x];
}
}  // namespace v15

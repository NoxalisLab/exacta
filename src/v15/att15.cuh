// v15 attention of the QSA (spec/v15/arithmetic.md, section 6): scores, weights and values in one kernel, matrix units,
// running maximum. One row = four warps. For the scores a warp owns a piece of 32 keys (two tiles of 16 keys, eight
// heads); for the values it owns 64 of the 256 dimensions of the four pieces. Nothing goes through global memory.
//
// Layouts. A tile multiplies rows of 16 slots. The place of a slot inside its group of 16 is free (spec 2.2), so:
//   scores   lane (g, h) = (lane/4, lane%4) reads 8 bytes, dims 4h..4h+3 of the group, of keys g and g+8: no shuffle;
//   values   slot pair x holds keys x and x+8 of the tile: the lane that made both weights writes them as one word.
#pragma once
#include "unit15.cuh"

namespace v15 {
constexpr int ATT_STEP = 4;                                   // pieces per step, one per warp
struct AttShare { unsigned p[ATT_STEP][2][8][8]; float m[ATT_STEP][8], d[ATT_STEP][8]; };  // [piece][tile][slot pair][head]
// Key of rank j of a row: position in its sequence. The chosen groups are copied to shared memory once per row, so that no
// read of a key waits for a read of the list.
struct AttKeys {
    const int* group; int np; bool sparse;
    __device__ __forceinline__ int operator()(int j) const {
        return !sparse ? j : j < IDX_KBLK * IDX_R ? group[j / IDX_R] * IDX_R + j % IDX_R : np / IDX_R * IDX_R + j - IDX_KBLK * IDX_R;
    }
};
struct AttPart { float n[ATT_STEP][8][256], m[ATT_STEP][8], d[ATT_STEP][8]; };  // one step of one row and KV head

__device__ __forceinline__ void att_scores(const unsigned (&qb)[16][2], const bf16* __restrict__ kv, const AttKeys& key, int G,
                                           int j0, int cnt, int lane, AttShare& to, int pc, int fault) {
    const int g = lane / 4, h = lane % 4;
    const bf16* k[2][2];
#pragma unroll
    for (int u = 0; u < 2; u++)
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int j = 16 * u + g + 8 * i;
            k[u][i] = kv + size_t(key(j0 + (j < cnt ? j : 0))) * G * 512 + 4 * h;   // absent key: any valid one, its weight is 0
        }
    Acc a[2] = {};
#pragma unroll                                                // whole: the query stays in registers
    for (int c = 0; c < 256; c += 64) {
        uint2 w[2][2][4];
#pragma unroll
        for (int m = 0; m < 4; m++)
#pragma unroll
            for (int u = 0; u < 2; u++)
#pragma unroll
                for (int i = 0; i < 2; i++) w[u][i][m] = *reinterpret_cast<const uint2*>(k[u][i] + c + 16 * m);
#pragma unroll
        for (int m = 0; m < 4; m++)
#pragma unroll
            for (int u = 0; u < 2; u++) mma(a[u], w[u][0][m].x, w[u][1][m].x, w[u][0][m].y, w[u][1][m].y, qb[c / 16 + m][0], qb[c / 16 + m][1]);
    }
    float s[2][2][2], top[2];                                 // [head][tile][key g or g+8]
#pragma unroll
    for (int e = 0; e < 2; e++) {
        top[e] = -INFINITY;
#pragma unroll
        for (int u = 0; u < 2; u++)
#pragma unroll
            for (int i = 0; i < 2; i++) {
                s[e][u][i] = __fmul_rn(a[u].v[2 * i + e], 0.0625f);
                if (16 * u + g + 8 * i < cnt) top[e] = fmaxf(top[e], s[e][u][i]);
            }
#pragma unroll
        for (int o = 16; o >= 4; o >>= 1) top[e] = fmaxf(top[e], __shfl_xor_sync(0xffffffffu, top[e], o));
        float x[2][2];
#pragma unroll
        for (int u = 0; u < 2; u++)
#pragma unroll
            for (int i = 0; i < 2; i++) x[u][i] = 16 * u + g + 8 * i < cnt ? exp_neg(__fadd_rn(s[e][u][i], -top[e])) : 0.f;
#pragma unroll
        for (int u = 0; u < 2; u++) to.p[pc][u][fault == 1 ? (g + 1) % 8 : g][2 * h + e] = pack16(x[u][0], x[u][1]);
        float d = __fadd_rn(__fadd_rn(x[0][0], x[1][0]), __fadd_rn(x[0][1], x[1][1]));  // distances 16, then 8
        if (fault == 2) d = __fadd_rn(__fadd_rn(x[0][0], x[0][1]), __fadd_rn(x[1][0], x[1][1]));
#pragma unroll
        for (int o = 16; o >= 4; o >>= 1) d = __fadd_rn(d, __shfl_xor_sync(0xffffffffu, d, o));  // 4, 2, 1
        if (g == 0) { to.m[pc][2 * h + e] = top[e]; to.d[pc][2 * h + e] = d; }
    }
}

// The weighted values of one piece: 64 dimensions of eight heads. n[c].v: dims 8g+2c and 8g+2c+1, heads 2h and 2h+1.
__device__ __forceinline__ void att_values(const bf16* __restrict__ kv, const AttKeys& key, int G, int j0, int cnt, int w, int lane,
                                           const AttShare& from, int pc, Acc (&n)[4]) {
    const int g = lane / 4, h = lane % 4;
#pragma unroll
    for (int c = 0; c < 4; c++) n[c] = {};
    uint4 all[2][4];                                          // both tiles read before the first product
#pragma unroll
    for (int u = 0; u < 2; u++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int j = 16 * u + h + 4 * i;                 // an absent tile has zero weights: it leaves the accumulator as it is
            all[u][i] = *reinterpret_cast<const uint4*>(kv + size_t(key(j0 + (j < cnt ? j : 0))) * G * 512 + 256 + 64 * w + 8 * g);
        }
#pragma unroll
    for (int u = 0; u < 2; u++) {
        const uint4 (&v)[4] = all[u];
        const unsigned b0 = from.p[pc][u][h][g], b1 = from.p[pc][u][h + 4][g];
        const unsigned x[4][4] = {{v[0].x, v[1].x, v[2].x, v[3].x}, {v[0].y, v[1].y, v[2].y, v[3].y}, {v[0].z, v[1].z, v[2].z, v[3].z}, {v[0].w, v[1].w, v[2].w, v[3].w}};
#pragma unroll
        for (int c = 0; c < 4; c++) mma(n[c], lows(x[c][0], x[c][2]), highs(x[c][0], x[c][2]), lows(x[c][1], x[c][3]), highs(x[c][1], x[c][3]), b0, b1);
    }
}

struct AttFold {                                              // two heads of one lane
    float m[2], d[2]; bool any;
    // a and b: which of the old and the new sum is scaled, and by how much
    __device__ __forceinline__ void add(const float* mi, const float* di, bool (&up)[2], float (&c)[2], int fault) {
#pragma unroll
        for (int e = 0; e < 2; e++) {
            up[e] = any && mi[e] > m[e];
            c[e] = !any ? 0.f : exp_neg(up[e] ? __fadd_rn(m[e], -mi[e]) : __fadd_rn(mi[e], -m[e]));
            const float a = up[e] ? d[e] : di[e], b = up[e] ? di[e] : d[e];
            d[e] = !any ? di[e] : __fmaf_rn(a, c[e], b);
            if (!any || up[e]) m[e] = mi[e];
            if (fault == 3) up[e] = false;
        }
        any = true;
    }
};

// Whole rows. grid (KV heads, ceil(T / Rows)), 128 * Rows threads. Part: one step per block, grid (KV heads, T, steps).
// Warps: at least so many warps must fit on a processor, which bounds the registers of a thread. Same bits for all shapes.
template <int Rows, bool Part, int Warps = 16, bool Faulty = false>
__global__ void __launch_bounds__(128 * Rows, Warps / (4 * Rows)) k15_att(const bf16* __restrict__ q, const bf16* __restrict__ kv, const int* __restrict__ pos,
        const int* __restrict__ sel, const int* __restrict__ slot, int ml, const bf16* __restrict__ gate, int ld,
        bf16* __restrict__ out, AttPart* __restrict__ part, int T, int fault) {
    pdl_enter();
    if (!Faulty) fault = 0;                                   // the kernel that is timed holds no fault
    static_assert(!Part || Rows == 1, "one row per block when a row is cut");
    const int warp = threadIdx.x / 32, w = warp % 4, lane = threadIdx.x % 32, gl = lane / 4, h = lane % 4;
    const int G = gridDim.x, kh = blockIdx.x, t = blockIdx.y * Rows + warp / 4;
    __shared__ AttShare share[Rows][2];
    __shared__ int group[Rows][IDX_KBLK];
    int most = 0;                                             // rows of a block advance together: same barriers
#pragma unroll
    for (int r = 0; r < Rows; r++) if (int(blockIdx.y) * Rows + r < T) most = max(most, qsa_count(pos[blockIdx.y * Rows + r] + 1));
    const bool live = t < T;
    const int np = live ? pos[t] + 1 : 0, n = live ? qsa_count(np) : 0;
    const AttKeys key{group[warp / 4], np, np > IDX_DENSE_MAX};
    if (key.sparse)
#pragma unroll
        for (int i = threadIdx.x % 128; i < IDX_KBLK; i += 128) group[warp / 4][i] = sel[size_t(t) * IDX_KBLK + i];
    if (most > IDX_KBLK * IDX_R - 1) __syncthreads();         // same decision for the whole block
    const size_t row = size_t(t) * G + kh;
    if (live) kv += (size_t(slot ? slot[t] : 0) * ml * G + kh) * 512;
    unsigned qb[16][2];
#pragma unroll
    for (int m = 0; m < 16; m++) {
        const uint2 v = live ? *reinterpret_cast<const uint2*>(q + (row * 8 + gl) * 256 + 16 * m + 4 * h) : uint2{0, 0};
        qb[m][0] = v.x; qb[m][1] = v.y;
    }
    Acc sum[4] = {};
    AttFold f; f.any = false; f.m[0] = f.m[1] = f.d[0] = f.d[1] = 0.f;
    const int s0 = Part ? int(blockIdx.z) : 0, s1 = Part ? s0 + 1 : (most + 32 * ATT_STEP - 1) / (32 * ATT_STEP);
#pragma unroll 1
    for (int s = s0; s < s1; s++) {
        AttShare& sh = share[warp / 4][s & 1];                // the other half may still be read by a slower warp
        const int mine = (s * ATT_STEP + w) * 32;
        if (mine < n) att_scores(qb, kv, key, G, mine, min(32, n - mine), lane, sh, w, fault);
        __syncthreads();
#pragma unroll 1
        for (int pc = 0; pc < ATT_STEP; pc++) {
            const int j0 = (s * ATT_STEP + pc) * 32;
            if (j0 >= n) break;
            Acc a[4];
            att_values(kv, key, G, j0, min(32, n - j0), w, lane, sh, pc, a);
            const float mi[2] = {sh.m[pc][2 * h], sh.m[pc][2 * h + 1]}, di[2] = {sh.d[pc][2 * h], sh.d[pc][2 * h + 1]};
            if constexpr (Part) {
                AttPart& o = part[row * ((ATT_MAXP + ATT_STEP - 1) / ATT_STEP) + s];
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    float* y = o.n[pc][2 * h + e] + 64 * w + 8 * gl;
                    *reinterpret_cast<float4*>(y) = make_float4(a[0].v[e], a[0].v[2 + e], a[1].v[e], a[1].v[2 + e]);
                    *reinterpret_cast<float4*>(y + 4) = make_float4(a[2].v[e], a[2].v[2 + e], a[3].v[e], a[3].v[2 + e]);
                    if (w == 0 && gl == 0) { o.m[pc][2 * h + e] = mi[e]; o.d[pc][2 * h + e] = di[e]; }
                }
            } else {
                const bool first = !f.any;
                bool up[2]; float c[2];
                f.add(mi, di, up, c, fault);
#pragma unroll
                for (int k = 0; k < 4; k++)
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const float x = up[i & 1] ? sum[k].v[i] : a[k].v[i], y = up[i & 1] ? a[k].v[i] : sum[k].v[i];
                        sum[k].v[i] = first ? a[k].v[i] : __fmaf_rn(x, c[i & 1], y);
                    }
            }
        }
    }
    if (Part || !live) return;
#pragma unroll
    for (int e = 0; e < 2; e++) {
        const int d0 = 64 * w + 8 * gl;
        const uint4 z = *reinterpret_cast<const uint4*>(gate + size_t(t) * ld + (kh * 8 + 2 * h + e) * 512 + d0);
        const unsigned zz[4] = {z.x, z.y, z.z, z.w};
        unsigned y[4];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const float lo = rb(sum[k].v[e] / f.d[e]) * sigma15(__uint_as_float(zz[k] << 16));
            const float hi = rb(sum[k].v[2 + e] / f.d[e]) * sigma15(__uint_as_float(zz[k] & 0xffff0000u));
            y[k] = pack16(lo, hi);
        }
        *reinterpret_cast<uint4*>(out + (row * 8 + 2 * h + e) * 256 + d0) = uint4{y[0], y[1], y[2], y[3]};
    }
}

// Folds the pieces of a row cut over several blocks, in order. grid (KV heads, T), 256 threads: a thread owns eight
// dimensions of one head.
__global__ void __launch_bounds__(256) k15_att_fold(const AttPart* __restrict__ part, const int* __restrict__ pos,
        const bf16* __restrict__ gate, int ld, bf16* __restrict__ out) {
    pdl_enter();
    const int t = blockIdx.y, kh = blockIdx.x, G = gridDim.x, head = threadIdx.x / 32, d0 = threadIdx.x % 32 * 8;
    const int n = qsa_count(pos[t] + 1), P = (n + 31) / 32;
    const size_t row = size_t(t) * G + kh;
    part += row * ((ATT_MAXP + ATT_STEP - 1) / ATT_STEP);
    float s[8], m = 0.f, d = 0.f;
#pragma unroll 4
    for (int i = 0; i < P; i++) {
        const AttPart& o = part[i / ATT_STEP];
        const float mi = o.m[i % ATT_STEP][head], di = o.d[i % ATT_STEP][head];
        const float4 a = *reinterpret_cast<const float4*>(o.n[i % ATT_STEP][head] + d0), b = *reinterpret_cast<const float4*>(o.n[i % ATT_STEP][head] + d0 + 4);
        const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        if (i == 0) {
#pragma unroll
            for (int k = 0; k < 8; k++) s[k] = v[k];
            m = mi; d = di;
            continue;
        }
        const bool up = mi > m;
        const float c = exp_neg(up ? __fadd_rn(m, -mi) : __fadd_rn(mi, -m));
#pragma unroll
        for (int k = 0; k < 8; k++) s[k] = __fmaf_rn(up ? s[k] : v[k], c, up ? v[k] : s[k]);
        d = __fmaf_rn(up ? d : di, c, up ? di : d);
        if (up) m = mi;
    }
    const uint4 z = *reinterpret_cast<const uint4*>(gate + size_t(t) * ld + (kh * 8 + head) * 512 + d0);
    const unsigned zz[4] = {z.x, z.y, z.z, z.w};
    unsigned y[4];
#pragma unroll
    for (int k = 0; k < 4; k++)
        y[k] = pack16(rb(s[2 * k] / d) * sigma15(__uint_as_float(zz[k] << 16)), rb(s[2 * k + 1] / d) * sigma15(__uint_as_float(zz[k] & 0xffff0000u)));
    *reinterpret_cast<uint4*>(out + (row * 8 + head) * 256 + d0) = uint4{y[0], y[1], y[2], y[3]};
}
}  // namespace v15

// Wide certified LM head (QE_LAZY_WIDE, off by default): decode steps of 64 to 192 rows.
// The 6-bit copy of the head (Q6W) and an 8-bit image of the activations give, for every (vocabulary row r, token
// row t), a bf16 number ub[r][t] that is >= the bf16-rounded reference logit. It only discards tokens; every logit
// that is used is recomputed from the BF16 weights in the order of k_pgemv. Bound: docs/TETE-LARGE-BORNE.md.
//   quant    x -> x^ (s8, one fp32 scale per 32 columns), X >= |x|, D >= |x - x^|
//   sweep    one read of the 6-bit copy for all rows: integer products, ub, best candidate of each 128 tokens
//   anchor   2 kmax + 2 candidates per row and rank, exact logits, one exchange for all rows
//   thr      k-th largest exact logit (bf16) among the anchors of both ranks
//   survive  tokens with !(ub < thr): list per row, and list (token, 64 token rows) for the exact pass
//   exact    BF16 logits of the survivors
//   select   per row, the 32 best survivors in sparse32's order (argmax for greedy rows), and the rank's status
// Integer mma: PTX ISA 9.7.16.5.14, "mma.sync.aligned.shape.row.col{.satfinite}.s32.atype.btype.s32", shape
// m16n8k32, types u8/s8, sm_80 or higher, s32 accumulation (exact: |sum| <= 32 * 32 * 127); fragments 9.7.16.5.10.
#pragma once
#include "lwide_math.hpp"

constexpr int LW_MAX = 192;       // token rows
constexpr int LW_NB = 1024;       // blocks of 128 vocabulary rows
constexpr int LW_AM = 2 * QC + 2; // most anchors per row and rank
static_assert(LW_K == H && LW_MAX % 64 == 0);
// The bound covers temperature, top-k, top-p and drafts. A penalty or a mask must be applied to ub, to the anchors
// and to the exact logits alike, before the threshold: a new field here must be examined first.
static_assert(sizeof(SampleParams) == 24, "QE_LAZY_WIDE: review the filter before adding a sampling parameter");

struct LWide {
    int cap = 0, rows = 0;              // survivors kept per row, local vocabulary rows
    const float *E = nullptr, *G = nullptr;
    uint2* xq; float2* xs; float *X, *D;
    bf16* ub; unsigned* bm; int* rk; int* anch; float *xa, *thr;
    int* cnt;                           // [0] status, [1] entries, [2 + t] survivors of row t
    int* list; unsigned* uidx; unsigned long long* umask;
    float* pairs;                       // [rows + 1][64]
};

__global__ void k_lw_quant(const bf16* __restrict__ x, int T, int n8, signed char* __restrict__ xq, float* __restrict__ xs,
                           float* __restrict__ X, float* __restrict__ D, int* status) { pdl_enter();
    __shared__ float sh[32];
    const int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;  // 256 threads, 8 * n8 blocks
    float sx = 0.f, sd = 0.f;
#pragma unroll 1
    for (int g = warp; g < LW_G; g += 8) {
        const float v = t < T ? b2f(x[(size_t)t * H + g * 32 + lane]) : 0.f;
        const float s = lw_xscale(warp_max(fabsf(v)));  // a NaN is ignored here and seen by the norms
        const int n = lw_xint(v, s);
        const float d = lw_xres(v, s, n);
        xq[lw_x_byte(t, g, lane, n8)] = (signed char)n;
        if (lane == 0) xs[lw_x_scale(t, g, n8)] = s;
        sx = lw_square(sx, v); sd = lw_square(sd, d);
    }
    sx = lw_norm_up(block_sum(sx, sh));
    __syncthreads();
    sd = lw_norm_up(block_sum(sd, sh));
    if (threadIdx.x == 0) {
        X[t] = sx; D[t] = sd;
        if (!lw_certified(sx, sd)) atomicOr(status, LW_UNCERTIFIED);
    }
}

__device__ __forceinline__ void lw_mma(int (&d)[4], const unsigned (&a)[4], uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(0), "r"(0), "r"(0), "r"(0));
}
// N8 * 8 token rows, 16 vocabulary rows per warp, 128 per block; grid = blocks of the vocabulary.
// Lane l: vocabulary rows l/4 and l/4 + 8 of the warp; in every group of 8 token rows, rows 2 (l%4) and 2 (l%4) + 1.
template <int N8>
__global__ void __launch_bounds__(256) k_lw_sweep(Q6W W, const uint2* __restrict__ xq, const float2* __restrict__ xs,
        const float* __restrict__ X, const float* __restrict__ D, const float* __restrict__ E, const float* __restrict__ G,
        float fault, bf16* __restrict__ ub, unsigned* __restrict__ bm) { pdl_enter();
    constexpr int P = 8 * N8;
    __shared__ unsigned mx[8][P];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, gid = lane >> 2, c = lane & 3;
    const int first = 16 * warp + gid, row0 = blockIdx.x * LW_BLOCK + first;
    float acc[N8][4];
#pragma unroll
    for (int n = 0; n < N8; n++)
#pragma unroll
        for (int i = 0; i < 4; i++) acc[n][i] = 0.f;
#pragma unroll 1
    for (int g = 0; g < LW_G; g++) {
        unsigned a[4]; float sw[2];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int r = row0 + 8 * h;
            a[h] = a[2 + h] = 0; sw[h] = 0.f;
            if (r < W.rows) {
                const unsigned long long* q = W.q + ((size_t)r * LW_G + g) * 3;
                const unsigned long long w0 = __ldg(q), w1 = __ldg(q + 1), w2 = __ldg(q + 2);
                a[h] = lw_quad(w0, w1, w2, c); a[2 + h] = lw_quad(w0, w1, w2, 4 + c);
                sw[h] = b2f(W.sc[(size_t)r * LW_G + g]);
            }
        }
#pragma unroll
        for (int n = 0; n < N8; n++) {
            int d[4];
            lw_mma(d, a, __ldg(xq + (g * N8 + n) * 32 + lane));
            const float2 s = __ldg(xs + (g * N8 + n) * 4 + c);
            acc[n][0] = lw_step(d[0], sw[0], s.x, acc[n][0]);
            acc[n][1] = lw_step(d[1], sw[0], s.y, acc[n][1]);
            acc[n][2] = lw_step(d[2], sw[1], s.x, acc[n][2]);
            acc[n][3] = lw_step(d[3], sw[1], s.y, acc[n][3]);
        }
    }
    float e[2], q[2];
#pragma unroll
    for (int h = 0; h < 2; h++) { const int r = row0 + 8 * h; const bool in = r < W.rows; e[h] = in ? E[r] * fault : 0.f; q[h] = in ? G[r] * fault : 0.f; }
#pragma unroll
    for (int n = 0; n < N8; n++) {
        const int t = 8 * n + 2 * c;
        const float2 xx = *reinterpret_cast<const float2*>(X + t), dd = *reinterpret_cast<const float2*>(D + t);
        unsigned best[2] = {0u, 0u};
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int r = row0 + 8 * h;
            if (r >= W.rows) continue;
            const bf16 v0 = f2b(lw_upper(acc[n][2 * h], e[h], xx.x, q[h], dd.x)), v1 = f2b(lw_upper(acc[n][2 * h + 1], e[h], xx.y, q[h], dd.y));
            const unsigned b0 = __bfloat16_as_ushort(v0), b1 = __bfloat16_as_ushort(v1);
            *reinterpret_cast<unsigned*>(ub + (size_t)r * P + t) = b0 | (b1 << 16);
            const unsigned id = first + 8 * h;
            best[0] = max(best[0], (lw_code16(b0) << 16) | id); best[1] = max(best[1], (lw_code16(b1) << 16) | id);
        }
#pragma unroll
        for (int j = 0; j < 2; j++) {
#pragma unroll
            for (int o = 4; o < 32; o <<= 1) best[j] = max(best[j], __shfl_xor_sync(0xffffffffu, best[j], o));
            if (gid == 0) mx[warp][t + j] = best[j];
        }
    }
    __syncthreads();
    const int t = threadIdx.x;
    if (t < P) {
        unsigned m = 0;
#pragma unroll
        for (int w = 0; w < 8; w++) m = max(m, mx[w][t]);
        bm[(size_t)t * gridDim.x + blockIdx.x] = m;
    }
}

// Anchors of row t (one block per row): the am best of the nb block candidates. Any set of distinct tokens is valid.
__global__ void __launch_bounds__(1024) k_lw_anchor(const unsigned* __restrict__ bm, int nb, int am, int* __restrict__ anch) { pdl_enter();
    __shared__ unsigned sv[LW_NB];
    const int t = blockIdx.x, i = threadIdx.x;
    if (i < nb) sv[i] = bm[(size_t)t * nb + i];
    __syncthreads();
    if (i >= nb) return;
    const unsigned v = sv[i];
    int rank = 0;
    for (int j = 0; j < nb; j++) rank += sv[j] > v || (sv[j] == v && j < i);
    if (rank < am) anch[t * am + rank] = i * LW_BLOCK + int(v & 0xFFFFu);
}

// Packed weights of one vocabulary row held by a warp, then the products of up to four token rows: per row exactly
// k_pgemv's operations (lane l takes weights 8 (l + 32 i), nested fmaf pairs in order, the row's escapes, warp_sum).
struct LwRow { uint2 s[H / 256]; uint32_t n[H / 256]; };
__device__ __forceinline__ void lw_load(const PW& W, int row, int lane, LwRow& p) {
    const uint2* s2 = reinterpret_cast<const uint2*>(W.sm + (size_t)row * H);
    const uint32_t* n4 = reinterpret_cast<const uint32_t*>(W.nb + (size_t)row * (H / 2));
#pragma unroll
    for (int i = 0; i < H / 256; i++) { p.s[i] = __ldg(s2 + lane + 32 * i); p.n[i] = __ldg(n4 + lane + 32 * i); }
}
template <int M>
__device__ __forceinline__ void lw_exact(const PW& W, int row, int lane, const LwRow& p, const bf16* x, const int (&tok)[M], int m, float (&acc)[M]) {
#pragma unroll
    for (int j = 0; j < M; j++) acc[j] = 0.f;
#pragma unroll
    for (int i = 0; i < H / 256; i++) {
        float w[8];
        x12_unpack8(p.s[i], p.n[i], W.base, w);
#pragma unroll
        for (int j = 0; j < M; j++) if (j < m) {
            const uint4 xv = reinterpret_cast<const uint4*>(x + (size_t)tok[j] * H)[lane + 32 * i];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int q = 0; q < 4; q++) { const float2 b = __bfloat1622float2(xp[q]); acc[j] = fmaf(w[2 * q], b.x, fmaf(w[2 * q + 1], b.y, acc[j])); }
        }
    }
    for (int e = W.rp[row] + lane; e < W.rp[row + 1]; e += 32) {
        const uint32_t v = W.es[e];
#pragma unroll
        for (int j = 0; j < M; j++) if (j < m) acc[j] = fmaf(x12_escape_value(v), b2f(x[(size_t)tok[j] * H + (v >> 16)]), acc[j]);
    }
#pragma unroll
    for (int j = 0; j < M; j++) if (j < m) acc[j] = warp_sum(acc[j]);
}
// One warp per anchor: xa[i] = reference logit of token anch[i] in row i / am.
__global__ void __launch_bounds__(256) k_lw_anchor_exact(PW W, const bf16* __restrict__ x, const int* __restrict__ anch, int n, int am, float* __restrict__ xa) { pdl_enter();
    const int i = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= n) return;
    LwRow p; lw_load(W, anch[i], lane, p);
    const int tok[1] = {i / am}; float acc[1];
    lw_exact<1>(W, anch[i], lane, p, x, tok, 1, acc);
    if (lane == 0) xa[i] = acc[0];
}
// thr[t] = rk[t]-th largest bf16 logit among the anchors of every rank (xa: [ranks][rows][am]).
__global__ void __launch_bounds__(256) k_lw_thr(const float* __restrict__ xa, int ranks, int T, int am, const int* __restrict__ rk, float* __restrict__ thr) { pdl_enter();
    __shared__ float sv[8 * LW_AM];
    const int t = blockIdx.x, n = ranks * am;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sv[i] = rb(xa[((size_t)(i / am) * T + t) * am + i % am]);
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        int rank = 0;
        for (int j = 0; j < n; j++) rank += sv[j] > sv[i] || (sv[j] == sv[i] && j < i);
        if (rank == rk[t] - 1) thr[t] = sv[i];
    }
}

// One thread per vocabulary row. A list that is full sets the status; nothing is ever dropped silently.
__global__ void __launch_bounds__(256) k_lw_survive(const bf16* __restrict__ ub, int P, int n, int T, const float* __restrict__ thr, int cap,
        int* __restrict__ cnt, int* __restrict__ list, unsigned* __restrict__ uidx, unsigned long long* __restrict__ umask) { pdl_enter();
    __shared__ float th[LW_MAX];
    for (int i = threadIdx.x; i < T; i += blockDim.x) th[i] = thr[i];
    __syncthreads();
    const int r = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    const unsigned below = (1u << lane) - 1u;
#pragma unroll 1
    for (int w = 0; w * 64 < T; w++) {
        const int m = min(64, T - w * 64);
        unsigned lo = 0, hi = 0;
        if (r < n) {
            const uint4* p = reinterpret_cast<const uint4*>(ub + (size_t)r * P + w * 64);
#pragma unroll 1
            for (int q = 0; q * 8 < m; q++) {
                const uint4 v = p[q];
                const bf16* b = reinterpret_cast<const bf16*>(&v);
                unsigned k = 0;
#pragma unroll
                for (int j = 0; j < 8; j++) if (q * 8 + j < m && lw_keep(b2f(b[j]), th[w * 64 + q * 8 + j])) k |= 1u << j;
                if (q < 4) lo |= k << (8 * q); else hi |= k << (8 * (q - 4));
            }
        }
        const unsigned long long mine = lo | ((unsigned long long)hi << 32);
        unsigned long long any = __reduce_or_sync(0xffffffffu, lo) | ((unsigned long long)__reduce_or_sync(0xffffffffu, hi) << 32);
        const unsigned rows = __ballot_sync(0xffffffffu, mine != 0);
        for (; any; any &= any - 1) {
            const int j = __ffsll(any) - 1, t = w * 64 + j;
            const bool keep = (mine >> j) & 1;
            const unsigned bal = __ballot_sync(0xffffffffu, keep);
            int base = 0;
            if (lane == 0) base = atomicAdd(&cnt[2 + t], __popc(bal));
            base = __shfl_sync(0xffffffffu, base, 0);
            if (keep) {
                const int at = base + __popc(bal & below);
                if (at < cap) list[(size_t)t * cap + at] = r; else atomicOr(&cnt[0], LW_OVERFLOW);
            }
        }
        if (rows) {  // at most n * ceil(T / 64) entries: the list cannot overflow
            int base = 0;
            if (lane == 0) base = atomicAdd(&cnt[1], __popc(rows));
            base = __shfl_sync(0xffffffffu, base, 0);
            if (mine) { const int at = base + __popc(rows & below); uidx[at] = unsigned(r) | (unsigned(w) << 24); umask[at] = mine; }
        }
    }
}
// lg[t][r] = reference logit of every survivor; the other elements are not written.
__global__ void __launch_bounds__(256) k_lw_exact(PW W, const bf16* __restrict__ x, const int* __restrict__ cnt, const unsigned* __restrict__ uidx,
                                                  const unsigned long long* __restrict__ umask, float* __restrict__ lg, int ld, int flip) { pdl_enter();
    if (cnt[0]) return;  // the whole step takes the full head
    const int lane = threadIdx.x & 31, total = cnt[1];
    for (int i = blockIdx.x * 8 + (threadIdx.x >> 5); i < total; i += gridDim.x * 8) {
        const int row = uidx[i] & 0xFFFFFFu, t0 = (uidx[i] >> 24) * 64;
        LwRow p; lw_load(W, row, lane, p);
        for (unsigned long long mk = umask[i]; mk;) {
            int tok[4] = {}, m = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) if (mk) { tok[j] = t0 + __ffsll(mk) - 1; mk &= mk - 1; m++; }
            float acc[4];
            lw_exact<4>(W, row, lane, p, x, tok, m, acc);
            if (flip && i == 0 && tok[0] == t0 + __ffsll(umask[0]) - 1) acc[0] = __uint_as_float(__float_as_uint(acc[0]) ^ 1u);  // test only
            if (lane == 0) for (int j = 0; j < m; j++) lg[(size_t)tok[j] * ld + row] = acc[j];
        }
    }
}
// Rows 0..T-1: 32 score/id pairs in sparse32's order (greedy rows: pair 0 = argmax as k_argmax_local). Row T: status.
__global__ void k_lw_select(const float* lg, int width, int base, int T, const SampleParams* params, const int* list, int cap, const int* cnt, float* pairs) { pdl_enter();
    static_assert(QC == 32);
    using Sort = cub::BlockRadixSort<SparseKey, 256, 4>;
    __shared__ union { typename Sort::TempStorage sort; struct { float v[256]; int i[256]; } mx; } sh;
    const int t = blockIdx.x, tid = threadIdx.x, st = cnt[0];
    float* out = pairs + (size_t)t * 64;
    if (t == T || st) {  // finite place holders: this step is computed again
        if (tid < 32) { out[2 * tid] = t == T ? float(st) : -float(tid); out[2 * tid + 1] = float(VOCAB + base + tid); }
        return;
    }
    const int n = cnt[2 + t];
    list += (size_t)t * cap; lg += (size_t)t * width;
    if (params[t].temperature <= 0.f) {
        float b = -INFINITY; int bi = VOCAB;
        for (int i = tid; i < n; i += 256) { const int id = list[i]; const float v = rb(lg[id]); if (v > b || (v == b && id < bi)) { b = v; bi = id; } }
        sh.mx.v[tid] = b; sh.mx.i[tid] = bi;
        __syncthreads();
        for (int o = 128; o; o >>= 1) {
            if (tid < o) { const float v = sh.mx.v[tid + o]; const int i = sh.mx.i[tid + o];
                if (v > sh.mx.v[tid] || (v == sh.mx.v[tid] && i < sh.mx.i[tid])) { sh.mx.v[tid] = v; sh.mx.i[tid] = i; } }
            __syncthreads();
        }
        if (tid < 32) { out[2 * tid] = tid ? -INFINITY : sh.mx.v[0]; out[2 * tid + 1] = float(tid ? VOCAB + base + tid : base + sh.mx.i[0]); }
        return;
    }
    const float inv = 1.f / params[t].temperature;
    SparseKey carry = 0;
    for (int start = 0; start < n; start += 992) {  // 32 retained + 992 new keys per sort, as sparse32
        SparseKey keys[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int p = j * 256 + tid - 32, i = start + p;
            keys[j] = p < 0 ? carry : (i < n ? dense_key(lg, list[i], inv, base) : 0);
        }
        Sort(sh.sort).SortDescendingBlockedToStriped(keys);
        carry = keys[0];
        __syncthreads();
    }
    if (tid < 32) {
        const unsigned k = unsigned(carry >> 32);
        out[2 * tid] = carry ? __uint_as_float((k & 0x80000000u) ? k ^ 0x80000000u : ~k) : -INFINITY;
        out[2 * tid + 1] = float(carry ? int(~unsigned(carry)) : VOCAB + base + tid);
    }
}
// Greedy rows of the gathered pairs [2][T + 1][64], and both statuses in out[2 T], out[2 T + 1].
__global__ void k_lw_finish(const float* pairs, int T, const SampleParams* params, int* out) { pdl_enter();
    const int t = threadIdx.x;
    const float *a = pairs + (size_t)t * 64, *b = a + (size_t)(T + 1) * 64;
    if (t == T) { out[2 * T] = int(a[0]); out[2 * T + 1] = int(b[0]); }
    if (t < T && params[t].temperature <= 0.f) { out[2 * t] = int(b[0] > a[0] || (b[0] == a[0] && b[1] < a[1]) ? b[1] : a[1]); out[2 * t + 1] = 0; }
}
// Test: every (row, token) against the full head computed by gemv. lg was filled with 0xFF bytes before the exact pass.
// bad: [0] kept logits with other bits, [1] dropped tokens that reach the threshold, [2] reference above its upper value,
// [3] kept elements, [4] anchors with other bits (k_lw_check_anchor), [5..6] one failing (row, token).
// reach[t]: tokens of this rank whose full logit is >= thr[t]; over both ranks at least k, or the threshold is too high.
__global__ void k_lw_check(const float* lg, const float* full, int ld, int n, int T, const bf16* ub, int P, const float* thr, int* bad, int* reach) { pdl_enter();
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    int kept = 0;
    for (int t = 0; t < T; t++) {
        const unsigned v = __float_as_uint(lg[(size_t)t * ld + r]);
        const float w = full[(size_t)t * ld + r];
        int e = -1;
        if (!(rb(w) <= b2f(ub[(size_t)r * P + t]))) e = 2;
        if (v == 0xFFFFFFFFu) { if (!(rb(w) < thr[t])) e = 1; }
        else { kept++; if (v != __float_as_uint(w)) e = 0; }
        if (rb(w) >= thr[t]) atomicAdd(&reach[t], 1);
        if (e >= 0) { atomicAdd(&bad[e], 1); bad[5] = t; bad[6] = r; }
    }
    if (kept) atomicAdd(&bad[3], kept);
}
// Test: this rank's n anchor logits (row i / am) against the full head. The exchange adds +0, which turns -0 into +0.
__global__ void k_lw_check_anchor(const float* xa, const int* anch, int n, int am, const float* full, int ld, int* bad) { pdl_enter();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float a = xa[i], b = full[(size_t)(i / am) * ld + anch[i]];
        if (__float_as_uint(a) != __float_as_uint(b) && !(a == 0.f && b == 0.f)) { atomicAdd(&bad[4], 1); bad[5] = i / am; bad[6] = anch[i]; }
    }
}

#ifndef LW_KERNELS_ONLY  // tests/lwide_kernel_test.cpp runs the kernels above on the CPU
static void lw_alloc(LWide& w, int rows, int cap) {
    auto get = [](auto*& p, size_t n) { void* q; CK(cudaMalloc(&q, n * sizeof(*p))); CK(cudaMemset(q, 0, n * sizeof(*p))); p = static_cast<std::remove_reference_t<decltype(p)>>(q); };
    w.rows = rows; w.cap = cap;
    get(w.xq, (size_t)LW_G * LW_MAX / 8 * 32); get(w.xs, (size_t)LW_G * LW_MAX / 2); get(w.X, LW_MAX); get(w.D, LW_MAX);
    get(w.ub, (size_t)rows * LW_MAX); get(w.bm, (size_t)LW_NB * LW_MAX); get(w.rk, LW_MAX); get(w.anch, LW_MAX * LW_AM);
    get(w.xa, (size_t)2 * LW_MAX * LW_AM + 8); get(w.thr, LW_MAX); get(w.cnt, LW_MAX + 2); get(w.list, (size_t)LW_MAX * cap);
    get(w.uidx, (size_t)rows * (LW_MAX / 64)); get(w.umask, (size_t)rows * (LW_MAX / 64)); get(w.pairs, (size_t)(LW_MAX + 1) * 64);
}
static int lw_tiles(int T) { return (T + 63) / 64 * 8; }   // N8: 8, 16 or 24
static int lw_blocks(int rows) { return (rows + LW_BLOCK - 1) / LW_BLOCK; }
// First half: everything before the exchange of the anchors (written at xa + part).
static void lw_filter(const LWide& w, const Q6W& q6, const PW& head, const bf16* x, int T, int am, size_t part, float fault, cudaStream_t st) {
    const int n8 = lw_tiles(T), nb = lw_blocks(w.rows), own = T * am;
    CK(cudaMemsetAsync(w.cnt, 0, (LW_MAX + 2) * sizeof(int), st));
    // plain launches after a memory operation or an exchange, dependent launches between kernels
    k_lw_quant<<<8 * n8, 256, 0, st>>>(x, T, n8, reinterpret_cast<signed char*>(w.xq), reinterpret_cast<float*>(w.xs), w.X, w.D, w.cnt);
    auto sweep = n8 == 8 ? k_lw_sweep<8> : n8 == 16 ? k_lw_sweep<16> : k_lw_sweep<24>;
    pdl_launch(sweep, nb, 256, 0, st, q6, w.xq, w.xs, w.X, w.D, w.E, w.G, fault, w.ub, w.bm);
    pdl_launch(k_lw_anchor, T, 1024, 0, st, w.bm, nb, am, w.anch);
    pdl_launch(k_lw_anchor_exact, (own + 7) / 8, 256, 0, st, head, x, w.anch, own, am, w.xa + part);
}
// Second half: threshold, survivors, their exact logits (lg), the rank's candidates (w.pairs).
static void lw_finish(const LWide& w, const PW& head, const bf16* x, int T, int am, int ranks, int base, const SampleParams* params, float* lg, int flip, cudaStream_t st) {
    k_lw_thr<<<T, 256, 0, st>>>(w.xa, ranks, T, am, w.rk, w.thr);
    pdl_launch(k_lw_survive, (w.rows + 255) / 256, 256, 0, st, w.ub, 8 * lw_tiles(T), w.rows, T, w.thr, w.cap, w.cnt, w.list, w.uidx, w.umask);
    pdl_launch(k_lw_exact, 96, 256, 0, st, head, x, w.cnt, w.uidx, w.umask, lg, w.rows, flip);
    pdl_launch(k_lw_select, T + 1, 256, 0, st, lg, w.rows, base, T, params, w.list, w.cap, w.cnt, w.pairs);
}
#endif

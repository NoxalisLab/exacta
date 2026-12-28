// QE_HEAD_COUNT=N (C5, counting only; 0 = off, the default): every N-th wide sampled step also measures how many logits a
// certified low-precision filter would have to recompute at that width. Nothing is served from it: the full head has
// already computed every logit and the tokens are already selected. It answers one question before any new kernel is
// written: survivors per row at 64, 128 and 192 rows.
//   approximation   the 6-bit copy of the head times the exact activation (k_q6_rows, the solo lazy head's pre-pass)
//   threshold       the lazy head's own: k-th largest exact logit among 2k + 2 anchors per rank (k_head_anchor,
//                   k_head_thr), with the anchors' exact logits read from the full head
//   survivor        rb(approx + bound) >= threshold, for four bounds on |full - approx|:
//     cert          e[r] |x|, the bound in service today (4/6-bit copy, exact activations)
//     cert x F      the same times F = QE_HEAD_COUNT_WIDEN (default 2, at least 1)
//     int8          cert + |w^[r]| |x - x^|, x^ = x in 8 bits per group of 32 columns: the extra term of an s8 x s8 product
//     int8 x F      the same times F
// A later s8 kernel would centre its approximation elsewhere inside the int8 bound; the count per row is what the
// bound's width gives, not a prediction for each token. "missed" counts tokens whose exact logit reaches the threshold
// and that the certified bound drops: it must stay 0. Counts are per rank, i.e. over half of the vocabulary.
// Steps below QE_HEAD_COUNT_MIN rows (default 64), with greedy rows or with several top_k are skipped, and said so.
// Both ranks need the same values (one exchange per 32 rows). Changes no result; costs time on the counted steps, which
// therefore teach nothing to the row policy (g_step_extra) and carry extra=1 in SATROW. Their milliseconds, and any
// throughput read while this is on, are not those of a normal server.
#pragma once
// This step also counted or checked something (QE_HEAD_COUNT, QE_SEL_FILTER=2, QE_ROUTER_SPLIT=2, QE_GDN_DEFER_CHECK, QE_HC_PARTS_CHECK, QE_MOE_PLAN_CHECK, QE_WAVES_CHECK): its time is not a normal step's.
static bool g_step_extra = false;

constexpr int HC_B = 4;  // bounds
static struct {
    float *y = nullptr, *dx, *xn, *xa, *thr; int *uidx, *ucount, *nsurv, *cnt, *h; unsigned* umask;
} g_hq;
static unsigned long long g_hq_seen = 0, g_hq_done = 0, g_hq_skip = 0;

// |x - x^| of each row, x^ = s n, s = max|x| / 127 over 32 columns, n = rint(x / s); a little upward. grid rows, 64 threads.
__global__ void k_count_dx(const bf16* __restrict__ x, float* __restrict__ out) {
    static_assert(H == 64 * 32);
    __shared__ float part[64];
    const bf16* g = x + (size_t)blockIdx.x * H + threadIdx.x * 32;
    float mx = 0.f, s2 = 0.f;
    for (int i = 0; i < 32; i++) mx = fmaxf(mx, fabsf(b2f(g[i])));
    const float s = mx / 127.f;
    if (s > 0.f) for (int i = 0; i < 32; i++) { const float v = b2f(g[i]), d = fmaf(-s, rintf(v / s), v); s2 += d * d; }
    part[threadIdx.x] = s2;
    __syncthreads();
    if (threadIdx.x == 0) { for (int i = 1; i < 64; i++) s2 += part[i]; out[blockIdx.x] = sqrtf(s2) * 1.0001f; }
}
// exact logits of the anchors of rows 0..c-1. grid c, 128 threads.
__global__ void k_count_anchor(const float* __restrict__ full, int ld, int m, const int* __restrict__ uidx, float* __restrict__ out) {
    const int i = threadIdx.x, t = blockIdx.x;
    if (i < m) out[t * m + i] = full[(size_t)t * ld + uidx[t * m + i]];
}
// cnt: [c][HC_B] survivors per row, then [HC_B] tokens kept by at least one row of the pass, then missed tokens.
// One thread per vocabulary row, 256 per block.
__global__ void k_count_survive(const float* __restrict__ approx, const float* __restrict__ full, int ld, int n, int c, const float* __restrict__ e,
                                const float* __restrict__ wh, const float* __restrict__ xn, const float* __restrict__ dx,
                                const float* __restrict__ thr, float widen, int* __restrict__ cnt) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
    const bool in = r < n;
    const float er = in ? e[r] : 0.f, wr = in ? wh[r] : 0.f;
    unsigned any = 0;
    for (int t = 0; t < c; t++) {
        const float a = in ? approx[(size_t)t * ld + r] : 0.f, x1 = xn[t] * 1.0001f;
        const float b0 = er * x1, b1 = b0 + wr * dx[t];
        const bool k[HC_B] = {in && rb(fmaf(er, x1, a)) >= thr[t],  // k_head_survive's test
                              in && rb(a + widen * b0) >= thr[t], in && rb(a + b1) >= thr[t], in && rb(a + widen * b1) >= thr[t]};
#pragma unroll
        for (int j = 0; j < HC_B; j++) {
            const unsigned bal = __ballot_sync(0xffffffffu, k[j]);
            if (lane == 0 && bal) atomicAdd(&cnt[t * HC_B + j], __popc(bal));
            any |= unsigned(k[j]) << j;
        }
        if (in && !k[0] && rb(full[(size_t)t * ld + r]) >= thr[t]) atomicAdd(&cnt[c * HC_B + HC_B], 1);
    }
#pragma unroll
    for (int j = 0; j < HC_B; j++) {
        const unsigned bal = __ballot_sync(0xffffffffu, (any >> j) & 1);
        if (lane == 0 && bal) atomicAdd(&cnt[c * HC_B + j], __popc(bal));
    }
}

struct HeadCountStats { std::vector<int> v[HC_B]; double sum[HC_B] = {}, uni[HC_B] = {}; long rows = 0, passes = 0, steps = 0, missed = 0; };
static std::map<int, HeadCountStats> g_hq_stats;  // by rows of the step, rounded up to 32
static void head_count_print() {
    static const char* name[HC_B] = {"cert", "cert*F", "int8", "int8*F"};
    for (auto& kv : g_hq_stats) {
        auto& s = kv.second;
        fprintf(stderr, "rank %d HEAD_COUNT rows<=%d steps=%ld rows=%ld of %d local tokens, F=%.3g, missed=%ld:", g_rank, kv.first, s.steps, s.rows, VL(), g_head_count_f, s.missed);
        for (int j = 0; j < HC_B; j++) {
            std::vector<int> v = s.v[j]; std::sort(v.begin(), v.end());
            auto q = [&](double f) { return v.empty() ? 0 : v[std::min(v.size() - 1, (size_t)(f * v.size()))]; };
            fprintf(stderr, " %s mean=%.0f p50=%d p90=%d p99=%d max=%d union32=%.0f%s", name[j], s.sum[j] / std::max(1L, s.rows), q(0.5), q(0.9), q(0.99),
                    v.empty() ? 0 : v.back(), s.uni[j] / std::max(1L, s.passes), j + 1 < HC_B ? " |" : "\n");
        }
    }
}
// After the selection of a step (host already synchronised): rows 0..r-1 of s.logits are the full head's.
static void head_count(const Scratch& s, int r, const std::vector<SampleParams>& sp, cudaStream_t st) {
    if (r < g_head_count_min) return;
    const int k = sp[0].top_k;
    bool ok = !s.lazy && k >= 1 && k <= g_lazy_kmax && r <= s.logit_rows && !g_no_comm;
    for (int i = 0; i < r && ok; i++) ok = sp[i].temperature > 0.f && sp[i].top_k == k;
    if (!ok) {
        ++g_hq_skip;
        if (!(g_hq_skip & (g_hq_skip - 1))) fprintf(stderr, "rank %d HEAD_COUNT %llu wide steps skipped so far (greedy rows, several top_k, or lazy head in use)\n", g_rank, g_hq_skip);
        return;
    }
    if (g_hq_seen++ % g_head_count) return;
    g_step_extra = true;
    const Model& m = *g_model;
    const int am = 2 * k + 2, W = g_world, ld = VL();
    if (!g_hq.y) {
        g_hq.y = dalloc<float>((size_t)HEAD_ROWS * ld); g_hq.dx = dalloc<float>(HEAD_ROWS); g_hq.xn = dalloc<float>(HEAD_ROWS);
        g_hq.xa = dalloc<float>((size_t)W * HEAD_ROWS * HEAD_AM); g_hq.thr = dalloc<float>(HEAD_ROWS);
        g_hq.uidx = dalloc<int>(HEAD_ROWS * HEAD_AM); g_hq.umask = dalloc<unsigned>(HEAD_ROWS * HEAD_AM);
        g_hq.ucount = dalloc<int>(1); g_hq.nsurv = dalloc<int>(HEAD_ROWS); g_hq.cnt = dalloc<int>(HEAD_ROWS * HC_B + HC_B + 1);
        CK(cudaMallocHost(&g_hq.h, (HEAD_ROWS * HC_B + HC_B + 1) * 4));
    }
    HeadCountStats& q = g_hq_stats[(r + 31) / 32 * 32];
    for (int a = 0; a < r; a += HEAD_ROWS) {
        const int c = std::min(HEAD_ROWS, r - a), words = c * HC_B + HC_B + 1;
        const bf16* x = s.u + (size_t)a * H; const float* full = s.logits + (size_t)a * ld;
        float* own = g_hq.xa + (size_t)(W > 1 ? g_rank : 0) * c * am;
        head_prepass(m, 6, x, g_hq.y, c, st);
        k_rownorm<<<c, 256, 0, st>>>(x, g_hq.xn);
        k_count_dx<<<c, 64, 0, st>>>(x, g_hq.dx);
        k_head_anchor<<<c, 1024, 0, st>>>(g_hq.y, ld, ld, am, g_hq.uidx, g_hq.umask, g_hq.ucount);
        k_count_anchor<<<c, 128, 0, st>>>(full, ld, am, g_hq.uidx, own);
        if (W > 1) NC(ncclAllGather(own, g_hq.xa, (size_t)c * am, ncclFloat, g_comm, st));
        k_head_thr<<<c, 256, 0, st>>>(g_hq.xa, W, c, am, k, g_hq.thr, g_hq.nsurv, g_hq.ucount);
        CK(cudaMemsetAsync(g_hq.cnt, 0, words * 4, st));
        k_count_survive<<<(ld + 255) / 256, 256, 0, st>>>(g_hq.y, full, ld, ld, c, m.lm_rn6, m.lm_wh6, g_hq.xn, g_hq.dx, g_hq.thr, g_head_count_f, g_hq.cnt);
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(g_hq.h, g_hq.cnt, words * 4, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
        for (int j = 0; j < HC_B; j++) {
            for (int t = 0; t < c; t++) { const int v = g_hq.h[t * HC_B + j]; q.sum[j] += v; if (q.v[j].size() < ((size_t)1 << 20)) q.v[j].push_back(v); }
            q.uni[j] += g_hq.h[c * HC_B + j];
        }
        q.missed += g_hq.h[c * HC_B + HC_B]; q.rows += c; q.passes++;
    }
    q.steps++;
    if (!(++g_hq_done & (g_hq_done - 1)) || g_hq_done % 64 == 0) head_count_print();
}

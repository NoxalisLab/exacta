// QE_DRAW_STATS=N (default 0): what the sampler's known random number would tell the draft head, at every draft depth,
// under the served row policy (7, 8 or 9). COUNTING ONLY: drafts, plans, tokens and RNG are those of the option off.
//
// The token of a position is F_p^-1(u), u = second Philox number of (seed, position) (sampling.cuh). u is known before
// the draft is chosen. After each MTP pass this reads the head's 32 best tokens (k_topk_local, one more exchange),
// filters them as the sampler would, and walks them with that same u (k_draw_probe). When the target has spoken, each
// depth counts: argmax right (the draft served today), walk right (QE_COUPLED_DRAFTS=2, which this policy refuses),
// and argmax right when u falls inside or outside q1. Depth j counts only when the j-1 drafts before it were right. A
// draft proposed and not verified still counts when the next token is known (the bonus token).
// The extra work is not charged to the cost tables. Every N steps, one line per depth and per rank: both ranks compute
// the same numbers from the same gathered lists. QE_DRAW_TRACE=FILE (rank 0): one CSV line per observation, read by
// tools/draw_table.py (best rank given q1, q2, q3 and u). Both ranks must run with the same value.
#pragma once
#include "drawcount.hpp"
static_assert(DRAW_K == QC);
static int g_draw_stats = getenv("QE_DRAW_STATS") ? std::max(0, atoi(getenv("QE_DRAW_STATS"))) : 0;

// One thread per row. Same order, filters and walk as k_draft_pick and k_sample.
__global__ void k_draw_probe(const float* __restrict__ g, int W, int n, const SampleParams* __restrict__ sps,
                             const int* __restrict__ pos, DrawObs* __restrict__ out) { pdl_enter();
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n) return;
    DrawObs& o = out[b];
    SampleParams sp = sps[b];
    const bool greedy = sp.temperature <= 0.f;
    o.u = -1.f; o.kept = o.walk = 0;
    if (greedy) sp = SampleParams{1.f, QC, 1.f, 0};
    if (sp.top_k <= 0 || sp.top_k > QC) return;
    float v[2 * QC]; int id[2 * QC]; int m = 0;
    for (int w = 0; w < W; w++)
        for (int k = 0; k < QC; k++) {
            const float* e = g + (((size_t)w * n + b) * QC + k) * 2;
            if (e[1] < 0.f || e[0] == -INFINITY) continue;
            const float x = e[0]; const int i = (int)e[1];
            int j = m++;
            while (j > 0 && (v[j - 1] < x || (v[j - 1] == x && id[j - 1] > i))) { v[j] = v[j - 1]; id[j] = id[j - 1]; j--; }
            v[j] = x; id[j] = i;
        }
    const int Kd = min(sp.top_k, m);
    const float inv_t = 1.f / sp.temperature, z0 = v[0] * inv_t;
    float wv[QC], Zc = 0.f;
    for (int j = 0; j < Kd; j++) { wv[j] = __expf(v[j] * inv_t - z0); Zc += wv[j]; }
    int kept = Kd;
    if (sp.top_p < 1.f) {
        float a = 0.f, target = sp.top_p * Zc;
        for (int j = 0; j < Kd; j++) { a += wv[j]; if (a >= target) { kept = j + 1; break; } }
    }
    float Zk = 0.f;
    for (int j = 0; j < kept; j++) Zk += wv[j];
    for (int j = 0; j < kept; j++) { o.id[j] = id[j]; o.p[j] = wv[j] / Zk; }
    o.kept = kept;
    if (greedy) return;
    curandStatePhilox4_32_10_t rng;
    curand_init(sp.seed, (unsigned long long)pos[b], 0, &rng);
    (void)curand_uniform(&rng);
    o.u = curand_uniform(&rng);   // u_smp of k_sample at this position
    const float target = o.u * Zk;
    float a = 0.f; int pick = kept - 1;
    for (int j = 0; j < kept; j++) { if (a + wv[j] > target) { pick = j; break; } a += wv[j]; }
    o.walk = pick;
}

static unsigned long long g_draw_rows = 0, g_draw_bad = 0;  // rows probed, rows whose first candidate is not the draft
// The draft logits of n rows are still in s.logits. pos: position of the token each draft guesses.
static std::vector<DrawObs> draw_probe(Scratch& s, const std::vector<const SampleParams*>& sps, const std::vector<int>& pos,
                                       const int* ids, cudaStream_t st) {
    static float *loc = nullptr, *all = nullptr; static SampleParams *sp = nullptr, *sp_h = nullptr;
    static int *dp = nullptr, *dp_h = nullptr; static DrawObs *o = nullptr, *o_h = nullptr;
    if (!loc) {
        CK(cudaMalloc(&loc, (size_t)BMAX * QC * 2 * 4)); CK(cudaMalloc(&all, (size_t)g_world * BMAX * QC * 2 * 4));
        CK(cudaMalloc(&sp, BMAX * sizeof *sp)); CK(cudaMallocHost(&sp_h, BMAX * sizeof *sp));
        CK(cudaMalloc(&dp, BMAX * 4)); CK(cudaMallocHost(&dp_h, BMAX * 4));
        CK(cudaMalloc(&o, BMAX * sizeof *o)); CK(cudaMallocHost(&o_h, BMAX * sizeof *o));
    }
    const int n = (int)sps.size();
    for (int i = 0; i < n; i++) { sp_h[i] = *sps[i]; dp_h[i] = pos[i]; }
    CK(cudaMemcpyAsync(sp, sp_h, n * sizeof *sp, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(dp, dp_h, n * 4, cudaMemcpyHostToDevice, st));
    k_topk_local<<<n, 1024, 0, st>>>(s.logits, VL(), g_rank * VL(), QC, loc);
    const float* g = loc;
    if (g_world > 1) { NC(ncclAllGather(loc, all, (size_t)n * QC * 2, ncclFloat, g_comm, st)); g = all; }
    k_draw_probe<<<(n + 31) / 32, 32, 0, st>>>(g, g_world, n, sp, dp, o);
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(o_h, o, n * sizeof *o, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    for (int i = 0; i < n; i++) if (o_h[i].kept) { ++g_draw_rows; g_draw_bad += o_h[i].id[0] != ids[i]; }
    return std::vector<DrawObs>(o_h, o_h + n);
}

static DrawCount g_draw_count[MAXT];
// dw[j]: observation of the draft of depth j+1. g[0..a]: the target's tokens of this step.
static void draw_account(const std::vector<DrawObs>& dw, const std::vector<int>& g, int a, int drafts, int streams, int slot, long step) {
    static FILE* f = [] {
        const char* p = getenv("QE_DRAW_TRACE");
        FILE* x = p && *p && !g_rank ? fopen(p, "w") : nullptr;
        if (p && *p && !g_rank && !x) fprintf(stderr, "QE_DRAW_TRACE: cannot write %s\n", p);
        if (x) fprintf(x, "step,streams,slot,depth,q1,q2,q3,q4,u,kept,walk,target,verified\n");
        return x;
    }();
    for (int j = 0; j < (int)std::min(dw.size(), g.size()) && j <= a && j < MAXT; ++j) {
        if (j && g[j-1] == EOS) break;
        g_draw_count[j].add(dw[j], g[j], j < drafts);
        const auto& o = dw[j];
        if (f && o.kept) {
            auto q = [&](int k) { return k < o.kept ? o.p[k] : 0.f; };
            fprintf(f, "%ld,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.7f,%d,%d,%d,%d\n", step, streams, slot, j+1, q(0), q(1), q(2), q(3),
                    o.u, o.kept, o.walk, DrawCount::rank_of(o, g[j]), j < drafts);
        }
    }
    if (f && step % 256 == 0) fflush(f);
}
static void draw_report(long step) {
    if (!g_draw_stats || step % g_draw_stats) return;
    for (int j = 0; j < MAXT; ++j) {
        const auto& c = g_draw_count[j];
        if (c.n + c.greedy + c.skipped) fprintf(stderr, "rank %d DRAW_STATS steps=%ld depth=%d %s\n", g_rank, step, j+1, c.line().c_str());
    }
    fprintf(stderr, "rank %d DRAW_STATS steps=%ld rows probed=%llu first candidate differs from the draft=%llu\n", g_rank, step, g_draw_rows, g_draw_bad);
}

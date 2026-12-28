// QE_ROUTER_SPLIT (C4): whole-expert decode steps above 16 rows run the router top-k on one block per row
// (k_router_topk, one warp) and the placement in its own block (place_whole), instead of k_topk_place8, whose
// single block of eight warps takes the rows eight at a time. The top-k reads only its own row and the placement
// is the same function on the same ids: same ids, weights and tables.
//   0 (default) = k_topk_place8, unchanged; 1 = split; 2 = split, with every id, weight, table entry and compact
//   code compared on device with the output of k_topk_place8 (the other kernel, not the split path again), outputs
//   overwritten before each launch so that a row nobody writes is seen; exit on any difference.
// QE_FUSE_CHECK=1 with the split on also takes k_topk_place8 as its reference (its usual one is the split path).
// Captured in graphs: the value is part of both graph keys (graph_split), so 0 and 1 may alternate between steps,
// each value keeping its own graphs. 2 needs its buffers from the start.
// QE_ROUTER_SPLIT_FAULT (test, with =2 only): one damage per launch, which the comparison must see. 1: the last bit of one
// weight. 2: a pair of the largest group listed twice, another one lost. 3: the top-k leaves out the last row. 4: the
// comparison itself is not launched. After the comparison the step takes its real tables back.
#pragma once
#include "moe_plan.hpp"  // graph_plan()
#include "check_end.hpp"

static int g_router_split = tile_mode("QE_ROUTER_SPLIT");
static int g_rsplit_fault = moeplan::option("QE_ROUTER_SPLIT_FAULT", 4);
constexpr int ROUTER_SPLIT_MIN = 17;
static bool router_split(int T) { return g_router_split && T >= ROUTER_SPLIT_MIN; }
// Graph keys: a graph holds the launches chosen at its capture, so the value of the option is part of its key, inside each
// alternation variant (g_graph_alt, g_mtp_graph_alt). A table with fewer rows would hand one variant the graphs of the next.
// Digits of the index, from the outer one: QE_WAVES (its shape), QE_MOE_PLAN (0 for a row count that no plan covers), QE_ROUTER_SPLIT, graph_key().
#include "waves_plan.hpp"
constexpr int GRAPH_KINDS = GRAPH_KEYS, ROUTER_GRAPHS = 3;  // graph_key() of a target step (rowpad_plan.hpp); values of the option
static int graph_split(int T) { return router_split(T) ? g_router_split : 0; }  // of a step (or draft pass) of T MoE rows
// The digits that both graph tables share. wave_shape(): 0..WAVE_GRAPHS-1. With the rows, also in the key, and the start-up settings it decides every piece of wave_plan()
static int graph_moe(int T) {
    const int split = graph_split(T), plan = graph_plan(T), wave = wave_shape();
    if (split < 0 || split >= ROUTER_GRAPHS || plan < 0 || plan >= PLAN_GRAPHS || wave < 0 || wave >= WAVE_GRAPHS) { fprintf(stderr, "graph key out of range: QE_ROUTER_SPLIT %d, QE_MOE_PLAN %d, QE_WAVES %d\n", split, plan, wave); exit(2); }
    return ROUTER_GRAPHS * (PLAN_GRAPHS * wave + plan) + split;
}
static int target_graph(int T, int kind) {
    if (kind < 0 || kind >= GRAPH_KINDS) { fprintf(stderr, "graph key out of range: kind %d\n", kind); exit(2); }
    return GRAPH_KINDS * graph_moe(T) + kind;
}
static int draft_graph(int T, int B) { return T + (graph_moe(B) << 12); }  // T token rows, B MoE rows

template<int R>
__global__ void k_rsplit_fault(float* wts, int* g, int T, int fault) { pdl_enter();
    if (threadIdx.x) return;
    if (fault == 1) wts[8 * T - 1] = __uint_as_float(__float_as_uint(wts[8 * T - 1]) ^ 1u);
    if (fault == 2 && g[0] > 0 && g[WG_N] > 1) g[wg_p(R) + g[WG_S] + 1] = g[wg_p(R) + g[WG_S]];
}
template<int R> static void router_undo(const float* logits, int* ids, float* wts, int rank, int* g, int T, cudaStream_t st);

#line 27  // QE_PDL_LINES: launch sites keep the numbers of before (tests/pdl_lines.py)
struct RouterCmp { unsigned long long rows, bad, launches; };
static __device__ RouterCmp d_rsplit;
static struct { int *ids = nullptr, *g = nullptr; float* wts = nullptr; } g_rsplit;  // k_topk_place8's outputs

// k_place8 for a programmatic launch: k_place8 has no wait, a dependent launch of it could read ids too early.
template<int R>
__global__ void k_place8_dep(const int* ids, int rank, int* g, int T) { pdl_enter();
    place_whole<R>(ids, rank, g, T);
}
// Marks every value the comparison reads. grid 1, 256 threads.
template<int R>
__global__ void k_rsplit_mark(int* ids, float* wts, int* g, int T, int mark) { pdl_enter();
    for (int p = threadIdx.x; p < T * 8; p += 256) { ids[p] = mark; wts[p] = __uint_as_float(unsigned(mark)); }
    for (int p = threadIdx.x; p < wg_c(R) + 8 * R; p += 256) g[p] = mark;
}
// a = split path, b = k_topk_place8. Pair lists are compared as sets inside each group: their order comes from
// atomics in both kernels, and no result depends on it; a pair listed twice is a difference. grid 1, 256 threads.
template<int R>
__global__ void k_rsplit_cmp(const int* ia, const float* wa, const int* a, const int* ib, const float* wb, const int* b, int T) { pdl_enter();
    const int i = threadIdx.x;
    unsigned bad = 0;
    for (int p = i; p < T * 8; p += 256) {
        bad += ia[p] != ib[p];
        bad += __float_as_uint(wa[p]) != __float_as_uint(wb[p]);
        bad += a[WG_T + p] != b[WG_T + p];
        if (d_whole_mode & 2) bad += a[wg_c(R) + p] != b[wg_c(R) + p];
    }
    if (i == 0) bad += a[0] != b[0] || a[0] < 0 || a[0] > 128;
    if (i < min(a[0], 128)) {
        const int n = a[WG_N + i], s = a[WG_S + i];
        bad += a[WG_E + i] != b[WG_E + i]; bad += n != b[WG_N + i]; bad += s != b[WG_S + i];
        if (n < 1 || s < 0 || s + n > 8 * T) bad++;
        else for (int x = 0; x < n; x++) {
            int c = 0;
            for (int y = 0; y < n; y++) c += (b[wg_p(R) + s + y] == a[wg_p(R) + s + x]) + 256 * (a[wg_p(R) + s + y] == a[wg_p(R) + s + x]);
            bad += c != 257;  // once in each list, of 256 pairs at most
        }
    }
    if (bad) atomicAdd(&d_rsplit.bad, (unsigned long long)bad);
    if (i == 0) { atomicAdd(&d_rsplit.rows, (unsigned long long)T); atomicAdd(&d_rsplit.launches, 1ull); }
}

// QE_PDL_LINES: launch sites of this file are its lines + 120000 (engine.cu and serve.cuh use + 0, kernels.cuh + 100000).
#pragma push_macro("PDL_LINE_OFS")
#undef PDL_LINE_OFS
#define PDL_LINE_OFS 120000
static void router_split_init() {
    if (g_router_split != 2) { if (g_rsplit_fault) { fprintf(stderr, "QE_ROUTER_SPLIT_FAULT needs QE_ROUTER_SPLIT=2\n"); exit(2); } return; }
    CK(cudaMalloc(&g_rsplit.ids, (size_t)DMAX * 8 * 4)); CK(cudaMalloc(&g_rsplit.wts, (size_t)DMAX * 8 * 4));
    CK(cudaMalloc(&g_rsplit.g, group_ints(DMAX) * 4));
}
// Router top-k and placement of a step of T rows above ROUTER_SPLIT_MIN - 1.
template<int R>
static void router_split_launch(const float* logits, int* ids, float* wts, int rank, int* g, int T, cudaStream_t st) {
    const bool check = g_router_split == 2;
    if (check) pdl_launch(k_rsplit_mark<R>, 1, 256, 0, st, ids, wts, g, T, -7);
    pdl_launch(k_router_topk, T - (check && g_rsplit_fault == 3), 32, 0, st, logits, ids, wts, 0);
    KTP("moe_place");
    pdl_launch(k_place8_dep<R>, 1, 256, 0, st, (const int*)ids, rank, g, T);
    router_launched(true, T, check);
    if (!check) return; if (g_rsplit_fault) pdl_launch(k_rsplit_fault<R>, 1, 32, 0, st, wts, g, T, g_rsplit_fault);
    pdl_launch(k_rsplit_mark<R>, 1, 256, 0, st, g_rsplit.ids, g_rsplit.wts, g_rsplit.g, T, -9);
    pdl_launch(k_topk_place8<R>, 1, 256, 0, st, logits, g_rsplit.ids, g_rsplit.wts, rank, g_rsplit.g, T);
    if (g_rsplit_fault != 4) pdl_launch(k_rsplit_cmp<R>, 1, 256, 0, st, (const int*)ids, (const float*)wts, (const int*)g,
               (const int*)g_rsplit.ids, (const float*)g_rsplit.wts, (const int*)g_rsplit.g, T);
    if (g_rsplit_fault) router_undo<R>(logits, ids, wts, rank, g, T, st);
}
template<int R> static void router_undo(const float* logits, int* ids, float* wts, int rank, int* g, int rows, cudaStream_t st) {
    pdl_launch(k_router_topk, rows, 32, 0, st, logits, ids, wts, 0);
    pdl_launch(k_place8_dep<R>, 1, 256, 0, st, (const int*)ids, rank, g, rows);
}
#pragma pop_macro("PDL_LINE_OFS")
// Exit code of a normal end (check_end.hpp).
static int router_end() { return check_end(g_rank, "ROUTER_SPLIT", g_router_split == 2, g_router_run.checked, "", g_rsplit_fault, g_router_run.checked > 0); }
// Outside capture, after eager execution or replay: proof line as the counts double, verdict of the check.
static void router_report(cudaStream_t st) {
    static unsigned long long next = 1;
    const RouterRuns& n = g_router_run;
    if (!n.split || (g_router_split != 2 && n.split < next)) return;
    RouterCmp c{};
    if (n.checked) {
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpyFromSymbol(&c, d_rsplit, sizeof c));
        if (c.bad || c.rows != n.checked) {
            fprintf(stderr, "rank %d QE_ROUTER_SPLIT=2 FAILED: %llu differences from k_topk_place8, %llu rows compared, %llu expected\n", g_rank, c.bad, c.rows, n.checked);
            fflush(stderr); _exit(3);
        }
    }
    if (n.split < next) return;
    while (next <= n.split) next *= 2;
    fprintf(stderr, "rank %d ROUTER_RUNS above 16 rows: split=%llu (rows %llu) fused=%llu", g_rank, n.split, n.rows, n.fused);
    if (n.checked) fprintf(stderr, " | check ok: %llu rows equal to k_topk_place8", c.rows);
    fprintf(stderr, "\n");
}

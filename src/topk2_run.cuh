// QE_PF_TOPK2 (spec: docs/METHODES.md): k_idx_topk2 in the place of k_idx_topk for the big blocks of a prompt. Same 512 groups in the same
// places, so the same words after it, in v14 and in v15 (which keeps the indexer of v14 unless QE_V15_INDEX=1: then this option does nothing).
//   Default: 1 with QE_V15=1 (and QE_V15_INDEX=0), else 0. 0 = k_idx_topk everywhere. 1 = k_idx_topk2 from TOPK2_MIN rows on. 2 = both: the engine keeps the places of k_idx_topk, those of
//   k_idx_topk2 go to a buffer filled with 0xff first, and every place of every row that sorts is compared. A difference: exit code 3.
// QE_PF_TOPK2_FAULT (with 2 only): 1 = the groups equal to the threshold come first (same groups, other places), 2 = one group missing.
//   Both change every row that sorts, equal scores or not.
// TOPK2_MIN, from dcF1: over ten layers 1,024 rows take 4.261 ms with k_idx_topk and 0.641 ms with k_idx_topk2; at 64 rows and fewer the new one is
//   slower. No size in between was measured. k_idx_topk runs one row per processor, 48 at a time: 0.200 ms for a round of 48 rows. k_idx_topk2 never
//   takes longer on fewer rows: 0.641 ms at most. So the old one is slower from the fourth round on (145 rows); 256 rows keep a margin of 1.7.
#pragma once
#include "idx_topk2.cuh"
#pragma push_macro("PDL_LINE_OFS")
#undef PDL_LINE_OFS
#define PDL_LINE_OFS 280000
namespace topk2 {
constexpr int TOPK2_MIN = 256;
static retile::Trial trial("QE_PF_TOPK2", g_v15 && !g_v15_index);  // dcF3: 2.6 to 2.9 ms per block that sorts in v15; not timed in v14
static unsigned long long rows = 0;  // rows given to k_idx_topk2, those that do not sort included
static bool takes(int n, int maxV) { return trial.mode && !g_v15_index && n >= TOPK2_MIN && maxV % 4 == 0; }

// c[0] += places compared, c[1] += places that differ. Rows that do not sort hold nothing.
__global__ void k_topk2_cmp(const int* a, const int* b, const int* pos, unsigned long long* c) {
    const int t = blockIdx.x;
    if (pos[t] + 1 <= IDX_DENSE_MAX) return;
    unsigned bad = 0;
    for (int i = threadIdx.x; i < IDX_KBLK; i += blockDim.x) bad += a[size_t(t) * IDX_KBLK + i] != b[size_t(t) * IDX_KBLK + i];
    if (bad) atomicAdd(c + 1, (unsigned long long)bad);
    if (!threadIdx.x) atomicAdd(c, (unsigned long long)IDX_KBLK);
}
static void launch(int fault, const float* score, const int* pos, int* sel, int maxV, int n, cudaStream_t st) {
    if (fault == 1) pdl_launch((k_idx_topk2<false, 2>), n, 32, 0, st, score, pos, sel, maxV);
    else if (fault == 2) pdl_launch((k_idx_topk2<false, 3>), n, 32, 0, st, score, pos, sel, maxV);
    else pdl_launch((k_idx_topk2<false, 0>), n, 32, 0, st, score, pos, sel, maxV);
}
static void choose(const float* score, const int* pos, int* sel, int maxV, int n, int layer, cudaStream_t st) {
    ++trial.calls; rows += n;
    if (trial.mode == 1) { launch(0, score, pos, sel, maxV, n, st); return; }
    static int* own; static unsigned long long* count;
    if (!own) { CK(cudaMalloc(&own, size_t(PASS_BLOCK) * IDX_KBLK * 4)); CK(cudaMalloc(&count, 16)); }
    x12::require(n <= PASS_BLOCK, "QE_PF_TOPK2=2: more rows than a block");
    pdl_launch(k_idx_topk, n, 1024, 0, st, score, pos, sel, maxV);
    CK(cudaMemsetAsync(own, 0xff, size_t(n) * IDX_KBLK * 4, st)); CK(cudaMemsetAsync(count, 0, 16, st));
    launch(trial.fault, score, pos, own, maxV, n, st);
    k_topk2_cmp<<<n, 256, 0, st>>>(sel, own, pos, count); CK(cudaGetLastError());
    unsigned long long c[2] = {};
    CK(cudaMemcpyAsync(c, count, 16, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
    trial.words += c[0];
    if (c[1]) {
        fprintf(stderr, "rank %d QE_PF_TOPK2 rows=%d DIFFERENT words=%llu fault=%d\nrank %d QE_PF_TOPK2 layer=%d of %llu words\n", g_rank, n, c[1], trial.fault, g_rank, layer, c[0]);
        fflush(stderr); _exit(3);
    }
}
static int end() {
    if (trial.mode || rows) fprintf(stderr, "rank %d QE_PF_TOPK2_ROWS rows=%llu\n", g_rank, rows);
    return trial.end();
}
static const char* idle() {  // why the option changes nothing, null if it may
    if (!pf_idx2) return "needs QE_PF_IDX2=1";
    return g_v15_index ? "QE_V15_INDEX has its own choice of the groups" : nullptr;
}
}  // namespace topk2
#pragma pop_macro("PDL_LINE_OFS")

// QE_SEL_FILTER (C3): the 32 best local keys of each sampled row by a threshold, instead of the 126 block sorts per
// row of dense32_part and the merge of dense32_merge (sparse14.cuh). Same keys (score bits, then lowest token id),
// all different, so the 32 largest and their order are unique: same output bits whatever finds them.
//   0 (default) = dense32_part + dense32_merge, unchanged; 1 = dense32_filter;
//   2 = dense32_filter, and on every row dense32_part + dense32_merge recompute the 32 pairs, compared bit for bit
//       with the filter and with its overflow path (forced); exit on any difference or on a row not compared.
// Launched eagerly after the step (never captured in a graph), so the value may change between two steps.
//
// One block of 256 threads per row:
//   1. thread i keeps the largest key of tokens i + 256 S j (a sample: one group of 256 tokens in S);
//   2. tau = the 32nd largest of these 256 maxima. At least 32 keys of the row are >= tau, so the 32 best are too;
//   3. every key >= tau of the whole row goes to a shared list (about 34 S keys on unordered rows);
//   4. rank of each listed key = number of listed keys above it; ranks 0..31 are the output.
// A list longer than SEL_CAP, because the large logits avoid the sampled groups: steps 1 to 3 again with S = 1. Still
// too long, because hundreds of large logits share a few threads' slices: the carried sort of dense32_part, same block.
// S = 8: the row is read once, plus an eighth. QE_SEL_TWICE=1: S = 1, the row is read twice and the list is shorter.
#pragma once

static int g_sel_filter = tile_mode("QE_SEL_FILTER");
static int g_sel_twice = tile_mode("QE_SEL_TWICE") != 0;
constexpr int SEL_CAP = 2048, SEL_U = 8;
// rows, rows that took a second threshold, rows redone by the sort, rows forced through the sort (check mode),
// listed keys / 16, longest list ranked
struct SelDev { unsigned rows, again, sorted, forced, keys16, longest; };
struct SelCmp { unsigned rows, bad; };
static __device__ SelDev d_sel;
static __device__ SelCmp d_sel_cmp;

template <int S>
__global__ void dense32_filter(const float* __restrict__ lg, int width, int base, const SampleParams* __restrict__ params,
                               int cap, float* __restrict__ pairs) {
    static_assert(QC == 32);
    using Sort = cub::BlockRadixSort<SparseKey, 256, 4>;
    __shared__ union Room { SparseKey key[SEL_CAP]; typename Sort::TempStorage sort; } room;
    __shared__ SparseKey tau, top[32];
    __shared__ int n;
    const int t = blockIdx.x, lane = threadIdx.x;
    if (params[t].temperature <= 0.f) return;
    const float inv = 1.f / params[t].temperature;
    lg += (size_t)t * width;
    // the key of dense_key(), from the value already read
    auto score = [&](float x) { return fkey(rb(x) * inv); };
    auto key = [&](unsigned s, int i) { return (SparseKey(s) << 32) | unsigned(~(base + i)); };
    if (lane < 32) top[lane] = 0;
    int found, step = 256 * S;
    for (;;) {
        // 1. largest key of each thread's sample
        if (lane == 0) { tau = 0; n = 0; }
        SparseKey m = 0;
        int i = lane;
        for (; i + (SEL_U - 1) * step < width; i += SEL_U * step) {
            float x[SEL_U];
#pragma unroll
            for (int u = 0; u < SEL_U; u++) x[u] = lg[i + u * step];
#pragma unroll
            for (int u = 0; u < SEL_U; u++) { const SparseKey k = key(score(x[u]), i + u * step); if (k > m) m = k; }
        }
        for (; i < width; i += step) { const SparseKey k = key(score(lg[i]), i); if (k > m) m = k; }
        room.key[lane] = m;
        __syncthreads();
        // 2. threshold (left at 0 = keep everything when fewer than 32 threads have a token)
        int rank = 0;
        for (int j = 0; j < 256; j++) rank += room.key[j] > m;
        if (rank == 31 && m) tau = m;
        __syncthreads();
        // 3. every key of the row that reaches it
        const SparseKey lim = tau;
        const unsigned hi = unsigned(lim >> 32);
        auto keep = [&](float x, int i) {
            const unsigned s = score(x);
            if (s < hi) return;
            const SparseKey k = key(s, i);
            if (k < lim) return;
            const int p = atomicAdd(&n, 1);
            if (p < cap) room.key[p] = k;
        };
        i = lane;
        for (; i + (SEL_U - 1) * 256 < width; i += SEL_U * 256) {
            float x[SEL_U];
#pragma unroll
            for (int u = 0; u < SEL_U; u++) x[u] = lg[i + u * 256];
#pragma unroll
            for (int u = 0; u < SEL_U; u++) keep(x[u], i + u * 256);
        }
        for (; i < width; i += 256) keep(lg[i], i);
        __syncthreads();
        found = n;
        __syncthreads();  // everyone has read n before a second pass clears it
        if (found <= cap || step == 256) break;
        step = 256;
    }
    if (found <= cap) {
        // 4. ranks
        for (int p = lane; p < found; p += 256) {
            const SparseKey k = room.key[p];
            int rank = 0;
            for (int j = 0; j < found && rank < 32; j++) rank += room.key[j] > k;
            if (rank < 32) top[rank] = k;
        }
    } else {
        // the list does not hold: dense32_part's loop over the whole row
        SparseKey carry = 0;
        for (int start = 0; start < width; start += 992) {
            SparseKey keys[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int p = j * 256 + lane - 32, q = start + p;
                keys[j] = p < 0 ? carry : (q < width ? dense_key(lg, q, inv, base) : 0);
            }
            Sort(room.sort).SortDescendingBlockedToStriped(keys);
            carry = keys[0];
            __syncthreads();
        }
        if (lane < 32) top[lane] = carry;
    }
    __syncthreads();
    if (lane < 32) {   // dense32_merge's output format
        const SparseKey k0 = top[lane];
        const unsigned k = unsigned(k0 >> 32);
        pairs[64 * t + 2 * lane] = k0 ? __uint_as_float((k & 0x80000000u) ? k ^ 0x80000000u : ~k) : -INFINITY;
        pairs[64 * t + 2 * lane + 1] = float(k0 ? int(~unsigned(k0)) : VOCAB + base + lane);
    }
    if (lane == 0) {
        if (!cap) atomicAdd(&d_sel.forced, 1u);
        else {
            atomicAdd(&d_sel.rows, 1u);
            if (S > 1 && step == 256) atomicAdd(&d_sel.again, 1u);
            if (found > cap) atomicAdd(&d_sel.sorted, 1u);
            else { atomicAdd(&d_sel.keys16, unsigned(found + 8) / 16); atomicMax(&d_sel.longest, unsigned(found)); }
        }
    }
}
// 32 pairs of each sampled row, raw bits. grid rows, 64 threads.
__global__ void dense32_same(const float* got, const float* ref, const SampleParams* params) {
    const int t = blockIdx.x, i = 64 * t + threadIdx.x;
    if (params[t].temperature <= 0.f) return;
    if (threadIdx.x == 0) atomicAdd(&d_sel_cmp.rows, 1u);
    if (__float_as_uint(got[i]) != __float_as_uint(ref[i])) atomicAdd(&d_sel_cmp.bad, 1u);
}

static void sel_launch(const float* lg, int width, int base, const SampleParams* params, int r, int cap, float* pairs, cudaStream_t st) {
    if (g_sel_twice) dense32_filter<1><<<r, 256, 0, st>>>(lg, width, base, params, cap, pairs);
    else dense32_filter<8><<<r, 256, 0, st>>>(lg, width, base, params, cap, pairs);
}
static void sel_sort(const float* lg, int width, int base, const SampleParams* params, int r, SparseKey* keys, float* pairs, cudaStream_t st) {
    dense32_part<<<dim3(DENSE_CH, r), 256, 0, st>>>(lg, width, base, params, keys);
    dense32_merge<<<r, 256, 0, st>>>(keys, params, base, pairs);
}
// Host counts of steps whose selection ran each way (hotopt.cuh prints them per phase).
static unsigned long long g_sel_runs[2] = {}, g_sel_rows = 0, g_sel_want = 0;
#ifndef SEL_KERNELS_ONLY
// Selection of rows 0..r-1 into `pairs`, value 1 or 2.
static void sel_run(const float* lg, const SampleParams* params, const std::vector<SampleParams>& sp, int r, float* pairs, cudaStream_t st) {
    const int base = g_rank * VL();
    static float* ref = nullptr;
    const size_t bytes = (size_t)r * 64 * sizeof(float);
    if (g_sel_filter == 2) {
        if (!ref) CK(cudaMalloc(&ref, (size_t)DMAX * 64 * sizeof(float) * 2));
        CK(cudaMemsetAsync(pairs, 0xff, bytes, st));   // a row nobody writes differs from the reference
    }
    sel_launch(lg, VL(), base, params, r, SEL_CAP, pairs, st);
    g_sel_runs[1]++;
    for (int i = 0; i < r; i++) g_sel_rows += sp[i].temperature > 0.f;
    if (g_sel_filter != 2) return;
    float* forced = ref + (size_t)DMAX * 64;
    CK(cudaMemsetAsync(ref, 0xee, bytes, st)); CK(cudaMemsetAsync(forced, 0xdd, bytes, st));
    sel_sort(lg, VL(), base, params, r, dense_keys, ref, st);
    sel_launch(lg, VL(), base, params, r, 0, forced, st);
    dense32_same<<<r, 64, 0, st>>>(pairs, ref, params);
    dense32_same<<<r, 64, 0, st>>>(forced, ref, params);
    for (int i = 0; i < r; i++) g_sel_want += 2 * (sp[i].temperature > 0.f);
}
// After the step's host synchronisation: the check's verdict on every step, and the proof line as the count doubles
// (the engine is stopped by a signal). Device counters: what the kernels did, not what the host asked for.
static void sel_report() {
    static unsigned long long next = 1;
    if (g_sel_filter == 2) {
        SelCmp c; CK(cudaMemcpyFromSymbol(&c, d_sel_cmp, sizeof c));
        if (c.bad || c.rows != unsigned(g_sel_want)) {
            fprintf(stderr, "rank %d QE_SEL_FILTER=2 FAILED: %u words differ from the sorts, %u rows compared, %u expected\n", g_rank, c.bad, c.rows, unsigned(g_sel_want));
            fflush(stderr); _exit(3);
        }
    }
    if (g_sel_runs[1] < next) return;
    while (next <= g_sel_runs[1]) next *= 2;
    SelDev d; CK(cudaMemcpyFromSymbol(&d, d_sel, sizeof d));
    fprintf(stderr, "rank %d SEL_RUNS filter=%llu sort=%llu step=%d rows=%u (host %llu) keys/row=%.0f longest=%u second=%u sorted=%u", g_rank, g_sel_runs[1], g_sel_runs[0],
            g_sel_twice ? 1 : 8, d.rows, g_sel_rows, d.rows ? 16. * d.keys16 / d.rows : 0., d.longest, d.again, d.sorted);
    if (g_sel_filter == 2) fprintf(stderr, " | check ok: %llu comparisons with the sorts, %u rows also through the overflow path", g_sel_want, d.forced);
    fprintf(stderr, "\n");
}
#endif

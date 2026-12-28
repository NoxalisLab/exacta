// Expert products of a v15 prompt, two forms measured by bench/leviers15/l3_bench.cu (dcE5). Not launched by the engine. Included inside x12, after place15.cuh.
//  N = 128: tiles of 128 outputs instead of 64: the inputs of 128 tokens are copied once for two weight tiles instead of twice. Same chain of products for every output, so the same words.
//  Mix: the tasks of the experts most asked for and of the least asked for go out in turn (one from each end of the list sorted by load), so that reading cold weights overlaps with computing. Same tasks, each writes its own outputs.
// Fault (bench only): 1 the escaped weights of the last 64 outputs of a tile are forgotten, 2 the last task is not done.
// k15_mix_table: experts by falling number of 128-token tiles, then the first task of each in that order. table = expert[256], first[257].
static __global__ void k15_mix_table(const int* start, int panels, int* table) {
    pdl_enter();
    __shared__ int tiles[experts], sorted[experts];
    const int e = threadIdx.x;
    tiles[e] = fold_plan(start[e+1] - start[e]).wide;
    __syncthreads();
    int rank = 0;
    for (int j = 0; j < experts; ++j) rank += tiles[j] > tiles[e] || (tiles[j] == tiles[e] && j < e);
    table[rank] = e; sorted[rank] = tiles[e] * panels;
    __syncthreads();
    for (int d = 1; d < experts; d <<= 1) { const int v = e >= d ? sorted[e-d] : 0; __syncthreads(); sorted[e] += v; __syncthreads(); }
    table[experts + 1 + e] = sorted[e];
    if (!e) table[experts] = 0;
}
// The weights of a tile in shared memory. N = 64: as k15_full. N = 128: 64 KB per block with the inputs, above the 48 KB that a kernel has without asking,
// so they are dynamic: launch with wide_bytes<128>, and allow them once with cudaFuncAttributeMaxDynamicSharedMemorySize.
template<int N> constexpr size_t wide_bytes = N == 128 ? 2*2*2*64*4 * sizeof(uint4) : 0;
template<int P> using WideTile = uint4[P][2][64*4];
template<int P> __device__ __forceinline__ WideTile<P>* wide_weights() {
    if constexpr (P == 1) { __shared__ uint4 b[2][P][2][64*4]; return b; }
    else { extern __shared__ __align__(16) uint4 wide_sm[]; return reinterpret_cast<WideTile<P>*>(wide_sm); }
}
template<Kind mode, class Out, int N = 128, bool Mix = false, int Fault = 0>
static __global__ void __launch_bounds__(256, 2) k15_wide(
        PW W, const bf16* X, Out* Y, int rows, int kl,
        const int* start, const int* list, const int* off, int order, const int* table) {
    pdl_enter();
    static_assert(N == 64 || N == 128);
    constexpr int M = 128, WM = 32, Q = WM/8, P = N/64;  // a warp: 32 tokens x 32 P outputs
    __shared__ uint4 a[2][2][M*4]; WideTile<P>* b = wide_weights<P>();
    const int tid = threadIdx.x, w = tid / 32, lane = tid % 32;
    const int wt = (P == 2 ? w % 4 : w / 2) * WM, half = P == 2 ? w / 4 : 0, wr = P == 2 ? 0 : (w % 2) * 32;
    const int sr = tid / 4, v = tid % 4, panels = rows / N;
    const int* first_task = Mix ? table + experts : off;  // counted in tiles of 64 outputs
    const int tasks = first_task[experts] / P;
    for (int t = blockIdx.x; t < tasks; t += gridDim.x) {
        if (Fault == 2 && t == tasks - 1) break;
        const int q = Mix ? (t & 1 ? tasks - 1 - t / 2 : t / 2) : t;
        int e = 0, hi = experts - 1;
        while (e < hi) { int mid = (e + hi + 1) / 2; if (first_task[mid] / P <= q) e = mid; else hi = mid - 1; }
        const int u = q - first_task[e] / P;
        if constexpr (Mix) e = table[e];
        const int count = start[e+1] - start[e], mt = fold_plan(count).wide;
        const int r0 = (order ? u / mt : u % panels) * N, base = start[e] + (order ? u % mt : u / panels) * 128;
        const int valid = start[e+1] - base, first = e*rows + r0;
        const int* ids = list + base;
        const uint4* cards = cards15(W, first);
        const unsigned* more = reinterpret_cast<const unsigned*>(W.dec);
        const bf16* x[M/64];
#pragma unroll
        for (int i = 0; i < M/64; ++i) x[i] = sr + 64*i < valid ? input<mode>(X, ids[sr + 64*i], kl, W.K) + 8*v : nullptr;
        Packed8 pk[P][2][1];
        uint4 card[P];
        auto prefetch = [&](int buf, int k) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int i = 0; i < M/64; ++i) {
                    uint4* dst = a[buf][j] + panel_offset(sr + 64*i, v);
                    if (!x[i]) { *dst = make_uint4(0,0,0,0); continue; }
                    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(x[i] + k + 32*j) : "memory");
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
#pragma unroll
            for (int p = 0; p < P; ++p) {
                card[p] = cards[p * (W.K / 64) + k / 64];
                if (Fault == 1 && p == P - 1) card[p].x = 0;
#pragma unroll
                for (int j = 0; j < 2; ++j) fetch_weights<64,256,true>(W, first + 64*p, k + 32*j, pk[p][j]);
            }
        };
        Acc acc[P][WM/16][4] = {};
        prefetch(0, 0);
        for (int k = 0, buf = 0; ; k += 64, buf ^= 1) {
            unsigned any = 0;
#pragma unroll
            for (int p = 0; p < P; ++p) {
                any |= card[p].x;
#pragma unroll
                for (int j = 0; j < 2; ++j) stage_weights<64,256>(b[buf][p][j], W.base, pk[p][j]);
            }
            if (any) __syncthreads();  // the same cards for the whole block
#pragma unroll
            for (int p = 0; p < P; ++p)
                place15(card[p], more, [&](unsigned en) {
                    const int r = en >> 22, c = en >> 16 & 63;
                    reinterpret_cast<unsigned short*>(b[buf][p][c / 32] + panel_offset(r, c % 32 / 8))[c % 8] = static_cast<unsigned short>(en);
                });
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (k + 64 < W.K) prefetch(buf ^ 1, k + 64);
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int p = 0; p < P; ++p) compute_panel<WM,32>(a[buf][j], b[buf][half][j], wt, wr + 32*p, acc[p]);
            if (k + 64 == W.K) break;
        }
        __syncthreads();
#pragma unroll
        for (int q8 = 0; q8 < Q; ++q8) {
            const int row = wt + 8*q8 + lane/4;
            if (row >= valid) continue;
            Out* y = Y + size_t(ids[row])*rows + r0 + 64*half + wr + 2*(lane%4);
#pragma unroll
            for (int p = 0; p < P; ++p)
#pragma unroll
                for (int n = 0; n < 4; ++n)
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const float s = acc[p][q8/2][n].v[2*(q8%2) + c];
                        if constexpr (std::is_same_v<Out, bf16>) y[32*p + 8*n + c] = f2b(s); else y[32*p + 8*n + c] = s;
                    }
        }
    }
}

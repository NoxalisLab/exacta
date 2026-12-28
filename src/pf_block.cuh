#pragma once
// Included inside x12, after epi_rows.
using BlockCount = unsigned long long;
static int g_pf_store = tile_mode("QE_PF_STORE"), g_pf_fold_all = tile_mode("QE_PF_FOLD_ALL");
static const int store_fault = tile_mode("QE_PF_STORE_FAULT"), fold_fault = tile_mode("QE_PF_FOLD_ALL_FAULT");
static int block_rank;
static std::set<const uint8_t*> store_inputs;
struct BlockRun { BlockCount work = 0, words = 0, bad = 0; };
static BlockRun store_run, fold_run;
static int g_pf_heavy = tile_mode("QE_PF_HEAVY");
static const int heavy_fault = tile_mode("QE_PF_HEAVY_FAULT");
static BlockRun heavy_run;
static BlockCount heavy_rows_done;
static int heavy_end() {
    return check_end(block_rank, "PF_HEAVY", g_pf_heavy == 2, heavy_run.words, "", heavy_fault, heavy_run.work > 0);
}
// On the device: experts whose tail moved, faults written. Allocated when the option is on: a __device__ variable would shift the others and change their kernels.
static BlockCount* fold_counts;
static bool fold_faulted;

inline void block_ready() {
    if (!g_pf_fold_all || fold_counts) return;
    check(cudaMalloc((void**)&fold_counts, 2*sizeof(BlockCount)));
    check(cudaMemset(fold_counts, 0, 2*sizeof(BlockCount)));
}

static void block_report() {
    auto show = [](const char* name, const BlockRun& r) {
        fprintf(stderr, "rank %d %s=%llu words=%llu different=%llu\n", block_rank, name, r.work, r.words, r.bad);
    };
    if (g_pf_heavy || heavy_run.work)
        fprintf(stderr, "rank %d QE_PF_HEAVY heavy_launches=%llu heavy_rows=%llu words=%llu different=%llu\n",
                block_rank, heavy_run.work, heavy_rows_done, heavy_run.words, heavy_run.bad);
    if (g_pf_store) show("QE_PF_STORE store_tiles", store_run);
    if (g_pf_fold_all && fold_counts) {
        BlockCount n[2];
        check(cudaMemcpy(n, fold_counts, sizeof n, cudaMemcpyDeviceToHost));
        fold_run.work = n[0];
        fold_faulted = n[1];
        show("QE_PF_FOLD_ALL fold_experts", fold_run);
    }
}
// After block_report: a check that compared nothing, or a fault that was never written, is not a success.
static int block_end() {
    return std::max({heavy_end(),
                    check_end(block_rank, "PF_STORE", g_pf_store == 2, store_run.words, "", store_fault, store_run.work > 0),
                    check_end(block_rank, "PF_FOLD_ALL", g_pf_fold_all == 2, fold_run.words, fold_run.work ? "" : "moved tails", fold_fault, fold_faulted)});
}

// One native word per output. Only listed pairs are live, including after RFUSE.
template<class Word>
static __global__ void block_words(Word* dst, int ld, const Word* ref, int width,
        const int* list, const int* start, BlockCount* counts) {
    pdl_enter();
    int r = blockIdx.x;
    if (start) {
        if (r >= start[experts]) return;
        r = list[r];
    }
    unsigned bad = 0;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        Word& y = dst[size_t(r)*ld+j];
        Word v = ref[size_t(r)*width+j];
        if (!counts) y = Word(~v);
        else bad += y != v;
    }
    if (counts && !threadIdx.x) atomicAdd(counts, BlockCount(width));
    if (bad) atomicAdd(counts+1, BlockCount(bad));
}

template<class Out, class Run>
inline void block_check(BlockRun& stats, cudaStream_t s, Out* dst, int ld, int count, int width,
                        const int* list, const int* start, Run run) {
    using Word = std::conditional_t<sizeof(Out) == 2, unsigned short, unsigned>;
    static_assert(sizeof(Word) == sizeof(Out));
    Out* ref;
    BlockCount *d, h[2];
    check(cudaMallocAsync((void**)&ref, size_t(count)*width*sizeof(Out), s));
    check(cudaMallocAsync((void**)&d, sizeof h, s));
    check(cudaMemsetAsync(d, 0, sizeof h, s));
    auto probe = [&](BlockCount* c) {
        block_words<<<count,256,0,s>>>((Word*)dst, ld, (const Word*)ref, width, list, start, c);
        check(cudaGetLastError());
    };
    run(ref, width, false);
    probe(nullptr);
    run(dst, ld, true);
    probe(d);
    check(cudaMemcpyAsync(h, d, sizeof h, cudaMemcpyDeviceToHost, s));
    check(cudaFreeAsync(d, s));
    check(cudaFreeAsync(ref, s));
    check(cudaStreamSynchronize(s));
    stats.words += h[0];
    stats.bad += h[1];
    if (h[1]) { block_report(); fflush(stderr); std::_Exit(3); }
}

// Reuse both operand stages for the rounded tile. Edges keep scalar stores.
template<int Fault>
static __global__ void __launch_bounds__(256,2) panel_packets(PW W, const bf16* X, int T, bf16* Y, int ld) {
    pdl_enter();
    constexpr int N = 128, NT = 256;
    __shared__ uint4 buf[8*(128+N)];
    static_assert(sizeof(buf) == 128*N*sizeof(bf16));
    auto a = buf;
    auto b = buf + 8*128;
    int tile = blockIdx.x + blockIdx.y*gridDim.x;
    int r0 = tile/gridDim.y*N, t0 = tile%gridDim.y*128;
    int warp = threadIdx.x/32, lane = threadIdx.x%32;
    int wt = warp/4*64, wr = warp%4*32;
    bool full = W.rows-r0 >= N && T-t0 >= 128;
    Acc acc[4][4] = {};
    auto body = [&](auto tag) {
        constexpr bool all = decltype(tag)::value;
        Packed8 pk[N*4/NT];
        int s = 0;
        stage_x<128,NT,all>(a,X,W.K,t0,T,0,W.K);
        fetch_weights<N,NT,all>(W,r0,0,pk);
        stage_weights<N,NT>(b,W.base,pk);
        for (int k = 32; ; k += 32) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (k < W.K) {
                stage_x<128,NT,all>(a+(s^1)*512,X,W.K,t0,T,k,W.K);
                fetch_weights<N,NT,all>(W,r0,k,pk);
            }
            compute_panel<64,32>(a+s*512,b+s*N*4,wt,wr,acc);
            if (k >= W.K) break;
            s ^= 1;
            stage_weights<N,NT>(b+s*N*4,W.base,pk);
        }
    };
    if (full) body(std::true_type{}); else body(std::false_type{});
    __syncthreads();
    // No table of row pointers, and whole tiles apart from edge tiles: the registers of the edge tests would spill.
    int row = wt + lane/4, col = wr + 2*(lane%4);
    auto finish = [&](auto tag) {
        constexpr bool whole = decltype(tag)::value;
        epi_rows<8,4>(W,
            [&](int n, int c) { int r = r0+col+8*n+c; return whole || r < W.rows ? r : -1; },
            [&](int q, int c) { return c ? acc[q/2][0].v[2*(q%2)+1] : acc[q/2][0].v[2*(q%2)]; },
            [&] {
#pragma unroll
                for (int m = 0; m < 4; ++m)
#pragma unroll
                    for (int i = 0; i < 3; ++i) acc[m][i] = acc[m][i+1];
            },
            [&](int q, int k) { int t = t0+row+8*q; return whole || t < T ? b2f(X[size_t(t)*W.K+k]) : 0.f; },
            [&](int n, int c, const float* v) {
                int j = col+8*n+c;
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    int t = row+8*q;
                    if constexpr (whole) reinterpret_cast<bf16*>(buf)[t*N+j] = f2b(v[q]);
                    else if (t0+t < T) Y[size_t(t0+t)*ld+r0+j] = f2b(v[q]);
                }
            });
    };
    if (full) finish(std::true_type{}); else finish(std::false_type{});
    if (!full) return;
    __syncthreads();
    for (int i = threadIdx.x; i < 128*N/8; i += blockDim.x) {
        if constexpr (Fault == 1) if (!tile && i == 128*N/8-1) continue;
        int t = i/(N/8), r = r0+8*(i%(N/8));
        if constexpr (Fault == 2) if (!tile && t < 2) t ^= 1;
        *reinterpret_cast<uint4*>(Y + size_t(t0+t)*ld + r) = buf[i];
    }
}

static auto packet_kernel() {
    return store_fault == 1 ? panel_packets<1> : store_fault == 2 ? panel_packets<2> : panel_packets<0>;
}
static bool packet_ready() {
    auto k = packet_kernel();
    cudaFuncAttributes a{};
    int n = 0;
    check(cudaFuncGetAttributes(&a, k));
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, 256, 0));
    if (a.numRegs <= 128 && !a.localSizeBytes && n >= 2) return true;
    fprintf(stderr, "QE_PF_STORE regs=%d local=%zu blocks/SM=%d\n", a.numRegs, a.localSizeBytes, n);
    return false;
}

// Same two scans as fast_tasks. Count only tails that move from the small launch.
static __global__ void fold_tasks(const int* start, int panels, int* small, int* wide,
                                  int fault, int* target, BlockCount* counts) {
    pdl_enter();
    __shared__ int sc[experts];
    int e = threadIdx.x, c = start[e+1]-start[e];
    auto plan = fold_plan(c);
    sc[e] = panels * (blockIdx.x ? plan.wide : plan.small);
    int n = __syncthreads_count(plan.moved);
    if (blockIdx.x && !e) {
        if (fault) {
            target[0] = target[1] = -1;
            for (int j = 0; j < experts; ++j) {
                int count = start[j+1]-start[j], r = count%128;
                if (fold_plan(count).moved && r >= fault) {
                    target[fault-1] = start[j+1]-r;
                    n -= fault == 1;
                    atomicAdd(counts+1, BlockCount(1));
                    break;
                }
            }
        }
        if (n) atomicAdd(counts, BlockCount(n));
    }
    for (int d = 1; d < experts; d <<= 1) {
        int v = e >= d ? sc[e-d] : 0;
        __syncthreads();
        sc[e] += v;
        __syncthreads();
    }
    int* off = blockIdx.x ? wide : small;
    off[e+1] = sc[e];
    if (!e) off[0] = 0;
}

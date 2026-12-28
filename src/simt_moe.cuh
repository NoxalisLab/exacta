#pragma once

#include "moe_fold.cuh"
#include "ilv_runs.cuh"
#include <type_traits>

// Whole, fused, compact decode above 16 tokens. Modes 7/8 share
// mode 1's epilogues and use four projection rows per warp.

template<bool Up, int M, class Store>
__device__ __forceinline__ void simt_pass(const PW& W, const bf16* x,
        const int* slots, int n, int row, int col, Store store) {
    constexpr int K = Up ? H : 512;
    const int lane = threadIdx.x & 31;
    const int rows[2] = {row, row + (Up ? 512 : 1)};
    int pair[M], input[M];
    // Listed slots are original top-8 indices, including after sorting.
    const int slot = !(lane & 1) && lane / 2 < n ? slots[lane / 2] : 0;
#pragma unroll
    for (int j = 0; j < M; ++j) {
        pair[j] = __shfl_sync(0xffffffffu, slot, 2*j);
        input[j] = Up ? pair[j] >> 3 : pair[j];
    }

    float a[2][M] = {};
    tile_dot<K>(W, x, K, rows, input, n, a);
    if constexpr (M == 16) {
        const float u = fold16(a[0], lane);
        const float v = fold16(a[1], lane);
        if (!(lane & 1) && lane / 2 < n) store(slot, col, u, v);
    } else if constexpr (M == 8) {
        // The two groups land in even lanes 0..14 and 16..30.
        float both[16];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            both[j] = a[0][j];
            both[j+8] = a[1][j];
        }
        const float u = fold16(both, lane);
        const float v = __shfl_xor_sync(0xffffffffu, u, 16);
        if (!(lane & 1) && lane / 2 < n) store(slot, col, u, v);
    } else {
#pragma unroll
        for (int j = 0; j < M; ++j) if (j < n) {
            const float u = warp_sum(a[0][j]);
            const float v = warp_sum(a[1][j]);
            if (!lane) store(pair[j], col, u, v);
        }
    }
}

// One CTA per input row, one lane per x12 vector. Plane j is
// contiguous across the warp. Skip nonlocal slots in the down input.
template<int K>
__global__ void k_simt_copy(const bf16* x, float2* planes, const int* g) {
    KT_SCOPE();
    const int t = blockIdx.x, i = threadIdx.x;
    if (g && g[WG_T+t] < 0) return;
    const uint4 v = reinterpret_cast<const uint4*>(x + t*K)[i];
    const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j)
        planes[(4*t+j)*(K/8)+i] = __bfloat1622float2(p[j]);
}

template<bool Up, int M, class Store>
__device__ __forceinline__ void simt_pass4(const PW& W, const bf16* x,
        const float2* planes, const int* slots, int n, int row, int col, Store store) {
    constexpr int K = Up ? H : 512, dc = Up ? 1 : 2, partner = Up ? 512 : 1;
    const int rows[4] = {row, row+dc, row+partner, row+dc+partner};
    const int lane = threadIdx.x & 31;
    constexpr int step = 16/M;
    const int m = (lane & 15)/step;
    // Pad the unrolled tile with a valid local slot, never a peer row.
    const int slot = slots[m < n ? m : 0];
    int input[M];
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const int p = __shfl_sync(~0u, slot, t*step);
        input[t] = Up ? p >> 3 : p;
    }
    float a[4][M] = {};
    tile_dot<K,true>(W, x, K, rows, input, M, a, planes);

    // M=16 gives two moe_fold_rows<16,32> trees. Lane bit 4
    // selects the column, the remaining bits select the slot.
    float lo[2*M], hi[2*M];
#pragma unroll
    for (int t = 0; t < M; ++t) {
        lo[t] = a[0][t]; lo[M+t] = a[1][t];
        hi[t] = a[2][t]; hi[M+t] = a[3][t];
    }
    const float u = moe_fold_rows<16,2*M>(lo, lane);
    const float v = moe_fold_rows<16,2*M>(hi, lane);
    if (lane % step == 0 && m < n) store(slot, col + (lane >> 4)*dc, u, v);
}

// Fault injection, compiled only with -DQE_ILV_FAULT (never in a served binary): drop part of the interleaved
// launch's work, which QE_MOE_ILV=2 must report. 1: one up slice, 2: one down slice, 3: up of the last (partial
// round) group, 4: down of the last group, 5: the down zero pad, 6: down passes after the first 16 pairs.
#ifdef QE_ILV_FAULT
static __device__ int d_ilv_fault = 0;
#endif

template<bool Up, int Limit, bool Ilv, class Store>
__device__ __forceinline__ void simt_groups(const PW& W, const bf16* x,
        const float2* planes, const int* g, int R, Store store, int cutoff) {
    constexpr int out = Up ? 1024 : H, blocks = out / (Limit ? 16 : 8);
    const int step = gridDim.x / blocks;
    const int stream = Ilv ? blockIdx.x % step : blockIdx.x / blocks;
    const int slice = Ilv ? blockIdx.x / step : blockIdx.x % blocks;
    const int w = slice * 4 + (threadIdx.x >> 5);
#ifdef QE_ILV_FAULT
    const int fault = Ilv ? d_ilv_fault : 0;
    if (fault == (Up ? 1 : 2) && slice == 5) return;
#endif
    const int col = (Up ? w : 2*w) * (Limit ? 2 : 1);
    for (int h = stream; h < g[0]; h += step) {
        const int row = g[WG_E+h] * out + col, count = g[WG_N+h];
        // Compact placement sorts counts descending, even with WHOLE_BAL.
        // Partition by total count before DOWN_SPLIT, including short tails.
        if constexpr (Limit == 0) if (count <= cutoff) break;
        if constexpr (Limit == 16) if (count <= 8) break;
        const int* list = g + wg_p(R) + g[WG_S+h];
#ifdef QE_ILV_FAULT
        if (fault == (Up ? 3 : 4) && h == g[0]-1) continue;
#endif
        for (int b = 16*blockIdx.y; b < count; b += 16*gridDim.y) {
#ifdef QE_ILV_FAULT
            if (!Up && fault == 6 && b) break;
#endif
            const int n = min(count-b, 16);
            if constexpr (Store::bytes) store.template read<false>(W,row);
            else if constexpr (Limit == 16) {
                if (n > 8) simt_pass4<Up,16>(W, x, planes, list+b, n, row, col, store);
            } else if constexpr (Limit == 8) {
                if (n == 1)      simt_pass4<Up,1>(W, x, planes, list+b, n, row, col, store);
                else if (n == 2) simt_pass4<Up,2>(W, x, planes, list+b, n, row, col, store);
                else if (n <= 4) simt_pass4<Up,4>(W, x, planes, list+b, n, row, col, store);
                else if (n <= 8) simt_pass4<Up,8>(W, x, planes, list+b, n, row, col, store);
            } else if (n == 1) simt_pass<Up,1>(W, x, list+b, n, row, col, store);
            else if (n == 2) simt_pass<Up,2>(W, x, list+b, n, row, col, store);
            else if (n <= 4) simt_pass<Up,4>(W, x, list+b, n, row, col, store);
            else if (n <= 8) simt_pass<Up,8>(W, x, list+b, n, row, col, store);
            else             simt_pass<Up,16>(W, x, list+b, n, row, col, store);
        }
    }
}

struct SimtUp {
    static constexpr bool bytes = false;
    static constexpr bool up_projection = true;
    bf16 *act, *ref;
    bool check;
    __device__ __forceinline__ void operator()(int p, int j, float a, float b) const {
        const int i = p*1024+j;
        const bf16 gate = f2b(a), up = f2b(b);
        if (ref) {
            tile_store(ref+i, gate, check);
            tile_store(ref+i+512, up, check);
        }
        if (d_zdbg) { d_zdbg[i] = gate; d_zdbg[i+512] = up; }
        tile_store(act+p*512+j, f2b(siluf_(b2f(gate))*b2f(up)), check);
    }
};

struct SimtDown {
    static constexpr bool bytes = false;
    static constexpr bool up_projection = false;
    const int* g;
    int R;
    WideDown dst;
    bool check;
    __device__ __forceinline__ void operator()(int p, int j, float a, float b) const {
        bf16* y = dst.packet + g[wg_c(R)+p]*H + j;
        tile_store(y, f2b(a), check);
        tile_store(y+1, f2b(b), check);
        if (dst.check) {
            tile_store(dst.check + p*H+j, a, check);
            tile_store(dst.check + p*H+j+1, b, check);
        }
    }
};

template<int Limit, bool Ilv = false>
__global__ void __launch_bounds__(128) k_simt_up(PW W, const bf16* x,
        const int* g, int R, bf16* act, bf16* ref, bool seed = false,
        const float2* planes = nullptr, int cutoff = 0) {
    KT_SCOPE();
    simt_groups<true,Limit,Ilv>(W,x,planes,g,R,SimtUp{act,ref,ref && !seed},cutoff);
}

template<int Limit, bool Ilv = false>
__global__ void __launch_bounds__(128) k_simt_down(PW W, const bf16* x,
        const int* g, int R, WideDown dst, bool check, int pad,
        const float2* planes = nullptr, int cutoff = 0) {
    KT_SCOPE();
#ifdef QE_ILV_FAULT
    if (!Ilv || d_ilv_fault != 5)
#endif
    if (Limit != 16 && R == WG_BASE && !blockIdx.x && !blockIdx.y && threadIdx.x < 8)
        tile_store(dst.packet + pad*H + threadIdx.x, f2b(0.f), check);
    simt_groups<false,Limit,Ilv>(W,x,planes,g,R,SimtDown{g,R,dst,check},cutoff);
}

// Four even or four odd bytes in parallel. Mask BEFORE adding the
// replicated base too: base 241 + sentinel 15 would carry into a neighbor.
__device__ __forceinline__ void unpack9(PW const& w, int row, int i, float* v) {
    const int k = row*(w.K/8) + i;
    const uint2 s = __ldg(reinterpret_cast<const uint2*>(w.sm)+k);
    const unsigned n = __ldg(reinterpret_cast<const unsigned*>(w.nb)+k);
    constexpr unsigned B = 0x01010101u, S = 0x80808080u;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const unsigned q = (n >> (4*p)) & (15*B);
        const unsigned bad = ((q+B) & (16*B)) >> 4;
        const unsigned ok = ~(255u*bad);
        const unsigned e = ((q & ok) + B*w.base) & ok;
        const unsigned m = __byte_perm(s.x,s.y,p ? 0x7531 : 0x6420) & ok;
        const unsigned hi = (m & S) | ((e >> 1) & ~S);
        const unsigned lo = (m & ~S) | ((e << 7) & S);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned z = __byte_perm(lo,hi,j ? 0x7362 : 0x5140);
            v[4*j+p] = __uint_as_float(z << 16);
            v[4*j+p+2] = __uint_as_float(z & 0xffff0000u);
        }
    }
}

template<bool Up, int M, class Store>
__device__ __forceinline__ void pass9(const PW& W, const bf16* x, const float2* planes,
        const int* list, int n, int row, int col, Store store) {
    constexpr int K = Up ? H : 512, step = 32/M;
    const int lane = threadIdx.x & 31;
    const int slot = list[lane/step < n ? lane/step : 0];
    int t[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const int p = __shfl_sync(~0u,slot,m*step);
        t[m] = Up ? p/8 : p;
    }
    float a[2][M] = {};
#pragma unroll 1
    for (int i = lane; i < K/8; i += 32) {
        float w[2][8];
#pragma unroll
        for (int r = 0; r < 2; ++r)
            unpack9(W,row+r*(Up ? 512 : 1),i,w[r]);
        // Keep only current and next input live in source.
        auto load = [&](int m, float2* v) {
            if constexpr (M <= 2) {
                const uint4 b = reinterpret_cast<const uint4*>(x+t[m]*K)[i];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    v[j] = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&b)[j]);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    v[j] = planes[(4*t[m]+j)*(K/8)+i];
            }
        };
        float2 cur[4];
        load(0,cur);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float2 next[4];
            if (m+1 < M) load(m+1,next);
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int r = 0; r < 2; ++r)
                    a[r][m] = fmaf(w[r][2*j], cur[j].x,
                              fmaf(w[r][2*j+1], cur[j].y, a[r][m]));
            if (m+1 < M) {
#pragma unroll
                for (int j = 0; j < 4; ++j) cur[j] = next[j];
            }
        }
    }
    float sum[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int y = row+r*(Up ? 512 : 1), base = W.rp[y];
        for (int e = lane; e < W.rp[y+1]-base; e += 32) {
            const unsigned z = W.es[base+e];
            const int k = z >> 16;
            const float v = x12_escape_value(z);
#pragma unroll
            for (int m = 0; m < M; ++m)
                a[r][m] = fmaf(v, b2f(x[t[m]*K+k]), a[r][m]);
        }
        sum[r] = moe_fold_rows<16,M>(a[r],lane);
    }
    if (lane%step == 0 && lane/step < n) store(slot,col,sum[0],sum[1]);
}

// Walk the sorted suffix backwards. Stop at the same boundary where
// k_simt_*<0> stops scanning forwards. No group metadata changes on replay.
template<int Max, class Store, bool Ilv = false>
__global__ void __launch_bounds__(128, Max == 8 ? 4 : 3)
k_reg9(PW W, const bf16* x, const float2* planes, const int* g, int R, int cutoff, Store store) {
    KT_SCOPE();
    constexpr bool Up = Store::up_projection;
    constexpr int out = Up ? 1024 : H, blocks = out/8;
    const int step = gridDim.x/blocks;
    const int stream = Ilv ? blockIdx.x % step : blockIdx.x / blocks;
    const int slice = Ilv ? blockIdx.x / step : blockIdx.x % blocks;
    const int w = 4*slice + threadIdx.x/32;
    const int col = Up ? w : 2*w;
    for (int h = g[0]-1-stream; h >= 0; h -= step) {
        const int n = g[WG_N+h];
        if (n > cutoff) break;
        const int row = g[WG_E+h]*out + col;
        const int* list = g + wg_p(R) + g[WG_S+h];
        if constexpr (Store::bytes) store.template read<true>(W,row);
        else if (n == 1) pass9<Up,1>(W,x,planes,list,n,row,col,store);
        else if (n == 2) pass9<Up,2>(W,x,planes,list,n,row,col,store);
        else if (n <= 4) pass9<Up,4>(W,x,planes,list,n,row,col,store);
        else if (n <= 8) pass9<Up,8>(W,x,planes,list,n,row,col,store);
        else if constexpr (Max == 16)
            pass9<Up,16>(W,x,planes,list,n,row,col,store);
    }
}

// One warp owns the whole packed group. Keep M=16 out of the default
// register budget and skip plane conversion for the direct BF16 tiles.
template<bool Ilv, class Store>
inline void launch_reg9(int blocks, int T, PW W, const bf16* x, const int* g, int R,
        Store store, float2* planes, int cutoff, cudaStream_t st) {
    if (cutoff > 2) {
        KTL();
        if constexpr (Store::up_projection)
            k_simt_copy<H><<<T,H/8,0,st>>>(x,planes,nullptr);
        else
            k_simt_copy<512><<<8*T,64,0,st>>>(x,planes,g);
    }
    KTL();
    if (cutoff <= 8)
        k_reg9<8,Store,Ilv><<<blocks,128,0,st>>>(W,x,planes,g,R,cutoff,store);
    else
        k_reg9<16,Store,Ilv><<<blocks,128,0,st>>>(W,x,planes,g,R,cutoff,store);
}

static int g_moe_ilv = [] {
    const char* v = std::getenv("QE_MOE_ILV");
    if (!v) return 1;
    if (*v >= '0' && *v <= '3' && !v[1]) return *v - '0';
    fprintf(stderr,"QE_MOE_ILV must be 0..3\n");
    std::exit(2);
}();

// QE_MOE_ILV=2, coverage. The in-place comparison cannot see an output that the interleaved launch never writes:
// the reference launch left the expected value there. So after it, move the reference outputs of every local pair
// aside, put a sentinel in their place, run the interleaved launch again without any comparison, then compare.
// These kernels enumerate the pairs of the placement table, not the tiles, so they do not depend on the mapping.
struct IlvCov { bf16 *act = nullptr, *z = nullptr, *packet = nullptr; float* raw = nullptr; };
static IlvCov g_ilv_cov;
static __device__ unsigned long long d_ilv_cov[8];  // up, down: [pairs saved, pairs compared, bad words, sentinel in the reference]
constexpr unsigned short ILV_S16 = 0x7fa5;  // NaN payloads that no projection or conversion produces
constexpr unsigned ILV_S32 = 0x7fa5a5a5u;

template<bool Cmp, class T> __device__ __forceinline__ unsigned ilv_cell(T* live, T* saved) {
    using U = std::conditional_t<sizeof(T) == 2, unsigned short, unsigned>;
    constexpr U s = sizeof(T) == 2 ? U(ILV_S16) : U(ILV_S32);
    U *a = reinterpret_cast<U*>(live), *b = reinterpret_cast<U*>(saved);
    if constexpr (Cmp) return *a != *b;
    const U v = *a;
    *b = v; *a = s;
    return v == s;
}
// One CTA per original top-8 slot. Up: act [512], z [1024]. Down: packet row [H], raw row [H], and the pad.
template<bool Up, bool Cmp>
__global__ void k_ilv_cov(const int* g, int R, bf16* act, bf16* z, WideDown dst, int pad, IlvCov s) {
    const int p = blockIdx.x, t = threadIdx.x;
    unsigned bad = 0;
    const bool local = g[WG_T+p] >= 0;
    if constexpr (Up) {
        if (local) {
            for (int j = t; j < 512; j += blockDim.x) bad += ilv_cell<Cmp>(act+p*512+j, s.act+p*512+j);
            if (z) for (int j = t; j < 1024; j += blockDim.x) bad += ilv_cell<Cmp>(z+p*1024+j, s.z+p*1024+j);
        }
    } else {
        if (local) for (int j = t; j < H; j += blockDim.x) {
            bad += ilv_cell<Cmp>(dst.packet + g[wg_c(R)+p]*H + j, s.packet+p*H+j);
            if (dst.check) bad += ilv_cell<Cmp>(dst.check+p*H+j, s.raw+p*H+j);
        }
        if (!p && R == WG_BASE && t < 8) bad += ilv_cell<Cmp>(dst.packet+pad*H+t, s.packet+8*WG_ROWS*H+t);
    }
    auto* c = d_ilv_cov + (Up ? 0 : 4);
    if (local && !t) atomicAdd(c+Cmp, 1ull);
    if (bad) atomicAdd(c+(Cmp ? 2 : 3), (unsigned long long)bad);
}
static void ilv_cov_alloc() {
    const size_t P = 8*WG_ROWS;
    CK(cudaMalloc(&g_ilv_cov.act, P*512*sizeof(bf16)));
    CK(cudaMalloc(&g_ilv_cov.z, P*1024*sizeof(bf16)));
    CK(cudaMalloc(&g_ilv_cov.packet, (P*H+8)*sizeof(bf16)));
    CK(cudaMalloc(&g_ilv_cov.raw, P*H*sizeof(float)));
}
// Outside capture, after eager execution or replay. Fails on a difference, an output the reference itself did not
// write, or an unbalanced count.
static bool ilv_cov_read(unsigned long long (&c)[8]) {
    CK(cudaMemcpyFromSymbol(c, d_ilv_cov, sizeof c));
    return !c[2] && !c[3] && !c[6] && !c[7] && c[0] == c[1] && c[4] == c[5] && c[0] == c[4];
}
static void moe_ilv_report(cudaStream_t st) {
    ilv_runs_report(g_rank);
    if (g_moe_ilv != 2) return;
    unsigned long long c[8];
    CK(cudaStreamSynchronize(st));
    const bool ok = ilv_cov_read(c);
    static unsigned long long next = 1;
    if (ok && c[1] < next) return;
    while (next <= c[1]) next *= 2;
    fprintf(stderr, "rank %d QE_MOE_ILV=2 coverage %s: up pairs %llu/%llu bad words %llu unwritten reference %llu, down pairs %llu/%llu bad words %llu unwritten reference %llu\n",
            g_rank, ok ? "ok" : "mismatch", c[1], c[0], c[2], c[3], c[5], c[4], c[6], c[7]);
    if (!ok) { fflush(stderr); _exit(3); }
}

// The interleave maps x = slice*step + stream, a bijection only when the grid is a whole number of groups of slices.
static bool ilv_grid_ok(unsigned x, int slices) { return x >= unsigned(slices) && x % slices == 0; }
static void ilv_require(unsigned x, int slices, const char* what) {
    if (ilv_grid_ok(x, slices)) return;
    fprintf(stderr, "rank %d: FATAL: MoE %s grid of %u blocks is not a multiple of %d\n", g_rank, what, x, slices);
    fflush(stderr); _exit(3);
}

static cudaStream_t moe_side;
static cudaEvent_t moe_go, moe_done;

static void moe_ilv_init(int mode) {
    if (mode == 2) ilv_cov_alloc();
#ifdef QE_ILV_FAULT
    const int fault = getenv("QE_ILV_FAULT") ? atoi(getenv("QE_ILV_FAULT")) : 0;
    CK(cudaMemcpyToSymbol(d_ilv_fault, &fault, sizeof fault));
    fprintf(stderr, "rank %d TEST BINARY: QE_ILV_FAULT=%d\n", g_rank, fault);
#endif
    if (mode == 3) {
        // KT indexes timestamps by serial kernel execution order.
#ifdef QE_KT
        fprintf(stderr,"QE_MOE_ILV=3 requires a build without QE_KT\n");
        std::exit(2);
#endif
        CK(cudaStreamCreateWithFlags(&moe_side,cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&moe_go,cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&moe_done,cudaEventDisableTiming));
    }
    int dev, sm;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,dev));
    auto active = [](auto f) {
        int n;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n,f,128,0));
        return n;
    };
    auto report = [&](auto tag) {
        constexpr bool I = decltype(tag)::value;
        fprintf(stderr,"rank %d multiProcessorCount=%d ilv=%d CTAs/SM k_simt_up<0>=%d "
                "k_simt_down<0>=%d k_reg9 up/down max8=%d/%d max16=%d/%d\n",
                g_rank,sm,I,active(k_simt_up<0,I>),active(k_simt_down<0,I>),
                active(k_reg9<8,SimtUp,I>),active(k_reg9<8,SimtDown,I>),
                active(k_reg9<16,SimtUp,I>),active(k_reg9<16,SimtDown,I>));
    };
    report(std::false_type{});
    report(std::true_type{});
}

// One fork per projection. Join before reusing either scratch plane or
// consuming the output. Both event edges lie within one capture segment.
template<class F>
inline void moe_schedule(int mode, bool check, cudaStream_t st, F issue) {
    if (mode == 3) {
        CK(cudaEventRecord(moe_go,st));
        CK(cudaStreamWaitEvent(moe_side,moe_go,0));
        issue(std::false_type{},check,moe_side);
        CK(cudaEventRecord(moe_done,moe_side));
        CK(cudaStreamWaitEvent(st,moe_done,0));
        return;
    }
    if (mode != 1) issue(std::false_type{},check,st);
    if (mode == 2) KTL();
    if (mode) issue(std::true_type{},mode == 2 || check,st);
}

// cutoff == 0 uses just mode 1, including for the in-place reference.
inline void launch11_up(int blocks, int T, PW W, const bf16* x, const int* g, int R,
        bf16* act, bf16* ref, bool check, float2* planes, int cutoff, cudaStream_t st, int mode = 0) {
    ilv_require(blocks, 1024/8, "up");
    auto issue = [&](auto tag, bool cmp, cudaStream_t side) {
        constexpr bool I = decltype(tag)::value;
        k_simt_up<0,I><<<blocks,128,0,st>>>(W,x,g,R,act,ref,!cmp,nullptr,cutoff);
        if (cutoff) launch_reg9<I>(blocks,T,W,x,g,R,SimtUp{act,ref,cmp},planes,cutoff,side);
        ilv_launched(true, I);
    };
    moe_schedule(mode,check,st,issue);
    if (mode == 2) {
        KTL(); k_ilv_cov<true,false><<<8*T,256,0,st>>>(g,R,act,ref,WideDown{},0,g_ilv_cov);
        KTL(); issue(std::true_type{},false,st);
        KTL(); k_ilv_cov<true,true><<<8*T,256,0,st>>>(g,R,act,ref,WideDown{},0,g_ilv_cov);
    }
}

inline void launch11_down(dim3 grid, int T, PW W, const bf16* x, const int* g, int R,
        WideDown dst, bool check, float2* planes, int cutoff, cudaStream_t st, int mode = 0) {
    ilv_require(grid.x, H/8, "down");
    auto issue = [&](auto tag, bool cmp, cudaStream_t side) {
        constexpr bool I = decltype(tag)::value;
        // Only the prefix writes the pad and uses DOWN_SPLIT, even if empty.
        k_simt_down<0,I><<<grid,128,0,st>>>(W,x,g,R,dst,cmp,rx_moec_cap(T),nullptr,cutoff);
        if (cutoff) launch_reg9<I>(grid.x,T,W,x,g,R,SimtDown{g,R,dst,cmp},planes,cutoff,side);
        ilv_launched(false, I);
    };
    moe_schedule(mode,check,st,issue);
    if (mode == 2) {
        const int pad = rx_moec_cap(T);
        KTL(); k_ilv_cov<false,false><<<8*T,256,0,st>>>(g,R,nullptr,nullptr,dst,pad,g_ilv_cov);
        KTL(); issue(std::true_type{},false,st);
        KTL(); k_ilv_cov<false,true><<<8*T,256,0,st>>>(g,R,nullptr,nullptr,dst,pad,g_ilv_cov);
    }
}

#include "moe_plan.cuh"

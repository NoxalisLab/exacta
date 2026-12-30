// Core CUDA kernels of the engine. Every kernel documents its rounding points; they follow the
// reference implementation (see engine/spec/*.md) so that the engine reproduces the BF16 model.
#pragma once
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using bf16 = __nv_bfloat16;
#include <utility>
#include <vector>
#define pdl_launch(...) pdl_launch_(PDL_LINE_OFS + __LINE__, __VA_ARGS__)
#define PDL_LINE_OFS 100000

// Programmatic dependent launch: a kernel launched with pdl_launch may start while the previous kernel
// of the stream finishes; every kernel first lets its own dependents launch, then waits until its
// predecessor has completed and its writes are visible (griddepcontrol.wait), before touching memory.
// The order of all memory accesses between kernels is therefore unchanged. QE_PDL=0: plain launches.
__device__ __forceinline__ void pdl_enter() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
// -DQE_KT (diagnosis build only; the default build has none of this): every kernel records two device
// timestamps, its start (block 0 after griddepcontrol.wait, i.e. after its predecessor completed) and its end
// (thread 0 of the last block to exit), in execution order. The host pairs them with labels noted at capture.
#ifdef QE_KT
constexpr unsigned KT_MAX = 4096;
static __device__ unsigned kt_on, kt_n;
static __device__ unsigned long long kt_ts[2 * KT_MAX], kt_rx[2 * KT_MAX];
__device__ __forceinline__ unsigned long long kt_now() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
struct KtScope {
    __device__ __forceinline__ KtScope() {
        if (kt_on && threadIdx.x == 0 && (blockIdx.x | blockIdx.y | blockIdx.z) == 0) { const unsigned i = kt_n; kt_n = i + 1; if (i < KT_MAX) kt_ts[2 * i] = kt_now(); }
    }
    __device__ __forceinline__ ~KtScope() {
        if (kt_on && threadIdx.x == 0) { const unsigned i = kt_n - 1; if (i < KT_MAX) kt_ts[2 * i + 1] = kt_now(); }
    }
};
__device__ __forceinline__ void kt_rx_mark(int k) { if (kt_on) { const unsigned i = kt_n - 1; if (i < KT_MAX) kt_rx[2 * i + k] = kt_now(); } }
#define pdl_enter() pdl_enter(); KtScope kt_scope_
#define KT_SCOPE() KtScope kt_scope_
#define KT_RX(k) kt_rx_mark(k)
struct KtLab { const char* name; int layer; };
inline std::vector<KtLab>* g_kt_lab = nullptr; inline const char* g_kt_name = "?"; inline int g_kt_layer = -1;
#define KTP(nm) (g_kt_name = (nm))
#define KTLAYER(l) (g_kt_layer = (l))
#define KTL() do { if (g_kt_lab) g_kt_lab->push_back({g_kt_name, g_kt_layer}); } while (0)
#else
#define KT_SCOPE() ((void)0)
#define KT_RX(k) ((void)0)
#define KTP(nm) ((void)0)
#define KTLAYER(l) ((void)0)
#define KTL() ((void)0)
#endif
static bool g_pdl = !getenv("QE_PDL") || atoi(getenv("QE_PDL")) != 0;
// QE_PDL_LINES="a-b,c-d": only the launch sites on those lines (kernels.cuh: line + 100000, router_split.cuh: + 120000, gdn_defer.cuh: + 130000, waves.cuh: + 140000, waves_run.cuh: + 150000, hcparts.cuh: + 160000) use PDL (diagnosis).
static bool pdl_line(int line) {
    static std::vector<std::pair<int, int>> r; static bool init = false;
    if (!init) {
        init = true;
        if (const char* e = getenv("QE_PDL_LINES")) { int a, b, n = 0; while (sscanf(e, "%d-%d%n", &a, &b, &n) == 2) { r.push_back({a, b}); e += n; if (*e == ',') e++; else break; } }
    }
    if (r.empty()) return true;
    for (auto& x : r) if (line >= x.first && line <= x.second) return true;
    return false;
}
template <typename... KArgs, typename... Args>
static void pdl_launch_(int line, void (*k)(KArgs...), dim3 g, dim3 b, size_t smem, cudaStream_t st, Args&&... args) {
    KTL();
    cudaLaunchConfig_t c = {}; c.gridDim = g; c.blockDim = b; c.dynamicSmemBytes = smem; c.stream = st;
    cudaLaunchAttribute a[1]; a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; a[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = a; c.numAttrs = g_pdl && pdl_line(line) ? 1 : 0;
    cudaError_t e = cudaLaunchKernelEx(&c, k, std::forward<Args>(args)...);
    if (e != cudaSuccess) { fprintf(stderr, "CUDA %s (pdl_launch)\n", cudaGetErrorString(e)); exit(1); }
}

// Several sequences can share a step. Rows of a step are grouped by sequence: segment b covers rows
// seg[3b] .. seg[3b] + seg[3b+1] - 1 and uses state slot seg[3b+2] (seg[3b+1] = 0: unused segment).
// Per-row slot[t]: the row's state slot. Caches hold MAXLEN positions per slot (cache row = slot*MAXLEN + pos).
constexpr int BMAX = 64;  // segments (sequences) per step (capacity of the segment tables; launch grids use g_seg_grid = QE_SLOTS)
constexpr int SNAPS = 7;  // speculative rows that can be rolled back per sequence (drafts per step <= SNAPS)
__device__ __forceinline__ size_t cache_row(const int* slot, int t, int maxlen, const int* pos) {
    return (size_t)(slot ? slot[t] : 0) * maxlen + pos[t];
}

__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2b(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float rb(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }  // round through bf16
__device__ __forceinline__ float sigmoidf_(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.f + __expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// QE_FOLD16 bits: 1 = HC up, 2 = four-row block GEMVs.
inline int g_fold16 = getenv("QE_FOLD16") ? atoi(getenv("QE_FOLD16")) : 3;  // default 3 (validated dc29)

// Route each sum to lane 2*m. At distance D, bit D selects
// the token half. Preserve the lane-zero tree's operand order.
template<int D = 16>
__device__ __forceinline__ float fold16(float (&a)[16], int lane) {
    if constexpr (D == 1) {
        return __fadd_rn(a[0], __shfl_xor_sync(0xffffffffu, a[0], 1));
    } else {
        const bool hi = (lane & D) != 0;
#pragma unroll
        for (int i = 0; i < D / 2; ++i) {
            const float x = a[i], y = a[i + D / 2];
            const float p = __shfl_xor_sync(0xffffffffu, hi ? x : y, D);
            a[i] = __fadd_rn(hi ? p : x, hi ? y : p);
        }
        return fold16<D / 2>(a, lane);
    }
}

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v;
}
// Block-wide sum for blockDim.x <= 1024; `sh` needs 32 floats.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float r = lane < nw ? sh[lane] : 0.f;
    return warp_sum(r);
}

// ---------------------------------------------------------------------------------------------
// Lossless 12-bit weight format ("x12"). A bf16 weight is sign(1) | exponent(8) | mantissa(7). In
// this model, 15 consecutive exponent values hold ~99.97 % of every tensor's weights, so each weight
// is stored as one byte sm = sign | mantissa and one nibble n = exponent - base (0..14). The value is
// rebuilt bit for bit. Weights whose exponent falls outside the window (n = 15, decoded as 0 by the
// main loop) are listed per row in `es` (col << 16 | bf16 bits) and added exactly in fp32.
// Reads 1.5 bytes per weight instead of 2.
// ---------------------------------------------------------------------------------------------
struct PW {
    const uint8_t* sm;   // [rows][K]
    const uint8_t* nb;   // [rows][K/2], weight j in nibble j%2 of byte j/2 (low nibble first)
    const int* rp;       // [rows+1] escape range per row
    const uint32_t* es;  // escapes: col << 16 | bf16 bits
    int base, rows, K;
    const bf16* dec = nullptr;  // QE_DENSE_BF16: the same weights decoded to bf16 with escapes zero (prompt GEMMs only)
};

__device__ __forceinline__ void x12_unpack8(uint2 s, uint32_t n, int base, float* w) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
        uint32_t b = ((j < 4 ? s.x : s.y) >> (8 * (j & 3))) & 0xFFu;
        uint32_t nn = (n >> (4 * j)) & 0xFu;
        uint32_t bits = ((b & 0x80u) << 24) | ((uint32_t)(base + nn) << 23) | ((b & 0x7Fu) << 16);
        w[j] = nn == 15u ? 0.f : __uint_as_float(bits);
    }
}
__device__ __forceinline__ float x12_escape_value(uint32_t e) { return __uint_as_float((e & 0xFFFFu) << 16); }

// Packed variant of k_gemv: same reduction order inside a lane (pairs of products), escapes added
// by the lanes before the warp reduction.
// NC > 1: NC chunks of M rows in one launch, the NC warps of an output row adjacent (its weights read from DRAM
// once, then from cache); each warp does k_pgemv<M>'s operations on its chunk (rows c*M .. c*M+M-1).
template <int M, typename OutT, int NC = 1>
__global__ void __launch_bounds__(256) k_pgemv(PW W, const bf16* __restrict__ x, int ldx, OutT* __restrict__ y, int ldy) { pdl_enter();
    const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, row = gw / NC, lane = threadIdx.x & 31;
    if (row >= W.rows) return;
    if constexpr (NC > 1) { const int c = gw % NC; x += (size_t)c * M * ldx; y += (size_t)c * M * ldy; }
    const int K = W.K;
    const uint2* s2 = reinterpret_cast<const uint2*>(W.sm + (size_t)row * K);
    const uint32_t* n4 = reinterpret_cast<const uint32_t*>(W.nb + (size_t)row * (K / 2));
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; m++) acc[m] = 0.f;
    constexpr int U = 4;  // loads of U iterations in flight before the (unchanged, in-order) arithmetic
    for (int i0 = lane; i0 < K / 8; i0 += 32 * U) {
        uint2 sv[U]; uint32_t nv[U];
#pragma unroll
        for (int u = 0; u < U; u++) { int i = i0 + 32 * u; if (i < K / 8) { sv[u] = __ldg(s2 + i); nv[u] = __ldg(n4 + i); } }
#pragma unroll
        for (int u = 0; u < U; u++) {
        const int i = i0 + 32 * u; if (i >= K / 8) break;
        float w[8];
        x12_unpack8(sv[u], nv[u], W.base, w);
#pragma unroll
        for (int m = 0; m < M; m++) {
            uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)m * ldx + i * 8);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 b = __bfloat1622float2(xp[j]);
                acc[m] = fmaf(w[2 * j], b.x, fmaf(w[2 * j + 1], b.y, acc[m]));
            }
        }
        }
    }
    for (int e = W.rp[row] + lane; e < W.rp[row + 1]; e += 32) {
        uint32_t v = W.es[e]; float wv = x12_escape_value(v); int c = v >> 16;
#pragma unroll
        for (int m = 0; m < M; m++) acc[m] = fmaf(wv, b2f(x[(size_t)m * ldx + c]), acc[m]);
    }
#pragma unroll
    for (int m = 0; m < M; m++) {
        float v = warp_sum(acc[m]);
        if (lane == 0) {
            if constexpr (sizeof(OutT) == 2) y[(size_t)m * ldy + row] = f2b(v);
            else y[(size_t)m * ldy + row] = v;
        }
    }
}

template <int M, typename OutT>
__global__ void __launch_bounds__(256) k_pgemv_rowblock(PW W, const bf16* __restrict__ x, int ldx, OutT* __restrict__ y, int ldy) { pdl_enter();
    int row = blockIdx.x;
    const int K = W.K;
    const uint2* s2 = reinterpret_cast<const uint2*>(W.sm + (size_t)row * K);
    const uint32_t* n4 = reinterpret_cast<const uint32_t*>(W.nb + (size_t)row * (K / 2));
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; m++) acc[m] = 0.f;
    constexpr int U = 4;  // loads of U iterations in flight before the (unchanged, in-order) arithmetic
    for (int i0 = threadIdx.x; i0 < K / 8; i0 += 256 * U) {
        uint2 sv[U]; uint32_t nv[U];
#pragma unroll
        for (int u = 0; u < U; u++) { int i = i0 + 256 * u; if (i < K / 8) { sv[u] = __ldg(s2 + i); nv[u] = __ldg(n4 + i); } }
#pragma unroll
        for (int u = 0; u < U; u++) {
        const int i = i0 + 256 * u; if (i >= K / 8) break;
        float w[8];
        x12_unpack8(sv[u], nv[u], W.base, w);
#pragma unroll
        for (int m = 0; m < M; m++) {
            uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)m * ldx + i * 8);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 b = __bfloat1622float2(xp[j]);
                acc[m] = fmaf(w[2 * j], b.x, fmaf(w[2 * j + 1], b.y, acc[m]));
            }
        }
        }
    }
    for (int e = W.rp[row] + threadIdx.x; e < W.rp[row + 1]; e += 256) {
        uint32_t v = W.es[e]; float wv = x12_escape_value(v); int c = v >> 16;
#pragma unroll
        for (int m = 0; m < M; m++) acc[m] = fmaf(wv, b2f(x[(size_t)m * ldx + c]), acc[m]);
    }
    __shared__ float sh[M][8];
#pragma unroll
    for (int m = 0; m < M; m++) {
        float v = warp_sum(acc[m]);
        if ((threadIdx.x & 31) == 0) sh[m][threadIdx.x >> 5] = v;
    }
    __syncthreads();
    if (threadIdx.x < M) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) v += sh[threadIdx.x][w];
        if constexpr (sizeof(OutT) == 2) y[(size_t)threadIdx.x * ldy + row] = f2b(v);
        else y[(size_t)threadIdx.x * ldy + row] = v;
    }
}

// Two output rows per warp (rows 2w, 2w+1): each activation load serves both rows; every output has k_pgemv's
// operations (lane order, U = 4 loads ahead, nested fmaf, escapes by lane stride 32, warp_sum).
template <int M, typename OutT, int NC = 1>  // NC: as k_pgemv
__global__ void __launch_bounds__(256) k_pgemv2(PW W, const bf16* __restrict__ x, int ldx, OutT* __restrict__ y, int ldy) { pdl_enter();
    const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, row0 = (gw / NC) * 2, lane = threadIdx.x & 31;
    if (row0 >= W.rows) return;
    if constexpr (NC > 1) { const int c = gw % NC; x += (size_t)c * M * ldx; y += (size_t)c * M * ldy; }
    const int nr = min(2, W.rows - row0);
    const int K = W.K;
    float acc[2][M];
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
        for (int m = 0; m < M; m++) acc[r][m] = 0.f;
    constexpr int U = 4;
    for (int i0 = lane; i0 < K / 8; i0 += 32 * U) {
        uint2 sv[2][U]; uint32_t nv[2][U];
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int rw = row0 + (r < nr ? r : 0);
            const uint2* s2 = reinterpret_cast<const uint2*>(W.sm + (size_t)rw * K);
            const uint32_t* n4 = reinterpret_cast<const uint32_t*>(W.nb + (size_t)rw * (K / 2));
#pragma unroll
            for (int u = 0; u < U; u++) { int i = i0 + 32 * u; if (i < K / 8) { sv[r][u] = __ldg(s2 + i); nv[r][u] = __ldg(n4 + i); } }
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
        const int i = i0 + 32 * u; if (i >= K / 8) break;
        float w[2][8];
#pragma unroll
        for (int r = 0; r < 2; r++) x12_unpack8(sv[r][u], nv[r][u], W.base, w[r]);
#pragma unroll
        for (int m = 0; m < M; m++) {
            uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)m * ldx + i * 8);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 b = __bfloat1622float2(xp[j]);
#pragma unroll
                for (int r = 0; r < 2; r++) acc[r][m] = fmaf(w[r][2 * j], b.x, fmaf(w[r][2 * j + 1], b.y, acc[r][m]));
            }
        }
        }
    }
    for (int r = 0; r < nr; r++) {
        const int row = row0 + r;
        for (int e = W.rp[row] + lane; e < W.rp[row + 1]; e += 32) {
            uint32_t v = W.es[e]; float wv = x12_escape_value(v); int c = v >> 16;
#pragma unroll
            for (int m = 0; m < M; m++) acc[r][m] = fmaf(wv, b2f(x[(size_t)m * ldx + c]), acc[r][m]);
        }
#pragma unroll
        for (int m = 0; m < M; m++) {
            float v = warp_sum(acc[r][m]);
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 2) y[(size_t)m * ldy + row] = f2b(v);
                else y[(size_t)m * ldy + row] = v;
            }
        }
    }
}
// R output rows per warp, NC chunks of M tokens per launch (warps of the same row group adjacent). Every output has
// k_pgemv<M>'s operations: lane i0 order, U = 4 loads ahead, nested fmaf, escapes by lane stride 32, warp_sum.
template <int M, int R, typename OutT, int NC = 1>
__global__ void __launch_bounds__(256) k_pgemvR(PW W, const bf16* __restrict__ x, int ldx, OutT* __restrict__ y, int ldy) { pdl_enter();
    const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, row0 = (gw / NC) * R, lane = threadIdx.x & 31;
    if (row0 >= W.rows) return;
    if constexpr (NC > 1) { const int c = gw % NC; x += (size_t)c * M * ldx; y += (size_t)c * M * ldy; }
    const int nr = min(R, W.rows - row0);
    const int K = W.K;
    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int m = 0; m < M; m++) acc[r][m] = 0.f;
    constexpr int U = 4;
    for (int i0 = lane; i0 < K / 8; i0 += 32 * U) {
        uint2 sv[R][U]; uint32_t nv[R][U];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const int rw = row0 + (r < nr ? r : 0);
            const uint2* s2 = reinterpret_cast<const uint2*>(W.sm + (size_t)rw * K);
            const uint32_t* n4 = reinterpret_cast<const uint32_t*>(W.nb + (size_t)rw * (K / 2));
#pragma unroll
            for (int u = 0; u < U; u++) { int i = i0 + 32 * u; if (i < K / 8) { sv[r][u] = __ldg(s2 + i); nv[r][u] = __ldg(n4 + i); } }
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
        const int i = i0 + 32 * u; if (i >= K / 8) break;
        float w[R][8];
#pragma unroll
        for (int r = 0; r < R; r++) x12_unpack8(sv[r][u], nv[r][u], W.base, w[r]);
#pragma unroll
        for (int m = 0; m < M; m++) {
            uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)m * ldx + i * 8);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 b = __bfloat1622float2(xp[j]);
#pragma unroll
                for (int r = 0; r < R; r++) acc[r][m] = fmaf(w[r][2 * j], b.x, fmaf(w[r][2 * j + 1], b.y, acc[r][m]));
            }
        }
        }
    }
    for (int r = 0; r < nr; r++) {
        const int row = row0 + r;
        for (int e = W.rp[row] + lane; e < W.rp[row + 1]; e += 32) {
            uint32_t v = W.es[e]; float wv = x12_escape_value(v); int c = v >> 16;
#pragma unroll
            for (int m = 0; m < M; m++) acc[r][m] = fmaf(wv, b2f(x[(size_t)m * ldx + c]), acc[r][m]);
        }
#pragma unroll
        for (int m = 0; m < M; m++) {
            float v = warp_sum(acc[r][m]);
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 2) y[(size_t)m * ldy + row] = f2b(v);
                else y[(size_t)m * ldy + row] = v;
            }
        }
    }
}
inline int g_gemv_r = getenv("QE_GEMV_R") ? atoi(getenv("QE_GEMV_R")) : 1;  // 1: k_pgemvR for 16-row GEMVs (2 rows per warp) and K <= 256 above 16 rows (4 rows per warp, 16-row chunks in one launch); same bits
inline int g_gemv2 = getenv("QE_GEMV2") ? atoi(getenv("QE_GEMV2")) : 32;  // K = 2048, N > 512, above 16 rows: chunks of 32 (default, sat11 16/12) or 16 rows with 2 outputs per warp (0: off)

// R output rows per block (rows R*b .. R*b+R-1): each activation load serves the R rows; every output has
// k_pgemv_rowblock's operations (thread i0 order, U = 4 loads ahead, nested fmaf, its escapes by thread stride
// 256, warp_sum, then the 8 warps summed in order).
template <int M, int R, typename OutT, int NC = 1, bool Fold = false>
__global__ void __launch_bounds__(256) k_pgemv_rowblock_r(PW W, const bf16* __restrict__ x, int ldx, OutT* __restrict__ y, int ldy) { pdl_enter();
    const int row0 = (blockIdx.x / NC) * R;
    if constexpr (NC > 1) { const int c = blockIdx.x % NC; x += (size_t)c * M * ldx; y += (size_t)c * M * ldy; }
    const int K = W.K;
    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int m = 0; m < M; m++) acc[r][m] = 0.f;
    constexpr int U = 4;
    for (int i0 = threadIdx.x; i0 < K / 8; i0 += 256 * U) {
        uint2 sv[R][U]; uint32_t nv[R][U];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint2* s2 = reinterpret_cast<const uint2*>(W.sm + (size_t)(row0 + r) * K);
            const uint32_t* n4 = reinterpret_cast<const uint32_t*>(W.nb + (size_t)(row0 + r) * (K / 2));
#pragma unroll
            for (int u = 0; u < U; u++) { int i = i0 + 256 * u; if (i < K / 8) { sv[r][u] = __ldg(s2 + i); nv[r][u] = __ldg(n4 + i); } }
        }
#pragma unroll
        for (int u = 0; u < U; u++) {
        const int i = i0 + 256 * u; if (i >= K / 8) break;
        float w[R][8];
#pragma unroll
        for (int r = 0; r < R; r++) x12_unpack8(sv[r][u], nv[r][u], W.base, w[r]);
#pragma unroll
        for (int m = 0; m < M; m++) {
            uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)m * ldx + i * 8);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 b = __bfloat1622float2(xp[j]);
#pragma unroll
                for (int r = 0; r < R; r++) acc[r][m] = fmaf(w[r][2 * j], b.x, fmaf(w[r][2 * j + 1], b.y, acc[r][m]));
            }
        }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++)
        for (int e = W.rp[row0 + r] + threadIdx.x; e < W.rp[row0 + r + 1]; e += 256) {
            uint32_t v = W.es[e]; float wv = x12_escape_value(v); int c = v >> 16;
#pragma unroll
            for (int m = 0; m < M; m++) acc[r][m] = fmaf(wv, b2f(x[(size_t)m * ldx + c]), acc[r][m]);
        }
    __shared__ float sh[Fold ? 8 : R * M][Fold ? R * M : 8];
#pragma unroll
    for (int r = 0; r < R; r++) {
        if constexpr (Fold) {
            const int lane = threadIdx.x & 31;
            const float v = fold16(acc[r], lane);
            if (!(lane & 1)) sh[threadIdx.x >> 5][r * M + lane / 2] = v;
        } else {
#pragma unroll
            for (int m = 0; m < M; m++) {
                float v = warp_sum(acc[r][m]);
                if ((threadIdx.x & 31) == 0) sh[r * M + m][threadIdx.x >> 5] = v;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < R * M) {
        const int r = threadIdx.x / M, m = threadIdx.x % M;
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) {
            if constexpr (Fold) v += sh[w][threadIdx.x];
            else v += sh[threadIdx.x][w];
        }
        if constexpr (sizeof(OutT) == 2) y[(size_t)m * ldy + row0 + r] = f2b(v);
        else y[(size_t)m * ldy + row0 + r] = v;
    }
}
template<class OutT, int NC>
inline auto rowblock4_kernel() {
    return (g_fold16 & 2) ? k_pgemv_rowblock_r<16, 4, OutT, NC, true>
                          : k_pgemv_rowblock_r<16, 4, OutT, NC>;
}

inline int g_rowblock_r = getenv("QE_ROWBLOCK_R") ? atoi(getenv("QE_ROWBLOCK_R")) : 4;  // 16-row chunks of row-block GEMVs: 1, 2 or 4 (default, sat10 16/12) rows per block

// N and K are taken from the packed matrix; the arguments are kept for call-site symmetry and checked.
// More than 8 tokens (prompt chunks): tensor-core GEMM over the packed weights (gemm_x12.cuh, engine.cu).
inline bool g_big_gemm = false; namespace x12 { static thread_local int tail_plan = 0; }  // tail_plan: gemm_x12.cuh
inline int g_gemv_mc = getenv("QE_GEMV_MC") ? atoi(getenv("QE_GEMV_MC")) : 2;  // decode GEMV steps of >= 64 rows: 2 = two 32-row chunks (4 of 16 for N <= 512) in one launch, weights read once
inline int g_gemv_chunk = getenv("QE_GEMV_CHUNK") ? atoi(getenv("QE_GEMV_CHUNK")) : 32;  // decode GEMV above 16 rows: chunks of 64, 32 or 16 rows  // set while a prompt chunk runs (decode steps keep the GEMV kernels)
// While a step is captured as graph segments: weight ranges read by the segment being captured (the
// replay prefetches the next segment's weights into L2 while an exchange is in flight).
inline std::vector<std::pair<const void*, size_t>>* g_wrec = nullptr;
inline void wrec(const void* p, size_t n) {
    if (g_wrec && (g_wrec->empty() || g_wrec->back().first != p)) g_wrec->push_back({p, n});
}
inline bool g_r48 = [] {
    const char* v = std::getenv("QE_R48");
    return v && std::strcmp(v, "1") == 0;
}();
inline int tile_mode(const char* key, int dflt = 0) {
    const char* v = std::getenv(key);
    if (!v) return dflt;
    if (*v >= '0' && *v <= '2' && !v[1]) return *v - '0';
    fprintf(stderr, "%s must be 0, 1 or 2\n", key);
    std::exit(2);
}
inline int g_gemv_tile = tile_mode("QE_GEMV_TILE");
inline const int g_moe_pair = tile_mode("QE_MOE_PAIR");
inline const int g_simt_moe = [] {
    const char* v = std::getenv("QE_SIMT_MOE");
    if (!v) return 1;
    if (((*v >= '0' && *v <= '4') || *v == '7' || *v == '8') && !v[1]) return *v - '0';
    if (!std::strcmp(v, "11")) return 11;
    if (!std::strcmp(v, "12")) return 12;
    fprintf(stderr, "QE_SIMT_MOE must be 0..4, 7, 8, 11 or 12\n");
    std::exit(2);
}();
inline const int g_simt9_max = [] {
    const char* v = std::getenv("QE_SIMT9_MAX");
    if (!v) return 8;
    if (*v >= '1' && *v <= '9' && !v[1]) return *v - '0';
    if (*v == '1' && v[1] >= '0' && v[1] <= '6' && !v[2]) return 10 + v[1] - '0';
    fprintf(stderr, "QE_SIMT9_MAX must be 1..16\n");
    std::exit(2);
}();

// Mode 2 runs the original launch into the destination first. Each new
// output has one writer. Compare before overwriting, including on replay.
__device__ __forceinline__ unsigned tile_bits(bf16 v) { return __bfloat16_as_ushort(v); }
__device__ __forceinline__ unsigned tile_bits(float v) { return __float_as_uint(v); }
template<class T>
__device__ __forceinline__ void tile_store(T* dst, T v, bool check) {
    if (check && tile_bits(*dst) != tile_bits(v)) {
        printf("x12 tile mismatch at %p: old %08x new %08x\n", (void*)dst, tile_bits(*dst), tile_bits(v));
        asm volatile("trap;");
    }
    *dst = v;
}

__device__ __forceinline__ float tile_scalar(float v) { return v; }
__device__ __forceinline__ float tile_scalar(bf16 v) { return b2f(v); }

// One warp. Reuse each activation across R outputs. Each lane still
// processes 8-weight vectors lane, lane+32, ... then its own escapes.
template<int K, bool Ordered = false, int R, int M, class Pair = __nv_bfloat162>
__device__ __forceinline__ void tile_dot(const PW& W, const bf16* x, int ldx,
        const int (&rows)[R], const int (&tokens)[M], int n, float (&acc)[R][M],
        const Pair* planes = nullptr) {
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int i = lane; i < K / 8; i += 32) {
        // Stage M pairs at a time. Only one of the four j planes needs
        // to be live, even for the 64-token dense kernel.
        Pair pair[M];
        auto load = [&](int j) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                if constexpr (sizeof(Pair) == sizeof(float2))
                    pair[m] = planes[(tokens[m]*4+j)*(K/8)+i];
                else
                    pair[m] = reinterpret_cast<const Pair*>(x + size_t(tokens[m])*ldx)[4*i+j];
            }
        };
        if constexpr (Ordered) load(0);
        float w[R][8];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t k = size_t(rows[r]) * K;
            uint2 s = __ldg(reinterpret_cast<const uint2*>(W.sm + k) + i);
            uint32_t b = __ldg(reinterpret_cast<const uint32_t*>(W.nb + k / 2) + i);
            x12_unpack8(s, b, W.base, w[r]);
        }
        if constexpr (Ordered) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j) load(j);
#pragma unroll
                for (int m = 0; m < M; ++m)
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        acc[r][m] = fmaf(w[r][2*j+1], tile_scalar(pair[m].y), acc[r][m]);
#pragma unroll
                for (int m = 0; m < M; ++m)
#pragma unroll
                    for (int r = 0; r < R; ++r)
                        acc[r][m] = fmaf(w[r][2*j], tile_scalar(pair[m].x), acc[r][m]);
            }
            continue;
        }
#pragma unroll
        for (int m = 0; m < M; ++m) if (m < n) {
            uint4 v = reinterpret_cast<const uint4*>(x + size_t(tokens[m]) * ldx)[i];
            const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 b = __bfloat1622float2(p[j]);
#pragma unroll
                for (int r = 0; r < R; ++r)
                    acc[r][m] = fmaf(w[r][2*j], b.x, fmaf(w[r][2*j+1], b.y, acc[r][m]));
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = rows[r];
        for (int e = W.rp[row] + lane; e < W.rp[row+1]; e += 32) {
            const uint32_t v = W.es[e];
#pragma unroll
            for (int m = 0; m < M; ++m) if (m < n)
                acc[r][m] = fmaf(x12_escape_value(v), b2f(x[size_t(tokens[m])*ldx + (v >> 16)]), acc[r][m]);
        }
    }
}

template<int C, class OutT>
__global__ void __launch_bounds__(128) k_gemv_tile(PW W, const bf16* x, int ldx,
                                                   OutT* y, int ldy, bool check) {
    pdl_enter();
    const int warp = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    const int row = 4 * (warp / C), t = 16 * (warp % C);
    if (row >= W.rows) return;
    int rows[4], tokens[16];
#pragma unroll
    for (int r = 0; r < 4; ++r) rows[r] = min(row + r, W.rows - 1);
#pragma unroll
    for (int m = 0; m < 16; ++m) tokens[m] = t + m;
    float acc[4][16] = {};
    tile_dot<2048>(W, x, ldx, rows, tokens, 16, acc);
#pragma unroll
    for (int r = 0; r < 4; ++r) if (row + r < W.rows) {
        const float v = fold16(acc[r], lane);
        if (!(lane & 1)) {
            OutT* dst = y + size_t(t + lane / 2) * ldy + row + r;
            if constexpr (sizeof(OutT) == 2) tile_store(dst, f2b(v), check);
            else tile_store(dst, v, check);
        }
    }
}

// One warp owns both output rows across all 64 tokens. A singleton
// tail (notably shared gate row 512) must not load a duplicate row.
inline int g_once64 = tile_mode("QE_ONCE64", 1);
inline int g_once_chunk = tile_mode("QE_ONCE_CHUNK", 1);

inline int g_once_wide = tile_mode("QE_ONCE_WIDE");
inline int g_hc_once = tile_mode("QE_HC_ONCE", 1);

// Scoped to a wide target step. Graph replay uses the recorded launches.
inline thread_local int g_wide_step = 0;
struct WideStep {
    int saved = g_wide_step;
    explicit WideStep(int mode) { g_wide_step = mode; }
    ~WideStep() { g_wide_step = saved; }
};

// Eight products in the same pair order as tile_dot and k_pgemv_rowblock_r.
template<int R, int M>
__device__ __forceinline__ void once_fma(const bf16* x, int ldx, int i,
        const float (&w)[R][8], float (&a)[R][M]) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
        uint4 v = reinterpret_cast<const uint4*>(x + size_t(m) * ldx)[i];
        const auto* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 b = __bfloat1622float2(p[j]);
#pragma unroll
            for (int r = 0; r < R; ++r)
                a[r][m] = fmaf(w[r][2*j], b.x, fmaf(w[r][2*j+1], b.y, a[r][m]));
        }
    }
}

template<int M>
__device__ __forceinline__ void once_escape(uint32_t e, const bf16* x, int ldx, float (&a)[M]) {
#pragma unroll
    for (int m = 0; m < M; ++m)
        a[m] = fmaf(x12_escape_value(e), b2f(x[size_t(m)*ldx + (e >> 16)]), a[m]);
}

// One producer warp per channel. All warps consume all channels,
// each on a separate row tile (the last tile can overlap).
template<int K, int R, int M>
__device__ __forceinline__ void paired_dot(const PW& W, const bf16* x, int ldx,
        int row, float (&a)[R][M], int T = 0) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    extern __shared__ uint32_t slab[];
    if (warp < R) {
        const size_t k = size_t(row + warp) * K;
#pragma unroll 1
        for (int i = lane; i < K/8; i += 32) {
            float v[8];
            x12_unpack8(__ldg(reinterpret_cast<const uint2*>(W.sm + k) + i),
                        __ldg(reinterpret_cast<const uint32_t*>(W.nb + k/2) + i), W.base, v);
#pragma unroll
            for (int j = 0; j < 8; ++j) slab[(warp*8+j)*(K/8)+i] = __float_as_uint(v[j]);
        }
    }
    __syncthreads();
    x += size_t(T ? min(warp * M, T - M) : warp * M) * ldx;
#pragma unroll 1
    for (int i = lane; i < K/8; i += 32) {
        float w[R][8];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int j = 0; j < 8; ++j) w[r][j] = __uint_as_float(slab[(r*8+j)*(K/8)+i]);
        once_fma(x, ldx, i, w, a);
    }
    if (W.rp[row] == W.rp[row+R]) return;  // CTA-uniform
    __syncthreads();  // each row has at most K escapes
    if (warp < R) {
        const int base = W.rp[row+warp], n = W.rp[row+warp+1] - base;
        for (int e = lane; e < n; e += 32) slab[warp*K+e] = W.es[base+e];
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < R; ++r)
        for (int e = lane; e < W.rp[row+r+1] - W.rp[row+r]; e += 32)
            once_escape(slab[r*K+e], x, ldx, a[r]);
}

template<int K, int R, int T, bool Ordered = false, bool Clip = false, class OutT>
__device__ __forceinline__ void once_rows(const PW& W, const bf16* x, int ldx,
        OutT* y, int ldy, int row, bool check, int live = 0) {  // Clip: rows from live on are computed, not stored (T <= 64)
    const int lane = threadIdx.x & 31;
    constexpr int M = T > 64 ? T/2 : T;
    float a[R][M] = {};
    if constexpr (T > 64) {
        paired_dot<K>(W, x, ldx, row, a);
        y += size_t((threadIdx.x >> 5) * M) * ldy;
    } else {
        int rows[R], tok[M];
#pragma unroll
        for (int r = 0; r < R; ++r) rows[r] = row + r;
#pragma unroll
        for (int t = 0; t < M; ++t) tok[t] = t;
        tile_dot<K,Ordered>(W, x, ldx, rows, tok, M, a);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int b = 0; b < M; b += 16) {
            float v[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) v[j] = a[r][b + j];
            const float s = fold16(v, lane);
            if (!(lane & 1) && (!Clip || b + lane / 2 < live)) {
                OutT* p = y + size_t(b + lane / 2) * ldy + row + r;
                if constexpr (sizeof(OutT) == 2) tile_store(p, f2b(s), check);
                else tile_store(p, s, check);
            }
        }
    }
}

template<int K, class OutT, bool Ordered = false>
__global__ void __launch_bounds__(128) k_once64(PW W, const bf16* x, int ldx,
        OutT* y, int ldy, bool check) {
    pdl_enter();
    const int row = 2 * (blockIdx.x * 4 + threadIdx.x / 32);
    if (row >= W.rows) return;
    if (row + 1 == W.rows) once_rows<K, 1, 64,Ordered>(W, x, ldx, y, ldy, row, check);
    else once_rows<K, 2, 64,Ordered>(W, x, ldx, y, ldy, row, check);
}

template<class OutT>
inline void launch_once64(int line, int grid, cudaStream_t s, PW W, const bf16* x,
        int ldx, OutT* y, int ldy, bool check) {
    if (g_simt_moe != 7) {
        auto base = W.K == 2048 ? k_once64<2048, OutT> : k_once64<256, OutT>;
        pdl_launch_(line, base, grid, 128, 0, s, W, x, ldx, y, ldy, check);
    }
    if (g_simt_moe == 7 || g_simt_moe == 8) {
        auto test = W.K == 2048 ? k_once64<2048, OutT, true> : k_once64<256, OutT, true>;
        pdl_launch_(line, test, grid, 128, 0, s, W, x, ldx, y, ldy, check || g_simt_moe == 8);
    }
}

// One CTA owns four complete output channels. Each thread keeps its
// U x 4 packed vectors across tiles. Only 4 x 16 sums are live at once.
template<int K, class OutT>
__global__ void __launch_bounds__(256) k_hc_once(PW W, const bf16* x, int ldx,
        OutT* y, int ldy, int M, bool check) {
    pdl_enter();
    constexpr int U = K / 2048;
    const int tid = threadIdx.x, lane = tid & 31, row = blockIdx.x * 4;
    uint2 sm[U][4];
    uint32_t nb[U][4], first[4];
    int begin[4], end[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const size_t k = size_t(row+r) * K;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int i = tid + 256*u;
            sm[u][r] = __ldg(reinterpret_cast<const uint2*>(W.sm + k) + i);
            nb[u][r] = __ldg(reinterpret_cast<const uint32_t*>(W.nb + k/2) + i);
        }
        begin[r] = W.rp[row+r] + tid;
        end[r] = W.rp[row+r+1];
        first[r] = begin[r] < end[r] ? W.es[begin[r]] : 0;
    }
    // Disjoint partials per tile, so just one CTA barrier per launch.
    __shared__ float sh[8][4*128];
#pragma unroll 1
    for (int t = 0; t < M; t += 16) {
        const bf16* xt = x + size_t(t) * ldx;
        float a[4][16] = {};
#pragma unroll
        for (int u = 0; u < U; ++u) {
            float w[4][8];
#pragma unroll
            for (int r = 0; r < 4; ++r)
                x12_unpack8(sm[u][r], nb[u][r], W.base, w[r]);
            once_fma(xt, ldx, tid + 256*u, w, a);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (begin[r] < end[r]) {
                once_escape(first[r], xt, ldx, a[r]);
                for (int e = begin[r] + 256; e < end[r]; e += 256)
                    once_escape(W.es[e], xt, ldx, a[r]);
            }
            float v = fold16(a[r], lane);
            if (!(lane & 1)) sh[tid >> 5][4*t + 16*r + lane/2] = v;
        }
    }
    __syncthreads();
    for (int i = tid; i < 4*M; i += 256) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += sh[w][i];
        const int t = (i / 64) * 16 + (i & 15), r = (i / 16) & 3;
        OutT* p = y + size_t(t) * ldy + row + r;
        if constexpr (sizeof(OutT) == 2) tile_store(p, f2b(v), check);
        else tile_store(p, v, check);
    }
}

template<int K, int T, class OutT>
__global__ void __launch_bounds__(128) k_once_wide(PW W, const bf16* x, int ldx,
        OutT* y, int ldy, bool check) {
    pdl_enter();
    // At 96/128 the row and both tail decisions are uniform across the CTA.
    const int row = 2 * (T == 48 ? blockIdx.x * 4 + threadIdx.x / 32 : blockIdx.x);
    if (row >= W.rows) return;
    if (row + 1 == W.rows) once_rows<K, 1, T>(W, x, ldx, y, ldy, row, check);
    else once_rows<K, 2, T>(W, x, ldx, y, ldy, row, check);
}

#line 8100
template<int K, class OutT>
inline void launch_once_wide(const PW& W, const bf16* x, int ldx, OutT* y, int ldy,
        int M, cudaStream_t s, bool check) {
    const int pairs = (W.rows + 1) / 2;
    constexpr size_t bytes = 2 * K * sizeof(uint32_t);
    if (M == 48)
        pdl_launch((k_once_wide<K, 48, OutT>), (pairs+3)/4, 128, 0, s, W, x, ldx, y, ldy, check);
    else if (M == 96)
        pdl_launch((k_once_wide<K, 96, OutT>), pairs, 64, bytes, s, W, x, ldx, y, ldy, check);
    else
        pdl_launch((k_once_wide<K, 128, OutT>), pairs, 64, bytes, s, W, x, ldx, y, ldy, check);
}

template<class OutT>
inline void gemv_chunks(const PW&, const bf16*, int, OutT*, int, int, int, int, cudaStream_t);

#line 582
// Only replace k_pgemv2 launches. M and NC describe the original grid.
template<int M, int NC, class OutT>
inline void launch_gemv2(const PW& W, const bf16* x, int ldx, OutT* y, int ldy, cudaStream_t s) {
    if (g_gemv_tile != 1)
        pdl_launch((k_pgemv2<M, OutT, NC>), ((W.rows+1)/2 * NC + 7)/8, 256, 0, s, W, x, ldx, y, ldy);
    if (g_gemv_tile) {
        constexpr int C = M * NC / 16;
        pdl_launch((k_gemv_tile<C, OutT>), ((W.rows+3)/4 * C + 3)/4, 128, 0, s,
                   W, x, ldx, y, ldy, g_gemv_tile == 2);
    }
}

#line 8400
inline const int g_simt = tile_mode("QE_SIMT");

// One slot per v14 lane. Each stage covers 32 vectors along K.
struct SimtStage {
    uint4 x[64 * 32];
    float4 w[16][2][32];
};
static_assert(sizeof(SimtStage) == 48 * 1024);

template<class OutT>
__global__ void __launch_bounds__(512) k_simt(PW W, const bf16* x, int ldx,
        OutT* y, int ldy, int M, bool check) {
    pdl_enter();
    extern __shared__ SimtStage stages[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t0 = 64 * blockIdx.x, n0 = 16 * blockIdx.y;
    const int t = t0 + 16 * (warp >> 2), n = n0 + 4 * (warp & 3);
    const int producer = n0 + warp;
    uint2 sm;
    uint32_t nb;
    auto fetch = [&](int buf, int k) {
        // Four coalesced X copies and one packed vector per thread.
#pragma unroll
        for (int i = 0; i < 64; i += 16) {
            const int m = t0 + warp + i;
            uint4* dst = stages[buf].x + (warp + i) * 32 + lane;
            if (m < M) {
                unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
                const bf16* src = x + size_t(m) * ldx + k + 8 * lane;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             :: "r"(addr), "l"(src) : "memory");
            } else *dst = make_uint4(0, 0, 0, 0);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        if (producer < W.rows) {
            const size_t j = size_t(producer) * W.K + k + 8 * lane;
            sm = __ldg(reinterpret_cast<const uint2*>(W.sm + j));
            nb = __ldg(reinterpret_cast<const uint32_t*>(W.nb + j / 2));
        }
    };

    float a[4][16] = {};
    fetch(0, 0);
#pragma unroll 1
    for (int k = 0, buf = 0; ; k += 256, buf ^= 1) {
        SimtStage& b = stages[buf];
        float v[8] = {};
        if (producer < W.rows) x12_unpack8(sm, nb, W.base, v);
        b.w[warp][0][lane] = make_float4(v[0], v[1], v[2], v[3]);
        b.w[warp][1][lane] = make_float4(v[4], v[5], v[6], v[7]);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();  // also retires readers of the opposite buffer
        if (k + 256 < W.K) fetch(buf ^ 1, k + 256);
        if (t < M && n < W.rows) {
            float w[4][8];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float4 q = b.w[n - n0 + r][h][lane];
                    w[r][4*h] = q.x;
                    w[r][4*h+1] = q.y;
                    w[r][4*h+2] = q.z;
                    w[r][4*h+3] = q.w;
                }
            }
            const uint4* sx = b.x + (t - t0) * 32;
            once_fma(reinterpret_cast<const bf16*>(sx), 256, lane, w, a);
        }
        if (k + 256 == W.K) break;
    }

    if (t >= M) return;
#pragma unroll
    for (int r = 0; r < 4; ++r) if (n + r < W.rows) {
        const int row = n + r;
        for (int e = W.rp[row] + lane; e < W.rp[row+1]; e += 32) {
            const uint32_t z = W.es[e];
#pragma unroll
            for (int j = 0; j < 16; ++j) if (t + j < M)
                a[r][j] = fmaf(x12_escape_value(z),
                    b2f(x[size_t(t+j)*ldx + (z >> 16)]), a[r][j]);
        }
        const float sum = fold16(a[r], lane);
        const int m = t + lane / 2;
        if (!(lane & 1) && m < M) {
            OutT* dst = y + size_t(m) * ldy + row;
            if constexpr (sizeof(OutT) == 2) tile_store(dst, f2b(sum), check);
            else tile_store(dst, sum, check);
        }
    }
}

template<class OutT>
inline void launch_simt(const PW& W, const bf16* x, int ldx, OutT* y, int ldy,
        int M, cudaStream_t s) {
    constexpr int bytes = 2 * sizeof(SimtStage);
    static thread_local int configured = -1;
    int device;
    cudaError_t err = cudaGetDevice(&device);
    if (err == cudaSuccess && configured != device) {
        err = cudaFuncSetAttribute(k_simt<OutT>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        if (err == cudaSuccess) configured = device;
    }
    if (err != cudaSuccess) {
        fprintf(stderr, "QE_SIMT setup: %s\n", cudaGetErrorString(err));
        std::exit(1);
    }
    const dim3 grid((M + 63) / 64, (W.rows + 15) / 16);
    pdl_launch(k_simt<OutT>, grid, 512, bytes, s, W, x, ldx, y, ldy, M, g_simt == 2);
}

template<class OutT>
inline void gemv_decode(const PW&, const bf16*, int, OutT*, int, int, int, int, cudaStream_t);

template <typename OutT> void x12_gemm_any(const PW& W, const bf16* x, int ldx, OutT* y, int ldy, int M, cudaStream_t s);
template <typename OutT>
inline void gemv(const PW& W, const bf16* x, int ldx, OutT* y, int ldy, int N, int K, int M, cudaStream_t s) {
    if (N != W.rows || K != W.K) { fprintf(stderr, "gemv: shape %dx%d vs packed %dx%d\n", N, K, W.rows, W.K); exit(1); }
    wrec(W.sm, (size_t)N * K); wrec(W.nb, (size_t)N * K / 2);
    if ((M > 8 || x12::tail_plan > 64) && g_big_gemm) { x12_gemm_any(W, x, ldx, y, ldy, M, s); return; }
    // Only the warp-reduced family. Keep the 256-thread row-block tree separate.
    const bool simt = g_simt && M >= 64 && M <= 256 && N > 512 &&
        (K == 2048 || (N == 2048 && (K == 256 || K == 512 || K == 4096))) &&
        !(ldx & 7) && !(reinterpret_cast<uintptr_t>(x) & 15);
    if (!simt || g_simt == 2) gemv_decode(W, x, ldx, y, ldy, N, K, M, s);
    if (simt) launch_simt(W, x, ldx, y, ldy, M, s);
}

template<class OutT>
inline void gemv_decode(const PW& W, const bf16* x, int ldx, OutT* y, int ldy,
        int N, int K, int M, cudaStream_t s) {
#line 8000
    if (g_once64 && M == 64 && N > 512) {
        const int grid = (N + 7) / 8;
        const bool check = g_once64 == 2 || g_once_chunk == 2;
        if (K == 2048 && g_gemv2 >= 32 && g_gemv_mc >= 2 && !g_gemv_tile) {
            if (check) launch_gemv2<32, 2>(W, x, ldx, y, ldy, s);
            launch_once64(PDL_LINE_OFS + __LINE__, grid, s, W, x, ldx, y, ldy, check);
            return;
        }
        if (K == 256 && g_gemv_r) {
            if (check)
                pdl_launch((k_pgemvR<16, 4, OutT, 4>), ((N + 3) / 4 * 4 + 7) / 8,
                           256, 0, s, W, x, ldx, y, ldy);
            launch_once64(PDL_LINE_OFS + __LINE__, grid, s, W, x, ldx, y, ldy, check);
            return;
        }
    }
#line 8200
    const bool wide = M == 48 || M == 96 || M == 128;
    if (g_once_wide && wide && !(g_once_chunk && g_once64 && M > 64) && N > 512 &&
        ((K == 2048 && g_gemv2 >= 32 && g_gemv_mc >= 2 && !g_gemv_tile) ||
         (K == 256 && g_gemv_r))) {
        const bool check = g_once_wide == 2;
        if (check) gemv_chunks(W, x, ldx, y, ldy, N, K, M, s);
        if (K == 2048) launch_once_wide<2048>(W, x, ldx, y, ldy, M, s, check);
        else launch_once_wide<256>(W, x, ldx, y, ldy, M, s, check);
        return;
    }
    // A split TP2 step of 96 tokens has 48 local HC rows.
    const bool down = K == 8192 && (N == 260 || N == 256);
    const bool router = K == 2048 && N == 256;
    if (g_hc_once && (wide || M == 64 || (g_wide_step && M >= 16)) && (down || router) &&
        g_rowblock_r == 4 && (g_fold16 & 2)) {
        const bool check = g_hc_once == 2 || g_wide_step == 2;
        if (check) gemv_chunks(W, x, ldx, y, ldy, N, K, M, s);
        // sh holds 128 tokens. Each call needs complete 16-token tiles.
        auto kernel = down ? k_hc_once<8192, OutT> : k_hc_once<2048, OutT>;
        while (M >= 16) {
            const int m = M >= 128 ? 128 : M/16*16;
            pdl_launch(kernel, N/4, 256, 0, s, W, x, ldx, y, ldy, m, check);
            M -= m;
            if (!M) return;
            x += size_t(m)*ldx;
            y += size_t(m)*ldy;
        }
        if (!check) gemv_chunks(W, x, ldx, y, ldy, N, K, M, s);
        return;
    }
    gemv_chunks(W, x, ldx, y, ldy, N, K, M, s);
}

// Unchanged pre-wide dispatch, including QE_R48 and recursive 16-row tails.
template<class OutT>
inline void gemv_chunks(const PW& W, const bf16* x, int ldx, OutT* y, int ldy,
        int N, int K, int M, cudaStream_t s) {
#line 600
    // Three 16-token chunks per output group. Keep row-block reductions separate.
    if (g_r48 && M == 48 && g_gemv_mc >= 2) {
        // Eight warps per block, three warps per group of R output rows.
        const auto grid = [N](int R) { return (((N + R - 1) / R) * 3 + 7) / 8; };
        if (N <= 512 && K >= 1024) {
            if (g_rowblock_r == 4 && N % 4 == 0) {
                pdl_launch((rowblock4_kernel<OutT, 3>()), (N / 4) * 3, 256, 0, s, W, x, ldx, y, ldy);
                return;
            }
        } else if (g_gemv_r && K <= 256 && N > 512) {
            pdl_launch((k_pgemvR<16, 4, OutT, 3>), grid(4), 256, 0, s, W, x, ldx, y, ldy);
            return;
        } else if (g_gemv2 && K == 2048 && N > 512) {
            launch_gemv2<16, 3>(W, x, ldx, y, ldy, s);
            return;
        } else if (g_gemv_chunk >= 32) {
            pdl_launch((k_pgemv<16, OutT, 3>), grid(1), 256, 0, s, W, x, ldx, y, ldy);
            return;
        }
    }
    if (N <= 512 && K >= 1024 && M <= 16) {
        if (M == 16 && g_rowblock_r == 2 && N % 2 == 0) { pdl_launch((k_pgemv_rowblock_r<16, 2, OutT>), N / 2, 256, 0, s, W, x, ldx, y, ldy); return; }
        if (M == 16 && g_rowblock_r == 4 && N % 4 == 0) { pdl_launch((rowblock4_kernel<OutT, 1>()), N / 4, 256, 0, s, W, x, ldx, y, ldy); return; }
        switch (M) {
#define CASE(m) case m: pdl_launch((k_pgemv_rowblock<m, OutT>), N, 256, 0, s, W, x, ldx, y, ldy); return;
            CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
            CASE(9) CASE(10) CASE(11) CASE(12) CASE(13) CASE(14) CASE(15) CASE(16)
#undef CASE
        }
    }
    int blocks = (N * 32 + 255) / 256;
    if (g_gemv_r && M == 16) { pdl_launch((k_pgemvR<16, 2, OutT>), ((N + 1) / 2 * 32 + 255) / 256, 256, 0, s, W, x, ldx, y, ldy); return; }
    switch (M) {
#define CASE(m) case m: pdl_launch((k_pgemv<m, OutT>), blocks, 256, 0, s, W, x, ldx, y, ldy); break;
        CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
        CASE(9) CASE(10) CASE(11) CASE(12) CASE(13) CASE(14) CASE(15) CASE(16)
#undef CASE
        // rows are independent (same arithmetic per row whatever M): larger steps in chunks of QE_GEMV_CHUNK rows (64,
        // 32 (default) or 16; one read of the weights per chunk), then 16. The row-block kernel (N <= 512) stays at 16
        // rows per chunk: its in-block reduction is not the k_pgemv one, and solo steps use it.
        default: {
            int m0 = 0;
#line 8300
            if (g_once_chunk && g_once64 && M > 64 && N > 512 &&
                ((K == 2048 && g_gemv2 >= 32 && g_gemv_mc >= 2 && !g_gemv_tile) ||
                 (K == 256 && g_gemv_r))) {
                const bool check = g_once_chunk == 2 || g_once64 == 2;
                const int grid = (N + 7) / 8;
                for (; M - m0 >= 64; m0 += 64) {
                    const bf16* xm = x + size_t(m0) * ldx;
                    OutT* ym = y + size_t(m0) * ldy;
                    // M == 64 skips this loop and runs the original decomposition.
                    if (check) gemv_chunks(W, xm, ldx, ym, ldy, N, K, 64, s);
                    launch_once64(PDL_LINE_OFS + __LINE__, grid, s, W, xm, ldx, ym, ldy, check);
                }
                // A 176-row projection leaves 48 after two ONCE64 launches.
                // Keep the warp tree and singleton-channel handling in once_rows.
                if (g_wide_step && M > 128 && M - m0 >= 48) {
                    const bf16* xm = x + size_t(m0)*ldx;
                    OutT* ym = y + size_t(m0)*ldy;
                    const bool verify = check || g_wide_step == 2;
                    if (verify) gemv_chunks(W, xm, ldx, ym, ldy, N, K, 48, s);
                    if (K == 2048) launch_once_wide<2048>(W, xm, ldx, ym, ldy, 48, s, verify);
                    else launch_once_wide<256>(W, xm, ldx, ym, ldy, 48, s, verify);
                    m0 += 48;
                }
                if (m0 == M) return;
            }
#line 642
            if (g_gemv_r && K <= 256 && N > 512) {  // short K: 4 output rows per warp, every 16-row chunk of the step in one launch
                const int g4 = (N + 3) / 4 * 32;
                for (; M - m0 >= 64; m0 += 64) pdl_launch((k_pgemvR<16, 4, OutT, 4>), (g4 * 4 + 255) / 256, 256, 0, s, W, x + (size_t)m0 * ldx, ldx, y + (size_t)m0 * ldy, ldy);
                if (M - m0 >= 32) { pdl_launch((k_pgemvR<16, 4, OutT, 2>), (g4 * 2 + 255) / 256, 256, 0, s, W, x + (size_t)m0 * ldx, ldx, y + (size_t)m0 * ldy, ldy); m0 += 32; }
                if (M - m0 >= 16) { pdl_launch((k_pgemvR<16, 4, OutT, 1>), (g4 + 255) / 256, 256, 0, s, W, x + (size_t)m0 * ldx, ldx, y + (size_t)m0 * ldy, ldy); m0 += 16; }
            }
            if (g_gemv2 && K == 2048 && N > 512) {
                if (g_gemv2 >= 32 && g_gemv_mc >= 2)
                    for (; M - m0 >= 64; m0 += 64)
                        launch_gemv2<32, 2>(W, x + (size_t)m0 * ldx, ldx, y + (size_t)m0 * ldy, ldy, s);
                if (g_gemv2 >= 32)
                    for (; M - m0 >= 32; m0 += 32)
                        launch_gemv2<32, 1>(W, x + (size_t)m0 * ldx, ldx, y + (size_t)m0 * ldy, ldy, s);
                for (; M - m0 >= 16; m0 += 16)
                    launch_gemv2<16, 1>(W, x + (size_t)m0 * ldx, ldx, y + (size_t)m0 * ldy, ldy, s);
            }
            if (g_gemv_chunk >= 64 && !(N <= 512 && K >= 1024))
                for (; M - m0 >= 64; m0 += 64) pdl_launch((k_pgemv<64, OutT>), blocks, 256, 0, s, W, x + (size_t)m0 * ldx, ldx, y + (size_t)m0 * ldy, ldy);
            if (g_gemv_chunk >= 32 && g_gemv_mc >= 2 && !(N <= 512 && K >= 1024))
                for (; M - m0 >= 64; m0 += 64) pdl_launch((k_pgemv<32, OutT, 2>), (N * 64 + 255) / 256, 256, 0, s, W, x + (size_t)m0 * ldx, ldx, y + (size_t)m0 * ldy, ldy);
            if (g_gemv_mc >= 2 && N <= 512 && K >= 1024 && g_rowblock_r == 4 && N % 4 == 0)
                for (; M - m0 >= 64; m0 += 64) pdl_launch((rowblock4_kernel<OutT, 4>()), N, 256, 0, s, W, x + (size_t)m0 * ldx, ldx, y + (size_t)m0 * ldy, ldy);
            if (g_gemv_chunk >= 32 && !(N <= 512 && K >= 1024))
                for (; M - m0 >= 32; m0 += 32) pdl_launch((k_pgemv<32, OutT>), blocks, 256, 0, s, W, x + (size_t)m0 * ldx, ldx, y + (size_t)m0 * ldy, ldy);
            for (; m0 < M; m0 += 16) gemv(W, x + (size_t)m0 * ldx, ldx, y + (size_t)m0 * ldy, ldy, N, K, (M - m0) < 16 ? (M - m0) : 16, s);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// GEMV for M tokens: y[m][n] = sum_k W[n][k] * x[m][k]; W bf16 [N][K] row-major (nn.Linear layout),
// x bf16 [M][K] (row stride ldx), fp32 accumulation, one warp per output row, 16-byte loads.
// Output either bf16 (rounded once) or fp32. K must be a multiple of 8.
// ---------------------------------------------------------------------------------------------
template <int M, typename OutT>
__global__ void __launch_bounds__(256) k_gemv(const bf16* __restrict__ W, const bf16* __restrict__ x, int ldx,
                                              OutT* __restrict__ y, int ldy, int N, int K) { pdl_enter();
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (row >= N) return;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; m++) acc[m] = 0.f;
    for (int i = lane; i < K / 8; i += 32) {
        uint4 wv = __ldg(w4 + i);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int m = 0; m < M; m++) {
            uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)m * ldx + i * 8);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 a = __bfloat1622float2(wp[j]), b = __bfloat1622float2(xp[j]);
                acc[m] = fmaf(a.x, b.x, fmaf(a.y, b.y, acc[m]));
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; m++) {
        float v = warp_sum(acc[m]);
        if (lane == 0) {
            if constexpr (sizeof(OutT) == 2) y[(size_t)m * ldy + row] = f2b(v);
            else y[(size_t)m * ldy + row] = v;
        }
    }
}

// Small-N variant: one 256-thread block per output row (split-K), for N too small to fill the GPU
// with one warp per row.
template <int M, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_rowblock(const bf16* __restrict__ W, const bf16* __restrict__ x, int ldx,
                                                       OutT* __restrict__ y, int ldy, int N, int K) { pdl_enter();
    int row = blockIdx.x;
    const uint4* w4 = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; m++) acc[m] = 0.f;
    for (int i = threadIdx.x; i < K / 8; i += 256) {
        uint4 wv = __ldg(w4 + i);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int m = 0; m < M; m++) {
            uint4 xv = *reinterpret_cast<const uint4*>(x + (size_t)m * ldx + i * 8);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 a = __bfloat1622float2(wp[j]), b = __bfloat1622float2(xp[j]);
                acc[m] = fmaf(a.x, b.x, fmaf(a.y, b.y, acc[m]));
            }
        }
    }
    __shared__ float sh[M][8];
#pragma unroll
    for (int m = 0; m < M; m++) {
        float v = warp_sum(acc[m]);
        if ((threadIdx.x & 31) == 0) sh[m][threadIdx.x >> 5] = v;
    }
    __syncthreads();
    if (threadIdx.x < M) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) v += sh[threadIdx.x][w];
        if constexpr (sizeof(OutT) == 2) y[(size_t)threadIdx.x * ldy + row] = f2b(v);
        else y[(size_t)threadIdx.x * ldy + row] = v;
    }
}

template <typename OutT>
inline void gemv(const bf16* W, const bf16* x, int ldx, OutT* y, int ldy, int N, int K, int M, cudaStream_t s) {
    wrec(W, (size_t)N * K * 2);
    int blocks = (N * 32 + 255) / 256;
    if (N <= 512 && K >= 1024 && M <= 8) {
        switch (M) {
#define CASE(m) case m: pdl_launch((k_gemv_rowblock<m, OutT>), N, 256, 0, s, W, x, ldx, y, ldy, N, K); return;
            CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
        }
    }
    switch (M) {
#define CASE(m) case m: pdl_launch((k_gemv<m, OutT>), blocks, 256, 0, s, W, x, ldx, y, ldy, N, K); break;
        CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
        default: for (int m0 = 0; m0 < M; m0 += 8) gemv(W, x + (size_t)m0 * ldx, ldx, y + (size_t)m0 * ldy, ldy, N, K, (M - m0) < 8 ? (M - m0) : 8, s);
    }
}

// ---------------------------------------------------------------------------------------------
// Rotary table: cos/sin for rotary_dim 64 (32 frequencies), theta 1e7, stored as bf16 (spec qsa §2.3, A1).
// Row p: [cos_0..cos_31, sin_0..sin_31].
// ---------------------------------------------------------------------------------------------
__global__ void k_rope_table(bf16* table, int max_pos) { pdl_enter();
    int p = blockIdx.x, i = threadIdx.x;  // 32 threads
    if (p >= max_pos || i >= 32) return;
    float inv_freq = powf(10000000.f, -(2.f * i) / 64.f);
    float a = (float)p * inv_freq;
    table[(size_t)p * 64 + i] = f2b(cosf(a));
    table[(size_t)p * 64 + 32 + i] = f2b(sinf(a));
}

// ---------------------------------------------------------------------------------------------
// Per-head Gemma RMSNorm (x * rsqrt(mean x^2 + eps) * (1 + w)) followed by NeoX RoPE on dims 0..63.
// Rounding (spec qsa §2.2): rotated dims -> bf16 after the norm, then -> bf16 after RoPE;
// pass-through dims -> bf16 once. One block of 32*? threads per (token, head); D = head dim.
// src rows: element (t, h, d) at src[t*src_tok + h*src_head + d]; dst likewise.
// ---------------------------------------------------------------------------------------------
template <int D>
__global__ void k_norm_rope(const bf16* __restrict__ src, int src_tok, int src_head, bf16* __restrict__ dst, int dst_tok,
                            int dst_head, const bf16* __restrict__ w, const bf16* __restrict__ rope, const int* __restrict__ pos,
                            float eps, bool dst_by_pos, const int* __restrict__ slot = nullptr, int maxlen = 0) { pdl_enter();
    int t = blockIdx.y, h = blockIdx.x;
    const bf16* x = src + (size_t)t * src_tok + (size_t)h * src_head;
    // dst_by_pos: the destination row is the token's cache row (KV cache writes)
    bf16* y = dst + (dst_by_pos ? cache_row(slot, t, maxlen, pos) : (size_t)t) * dst_tok + (size_t)h * dst_head;
    __shared__ float sh[32];
    __shared__ float rot[64];
    float ss = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { float v = b2f(x[d]); ss += v * v; }
    ss = block_sum(ss, sh);
    float r = rsqrtf(ss / D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = b2f(x[d]) * r * (1.f + b2f(w[d]));
        if (d < 64) rot[d] = rb(v);
        else y[d] = f2b(v);
    }
    __syncthreads();
    const bf16* cs = rope + (size_t)pos[t] * 64;
    for (int i = threadIdx.x; i < 32; i += blockDim.x) {
        float c = b2f(cs[i]), s = b2f(cs[32 + i]);
        float a = rot[i], b = rot[i + 32];
        y[i] = f2b(a * c - b * s);
        y[i + 32] = f2b(b * c + a * s);
    }
}

// ---------------------------------------------------------------------------------------------
// Dense causal GQA decode attention with sigmoid output gate (spec qsa §3, valid while the
// sequence is <= 2051 tokens, where QSA is exactly dense).
// q: [T][16 heads][256] (normed, roped). gate: raw gate, element (t,h,d) at gate[t*gate_tok + h*512 + d].
// kv cache: per token [2 kv heads][K(256) | V(256)]  -> 1024 elements per token.
// Token t of the step sits at absolute position pos[t] and attends to cache rows [0, pos[t]].
// Rounding: P -> bf16 for the PV product, normaliser from fp32 P, o -> bf16, then
// bf16(o * sigmoid(gate)).
// One block per (head, token); 256 threads, each owning one output dim.
// ---------------------------------------------------------------------------------------------
#include "indexer.cuh"
// Local heads: grid.x = local query heads NH (8 per KV head), cache rows hold NH/8 KV heads.
// sel: selected indexer blocks [T][512] (used only past the dense limit, see indexer.cuh).
__global__ void __launch_bounds__(256) k_attn_decode(const bf16* __restrict__ q, const bf16* __restrict__ gate, int gate_tok,
                                                     const bf16* __restrict__ kv, const int* __restrict__ pos,
                                                     bf16* __restrict__ out, const int* __restrict__ sel,
                                                     const int* __restrict__ slot = nullptr, int maxlen = 0) { pdl_enter();
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, NH = gridDim.x, KVROW = NH / 8 * 512;
    const int kvh = h / 8;
    const int np = pos[t] + 1;                                  // visible tokens
    kv += (size_t)(slot ? slot[t] : 0) * maxlen * KVROW;        // this sequence's cache
    const int* ts = np > IDX_DENSE_MAX ? sel + (size_t)t * IDX_KBLK : nullptr;
    const int n = qsa_count(np);                                // attended tokens
    __shared__ float qs[256];
    __shared__ float sc[256];
    __shared__ float sh[32];
    qs[d] = b2f(q[((size_t)t * NH + h) * 256 + d]);
    __syncthreads();
    float m = -INFINITY, l = 0.f, acc = 0.f;
    const int lane = d & 31, warp = d >> 5;
    for (int base = 0; base < n; base += 256) {
        int cnt = min(256, n - base);
        // scores: each warp handles a subset of tokens
        for (int j = warp; j < cnt; j += 8) {
            const bf16* k = kv + (size_t)qsa_row(ts, np, base + j) * KVROW + kvh * 512;
            float s = 0.f;
            for (int e = lane; e < 256; e += 32) s += qs[e] * b2f(k[e]);
            s = warp_sum(s);
            if (lane == 0) sc[j] = s * 0.0625f;
        }
        __syncthreads();
        float mx = -INFINITY;
        for (int j = d; j < cnt; j += 256) mx = fmaxf(mx, sc[j]);
        mx = warp_max(mx);
        if (lane == 0) sh[warp] = mx;
        __syncthreads();
        mx = sh[0];
        for (int w = 1; w < 8; w++) mx = fmaxf(mx, sh[w]);
        float new_m = fmaxf(m, mx);
        float scale = __expf(m - new_m);
        acc *= scale; l *= scale;
        float lsum = 0.f;
        for (int j = 0; j < cnt; j++) {
            float p = __expf(sc[j] - new_m);
            lsum += p;
            acc += rb(p) * b2f(kv[(size_t)qsa_row(ts, np, base + j) * KVROW + kvh * 512 + 256 + d]);
        }
        l += lsum; m = new_m;
        __syncthreads();
    }
    float o = rb(acc / l);
    float g = b2f(gate[(size_t)t * gate_tok + h * 512 + d]);
    out[((size_t)t * NH + h) * 256 + d] = f2b(o * sigmoidf_(g));
}

// ---- Split attention (flash-decoding style), same results for a row whatever the step holds.
// Keys of a row are cut into pieces of ATT_PIECE; block (kv head g, row t, piece s) stages the piece's
// keys and values in shared memory once for the 8 query heads of g, and writes per head the partial
// max, sum and weighted values. k_attn_combine merges the pieces in order (deterministic).
constexpr int ATT_PIECE = 32, ATT_MAXP = (2051 + ATT_PIECE - 1) / ATT_PIECE + 1;  // >= pieces of any row
__global__ void __launch_bounds__(256) k_attn_split(const bf16* __restrict__ q, const bf16* __restrict__ kv,
                                                    const int* __restrict__ pos, const int* __restrict__ sel,
                                                    const int* __restrict__ slot, int maxlen, int NH,
                                                    float* __restrict__ part, int exact) { pdl_enter();
    const int g = blockIdx.x, t = blockIdx.y, pc = blockIdx.z, d = threadIdx.x, lane = d & 31, warp = d >> 5;
    const int NKVL = gridDim.x, KVROW = NKVL * 512;
    const int np = pos[t] + 1, n = qsa_count(np), j0 = pc * ATT_PIECE;
    if (j0 >= n) return;
    const int cnt = min(ATT_PIECE, n - j0);
    kv += (size_t)(slot ? slot[t] : 0) * maxlen * KVROW;
    const int* ts = np > IDX_DENSE_MAX ? sel + (size_t)t * IDX_KBLK : nullptr;
    __shared__ __align__(16) bf16 ks[ATT_PIECE][256], vs[ATT_PIECE][256];
    __shared__ float sc[8][ATT_PIECE];
    // stage: 16-byte loads, 32 per key row (k then v)
    for (int i = d; i < cnt * 32; i += 256) {
        int j = i / 32, c = i % 32;
        const uint4* src = reinterpret_cast<const uint4*>(kv + (size_t)qsa_row(ts, np, j0 + j) * KVROW + g * 512);
        reinterpret_cast<uint4*>(ks[j])[c] = src[c];
        reinterpret_cast<uint4*>(vs[j])[c] = src[32 + c];
    }
    __syncthreads();
    // scores: warp w = query head g*8 + w, lanes over the 256 dims (8 per lane), same sum order as k_attn_decode
    const int h = g * 8 + warp;
    float qv[8];
#pragma unroll
    for (int e = 0; e < 8; e++) qv[e] = b2f(q[((size_t)t * NH + h) * 256 + lane + 32 * e]);
    // four keys at a time: independent chains, each with the same sum order as one key alone
    int j = 0;
    for (; j + 4 <= cnt; j += 4) {
        float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int e = 0; e < 8; e++)
#pragma unroll
            for (int u = 0; u < 4; u++) s[u] += qv[e] * b2f(ks[j + u][lane + 32 * e]);
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int u = 0; u < 4; u++) s[u] += __shfl_xor_sync(0xffffffff, s[u], o);
        if (lane == 0) {
#pragma unroll
            for (int u = 0; u < 4; u++) sc[warp][j + u] = s[u] * 0.0625f;
        }
    }
    for (; j < cnt; j++) {
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < 8; e++) s += qv[e] * b2f(ks[j][lane + 32 * e]);
        s = warp_sum(s);
        if (lane == 0) sc[warp][j] = s * 0.0625f;
    }
    __syncthreads();
    // per head: piece max, probabilities, partial sums; thread d owns output dim d for every head
    // the 8 heads interleaved; each head's chain over the keys is unchanged
    // each probability is computed once (thread lane of warp w: key lane of head w) instead of by all 256
    // threads; same expression, same max, same sum order, so the same bits
    float* out = part + (((size_t)t * NH + g * 8) * ATT_MAXP + pc) * 258;
    __shared__ float pr[8][ATT_PIECE], pmx[8], pl[8];
    {
        float m = -INFINITY;
        for (int jj = 0; jj < cnt; jj++) m = fmaxf(m, sc[warp][jj]);
        if (lane < cnt) pr[warp][lane] = __expf(sc[warp][lane] - m);
        __syncwarp();
        if (lane == 0) {
            float ls = 0.f;
            for (int jj = 0; jj < cnt; jj++) ls += pr[warp][jj];
            pmx[warp] = m; pl[warp] = ls;
        }
    }
    __syncthreads();
    float acc[8];
#pragma unroll
    for (int w = 0; w < 8; w++) acc[w] = 0.f;
    for (int jj = 0; jj < cnt; jj++) {
        const float v = b2f(vs[jj][d]);
#pragma unroll
        for (int w = 0; w < 8; w++) {
            const float p = pr[w][jj];
            acc[w] += (exact ? p : rb(p)) * v;  // exact: fp32 probabilities (reference measurement)
        }
    }
#pragma unroll
    for (int w = 0; w < 8; w++) {
        float* o = out + (size_t)w * ATT_MAXP * 258;
        o[2 + d] = acc[w];
        if (d == 0) { o[0] = pmx[w]; o[1] = pl[w]; }
    }
}
// QE_ATT_FUSED (prompt chunks): k_attn_split + k_attn_combine in one block per (kv head, row), without the fp32
// k_attn_split6 (QE_ATT6, proposed by Codex astra 17/12): scores with HH heads per warp (each K element read from shared once for HH
// heads; warps split the piece's keys), P.V with 2 heads x 4 consecutive dims per thread (one 8-byte V load per key).
// Per key and head: the same 8 products in e order from 0, the same xor tree, the same scale; per head the same
// max, probabilities, sequential sum and P.V chain over keys.
template<int HH, bool Full>
__device__ __forceinline__ void att6_piece(const bf16* __restrict__ q, const bf16* __restrict__ kv,
        const int* ts, int np, int NH, float* __restrict__ part, int exact, int remaining,
        bf16 ks[][256], bf16 vs[][256], float sc[][ATT_PIECE], float pr[][ATT_PIECE],
        float prr[][ATT_PIECE], float* pmx, float* pl) {
    const int g = blockIdx.x, t = blockIdx.y, pc = blockIdx.z, d = threadIdx.x, lane = d & 31, warp = d >> 5;
    const int NKVL = gridDim.x, KVROW = NKVL * 512;
    const int j0 = pc * ATT_PIECE, cnt = Full ? ATT_PIECE : min(ATT_PIECE, remaining);
    for (int i = d; i < cnt * 32; i += 256) {
        int j = i / 32, c = i % 32;
        const uint4* src = reinterpret_cast<const uint4*>(kv + (size_t)qsa_row(ts, np, j0 + j) * KVROW + g * 512);
        reinterpret_cast<uint4*>(ks[j])[c] = src[c];
        reinterpret_cast<uint4*>(vs[j])[c] = src[32 + c];
    }
    __syncthreads();
    constexpr int G = 8 / HH, KPW = ATT_PIECE * G / 8;  // head groups; keys per warp
    const int h0 = (warp % G) * HH, kb = (warp / G) * KPW;
    const int nk = Full ? KPW : min(KPW, cnt - kb);
    float qv[HH][8];
#pragma unroll
    for (int a = 0; a < HH; a++)
#pragma unroll
        for (int e = 0; e < 8; e++) qv[a][e] = b2f(q[((size_t)t * NH + g * 8 + h0 + a) * 256 + lane + 32 * e]);
    for (int i = 0; i < nk; ++i) {
        const int j = kb + i;
        float s[HH];
#pragma unroll
        for (int a = 0; a < HH; a++) s[a] = 0.f;
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const float kx = b2f(ks[j][lane + 32 * e]);
#pragma unroll
            for (int a = 0; a < HH; a++) s[a] += qv[a][e] * kx;
        }
#pragma unroll
        for (int o = 16; o; o >>= 1)
#pragma unroll
            for (int a = 0; a < HH; a++) s[a] += __shfl_xor_sync(0xffffffff, s[a], o);
        if (lane == 0)
#pragma unroll
            for (int a = 0; a < HH; a++) sc[h0 + a][j] = s[a] * 0.0625f;
    }
    __syncthreads();
    float* out = part + (((size_t)t * NH + g * 8) * ATT_MAXP + pc) * 258;
    {
        float m = -INFINITY;
        for (int jj = 0; jj < cnt; jj++) m = fmaxf(m, sc[warp][jj]);
        if (lane < cnt) { const float p = __expf(sc[warp][lane] - m); pr[warp][lane] = p; prr[warp][lane] = exact ? p : rb(p); }
        __syncwarp();
        if (lane == 0) {
            float ls = 0.f;
            for (int jj = 0; jj < cnt; jj++) ls += pr[warp][jj];
            pmx[warp] = m; pl[warp] = ls;
        }
    }
    __syncthreads();
    const int hp = (d >> 6) * 2, d0 = (d & 63) * 4;
    float acc[2][4];
#pragma unroll
    for (int a = 0; a < 2; a++)
#pragma unroll
        for (int r = 0; r < 4; r++) acc[a][r] = 0.f;
    constexpr int pvUnroll = Full ? 4 : 0;
#pragma unroll pvUnroll
    for (int jj = 0; jj < cnt; jj++) {
        const uint2 v4 = *reinterpret_cast<const uint2*>(&vs[jj][d0]);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v4);
        const float2 va = __bfloat1622float2(vp[0]), vb = __bfloat1622float2(vp[1]);
        const float v[4] = {va.x, va.y, vb.x, vb.y};
#pragma unroll
        for (int a = 0; a < 2; a++) {
            const float pp = prr[hp + a][jj];
#pragma unroll
            for (int r = 0; r < 4; r++) acc[a][r] += pp * v[r];
        }
    }
#pragma unroll
    for (int a = 0; a < 2; a++) {
        float* o = out + (size_t)(hp + a) * ATT_MAXP * 258;
#pragma unroll
        for (int r = 0; r < 4; r++) o[2 + d0 + r] = acc[a][r];
        if (d0 == 0) { o[0] = pmx[hp + a]; o[1] = pl[hp + a]; }
    }
}

template<int HH, bool Specialize = false>
__global__ void __launch_bounds__(256) k_attn_split6(const bf16* __restrict__ q, const bf16* __restrict__ kv,
                                                     const int* __restrict__ pos, const int* __restrict__ sel,
                                                     const int* __restrict__ slot, int maxlen, int NH,
                                                     float* __restrict__ part, int exact) { pdl_enter();
    const int t = blockIdx.y, np = pos[t] + 1;
    const int remaining = qsa_count(np) - int(blockIdx.z) * ATT_PIECE;
    if (remaining <= 0) return;
    kv += (size_t)(slot ? slot[t] : 0) * maxlen * gridDim.x * 512;
    const int* ts = np > IDX_DENSE_MAX ? sel + (size_t)t * IDX_KBLK : nullptr;
    __shared__ __align__(16) bf16 ks[ATT_PIECE][256], vs[ATT_PIECE][256];
    __shared__ float sc[8][ATT_PIECE];
    __shared__ float pr[8][ATT_PIECE], prr[8][ATT_PIECE], pmx[8], pl[8];
    // CTA-uniform dispatch. Both paths use the same shared storage.
    if (Specialize && remaining >= ATT_PIECE)
        att6_piece<HH,true>(q, kv, ts, np, NH, part, exact, remaining, ks, vs, sc, pr, prr, pmx, pl);
    else
        att6_piece<HH,false>(q, kv, ts, np, NH, part, exact, remaining, ks, vs, sc, pr, prr, pmx, pl);
}

// k_attn_combine2 (QE_ATT_C2): combine with the piece maxima, sums and scales loaded once into shared memory (same expressions, same order)
__global__ void __launch_bounds__(256) k_attn_combine2(const float* __restrict__ part, const bf16* __restrict__ gate, int gate_tok,
                                                       const int* __restrict__ pos, bf16* __restrict__ out) { pdl_enter();
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, NH = gridDim.x;
    const int np = pos[t] + 1, P = (qsa_count(np) + ATT_PIECE - 1) / ATT_PIECE;
    const float* p = part + ((size_t)t * NH + h) * ATT_MAXP * 258;
    __shared__ float smx[ATT_MAXP], sl[ATT_MAXP], ssc[ATT_MAXP], sM, sL;
    if (d < P) { smx[d] = p[d * 258]; sl[d] = p[d * 258 + 1]; }
    __syncthreads();
    if (d == 0) { float M = -INFINITY; for (int i = 0; i < P; i++) M = fmaxf(M, smx[i]); sM = M; }
    __syncthreads();
    const float M = sM;
    if (d < P) ssc[d] = __expf(smx[d] - M);
    __syncthreads();
    if (d == 0) { float l = 0.f; for (int i = 0; i < P; i++) { float sc = ssc[i]; l += sl[i] * sc; } sL = l; }
    float acc = 0.f;
#pragma unroll 8
    for (int i = 0; i < P; i++) { float sc = ssc[i]; acc += p[i * 258 + 2 + d] * sc; }
    __syncthreads();
    float o = rb(acc / sL);
    float g = b2f(gate[(size_t)t * gate_tok + h * 512 + d]);
    out[((size_t)t * NH + h) * 256 + d] = f2b(o * sigmoidf_(g));
}

// partials in global memory ([T][8][ATT_MAXP][258] written then read back, ~550 MB per layer for 1024 rows).
// Pass A: every score of the row (same chains as k_attn_split) kept in shared memory; piece maxima; the overall
// maximum. Pass B: piece by piece in order, the probabilities, piece sum and weighted values exactly as
// k_attn_split, then merged at once with k_attn_combine's expressions in k_attn_combine's order. Same bits.
constexpr int ATT_FSC = ATT_MAXP * ATT_PIECE;  // score slots per head
constexpr size_t ATT_FUSED_SMEM = sizeof(float) * 8 * ATT_FSC + sizeof(bf16) * ATT_PIECE * 256;
__global__ void __launch_bounds__(256) k_attn_fused(const bf16* __restrict__ q, const bf16* __restrict__ kv,
                                                    const int* __restrict__ pos, const int* __restrict__ sel,
                                                    const int* __restrict__ slot, int maxlen, int NH,
                                                    const bf16* __restrict__ gate, int gate_tok, bf16* __restrict__ out, int exact) { pdl_enter();
    const int g = blockIdx.x, t = blockIdx.y, d = threadIdx.x, lane = d & 31, warp = d >> 5;
    const int NKVL = gridDim.x, KVROW = NKVL * 512;
    const int np = pos[t] + 1, n = qsa_count(np), P = (n + ATT_PIECE - 1) / ATT_PIECE;
    kv += (size_t)(slot ? slot[t] : 0) * maxlen * KVROW;
    const int* ts = np > IDX_DENSE_MAX ? sel + (size_t)t * IDX_KBLK : nullptr;
    extern __shared__ __align__(16) unsigned char att_sm[];
    float* sc = reinterpret_cast<float*>(att_sm);                       // [8][ATT_FSC]
    bf16 (*ks)[256] = reinterpret_cast<bf16 (*)[256]>(att_sm + sizeof(float) * 8 * ATT_FSC);  // keys, then values
    __shared__ float pr[8][ATT_PIECE], pmx[8][ATT_MAXP], pl[8];
    const int h = g * 8 + warp;
    float qv[8];
#pragma unroll
    for (int e = 0; e < 8; e++) qv[e] = b2f(q[((size_t)t * NH + h) * 256 + lane + 32 * e]);
    // pass A: scores, piece by piece (same staging and chains as k_attn_split)
    for (int pc = 0; pc < P; pc++) {
        const int j0 = pc * ATT_PIECE, cnt = min(ATT_PIECE, n - j0);
        __syncthreads();
        for (int i = d; i < cnt * 32; i += 256) {
            int j = i / 32, c = i % 32;
            const uint4* src = reinterpret_cast<const uint4*>(kv + (size_t)qsa_row(ts, np, j0 + j) * KVROW + g * 512);
            reinterpret_cast<uint4*>(ks[j])[c] = src[c];
        }
        __syncthreads();
        float* scw = sc + warp * ATT_FSC + j0;
        int j = 0;
        for (; j + 4 <= cnt; j += 4) {
            float s4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int e = 0; e < 8; e++)
#pragma unroll
                for (int u = 0; u < 4; u++) s4[u] += qv[e] * b2f(ks[j + u][lane + 32 * e]);
#pragma unroll
            for (int o = 16; o; o >>= 1)
#pragma unroll
                for (int u = 0; u < 4; u++) s4[u] += __shfl_xor_sync(0xffffffff, s4[u], o);
            if (lane == 0) {
#pragma unroll
                for (int u = 0; u < 4; u++) scw[j + u] = s4[u] * 0.0625f;
            }
        }
        for (; j < cnt; j++) {
            float s1 = 0.f;
#pragma unroll
            for (int e = 0; e < 8; e++) s1 += qv[e] * b2f(ks[j][lane + 32 * e]);
            s1 = warp_sum(s1);
            if (lane == 0) scw[j] = s1 * 0.0625f;
        }
        __syncwarp();
        if (lane == 0) { float m = -INFINITY; for (int jj = 0; jj < cnt; jj++) m = fmaxf(m, scw[jj]); pmx[warp][pc] = m; }
    }
    __syncthreads();
    float M[8];
#pragma unroll
    for (int w = 0; w < 8; w++) { float mm = -INFINITY; for (int i = 0; i < P; i++) mm = fmaxf(mm, pmx[w][i]); M[w] = mm; }
    // pass B: values piece by piece, merged in order
    float L[8], A[8];
#pragma unroll
    for (int w = 0; w < 8; w++) { L[w] = 0.f; A[w] = 0.f; }
    for (int pc = 0; pc < P; pc++) {
        const int j0 = pc * ATT_PIECE, cnt = min(ATT_PIECE, n - j0);
        __syncthreads();
        for (int i = d; i < cnt * 32; i += 256) {
            int j = i / 32, c = i % 32;
            const uint4* src = reinterpret_cast<const uint4*>(kv + (size_t)qsa_row(ts, np, j0 + j) * KVROW + g * 512);
            reinterpret_cast<uint4*>(ks[j])[c] = src[32 + c];
        }
        {
            const float* scw = sc + warp * ATT_FSC + j0; const float m = pmx[warp][pc];
            if (lane < cnt) pr[warp][lane] = __expf(scw[lane] - m);
            __syncwarp();
            if (lane == 0) { float ls = 0.f; for (int jj = 0; jj < cnt; jj++) ls += pr[warp][jj]; pl[warp] = ls; }
        }
        __syncthreads();
        float acc[8];
#pragma unroll
        for (int w = 0; w < 8; w++) acc[w] = 0.f;
        for (int jj = 0; jj < cnt; jj++) {
            const float v = b2f(ks[jj][d]);
#pragma unroll
            for (int w = 0; w < 8; w++) {
                const float p = pr[w][jj];
                acc[w] += (exact ? p : rb(p)) * v;
            }
        }
#pragma unroll
        for (int w = 0; w < 8; w++) {
            const float scl = __expf(pmx[w][pc] - M[w]);
            L[w] += pl[w] * scl;
            A[w] += acc[w] * scl;
        }
    }
#pragma unroll
    for (int w = 0; w < 8; w++) {
        const int hh = g * 8 + w;
        float o = rb(A[w] / L[w]);
        float gg = b2f(gate[(size_t)t * gate_tok + hh * 512 + d]);
        out[((size_t)t * NH + hh) * 256 + d] = f2b(o * sigmoidf_(gg));
    }
}
__global__ void __launch_bounds__(256) k_attn_combine(const float* __restrict__ part, const bf16* __restrict__ gate, int gate_tok,
                                                      const int* __restrict__ pos, bf16* __restrict__ out) { pdl_enter();
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, NH = gridDim.x;
    const int np = pos[t] + 1, P = (qsa_count(np) + ATT_PIECE - 1) / ATT_PIECE;
    const float* p = part + ((size_t)t * NH + h) * ATT_MAXP * 258;
    float M = -INFINITY;
    for (int i = 0; i < P; i++) M = fmaxf(M, p[i * 258]);
    float l = 0.f, acc = 0.f;
    for (int i = 0; i < P; i++) {
        float sc = __expf(p[i * 258] - M);
        l += p[i * 258 + 1] * sc;
        acc += p[i * 258 + 2 + d] * sc;
    }
    float o = rb(acc / l);
    float g = b2f(gate[(size_t)t * gate_tok + h * 512 + d]);
    out[((size_t)t * NH + h) * 256 + d] = f2b(o * sigmoidf_(g));
}

// QE_PF_ATTN3. Reuse apart as [row][kv head][piece]. Only live entries
// are read. The denominator uses unrounded p even in BF16 weight mode.
struct alignas(16) Att3Piece {
    float4 w[32][2];
    float mx[8], sum[8];
};
static_assert(ATT_PIECE == 32 && IDX_R == 4 && sizeof(Att3Piece) == 34*8*sizeof(float));

template<int Pitch>
__device__ __forceinline__ void att_finish(float (&sc)[8][Pitch], Att3Piece& dst, int cnt, int lane, int exact);

template<bool Pair>
__global__ void __launch_bounds__(128) k_att3_qk(const bf16* __restrict__ q,
        const bf16* __restrict__ kv, const int* pos, const int* sel, const int* slot,
        int ml, int B, Att3Piece* __restrict__ buf, int exact) {
    pdl_enter();
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t = blockIdx.y*4 + w, g = blockIdx.x, G = gridDim.x, pc = blockIdx.z;
    if (t >= B) return;
    const int np = pos[t]+1, j0 = pc*32, cnt = min(32, qsa_count(np)-j0);
    if (cnt <= 0) return;
    const int* ids = np > IDX_DENSE_MAX ? sel + size_t(t)*IDX_KBLK : nullptr;
    kv += (size_t(slot ? slot[t] : 0)*ml*G + g)*512;
    const int r = t*G + g;
    Att3Piece& dst = buf[size_t(r)*ATT_MAXP + pc];
    __shared__ float tmp[4][8][Pair ? 34 : 33];
    auto& sc = tmp[w];
    // One warp per piece. Keep the original lane assignment and take
    // lane zero's tree result. No inter-warp communication or KV staging.
    const int first = 4*lane < cnt ? qsa_row(ids, np, j0+4*lane) : 0;
    float x[8][8];
#pragma unroll
    for (int h = 0; h < 8; ++h)
#pragma unroll
        for (int e = 0; e < 8; ++e)
            x[h][e] = b2f(q[(size_t(r)*8+h)*256 + lane + 32*e]);
    constexpr int keys = Pair ? 2 : 1;
    constexpr int unrollKeys = 2/keys;
#pragma unroll unrollKeys
    for (int j = 0; j < cnt; j += keys) {
        const int row = __shfl_sync(0xffffffffu, first, j/4) + j%4;
        const bf16* k = kv + size_t(row)*G*512;
        float z[8*keys] = {};
#pragma unroll
        for (int b = 0; b < keys; ++b) {
            // A pair stays inside one four-key group. On odd tails
            // duplicate the first key and suppress the extra store.
            const bf16* kb = (b && j+1 < cnt) ? k + G*512 : k;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float a = b2f(kb[lane + 32*e]);
#pragma unroll
                for (int h = 0; h < 8; ++h) z[keys*h+b] += x[h][e]*a;
            }
        }
        if constexpr (Pair) {
            // Score 2*h+b lands in lane 4*h+2*b. Pitch 34 gives
            // the sixteen stores distinct shared memory banks.
            const float score = fold16(z, lane);
            const int col = j + ((lane >> 1) & 1);
            if (!(lane & 1) && col < cnt) sc[lane >> 2][col] = score*0.0625f;
        } else {
#pragma unroll
            for (int o = 16; o; o >>= 1)
#pragma unroll
                for (int h = 0; h < 8; ++h) z[h] += __shfl_xor_sync(0xffffffffu, z[h], o);
            if (!lane)
#pragma unroll
                for (int h = 0; h < 8; ++h) sc[h][j] = z[h]*0.0625f;
        }
    }
    att_finish(sc, dst, cnt, lane, exact);
}

template<int Pitch>
__device__ __forceinline__ void att_finish(float (&sc)[8][Pitch], Att3Piece& dst, int cnt, int lane, int exact) {
    __syncwarp();
    float m = -INFINITY;
    if (lane < 8) {
#pragma unroll 8
        for (int j = 0; j < cnt; ++j) m = fmaxf(m, sc[lane][j]);
        dst.mx[lane] = m;
    }
    __syncwarp();
    // Lane j owns key j. All lanes participate in the broadcasts.
    float p[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        float top = __shfl_sync(0xffffffffu, m, h);
        if (lane < cnt) {
            float u = __expf(sc[h][lane] - top);
            sc[h][lane] = u;
            p[h] = exact ? u : rb(u);
        }
    }
    if (lane < cnt) {
        dst.w[lane][0] = make_float4(p[0],p[1],p[2],p[3]);
        dst.w[lane][1] = make_float4(p[4],p[5],p[6],p[7]);
    }
    __syncwarp();
    if (lane < 8) {
        float s = 0.f;
#pragma unroll 8
        for (int j = 0; j < cnt; ++j) s += sc[lane][j];
        dst.sum[lane] = s;
    }
}

#include <algorithm>
#include <cuda_pipeline.h>

struct AttDump {
    int magic, rank, layer, block, rows, G, ml, ld, exact;
    int qstride, kvstride, istride, len[BMAX];
};

static int att_grid(const int* pos, int B, int C) {
    if (!C) return ATT_MAXP;
    int n = 0;
    for (int i = 0; i < B; ++i) n = std::max(n, qsa_count(pos[i]+1));
    return (n+32*C-1)/(32*C);
}

template<int C, int Fault = 0>
__global__ void __maxnreg__(128) k_qk_ahead(const bf16* __restrict__ q,
        const bf16* __restrict__ kv, const int* pos, const int* sel, const int* slot,
        int ml, int B, Att3Piece* __restrict__ buf, int exact) {
    pdl_enter();
    const int w = threadIdx.x/32, lane = threadIdx.x%32, t = blockIdx.y*4+w;
    const int G = gridDim.x, g = blockIdx.x, r = t*G+g, start = blockIdx.z*C;
    if (t >= B) return;
    const int np = pos[t]+1, n = qsa_count(np);
    if (start*32 >= n) return;
    const int* ids = np > IDX_DENSE_MAX ? sel + size_t(t)*IDX_KBLK : nullptr;
    kv += (size_t(slot ? slot[t] : 0)*ml*G + g)*512 + lane;
    __shared__ float sc[4][8][34];
    float x[8][8];
#pragma unroll
    for (int h = 0; h < 8; ++h)
#pragma unroll
        for (int e = 0; e < 8; ++e) x[h][e] = b2f(q[(r*8+h)*256+lane+32*e]);
#pragma unroll 1
    for (int i = start; i < start+C && 32*i < n; ++i) {
        const int cnt = min(32, n-32*i);
        if (Fault == 2 && cnt <= 3) return;
        const int first = 4*lane < cnt ? qsa_row(ids, np, i*32+4*lane) : 0;
        struct Pair { unsigned short a[16]; };  // raw words: nothing waits for a load before the pair is used
        auto fetch = [&](int j) {
            if (Fault == 1 && j && j+2 >= cnt) j -= 2;
            int row = __shfl_sync(0xffffffffu, first, j/4) + j%4;
            Pair p;
            const bf16 *k0 = kv + size_t(row)*G*512, *k1 = kv + size_t(row+(j+1 < cnt))*G*512;
#define ATT_LD(e) asm volatile("ld.global.u16 %0,[%2+" #e "*64];\n\tld.global.u16 %1,[%3+" #e "*64];" : "=h"(p.a[e]), "=h"(p.a[8+e]) : "l"(k0), "l"(k1));
            ATT_LD(0) ATT_LD(1) ATT_LD(2) ATT_LD(3) ATT_LD(4) ATT_LD(5) ATT_LD(6) ATT_LD(7)
#undef ATT_LD
            return p;
        };
        unsigned cur[8];  // two keys per register, packed when the pair comes into use
        auto pack = [&](const Pair& p) {
#pragma unroll
            for (int e = 0; e < 8; ++e) cur[e] = p.a[e] | unsigned(p.a[8+e]) << 16;
        };
        pack(fetch(0));
#pragma unroll 1
        for (int j = 0; j < cnt; j += 2) {
            Pair next;
            if (Fault != 4 && j+2 < cnt) next = fetch(j+2);
            float z[16] = {};
#pragma unroll
            for (int u = 0; u < 16; ++u) {
                float a = __uint_as_float(u < 8 ? cur[u%8] << 16 : cur[u%8] & 0xffff0000u);
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    int m = 2*h+u/8;
                    z[m] = __fmaf_rn(x[h][u%8], a, z[m]);
                }
            }
            float s = fold16(z, lane);
            int col = j+(lane/2)%2;
            if (!(lane&1) && col < cnt) sc[w][lane/4][col] = s*0.0625f;
            if (Fault == 4 && j+2 < cnt) next = fetch(j+2);  // bench only: same kernel, nothing ahead
            if (j+2 < cnt) pack(next);
        }
        att_finish(sc[w], buf[r*ATT_MAXP+i], cnt, lane, exact);
        __syncwarp();
    }
}

__global__ void __launch_bounds__(128) k_att3_pv(const Att3Piece* __restrict__ buf,
        const bf16* __restrict__ kv, const int* pos, const int* sel, const int* slot,
        int ml, const bf16* gate, int ld, bf16* out) {
    pdl_enter();
    const int d = threadIdx.x, t = blockIdx.y, g = blockIdx.x, G = gridDim.x;
    const int np = pos[t]+1, n = qsa_count(np), P = (n+31)/32;
    const int* ids = np > IDX_DENSE_MAX ? sel + size_t(t)*IDX_KBLK : nullptr;
    kv += (size_t(slot ? slot[t] : 0)*ml*G + g)*512 + 256 + 2*d;
    buf += size_t(t*G + g)*ATT_MAXP;
    __shared__ int rows[ATT_MAXP*8];
    __shared__ float scale[ATT_MAXP][8], sums[ATT_MAXP][8], top[8], den[8];
    for (int i = d; i < (n+3)/4; i += 128) rows[i] = qsa_row(ids, np, i*4);
    for (int i = d; i < P*8; i += 128) {
        scale[i/8][i%8] = buf[i/8].mx[i%8];
        sums[i/8][i%8] = buf[i/8].sum[i%8];
    }
    __syncthreads();
    if (d < 8) {
        float m = -INFINITY;
#pragma unroll 8
        for (int i = 0; i < P; ++i) m = fmaxf(m, scale[i][d]);
        top[d] = m;
    }
    __syncthreads();
    for (int i = d; i < P*8; i += 128)
        scale[i/8][i%8] = __expf(scale[i/8][i%8] - top[i%8]);
    __syncthreads();
    if (d < 8) {
        float s = 0.f;
#pragma unroll 8
        for (int i = 0; i < P; ++i) s += sums[i][d]*scale[i][d];
        den[d] = s;
    }
    // Two adjacent dimensions per thread, all eight heads. Reset the
    // inner chain for every piece and merge only after its last valid key.
    float2 total[8] = {};
    for (int i = 0; i < P; ++i) {
        float2 a[8] = {};
        const int cnt = min(32, n-i*32);
#pragma unroll 8
        for (int j = 0; j < cnt; ++j) {
            const int row = rows[i*8 + j/4] + j%4;
            const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(
                kv + size_t(row)*G*512));
            const float4 lo = buf[i].w[j][0], hi = buf[i].w[j][1];
            const float p[8] = {lo.x,lo.y,lo.z,lo.w,hi.x,hi.y,hi.z,hi.w};
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                a[h].x += p[h]*v.x;
                a[h].y += p[h]*v.y;
            }
        }
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            total[h].x += a[h].x*scale[i][h];
            total[h].y += a[h].y*scale[i][h];
        }
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const int head = g*8+h;
        const bf16* b = gate + size_t(t)*ld + head*512 + 2*d;
        bf16* y = out + (size_t(t*G+g)*8+h)*256 + 2*d;
        y[0] = f2b(rb(total[h].x/den[h])*sigmoidf_(b2f(b[0])));
        y[1] = f2b(rb(total[h].y/den[h])*sigmoidf_(b2f(b[1])));
    }
}

template<int Mode>
__device__ __forceinline__ void att_pv(const Att3Piece* __restrict__ buf,
        const bf16* __restrict__ kv, const int* pos, const int* sel, const int* slot,
        int ml, const bf16* gate, int ld, bf16* out) {
    pdl_enter();
    const int d = threadIdx.x, t = blockIdx.y, g = blockIdx.x, G = gridDim.x;
    const int np = pos[t]+1, n = qsa_count(np), P = (n+31)/32;
    const int* ids = np > IDX_DENSE_MAX ? sel + size_t(t)*IDX_KBLK : nullptr;
    kv += (size_t(slot ? slot[t] : 0)*ml*G + g)*512 + 256 + 2*d;
    buf += size_t(t*G + g)*ATT_MAXP;
    __shared__ int rows[ATT_MAXP*8];
    __shared__ float scale[ATT_MAXP][8], sums[ATT_MAXP][8], top[8], den[8];
    for (int i = d; i < (n+3)/4; i += 128) rows[i] = qsa_row(ids, np, i*4);
    for (int i = d; i < P*8; i += 128) {
        scale[i/8][i%8] = buf[i/8].mx[i%8];
        sums[i/8][i%8] = buf[i/8].sum[i%8];
    }
    __syncthreads();
    if (d < 8) {
        float m = -INFINITY;
#pragma unroll 8
        for (int i = 0; i < P; ++i) m = fmaxf(m, scale[i][d]);
        top[d] = m;
    }
    __syncthreads();
    for (int i = d; i < P*8; i += 128)
        scale[i/8][i%8] = __expf(scale[i/8][i%8] - top[i%8]);
    __syncthreads();
    if (d < 8) {
        float s = 0.f;
#pragma unroll 8
        for (int i = 0; i < P; ++i) s += sums[i][d]*scale[i][d];
        den[d] = s;
    }
    // Two adjacent dimensions per thread, all eight heads. Reset the
    // inner chain for every piece and merge only after its last valid key.
    float2 total[8] = {};
    for (int i = 0; i < P; ++i) {
        float2 a[8] = {};
        const int cnt = min(32, n-i*32);
        {
            __shared__ float4 wt[2][32][2];
            auto stage = [&](int p) {
                int src = Mode == 3 && p && d < 2 ? p-1 : p;
                if (d < 64 && 32*p+d/2 < n)
                    __pipeline_memcpy_async(&wt[p&1][d/2][d%2], &buf[src].w[d/2][d%2], 16);
                __pipeline_commit();
            };
            if (!i) stage(0);
            __pipeline_wait_prior(0);
            __syncthreads();
            if (i+1 < P) stage(i+1);
#pragma unroll 1
            for (int j = 0; j < cnt; j += 8) {
                unsigned v[8];
#pragma unroll
                for (int b = 0; b < 8; ++b) if (j+b < cnt) {
                    int row = rows[i*8+(j+b)/4]+b%4;
                    asm volatile("ld.global.u32 %0,[%1];" : "=r"(v[b]) : "l"(kv+size_t(row)*G*512));
                }
#pragma unroll
                for (int b = 0; b < 8; ++b) if (j+b < cnt) {
                    float x = b2f(__ushort_as_bfloat16(v[b]));
                    float y = b2f(__ushort_as_bfloat16(v[b] >> 16));
                    auto lo = wt[i&1][j+b][0], hi = wt[i&1][j+b][1];
                    float p[] = {lo.x,lo.y,lo.z,lo.w,hi.x,hi.y,hi.z,hi.w};
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        a[h].x = __fmaf_rn(p[h], x, a[h].x);
                        a[h].y = __fmaf_rn(p[h], y, a[h].y);
                    }
                }
            }
        }
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            total[h].x += a[h].x*scale[i][h];
            total[h].y += a[h].y*scale[i][h];
        }
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const int head = g*8+h;
        const bf16* b = gate + size_t(t)*ld + head*512 + 2*d;
        bf16* y = out + (size_t(t*G+g)*8+h)*256 + 2*d;
        y[0] = f2b(rb(total[h].x/den[h])*sigmoidf_(b2f(b[0])));
        y[1] = f2b(rb(total[h].y/den[h])*sigmoidf_(b2f(b[1])));
    }
}

template<int Mode = 1>
__global__ void __maxnreg__(80) k_pv_ahead(const Att3Piece* __restrict__ buf,
        const bf16* __restrict__ kv, const int* pos, const int* sel, const int* slot,
        int ml, const bf16* gate, int ld, bf16* out) {
    att_pv<Mode>(buf, kv, pos, sel, slot, ml, gate, ld, out);
}

static auto att_qkernel(int C, int fault) {
    return !C ? k_att3_qk<true> : fault == 1 ? k_qk_ahead<4,1> :
           fault == 2 ? k_qk_ahead<4,2> : fault == 4 ? k_qk_ahead<4,4> : C == 8 ? k_qk_ahead<8> : k_qk_ahead<4>;
}
static auto att_vkernel(bool ahead, int fault) {
    return !ahead ? k_att3_pv : fault == 3 ? k_pv_ahead<3> : k_pv_ahead<>;
}

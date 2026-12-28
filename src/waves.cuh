// QE_WAVES (waves_plan.hpp): kernels and launches. Included by engine.cu and by bench/lot/ceil_bench.cu.
#pragma once
#include "waves_plan.hpp"

// QE_PDL_LINES: launch sites of this file are its lines + 140000.
#pragma push_macro("PDL_LINE_OFS")
#undef PDL_LINE_OFS
#define PDL_LINE_OFS 140000

// The sums of R output rows from `row` on and C tokens from `t` on, one warp: tile_dot (K order, escapes) and fold16, as in
// k_once64.
template<int R, int C, class OutT>
__device__ __forceinline__ void wave_sums(const PW& W, const bf16* x, int ldx, OutT* y, int ldy, int row, int t) {
    const int lane = threadIdx.x & 31;
    int rows[R], tok[C];
#pragma unroll
    for (int r = 0; r < R; ++r) rows[r] = row + r;
#pragma unroll
    for (int m = 0; m < C; ++m) tok[m] = t + m;
    float a[R][C] = {};
    tile_dot<2048>(W, x, ldx, rows, tok, C, a);
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int b = 0; b < C; b += 16) {
            float v[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) v[j] = a[r][b + j];
            const float s = fold16(v, lane);
            if (!(lane & 1)) {
                OutT* p = y + size_t(t + b + lane / 2) * ldy + row + r;
                if constexpr (sizeof(OutT) == 2) *p = f2b(s); else *p = s;
            }
        }
    }
}
// k_once64 on smaller tiles: R output rows x C tokens per warp, tiles as in waves_plan.hpp. No bound on the
// resident blocks: asking for them made the compiler spill about 50 values per turn of the loop (4 x 16 and 2 x 16, machine code).
template<int R, int C, class OutT>
__global__ void __launch_bounds__(128) k_wave_tile(PW W, const bf16* x, int ldx, OutT* y, int ldy, int M) {
    pdl_enter();
    const int tiles = M / C, group = blockIdx.x / tiles * WAVE_BLOCK_WARPS + threadIdx.x / 32, t = blockIdx.x % tiles * C;
    wave_sums<R, C>(W, x, ldx, y, ldy, R * group, t);
    // outputs after the last whole group of four warps: one row x 16 tokens for each of the first warps of the tile
    constexpr int P = C / 16;
    const int row = W.rows / (WAVE_BLOCK_WARPS * R) * (WAVE_BLOCK_WARPS * R) + group / P, at = t + group % P * 16;
    if (row < W.rows) wave_sums<1, 16>(W, x, ldx, y, ldy, row, at);
}
// drop: last blocks left out (injected fault).
template<class OutT>
static void wave_launch(int shape, const PW& W, const bf16* x, int ldx, OutT* y, int ldy, int M, cudaStream_t st, int drop = 0) {
    if (shape < 1 || shape >= WAVE_GRAPHS || W.K != 2048 || M <= 0 || M % WAVE_SHAPE[shape].toks || !wave_tail_held(WAVE_SHAPE[shape], W.rows)) { fprintf(stderr, "wave_launch: bad shape\n"); exit(2); }
    auto k = shape == 1 ? k_wave_tile<2, 32, OutT> : shape == 2 ? k_wave_tile<4, 16, OutT> : k_wave_tile<2, 16, OutT>;
    pdl_launch(k, wave_blocks(WAVE_SHAPE[shape], W.rows, M) - drop, 128, 0, st, W, x, ldx, y, ldy, M);
}
// The plan of a step. fault 1: the first new launch loses its last block; 4: the rows left to today's launch are not computed.
static void wave_run_plan(const std::vector<WavePiece>& plan, const PW& W, const bf16* x, int ldx, bf16* y, int ldy, cudaStream_t st, int fault, WaveRuns& r) {
    size_t at = 0;
    for (auto& p : plan) {
        const bf16* xp = x + at * ldx; bf16* yp = y + at * ldy; at += p.rows;
        const bool hurt = p.shape ? fault == 1 && at == size_t(p.rows) : fault == 4;
        r.faults += hurt;
        if (p.shape) { ++r.up; wave_launch(p.shape, W, xp, ldx, yp, ldy, p.rows, st, hurt); }
        else { r.rest += p.rows; if (!hurt) gemv(W, xp, ldx, yp, ldy, W.rows, W.K, p.rows, st); }
    }
}
// SMs of the GPU and resident blocks of each shape.
static void wave_gpu_init() {
    const auto ask = [](int* n, auto k) { return cudaOccupancyMaxActiveBlocksPerMultiprocessor(n, k, 128, 0); };
    CK(cudaDeviceGetAttribute(&g_wave_gpu.sms, cudaDevAttrMultiProcessorCount, 0));
    CK(ask(&g_wave_gpu.per_sm[1], k_wave_tile<2, 32, bf16>)); CK(ask(&g_wave_gpu.per_sm[2], k_wave_tile<4, 16, bf16>)); CK(ask(&g_wave_gpu.per_sm[3], k_wave_tile<2, 16, bf16>));
}

// Keeps y [T][N] aside and inverts it, then compares and counts. count: words compared, words that differ (a buffer, not a
// device variable: one more variable would move the others, and with them the code of the existing kernels).
__global__ void k_wave_keep(unsigned short* y, int ldy, unsigned short* ref, int N) {
    pdl_enter();
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        unsigned short& v = y[size_t(blockIdx.x) * ldy + j];
        ref[size_t(blockIdx.x) * N + j] = v;
        v = ~v;
    }
}
__global__ void k_wave_match(const unsigned short* y, int ldy, const unsigned short* ref, int N, unsigned long long* count) {
    pdl_enter();
    unsigned n = 0, bad = 0;
    for (int j = threadIdx.x; j < N; j += blockDim.x) { ++n; bad += y[size_t(blockIdx.x) * ldy + j] != ref[size_t(blockIdx.x) * N + j]; }
    if (n) atomicAdd(&count[0], (unsigned long long)n);
    if (bad) atomicAdd(&count[1], (unsigned long long)bad);
}

// k_pf_hc2_down (engine.cu) in 4 row tiles x 4 token tiles x 3 slices of K = 48 blocks, instead of 60. Same slices, same
// mma chain per output. The four injection rows 256..259 have no block of their own: in row tile q, the warp that holds
// tokens 32q..32q+31 also computes their column of eight rows. Four tiles, four token strips: every strip is done once.
template<bool Inj>
static __global__ void __launch_bounds__(256) k_wave_hc2_down(PW w, const bf16* x, float* parts) {
    pdl_enter();
    using namespace x12;
    __shared__ uint4 a[2][128 * 4], b[2][64 * 4], e[2][16 * 4];  // e: rows 0..3 are staged, 4..15 never reach a stored sum
    const int id = threadIdx.x, warp = id / 32, lane = id % 32, q = blockIdx.x;
    const int r0 = q * 64, t0 = blockIdx.y * 128, wt = warp / 2 * 32, wr = warp % 2 * 32;
    const bool edge = Inj && warp == 2 * q + 1;
    constexpr int panels = HH / 32;
    int k0 = (int(blockIdx.z) * panels / int(gridDim.z)) * 32;
    const int end = ((int(blockIdx.z) + 1) * panels / int(gridDim.z)) * 32;
    Acc acc[2][4] = {}, inj[2] = {};
    Packed8 next[1], tail{};
    auto fetch_edge = [&](int k) {
        if (Inj && id < 16) {
            const size_t p = size_t(HC_R + id / 4) * HH + k + (id % 4) * 8;
            tail.signs = *reinterpret_cast<const uint2*>(w.sm + p);
            tail.nibbles = *reinterpret_cast<const unsigned*>(w.nb + p / 2);
        }
    };
    auto stage_edge = [&](int s) { if (Inj && id < 16) e[s][panel_offset(id / 4, id % 4)] = unpack_vector(tail, w.base); };
    int s = 0;
    stage_x<128, 256, true>(a[0], x, HH, t0, 512, k0, HH);
    fetch_weights<64, 256, true>(w, r0, k0, next); fetch_edge(k0);
    stage_weights<64, 256>(b[0], w.base, next); stage_edge(0);
    for (;;) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        k0 += 32;
        if (k0 < end) {
            stage_x<128, 256, true>(a[s ^ 1], x, HH, t0, 512, k0, HH);
            fetch_weights<64, 256, true>(w, r0, k0, next); fetch_edge(k0);
        }
        compute_panel<32, 32>(a[s], b[s], wt, wr, acc);
        if (edge) {
#pragma unroll
            for (int kv = 0; kv < 4; kv += 2) {  // the first half of compute_panel's columns, with its lane assignment
                const uint4 bf = matrix4(e[s], (lane & 7) + (lane / 16) * 8, kv + ((lane / 8) & 1));
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const uint4 af = matrix4(a[s], wt + m * 16 + (lane & 15), kv + lane / 16);
                    mma(inj[m], af.x, af.y, af.z, af.w, bf.x, bf.y);
                }
            }
        }
        if (k0 == end) break;
        s ^= 1;
        stage_weights<64, 256>(b[s], w.base, next); stage_edge(s);
    }
    parts += size_t(blockIdx.z) * 512 * w.rows;
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float* row = parts + size_t(t0 + wt + 16 * m + lane / 4 + 8 * h) * w.rows;
            const int c = 2 * (lane % 4);
#pragma unroll
            for (int n = 0; n < 4; ++n)
                *reinterpret_cast<float2*>(row + r0 + wr + 8 * n + c) = make_float2(acc[m][n].v[2 * h], acc[m][n].v[2 * h + 1]);
            if (edge && c < HC) *reinterpret_cast<float2*>(row + HC_R + c) = make_float2(inj[m].v[2 * h], inj[m].v[2 * h + 1]);
        }
}
static void wave_hc2_down(const PW& w, const bf16* x, float* parts, bool inj, cudaStream_t st, int drop = 0) {
    pdl_launch(inj ? k_wave_hc2_down<true> : k_wave_hc2_down<false>, dim3(4, 4 - drop, 3), 256, 0, st, w, x, parts);
}
#pragma pop_macro("PDL_LINE_OFS")

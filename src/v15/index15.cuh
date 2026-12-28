// v15 indexer (spec/v15/arithmetic.md, 2.5). Score of a group for a row: sum over the four heads, in order, of max(dot(q_h, key), +0),
// each dot one chain of eight matrix-unit steps. The rows of a block belong to one sequence and share its keys, so this is one
// matrix product: a tile is 16 rows x 4 heads by 128 groups, and a lane holds the four heads of its rows.
#pragma once

namespace v15 {
// grid (ceil(groups / 128), ceil(n / 16)), 128 threads. kc: keys of the sequence. Rows before the dense limit get scores nobody reads.
__global__ void __launch_bounds__(128) k15_idx_score(const bf16* __restrict__ q, const bf16* __restrict__ kc, float* __restrict__ score, int maxV, int groups, int n) {
    pdl_enter();
    __shared__ uint4 a[2][64 * 4], b[2][128 * 4];
    const int g0 = blockIdx.x * 128, t0 = blockIdx.y * 16, tid = threadIdx.x, wr = tid / 32 * 32, lane = tid % 32;
    x12::Acc acc[4][4] = {};
    auto copy = [](uint4* dst, const bf16* src) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(dst))), "l"(src) : "memory");
    };
    auto load = [&](int s, int k) {
#pragma unroll
        for (int i = tid; i < 64 * 4; i += 128) {                // query: head i / 64, row i / 4 % 16
            const int row = i / 4, v = i % 4, t = t0 + row % 16;
            copy(a[s] + x12::panel_offset(row, v), q + (size_t(t < n ? t : t0) * IDX_HQ + row / 16) * IDX_D + k + 8 * v);
        }
#pragma unroll
        for (int i = tid; i < 128 * 4; i += 128) {
            const int row = i / 4, v = i % 4, g = g0 + row;
            copy(b[s] + x12::panel_offset(row, v), kc + size_t(g < groups ? g : g0) * IDX_D + k + 8 * v);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load(0, 0);
#pragma unroll 1
    for (int k = 0, s = 0; k < IDX_D; k += 32, s ^= 1) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (k + 32 < IDX_D) load(s ^ 1, k + 32);
        x12::compute_panel<64, 32>(a[s], b[s], 0, wr, acc);
    }
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int t = t0 + lane / 4 + 8 * h;
        if (t >= n) continue;
#pragma unroll
        for (int m = 0; m < 4; m++) {
            const int g = g0 + wr + 8 * m + 2 * (lane % 4);
#pragma unroll
            for (int c = 0; c < 2; c++) {
                float s = 0.f;
#pragma unroll
                for (int j = 0; j < IDX_HQ; j++) s = __fadd_rn(s, fmaxf(acc[j][m].v[2 * h + c], 0.f));
                if (g + c < groups) score[size_t(t) * maxV + g + c] = s;
            }
        }
    }
}

// k_idx_topk of v14 with one list in ascending order: a group goes after the kept groups that come before it.
__global__ void __launch_bounds__(1024) k15_idx_topk(const float* __restrict__ score, const int* __restrict__ pos, int* __restrict__ sel, int maxV) {
    pdl_enter();
    int t = blockIdx.x, p = pos[t];
    if (p + 1 <= IDX_DENSE_MAX) return;
    const int V = (p + 1) / IDX_R;
    const unsigned* key = (const unsigned*)(score + (size_t)t * maxV);
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix, mask;
    __shared__ int need;  // how many keys equal to the current prefix are still to take
    if (threadIdx.x == 0) { prefix = 0; mask = 0; need = IDX_KBLK; }
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int g = threadIdx.x; g < V; g += blockDim.x) {
            unsigned k = key[g];
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int acc = 0, b = 255;
            for (; b > 0; b--) { if (acc + (int)hist[b] >= need) break; acc += hist[b]; }
            need -= acc;
            prefix |= (unsigned)b << shift;
            mask |= 255u << shift;
        }
        __syncthreads();
    }
    // prefix = the 512th largest key; need = how many of the keys equal to it are taken (lowest blocks first)
    const unsigned thr = prefix;
    __shared__ int n_gt, n_eq;
    __shared__ int wsum[32];
    if (threadIdx.x == 0) { n_gt = 0; n_eq = 0; }
    __syncthreads();
    int* out = sel + (size_t)t * IDX_KBLK;
    for (int base = 0; base < V; base += blockDim.x) {
        int g = base + threadIdx.x;
        unsigned k = g < V ? key[g] : 0u;
        bool gt = g < V && k > thr, eq = g < V && k == thr;
        // block-wide exclusive prefix counts of gt and eq, in block order (lowest index first)
        unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
        int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        unsigned lt = (1u << lane) - 1;
        if (lane == 0) wsum[warp] = (__popc(bg) << 16) | __popc(be);
        __syncthreads();
        int off_g = 0, off_e = 0;
        for (int w = 0; w < warp; w++) { off_g += wsum[w] >> 16; off_e += wsum[w] & 0xffff; }
        int rg = n_gt + off_g + __popc(bg & lt), re = n_eq + off_e + __popc(be & lt);
        if (gt || (eq && re < need)) out[rg + min(re, need)] = g;
        __syncthreads();
        if (threadIdx.x == 0) {
            int tg = 0, te = 0;
            for (int w = 0; w < (int)blockDim.x / 32; w++) { tg += wsum[w] >> 16; te += wsum[w] & 0xffff; }
            n_gt += tg; n_eq += te;
        }
        __syncthreads();
    }
}
}  // namespace v15

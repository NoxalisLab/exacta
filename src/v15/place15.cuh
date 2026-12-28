// v15 expert products with the escaped weights in their place (spec/v15/arithmetic.md, 2.2 dot). Included inside x12.
// The weights stay packed. One card of 16 bytes per tile of 64 outputs x 64 terms: {count, first more, entry, entry}. An entry is
// place (output % 64) << 6 | (term % 64) in the high half, BF16 bits in the low half. Entries after the second are in a list
// behind the cards. A tile of the kernel writes them once in shared memory, after its unpacked weights and before the
// product, for all the tokens of the tile. Nothing is left to add at the end.
// The caller waits for the whole block between the unpacked vectors and this, when a card is not empty: a vector stored late would erase an entry.
// The cards travel in PW::dec, always null for the expert matrices of v14.
template<class Store>
__device__ __forceinline__ void place15(uint4 card, const unsigned* base, Store store) {
    const int n = card.x, id = threadIdx.x;
    if (id < 2 && id < n) store(id ? card.w : card.z);
    for (int i = id; i < n - 2; i += blockDim.x) store(base[card.y + i]);
}
__device__ __forceinline__ const uint4* cards15(const PW& W, int row) {
    return reinterpret_cast<const uint4*>(W.dec) + size_t(row / 64) * (W.K / 64);
}

// grouped128 with the tiles of QE_PF_FOLD_ALL (Fold, Epi 4), same chains.
template<Kind mode, class Out>
static __global__ void __launch_bounds__(256, 2) k15_full(
        PW W, const bf16* X, Out* Y, int rows, int kl,
        const int* start, const int* list, const int* off, int order, const int*) {
    pdl_enter();
    constexpr int M = 128, WM = 32, Q = WM/8;
    __shared__ uint4 a[2][2][M*4], b[2][2][64*4];
    const int tid = threadIdx.x, w = tid / 32, lane = tid % 32;
    const int wt = (w / 2) * WM, wr = (w % 2) * 32;
    const int sr = tid / 4, v = tid % 4, panels = rows / 64;
    const int tasks = off[experts];
    for (int t = blockIdx.x; t < tasks; t += gridDim.x) {
        int e = 0, hi = experts - 1;
        while (e < hi) { int mid = (e + hi + 1) / 2; if (off[mid] <= t) e = mid; else hi = mid - 1; }
        const int u = t - off[e], count = start[e+1] - start[e], mt = fold_plan(count).wide;
        const int r0 = (order ? u / mt : u % panels) * 64, base = start[e] + (order ? u % mt : u / panels) * 128;
        const int valid = start[e+1] - base, first = e*rows + r0;
        const int* ids = list + base;
        const uint4* cards = cards15(W, first);
        const unsigned* more = reinterpret_cast<const unsigned*>(W.dec);
        const bf16* x[M/64];
#pragma unroll
        for (int i = 0; i < M/64; ++i) x[i] = sr + 64*i < valid ? input<mode>(X, ids[sr + 64*i], kl, W.K) + 8*v : nullptr;
        Packed8 pk[2][1];
        uint4 card;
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
            card = cards[k / 64];
#pragma unroll
            for (int j = 0; j < 2; ++j) fetch_weights<64,256,true>(W, first, k + 32*j, pk[j]);
        };
        Acc acc[WM/16][4] = {};
        prefetch(0, 0);
        for (int k = 0, buf = 0; ; k += 64, buf ^= 1) {
#pragma unroll
            for (int j = 0; j < 2; ++j) stage_weights<64,256>(b[buf][j], W.base, pk[j]);
            if (card.x) __syncthreads();  // the same card for the whole block
            place15(card, more, [&](unsigned en) {
                const int r = en >> 22, c = en >> 16 & 63;
                reinterpret_cast<unsigned short*>(b[buf][c / 32] + panel_offset(r, c % 32 / 8))[c % 8] = static_cast<unsigned short>(en);
            });
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (k + 64 < W.K) prefetch(buf ^ 1, k + 64);
#pragma unroll
            for (int j = 0; j < 2; ++j) compute_panel<WM,32>(a[buf][j], b[buf][j], wt, wr, acc);
            if (k + 64 == W.K) break;
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            const int row = wt + 8*q + lane/4;
            if (row >= valid) continue;
            Out* y = Y + size_t(ids[row])*rows + r0 + wr + 2*(lane%4);
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const float s = acc[q/2][n].v[2*(q%2) + c];
                    if constexpr (std::is_same_v<Out, bf16>) y[8*n + c] = f2b(s); else y[8*n + c] = s;
                }
        }
    }
}

// fast_grouped2 for the short tails (64 tokens, stages of 128 terms), same chains.
template<Kind mode, class Out>
static __global__ void __launch_bounds__(256) k15_tail(PW W, const bf16* X, Out* Y, int rows, int kl,
        const int* start, const int* list, const int* toff, int, int order, int mask, const int*) {
    pdl_enter();
    constexpr int M = 64, KT = 128, KP = KT/2 + 4, KV = KT/8;
    extern __shared__ __align__(16) uint32_t fsm[];
    auto xs = reinterpret_cast<uint32_t (*)[M * KP]>(fsm), ws = reinterpret_cast<uint32_t (*)[64 * KP]>(fsm + 2 * M * KP);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, group = lane / 4, quad = lane % 4;
    const int wm = warp % 4, wn = warp / 4, tasks = toff[experts], ns = W.K / KT, panels = rows / 64;
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
        int e = 0, hi = experts - 1;
        while (e < hi) { int mid = (e + hi + 1) / 2; if (toff[mid] <= task) e = mid; else hi = mid - 1; }
        const int local = task - toff[e], cnt = (start[e+1] - start[e]) & mask, mt = (cnt + M - 1) / M;
        const int r0 = (order ? local / mt : local % panels) * 64, m0 = (order ? local % mt : local / panels) * M, first = e*rows + r0;
        const int* lst = list + start[e+1] - cnt;
        const uint4* cards = cards15(W, first);
        const unsigned* more = reinterpret_cast<const unsigned*>(W.dec);
        const int scol = tid % KV;
        const bf16* srow[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) { const int t = m0 + tid / KV + 16*q; srow[q] = t < cnt ? input<mode>(X, lst[t], kl, W.K) + scol*8 : nullptr; }
        Packed8 pk[4];
        uint4 card[2];
        auto fetch = [&](int buf, int k0) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t* dst = &xs[buf][(tid / KV + 16*q) * KP + scol*4];
                if (srow[q]) {
                    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(srow[q] + k0) : "memory");
                } else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            card[0] = cards[k0 / 64]; card[1] = cards[k0 / 64 + 1];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const size_t at = size_t(first + tid / KV + 16*i) * W.K + k0 + scol*8;
                pk[i].signs = *reinterpret_cast<const uint2*>(W.sm + at);
                pk[i].nibbles = *reinterpret_cast<const uint32_t*>(W.nb + at / 2);
            }
        };
        auto store = [&](int buf) {
#pragma unroll
            for (int i = 0; i < 4; ++i) *reinterpret_cast<uint4*>(&ws[buf][(tid / KV + 16*i) * KP + scol*4]) = unpack_vector(pk[i], W.base);
            if (card[0].x | card[1].x) __syncthreads();
#pragma unroll
            for (int h = 0; h < 2; ++h)
                place15(card[h], more, [&](unsigned en) {
                    reinterpret_cast<unsigned short*>(&ws[buf][(en >> 22) * KP])[64*h + (en >> 16 & 63)] = static_cast<unsigned short>(en);
                });
        };
        Acc acc[4] = {};
        fetch(0, 0); store(0);
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
        for (int sl = 0; sl < ns; ++sl) {
            const int cur = sl & 1;
            if (sl + 1 < ns) fetch(cur ^ 1, (sl + 1) * KT);
#pragma unroll
            for (int k = 0; k < KT; k += 16) {
                const uint32_t* xa = &xs[cur][(wm*16 + group) * KP + k/2 + quad];
                const uint32_t a0 = xa[0], a1 = xa[8*KP], a2 = xa[4], a3 = xa[8*KP + 4];
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const uint32_t* b = &ws[cur][(wn*32 + n*8 + group) * KP + k/2 + quad];
                    mma(acc[n], a0, a1, a2, a3, b[0], b[4]);
                }
            }
            if (sl + 1 < ns) { store(cur ^ 1); asm volatile("cp.async.wait_all;" ::: "memory"); }
            __syncthreads();
        }
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int t = m0 + wm*16 + group + 8*q;
            if (t >= cnt) continue;
            Out* y = Y + size_t(lst[t])*rows + r0 + wn*32 + quad*2;
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const float s = acc[n].v[2*q + c];
                    if constexpr (std::is_same_v<Out, bf16>) y[8*n + c] = f2b(s); else y[8*n + c] = s;
                }
        }
    }
}
static BlockCount placed15[2];  // launches of k15_full, of k15_tail

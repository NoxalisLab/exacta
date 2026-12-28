#pragma once

// Fused compact whole-expert decode, T >= 32. Mode 2 compares in place
// against the original kernels via tile_store (raw bits, trap on mismatch).
static const int g_moe_fold = tile_mode("QE_MOE_FOLD");

// Each split assigns one bit of the row index to the destination lane.
// In BOTH halves add the lower lane's operand first. Once N == 1, the
// remaining XOR stages finish row m in lane m*(32/M).
template<int D, int N, int M>
__device__ __forceinline__ float moe_fold_rows(float (&a)[M], int lane) {
    if constexpr (M == 16) {
        return fold16(a, lane);
    } else if constexpr (N == 1) {
        float v = a[0];
#pragma unroll
        for (int d = D; d; d >>= 1)
            v = __fadd_rn(v, __shfl_xor_sync(~0u, v, d));
        return v;
    } else {
        const bool hi = (lane & D) != 0;
#pragma unroll
        for (int j = 0; j < N/2; ++j) {
            const float x = a[j], y = a[j + N/2];
            const float peer = __shfl_xor_sync(~0u, hi ? x : y, D);
            a[j] = __fadd_rn(hi ? peer : x, hi ? y : peer);
        }
        return moe_fold_rows<D/2, N/2>(a, lane);
    }
}

template<bool Up, int M, class Store>
__device__ __forceinline__ void moe_fold_pass(const PW& W, const bf16* x,
        const int* slots, int n, int row, Store store) {
    constexpr int K = Up ? H : 512;
    const int lane = threadIdx.x & 31;
    const int rows[2] = {row, row + (Up ? 512 : 1)};
    int input[M] = {};
#pragma unroll
    for (int j = 0; j < M; ++j) if (j < n) {
        const int p = slots[j];  // original 8*token + top-k position
        input[j] = Up ? p / 8 : p;
    }

    // One activation conversion for both columns. tile_dot retains the
    // lane+32*i vectors, odd-then-even FMAs and per-lane escape epilogue.
    float a[2][M] = {};
    tile_dot<K>(W, x, K, rows, input, n, a);
    const float u = moe_fold_rows<16,M>(a[0], lane);
    const float v = moe_fold_rows<16,M>(a[1], lane);
    constexpr int step = 32/M;
    const int m = lane / step;
    if (lane % step == 0 && m < n) store(slots[m], u, v);
}

// Cumulative per rank, including graph replays. Count completed comparisons
// separately from the ownership table so missing work is visible too.
static __device__ unsigned long long d_moe_fold_count[4];  // up, down, pairs, pad

template<bool Up, bool Check>
__global__ void __launch_bounds__(128) k_moe_fold(PW W, const bf16* x,
        const int* g, int T, bf16* act, bf16* z, WideDown dst) {
    KT_SCOPE();
    constexpr int out = Up ? 1024 : H, blocks = out / 8;
    const int R = wg_capacity(T);
    const int warp = (blockIdx.x % blocks)*4 + threadIdx.x/32;
    const int col = Up ? warp : 2*warp;
    unsigned words = 0;
    if constexpr (!Up) {
        if (!blockIdx.x && !blockIdx.y) {
            if (R == WG_BASE && threadIdx.x < 8) {
                tile_store(dst.packet + rx_moec_cap(T)*H + threadIdx.x, f2b(0.f), Check);
                if constexpr (Check) ++words;
            }
            if constexpr (Check) {
                if (!threadIdx.x) {
                    unsigned pairs = 0;
                    for (int p = 0; p < 8*T; ++p) pairs += g[WG_T+p] >= 0;
                    atomicAdd(d_moe_fold_count+2, (unsigned long long)pairs);
                    if (R == WG_BASE) atomicAdd(d_moe_fold_count+3, 8ull);
                }
            }
        }
    }

    auto store = [&](int p, float u, float v) {
        if constexpr (Up) {
            const int i = p*1024 + col;
            const bf16 gate = f2b(u), up = f2b(v);
            if constexpr (Check) {
                tile_store(z+i, gate, true);
                tile_store(z+i+512, up, true);
            }
            if (d_zdbg) { d_zdbg[i] = gate; d_zdbg[i+512] = up; }
            tile_store(act+p*512+col, f2b(siluf_(b2f(gate))*b2f(up)), Check);
            if constexpr (Check) words += 3;
        } else {
            bf16* y = dst.packet + g[wg_c(R)+p]*H + col;
            tile_store(y, f2b(u), Check);
            tile_store(y+1, f2b(v), Check);
            if (Check || dst.check) {
                tile_store(dst.check+p*H+col, u, Check);
                tile_store(dst.check+p*H+col+1, v, Check);
            }
            if constexpr (Check) words += 4;
        }
    };

    // Four warps per CTA, same x grid as the baseline. Split only on
    // independent passes of routed pairs, never along the dot product.
    for (int h = blockIdx.x / blocks; h < g[0]; h += gridDim.x / blocks) {
        const int row = g[WG_E+h]*out + col, count = g[WG_N+h];
        const int* list = g + wg_p(R) + g[WG_S+h];
        for (int b = 16*blockIdx.y; b < count; b += 16*gridDim.y) {
            const int n = min(count-b, 16);
            if (n == 1)      moe_fold_pass<Up,1>(W, x, list+b, n, row, store);
            else if (n == 2) moe_fold_pass<Up,2>(W, x, list+b, n, row, store);
            else if (n <= 4) moe_fold_pass<Up,4>(W, x, list+b, n, row, store);
            else if (n <= 8) moe_fold_pass<Up,8>(W, x, list+b, n, row, store);
            else             moe_fold_pass<Up,16>(W, x, list+b, n, row, store);
        }
    }
    if constexpr (Check) {
        const unsigned total = __reduce_add_sync(~0u, words);
        if (!(threadIdx.x & 31) && total)
            atomicAdd(d_moe_fold_count + (Up ? 0 : 1), (unsigned long long)total);
    }
}

// Call only outside capture, after eager execution or replay.
static void moe_fold_report(cudaStream_t st, int T) {
    if (g_simt_moe >= 7) return;
    const bool simt4 = g_simt_moe == 4;
    if (simt4 ? T <= 16 : (g_simt_moe == 3 || g_moe_fold != 2 || T < 32)) return;
    const char* name = simt4 ? "QE_SIMT_MOE=4" : "QE_MOE_FOLD=2";
    unsigned long long c[4];
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpyFromSymbol(c, d_moe_fold_count, sizeof c));
    static unsigned long long last = 0;
    if (c[0] != c[2]*1536 || c[1] != c[2]*(2*H) + c[3]) {
        fprintf(stderr, "rank %d %s coverage failure: up=%llu down=%llu pairs=%llu pad=%llu\n",
                g_rank, name, c[0], c[1], c[2], c[3]);
        fflush(stderr);
        _exit(3);
    }
    if (c[0] + c[1] != last) {
        last = c[0] + c[1];
        fprintf(stderr, "rank %d %s ok T=%d cumulative words checked=%llu (up+act=%llu down+packet=%llu including pad=%llu)\n",
                g_rank, name, T, last, c[0], c[1], c[3]);
    }
}

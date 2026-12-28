#pragma once

// One block owns a complete expert pass. Keep every K reduction inside
// one warp. Adjacent down outputs (or matched gate/up) share one writer.
template<bool Up, int M, class Store>
__device__ __forceinline__ void simt3_project(const PW& W, int expert,
        const bf16* x, int ld, const int (&input)[M], int n, Store store) {
    constexpr int C = M <= 8 ? 4 : 2, P = C/2, L = C*M;
    constexpr int K = Up ? H : 512, O = Up ? 1024 : H;
    const int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int first = (threadIdx.x >> 5)*P; first < O/2; first += 16*P) {
        int row[C];
#pragma unroll
        for (int q = 0; q < P; ++q) {
            row[q] = expert*O + (Up ? first+q : 2*(first+q));
            row[q+P] = row[q] + (Up ? 512 : 1);
        }
        float a[C][M] = {};
        tile_dot<K>(W, x, ld, row, input, n, a);
        // Low and high partners land 16 lanes apart. For L=32 the
        // fifth split consumes D=1, leaving no residual XOR stages.
        float v[L];
#pragma unroll
        for (int m = 0; m < M; ++m) {
#pragma unroll
            for (int q = 0; q < P; ++q) {
                v[m*P+q] = a[q][m];
                v[L/2+m*P+q] = a[P+q][m];
            }
        }
        const float u = moe_fold_rows<16,L>(v, lane);
        const float w = __shfl_xor_sync(~0u, u, 16);
        constexpr int step = 32/L;
        const int i = lane/step, m = i/P;
        if (lane % step == 0 && m < n)
            store(m, first + i%P, u, w);
    }
}

template<int M>
__device__ __forceinline__ void simt3_expert(PW gu, PW down, const bf16* x,
        const int* slots, const int* codes, int e, int n, bf16* sm,
        bf16* act, bf16* z, WideDown dst) {
    constexpr int LD = 520; // aligned uint4 reads, skew channel stores
    bf16* a = sm + (M <= 8 ? 8*H : 0);
    int input[M], local[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        local[m] = m;
        input[m] = M <= 8 ? m : (m < n ? slots[m] >> 3 : 0);
    }
    // Gather the common 1..8 row case once per block. Larger passes
    // use global inputs so the CTA stays below the static shared limit.
    if constexpr (M <= 8) {
        for (int i = threadIdx.x; i < n*(H/8); i += 512) {
            const int t = slots[i/(H/8)] >> 3;
            reinterpret_cast<uint4*>(sm)[i] =
                reinterpret_cast<const uint4*>(x + t*H)[i%(H/8)];
        }
        __syncthreads();
    }
    // The writer's row is invariant across both column loops.
    const int m0 = (threadIdx.x & 15)/(16/M);
    const int p = m0 < n ? slots[m0] : 0;
    const int packet = m0 < n ? codes[p] : 0;
    unsigned up_words = 0, down_words = 0;
    simt3_project<true>(gu, e, M <= 8 ? sm : x, H, input, n,
        [&](int m, int j, float u, float v) {
            const bf16 gate = f2b(u), val = f2b(v);
            const bf16 y = f2b(siluf_(b2f(gate))*b2f(val));
            a[m*LD+j] = y;
            if (dst.check) {
                const int k = p*1024+j;
                if (z) {
                    tile_store(z+k, gate, true);
                    tile_store(z+k+512, val, true);
                    up_words += 3;
                }
                if (d_zdbg) { d_zdbg[k] = gate; d_zdbg[k+512] = val; }
                tile_store(act+p*512+j, y, z != nullptr);
            }
        });
    __syncthreads();
    simt3_project<false>(down, e, a, LD, local, n,
        [&](int, int j, float u, float v) {
            const int c = 2*j;
            bf16* out = dst.packet + packet*H + c;
            tile_store(out, f2b(u), z != nullptr);
            tile_store(out+1, f2b(v), z != nullptr);
            if (dst.check) {
                tile_store(dst.check+p*H+c, u, z != nullptr);
                tile_store(dst.check+p*H+c+1, v, z != nullptr);
                down_words += 4;
            }
        });
    if (z) {
        unsigned nu = __reduce_add_sync(~0u, up_words);
        unsigned nd = __reduce_add_sync(~0u, down_words);
        if (!(threadIdx.x & 31)) {
            atomicAdd(d_moe_fold_count, (unsigned long long)nu);
            atomicAdd(d_moe_fold_count+1, (unsigned long long)nd);
        }
    }
}

__global__ void __launch_bounds__(512) k_simt3(PW gu, PW down, const bf16* x,
        const int* g, int T, bf16* act, bf16* z, WideDown dst) {
    KT_SCOPE();
    static_assert(H == 2048);
    __shared__ __align__(16) bf16 sm[8*H + 8*520];
    const int R = wg_capacity(T);
    int h = blockIdx.x, b = 0;
    if (!h) {
        if (R == WG_BASE && threadIdx.x < 8)
            tile_store(dst.packet+rx_moec_cap(T)*H+threadIdx.x, f2b(0.f), z != nullptr);
        if (z && !threadIdx.x) {
            unsigned pairs = 0;
            for (int p = 0; p < 8*T; ++p) pairs += g[WG_T+p] >= 0;
            atomicAdd(d_moe_fold_count+2, (unsigned long long)pairs);
            if (R == WG_BASE) atomicAdd(d_moe_fold_count+3, 8ull);
        }
    }
    // First 128 blocks cover all first passes. Number the remaining
    // passes consecutively, bounded by total local pairs divided by 16.
    if (h >= 128) {
        int extra = h - 128;
        for (h = 0; h < g[0]; ++h) {
            const int more = (g[WG_N+h]-1)/16;
            // Compact groups are sorted, even with within-pair swaps.
            if (!more) return;
            if (extra < more) { b = 16*(1+extra); break; }
            extra -= more;
        }
    }
    if (h >= g[0]) return;
    const int n = min(16, g[WG_N+h]-b), e = g[WG_E+h];
    const int* slots = g + wg_p(R) + g[WG_S+h] + b;
    const int* codes = g + wg_c(R);
    if (n == 1) simt3_expert<1>(gu,down,x,slots,codes,e,n,sm,act,z,dst);
    else if (n == 2) simt3_expert<2>(gu,down,x,slots,codes,e,n,sm,act,z,dst);
    else if (n <= 4) simt3_expert<4>(gu,down,x,slots,codes,e,n,sm,act,z,dst);
    else if (n <= 8) simt3_expert<8>(gu,down,x,slots,codes,e,n,sm,act,z,dst);
    else simt3_expert<16>(gu,down,x,slots,codes,e,n,sm,act,z,dst);
}

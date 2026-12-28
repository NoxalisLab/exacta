// Kernel fusions of the whole-expert MoE path (decode steps of 2..5 rows). Exact
// by construction: every output element is computed by the same expression, in the same order, as on the unfused
// path; only which block computes it, and in which launch, changes.
//
// QE_FUSE_MOE=1:
//   - k_topk_place8 = k_router_topk (one warp per row, same code) then k_place8 (same code) in one block;
//   - k_gemv8_upact = k_gemv8<UP> + k_act8: a block computes the gate rows 4q..4q+3 (warps 0-3) and the matching
//     up rows 512+4q.. (warps 4-7) of an expert with the unchanged moe_group_rows dot products, rounds them to
//     bf16 as z was stored, and writes act = bf16(silu(gate) * up) as k_act8 did. The routed part of z is no
//     longer written (nothing else reads it).
// QE_FUSE_MOE=2: also the shared expert's [gate; up; gate logit] projection (k_pgemv<T> over 513 rows, one warp
//   per row, same lanes and order) in the first blocks of the same launch: its 65 blocks no longer run alone.
// QE_FUSE_MOE=3: also the shared expert's activation and down projection in the routed down launch (k_gemv8_downsh):
//   its first 256 blocks each recompute the T x 256 activations bf16(silu(gate) * up) from z into shared memory (the
//   k_silu_mul / k_shared_pack8 expression) and run the k_pgemv<T, float> body over the 2048 rows of the shared down
//   projection; the other blocks are k_gemv8<false,true> verbatim. The pack becomes k_pack8 (no activation part).
// QE_FUSE_CHECK=1 (test only): the unfused kernels also run on shadow buffers inside the step and every fused
//   result is compared bit for bit on device; the host exits on any difference.
#pragma once

static int g_fuse_moe = getenv("QE_FUSE_MOE") ? atoi(getenv("QE_FUSE_MOE")) : 3;  // default 3 since 14/12/2026; 2, 1 or 0 select fewer fusions
static int g_fuse_check = getenv("QE_FUSE_CHECK") ? atoi(getenv("QE_FUSE_CHECK")) : 0;

template<int R>
__global__ void k_topk_place8(const float* __restrict__ logits, int* __restrict__ ids, float* __restrict__ wts,
                              int rank, int* __restrict__ g, int T) { pdl_enter();
    // ---- k_router_topk (parity 0), warp t = row t
    {
    const int lane = threadIdx.x & 31;
    for (int t = threadIdx.x >> 5; t < T; t += 8) {
    float v[8];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; i++) { v[i] = logits[(size_t)t * 256 + lane * 8 + i]; mx = fmaxf(mx, v[i]); }
    mx = warp_max(mx);
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) { v[i] = __expf(v[i] - mx); sum += v[i]; }
    sum = warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 8; i++) v[i] /= sum;
    float picked_sum = 0.f;
    float pw[8]; int pid[8];
    for (int k = 0; k < 8; k++) {
        float bv = -1.f; int bi = 1 << 30;
#pragma unroll
        for (int i = 0; i < 8; i++) if (v[i] > bv) { bv = v[i]; bi = lane * 8 + i; }
        for (int o = 16; o; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, bv, o);
            int oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        pw[k] = bv; pid[k] = bi; picked_sum += bv;
        if (bi / 8 == lane) v[bi % 8] = -2.f;
    }
    int side[8], ne = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) { side[k] = pid[k] & 1; ne += side[k] == 0; }
    for (int k = 7; k >= 0 && ne > 4; k--) if (side[k] == 0) { side[k] = 1; ne--; }
    for (int k = 7; k >= 0 && ne < 4; k--) if (side[k] == 1) { side[k] = 0; ne++; }
    if (lane < 8) {
        int c0 = 0, c1 = 4, slot = 0;
#pragma unroll
        for (int k = 0; k < 8; k++) { int sl = side[k] ? c1++ : c0++; if (k == lane) slot = sl; }
        float w = 0.f; int id = 0;
#pragma unroll
        for (int k = 0; k < 8; k++) if (k == lane) { w = pw[k]; id = pid[k]; }
        ids[t * 8 + slot] = id;
        wts[t * 8 + slot] = w / picked_sum;
    }
    }
    }
    __syncthreads();  // ids of every row written (global memory, same block)
    // ---- k_place8
    place_whole<R>(ids, rank, g, T);
}

// grid nsb + 512*M blocks. Blocks < nsb: shared projection rows (k_pgemv<M, bf16> body, W = Ws, y = ys).
// Other blocks as k_gemv8<true,true> (group = b / 128); block (group, q): warps 0-3 gate rows 4q+w, warps 4-7
// up rows 512+4q+w-4.
__device__ bf16* d_zdbg = nullptr;  // QE_FUSE_CHECK: k_gemv8_upact also stores the routed gate/up rows here (slot-major, 1024 per pair)
template <int M, int R = WG_BASE, bool Pair = false>
__global__ void __launch_bounds__(256) k_gemv8_upact(PW W, const bf16* x, const int* g, bf16* act,
                                                     PW Ws, bf16* __restrict__ ys, int ldys, int nsb, bf16* ref_z = nullptr) {
    KT_SCOPE();
    if ((int)blockIdx.x < nsb) {
        // ---- k_pgemv<M, bf16>(Ws, x, H, ys, ldys), verbatim
        int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
        if (row >= Ws.rows) return;
        const int K = Ws.K;
        const uint2* s2 = reinterpret_cast<const uint2*>(Ws.sm + (size_t)row * K);
        const uint32_t* n4 = reinterpret_cast<const uint32_t*>(Ws.nb + (size_t)row * (K / 2));
        const int ldx = H;
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; m++) acc[m] = 0.f;
        constexpr int U = 4;
        for (int i0 = lane; i0 < K / 8; i0 += 32 * U) {
            uint2 sv[U]; uint32_t nv[U];
#pragma unroll
            for (int u = 0; u < U; u++) { int i = i0 + 32 * u; if (i < K / 8) { sv[u] = __ldg(s2 + i); nv[u] = __ldg(n4 + i); } }
#pragma unroll
            for (int u = 0; u < U; u++) {
            const int i = i0 + 32 * u; if (i >= K / 8) break;
            float w[8];
            x12_unpack8(sv[u], nv[u], Ws.base, w);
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
        for (int e = Ws.rp[row] + lane; e < Ws.rp[row + 1]; e += 32) {
            uint32_t v = Ws.es[e]; float wv = x12_escape_value(v); int c = v >> 16;
#pragma unroll
            for (int m = 0; m < M; m++) acc[m] = fmaf(wv, b2f(x[(size_t)m * ldx + c]), acc[m]);
        }
#pragma unroll
        for (int m = 0; m < M; m++) {
            float v = warp_sum(acc[m]);
            if (lane == 0) ys[(size_t)m * ldys + row] = f2b(v);
        }
        return;
    }
    constexpr int IN = H, OUT = 1024;
    const int bx = blockIdx.x - nsb, gstep = (gridDim.x - nsb) / (OUT/8);  // groups per launch (QE_MOE_GRID loops)
    __shared__ float zr[8][R];
    __shared__ int zs[R];
    for (int group = bx / (OUT/8); group < g[0]; group += gstep) {
    const int q4 = (bx % (OUT/8)) * 4, wp = threadIdx.x >> 5;
    int col = wp < 4 ? q4 + wp : 512 + q4 + (wp - 4);
    int row = g[WG_E+group]*OUT+col, n = g[WG_N+group], p = wg_p(R)+g[WG_S+group];
    int lane=threadIdx.x & 31;
    // In check mode the original writes its rounded projections into
    // unused routed z storage. The second launch checks z and act in place.
    auto finish = [&](int slot, int channel, float gate, float up) {
        const int i = slot*1024 + channel;
        if (ref_z) {
            tile_store(ref_z + i, f2b(gate), Pair);
            tile_store(ref_z + i + 512, f2b(up), Pair);
        }
        tile_store(act + slot*512 + channel, f2b(siluf_(gate) * up), Pair && ref_z);
        if (d_zdbg) { d_zdbg[i] = f2b(gate); d_zdbg[i+512] = f2b(up); }
    };
    if constexpr (Pair) {
        if (n <= 4) {
            // Eight matched channels per block. The skip is block-uniform.
            if (q4 < 256) {
                int slot[4];
                float v[2][4] = {};
                const int channel = 2*q4 + wp;
                moe_pair_dot<true>(W, x, g, p, n, g[WG_E+group]*OUT + channel, slot, v);
#pragma unroll
                for (int j = 0; j < 4; ++j) if (!lane && j < n)
                    finish(slot[j], channel, rb(v[0][j]), rb(v[1][j]));
            }
            continue;
        }
    }
    int slots[8], inputs[8];
    float sum[8];
    if (n==1) {
        slots[0]=g[p];
        inputs[0]=g[WG_T+(slots[0])];
        moe_group_rows_np<IN>(W,row,x,IN,inputs,lane,sum,1);
        if (!lane) { zr[wp][0]=b2f(f2b(sum[0])); if (!wp) zs[0]=slots[0]; }
    } else {
        for (int b=0;b<n;b+=8) {  // pairs in passes of 8
        const int c=min(n-b,8);
        #pragma unroll
        for (int j=0;j<8;j++) {
            slots[j]=j<c ? g[p+b+j] : 0;
            inputs[j]=g[WG_T+(slots[j])];
        }
        moe_group_rows_np<IN>(W,row,x,IN,inputs,lane,sum,c);
        if (!lane) {
            #pragma unroll
            for (int j=0;j<8;j++) if (j<c) { zr[wp][b+j]=b2f(f2b(sum[j])); if (!wp) zs[b+j]=slots[j]; }
        }
        }
    }
    __syncthreads();
    // k_act8: a[p*512+j] = bf16(silu(z[p*1024+j]) * z[p*1024+512+j]) for the pairs of this expert
    // Each 256-thread round covers another 64 pairs across all four channels.
    #pragma unroll
    for (int base = 0; base < R; base += 64) {
        const int c = threadIdx.x / 64, j = base + threadIdx.x % 64;
        if (j < n) finish(zs[j], q4 + c, zr[c][j], zr[4 + c][j]);
    }
    if (group + gstep < g[0]) __syncthreads();  // zr / zs reused by the next group
    }
}

// grid nsd + 1024*M blocks. Blocks < nsd (= 2048*32/256): shared down rows, k_pgemv<M, float> body with x = the
// activations in shared memory (ldx 256) and y = ex (ldy H). Other blocks: k_gemv8<false,true> body, verbatim.
template <int M>
__global__ void __launch_bounds__(256) k_gemv8_downsh(PW W, const bf16* x, const int* g, float* dest,
                                                      PW Ws, const bf16* __restrict__ zsh, float* __restrict__ ys, int nsd) {
    KT_SCOPE();
    if ((int)blockIdx.x < nsd) {
        __shared__ __align__(16) bf16 xa[M * 256];
        for (int i = threadIdx.x; i < M * 256; i += blockDim.x) {  // k_silu_mul(zsh, ash, 256, 513) / k_shared_pack8
            const int r = i / 256, j = i % 256;
            float gt = b2f(zsh[(size_t)r * 513 + j]), v = b2f(zsh[(size_t)r * 513 + 256 + j]);
            xa[i] = f2b(siluf_(gt) * v);
        }
        __syncthreads();
        // ---- k_pgemv<M, float>(Ws, xa, 256, ys, H), verbatim
        int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
        if (row >= Ws.rows) return;
        const int K = Ws.K;
        const uint2* s2 = reinterpret_cast<const uint2*>(Ws.sm + (size_t)row * K);
        const uint32_t* n4 = reinterpret_cast<const uint32_t*>(Ws.nb + (size_t)row * (K / 2));
        const int ldx = 256; const bf16* xs = xa;
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; m++) acc[m] = 0.f;
        constexpr int U = 4;
        for (int i0 = lane; i0 < K / 8; i0 += 32 * U) {
            uint2 sv[U]; uint32_t nv[U];
#pragma unroll
            for (int u = 0; u < U; u++) { int i = i0 + 32 * u; if (i < K / 8) { sv[u] = __ldg(s2 + i); nv[u] = __ldg(n4 + i); } }
#pragma unroll
            for (int u = 0; u < U; u++) {
            const int i = i0 + 32 * u; if (i >= K / 8) break;
            float w[8];
            x12_unpack8(sv[u], nv[u], Ws.base, w);
#pragma unroll
            for (int m = 0; m < M; m++) {
                uint4 xv = *reinterpret_cast<const uint4*>(xs + (size_t)m * ldx + i * 8);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    float2 b = __bfloat1622float2(xp[j]);
                    acc[m] = fmaf(w[2 * j], b.x, fmaf(w[2 * j + 1], b.y, acc[m]));
                }
            }
            }
        }
        for (int e = Ws.rp[row] + lane; e < Ws.rp[row + 1]; e += 32) {
            uint32_t v = Ws.es[e]; float wv = x12_escape_value(v); int c = v >> 16;
#pragma unroll
            for (int m = 0; m < M; m++) acc[m] = fmaf(wv, b2f(xs[(size_t)m * ldx + c]), acc[m]);
        }
#pragma unroll
        for (int m = 0; m < M; m++) {
            float v = warp_sum(acc[m]);
            if (lane == 0) ys[(size_t)m * H + row] = v;
        }
        return;
    }
    // ---- k_gemv8<false,true>, verbatim (block index shifted by nsd)
    constexpr int IN = 512, OUT = H;
    const int bx = blockIdx.x - nsd;
    int group = bx / (OUT/8);
    if (group >= g[0]) return;
    int col = (bx % (OUT/8))*8+(threadIdx.x>>5);
    int row = g[WG_E+group]*OUT+col, n = g[WG_N+group], p = WG_P+g[WG_S+group];
    int lane=threadIdx.x & 31;
    int slots[8], inputs[8];
    float sum[8];
    if (n==1) {
        slots[0]=g[p];
        inputs[0]=slots[0];
        moe_group_rows<IN>(W,row,x,IN,inputs,1,lane,sum,1);
        if (!lane) dest[slots[0]*OUT+col]=sum[0];
        return;
    }
    for (int b=0;b<n;b+=8) {  // pairs in passes of 8
    const int c=min(n-b,8);
    #pragma unroll
    for (int j=0;j<8;j++) {
        slots[j]=j<c ? g[p+b+j] : 0;
        inputs[j]=slots[j];
    }
    moe_group_rows<IN>(W,row,x,IN,inputs,c,lane,sum,c);
    if (!lane) {
        #pragma unroll
        for (int j=0;j<8;j++) if (j<c) dest[slots[j]*OUT+col]=sum[j];
    }
    }
}

// QE_MOE_STATS=1 (statistics only; one extra kernel per MoE layer, results unchanged): distinct routed experts
// (both ranks together) per whole-expert layer, by step rows T: g_mstat[2T] += distinct, g_mstat[2T+1] += 1.
static int g_moe_stats = getenv("QE_MOE_STATS") ? atoi(getenv("QE_MOE_STATS")) : 0;
__device__ unsigned long long g_mstat[2 * (WG_ROWS + 1)];
__global__ void k_moe_count(const int* ids, int T) { pdl_enter();
    __shared__ int used[256];
    const int i = threadIdx.x;
    used[i] = 0;
    __syncthreads();
    for (int p = i; p < T * 8; p += blockDim.x) atomicExch(&used[ids[p]], 1);
    __syncthreads();
    if (i == 0) { int n = 0; for (int e = 0; e < 256; e++) n += used[e]; atomicAdd(&g_mstat[2 * T], (unsigned long long)n); atomicAdd(&g_mstat[2 * T + 1], 1ull); }
}
// this rank's placement table (each rank): per T, layers / local groups / passes of 8 / groups over 8 pairs;
// local group sizes for T=64,128,192,256,other. Bin 257 is overflow.
constexpr int MH_BASE = 4 * (WG_ROWS + 1), MH_N = 258;
__device__ unsigned long long g_mhist[MH_BASE + 5 * MH_N];
__global__ void k_moe_hist(const int* g, int T) { pdl_enter();
    const int n = g[0];
    unsigned long long* t = g_mhist + 4 * T;
    if (threadIdx.x == 0) { atomicAdd(t, 1ull); atomicAdd(t + 1, (unsigned long long)n); }
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const int c = g[WG_N + j];
        atomicAdd(t + 2, (unsigned long long)((c + 7) / 8));
        if (c > 8) atomicAdd(t + 3, 1ull);
        const int bucket = T >= 64 && T <= 256 && T % 64 == 0 ? T/64-1 : 4;
        atomicAdd(g_mhist + MH_BASE + bucket*MH_N + min(c,257), 1ull);
    }
}
static void moe_stats_print() {
    if (!g_moe_stats) return;
    {
        unsigned long long h[MH_BASE + 5 * MH_N]; CK(cudaMemcpyFromSymbol(h, g_mhist, sizeof h));
        std::string o = "moe groups rank " + std::to_string(g_rank) + " T:groups/layer,passes/layer,over8/layer (launched 4T):"; char b[96];
        for (int T = 2; T <= WG_ROWS; T++) if (h[4 * T]) { double L = (double)h[4 * T]; snprintf(b, sizeof b, " %d:%.1f,%.1f,%.2f", T, h[4 * T + 1] / L, h[4 * T + 2] / L, h[4 * T + 3] / L); o += b; }
        const char* labels[] = {"64","128","192","256","other"};
        for (int j = 0; j < 5; ++j) {
            o += " | pairs/group hist T=";
            o += labels[j];
            for (int c = 1; c <= 257; ++c) {
                auto count = h[MH_BASE + j*MH_N + c];
                if (count) { snprintf(b,sizeof b," %d:%llu",c,count); o += b; }
            }
        }
        fprintf(stderr, "%s\n", o.c_str());
    }
    if (g_rank) return;
    unsigned long long h[2 * (WG_ROWS + 1)]; CK(cudaMemcpyFromSymbol(h, g_mstat, sizeof h));
    std::string o = "moe distinct experts per layer (both ranks):"; char b[80];
    for (int T = 2; T <= WG_ROWS; T++) if (h[2 * T + 1]) { snprintf(b, sizeof b, " T=%d %.3f (%llu layers)", T, (double)h[2 * T] / h[2 * T + 1], h[2 * T + 1]); o += b; }
    fprintf(stderr, "%s\n", o.c_str());
}

// ---- QE_FUSE_CHECK (test only) ------------------------------------------------------------------
struct FuseShadow { bf16 *z, *act, *zsh, *ash, *zw; float *wts, *y, *exs; int *ids, *g, *g2; int* bad; int* h_bad; long steps = 0; };
static FuseShadow g_fc;
static int g_moe_spec = getenv("QE_MOE_SPEC") ? atoi(getenv("QE_MOE_SPEC")) : 1;
static void fuse_check_alloc() {
    if (g_moe_spec != 1) CK(cudaMemcpyToSymbol(d_moe_spec, &g_moe_spec, sizeof g_moe_spec));
    if (!g_fuse_check || g_fc.bad) return;
    auto al = [](size_t b) { void* p; CK(cudaMalloc(&p, b)); CK(cudaMemset(p, 0, b)); return p; };
    g_fc.z = (bf16*)al((size_t)DMAX * 9 * 1024 * 2 + 128); g_fc.act = (bf16*)al((size_t)DMAX * 9 * 512 * 2);
    g_fc.zsh = (bf16*)al((size_t)DMAX * 1024 * 2); g_fc.ash = (bf16*)al((size_t)DMAX * 512 * 2);
    g_fc.y = (float*)al((size_t)DMAX * 8 * H * 4); g_fc.exs = (float*)al((size_t)DMAX * 2 * H * 4);
    g_fc.wts = (float*)al(DMAX * 8 * 4); g_fc.ids = (int*)al(DMAX * 8 * 4); g_fc.g = (int*)al(group_ints(DMAX) * 4);
    g_fc.bad = (int*)al(8 * 4); CK(cudaMallocHost(&g_fc.h_bad, 8 * 4));
    g_fc.zw = (bf16*)al((size_t)DMAX * 8 * 1024 * 2); g_fc.g2 = (int*)al(group_ints(DMAX) * 4);
    CK(cudaMemcpyToSymbol(d_zdbg, &g_fc.zw, sizeof g_fc.zw));
}
// what 0: routed groups (counts, experts, owners, pair lists as sets), ids and weights; 1: act rows of the local
// pairs; 2: n bf16 values (shared projection)
__global__ void k_fc_cmp_moe(const int* g, const int* g2, const int* ids, const int* ids2, const float* w, const float* w2,
                             const bf16* act, const bf16* act2, int T, int* bad, int what) { pdl_enter();
    const int i = threadIdx.x;
    if (i == 0) atomicAdd(bad + 4 + what, 1);  // checks done
    if (what == 0) {
        for (int p = i; p < T * 8; p += blockDim.x)
            if (ids[p] != ids2[p] || __float_as_uint(w[p]) != __float_as_uint(w2[p]) || g[WG_T + p] != g2[WG_T + p]) atomicAdd(bad + 0, 1);
        if (i == 0 && g[0] != g2[0]) atomicAdd(bad + 0, 1);
        if (i < g[0]) {
            if (g[WG_E + i] != g2[WG_E + i] || g[WG_N + i] != g2[WG_N + i] || g[WG_S + i] != g2[WG_S + i]) atomicAdd(bad + 0, 1);
            const int n = g[WG_N + i], p = wg_p(wg_capacity(T)) + g[WG_S + i], p2 = wg_p(wg_capacity(T)) + g2[WG_S + i];
            for (int a = 0; a < n; a++) { int c = 0; for (int b = 0; b < n; b++) c += g2[p2 + b] == g[p + a]; if (c != 1) atomicAdd(bad + 0, 1); }
        }
    } else if (what == 1) {
        for (int p = 0; p < T * 8; p++) if (g[WG_T + p] >= 0)
            for (int j = i; j < 512; j += blockDim.x)
                if (*(const unsigned short*)&act[p * 512 + j] != *(const unsigned short*)&act2[p * 512 + j]) atomicAdd(bad + 1, 1);
    } else {
        for (int j = i; j < T * 513; j += blockDim.x)
            if (*(const unsigned short*)&act[j] != *(const unsigned short*)&act2[j]) atomicAdd(bad + 2, 1);
    }
}
// float results bit for bit: g != nullptr: routed down rows of the local pairs (T*8 rows of H); else n values. bad[3], bad[7]
// activations of the local pairs (bf16 bits) against the per-pair reference; bad[1] / bad[5]
__global__ void k_fc_cmp_act(const bf16* a, const bf16* b, const int* g, int* bad) { pdl_enter();
    const int p = blockIdx.x;
    if (p == 0 && threadIdx.x == 0) atomicAdd(bad + 5, 1);
    if (g[WG_T + p] < 0) return;
    for (int j = threadIdx.x; j < 512; j += blockDim.x)
        if (__bfloat16_as_ushort(a[p * 512 + j]) != __bfloat16_as_ushort(b[p * 512 + j])) atomicAdd(bad + 1, 1);
}
// routed sums after unpacking (out[2tH + j]) against the k_unpack8 expression over the reference outputs y of all
// 8 slots rounded to bf16 as in the packet; bad[3] / bad[7]
__global__ void k_fc_cmp_unpack(const float* y, const float* w, const float* out, int T, int* bad) { pdl_enter();
    const int i = blockIdx.x * 256 + threadIdx.x, t = i / H, j = i % H;
    if (i == 0) atomicAdd(bad + 7, 1);
    if (t >= T) return;
    float a = 0, b = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        a += w[8 * t + k] * b2f(f2b(y[(8 * t + k) * H + j]));
        b += w[8 * t + 4 + k] * b2f(f2b(y[(8 * t + 4 + k) * H + j]));
    }
    if (__float_as_uint(a + b) != __float_as_uint(out[2 * t * H + j])) atomicAdd(bad + 3, 1);
}
__global__ void k_fc_grouped(const float* halves, const float* ex, int n, int* bad) { pdl_enter();
    int i = blockIdx.x * 256 + threadIdx.x;
    float ref = halves[i] + halves[n+i];
    if (__float_as_uint(ref) != __float_as_uint(ex[2*(i/H)*H+i%H])) atomicAdd(bad+3, 1);
}
// placement of both ranks (gm: this rank, go: the other rank's table built here): valid distinct experts per token,
// every pair owned by exactly one rank and listed exactly once in its owner's groups (expert, count 1..T, offsets
// as running sums), every expert in at most one group of the two tables. bad[0] / bad[4]
template<int R>
__global__ void k_fc_owner(const int* gm, const int* go, const int* ids, int T, int* bad) { pdl_enter();
    __shared__ int cnt[2][R * 8], ecnt[256];
    const int i = threadIdx.x, P = T * 8;
    if (i == 0) atomicAdd(bad + 4, 1);
    for (int p = i; p < R * 8; p += blockDim.x) { cnt[0][p] = 0; cnt[1][p] = 0; }
    ecnt[i] = 0;
    __syncthreads();
    for (int p = i; p < P; p += blockDim.x) {
        const int e = ids[p], t = p / 8;
        if (e < 0 || e >= 256) { atomicAdd(bad, 1); continue; }
        for (int k = 0; k < 8; k++) if (t * 8 + k != p && ids[t * 8 + k] == e) atomicAdd(bad, 1);
        const int a = gm[WG_T + p], b = go[WG_T + p];
        if ((a >= 0) + (b >= 0) != 1 || (a >= 0 && a != t) || (b >= 0 && b != t)) atomicAdd(bad, 1);
    }
    for (int r = 0; r < 2; r++) {
        const int* g = r ? go : gm;
        if (i == 0) {
            int s = 0;
            if (g[0] < 0 || g[0] > 128) atomicAdd(bad, 1);
            else for (int j = 0; j < g[0]; j++) { if (g[WG_S + j] != s || g[WG_N + j] < 1 || g[WG_N + j] > T) atomicAdd(bad, 1); s += g[WG_N + j]; }
        }
        const int ng = min(max(g[0], 0), 128);
        for (int j = i; j < ng; j += blockDim.x) {
            const int e = g[WG_E + j], n = min(max(g[WG_N + j], 0), T), s0 = g[WG_S + j];
            if (e < 0 || e >= 256 || s0 < 0 || s0 + n > P) { atomicAdd(bad, 1); continue; }
            atomicAdd(&ecnt[e], 1);
            for (int a = 0; a < n; a++) {
                const int q = g[wg_p(R) + s0 + a];
                if (q < 0 || q >= P || ids[q] != e) atomicAdd(bad, 1); else atomicAdd(&cnt[r][q], 1);
            }
        }
    }
    __syncthreads();
    for (int p = i; p < P; p += blockDim.x)
        if (cnt[0][p] != (gm[WG_T + p] >= 0) || cnt[1][p] != (go[WG_T + p] >= 0)) atomicAdd(bad, 1);
    if (ecnt[i] > 1) atomicAdd(bad, 1);
}
// routed gate/up rows (bf16, before the activation) of the local pairs against the per-pair reference; bad[1] / bad[5]
__global__ void k_fc_cmp_z(const bf16* a, const bf16* b, const int* g, int* bad) { pdl_enter();
    const int p = blockIdx.x;
    if (p == 0 && threadIdx.x == 0) atomicAdd(bad + 5, 1);
    if (g[WG_T + p] < 0) return;
    for (int j = threadIdx.x; j < 1024; j += blockDim.x)
        if (__bfloat16_as_ushort(a[p * 1024 + j]) != __bfloat16_as_ushort(b[p * 1024 + j])) atomicAdd(bad + 1, 1);
}
// every routed slot of the received packet (both ranks' pairs) against bf16 of the local per-pair reference; bad[3] / bad[7]
__global__ void k_fc_cmp_packet(const float* yref, const bf16* pk, int T, int* bad) { pdl_enter();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i == 0) atomicAdd(bad + 7, 1);
    if (i >= T * 8 * H) return;
    if (__bfloat16_as_ushort(pk[i]) != __bfloat16_as_ushort(f2b(yref[i]))) atomicAdd(bad + 3, 1);
}
// QE_RX_COMPACT: every owned slot (own and peer rows) against bf16 of the local per-pair reference; bad[3] / bad[7]
__global__ void k_fc_cmp_packet_c(const float* yref, const float* ex, int n, const int* g, int T, int* bad) { pdl_enter();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i == 0) atomicAdd(bad + 7, 1);
    if (i >= T * 8 * H) return;
    const int p = i / H, j = i % H, c = g[wg_c(wg_capacity(T)) + p];
    if (c == -1) return;
    const bf16* r = c >= 0 ? (const bf16*)(ex + T * H) + (size_t)c * H : (const bf16*)(ex + n) + (size_t)(-2 - c) * H;
    if (__bfloat16_as_ushort(r[j]) != __bfloat16_as_ushort(f2b(yref[i]))) atomicAdd(bad + 3, 1);
}
__global__ void k_fc_cmp_f(const float* a, const float* b, const int* g, int T, int n, int* bad) { pdl_enter();
    const int i = threadIdx.x;
    if (i == 0) atomicAdd(bad + 7, 1);
    if (g) {
        for (int p = 0; p < T * 8; p++) if (g[WG_T + p] >= 0)
            for (int j = i; j < H; j += blockDim.x) if (__float_as_uint(a[p * H + j]) != __float_as_uint(b[p * H + j])) atomicAdd(bad + 3, 1);
    } else for (int j = i; j < n; j += blockDim.x) if (__float_as_uint(a[j]) != __float_as_uint(b[j])) atomicAdd(bad + 3, 1);
}
// after a step (graph replayed): any difference ends the process
static void fuse_check_step(cudaStream_t st) {
    if (!g_fuse_check || !g_fc.bad) return;
    CK(cudaMemcpyAsync(g_fc.h_bad, g_fc.bad, 8 * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    const int* b = g_fc.h_bad;
    g_fc.steps++;
    if (b[0] || b[1] || b[2] || b[3]) {
        fprintf(stderr, "rank %d: QE_FUSE_CHECK FAILED at step %ld: topk/place %d, up/act %d, shared up %d, down %d\n", g_rank, g_fc.steps, b[0], b[1], b[2], b[3]);
        fflush(stderr); _exit(3);
    }
    if (g_fc.steps % 100 == 0) fprintf(stderr, "rank %d: QE_FUSE_CHECK ok, %ld steps (layer checks: topk/place %d, up/act %d, shared up %d, down %d)\n", g_rank, g_fc.steps, b[4], b[5], b[6], b[7]);
}

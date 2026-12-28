#include <type_traits>
// Round-robin distinct expert IDs (expert order, alternating ranks). Every active pair keeps its original slot.
// One block of 256 threads (thread = expert), T <= WG_ROWS rows; table layout: WG_* (blocks.cuh).
// d_whole_mode bit 0 (QE_WHOLE_SORT, implied by QE_RX_COMPACT): active experts alternate ranks in descending pair
// count (ties: expert id), so a rank owns at most (9T+1)/2 pairs; bit 1 (QE_RX_COMPACT): compact codes at WG_C.
// Ownership only decides which rank computes a pair: every pair keeps its arithmetic, so the bits do not change.
template<int R>
__device__ __forceinline__ void place_whole(const int* ids, int rank, int* g, int T) {
    const int mode = d_whole_mode;
    __shared__ int used[256], local[256], subtotal[8], cnt[128], start[128], wsum[4];
    int i=threadIdx.x, w=i/32, lane=i%32;
    used[i]=0;
    if (i < 128) cnt[i]=0;
    __syncthreads();
    for (int p=i;p<T*8;p+=256) if ((unsigned)ids[p] < 256u) atomicAdd(used+ids[p],1);  // invalid ids (NaN logits) placed nowhere; QE_FUSE_CHECK reports them
    __syncthreads();
    unsigned active=__ballot_sync(~0u,used[i]!=0);
    if (!lane) subtotal[w]=__popc(active);
    __syncthreads();
    int idx=__popc(active&((1u<<lane)-1)), total=0;
    #pragma unroll
    for(int j=0;j<8;j++){ if(j<w) idx+=subtotal[j]; total+=subtotal[j]; }
    if (mode & 1) {
        const int u = used[i];
        int r = 0;
        if (u) for (int e = 0; e < 256; e++) { const int v = used[e]; r += (v > u) || (v == u && e < i); }
        idx = r;
        __syncthreads();  // every thread has read used[] before it is cleared below
    }
    if ((mode & 5) == 5) {  // QE_WHOLE_BAL: each adjacent pair of the sorted order gives its heavier expert to the
        // rank with less work so far (pairs + 8 per pass of 8); one of each pair per rank, so the (9T+1)/2 bound holds
        __shared__ int order[256], flip[128];
        if (used[i]) order[idx] = i;
        __syncthreads();
        if (i == 0) {
            int l0 = 0, l1 = 0;
            for (int j = 0; j < total; j += 2) {
                const int a = used[order[j]], b = j + 1 < total ? used[order[j + 1]] : 0;
                const int side = (j + 1 < total) && l0 > l1;
                flip[j / 2] = side;
                const int ca = a + 8 * ((a + 7) / 8), cb = b ? b + 8 * ((b + 7) / 8) : 0;
                if (side) { l1 += ca; l0 += cb; } else { l0 += ca; l1 += cb; }
            }
        }
        __syncthreads();
        if (used[i]) idx ^= flip[idx / 2];
    }
    if(i==0){ g[0]=(total+1-rank)/2; }
    local[i]=-1;
    if(used[i] && (idx&1)==rank) {
        local[i]=idx/2;
        g[WG_E+idx/2]=i;
        g[WG_N+idx/2]=used[i];
        cnt[idx/2]=used[i];
    }
    used[i]=0;
    __syncthreads();
    // exclusive prefix of the pair counts over local experts 0..127 (warps 0-3)
    if (i < 128) {
        int v = cnt[i];
        for (int o = 1; o < 32; o <<= 1) { int u = __shfl_up_sync(~0u, v, o); if (lane >= o) v += u; }
        if (lane == 31) wsum[w] = v;
        start[i] = v - cnt[i];
    }
    __syncthreads();
    if (i < 128) {
        int off = 0;
        for (int k = 0; k < w; k++) off += wsum[k];
        start[i] += off;
        g[WG_S+i] = start[i];
    }
    __syncthreads();
    for (int p=i;p<T*8;p+=256) {
        int e=ids[p], j=(unsigned)e < 256u ? local[e] : -1;
        g[WG_T+p]=j>=0 ? p/8 : -1;
        if(j>=0) g[wg_p(R)+start[j]+atomicAdd(used+e,1)]=p;
    }
    if (mode & 2) {  // compact rows in original pair order: this rank's pairs, then (as -2 - row) the peer's
        __shared__ int wl[8], wr[8];
        int lo = 0, ro = 0;
        for (int base = 0; base < R*8; base += 512) {
        if constexpr (R > WG_BASE) { if (base >= T*8) break; }
        const int p0 = base + 2 * i, P = T * 8;
        int l0 = 0, l1 = 0, r0 = 0, r1 = 0;
        if (p0 < P) { const int e = ids[p0]; const bool v = (unsigned)e < 256u; l0 = v && local[e] >= 0; r0 = v && !l0; }
        if (p0 + 1 < P) { const int e = ids[p0 + 1]; const bool v = (unsigned)e < 256u; l1 = v && local[e] >= 0; r1 = v && !l1; }
        const int lc = l0 + l1, rc = r0 + r1;
        int a = lc, b = rc;
        for (int o = 1; o < 32; o <<= 1) {
            const int x = __shfl_up_sync(~0u, a, o), y = __shfl_up_sync(~0u, b, o);
            if (lane >= o) { a += x; b += y; }
        }
        if (lane == 31) { wl[w] = a; wr[w] = b; }
        __syncthreads();
        int ol = lo, orr = ro;
        for (int k = 0; k < w; k++) { ol += wl[k]; orr += wr[k]; }
        const int le = ol + a - lc, re = orr + b - rc;
        if (p0 < P) g[wg_c(R) + p0] = l0 ? le : r0 ? -2 - re : -1;
        if (p0 + 1 < P) g[wg_c(R) + p0 + 1] = l1 ? le + l0 : r1 ? -2 - (re + r0) : -1;
        if constexpr (R > WG_BASE) {
            // Carry both totals to the next tile, then release wl/wr for reuse.
            for (int k = 0; k < 8; ++k) { lo += wl[k]; ro += wr[k]; }
            __syncthreads();
        }
        }
    }
}
template<int R>
__global__ void k_place8(const int* ids,int rank,int* g,int T) {
    KT_SCOPE();
    place_whole<R>(ids, rank, g, T);
}
__global__ void k_act8(const bf16* z,bf16* a,const int* g) {
    KT_SCOPE();
    int p=blockIdx.x;
    if(g[WG_T+p]<0)return;
    for(int j=threadIdx.x;j<512;j+=256) {
        const bf16* x=z+p*1024+j;
        a[p*512+j]=f2b(siluf_(b2f(x[0]))*b2f(x[512]));
    }
}
__global__ void k_pack8(const float* y,bf16* out,const int* g,int T) {
    KT_SCOPE();
    int i=blockIdx.x*256+threadIdx.x;
    out[i]=g[WG_T+i/H]>=0 ? f2b(y[i]) : f2b(0.f);
    if(i<8) out[T*8*H+i]=f2b(0.f);
}
// QE_RX_COMPACT: this rank's pairs as BF16 rows in original pair order (row g[WG_C+p]), cap rows + 4 zero floats.
// Same f2b(y) per pair as k_pack8. grid T*8 blocks.
__global__ void k_pack8c(const float* y,bf16* out,const int* g,int T) {
    KT_SCOPE();
    const int p=blockIdx.x, c=g[WG_C+p];
    if (p==0 && threadIdx.x<8) out[(size_t)rx_moec_cap(T)*H+threadIdx.x]=f2b(0.f);
    if (c<0 || c>=rx_moec_cap(T)) return;
    for (int j=threadIdx.x;j<H;j+=256) out[(size_t)c*H+j]=f2b(y[(size_t)p*H+j]);
}
// QE_RX_COMPACT: k_unpack8 reading each slot from its owner's compact rows (own at ex + T*H, the peer's at
// ex + n, as k_rx left them); a slot owned by nobody reads bf16 zero, as the merged packet held. Same expression.
template<int R>
__global__ void k_unpack8c(const float* ex,const float* w,float* out,int T,const int* g,int n) {
    KT_SCOPE();
    int i=blockIdx.x*256+threadIdx.x, t=i/H, j=i%H;
    const bf16* own=(const bf16*)(ex+T*H); const bf16* peer=(const bf16*)(ex+n);
    const bf16 zero=f2b(0.f);
    auto Y=[&](int p) {
        const int c=g[wg_c(R)+p];
        return c>=0 ? own[(size_t)c*H+j] : c<=-2 ? peer[(size_t)(-2-c)*H+j] : zero;
    };
    float a=0,b=0;
    #pragma unroll
    for (int k=0;k<4;k++){
        a+=w[8*t+k]*b2f(Y(8*t+k));
        b+=w[8*t+4+k]*b2f(Y(8*t+4+k));
    }
    out[2*t*H+j]=a+b;
    out[2*t*H+H+j]=ex[i];
}
__global__ void k_unpack8(const float* ex,const float* w,float* out,int T) {
    KT_SCOPE();
    int i=blockIdx.x*256+threadIdx.x, t=i/H, j=i%H;
    auto y=(const bf16*)(ex+T*H);
    float a=0,b=0;
    #pragma unroll
    for (int k=0;k<4;k++){
        a+=w[8*t+k]*b2f(y[(8*t+k)*H+j]);
        b+=w[8*t+4+k]*b2f(y[(8*t+4+k)*H+j]);
    }
    out[2*t*H+j]=a+b;
    out[2*t*H+H+j]=ex[i];
}

// Only for whole experts with 1..4 pairs. Match gate to up, or
// compute two adjacent down channels. All lanes participate in each sum.
template<bool Up>
__device__ __forceinline__ void moe_pair_dot(const PW& W, const bf16* x, const int* g,
        int p, int n, int row, int (&slot)[4], float (&v)[2][4]) {
    constexpr int K = Up ? H : 512;
    int rows[2] = {row, row + (Up ? 512 : 1)}, inputs[4] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) if (j < n) {
        slot[j] = g[p+j];
        inputs[j] = Up ? g[WG_T+slot[j]] : slot[j];
    }
    tile_dot<K>(W, x, K, rows, inputs, n, v);
#pragma unroll
    for (int j = 0; j < 4; ++j) if (j < n) {
        v[0][j] = warp_sum(v[0][j]);
        v[1][j] = warp_sum(v[1][j]);
    }
}

struct WideDown { bf16* packet; float* check; };
template<bool UP, bool FAST, int R = WG_BASE, bool Pair = false>
__global__ void __launch_bounds__(256) k_gemv8(PW W, const bf16* x, const int* g,
        std::conditional_t<!UP && (Pair || R > WG_BASE), WideDown, void*> dest,
        bool check = false, int pad_row = 0) {
    KT_SCOPE();
    constexpr int IN = UP ? H : 512, OUT = UP ? 1024 : H;
    // The base compact packet ends in four zero floats (as in k_pack8c).
    if constexpr (Pair && !UP && R == WG_BASE) {
        if (!blockIdx.x && !blockIdx.y && threadIdx.x < 8)
            tile_store(dest.packet + size_t(pad_row)*H + threadIdx.x, f2b(0.f), check);
    }
    // groups in steps of the launched group count (QE_MOE_GRID: fewer blocks, each looping; a full grid runs once)
    const int gstep = gridDim.x / (OUT/8);
    for (int group = blockIdx.x / (OUT/8); group < g[0]; group += gstep) {
    int col = (blockIdx.x % (OUT/8))*8+(threadIdx.x>>5);
    int row = g[WG_E+group]*OUT+col, n = g[WG_N+group], p = wg_p(R)+g[WG_S+group];
    int lane=threadIdx.x & 31;
    int slots[8], inputs[8];
    float sum[8];
    if (blockIdx.y && n <= 8) continue;  // QE_DOWN_SPLIT: one pass, block y = 0 has it
    auto store = [&](int slot, int j, float v) {
        if constexpr (UP) ((bf16*)dest)[slot*OUT+j] = f2b(v);
        else if constexpr (!Pair && R == WG_BASE) ((float*)dest)[slot*OUT+j] = v;
        else {
            // Same rounding as k_pack8c. Only listed (owned) slots reach lane zero.
            tile_store(dest.packet + g[wg_c(R)+slot]*H+j, f2b(v), Pair && check);
            if (dest.check) tile_store(dest.check + slot*H+j, v, Pair && check);
        }
    };
    if constexpr (Pair && !UP) {
        if (n <= 4) {
            if (col < H/2) {
                int slot[4];
                float v[2][4] = {};
                const int first = 2*col;
                moe_pair_dot<false>(W, x, g, p, n, row + col, slot, v);
#pragma unroll
                for (int j = 0; j < 4; ++j) if (!lane && j < n) {
                    store(slot[j], first, v[0][j]);
                    store(slot[j], first+1, v[1][j]);
                }
            }
            continue;
        }
    }
    if (FAST && n==1) {
        slots[0]=g[p];
        inputs[0]=UP ? g[WG_T+(slots[0])] : slots[0];
        moe_group_rows_np<IN>(W,row,x,IN,inputs,lane,sum,1);
        if (!lane) store(slots[0], col, sum[0]);
        continue;
    }
    for (int b=8*blockIdx.y;b<n;b+=8*gridDim.y) {  // pairs in passes of 8 (same dot product per pair); QE_DOWN_SPLIT: passes over gridDim.y blocks
    const int c=min(n-b,8);
    #pragma unroll
    for (int j=0;j<8;j++) {
        slots[j]=j<c ? g[p+b+j] : 0;
        inputs[j]=UP ? g[WG_T+(slots[j])] : slots[j];
    }
    moe_group_rows_np<IN>(W,row,x,IN,inputs,lane,sum,c);
    if (!lane) {
        #pragma unroll
        for (int j=0;j<8;j++) if (j<c) store(slots[j], col, sum[j]);
    }
    }
    }
}

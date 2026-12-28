#pragma once
// Included inside x12. The prefix of rp is unchanged, including its sentinel.
// Only matrices with hits have a suffix: one bit per row, then the row ids.
static const int heavy_min = [] {
    const char* p = getenv("QE_PF_HEAVY_MIN");
    if (!p) return 256;
    char* end;
    long n = strtol(p,&end,10);
    if (*end || n < 1 || n > 65535) {
        fprintf(stderr,"refused: QE_PF_HEAVY_MIN must be 1..65535\n");
        exit(2);
    }
    return int(n);
}();
static std::map<const int*,std::pair<int,int>> heavy_map;  // rows of the whole matrix, rows kept apart
static BlockCount heavy_selected;
static int heavy_left;

static int heavy_index(std::vector<int>& rp, int limit) {
    int rows = int(rp.size())-1, n = 0;
    for (int r = 0; r < rows; ++r) {
        int len = rp[r+1]-rp[r];
        if (len < limit) { heavy_left = std::max(heavy_left,len); continue; }
        if (!n++) rp.resize(rows+1+(rows+31)/32);
        rp[rows+1+r/32] |= 1u << (r%32);
        rp.push_back(r);
    }
    heavy_selected += n;
    return n;
}
static int heavy_count(PW W) {
    if (!g_pf_heavy) return 0;
    auto i = heavy_map.find(W.rp);
    return i == heavy_map.end() || i->second.first != W.rows ? 0 : i->second.second;  // a view on fewer rows has no mask
}
__device__ __forceinline__ bool heavy_bit(const PW& W, int r) {
    return W.rp[W.rows+1+r/32] & (1u << (r%32));
}
template<class Out>
__device__ __forceinline__ void heavy_store(Out* y, float v) {
    if constexpr (std::is_same_v<Out,bf16>) *y = __float2bfloat16_rn(v);
    else *y = v;
}

// One warp per 16 tokens. Replicate B across the eight MMA columns.
// Even/odd lanes in each group own token g/g+8. No reduction across lanes.
// TinyLight also supplies the uncorrected tiled<dense,1> tail for T <= 8.
template<class Out, bool TinyLight = false>
static __global__ void heavy_rows(PW W, const bf16* X, int ldx, int T, Out* Y, int ld,
                                  int slices, bool tiny, int fault) {
    pdl_enter();
    int i = blockIdx.x, r = i;
    if constexpr (TinyLight) {
        if (heavy_bit(W,r)) return;
    } else {
        if (!i && fault == 1) return;
        r = W.rp[W.rows+1+(W.rows+31)/32+i];
    }
    __shared__ unsigned b[64];
    int lane = threadIdx.x, t = blockIdx.y*16 + lane/4, h = lane%2;
    auto x = [&](int p) { return X + size_t(p < T ? p : 0)*ldx; };
    int panels = (W.K+31)/32;
    float sum = 0;
    for (int z = 0; z < slices; ++z) {
        Acc d = {};
        int end = tiny ? W.K : (z+1)*panels/slices*32;
        for (int k = z*panels/slices*32; k < end; k += 128) {
            decode(W,r,1,k,128,1,b,64);
            __syncwarp();
#pragma unroll
            for (int j = 0; j < 128; j += 16) if (k+j < end) {
                int q = j/2+lane%4, a = k+2*q;
                mma(d,pair_at(x(t),a,W.K),pair_at(x(t+8),a,W.K),
                    pair_at(x(t),a+8,W.K),pair_at(x(t+8),a+8,W.K),b[q],b[q+4]);
            }
            __syncwarp();
        }
        float v = h ? d.v[2] : d.v[0];
        sum = z ? sum+v : v;
    }
    t += 8*h;
    if ((lane&2) || t >= T) return;
    if constexpr (!TinyLight) {
        int start = W.rp[r] + (!i && fault == 2), end = W.rp[r+1];
#pragma unroll 16
        for (int j = start; j < end; ++j) {
            unsigned e = W.es[j];
            sum = fmaf(x12_escape_value(e),b2f(x(t)[e>>16]),sum);
        }
    }
    heavy_store(Y+size_t(t)*ld+r,sum);
}

// Raw writes only light partials. Fused variants reject a row before epi_rows
// even reads its offsets. Packet drains scalarize only the affected vectors.
template<int M, int N, int WM, int WN, class Out, bool Raw, bool Pack = false>
static __global__ void __launch_bounds__(256,2) light_panel(
        PW W, const bf16* X, int ldx, int T, Out* Y, int ld) {
    pdl_enter();
    constexpr int NT = 32*(M/WM)*(N/WN), Q = WM/8, NS = WN/8;
    __shared__ uint4 buf[8*(M+N)];
    auto a = buf, b = buf+8*M;
    int tile = blockIdx.x+blockIdx.y*gridDim.x;
    int r0 = tile/gridDim.y*N, t0 = tile%gridDim.y*M;
    int warp = threadIdx.x/32, lane = threadIdx.x%32;
    int wt = warp/(N/WN)*WM, wr = warp%(N/WN)*WN;
    bool full = W.rows-r0 >= N && T-t0 >= M;
    Acc acc[Q/2][NS] = {};
    auto body = [&](auto tag) {
        constexpr bool all = decltype(tag)::value;
        int panels = (W.K+31)/32, z = blockIdx.z, nz = gridDim.z;
        int first = z*panels/nz*32, end = (z+1)*panels/nz*32;
        Packed8 pk[N*4/NT];
        auto load = [&](int s, int k) {
            stage_x<M,NT,all>(a+s*M*4,X,ldx,t0,T,k,W.K);
            if (W.dec) stage_x<N,NT,all>(b+s*N*4,W.dec,W.K,r0,W.rows,k,W.K);
            else fetch_weights<N,NT,all>(W,r0,k,pk);
        };
        load(0,first);
        for (int k = first, s = 0; ; s ^= 1) {
            if (!W.dec) stage_weights<N,NT>(b+s*N*4,W.base,pk);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            k += 32;
            if (k < end) load(s^1,k);
            compute_panel<WM,WN>(a+s*M*4,b+s*N*4,wt,wr,acc);
            if (k == end) break;
        }
    };
    if (full && !(W.K%32) && !(ldx%8) && !(uintptr_t(X)&15)) body(std::true_type{});
    else body(std::false_type{});
    int row = wt+lane/4, col = wr+2*(lane%4);
    auto light = [&](int n, int c) {
        int r = r0+col+8*n+c;
        return r < W.rows && !heavy_bit(W,r) ? r : -1;
    };
    if constexpr (Raw) {
#pragma unroll
        for (int n = 0; n < NS; ++n)
            for (int c = 0; c < 2; ++c) {
                int r = light(n,c);
                if (r < 0) continue;
#pragma unroll
                for (int q = 0; q < Q; ++q) {
                    int t = t0+row+8*q;
                    if (t < T) Y[(size_t(blockIdx.z)*T+t)*ld+r] = acc[q/2][n].v[2*(q%2)+c];
                }
            }
        return;
    }
    if constexpr (Pack) __syncthreads();
    epi_rows<Q,NS>(W,light,
        [&](int q, int c) { return c ? acc[q/2][0].v[2*(q%2)+1] : acc[q/2][0].v[2*(q%2)]; },
        [&] {
#pragma unroll
            for (int m = 0; m < Q/2; ++m)
#pragma unroll
                for (int n = 1; n < NS; ++n) acc[m][n-1] = acc[m][n];
        },
        [&](int q, int k) {
            int t = t0+row+8*q;
            return t < T ? b2f(X[size_t(t)*ldx+k]) : 0.f;
        },
        [&](int n, int c, const float* v) {
            int j = col+8*n+c;
#pragma unroll
            for (int q = 0; q < Q; ++q) {
                int t = t0+row+8*q;
                if (t >= T) continue;
                Out* y = Pack && full ? reinterpret_cast<Out*>(buf)+(t-t0)*N+j : Y+size_t(t)*ld+r0+j;
                heavy_store(y,v[q]);
            }
        });
    if constexpr (Pack) {
        if (!full) return;
        __syncthreads();
        for (int i = threadIdx.x; i < M*N/8; i += NT) {
            int r = r0+8*(i%(N/8));
            Out* y = Y+size_t(t0+i/(N/8))*ld+r;
            unsigned skip = (unsigned(W.rp[W.rows+1+r/32]) >> (r%32)) & 255;
            if (!skip) *reinterpret_cast<uint4*>(y) = buf[i];
            else for (int j = 0; j < 8; ++j)
                if (!(skip & (1u<<j))) y[j] = reinterpret_cast<Out*>(buf)[8*i+j];
        }
    }
}

template<class Out>
static __global__ void light_finish(PW W, const bf16* X, int ldx, int T, Out* Y, int ld,
                                    const float* parts, int pitch, int slices) {
    pdl_enter();
    int r = blockIdx.x*32+threadIdx.x%32;
    if (r >= W.rows || heavy_bit(W,r)) return;
    for (int t = blockIdx.y*32+threadIdx.x/32; t < min(T,int(blockIdx.y+1)*32); t += 8) {
        const float* p = parts+size_t(t)*pitch+r;
        float v = p[0];
        for (int z = 1; z < slices; ++z) v += p[size_t(z)*T*pitch];
        for (int j = W.rp[r]; j < W.rp[r+1]; ++j) {
            unsigned e = W.es[j];
            v = fmaf(x12_escape_value(e),b2f(X[size_t(t)*ldx+(e>>16)]),v);
        }
        heavy_store(Y+size_t(t)*ld+r,v);
    }
}

template<int M, int N, int WM, int WN, class Out, class Ref>
inline void heavy_dense(PW W, const bf16* X, int ldx, int T, Out* Y, int ld, cudaStream_t s,
                        dim3 grid, int count, float* parts, bool fused, Ref reference) {
    auto run = [&](Out* out, int stride, bool candidate) {
        if (!candidate) return reference(out,stride);
        int pitch = parts ? W.rows : stride;
        if constexpr (std::is_same_v<Out,float>) if (!parts) parts = out;
        if constexpr (!M) {
            heavy_rows<float,true><<<W.rows,32,0,s>>>(W,X,ldx,T,parts,pitch,1,true,0);
        } else {
            constexpr int nt = 32*(M/WM)*(N/WN);
            bool packets = false;
            if constexpr (M == 128 && N == 128 && std::is_same_v<Out,bf16>) {
                packets = fused && g_pf_store && T >= M && W.rows >= N && !W.dec &&
                          ldx == W.K && !(stride&7) && !(W.K&31) &&
                          !((uintptr_t(X)|uintptr_t(out))&15) && store_inputs.count(W.sm);
                if (packets) {
                    light_panel<M,N,WM,WN,Out,false,true><<<grid,nt,0,s>>>(W,X,ldx,T,out,stride);
                    store_run.work += (T/M)*(W.rows/N);
                }
            }
            if (!fused) light_panel<M,N,WM,WN,float,true><<<grid,nt,0,s>>>(W,X,ldx,T,parts,pitch);
            else if (!packets) light_panel<M,N,WM,WN,Out,false><<<grid,nt,0,s>>>(W,X,ldx,T,out,stride);
            if (fused) ++g_epi_run.n[sizeof(Out)==2];
        }
        check(cudaGetLastError());
        if (!fused) {
            dim3 finish((W.rows+31)/32,(T+31)/32);
            light_finish<<<finish,256,0,s>>>(W,X,ldx,T,out,stride,parts,pitch,int(grid.z));
            check(cudaGetLastError());
        }
        heavy_rows<Out><<<dim3(count,(T+15)/16),32,0,s>>>(W,X,ldx,T,out,stride,int(grid.z),!M,heavy_fault);
        check(cudaGetLastError());
        ++heavy_run.work;
        heavy_rows_done += count;
    };
    if (g_pf_heavy == 2) block_check(heavy_run,s,Y,ld,T,W.rows,nullptr,nullptr,run);
    else run(Y,ld,true);
}

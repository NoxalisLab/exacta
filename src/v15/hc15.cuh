// Up projection of the hyper-connections with whole BF16 weights (PW::dec, escapes in their place): k_hc_up_fused and k_pf_hc2_up
// of v14, the unpacking and the list of escapes removed. Same tiles, same chains.
#pragma once
__global__ void __launch_bounds__(128) k15_hc_up_fused(PW W, const bf16* __restrict__ low, int T, const bf16* __restrict__ xn, bf16* __restrict__ u) { pdl_enter();
    using namespace x12;
    constexpr int M = 128, N = 64, WM = 64, WN = 32, NT = 128;
    __shared__ uint4 a[2][M * 4], b[2][N * 4];
    const int c0 = blockIdx.x * 16, t0 = blockIdx.y * M;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wt = warp / (N / WN) * WM, wr = warp % (N / WN) * WN;
    Acc acc[WM / 16][WN / 8] = {};
    uint4 next[N * 4 / NT];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int i = 0; i < N * 4 / NT; ++i) {
            const int j = i * NT + threadIdx.x, lr = j / 4, row = (lr / 16) * H + c0 + lr % 16, k = k0 + (j % 4) * 8;
            const size_t pos = size_t(row) * W.K + k;
            next[i] = *reinterpret_cast<const uint4*>(W.dec + pos);
        }
    };
    auto stage_whole = [&](uint4* to) {
#pragma unroll
        for (int i = 0; i < N * 4 / NT; ++i) { const int j = i * NT + threadIdx.x; to[panel_offset(j / 4, j % 4)] = next[i]; }
    };
    auto body = [&](auto fullc) {
        constexpr bool full = decltype(fullc)::value;
        int k0 = 0, stage = 0; const int end = W.K;
        stage_x<M,NT,full>(a[0], low, HC_R, t0, T, k0, W.K);
        fetch(k0); stage_whole(b[0]);
        for (;;) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            k0 += 32;
            if (k0 < end) { stage_x<M,NT,full>(a[stage ^ 1], low, HC_R, t0, T, k0, W.K); fetch(k0); }
            compute_panel<WM,WN>(a[stage], b[stage], wt, wr, acc);
            if (k0 >= end) break;
            stage ^= 1;
            stage_whole(b[stage]);
        }
    };
    if (T - t0 >= M) body(std::true_type{}); else body(std::false_type{});
    __syncthreads();
    float* sg = reinterpret_cast<float*>(&a[0][0]);  // [64 tokens][64 rows]: 16 KB = a
    for (int half = 0; half < 2; ++half) {
        if (wt == half * 64) {
#pragma unroll
            for (int m = 0; m < WM / 16; ++m)
#pragma unroll
                for (int n = 0; n < WN / 8; ++n)
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int lr = wr + 8*n + 2*(lane%4) + c;
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int tl = 16*m + lane/4 + 8*h, t = t0 + wt + tl;
                            if (t >= T) continue;
                            float v = acc[m][n].v[2*h + c];
                            sg[tl * 64 + lr] = sigmoidf_(b2f(f2b(v)));
                        }
                    }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < 64 * 16; i += NT) {
            const int tl = i / 16, jj = i % 16, t = t0 + half * 64 + tl, j = c0 + jj;
            if (t < T) {
                float ac = 0.f;
#pragma unroll
                for (int q = 0; q < HC; q++) ac += sg[tl * 64 + q * 16 + jj] * b2f(xn[(size_t)t * HH + q * H + j]);
                u[(size_t)t * H + j] = f2b(ac / HC);
            }
        }
        __syncthreads();
    }
}
static __global__ void __launch_bounds__(256) k15_pf_hc2_up(PW w, const bf16* low,
        const bf16* xn, bf16* u, bool verify) {
    pdl_enter();
    using namespace x12;
    __shared__ uint4 a[2][512], b[2][512];
    int id = threadIdx.x, warp = id/32, lane = id%32;
    int c0 = blockIdx.x*32, t0 = blockIdx.y*128;
    int wt = warp/4*64, wr = warp%4*32;
    Acc acc[4][4] = {};
    uint4 next[2];
    auto fetch = [&](int k) {
        stage_x<128,256,true>(a[(k/32)&1],low,HC_R,t0,512,k,HC_R);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int l = id/4 + 64*i;
            int r = ((l/8)%4)*H + c0 + (l/32)*8 + l%8;
            int p = r*HC_R + k + (id%4)*8;
            next[i] = *reinterpret_cast<const uint4*>(w.dec+p);
        }
    };
    auto stage_whole = [&](uint4* to) {
#pragma unroll
        for (int i = 0; i < 2; ++i) { const int l = id + 256*i; to[panel_offset(l/4,l%4)] = next[i]; }
    };
    fetch(0);
    stage_whole(b[0]);
#pragma unroll 1
    for (int k = 0; k < HC_R; k += 32) {
        int s = (k/32)&1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (k+32 < HC_R) fetch(k+32);
        compute_panel<64,32>(a[s],b[s],wt,wr,acc);
        if (k+32 < HC_R) stage_whole(b[s^1]);
    }
    int t = t0 + wt + lane/4, j = c0 + (warp%4)*8 + 2*(lane%4);
    float2 sum[8] = {};
#pragma unroll
    for (int q = 0; q < HC; ++q) {
        int r = q*H + j;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float* v = acc[i/2][q].v + 2*(i%2);
            float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xn+(t+8*i)*HH+r));
            sum[i].x += sigmoidf_(b2f(f2b(v[0]))) * x.x;
            sum[i].y += sigmoidf_(b2f(f2b(v[1]))) * x.y;
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        bf16* dst = u + (t+8*i)*H + j;
        bf16 x = f2b(sum[i].x / HC), y = f2b(sum[i].y / HC);
        if (verify) {
            tile_store(dst,x,true);
            tile_store(dst+1,y,true);
        } else *reinterpret_cast<__nv_bfloat162*>(dst) = __halves2bfloat162(x,y);
    }
}

#pragma once
#include <cuda_runtime.h>
#include "kernels.cuh"
#include "pf_fold.hpp"
#include "check_end.hpp"
#include <cstdlib>
#include <set>
#include <algorithm>
#include <type_traits>
#include <map>
#include <utility>
#include <stdexcept>

namespace x12 {
inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
inline void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
constexpr int max_rows = 32768;
constexpr int experts = 256, hidden = 2048, threads = 256;

// Stable counting sort. Each 256-pair tile computes its histogram and a rank
// within each bin. Equal keys are ordered first by warp, then by lane.
static __global__ void histogram(const int* ids, int pairs, int kl, int koff,
                                 int* hist, int* rank) { pdl_enter();
    __shared__ int counts[8][experts];
    int i = threadIdx.x, p = blockIdx.x * threads + i, warp = i / 32, lane = i % 32;
    for (int w = 0; w < 8; ++w) counts[w][i] = 0;
    __syncthreads();
    int key = p < pairs ? ids[(p / kl) * 8 + koff + p % kl] : experts;
    if (key < 0 || key > experts) key = experts;
    unsigned peers = __match_any_sync(0xffffffffu, key);
    // key >= experts (an id outside 0..255, e.g. a pair this rank does not compute): placed nowhere
    if (p < pairs && key < experts && lane == __ffs(peers) - 1) counts[warp][key] = __popc(peers);
    __syncthreads();
    if (p < pairs && key < experts) {
        int n = __popc(peers & ((1u << lane) - 1));
        for (int w = 0; w < warp; ++w) n += counts[w][key];
        rank[p] = n;
    }
    int total = 0;
    for (int w = 0; w < 8; ++w) total += counts[w][i];
    hist[blockIdx.x * experts + i] = total;
}

static __global__ void prefix(int* hist, int tiles, int* start, int* heavy) { pdl_enter();
    __shared__ int totals[experts];
    int e = threadIdx.x, sum = 0;
    for (int j = 0; j < tiles; ++j) {
        int& h = hist[j * experts + e];
        int n = h;
        h = sum;
        sum += n;
    }
    totals[e] = sum;
    __syncthreads();
    if (e == 0) {
        int next = 0, nheavy = 0;
        for (int j = 0; j < experts; ++j) {
            start[j] = next;
            next += totals[j];
            if (totals[j] > 32) heavy[++nheavy] = j;
        }
        heavy[0] = nheavy;
        start[experts] = next;
    }
}

static __global__ void scatter(const int* ids, int pairs, int kl, int koff,
                               const int* hist, const int* rank, const int* start, int* list) { pdl_enter();
    int p = blockIdx.x * threads + threadIdx.x;
    if (p >= pairs) return;
    int e = ids[(p / kl) * 8 + koff + p % kl];
    if (e < 0 || e >= experts) return;
    list[start[e] + hist[blockIdx.x * experts + e] + rank[p]] = p;
}

// One lane rebuilds eight adjacent weights, four packed bf16 pairs in shared.
// Padding the shared row pitch separates the banks used by different MMA rows.
__device__ __forceinline__ void decode(PW W, int first, int valid, int k0, int width,
                                        int nr, uint32_t* sw, int pitch) {
    for (int j = threadIdx.x; j < nr * (width / 8); j += blockDim.x) {
        int r = j / (width / 8), k = (j % (width / 8)) * 8;
        uint2 sm = {};
        uint32_t nib = 0xffffffffu;
        if (r < valid && k0 + k < W.K) {
            size_t i = size_t(first + r) * W.K + k0 + k;
            sm = *reinterpret_cast<const uint2*>(W.sm + i);
            nib = *reinterpret_cast<const uint32_t*>(W.nb + i / 2);
        }
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            unsigned bytes = (a < 2 ? sm.x : sm.y) >> (16 * (a & 1));
            unsigned pair = 0;
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                unsigned v = (bytes >> (8 * b)) & 255, n = (nib >> (8 * a + 4 * b)) & 15;
                unsigned bits = (v & 127) | ((v & 128) << 8) | ((W.base + n) << 7);
                pair |= (n == 15 ? 0u : bits) << (16 * b);
            }
            sw[r * pitch + k / 2 + a] = pair;
        }
    }
}

struct Acc { float v[4]; };
__device__ __forceinline__ void mma(Acc& d, uint32_t a0, uint32_t a1, uint32_t a2,
                                    uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d.v[0]), "+f"(d.v[1]), "+f"(d.v[2]), "+f"(d.v[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ldx is in elements and can be odd. Only take the pair load when aligned.
__device__ __forceinline__ uint32_t pair_at(const bf16* x, int k, int K) {
    if (k >= K) return 0;
    const bf16* p = x + k;
    if ((reinterpret_cast<uintptr_t>(p) & 3) == 0) return *reinterpret_cast<const uint32_t*>(p);
    return unsigned(__bfloat16_as_ushort(p[0])) | (unsigned(__bfloat16_as_ushort(p[1])) << 16);
}

enum Kind { dense, up, down };
template<Kind mode>
__device__ __forceinline__ const bf16* input(const bf16* x, int pair, int kl, int ld) {
    return x + size_t(mode == up ? pair / kl : pair) * ld;
}
// Within a 64-row weight tile each warp sees 16 gates and their 16 ups.
__device__ __forceinline__ int act_col(int r) {
    return (r / 32) * 16 + (r & 15) + ((r & 16) ? 512 : 0);
}
__device__ __forceinline__ bf16 act_proj(PW W, int row, const bf16* x, float v) {
    for (int j = W.rp[row]; j < W.rp[row+1]; ++j) {
        uint32_t e = W.es[j];
        v = fmaf(x12_escape_value(e), b2f(x[e >> 16]), v);
    }
    return f2b(v);
}
__device__ __forceinline__ void save_act(bf16* y, int q, int r, float g, float u,
                                         PW W, int expert, const bf16* x) {
    const int row = expert*1024 + r;
    const bf16 gb = act_proj(W, row, x, g);
    const bf16 ub = act_proj(W, row+512, x, u);
    y[size_t(q)*512+r] = f2b(siluf_(b2f(gb)) * b2f(ub));
}
template<Kind mode, class Out>
__device__ __forceinline__ void save(Out* y, int ld, int p, int r, float v,
                                     PW W, int first, const bf16* x) {
    if constexpr (mode != dense) {
        int row = first + r;
        for (int j = W.rp[row]; j < W.rp[row + 1]; ++j) {
            uint32_t e = W.es[j];
            v = fmaf(x12_escape_value(e), b2f(x[e >> 16]), v);
        }
    }
    if constexpr (mode == up || (mode == down && std::is_same_v<Out, bf16>))
        y[size_t(p) * ld + r] = f2b(v);
    else y[size_t(p) * ld + r] = v;
}

// Dense: eight warps along T, each warp computes 16 output rows, reusing X.
// Short expert lists: eight warps along rows, each warp computes 8 columns.
// All T fragments stay live across K. No token dimension in the launch grid.
template<Kind mode, int reps, class Out>
static __global__ void tiled(PW W, const bf16* X, int ldx, Out* Y, int ldy,
                             int count, int rows, int kl, const int* start, const int* list) { pdl_enter();
    constexpr int strips = mode == dense ? 2 : 1, nr = mode == dense ? 16 : 64;
    constexpr int kt = 128, pitch = kt / 2 + 4;
    __shared__ uint32_t sw[nr * pitch];
    int expert = blockIdx.y, r0 = blockIdx.x * nr, first = expert * rows;
    if constexpr (mode != dense) {
        count = start[expert + 1] - start[expert];
        if (!count || count > reps * 16) return;
        list += start[expert];
    }
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int group = lane / 4, quad = lane % 4;
    int wr = mode == dense ? 0 : warp * 8;
    Acc acc[reps][strips] = {};
    int pairs[reps][2];
    const bf16* x[reps][2];
#pragma unroll
    for (int a = 0; a < reps; ++a) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int t = (mode == dense ? warp + 8 * a : a) * 16 + group + 8 * h;
            int p = t >= count ? -1 : (mode == dense ? t : list[t]);
            pairs[a][h] = p;
            x[a][h] = input<mode>(X, max(0, p), kl, ldx);
        }
    }
    for (int k0 = 0; k0 < W.K; k0 += kt) {
        decode(W, first + r0, rows - r0, k0, kt, nr, sw, pitch);
        __syncthreads();
        for (int k = 0; k < min(kt, W.K - k0); k += 16) {
            int col = k0 + k + quad * 2;
            uint32_t b0[strips], b1[strips];
#pragma unroll
            for (int n = 0; n < strips; ++n) {
                const uint32_t* b = sw + (wr + 8 * n + group) * pitch + k / 2 + quad;
                b0[n] = b[0]; b1[n] = b[4];
            }
#pragma unroll
            for (int a = 0; a < reps; ++a) {
                if ((mode == dense ? warp + 8*a : a) * 16 >= count) continue;
                uint32_t a0 = pair_at(x[a][0], col, W.K), a1 = pair_at(x[a][1], col, W.K);
                uint32_t a2 = pair_at(x[a][0], col + 8, W.K), a3 = pair_at(x[a][1], col + 8, W.K);
#pragma unroll
                for (int n = 0; n < strips; ++n) mma(acc[a][n], a0,a1,a2,a3,b0[n],b1[n]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int a = 0; a < reps; ++a)
#pragma unroll
        for (int n = 0; n < strips; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = r0 + wr + n * 8 + quad * 2 + i % 2, h = i / 2;
                if (pairs[a][h] >= 0 && r < rows)
                    save<mode>(Y, ldy, pairs[a][h], r, acc[a][n].v[i], W, first, x[a][h]);
            }
}

// For long expert lists keep eight complete weight rows resident and sweep
// arbitrary numbers of token tiles. Down can also span multiple 2048-wide
// K panels: its public output is fp32 and can carry the partial sum.
template<Kind mode, class Out>
__device__ __forceinline__ void resident_panel(PW W, const bf16* X, Out* Y, int rows, int kl,
                     int e, int r0, int count, const int* list, uint32_t* sw) {
    int group = (threadIdx.x % 32) / 4, quad = threadIdx.x % 4;
    int width = min(2048, (W.K + 15) / 16 * 16), pitch = width / 2 + 4;
    for (int k0 = 0; k0 < W.K; k0 += width) {
        decode(W, e * rows + r0, rows - r0, k0, width, 8, sw, pitch);
        __syncthreads();
        for (int t = (threadIdx.x / 32) * 16; t < count; t += 8 * 16) {
            int p[2];
            const bf16* x[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int j = t + group + h * 8;
                p[h] = j < count ? list[j] : -1;
                x[h] = input<mode>(X, max(0, p[h]), kl, W.K);
            }
            Acc d = {};
            if constexpr (mode == down) {
                if (k0) for (int i = 0; i < 4; ++i) {
                    int r = r0 + quad * 2 + i % 2;
                    if (p[i/2] >= 0 && r < rows) d.v[i] = Y[size_t(p[i/2]) * rows + r];
                }
            }
            for (int k = 0; k < min(width, W.K - k0); k += 16) {
                int c = k0 + k + quad * 2;
                const uint32_t* b = sw + group * pitch + k / 2 + quad;
                mma(d, pair_at(x[0],c,W.K), pair_at(x[1],c,W.K), pair_at(x[0],c+8,W.K),
                    pair_at(x[1],c+8,W.K), b[0], b[4]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = r0 + quad * 2 + i % 2, h = i / 2;
                if (p[h] < 0 || r >= rows) continue;
                if constexpr (mode == down) {
                    if (k0 + width < W.K) {
                        Y[size_t(p[h]) * rows + r] = d.v[i];
                        continue;
                    }
                }
                save<mode>(Y, rows, p[h], r, d.v[i], W, e * rows, x[h]);
            }
        }
        __syncthreads();
    }
}

template<Kind mode, class Out>
static __global__ void long_list(PW W, const bf16* X, Out* Y, int rows, int kl,
                                 const int* start, const int* list, const int* heavy) { pdl_enter();
    extern __shared__ uint32_t sw[];
    int panels = (rows + 7) / 8, tasks = heavy[0] * panels;
    for (int i = blockIdx.x; i < tasks; i += gridDim.x) {
        int e = heavy[1 + i / panels];
        resident_panel<mode>(W, X, Y, rows, kl, e, (i % panels) * 8,
                             start[e+1] - start[e], list + start[e], sw);
    }
}

// Heavy experts' token lists cut in chunks of 128 tokens: one task is one
// 8-row panel times one chunk, so long lists spread over more CTAs. Each
// output element is still computed by one task with the whole K chain in
// increasing k16 steps then its escapes in order (W.K <= 2048: one resident
// panel), as in resident_panel, so results do not change.
static __global__ void heavy_tasks(const int* start, const int* heavy, int panels, int* off) { pdl_enter();
    if (threadIdx.x || blockIdx.x) return;
    int n = heavy[0], o = 0;
    for (int i = 0; i < n; i++) {
        off[i] = o;
        int e = heavy[1 + i], c = start[e + 1] - start[e];
        o += panels * ((c + 127) / 128);
    }
    off[n] = o;
}

template<Kind mode, class Out>
static __global__ void long_split(PW W, const bf16* X, Out* Y, int rows, int kl,
                                  const int* start, const int* list, const int* heavy,
                                  const int* off) { pdl_enter();
    extern __shared__ uint32_t sw[];
    const int panels = (rows + 7) / 8, n = heavy[0], tasks = off[n];
    const int width = (W.K + 15) / 16 * 16, pitch = width / 2 + 4;
    int group = (threadIdx.x % 32) / 4, quad = threadIdx.x % 4;
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
        int lo = 0, hi = n - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) / 2;
            if (off[mid] <= task) lo = mid; else hi = mid - 1;
        }
        const int e = heavy[1 + lo], local = task - off[lo];
        const int r0 = (local % panels) * 8, tb = (local / panels) * 128;
        const int te = min(start[e + 1] - start[e], tb + 128);
        const int* lst = list + start[e];
        decode(W, e * rows + r0, rows - r0, 0, width, 8, sw, pitch);
        __syncthreads();
        for (int t = tb + (threadIdx.x / 32) * 16; t < te; t += 8 * 16) {
            int p[2];
            const bf16* x[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int j = t + group + h * 8;
                p[h] = j < te ? lst[j] : -1;
                x[h] = input<mode>(X, max(0, p[h]), kl, W.K);
            }
            Acc d = {};
            for (int k = 0; k < W.K; k += 16) {
                int c = k + quad * 2;
                const uint32_t* b = sw + group * pitch + k / 2 + quad;
                mma(d, pair_at(x[0],c,W.K), pair_at(x[1],c,W.K), pair_at(x[0],c+8,W.K),
                    pair_at(x[1],c+8,W.K), b[0], b[4]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = r0 + quad * 2 + i % 2, h = i / 2;
                if (p[h] < 0 || r >= rows) continue;
                save<mode>(Y, rows, p[h], r, d.v[i], W, e * rows, x[h]);
            }
        }
        __syncthreads();
    }
}

// One CTA per 32 rows. Broadcast four escapes per row at a time to all T.
// Rows with no entries never touch Y.
static __global__ void escapes(PW W, const bf16* X, int ldx, int T, float* Y, int ldy) { pdl_enter();
    __shared__ uint32_t entry[4][32];
    __shared__ int length[32], longest;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, r = blockIdx.x * 32 + lane;
    int begin = 0, len = 0;
    if (!warp) {
        if (r < W.rows) { begin = W.rp[r]; len = W.rp[r+1] - begin; }
        length[lane] = len;
        int m = len;
        for (int d = 16; d; d >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, d));
        if (!lane) longest = m;
    }
    __syncthreads();
    for (int j = 0; j < longest; j += 4) {
        if (!warp) for (int i = 0; i < 4 && j+i < len; ++i) entry[i][lane] = W.es[begin+j+i];
        __syncthreads();
        int n = min(4, length[lane] - j);
        if (n > 0) for (int t = warp; t < T; t += blockDim.x / 32) {
            float& out = Y[size_t(t) * ldy + r];
            float v = out;
            for (int i = 0; i < n; ++i) {
                uint32_t e = entry[i][lane];
                v = fmaf(x12_escape_value(e), b2f(X[size_t(t)*ldx + (e >> 16)]), v);
            }
            out = v;
        }
        __syncthreads();
    }
}

// Each panel is 32 bf16 elements wide. A vector is one 16-byte ldmatrix
// row. For eight consecutive rows at one logical column, the swizzle maps
// the eight vectors to disjoint groups of four shared-memory banks.
__device__ __forceinline__ int panel_offset(int row, int vec) {
    return 4 * row + (vec ^ ((row >> 1) & 3));
}

struct Packed8 {
    uint2 signs;
    unsigned nibbles;
};

__device__ __forceinline__ uint4 unpack_vector(Packed8 p, unsigned base) {
    unsigned pairs[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unsigned src = i < 2 ? p.signs.x : p.signs.y;
        unsigned sm = __byte_perm(src, 0u, (i & 1) ? 0x4342 : 0x4140);
        unsigned n = p.nibbles >> (8 * i);
        unsigned codes = (n & 15u) | ((n & 240u) << 12);
        unsigned exp = codes + base * 0x00010001u;
        unsigned bits = (sm & 0x007f007fu) | ((sm & 0x00800080u) << 8) | (exp << 7);
        // Adding one to nibble 15 sets bit 4 in that halfword only.
        unsigned escape = ((codes + 0x00010001u) >> 4) & 0x00010001u;
        pairs[i] = bits & ~(escape * 0xffffu);
    }
    return make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}

template<int M, int NT, bool full>
__device__ __forceinline__ void stage_x(uint4* shared, const bf16* X, int ld,
                                        int t0, int T, int k0, int K) {
#pragma unroll
    for (int j = threadIdx.x; j < M * 4; j += NT) {
        int row = j / 4, vec = j % 4, k = k0 + vec * 8;
        uint4* dst = shared + panel_offset(row, vec);
        if (!full && (t0 + row >= T || k >= K)) {
            *dst = make_uint4(0, 0, 0, 0);
            continue;
        }
        const bf16* src = X + size_t(t0 + row) * ld + k;
        if (full || (reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
            unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(addr), "l"(src) : "memory");
        } else {
            // PW guarantees K % 8 == 0. Even the last valid vector is full.
            *dst = make_uint4(pair_at(src, 0, 8), pair_at(src, 2, 8),
                              pair_at(src, 4, 8), pair_at(src, 6, 8));
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<int N, int NT, bool full>
__device__ __forceinline__ void fetch_weights(PW W, int r0, int k0,
                                               Packed8 (&p)[N * 4 / NT]) {
    static_assert(N * 4 % NT == 0);
#pragma unroll
    for (int i = 0; i < N * 4 / NT; ++i) {
        int j = i * NT + threadIdx.x, row = r0 + j / 4, k = k0 + (j % 4) * 8;
        p[i] = {make_uint2(0, 0), 0xffffffffu};
        if (full || (row < W.rows && k < W.K)) {
            size_t pos = size_t(row) * W.K + k;
            p[i].signs = *reinterpret_cast<const uint2*>(W.sm + pos);
            p[i].nibbles = *reinterpret_cast<const unsigned*>(W.nb + pos / 2);
        }
    }
}

template<int N, int NT>
__device__ __forceinline__ void stage_weights(uint4* shared, unsigned base,
                                               const Packed8 (&p)[N * 4 / NT]) {
#pragma unroll
    for (int i = 0; i < N * 4 / NT; ++i) {
        int j = i * NT + threadIdx.x;
        shared[panel_offset(j / 4, j % 4)] = unpack_vector(p[i], base);
    }
}

__device__ __forceinline__ uint4 matrix4(const uint4* shared, int row, int vec) {
    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(shared + panel_offset(row, vec)));
    uint4 f;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(f.x), "=r"(f.y), "=r"(f.z), "=r"(f.w) : "r"(addr) : "memory");
    return f;
}

template<int WM, int WN>
__device__ __forceinline__ void compute_panel(const uint4* a, const uint4* b,
        int wt, int wr, Acc (&acc)[WM / 16][WN / 8]) {
    int lane = threadIdx.x % 32;
#pragma unroll
    for (int kvec = 0; kvec < 4; kvec += 2) {
        uint4 bf[WN / 16];
#pragma unroll
        for (int n = 0; n < WN / 16; ++n) {
            // The four 8x8 matrices are (n0,k0), (n0,k8), (n8,k0), (n8,k8).
            // W is stored as [output row][K], already column-major for B.
            bf[n] = matrix4(b, wr + 16*n + (lane & 7) + (lane / 16)*8,
                            kvec + ((lane / 8) & 1));
        }
#pragma unroll
        for (int m = 0; m < WM / 16; ++m) {
            uint4 af = matrix4(a, wt + m*16 + (lane & 15), kvec + lane / 16);
#pragma unroll
            for (int n = 0; n < WN / 16; ++n) {
                mma(acc[m][2*n], af.x, af.y, af.z, af.w, bf[n].x, bf[n].y);
                mma(acc[m][2*n+1], af.x, af.y, af.z, af.w, bf[n].z, bf[n].w);
            }
        }
    }
}

template<int M, int N, int WM, int WN, bool full>
__device__ __forceinline__ void panel_body(PW W, const bf16* X, int ldx, int T, float* out,
                                           int ld, int r0, int t0, uint4 (*a)[M * 4], uint4 (*b)[N * 4]) {
    constexpr int NT = 32 * (M / WM) * (N / WN);
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int wt = warp / (N / WN) * WM, wr = warp % (N / WN) * WN;
    int panels = (W.K + 31) / 32;
    int k0 = (int(blockIdx.z) * panels / int(gridDim.z)) * 32;
    int end = ((int(blockIdx.z) + 1) * panels / int(gridDim.z)) * 32;
    Acc acc[WM / 16][WN / 8] = {};
    // The HC injection tile has only 64 packed vectors for 256 threads.
    constexpr int NW = N*4 < NT ? N*4 : NT;
    const bool loader = NW == NT || threadIdx.x < NW;
    Packed8 next[N * 4 / NW];
    int stage = 0;
    const bool dec = W.dec != nullptr;  // pre-decoded weights: staged like the inputs (same bf16 values)
    stage_x<M,NT,full>(a[0], X, ldx, t0, T, k0, W.K);
    if (dec) stage_x<N,NT,full>(b[0], W.dec, W.K, r0, W.rows, k0, W.K);
    else if (loader) { fetch_weights<N,NW,full>(W, r0, k0, next); stage_weights<N,NW>(b[0], W.base, next); }
    for (;;) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        k0 += 32;
        if (k0 < end) {
            stage_x<M,NT,full>(a[stage ^ 1], X, ldx, t0, T, k0, W.K);
            if (dec) stage_x<N,NT,full>(b[stage ^ 1], W.dec, W.K, r0, W.rows, k0, W.K);
            else if (loader) fetch_weights<N,NW,full>(W, r0, k0, next);
        }
        compute_panel<WM,WN>(a[stage], b[stage], wt, wr, acc);
        if (k0 == end) break;
        stage ^= 1;
        if (!dec && loader) stage_weights<N,NW>(b[stage], W.base, next);
    }
    out += size_t(blockIdx.z) * T * ld;
#pragma unroll
    for (int m = 0; m < WM / 16; ++m)
#pragma unroll
        for (int n = 0; n < WN / 8; ++n)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int t = t0 + wt + 16*m + lane/4 + 8*h;
                int r = r0 + wr + 8*n + 2*(lane%4);
                if (full || (t < T && r < W.rows)) {
                    float* dst = out + size_t(t)*ld + r;
                    if (full || (r + 1 < W.rows && (reinterpret_cast<uintptr_t>(dst) & 7) == 0))
                        *reinterpret_cast<float2*>(dst) = make_float2(acc[m][n].v[2*h], acc[m][n].v[2*h+1]);
                    else {
                        dst[0] = acc[m][n].v[2*h];
                        if (r + 1 < W.rows) dst[1] = acc[m][n].v[2*h+1];
                    }
                }
            }
}

template<int M, int N, int WM, int WN>
static __global__ void panel_gemm(PW W, const bf16* X, int ldx, int T, float* out, int ld) { pdl_enter();
    __shared__ uint4 a[2][M * 4], b[2][N * 4];
    // Consecutive CTAs consume the same weight rows at different token tiles.
    // The full lm_head is much larger than L2. Its active row panel can fit.
    unsigned tile = blockIdx.x + blockIdx.y * gridDim.x;
    int r0 = (tile / gridDim.y) * N, t0 = (tile % gridDim.y) * M;
    bool interior = W.rows - r0 >= N && T - t0 >= M;
    bool aligned = W.K%32 == 0 && ldx%8 == 0 && ld%2 == 0 &&
                   (reinterpret_cast<uintptr_t>(X) & 15) == 0 &&
                   (reinterpret_cast<uintptr_t>(out) & 7) == 0;
    if (interior && aligned)
        panel_body<M,N,WM,WN,true>(W,X,ldx,T,out,ld,r0,t0,a,b);
    else
        panel_body<M,N,WM,WN,false>(W,X,ldx,T,out,ld,r0,t0,a,b);
}

// QE_DENSE_EPI (one-slice dense GEMMs above 8 rows): panel_body with the finish in its epilogue. Each output element:
// the same mma chain, then the row's escapes in order (fmaf, as finish_dense / finish_f2b), then fp32 (EPI 1) or one
// bf16 rounding (EPI 2) store. Same bits, without the [T][rows] fp32 round trip.
// 1 = where densebench 17/12 measured a gain (>= 4096 rows, or k 256 above 512 rows), 2 = every eligible GEMM.
// Compatible multi-slot prompts. Only dispatch and split K use logical rows.
// tail_plan (kernels.cuh, 0: the rows of the launch). A launch of 8 rows or fewer planned on more than 64 takes the kernels of its plan (QE_PASS_SHORT).
// QE_MTP_KV: K split of the next launch, that of the whole matrix its rows come from. 0: its own.
static thread_local int plan_slices = 0;
static inline int split_of(int nx, int ny, int K) {
    const int tiles = int(std::min<int64_t>(192, int64_t(nx)*ny));
    return tiles >= 96 ? 1 : std::min({(192+tiles-1)/tiles, 16, std::max(1,K/256)});
}
// The split that x12_gemm gives a matrix of that many rows for T token rows (T <= 1024, no tail_plan). 0: T <= 8, nothing is split.
static inline int dense_split(int rows, int K, int T) {
    if (T <= 8) return 0;
    const int M = T > 64 ? 128 : rows <= 2048 ? 32 : 64;
    const int N = T <= 64 ? M : rows <= 1024 ? 32 : rows <= 2048 || K <= 256 ? 64 : 128;
    return split_of((rows-1)/N + 1, (T-1)/M + 1, K);
}
static inline int plan_rows(int T) { return tail_plan ? tail_plan : T; }
static int g_dense_epi = getenv("QE_DENSE_EPI") ? atoi(getenv("QE_DENSE_EPI")) : 1;
static inline bool dense_epi(const PW& W, int T) {
    if (tail_plan) T = tail_plan;
    return g_dense_epi >= 2 || (g_dense_epi == 1 && (W.rows >= 4096 || (W.K <= 256 && T >= 512)));
}
template<int M, int N, int WM, int WN, int EPI>
static __global__ void panel_gemm_e(PW W, const bf16* X, int ldx, int T, void* outv, int ld) { pdl_enter();
    if constexpr (EPI == 3) { // FP32, one owned half per z, never split K.
        size_t row = size_t(blockIdx.z)*2*T;
        X += row*ldx; outv = static_cast<float*>(outv) + row*ld;
    }
    __shared__ uint4 a[2][M * 4], b[2][N * 4];
    unsigned tile = blockIdx.x + blockIdx.y * gridDim.x;
    int r0 = (tile / gridDim.y) * N, t0 = (tile % gridDim.y) * M;
    bool interior = W.rows - r0 >= N && T - t0 >= M;
    bool aligned = W.K%32 == 0 && ldx%8 == 0 && (reinterpret_cast<uintptr_t>(X) & 15) == 0;
    constexpr int NT = 32 * (M / WM) * (N / WN);
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int wt = warp / (N / WN) * WM, wr = warp % (N / WN) * WN;
    Acc acc[WM / 16][WN / 8] = {};
    auto body = [&](auto fullc) {
        constexpr bool full = decltype(fullc)::value;
        int k0 = 0; const int end = W.K;
        Packed8 next[N * 4 / NT];
        int stage = 0;
        const bool dec = W.dec != nullptr;
        stage_x<M,NT,full>(a[0], X, ldx, t0, T, k0, W.K);
        if (dec) stage_x<N,NT,full>(b[0], W.dec, W.K, r0, W.rows, k0, W.K);
        else { fetch_weights<N,NT,full>(W, r0, k0, next); stage_weights<N,NT>(b[0], W.base, next); }
        for (;;) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            k0 += 32;
            if (k0 < end) {
                stage_x<M,NT,full>(a[stage ^ 1], X, ldx, t0, T, k0, W.K);
                if (dec) stage_x<N,NT,full>(b[stage ^ 1], W.dec, W.K, r0, W.rows, k0, W.K);
                else fetch_weights<N,NT,full>(W, r0, k0, next);
            }
            compute_panel<WM,WN>(a[stage], b[stage], wt, wr, acc);
            if (k0 >= end) break;
            stage ^= 1;
            if (!dec) stage_weights<N,NT>(b[stage], W.base, next);
        }
    };
    if (interior && aligned) body(std::true_type{}); else body(std::false_type{});
#pragma unroll
    for (int m = 0; m < WM / 16; ++m)
#pragma unroll
        for (int n = 0; n < WN / 8; ++n)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int r = r0 + wr + 8*n + 2*(lane%4) + c;
                if (r >= W.rows) continue;
                const int begin = W.rp[r], end = W.rp[size_t(r)+1];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int t = t0 + wt + 16*m + lane/4 + 8*h;
                    if (t >= T) continue;
                    float v = acc[m][n].v[2*h + c];
                    for (int j = begin; j < end; ++j) {
                        const unsigned e = W.es[j];
                        v = fmaf(x12_escape_value(e), b2f(X[size_t(t)*ldx + (e >> 16)]), v);
                    }
                    if constexpr (EPI == 2) reinterpret_cast<bf16*>(outv)[size_t(t)*ld + r] = __float2bfloat16_rn(v);
                    else reinterpret_cast<float*>(outv)[size_t(t)*ld + r] = v;
                }
            }
}

// QE_PF_EPI=1 (default 0): the end of the prompt GEMM tiles written rows first. Today every output of a lane walks its
// row's escapes alone: index, escape, input, one after the other, in fully unrolled code. Here a row's index and escapes
// are read once for the Q tokens of the lane and their Q inputs are loaded together. Each output keeps its own chain:
// the mma sum, then the row's escapes in ascending order (one fmaf each), then one store. Same bits. 2: compared.
// Template values above 1 exist for the benches only: 2 no epilogue (wrong output, gives the ceiling), 3 today's epilogue
// with the expert of every task already known.
static int g_pf_epi = [] {
    const char* p = getenv("QE_PF_EPI");
    if (!p || !*p) return 0;
    if (*p >= '0' && *p <= '2' && !p[1]) return *p - '0';
    fprintf(stderr, "QE_PF_EPI must be 0, 1 or 2\n"); exit(2);
}();
struct EpiRuns { unsigned long long n[4] = {}, checked = 0; };  // launches: dense fp32, dense bf16, expert tiles, expert remainders
static EpiRuns g_epi_run;
static bool g_epi_ref = false;  // inside a check: the launch wanted is today's
static bool epi_on() { return g_pf_epi && !g_epi_ref; }
static void epi_report(int rank) {
    static unsigned long long next = 1;
    const auto& r = g_epi_run;
    const unsigned long long all = r.n[0] + r.n[1] + r.n[2] + r.n[3];
    if (all < next) return;
    while (next <= all) next *= 2;
    fprintf(stderr, "rank %d PF_EPI dense=%llu dense_bf16=%llu experts=%llu rest=%llu checked=%llu\n", rank, r.n[0], r.n[1], r.n[2], r.n[3], r.checked);
}
// First row r0 + n rows of 8, columns of this lane; acc(q, c): sum of token q for row bit c; next(): the following 8 rows.
template<int Q, int NS, class Row, class Acc_, class Next, class Load, class Store>
__device__ __forceinline__ void epi_rows(const PW& W, Row row, Acc_ acc, Next next, Load load, Store store) {
#pragma unroll 1
    for (int n = 0; n < NS; ++n) {
#pragma unroll 1
        for (int c = 0; c < 2; ++c) {
            const int r = row(n, c);
            if (r < 0) continue;
            float v[Q];
#pragma unroll
            for (int q = 0; q < Q; ++q) v[q] = acc(q, c);
            const int end = W.rp[size_t(r)+1];
#pragma unroll 1
            for (int j = W.rp[r]; j < end; ++j) {
                const unsigned e = W.es[j];
                const float w = x12_escape_value(e);
                float x[Q];
#pragma unroll
                for (int q = 0; q < Q; ++q) x[q] = load(q, e >> 16);
#pragma unroll
                for (int q = 0; q < Q; ++q) v[q] = fmaf(w, x[q], v[q]);
            }
            store(n, c, v);
        }
        next();
    }
}
template<int S, int NS, class A>
__device__ __forceinline__ unsigned epi_sink(const A (&acc)[S][NS]) {  // keeps the sums alive in the ceiling arm
    unsigned h = 0;
#pragma unroll
    for (int m = 0; m < S; ++m)
#pragma unroll
        for (int n = 0; n < NS; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) h ^= __float_as_uint(acc[m][n].v[i]);
    return h;
}
// panel_gemm_e with epi_rows. Without the bound the compiler takes 130 registers and a second CTA no longer fits.
template<int M, int N, int WM, int WN, int EPI, int Epi = 1>
static __global__ void __launch_bounds__(256,2) panel_gemm_c(PW W, const bf16* X, int ldx, int T, void* outv, int ld) { pdl_enter();
    if constexpr (Epi == 4) { // BF16, same block stride for inputs and gate outputs.
        size_t row = size_t(blockIdx.z)*2*T;
        X += row*ldx; outv = static_cast<bf16*>(outv) + row*ld;
    }
    __shared__ uint4 a[2][M * 4], b[2][N * 4];
    unsigned tile = blockIdx.x + blockIdx.y * gridDim.x;
    int r0 = (tile / gridDim.y) * N, t0 = (tile % gridDim.y) * M;
    bool interior = W.rows - r0 >= N && T - t0 >= M;
    bool aligned = W.K%32 == 0 && ldx%8 == 0 && (reinterpret_cast<uintptr_t>(X) & 15) == 0;
    constexpr int NT = 32 * (M / WM) * (N / WN);
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int wt = warp / (N / WN) * WM, wr = warp % (N / WN) * WN;
    Acc acc[WM / 16][WN / 8] = {};
    auto body = [&](auto fullc) {
        constexpr bool full = decltype(fullc)::value;
        int k0 = 0; const int end = W.K;
        Packed8 next[N * 4 / NT];
        int stage = 0;
        const bool dec = W.dec != nullptr;
        stage_x<M,NT,full>(a[0], X, ldx, t0, T, k0, W.K);
        if (dec) stage_x<N,NT,full>(b[0], W.dec, W.K, r0, W.rows, k0, W.K);
        else { fetch_weights<N,NT,full>(W, r0, k0, next); stage_weights<N,NT>(b[0], W.base, next); }
        for (;;) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            k0 += 32;
            if (k0 < end) {
                stage_x<M,NT,full>(a[stage ^ 1], X, ldx, t0, T, k0, W.K);
                if (dec) stage_x<N,NT,full>(b[stage ^ 1], W.dec, W.K, r0, W.rows, k0, W.K);
                else fetch_weights<N,NT,full>(W, r0, k0, next);
            }
            compute_panel<WM,WN>(a[stage], b[stage], wt, wr, acc);
            if (k0 >= end) break;
            stage ^= 1;
            if (!dec) stage_weights<N,NT>(b[stage], W.base, next);
        }
    };
    if (interior && aligned) body(std::true_type{}); else body(std::false_type{});
    constexpr int MS = WM / 16, NS = WN / 8, Q = 2 * MS;
    if constexpr (Epi == 2) {
        if (epi_sink(acc) == 0x7fc0dead) *reinterpret_cast<unsigned*>(outv) = 0;
    } else epi_rows<Q,NS>(W,
        [&](int n, int c) { const int r = r0 + wr + 8*n + 2*(lane%4) + c; return r < W.rows ? r : -1; },
        [&](int q, int c) { return c ? acc[q/2][0].v[2*(q%2)+1] : acc[q/2][0].v[2*(q%2)]; },
        [&] {
#pragma unroll
            for (int m = 0; m < MS; ++m)
#pragma unroll
                for (int n = 0; n + 1 < NS; ++n) acc[m][n] = acc[m][n+1];
        },
        [&](int q, int k) { const int t = t0 + wt + 8*q + lane/4; return t < T ? b2f(X[size_t(t)*ldx + k]) : 0.f; },
        [&](int n, int c, const float* v) {
            const int r = r0 + wr + 8*n + 2*(lane%4) + c;
#pragma unroll
            for (int q = 0; q < Q; ++q) {
                const int t = t0 + wt + 8*q + lane/4;
                if (t >= T) continue;
                if constexpr (EPI == 2) reinterpret_cast<bf16*>(outv)[size_t(t)*ld + r] = __float2bfloat16_rn(v[q]);
                else reinterpret_cast<float*>(outv)[size_t(t)*ld + r] = v[q];
            }
        });
}
template<class Out>
static __global__ void k_epi_words(Out* got, int ld, const Out* ref, int rows, unsigned long long* bad) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < rows; i += blockDim.x) {
        const auto a = reinterpret_cast<const unsigned char*>(got + size_t(t)*ld + i), b = reinterpret_cast<const unsigned char*>(ref + size_t(t)*rows + i);
        bool same = true;
#pragma unroll
        for (int k = 0; k < int(sizeof(Out)); ++k) {
            if (!bad) const_cast<unsigned char*>(a)[k] = ~b[k];  // a missing store must be seen
            same &= a[k] == b[k];
        }
        if (bad && !same) atomicMin(bad, (unsigned long long)t*rows + i);
    }
}
// Y [T][ld]: today's launch into a second buffer, then the compact one, compared word by word.
template<class Out, class Run> inline void epi_checked(cudaStream_t s, Out* Y, int ld, int T, int rows, Run run) {
    Out* ref; unsigned long long *bad, first;
    check(cudaMallocAsync((void**)&ref, size_t(T)*rows*sizeof(Out), s));
    check(cudaMallocAsync((void**)&bad, sizeof(*bad), s));
    check(cudaMemsetAsync(bad, 0xff, sizeof(*bad), s));
    run(ref, rows, false);
    k_epi_words<<<T,256,0,s>>>(Y, ld, ref, rows, (unsigned long long*)nullptr);
    run(Y, ld, true);
    k_epi_words<<<T,256,0,s>>>(Y, ld, ref, rows, bad);
    check(cudaGetLastError());
    check(cudaMemcpyAsync(&first, bad, sizeof(first), cudaMemcpyDeviceToHost, s));
    check(cudaFreeAsync(bad, s)); check(cudaFreeAsync(ref, s));
    check(cudaStreamSynchronize(s));
    if (first != ~0ull) { fprintf(stderr, "QE_PF_EPI dense mismatch at row %llu, column %llu\n", first / rows, first % rows); fflush(stderr); abort(); }
    ++g_epi_run.checked;
}
#include "pf_block.cuh"

// The compact kernel exists for the tiles that take the fused epilogue by default (128 tokens, 64 or 128 rows).
template<int M, int N, int WM, int WN, int EPI, class Out>
inline bool launch_epi(const PW& W, const bf16* X, int ldx, int T, Out* Y, int ld, dim3 grid, int threads_, cudaStream_t s) {
    if constexpr (M == 128 && N >= 64) {
        if (!epi_on() || (EPI == 1 && W.K == 256 && W.rows == 2048)) return false;  // the shared expert's down projection loses 2 to 15 %
        auto run = [&](Out* out, int stride, bool compact) {
            if (compact) panel_gemm_c<M,N,WM,WN,EPI><<<grid,threads_,0,s>>>(W, X, ldx, T, out, stride);
            else panel_gemm_e<M,N,WM,WN,EPI><<<grid,threads_,0,s>>>(W, X, ldx, T, out, stride);
            check(cudaGetLastError());
        };
        if constexpr (EPI == 2 && N == 128 && WM == 64 && WN == 32) {
            if (g_pf_store && T >= M && W.rows >= N && !W.dec && ldx == W.K && !(ld & 7) &&
                !(W.K & 31) && !((uintptr_t(X) | uintptr_t(Y)) & 15) && store_inputs.count(W.sm)) {
                auto packets = [&](Out* out, int stride, bool candidate) {
                    if (!candidate) return run(out, stride, true);
                    auto k = packet_kernel();
                    k<<<grid,threads_,0,s>>>(W, X, T, out, stride);
                    check(cudaGetLastError());
                    store_run.work += (T/M)*(W.rows/N);
                };
                if (g_pf_store == 2) block_check(store_run, s, Y, ld, T, W.rows, nullptr, nullptr, packets);
                else packets(Y, ld, true);
                ++g_epi_run.n[1];
                return true;
            }
        }
        if (g_pf_epi == 2) epi_checked(s, Y, ld, T, W.rows, run);
        else run(Y, ld, true);
        ++g_epi_run.n[EPI - 1];
        return true;
    } else return false;
}

// Each lane owns one row and four tokens. Reuse an escape across those
// tokens and keep each sum in a register until all corrections are applied.
template<bool split>
static __global__ void finish_dense(PW W, const bf16* X, int ldx, int T,
                                    const float* parts, int slices, float* Y, int ldy) { pdl_enter();
    int r = blockIdx.x * 32 + threadIdx.x % 32;
    int t0 = blockIdx.y * 32 + threadIdx.x / 32;
    if (r >= W.rows || t0 >= T) return;
    int begin = W.rp[r], end = W.rp[size_t(r)+1];
    if (!split && begin == end) return;
    float v[4] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int t = t0 + 8*i;
        if (t >= T) continue;
        if constexpr (split) {
            const float* p = parts + size_t(t)*W.rows + r;
            v[i] = p[0];
            for (int z = 1; z < slices; ++z)
                v[i] += p[size_t(z)*T*W.rows];
        } else v[i] = Y[size_t(t)*ldy + r];
    }
    for (int j = begin; j < end; ++j) {
        unsigned e = W.es[j];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int t = t0 + 8*i;
            if (t < T) v[i] = fmaf(x12_escape_value(e), b2f(X[size_t(t)*ldx + (e >> 16)]), v[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (t0 + 8*i < T) Y[size_t(t0 + 8*i)*ldy + r] = v[i];
}

// QE_V15_DUMP only: sees the products of v15, after they are launched. Null otherwise.
static void (*tap_dense)(const PW&, const bf16* x, int ldx, const void* y, int ldy, int T, int elem, cudaStream_t) = nullptr;
static void (*tap_experts)(const PW&, const bf16* X, const void* Y, int rows, int kl, bool down, const int* start, const int* list, int elem, int T) = nullptr;
#include "pf_heavy.cuh"

template<int M, int N, int WM, int WN>
inline void launch_dense(PW W, const bf16* X, int ldx, int T, float* Y, int ldy, cudaStream_t s, int plan_T = 0, bool ref = false) {
    constexpr int NT = 32 * (M / WM) * (N / WN);
    int nx = (W.rows - 1)/N + 1, ny = (T - 1)/M + 1;
    // Only the K partition uses the replicated row count. Grid y and part strides use the physical rows.
    if (!plan_T) plan_T = tail_plan;
    const int plan_y = plan_T ? (plan_T - 1)/M + 1 : ny;
    int tiles = int(std::min<int64_t>(192, int64_t(nx)*plan_y));
    int slices = tiles >= 96 ? 1 : std::min({(192+tiles-1)/tiles, 16, std::max(1,W.K/256)});
    if (plan_slices) slices = plan_slices;
    dim3 grid(nx, ny, slices), finish((W.rows-1)/32+1, (T+31)/32);
    float* parts = nullptr;
    // Outside graph capture (prompt chunks) the split-K partials go to a buffer kept per stream instead of a
    // stream-ordered malloc/free per call (same contents, same kernels).
    bool keep = false;
    if (slices > 1) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        check(cudaStreamIsCapturing(s, &cs));
        const size_t need = size_t(slices)*T*W.rows*sizeof(float);
        if (cs == cudaStreamCaptureStatusNone) {
            static thread_local std::map<uintptr_t, std::pair<float*, size_t>> keepbuf;
            auto& kb = keepbuf[reinterpret_cast<uintptr_t>(s)];
            if (kb.second < need) {
                if (kb.first) check(cudaFreeAsync(kb.first, s));
                check(cudaMallocAsync(reinterpret_cast<void**>(&kb.first), need, s));
                kb.second = need;
            }
            parts = kb.first; keep = true;
        } else
            check(cudaMallocAsync(reinterpret_cast<void**>(&parts), need, s));
    }
    if (int n = ref ? 0 : heavy_count(W)) {
        heavy_dense<M,N,WM,WN>(W,X,ldx,T,Y,ldy,s,grid,n,parts,!parts && (T > 8 || plan_T > 64) && dense_epi(W,T),
            [&](float* y, int ld) { launch_dense<M,N,WM,WN>(W,X,ldx,T,y,ld,s,plan_T,true); });
        if (parts && !keep) check(cudaFreeAsync(parts, s));
        return;
    }
    if (!parts && (T > 8 || plan_T > 64) && dense_epi(W, T)) {
        if (launch_epi<M,N,WM,WN,1>(W, X, ldx, T, Y, ldy, grid, NT, s)) return;
        panel_gemm_e<M,N,WM,WN,1><<<grid,NT,0,s>>>(W, X, ldx, T, Y, ldy);
        check(cudaGetLastError());
        return;
    }
    try {
        panel_gemm<M,N,WM,WN><<<grid,NT,0,s>>>(W, X, ldx, T, parts ? parts : Y, parts ? W.rows : ldy);
        check(cudaGetLastError());
        if (parts) finish_dense<true><<<finish,256,0,s>>>(W,X,ldx,T,parts,slices,Y,ldy);
        else finish_dense<false><<<finish,256,0,s>>>(W,X,ldx,T,nullptr,1,Y,ldy);
        check(cudaGetLastError());
    } catch (...) {
        if (parts && !keep) cudaFreeAsync(parts, s);
        throw;
    }
    if (parts && !keep) check(cudaFreeAsync(parts, s));
}
// bf16 output: the escapes of each row added in order (as finish_dense<false>), then one rounding to bf16 (as
// k_f2b_rows of engine.cu), in one pass over the fp32 panel output Y [T][W.rows] instead of two.
static __global__ void finish_f2b(PW W, const bf16* X, int ldx, int T, const float* Y, bf16* Z, int ldz) { pdl_enter();
    int r = blockIdx.x * 32 + threadIdx.x % 32;
    int t0 = blockIdx.y * 32 + threadIdx.x / 32;
    if (r >= W.rows || t0 >= T) return;
    int begin = W.rp[r], end = W.rp[size_t(r)+1];
    float v[4] = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int t = t0 + 8*i;
        if (t < T) v[i] = Y[size_t(t)*W.rows + r];
    }
    for (int j = begin; j < end; ++j) {
        unsigned e = W.es[j];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int t = t0 + 8*i;
            if (t < T) v[i] = fmaf(x12_escape_value(e), b2f(X[size_t(t)*ldx + (e >> 16)]), v[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (t0 + 8*i < T) Z[size_t(t0 + 8*i)*ldz + r] = __float2bfloat16_rn(v[i]);
}
// launch_dense into the fp32 buffer Y (ld W.rows) then finish_f2b into Z; false (nothing launched) when
// launch_dense would split K over slices
template<int M, int N, int WM, int WN>
inline bool launch_dense_bf16(PW W, const bf16* X, int ldx, int T, float* Y, bf16* Z, int ldz, cudaStream_t s, bool ref = false) {
    constexpr int NT = 32 * (M / WM) * (N / WN);
    int nx = (W.rows - 1)/N + 1, ny = (T - 1)/M + 1;
    const int plan_y = tail_plan ? (tail_plan - 1)/M + 1 : ny;
    int tiles = int(std::min<int64_t>(192, int64_t(nx)*plan_y));
    int slices = tiles >= 96 ? 1 : std::min({(192+tiles-1)/tiles, 16, std::max(1,W.K/256)});
    if (plan_slices) slices = plan_slices;
    if (slices > 1) return false;
    dim3 grid(nx, ny, 1), finish((W.rows-1)/32+1, (T+31)/32);
    if (int n = ref ? 0 : heavy_count(W)) {
        heavy_dense<M,N,WM,WN>(W,X,ldx,T,Z,ldz,s,grid,n,Y,dense_epi(W,T),
            [&](bf16* z, int ld) { launch_dense_bf16<M,N,WM,WN>(W,X,ldx,T,Y,z,ld,s,true); });
        return true;
    }
    if (dense_epi(W, T)) {
        if (launch_epi<M,N,WM,WN,2>(W, X, ldx, T, Z, ldz, grid, NT, s)) return true;
        panel_gemm_e<M,N,WM,WN,2><<<grid,NT,0,s>>>(W, X, ldx, T, Z, ldz);
        check(cudaGetLastError());
        return true;
    }
    panel_gemm<M,N,WM,WN><<<grid,NT,0,s>>>(W, X, ldx, T, Y, W.rows);
    check(cudaGetLastError());
    finish_f2b<<<finish,256,0,s>>>(W,X,ldx,T,Y,Z,ldz);
    check(cudaGetLastError());
    return true;
}
} // namespace x12

// x12_gemm's choice of kernel for T > 8 rows, bf16 output through finish_f2b. false: not handled (the caller runs
// x12_gemm into Y and rounds Y itself).
inline bool x12_gemm_bf16(const PW& W, const bf16* X, int ldx, int T, float* Y, bf16* Z, int ldz, cudaStream_t s) {
    using namespace x12;
    if ((T <= 8 && tail_plan <= 64) || T > 1024 || !W.rows || W.K > 65535 || W.K % 8 != 0 || ldx < W.K || ldz < W.rows) return false;
    if (W.dec && tap_dense) {
        const auto tap = tap_dense; tap_dense = nullptr;
        const bool done = x12_gemm_bf16(W, X, ldx, T, Y, Z, ldz, s); tap_dense = tap;
        if (done) tap(W, X, ldx, Z, ldz, T, 2, s);
        return done;
    }
    if (plan_rows(T) <= 64 && W.rows <= 2048) return launch_dense_bf16<32,32,16,16>(W,X,ldx,T,Y,Z,ldz,s);
    else if (plan_rows(T) <= 64) return launch_dense_bf16<64,64,32,32>(W,X,ldx,T,Y,Z,ldz,s);
    else if (W.rows <= 1024) return launch_dense_bf16<128,32,32,32>(W,X,ldx,T,Y,Z,ldz,s);
    else if (W.rows <= 2048 || W.K <= 256) return launch_dense_bf16<128,64,64,32>(W,X,ldx,T,Y,Z,ldz,s);
    else return launch_dense_bf16<128,128,64,32>(W,X,ldx,T,Y,Z,ldz,s);
}

inline void x12_gemm(const PW& W, const bf16* X, int ldx, int T, float* Y, int ldy, cudaStream_t s) {
    using namespace x12;
    require(T >= 0 && T <= 1024 && W.rows >= 0 && W.K > 0 && W.K <= 65535 &&
            W.K % 8 == 0 && ldx >= W.K && ldy >= W.rows, "x12_gemm: invalid shape or stride");
    if (!T || !W.rows) return;
    if (T <= 8 && tail_plan <= 64) {
        if (int n = heavy_count(W)) {
            return heavy_dense<0,0,0,0>(W,X,ldx,T,Y,ldy,s,dim3(1),n,nullptr,false,
                [&](float* y, int ld) {
                    tiled<dense,1><<<(W.rows-1)/16+1,threads,0,s>>>(W,X,ldx,y,ld,T,W.rows,1,nullptr,nullptr);
                    escapes<<<(W.rows-1)/32+1,threads,0,s>>>(W,X,ldx,T,y,ld);
                    check(cudaGetLastError());
                });
        }
        tiled<dense,1><<<(W.rows-1)/16+1, threads, 0, s>>>(W,X,ldx,Y,ldy,T,W.rows,1,nullptr,nullptr);
        check(cudaGetLastError());
        escapes<<<(W.rows-1)/32+1, threads, 0, s>>>(W,X,ldx,T,Y,ldy);
        check(cudaGetLastError());
    } else if (plan_rows(T) <= 64 && W.rows <= 2048) {
        launch_dense<32,32,16,16>(W,X,ldx,T,Y,ldy,s);
    } else if (plan_rows(T) <= 64) {
        launch_dense<64,64,32,32>(W,X,ldx,T,Y,ldy,s);
    } else if (W.rows <= 1024) {
        launch_dense<128,32,32,32>(W,X,ldx,T,Y,ldy,s);
    } else if (W.rows <= 2048 || W.K <= 256) {
        launch_dense<128,64,64,32>(W,X,ldx,T,Y,ldy,s);
    } else {
        launch_dense<128,128,64,32>(W,X,ldx,T,Y,ldy,s);
    }
    if (W.dec && tap_dense) tap_dense(W, X, ldx, Y, ldy, T, 4, s);
}

struct X12Workspace {
    X12Workspace() = default;
    X12Workspace(const X12Workspace&) = delete;
    X12Workspace& operator=(const X12Workspace&) = delete;

    // Allocate on the consuming stream. The workspace may be reused in stream
    // order, including for different KL and koff. No per-call allocation.
    void init(int maxT, cudaStream_t s = nullptr) {
        x12::require(maxT > 0 && maxT <= x12::max_rows, "X12Workspace: maxT must be 1..32768");
        int device;
        x12::check(cudaGetDevice(&device));
        if (storage) {
            x12::require(device == owner && stream == s && maxT <= capacity,
                         "X12Workspace: release before rebinding or growing");
            return;
        }
        int pairs = maxT * 8, tiles = (pairs + 255) / 256;
        size_t words = 2 * pairs + tiles * x12::experts + 3 * (x12::experts + 1);
        x12::check(cudaMallocAsync(reinterpret_cast<void**>(&storage), words * sizeof(int), s));
        capacity = maxT; owner = device; stream = s;
        list = storage; rank = list + pairs; hist = rank + pairs;
        start = hist + tiles * x12::experts;
        heavy = start + x12::experts + 1;
        off = heavy + x12::experts + 1;
    }

    // Call before destroying the stream to recycle memory immediately.
    void release() {
        if (!storage) return;
        int device;
        x12::check(cudaGetDevice(&device));
        x12::require(device == owner, "X12Workspace: release on owning device");
        x12::check(cudaFreeAsync(storage, stream));
        storage = list = rank = hist = start = heavy = off = nullptr;
        capacity = 0;
    }
    ~X12Workspace() {
        // The stream may have been destroyed by the time a thread exits.
        // cudaFree of an async allocation needs explicit completion first.
        if (!storage) return;
        int prev;
        if (cudaGetDevice(&prev) == cudaSuccess && cudaSetDevice(owner) == cudaSuccess) {
            if (cudaDeviceSynchronize() == cudaSuccess) cudaFree(storage);
            cudaSetDevice(prev);
        }
    }

    void ensure(int T, cudaStream_t s) {
        if (T <= capacity && storage) return;
        x12::require(T <= x12::max_rows, "X12Workspace: too many rows");
        if (storage) release();
        init(T <= 8192 ? 8192 : x12::max_rows, s);
    }

    // XOWN consumes the unmasked histogram, then clears entire remote bins.
    const int* prepared = nullptr;
    int* prepare(const int* ids, const int* masked, int T, cudaStream_t s) {
        ensure(T, s);
        x12::histogram<<<(8*T+255)/256,256,0,s>>>(ids, 8*T, 8, 0, hist, rank);
        x12::check(cudaGetLastError());
        prepared = masked;
        return hist;
    }
    void group(const int* ids, int T, int kl, int koff, cudaStream_t s) {
        int device;
        x12::check(cudaGetDevice(&device));
        x12::require(storage && T <= capacity && s == stream && device == owner,
                     "X12Workspace: wrong capacity, stream or device");
        int pairs = T * kl, tiles = (pairs + 255) / 256;
        if (prepared) {
            x12::require(ids == prepared && kl == 8 && !koff, "XOWN stale histogram");
            prepared = nullptr;
        } else {
            x12::histogram<<<tiles,256,0,s>>>(ids, pairs, kl, koff, hist, rank);
            x12::check(cudaGetLastError());
        }
        x12::prefix<<<1,256,0,s>>>(hist, tiles, start, heavy);
        x12::check(cudaGetLastError());
        x12::scatter<<<tiles,256,0,s>>>(ids, pairs, kl, koff, hist, rank, start, list);
        x12::check(cudaGetLastError());
    }
    // After scatter, rank is dead. For T >= 128 it holds at least 8*128 ints.
    int* tail_offsets() { return rank; }
    int* list = nullptr;
    int* start = nullptr;
    int* heavy = nullptr;
    int* off = nullptr;
private:
    int *storage = nullptr, *hist = nullptr, *rank = nullptr;
    int capacity = 0, owner = -1;
    cudaStream_t stream = nullptr;
};

// Fixed-signature API: independent scratch per host thread, device and stream.
inline X12Workspace& x12_workspace(cudaStream_t s) {
    thread_local std::map<std::pair<int,uintptr_t>, X12Workspace> cache;
    int device;
    x12::check(cudaGetDevice(&device));
    return cache[{device, reinterpret_cast<uintptr_t>(s)}];
}

namespace x12 {
// QE_MOE_FAST=1: prompt-size grouped MoE GEMMs (T >= QE_MOE_FAST_ROWS) through one kernel for every list length.
// A task is one expert x one panel of FBN weight rows x one tile of FBM tokens of its list; tokens' inputs and
// decoded weights are staged in shared memory per FKT-wide k slice. Each output element is still one
// accumulator, zero at start, fed by the same m16n8k16 bf16 mma over k16 steps 0, 16, ..., K-16 in order, then
// its escapes in order (save), as in tiled / long_split: the same bits.
static int g_fast = getenv("QE_MOE_FAST") ? atoi(getenv("QE_MOE_FAST")) : 2;
static int g_fast_rows = getenv("QE_MOE_FAST_ROWS") ? atoi(getenv("QE_MOE_FAST_ROWS")) : 64;
static int g_fast_bm = getenv("QE_MOE_FAST_BM") ? atoi(getenv("QE_MOE_FAST_BM")) : 64;
static int g_fast_kt = getenv("QE_MOE_FAST_KT") ? atoi(getenv("QE_MOE_FAST_KT")) : 128;
// QE_MOE_FAST_ORDER=1: an expert's tasks run its token tiles of one weight panel one after the other (panel-major), so a
// panel read for the first tile is still in L2 for the next ones (same tasks, same arithmetic per element)
static int g_fast_order = getenv("QE_MOE_FAST_ORDER") ? atoi(getenv("QE_MOE_FAST_ORDER")) : 1;
static int g_fast_grid = getenv("QE_MOE_FAST_GRID") ? atoi(getenv("QE_MOE_FAST_GRID")) : 1024;
constexpr int FBM = 32, FBN = 128, FKT = 64, FP = FKT / 2 + 4;
static int g_t128 = !getenv("QE_MOE_T128") || atoi(getenv("QE_MOE_T128")) == 1;  // QE_MOE_T128=0: 128-row tiles off (Codex kernel grouped128, same mma chain per output)
static const int g_pf_res = getenv("QE_PF_RES") ? atoi(getenv("QE_PF_RES")) : 0;
static int g_pf_fold = getenv("QE_PF_FOLD") ? atoi(getenv("QE_PF_FOLD")) : 1;  // default on (dc49/dc50)
static __global__ void fast_tasks(const int* start, int panels, int bm, int* toff,
                                  int mask, int wide, int* full, int* large, bool fold) { pdl_enter();
    __shared__ int sc[experts];
    const int e = threadIdx.x, c = start[e + 1] - start[e];
    const int tail = c & mask;
    if (blockIdx.x == 1) {
        toff = full;
        // Include one masked tile for 65..127, next to this expert's full tiles.
        sc[e] = wide * ((c + (fold ? 63 : 0)) / 128);
    } else if (fold) {
        sc[e] = tail > 0 && tail <= 64 ? panels : 0;
    } else if (large) {
        if (blockIdx.x == 2) toff = large;
        sc[e] = (blockIdx.x == 2 ? tail > 64 : tail > 0 && tail <= 64) ? wide : 0;
    } else sc[e] = panels * ((tail + bm - 1) / bm);
    __syncthreads();
    for (int d = 1; d < experts; d <<= 1) { int v = e >= d ? sc[e - d] : 0; __syncthreads(); sc[e] += v; __syncthreads(); }
    toff[e + 1] = sc[e];
    if (!e) toff[0] = 0;
}
template<Kind mode, class Out>
static __global__ void __launch_bounds__(256) fast_grouped(PW W, const bf16* X, Out* Y, int rows, int kl,
        const int* start, const int* list, const int* toff, int panels, int mask) { pdl_enter();
    __shared__ __align__(16) uint32_t xs[FBM * FP];
    __shared__ __align__(16) uint32_t ws[FBN * FP];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, group = lane / 4, quad = lane % 4;
    const int wm = warp & 1, wn = warp >> 1, tasks = toff[experts];
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
        int lo = 0, hi = experts - 1;
        while (lo < hi) { int mid = (lo + hi + 1) / 2; if (toff[mid] <= task) lo = mid; else hi = mid - 1; }
        const int e = lo, local = task - toff[e], r0 = (local % panels) * FBN, m0 = (local / panels) * FBM;
        const int cnt = (start[e + 1] - start[e]) & mask;
        const int* lst = list + start[e + 1] - cnt;
        const int t0 = m0 + wm * 16 + group;
        const int p0 = t0 < cnt ? lst[t0] : -1, p1 = t0 + 8 < cnt ? lst[t0 + 8] : -1;
        // staging: thread -> token row tid / 8 of the tile, 16-byte column tid % 8 of the k slice
        const int sr = tid / 8, scol = tid % 8, st = m0 + sr;
        const bf16* srow = st < cnt ? input<mode>(X, lst[st], kl, W.K) : nullptr;
        Acc acc[4] = {};
        for (int k0 = 0; k0 < W.K; k0 += FKT) {
            uint4 v = {0u, 0u, 0u, 0u};
            if (srow) v = *reinterpret_cast<const uint4*>(srow + k0 + scol * 8);
            *reinterpret_cast<uint4*>(xs + sr * FP + scol * 4) = v;
            decode(W, e * rows + r0, rows - r0, k0, FKT, FBN, ws, FP);
            __syncthreads();
#pragma unroll
            for (int k = 0; k < FKT; k += 16) {
                const uint32_t* xa = xs + (wm * 16 + group) * FP + k / 2 + quad;
                const uint32_t a0 = xa[0], a1 = xa[8 * FP], a2 = xa[4], a3 = xa[8 * FP + 4];
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const uint32_t* b = ws + (wn * 32 + n * 8 + group) * FP + k / 2 + quad;
                    mma(acc[n], a0, a1, a2, a3, b[0], b[4]);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = r0 + wn * 32 + n * 8 + quad * 2 + i % 2, h = i / 2, p = h ? p1 : p0;
                if (p >= 0 && r < rows) save<mode>(Y, rows, p, r, acc[n].v[i], W, e * rows, input<mode>(X, p, kl, W.K));
            }
    }
}
// QE_MOE_FAST=2: the same per-element mma chain as fast_grouped, tiles of BM tokens (QE_MOE_FAST_BM 16/32/64), with
// the next k slice's packed weights fetched into registers and its inputs copied (cp.async) while the current slice
// is multiplied; weights rebuilt with unpack_vector (the same bits as decode: escapes zero).
template<Kind mode, int BM, int KT, class Out, bool Act = false, int Epi = 0>
static __global__ void __launch_bounds__(256) fast_grouped2(PW W, const bf16* X, Out* Y, int rows, int kl,
        const int* start, const int* list, const int* toff, int panels, int order, int mask,
        const int* mapped) { pdl_enter();
    static_assert(!Act || (mode == up && BM == 64));
    constexpr int KP = KT / 2 + 4, KV = KT / 8, BN = BM == 64 ? 64 : FBN, WI = BN * KV / 256, WMT = BM / 16, WNT = 8 / WMT, NW = BN / WNT, ST = NW / 8, XV = BM * KV / 256 > 0 ? BM * KV / 256 : 1;
    extern __shared__ __align__(16) uint32_t fsm[];
    uint32_t (*xs)[BM * KP] = reinterpret_cast<uint32_t (*)[BM * KP]>(fsm);
    uint32_t (*ws)[BN * KP] = reinterpret_cast<uint32_t (*)[BN * KP]>(fsm + 2 * BM * KP);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, group = lane / 4, quad = lane % 4;
    const int wm = warp % WMT, wn = warp / WMT, tasks = toff[experts], ns = W.K / KT;
    for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
        int lo = 0, hi = experts - 1;
        if constexpr (Epi == 3) lo = mapped[task];
        else while (lo < hi) { int mid = (lo + hi + 1) / 2; if (toff[mid] <= task) lo = mid; else hi = mid - 1; }
        const int e = lo, local = task - toff[e], cnt = (start[e + 1] - start[e]) & mask, mt = (cnt + BM - 1) / BM;
        const int r0 = (order ? local / mt : local % panels) * BN, m0 = (order ? local % mt : local / panels) * BM;
        const int* lst = list + start[e + 1] - cnt;
        const int t0 = m0 + wm * 16 + group;
        const int p0 = t0 < cnt ? lst[t0] : -1, p1 = t0 + 8 < cnt ? lst[t0 + 8] : -1;
        const bf16* srow[XV]; int sr[XV]; const int scol = tid % KV;
#pragma unroll
        for (int q = 0; q < XV; ++q) {
            sr[q] = (tid + 256 * q) / KV; const int stt = m0 + sr[q];
            srow[q] = sr[q] < BM && stt < cnt ? input<mode>(X, lst[stt], kl, W.K) : nullptr;
        }
        Packed8 pk[WI];
        auto loadX = [&](int buf, int k0) {
#pragma unroll
            for (int q = 0; q < XV; ++q) {
                if (sr[q] >= BM) continue;
                uint32_t* dst = &xs[buf][sr[q] * KP + scol * 4];
                if (srow[q]) {
                    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(srow[q] + k0 + scol * 8) : "memory");
                } else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        auto fetchW = [&](int k0) {
#pragma unroll
            for (int i = 0; i < WI; ++i) {
                const int j = tid + i * 256, r = j / KV, v = j % KV;
                if (r0 + r < rows) {
                    const int col = Act ? r0/2 + act_col(r) : r0 + r;
                    const size_t idx = size_t(e * rows + col) * W.K + k0 + v * 8;
                    pk[i].signs = *reinterpret_cast<const uint2*>(W.sm + idx);
                    pk[i].nibbles = *reinterpret_cast<const uint32_t*>(W.nb + idx / 2);
                } else { pk[i].signs = make_uint2(0u, 0u); pk[i].nibbles = 0xffffffffu; }
            }
        };
        auto storeW = [&](int buf) {
#pragma unroll
            for (int i = 0; i < WI; ++i) {
                const int j = tid + i * 256, r = j / KV, v = j % KV;
                *reinterpret_cast<uint4*>(&ws[buf][r * KP + v * 4]) = unpack_vector(pk[i], W.base);
            }
        };
        Acc acc[ST] = {};
        loadX(0, 0); fetchW(0); storeW(0);
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
        for (int sl = 0; sl < ns; ++sl) {
            const int cur = sl & 1;
            if (sl + 1 < ns) { loadX(cur ^ 1, (sl + 1) * KT); fetchW((sl + 1) * KT); }
#pragma unroll
            for (int k = 0; k < KT; k += 16) {
                const uint32_t* xa = &xs[cur][(wm * 16 + group) * KP + k / 2 + quad];
                const uint32_t a0 = xa[0], a1 = xa[8 * KP], a2 = xa[4], a3 = xa[8 * KP + 4];
#pragma unroll
                for (int n = 0; n < ST; ++n) {
                    const uint32_t* b = &ws[cur][(wn * NW + n * 8 + group) * KP + k / 2 + quad];
                    mma(acc[n], a0, a1, a2, a3, b[0], b[4]);
                }
            }
            if (sl + 1 < ns) { storeW(cur ^ 1); asm volatile("cp.async.wait_all;" ::: "memory"); }
            __syncthreads();
        }
        if constexpr (Epi == 1 || Epi == 2) {
            static_assert(!Act);
            if constexpr (Epi == 2) {
                const Acc (&one)[1][ST] = reinterpret_cast<const Acc (&)[1][ST]>(acc);
                if (epi_sink(one) == 0x7fc0dead) *reinterpret_cast<unsigned*>(Y) = 0;
            } else {
                const bf16 *x0 = input<mode>(X, max(p0, 0), kl, W.K), *x1 = input<mode>(X, max(p1, 0), kl, W.K);
                const int base = r0 + wn * NW + quad * 2;
                epi_rows<2,ST>(W,
                    [&](int n, int c) { const int r = base + 8*n + c; return r < rows ? e*rows + r : -1; },
                    [&](int q, int c) { return q ? (c ? acc[0].v[3] : acc[0].v[2]) : (c ? acc[0].v[1] : acc[0].v[0]); },
                    [&] {
#pragma unroll
                        for (int n = 0; n + 1 < ST; ++n) acc[n] = acc[n+1];
                    },
                    [&](int q, int k) { return b2f((q ? x1 : x0)[k]); },
                    [&](int n, int c, const float* v) {
#pragma unroll
                        for (int q = 0; q < 2; ++q) {
                            const int p = q ? p1 : p0;
                            if (p < 0) continue;
                            Out& y = Y[size_t(p)*rows + base + 8*n + c];
                            if constexpr (std::is_same_v<Out, bf16>) y = f2b(v[q]); else y = v[q];
                        }
                    });
            }
            continue;
        }
#pragma unroll
        for (int n = 0; n < (Act ? 2 : ST); ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = r0 + wn * NW + n * 8 + quad * 2 + i % 2, h = i / 2, p = h ? p1 : p0;
                if constexpr (Act) {
                    if (p >= 0) {
                        const int q = mapped[start[e+1]-cnt+t0+8*h];
                        save_act(Y, q, r0/2 + act_col(r-r0), acc[n].v[i], acc[n+2].v[i],
                                 W, e, input<up>(X, p, kl, W.K));
                    }
                } else if (p >= 0 && r < rows) save<mode>(Y, rows, p, r, acc[n].v[i], W, e * rows, input<mode>(X, p, kl, W.K));
            }
    }
}
// Tail=0 keeps the full 128x64 tiles. Otherwise one masked tile per
// nonempty expert remainder and 64 output columns, with the same K64 stages.
template<Kind mode, class Out, int Tail = 0, bool Fold = false, bool Act = false, int Epi = 0>
static __global__ void __launch_bounds__(256, 2) grouped128(
        PW W, const bf16* X, Out* Y, int rows, int kl,
        const int* start, const int* list, const int* off, int order, const int* mapped = nullptr) {
    static_assert(!Act || mode == up);
    pdl_enter();
    constexpr int M = Tail ? Tail : 128, WM = M / 4;
    __shared__ uint4 a[2][2][M*4], b[2][2][64*4];
    const int tid = threadIdx.x, w = tid / 32, lane = tid % 32;
    const int wt = (w / 2) * WM, wr = (w % 2) * 32;
    const int sr = tid / 4, v = tid % 4, panels = rows / 64;
    const int tasks = off[experts];
    for (int t = blockIdx.x; t < tasks; t += gridDim.x) {
        int e = 0, hi = experts - 1;
        if constexpr (Epi == 3) e = mapped[t];
        else while (e < hi) {
            int mid = (e + hi + 1) / 2;
            if (off[mid] <= t) e = mid; else hi = mid - 1;
        }
        const int u = t - off[e], count = start[e+1] - start[e];
        // 4 and 5 use the compact epilogue with all heavy tails. Only 5 reads fault targets.
        constexpr bool all = Epi == 4 || Epi == 5;
        const int mt = all ? fold_plan(count).wide : Tail ? 1 : (count + (Fold ? 63 : 0)) / 128;
        const int r0 = (Tail ? u : order ? u / mt : u % panels) * 64;
        const int base = Tail ? start[e+1] - count % 128 : start[e] + (order ? u % mt : u / panels) * 128;
        const int valid = start[e+1] - base;
        if constexpr (Epi == 5) if (base == mapped[0]) continue;
        const int* ids = list + base;
        const bf16* x[M/64];
#pragma unroll
        for (int i = 0; i < M/64; ++i) {
            const int row = sr + 64*i;
            x[i] = (!(Tail || Fold) || row < valid) ? input<mode>(X, ids[row], kl, W.K) + 8*v : nullptr;
        }
        Packed8 pk[2][1];
        auto prefetch = [&](int buf, int k) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
#pragma unroll
                for (int i = 0; i < M/64; ++i) {
                    uint4* dst = a[buf][j] + panel_offset(sr + 64*i, v);
                    if ((Tail || Fold) && !x[i]) { *dst = make_uint4(0,0,0,0); continue; }
                    unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                                 :: "r"(addr), "l"(x[i] + k + 32*j) : "memory");
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            // fetch_weights itself adds sr to the supplied row.
            const int first = e*rows + (Act ? r0/2 + act_col(sr) - sr : r0);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                fetch_weights<64,256,true>(W, first, k + 32*j, pk[j]);
        };
        Acc acc[WM/16][4] = {};
        prefetch(0, 0);
        for (int k = 0, buf = 0; ; k += 64, buf ^= 1) {
#pragma unroll
            for (int j = 0; j < 2; ++j)
                stage_weights<64,256>(b[buf][j], W.base, pk[j]);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (k + 64 < W.K) prefetch(buf ^ 1, k + 64);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                compute_panel<WM,32>(a[buf][j], b[buf][j], wt, wr, acc);
            if (k + 64 == W.K) break;
        }
        __syncthreads();  // protect shared storage across grid-stride tasks
        if constexpr (Epi == 1 || Epi == 2 || all) {
            static_assert(!Act);
            if constexpr (Epi == 2) {
                if (epi_sink(acc) == 0x7fc0dead) *reinterpret_cast<unsigned*>(Y) = 0;
            } else {
                constexpr int Q = WM/8;
                int p[Q]; const bf16* xp[Q];
#pragma unroll
                for (int q = 0; q < Q; ++q) {
                    const int row = wt + 8*q + lane/4;
                    p[q] = (Tail || Fold) && row >= valid ? -1 : ids[row];
                    xp[q] = input<mode>(X, max(p[q], 0), kl, W.K);
                    if constexpr (Epi == 5) if (base == mapped[1] && row < 2) p[q] = ids[row^1];
                }
                const int first = r0 + wr + 2*(lane%4);
                epi_rows<Q,4>(W,
                    [&](int n, int c) { return e*rows + first + 8*n + c; },
                    [&](int q, int c) { return c ? acc[q/2][0].v[2*(q%2)+1] : acc[q/2][0].v[2*(q%2)]; },
                    [&] {
#pragma unroll
                        for (int m = 0; m < WM/16; ++m)
#pragma unroll
                            for (int n = 0; n < 3; ++n) acc[m][n] = acc[m][n+1];
                    },
                    [&](int q, int k) { return b2f(xp[q][k]); },
                    [&](int n, int c, const float* v) {
#pragma unroll
                        for (int q = 0; q < Q; ++q) if (p[q] >= 0) {
                            Out& y = Y[size_t(p[q])*rows + first + 8*n + c];
                            if constexpr (std::is_same_v<Out, bf16>) y = f2b(v[q]); else y = v[q];
                        }
                    });
            }
            continue;
        }
#pragma unroll
        for (int m = 0; m < WM/16; ++m)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = wt + 16*m + lane/4 + 8*h;
                if ((Tail || Fold) && row >= valid) continue;
                int p = ids[row];
                const bf16* xp = input<mode>(X, p, kl, W.K);
#pragma unroll
                for (int n = 0; n < (Act ? 2 : 4); ++n)
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        int r = r0 + wr + 8*n + 2*(lane%4) + i;
                        if constexpr (Act)
                            save_act(Y, mapped[base+row], r0/2 + act_col(r-r0),
                                     acc[m][n].v[2*h+i], acc[m][n+2].v[2*h+i], W, e, xp);
                        else save<mode>(Y, rows, p, r, acc[m][n].v[2*h+i], W, e*rows, xp);
                    }
            }
    }
}
// Check the words a consumer can read. One block per routed pair or query head.
// Poison with the complement first so even one missing BF16 store is detectable.
static __global__ void pf_words(unsigned* dst, const unsigned* ref, int stride,
        const int* index, const int* start, int nh, unsigned long long* bad) {
    pdl_enter();
    int r = blockIdx.x, n = stride;
    if (start) {
        if (r >= start[experts]) return;
        r = index[r];
    } else if (index) {  // null index and start check the entire row
        const int keys = qsa_count(index[r / nh] + 1);
        n = ((keys + ATT_PIECE - 1) / ATT_PIECE) * 258;
    }
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const size_t i = size_t(r) * stride + j;
        if (!bad) dst[i] = ~ref[i];
        else if (dst[i] != ref[i]) atomicMin(bad, (unsigned long long)i);
    }
}

// Runs the reference into a buffer, then the candidate, and compares every word. False: the first difference has been printed.
template<class Out, class Run>
inline bool pf_equal(const char* label, cudaStream_t s, Out* dst, int count, int width,
                       const int* index, const int* start, int nh, Run run) {
    const int stride = width * sizeof(Out) / sizeof(unsigned);
    Out* ref;
    unsigned long long* bad;
    check(cudaMallocAsync((void**)&ref, size_t(count) * width * sizeof(Out), s));
    check(cudaMallocAsync((void**)&bad, sizeof(*bad), s));
    check(cudaMemsetAsync(bad, 0xff, sizeof(*bad), s));
    run(ref, false);
    auto probe = [&](unsigned long long* flag) {
        pf_words<<<count,256,0,s>>>((unsigned*)dst, (const unsigned*)ref, stride, index, start, nh, flag);
        check(cudaGetLastError());
    };
    probe(nullptr);
    run(dst, true);
    probe(bad);
    unsigned long long first;
    check(cudaMemcpyAsync(&first, bad, sizeof(first), cudaMemcpyDeviceToHost, s));
    check(cudaFreeAsync(bad, s));
    check(cudaFreeAsync(ref, s));
    check(cudaStreamSynchronize(s));
    if (first == ~0ull) return true;
    fprintf(stderr, "%s bit mismatch at row %llu, word %llu\n", label, first / stride, first % stride);
    fflush(stderr);
    return false;
}
template<class Out, class Run>
inline void pf_checked(const char* label, cudaStream_t s, Out* dst, int count, int width,
                       const int* index, const int* start, int nh, Run run) {
    if (!pf_equal(label, s, dst, count, width, index, start, nh, run)) abort();
}

#include "v15/place15.cuh"
// Same 128/64 split and optional FOLD as grouped_fast. The original
// list supplies X, the mapped list supplies Y and survives for RFUSE down.
inline void act_up(const PW& W, const bf16* X, bf16* Y, int kl, cudaStream_t s,
                   X12Workspace& ws, const int* original) {
    const bool fold = kl == 8 && (g_pf_fold == 1 || g_pf_fold == 2);
    fast_tasks<<<2,experts,0,s>>>(ws.start, 16, 64, ws.off, 127, 16, ws.heavy, nullptr, fold);
    check(cudaGetLastError());
    auto full = fold ? grouped128<up,bf16,0,true,true> : grouped128<up,bf16,0,false,true>;
    full<<<g_fast_grid,threads,0,s>>>(W, X, Y, 1024, kl, ws.start, original, ws.heavy, g_fast_order, ws.list);
    check(cudaGetLastError());
    constexpr int bytes = 2 * (64+64) * (128/2+4) * sizeof(uint32_t);
    auto tail = fast_grouped2<up,64,128,bf16,true>;
    static thread_local int configured = -1;
    int device;
    check(cudaGetDevice(&device));
    if (configured != device) {
        check(cudaFuncSetAttribute(tail, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        configured = device;
    }
    tail<<<g_fast_grid,threads,bytes,s>>>(W, X, Y, 1024, kl, ws.start, original, ws.off,
                                         16, g_fast_order, 127, ws.list);
    check(cudaGetLastError());
}

template<Kind mode, class Out>
inline void grouped_fast(const PW& W, const bf16* X, Out* Y, int rows, int kl, cudaStream_t s,
                         X12Workspace& ws, int T, bool res, bool fold = false, bool all = false) {
    const int bm = g_fast >= 2 && (g_fast_bm == 16 || g_fast_bm == 64) ? g_fast_bm : FBM;
    const int bn = bm == 64 ? 64 : FBN, panels = (rows + bn - 1) / bn;
    const bool split = g_t128 && T >= 128 && rows % 64 == 0;
    const int mask = split ? 127 : -1;
    int* toff = ws.off;
    int* large = res ? ws.tail_offsets() : nullptr;
    int* target = all && fold_fault ? ws.tail_offsets() : nullptr;
    if (all) fold_tasks<<<2,experts,0,s>>>(ws.start, panels, toff, ws.heavy, fold_fault, target, fold_counts);
    else fast_tasks<<<(res ? 3 : split ? 2 : 1), experts, 0, s>>>(
            ws.start, panels, bm, toff, mask, rows / 64, ws.heavy, large, fold);
    check(cudaGetLastError());
    const bool compact = epi_on();
    require(!W.dec || ((all || !split) && !fold == !all && compact && !target && bm == 64 && g_fast_kt == 128 && W.K % 128 == 0), "v15 experts: QE_PF_FOLD_ALL=1 and QE_PF_EPI=1 only");
    auto tiles = [&](auto kern, const int* off) {
        kern<<<g_fast_grid, threads, 0, s>>>(W, X, Y, rows, kl, ws.start, ws.list, off, g_fast_order, target);
        check(cudaGetLastError());
    };
    if (compact && (fold || split)) {
        if (target) tiles(grouped128<mode,Out,0,true,false,5>, ws.heavy);
        else if (all && W.dec) { tiles(k15_full<mode,Out>, ws.heavy); ++placed15[0]; }
        else if (all) tiles(grouped128<mode,Out,0,true,false,4>, ws.heavy);
        else if (fold) tiles(grouped128<mode,Out,0,true,false,1>, ws.heavy);
        else tiles(grouped128<mode,Out,0,false,false,1>, ws.heavy);
        ++g_epi_run.n[2];
    } else if (fold) {
        grouped128<mode,Out,0,true><<<g_fast_grid, threads, 0, s>>>(
            W, X, Y, rows, kl, ws.start, ws.list, ws.heavy, g_fast_order);
        check(cudaGetLastError());
    } else if (split) {
        grouped128<mode,Out><<<g_fast_grid, threads, 0, s>>>(
            W, X, Y, rows, kl, ws.start, ws.list, ws.heavy, g_fast_order);
        check(cudaGetLastError());
    }
    if (res && compact) {
        tiles(grouped128<mode,Out,64,false,false,1>, toff);
        tiles(grouped128<mode,Out,128,false,false,1>, large);
        g_epi_run.n[3] += 2;
    } else if (res) {
        grouped128<mode,Out,64><<<g_fast_grid, threads, 0, s>>>(
            W, X, Y, rows, kl, ws.start, ws.list, toff, g_fast_order);
        check(cudaGetLastError());
        grouped128<mode,Out,128><<<g_fast_grid, threads, 0, s>>>(
            W, X, Y, rows, kl, ws.start, ws.list, large, g_fast_order);
    } else if (g_fast >= 2) {
        auto go = [&](auto kern, int BMv, int KTv) {
            const int BNv = BMv == 64 ? 64 : FBN; const size_t smem = size_t(2) * (BMv + BNv) * (KTv / 2 + 4) * sizeof(uint32_t);
            static thread_local std::map<const void*, bool> attr;
            if (!attr[(const void*)kern]) { check(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem))); attr[(const void*)kern] = true; }
            kern<<<g_fast_grid, threads, smem, s>>>(W, X, Y, rows, kl, ws.start, ws.list, toff, panels, g_fast_order, mask, nullptr);
        };
        const bool k128 = g_fast_kt == 128 && W.K % 128 == 0;
        if (bm == 16) { if (k128) go(fast_grouped2<mode, 16, 128, Out>, 16, 128); else go(fast_grouped2<mode, 16, 64, Out>, 16, 64); }
        else if (bm == 64 && k128 && compact && W.dec) { go(k15_tail<mode,Out>, 64, 128); ++g_epi_run.n[3]; ++placed15[1]; }
        else if (bm == 64 && k128 && compact) { go(fast_grouped2<mode, 64, 128, Out, false, 1>, 64, 128); ++g_epi_run.n[3]; }
        else if (bm == 64) { if (k128) go(fast_grouped2<mode, 64, 128, Out>, 64, 128); else go(fast_grouped2<mode, 64, 64, Out>, 64, 64); }
        else { if (k128) go(fast_grouped2<mode, 32, 128, Out>, 32, 128); else go(fast_grouped2<mode, 32, 64, Out>, 32, 64); }
    } else fast_grouped<mode><<<g_fast_grid, threads, 0, s>>>(W, X, Y, rows, kl, ws.start, ws.list, toff, panels, mask);
    check(cudaGetLastError());
    if (W.dec && tap_experts) tap_experts(W, X, Y, rows, kl, mode == down, ws.start, ws.list, sizeof(Out), T);
}
template<Kind mode, class Out>
inline void grouped(const PW& W, const bf16* X, const int* ids, Out* Y, int T,
                    int rows, int kl, int koff, cudaStream_t s, X12Workspace& ws) {
    require(T >= 0 && T <= max_rows && kl > 0 && kl <= 8 && koff >= 0 && koff <= 8-kl &&
            rows > 0 && W.rows == int64_t(experts) * rows && W.K > 0 && W.K <= 65535 &&
            W.K % 8 == 0, "x12 MoE: invalid shape or top-8 slice");
    if (!T) return;
    constexpr bool rf = mode == down && std::is_same_v<Out, bf16>;
    if constexpr (rf) {
        // RFUSE consumes the immediately preceding up grouping, remapped by
        // k_rf_act. Both K sizes select the same fast vs. short/long path.
        // Never carry an intermediate K-panel sum through BF16.
        require(!ids && W.K == 512 && kl == 8 && koff == 0 && rows == hidden,
                "RFUSE requires the remapped XOWN list and a single K panel");
    } else ws.group(ids, T, kl, koff, s);
    if (g_fast && std::max(T, tail_plan) >= g_fast_rows && W.K % FKT == 0) {
        if (g_pf_epi == 2 && !g_epi_ref) {  // both epilogues with the tiles chosen below
            const int asked = g_pf_epi;
            const bool on = g_fast >= 2 && g_t128 && T >= 128 && rows % 64 == 0;
            pf_checked(mode == up ? "QE_PF_EPI up" : "QE_PF_EPI down", s, Y, T*kl, rows, ws.list, ws.start, 0, [&](Out* out, bool compact) {
                g_epi_ref = !compact; g_pf_epi = compact ? 1 : 0;
                grouped_fast<mode>(W, X, out, rows, kl, s, ws, T, on && g_fast_bm == 64 && g_pf_res, on && g_fast_bm == 64 && kl == 8 && !g_pf_res && g_pf_fold);
                g_epi_ref = false; g_pf_epi = asked;
            });
            ++g_epi_run.checked;
            return;
        }
        const bool eligible = g_fast >= 2 && g_fast_bm == 64 && g_t128 && T >= 128 && rows % 64 == 0;
        if (eligible && kl == 8 && !g_pf_res && (g_pf_fold == 1 || g_pf_fold == 2)) {
            if (g_pf_fold_all) {
                auto launch = [&](Out* out, int, bool all) {
                    grouped_fast<mode>(W, X, out, rows, kl, s, ws, T, false, true, all);
                };
                if (g_pf_fold_all == 2)
                    block_check(fold_run, s, Y, rows, T*kl, rows, ws.list, ws.start, launch);
                else launch(Y, rows, true);
                return;
            }
            auto test = [&](Out* out, bool fold) {
                grouped_fast<mode>(W, X, out, rows, kl, s, ws, T, false, fold);
            };
            if (g_pf_fold == 2)
                pf_checked(mode == up ? "QE_PF_FOLD up" : "QE_PF_FOLD down",
                           s, Y, T*kl, rows, ws.list, ws.start, 0, test);
            else test(Y, true);
            return;
        }
        auto run = [&](Out* out, bool res) { grouped_fast<mode>(W, X, out, rows, kl, s, ws, T, res); };
        if (eligible && g_pf_res == 2)
            pf_checked(mode == up ? "QE_PF_RES up" : "QE_PF_RES down", s, Y, T*kl, rows,
                       ws.list, ws.start, 0, run);
        else run(Y, eligible && g_pf_res == 1);
        return;
    }
    tiled<mode,2><<<dim3((rows+63)/64, experts),threads,0,s>>>
        (W, X, W.K, Y, rows, 0, rows, kl, ws.start, ws.list);
    check(cudaGetLastError());
    int width = std::min(2048, (W.K+15)/16*16);
    size_t bytes = 8 * (width/2+4) * sizeof(uint32_t);
    if (W.K <= 2048) {
        heavy_tasks<<<1,32,0,s>>>(ws.start, ws.heavy, (rows+7)/8, ws.off);
        check(cudaGetLastError());
        long_split<mode><<<1024,threads,bytes,s>>>(W, X, Y, rows, kl, ws.start, ws.list,
                                                   ws.heavy, ws.off);
    } else if constexpr (!rf) {
        long_list<mode><<<256,threads,bytes,s>>>(W, X, Y, rows, kl, ws.start, ws.list, ws.heavy);
    }
    check(cudaGetLastError());
}
} // namespace x12

inline void x12_moe_up(const PW& W, const bf16* u, const int* ids, bf16* z, int T,
                       int R, int KL, int koff, cudaStream_t s, X12Workspace& ws) {
    x12::require(W.K == x12::hidden, "x12_moe_up: expected hidden size 2048");
    x12::grouped<x12::up>(W,u,ids,z,T,R,KL,koff,s,ws);
}
inline void x12_moe_down(const PW& W, const bf16* act, const int* ids, float* y, int T,
                         int I, int KL, int koff, cudaStream_t s, X12Workspace& ws) {
    x12::require(W.K == I, "x12_moe_down: I must match W.K");
    x12::grouped<x12::down>(W,act,ids,y,T,x12::hidden,KL,koff,s,ws);
}
inline void x12_moe_up(const PW& W, const bf16* u, const int* ids, bf16* z, int T,
                       int R, int KL, int koff, cudaStream_t s) {
    auto& ws = x12_workspace(s);
    ws.ensure(T, s);
    x12_moe_up(W,u,ids,z,T,R,KL,koff,s,ws);
}
inline void x12_moe_down(const PW& W, const bf16* act, const int* ids, float* y, int T,
                         int I, int KL, int koff, cudaStream_t s) {
    auto& ws = x12_workspace(s);
    ws.ensure(T, s);
    x12_moe_down(W,act,ids,y,T,I,KL,koff,s,ws);
}

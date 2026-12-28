// QE_ROW_PAD=16|32 (default 0): in decode steps of more than 16 rows, the DENSE and HC launches run on the row count
// rounded up to the next multiple of 16 or 32. A step of 58 to 63 rows then takes the kernels of 64 rows (weights read
// once per launch, complete 16-row tiles) and, with QE_HC_DECODE, the HC shared between the ranks.
//
// Rows T .. P-1 are DEAD: they hold what an earlier step left in the scratch, their results are never read. Why a live
// row keeps its bits:
//  1. In every kernel of the two families a row t has its own accumulator and reads x[t] only: k_pgemv*, k_once64,
//     k_once_wide (32 lanes, 8-weight vectors lane, lane+32, ..., second product of a pair first, escapes by stride 32,
//     warp_sum or fold16 with the same tree) and k_pgemv_rowblock*, k_hc_once (256 lanes, then 8 warps in order).
//     The row count selects the tiling, never the K order: k_pgemv<15> and k_once64 give the same sum for the same row.
//     No kernel here has a maximum, a norm or a sum across rows, so not even a NaN can pass from a dead row to a live one.
//  2. k_hc_up_mix_pair works on 16-row tiles with the operations of k_hc_silu, the up GEMV and k_hc_gate_mix, per row.
//  3. Nothing that has state or mixes rows is padded: norms, GDN convolution and recurrence, attention, caches, index,
//     router, routed experts, exchanges and the sampler keep T. No state is written for a dead row.
//  4. A padded output needs free rows after T. All row buffers are [s.T][width] and P <= s.T. One output is followed by
//     live data: the shared down projection ends where the packed routed rows begin (ex + T*H). It is launched with
//     k_once_clip, which computes the dead rows and does not store them.
//  5. Prompts are never padded: their split-K and tail plans depend on the row count.
// The HC views shared between ranks were already rounded to 16 rows from the outer edges (QE_WIDE_FIX); with padding the
// same rule serves every width. Both ranks must change the value on the same step (the HC exchange changes with it).
//
// QE_ROW_PAD_CHECK=1: before each padded launch the launches of today run on T rows; their live rows are kept aside and
// inverted in place (a launch that writes nothing cannot pass), the dead input rows are filled with NaN, the padded launch
// runs, then every live word is compared and counted on the device. The host counts the words it expects from the launches
// that really ran. =2 injects one wrong bit per comparison: the run must stop with code 3.
// HC rows shared between the ranks are compared with an unsplit reference by k_wide_equal, which traps. The line gives the
// number of these comparisons ("split compared"): 0 means that no split step was checked. =3 injects one wrong bit in that
// reference only: the run must stop on the trap, with a "QE_WIDE_FIX ... got ... expected" line.
#line 8500
#include "ilv_runs.cuh"
#include "rowpad_plan.hpp"

static int g_row_pad = [] {
    const char* v = getenv("QE_ROW_PAD");
    if (!v || !strcmp(v, "0")) return 0;
    if (!strcmp(v, "16")) return 16;
    if (!strcmp(v, "32")) return 32;
    fprintf(stderr, "QE_ROW_PAD must be 0, 16 or 32\n"); exit(2);
}();
static const int g_row_pad_check = [] {
    const char* v = getenv("QE_ROW_PAD_CHECK");
    if (!v) return 0;
    if (*v >= '0' && *v <= '3' && !v[1]) return *v - '0';
    fprintf(stderr, "QE_ROW_PAD_CHECK must be 0, 1, 2 or 3\n"); exit(2);
}();
static bool g_pad_hold = false;  // reference launches of a check
static int pad_slot() { return pad_slot_of(g_row_pad); }

static int pad_rows(int T, int cap) {
    return g_pad_hold || g_big_gemm || g_simt ? T : pad_round(T, g_row_pad, cap);
}
static int pad_cap(const Scratch& s) { return s.prompt ? 0 : s.T; }

// Launches that really ran: counted at each replay of the graph that holds them (as IlvRuns).
static void pad_launched(int kind, int T, int P, size_t words) {
    PadRuns& r = g_ilv_capturing ? g_pad_captured : g_pad_run;
    ++r.n[kind]; r.rows += T; r.dead += P - T;
    if (g_row_pad_check) r.words += words;
}

// One comparison of HC rows shared between the ranks. ref: a buffer of the reference only.
__global__ void k_pad_flip(unsigned* ref) { pdl_enter(); *ref ^= 1; }
static void pad_split_compared(void* ref, bool flip, cudaStream_t st) {
    if (!g_row_pad || !g_row_pad_check) return;
    ++(g_ilv_capturing ? g_pad_captured : g_pad_run).splits;
    if (flip && g_row_pad_check == 3) pdl_launch(k_pad_flip, 1, 1, 0, st, static_cast<unsigned*>(ref));
}

static __device__ unsigned long long d_pad[2];  // live words compared, words that differ
static char* g_pad_ref = nullptr;
template<class T> __global__ void k_pad_keep(T* y, int ldy, T* ref, int N) {
    pdl_enter();
    const int t = blockIdx.y;
    for (int j = blockIdx.x*blockDim.x + threadIdx.x; j < N; j += gridDim.x*blockDim.x) {
        T v = y[size_t(t)*ldy + j];
        ref[size_t(t)*N + j] = v;
        y[size_t(t)*ldy + j] = T(~v);
    }
}
template<class T> __global__ void k_pad_poison(T* x, int ldx, int N) {
    pdl_enter();
    for (int j = blockIdx.x*blockDim.x + threadIdx.x; j < N; j += gridDim.x*blockDim.x)
        x[size_t(blockIdx.y)*ldx + j] = T(~T(0));  // NaN in bf16 and in fp32
}
template<class T> __global__ void k_pad_match(const T* y, int ldy, const T* ref, int N, bool fault) {
    pdl_enter();
    const int t = blockIdx.y;
    unsigned n = 0, bad = 0;
    for (int j = blockIdx.x*blockDim.x + threadIdx.x; j < N; j += gridDim.x*blockDim.x) {
        T v = y[size_t(t)*ldy + j];
        if (fault && t == int(gridDim.y)-1 && j == N-1) v = T(v ^ 1);
        ++n; bad += v != ref[size_t(t)*N + j];
    }
    if (n) atomicAdd(&d_pad[0], (unsigned long long)n);
    if (bad) atomicAdd(&d_pad[1], (unsigned long long)bad);
}
template<class T> struct PadWord { using type = unsigned; };
template<> struct PadWord<bf16> { using type = unsigned short; };
static dim3 pad_grid(int N, int rows) { return dim3(std::max(1, std::min(64, (N + 255) / 256)), rows); }

template<class X> static void pad_poison(const X* x, int ldx, int K, int T, int P, cudaStream_t st) {
    using U = typename PadWord<X>::type;
    pdl_launch(k_pad_poison<U>, pad_grid(K, P-T), 256, 0, st, (U*)const_cast<X*>(x) + size_t(T)*ldx, ldx, K);
}
// after: rows of y behind the live ones that must not change (shared down projection)
template<class Y, class F, class G, class D>
static void pad_checked(Y* y, int ldy, int N, int T, int after, cudaStream_t st, F reference, D poison, G padded) {
    using U = typename PadWord<Y>::type;
    U* out = reinterpret_cast<U*>(y), *ref = reinterpret_cast<U*>(g_pad_ref), *tail = ref + size_t(T)*N;
    const bool fault = g_row_pad_check == 2;
    g_pad_hold = true; reference(); g_pad_hold = false;
    pdl_launch(k_pad_keep<U>, pad_grid(N, T), 256, 0, st, out, ldy, ref, N);
    if (after) CK(cudaMemcpyAsync(tail, out + size_t(T)*ldy, size_t(after)*N*sizeof(U), cudaMemcpyDeviceToDevice, st));
    poison();
    padded();
    pdl_launch(k_pad_match<U>, pad_grid(N, T), 256, 0, st, (const U*)out, ldy, (const U*)ref, N, fault);
    if (after) pdl_launch(k_pad_match<U>, pad_grid(N, after), 256, 0, st, (const U*)out + size_t(T)*ldy, ldy, (const U*)tail, N, false);
}
// The largest output is the LM head: s.T rows of VL() floats, or the s.T rows of 8192 floats-or-less elsewhere.
static void pad_init(const Scratch& s) {
    if (!g_row_pad_check) return;
    g_pad_ref = dalloc<char>(size_t(s.T + 32) * std::max(VL(), 2*HH) * sizeof(float));
    const unsigned long long zero[2] = {};
    CK(cudaMemcpyToSymbol(d_pad, zero, sizeof zero));
    if (g_simt) fprintf(stderr, "rank %d warning QE_ROW_PAD inactive with QE_SIMT\n", g_rank);
}

// gemv() of a decode step on padded rows. cap: rows held by x and y.
template<class Y> static void gemv_pad(const PW& W, const bf16* x, int ldx, Y* y, int ldy, int N, int K, int T, int cap, cudaStream_t st) {
    const int P = pad_rows(T, cap);
    if (P == T) return gemv(W, x, ldx, y, ldy, N, K, T, st);
    auto run = [&](int rows) { gemv(W, x, ldx, y, ldy, N, K, rows, st); };
    if (g_row_pad_check)
        pad_checked(y, ldy, N, T, 0, st, [&] { run(T); }, [&] { pad_poison(x, ldx, K, T, P, st); }, [&] { run(P); });
    else run(P);
    pad_launched(0, T, P, size_t(T)*N);
}

// Shared down projection: the rows behind y[T] belong to the routed packet.
template<int T> __global__ void __launch_bounds__(128) k_once_clip(PW W, const bf16* x, int ldx, float* y, int ldy, int live) {
    pdl_enter();
    const int row = 2 * (blockIdx.x * 4 + threadIdx.x / 32);
    if (row >= W.rows) return;
    if (row + 1 == W.rows) once_rows<256, 1, T, false, true>(W, x, ldx, y, ldy, row, false, live);
    else once_rows<256, 2, T, false, true>(W, x, ldx, y, ldy, row, false, live);
}
static void shared_down_pad(const PW& W, const bf16* x, float* y, int ldy, int N, int T, int cap, cudaStream_t st) {
    const int P = pad_rows(T, cap);
    if (P == T || W.K != 256 || N != W.rows || N <= 512 || !g_gemv_r) return gemv(W, x, 256, y, ldy, N, 256, T, st);
    auto padded = [&] {
        pad_pieces(T, P, [&](int m, int c, int live) {
            const bf16* xm = x + size_t(m)*256; float* ym = y + size_t(m)*ldy;
            if (live == c) gemv(W, xm, 256, ym, ldy, N, 256, c, st);
            else {
                wrec(W.sm, size_t(N)*256); wrec(W.nb, size_t(N)*128);
                auto kernel = c == 64 ? k_once_clip<64> : c == 32 ? k_once_clip<32> : k_once_clip<16>;
                pdl_launch(kernel, (N + 7) / 8, 128, 0, st, W, xm, 256, ym, ldy, live);
            }
        });
    };
    if (g_row_pad_check)
        pad_checked(y, ldy, N, T, ldy == N ? P-T : 0, st, [&] { gemv(W, x, 256, y, ldy, N, 256, T, st); },
                    [&] { pad_poison(x, 256, 256, T, P, st); }, padded);
    else padded();
    pad_launched(2, T, P, size_t(T)*N + (ldy == N ? size_t(P-T)*N : 0));
}

// hc_mix_ref on padded rows. False: this launch keeps its T rows.
static bool hc_mix_pad(const HCW& w, Scratch& s, int T, cudaStream_t st, bool normed) {
    const int P = pad_rows(T, pad_cap(s));
    if (P == T || !(g_hc_pair == 2 || g_hc_pair == 4) || !g_fuse_up || g_big_gemm || (P > 64 && P > g_wide_rows) ||
        w.up.K != HC_R || w.up.rows != HH) return false;
    pmark(nullptr, st);
    KTP("hc_norm");
    if (!normed) pdl_launch(k_hc_norm, dim3(HC, T), 256, 0, st, s.S, w.norm, s.xn, EPS);
    KTP("hc_down");
    gemv_pad(w.down, s.xn, HH, s.d, HC_DI, w.inj ? HC_DI : HC_R, HH, T, s.T, st);
    KTP("hc_up");
    wrec(w.up.sm, (size_t)HH * HC_R); wrec(w.up.nb, (size_t)HH * HC_R / 2);
    auto pair = [&] {
        auto kernel = g_hc_pair == 2 ? k_hc_up_mix_pair<2> : (g_fold16 & 1) ? k_hc_up_mix_pair<4, true> : k_hc_up_mix_pair<4>;
        pdl_launch(kernel, H / 8, 256, 0, st, w.up, s.d, HC_DI, s.xn, s.u, P);
    };
    if (g_row_pad_check)
        pad_checked(s.u, H, H, T, 0, st, [&] {
            pdl_launch(k_hc_silu, T, HC_R, 0, st, s.d, HC_DI, s.low);
            gemv(w.up, s.low, HC_R, s.g, HH, HH, HC_R, T, st);
            pdl_launch(k_hc_gate_mix, dim3(H / 256, T), 256, 0, st, s.g, s.xn, s.u);
        }, [&] { pad_poison(s.d, HC_DI, HC_DI, T, P, st); pad_poison(s.xn, HH, HH, T, P, st); }, pair);
    else pair();
    pad_launched(1, T, P, size_t(T)*H);
    pmark("hc_mix", st);
    return true;
}

// After a step, outside capture. One line when the number of padded launches doubles.
static void pad_report(cudaStream_t st) {
    static unsigned long long next = 1;
    const auto& r = g_pad_run;
    const unsigned long long all = r.n[0] + r.n[1] + r.n[2] + r.splits;
    if (!all) return;
    unsigned long long d[2] = {};
    bool ok = true;
    if (g_row_pad_check) {
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpyFromSymbol(d, d_pad, sizeof d));
        ok = !d[1] && d[0] == r.words;
    }
    if (ok && all < next) return;
    while (next <= all) next *= 2;
    char c[160] = "";
    if (g_row_pad_check) snprintf(c, sizeof c, " | check %s: words %llu expected %llu differ %llu, split compared %llu", ok ? "ok" : "FAILED", d[0], r.words, d[1], r.splits);
    fprintf(stderr, "rank %d ROW_PAD=%d launches dense=%llu hc=%llu shared=%llu live rows=%llu dead rows=%llu%s\n",
            g_rank, g_row_pad, r.n[0], r.n[1], r.n[2], r.rows, r.dead, c);
    if (!ok) { fflush(stderr); _exit(3); }
}

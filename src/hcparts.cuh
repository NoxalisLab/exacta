// QE_HC_PARTS=1 (default 0): the HC mixers of a decode step with the down projection cut into parts of the rows, and its
// activated low vector written once. Bench: bench/lot `hcs` on branch lot-bancs, dcBL 22/12, 81 mixers: -1.66 ms at 32 rows,
// -2.82 at 64, -4.48 at 96, -6.09 at 128, -9.65 at 192.
//
//  1. k_hc_once gives four outputs to each block, one block per SM (its registers): 65 blocks on 48 SMs make a second round
//     that is two thirds empty. With 2 parts of the rows, 130 blocks of half the length make 1.5 rounds.
//  2. The epilogue of the down kernel also writes low = bf16(silu(d / HC)) of the first HC_R outputs, from the value it has
//     just rounded. The 256 up blocks read it; until now each of them computed the same 256 activations again.
//
// Same bits: a tile is still 16 rows with one accumulator per row and output; the K order, the escapes, fold16, the order of the 8
// warps, the rounding of d, of low and of g, and the order of the four streams are those of k_hc_once and
// k_hc_up_mix_pair<4, true>. Only the block that computes a tile changes. The row count of the step selects nothing else.
//
// Number of parts, by row count (QE_HC_PARTS_TABLE, one table per rank, fixed at start):
//   unset      computed from the number of SMs (hc_parts_model): 2 parts from 32 rows on 48 SMs, as the bench found
//   measure    start-up measure on the real weights: today's kernels against 1 to 4 parts at 16, 32 ... 256 rows, about 2 s.
//              Printed. The two ranks may choose differently: each one launches its own kernels only and the bits are the same.
//   32:2,64:2  given; a row count that is not named keeps today's kernels
//
// What it covers: target decode steps, whole or shared between the ranks (QE_HC_DECODE: the row count is the rank's own), on a
// multiple of 16 rows, or made one by QE_ROW_PAD (rows T .. P-1 are dead, as in rowpad.cuh). Anything else, the prompts and the
// draft head keep today's path. The mixers cut here are counted in HC_PARTS, no longer in ROW_PAD.
//
// QE_HC_PARTS_CHECK=1: before each cut mixer the older launches (row blocks of 16 rows, k_hc_silu, up projection, k_hc_gate_mix:
// no kernel in common with the cut path) run on the live rows. Their d, low and u are kept aside and inverted in place, dead
// input rows are filled with NaN, the cut mixer runs, and every live word of the three outputs is compared and counted on the
// device. The host counts the words it expects from the mixers that really ran. A difference or a missing word stops with code 3.
// Faults of the cut path itself, which must stop the run: =2 one bit of low between down and up, =3 the last block of the down
// launch forgotten, =4 one bit of the last live word of u after the up kernel (only the comparison of u can see it).
// QE_ROW_PAD_CHECK turns this check on, since its own no longer sees these mixers.
#pragma once
#include "hcparts_plan.hpp"
#include "check_end.hpp"

static int g_hc_parts = [] {
    const char* v = getenv("QE_HC_PARTS");
    if (!v || !strcmp(v, "0")) return 0;
    if (!strcmp(v, "1")) return 1;
    fprintf(stderr, "QE_HC_PARTS must be 0 or 1\n"); exit(2);
}();
static int g_hc_parts_check = [] {
    const char* v = getenv("QE_HC_PARTS_CHECK");
    if (!v) return 0;
    if (*v >= '0' && *v <= '4' && !v[1]) return *v - '0';
    fprintf(stderr, "QE_HC_PARTS_CHECK must be 0, 1, 2, 3 or 4\n"); exit(2);
}();
static const bool g_hcp_check_asked = g_hc_parts_check != 0;  // by its own name: QE_ROW_PAD_CHECK also turns it on, and owes no cut mixer
static HcPartsTable g_hcp_table;
static const char* g_hcp_no = "not checked yet";  // why the option cannot be used in this server, null: it can
static_assert(HCP_MAX_ROWS == DMAX_CAP);
static_assert(sizeof(HcPartsRuns::n) / sizeof(HcPartsRuns::n[0]) == HCP_MAX_PARTS + 1);
#pragma push_macro("PDL_LINE_OFS")
#undef PDL_LINE_OFS
#define PDL_LINE_OFS 160000  // QE_PDL_LINES: launch sites of this file are its lines + 160000

// k_hc_once with one part of the rows per blockIdx.y, and the low vector. grid (rows of W / 4, parts).
template<int K>
__global__ void __launch_bounds__(256) k_hc_parts_down(PW W, const bf16* x, int ldx, bf16* y, int ldy, int M, bf16* low) {
    pdl_enter();
    constexpr int U = K / 2048;
    const int tid = threadIdx.x, lane = tid & 31, row = blockIdx.x * 4;
    const HcPart part = hc_part(M, gridDim.y, blockIdx.y);
    M = part.rows;
    x += size_t(part.row) * ldx;
    y += size_t(part.row) * ldy;
    low += size_t(part.row) * HC_R;
    uint2 sm[U][4];
    uint32_t nb[U][4], first[4];
    int begin[4], end[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const size_t k = size_t(row+r) * K;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int i = tid + 256*u;
            sm[u][r] = __ldg(reinterpret_cast<const uint2*>(W.sm + k) + i);
            nb[u][r] = __ldg(reinterpret_cast<const uint32_t*>(W.nb + k/2) + i);
        }
        begin[r] = W.rp[row+r] + tid;
        end[r] = W.rp[row+r+1];
        first[r] = begin[r] < end[r] ? W.es[begin[r]] : 0;
    }
    __shared__ float sh[8][4*HCP_BLOCK_ROWS];
#pragma unroll 1
    for (int t = 0; t < M; t += 16) {
        const bf16* xt = x + size_t(t) * ldx;
        float a[4][16] = {};
#pragma unroll
        for (int u = 0; u < U; ++u) {
            float w[4][8];
#pragma unroll
            for (int r = 0; r < 4; ++r) x12_unpack8(sm[u][r], nb[u][r], W.base, w[r]);
            once_fma(xt, ldx, tid + 256*u, w, a);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (begin[r] < end[r]) {
                once_escape(first[r], xt, ldx, a[r]);
                for (int e = begin[r] + 256; e < end[r]; e += 256) once_escape(W.es[e], xt, ldx, a[r]);
            }
            float v = fold16(a[r], lane);
            if (!(lane & 1)) sh[tid >> 5][4*t + 16*r + lane/2] = v;
        }
    }
    __syncthreads();
    for (int i = tid; i < 4*M; i += 256) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += sh[w][i];
        const int t = (i / 64) * 16 + (i & 15), r = (i / 16) & 3;
        const bf16 b = f2b(v);
        y[size_t(t) * ldy + row + r] = b;
        if (row + r < HC_R) {  // the prologue of k_hc_up_mix_pair, from the rounded value it reads
            const float z = b2f(b) * (1.f / HC);
            low[size_t(t) * HC_R + row + r] = f2b(z * sigmoidf_(z));
        }
    }
}

// k_hc_up_mix_pair<4, true> reading the low vector instead of computing it. grid H / 8.
__global__ void __launch_bounds__(256) k_hc_parts_up(PW W, const bf16* __restrict__ lowg, const bf16* __restrict__ xn, bf16* __restrict__ u, int T) {
    pdl_enter();
    constexpr int B = 16;
    __shared__ __align__(16) bf16 low[B][HC_R];
    __shared__ float gs[HC][B][8];
    static_assert(HC_R == 256, "one thread per low value, one 8-weight group per lane");
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, j0 = blockIdx.x * 8, jj = j0 + w;
    uint2 sv[HC]; uint32_t nv[HC];
#pragma unroll
    for (int q = 0; q < HC; q++) {
        const int row = q * H + jj;
        sv[q] = __ldg(reinterpret_cast<const uint2*>(W.sm + (size_t)row * HC_R) + lane);
        nv[q] = __ldg(reinterpret_cast<const uint32_t*>(W.nb + (size_t)row * (HC_R / 2)) + lane);
    }
#pragma unroll 1
    for (int t = 0; t < T; t += B) {
#pragma unroll
        for (int m = 0; m < B; m++) low[m][tid] = lowg[(size_t)(t + m) * HC_R + tid];
        __syncthreads();
        float a[HC][B] = {};
        float wt[HC][8];
#pragma unroll
        for (int r = 0; r < HC; r++) x12_unpack8(sv[r], nv[r], W.base, wt[r]);
#pragma unroll
        for (int m = 0; m < B; m++) {
            uint4 xv = *reinterpret_cast<const uint4*>(&low[m][lane * 8]);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                float2 b = __bfloat1622float2(xp[j]);
#pragma unroll
                for (int r = 0; r < HC; r++) a[r][m] = fmaf(wt[r][2 * j], b.x, fmaf(wt[r][2 * j + 1], b.y, a[r][m]));
            }
        }
#pragma unroll
        for (int r = 0; r < HC; r++) {
            const int row = r * H + jj;
            for (int e = W.rp[row] + lane; e < W.rp[row + 1]; e += 32) {
                uint32_t v = W.es[e]; float ev = x12_escape_value(v); int c = v >> 16;
#pragma unroll
                for (int m = 0; m < B; m++) a[r][m] = fmaf(ev, b2f(low[m][c]), a[r][m]);
            }
            const float v = fold16(a[r], lane);
            const int m = lane / 2;
            if (!(lane & 1)) gs[r][m][w ^ (m >> 2)] = b2f(f2b(v));
        }
        __syncthreads();
        if (tid < B * 8) {
            const int m = tid >> 3, c = tid & 7, j = j0 + c;
            float s = 0.f;
#pragma unroll
            for (int q = 0; q < HC; q++) s += sigmoidf_(gs[q][m][c ^ (m >> 2)]) * b2f(xn[(size_t)(t + m) * HH + q * H + j]);
            u[(size_t)(t + m) * H + j] = f2b(s / HC);
        }
    }
}

// ---- check
// Allocated, not a __device__ variable: one more would move the address table of every kernel that uses one.
static unsigned long long* g_hcp_count = nullptr;  // [4] words compared, then words of d, low and u that differ
static unsigned short* g_hcp_ref = nullptr;     // [DMAX_CAP][HC_DI], [DMAX_CAP][HC_R], [DMAX_CAP][H]
__global__ void k_hcp_match(const unsigned short* y, int ldy, const unsigned short* ref, int N, unsigned long long* count, int which) {
    pdl_enter();
    const size_t t = blockIdx.y;
    unsigned n = 0, bad = 0;
    for (int j = blockIdx.x*blockDim.x + threadIdx.x; j < N; j += gridDim.x*blockDim.x) { ++n; bad += y[t*ldy + j] != ref[t*N + j]; }
    if (n) atomicAdd(&count[0], (unsigned long long)n);
    if (bad) atomicAdd(&count[which], (unsigned long long)bad);
}
__global__ void k_hcp_flip(unsigned short* p) { pdl_enter(); *p ^= 1; }

static HcPartsRuns& hcp_runs() { return g_ilv_capturing ? g_hcp_captured : g_hcp_run; }
static size_t hcp_words(int T, int N) { return size_t(T) * (N + HC_R + H); }

// The two launches of a cut mixer on P rows. fault: see QE_HC_PARTS_CHECK.
static void hc_parts_launch(const HCW& w, Scratch& s, int P, int parts, int T, int fault, cudaStream_t st) {
    KTP("hc_down");
    pdl_launch(k_hc_parts_down<HH>, dim3(w.down.rows / 4 - (fault == 3), parts), 256, 0, st, w.down, s.xn, HH, s.d, HC_DI, P, s.low);
    if (fault == 2) pdl_launch(k_hcp_flip, 1, 1, 0, st, reinterpret_cast<unsigned short*>(s.low) + size_t(T) * HC_R - 1);
    KTP("hc_up");
    pdl_launch(k_hc_parts_up, H / 8, 256, 0, st, w.up, (const bf16*)s.low, (const bf16*)s.xn, s.u, P);
    if (fault == 4) pdl_launch(k_hcp_flip, 1, 1, 0, st, reinterpret_cast<unsigned short*>(s.u) + size_t(T) * H - 1);
}
// The older launches on the T live rows, into the same buffers. They follow neither QE_HC_ONCE, QE_HC_PAIR nor QE_ROW_PAD.
static void hc_parts_reference(const HCW& w, Scratch& s, int T, cudaStream_t st) {
    WideStep today(0);
    gemv_chunks(w.down, s.xn, HH, s.d, HC_DI, w.down.rows, HH, T, st);
    pdl_launch(k_hc_silu, T, HC_R, 0, st, s.d, HC_DI, s.low);
    gemv_chunks(w.up, s.low, HC_R, s.g, HH, HH, HC_R, T, st);
    pdl_launch(k_hc_gate_mix, dim3(H / 256, T), 256, 0, st, s.g, s.xn, s.u);
}

// One HC mixer of a decode step of T rows. False: the caller takes today's path.
static bool hc_parts_mix(const HCW& w, Scratch& s, int T, cudaStream_t st, bool normed) {
    if (s.prompt || g_big_gemm) return false;
    const int P = pad_rows(T, pad_cap(s)), N = w.inj ? HC_DI : HC_R;
    const int parts = (P > 64 && P > g_wide_rows) || w.down.K != HH || w.down.rows != N || w.up.K != HC_R || w.up.rows != HH ? 0 : g_hcp_table.at(P);
    HcPartsRuns& run = hcp_runs();
    ++run.n[parts];
    if (!parts) return false;
    ++run.cut; run.rows += T; run.dead += P - T;
    pmark(nullptr, st);
    KTP("hc_norm");
    if (!normed) pdl_launch(k_hc_norm, dim3(HC, T), 256, 0, st, s.S, w.norm, s.xn, EPS);
    for (const PW& p : {w.down, w.up}) { wrec(p.sm, size_t(p.rows)*p.K); wrec(p.nb, size_t(p.rows)*p.K/2); }
    if (g_hc_parts_check) {
        unsigned short *rd = g_hcp_ref, *rl = rd + size_t(DMAX_CAP)*HC_DI, *ru = rl + size_t(DMAX_CAP)*HC_R;
        auto u16 = [](bf16* p) { return reinterpret_cast<unsigned short*>(p); };
        hc_parts_reference(w, s, T, st);
        pdl_launch(k_pad_keep<unsigned short>, pad_grid(N, T), 256, 0, st, u16(s.d), HC_DI, rd, N);
        pdl_launch(k_pad_keep<unsigned short>, pad_grid(HC_R, T), 256, 0, st, u16(s.low), HC_R, rl, HC_R);
        pdl_launch(k_pad_keep<unsigned short>, pad_grid(H, T), 256, 0, st, u16(s.u), H, ru, H);
        if (P > T) pad_poison(s.xn, HH, HH, T, P, st);
        hc_parts_launch(w, s, P, parts, T, g_hc_parts_check, st);
        pdl_launch(k_hcp_match, pad_grid(N, T), 256, 0, st, (const unsigned short*)s.d, HC_DI, (const unsigned short*)rd, N, g_hcp_count, 1);
        pdl_launch(k_hcp_match, pad_grid(HC_R, T), 256, 0, st, (const unsigned short*)s.low, HC_R, (const unsigned short*)rl, HC_R, g_hcp_count, 2);
        pdl_launch(k_hcp_match, pad_grid(H, T), 256, 0, st, (const unsigned short*)s.u, H, (const unsigned short*)ru, H, g_hcp_count, 3);
        run.words += hcp_words(T, N);
    } else hc_parts_launch(w, s, P, parts, T, 0, st);
    pmark("hc_mix", st);
    return true;
}

// ---- start
// Before the weights are loaded: may the option be used, and which table was asked for.
static void hc_parts_config() {
    const char* const table = getenv("QE_HC_PARTS_TABLE");
    g_hcp_no = g_simt_hc ? "QE_SIMT_HC replaces the same mixers" :
               g_hc_pair != 4 || !g_fuse_up ? "it needs QE_HC_PAIR=4 and QE_FUSE_UP=1, whose up kernel it repeats" :
               (g_fold16 & 3) != 3 || g_rowblock_r != 4 ? "it needs QE_FOLD16=3 and QE_ROWBLOCK_R=4, whose reductions it repeats" : nullptr;
    if (g_hcp_no && g_hc_parts && defaults::given_up(g_rank, "QE_HC_PARTS", g_hcp_no)) g_hc_parts = 0;
    if (g_hcp_no && g_hc_parts) { fprintf(stderr, "QE_HC_PARTS=1 refused: %s\n", g_hcp_no); exit(2); }
    if (table && strcmp(table, "measure") && !hc_parts_parse(table, g_hcp_table)) {
        fprintf(stderr, "QE_HC_PARTS_TABLE must be \"measure\" or ROWS:PARTS,... with ROWS a multiple of %d up to %d, PARTS 0 to %d, at least %d and at most %d rows per part\n",
                HCP_TILE, HCP_MAX_ROWS, HCP_MAX_PARTS, HCP_TILE, HCP_BLOCK_ROWS); exit(2);
    }
}
static void hc_mix_local(const HCW& w, Scratch& s, int T, cudaStream_t st, bool normed, bool shard);

// Times of one mixer (median of REPS), mixers of the first layers one after the other so that every weight comes from memory,
// arms in turn within a repetition. Contents: zeros, no time here depends on a value. Uses the step's scratch, before any step.
// One table serves the steps computed whole and the shares of wider steps. Where today's kernels differ between the two, both are
// timed and a cut must beat the faster one.
static void hc_parts_measure(const std::vector<const HCW*>& mix, Scratch& s, int rows_max, bool print) {
    constexpr int REPS = 7, SHARE = HCP_MAX_PARTS + 1;  // arms: 0 today, 1 .. 4 parts, SHARE today inside a wider step
    const int wide = g_wide_fix != 0;  // 2 would time its check too
    cudaStream_t st; cudaEvent_t e0, e1;
    CK(cudaStreamCreate(&st)); CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaMemsetAsync(s.xn, 0, size_t(rows_max) * HH * sizeof(bf16), st));
    g_hcp_table = {};
    std::string all;
    for (int M = HCP_TILE; M <= rows_max; M += HCP_TILE) {
        Scratch v = s; v.T = M;  // no padding of today's launches
        std::vector<double> t[SHARE + 1];
        for (int rep = -1; rep < REPS; ++rep) for (int p = 0; p <= SHARE; ++p) {
            const bool cut = p && p != SHARE;
            if (cut ? !hc_parts_valid(M, p) : p && !(wide && hc_parts_share_of_wide(M, g_wide_rows))) continue;
            WideStep step(!cut && (p || M > 128) ? wide : 0);
            CK(cudaEventRecord(e0, st));
            for (const HCW* w : mix) if (cut) hc_parts_launch(*w, v, M, p, M, 0, st); else hc_mix_local(*w, v, M, st, true, false);
            CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
            float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
            if (rep >= 0) t[p].push_back(ms / mix.size());
        }
        double med[SHARE + 1] = {};
        for (int p = 0; p <= SHARE; ++p) if (!t[p].empty()) { std::sort(t[p].begin(), t[p].end()); med[p] = t[p][REPS / 2]; }
        std::array<double, HCP_MAX_PARTS + 1> ms;
        for (int p = 0; p <= HCP_MAX_PARTS; ++p) ms[p] = med[p];
        if (med[SHARE] > 0) ms[0] = std::min(med[0], med[SHARE]);
        g_hcp_table.v[M / HCP_TILE] = hc_parts_pick(ms);
        char b[32]; all += " | " + std::to_string(M);
        for (int p = 0; p <= HCP_MAX_PARTS; ++p) {
            snprintf(b, sizeof b, " %.1f", 1e3 * med[p]); all += med[p] > 0 ? b : " -";
            if (!p && med[SHARE] > 0) { snprintf(b, sizeof b, "/%.1f", 1e3 * med[SHARE]); all += b; }
        }
    }
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1)); CK(cudaStreamDestroy(st));
    if (print) fprintf(stderr, "rank %d HC_PARTS measure, us per mixer: rows today(/today as the share of a wider step) 1 2 3 4 parts%s\n", g_rank, all.c_str());
}
// After the weights and the scratch exist, before any step.
static void hc_parts_start(const Model& m, Scratch& s) {
    constexpr int LAYERS = 8;  // 16 mixers of 6 MB: well above the L2 (measured on Qwen4 with 16 mixers)
    if (g_hcp_no || !(g_hc_parts || getenv("QE_HOT_OPTIONS"))) return;
    const char* const table = getenv("QE_HC_PARTS_TABLE");
    const auto t0 = std::chrono::steady_clock::now();
    int sm = 0; CK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0));
    std::vector<const HCW*> mix;
    for (int l = 0; l < std::min(LAYERS, NL); ++l) { mix.push_back(&m.L[l].ahc); mix.push_back(&m.L[l].mhc); }
    if (!table) g_hcp_table = hc_parts_model(HC_DI / 4, sm);
    else if (!strcmp(table, "measure")) hc_parts_measure(mix, s, std::min({s.T, DMAX_CAP, std::max(64, g_wide_rows)}) / HCP_TILE * HCP_TILE, true);
    if (g_row_pad_check && !g_hc_parts_check) g_hc_parts_check = 1;
    if (g_hc_parts_check) {
        g_hcp_ref = dalloc<unsigned short>(size_t(DMAX_CAP) * (HC_DI + HC_R + H));
        g_hcp_count = dalloc<unsigned long long>(4);
    }
    fprintf(stderr, "rank %d HC_PARTS table (%s, %d SMs, %.1f s), rows:parts %s%s\n", g_rank, !table ? "computed" : strcmp(table, "measure") ? "given" : "measured",
            sm, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), g_hcp_table.text().c_str(),
            g_hc_parts_check ? ", CHECK on" : "");
}

// After a step, outside capture. One line when the number of cut mixers doubles, and when the number of those left on today's
// kernels does: a load whose row counts are not in the table must say so.
static unsigned long long g_hcp_next[2] = {1, 1};
static void hc_parts_report(cudaStream_t st) {
    const HcPartsRuns& r = g_hcp_run;
    const unsigned long long seen[2] = {r.cut, r.n[0]};
    if (!r.cut && !r.n[0]) return;
    unsigned long long d[4] = {};
    bool ok = true;
    if (g_hc_parts_check) {
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(d, g_hcp_count, sizeof d, cudaMemcpyDeviceToHost));
        ok = !d[1] && !d[2] && !d[3] && d[0] == r.words;
    }
    if (ok && seen[0] < g_hcp_next[0] && seen[1] < g_hcp_next[1]) return;
    for (int k = 0; k < 2; ++k) while (g_hcp_next[k] <= seen[k]) g_hcp_next[k] *= 2;
    char c[200] = "";
    if (ok && !r.cut) snprintf(c, sizeof c, " | INACTIVE so far: no launched row count was in the table and within QE_WIDE_ROWS%s", g_row_pad ? "" : " (QE_ROW_PAD=32 completes the rows of a step)");
    else if (g_hc_parts_check) snprintf(c, sizeof c, " | check %s: words %llu expected %llu, differ down %llu low %llu up %llu", ok ? "ok" : "FAILED", d[0], r.words, d[1], d[2], d[3]);
    fprintf(stderr, "rank %d HC_PARTS mixers=%llu (1 part %llu, 2 parts %llu, 3 parts %llu, 4 parts %llu) live rows=%llu dead rows=%llu, on today's kernels=%llu%s\n",
            g_rank, r.cut, r.n[1], r.n[2], r.n[3], r.n[4], r.rows, r.dead, r.n[0], c);
    if (!ok) { fflush(stderr); _exit(3); }
}
// Exit code of a normal end (check_end.hpp).
static int hc_parts_end() {
    return check_end(g_rank, "HC_PARTS", g_hcp_check_asked, g_hcp_run.words, "", g_hc_parts_check > 1 ? g_hc_parts_check : 0, g_hcp_run.words > 0);
}
#pragma pop_macro("PDL_LINE_OFS")

// Same guard as in gdn_defer.cuh: a merge that loses this field of the graph key does not compile.
static_assert(graph_key(KeyPad(0), KeySpill(false), KeyPlain(false), KeyTrim(false), KeyLazy(false), KeyDefer(false), KeyHcParts(true)) !=
              graph_key(KeyPad(0), KeySpill(false), KeyPlain(false), KeyTrim(false), KeyLazy(false), KeyDefer(false), KeyHcParts(false)), "QE_HC_PARTS is not in the graph key");

// QE_PLE_TILES=1 (default with QE_V15=1, unless QE_PF_S_PIPE or QE_PF_LATE_WAIT asks for the copy; else 0): the PLE convolution of a prompt in tiles of 128 rows x 2048 columns.
//   k_ple_conv walks one column from the first row of the chunk to the last, reads four rows of the gated input per word and writes a
//   copy that goes back into S afterwards. A word needs rows t-9, t-6, t-3 and t only, so the rows can be cut anywhere: a tile starts by
//   reading the nine rows before it (the kept rows of the sequence for the first tile), keeps them in registers, reads each row once and
//   writes S in place (row t of S is read by row t alone). The nine kept rows are renewed by a second kernel, after all the tiles.
//   Same products, same order, same roundings as k_ple_conv: same words. Memory: none.
//   The chunks, their order and the copies of the kept rows at the cuts stay those of pf_ple_cut.
// QE_PLE_TILES=2: the PLE layer of every prompt forward twice, today's launches first, then the tiles on the same inputs. Between the two
//   every buffer written by the first reading is filled with NaN. S (rows of this rank), the kept rows of every sequence and the
//   copies at the cuts are compared word by word. A difference stops the rank with code 3.
// QE_PLE_TILES_FAULT (needs mode 2): 1 the kept rows are not renewed, 2 the last tile of each chunk is not launched.
// QE_PLE_HALF=1 (default 0, needs QE_PLE_TILES): each machine computes the layer on its own 512 rows of every full block, as all other layers do, and
//   on the whole tails. Key and value keep the plan of 1,024 rows (PfPlan); the gate is per row. S is not gathered before the layer nor needed after
//   it (layer 1 mixes its own rows). A row needs the nine rows before it: per full block, the nine last rows of each half of the gated input go to
//   the other machine (0.3 MB instead of 17), so that both also keep the right history. 2: today's launches first, compared on the rows that each
//   machine owns, on the kept rows and on the copies at the cuts; the rows of the other machine are filled with NaN before and after.
// QE_PLE_HALF_FAULT (needs mode 2): 1 the nine rows are not exchanged, 2 they are one row off.
// QE_PLE_TIME=1 (default 0, diagnosis): duration on the GPU of the layer, of its convolution and of the copy back into S, one line per prompt forward.
//   The host waits for it, so the forward is not to be timed at the same time.
#pragma once
namespace ple {
static retile::Trial tiles("QE_PLE_TILES", g_v15 && !pf_sp && !pf_late && HH % 2048 == 0), halves("QE_PLE_HALF");
static int split = 0;  // rows of the full blocks of the forward that is computed by halves, 0: every row on both machines
static bool running = false, busy = false;  // the chunks go to the tiles; layer() is at work
constexpr int ROWS = 128;
static int timing = retile::pf_flag("QE_PLE_TIME");
// k = 3 before the layer, 0 before the convolution, 1 after it, 2 after the copy
static void mark(int k, const Scratch& s, int T, cudaStream_t st) {
    if (!timing || !s.prompt) return;
    static cudaEvent_t e[4] = {};
    if (!e[k]) CK(cudaEventCreate(&e[k]));
    CK(cudaEventRecord(e[k], st));
    if (k != 2) return;
    float conv, copy, all; CK(cudaEventSynchronize(e[2])); CK(cudaEventElapsedTime(&conv, e[0], e[1])); CK(cudaEventElapsedTime(&copy, e[1], e[2])); CK(cudaEventElapsedTime(&all, e[3], e[2]));
    fprintf(stderr, "rank %d PLE_TIME rows=%d tiles=%d conv_us=%.1f copy_us=%.1f half=%d layer_us=%.1f\n", g_rank, T, int(running), conv * 1000, copy * 1000, int(split != 0), all * 1000);
}

// grid (HC, tiles, blocks of 1,024 rows), 256 threads of eight columns. cin, gated and S start at the first row of the chunk, the tiles at its row first.
static __global__ void k_ple_tile(const bf16* __restrict__ cin, const bf16* __restrict__ gated, bf16* __restrict__ S,
                                  const bf16* __restrict__ w, const bf16* __restrict__ hist, int n, int first) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x, t0 = first + blockIdx.z * PASS_BLOCK + blockIdx.y * ROWS, t1 = min(n, t0 + ROWS);
    constexpr int LD = HH / 8;
    const uint4 *C = reinterpret_cast<const uint4*>(cin) + g, *G = reinterpret_cast<const uint4*>(gated) + g, *K = reinterpret_cast<const uint4*>(hist) + g;
    uint4* X = reinterpret_cast<uint4*>(S) + g;
    union Row { uint4 v; bf16 b[8]; };
    float wk[8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        Row r; r.v = reinterpret_cast<const uint4*>(w)[4 * g + i];
#pragma unroll
        for (int k = 0; k < 8; ++k) wk[2 * i + k / 4][k % 4] = b2f(r.b[k]);
    }
    uint4 h[9];  // rows t-9 .. t-1
#pragma unroll
    for (int i = 0; i < 9; ++i) h[i] = t0 + i < 9 ? K[size_t(t0 + i) * LD] : C[size_t(t0 + i - 9) * LD];
    for (int t = t0; t < t1; ++t) {
        const size_t at = size_t(t) * LD;
        Row a, b, c, d, e, x, y;
        a.v = h[0]; b.v = h[3]; c.v = h[6]; d.v = C[at]; e.v = G[at]; x.v = X[at];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float win[4] = {b2f(a.b[i]), b2f(b.b[i]), b2f(c.b[i]), b2f(d.b[i])};
            float acc = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) acc += wk[i][k] * win[k];
            const float cv = rb(acc), s = rb(cv * sigmoidf_(cv)), tmp = rb(b2f(e.b[i]) + s);
            y.b[i] = f2b(b2f(x.b[i]) + tmp);
        }
        X[at] = y.v;
#pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
        h[8] = d.v;
    }
}
// The nine kept rows after n rows: the last nine of (kept rows, chunk). grid HC, 256 threads of eight columns.
static __global__ void k_ple_keep(const bf16* __restrict__ cin, bf16* hist, int n) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int LD = HH / 8;
    const uint4* C = reinterpret_cast<const uint4*>(cin) + g;
    uint4 *K = reinterpret_cast<uint4*>(hist) + g, h[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) h[i] = n + i < 9 ? K[size_t(n + i) * LD] : C[size_t(n + i - 9) * LD];
#pragma unroll
    for (int i = 0; i < 9; ++i) K[size_t(i) * LD] = h[i];
}

// Rows [off, off + n) of the chunk: one sequence, in the order of its tokens.
static void part(const PLEW& e, State& state, Scratch& s, int off, int n, cudaStream_t st) {
    if (n <= 0) return;
    const size_t r = size_t(off) * HH;
    bf16* hist = state.ple_hist + size_t(s.h_slot[off]) * 9 * HH;
    ++tiles.calls;
    const int own = off < split ? min(n, split - off) : 0, rest = n - own;  // rows of full blocks, then a tail
    if (own) {
        x12::require(off % PASS_BLOCK == 0 && own % PASS_BLOCK == 0, "QE_PLE_HALF: a chunk that starts or ends inside a full block");
        ++halves.calls;
        k_ple_tile<<<dim3(HC, 512 / ROWS - (tiles.fault == 2 && !rest), own / PASS_BLOCK), 256, 0, st>>>(s.pcin + r, s.pgated + r, s.S + r, e.conv, hist, n, 512 * g_rank);
    }
    const int grid = (rest + ROWS - 1) / ROWS - (tiles.fault == 2 && rest);
    if (grid) k_ple_tile<<<dim3(HC, grid), 256, 0, st>>>(s.pcin + r, s.pgated + r, s.S + r, e.conv, hist, n, own);
    if (tiles.fault != 1) k_ple_keep<<<HC, 256, 0, st>>>(s.pcin + r, hist, n);
    CK(cudaGetLastError());
}
// The chunks of the forward: those of pf_ple_cut, else one per sequence.
static void parts(const PLEW& e, State& state, Scratch& s, int T, cudaStream_t st) {
    if (s.pf_cut || s.pack_cuts) return pf_ple_cut(e, state, s, T, st);
    for (int b = 0; b < BMAX && s.h_seg[3 * b + 1]; ++b) part(e, state, s, s.h_seg[3 * b], s.h_seg[3 * b + 1], st);
}
// Key, value and gate on the rows of this machine, then the nine rows that the other one needs.
static void inputs(const PLEW& e, Scratch& s, int T, cudaStream_t st) {
    hc_ranges(T, [&](int t, int n, bool shard) {
        const size_t r = size_t(t) * HH, x = size_t(t) * H;
        const int plan = x12::tail_plan;
        if (shard) x12::tail_plan = PASS_BLOCK;
        x12_gemm_any(e.key, s.pemb + x, H, s.pk + r, HH, n, st);
        x12_gemm_any(e.val, s.pemb + x, H, s.pv + x, H, n, st);
        x12::tail_plan = plan;
        k_ple_gate<<<dim3(HC, n), 256, 0, st>>>(s.pk + r, s.pv + x, s.S + r, e.nk, e.nq, e.nc, s.pgated + r, s.pcin + r, EPS);
        CK(cudaGetLastError());
    });
    if (halves.fault == 1) return;
    const size_t nine = size_t(9) * HH, last = size_t(512 - 9 - (halves.fault == 2)) * HH;
    NC(ncclGroupStart());
    for (int t = 0; t < split; t += PASS_BLOCK) {
        bf16* a = s.pcin + size_t(t) * HH + last;
        hc_send_recv(a, nine, a + size_t(512) * HH, nine, st, g_comm);
    }
    NC(ncclGroupEnd());
}
static void half(const PLEW& e, State& state, Scratch& s, int T, cudaStream_t st) {
    inputs(e, s, T, st);
    mark(0, s, T, st); parts(e, state, s, T, st); mark(1, s, T, st); mark(2, s, T, st);
}
// Judged at the start and again on the values that a running server is asked to take
static const char* refused(int tile = tiles.mode, int half = halves.mode, int late = pf_late) {
    if (half && !tile) return "QE_PLE_HALF needs QE_PLE_TILES";
    if (half && (g_world != 2 || g_no_comm || !g_hc_rows || PASS_BLOCK != 1024)) return "QE_PLE_HALF needs two ranks and QE_HC_ROWS";
    if (half && g_gemm_rows >= PASS_BLOCK) return "QE_PLE_HALF needs QE_GEMM_ROWS below 1024";
    if (half && (g_v15_check || g_v15_dump)) return "QE_PLE_HALF needs QE_V15_CHECK=0 and no QE_V15_DUMP";
    if (tile && (HH % 2048 || pf_sp || late)) return "QE_PLE_TILES needs QE_PF_S_PIPE=0 and QE_PF_LATE_WAIT=0";
    return nullptr;
}
static void layer(const Model& m, State& state, int T, Scratch& s, cudaStream_t st);
}

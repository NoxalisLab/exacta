// QE_MTP_HALF=1 (default 0): the prompt of the draft layer, each machine on its own 512 rows of every full block, up to the input of the attention.
//   The target already computes the last hidden state by halves. Today it is gathered (four streams), then both machines compute embedding, norms,
//   the two projections and the mixer of the draft layer on every row. Here S stays by halves, each machine computes its rows and the mixed input u is
//   gathered instead: a quarter of the bytes and half of the work. fc_e keeps the plan of 1,024 rows (PfPlan); fc_h has four rows per token, so a half
//   is two whole blocks of 1,024; the mixer is the one of the other layers on a half. Same words. The projection of the attention and what it
//   stores are not touched (QE_MTP_KV): every machine needs every row there, for its own heads.
//   The last hidden row of a prompt goes to both machines: the drafts and a cloned prompt start from it. Memory: none.
// QE_MTP_HALF=2: today's launches first on a completed copy, then the halves with the rows of the other machine filled with NaN: u is compared word by word
//   on every row, and so are the rows that the draft layer receives and the last hidden row; the reference is taken from the output of the target. A difference stops the rank with code 3. The checks that compare hidden rows (QE_COMMON_PASS=2,
//   QE_PASS_POUR=2, QE_PREFIX_CHECK, QE_PACK_*=2) complete their copies first: they compare as many rows as before.
// QE_MTP_HALF_FAULT (needs mode 2): 1 u of the last block is not exchanged, 2 the last hidden row is not.
//   A chunk read as whole is compared between the two machines, all its rows: a block by halves that is taken for a whole one is seen here, and nowhere else (the drafts
//   get worse, the tokens stay right, and both sides of the other comparisons would read the same wrong rows). QE_MTP_HALF_LOST=1 (needs mode 2), planted fault: the first block of each pass is taken for a whole one.
// QE_MTP_TIME=1 (default 0, diagnosis): duration on the GPU of the exchange at the end of the target pass, of the copies, of the part before the attention input and of
//   that input, one line per chunk of the draft layer. The host waits for it.
#pragma once
#include <iterator>
#include <set>
#include <vector>
namespace mtp_half {
static retile::Trial trial("QE_MTP_HALF");
static int timing = retile::pf_flag("QE_MTP_TIME"), lost = retile::pf_flag("QE_MTP_HALF_LOST");
static long long losses = 0, wholes = 0;  // blocks whose state the fault has lost; chunks compared between the machines because they are read as whole
static void whole_check(const bf16* h, int T, cudaStream_t st);
static bool serving = false;              // a prompt read by prefill_prompt: the readers of S are known
static std::set<const bf16*> blocks;      // first row of every full block of S that is by halves; blocks never overlap
static int rows = 0;                      // rows of the chunk at work, all by halves; 0: whole on both machines

struct Serving {
    bool saved = serving;
    explicit Serving(bool on) { serving = on; }
    ~Serving() { serving = saved; }
};
static std::set<const bf16*>::iterator first_of(const bf16* a) {  // first block with a row at a or after it
    auto i = blocks.lower_bound(a);
    if (i != blocks.begin() && *std::prev(i) + size_t(PASS_BLOCK) * HH > a) --i;
    return i;
}
static void written(const bf16* a, size_t n) { if (n) blocks.erase(first_of(a), blocks.lower_bound(a + n * HH)); }  // rows [a, a + n) are new, whole
static bool by_halves(const bf16* a) { return blocks.count(a) != 0; }

// k: 0 before the exchange that ends the target pass, 4 after it, 5 before the copies of the chunk, 1 before the draft layer, 2 before its attention input, 3 at its end
static void mark(int k, const Scratch& s, cudaStream_t st, int T = 0) {
    if (!timing || !s.prompt || !serving) return;
    static cudaEvent_t e[6] = {};
    static bool passed = false;
    if (!e[k]) CK(cudaEventCreate(&e[k]));
    CK(cudaEventRecord(e[k], st));
    if (k == 4) passed = true;
    if (k != 3) return;
    float gather = 0, copies, front, input;
    CK(cudaEventSynchronize(e[3]));
    if (passed) CK(cudaEventElapsedTime(&gather, e[0], e[4]));
    CK(cudaEventElapsedTime(&copies, e[5], e[1])); CK(cudaEventElapsedTime(&front, e[1], e[2])); CK(cudaEventElapsedTime(&input, e[2], e[3]));
    fprintf(stderr, "rank %d MTP_TIME rows=%d half=%d gather_us=%.1f copies_us=%.1f front_us=%.1f input_us=%.1f\n", g_rank, T, int(rows != 0),
            gather * 1000, copies * 1000, front * 1000, input * 1000);
    passed = false;
}

static void complete(bf16* p, int n, int ld, cudaStream_t st, int skip = 0) {  // both halves of the full blocks of rows [0, n)
    const size_t half = size_t(512) * ld;
    NC(ncclGroupStart());
    for (int t = 0; t + PASS_BLOCK * (1 + skip) <= n; t += PASS_BLOCK) { bf16* a = p + size_t(t) * ld; hc_send_recv(a, half, a + half, half, st, g_comm); }
    NC(ncclGroupEnd());
}
static void hide(bf16* p, int n, int ld, cudaStream_t st) {  // NaN in the rows of the other machine
    for (int t = 512 * (1 - g_rank); t < n; t += PASS_BLOCK) CK(cudaMemsetAsync(p + size_t(t) * ld, 0xff, size_t(512) * ld * 2, st));
}

// Blocks by halves among rows [a, a + n), as offsets in rows. Each must be inside.
static std::vector<int> among(const bf16* a, int n) {
    std::vector<int> at;
    for (auto i = first_of(a); i != blocks.end() && *i < a + size_t(n) * HH; ++i) {
        const ptrdiff_t d = *i - a;
        x12::require(d >= 0 && d % (ptrdiff_t(PASS_BLOCK) * HH) == 0 && d / HH + PASS_BLOCK <= n, "QE_MTP_HALF: a chunk that starts or ends inside a full block");
        at.push_back(int(d / HH));
    }
    return at;
}
// A replay writes the front of the scratch: what later members read keeps its state.
struct Keep_blocks {
    std::set<const bf16*> saved = blocks;
    ~Keep_blocks() { blocks = saved; }
    void hide_as(bf16* p, int n, cudaStream_t st) { blocks = saved; for (int t : among(p, n)) hide(p + size_t(t) * HH, PASS_BLOCK, HH, st); }
};
// End of the target forward: true if S stays by halves, else the caller gathers it as today.
static bool keep(const Scratch& s, int T, cudaStream_t st) {
    if (!s.prompt) return false;
    mark(0, s, st);
    written(s.S, pass_wide() ? g_pass->rows : T);  // before anything else: a pass of tails alone also ends older blocks
    const int n = !trial.mode || !serving || !g_hc_active ? 0 : pass_wide() ? g_pass->full : T / PASS_BLOCK * PASS_BLOCK;
    if (!n) hc_gather(s.S, T, HH, st);
    for (int t = 0; t < n; t += PASS_BLOCK) blocks.insert(s.S + size_t(t) * HH);
    if (n && trial.mode == 2) hide(s.S, n, HH, st);  // what nobody may read
    if (n && lost) { blocks.erase(s.S); ++losses; }
    mark(4, s, st);
    return true;
}
// p holds a copy of rows [S, S + n): complete those that S has by halves
static void complete_as(bf16* p, const bf16* S, int n, cudaStream_t st) {
    for (int t : among(S, n)) complete(p + size_t(t) * HH, PASS_BLOCK, HH, st);
}
// Rows [h, h + T) of the hidden state, about to be read as one chunk: T if all are by halves, else 0 and all are whole.
static int find(const bf16* h, int T, cudaStream_t st) {
    if (int(among(h, T).size()) * PASS_BLOCK == T) return T;
    complete_as(const_cast<bf16*>(h), h, T, st);  // full blocks and a tail in one chunk (no prefix cache): as today
    written(h, T);
    return 0;
}
static bf16* origin = nullptr;  // mode 2: whole rows of the chunk at work, taken from the output of the target before the copies of this option
struct Use {
    int saved = rows; bf16* outer = origin; cudaStream_t st;
    Use(const bf16* h, int T, cudaStream_t st) : st(st) {
        rows = find(h, T, st); origin = nullptr;
        if (trial.mode != 2) return;
        if (!rows) { whole_check(h, T, st); return; }
        CK(cudaMallocAsync((void**)&origin, size_t(T) * HH * 2, st));
        CK(cudaMemcpyAsync(origin, h, size_t(T) * HH * 2, cudaMemcpyDeviceToDevice, st));
        complete(origin, T, HH, st);
    }
    ~Use() { if (origin) CK(cudaFreeAsync(origin, st)); origin = outer; rows = saved; }
};
static bool copy(bf16* to, const bf16* from, int T, cudaStream_t st) {  // the rows of this machine
    if (!rows) return false;
    x12::require(rows == T, "QE_MTP_HALF: rows of a copy");
    const size_t own = size_t(512) * g_rank * HH, half = size_t(512) * HH * 2;
    CK(cudaMemcpy2DAsync(to + own, 2 * half, from + own, 2 * half, half, T / PASS_BLOCK, cudaMemcpyDeviceToDevice, st));
    return true;
}
static bf16* whole_copy(const bf16* h, int T, cudaStream_t st) {
    if (!rows) return nullptr;
    bf16* p; CK(cudaMallocAsync((void**)&p, size_t(T) * HH * 2, st));
    copy(p, h, T, st); complete(p, T, HH, st);
    return p;
}
static const char* refused(int mode = trial.mode, int late = pf_late, int comm2 = pf_comm2) {
    if (!mode) return lost ? "QE_MTP_HALF_LOST needs QE_MTP_HALF=2" : nullptr;
    if (g_world != 2 || g_no_comm || !g_hc_rows) return "QE_MTP_HALF needs two ranks and QE_HC_ROWS";
    if (pf_sp || late || comm2) return "QE_MTP_HALF needs QE_PF_S_PIPE=0, QE_PF_LATE_WAIT=0 and QE_PF_COMM2=0";
    if (g_v15_check || g_v15_dump) return "QE_MTP_HALF needs QE_V15_CHECK=0 and no QE_V15_DUMP";
    if (lost && mode != 2) return "QE_MTP_HALF_LOST needs QE_MTP_HALF=2";
    if (g_gemm_rows >= PASS_BLOCK) return "QE_MTP_HALF needs QE_GEMM_ROWS below 1024";
    if (g_sat_rows == 1) return "QE_MTP_HALF needs QE_SAT_MTP_ROWS above 1: the draft layer does not read the prompt";
    if (!g_sat_rows || !g_mtp_cache_only) return "QE_MTP_HALF needs budgeted drafts (QE_SAT_MTP) and QE_MTP_CACHE_ONLY=1";
    return nullptr;
}
static bool layer(const Model& m, State& state, Scratch& s, int T, cudaStream_t st, bool cache_only, bool fast);
static void last_row(bf16* to, const bf16* hidden, int T, cudaStream_t st);
static int end();
}

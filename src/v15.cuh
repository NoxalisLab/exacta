// QE_V15=1: the v15 arithmetic of spec/v15/arithmetic.md while a prompt is read. Default 0: nothing of this file runs, every word is that of v14.
//   Three operations change, in the layers of the target model only: products by a weight matrix (escaped weights in their place before the
//   product, v15/place15.cuh and hc15.cuh), the recurrence (v15/gdn15.cuh) and the attention (v15/att15.cuh). Everything else runs the
//   kernels of v14: norms, convolution, indexer, choice and sum of the experts, PLE, last mixer, head, draft layer.
//   A forward is read in v15 when its launch plan has more than 64 rows (Scratch::v15, set by forward()): whole blocks, and tails of 65 to
//   1,023 rows, alone, joined, poured or split between the ranks. Shorter tails, decoding and the check of the drafts keep v14.
// QE_V15_INDEX=1 (needs QE_V15): scores of the indexer in matrix units and an ascending list of groups (v15/index15.cuh). Other words again.
// QE_V15_CHECK=1 (needs QE_V15): after the warm-up, every kernel against the CPU reference, with the weights of all the layers (v15/check15.cuh).
// QE_V15_DUMP=folder (needs QE_V15): inputs and outputs of the three operations in some layers, for the independent reference (v15/dump15.cuh).
// Both ranks must agree (handshake). The options are fixed at the start: the prefix cache of a process never mixes two arithmetics.
#pragma once
#pragma push_macro("PDL_LINE_OFS")
#undef PDL_LINE_OFS
#define PDL_LINE_OFS 250000  // launch numbers of their own (QE_PDL_LINES)
#include "v15/att15.cuh"
#include "v15/gdn15.cuh"
#include "v15/index15.cuh"
#include "v15/ref/dots.hpp"

static int v15_env(const char* n, int hi) {
    const char* e = getenv(n);
    if (!e || !strcmp(e, "0")) return 0;
    char* end; const long v = strtol(e, &end, 10);
    if (*end || end == e || v < 1 || v > hi) { fprintf(stderr, "%s=%s: 0 to %d\n", n, e, hi); exit(2); }
    return int(v);
}
static const int g_v15 = v15_env("QE_V15", 1), g_v15_index = v15_env("QE_V15_INDEX", 1), g_v15_check = v15_env("QE_V15_CHECK", 1);
static const char* g_v15_dump = getenv("QE_V15_DUMP") && *getenv("QE_V15_DUMP") ? getenv("QE_V15_DUMP") : nullptr;
// Rows x layers read in v15, by operation; rows x layers of the indexer; rows of forwards read in v15 and in v14; launches of the indexer.
static struct { unsigned long long layers, attention, recurrence, index, rows, rows14, index_runs; } g_v15_run;
static LayerW v15_layers[NL];
#include "v15/dump15.cuh"

static bool v15_reads(const Scratch& s, int T) {
    const bool yes = g_v15 && s.prompt && x12::plan_rows(T) > 64;
    if (g_v15 && s.prompt) (yes ? g_v15_run.rows : g_v15_run.rows14) += T;
    return yes;
}
static const uint8_t* v15_final;  // the final mixer keeps v14 (spec 3.1)
[[noreturn]] static void v15_missing(const std::string& what) { fprintf(stderr, "FATAL: rank %d QE_V15: no v15 weights for %s\n", g_rank, what.c_str()); fflush(stderr); _exit(2); }
// v15 kernels for this mixer? Any other mixer of a v15 pass must have its whole weights: never a launch without them. The warm-up reads a whole prompt, so a mistake stops the start.
static bool v15_mixer(const HCW& w, const Scratch& s) {
    if (!s.v15 || w.up.sm == v15_final) return false;
    if (!w.up.dec || !w.down.dec) v15_missing("a mixer read in v15");
    return true;
}
static const LayerW& v15_layer(const Model& m, int l, const Scratch& s, int T) {
    if (!s.v15) return m.L[l];
    g_v15_run.layers += T;
    return v15_layers[l];
}
static void v15_attention(int l, State& state, Scratch& s, int T, int LD, cudaStream_t st) {
    pdl_launch((v15::k15_att<2, false, 16>), dim3(NKV(), (T + 1) / 2), 256, 0, st, s.qbuf, state.kv[l], s.pos, s.isel, s.slot, MAXLEN, s.gate + 256, LD, s.attn, (v15::AttPart*)nullptr, T, 0);
    v15_dump_attention(l, state, s, T, LD, MAXLEN / IDX_R);
    g_v15_run.attention += T;
}
static void v15_recurrence(int l, State& state, Scratch& s, const float* qk, const float* ab, int T, cudaStream_t st) {
    v15_dump_state(l, "s0", state, s, T, st);
    pdl_launch(v15::k15_gdn_rec<2>, dim3(VH(), 4, gdn_grid_segments(s, st)), 64, 0, st, s.xc, qk, ab, state.gdn[l], s.o, KH(), s.seg, 0);
    v15_dump_state(l, "s1", state, s, T, st);
    v15_dump_rows(l, "xc", s.xc, T, GCH()); v15_dump_rows(l, "qk", qk, T, 2 * KH() * 128); v15_dump_rows(l, "ab", ab, T, VH() * 2); v15_dump_rows(l, "o", s.o, T, VH() * 128);
    g_v15_run.recurrence += T;
}
// Scores and choice of n rows, one launch per run of rows of one sequence.
static void v15_index(const bf16* q, const bf16* kc, const int* pos, const int* h_pos, const int* h_slot, float* scores, int* sel, int maxV, int n, cudaStream_t st) {
    for (int a = 0, b; a < n; a = b) {
        int np = 0;
        for (b = a; b < n && h_slot[b] == h_slot[a]; ++b) np = std::max(np, h_pos[b] + 1);
        if (np <= IDX_DENSE_MAX) continue;
        pdl_launch(v15::k15_idx_score, dim3((np / IDX_R + 127) / 128, (b - a + 15) / 16), 128, 0, st, q + size_t(a) * IDX_HQ * IDX_D, kc + size_t(h_slot[a]) * maxV * IDX_D, scores + size_t(a) * maxV, maxV, np / IDX_R, b - a);
        ++g_v15_run.index_runs;
    }
    pdl_launch(v15::k15_idx_topk, n, 1024, 0, st, scores, pos, sel, maxV);
    g_v15_run.index += n;
}

__global__ void k15_place(PW W, bf16* out) {  // the escaped weights over the zeros of the unpacked matrix
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < W.rows) for (int e = W.rp[r]; e < W.rp[r + 1]; e++) out[size_t(r) * W.K + (W.es[e] >> 16)] = __ushort_as_bfloat16(static_cast<unsigned short>(W.es[e]));
}
// The step of the matrix units (spec 2.2) on this GPU against the CPU definition: 128 chains of 8 steps per warp, wide exponents and zeros.
__global__ void k15_sign(const unsigned* __restrict__ x, const unsigned* __restrict__ w, float* __restrict__ y) {
    const int lane = threadIdx.x % 32, g = lane / 4, h = lane % 4, c = blockIdx.x;  // block c: vectors x[16 c ..], w[8 c ..] of 64 pairs, results y[c][16][8]
    v15::Acc a{};
    x += size_t(c) * 16 * 64; w += size_t(c) * 8 * 64; y += size_t(c) * 128;
    for (int k = h; k < 64; k += 8) v15::mma(a, x[g * 64 + k], x[(g + 8) * 64 + k], x[g * 64 + k + 4], x[(g + 8) * 64 + k + 4], w[g * 64 + k], w[g * 64 + k + 4]);
    y[g * 8 + 2 * h] = a.v[0]; y[g * 8 + 2 * h + 1] = a.v[1]; y[(g + 8) * 8 + 2 * h] = a.v[2]; y[(g + 8) * 8 + 2 * h + 1] = a.v[3];
}
static bool v15_signature() {
    constexpr int C = 64; std::vector<uint16_t> x(size_t(C) * 16 * 128), w(size_t(C) * 8 * 128);
    unsigned long long z = 15; auto rnd = [&] { z = z * 6364136223846793005ull + 1442695040888963407ull; return unsigned(z >> 33); };
    for (auto* v : {&x, &w}) for (auto& h : *v) h = rnd() % 16 ? uint16_t((rnd() & 0x807f) | (127 - 20 + rnd() % 40) << 7) : 0;
    unsigned *dx, *dw; float* dy; CK(cudaMalloc(&dx, x.size() * 2)); CK(cudaMalloc(&dw, w.size() * 2)); CK(cudaMalloc(&dy, size_t(C) * 512));
    CK(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice));
    k15_sign<<<C, 32>>>(dx, dw, dy); CK(cudaGetLastError());
    std::vector<float> y(size_t(C) * 128); CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaFree(dx)); CK(cudaFree(dw)); CK(cudaFree(dy));
    size_t wrong = 0;
    for (int c = 0; c < C; c++) for (int r = 0; r < 16; r++) for (int n = 0; n < 8; n++)
        wrong += v15::bits(y[(size_t(c) * 16 + r) * 8 + n]) != v15::bits(v15::chaine(&x[(size_t(c) * 16 + r) * 128], &w[(size_t(c) * 8 + n) * 128], 128));
    fprintf(stderr, "rank %d V15 signature: %zu words, %zu different\n", g_rank, y.size(), wrong);
    return !wrong;
}
// Weights of the prompt layers. Dense matrices: whole BF16, escapes included, no list left. Experts: the packed weights stay, cards are added.
static void v15_prepare(const Model& m) {
    if (!g_v15) return;
    if (!v15_signature()) { fprintf(stderr, "FATAL: rank %d QE_V15: the matrix units of this GPU or driver do not follow the contract\n", g_rank); fflush(stderr); _exit(2); }
    size_t whole = 0, cards = 0, entries = 0, rest = 0; int most = 0;
    auto each_dense = [](LayerW& w, auto f) {
        for (PW* p : {&w.router, &w.sgu, &w.sdown, &w.peer_gu, &w.peer_down, &w.ahc.down, &w.ahc.up, &w.mhc.down, &w.mhc.up}) f(*p);
        if (w.full) { f(w.qvk); f(w.o); } else { f(w.gin); f(w.out); }
    };
    for (int l = 0; l < NL; l++) { v15_layers[l] = m.L[l]; each_dense(v15_layers[l], [&](PW& p) { most = std::max(most, p.rows); }); }
    int* none; CK(cudaMalloc(&none, size_t(most + 1) * 4)); CK(cudaMemset(none, 0, size_t(most + 1) * 4));
    auto dense = [&](PW& p) {
        if (!p.rows) return;
        const size_t n = size_t(p.rows) * p.K; bf16* d; CK(cudaMalloc(&d, n * 2)); whole += n * 2;
        k_x12_decode<<<unsigned((n / 8 + 255) / 256), 256>>>(p, reinterpret_cast<uint4*>(d)); CK(cudaGetLastError());
        k15_place<<<(p.rows + 255) / 256, 256>>>(p, d); CK(cudaGetLastError());
        p.dec = d; p.rp = none;
    };
    auto packed = [&](PW& p) {
        x12::require(p.rows % 64 == 0 && p.K % 64 == 0, "v15 cards: tiles of 64 x 64");
        std::vector<int> rp(p.rows + 1); CK(cudaMemcpy(rp.data(), p.rp, rp.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<uint32_t> es(rp[p.rows]); if (!es.empty()) CK(cudaMemcpy(es.data(), p.es, es.size() * 4, cudaMemcpyDeviceToHost));
        const size_t tiles = size_t(p.rows / 64) * (p.K / 64);
        std::vector<uint4> card(tiles, uint4{0, 0, 0, 0}); std::vector<unsigned> more;
        auto each = [&](auto f) { for (int r = 0; r < p.rows; r++) for (int e = rp[r]; e < rp[r + 1]; e++) { const unsigned c = es[e] >> 16; f(card[size_t(r / 64) * (p.K / 64) + c / 64], unsigned(r % 64) << 22 | (c % 64) << 16 | (es[e] & 0xffff)); } };
        each([](uint4& a, unsigned) { a.x++; });
        for (auto& a : card) { a.y = unsigned(4 * tiles + more.size()); if (a.x > 2) { rest += a.x - 2; more.resize(more.size() + a.x - 2); } a.x = 0; }
        each([&](uint4& a, unsigned v) { if (a.x == 0) a.z = v; else if (a.x == 1) a.w = v; else more[a.y - 4 * tiles + a.x - 2] = v; a.x++; entries++; });
        char* d; CK(cudaMalloc(&d, tiles * 16 + more.size() * 4 + 16)); cards += tiles * 16 + more.size() * 4;
        CK(cudaMemcpy(d, card.data(), tiles * 16, cudaMemcpyHostToDevice)); if (!more.empty()) CK(cudaMemcpy(d + tiles * 16, more.data(), more.size() * 4, cudaMemcpyHostToDevice));
        p.dec = reinterpret_cast<const bf16*>(d);
    };
    for (int l = 0; l < NL; l++) { each_dense(v15_layers[l], dense); packed(v15_layers[l].gu); packed(v15_layers[l].down); }
    CK(cudaDeviceSynchronize());
    v15_final = m.final_hc.up.sm; size_t ready = 0;
    for (int l = 0; l < NL; l++) {  // every matrix that a layer reads in v15
        LayerW& w = v15_layers[l]; const std::string at = " of layer " + std::to_string(l);
        auto has = [&](const PW& p, const char* name, bool may_be_empty = false) { if (!p.rows && may_be_empty) return; if (!p.rows || !p.K || !p.sm || !p.dec) v15_missing(name + at); ready++; };
        has(w.ahc.down, "attn_hc_down"); has(w.ahc.up, "attn_hc_up"); has(w.mhc.down, "mlp_hc_down"); has(w.mhc.up, "mlp_hc_up"); has(w.router, "router"); has(w.sgu, "shared_up"); has(w.sdown, "shared_down");
        has(w.peer_gu, "peer_shared_up", true); has(w.peer_down, "peer_shared_down", true); has(w.gu, "experts_up"); has(w.down, "experts_down");
        if (w.full) { has(w.qvk, "qsa_in"); has(w.o, "qsa_out"); } else { has(w.gin, "gdn_in"); has(w.out, "gdn_out"); }
    }
    fprintf(stderr, "rank %d V15 matrices=%zu\n", g_rank, ready);
    fprintf(stderr, "rank %d V15 weights: whole=%.2f GB cards=%.3f GB escapes_of_experts=%zu beyond_two=%zu\n", g_rank, whole / 1e9, cards / 1e9, entries, rest);
    v15_dump_start(m);
}
static bool v15_report() {  // true: something of v15 did not run as it should
    if (!g_v15) return false;
    const auto& r = g_v15_run;
    fprintf(stderr, "rank %d V15 rows=%llu rows_v14=%llu layers=%llu attention=%llu recurrence=%llu index=%llu index_runs=%llu expert_tile_launches=%llu expert_tail_launches=%llu\n",
            g_rank, r.rows, r.rows14, r.layers, r.attention, r.recurrence, r.index, r.index_runs, x12::placed15[0], x12::placed15[1]);
    static_assert(NL % 4 == 0);
    const bool bad = r.layers < r.rows * NL || r.attention * 4 != r.layers || r.recurrence * 4 != r.layers * 3;
    if (bad) fprintf(stderr, "FATAL: rank %d V15: an operation did not read every row\n", g_rank);
    return dump15::end() || bad;
}
#pragma pop_macro("PDL_LINE_OFS")

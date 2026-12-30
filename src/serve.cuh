// Speculative greedy generation and the persistent serving loop.
//
// generate_spec: the MTP head drafts K tokens, the target verifies K+1 tokens in one step and keeps
// the longest matching prefix. Every kernel computes a token the same way whatever the number of
// tokens in the step, so the output is bit-for-bit the target's own greedy sequence.
//
// serve: rank 0 reads requests on stdin and writes results on stdout (line protocol below); the other
// ranks receive each request from rank 0 over a TCP control connection and run the same generation.
// Protocol (one line each, token ids in decimal):
//   in : GEN <id> <max_new> <K> <temperature> <top_k> <top_p> <seed> <n> <tok_1> ... <tok_n>
//        start a generation (one at a time); temperature 0 = greedy
//        CANCEL <id>                                           stop it after the current step
//        PING                                                  -> PONG. An id may be used again once its answer has ended; before that, the second GEN gets "ERR - ..." and is not read
//        SOON <id> / GONE <id>                                 only if READY carries SOON (QE_ANNOUNCE_MS, intake.cuh)
//   out: READY <max_context> [<sequences> [SOON]]              once, when the model is loaded
//        TOK <id> <tok> ...                                    new tokens, after every step
//        END <id> <stop|length|cancel> <generated> <prompt> <prefill_ms> <decode_ms> <cached_tokens>
//        ERR <id> <message>
#pragma once
#include <arpa/inet.h>
#include <climits>
#include <array>
#include <functional>
#include <map>
#include <numeric>
#include <memory>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include "sampling.cuh"
#include "sparse14.cuh"
#include "lwide.cuh"
#include "select32.cuh"
#include "head_count.cuh"
#line 28  // QE_PDL_LINES: sites keep their numbers
#include "depth14.cuh"
#include "intake.cuh"
#include "drawstats.cuh"
#include "rowcost.cuh"
#include "rowfew.hpp"

// Coupled drafts (QE_COUPLED_DRAFTS, off by default). The token of a sampled row does not depend on its draft
// (sampling.cuh), so the draft may be any guess of that token. With QE_COUPLED_DRAFTS=1, requests with
// temperature > 0 and 0 < top_k <= QC (others are unchanged) draw their tokens by the Gumbel-max rule with
// noise keyed by (seed, position, token id), and the draft is the argmax of the MTP head's own filtered
// distribution plus the same noise (k_draft_pick): target and head agree far more often than the target
// agrees with the head's argmax. The sampled law is still exactly p and the output is still a function of
// (prompt, parameters, seed) only, but it is ANOTHER function than with the switch off: a seed gives
// different text with and without QE_COUPLED_DRAFTS=1. Every rank must run with the same value.
// QE_COUPLED_DRAFTS=2 (comparison only): tokens drawn by the walk as with the switch off, draft = the walk
// in q with the same uniform; a weak coupling, same outputs as off.
static int g_coupled = getenv("QE_COUPLED_DRAFTS") ? atoi(getenv("QE_COUPLED_DRAFTS")) : 0;
struct DraftBucket { long steps = 0, drafted = 0, accepted = 0, first = 0; };
static const bool g_draft_stats = getenv("QE_DRAFT_STATS") && atoi(getenv("QE_DRAFT_STATS")) != 0;
struct GenStats {
    DraftBucket buckets[3];  // 9-16, 17-32, 33-64 sequences
    long steps = 0, accepted = 0, first = 0, drafted = 0, first_argmax = 0, ng_steps = 0, ng_drafted = 0, ng_accepted = 0;
    double prefill_ms = 0, decode_ms = 0, tv = 0, tm = 0, tc = 0;
};
// QE_DRAFT_STATS=1: request totals and occupied buckets on rank 0 (steps, drafts proposed, drafts accepted, steps whose
// first draft was accepted, steps whose first draft would have been accepted had it been the head's argmax,
// tokens, decode time)
static void draft_stats(const std::string& id, const GenStats& gs, size_t tokens, float temperature) {
    if (!g_draft_stats || g_rank != 0) return;
    fprintf(stderr, "DSTAT %s T %.3g steps %ld drafted %ld accepted %ld first %ld first_argmax %ld tokens %zu decode_ms %.1f ngram_steps %ld ngram_drafted %ld ngram_accepted %ld\n", id.c_str(), temperature,
            gs.steps, gs.drafted, gs.accepted, gs.first, gs.first_argmax, tokens, gs.decode_ms, gs.ng_steps, gs.ng_drafted, gs.ng_accepted);
    for (int i = 0; i < 3; ++i) {
        const auto& b = gs.buckets[i];
        if (b.steps) fprintf(stderr, "DSTAT_BUCKET %s running %d steps %ld drafted %ld accepted %ld first %ld\n",
                             id.c_str(), 16 << i, b.steps, b.drafted, b.accepted, b.first);
    }
}

// Sampled next tokens of rows t0 .. t0+n-1 (drafts[i] = proposed token for row i, or -1).
// Returns {token, accepted} per row; identical on every GPU (see sampling.cuh).
static int* g_samp = nullptr; static int* g_samp_h = nullptr;
// q of sampled drafts for the rows of a sampling launch (device copies, QC entries per row)
static int *g_qn = nullptr, *g_qt = nullptr; static float* g_qp = nullptr; static QD* g_qh = nullptr;
static bool upload_q(const QD* qd, int n, cudaStream_t st) {
    bool any = false;
    for (int i = 0; i < n && qd; i++) any |= qd[i].n > 0;
    if (!any) return false;
    if (!g_qn) { CK(cudaMalloc(&g_qn, DMAX * 4)); CK(cudaMalloc(&g_qt, DMAX * QC * 4)); CK(cudaMalloc(&g_qp, DMAX * QC * 4)); CK(cudaMallocHost(&g_qh, DMAX * sizeof(QD))); }
    static int hn[DMAX_CAP]; static int ht[DMAX_CAP * QC]; static float hp[DMAX_CAP * QC];
    for (int i = 0; i < n; i++) { hn[i] = qd[i].n; for (int k = 0; k < qd[i].n; k++) { ht[i * QC + k] = qd[i].tok[k]; hp[i * QC + k] = qd[i].p[k]; } }
    CK(cudaMemcpyAsync(g_qn, hn, n * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(g_qt, ht, (size_t)n * QC * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(g_qp, hp, (size_t)n * QC * 4, cudaMemcpyHostToDevice, st));
    return true;
}
template<bool Trace = false>
static std::vector<std::pair<int, int>> sample_rows(Scratch& s, int t0, int n, const SampleParams& sp, const int* drafts,
                                                    int pos0, cudaStream_t st, const QD* qd = nullptr) {
    if (!g_samp) { CK(cudaMalloc(&g_samp, 4 * MAXT * 4)); CK(cudaMallocHost(&g_samp_h, 4 * MAXT * 4)); }
    const bool hq = upload_q(qd, n, st);
    refine(s, t0, n, sp.top_k > 0 ? std::min(sp.top_k, SAMPLE_CAND) : 0, st);
    const float* g = s.logits + (size_t)t0 * VL();
    if (g_world > 1) { NC(ncclAllGather(g, s.glog, (size_t)n * VL(), ncclFloat, g_comm, st)); g = s.glog; }
    int* h = g_samp_h;
    for (int i = 0; i < n; i++) { h[2 * MAXT + i] = drafts ? drafts[i] : -1; h[3 * MAXT + i] = pos0 + i; }
    CK(cudaMemcpyAsync(g_samp + 2 * MAXT, h + 2 * MAXT, 2 * MAXT * 4, cudaMemcpyHostToDevice, st));
    k_sample<<<n, 1024, 0, st>>>(g, n, VL(), sp, g_samp + 2 * MAXT, g_samp + 3 * MAXT, g_samp, nullptr,
                                 hq ? g_qn : nullptr, hq ? g_qt : nullptr, hq ? g_qp : nullptr, g_coupled == 1);
    CK(cudaMemcpyAsync(h, g_samp, 2 * n * 4, cudaMemcpyDeviceToHost, st));
    if constexpr (Trace) if (pass_trace::log->cur) CK(cudaEventRecord(pass_trace::log->cur->sel, st));
#line 95
    CK(cudaStreamSynchronize(st));
    std::vector<std::pair<int, int>> r(n);
    for (int i = 0; i < n; i++) r[i] = {h[2 * i], h[2 * i + 1]};
    if (s.chk && s.lazy) {  // QE_LAZY_CHECK: the same draw on the full head's rows
        const float* g2 = s.chk + (size_t)t0 * VL();
        if (g_world > 1) { NC(ncclAllGather(g2, s.glog, (size_t)n * VL(), ncclFloat, g_comm, st)); g2 = s.glog; }
        k_sample<<<n, 1024, 0, st>>>(g2, n, VL(), sp, g_samp + 2 * MAXT, g_samp + 3 * MAXT, g_samp, nullptr,
                                     hq ? g_qn : nullptr, hq ? g_qt : nullptr, hq ? g_qp : nullptr, g_coupled == 1);  // the rule in use
        CK(cudaMemcpyAsync(h, g_samp, 2 * n * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int i = 0; i < n; i++)
            if (h[2 * i] != r[i].first || h[2 * i + 1] != r[i].second) {
                fprintf(stderr, "rank %d QE_LAZY_CHECK FAILED: sampled row %d: %d/%d, full head %d/%d\n", g_rank, t0 + i, r[i].first, r[i].second, h[2 * i], h[2 * i + 1]);
                exit(3);
            }
        g_chk_tokens += n;
    }
    return r;
}

// Sampling of several sequences of a shared step in one exchange and one launch: rows 0 .. r-1 with
// their own parameters, drafts and positions (rows of greedy sequences have temperature 0: skipped).
// QE_SPARSE_BATCH=1 (default): shared steps of sampled sequences with one selection rule use the compact sampler too.
static const int g_sparse_batch = getenv("QE_SPARSE_BATCH") ? atoi(getenv("QE_SPARSE_BATCH")) : 1;
static int* g_bs = nullptr; static int* g_bs_h = nullptr; static SampleParams *g_bsp = nullptr, *g_bsp_h = nullptr;
static std::vector<std::pair<int, int>> sample_batch(Scratch& s, int r, const std::vector<SampleParams>& sp,
                                                     const std::vector<int>& drafts, const std::vector<int>& pos, cudaStream_t st,
                                                     const QD* qd, bool solo, bool one_pass = false) {
    if (!g_bs) {
        CK(cudaMalloc(&g_bs, 4 * DMAX * 4)); CK(cudaMallocHost(&g_bs_h, 4 * DMAX * 4));
        CK(cudaMalloc(&g_bsp, DMAX * sizeof(SampleParams))); CK(cudaMallocHost(&g_bsp_h, DMAX * sizeof(SampleParams)));
    }
    const bool hq = upload_q(qd, r, st);
    int* h = g_bs_h;
    const int pitch = s.plain_decode ? BMAX : DMAX;
    for (int i = 0; i < r; i++) { h[2 * pitch + i] = drafts[i]; h[3 * pitch + i] = pos[i]; g_bsp_h[i] = sp[i]; }
    CK(cudaMemcpyAsync(g_bs + 2 * pitch, h + 2 * pitch, 2 * pitch * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(g_bsp, g_bsp_h, r * sizeof(SampleParams), cudaMemcpyHostToDevice, st));
    // solo: one sampled sequence; otherwise (QE_SPARSE_BATCH, default 1) every row of the step is a sampled row whose
    // survivors come from the same refine pass (one selection rule for the whole step): the union index then covers
    // every row, with mask bit = row, exactly as for a solo sequence of r rows.
    bool rows_ok = r <= HEAD_ROWS;
    for (int i = 0; i < r && rows_ok; i++)
        rows_ok = sp[i].top_k >= 2 && sp[i].top_k <= std::min(QC, g_lazy_kmax) && sp[i].temperature >= 0.05f && sp[i].temperature <= 5.f;
    const bool narrow=(solo || (g_sparse_batch && one_pass)) && sparse_mode && s.lazy && g_world==2 && !g_no_comm && rows_ok;
    bool dense = !narrow && g_dense_sample && !s.lazy && g_world == 2 && !g_no_comm;
    for (int i = 0; i < r && dense; i++) dense = sp[i].temperature <= 0.f || (sp[i].top_k >= 1 && sp[i].top_k <= QC);
    if (dense) {
        if (!sparse_send) CK(cudaMalloc(&sparse_send, DMAX * 64 * sizeof(float)));
        if (!dense_keys) CK(cudaMalloc(&dense_keys, (size_t)DMAX * DENSE_CH * 32 * sizeof(SparseKey)));
        if (g_sel_filter) sel_run(s.logits, g_bsp, sp, r, sparse_send, st);
        else { g_sel_runs[0]++;
#line 142
        dense32_part<<<dim3(DENSE_CH, r), 256, 0, st>>>(s.logits, VL(), g_rank * VL(), g_bsp, dense_keys);
        dense32_merge<<<r, 256, 0, st>>>(dense_keys, g_bsp, g_rank * VL(), sparse_send);
        }
#line 144
        NC(ncclAllGather(sparse_send, s.glog, (size_t)r * 64, ncclFloat, g_comm, st));
        sparse_pick<<<r, 64, 0, st>>>(s.glog, r, g_bsp, g_bs + 2 * pitch, g_bs + 3 * pitch, g_bs,
            hq ? g_qn : nullptr, hq ? g_qt : nullptr, hq ? g_qp : nullptr, g_coupled == 1);
    } else
    if(narrow){
        if(sparse_mode==4) sparse_counts.checked+=r; else sparse_counts.timed+=r;
        if(!sparse_send) CK(cudaMalloc(&sparse_send, DMAX*64*sizeof(float)));
        sparse32<<<r,256,0,st>>>(s.logits,VL(),g_rank*VL(),g_bsp,s.uidx,s.umask,s.ucount,sparse_send);
        NC(ncclAllGather(sparse_send,s.glog,(size_t)r*64,ncclFloat,g_comm,st));
        sparse_pick<<<r,64,0,st>>>(s.glog,r,g_bsp,g_bs+2*pitch,g_bs+3*pitch,g_bs,
            hq?g_qn:nullptr,hq?g_qt:nullptr,hq?g_qp:nullptr,g_coupled==1);
    } else {
    const float* g = s.logits;
    if (g_world > 1) { NC(ncclAllGather(g, s.glog, (size_t)r * VL(), ncclFloat, g_comm, st)); g = s.glog; }
    k_sample<<<r, 1024, 0, st>>>(g, r, VL(), sp[0], g_bs + 2 * pitch, g_bs + 3 * pitch, g_bs, g_bsp,
                                 hq ? g_qn : nullptr, hq ? g_qt : nullptr, hq ? g_qp : nullptr, g_coupled == 1);
    }
    CK(cudaMemcpyAsync(h, g_bs, 2 * r * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    std::vector<std::pair<int, int>> out(r);
    for (int i = 0; i < r; i++) out[i] = {h[2 * i], h[2 * i + 1]};
    if (dense && g_sel_filter) sel_report();
    if (g_head_count) head_count(s, r, sp, st);
#line 165
    if (dense && g_dense_sample == 2) {  // the full sampler on the same rows: same tokens and acceptances
        NC(ncclAllGather(s.logits, s.glog, (size_t)r * VL(), ncclFloat, g_comm, st));
        k_sample<<<r, 1024, 0, st>>>(s.glog, r, VL(), sp[0], g_bs + 2 * pitch, g_bs + 3 * pitch, g_bs, g_bsp,
            hq ? g_qn : nullptr, hq ? g_qt : nullptr, hq ? g_qp : nullptr, g_coupled == 1);
        CK(cudaMemcpyAsync(h, g_bs, 2 * r * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        static long dchk = 0;
        for (int i = 0; i < r; i++) if (sp[i].temperature > 0.f) {
            dchk++;
            if (out[i] != std::make_pair(h[2 * i], h[2 * i + 1])) { fprintf(stderr, "rank %d: dense sample mismatch row %d\n", g_rank, i); exit(3); }
        }
        if (dchk % 20000 < (long)r) fprintf(stderr, "rank %d: dense sample check ok, %ld rows\n", g_rank, dchk);
    }
    if(narrow && sparse_mode==4){
        NC(ncclAllGather(s.logits,s.glog,(size_t)r*VL(),ncclFloat,g_comm,st));
        k_sample<<<r,1024,0,st>>>(s.glog,r,VL(),sp[0],g_bs+2*pitch,g_bs+3*pitch,g_bs,g_bsp,
            hq?g_qn:nullptr,hq?g_qt:nullptr,hq?g_qp:nullptr,g_coupled==1);
        CK(cudaMemcpyAsync(h,g_bs,2*r*4,cudaMemcpyDeviceToHost,st));
        CK(cudaStreamSynchronize(st));
        for(int i=0;i<r;i++) if(out[i]!=std::make_pair(h[2*i],h[2*i+1])){
            fprintf(stderr,"sparse mismatch row %d\n",i); exit(3);
        }
    }
    if (s.chk && s.lazy) {  // QE_LAZY_CHECK: the same draws on the full head's rows
        const float* g2 = s.chk;
        if (g_world > 1) { NC(ncclAllGather(g2, s.glog, (size_t)r * VL(), ncclFloat, g_comm, st)); g2 = s.glog; }
        k_sample<<<r, 1024, 0, st>>>(g2, r, VL(), sp[0], g_bs + 2 * pitch, g_bs + 3 * pitch, g_bs, g_bsp,
                                     hq ? g_qn : nullptr, hq ? g_qt : nullptr, hq ? g_qp : nullptr, g_coupled == 1);  // the rule in use
        CK(cudaMemcpyAsync(h, g_bs, 2 * r * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int i = 0; i < r; i++)
            if (sp[i].temperature > 0.f && (h[2 * i] != out[i].first || h[2 * i + 1] != out[i].second)) {
                fprintf(stderr, "rank %d QE_LAZY_CHECK FAILED: sampled row %d: %d/%d, full head %d/%d\n", g_rank, i, out[i].first, out[i].second, h[2 * i], h[2 * i + 1]);
                exit(3);
            }
        g_chk_tokens += r;
    }
    return out;
}

#include "lwide_run.cuh"

// Checksum of what a rank is about to run in the next step: (slot, last token, drafts) of each sequence.
// Rank 0 sends it with every step (STEP line, or agree() in the single-sequence loop) and the other
// rank compares it with its own: ranks whose schedules or tokens diverged stop at once with a
// message instead of exchanging partials of different steps (see confident_draft in engine.cu).
static uint32_t sched_mix(uint32_t h, int v) { h = (h ^ (uint32_t)v) * 16777619u; return h ^ (h >> 15); }
static uint32_t sched_sum(uint32_t h, int slot, int x, const std::vector<int>& d) {
    h = sched_mix(sched_mix(sched_mix(h, slot), x), (int)d.size());
    for (int t : d) h = sched_mix(h, t);
    return h;
}
static void sched_check(uint32_t mine, uint32_t rank0) {
    if (mine == rank0) return;
    fprintf(stderr, "rank %d: FATAL: this rank's next step (sequences, last tokens, drafts: checksum %08x) is not rank 0's (%08x): "
                    "the ranks diverged; exiting so that a supervisor restarts both ranks\n", g_rank, mine, rank0);
    fflush(stderr); _exit(1);
}

// Every rank calls this at the same points; rank 0's value wins. chk: schedule checksum, compared with rank 0's.
static int* g_flag_dev = nullptr;
static bool agree(bool local, cudaStream_t st, uint32_t chk = 0) {
    if (g_world == 1) return local;
    if (!g_flag_dev) CK(cudaMalloc(&g_flag_dev, 8));
    int v[2] = {local ? 1 : 0, (int)chk};
    CK(cudaMemcpyAsync(g_flag_dev, v, 8, cudaMemcpyHostToDevice, st));
    NC(ncclBroadcast(g_flag_dev, g_flag_dev, 2, ncclInt, 0, g_comm, st));
    CK(cudaMemcpyAsync(v, g_flag_dev, 8, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    if (g_rank != 0) sched_check(chk, (uint32_t)v[1]);
    return v[0] != 0;
}

static bf16* g_hbuf = nullptr; static size_t g_hbuf_rows = 0;
static Scratch* g_pf = nullptr;
static float* g_tlog = nullptr; static int g_tlog_row = 0, g_tlog_T = 1;  // last prompt's target logits row (clone_prompt)
// QE_PREFIX_CACHE=1 (default): prompt-cache entries also keep the state at a prompt's last chunk boundary B (a multiple of
// QE_PREFILL_CHUNK below its last token): a later prompt that starts with the same B + 1 tokens (a conversation's next
// turn) restores it and prefills from B, with the chunk boundaries of a prefill from 0. QE_PREFIX_CHECK=1 (test only):
// every such start is also prefilled from 0 in a free slot, without QE_PROMPT_SKIP, and both states are compared bit for bit
// (exit on any difference); QE_PREFIX_CHECK=2: every other prompt longer than a chunk as well.
static const int g_xc_on = !getenv("QE_PREFIX_CACHE") || atoi(getenv("QE_PREFIX_CACHE")) != 0;
static const int g_xc_check = getenv("QE_PREFIX_CHECK") ? atoi(getenv("QE_PREFIX_CHECK")) : 0;
static int g_early_tok = !getenv("QE_EARLY_TOKEN") || atoi(getenv("QE_EARLY_TOKEN")) != 0;  // first token out before the drafts
static int g_skip_mid = !getenv("QE_PROMPT_SKIP") || atoi(getenv("QE_PROMPT_SKIP")) != 0;  // (QE_PREFIX_CHECK turns it off for its reference)
static bool g_xs_valid = false; static long g_xc_hits = 0, g_xc_saved = 0;
static bool g_share = !getenv("QE_SHARE_PROMPT") || atoi(getenv("QE_SHARE_PROMPT")) != 0;  // prompt scratch (QE_PREFILL_CHUNK rows, tensor-core GEMM path); null = decode scratch

// Adaptive draft count (QE_ADAPTIVE, default on): each sequence tracks its draft acceptance rate alpha
// and drafts the k <= K_max that maximises expected tokens per unit of step time,
// (1 - alpha^(k+1)) / (1 - alpha) / (C0 + C1 k), with C0, C1 from QE_KCOST (ms, default 19.5,4.6).
// The draft count never changes the tokens: greedy rows take the argmax, and a sampled row's token is a
// function of (logits, seed, position) only (see sampling.cuh), so a seeded generation is the same
// whatever k, the row budget of a shared step (QE_BATCH_ROWS), the concurrency or the draft head. Only
// QE_SAMPLED_DRAFTS=1 (off by default) makes a sampled token depend on the draft.
static bool g_adaptive = true; static double g_kc0 = 19.5, g_kc1 = 4.6;
static double g_gate_pred = 0;  // sum of the predicted acceptance of gated drafts (QE_PREFIX_GATE=2), against g_acc
static double g_emit_ms = 0, g_commit_ms = 0; static long g_acc = 0, g_dr = 0, g_tok = 0, g_nsq = 0;
struct DraftRate {
    double acc = 0.6, att = 1.0;
    void update(int accepted, int drafted) { int tried = accepted + (accepted < drafted ? 1 : 0); acc = 0.95 * acc + accepted; att = 0.95 * att + tried; }
    // Decided by each rank on its own from host arithmetic (std::pow): see the note at confident_draft.
    int best(int kmax) const {
        if (!g_adaptive) return kmax;
        double a = std::min(0.999, acc / att), best = -1; int bk = 1;
        for (int k = 1; k <= kmax; k++) {
            double e = (1 - std::pow(a, k + 1)) / (1 - a) / (g_kc0 + g_kc1 * k);
            if (e > best) { best = e; bk = k; }
        }
        return bk;
    }
};

static int g_prof_rows = getenv("QE_PROF_ROWS") ? atoi(getenv("QE_PROF_ROWS")) : 8;
static long g_step_stats = getenv("QE_STEP_STATS") ? atol(getenv("QE_STEP_STATS")) : 0;
// QE_LAZY_AB="24x1,5x0,5x1,1x2" (test only, with QE_LAZY_HEAD): the lazy head is on (1), off (0) or on with an unsound
// bound (2), 3: + QE_SPARSE_SAMPLE=1, 4: + QE_SPARSE_SAMPLE=2, 5: + QE_TRIM=1, 6: 5 + QE_DEPTH_GATE=1, 7: 5 + QE_DEPTH_GATE=2;
// a plan overrides QE_SPARSE_SAMPLE, QE_TRIM and QE_DEPTH_GATE.
// bound (2, for QE_LAZY_CHECK) for that many admitted requests each; the last entry stays. Every rank counts the same
// admissions, so they switch together; a step never mixes modes for one request sequence admitted alone.
static void lazy_schedule() {
    static std::vector<std::pair<long, int>> plan; static bool init = false; static long count = 0;
    if (!init) {
        init = true;
        if (const char* e = getenv("QE_LAZY_AB")) { long n; int v, k = 0; while (sscanf(e, "%ldx%d%n", &n, &v, &k) == 2) { plan.push_back({n, v}); e += k; if (*e == ',') e++; else break; } }
    }
    if (plan.empty() || !g_lazy_head) return;
    if(count==8 || count==44) sparse_counts.flush();
    long c = count++; int v = plan.back().second;
    for (auto& p : plan) { if (c < p.first) { v = p.second; break; } c -= p.first; }
    depth_mode14=(v==6||v==7)?v:0; trim_plan=v==5||depth_mode14!=0; sparse_mode=trim_plan?3:(v==3||v==4?v:0); g_lazy_on = v != 0; g_lazy_fault = v == 2 ? 0.02f : 1.f;
}
// QE_FUSE_AB="8x0,8x2,..." and QE_DEPTH_THR_AB="8x2.5,8x1.5,..." (test only, same counting as QE_LAZY_AB): per admitted
// request, QE_FUSE_MOE = v & 3, QE_GRAPH_RX = (v >> 2) & 1 and the QE_MTP_HOT head = (v >> 3) & 1, or the depth-gate threshold. A change of the fusion
// value waits for the device, drops every captured graph (target and MTP) and recaptures on the next step.
static void ab_plan_step(const char* var, std::vector<std::pair<long, double>>& plan, bool& init, long& count, double& v) {
    if (!init) {
        init = true;
        if (const char* e = getenv(var)) { long n; double x; int k = 0; while (sscanf(e, "%ldx%lf%n", &n, &x, &k) == 2) { plan.push_back({n, x}); e += k; if (*e == ',') e++; else break; } }
    }
    if (plan.empty()) return;
    long c = count++; v = plan.back().second;
    for (auto& p : plan) { if (c < p.first) { v = p.second; break; } c -= p.first; }
}
static void fuse_schedule() {
    static std::vector<std::pair<long, double>> pf, pd; static bool inf = false, ind = false; static long cf = 0, cd = 0;
    double v = -1; ab_plan_step("QE_FUSE_AB", pf, inf, cf, v);
    if (v >= 0) {
        const int fm = (int)v & 3; const bool rx = ((int)v >> 2) & 1, hot = ((int)v >> 3) & 1;
        if (fm != g_fuse_moe || rx != g_inline_rx || hot != g_mtp_hot_on) {
            CK(cudaDeviceSynchronize());
            for (auto& gl : g_graph) for (auto& g : gl) { for (auto& x : g) CK(cudaGraphExecDestroy(x.exec)); g.clear(); }
            for (auto& kv : g_mtp_graph) for (auto& x : kv.second) CK(cudaGraphExecDestroy(x.exec));
            g_mtp_graph.clear();
            g_fuse_moe = fm; g_inline_rx = rx; g_mtp_hot_on = hot && g_model->mtp.hot_map;
        }
    }
    double t = -1; ab_plan_step("QE_DEPTH_THR_AB", pd, ind, cd, t);
    if (t >= 0) depth_thr14 = (float)t;
}
static bool g_qdraft = getenv("QE_SAMPLED_DRAFTS") && atoi(getenv("QE_SAMPLED_DRAFTS")) != 0;  // off by default: no gain measured at top-k 20 / top-p 0.95 (11/12/2026)
// 0: argmax draft; 1: sampled draft (QE_SAMPLED_DRAFTS: independent uniform, q sent to the verification);
// 2: walk-coupled draft; 3: Gumbel-coupled draft (g_coupled, declared above; it takes precedence)
static int stochastic(const SampleParams* sp) {
    if (!(g_qdraft || g_coupled) || !sp || sp->temperature <= 0.f || sp->top_k <= 0 || sp->top_k > QC) return 0;
    return g_coupled == 1 ? 3 : g_coupled ? 2 : 1;
}
// Drafts of MTP logits rows 0..n-1: argmax rows, or (stochastic rows) drawn from the MTP head's q, whose
// distribution is returned in qd[b] (sampled drafts only; a coupled draft is verified as a deterministic
// one: qd[b].n = 0). sps[b] / pos[b]: the row's sampling parameters and position.
static float *g_tk = nullptr, *g_tkg = nullptr; static int *g_dpi = nullptr, *g_dpi_h = nullptr; static SampleParams *g_dps = nullptr, *g_dps_h = nullptr;
static float *g_dpf_h = nullptr, *g_qpd = nullptr;
static std::vector<int> draft_tokens(Scratch& s, int n, const SampleParams* const* sps, const int* pos, QD* qd, cudaStream_t st) {
    bool any = false;
    for (int b = 0; b < n; b++) any |= stochastic(sps[b]) != 0;
    if (!any) { for (int b = 0; b < n; b++) { qd[b].n = 0; qd[b].alt = -1; } return next_tokens(s, 0, n, st); }
    if (!g_tk) {
        CK(cudaMalloc(&g_tk, (size_t)DMAX * QC * 2 * 4)); CK(cudaMalloc(&g_tkg, (size_t)2 * DMAX * QC * 2 * 4));
        CK(cudaMalloc(&g_dpi, (size_t)DMAX * (4 + QC) * 4)); CK(cudaMallocHost(&g_dpi_h, (size_t)DMAX * (4 + QC) * 4)); CK(cudaMalloc(&g_qpd, (size_t)DMAX * QC * 4));
        CK(cudaMalloc(&g_dps, DMAX * sizeof(SampleParams))); CK(cudaMallocHost(&g_dps_h, DMAX * sizeof(SampleParams)));
        CK(cudaMallocHost(&g_dpf_h, (size_t)DMAX * QC * 4));
    }
    int* hi = g_dpi_h;  // [pos n][stoch n] then outputs [tok n][qn n][qtok n*QC]
    for (int b = 0; b < n; b++) { hi[b] = pos[b]; hi[n + b] = stochastic(sps[b]); g_dps_h[b] = stochastic(sps[b]) ? *sps[b] : SampleParams{0.f, 0, 1.f, 0}; }
    CK(cudaMemcpyAsync(g_dpi, hi, 2 * n * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(g_dps, g_dps_h, n * sizeof(SampleParams), cudaMemcpyHostToDevice, st));
    k_topk_local<<<n, 1024, 0, st>>>(s.logits, VL(), g_rank * VL(), QC, g_tk);
    const float* gg = g_tk;
    if (g_world > 1) { NC(ncclAllGather(g_tk, g_tkg, (size_t)n * QC * 2, ncclFloat, g_comm, st)); gg = g_tkg; }
    int* o = g_dpi + 2 * n; float* qpd = g_qpd;
    k_draft_pick<<<(n + 31) / 32, 32, 0, st>>>(gg, g_world, n, QC, g_dps, g_dpi, g_dpi + n, o, o + n, o + 2 * n, qpd);
    CK(cudaMemcpyAsync(hi + 2 * n, o, (size_t)(2 + QC) * n * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(g_dpf_h, qpd, (size_t)n * QC * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    std::vector<int> out(n);
    for (int b = 0; b < n; b++) {
        out[b] = hi[2 * n + b]; qd[b].n = hi[3 * n + b]; qd[b].alt = hi[n + b] >= 2 ? hi[4 * n + b * QC] : -1;
        for (int k = 0; k < qd[b].n; k++) { qd[b].tok[k] = hi[4 * n + b * QC + k]; qd[b].p[k] = g_dpf_h[b * QC + k]; }
    }
    return out;
}

// Budgeted serving decides drafts only after the admission round. Fill prompt caches
// as usual (including prefix checks) and retain the input to the last MTP row.
static void prompt_mtp(const Model& m, State& state, Scratch& s, Scratch& ps, const bf16* h,
                       const int* ids, int pos, int n, bool last, int& K, cudaStream_t st) {
    if (g_sat_rows == 1 && !g_xc_check) { K = 0; return; }
    if (!s.sat_prompt) return mtp_forward(m, state, ps, h, ids, pos, n, st);
    K = 0;
    if (last) CK(cudaMemcpyAsync(s.sat_prompt + (size_t)state.cur * HH, h + (size_t)(n - 1) * HH,
                                 HH * 2, cudaMemcpyDeviceToDevice, st));
    mtp_forward(m, state, ps, h, {{state.cur, ids, n, pos}}, st, true);
}

// Draft chain: the MTP logits of the last row are in s.logits row 0 and its state in s.S row last_row.
// Draft j proposes the token at position pos_next + j (+1 = the verification row's sampling position).
static void draft_chain(const Model& m, State& state, Scratch& s, int last_row, int pos_next, int K, std::vector<int>& d, cudaStream_t st,
                        const SampleParams* sp = nullptr, std::vector<QD>* qd = nullptr) {
    if (g_sat_mtp) K = std::min(K, g_draft_depth);  // prefill, prompt cache, clones and solo chains
    d.clear(); if (qd) qd->clear();
    if (g_sat_rows) K = std::min(K, g_sat_rows - 1);
    if (!K) return;
    auto one = [&](int j) {
        QD q; int p = pos_next + 1 + j;
        int t = stochastic(sp) && qd ? draft_tokens(s, 1, &sp, &p, &q, st)[0] : next_token(s, 0, st);
        d.push_back(t); if (qd) qd->push_back(q);
    };
    one(0);  // MTP logits: last row only, stored as row 0
    for (int j = 1; j < K; j++) {
        CK(cudaMemcpyAsync(s.mhin, s.S + (size_t)last_row * HH, HH * 2, cudaMemcpyDeviceToDevice, st));
        mtp_forward(m, state, s, s.mhin, &d.back(), pos_next + j - 1, 1, st);
        last_row = 0;
        one(j);
    }
}

static bool preempt() {
    static const bool on = getenv("QE_PREEMPT_PREFILL") && atoi(getenv("QE_PREEMPT_PREFILL")) == 1;
    return on && NSLOT > 1;
}
static int block_budget(const char* name, int fallback) {
    const char* e = getenv(name);
    return std::max(1, (e ? atoi(e) : fallback) / 1024) * 1024;
}
static int active_budget() { return block_budget("QE_PREEMPT_BUDGET", 2048); }
struct Prefill {
    int pos = 0, end = 0;  // committed rows and exclusive end of the current serial chunk
    bool multi = false;
    long long age = 0;
    std::chrono::steady_clock::time_point begin;
};

static int prefill_chunk();
// Both ranks see the same ordered GEN lines. Look ahead only within this STEP.
static int pack_rows() {
    if (preempt()) return 0;  // multi-slot targets cannot survive scratch reuse
    const char* on = getenv("QE_PACK_PREFILL");
    if ((on && atoi(on) != 1) || g_world != 2 || g_no_comm || NSLOT < 2 ||
        g_aux_l[0] >= 0 || g_gemm_rows > 64 || g_gemv_rows > 64 ||
        !x12::g_fast || x12::g_fast_rows > 64 || g_xc_check || g_qdraft ||
        getenv("QE_LAZY_AB") || getenv("QE_FUSE_AB") || getenv("QE_DEPTH_THR_AB")) return 0;
    const char* e = getenv("QE_SCORE_CHUNK");
    const int cap = pf_apart ? std::min(prefill_chunk(), x12::max_rows) : 8192;
    const int n = e ? std::min(atoi(e), cap) : cap;
    return n >= 2048 ? n / 1024 * 1024 : 0;
}
static bool g_pack_tails = !getenv("QE_PACK_TAILS") || !strcmp(getenv("QE_PACK_TAILS"), "1");  // default on
static int g_pack_join = tile_mode("QE_PACK_JOIN");
static bool g_ttft_sched = !getenv("QE_TTFT_SCHED") || !strcmp(getenv("QE_TTFT_SCHED"), "1");  // default on
static int g_pack_short = tile_mode("QE_PACK_SHORT", 1);  // default on; turned off below when its preconditions do not hold
// QE_COMMON_PASS=1 (default 0): the waiting prompts share one target pass, full blocks first and then the tails, each
// member keeping its own split-K plan (prompt_pass.cuh). 2: every member is computed again alone from position 0 and compared.
// Read when a pass is built: it may change between two steps, on both ranks.
static int pour = tail_option("QE_PASS_POUR", 0, 0, 2);
static const int pour_fault = tail_option("QE_PASS_POUR_FAULT", 0, 0, 3);
static int g_common_pass = std::max(pour, tile_mode("QE_COMMON_PASS"));
static unsigned long long pour_cut, pour_checked, pour_words;
static long long pour_saved;
static bool pour_applied;
static int g_pass_join_short = tail_option("QE_PASS_JOIN_SHORT", 0, 0, 1);
// QE_PASS_SHORT=N (default 0, up to 64; needs QE_COMMON_PASS): whole prompts of 1 to 64 tokens take the kernels of a prompt of 65 to 128,
// always, and up to N whole prompts of 1 to 128 tokens share a common pass (prompt_pass.cuh). N changes no word, only the passes.
// QE_PASS_SHORT_FAULT (with QE_COMMON_PASS=2), errors that the comparison of a member with the same prompt alone must see: 1 the prompt
// read alone keeps its own row count, 2 the last mixer of a member of a pass does. The same comparison reads the prompt a third time, with
// other tokens behind it, 65 to 128 in all, as if the option were off: the rows and the logits of the prompt must be those too.
static const bool pass_shorts_read = (g_pass_shorts = tail_option("QE_PASS_SHORT", 0, 0, 64), true);
static const int brief_fault = tail_option("QE_PASS_SHORT_FAULT", 0, 0, 2);
struct BriefRuns { unsigned long long passes = 0, grouped = 0, alone = 0, compared = 0, natural = 0; int most = 0, rows = 0; bool applied = false, on = false; };  // passes that hold such prompts; prompts of 1 to 64 tokens in one, or read alone; compared; the largest number in a pass, and their rows
static BriefRuns g_brief_run;
static const char* pass_short_refused(int most, int common) {
    if (brief_fault && (!most || common != 2)) return "QE_PASS_SHORT_FAULT needs QE_PASS_SHORT and QE_COMMON_PASS=2";
    return most && !common ? "QE_PASS_SHORT needs QE_COMMON_PASS" : nullptr;
}
static int pass_short_end() {
    const auto& r = g_brief_run;
    if (g_pass_shorts || r.on) fprintf(stderr, "rank %d QE_PASS_SHORT=%d passes=%llu most=%d rows=%d of 1 to 64 tokens: grouped=%llu alone=%llu compared=%llu with_longer=%llu\n", g_rank, g_pass_shorts, r.passes, r.most, r.rows, r.grouped, r.alone, r.compared, r.natural);
    return check_end(g_rank, "PASS_SHORT", g_common_pass == 2 && r.on, r.compared, r.compared == r.grouped && r.natural == r.grouped ? "" : "grouped prompts", brief_fault, r.applied);
}
struct ShortPlan {  // the kernels of a whole short prompt, for the target only
    int saved = x12::tail_plan;
    explicit ShortPlan(int plan) { if (plan) x12::tail_plan = plan; }
    ShortPlan(const ShortPlan&) = delete;
    ~ShortPlan() { x12::tail_plan = saved; }
};
static const int g_common_fault = getenv("QE_COMMON_FAULT") ? atoi(getenv("QE_COMMON_FAULT")) : 0;  // with 2 only: errors the check must see
// QE_HOLD_MS (rank 0, default 0 = off): while other sequences decode, prompts that resume a cached prefix wait up to
// this long, or until QE_HOLD_N of them wait, and then leave in one common pass.
static int g_hold_ms = getenv("QE_HOLD_MS") ? std::max(0, std::min(5000, atoi(getenv("QE_HOLD_MS")))) : 0;
static int g_hold_n = getenv("QE_HOLD_N") ? std::max(1, std::min(64, atoi(getenv("QE_HOLD_N")))) : 4;
// What ran: passes, members, resumed members, launch blocks, tails sharing a launch, rows.
struct CommonRuns { unsigned long long passes = 0, members = 0, resumed = 0, blocks = 0, tails = 0, shared = 0, rows = 0, checked = 0, short_joined = 0, short_left = 0; };
static CommonRuns g_common_run;
struct HoldRuns { unsigned long long turns = 0, ms = 0, full = 0, late = 0, fresh = 0, idle = 0; };
static HoldRuns g_hold_run;
// QE_JOIN_END (rank 0, default 0). 1: with a request already there, the next STEP is decided after the selection of the current one
// instead of before it. 2: moreover a resumed prompt that is alone when a sequence has just ended misses one round, never two: the
// sequences that end together are often followed by requests that arrive together, and one pass then reads them all.
// A request that is still queued one round after its hold stops the engine (code 3). QE_JOIN_END_FAULT=1 (with 2): the first one held is held twice.
static int g_join_end = tail_option("QE_JOIN_END", 0, 0, 2);
static const int g_join_fault = tail_option("QE_JOIN_END_FAULT", 0, 0, 1);
struct JoinRuns { unsigned long long held = 0, released = 0, company = 0, dropped = 0; bool applied = false; };
static JoinRuns g_join_run;
static int join_end_report() {  // rank 0 only: the other rank follows the STEP lines
    if (g_rank || !(g_join_end || g_join_run.held || g_join_fault)) return 0;
    fprintf(stderr, "rank 0 QE_JOIN_END=%d held=%llu released=%llu with_company=%llu dropped=%llu\n", g_join_end, g_join_run.held, g_join_run.released, g_join_run.company, g_join_run.dropped);
    return check_end(0, "JOIN_END", g_join_fault != 0, g_join_run.held, "", g_join_fault, g_join_run.applied);
}
// Within each band all dense matrices have a common kernel and split K.
static int short_band(int n) {
    return n <= 8 ? 8 : n <= 16 ? 16 : n <= 32 ? 32 :
           n <= 64 ? 64 : n <= 128 ? 128 : 0;
}
struct Seq;
struct PromptPack {
    struct Part {
        int slot = -1, offset = 0, rows = 0;
        std::chrono::steady_clock::time_point begin;
        int tail = -1;  // saved offset for a follower whose target already includes its tail
        bool complete = false;  // rows includes all full blocks, independent of logical chunk size
        int cut = 0;            // local Bx strictly inside those rows
        bool wide = false;      // whole short prompt read in a launch larger than QE_PACK_SHORT_ROWS=160 allows
        // Member of a common pass: first prompt token computed there, one past the last, physical row of the full blocks and
        // of the tail (-1: none, or it runs alone). `cut` is then the absolute Bx.
        bool common = false;
        int start = 0, end = 0, row = -1, tail_row = -1;
        int origin = 0;
        bool more = false;
    };
    const std::vector<std::string>& lines;
    const std::vector<int>& slots;
    int cap;
    std::vector<Part> parts;
    size_t i = 0;
    std::vector<std::shared_ptr<Seq>> seen{};  // parsed lines (common pass)
    size_t tried = size_t(-1);                 // admission that already looked for a common pass
    bf16* prior = nullptr;  // check only, one admission

    const Seq* line(size_t j);
    bool common_pass(const Model&, State&, Scratch&, const std::vector<int>&, int, cudaStream_t);
    // -1: ordinary forward. Otherwise return this prompt's base in S and xn.
    int target(const Model&, State&, Scratch&, const std::vector<int>&, int, int&, cudaStream_t);
};
static int g_pack_cap = 0;
static PromptPack* g_pack = nullptr;  // scoped to serve_batched's synchronous admission loop

// Prompt of the sequence in slot state.cur: returns the first generated token and fills the first drafts.
// start > 0: the slot already holds the prompt's first `start` tokens (prefix cache, a multiple of the chunk), so the
// chunks run from there with the same boundaries as a prefill from 0. first(x), if set, is called as soon as the
// first token is known (before the last chunk's MTP rows and the first drafts).
static bool g_pf_join = !getenv("QE_PF_JOIN") || atoi(getenv("QE_PF_JOIN")) == 1;  // default on
#include "series.cuh"
static bool pf_can_save(int B);
static std::function<void(int, int, const bf16*)> g_hidden_tap;  // check only: hidden rows of each chunk of a serial replay
static void xc_mark(const std::vector<int>&, int);
static void xc_stage(State& state, const std::vector<int>& prompt, int B, cudaStream_t st);
// rows of the next prompt chunk: up to CH. Above 1024 rows the chunk is a run of 1024-row blocks and maybe a last
// block of more than 64 rows ending the prompt: every dense launch covers one block (x12_gemm_any, hc_mix) and a block of more than
// 64 rows takes the same kernels as a chunk of its size; a tail of 64 rows or less (other kernels) stays a chunk.
static int prompt_rows(int rem, int CH) { int T = std::min(CH, rem); if (T > 1024 && T % 1024 && (T < rem || T % 1024 <= 64)) T -= T % 1024; return T; }
template<bool Trace = false>
static int prefill_prompt(const Model& m, State& state, Scratch& s, const std::vector<int>& prompt, int K,
                          const SampleParams& sp, std::vector<int>& d, cudaStream_t st, std::vector<QD>* qd = nullptr,
                          const std::function<void(int)>& first = nullptr, int start = 0,
                          Prefill* pf = nullptr, int budget = 0, SeriesPause* cut = nullptr) {
    const bool greedy = sp.temperature <= 0.f;
    PromptPack* pack = start && !g_common_pass ? nullptr : g_pack;
    if (!start && (!pack || pack->parts[pack->i].slot < 0)) reset_state(state);
    const int L = (int)prompt.size();
    Scratch& ps = g_pf ? *g_pf : s;
    const int brief = short_plan(start, L);  // g_hidden_tap: the replay of common_check
    g_brief_run.on |= g_pass_shorts != 0;
    const int CH = g_sat_mtp && !g_pf ? 1 + (split_snaps() ? 1 : g_sat_mtp) : ps.T;
    g_xs_valid = false;
    // prefix cache: state at the last chunk boundary before the prompt's last token (kept by pc_store)
    // QE_PREFILL_CHUNK above 1024: chunks of 1024-row blocks (prompt_rows) ending at Bx, so every block is a chunk of
    // the 1024-row schedule
    const int CB = std::min(CH, 1024);
    const int Bx = g_xc_on && &ps != &s && CB % IDX_R == 0 ? ((L - 1) / CB) * CB : 0;
    if (g_hbuf_rows < (size_t)CH) { if (g_hbuf) CK(cudaFree(g_hbuf)); g_hbuf_rows = CH; CK(cudaMalloc(&g_hbuf, (size_t)CH * HH * 2)); }
    // Prompt chunk by chunk; the MTP head follows each chunk (row p = target state at p, token p+1),
    // so only one chunk of target states is kept whatever the prompt length.
    int x = -1;
    std::vector<int> nx(CH);
    g_pon = g_prof == 3; pmark(nullptr, st); mtp_half::Serving serving(s.sat_prompt && ps.prompt && !ps.aux);
    // A yielded slot at Bx still owns exactly the state we need. Stage it only
    // in the finishing call, so no shared prefix buffer spans a decode.
    if (((pf && pf->pos) || (cut && cut->resumed)) && start == Bx) xc_stage(state, prompt, Bx, st);
    int suffix = -1;
    for (int q0 = start, T = 0; q0 < L; q0 += T) {
        T = prompt_rows(L - q0, CH);
        if (Bx > q0 && q0 + T > Bx) T = Bx - q0;
        if (pf) {
            if (q0 >= pf->end) {
                pf->end = q0 + T;
                pf->multi = T > 1024;
            }
            T = std::min(pf->end - q0, budget);
            ps.multi_block = pf->multi;
            budget -= T;
        }
        auto c0 = std::chrono::steady_clock::now();
        int base = pack ? pack->target(m, state, ps, prompt, q0, T, st) : suffix;
        if constexpr (Trace) if (pack && base >= 0 && pass_trace::log->cur) pass_trace::log->cur->kind = "pack";
        ps.no_out = g_skip_mid && q0 + T < L;  // QE_PROMPT_SKIP: an intermediate chunk's logits and MTP outputs are never read
        // Keep the two logical chunks for MTP and the head. As in PromptPack,
        // consuming the first T rows leaves the suffix of S and xn intact.
        const bool join = g_pf_join && !g_pack && !pf && ps.prompt && ps.no_out &&
            q0 + T == Bx && T % 1024 == 0 && L - q0 <= CH && L - Bx > 64 &&
            g_world == 2 && !g_no_comm && g_exchange && g_hc_rows && g_overlap &&
            !ps.aux && !g_cap && !g_capture_rx && g_gdn_pipe == 1 && g_gdn_prep &&
            g_gemm_rows <= 64 && g_gemv_rows <= 64 && x12::g_fast && x12::g_fast_rows <= 64 &&
            g_prompt_xown && !g_prompt_own;
        if (join) {
            if constexpr (Trace) pass_trace::log->cur->kind = "joined";
            ps.pf_cut = T;
            ps.pf_save = pf_can_save(Bx);
            pass_trace::prompt(st, [&] { return pass_trace::single(L - q0); },
                [&] { forward(m, state, ps, prompt.data() + q0, L - q0, st); });
#line 549
            ps.pf_cut = 0;
            ps.pf_save = false;
            suffix = T;
            base = 0;
        }
        if (base < 0) pass_trace::prompt(st, [&] { return pass_trace::single(T); },
            [&] { const bool wrong = brief && brief_fault == 1 && g_hidden_tap; g_brief_run.applied |= wrong; g_brief_run.alone += brief && !g_hidden_tap; ShortPlan plan(wrong ? 0 : brief); forward(m, state, ps, prompt.data() + q0, T, st); });
#line 555
        else if (!ps.no_out) {
            // S was gathered by the target. The fused norm is still in the
            // owner's xn rows. Match the serial final mixer and logit layout.
            Scratch v = rows_view(ps, base, T, ps.seg);
            {
                ShortPlan plan(brief_fault == 2 ? 0 : brief); g_brief_run.applied |= brief && brief_fault == 2;
                g_big_gemm = x12::plan_rows(T) > g_gemm_rows;
                g_hc_active = g_hc_rows;
                hc_mix(m.final_hc, v, T, st, g_fuse_norm);
            }
            if (T <= ps.logit_rows)
                gemv(m.lm_head, v.u, H, ps.logits, VL(), VL(), H, T, st);
            else
                gemv(m.lm_head, v.u + (size_t)(T - 1) * H, H, ps.logits, VL(), VL(), H, 1, st);
            g_hc_active = g_big_gemm = false;
            ps.lazy = false;
        }
        if (pf) ps.multi_block = false;
        if (g_prof && g_prof < 3) { CK(cudaStreamSynchronize(st)); }
        auto c1 = std::chrono::steady_clock::now();
        if (q0 + T == L) {  // last chunk: the first generated token comes from the target's last row
            int row = T <= ps.logit_rows ? T - 1 : 0;
            // kept for sequences admitted next with the same prompt (clone_prompt)
            if (!g_tlog) CK(cudaMalloc(&g_tlog, (size_t)VL() * 4));
            refine(ps, row, 1, 0, st);  // lazy head: the kept row needs every logit
            CK(cudaMemcpyAsync(g_tlog, ps.logits + (size_t)row * VL(), (size_t)VL() * 4, cudaMemcpyDeviceToDevice, st));
            g_tlog_row = row; g_tlog_T = T;
            x = greedy ? next_token<Trace>(ps, row, st) : sample_rows<Trace>(ps, row, 1, sp, nullptr, L, st)[0].first;
            if constexpr (Trace) if (!pf) pass_trace::log->cur->first = pass_trace::now_ns();
#line 580
            if (first) first(x);
        }
        const bf16* hidden = ps.S + (size_t)std::max(0, base) * HH;
        mtp_half::Use half(hidden, T, st); mtp_half::mark(5, ps, st); if (!mtp_half::copy(g_hbuf, hidden, T, st)) CK(cudaMemcpyAsync(g_hbuf, hidden, (size_t)T * HH * 2, cudaMemcpyDeviceToDevice, st));
        if (mtp_half::rows && q0 + T == L) mtp_half::last_row(g_hbuf, hidden, T, st); if (g_hidden_tap) { bf16* all = mtp_half::whole_copy(g_hbuf, T, st); g_hidden_tap(q0, T, all ? all : g_hbuf); if (all) CK(cudaFreeAsync(all, st)); }
        for (int i = 0; i < T; i++) nx[i] = q0 + i + 1 < L ? prompt[q0 + i + 1] : x;
        pmark("first_token", st);
        prompt_mtp(m, state, s, ps, g_hbuf, nx.data(), q0, T, q0 + T == L, K, st); if (mtp_half::rows && (g_common_pass == 2 || g_xc_check || g_pack_join == 2 || g_pack_short == 2)) mtp_half::complete(g_hbuf, T, HH, st);  // the comparisons read whole rows, once MTP is done
        ps.no_out = false;
        // QE_SERIES_SPLIT: stop here if the next rows need another pass. Those of a joined chunk or of a pack are already in scratch.
        const bool stops = cut && series_stops(cut->after, pass_trace::passes - cut->at, L - q0 - T) && (q0 + T) % PASS_BLOCK == 0 && suffix < 0 &&
            !(pack && (pack->parts[pack->i].common ? q0 + T < pack->parts[pack->i].end : q0 + T < pack->parts[pack->i].rows));
        const bool pause = (pf && !budget && q0 + T < L) || stops;
        if (!pause && Bx > start && q0 + T == Bx) {
            if (!join) xc_stage(state, prompt, Bx, st);
            else if (pf_can_save(Bx)) xc_mark(prompt, Bx);
        }
        pmark("mtp_prompt", st);
        if (g_prof && g_prof < 3) {
            CK(cudaStreamSynchronize(st));
            auto c2 = std::chrono::steady_clock::now();
            fprintf(stderr, "rank %d chunk %d (%d rows): target %.1f ms, mtp %.1f ms\n", g_rank, q0, T,
                    std::chrono::duration<double, std::milli>(c1 - c0).count(), std::chrono::duration<double, std::milli>(c2 - c1).count());
        }
        if (pause) {
            (stops ? cut->pos : pf->pos) = q0 + T;
            pdump(); g_pon = false;
            return -1;  // no draft chain, TOK or cache publication
        }
    }
    // Short prefill can use the decode scratch. Clones and caches read main state.
    if (g_gdn_replay && !ps.prompt) materialize_slot(state, state.cur, st);
    if (!K) { pdump(); g_pon = false; return x; }  // prompt MTP cache complete
    if (&ps != &s) {  // the draft chain continues in the decode scratch: last MTP row's state and draft logits
        CK(cudaMemcpyAsync(s.S, ps.S, HH * 2, cudaMemcpyDeviceToDevice, st));  // MTP state of the last row: row 0
        CK(cudaMemcpyAsync(s.logits, ps.logits, (size_t)VL() * 4, cudaMemcpyDeviceToDevice, st));
        s.lazy = false;  // row 0 now holds MTP draft logits, not a row of the decode scratch's last step
    }
    const bool pon = g_pon; g_pon = false;  // the chain runs captured graphs: no event records inside
    draft_chain(m, state, s, 0, L, K, d, st, &sp, qd);
    g_pon = pon; pmark("draft_chain", st);
    pdump(); g_pon = false;
    return x;
}

// A sequence whose prompt is the one prefilled just before (slot src, not stepped since): the prompt's
// caches and recurrent states are copied, the first token is drawn from the saved target logits with
// the sequence's own sampling parameters, and the MTP head reruns the last prompt row with that token.
// The target computation is the same as a prefill of its own; only draft-side work is redone.
// Prompt caches and recurrent states of a prompt of L tokens, between a slot and a set of buffers
// laid out like one slot (ldc: rows of the caches in those buffers).
struct PromptBufs { bf16* kv[NL + 1] = {}; bf16* kraw[NL + 1] = {}; bf16* kc[NL + 1] = {}; float* gdn[NL] = {}; bf16* gconv[NL] = {}; bf16* ple = nullptr; size_t ldc = 0; };
static PromptBufs slot_bufs(State& state, int slot) {
    PromptBufs b; const size_t ML = MAXLEN, kvr = (size_t)NKV() * 512, ns = (size_t)VH() * 128 * 128, nc = (size_t)3 * GCH();
    for (int l = 0; l <= NL; l++) {
        if (state.kv[l]) { b.kv[l] = state.kv[l] + slot * ML * kvr; b.kraw[l] = state.kraw[l] + slot * ML * IDX_D; b.kc[l] = state.kc[l] + slot * (ML / IDX_R) * IDX_D; }
        if (l < NL && state.gdn[l]) { b.gdn[l] = state.gdn[l] + slot * ns; b.gconv[l] = state.gconv[l] + slot * nc; }
    }
    b.ple = state.ple_hist + (size_t)slot * 9 * HH; b.ldc = ML;
    return b;
}
template<bool Prefix = false>
static void copy_prompt(const PromptBufs& dst, const PromptBufs& src, int L, cudaStream_t st) {
    const size_t kvr = (size_t)NKV() * 512, nkc = Prefix ? L / IDX_R : (L + IDX_R - 1) / IDX_R + 1, ns = (size_t)VH() * 128 * 128, nc = (size_t)3 * GCH();
    for (int l = 0; l <= NL; l++) {
        if (src.kv[l] && (!Prefix || dst.kv[l] != src.kv[l])) {
            CK(cudaMemcpyAsync(dst.kv[l], src.kv[l], L * kvr * 2, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(dst.kraw[l], src.kraw[l], (size_t)L * IDX_D * 2, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(dst.kc[l], src.kc[l], nkc * IDX_D * 2, cudaMemcpyDeviceToDevice, st));
        }
        if (l < NL && src.gdn[l]) {
            CK(cudaMemcpyAsync(dst.gdn[l], src.gdn[l], ns * 4, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(dst.gconv[l], src.gconv[l], nc * 2, cudaMemcpyDeviceToDevice, st));
        }
    }
    CK(cudaMemcpyAsync(dst.ple, src.ple, (size_t)9 * HH * 2, cudaMemcpyDeviceToDevice, st));
}

// Prompt cache (QE_PROMPT_CACHE entries of up to QE_PROMPT_CACHE_LEN tokens, least recently used
// replaced): the state at the end of a prefilled prompt, its last target logits row and last target
// hidden row. A later request with the same prompt tokens starts from it (clone_from) instead of
// recomputing the prompt; the computation that follows is the same as after a prefill of its own.
struct PEntry { PromptBufs b; std::vector<int> prompt; float* tlog = nullptr; bf16* hrow = nullptr; int row = 0; long used = 0;
                int B = 0;  // B > 0: prefix entry (state after B tokens; prompt = its first B + 1 tokens)
                bool start = false; };  // left by a request of QE_COMMON_START: many are about to go on from it
static PromptBufs g_xs; static std::vector<int> g_xs_prompt; static int g_xs_B = 0;  // boundary state of the last prefill
static std::vector<PEntry> g_pc; static long g_pc_clock = 0;
static int g_pc_n = getenv("QE_PROMPT_CACHE") ? atoi(getenv("QE_PROMPT_CACHE")) : 32;  // dc59: multi-turn sessions
static int g_pc_len = getenv("QE_PROMPT_CACHE_LEN") ? atoi(getenv("QE_PROMPT_CACHE_LEN")) : 6144;
// Zero keeps the shared LRU. A private entry needs neither last logits nor a hidden row.
static const int xc_n = !g_xc_on ? 0 : getenv("QE_PREFIX_ENTRIES") ? std::max(0, atoi(getenv("QE_PREFIX_ENTRIES"))) : 32;  // dc59
static const bool g_slot_keep = getenv("QE_SLOT_KEEP") && !strcmp(getenv("QE_SLOT_KEEP"), "1");
static int xc_len() {
    if (g_slot_keep) return MAXLEN;
    static const int cap = getenv("QE_PREFIX_LEN") ? std::max(1, atoi(getenv("QE_PREFIX_LEN"))) : 8192;
    return xc_n ? std::min(MAXLEN, cap) : g_pc_len;
}
static std::vector<PEntry> g_xc;
static std::vector<PEntry>& xc_pool() { return xc_n ? g_xc : g_pc; }
static void pc_alloc(State& state) {
    if ((g_pc_n <= 0 && !xc_n) || !g_pc.empty() || !g_xc.empty()) return;
    const size_t kvr = (size_t)NKV() * 512, ns = (size_t)VH() * 128 * 128, nc = (size_t)3 * GCH();
    size_t bytes = 0;
    auto al = [&](auto*& p, size_t n) { using T = std::remove_reference_t<decltype(*p)>; CK(cudaMalloc((void**)&p, n * sizeof(T))); bytes += n * sizeof(T); };
    auto alloc = [&](PEntry& e, size_t P, bool exact) {
        for (int l = 0; l <= NL; l++) {
            if (state.kv[l]) { al(e.b.kv[l], P * kvr); al(e.b.kraw[l], P * IDX_D); al(e.b.kc[l], (P / IDX_R + 2) * IDX_D); }
            if (l < NL && state.gdn[l]) { al(e.b.gdn[l], ns); al(e.b.gconv[l], nc); }
        }
        al(e.b.ple, (size_t)9 * HH);
        if (exact) { al(e.tlog, (size_t)VL()); al(e.hrow, (size_t)HH); }
        e.b.ldc = P;
    };
    g_pc.resize(std::max(0, g_pc_n));
    for (auto& e : g_pc) alloc(e, g_pc_len, true);
    if (g_xc_on) {
        for (int l = 0; l < NL; l++) if (state.gdn[l]) { al(g_xs.gdn[l], ns); al(g_xs.gconv[l], nc); }
        al(g_xs.ple, (size_t)9 * HH);
    }
    fprintf(stderr, "rank %d: prompt cache %d entries of up to %d tokens (%.2f GB)\n", g_rank, g_pc_n, g_pc_len, bytes / 1e9);
    if (xc_n) {
        bytes = 0;
        g_xc.resize(xc_n);
        for (auto& e : g_xc) alloc(e, xc_len(), false);
        fprintf(stderr, "rank %d: prefix cache %d x %d tokens (%.2f GB)\n", g_rank, xc_n, xc_len(), bytes / 1e9);
    }
}
static PEntry* pc_find(const std::vector<int>& prompt, bool touch = true) {
    for (auto& e : g_pc) if (e.used && !e.B && e.prompt == prompt) {
        if (touch) e.used = ++g_pc_clock;
        return &e;
    }
    return nullptr;
}
// longest prefix entry whose B + 1 tokens start the prompt
namespace slot_keep {
static PEntry* find_entry(const std::vector<int>&, bool, int);
static void restore(State&, int, const PEntry&, const std::vector<int>&, cudaStream_t);
static void fallback(State&, int, const std::vector<int>&, int, cudaStream_t);
}
static PEntry* xc_find(const std::vector<int>& prompt, bool touch = true, int slot = -1) {
    if (g_slot_keep) return slot_keep::find_entry(prompt, touch, slot);
    PEntry* best = nullptr;
    for (auto& e : xc_pool()) if (e.used && e.B && (int)prompt.size() > e.B && (!best || e.B > best->B) &&
                             std::equal(e.prompt.begin(), e.prompt.end(), prompt.begin())) best = &e;
    if (best && touch) best->used = ++g_pc_clock;
    return best;
}
// Only the PLE convolution needs the original boundary. mgrp is dead here
// and has room for a segment table (group_ints). Keep the history round trip.
static PromptBufs tail_snapshot(State&, int);
#line 718
static void pf_ple_cut(const PLEW& e, State& state, Scratch& s, int T, cudaStream_t st) {
    auto part = [&](int off, int n) { if (ple::running) return ple::part(e, state, s, off, n, st);
        k_seg_block<<<1, 256, 0, st>>>(s.slot + off, s.mgrp, n, 4 * BMAX);
        CK(cudaGetLastError());
        const size_t r = (size_t)off * HH;
        pdl_launch(SNAP_KERNEL(k_ple_conv), dim3(HH / 256, 1), 256, 0, st,
                   s.pcin + r, s.pgated + r, s.S + r, e.conv, state.ple_hist,
                   s.pout + r, (bf16*)nullptr, s.mgrp);
    };
    if (g_pass) {  // the pieces of a member one after the other, with the chunks it would have alone
        for (size_t b = 0; b < g_pass->entries.size();) {
            const PassEntry& e = g_pass->entries[b];
            int n = 0; size_t c = b;
            while (c < g_pass->entries.size() && g_pass->entries[c].member == e.member && g_pass->entries[c].row == e.row + n) {
                n += g_pass->entries[c].rows; ++c;
                if (e.row + n <= g_pass->full && s.pack_cuts[c-1] >= 0) break;
            }
            for (int r = 0; r < n; ) { const int rows = prompt_rows(n-r, g_pf->T); part(e.row+r, rows); r += rows; }
            if (e.row + n <= g_pass->full && s.pack_cuts[c-1] >= 0)
                CK(cudaMemcpyAsync(tail_snapshot(state, e.slot).ple, state.ple_hist + size_t(e.slot)*9*HH,
                                   size_t(9)*HH*2, cudaMemcpyDeviceToDevice, st));
            b = c;
        }
        return;
    }
    if (s.pack_cuts) {
        for (int b = 0; b < BMAX && s.h_seg[3*b+1]; ++b) {
            const int off = s.h_seg[3*b], n = s.h_seg[3*b+1], slot = s.h_seg[3*b+2];
            const bool cut = n > 1024 && s.pack_cuts[(off+n)/1024-2] == slot;
            const int end = cut ? n-1024 : n;
            for (int r = 0; r < end; ) {
                const int rows = prompt_rows(end-r, g_pf->T);
                part(off+r, rows);
                r += rows;
            }
            if (cut) {
                CK(cudaMemcpyAsync(tail_snapshot(state, slot).ple, state.ple_hist + size_t(slot)*9*HH,
                                   size_t(9)*HH*2, cudaMemcpyDeviceToDevice, st));
                part(off+end, 1024);
            }
        }
        return;
    }
    part(0, s.pf_cut);
    if (s.pf_save)
        CK(cudaMemcpyAsync(g_xs.ple, state.ple_hist + (size_t)state.cur * 9 * HH,
                           (size_t)9 * HH * 2, cudaMemcpyDeviceToDevice, st));
    part(s.pf_cut, T - s.pf_cut);
}

// Copy each state on its writer stream before that stream starts the next block.
static void pf_gdn_cut(State& state, int l, cudaStream_t st, cudaStream_t rs) {
    const size_t ns = (size_t)VH() * 128 * 128, nc = (size_t)3 * GCH();
    CK(cudaMemcpyAsync(g_xs.gdn[l], state.gdn[l] + state.cur * ns, ns * 4, cudaMemcpyDeviceToDevice, rs));
    CK(cudaMemcpyAsync(g_xs.gconv[l], state.gconv[l] + state.cur * nc, nc * 2, cudaMemcpyDeviceToDevice, st));
}

static bool pf_can_save(int B) { return !xc_pool().empty() && B <= xc_len(); }
static void xc_mark(const std::vector<int>& prompt, int B) {
    g_xs_prompt.assign(prompt.begin(), prompt.begin() + B + 1); g_xs_B = B; g_xs_valid = true;
}
// QE_PREFIX_REPL=1 (default since dcQ, 22/12): when the private prefix pool is full, first replace an entry that only one conversation has
// outgrown (a longer entry extends it, and all its extensions lie on one line). An entry that several
// conversations extend, such as a common system prompt, keeps its LRU rank, and so does one that the server had read for others (start-...). 0: LRU. Which entry is kept decides
// what is recomputed, never what is computed: restored and recomputed states are bit-identical.
static int g_xc_repl = getenv("QE_PREFIX_REPL") && !strcmp(getenv("QE_PREFIX_REPL"), "0") ? 0 : 1;

// A reserved, reset slot has no pending rollback. With SAT_MTP every
// slot has snapshot zero, untouched by prompt forwards and prompt MTP.
static PromptBufs tail_snapshot(State& state, int slot) {
    PromptBufs b;
    const size_t k = snap_base(slot, g_snap_layout);
    for (int l = 0; l < NL; ++l) if (state.gdn[l]) {
        b.gdn[l] = state.gdn_snap[l] + snap_base(slot, gdn_snap_layout()) * gdn_snap_pitch();
        b.gconv[l] = state.gconv_snap[l] + k * 3 * GCH();
    }
    b.ple = state.ple_snap + k * 9 * HH;
    return b;
}
static void pack_gdn_cut(State& state, int l, int slot, cudaStream_t st, cudaStream_t rs) {
    const auto dst = tail_snapshot(state, slot);
    const size_t ns = size_t(VH())*128*128, nc = size_t(3)*GCH();
    CK(cudaMemcpyAsync(dst.gdn[l], state.gdn[l]+slot*ns, ns*4, cudaMemcpyDeviceToDevice, rs));
    CK(cudaMemcpyAsync(dst.gconv[l], state.gconv[l]+slot*nc, nc*2, cudaMemcpyDeviceToDevice, st));
}
static void copy_boundary(const PromptBufs& dst, const PromptBufs& src, cudaStream_t st) {
    const size_t ns = (size_t)VH() * 128 * 128, nc = (size_t)3 * GCH();
    for (int l = 0; l < NL; l++) if (src.gdn[l]) {
        CK(cudaMemcpyAsync(dst.gdn[l], src.gdn[l], ns * 4, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(dst.gconv[l], src.gconv[l], nc * 2, cudaMemcpyDeviceToDevice, st));
    }
    CK(cudaMemcpyAsync(dst.ple, src.ple, (size_t)9 * HH * 2, cudaMemcpyDeviceToDevice, st));
}
static void xc_stage(State& state, const std::vector<int>& prompt, int B, cudaStream_t st) {
    if (!pf_can_save(B)) return;
    gdn_settle(state, state.cur, st);
    const auto* part = g_pack ? &g_pack->parts[g_pack->i] : nullptr;
    const bool saved = part && (part->tail >= 0 || part->cut == B);  // B > 0
    copy_boundary(g_xs, saved ? tail_snapshot(state, part->slot) : slot_bufs(state, state.cur), st);
    xc_mark(prompt, B);
}
// After a prefill (slot `slot`, before any step): keep its prompt state.
static void pc_store(State& state, int slot, const std::vector<int>& prompt, cudaStream_t st, bool start = false) {
    if (g_pc.empty() && g_xc.empty()) return;
    gdn_settle(state, slot, st);
    auto victim = [](std::vector<PEntry>& pool) {
        return &*std::min_element(pool.begin(), pool.end(), [](const PEntry& a, const PEntry& b) { return a.used < b.used; });
    };
    if (!g_pc.empty() && (int)prompt.size() <= g_pc_len && !pc_find(prompt)) {
        PEntry* v = victim(g_pc);
        copy_prompt(v->b, slot_bufs(state, slot), (int)prompt.size(), st);
        CK(cudaMemcpyAsync(v->tlog, g_tlog, (size_t)VL() * 4, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(v->hrow, g_hbuf + (size_t)(g_tlog_T - 1) * HH, HH * 2, cudaMemcpyDeviceToDevice, st));
        v->row = g_tlog_row; v->prompt = prompt; v->used = ++g_pc_clock; v->B = 0;
    }
    // prefix entry: caches of the first B positions from the slot, recurrent states staged at B
    if (g_xs_valid && (int)prompt.size() > g_xs_B && std::equal(g_xs_prompt.begin(), g_xs_prompt.end(), prompt.begin())) {
        bool have = false;
        for (auto& e : xc_pool()) if (e.used && e.B == g_xs_B && e.prompt == g_xs_prompt) { e.used = ++g_pc_clock; e.start |= start; have = true; }
        if (!have) {
            PEntry* v = victim(xc_pool());
            if (g_xc_repl && xc_n && v->used) {  // pool full
                using P = std::vector<int>;
                auto ext = [](const P& a, const P& b) { return b.size() > a.size() && std::equal(a.begin(), a.end(), b.begin()); };
                // Stored prompts end one token past their boundary. That token may differ in the next turn: compare the boundary only.
                PEntry* old = nullptr;
                for (auto& e : g_xc) {
                    const P head(e.prompt.begin(), e.prompt.begin() + e.B);
                    const P* top = nullptr; bool line = true;
                    auto see = [&](const P& q, int B) {
                        if (B <= e.B || !ext(head, q)) return;
                        if (!top) { top = &q; return; }
                        const P& a = q.size() < top->size() ? q : *top; const P& b = q.size() < top->size() ? *top : q;
                        line = line && std::equal(a.begin(), a.end() - 1, b.begin());
                        top = &b;
                    };
                    for (auto& f : g_xc) if (&f != &e) see(f.prompt, f.B);
                    see(g_xs_prompt, g_xs_B);
                    if (top && line && !e.start && (!old || e.used < old->used)) old = &e;
                }
                if (old) v = old;
                static long full = 0, outgrown = 0; ++full; outgrown += old != nullptr;
                if (full == 1 || full % 32 == 0) fprintf(stderr, "rank %d QE_PREFIX_REPL replacements=%ld outgrown=%ld\n", g_rank, full, outgrown);
            }
            PromptBufs src = slot_bufs(state, slot);
            for (int l = 0; l < NL; l++) { src.gdn[l] = g_xs.gdn[l]; src.gconv[l] = g_xs.gconv[l]; }
            src.ple = g_xs.ple;
            copy_prompt(v->b, src, g_xs_B, st);
            v->prompt = g_xs_prompt; v->B = g_xs_B; v->row = 0; v->start = start; v->used = ++g_pc_clock;
        }
    }
    g_xs_valid = false;
}

// Start of a sequence from a prompt state copied in: first token from the saved target logits with the
// sequence's own sampling parameters, then the MTP head on the last prompt row with that token.
template<bool Trace = false>
static int clone_from(const Model& m, State& state, Scratch& s, const std::vector<int>& prompt, int K, const SampleParams& sp,
                      std::vector<int>& d, const float* tlog, int row, const bf16* hrow, cudaStream_t st, std::vector<QD>* qd = nullptr,
                      const std::function<void(int)>& first = nullptr) {
    const int L = (int)prompt.size();
    Scratch& ps = g_pf ? *g_pf : s;
    CK(cudaMemcpyAsync(ps.logits + (size_t)row * VL(), tlog, (size_t)VL() * 4, cudaMemcpyDeviceToDevice, st));
    ps.lazy = false;  // a saved full row, not a row of the last step
    const int x = sp.temperature <= 0.f ? next_token<Trace>(ps, row, st) : sample_rows<Trace>(ps, row, 1, sp, nullptr, L, st)[0].first;
    if constexpr (Trace) if (pass_trace::log->cur) pass_trace::log->cur->first = pass_trace::now_ns();
    if (first) first(x);
    prompt_mtp(m, state, s, ps, hrow, &x, L - 1, 1, true, K, st);
    if (!K) return x;  // last MTP row already refreshed for this x
    if (&ps != &s) {
        CK(cudaMemcpyAsync(s.S, ps.S, HH * 2, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(s.logits, ps.logits, (size_t)VL() * 4, cudaMemcpyDeviceToDevice, st));
        s.lazy = false;  // row 0 now holds MTP draft logits, not a row of the decode scratch's last step
    }
    draft_chain(m, state, s, 0, L, K, d, st, &sp, qd);
    return x;
}
template<bool Trace = false>
static int clone_prompt(const Model& m, State& state, Scratch& s, int src, const std::vector<int>& prompt, int K,
                        const SampleParams& sp, std::vector<int>& d, cudaStream_t st, std::vector<QD>* qd = nullptr,
                        const std::function<void(int)>& first = nullptr) {
    const int dst = state.cur, L = (int)prompt.size();
    // The source must be another slot that still holds exactly this prompt's prefill (its token list is the
    // prompt: not stepped, not reused). Otherwise the copy would be a slot onto itself, zeroed by the reset
    // below, or another prompt's state.
    if (src < 0 || src >= NSLOT || src == dst || state.tokens[src] != prompt) {
        fprintf(stderr, "rank %d: FATAL: clone_prompt from slot %d to slot %d: the source %s\n", g_rank, src, dst,
                src == dst ? "is the destination" : "does not hold this prompt");
        fflush(stderr); _exit(1);
    }
    reset_state(state);
    gdn_settle(state, src, st);
    copy_prompt(slot_bufs(state, dst), slot_bufs(state, src), L, st);
    state.tokens[dst] = state.tokens[src];
    return clone_from<Trace>(m, state, s, prompt, K, sp, d, g_tlog, g_tlog_row, g_hbuf + (size_t)(g_tlog_T - 1) * HH, st, qd, first);
}
template<bool Trace = false>
static int cached_prompt(const Model& m, State& state, Scratch& s, PEntry& e, const std::vector<int>& prompt, int K,
                         const SampleParams& sp, std::vector<int>& d, cudaStream_t st, std::vector<QD>* qd = nullptr,
                         const std::function<void(int)>& first = nullptr) {
    reset_state(state);
    copy_prompt(slot_bufs(state, state.cur), e.b, (int)prompt.size(), st);
    state.tokens[state.cur] = prompt;
    return clone_from<Trace>(m, state, s, prompt, K, sp, d, e.tlog, e.row, e.hrow, st, qd, first);
}
// Prefix entry e (state after its first e.B tokens, e.B a chunk boundary): restored, then the prompt is prefilled from e.B.
template<bool Trace = false>
static int prefix_prompt(const Model& m, State& state, Scratch& s, PEntry& e, const std::vector<int>& prompt, int K,
                         const SampleParams& sp, std::vector<int>& d, cudaStream_t st, std::vector<QD>* qd = nullptr,
                         const std::function<void(int)>& first = nullptr, Prefill* pf = nullptr, int budget = 0, SeriesPause* cut = nullptr) {
    if (g_slot_keep) {
        slot_keep::restore(state, state.cur, e, prompt, st);
        slot_keep::fallback(state, state.cur, prompt, e.B, st);
        return prefill_prompt<Trace>(m, state, s, prompt, K, sp, d, st, qd, first, e.B, pf, budget, cut);
    }
    reset_state(state);
    copy_prompt(slot_bufs(state, state.cur), e.b, e.B, st);
    state.tokens[state.cur].assign(prompt.begin(), prompt.begin() + e.B);
    return prefill_prompt<Trace>(m, state, s, prompt, K, sp, d, st, qd, first, e.B, pf, budget, cut);
}
// QE_PREFIX_CHECK: bit-for-bit comparison of device ranges (16-bit words)
__global__ void k_xc_cmp(const unsigned short* a, const unsigned short* b, size_t n, unsigned long long* bad) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        if (a[i] != b[i]) atomicAdd(bad, 1ull);
}
#include "rec_fill.cuh"
#include "ple_check.cuh"
#include "mtp_half_check.cuh"
#line 933
static unsigned long long* g_xc_bad = nullptr; static long g_xc_checked = 0;
static void xc_cmp(const void* a, const void* b, size_t bytes, cudaStream_t st, unsigned long long* to = nullptr) {  // to: another counter
    if (!to && !g_xc_bad) { CK(cudaMalloc(&g_xc_bad, 8)); CK(cudaMemset(g_xc_bad, 0, 8)); }
    k_xc_cmp<<<256, 256, 0, st>>>((const unsigned short*)a, (const unsigned short*)b, bytes / 2, to ? to : g_xc_bad);
}
// states of a prompt of L tokens in slots a and b: caches of positions < L (complete indexer blocks), recurrent states
static void xc_cmp_slots(State& state, int a, int b, int L, cudaStream_t st) {
    gdn_settle(state, a, st); gdn_settle(state, b, st);
    const PromptBufs A = slot_bufs(state, a), Bf = slot_bufs(state, b);
    const size_t kvr = (size_t)NKV() * 512, ns = (size_t)VH() * 128 * 128, nc = (size_t)3 * GCH();
    for (int l = 0; l <= NL; l++) {
        if (A.kv[l]) { xc_cmp(A.kv[l], Bf.kv[l], (size_t)L * kvr * 2, st); xc_cmp(A.kraw[l], Bf.kraw[l], (size_t)L * IDX_D * 2, st);
                       xc_cmp(A.kc[l], Bf.kc[l], (size_t)(L / IDX_R) * IDX_D * 2, st); }
        if (l < NL && A.gdn[l]) { xc_cmp(A.gdn[l], Bf.gdn[l], ns * 4, st); xc_cmp(A.gconv[l], Bf.gconv[l], nc * 2, st); }
    }
    xc_cmp(A.ple, Bf.ple, (size_t)9 * HH * 2, st);
}

// emit(tokens, n) after each step; stop() is polled once per step (rank 0 decides).
template<bool Trace>
#line 952
static std::vector<int> generate_spec(const Model& m, State& state, Scratch& s, const std::vector<int>& prompt, int N, int K,
                                      cudaStream_t st, GenStats& gs, const std::function<void(const int*, int)>& emit,
                                      const std::function<bool()>& stop, std::string* reason = nullptr,
                                      SampleParams sp = {0.f, 0, 1.f, 0}) {
    const bool greedy = sp.temperature <= 0.f;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    auto p0t = now();
    const int L = (int)prompt.size();
    DraftRate rate;
    std::vector<int> d; std::vector<QD> qd; int x = prefill_prompt(m, state, s, prompt, rate.best(K), sp, d, st, &qd);
    std::vector<int> out{x};
    gs.prefill_ms = ms(p0t, now());
    emit(&x, 1);
    std::string why = ended(x) ? "stop" : "length";
    auto g0 = now();
    while ((int)out.size() < N && !ended(x)) {
        if (agree(stop(), st, sched_sum(2166136261u, state.cur, x, d))) { why = "cancel"; break; }
        int P = (int)state.tokens[state.cur].size();
        if (P + K + 1 > MAXLEN) { why = "length"; break; }
        std::vector<int> in{x}; in.insert(in.end(), d.begin(), d.end());
        const int Kc = (int)d.size(), T = Kc + 1;
        auto c0 = now();
        pass_trace::Step<Trace> net_step(T);
#line 975
        forward(m, state, s, in.data(), T, st);
        std::vector<int> g;
        int a = 0;
        if (greedy) {
            g = next_tokens(s, 0, T, st);
            while (a < Kc && d[a] == g[a]) a++;
            gs.first_argmax += a > 0;
        } else {  // speculative sampling: accept each draft with probability p(draft), else resample
            std::vector<int> dr(d.begin(), d.end()); dr.push_back(-1);
            std::vector<QD> qr(T); for (int i = 0; i < Kc && i < (int)qd.size(); i++) qr[i] = qd[i];
            auto r = sample_rows(s, 0, T, sp, dr.data(), P + 1, st, qr.data());
            while (a < Kc && r[a].second) a++;
            g.assign(d.begin(), d.begin() + a); g.push_back(r[a].first);
            g.resize(T, 0);
            if (Kc > 0) gs.first_argmax += r[0].first == (!qd.empty() && qd[0].alt >= 0 ? qd[0].alt : d[0]);
        }
        auto c1 = now(); gs.tv += ms(c0, c1);
        gs.steps++; gs.accepted += a; gs.first += a > 0; gs.drafted += Kc;
        int n0 = (int)out.size();
        for (int i = 0; i <= a && (int)out.size() < N; i++) { out.push_back(g[i]); if (ended(g[i])) break; }
        emit(out.data() + n0, (int)out.size() - n0);
        commit(state, a, T, st);
        x = g[a];
        if (ended(out.back())) { why = "stop"; break; }
        if ((int)out.size() >= N) { why = "length"; break; }
        if (g_sat_rows == 1) continue;
        // MTP over the accepted rows: (target state at P+i, token g[i]), then chain the drafts
        auto c2 = now();
        mtp_forward(m, state, s, s.S, g.data(), P, a + 1, st);
        CK(cudaStreamSynchronize(st));
        auto c3 = now(); gs.tm += ms(c2, c3);
        rate.update(a, Kc);
        draft_chain(m, state, s, 0, P + a + 1, rate.best(K), d, st, &sp, &qd);
        gs.tc += ms(c3, now());
    }
    gs.decode_ms = ms(g0, now());
    if (g_prof >= 2) { fprintf(stderr, "rank %d decode profile (graphs off, synchronised):\n", g_rank); pdump(); }
    if (reason) *reason = why;
    return out;
}

// ---------------------------------------------------------------------------------------------
// Line I/O on file descriptors (poll-friendly, no iostream buffering)
// ---------------------------------------------------------------------------------------------
struct LineReader {
    using Clock = std::chrono::steady_clock;
    int fd; std::string buf; bool eof = false;
    // A line, bytes or the end of the input within wait_ms.
    bool ready(int wait_ms) {
        if (eof || buf.find('\n') != std::string::npos) return true;
        pollfd p{fd, POLLIN, 0};
        return poll(&p, 1, wait_ms) > 0;
    }
    // next complete line; wait_ms < 0 blocks. Returns false if none is available (or at EOF).
    bool next(std::string& line, int wait_ms, Clock::time_point deadline = {}) {
        for (;;) {
            size_t nl = buf.find('\n');
            if (nl != std::string::npos) { line = buf.substr(0, nl); buf.erase(0, nl + 1); return true; }
            if (eof) return false;
            // One deadline across all lines and partial reads, then drain without waiting.
            if (deadline != Clock::time_point{}) {
                const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now());
                wait_ms = left.count() > 0 ? int(left.count()) : 0;
            }
            pollfd p{fd, POLLIN, 0};
            int r = poll(&p, 1, wait_ms);
            if (r <= 0) return false;
            char tmp[65536];
            ssize_t n = read(fd, tmp, sizeof(tmp));
            if (n <= 0) { eof = true; if (!buf.empty()) { line = buf; buf.clear(); return true; } return false; }
            buf.append(tmp, n);
            wait_ms = wait_ms < 0 ? -1 : 0;
        }
    }
};
static LineReader* g_ctrl_in = nullptr;  // rank 1: control lines, set while serving
static void write_all(int fd, const std::string& s) {
    size_t o = 0;
    while (o < s.size()) { ssize_t n = write(fd, s.data() + o, s.size() - o); if (n <= 0) { perror("write"); exit(1); } o += n; }
}

// Control connection between rank 0 (listens) and the other rank (connects). It carries the NCCL id
// at start-up, then the GEN lines. Each node can thus run as an independent service: rank 1 waits
// for rank 0 (and exits when rank 0 goes away, to be restarted by its supervisor).
static int g_ctrl = -1;
static std::atomic<bool> g_wd_stop{false};  // set when this rank shuts down in order (watchdog.cuh)
static int control_connect() {
    const char* host = getenv("QE_CTRL_HOST");
    int port = getenv("QE_CTRL_PORT") ? atoi(getenv("QE_CTRL_PORT")) : 18600;
    int one = 1;
    if (g_rank == 0) {
        int ls = socket(AF_INET, SOCK_STREAM, 0);
        setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(port);
        a.sin_addr.s_addr = host ? inet_addr(host) : htonl(INADDR_ANY);
        if (bind(ls, (sockaddr*)&a, sizeof(a)) || listen(ls, 1)) { perror("control listen"); exit(1); }
        int c = accept(ls, nullptr, nullptr);
        if (c < 0) { perror("control accept"); exit(1); }
        close(ls);
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        return c;
    }
    if (!host) { fprintf(stderr, "QE_CTRL_HOST must name rank 0's address\n"); exit(1); }
    for (int i = 0;; i++) {
        int c = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(port); a.sin_addr.s_addr = inet_addr(host);
        if (connect(c, (sockaddr*)&a, sizeof(a)) == 0) { setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)); return c; }
        close(c);
        if (i % 150 == 0) fprintf(stderr, "rank %d: waiting for rank 0 at %s:%d\n", g_rank, host, port);
        usleep(200000);
    }
}
static void read_exact(int fd, void* p, size_t n) {
    char* c = (char*)p;
    while (n) { ssize_t r = read(fd, c, n); if (r <= 0) { fprintf(stderr, "control connection closed\n"); exit(1); } c += r; n -= r; }
}

// ---------------------------------------------------------------------------------------------
// Several sequences decoded together (QE_SLOTS > 1). Each step verifies the drafts of every running
// sequence in one target pass (one segment per sequence, its own state slot), then runs the MTP head
// for all of them. Row results do not depend on the other rows of a step, so each sequence gets
// exactly the tokens it would get alone. A new request's prompt runs between two steps.
// Rank 0 sends the other rank, before every step, the requests admitted and cancelled:
//   STEP <n_admitted> <n_cancelled> <eof> <schedule checksum> <lag>, then the n_admitted GEN lines and the n_cancelled ids.
// ---------------------------------------------------------------------------------------------
#ifdef QE_KT
// QE_KT_SERVE=1 (diagnosis build): per phase of a served step, host wall time against the device's own
// timestamps (span from the first kernel's start to the last kernel's end, and the sum of kernel durations).
// Phases: target step + selection by rows, first MTP pass + draft, one chain link, host time between steps.
static int g_kt_serve = getenv("QE_KT_SERVE") ? atoi(getenv("QE_KT_SERVE")) : 0;
struct KtAcc { double wall = 0, span = 0, dur = 0, lead = 0; long n = 0, k = 0; };
static KtAcc g_kta[12];  // 0..8: target step of r rows, 9: first MTP pass, 10: chain link, 11: between steps
static std::chrono::steady_clock::time_point g_kt_t0, g_kt_last; static bool g_kt_have = false; static long g_kt_steps = 0;
static void kt_begin() {
    if (!g_kt_serve) return;
    const unsigned z = 1; static bool on = false;
    if (!on) { CK(cudaMemcpyToSymbol(kt_on, &z, 4)); on = true; }
    const unsigned zero = 0; CK(cudaMemcpyToSymbol(kt_n, &zero, 4));
    g_kt_t0 = std::chrono::steady_clock::now();
}
static void kt_end(int c) {  // the stream must be idle (called after a synchronising selection)
    if (!g_kt_serve) return;
    const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g_kt_t0).count();
    static std::vector<unsigned long long> ts(2 * KT_MAX);
    unsigned n = 0; CK(cudaMemcpyFromSymbol(&n, kt_n, 4)); n = std::min(n, KT_MAX);
    if (!n) return;
    CK(cudaMemcpyFromSymbol(ts.data(), kt_ts, (size_t)n * 16));
    double d = 0; for (unsigned i = 0; i < n; i++) d += (double)(ts[2 * i + 1] - ts[2 * i]);
    KtAcc& a = g_kta[c]; a.wall += wall; a.span += (ts[2 * n - 1] - ts[0]) / 1e6; a.dur += d / 1e6; a.n++; a.k += n;
}
static void kt_between() {
    if (!g_kt_serve) return;
    auto t = std::chrono::steady_clock::now();
    if (g_kt_have) { g_kta[11].wall += std::chrono::duration<double, std::milli>(t - g_kt_last).count(); g_kta[11].n++; }
    if (++g_kt_steps % 200 == 0)
        for (int c = 0; c < 12; c++) { const KtAcc& a = g_kta[c]; if (!a.n) continue;
            fprintf(stderr, "rank %d kt %s%d: n %ld, wall %.3f ms, device span %.3f, kernel time %.3f, kernels %.0f\n", g_rank,
                    c < 9 ? "target rows " : c == 9 ? "first mtp " : c == 10 ? "chain link " : "between ", c, a.n, a.wall / a.n, a.span / a.n, a.dur / a.n, (double)a.k / a.n); }
}
static void kt_mark_end() { if (g_kt_serve) { g_kt_last = std::chrono::steady_clock::now(); g_kt_have = true; } }
#define KTS_BEGIN() kt_begin()
#define KTS_END(c) kt_end(c)
#define KTS_BETWEEN() kt_between()
#define KTS_MARK() kt_mark_end()
#else
#define KTS_BEGIN() ((void)0)
#define KTS_END(c) ((void)0)
#define KTS_BETWEEN() ((void)0)
#define KTS_MARK() ((void)0)
#endif
static int g_batch_rows = getenv("QE_BATCH_ROWS") ? atoi(getenv("QE_BATCH_ROWS")) : 8;  // rows per shared step
// Confidence gate of the draft chains (see serve_batched). File scope: the start-up handshake compares
// the effective values between the ranks.
static const int gate_mode = getenv("QE_PREFIX_GATE") ? atoi(getenv("QE_PREFIX_GATE")) : 2;  // default: expected-gain chain
static const float gate_cont = getenv("QE_GATE_CONT") ? (float)atof(getenv("QE_GATE_CONT")) : 0.4f;
static const float gate_keep = getenv("QE_GATE_KEEP") ? (float)atof(getenv("QE_GATE_KEEP")) : 0.25f;
static const int gate_kmax = std::max(1, std::min({SNAPS, MAXT - 1, getenv("QE_GATE_KMAX") ? atoi(getenv("QE_GATE_KMAX")) : SNAPS}));
static const bool gate_sampled = getenv("QE_GATE_SAMPLED") && atoi(getenv("QE_GATE_SAMPLED")) == 1;

// Prompt-lookup (n-gram) drafts, QE_NGRAM=1 (off by default). One active sequence, deterministic drafts only.
// After the first MTP pass of a step, the longest suffix of the sequence (prompt + generated tokens, at most
// QE_NGRAM_MAXM tokens, at least QE_NGRAM_MIN) that occurred earlier in the last QE_NGRAM_WIN tokens gives a
// candidate continuation (the tokens that followed its most recent occurrence). It replaces the MTP chain when
// its first token is the MTP head's own first draft and its expected gain is higher: the continuation length L
// (2 .. QE_NGRAM_K) maximises (1 - b^(L+1)) / (1 - b) / (C0 + C1 L), b the sequence's acceptance rate of its
// n-gram drafts, against the same expression for the MTP chain (its own rate, row + link cost); C0, C1 from
// QE_NGRAM_COST (ms, default 16.5,2.15; link 1.04). The candidates are ordinary deterministic drafts checked by
// the same verification: a greedy row keeps a draft only if it is the argmax, and a sampled row's token does not
// depend on its draft (sampling.cuh), so outputs are the same with and without QE_NGRAM; only speed changes.
// Every input of the decision (tokens, accepted counts, MTP draft) is the same on every rank.
// With QE_SAT_MTP=0, saturation (QE_SAT_SEQS, default 8): a step with more running sequences than that, or with a sequence in a slot
// without rollback snapshots (slot >= QE_SPEC_SLOTS), runs without drafts: one row per sequence, no MTP pass and
// no draft chain after it. Drafts only change speed (greedy rows keep the argmax, a sampled row does not depend
// on its draft), so outputs are the same; the MTP attention cache is not written during such steps, which only
// lowers the acceptance of a sequence that later drafts again. The rule depends on the schedule only (same on
// every rank). QE_SAT_STATS=N prints every N saturated steps their mean wall time and rows.
static const int g_sat_seqs = getenv("QE_SAT_SEQS") ? atoi(getenv("QE_SAT_SEQS")) : 8;
static const int g_sat_stats = getenv("QE_SAT_STATS") ? atoi(getenv("QE_SAT_STATS")) : 0;
static const int g_ngram = getenv("QE_NGRAM") ? atoi(getenv("QE_NGRAM")) : 0;
static const int g_ng_min = std::max(1, getenv("QE_NGRAM_MIN") ? atoi(getenv("QE_NGRAM_MIN")) : 3);
static const int g_ng_maxm = std::max(g_ng_min, getenv("QE_NGRAM_MAXM") ? atoi(getenv("QE_NGRAM_MAXM")) : 16);
static const int g_ng_k = std::max(2, std::min({SNAPS, MAXT - 1, getenv("QE_NGRAM_K") ? atoi(getenv("QE_NGRAM_K")) : SNAPS}));
static const int g_ng_win = std::max(16, getenv("QE_NGRAM_WIN") ? atoi(getenv("QE_NGRAM_WIN")) : 16384);
static double g_ng_c0 = 16.5, g_ng_c1 = 2.15, g_ng_link = 1.04;
static bool ng_cost_init = [] { if (getenv("QE_NGRAM_COST")) sscanf(getenv("QE_NGRAM_COST"), "%lf,%lf,%lf", &g_ng_c0, &g_ng_c1, &g_ng_link); return true; }();
struct NgRate {  // acceptance of a sequence's n-gram drafts (geometric model, as DraftRate)
    double acc = 0.8, att = 1.0;
    void update(int accepted, int drafted) { int tried = accepted + (accepted < drafted ? 1 : 0); acc = 0.9 * acc + accepted; att = 0.9 * att + tried; }
};
// expected tokens per ms of a k-draft step with per-draft acceptance a and cost c0 + c1 k; best k in [kmin, kmax]
static double ng_gain(double a, int k, double c0, double c1) { a = std::min(0.999, std::max(0.0, a)); return (1 - std::pow(a, k + 1)) / (1 - a) / (c0 + c1 * k); }
static int ng_best(double a, int kmin, int kmax, double c0, double c1, double& e) {
    int bk = kmin; e = -1;
    for (int k = kmin; k <= kmax; k++) { const double v = ng_gain(a, k, c0, c1); if (v > e) { e = v; bk = k; } }
    return bk;
}
// Longest suffix match of h + [x] (length >= g_ng_min, most recent occurrence first among equal lengths); out = up to
// kmax tokens that followed it. Returns the match length (0: none).
static int ngram_lookup(const std::vector<int>& h, int x, int kmax, std::vector<int>& out) {
    const int n = (int)h.size() + 1;
    auto at = [&](int i) { return i == n - 1 ? x : h[i]; };
    int best = 0, bj = -1;
    for (int j = n - 2, lo = std::max(0, n - 1 - g_ng_win); j >= lo; j--) {
        if (h[j] != x) continue;
        int l = 1;
        while (l < g_ng_maxm && j - l >= 0 && h[j - l] == at(n - 1 - l)) l++;
        if (l > best) { best = l; bj = j; if (l >= g_ng_maxm) break; }
    }
    out.clear();
    if (best < g_ng_min) return 0;
    for (int i = bj + 1; i < n && (int)out.size() < kmax; i++) out.push_back(at(i));
    return best;
}

// Last N decode steps, including steps with no verification. Policy 3 keeps N=8.
static int g_row_window = 8;
static unsigned long long g_row_mask = 255;
struct RecentDrafts {
    unsigned long long tried[3] = {}, hit[3] = {};
    void observe(int drafted, int accepted) {
        for (int j = 0; j < 3; ++j) {
            tried[j] = (tried[j] << 1) | (drafted > j && accepted >= j);
            hit[j] = (hit[j] << 1) | (accepted > j);
        }
    }
    int count(int j) const { return __builtin_popcountll(tried[j] & g_row_mask); }
    double rate(int j) const { return double(__builtin_popcountll(hit[j] & g_row_mask)) / count(j); }
};

static double g_row_promo, g_row_demo;
// QE_ROW_MINSEQ=N: promoted sequences get extra depth only in steps with at least N running sequences (default 0)
static const int g_row_minseq = getenv("QE_ROW_MINSEQ") ? std::max(0, atoi(getenv("QE_ROW_MINSEQ"))) : 0;
static long g_row_minsteps = 16;

// Only reached links have verdicts. Policies 7 and 8 pool residuals.
static int row_warmup = 8;  // policy 9, verified first drafts per request
struct RowCalibration {
    double error = 0, weight = 0;
    void update(double residual, double alpha) {
        error += alpha * (residual - error);
        weight += alpha * (1 - weight);
    }
};
static RowCalibration pooled[MAXT];
struct RowHistory {
    RowCalibration local[MAXT];
    double prior[MAXT] = {}, gain[MAXT] = {};
    int base = 0;
    int trials = 0;
    double hits = 0;  // first-link EWMA with the same weight as local[0]
    bool ready() const { return g_row_policy != 9 || trials >= row_warmup; }

    // Zero-based link. Interpolate the prose/code priors from the
    // calibrated first. Before a pass we have only the conditional prior.
    double predict(int j, double confidence = -1) const {
        if (!j) return confidence;
        // Policy 9 forecasts unseen links from this request's first verdicts.
        const double first = g_row_policy == 9 && trials ? hits / local[0].weight : gain[0];
        const double mix = std::clamp((first - .60) / .28, 0., 1.);
        const double mean = j == 1 ? .35 + .45*mix : .20 + .50*mix;
        return confidence < 0 ? mean : (confidence + mean) / 2;
    }
    double calibrated(int j, double p) const {
        const auto& h = local[j];
        if (g_row_policy == 9) {
            // Normalize first-link bias. Deeper residuals start at zero
            // around the request-specific prior and learn only when reached.
            const double bias = !j && h.weight ? h.error / h.weight : h.error;
            return std::clamp(p + bias, 0., 1.);
        }
        return std::clamp(p + h.error + (1 - h.weight)*pooled[j].error, 0., 1.);
    }
    void observe(int drafts, int accepted) {
        if (g_row_policy == 9 && drafts) {
            ++trials;
            hits += (double(accepted > 0) - hits) / 16;
        }
        for (int j = 0; j < drafts && j <= accepted; ++j) {
            const double residual = double(j < accepted) - prior[j];
            local[j].update(residual, 1./16);
            if (g_row_policy != 9) pooled[j].update(residual, 1./256);
        }
    }
};

struct Seq {
    Prefill pf;
    int cached = 0;  // prompt tokens not recomputed (kept over a preemption)
    std::string id; int slot = 0, K = 1; long max_new = 0; SampleParams sp{};
    std::vector<int> prompt, out, d; int x = -1;
    std::vector<QD> qd;  // q of each draft in d (n = 0: deterministic draft)
    GenStats gs; std::chrono::steady_clock::time_point t_dec; std::string why;
    int r0 = 0, n = 0, P = 0, a = 0, mrow = 0, Kn = 1; std::vector<int> g;  // per-step bookkeeping
    float pre = 1.f;  // QE_ALLOC=2: predicted acceptance of the draft chain so far
    DraftRate rate;
    RecentDrafts recent;
    RowHistory row;
    FewChain few;  // QE_ROW_FEW
    RepeatState rep;  // QE_ROW_REPEAT, rank 0
    int from = -1;  // this step: drafts of the head before those of the text, -1 = no draft of the text
    int shadow = -1;  // policy 4: -1 absent, -2 pending, otherwise a prediction for the bonus token
    // Policies 5 and 6 track requests, independent of slot assignment.
    bool promoted = false;
    int streak = 0;
    long observed = 0, reached2 = 0, accepted2 = 0, promoted_steps = 0;
    double hits = 0, weight = 0, ewma_sum = 0;
    void observe_ewma() {
        // Count the state used to plan this step, including steps without a draft.
        if (g_sat_stats && !g_rank) promoted_steps += promoted;
        if (ng || d.empty()) return;
        ++observed;
        // Normalize the alpha=1/16 EWMA by the weight of actual verdicts
        // so neither a prior nor an overweight first verdict biases startup.
        hits += (double(a > 0) - hits) / 16;
        weight += (1.0 - weight) / 16;
        const double ewma = hits / weight;
        if (g_sat_stats && !g_rank) ewma_sum += ewma;
        if (d.size() >= 2 && a >= 1) {
            ++reached2;
            accepted2 += a >= 2;
        }
        // A cold request cannot probe depth two. A lifetime rate below
        // .70 therefore blocks re-entry after demotion.
        if (promoted) {
            if (ewma < g_row_demo) promoted = false;
        } else if (observed >= g_row_minsteps && ewma >= g_row_promo &&
                   (!reached2 || double(accepted2) / reached2 >= .70)) {
            promoted = true;
        }
    }
    void observe_first() {
        if (ng || d.empty()) {
            if (!promoted) streak = 0;
            return;  // no verdict, never charge a miss
        }
        const bool hit = a > 0;
        if (hit == promoted) streak = 0;
        else if (++streak == (promoted ? 2 : 3)) {
            promoted = hit;
            streak = 0;
        }
    }
    std::vector<DrawObs> dw;                            // QE_DRAW_STATS: one per draft depth reached by the head this step
    int tr_id[2] = {-1, -1}; float tr_p[2] = {};         // QE_ROW_TRACE: first and second draft of this step, their confidences
    NgRate ngr; bool ng = false;  // QE_NGRAM: rate of the n-gram drafts; the drafts of the current step are n-gram drafts
};

// confident_draft for the draft rows 0..n-1 of a shared step in one launch and one exchange: argmax as
// k_argmax_local (same values, same tie breaking), then the row's mass relative to its maximum at
// inv_t[row]; out[3 * row] = {max, global index, mass}.
__global__ void k_argmax_mass(const float* __restrict__ logits, int VLn, int base, float* out, const float* __restrict__ inv_t) {
    __shared__ float sv[1024]; __shared__ int si[1024];
    logits += (size_t)blockIdx.x * VLn; out += 3 * blockIdx.x;
    float b = -INFINITY; int bi = 0;
    for (int i = threadIdx.x; i < VLn; i += blockDim.x) { float v = rb(logits[i]); if (v > b) { b = v; bi = i; } }
    sv[threadIdx.x] = b; si[threadIdx.x] = bi;
    __syncthreads();
    for (int o = blockDim.x / 2; o; o >>= 1) {
        if (threadIdx.x < o) { float v = sv[threadIdx.x + o]; int i = si[threadIdx.x + o];
            if (v > sv[threadIdx.x] || (v == sv[threadIdx.x] && i < si[threadIdx.x])) { sv[threadIdx.x] = v; si[threadIdx.x] = i; } }
        __syncthreads();
    }
    const float mx = sv[0]; const int mi = si[0]; const float it = inv_t[blockIdx.x];
    __syncthreads();
    float sum = 0.f;
    for (int i = threadIdx.x; i < VLn; i += blockDim.x) sum += __expf((rb(logits[i]) - mx) * it);
    sv[threadIdx.x] = sum;
    __syncthreads();
    for (int o = blockDim.x / 2; o; o >>= 1) {
        if (threadIdx.x < o) sv[threadIdx.x] += sv[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) { out[0] = mx; out[1] = (float)(mi + base); out[2] = sv[0]; }
}
static std::vector<int> confident_drafts(Scratch& s, int n, const float* inv_t, float* confidence, cudaStream_t st) {
    static float* d_it = nullptr;
    if (!d_it) CK(cudaMalloc(&d_it, DMAX * 4));
    refine(s, 0, n, 1, st);
    CK(cudaMemcpyAsync(d_it, inv_t, n * 4, cudaMemcpyHostToDevice, st));
    k_argmax_mass<<<n, 1024, 0, st>>>(s.logits, VL(), g_rank * VL(), s.amax, d_it);
    if (g_world > 1) NC(ncclAllGather(s.amax, s.gmax, 3 * n, ncclFloat, g_comm, st));
    float h[3 * DMAX_CAP * 8];
    CK(cudaMemcpyAsync(h, g_world > 1 ? s.gmax : s.amax, 3 * sizeof(float) * n * g_world, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    std::vector<int> out(n);
    for (int t = 0; t < n; t++) {
        int best = 3 * t;
        for (int r = 1; r < g_world; r++) {
            const int i = 3 * (r * n + t);
            if (h[i] > h[best] || (h[i] == h[best] && h[i + 1] < h[best + 1])) best = i;
        }
        double mass = 0;
        for (int r = 0; r < g_world; r++) { const int i = 3 * (r * n + t); mass += h[i + 2] * std::exp((double(h[i]) - h[best]) * inv_t[t]); }
        confidence[t] = mass >= 1 ? float(1 / mass) : 0.f;
        out[t] = int(h[best + 1]);
    }
    return out;
}

// Decide after cancels, prompt completions and immediate EOS. Previous target states
// survive admissions in decode scratch (or in a backup when prompts share scratch).
static float g_bg_cont = getenv("QE_BGATE_CONT") ? (float)atof(getenv("QE_BGATE_CONT")) : 0.8f;
static float g_bg_keep = getenv("QE_BGATE_KEEP") ? (float)atof(getenv("QE_BGATE_KEEP")) : 0.65f;
// Local verification cap for 25..32 active streams. Zero preserves the global policy.
static const int g_sat_mid_rows = [] {
    const char* v = getenv("QE_SAT_MID_ROWS");
    if (!v) return 0;
    char* end = nullptr;
    long x = std::strtol(v, &end, 10);
    if (*v && !*end && (x == 0 || (x >= 33 && x <= 64))) return int(x);
    fprintf(stderr, "QE_SAT_MID_ROWS must be 0 or 33..64\n");
    exit(2);
}();
static int g_row_budget[BMAX + 1][DMAX_CAP + 1];  // [live sequences][feasible rows]
static double g_row_ms[PAD_SLOTS][DMAX_CAP + 1], g_row_min[3], g_row_link;  // costs: one table per QE_ROW_PAD value (a padded step has another cost)
static double* row_ms() { return g_row_ms[pad_slot()]; }

// Only the accepted prefix and the first rejection were tested. An unseen
// link gets a probe at its parent's rate after enough evidence upstream.
// Old failures expire even when we stop proposing the deeper link.
static double row_gain(const Seq& q, int depth) {
    const auto& h = q.recent;
    double p = h.count(0) ? h.rate(0) : .6;
    double gain = p;
    for (int j = 1; j < depth; ++j) {
        if (h.count(j-1) < (j == 1 ? 4 : 3) || p < g_row_min[j-1]) return 0;
        if (h.count(j)) p = h.rate(j);
        if (p < g_row_min[j]) return 0;
        gain *= p;
    }
    return gain;
}

struct RecentPlan {
    int rows;
    double tokens;
    // Policy 3 builds its plan here. Policy 4 receives the completed off plan.
    // Charge each additional MTP pass once across all its candidates.
    void pick(const std::vector<Seq*>& who, const std::vector<int>& ids,
              const float* confidence, int level, int limit, int* plan) {
        using Bid = std::pair<double, int>;
        auto rank = [](std::vector<Bid>& b) {
            std::stable_sort(b.begin(), b.end(),
                [](const Bid& x, const Bid& y) { return x.first > y.first; });
        };
        auto buy = [&](std::vector<Bid>& b, int depth, bool commit = true) {
            rank(b);
            double best = tokens / (row_ms()[rows] + g_row_link * std::max(0, depth-2));
            double sum = tokens;
            int take = 0;
            for (int i = 0; i < int(b.size()) && rows+i < limit; ++i) {
                sum += b[i].first;
                const double score = sum / (row_ms()[rows+i+1] + g_row_link * (depth-1));
                if (score > best * (1.0 + 1e-12)) { best = score; take = i+1; }
            }
            if (!commit) return take;
            for (int i = 0; i < take; ++i) {
                ++plan[b[i].second];
                tokens += b[i].first;
            }
            rows += take;
            return take;
        };
        const int n = int(who.size());
        std::vector<Bid> bids;
        if (g_row_policy == 4) {
            // Both ranks have identical base decisions, ids and request histories.
            // Never replace a first or buy an omitted first. Only promote 1 -> 2.
            std::vector<Bid> probes;
            for (int i = 0; i < n; ++i) {
                if (!plan[i]) continue;
                Seq& q = *who[i];
                const auto& h = q.recent;
                if (level == 1) {
                    ++rows;
                    tokens += h.count(0) ? h.rate(0) : .6;
                }
                if (ended(ids[i]) || q.Kn <= level || q.gs.steps < g_row_window ||
                    !h.count(0) || h.rate(0) < g_row_min[0]) continue;
                if (!h.count(1)) {
                    if (level == 1) probes.emplace_back(h.rate(0), i);
                    continue;
                }
                if (h.rate(1) < g_row_min[1]) continue;
                double gain = h.rate(0) * h.rate(1);
                if (level == 2) gain *= h.count(2) ? h.rate(2) : h.rate(1);
                bids.emplace_back(gain, i);
            }
            if (rows >= limit) return;
            const int take = buy(bids, level+1);
            // A missing second can ride a paid pass. Launch a probe-only
            // pass only if its optimistic gain could justify the cost.
            if (!probes.empty() && (take || buy(probes, 2, false)))
                for (auto b : probes) who[b.second]->shadow = -2;
            return;
        }
        if (level == 1) {
            for (int i = 0; i < n; ++i)
                if (who[i]->Kn) bids.emplace_back(confidence[i], i);
            const int base = std::min(int(bids.size()), std::min(96, limit) - rows);
            if (base < int(bids.size())) rank(bids);
            for (int j = 0; j < base; ++j) {
                const int i = bids[j].second;
                plan[i] = 1;
                tokens += row_gain(*who[i], 1);
            }
            rows += base;
            bids.erase(bids.begin(), bids.begin()+base);
            for (auto& b : bids) b.first = row_gain(*who[b.second], 1);
            buy(bids, 1);
        } else std::fill_n(plan, n, 1);  // paid for before launching this pass
        if (level >= 3 || rows == limit) return;
        bids.clear();
        for (int i = 0; i < n; ++i) {
            if (!plan[i] || ended(ids[i]) || who[i]->Kn <= level) continue;
            const double gain = row_gain(*who[i], level+1);
            if (gain > 0) bids.emplace_back(gain, i);
        }
        buy(bids, level+1);
    }
};

struct BudgetInput {
    float it[BMAX], pre[BMAX], first[BMAX];
    int extend[BMAX], slot[BMAX];
};
struct BudgetResult {
    int id[BMAX], plan[BMAX], retry;
    float prob[BMAX];
};

// Rank 0 owns the plan. One CTA handles all first and second bids.
// Count preceding bids with the stable_sort tie order, firsts before seconds.
__global__ void k_budget_pick(const float* h, BudgetInput in, BudgetResult* out,
        int n, int batch, int room, int extra, int level, bool mid, float cont, float keep) {
    __shared__ float bid[2*BMAX];
    __shared__ int can[BMAX];
    const int i = threadIdx.x;
    const bool rerank = mid && level == 2;
    bid[i] = -1.f;
    if (i < BMAX) {
        out->plan[i] = out->id[i] = 0;
        out->prob[i] = 0.f;
    }
    if (!i) out->retry = 0;
    __syncthreads();
    if (rerank && i < batch) bid[i] = in.first[i];
    if (i < n) {
        const float* a = h + 3*i;
        const float* b = a + 3*n;
        const float* best = b[0] > a[0] || (b[0] == a[0] && b[1] < a[1]) ? b : a;
        out->id[i] = int(best[1]);
        const double mass = double(a[2])*exp((double(a[0])-best[0])*in.it[i])
                          + double(b[2])*exp((double(b[0])-best[0])*in.it[i]);
        const double p = mass >= 1 ? 1.0/mass : 0.0;
        const float f = float(p);
        // Device exp and host libm can differ. Replay the host path close
        // to a float rounding boundary or for a non-finite mass.
        const float adj = nextafterf(f, p > double(f) ? INFINITY : -INFINITY);
        if (!isfinite(mass) || fabs(p - (double(f)+adj)*0.5) <= 1.e-13*p)
            atomicExch(&out->retry, 1);
        out->prob[i] = f;
        if (level == 1) {
            bid[i] = f;
            can[i] = in.extend[i] && f >= cont;
        } else {
            const float q = in.pre[i]*f;
            if (rerank) bid[batch+i] = q >= keep ? fminf(q,in.pre[i]) : -1.f;
            else out->plan[i] = q >= keep;
        }
    }
    __syncthreads();
    const int count = rerank ? batch+n : n;
    if ((level != 1 && !rerank) || i >= count || bid[i] < 0.f) return;
    int rank = 0, prior = 0;
    for (int j = 0; j < count; ++j)
        if (bid[j] > bid[i] || (bid[j] == bid[i] && j < i)) {
            ++rank;
            if (!rerank) prior += can[j];
        }
    if (rank >= room) return;
    if (rerank) atomicAdd(out->plan + (i < batch ? i : in.slot[i-batch]), 1);
    else out->plan[i] = 1 + int(can[i] && prior < extra);
}

static BudgetResult budget_pick(Scratch& s, std::vector<Seq>& run, const std::vector<Seq*>& who,
        const float* it, int room, int level, bool mid, cudaStream_t st) {
    const int n = int(who.size()), batch = int(run.size());
    BudgetInput in{};
    for (int i = 0; i < batch; ++i)
        in.first[i] = run[i].d.empty() ? -1.f : run[i].pre;
    for (int i = 0; i < n; ++i) {
        in.it[i] = it[i];
        in.pre[i] = who[i]->pre;
        in.extend[i] = !g_row_policy && g_draft_depth == 2 && who[i]->K > 1;
        in.slot[i] = int(who[i] - run.data());
    }
    // Dead MTP scratch. Use pinned staging so the upload cannot wait
    // for the pending draft forward. The previous call drained this stream.
    static float* temps = nullptr;
    if (!temps) CK(cudaMallocHost(&temps, BMAX*sizeof(float)));
    std::copy_n(it, n, temps);
    CK(cudaMemcpyAsync(s.xnorm, temps, n*sizeof(float), cudaMemcpyHostToDevice, st));
    k_argmax_mass<<<n,1024,0,st>>>(s.logits, VL(), g_rank*VL(), s.amax, s.xnorm);
    NC(ncclAllGather(s.amax, s.gmax, 3*n, ncclFloat, g_comm, st));
    auto* out = reinterpret_cast<BudgetResult*>(s.glog);
    if (!g_rank) k_budget_pick<<<1,2*BMAX,0,st>>>(s.gmax, in, out, n, batch, room,
        mid ? std::min(room,16) : room-n, level, mid, g_bg_cont, g_bg_keep);
    NC(ncclBroadcast(out, out, sizeof(BudgetResult), ncclUint8, 0, g_comm, st));
    BudgetResult result;
    CK(cudaMemcpyAsync(&result, out, sizeof(result), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    return result;
}

struct SatTrace {
    double ms[MAXT] = {};
    int rows[MAXT] = {};
    bool captured[MAXT] = {};
    double probe = 0;    // ms spent by QE_DRAW_STATS and QE_ROW_TRACE, not part of the step's cost
    bool ghost = false;  // QE_ROW_TRACE launched the second pass for every stream: nothing is learned from this step
    int swapped = -1;    // QE_DRAFT_SWAP: exchanges of this step, -1 without a choice
    long captures = 0;   // graphs captured before the target step
};
// T includes the normal first pass. Price each additional level once.
// QE_CHAIN_COST seeds the per-level EWMA until timings are available.
static double pass_ms[MAXT];
// Policy 9 learns one fixed fee per level and live batch band. The
// configured seed is only a fallback before the first clean measurement.
static double pass_ewma[PAD_SLOTS][(BMAX+15)/16][MAXT];
// A draft pass that also ran a check: its time is not the cost of the pass. (QE_GDN_DEFER and QE_HC_PARTS change no draft pass.)
static bool draft_extra() { return g_router_split == 2 || (g_moe_plan && g_moe_plan_check) || (wave_shape() && g_waves_check); }
static double pass_cost(int batch, int level) {
    const double measured = pass_ewma[pad_slot()][(batch-1)/16][level];
    return g_row_policy == 9 && measured > 0 ? measured : pass_ms[level];
}
static bool row_online;
static int on_off(const char* name) {
    const char* v = getenv(name);
    if (!v || !strcmp(v, "0")) return 0;
    if (!strcmp(v, "1")) return 1;
    fprintf(stderr, "%s must be 0 or 1\n", name); exit(2);
}
// rowcost.cuh. Both can change between two steps (rank 0 decides, the plan is broadcast): their learned state stays.
static int g_row_exact = on_off("QE_ROW_EXACT");
static int g_row_scale = on_off("QE_ROW_SCALE");
static RowCost g_cost[PAD_SLOTS];  // per QE_ROW_PAD value: padding changes the cost of a width
static double row_time_between(int rows) {  // the rule of the options off
    const double* ms = row_ms();
    const int hi = (rows + 15) / 16 * 16;
    if (hi == 16 || hi == rows) return ms[hi];
    return ms[hi] + (ms[hi-16] - ms[hi]) * (hi-rows)/16.;
}
static double row_time(int rows, int streams) {
    if (g_row_exact || g_row_scale)
        return g_cost[pad_slot()].time(row_ms(), rows, streams, g_row_exact, g_row_scale);
    return row_time_between(rows);
}
// Use of these costs by the plans of rank 0 (rank 1 receives the plans): prices read, plans made with them, plans of
// policies 8 and 9 whose row count differs from the one the rule of the options off gives for the same drafts.
struct CostUse { unsigned long long reads = 0, plans = 0, changed = 0; };
static CostUse g_cost_use;

// rowfew.hpp. QE_ROW_FEW=N: with N conversations or fewer (0 to 15, 0 = off; not given: 4 or 0, chosen in engine.cu), policy 9 decides row by row and up to four drafts deep.
// repeat.hpp. QE_ROW_REPEAT=1: in the same steps, the text also gives drafts, up to seven for a conversation in one of the first eight slots.
static int g_row_few = [] {
    const char* v = getenv("QE_ROW_FEW");
    if (!v) return 0;
    char* end; const long n = strtol(v, &end, 10);
    if (*v >= '0' && *v <= '9' && !*end && n <= RowFew::N) return int(n);
    fprintf(stderr, "QE_ROW_FEW must be 0..%d\n", RowFew::N); exit(2);
}();
static RowFew g_few;
static bool few_step(int streams) { return g_row_policy == 9 && streams <= g_row_few; }
static int few_depth() { return g_sat_mtp == 3 && g_draft_depth == 3 ? RowFew::DEEP : std::min(g_draft_depth, RowFew::DEEP+0); }  // an explicit depth is kept
static unsigned long long g_few_deep;  // plans of rank 0 with more than one draft for a conversation
static bool text_step(int streams) { return g_row_repeat && few_step(streams); }
static struct { unsigned long long drafts = 0, right = 0; } g_text_run;  // rank 0: drafts of the text verified, accepted
// Drafts of a chain that ends with the text. 4 is what a request asks by default; any other number is kept.
static int text_depth(const Seq& q, int length) {
    return std::min({q.K == 4 ? RepeatState::D : q.K, snap_depth(q.slot), int(q.max_new - long(q.out.size()) - 1), MAXLEN - length - 2});
}

struct MarginalPlan {
    struct Bid { double gain; int i, depth = 1; };
    std::vector<Bid> bids;
    std::vector<RowFew::Bid> few;
    int rows = 0, base[BMAX] = {}, chosen[BMAX] = {};
    double tokens = 0, best = 0, links = 0;
    int streams = 1;
    const State* text = nullptr;  // QE_ROW_REPEAT, rank 0: where the conversations are written. Then plan = drafts | (Seq::from + 1) << 8
    double price(int r, bool off = false) const {
        if (off || !(g_row_exact || g_row_scale)) return row_time_between(r);
        ++g_cost_use.reads;
        return row_time(r, streams);
    }

    // Hold depth fixed to amortize the pass across its bids. A rounded
    // plan with its fee must also beat the best shallower plan.
    void improve(double fees, int limit, int* out) {
        std::stable_sort(bids.begin(), bids.end(),
            [](Bid a, Bid b) { return a.gain > b.gain; });
        double e = tokens, time = price(rows) + fees;
        int take = 0;
        bool rounding = false;
        for (int k = 0; k < int(bids.size()) && rows+k < limit; ++k) {
            const double next = price(rows+k+1) + fees;
            // g/delta_T > E/T, also well-defined for a flat bucket.
            if (bids[k].gain*time <= e*(next-time)) {
                if (!k || (rows+k)%16 == 0) break;
                // The optimum is inside this interval. Compare its two
                // bounding steps, never exceeding the cap or padding.
                rounding = true;
            }
            e += bids[k].gain;
            time = next;
            if ((rows+k+1)%16) continue;
            if (e/time > best) { best = e/time; take = k+1; }
            if (rounding) break;
        }
        if (!take) return;
        std::copy_n(base, BMAX, out);
        for (int k = 0; k < take; ++k) ++out[bids[k].i];
    }

    // Policies 8 and 9. Compare complete plans, including ones that need both
    // extra passes to fill a block. Only actual bids survive to the next
    // round, when new confidences replace forecasts for the active chains.
    void pick_steps(const std::vector<Seq>& run, const std::vector<Seq*>& who,
                    int level, int limit, int* plan, bool off = false) const {  // off: costs of the options off
        const int n = int(run.size());
        const bool scaled = g_row_scale && !off;
        std::copy_n(base, n, plan);
        if (rows >= limit) return;
        auto pool = bids;
        const int depth = std::min(3, g_draft_depth);
        for (const Seq* q : who) {
            if (ended(q->d.back()) || !q->row.ready()) continue;
            const auto& h = q->row;
            double gain = h.gain[level-1];
            for (int d = level+1; d <= depth && d <= q->Kn; ++d) {
                gain *= h.calibrated(d-1, h.predict(d-1));
                pool.push_back({gain, int(q - run.data()), d});
            }
        }
        // Products never increase. Stable ties put parents first.
        std::stable_sort(pool.begin(), pool.end(),
            [](Bid a, Bid b) { return a.gain > b.gain; });

        // Try each depth ceiling so a costly pass cannot crowd out a
        // cheaper, shallower plan. Price only levels used by this prefix.
        double rate = tokens / price(rows, off);
        struct Step { double rate = 0; int counts[BMAX]; };
        Step steps[DMAX_CAP/16 + 1];
        for (int cap = 1; cap <= depth; ++cap) {
            int counts[BMAX];
            std::copy_n(base, n, counts);
            int total = rows, paid = 1;
            double e = tokens, fees = 0;
            for (const Bid& b : pool) {
                if (total == limit || b.gain <= 0) break;
                if (b.depth > cap) continue;
                ++counts[b.i];
                while (paid < b.depth) fees += pass_cost(n, ++paid);
                e += b.gain;
                // Compare at 16-row boundaries. A losing +16 must not
                // hide a winning +32 on a non-linear measured curve.
                if (++total % 16) continue;
                if (scaled && !RowCost::proposed(total)) continue;
                const double next = e / (price(total, off) + fees);
                if (g_row_policy == 9) {
                    Step& step = steps[total/16];
                    if (next > step.rate) {
                        step.rate = next;
                        std::copy_n(counts, n, step.counts);
                    }
                } else if (next > rate) {
                    rate = next;
                    std::copy_n(counts, n, plan);
                }
            }
        }
        // Compare the best plan at each size against the last qualifying
        // smaller plan, starting with off. A losing boundary can be skipped.
        if (g_row_policy == 9) {
            int chosen = rows;
            for (int k = rows/16 + 1; k <= limit/16; ++k) {
                if (steps[k].rate >= 1.02 * rate) {
                    rate = steps[k].rate;
                    std::copy_n(steps[k].counts, n, plan);
                    chosen = 16*k;
                }
            }
            if (scaled) {  // a width left aside too long is tried for a few steps
                double rates[DMAX_CAP/16 + 1];
                for (int k = 0; k <= DMAX_CAP/16; ++k) rates[k] = steps[k].rate;
                const int total = g_cost[pad_slot()].trial(level, chosen, rate, rates, limit);
                if (total != chosen) std::copy_n(steps[total/16].counts, n, plan);
            }
        }
    }

    void pick_few(std::vector<Seq>& run, const std::vector<Seq*>& who, const float* prob,
                  int level, int limit, int* plan) {
        const int n = int(run.size()), j = level-1;
        for (int i = 0; i < int(who.size()); ++i) {
            auto& h = who[i]->row;  // for the steps of more conversations: the same verdicts, read as policy 9 reads them
            h.prior[j] = h.predict(j, prob[i]);
            h.gain[j] = (j ? h.gain[j-1] : 1.) * h.calibrated(j, h.prior[j]);
            auto& f = who[i]->few;
            const double link = f.draw(g_few.trust, j, prob[i]);
            if (text) who[i]->rep.add(text->tokens[who[i]->slot], who[i]->x, who[i]->d.back(), link, text_depth(*who[i], int(text->tokens[who[i]->slot].size())), ended);
            else if (who[i]->Kn >= level) few.push_back({f.gain[j], int(who[i] - run.data()), level});
        }
        if (text) {
            for (auto& q : run) q.rep.gain.resize(std::min(int(q.rep.head.size()), std::max(0, q.Kn)));
            for (Seq* q : who) {
                if (ended(q->d.back()) || q->Kn <= level) continue;
                double gain = q->rep.gain.back();
                for (int d = level+1; d <= q->Kn; ++d) q->rep.gain.push_back(gain *= q->few.unseen(d-1));
            }
            std::vector<const RepeatState*> all;
            for (auto& q : run) all.push_back(&q.rep);
            int from[RowFew::N];
            g_few.choose(all, level, limit, plan, from);
            const int most = *std::max_element(plan, plan+n);
            bool last = true;
            for (int i = 0; i < n; ++i) last &= (from[i] < 0 ? plan[i] : from[i]) <= level;
            g_few_deep += most > 1 && last;
            for (int i = 0; i < n; ++i) plan[i] |= (from[i]+1) << 8;
            return;
        }
        auto pool = few;
        for (const Seq* q : who) {
            if (ended(q->d.back())) continue;
            double gain = q->few.gain[j];
            for (int d = level+1; d <= q->Kn; ++d) pool.push_back({gain *= q->few.unseen(d-1), int(q - run.data()), d});
        }
        g_few.plan(std::move(pool), n, level, limit, plan);
        const int most = *std::max_element(plan, plan+n);
        g_few_deep += most > 1 && most <= level;
    }

    void pick(std::vector<Seq>& run, const std::vector<Seq*>& who, const float* prob,
              int level, int limit, int* plan) {
        const int n = int(run.size()), j = level-1;
        if (few_step(n)) { pick_few(run, who, prob, level, limit, plan); return; }
        streams = n;
        if (!j) { rows = n; tokens = n; }
        else if (g_row_policy == 7) links += pass_ms[level];
        for (int i = 0; i < int(who.size()); ++i) {
            Seq& q = *who[i];
            auto& h = q.row;
            h.prior[j] = h.predict(j, prob[i]);
            h.gain[j] = (j ? h.gain[j-1] : 1.) * h.calibrated(j, h.prior[j]);
            const int s = int(&q - run.data());
            if (!j) {
                h.base = base[s] = plan[i];
                rows += h.base;
                tokens += h.base * h.gain[0];
                if (h.base || !h.ready()) continue;
            }
            if (q.Kn >= level) bids.push_back({h.gain[j], s, level});
        }
        const bool costs = g_row_exact || g_row_scale;
        g_cost_use.plans += costs;
        if (g_row_policy == 8 || g_row_policy == 9) {
            pick_steps(run, who, level, limit, plan);
            if (costs) {
                int before[BMAX] = {};
                pick_steps(run, who, level, limit, before, true);
                g_cost_use.changed += std::accumulate(plan, plan+n, 0) != std::accumulate(before, before+n, 0);
            }
            return;
        }
        // Off's stable first selection is immutable. No improvement
        // means chosen == base, including solo, ties and retry.
        if (!j) {
            best = tokens / price(rows);
            std::copy_n(base, n, chosen);
        }
        improve(links, limit, chosen);
        std::copy_n(chosen, n, plan);
        if (level >= g_draft_depth || rows >= limit) return;

        // Only buy a pass if its forecast beats the best actual plan.
        // Products are nonincreasing. Stable depth order puts parents
        // before their children even on ties. Re-score after the pass.
        auto forecast = *this;
        for (Seq* q : who) {
            if (q->Kn <= level || ended(q->d.back())) continue;
            const auto& h = q->row;
            forecast.bids.push_back({h.gain[j] * h.calibrated(level, h.predict(level)), int(q-run.data())});
        }
        if (forecast.bids.size() > bids.size())
            forecast.improve(links + pass_ms[level+1], limit, plan);
    }
};

// Same deterministic solo gates as the non-budgeted chain. The first
// MTP pass has already consumed the prompt tail or the last accepted rows.
static int solo_pick(Scratch& s, Seq& q, int pos, int level, int& id, cudaStream_t st) {
    const bool greedy = q.sp.temperature <= 0.f;
    const bool gap = g_adaptive && depth_mode14 && g_world == 2 &&
                     !greedy && !gate_sampled && q.K == 4;
    const bool prefix = g_adaptive && gate_mode == 2 && q.K > 1 && (greedy || gate_sampled);
    const bool legacy = g_adaptive && gate_mode == 1 && greedy && q.K == 4;
    bool more = true;
    if (gap) {
        id = depth_pick14(s, q.sp, pos + level, level-1, more, st);
    } else if (prefix || legacy) {
        float p;
        const float it = greedy ? 1.f : 1.f / std::max(.05f, q.sp.temperature);
        id = confident_draft(s, p, st, it);
        q.pre = level == 1 ? p : q.pre * p;
        if (prefix && level > 1 && q.pre < gate_keep) return 0;
        more = prefix ? q.pre >= gate_cont && level < gate_kmax : q.pre >= .4f;
    } else {
        id = next_token(s, 0, st);
        more = level < q.rate.best(q.K);
    }
    return 1 + (more && level < q.Kn && !ended(id));
}

static const int g_mtp_chain1 = tile_mode("QE_MTP_CHAIN1");
static bool chain1_enabled() {
    return g_mtp_chain1 && g_world == 2 && !g_no_comm && !g_row_policy &&
           g_sat_mtp == 3 && g_draft_depth == 3 && g_sat_rows > 1;
}

// By value: no reuse of prepare()'s pinned inputs while the first pass is pending.
struct ChainStep { int dst[BMAX], slot[BMAX], pos[BMAX]; };
__global__ void k_chain1(const float* best, int n, int64_t* out, const ChainStep step, int next,
        const bf16* S, bf16* hidden, int* ids, int* pos, int* slot, int* seg) {
    const int i = blockIdx.x, t = threadIdx.x, d = step.dst[i];
    if (!i && next && t < BMAX) {
        seg[3*BMAX+t] = -1;
        if (t >= next) { seg[3*t] = next; seg[3*t+1] = seg[3*t+2] = 0; }
    }
    if (!t) {
        const float* a = best + 2*i;
        const float* b = a + 2*n;
        const int id = int((b[0] > a[0] || (b[0] == a[0] && b[1] < a[1])) ? b[1] : a[1]);
        out[i] = id;
        if (d >= 0) {
            ids[d] = id; pos[d] = step.pos[i]; slot[d] = step.slot[i];
            seg[3*d] = d; seg[3*d+1] = 1; seg[3*d+2] = step.slot[i];
        }
    }
    if (d >= 0)
        for (int j = t; j < HH/8; j += blockDim.x)
            reinterpret_cast<uint4*>(hidden+d*HH)[j] = reinterpret_cast<const uint4*>(S+i*HH)[j];
}

static void chain1(const Model& m, State& state, Scratch& s, std::vector<Seq>& run,
        cudaStream_t st, SatTrace* trace, int rows, std::chrono::steady_clock::time_point start) {
    // PLE is idle until the next target. pid and pinned h_pid each hold 16*T int64s.
    Seq* owner[3*BMAX];
    int total = 0, levels = 0;
    static cudaEvent_t end[4] = {};
    for (int level = 1; ; ++level) {
        ChainStep step{};
        int n = 0, next = 0;
        for (auto& q : run) {
            if (level > 1 && q.Kn < level) continue;
            owner[total+n] = q.Kn >= level ? &q : nullptr;
            step.dst[n] = -1;
            if (q.Kn > level) {  // fill extends even a drafted EOS
                step.dst[n] = next++;
                step.slot[n] = q.slot;
                step.pos[n] = int(state.tokens[q.slot].size()) + level - 1;
                if (step.pos[n] >= MAXLEN) { fprintf(stderr, "QE_MTP_CHAIN1 context overflow\n"); exit(1); }
            }
            ++n;
        }
#line 1895
        pdl_launch(k_argmax_local, n, 1024, 0, st, s.logits, VL(), g_rank*VL(), s.amax);
        NC(ncclAllGather(s.amax, s.gmax, 2*n, ncclFloat, g_comm, st));
        k_chain1<<<n,256,0,st>>>(s.gmax, n, s.pid+total, step, next, s.S, s.mhin,
                                s.ids, s.pos, s.slot, s.seg);
        CK(cudaGetLastError());
        total += n;
        levels = level;
        if (trace) {
            if (!end[level]) CK(cudaEventCreate(&end[level]));
            CK(cudaEventRecord(end[level], st));
            trace->rows[level] = level == 1 ? rows : n;
        }
        if (!next) break;
        mtp_prepared(m, state, s, s.mhin, next, next, st, false);
    }
    CK(cudaMemcpyAsync(s.h_pid, s.pid, total*sizeof(int64_t), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    for (int i = 0; i < total; ++i) if (owner[i]) {
        owner[i]->d.push_back(int(s.h_pid[i]));
        owner[i]->qd.emplace_back();
    }
    if (trace) {
        // Charge staging and the single readback to level one.
        trace->ms[1] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count();
        for (int j = 2; j <= levels; ++j) {
            float ms;
            CK(cudaEventElapsedTime(&ms, end[j-1], end[j]));
            trace->ms[j] = ms;
            trace->ms[1] -= ms;
        }
    }
    static bool reported[4][2] = {};
    bool& seen = reported[levels][run.size() == BMAX];
    if (!seen) {
        seen = true;
        fprintf(stderr, "rank %d QE_MTP_CHAIN1=%d B=%zu levels=%d picks=%d\n",
                g_rank, g_mtp_chain1, run.size(), levels, total);
    }
}

// QE_ROW_TRACE=N (default 0; 8 for the replay of C9): one line per target step, for an offline replay of the draft
// policy. Every stream's first draft is known with its confidence, verified or not, and whether it was right (the
// target's first token says so in every case). One step in N, the second draft of every stream is computed too, by an MTP
// pass whose result is only traced: plan, drafts and tokens are those of the option off. Written by rank 0 to
// QE_ROW_TRACE_FILE (else stderr); both ranks need the same N, since the extra pass exchanges data.
//   ROWT step streams rows base ghost admissions ms pass2 pass3 | slot:ready:base:p1:gain1:right1:p2:right2:drafts:accepted ...
//   p1, p2: head's confidence; gain1: calibrated; right: 1, 0, or -1 unknown (second draft: first one wrong, or not computed: p2 = -1)
static int g_row_trace = getenv("QE_ROW_TRACE") ? std::max(0, atoi(getenv("QE_ROW_TRACE"))) : 0;
static void row_trace(const std::vector<Seq>& run, int rows, double ms, const SatTrace& t, size_t admissions) {
    static FILE* f = [] {
        const char* p = getenv("QE_ROW_TRACE_FILE");
        FILE* x = p && *p ? fopen(p, "w") : stderr;
        if (!x) { fprintf(stderr, "QE_ROW_TRACE_FILE: cannot write %s\n", p); x = stderr; }
        return x;
    }();
    static long step = 0;
    int base = int(run.size());
    for (auto& q : run) base += q.row.base;
    std::string o; char b[160];
    snprintf(b, sizeof b, "ROWT %ld %zu %d %d %d %zu %.3f %.3f %.3f |", ++step, run.size(), rows, base, int(t.ghost), admissions, ms, t.ms[2], t.ms[3]);
    o = b;
    for (auto& q : run) {
        const int right1 = q.tr_id[0] < 0 ? -1 : q.g[0] == q.tr_id[0];
        const int right2 = q.tr_id[1] < 0 || right1 != 1 || q.a < 1 || q.g.size() < 2 ? -1 : int(q.g[1] == q.tr_id[1]);
        snprintf(b, sizeof b, " %d:%d:%d:%.4f:%.4f:%d:%.4f:%d:%zu:%d", q.slot, int(q.row.ready()), q.row.base, q.tr_p[0], q.row.gain[0],
                 right1, q.tr_id[1] < 0 ? -1. : q.tr_p[1], right2, q.d.size(), q.a);
        o += b;
    }
    fprintf(f, "%s\n", o.c_str());
    if (step % 64 == 0) fflush(f);
}

// QE_ROW_RATE=N (default 0, rank 0): every N clean steps, tokens per ms by stream count and row count, extra MTP passes
// included, one line per combination of (QE_ROW_PAD, QE_ROW_EXACT, QE_ROW_SCALE). A width is judged on this, not on ms.
static const int g_row_rate = getenv("QE_ROW_RATE") ? std::max(0, atoi(getenv("QE_ROW_RATE"))) : 0;
static void row_rate(int streams, int rows, int tokens, double ms) {
    struct Sum { long n = 0, tokens = 0; double ms = 0; };
    static std::map<std::array<int, 5>, Sum> all;
    static long steps = 0;
    Sum& x = all[{g_row_pad, g_row_exact, g_row_scale, streams, rows}];
    ++x.n; x.tokens += tokens; x.ms += ms;
    if (++steps % g_row_rate) return;
    for (auto& [k, v] : all) if (v.n >= 5)
        fprintf(stderr, "ROWRATE pad=%d exact=%d scale=%d B=%d rows=%d n=%ld ms=%.2f tokens=%.2f tok/ms=%.4f\n",
                k[0], k[1], k[2], k[3], k[4], v.n, v.ms/v.n, double(v.tokens)/v.n, v.tokens/v.ms);
}
// Rank 0, the only one that plans. Printed when the number of plans made with these costs doubles: a run whose plans never
// read them prints nothing.
static void row_cost_report(int rows) {
    static unsigned long long steps = 0, odd = 0, next = 64;
    ++steps; odd += rows > 16 && rows % 16;
    const CostUse& u = g_cost_use;
    if (!u.reads || u.plans < next) return;
    while (next <= u.plans) next *= 2;
    std::string o; char b[96];
    const RowCost& c = g_cost[pad_slot()];
    snprintf(b, sizeof b, " clean=%ld rejected=%ld trials=%ld/%ld", c.clean, c.rejected, c.probes, c.probe_steps); o += b;
    if (g_row_scale) { snprintf(b, sizeof b, " scale=%.3f,%.3f,%.3f,%.3f", c.scale[0], c.scale[1], c.scale[2], c.scale[3]); o += b; }
    for (int r = 17; r < DMAX_CAP; ++r) if (c.n_ratio[r] >= 4) { snprintf(b, sizeof b, " %d:%.3f(%d)", r, c.ratio[r], c.n_ratio[r]); o += b; }
    fprintf(stderr, "rank %d ROW_COST exact=%d scale=%d plans=%llu changed=%s prices read=%llu steps=%llu not multiple of 16=%llu%s\n",
            g_rank, g_row_exact, g_row_scale, u.plans, g_row_policy == 7 ? "not counted" : std::to_string(u.changed).c_str(), u.reads, steps, odd, o.c_str());
}

#include "draft_swap.cuh"
static void budget_drafts(const Model& m, State& state, Scratch& s, std::vector<Seq>& run,
                          const bf16* previous, cudaStream_t st, int hot, SatTrace* trace) {
    SwapStep swap;
    const int batch = (int)run.size();
    const bool adaptive = g_row_policy == 5;
    const bool cold = adaptive && !hot;
    const bool marginal = marginal_rows();
    MarginalPlan allocation;
    const bool solo = g_row_policy && !cold && !marginal && batch == 1;
    const bool recent = g_row_policy == 3 && !solo;
    // Batched policy 4 uses the actual policy-off selector at depth one,
    // including the device path, tie order, retry and host fallback.
    const bool hybrid = g_row_policy == 4 && !solo;
    const bool curve = g_row_policy && !hybrid && !cold && !marginal;
    const int depth = hybrid || cold || marginal ? 1 : g_draft_depth;
    RecentPlan policy{batch, double(batch)};
    const bool mid = g_sat_mid_rows && batch >= 25 && batch <= 32;
    int limit = mid ? std::min(g_sat_rows, g_sat_mid_rows) : g_sat_rows;
    const int base = std::min({96, limit, s.T});
    if (marginal) {
        limit = std::min(limit, s.T);
        if (batch < g_row_minseq) limit = std::min(base, 2*batch);
        for (auto& q : run) {
            q.row.base = 0;
            q.Kn = std::min({q.K, few_step(batch) ? few_depth() : g_draft_depth, snap_depth(q.slot),
                             int(q.max_new - long(q.out.size()) - 1)});
        }
    } else if (cold) {
        limit = base;  // same selector, including solo, as policy 0 at SAT_MTP=1
    } else if (g_row_policy) {
        int possible = batch;
        for (auto& q : run) {
            // One target token is guaranteed even with no drafts.
            const int cap = solo ? std::min(4, limit-1) : (recent || hybrid ? std::min(3, g_sat_mtp) : g_sat_mtp);
            q.Kn = std::min({q.K, cap, snap_depth(q.slot),
                             int(q.max_new - long(q.out.size()) - 1)});
            if (adaptive && (!q.promoted || batch < g_row_minseq)) q.Kn = std::min(q.Kn, 1);
            possible += q.Kn;
        }
        limit = g_row_budget[batch][std::min({limit, possible, s.T})];
        // When firsts compete (64 streams), one promotion can buy at
        // most one extra first. All-hot batches get the full policy 1 curve.
        if (adaptive && hot < batch && 2 * batch > base)
            limit = std::min(limit, base + hot);
    }
    int room = (hybrid || marginal ? base : limit) - batch;
    if (room < 0) abort();
    std::vector<SegIn> segs;
    std::vector<Seq*> who;
    const auto start = std::chrono::steady_clock::now();
    int rows = 0;
    const bf16* src[BMAX];
    bool contiguous = true;
    for (auto& q : run) {
        q.d.clear(); q.qd.clear(); q.ng = false; q.dw.clear(); q.tr_id[0] = q.tr_id[1] = -1;
        const bool fresh = q.g.empty();
        if (!room && (fresh || g_sat_rows == 1)) continue;  // prompt KV already complete
        const int n = fresh ? 1 : q.a + 1;
        src[segs.size()] = fresh ? s.sat_prompt + (size_t)q.slot * HH : previous + (size_t)q.r0 * HH;
        contiguous &= !fresh && q.r0 == rows;
        const int end = (int)state.tokens[q.slot].size();
        segs.push_back({q.slot, fresh ? &q.x : q.g.data(), n, end - n});
        who.push_back(&q);
        rows += n;
    }
    if (segs.empty()) return;
    // Accepted rows may already fill DMAX before new admissions. Cache
    // all but the last row per segment first. PLE scratch survives MTP.
    if (rows > s.T) {
        std::vector<SegIn> prefix;
        int p = 0;
        for (size_t i = 0; i < segs.size(); ++i) {
            auto& g = segs[i];
            const int k = g.n - 1;
            if (k) {
                prefix.push_back({g.slot, g.toks, k, g.pos0});
                CK(cudaMemcpyAsync(s.mhin + size_t(p)*HH, src[i], size_t(k)*HH*2, cudaMemcpyDeviceToDevice, st));
                p += k;
            }
            CK(cudaMemcpyAsync(s.pout + i*HH, src[i] + size_t(k)*HH, HH*2, cudaMemcpyDeviceToDevice, st));
            g = {g.slot, g.toks+k, 1, g.pos0+k};
        }
        mtp_forward(m, state, s, s.mhin, prefix, st, true);
        previous = s.pout;
        contiguous = true;
    }
    if (!contiguous) {
        int dst = 0;
        for (size_t i = 0; i < segs.size(); ++i) {
            CK(cudaMemcpyAsync(s.mhin + (size_t)dst * HH, src[i], (size_t)segs[i].n * HH * 2, cudaMemcpyDeviceToDevice, st));
            dst += segs[i].n;
        }
    }
    mtp_forward(m, state, s, contiguous ? previous : s.mhin, segs, st, !room);
    if (!room) {
        if (g_sat_stats) {
            static double total = 0;
            static long calls = 0;
            CK(cudaStreamSynchronize(st));
            total += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            if (++calls % g_sat_stats == 0)
                fprintf(stderr, "rank %d MTP cache-only: %ld calls, %.3f ms/call\n", g_rank, calls, total / calls);
        }
        return;
    }

    // The text is searched while the GPU computes the first pass.
    const bool text = marginal && text_step(batch);
    if (text) for (auto& q : run) q.from = -1;
    if (text && !g_rank) {
        allocation.text = &state;
        for (auto& q : run) q.rep.begin(state.tokens[q.slot], q.x, ended);
    }
    auto tick = start;
    // QE_ROW_TRACE=N: one step in N, every stream gets a second draft, for the trace only. Both ranks count alike.
    static long trace_calls = 0;
    const bool ghost_step = marginal && g_row_trace && trace_calls++ % g_row_trace == 0 && g_draft_depth >= 2;
    std::vector<Seq*> ghosts;  // their rows follow those of who in the second pass
    const bool fill = !curve && depth >= 3;
    if (fill) {
        // Level-major, breaking ties in run order. Both ranks know every K.
        int left = room;
        for (auto& q : run) q.Kn = 0;
        for (int j = 1; j <= depth && left; ++j)
            for (auto& q : run) if (left && q.K >= j) { ++q.Kn; --left; }
    }
    const bool chain = fill && chain1_enabled() && !s.prompt;
    if (chain && g_mtp_chain1 == 1) return chain1(m, state, s, run, st, trace, rows, start);
    // Check mode shares the first MTP pass. Save its compact state in dead PLE
    // scratch and its restored shard above QE_MTP_LAST=2's local reference.
    auto seed = [&](bool restore) {
        float* saved = s.glog + size_t(s.logit_rows)*VL();
        CK(cudaMemcpyAsync(restore ? s.S : s.pout, restore ? s.pout : s.S,
                           size_t(batch)*HH*2, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(restore ? s.logits : saved, restore ? saved : s.logits,
                           size_t(batch)*VL()*sizeof(float), cudaMemcpyDeviceToDevice, st));
    };
    if (chain) seed(false);
    // First proposals compete by confidence. As in QE_ALLOC=2, spend remaining
    // rows on the strongest prefixes, then test the product against the keep gate.
    for (int level = 1; ; ++level) {
        const int n = (int)who.size();
        float it[BMAX], prob[BMAX] = {};
        for (int i = 0; i < n; ++i) {
            const float t = who[i]->sp.temperature;
            it[i] = t > 0 ? 1.f / std::max(0.05f, t) : 1.f;
        }
        for (int i = 0; i < int(ghosts.size()); ++i) {
            const float t = ghosts[i]->sp.temperature;
            it[n+i] = t > 0 ? 1.f / std::max(0.05f, t) : 1.f;
        }
        std::vector<int> ids;
        int plan[BMAX] = {};  // 0 discard, 1 keep, 2 keep and extend
        const bool rerank = !curve && !fill && mid && level == 2 && depth == 2;
        const int count = rerank ? batch : n;
        auto reference = [&] {
        // Only a contested policy-off allocation needs current confidence.
        ids = recent && (level > 1 || 2*batch <= std::min(96, limit))
            ? next_tokens(s, 0, n, st) : confident_drafts(s, n, it, prob, st);
        if (recent) {
            if (!g_rank) policy.pick(who, ids, prob, level, limit, plan);
        } else if (rerank) {
            // Now plan indexes run, not the compacted second-pass batch.
            if (!g_rank) {
                std::vector<std::pair<float, int>> bids;
                for (int i = 0; i < batch; ++i)
                    if (!run[i].d.empty()) bids.emplace_back(run[i].pre, i);
                for (int i = 0; i < n; ++i) {
                    const float p = who[i]->pre * prob[i];
                    if (p >= g_bg_keep)
                        bids.emplace_back(std::min(p, who[i]->pre), int(who[i] - run.data()));
                }
                // Firsts precede seconds on ties, so a selected second has its first.
                std::stable_sort(bids.begin(), bids.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });
                for (int j = 0; j < std::min(room, (int)bids.size()); ++j)
                    ++plan[bids[j].second];
            }
        } else if (!g_rank) {
            if (level == 1 || curve) {
                std::vector<int> order;
                for (int i = 0; i < n; ++i) {
                    if (curve && who[i]->Kn < level) continue;
                    if (level > 1) prob[i] *= who[i]->pre;
                    order.push_back(i);
                }
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return prob[a] > prob[b]; });
                if (adaptive && level == 1 && hot && hot < batch && room < int(order.size()))
                    std::stable_partition(order.begin(), order.end(),
                        [&](int i) { return who[i]->promoted; });
                // Reserve this level first. Only the strongest prefixes get another MTP pass.
                const int eligible = int(order.size());
                int extra = mid && !curve ? std::min(room, 16) : room - eligible;
                for (int j = 0; j < std::min(eligible, room); ++j) {
                    const int i = order[j];
                    plan[i] = 1;
                    const bool extend = curve ? level < who[i]->Kn && !ended(ids[i])
                        : depth == 2 && who[i]->K > 1 && prob[i] >= g_bg_cont;
                    if (extra > 0 && extend) {
                        plan[i] = 2;
                        --extra;
                    }
                }
            } else {
                for (int i = 0; i < n; ++i) plan[i] = who[i]->pre * prob[i] >= g_bg_keep;
            }
        }
        // Separate from the pipelined STEP socket. s.ids is dead until prepare().
        if (g_world > 1 && (curve || level > 1 || room < n || ((mid || room > n) && depth == 2))) {
            if (!g_rank) CK(cudaMemcpyAsync(s.ids, plan, count * sizeof(int), cudaMemcpyHostToDevice, st));
            NC(ncclBroadcast(s.ids, s.ids, count, ncclInt, 0, g_comm, st));
            CK(cudaMemcpyAsync(plan, s.ids, count * sizeof(int), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
        } else if (g_rank) std::fill_n(plan, n, 1);
        };
        if (marginal && level > 1) {
            ids = confident_drafts(s, n + int(ghosts.size()), it, prob, st);
        } else if (solo) {
            Seq& q = run.front();
            ids.resize(1);
            plan[0] = solo_pick(s, q, int(state.tokens[q.slot].size()), level, ids[0], st);
        } else if (fill) {
            ids = next_tokens(s, 0, n, st);
            for (int i = 0; i < n; ++i)
                plan[i] = (who[i]->Kn >= level) + (who[i]->Kn > level);
        } else if (hybrid && level > 1) {
            ids = next_tokens(s, 0, n, st);
            for (int i = 0; i < n; ++i) {
                if (who[i]->shadow == -2) who[i]->shadow = ids[i];
                else plan[i] = 1;  // already paid for at the preceding level
            }
        } else if (!recent && curve && room == n &&
                   std::all_of(who.begin(), who.end(), [level](const Seq* q) { return q->Kn >= level; })) {
            // A full final level (e.g. 64 firsts at 128 rows) needs no scoring or plan exchange.
            ids = next_tokens(s, 0, n, st);
            std::fill_n(plan, n, 1);
        } else if (curve || !g_mtp_last || g_world != 2 || s.prompt || g_no_comm) {
            reference();
        } else {
            const bool fixed = level == 1 && room >= n &&
                               (depth != 2 || (!mid && room == n));
            BudgetResult r{};
            if (fixed) {
                // Uncontested off plan. Same argmax and ties, plus the mass.
                auto best = marginal ? confident_drafts(s, n, it, r.prob, st) : next_tokens(s, 0, n, st);
                std::copy_n(best.data(), n, r.id);
                std::fill_n(r.plan, n, 1);
            } else r = budget_pick(s, run, who, it, room, level, mid, st);
            if (r.retry || g_mtp_last == 2) {
                reference();
                if (g_mtp_last == 2 &&
                    (!std::equal(ids.begin(), ids.end(), r.id) ||
                     !std::equal(plan, plan+count, r.plan) ||
                     (!fixed && memcmp(prob, r.prob, n*sizeof(float))))) {
                    fprintf(stderr, "rank %d QE_MTP_LAST mismatch level=%d n=%d\n", g_rank, level, n);
                    abort();
                }
            } else {
                ids.assign(r.id, r.id+n);
                std::copy_n(r.prob, n, prob);
                std::copy_n(r.plan, count, plan);
            }
        }
        if (hybrid && level < 3 && policy.rows < limit)
            policy.pick(who, ids, prob, level, limit, plan);
        auto record_pass = [&] {
            if (!trace) return;
            const auto t = std::chrono::steady_clock::now();
            trace->ms[level] = std::chrono::duration<double, std::milli>(t - tick).count();
            trace->rows[level] = level == 1 ? rows : n;
            tick = t;
        };
        if (g_row_policy != 9) record_pass();
        if (marginal) {
            // Provisional MTP prefixes only. No target, sampling or commit
            // sees these until we truncate to the final counts below.
            for (int i = 0; i < n; ++i) who[i]->d.push_back(ids[i]);
            if (!g_rank && !swap.on) allocation.pick(run, who, prob, level, limit, plan);
            if (!g_rank) swap.choose(run, who, prob, level, plan);
            // Timing is local. Rank zero owns both pass launches and counts.
            int message[RowFew::N * (1 + RepeatState::D)] = {};  // with drafts of the text: counts, then the added tokens
            const int size = text ? batch * (1 + RepeatState::D) : batch;
            if (text && !g_rank)
                for (int i = 0; i < batch; ++i) if (plan[i] >> 8) {
                    const int k = (plan[i] >> 8) - 1;
                    std::copy_n(run[i].rep.words[k].begin(), (plan[i] & 255) - k, message + batch + i*RepeatState::D);
                }
            if (text) std::copy_n(plan, batch, message);
            int* sent = text ? message : plan;
            if (g_world > 1) {
                if (!g_rank) CK(cudaMemcpyAsync(s.ids, sent, size*sizeof(int), cudaMemcpyHostToDevice, st));
                NC(ncclBroadcast(s.ids, s.ids, size, ncclInt, 0, g_comm, st));
                CK(cudaMemcpyAsync(sent, s.ids, size*sizeof(int), cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
            }
            int count[BMAX];  // drafts verified; plan becomes the drafts of the head, which is what the passes depend on
            if (text) for (int i = 0; i < batch; ++i) {
                run[i].from = (message[i] >> 8) - 1; count[i] = message[i] & 255;
                plan[i] = run[i].from < 0 ? count[i] : run[i].from;
            }
            swap.received(run, s, level, plan, st);
            if (trace && swap.on) trace->swapped = swap.moved;
            // Include the incremental planning and synchronized broadcast,
            // even if all the proposals from this pass are discarded.
            if (g_row_policy == 9) record_pass();
            if (g_draw_stats || g_row_trace) {
                const auto t0 = std::chrono::steady_clock::now();
                std::vector<Seq*> seen = who;
                seen.insert(seen.end(), ghosts.begin(), ghosts.end());
                if (g_row_trace && level <= 2)
                    for (int i = 0; i < int(seen.size()); ++i) { seen[i]->tr_id[level-1] = ids[i]; seen[i]->tr_p[level-1] = prob[i]; }
                if (g_draw_stats) {
                    std::vector<const SampleParams*> sps; std::vector<int> pos;
                    for (Seq* q : seen) { sps.push_back(&q->sp); pos.push_back(int(state.tokens[q->slot].size()) + level); }
                    const auto obs = draw_probe(s, sps, pos, ids.data(), st);
                    for (int i = 0; i < int(seen.size()); ++i) seen[i]->dw.push_back(obs[i]);
                }
                if (trace) trace->probe += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                tick = std::chrono::steady_clock::now();  // the next pass starts here
            }
            ghosts.clear();
            if (ghost_step && level == 1)
                for (int i = 0; i < n; ++i)
                    if (plan[who[i] - run.data()] <= 1 && who[i]->Kn >= 2 && !ended(ids[i])) ghosts.push_back(who[i]);
            if (trace && !ghosts.empty()) trace->ghost = true;
            if (*std::max_element(plan, plan+batch) <= level && !ghosts.empty()) {
                // The chain served ends here. Its last pass is the trace's alone.
                const auto t0 = std::chrono::steady_clock::now();
                segs.clear();
                for (int i = 0, k = 0; i < n; ++i) if (k < int(ghosts.size()) && who[i] == ghosts[k]) {
                    CK(cudaMemcpyAsync(s.mhin + size_t(k)*HH, s.S + size_t(i)*HH, HH*2, cudaMemcpyDeviceToDevice, st));
                    segs.push_back({who[i]->slot, &who[i]->tr_id[0], 1, int(state.tokens[who[i]->slot].size())});
                    ++k;
                }
                mtp_forward(m, state, s, s.mhin, segs, st);
                const int k = int(ghosts.size());
                float gt[BMAX], gp[BMAX];
                for (int i = 0; i < k; ++i) { const float t = ghosts[i]->sp.temperature; gt[i] = t > 0 ? 1.f / std::max(0.05f, t) : 1.f; }
                const auto second = confident_drafts(s, k, gt, gp, st);
                for (int i = 0; i < k; ++i) { ghosts[i]->tr_id[1] = second[i]; ghosts[i]->tr_p[1] = gp[i]; }
                if (g_draw_stats) {
                    std::vector<const SampleParams*> sps; std::vector<int> pos;
                    for (Seq* q : ghosts) { sps.push_back(&q->sp); pos.push_back(int(state.tokens[q->slot].size()) + 2); }
                    const auto obs = draw_probe(s, sps, pos, second.data(), st);
                    for (int i = 0; i < k; ++i) ghosts[i]->dw.push_back(obs[i]);
                }
                if (trace) trace->probe += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            if (*std::max_element(plan, plan+batch) <= level) {
                for (int i = 0; i < batch; ++i) {
                    run[i].d.resize(plan[i]);
                    if (text && run[i].from >= 0) {
                        const int* w = message + batch + i*RepeatState::D;
                        run[i].d.insert(run[i].d.end(), w, w + count[i] - run[i].from);
                    }
                    run[i].qd.resize(run[i].d.size());
                }
                return;
            }
            if (trace) tick = std::chrono::steady_clock::now();
        }
        if (rerank) {
            for (int i = 0; i < batch; ++i)
                if (!plan[i]) { run[i].d.clear(); run[i].qd.clear(); }
            for (int i = 0; i < n; ++i) if (plan[who[i] - run.data()] == 2) {
                who[i]->d.push_back(ids[i]);
                who[i]->qd.emplace_back();
            }
            return;
        }
        segs.clear();
        std::vector<Seq*> next;
        for (int i = 0; i < n; ++i) {
            Seq& q = *who[i];
            if (marginal) {
                if (plan[&q - run.data()] <= level) continue;
            } else {
                if (!plan[i]) continue;
                q.d.push_back(ids[i]); q.qd.emplace_back();
                if (curve) {
                    --room;
                    if (!solo && !recent && plan[i] == 2 && !g_rank) q.pre = prob[i];
                } else if (!fill && (mid || plan[i] == 2)) q.pre = prob[i];
                if (plan[i] != 2 && q.shadow != -2) continue;
            }
            CK(cudaMemcpyAsync(s.mhin + next.size() * HH, s.S + (size_t)i * HH, HH * 2, cudaMemcpyDeviceToDevice, st));
            segs.push_back({q.slot, &q.d.back(), 1, (int)state.tokens[q.slot].size() + level - 1});
            next.push_back(&q);
        }
        if (!ghosts.empty()) {  // after the served rows, which keep their places
            int k = 0;
            for (int i = 0; i < n && k < int(ghosts.size()); ++i) if (who[i] == ghosts[k]) {
                CK(cudaMemcpyAsync(s.mhin + (next.size() + k) * HH, s.S + (size_t)i * HH, HH * 2, cudaMemcpyDeviceToDevice, st));
                segs.push_back({who[i]->slot, &who[i]->tr_id[0], 1, (int)state.tokens[who[i]->slot].size() + level - 1});
                ++k;
            }
        }
        if (next.empty()) break;
        const auto graphs = g_mtp_graph.size();
        mtp_forward(m, state, s, s.mhin, segs, st);
        if (trace && g_row_policy == 9)
            trace->captured[level+1] = g_mtp_graph.size() != graphs;
        who.swap(next);
    }
    if (chain) {
        std::vector<std::vector<int>> ref(batch);
        for (int i = 0; i < batch; ++i) {
            ref[i].swap(run[i].d);
            run[i].qd.clear();
        }
        seed(true);
        s.nseg = batch;
        chain1(m, state, s, run, st, nullptr, rows, start);
        int compared = 0;
        for (int i = 0; i < batch; ++i) {
            const auto& d = run[i].d;
            if (ref[i] != d) {
                size_t j = 0;
                while (j < ref[i].size() && j < d.size() && ref[i][j] == d[j]) ++j;
                fprintf(stderr, "rank %d QE_MTP_CHAIN1 mismatch slot=%d counts=%zu/%zu level=%zu ids=%d/%d\n",
                        g_rank, run[i].slot, ref[i].size(), d.size(), j+1,
                        j < ref[i].size() ? ref[i][j] : -1, j < d.size() ? d[j] : -1);
                exit(3);
            }
            compared += int(d.size());
        }
        fprintf(stderr, "rank %d QE_MTP_CHAIN1 compared %d drafts B=%d\n", g_rank, compared, batch);
    }
}

// Batch-aware draft allocation (QE_ALLOC, default 2 = the confidence gate below; 0 = the fixed split of
// QE_BATCH_ROWS above; 1 = by acceptance history).
// QE_ALLOC=1: after a shared step, the next step's drafts are given to the sequences by greedy marginal gain: every
// sequence starts at 1 draft, then one more draft row goes, repeatedly, to the sequence whose next draft
// has the largest expected yield alpha_i^(k_i+1) (alpha_i = its own acceptance rate, DraftRate); of that
// greedy path the prefix kept is the one maximising
//     (expected tokens of the step, sum_i (1 - alpha_i^(k_i+1)) / (1 - alpha_i)) / (cost of the step).
// Step cost (ms) = piecewise-linear in the step's rows (QE_STEP_COST="rows:ms,rows:ms,...", ends extrapolated)
//                  + QE_CHAIN_COST per draft-chain level (max_i k_i - 1 extra MTP passes).
// Bounds: k_i <= the request's K, SNAPS and MAXT - 1; rows of the step <= QE_ALLOC_ROWS (default 16, the
// widest step the fused kernels and the RDMA exchange serve) and DMAX.
// QE_ROWSTAT=n prints every n shared steps the measured cost by row count, in QE_STEP_COST form (recalibration).
// The choice is a function of the sequences' acceptance histories only (same on both ranks). Drafts only
// change speed: greedy output is unchanged; a seeded sampled sequence's draws depend on its draft counts,
// hence on the sequences sharing its steps (as they already did through the fixed split).
// QE_ALLOC=2 (confidence gate for shared steps, as QE_PREFIX_GATE=2 does for one sequence): every sequence's
// draft chain goes on while the product of the draft head's own probabilities of its argmax drafts, at the
// request's temperature, stays >= QE_BGATE_CONT, and a draft whose product is under QE_BGATE_KEEP is not
// verified; QE_ALLOC_ROWS bounds the step (the most confident chains go on first). Argmax drafts only: with
// QE_SAMPLED_DRAFTS the history allocation above is used.
// Defaults measured 13/12/2026, 4 sequences with distinct prompts, against the fixed split of 8 rows (tok/s, all
// sequences together): 24 mixed prompts 4 at a time 186 against 174 greedy and 175 against 170 at T=0.6, 2 at a
// time 142 against 132 and 138 against 130; 4 prose prompts at T=0.6 165 against 169 (the one case measured
// slower). Lower thresholds lose more at T=0.6 on prose (0.6/0.45: 148 against 168, 0.7/0.55: 158).
static int g_alloc = getenv("QE_ALLOC") ? atoi(getenv("QE_ALLOC")) : 2;
static int g_alloc_rows = getenv("QE_ALLOC_ROWS") ? atoi(getenv("QE_ALLOC_ROWS")) : 16;
static double g_chain_cost = getenv("QE_CHAIN_COST") ? atof(getenv("QE_CHAIN_COST")) : 1.5;
static int g_rowstat = getenv("QE_ROWSTAT") ? atoi(getenv("QE_ROWSTAT")) : 0;
struct StepCost {
    std::vector<std::pair<double, double>> p;  // (rows, ms), increasing rows
    StepCost() {
        const char* e = getenv("QE_STEP_COST");
        std::stringstream ss(e ? e : "4:23.0,8:32.6,12:45.1,16:51.3"); std::string x;
        while (std::getline(ss, x, ',')) { double r, c; if (sscanf(x.c_str(), "%lf:%lf", &r, &c) == 2 && c > 0 && (p.empty() || r > p.back().first)) p.push_back({r, c}); }
        if (p.empty()) p = {{8, 32.6}, {16, 51.3}};
    }
    explicit StepCost(const char* curve) {
        std::istringstream in(curve);
        int r;
        double ms;
        char sep;
        while (in >> r >> sep >> ms) {
            if (sep != ':' || r < 1 || r > DMAX_CAP || !std::isfinite(ms) || ms <= 0 ||
                (!p.empty() && r <= p.back().first)) break;
            p.emplace_back(r, ms);
            if (!(in >> sep)) {
                if (in.eof() && p.size() >= 2) return;
                break;
            }
            if (sep != ',') break;
        }
        fprintf(stderr, "QE_ROW_COST requires at least two increasing rows:ms pairs with positive costs\n");
        exit(2);
    }
    double at(int rows) const {
        if (p.size() == 1) return p[0].second * std::max(1, rows) / p[0].first;
        size_t i = 1; while (i + 1 < p.size() && rows > p[i].first) i++;
        const double c = p[i - 1].second + (p[i].second - p[i - 1].second) * (rows - p[i - 1].first) / (p[i].first - p[i - 1].first);
        return std::max(1.0, c);
    }
};

// dc54, SIMT MoE. Rate * reference ms / 1000 estimates tokens per step.
// Interpolate between measured stream counts, then between row counts.
// Cache the best feasible budget for each batch and cap. Below 96 rows
// use the available room, above 192 do not extrapolate throughput.
static int g_row_seed = [] {
    const char* v = getenv("QE_ROW_SEED");
    if (v && strcmp(v, "0") && strcmp(v, "1")) { fprintf(stderr, "QE_ROW_SEED must be 0 or 1\n"); exit(2); }
    return v && *v == '1' ? 1 : 0;
}();
static void init_row_policy() {
    g_few.reset();
    const StepCost measured("64:134.5,96:176,128:205,192:286");
    const char* v = getenv("QE_ROW_COST");
    const StepCost cost = v && g_row_policy != 3 ? StepCost(v) : measured;
    if (marginal_rows()) {
        row_online = g_row_policy == 8 || g_row_policy == 9;
        if (g_row_policy == 9) {
            if (const char* s = getenv("QE_ROW_WARMUP")) {
                char* end;
                const long n = std::strtol(s, &end, 10);
                if (end == s || *end || n < 1 || n > INT_MAX) {
                    fprintf(stderr, "QE_ROW_WARMUP must be 1..%d\n", INT_MAX); exit(2);
                }
                row_warmup = int(n);
            }
        }
        // QE_ROW_SEED=1 (default 0): starting costs measured on the current kernels (dc97, dc100c), per MoE layout. The old
        // ones predate the wide SIMT path, and a row count that is never chosen is never learned: 192 rows stayed
        // excluded, and with P1 the policy left 128 rows (cheap, still at its old cost) for 144. Decides how many drafts are verified, never what a row computes.
        const bool fresh_seed = g_row_seed;
        const StepCost verify = v ? cost : StepCost(!fresh_seed ? "32:94.7,64:119,96:153,128:192,192:286"
            : g_moe_ilv == 1 ? "32:74,64:111,80:145,96:143,112:188,128:185,144:201,192:230"
                             : "32:77,64:115,80:151,96:149,112:197,128:194,144:220,192:246");
        for (auto& t : g_row_ms) for (int r = 16; r <= DMAX_CAP; r += 16) t[r] = verify.at(r);
        std::fill_n(pass_ms, MAXT, std::max(0., g_chain_cost));
        if (const char* online = getenv("QE_ROW_ONLINE")) {
            if (strcmp(online, "0") && strcmp(online, "1")) {
                fprintf(stderr, "QE_ROW_ONLINE must be 0 or 1\n"); exit(2);
            }
            row_online = *online == '1';
        }
        if (g_row_scale && !row_online) {
            fprintf(stderr, "QE_ROW_SCALE=1 needs the online learning of row costs (QE_ROW_ONLINE=1)\n"); exit(2);
        }
        if (g_row_exact && !row_online && !g_rank)
            fprintf(stderr, "warning QE_ROW_EXACT=1 without online learning: starting ratios only\n");
        for (int i = 0; i < PAD_SLOTS; ++i) g_cost[i].reset(g_row_ms[i], 16*i);
        return;
    }
    auto threshold = [](const char* name, double fallback) {
        const char* s = getenv(name);
        if (!s) return fallback;
        char* end;
        const double p = std::strtod(s, &end);
        if (end != s && !*end && p >= 0 && p <= 1) return p;
        fprintf(stderr, "%s must be in [0,1]\n", name);
        exit(2);
    };
    if (g_row_ewma) {
        g_row_promo = threshold("QE_ROW_PROMO", .80);
        g_row_demo = threshold("QE_ROW_DEMO", .70);
        if (g_row_demo > g_row_promo) {
            fprintf(stderr, "QE_ROW_DEMO must be <= QE_ROW_PROMO\n"); exit(2);
        }
        if (const char* s = getenv("QE_ROW_MINSTEPS")) {
            char* end;
            g_row_minsteps = std::strtol(s, &end, 10);
            if (end == s || *end || g_row_minsteps < 1 || g_row_minsteps > INT_MAX) {
                fprintf(stderr, "QE_ROW_MINSTEPS must be 1..%d\n", INT_MAX); exit(2);
            }
        }
    }
    if (g_row_policy == 3 || g_row_policy == 4) {
        const StepCost verify = g_row_policy == 4 ? cost : StepCost(v ? v : "64:119,96:153,128:192,192:286");
        for (auto& t : g_row_ms) for (int r = 1; r <= DMAX_CAP; ++r) t[r] = verify.at(r);
        g_row_link = std::max(0., g_chain_cost);
        g_row_min[0] = threshold("QE_ROW_P1", g_row_policy == 4 ? .85 : .70);
        g_row_min[1] = threshold("QE_ROW_P2", .75);
        if (g_row_policy == 3) g_row_min[2] = threshold("QE_ROW_P3", .80);
        if (g_row_policy == 4) {
            if (const char* s = getenv("QE_ROW_WINDOW")) {
                char* end;
                const long n = std::strtol(s, &end, 10);
                if (end == s || *end || n < 1 || n > 64) {
                    fprintf(stderr, "QE_ROW_WINDOW must be 1..64\n"); exit(2);
                }
                g_row_window = int(n);
            }
            g_row_mask = ~0ULL >> (64 - g_row_window);
        }
    }
    for (int n = 1; n <= BMAX; ++n) {
        const double t = std::max(0, n - 32) / 32.0;
        auto yield_at = [&](int rows, double rate32, double rate64) {
            return (rate32 + t * (rate64 - rate32)) * measured.at(rows) / 1000;
        };
        const double a = yield_at(96, 356, 456.5);
        const double b = yield_at(128, 330, 470);
        const double c = yield_at(192, 327, 427);
        double best = -1;
        int pick = 0;
        for (int r = n; r <= DMAX_CAP; ++r) {
            if (r < 96) pick = r;
            else if (r <= 192) {
                const double tokens = r <= 128 ? a + (b-a) * (r-96) / 32
                                               : b + (c-b) * (r-128) / 64;
                const double score = tokens / cost.at(r);
                if (score > best) { best = score; pick = r; }
            }
            g_row_budget[n][r] = pick;
        }
    }
}

static void alloc_drafts(std::vector<Seq>& run) {
    static const StepCost sc;
    const int n = (int)run.size();
    if (n < 2 || n > BMAX) return;
    int k[BMAX], cap[BMAX], bk[BMAX]; double a[BMAX], nxt[BMAX];
    int rows = 0, kmax = 1; double E = 0;
    for (int i = 0; i < n; i++) {
        a[i] = std::min(0.999, std::max(0.0, run[i].rate.acc / run[i].rate.att));
        cap[i] = std::max(1, std::min({run[i].K, SNAPS, MAXT - 1}));
        k[i] = bk[i] = 1; E += 1 + a[i]; nxt[i] = a[i] * a[i]; rows += 2;
    }
    const int maxrows = std::min(g_alloc_rows, DMAX);
    double best = E / (sc.at(rows) + g_chain_cost * (kmax - 1));
    while (rows < maxrows) {
        int j = -1;
        for (int i = 0; i < n; i++) if (k[i] < cap[i] && (j < 0 || nxt[i] > nxt[j])) j = i;  // ties: first sequence
        if (j < 0) break;
        k[j]++; E += nxt[j]; nxt[j] *= a[j]; rows++; kmax = std::max(kmax, k[j]);
        const double v = E / (sc.at(rows) + g_chain_cost * (kmax - 1));
        if (v > best) { best = v; for (int i = 0; i < n; i++) bk[i] = k[i]; }
    }
    for (int i = 0; i < n; i++) run[i].Kn = bk[i];
}

static bool parse_gen(const std::string& line, Seq& q, std::string& err) {
    std::istringstream is(line); std::string cmd; long n = 0, K = 0;
    is >> cmd >> q.id >> q.max_new >> K >> q.sp.temperature >> q.sp.top_k >> q.sp.top_p >> q.sp.seed >> n;
    q.K = (int)K;
    for (long i = 0; i < n; i++) { long t; if (!(is >> t)) break; q.prompt.push_back((int)t); }
    if (n < 1 || (long)q.prompt.size() != n) err = "bad prompt";
    else if (K < 1 || K + 1 > MAXT) err = "K must be 1.." + std::to_string(MAXT - 1);
    else if (q.max_new < 1) err = "max_new must be >= 1";
    else if (!(q.sp.temperature >= 0.f) || !(q.sp.top_p > 0.f && q.sp.top_p <= 1.f)) err = "bad sampling parameters";
    else if (n + q.max_new + MAXT > MAXLEN) err = "context " + std::to_string(n) + " + " + std::to_string(q.max_new) + " exceeds " + std::to_string(MAXLEN);
    else for (int t : q.prompt) if (t < 0 || t >= VOCAB) { err = "token id out of range"; break; }
    return err.empty();
}

// Never run past a cache or clone dependency. Peeking must not touch the LRU.
static bool pack_conflict(const std::vector<int>& a, const std::vector<int>& b) {
    if (a == b) return true;
    const size_t B = (a.size() - 1) / 1024 * 1024;
    return g_xc_on && !xc_pool().empty() && B && B <= (size_t)xc_len() &&
           b.size() > B && std::equal(a.begin(), a.begin() + B + 1, b.begin());
}
// The state of a member was built in the predicted slot `src`; the admission got another one.
static void take(State& state, int src, int rows, cudaStream_t st) {
    if (g_slot_keep) { fprintf(stderr, "SLOT_KEEP FATAL unexpected take\n"); abort(); }
    const int dst = state.cur;
    gdn_settle(state, src, st);
    copy_prompt(slot_bufs(state, dst), slot_bufs(state, src), rows, st);
    state.src[dst] = -1;
    state.pending[dst] = 0; state.gdn_fresh[dst] = true;
    state.tokens[dst] = state.tokens[src];
}
#include "common_pass.cuh"
#define QE_KEEP_ENGINE
#include "slot_keep.cuh"
int PromptPack::target(const Model& m, State& state, Scratch& ps, const std::vector<int>& p,
                       int pos, int& n, cudaStream_t st) {
    if (g_common_pass) {
        if (tried != i && parts[i].slot < 0) {
            tried = i;
            parts[i].start = pos;
            if (!common_pass(m, state, ps, p, pos, st) && pour) pass_agree(0);
        }
        const Part& a = parts[i];
        if (a.common) {
            if (pos == a.start && a.slot != state.cur) take(state, a.slot, a.end, st);
            if (a.more && pos == a.end) {
                if (pour_fault && !pour_applied) {
                    gdn_settle(state, state.cur, st);
                    const auto b = slot_bufs(state, state.cur);
                    if (pour_fault == 1) copy_boundary(b, tail_snapshot(state, a.slot), st);
                    else {
                        bf16* row = b.kv[NL] + size_t(pos - 1) * NKV() * 512;
                        CK(cudaMemsetAsync(row, 0xff, NKV() * 512 * 2, st));
                    }
                    pour_injected();
                }
                if (!common_pass(m, state, ps, p, pos, st)) pass_fatal("lost continuation");
            }
            if (a.more) {
                n = std::min(n, a.end - pos);
                if (g_common_pass == 2 && pos == a.start) {
                    if (!prior) CK(cudaMalloc(&prior, (p.size() - a.origin) * HH * 2));
                    CK(cudaMemcpyAsync(prior + size_t(pos - a.origin) * HH, ps.S + size_t(PASS_RESERVE + a.row) * HH,
                                       size_t(a.end - pos) * HH * 2, cudaMemcpyDeviceToDevice, st)); mtp_half::complete_as(prior + size_t(pos - a.origin) * HH, ps.S + size_t(PASS_RESERVE + a.row) * HH, a.end - pos, st);
                }
            }
            const int full = a.start + (a.end - a.start) / PASS_BLOCK * PASS_BLOCK;
            const int row = pos < full ? a.row + pos - a.start : a.tail_row;
            return row < 0 || pos >= a.end ? -1 : PASS_RESERVE + row;
        }
        if (a.start) return -1;  // a resumed prompt that found no company
    }
    // MTP consumes logical chunks at the front. Future S/xn rows stay in place.
    if (pos && parts[i].complete && pos < parts[i].rows)
        return parts[i].offset + pos;
    if (pos == 1024 && parts[i].tail >= 0) {
        const size_t off = parts[i].tail, bytes = (size_t)n * HH * sizeof(bf16);
        CK(cudaMemcpyAsync(ps.S, g_hbuf + (1024 + off) * HH, bytes, cudaMemcpyDeviceToDevice, st));
        if (g_fuse_norm)
            CK(cudaMemcpyAsync(ps.xn, g_hbuf + (2048 + off) * HH, bytes, cudaMemcpyDeviceToDevice, st));
        mtp_half::written(ps.S, n); return 0;
    }
    // Only take followers from an already validated prefix pack. All
    // tails have two 128-row dense tiles. Stay below the HC shard limit
    // and inside the 1024 scratch rows consumed by the first prefix.
    if (g_pack_tails && g_sat_mtp && g_xc_on && g_skip_mid && ps.T >= 3072 &&
        pos == 1024 && n >= 129 && n <= 256 && pos + n == (int)p.size() &&
        i + 1 < lines.size() && parts[i + 1].slot >= 0) {
        std::vector<SegIn> tails{{state.cur, p.data() + pos, n, pos}};
        std::vector<std::vector<int>> keep;
        int total = n;
        for (size_t j = i + 1; j < lines.size(); ++j) {
            auto& a = parts[j];
            if (a.slot < 0 || a.rows != 1024) break;
            Seq q; std::string err;
            if (!parse_gen(lines[j], q, err)) break;
            const int t = (int)q.prompt.size() - pos;
            if (t < 129 || t > 256 || total + t >= 1024) break;
            if (pf_can_save(pos))
                copy_boundary(tail_snapshot(state, a.slot), slot_bufs(state, a.slot), st);
            a.tail = total;
            keep.push_back(std::move(q.prompt));
            tails.push_back({a.slot, keep.back().data() + pos, t, pos});
            total += t;
        }
        if (tails.size() > 1) {
            Scratch batch = ps;
            batch.no_out = true;
            x12::tail_plan = n;
            pass_trace::prompt(st, [&] { return pass_trace::tails(tails.size(), total); },
                [&] { forward(m, state, batch, tails, st); });
            x12::tail_plan = 0;
            // Each intervening logical chunk writes at most 1024 hbuf
            // rows. Save only the follower rows before MTP reuses S/xn.
            const size_t r = (size_t)n * HH, bytes = (size_t)(total - n) * HH * sizeof(bf16);
            CK(cudaMemcpyAsync(g_hbuf + 1024 * HH + r, ps.S + r, bytes, cudaMemcpyDeviceToDevice, st));
            if (g_fuse_norm)
                CK(cudaMemcpyAsync(g_hbuf + 2048 * HH + r, ps.xn + r, bytes, cudaMemcpyDeviceToDevice, st));
            return 0;
        }
    }
    if (!pos && parts[i].slot >= 0) {
        if (!parts[i].complete) n = parts[i].rows;
        // An early EOS/length can push a slot back ahead of the predicted
        // slot. Keep the ordinary LIFO assignment (including NSPEC).
        const int src = parts[i].slot, dst = state.cur;
        if (src != dst) {
            const int copied = parts[i].tail >= 0 ? (int)p.size() : parts[i].rows;
            take(state, src, copied, st);
        }
        return parts[i].offset;
    }
    // A previous forward may still own the suffix. Every intervening target
    // or MTP call writes at most the consumed rows at the front of scratch.
    if (i + 1 == lines.size() ? !g_pack_join : parts[i + 1].slot >= 0) return -1;
    const int band = g_pack_short && !pos && n == (int)p.size() && !short_plan(0, n) ? short_band(n) : 0;
    if (!band && n < 1024) return -1;
    // By default GEMV packs stay inside one RDMA sum packet. Larger grouped
    // prompts get room for at least two members, still below HC sharding.
    const int limit = !band ? cap : short_limit(band, g_short_rows);
    const bool complete = g_pack_join && !band && g_sat_mtp && g_xc_on &&
        g_skip_mid && ps.prompt && g_exchange && g_hc_rows && pf_overlap(ps, 2048) &&
        g_gdn_pipe == 1 && g_gdn_prep && g_prompt_xown && !g_prompt_own;
    if (complete && pos) return -1;  // no partial re-packing after an oversized prompt
    const int first = band ? n : (complete ? int(p.size()) : n) / 1024 * 1024;
    auto cut = [&](int L) { return complete && L > 1024 && L % 1024 == 0 ? L-1024 : 0; };
    // A median stop or a full-capacity prompt may leave a joined singleton.
    if (first > limit || (first == limit && !cut(p.size())) || (int)p.size() - pos - first > 1024)
        return -1;

    std::vector<SegIn> segs{{state.cur, p.data() + pos, first, pos}};
    std::vector<std::vector<int>> prompts;
    int used = first;
    const auto begin = std::chrono::steady_clock::now();
    // End a pack at the upper median. Balance the last two packs up to
    // that point (5+4 instead of 8+1 for one-block prompts), then fill to cap.
    size_t stop = lines.size();
    const size_t middle = lines.size() / 2 + 1;
    if (g_ttft_sched && i < middle) {
        // Short packs respect the median but have no fixed block width.
        stop = middle;
        if (!band) {
            const size_t left = middle - i, width = cap / 1024;
            if (left > width && left < 2 * width) stop = i + (left + 1) / 2;
        }
    }
    for (size_t j = i + 1; j < stop && used < limit && j - i <= slots.size(); ++j) {
        Seq q; std::string err;
        if (!parse_gen(lines[j], q, err)) break;
        if (band ? short_band((int)q.prompt.size()) != band : q.prompt.size() < 1024) break;
        const auto& b = q.prompt;
        bool hit = pack_conflict(p, b);
        for (const auto& a : prompts) hit |= pack_conflict(a, b);
        if (hit || pc_find(b, false) || (g_xc_on && xc_find(b, false))) break;

        const int L = (int)b.size();
        const int boundary = g_xc_on && L > 1024 ? (L - 1) / 1024 * 1024 : L;
        const int rows = band ? L : (complete ? L : std::min(ps.T, boundary)) / 1024 * 1024;
        if (rows > limit - used) break;
        // Beyond a pair, limit head-of-line delay. A block costs roughly
        // three times the fixed work saved by merging a forward.
        if (!band && !g_ttft_sched && j > i + 1 && 3 * (rows / 1024) * (j - i) > lines.size() - j) break;
        // A pop per admission, with no intervening finishes, consumes the
        // deepest possible slot. No earlier admission can overwrite it.
        const int slot = slots[slots.size() - (j - i)];
        reset_slot(state, slot);
        parts[j] = {slot, used, rows, begin};
        parts[j].complete = complete;
        parts[j].cut = cut(L);
        prompts.push_back(std::move(q.prompt));
        segs.push_back({slot, prompts.back().data(), rows, 0});
        used += rows;
        if (L - rows > 1024) break;
    }
    if (segs.size() == 1 && !cut(p.size())) return -1;
    Scratch batch = ps;
    batch.T = cap;
    batch.no_out = true;  // defer each final mixer and head to its own admission
    int cuts[PF_BLOCKS];
    if (complete) {
        parts[i] = {state.cur, 0, first, begin, -1, true, cut(p.size())};
        std::fill_n(cuts, PF_BLOCKS, -1);
        for (size_t j = i; j < i + segs.size(); ++j) {
            const auto& a = parts[j];
            if (a.cut) {
                cuts[(a.offset + a.cut)/1024 - 1] = a.slot;
                batch.pack_cuts = cuts;
            }
        }
    }
    if (band) {
        parts[i] = {state.cur, 0, first, begin};
        x12::tail_plan = first;
        auto& r = g_short_run;
        ++r.packs; r.members += segs.size(); r.rows += used; r.largest = std::max(r.largest, used);
        if (used > short_limit(band, 160)) {
            ++r.wide; r.wide_members += segs.size(); r.top[band > 64] = std::max(r.top[band > 64], used);
            for (size_t j = i; j < i + segs.size(); ++j) parts[j].wide = true;
            if (short_fault == (band <= 64 ? 1 : 2)) { x12::tail_plan = band <= 64 ? 128 : 40; r.applied = true; }
        }
    }
    pass_trace::prompt(st, [&] { return pass_trace::pack(segs.size(), used, band != 0); },
        [&] { forward(m, state, batch, segs, st); });
    if (band) x12::tail_plan = 0;
    if (!complete) n = first;
    return 0;
}

// Check a completed packed admission before publication. No spare slot
// needed. Serial replay writes only rows [0,L), already consumed by now.
static void pack_check(const Model& m, State& state, Scratch& s, const Seq& q,
                        int K, cudaStream_t st) {
    const int L = (int)q.prompt.size(), slot = q.slot;
    const bool joined = g_pack->parts[g_pack->i].complete;
    const char* label = joined ? "PACK_JOIN" : "PACK_SHORT";
    const int B = joined ? (L-1)/1024*1024 : 0, last = L-B;
    const bool save = B && pf_can_save(B);
    gdn_settle(state, slot, st);
    const auto b = slot_bufs(state, slot);
    std::vector<std::pair<const void*, size_t>> ranges;
    size_t bytes = 0;
    auto add = [&](const void* p, size_t n) {
        if (n) { ranges.emplace_back(p, n); bytes += n; }
    };
    add(g_tlog, (size_t)VL() * 4);
    add(g_hbuf, (size_t)last * HH * 2);
    if (s.sat_prompt) add(s.sat_prompt + (size_t)slot * HH, HH * 2);
    if (save) {
        add(g_xs.ple, 9 * HH * 2);
        for (int l = 0; l < NL; ++l) if (b.gdn[l]) {
            add(g_xs.gdn[l], size_t(VH())*128*128*4);
            add(g_xs.gconv[l], size_t(3)*GCH()*2);
        }
    }
    add(b.ple, 9 * HH * 2);
    for (int l = 0; l <= NL; ++l) {
        if (b.kv[l]) {
            add(b.kv[l], (size_t)L * NKV() * 512 * 2);
            add(b.kraw[l], (size_t)L * IDX_D * 2);
            add(b.kc[l], (size_t)(L / IDX_R) * IDX_D * 2);
        }
        if (l < NL && b.gdn[l]) {
            add(b.gdn[l], (size_t)VH() * 128 * 128 * 4);
            add(b.gconv[l], (size_t)3 * GCH() * 2);
        }
    }
    unsigned char* saved = nullptr;
    CK(cudaMalloc(&saved, bytes));
    size_t off = 0;
    for (auto r : ranges) {
        CK(cudaMemcpyAsync(saved + off, r.first, r.second, cudaMemcpyDeviceToDevice, st));
        off += r.second;
    }
    CK(cudaStreamSynchronize(st));
    auto valid = [&] {
        return state.cur == slot && state.src[slot] == -1 && state.tokens[slot] == q.prompt &&
               g_tlog_T == last && g_tlog_row == (last <= MAXT ? last - 1 : 0) &&
               g_xs_valid == save && (!save || (g_xs_B == B && g_xs_prompt.size() == size_t(B+1) &&
               std::equal(g_xs_prompt.begin(), g_xs_prompt.end(), q.prompt.begin())));
    };
    const bool packed_ok = valid(); mtp_half::Keep_blocks blocks;
    auto* pack = g_pack;
    g_pack = nullptr;
    std::vector<int> d;
    const int skip = g_skip_mid;
    g_skip_mid = 0;  // as in PREFIX_CHECK, disable single-prompt JOIN too
    const int x = prefill_prompt(m, state, s, q.prompt, K, q.sp, d, st);
    g_skip_mid = skip;
    g_pack = pack;
    if (!g_xc_bad) CK(cudaMalloc(&g_xc_bad, 8));
    CK(cudaMemsetAsync(g_xc_bad, 0, 8, st));
    off = 0;
    for (auto r : ranges) {
        xc_cmp(saved + off, r.first, r.second, st);
        off += r.second;
    }
    NC(ncclAllReduce(g_xc_bad, g_xc_bad, 1, ncclUint64, ncclSum, g_comm, st));
    unsigned long long bad = 0;
    CK(cudaMemcpyAsync(&bad, g_xc_bad, 8, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    CK(cudaFree(saved));
    if (bad || !packed_ok || !valid() || x != q.x || d != q.d) {
        fprintf(stderr, "rank %d %s FAILED slot=%d L=%d words=%llu token=%d/%d\n",
                g_rank, label, slot, L, bad, q.x, x);
        fflush(stderr);
        _exit(1);
    }
    if (g_pack->parts[g_pack->i].wide) ++g_short_run.compared[L > 64];
    fprintf(stderr, "rank %d %s ok slot=%d L=%d\n", g_rank, label, slot, L);
}

// Start-up: both ranks wait for each other, then run one untimed prompt through every prefill path
// (a full chunk, a tail chunk, the MTP head, the first drafts) before rank 0 reports READY. Without it the
// first requests after a start wait for the slower rank to finish setting up (rank 1 allocates its state
// later: tens of seconds) and pay first-use costs. The slot is reset afterwards; nothing it computes is
// kept (prompt cache, clone source and statistics are not touched), so outputs are unchanged.
// QE_WARMUP=0 turns it off (both ranks must agree: the setting is in the handshake hash).
// QE_WARMUP=2: READY comes at once, and the warm-up runs behind it, in pieces, while nobody asks for anything (WarmLater below).
static void barrier(cudaStream_t st) {  // returns on both ranks once both have called it (a broadcast root need not wait)
    if (g_world == 1) return;
    if (!g_flag_dev) CK(cudaMalloc(&g_flag_dev, 8));
    NC(ncclAllReduce(g_flag_dev, g_flag_dev, 1, ncclInt, ncclSum, g_comm, st));
    CK(cudaStreamSynchronize(st));
}
static int warm_mode() {
    static const int mode = [] {
        const char* e = getenv("QE_WARMUP"); if (!e) return 1;
        const int n = atoi(e); return n == 2 && !strcmp(e, "2") ? 2 : n != 0;
    }();
    return mode;
}
// Tests only, with QE_WARMUP=2. 1: rank 1 spoils its side of the link check. 5: rank 1 alone reads a wrong sum. 2: rank 1 finds another first word in the first piece.
// 3: rank 1 stops in the first piece. 4: the first piece lasts 2 s longer on both ranks.
static int warm_fault() { static const int f = getenv("QE_WARMUP_FAULT") ? atoi(getenv("QE_WARMUP_FAULT")) : 0; return f; }
// One untimed prompt of L tokens in slot 0, which is empty before and after. Returns the checksum of its first word and drafts.
static uint32_t warm_prompt(const Model& m, State& state, Scratch& s, int L, cudaStream_t st) {
    std::vector<int> prompt(L);
    for (int i = 0; i < L; i++) prompt[i] = 1000 + (int)((i * 7919LL) % 50000);
    std::vector<int> d; std::vector<QD> qd;
    state.cur = 0;
    const int x = prefill_prompt(m, state, s, prompt, std::min(4, MAXT - 1), SampleParams{0.f, 0, 1.f, 0}, d, st, &qd);
    CK(cudaStreamSynchronize(st));
    reset_slot(state, 0);
    return sched_sum(2166136261u, 0, x, d);
}
static int warm_longest(const Scratch& s) {
    const int CH = g_pf ? g_pf->T : s.T;
    return std::min(CH + CH / 2 + 7, MAXLEN - 2 * MAXT);  // a full chunk and a tail
}
// later: the caller runs the pieces of QE_WARMUP=2 while it serves. Two ranks without a control connection (QE_NCCL_ID) cannot tell each other: they warm up
// before READY, as with 1. Both see the same: the connection exists on both or on neither.
static bool warm_later() { return warm_mode() == 2 && (g_world == 1 || g_ctrl >= 0); }
static void warm_up(const Model& m, State& state, Scratch& s, cudaStream_t st, bool later = false) {
    auto t0 = std::chrono::steady_clock::now();
    boot::mark("sequence memory and caches"); barrier(st); boot::mark("wait for the other rank's memory");  // the peer is set up too
    auto t1 = std::chrono::steady_clock::now();
    later = later && warm_later();
    if (warm_mode() && !later) {
        warm_prompt(m, state, s, warm_longest(s), st);
        barrier(st);
    }
    auto t2 = std::chrono::steady_clock::now();
    fprintf(stderr, "rank %d: start-up wait for the peer %.1f s, warm-up %.1f s%s\n", g_rank,
            std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count(),
            later ? ", the rest while nobody asks" : ""); boot::mark("warm-up"); boot::report(g_rank);
}
// QE_WARMUP=2. The front sends nothing before READY, so nobody can know earlier whether a request waits. Rank 0 alone decides, and says
// so on the control connection, where the STEP lines go too: "WARM <piece> <step> <checksum of the piece before>". The other rank does what
// the line says, at the same place between the same steps, so the two cannot choose differently. Rank 0 starts a piece only if nothing runs,
// waits or is announced, and if its input was silent for QUIET_MS (first piece; the next one follows at once). As soon as anything arrives the
// rest is dropped: the requests do that work themselves, and a gap between two of them is never filled. So a request waits for one piece
// at most. Piece number `count` computes nothing: it only compares the last checksum. Before any other line, always.
struct WarmLater {
    static constexpr int QUIET_MS = 300;  // the switch looks at READY every 100 ms, then sends what it holds
    std::vector<int> rows; size_t next = 0; bool over = true; uint32_t sum = 0; double ms = 0;
    void plan(const Scratch& s) {
        if (!warm_later()) return;
        for (int L : {263, 2055}) {  // a short prompt; two blocks of 1024 rows and a tail
            L = std::min(L, warm_longest(s)); if (rows.empty() || rows.back() < L) rows.push_back(L);
        }
        over = false;
    }
    void run(const Model& m, State& state, Scratch& s, size_t k, cudaStream_t st) {
        if (k >= rows.size()) {
            over = true;
            fprintf(stderr, "rank %d: warm-up while idle: %zu of %zu pieces, %.0f ms%s\n", g_rank, next, rows.size(), ms,
                    next < rows.size() ? ", then somebody asked" : "");
            return;
        }
        if (warm_fault() == 3 && g_rank && !k) { fprintf(stderr, "rank 1: QE_WARMUP_FAULT 3 applied\n"); fflush(stderr); _exit(9); }
        if (warm_fault() == 4 && !k) { fprintf(stderr, "rank %d: QE_WARMUP_FAULT 4: piece 1 lasts longer\n", g_rank); fflush(stderr); sleep(2); }
        const auto t0 = std::chrono::steady_clock::now();
        sum = warm_prompt(m, state, s, rows[k], st); next = k + 1;
        if (warm_fault() == 2 && g_rank && !k) { fprintf(stderr, "rank 1: QE_WARMUP_FAULT 2 applied\n"); sum ^= 1; }
        const double t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); ms += t;
        fprintf(stderr, "rank %d: warm-up piece %zu: %d tokens, %.0f ms\n", g_rank, k + 1, rows[k], t);
    }
};
// QE_WARMUP=2 with QE_STANDBY=1: what can be tried without the weights is tried before STANDBY is written, so an engine that fails here is
// never chosen. Known numbers go from GPU to GPU and are added there, 16 times 64 KiB. Rank 1 says when its own sums were right, and rank 0 waits for it. The kernels of the model are not tried: they need the weights.
static void standby_link_check() {
    if (warm_mode() != 2 || g_world != 2) return;
    const auto t0 = std::chrono::steady_clock::now(); constexpr int N = 16384, TIMES = 16;
    cudaStream_t st; CK(cudaStreamCreate(&st)); int *a, *b; CK(cudaMalloc(&a, N * 4)); CK(cudaMalloc(&b, N * 4));
    auto word = [](int rank, int t, int i) { return int((uint32_t(i) * 2654435761u ^ uint32_t(t * 2 + rank + 1) * 40503u) & 0x3fffffff); };  // two of them never overflow
    std::vector<int> h(N); long bad = 0;
    for (int t = 0; t < TIMES; t++) {
        for (int i = 0; i < N; i++) h[i] = word(g_rank, t, i);
        if (warm_fault() == 1 && g_rank && t == TIMES - 1) { fprintf(stderr, "rank 1: QE_WARMUP_FAULT 1 applied\n"); h[N / 3] ^= 1; }
        CK(cudaMemcpy(a, h.data(), N * 4, cudaMemcpyHostToDevice));
        NC(ncclAllReduce(a, b, N, ncclInt, ncclSum, g_comm, st)); CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(h.data(), b, N * 4, cudaMemcpyDeviceToHost));
        if (warm_fault() == 5 && g_rank && t == TIMES - 1) { fprintf(stderr, "rank 1: QE_WARMUP_FAULT 5 applied\n"); h[7] ^= 4; }
        for (int i = 0; i < N; i++) bad += h[i] != word(0, t, i) + word(1, t, i);
    }
    CK(cudaFree(a)); CK(cudaFree(b)); CK(cudaStreamDestroy(st));
    if (bad) { fprintf(stderr, "rank %d: FATAL: link check before standby: %ld of %d sums are wrong\n", g_rank, bad, N * TIMES); fflush(stderr); _exit(1); }
    char c = 'K';  // a rank that found an error has ended: rank 0 reads the end of the connection instead
    if (g_rank) write_all(g_ctrl, std::string(1, c));
    else if (read(g_ctrl, &c, 1) != 1 || c != 'K') { fprintf(stderr, "rank 0: FATAL: link check before standby: rank 1 found an error\n"); fflush(stderr); _exit(1); }
    fprintf(stderr, "rank %d: link check before standby ok: %d sums, %.0f ms\n", g_rank, N * TIMES, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

static const bool g_nodraft_init = getenv("QE_SAT_NODRAFT_INIT") && atoi(getenv("QE_SAT_NODRAFT_INIT")) == 1;
#include "hotopt.cuh"
#include "v15/check15.cuh"
#line 3031
template<bool Trace, bool Keep = false>
static int serve_batched(const Model& m, Scratch& s, cudaStream_t st) {
    using pass_trace::log;
    using pass_trace::now_ns;
    if (g_pack_short && (!g_pack_cap || g_sat_rows < 2 || !g_exchange ||
        g_gemm_rows != 16 || g_gemv_rows != 64 || g_prompt_own || g_prompt_parity_rows > 17)) {
        if (!getenv("QE_PACK_SHORT")) g_pack_short = 0;  // defaulted: fall back to one forward per short prompt
        else {
        fprintf(stderr, "QE_PACK_SHORT needs enabled PromptPack, budgeted MTP, exchange, "
                        "GEMM_ROWS=16, GEMV_ROWS=64, PROMPT_OWN=0 and PROMPT_PARITY_ROWS<=17\n");
        return 2;
        }
    }
    if (const char* why = short_rows_refused(g_pack_short, g_short_rows)) if (defaults::given_up(g_rank, "QE_PACK_SHORT_ROWS", why)) g_short_rows = g_short_most = 160;
    if (const char* why = short_rows_refused(g_pack_short, g_short_rows)) { fprintf(stderr, "%s\n", why); return 2; }
    if (g_rx_split && !g_rx) fprintf(stderr, "rank %d QE_RX_SPLIT HAS NO EFFECT: no direct exchange, every sum goes by NCCL\n", g_rank);
    if (preempt() && g_world > 1 && g_ctrl < 0) {
        fprintf(stderr, "QE_PREEMPT_PREFILL needs the rank control socket\n");
        return 2;
    }
    const bool slices = preempt();
    if (slices && (!g_pf || g_pf->T < 1024 || g_gemm_rows > 64 || g_gemv_rows > 64 ||
                   !x12::g_fast || x12::g_fast_rows > 64 || g_qdraft ||
                   getenv("QE_LAZY_AB") || getenv("QE_FUSE_AB") || getenv("QE_DEPTH_THR_AB"))) {
        fprintf(stderr, "QE_PREEMPT_PREFILL needs prompt chunks >=1024, dense and fast grouped GEMM above 64, fixed settings and no sampled drafts\n");
        return 2;
    }
    std::vector<Seq> filling;  // QE_PREEMPT_PREFILL, or the one question that QE_SERIES_SPLIT left half read
    pass_trace::U half_read = 0;  // when its line was read (trace)
    // Extra STEP fields: -1 idle, -2 admit one GEN, otherwise resume slot.
    // 'from' counts cached or committed rows (L for an exact hit).
    int pick = -1, budget = 0, from = 0;
    long long admitted_age = 0;  // rank 0 only
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    State state = make_state();
    if constexpr (Keep) slot_keep::allocate(state);
    else pc_alloc(state);
    bf16* backup = nullptr;
    if (g_sat_rows) {
        s.sat_prompt = dalloc<bf16>((size_t)NSLOT * HH);
        if (!g_pf) backup = dalloc<bf16>((size_t)DMAX * HH);
    }
    warm_up(m, state, s, st, true); if (g_v15_check && check15::run(m, v15_layers, st)) { fprintf(stderr, "FATAL: V15_CHECK failed\n"); fflush(stderr); _exit(3); }
    if constexpr (Keep) slot_keep::clear();
    WarmLater warm; warm.plan(s);
    if constexpr (Trace) pass_trace::log = new pass_trace::Log;
    if (g_hot_path && slices) { fprintf(stderr, "QE_HOT_OPTIONS does not support QE_PREEMPT_PREFILL\n"); return 2; }
    hot_init();
    const int ctrl = g_ctrl;
    LineReader in{g_rank == 0 ? 0 : ctrl};
    if (g_rank == 1) g_ctrl_in = &in;
    const bool soon_on = g_announce_ms > 0;  // fixed at start: the front reads it in the READY line
    Announced soon;
    // Rank 0 alone reads these options. When it logs INTAKE lines it says so once, before the first STEP line, so
    // that the other rank logs the same ones whatever its own environment. Off: the control line is unchanged.
    if (g_rank == 0) {
        g_intake.log = soon_on || g_quiet_ms || g_round_trace || g_hot_path;
        if (g_intake.log && ctrl >= 0) write_all(ctrl, "INTAKE\n");
    }
    standby::serving(); if (g_rank == 0) { printf("READY %d %d%s\n", MAXLEN, NSLOT, soon_on ? " SOON" : ""); fflush(stdout); }
    fprintf(stderr, "rank %d: serving %d sequences together (context %d tokens each)\n", g_rank, NSLOT, MAXLEN);
    const bool skip_init = g_nodraft_init && !g_sat_mtp && !g_xc_check && !g_qdraft;
    std::vector<int> free_slots; for (int i = NSLOT - 1; i >= 0; i--) free_slots.push_back(i);
    std::vector<Seq> run;                 // running sequences
    // Independent sampled proposals can change seeded output when the schedule changes.
    const bool srpt = g_rank == 0 && !g_qdraft && (slices || (getenv("QE_SRPT") && atoi(getenv("QE_SRPT")) == 1));
    struct Pending {
        std::string line, id;
        std::vector<int> prompt;
        long max_new;
        int age = 0, left = 0, put_off = 0;  // put_off: rounds that QE_SERIES_MAX made it wait
        std::chrono::steady_clock::time_point at{};  // arrival
        bool held = false, join_deferred = false;  // QE_JOIN_END: already missed its round
        std::conditional_t<Trace, pass_trace::U, char> recv{};
    };
    std::vector<Pending> queue;  // rank 0, always in arrival order
    // Tokens left to compute, without changing the LRU order. 0: exact hit.
    auto remaining = [](const std::vector<int>& prompt) {
        if (pc_find(prompt, false)) return 0;
        const PEntry* e = g_xc_on ? xc_find(prompt, false) : nullptr;
        return (int)prompt.size() - (e ? e->B : 0);
    };
    // QE_COMMON_PASS: the median request ends its pass early if it is short. Ties keep the arrival order; copies of one
    // prompt stay together (clone_prompt).
    auto shortest_first = [&](std::vector<Pending>& r) {
        std::vector<int> prompts;
        for (const auto& p : r) prompts.push_back(remaining(p.prompt));
        const auto order = pass_order(prompts, [&](size_t a, size_t b) { return r[a].prompt == r[b].prompt; });
        std::vector<Pending> out;
        for (size_t k : order) out.push_back(std::move(r[k]));
        r.swap(out);
    };
    // QE_HOLD_MS: takes out of the queue the resumed prompts that wait for this round.
    auto hold_resumed = [&](std::vector<Pending>& q, bool idle, size_t room, std::chrono::steady_clock::time_point t) {
        const int rows = common_room(g_pf ? *g_pf : s);
        std::vector<HoldItem> w;
        for (const auto& p : q)
            w.push_back({hold_kind(remaining(p.prompt), (int)p.prompt.size(), rows), std::chrono::duration<double, std::milli>(t - p.at).count()});
        for (size_t k = 0; k < q.size(); ++k) if (q[k].put_off && w[k].kind == 1) w[k].kind = 0;  // QE_SERIES_MAX already made it wait
        std::vector<Pending> held;
        const HoldWhy why = hold_decide(w, idle, (int)room, g_hold_ms, g_hold_n);
        if (why == HoldWhy::none) return held;
        if (why == HoldWhy::wait) {
            std::vector<Pending> rest;
            for (size_t k = 0; k < q.size(); ++k) {
                if (w[k].kind == 1) { q[k].held = true; held.push_back(std::move(q[k])); }
                else rest.push_back(std::move(q[k]));
            }
            q.swap(rest);
            return held;
        }
        unsigned long long turns = 0;
        for (size_t k = 0; k < q.size(); ++k) if (q[k].held) { ++turns; g_hold_run.ms += (unsigned long long)w[k].ms; q[k].held = false; }
        if (turns) {
            auto& h = g_hold_run;
            h.turns += turns;
            ++(why == HoldWhy::full ? h.full : why == HoldWhy::late ? h.late : why == HoldWhy::fresh ? h.fresh : h.idle);
            static unsigned long long next = 1;
            if (h.turns >= next) {
                while (next <= h.turns) next *= 2;
                fprintf(stderr, "rank %d HOLD_RUNS turns=%llu mean_ms=%.0f released full=%llu late=%llu fresh=%llu idle=%llu\n",
                        g_rank, h.turns, double(h.ms) / h.turns, h.full, h.late, h.fresh, h.idle);
            }
        }
        return held;
    };
    std::vector<std::string> cancels;     std::map<std::string, char> in_use;  // rank 0: ids to cancel at the next step; ids whose answer has not ended: a GEN with one of them is refused
    auto out_line = [&](const std::string& l) { if (g_rank == 0) write_all(1, l + "\n"); };
    auto emit = [&](Seq& q, const int* t, int k) {
        if (g_rank != 0 || k <= 0) return;
        std::string o = "TOK " + q.id;
        for (int i = 0; i < k; i++) o += " " + std::to_string(t[i]);
        out_line(o);
    };
    // Slot whose prompt was prefilled last in the current admission round (-1: none): its state can be
    // copied by a following request with the same prompt (clone_prompt). It stops being a valid source
    // as soon as its sequence ends: the slot goes back to the free list and the next admission of the
    // same round takes it (LIFO), so the copy would be a slot onto itself or, after a prompt-cache hit
    // took the slot, another prompt's state.
    int share_slot = -1;
    auto finish = [&](size_t i) {
        Seq& q = run[i];
        if (q.slot == share_slot) share_slot = -1;
        if (g_gdnd_check) { materialize_slot(state, q.slot, st); gdn_defer_report(st, false); }  // the last state of the sequence, compared
        q.gs.decode_ms = ms(q.t_dec, now());
        char b[256]; snprintf(b, sizeof b, "END %s %s %zu %zu %.1f %.1f %d", q.id.c_str(), q.why.c_str(), q.out.size(), q.prompt.size(), q.gs.prefill_ms, q.gs.decode_ms, q.cached);
        out_line(b); in_use.erase(q.id);
        draft_stats(q.id, q.gs, q.out.size(), q.sp.temperature);
        if (g_row_ewma && g_sat_stats && !g_rank)
            fprintf(stderr, "SATPROMO id=%s steps=%ld promoted_steps=%ld promoted_frac=%.6f "
                    "observed=%ld mean_ewma=%.6f reached2=%ld accepted2=%ld\n",
                    q.id.c_str(), q.gs.steps, q.promoted_steps,
                    q.gs.steps ? double(q.promoted_steps) / q.gs.steps : 0.,
                    q.observed, q.observed ? q.ewma_sum / q.observed : 0., q.reached2, q.accepted2);
        if constexpr (Keep) {
            if (slot_keep::fault == 7) slot_keep::beyond(state, q);
            slot_keep::release(free_slots, q.slot);
        } else free_slots.push_back(q.slot);
        run.erase(run.begin() + i);
    };
    bool eof = false;
    // Rank 0: read the requests, decide a step's admissions and cancels, and send them to the other rank.
    // QE_STEP_AHEAD=1 (rank 0, default; 0: off): the control line of the NEXT step is decided and sent right after the current
    // target step is enqueued, so it reaches the other rank while both compute. Otherwise that rank starts
    // every step later than rank 0 by the control line's delivery (measured 0.45 ms per step, 13/12/2026) and
    // rank 0 waits for it in the step's first collective. Admissions and cancels arriving during a step take
    // effect one step later; the tokens generated are unchanged.
    // Schedule checksum (chk, see sched_sum): a line decided at the top of step n carries the checksum of
    // what step n is about to run (lag 0); a line decided ahead, during step n for step n + 1, carries step
    // n's (lag 1), since step n + 1's is not known yet. The other rank compares it with its own checksum of
    // that step, so with QE_STEP_AHEAD a divergence is detected one step later.
    // QE_STEP_AHEAD is read by rank 0 only (the lag field tells the other rank): it may differ between ranks.
    static const bool step_ahead = !getenv("QE_STEP_AHEAD") || atoi(getenv("QE_STEP_AHEAD")) == 1;  // default on
    bool pre = false, again = false; int pause = 0; std::vector<std::string> pre_adm, pre_can;  // again: QE_SERIES_STEP, another round follows this one without a step; pause: QE_SERIES_SPLIT, passes after which its last question stops
    uint32_t prev_chk = 0;  // other rank: checksum of the previous step (lines with lag 1)
    // false: only announcements were read, nothing was decided and nothing was sent; the caller starts over.
    bool join_completed = false;
    auto decide = [&](bool idle, std::vector<std::string>& adm, std::vector<std::string>& can, uint32_t chk, int lag) {
            std::string l; again = false; pause = 0;
            series_ran();
            // Only an idle STEP may wait, starting at its first valid GEN.
            const int burst_ms = g_qdraft ? 0 : g_burst_ms, ann_ms = g_qdraft ? 0 : g_announce_ms, quiet_ms = g_quiet_ms;
            bool arm = idle && (burst_ms > 0 || ann_ms > 0);
            LineReader::Clock::time_point deadline{}, opened{}, closed{}, held{}; double kept = 0;  // closed: end of the window without announcements; kept: ms waited past it before a request moved it
            size_t got = 0, bytes = 0, lines = 0; bool noted = false;  // lines: a program that never stops writing must not hold the step back, the rest is read before the next one
            auto next = [&] {
                const bool waits = deadline > closed && !in.ready(0);  // nothing left to read, but a request is announced
                const bool some = in.next(l, idle && !noted ? -1 : 0, deadline);
                if (waits) held = now();
                return some;
            };
            while (!eof && (lines < 1024 || deadline > now()) && next()) { ++lines;
                pass_trace::U received;
                if constexpr (Trace) received = now_ns();
                std::istringstream is(l); std::string c, id; is >> c >> id;
                // Neither line gives a step something to do: a GEN follows, or nothing has to run.
                const bool note = soon_on && (c == "SOON" || c == "GONE");
                if (note) noted = true; else idle = false;
                if (note) { if (c == "SOON") soon.add(id, now(), ann_ms); else soon.withdraw(id); }
                else if (c == "PING") out_line("PONG");
                else if (c == "CANCEL") {
                    soon.arrived(id);
                    auto it = std::find_if(queue.begin(), queue.end(), [&](const Pending& p) { return p.id == id; });
                    if (it != queue.end()) { queue.erase(it); in_use.erase(id); out_line("END " + id + " cancel 0 0 0.0 0.0 0"); }
                    else cancels.push_back(id);
                } else if (c == "GEN") {
                    Seq q; std::string err;
                    soon.arrived(id); got++; bytes += l.size() + 1;
                    if (in_use.count(id)) out_line("ERR - request " + id + " refused: this id is in use until its answer ends"); else if (!parse_gen(l, q, err)) out_line("ERR " + q.id + " " + err);
                    else {
                        if (arm) {
                            opened = now();
                            closed = deadline = Announced::plain(opened, opened, burst_ms, quiet_ms);
                            arm = false;
                        }
                        in_use[id]; queue.push_back({std::move(l), std::move(q.id), {}, q.max_new});
                        queue.back().at = now(); if (quiet_ms && deadline != LineReader::Clock::time_point{}) { if (held > closed) kept += ms(closed, held), held = {}; closed = deadline = Announced::plain(opened, queue.back().at, burst_ms, quiet_ms); }
                        if constexpr (Trace) queue.back().recv = received;
                        if (srpt || g_common_pass) queue.back().prompt = std::move(q.prompt);
                    }
                } else out_line("ERR - unknown command");
                if (queue.empty() || queue.size() >= free_slots.size()) deadline = {};
                else if (ann_ms && deadline != LineReader::Clock::time_point{}) deadline = soon.window(opened, now(), closed, ann_ms);
            }
            if (idle && noted && !eof && !in.eof) return false;
            if (held > closed || kept > 0) g_intake.hold(kept + std::max(0., ms(closed, held))); if (held <= closed && quiet_ms && deadline != LineReader::Clock::time_point{} && !in.eof) g_intake.early(ms(closed, opened + std::chrono::milliseconds(burst_ms)));
            const double waited = opened == LineReader::Clock::time_point{} ? 0. : ms(opened, now());
            if (in.eof && in.buf.empty()) eof = true;
            // Score once per round, without changing either rank's LRU order.
            const bool score = !free_slots.empty() || (slices && (!filling.empty() || !cancels.empty()));
            if (srpt && score) for (auto& p : queue) {
                p.left = 0;
                if (pc_find(p.prompt, false)) continue;
                auto* e = g_xc_on ? xc_find(p.prompt, false) : nullptr;
                p.left = (int)p.prompt.size() - (e ? e->B : 0);
            }
            std::vector<int> source;  // predicted last fresh prefill in this STEP only
            auto cost = [&](const Pending& p) {
                if (p.age >= 8) return -2;  // FIFO after eight missed admission rounds
                if (!p.left) return -1;     // exact hit
                return p.prompt == source ? 0 : p.left;
            };
            if (slices) {
                const int small = active_budget();
                bool urgent = false, room = !free_slots.empty();
                pick = -1; from = 0;
                long long best = 0;
                auto cancelled = [&](const Seq& q) {
                    return std::find(cancels.begin(), cancels.end(), q.id) != cancels.end();
                };
                for (auto& q : run) {
                    if (cancelled(q)) room = true;
                    else urgent = true;
                }
                // Give each waiting round 64 rows of credit. Keep earned credit
                // on service: progress strictly improves the winner's priority.
                auto offer = [&](int slot, int pos, int left, long long age) {
                    urgent |= left <= small;
                    long long cost_rows = left - 64 * age;
                    if (pick == -1 || cost_rows < best) {
                        best = cost_rows; pick = slot; from = pos;
                        return true;
                    }
                    return false;
                };
                for (auto& q : filling) {
                    if (cancelled(q)) { room = true; continue; }
                    offer(q.slot, q.pf.pos, (int)q.prompt.size() - q.pf.pos, q.pf.age++);
                }
                // Admit just in time. Unstarted jobs cannot pin the last slot.
                auto next = queue.end();
                for (auto i = queue.begin(); i != queue.end(); ++i) {
                    if (!room) urgent |= i->left <= small;
                    if (room && offer(-2, (int)i->prompt.size() - i->left, i->left, i->age)) next = i;
                    if (i->age < (1 << 26)) ++i->age;
                }
                if (next != queue.end()) {
                    admitted_age = next->age;
                    adm.push_back(std::move(next->line));
                    queue.erase(next);
                }
                budget = urgent ? small : block_budget("QE_SCORE_CHUNK", 8192);
            } else {
            // Common pass: resumed prompts may wait for company, and one round goes out shortest prompt first.
            // Neither when this configuration builds no such pass.
            const Scratch& ps = g_pf ? *g_pf : s;
            const bool common = g_common_pass && !g_qdraft && !queue.empty() && common_ready(ps, common_room(ps));
            std::vector<Pending> held, wave, later;
            if (common) for (auto& p : queue) if (p.prompt.empty()) {  // queued before the option was switched on
                Seq q; std::string err; parse_gen(p.line, q, err); p.prompt = std::move(q.prompt);
            }
            if (common && g_hold_ms > 0 && !queue.empty() && !free_slots.empty()) held = hold_resumed(queue, run.empty() || eof || !filling.empty(), free_slots.size(), now());  // a half read question is company
            if (common && lag && join_completed && queue.size() == 1 && cancels.empty() && filling.empty()) {
                auto& p = queue.front();
                const int kind = hold_kind(remaining(p.prompt), (int)p.prompt.size(), common_room(ps));
                if (join_end_wait(g_join_end, true, eof, (int)run.size(), (int)free_slots.size(),
                                  (int)queue.size(), p.join_deferred || p.put_off, kind)) {
                    p.join_deferred = true;
                    held.push_back(std::move(p));
                    queue.clear();
                    ++g_join_run.held;
                    if (g_draft_stats) fprintf(stderr, "JOIN_END step=%ld hold=1\n", g_hot_step);
                }
            }
            const bool join_due = !queue.empty() && queue.front().join_deferred;  // held in the round before this one
            if (join_due && eof) ++g_join_run.dropped;  // the input is closed: nothing that waits is run any more
            else if (join_due) {
                ++g_join_run.released; g_join_run.company += queue.size() > 1;
                if (g_draft_stats) fprintf(stderr, "JOIN_END step=%ld release=%zu\n", g_hot_step, queue.size());
                if (g_join_fault && !g_join_run.applied) {
                    g_join_run.applied = true;
                    held.push_back(std::move(queue.front())); queue.erase(queue.begin());
                    fprintf(stderr, "QE_JOIN_END_FAULT 1 applied\n");
                }
            }
            if constexpr (Trace) log->arrivals.clear();
            while (!queue.empty() && adm.size() + wave.size() < free_slots.size()) {
                auto it = queue.begin();
                if (srpt) {
                    it = std::min_element(it, queue.end(), [&](const Pending& a, const Pending& b) {
                        return cost(a) < cost(b);  // first minimum wins ties
                    });
                    if (it->left && it->prompt != source) {
                        if ((g_share && it->max_new > 1) || (!g_pc.empty() && (int)it->prompt.size() <= g_pc_len))
                            source = std::move(it->prompt);
                        else source.clear();
                    }
                }
                if (common && !srpt) wave.push_back(std::move(*it));
                else {
                    if constexpr (Trace) log->arrivals.push_back(it->recv);
                    adm.push_back(std::move(it->line));
                }
                queue.erase(it);
            }
            if (wave.size() > 1) shortest_first(wave);
            SeriesHalf half;  // unless it is cancelled in this very step
            if (!filling.empty() && std::find(cancels.begin(), cancels.end(), filling[0].id) == cancels.end()) half = {&filling[0].prompt, filling[0].pf.pos};
            if (const size_t live = run.size() + adm.size() + wave.size() + queue.size() + held.size() + filling.size(); g_series_max && (!wave.empty() || half.prompt) && !eof && series_round(live)) { later = series_cut(wave, remaining, common_room(ps), half, run.size(), pause); series_limit(live, later.size()); }
            if (join_due && (!held.empty() || (!queue.empty() && queue.front().join_deferred) ||
                             std::any_of(later.begin(), later.end(), [](const Pending& p) { return p.join_deferred; }))) {
                fprintf(stderr, "rank 0 QE_JOIN_END CHECK FAILED: a request was held for more than one round, step=%ld\n", g_hot_step);
                fflush(stderr); _exit(3);
            }
            for (auto& p : wave) {
                if constexpr (Trace) log->arrivals.push_back(p.recv);
                adm.push_back(std::move(p.line));
            }
            if (!held.empty() || !later.empty()) {  // back in the queue, in arrival order
                for (auto* v : {&held, &later}) for (auto& p : *v) queue.push_back(std::move(p));
                std::stable_sort(queue.begin(), queue.end(), [](const Pending& a, const Pending& b) { return a.at < b.at; });
            }
            if (g_series_step) again = series_leaves_step(!later.empty(), queue.size(), run.size() + adm.size());
            }
            if (!slices && srpt && !adm.empty()) for (auto& p : queue) p.age = std::min(8, p.age + 1);
            can.swap(cancels);
            if (g_round_trace && (got || !adm.empty()))
                fprintf(stderr, "ROUND step=%ld gen_lines=%zu bytes=%zu admitted=%zu queued=%zu free=%zu running=%zu window_ms=%.2f missing=%zu pipe_left=%d pipe_size=%d\n",
                        g_hot_step, got, bytes, adm.size(), queue.size(), free_slots.size(), run.size(), waited, soon.soon.size(), pipe_waiting(0), fcntl(0, F_GETPIPE_SZ));
            if constexpr (Trace) pass_trace::log->queued = queue.size();
            if (ctrl >= 0) {
                std::string msg = "STEP " + std::to_string(adm.size()) + " " + std::to_string(can.size()) + " " + (eof ? "1" : again ? "2" : pause ? std::to_string(2 + pause) : "0") + " " + std::to_string(chk) + " " + std::to_string(lag);
                if (slices) msg += " " + std::to_string(pick) + " " + std::to_string(from) + " " + std::to_string(budget);
                if constexpr (Trace) msg += " " + std::to_string(queue.size());
                msg += "\n";
                for (auto& a : adm) msg += a + "\n";
                for (auto& c : can) msg += c + "\n";
                write_all(ctrl, msg);
            }
            return true;
    };
    auto hot_change = [&](long seq, const std::vector<int>& v) {
        hot_apply(seq, v, st);
        soon.soon.clear();
        g_intake.largest = 0; g_intake.longest_ms = 0;
        free_slots.clear(); for (int i = NSLOT - 1; i >= 0; i--) free_slots.push_back(i);
    };
    for (;;) {
        alt_done();  // prompts, admissions and option changes always run variant 0
        if (run.empty() && filling.empty()) intake_line(g_rank, soon);  // same step on both ranks
        // ---- rank 0: read requests (block only when idle), decide this step's admissions and cancels
        std::vector<std::string> adm, can;
        uint32_t chk = 2166136261u;  // what this rank would run next, before this step's cancels and admissions
        for (auto& q : run) chk = sched_sum(chk, q.slot, q.x, q.d);
#ifdef QE_KEEP_ENGINE
        if constexpr (Keep) {
            uint64_t h = slot_keep::schedule(free_slots);
            chk = sched_mix(sched_mix(chk, int(h)), int(h >> 32));
        }
#endif
        if (slices) {
            for (int slot : free_slots) chk = sched_mix(chk, slot);
            for (auto& q : filling) chk = sched_sum(chk, q.slot, q.pf.pos, {q.pf.end, q.pf.multi});
        }
        else for (auto& q : filling) chk = sched_sum(chk, q.slot, q.pf.pos, {(int)q.prompt.size()});  // QE_SERIES_SPLIT
        if (g_alt_every) chk = sched_mix(chk, (int)g_alt_steps);  // both ranks must be at the same point of the alternation
        if (g_rank == 0 && !warm.over) {  // nothing has run yet: the first thing that arrives ends this
            const bool silent = !eof && soon.soon.empty() && !in.ready(warm.next ? 0 : WarmLater::QUIET_MS);
            const size_t k = silent ? warm.next : warm.rows.size();
            if (ctrl >= 0) write_all(ctrl, "WARM " + std::to_string(k) + " " + std::to_string(g_hot_step) + " " + std::to_string(warm.sum) + "\n");
            warm.run(m, state, s, k, st);
            if constexpr (Keep) slot_keep::clear();  // as after the warm-up before READY: a piece leaves nothing
            continue;
        }
        // Bench only: options change while nothing runs, waits or was decided ahead.
        if (g_hot_path && g_rank == 0 && !pre && !eof && run.empty() && filling.empty() && queue.empty()) {
            long seq = 0; std::vector<int> v; bool change = false;
            while (!(change = hot_request(seq, v)) && !in.ready(50)) {}
            if (change) {
                if (ctrl >= 0) {
                    std::string msg = "HOT " + std::to_string(seq) + " " + std::to_string(g_hot_step);
                    for (int x : v) msg += " " + std::to_string(x);
                    write_all(ctrl, msg + "\n");
                }
                hot_change(seq, v);
                continue;
            }
        }
        if (g_rank == 0 && pre) { adm.swap(pre_adm); can.swap(pre_can); pre = false; }  // decided and sent during the previous step
        else if (g_rank == 0) { if (!decide(run.empty() && filling.empty() && queue.empty(), adm, can, chk, 0)) continue; }
        else {
            std::string l;
            if (!in.next(l, -1)) break;  // rank 0 gone
            if (l == "INTAKE") { g_intake.log = true; continue; }
            if (!l.compare(0, 5, "WARM ")) {
                std::istringstream ws(l.substr(5)); size_t k = 0; long step = -1; uint32_t sum = 0; ws >> k >> step >> sum;
                if (!ws || warm.over || step != g_hot_step || (k != warm.next && k != warm.rows.size()) || !run.empty() || !filling.empty()) {
                    fprintf(stderr, "rank %d: FATAL: unexpected line \"%s\"\n", g_rank, l.c_str()); fflush(stderr); _exit(1);
                }
                if (sum != warm.sum) {
                    fprintf(stderr, "rank %d: FATAL: warm-up piece %zu: first word and drafts (checksum %08x) are not rank 0's (%08x)\n", g_rank, warm.next, warm.sum, sum);
                    fflush(stderr); _exit(1);
                }
                warm.run(m, state, s, k, st);
                if constexpr (Keep) slot_keep::clear();
                continue;
            }
            if (g_hot_path && !l.compare(0, 4, "HOT ")) {
                std::istringstream hs(l.substr(4)); long seq = 0, step = -1; int x; std::vector<int> v;
                hs >> seq >> step; while (hs >> x) v.push_back(x);
                if (step != g_hot_step || v.size() != g_hot_opts.size() + ALT_WORDS || !run.empty() || !filling.empty()) {
                    fprintf(stderr, "rank %d HOT seq=%ld FATAL: rank 0 is at step %ld with %zu options, this rank at %ld with %zu and %zu sequences\n",
                            g_rank, seq, step, v.size(), g_hot_step, g_hot_opts.size(), run.size() + filling.size());
                    fflush(stderr); _exit(1);
                }
                hot_change(seq, v);
                continue;
            }
            std::istringstream is(l); std::string c; size_t na = 0, nc = 0; int e = 0; uint32_t chk0 = 0; int lag = 0; is >> c >> na >> nc >> e >> chk0 >> lag;
            if (c != "STEP" || !is || (lag != 0 && lag != 1)) { fprintf(stderr, "rank %d: unexpected control line\n", g_rank); exit(1); }
            if (slices && (!(is >> pick >> from >> budget) || lag || pick < -2 || pick >= NSLOT ||
                           na != size_t(pick == -2) || from < 0 || budget <= 0 || budget % 1024)) exit(1);
            if constexpr (Trace) if (!(is >> pass_trace::log->queued)) exit(1);
            sched_check(lag ? prev_chk : chk, chk0);
            for (size_t i = 0; i < na + nc; i++) { if (!in.next(l, -1)) exit(1); (i < na ? adm : can).push_back(l); }
            eof = e == 1; again = e == 2; pause = std::max(0, e - 2);
            if (pause && g_series_fault == 6 && !g_series_run.applied) { g_series_run.applied = true; pause = 0; fprintf(stderr, "QE_SERIES_FAULT 6 applied\n"); }
        }
        prev_chk = chk;
        intake_admitted(g_rank, adm.size(), soon);
        ++g_hot_step;
        // ---- cancels (and everything at EOF)
        for (size_t i = 0; i < run.size();) {
            bool c = eof || std::find(can.begin(), can.end(), run[i].id) != can.end();
            if (c) { g_series_run.early += !eof && run[i].out.size() == 1; run[i].why = "cancel"; finish(i); } else i++;
        }
        for (auto i = filling.begin(); i != filling.end();) {
            if (!eof && std::find(can.begin(), can.end(), i->id) == can.end()) { ++i; continue; }
            out_line("END " + i->id + " cancel 0 " + std::to_string(i->prompt.size()) + " 0.0 0.0 " + std::to_string(i->cached)); in_use.erase(i->id);
            if (!slices && (g_round_trace || g_draft_stats)) fprintf(stderr, "HALF step=%ld id=%s cancelled at=%d\n", g_hot_step, i->id.c_str(), i->pf.pos);
            CK(cudaStreamSynchronize(st));
            if constexpr (Keep) slot_keep::release(free_slots, i->slot);  // its older states stay valid: the slot still holds their tokens
            else { reset_slot(state, i->slot); free_slots.push_back(i->slot); }
            i = filling.erase(i);
        }
        if (eof) break;
        if constexpr (Keep) slot_keep::prepare(adm, free_slots, st);
        // ---- admissions: prompt, first token, first drafts (a prompt equal to the one prefilled just
        //      before in this step is copied from that sequence's slot)
        share_slot = -1;
        // QE_SERIES_SPLIT: the question left half read goes first, from its own slot. Its line is not read again.
        const bool halfway = !slices && !filling.empty();
        if (halfway) {
            adm.insert(adm.begin(), std::string()); free_slots.push_back(filling[0].slot);
            if constexpr (Trace) if (!g_rank) log->arrivals.insert(log->arrivals.begin(), half_read);
        }
        SeriesPause cut{pause, pass_trace::passes};
        auto aside = [&](auto check) { const auto p = pass_trace::passes; check(); cut.at += pass_trace::passes - p; };  // passes of a comparison are not passes of the round
        PromptPack round{adm, free_slots, g_pack_cap, {}};
        if (g_pack_cap && adm.size() > 1) {
            round.parts.resize(adm.size());
            g_pack = &round;
        }
        const bool resume = pick >= 0;
        for (; round.i < adm.size() + size_t(resume); ++round.i) {
            if constexpr (Trace) {
                log->running = run.size();
                if (!slices) log->start(st, g_hot_step, round.i);  // preemptible Prefill slices have no ADMIT
            }
            Seq q;
            if (resume) {
                auto i = std::find_if(filling.begin(), filling.end(), [&](const Seq& r) { return r.slot == pick; });
                if (i == filling.end() || i->pf.pos != from || (int)state.tokens[pick].size() != from) exit(1);
                q = std::move(*i);
                filling.erase(i);
            } else if (halfway && !round.i) {
                q = std::move(filling[0]); filling.clear();
                if (q.slot != free_slots.back() || q.pf.pos <= 0 || q.pf.pos % PASS_BLOCK || (int)state.tokens[q.slot].size() != q.pf.pos) {
                    fprintf(stderr, "rank %d QE_SERIES_SPLIT CHECK FAILED: slot %d holds %zu tokens, %d were read\n", g_rank, q.slot, state.tokens[q.slot].size(), q.pf.pos);
                    fflush(stderr); _exit(3);
                }
                free_slots.pop_back();
                if (g_series_fault == 5 && !g_series_run.applied && (g_slot_keep || !free_slots.empty())) {
                    const auto b = slot_bufs(state, q.slot); int l = 0; while (!b.gdn[l]) ++l;
                    g_series_run.applied = true; CK(cudaMemsetAsync(b.gdn[l], 0x3c, 4, st)); fprintf(stderr, "QE_SERIES_FAULT 5 applied\n");
                }
            } else {
                std::string err;
                if (!parse_gen(adm[round.i], q, err) || free_slots.empty()) exit(1);
                lazy_schedule(); fuse_schedule();
                q.slot = free_slots.back(); free_slots.pop_back();
                q.pf.age = admitted_age;
            }
            // If q survives, these slots must still be running at the next target step.
            // Never count later admissions: they could finish on their first token.
            const bool discard = skip_init && ((int)run.size() + 1 > g_sat_seqs || q.slot >= NSPEC ||
                std::any_of(run.begin(), run.end(), [](const Seq& r) { return r.slot >= NSPEC; }));
            const int init_k = discard ? 0 : q.rate.best(q.K);
            const bool rest = halfway && !round.i;  // the rest of a half read question
            auto t0 = resume || rest ? q.pf.begin : now();
            state.cur = q.slot;
            bool fresh = false, early = false;
            const std::string qid = q.id;
            std::function<void(int)> first = nullptr;
            // This admission is a member of a common pass built by an earlier one: its state is already there.
            const bool member = g_pack && round.parts[round.i].common;
            const bool check_join = (g_pack_join == 2 && g_pack && q.prompt.size() >= 1024) || (g_common_pass == 2 && g_pack);
            if ((!Keep || (!slot_keep::check && !g_xc_check)) && g_early_tok && !check_join && !(g_pack_short == 2 && q.prompt.size() <= 128))
                first = [&](int x) {
                    if (g_rank == 0) out_line("TOK " + qid + " " + std::to_string(x));
                    if constexpr (Trace) if (!slices && !g_rank) log->cur->out = now_ns();
                    early = true;
                };
            PEntry* xe = nullptr;
            PEntry* hit = resume || rest || member ? nullptr : pc_find(q.prompt);
            if (slices && !resume) {
                xe = !hit && g_xc_on ? xc_find(q.prompt) : nullptr;
                if (from != (hit ? (int)q.prompt.size() : xe ? xe->B : 0)) exit(1);
            }
            const bool clone = !hit && !member && !rest && g_share && share_slot >= 0 && share_slot != q.slot && state.tokens[share_slot] == q.prompt;
            if (!resume && (hit || clone)) q.cached = (int)q.prompt.size();
            if (PEntry* e = hit)
                q.x = cached_prompt<Trace>(m, state, s, *e, q.prompt, init_k, q.sp, q.d, st, &q.qd, first);
            else if (clone)
                q.x = clone_prompt<Trace>(m, state, s, share_slot, q.prompt, init_k, q.sp, q.d, st, &q.qd, first);
            else {
                if (!slices && g_xc_on && !member && !rest) xe = xc_find(q.prompt, true, q.slot);
                if (xe) q.cached = xe->B;
                if (member) q.cached = q.pf.pos = round.parts[round.i].start;
                int x2 = -1; std::vector<int> d2; std::vector<QD> qd2; const int spare = Keep ? slot_keep::spare : free_slots.empty() ? -1 : free_slots.back();
                float* tl2 = nullptr; bf16* hb2 = nullptr; int tT2 = 0;
                const int B = xe ? xe->B : q.pf.pos;
                const int L = (int)q.prompt.size();
                // QE_COMMON_PASS=2: the rest of a half read question, when it is read alone, is compared here (a free slot is needed). In a pass of several, common_check
                // does it below; no slot nor scratch of the next members may be used before.
                const bool redo = rest && g_common_pass == 2 && !Keep && !g_pack && adm.size() == 1;
                if ((g_xc_check || redo) && spare >= 0 && g_pf && (!slices || L - B <= budget) &&
                    (B || (g_xc_check >= 2 && (slices || L > g_pf->T || (g_pf_join && L > 1024))))) {
                    // reference: the same prompt prefilled from 0 in a free slot, every output of every chunk computed
                    state.cur = spare; const int sv = g_skip_mid; g_skip_mid = 0; auto* const shared = g_pack; g_pack = nullptr;
                    aside([&] { x2 = prefill_prompt(m, state, s, q.prompt, init_k, q.sp, d2, st, &qd2); });
                    g_skip_mid = sv; g_pack = shared;
                    CK(cudaMalloc(&tl2, (size_t)VL() * 4)); CK(cudaMalloc(&hb2, g_hbuf_rows * HH * 2)); tT2 = g_tlog_T;
                    CK(cudaMemcpyAsync(tl2, g_tlog, (size_t)VL() * 4, cudaMemcpyDeviceToDevice, st));
                    CK(cudaMemcpyAsync(hb2, g_hbuf, (size_t)tT2 * HH * 2, cudaMemcpyDeviceToDevice, st));
                    state.cur = q.slot;
                }
                Prefill* pf = slices ? &q.pf : nullptr;
                cut.resumed = rest;
                SeriesPause* const stop = rest || (cut.after && round.i + 1 == adm.size()) ? &cut : nullptr;  // only the last one stops: nobody reads the scratch after it
                if (round.i + 1 < adm.size()) cut.after = 0;
                if (xe) q.x = prefix_prompt<Trace>(m, state, s, *xe, q.prompt, init_k, q.sp, q.d, st, &q.qd, first, pf, budget, stop);
                else q.x = prefill_prompt<Trace>(m, state, s, q.prompt, init_k, q.sp, q.d, st, &q.qd, first, B, pf, budget, stop);
                cut.after = pause;
                if (stop && q.x < 0) {
                    if (xe || (member && B)) g_xc_hits++, g_xc_saved += B;
                    if (tl2) { CK(cudaStreamSynchronize(st)); CK(cudaFree(tl2)); CK(cudaFree(hb2)); reset_slot(state, spare); }  // compared when the last rows are read
                    if (g_pack && round.parts[round.i].more) { --pour_cut; if (round.prior) { CK(cudaStreamSynchronize(st)); CK(cudaFree(round.prior)); round.prior = nullptr; } }
                    if (g_pack && round.parts[round.i].slot >= 0 && !rest) t0 = round.parts[round.i].begin;
                    if constexpr (Trace) if (!g_rank) half_read = log->cur->read;
                    q.pf.pos = cut.pos; q.pf.begin = t0; ++g_series_run.halves;
                    if (g_round_trace || g_draft_stats) fprintf(stderr, "HALF step=%ld id=%s read=%d of=%d\n", g_hot_step, q.id.c_str(), cut.pos, L);
                    filling.push_back(std::move(q));
                    continue;
                }
                if constexpr (Trace) if (!slices) log->drafted(st);
                if (g_common_pass == 2 && g_pack && round.parts[round.i].common) aside([&] { common_check(m, state, s, q, init_k, st); g_series_run.compared += rest; });
                else if ((check_join && round.parts[round.i].complete) ||
                    (g_pack_short == 2 && g_pack && L <= 128 && round.parts[round.i].slot >= 0))
                    aside([&] { pack_check(m, state, s, q, init_k, st); });
                if (xe || (member && B)) g_xc_hits++, g_xc_saved += B;
                if ((xe || (member && B)) && g_rank == 0) fprintf(stderr, "prefix cache: prompt %d tokens from %d (hits %ld, %ld tokens not recomputed)\n", (int)q.prompt.size(), B, g_xc_hits, g_xc_saved);
                if (slices && q.x < 0) {
                    q.pf.begin = t0;  // retain admission time across yields
                    filling.push_back(std::move(q));
                    continue;
                }
                if (tl2) {
                    g_series_run.compared += redo;
                    const int L = (int)q.prompt.size();
                    xc_cmp_slots(state, q.slot, spare, L, st);
                    xc_cmp(tl2, g_tlog, (size_t)VL() * 4, st);
                    if (slices) {
                        const int rows = std::min(tT2, g_tlog_T);
                        xc_cmp(hb2 + (size_t)(tT2 - rows) * HH, g_hbuf + (size_t)(g_tlog_T - rows) * HH, (size_t)rows * HH * 2, st);
                    } else xc_cmp(hb2, g_hbuf, (size_t)tT2 * HH * 2, st);
                    unsigned long long bad = 0; CK(cudaMemcpyAsync(&bad, g_xc_bad, 8, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
                    if (bad || x2 != q.x || d2 != q.d || (!slices && tT2 != g_tlog_T)) {
                        fprintf(stderr, "rank %d: PREFIX CHECK FAILED (prompt %d tokens from %d): %llu words differ, first token %d vs %d, drafts %s\n",
                                g_rank, L, B, bad, q.x, x2, d2 == q.d ? "same" : "differ");
                        fflush(stderr); _exit(1);
                    }
                    if (++g_xc_checked > 0) fprintf(stderr, "rank %d: prefix check ok %ld (prompt %d tokens from %d)\n", g_rank, g_xc_checked, L, B);
                    CK(cudaFree(tl2)); CK(cudaFree(hb2));
                    reset_slot(state, spare);
                }
                share_slot = q.slot; fresh = true;
            }
            if constexpr (Keep) {
                if (clone) slot_keep::clone(state, share_slot, q.slot, q.prompt, st);
                aside([&] { slot_keep::complete(m, state, s, q, init_k, clone, st); });
            }
            if constexpr (Trace) if (!slices) {
                if (hit || clone) { log->drafted(st); log->cur->kind = hit ? "cache" : "clone"; }
                else if (g_pack && round.parts[round.i].common) log->cur->kind = "common";
                else if (xe && !strcmp(log->cur->kind, "single")) log->cur->kind = "prefix";
                if (g_pack && round.parts[round.i].slot >= 0) {
                    const auto begin = round.parts[round.i].begin.time_since_epoch();
                    log->cur->adm = std::chrono::duration_cast<std::chrono::nanoseconds>(begin).count();
                }
            }
            q.out = {q.x};
            if (g_pack && round.parts[round.i].slot >= 0 && !rest) t0 = round.parts[round.i].begin;
            q.gs.prefill_ms = ms(t0, now());
            q.t_dec = now();
            run.push_back(std::move(q));
            Seq& r = run.back();
            if (!early) emit(r, &r.x, 1);
            if constexpr (Trace) if (!slices && !early && !g_rank) log->cur->out = now_ns();
            if (fresh) {
                if constexpr (Keep) slot_keep::pc_store(state, r.slot, r.prompt, st);
                else pc_store(state, r.slot, r.prompt, st, !r.id.compare(0, 6, "start-"));
            }
            if constexpr (Trace) if (!slices) log->stored(st, int(r.prompt.size()), r.cached);
            r.why = ended(r.x) ? "stop" : "length";
            if (ended(r.x) || (long)r.out.size() >= r.max_new) finish(run.size() - 1);
        }
        g_pack = nullptr;
        if (g_series_step && !g_rank) series_step(again, !run.empty());
        if (run.empty()) {
            if constexpr (Trace) if (!slices && !adm.empty()) log->end_round(g_hot_step);
            continue;
        }
        if (again) {  // the drafts of the step before are kept in decode scratch, as between two admissions of one round
            if constexpr (Trace) if (!adm.empty()) log->end_round(g_hot_step);
            continue;
        }
        int r = 0;
        pass_trace::Step<Trace> net_step(r);
        if constexpr (Trace) if (!slices && !adm.empty()) { net_step.start = now_ns(); net_step.round = g_hot_step; }
#line 3450
        alt_step(); g_step_extra = g_sel_filter == 2 || g_router_split == 2 || g_gdnd_check || (g_hc_parts && g_hc_parts_check) || (g_moe_plan && g_moe_plan_check) || (wave_shape() && g_waves_check);
        // QE_SAT_MTP keeps the MTP pass even in saturation.
        bool sat = (int)run.size() > g_sat_seqs;
        int hot = 0;
        for (auto& q : run) {
            sat = sat || q.slot >= NSPEC;
            hot += q.promoted && (int)run.size() >= g_row_minseq;
        }
        if (sat && !g_sat_mtp) for (auto& q : run) { q.d.clear(); q.qd.clear(); }
        const bool measure32 = g_sat_mid_rows && g_sat_stats && !g_rank &&
                               g_sat_rows > 32 && run.size() == 32 && adm.empty();
        const bool track_rows = marginal_rows() && !g_rank;
        const auto draft_start = measure32 || track_rows ? now() : std::chrono::steady_clock::time_point{};
        const long before_captures = g_captures;
        SatTrace trace;
        const bool detail = g_sat_stats == 1 && g_sat_snap && !g_rank && (g_row_policy != 5 || hot)
                            && !(g_snap_dyn && g_draft_depth == 1);
        if (g_sat_rows) budget_drafts(m, state, s, run, backup ? backup : s.S, st, hot,
                                      detail || track_rows ? &trace : nullptr);
        trace.captures = g_captures;
        // ---- one target step for every running sequence: [x, drafts]
        auto ph0 = now();
        KTS_BETWEEN(); KTS_BEGIN();
        std::vector<SegIn> segs; std::vector<std::vector<int>> ins(run.size());
        for (size_t i = 0; i < run.size(); i++) {
            Seq& q = run[i];
            q.P = (int)state.tokens[q.slot].size();
            ins[i] = {q.x}; ins[i].insert(ins[i].end(), q.d.begin(), q.d.end());
            q.r0 = r; q.n = (int)ins[i].size(); r += q.n;
            segs.push_back({q.slot, ins[i].data(), q.n});
        }
        // QE_SAT_STATS: GPU time of the forward and of the selection (events; the host times above count enqueue and waits)
        static cudaEvent_t sev[3] = {};
        if (g_sat_stats && !sev[0]) for (auto& e : sev) CK(cudaEventCreate(&e));
        if (g_sat_stats) CK(cudaEventRecord(sev[0], st));
#ifdef QE_KT
        const uint64_t kt_rx0 = g_rx_seq;
#endif
        const bool wide = lw_rows(r) && std::all_of(run.begin(), run.end(), [](const Seq& q) { return lw_rule(q.sp); });
        s.wide = wide;
        forward(m, state, s, segs, st);
        s.wide = false;
        if (g_sat_stats) CK(cudaEventRecord(sev[1], st));
        // Preserve the lag-1 checksum and send exactly one STEP. No extra poll
        // on the default path. No sleep, busy wait or additional collective.
        const bool ahead = !slices && step_ahead && g_rank == 0 && !eof;
        const bool join_step = ahead && (g_join_end == 1 || g_join_end == 2) &&
            !srpt && !g_qdraft && !g_hold_ms && g_common_pass && run.size() >= 2;
        const size_t live_now = run.size() + queue.size() + filling.size();
        const bool at_end = series_decides(live_now) && series_within(live_now), late_join = ahead && (at_end || (join_step && !free_slots.empty() && (!queue.empty() || in.ready(0))));
        auto send_ahead = [&](bool completed) {
            pre_adm.clear(); pre_can.clear();
            join_completed = completed;
            decide(false, pre_adm, pre_can, chk, 1);
            join_completed = false;
            pre = true;
        };
        if (ahead && !late_join) send_ahead(false);
        if (g_prof) CK(cudaStreamSynchronize(st));  // profiling: forward GPU time ends here
        auto ph1 = now();
        bool any_greedy = false;
        for (auto& q : run) any_greedy |= q.sp.temperature <= 0.f;
        // each sequence's rows made exact for its own selection rule; neighbours with the same rule share one pass
        auto rule = [](const Seq& q) { return q.sp.temperature <= 0.f ? 1 : (q.sp.top_k > 0 ? std::min(q.sp.top_k, SAMPLE_CAND) : 0); };
        int refine_passes = 0;
        for (size_t i = 0; i < run.size();) {
            size_t j = i + 1;
            while (j < run.size() && rule(run[j]) == rule(run[i])) j++;
            refine(s, run[i].r0, run[j - 1].r0 + run[j - 1].n - run[i].r0, rule(run[i]), st);
            refine_passes++;
            i = j;
        }
        std::vector<int> gt; if (any_greedy && !wide) gt = next_tokens(s, 0, r, st);
        std::vector<std::pair<int, int>> sb;
        bool any_sampled = false;
        for (auto& q : run) any_sampled |= q.sp.temperature > 0.f;
        if (any_sampled || wide) {  // every sampled sequence of the step in one launch
            std::vector<SampleParams> rsp(r); std::vector<int> rd(r, -1), rp(r, 0); std::vector<QD> rq(r);
            for (auto& q : run) for (int i = 0; i < q.n; i++) {
                rsp[q.r0 + i] = q.sp; rp[q.r0 + i] = q.P + 1 + i;
                if (q.sp.temperature <= 0.f) rsp[q.r0 + i].temperature = 0.f;
                rd[q.r0 + i] = i < (int)q.d.size() ? q.d[i] : -1;
                if (i < (int)q.d.size() && i < (int)q.qd.size()) rq[q.r0 + i] = q.qd[i];
            }
            const bool served = wide && lw_select(s, r, rsp, rd, rp, rq.data(), gt, sb, st);
            if (wide && !served && any_greedy) gt = next_tokens(s, 0, r, st);  // full head on both ranks
            if (!served && any_sampled)
            sb = sample_batch(s, r, rsp, rd, rp, st, rq.data(), run.size()==1, refine_passes == 1 && !any_greedy && r <= HEAD_ROWS);
        }
        KTS_END(std::min(r, 8));
        if (g_sat_stats) CK(cudaEventRecord(sev[2], st));
#ifdef QE_KT
        // QE_KT_OUT=<dir>: exchange timestamps of 20 full 64-row steps (after 5) to <dir>/rx<rank>.csv
        // (step, k, seq, prev end, start, publish, flag, end; ns, device clock): tools/rx_an.py pairs both ranks
        if (r == 64 && getenv("QE_KT_OUT")) {
            static int kt_step = 0; static FILE* kt_fp = nullptr;
            const uint64_t nx = g_rx_seq - kt_rx0;
            if (nx == 80 && ++kt_step > 5 && kt_step <= 25) {
                CK(cudaStreamSynchronize(st));
                static RxTime h[128];
                CK(cudaMemcpyFromSymbol(h, rx_time, sizeof h));
                if (!kt_fp) kt_fp = fopen((std::string(getenv("QE_KT_OUT")) + "/rx" + std::to_string(g_rank) + ".csv").c_str(), "w");
                unsigned long long prev = h[(kt_rx0) % 128].e;
                for (int k = 0; k < 80 && kt_fp; k++) {
                    const RxTime& a = h[(kt_rx0 + k + 1) % 128];
                    fprintf(kt_fp, "%d,%d,%llu,%llu,%llu,%llu,%llu,%llu\n", kt_step, k, (unsigned long long)(kt_rx0 + k + 1), prev, a.s, a.p, a.f, a.e);
                    prev = a.e;
                }
                if (kt_fp) fflush(kt_fp);
            } else if (nx != 80 && kt_step == 0) { fprintf(stderr, "rank %d: QE_KT_OUT: %llu exchanges in a 64-row step (80 expected), no trace\n", g_rank, (unsigned long long)nx); kt_step = -1000000; }
        }
#endif
        auto ph1n = now();
        int emitted32 = 0;
        for (auto& q : run) {
            q.a = 0; q.g.clear();
            if (q.sp.temperature <= 0.f) {
                q.g.assign(gt.begin() + q.r0, gt.begin() + q.r0 + q.n);
                while (q.a < (int)q.d.size() && q.d[q.a] == q.g[q.a]) q.a++;
                q.gs.first_argmax += q.a > 0;
            } else {
                const std::pair<int, int>* rr = sb.data() + q.r0;
                while (q.a < (int)q.d.size() && rr[q.a].second) q.a++;
                q.g.assign(q.d.begin(), q.d.begin() + q.a); q.g.push_back(rr[q.a].first);
                q.g.resize(q.n, 0);
                if (!q.d.empty()) q.gs.first_argmax += rr[0].first == (!q.qd.empty() && q.qd[0].alt >= 0 ? q.qd[0].alt : q.d[0]);
            }
            if (g_row_policy == 3 && !q.ng) q.recent.observe(int(q.d.size()), q.a);
            if (g_row_policy == 4) {
                // A deterministic second would be accepted iff it equals the
                // bonus draw after an accepted first. Leave q.a, q.d and RNG alone.
                if (q.ng) q.recent.observe(0, 0);
                else if (q.shadow >= 0 && q.a == 1)
                    q.recent.observe(2, 1 + (q.shadow == q.g[1]));
                else q.recent.observe(int(q.d.size()), q.a);
                q.shadow = -1;
            }
            if (g_row_policy == 5) {
                if (g_row_ewma) q.observe_ewma();
                else q.observe_first();
            }
            q.gs.steps++; q.gs.accepted += q.a; q.gs.first += q.a > 0; q.gs.drafted += (long)q.d.size();
            if (g_draft_stats && g_rank == 0 && run.size() > 8) {
                auto& b = q.gs.buckets[run.size() <= 16 ? 0 : run.size() <= 32 ? 1 : 2];
                ++b.steps; b.drafted += (long)q.d.size(); b.accepted += q.a; b.first += q.a > 0;
            }
            if (g_prof && r >= g_prof_rows) { g_acc += q.a; g_dr += (int)q.d.size(); g_tok += q.a + 1; g_nsq++; }
            if (q.ng) { q.ngr.update(q.a, (int)q.d.size()); q.gs.ng_steps++; q.gs.ng_drafted += (long)q.d.size(); q.gs.ng_accepted += q.a; }
            else q.rate.update(q.a, (int)q.d.size());
            q.ng = false;
            // several sequences share the step: an extra draft row costs every sequence time, so drafts
            // are bounded by a row budget for the whole step (QE_BATCH_ROWS)
            q.Kn = run.size() > 1 ? std::max(1, std::min(q.rate.best(q.K), g_batch_rows / (int)run.size() - 1)) : q.rate.best(q.K);
            int n0 = (int)q.out.size();
            for (int i = 0; i <= q.a && (long)q.out.size() < q.max_new; i++) { q.out.push_back(q.g[i]); if (ended(q.g[i])) break; }
            if (measure32) emitted32 += (int)q.out.size() - n0;
            auto e0 = now();
            emit(q, q.out.data() + n0, (int)q.out.size() - n0);
            auto e1 = now();
            commit_slot(state, q.slot, q.a, q.n, st);
            g_emit_ms += ms(e0, e1); g_commit_ms += ms(e1, now());
            q.x = q.g[q.a];
        }
        if (g_draw_stats && marginal_rows()) {
            static long draw_steps = 0;
            ++draw_steps;
            for (auto& q : run) draw_account(q.dw, q.g, q.a, int(q.d.size()), int(run.size()), q.slot, draw_steps);
            draw_report(draw_steps);
        }
        if (track_rows) {
            const double elapsed = ms(draft_start, now()) - trace.probe;
            const bool few = few_step(int(run.size()));
            double measured = 0, predicted = few ? g_few.time(int(run.size()), r) : row_time(r, int(run.size()));
            // The first use of a row count can include CUDA graph capture.
            static bool seen_alt[ALT_VARIANTS][PAD_SLOTS][DMAX_CAP + 1] = {}; static int seen_epoch = 0;
            if (seen_epoch != g_hot_epoch) { std::fill_n(&seen_alt[0][0][0], sizeof seen_alt, false); seen_epoch = g_hot_epoch; }
            bool* seen = seen_alt[g_alt][pad_slot()];  // each variant and each QE_ROW_PAD value has its own graphs
            const bool learn = adm.empty() && !trace.ghost && (g_row_policy == 7 || !g_use_graphs || seen[r]) && !g_step_extra &&
                               (!g_swap || trace.captures == g_captures);  // three rows in a stream: another graph of the same size
            seen[r] = true;
            // Count even a launched pass whose realized confidences lost.
            for (int j = 2; j < MAXT && trace.rows[j]; ++j) {
                predicted += few && j <= RowFew::DEEP ? g_few.fee[run.size()][j] : pass_cost(int(run.size()), j);
                measured += trace.ms[j];
                if (g_row_policy == 9) {
                    // Target graph capture happens later. Check the MTP
                    // graph actually used by this pass, independent of r.
                    if (adm.empty() && !trace.ghost && trace.swapped < 0 && !trace.captured[j] && !draft_extra()) {
                        if (few) { g_few.learn_pass(int(run.size()), j, trace.ms[j]); continue; }
                        double& cost = pass_ewma[pad_slot()][(run.size()-1)/16][j];
                        cost = cost > 0 ? cost + (trace.ms[j] - cost)/16 : trace.ms[j];
                    }
                } else if (learn) pass_ms[j] += (trace.ms[j] - pass_ms[j])/16;
            }
            // Learn clean, aligned base costs only. Don't learn extra passes
            // twice or use the updated estimate for this step's error.
            if (row_online && learn && !few && r%16 == 0)
                row_ms()[r] += (elapsed - measured - row_ms()[r])/16;
            if (few && row_online && adm.empty() && !trace.ghost && !g_step_extra && before_captures == g_captures) {
                int got = int(run.size()); for (auto& q : run) got += q.a;
                g_few.learn(int(run.size()), r, elapsed - measured, elapsed, got);
            }
            if (g_row_exact || g_row_scale) {
                RowCost& c = g_cost[pad_slot()];
                c.visited(r);
                if (row_online && learn) c.learn(row_ms(), r, int(run.size()), elapsed - measured, g_row_exact, g_row_scale);
                row_cost_report(r);
            }
            if (g_row_rate && learn) {
                int a = 0; for (auto& q : run) a += q.a;
                row_rate(int(run.size()), r, int(run.size()) + a, elapsed);
            }
            if (g_row_trace) row_trace(run, r, elapsed, trace, adm.size());
            if (trace.swapped >= 0) SwapStep::account(run, trace.swapped, trace.ms[2], elapsed);
            int added = 0, accepted = 0, extra = 0, text_drafts = 0, text_right = 0;
            double expected = 0, gain = 0;
            for (auto& q : run) {
                auto& h = q.row;
                const int drafts = int(q.d.size());
                double said[MAXT];
                const bool text = q.rep.on;
                if (text) {  // the head is judged on its own drafts
                    const auto& c = q.from < 0 ? q.rep.gain : q.rep.tail[q.from];
                    std::copy_n(c.begin(), drafts, said);
                    if (q.from >= 0) { text_drafts += drafts - q.from; text_right += std::max(0, q.a - q.from); }
                    const auto [verdicts, right] = q.rep.observe(q.g, q.a, drafts, q.from);
                    h.observe(verdicts, right); q.few.observe(g_few.trust, verdicts, right, q.from < 0);
                }
                else if (trace.swapped < 0) h.observe(drafts, q.a); else h.observe(1, SwapStep::first_right(q));
                const double* gains = text ? said : few ? q.few.gain : h.gain;
                if (few && !text) q.few.observe(g_few.trust, drafts, q.a);
                added += drafts - h.base;
                accepted += q.a;
                extra += std::max(0, q.a - h.base);
                for (int j = 0; j < drafts; ++j) {
                    expected += gains[j];
                    if (j >= h.base) gain += gains[j];
                }
            }
            g_text_run.drafts += text_drafts; g_text_run.right += text_right;
            if (g_sat_stats) {
                char alt[96] = "", text[48] = "";
                if (few && g_row_repeat) snprintf(text, sizeof text, " text=%d/%d", text_right, text_drafts);
                if (g_alt_every) {  // which variant, how far from the last switch, what else this step paid, and its time on the GPU alone
                    float gpu = 0;
                    CK(cudaEventSynchronize(sev[2])); CK(cudaEventElapsedTime(&gpu, sev[0], sev[2]));
                    snprintf(alt, sizeof alt, " var=%d since=%ld cap=%d adm=%zu gpu_ms=%.3f", g_alt, g_alt_since, int(g_captures != g_alt_captures), adm.size(), gpu);
                }
                fprintf(stderr, "SATROW%d B=%zu rows=%d added=%d expected=%.3f accepted=%d "
                        "extra_gain=%.3f extra_accepted=%d pass_ms=%.3f pred_ms=%.3f ms=%.3f error_ms=%+.3f%s%s%s\n",
                        g_row_policy, run.size(), r, added, expected, accepted, gain, extra, measured,
                        predicted, elapsed, elapsed-predicted, text, alt, g_step_extra ? " extra=1" : "");
            }
        }
        if (detail && g_sat_rows && adm.empty()) {
            float fw, sel;
            CK(cudaEventSynchronize(sev[2]));
            CK(cudaEventElapsedTime(&fw, sev[0], sev[1]));
            CK(cudaEventElapsedTime(&sel, sev[1], sev[2]));
            for (int j = 1; j < MAXT && trace.rows[j]; ++j) {
                int d = 0, reached = 0, a = 0;
                for (auto& q : run) if (int(q.d.size()) >= j) {
                    ++d; reached += q.a >= j-1; a += q.a >= j;
                }
                fprintf(stderr, "SATLEVEL B=%zu T=%d fw_ms=%.3f sel_ms=%.3f j=%d mtp_rows=%d "
                        "draft_ms=%.3f drafted=%d reached=%d accepted=%d\n",
                        run.size(), r, fw, sel, j, trace.rows[j], trace.ms[j], d, reached, a);
            }
        }
        if (measure32) {
            static long steps = 0, rows = 0, tokens = 0, d1 = 0, a1 = 0, d2 = 0, reached = 0, a2 = 0;
            static double draft_ms = 0, total_ms = 0;
            total_ms += ms(draft_start, now());
            draft_ms += ms(draft_start, ph0);
            rows += r; tokens += emitted32;
            for (const auto& q : run) {
                d1 += !q.d.empty(); a1 += q.a >= 1;
                d2 += q.d.size() == 2; reached += q.d.size() == 2 && q.a >= 1;
                a2 += q.a == 2;
            }
            if (++steps % g_sat_stats == 0)
                fprintf(stderr, "SAT32 n=%ld rows=%.2f draft_ms=%.3f total_ms=%.3f tok/s=%.2f "
                        "d1=%ld a1=%ld d2=%ld reached=%ld a2=%ld\n",
                        steps, double(rows)/steps, draft_ms/steps, total_ms/steps,
                        1000.0*tokens/total_ms, d1, a1, d2, reached, a2);
        }
        const size_t before_finish = run.size();
        for (size_t i = 0; i < run.size();) {
            Seq& q = run[i];
            const int P2 = (int)state.tokens[q.slot].size();
            if (ended(q.out.back())) { q.why = "stop"; finish(i); }
            else if ((long)q.out.size() >= q.max_new) { q.why = "length"; finish(i); }
            else if (P2 + q.K + 1 > MAXLEN) { q.why = "length"; finish(i); }
            else i++;
        }
        if (late_join) { if (at_end) series_decided(live_now); send_ahead(join_step && before_finish > run.size()); }
        auto ph2 = now();
        if (run.empty()) continue;
        if (sat) {
            if (!g_sat_mtp) for (auto& q : run) { q.d.clear(); q.qd.clear(); q.Kn = 1; }
            if (g_sat_stats) {
                static double tot = 0, tr[DMAX_CAP + 1] = {}, tsel = 0, tfw = 0, gfw = 0, gsel = 0; static long n = 0, rows = 0, nr[DMAX_CAP + 1] = {};
                const double dt = ms(ph0, now());
                tot += dt; rows += r; tsel += ms(ph1, ph1n); tfw += ms(ph0, ph1);
                { float a = 0, b = 0; CK(cudaEventSynchronize(sev[2])); CK(cudaEventElapsedTime(&a, sev[0], sev[1])); CK(cudaEventElapsedTime(&b, sev[1], sev[2])); gfw += a; gsel += b; }
                if (adm.empty() && r <= DMAX && !g_step_extra) { tr[r] += dt; nr[r]++; }  // per row count, steps without admissions
                if (++n % g_sat_stats == 0) {
                    fprintf(stderr, "rank %d saturated steps: %ld, %.2f rows/step, %.3f ms/step (forward enqueue %.3f, selection %.3f; GPU forward %.3f, GPU selection %.3f)\n", g_rank, n, (double)rows / n, tot / n, tfw / n, tsel / n, gfw / n, gsel / n);
                    std::string o; char bf[48];
                    for (int i = 1; i <= DMAX; i++) if (nr[i] >= 5) { snprintf(bf, sizeof bf, " %d:%.2f(%ld)", i, tr[i] / nr[i], nr[i]); o += bf; }
                    fprintf(stderr, "rank %d satcost rows:ms(steps)%s\n", g_rank, o.c_str());
                    if (g_prof >= 2) { pdump(); g_prof_ms.clear(); }  // QE_PROF=2: parts of the steps since the last print (graphs off, synchronised)
                }
            }
            if (!g_sat_mtp) continue;
        }
        if (g_sat_rows) {
            if (backup) CK(cudaMemcpyAsync(backup, s.S, (size_t)r * HH * 2, cudaMemcpyDeviceToDevice, st));
            continue;  // MTP consumes these rows after the next admission round
        }
        if (g_alloc && run.size() > 1) alloc_drafts(run);  // next step's drafts, from the sequences still running
        // ---- MTP over the accepted rows of every sequence (target states compacted into mhin)
        KTS_BEGIN();
        std::vector<SegIn> ms_; int mr = 0, mb = 0;
        for (auto& q : run) {
            CK(cudaMemcpyAsync(s.mhin + (size_t)mr * HH, s.S + (size_t)q.r0 * HH, (size_t)(q.a + 1) * HH * 2, cudaMemcpyDeviceToDevice, st));
            ms_.push_back({q.slot, q.g.data(), q.a + 1, q.P});
            q.mrow = mb++; mr += q.a + 1;  // MTP state of the sequence's last row: row b
        }
        auto ph2b = now();
        mtp_forward(m, state, s, s.mhin, ms_, st);
        if (g_prof) CK(cudaStreamSynchronize(st));
        auto ph2c = now();
        std::vector<const SampleParams*> dsp; std::vector<int> dpos; std::vector<QD> dq(run.size());
        for (auto& q : run) { dsp.push_back(&q.sp); dpos.push_back(q.P + q.a + 2); }
        // QE_PREFIX_GATE=1: a greedy K=4 chain stops once the product of the draft head's own argmax probabilities
        // drops under 0.4. QE_PREFIX_GATE=2 (expected-gain chain): one active sequence. The
        // chain runs up to QE_GATE_KMAX drafts (default SNAPS) while that product, taken at the request's
        // temperature, stays >= QE_GATE_CONT, and a draft whose product is under QE_GATE_KEEP is not verified.
        // Sampled requests keep the adaptive schedule unless QE_GATE_SAMPLED=1 puts them through mode 2 too.
        // With deterministic drafts the draft length does not change a seeded output (sampling.cuh), so
        // that option now changes only the speed; it is left off because it has not been measured.
        // (gate_mode, gate_cont, gate_keep, gate_kmax, gate_sampled: file scope, compared by the handshake)
        const bool solo_ok = g_adaptive && run.size() == 1;
        const bool greedy = run[0].sp.temperature == 0.f;
        const bool use_depth14 = depth_mode14 && solo_ok && g_world==2 && !greedy &&
            run[0].K==4 && !stochastic(dsp[0]) && !g_coupled && !g_qdraft && !gate_sampled;
        const bool gated = gate_mode == 1 && solo_ok && greedy && run[0].K == 4;
        const bool gated2 = gate_mode == 2 && solo_ok && run[0].K > 1 &&
                            (greedy || (gate_sampled && !stochastic(dsp[0])));
        const float gate_it = gated2 && run[0].sp.temperature > 0.f ? 1.f / std::max(0.05f, run[0].sp.temperature) : 1.f;
        float prefix = 1.f;
        std::vector<int> dt;
        bool bgate = g_alloc == 2 && run.size() > 1;
        for (auto* p : dsp) bgate = bgate && !stochastic(p);
        std::vector<float> bit, bcf;
        if (bgate) {
            for (auto& q : run) bit.push_back(q.sp.temperature > 0.f ? 1.f / std::max(0.05f, q.sp.temperature) : 1.f);
            bcf.resize(run.size());
            dt = confident_drafts(s, (int)run.size(), bit.data(), bcf.data(), st);
            for (size_t b = 0; b < run.size(); b++) {
                Seq& q = run[b];
                q.pre = bcf[b]; dq[b].n = 0;
                q.Kn = q.pre >= g_bg_cont ? std::max(1, std::min({q.K, SNAPS, MAXT - 1})) : 1;  // drafts the chain may reach
            }
        } else if (use_depth14) {
            bool more;
            dt.push_back(depth_pick14(s,*dsp[0],dpos[0],0,more,st));
            dq[0]=QD{};
            run[0].Kn=more?4:1;
        } else if (gated2) {
            dt.push_back(confident_draft(s, prefix, st, gate_it));
            dq[0].n = 0;
            run[0].Kn = prefix >= gate_cont ? gate_kmax : 1;
            g_gate_pred += prefix;
        } else if (gated) {
            dt.push_back(confident_draft(s, prefix, st));
            dq[0].n = 0;
            run[0].Kn = prefix >= 0.4f ? 4 : 1;
        } else {
            dt = draft_tokens(s, (int)run.size(), dsp.data(), dpos.data(), dq.data(), st);
        }
        KTS_END(9);
        auto ph3 = now();
        // ---- QE_NGRAM: prompt-lookup drafts in place of the MTP chain (one active sequence, deterministic drafts)
        std::vector<int> ngd;
        if (g_ngram && run.size() == 1 && !bgate && !stochastic(dsp[0]) && !g_coupled && dq[0].n == 0) {
            Seq& q = run[0];
            const int room = std::min({g_ng_k, g_sat_mtp ? g_draft_depth : SNAPS, MAXLEN - (int)state.tokens[q.slot].size() - 2, (int)(q.max_new - (long)q.out.size()) - 1});
            if (room >= 2 && ngram_lookup(state.tokens[q.slot], q.x, room, ngd) && (int)ngd.size() >= 2 && ngd[0] == dt[0]) {
                double e_ng, e_mtp;
                const int L = ng_best(q.ngr.acc / q.ngr.att, 2, (int)ngd.size(), g_ng_c0, g_ng_c1, e_ng);
                ng_best(q.rate.acc / q.rate.att, 1, std::max(1, std::min(SNAPS, MAXT - 1)), g_ng_c0, g_ng_c1 + g_ng_link, e_mtp);
                if (e_ng > e_mtp) { ngd.resize(L); q.ng = true; q.Kn = 1; }
            }
        }
        // After all allocation and gate overrides, before either chain loop.
        if (g_sat_mtp) for (auto& q : run) q.Kn = std::min(q.Kn, g_draft_depth);
        int Kmax = 0;
        for (size_t b = 0; b < run.size(); b++) { run[b].d = {dt[b]}; run[b].qd = {dq[b]}; Kmax = std::max(Kmax, run[b].Kn); }
        if (run[0].ng) { run[0].d = ngd; run[0].qd.assign(ngd.size(), QD{}); Kmax = 1; }
        if (bgate) {  // ---- gated chains: one MTP pass per level for the sequences still confident, within the row budget
            int rows = 2 * (int)run.size(), j = 1;
            const int maxrows = std::min(g_alloc_rows, DMAX);
            for (;; j++) {
                std::vector<Seq*> who;
                for (auto& q : run) if (q.Kn > j) who.push_back(&q);
                if ((int)who.size() > std::max(0, maxrows - rows)) {  // budget: the most confident chains go on
                    std::vector<Seq*> o = who;
                    std::stable_sort(o.begin(), o.end(), [](const Seq* x, const Seq* y) { return x->pre > y->pre; });
                    for (size_t i = (size_t)std::max(0, maxrows - rows); i < o.size(); i++) o[i]->Kn = j;
                    who.clear();
                    for (auto& q : run) if (q.Kn > j) who.push_back(&q);
                }
                if (who.empty()) break;
                std::vector<SegIn> cs; int c = 0;
                for (auto* w : who) {
                    CK(cudaMemcpyAsync(s.mhin + (size_t)c * HH, s.S + (size_t)w->mrow * HH, HH * 2, cudaMemcpyDeviceToDevice, st));
                    cs.push_back({w->slot, &w->d.back(), 1, w->P + w->a + 1 + j - 1});
                    w->mrow = c; c++;
                }
                mtp_forward(m, state, s, s.mhin, cs, st);
                bit.clear(); bcf.assign(c, 0.f);
                for (auto* w : who) bit.push_back(w->sp.temperature > 0.f ? 1.f / std::max(0.05f, w->sp.temperature) : 1.f);
                std::vector<int> nt = confident_drafts(s, c, bit.data(), bcf.data(), st);
                for (int b = 0; b < c; b++) {
                    Seq* w = who[b];
                    w->pre *= bcf[b];
                    if (w->pre < g_bg_keep) { w->Kn = j; continue; }  // not worth a verification row
                    w->d.push_back(nt[b]); w->qd.push_back(QD{}); rows++;
                    if (w->pre < g_bg_cont) w->Kn = j + 1;
                }
            }
            Kmax = j;  // j - 1 chain levels ran
        }
        // ---- rest of the draft chains, one row per sequence that still needs drafts
        for (int j = 1; j < Kmax && !bgate; j++) {
            KTS_BEGIN();
            std::vector<SegIn> cs; std::vector<Seq*> who; int c = 0;
            for (auto& q : run) {
                if (q.Kn <= j) continue;
                CK(cudaMemcpyAsync(s.mhin + (size_t)c * HH, s.S + (size_t)q.mrow * HH, HH * 2, cudaMemcpyDeviceToDevice, st));
                cs.push_back({q.slot, &q.d.back(), 1, q.P + q.a + 1 + j - 1});
                who.push_back(&q); q.mrow = c; c++;
            }
            mtp_forward(m, state, s, s.mhin, cs, st);
            std::vector<const SampleParams*> csp; std::vector<int> cpos; std::vector<QD> cq(c);
            for (auto* w : who) { csp.push_back(&w->sp); cpos.push_back(w->P + w->a + 2 + j); }
            std::vector<int> nt;
            if (use_depth14) {
                bool more;
                int t=depth_pick14(s,*csp[0],cpos[0],j,more,st);
                KTS_END(10);
                who[0]->d.push_back(t); who[0]->qd.push_back(QD{});
                if(!more)break;
                continue;
            }
            if (gated2) {
                float score;
                int t = confident_draft(s, score, st, gate_it);
                KTS_END(10);
                prefix *= score;
                if (prefix < gate_keep) break;  // not worth a verification row
                who[0]->d.push_back(t); who[0]->qd.push_back(QD{});
                g_gate_pred += prefix;
                if (prefix < gate_cont) break;
                continue;
            }
            if (gated && j + 1 < Kmax) {
                float score;
                nt.push_back(confident_draft(s, score, st));
                cq[0].n = 0;
                prefix *= score;
                if (prefix < 0.4f) Kmax = j + 1;
            } else {
                nt = draft_tokens(s, c, csp.data(), cpos.data(), cq.data(), st);
            }
            for (int b = 0; b < c; b++) { who[b]->d.push_back(nt[b]); who[b]->qd.push_back(cq[b]); }
        }
        if (g_rowstat && g_rank == 0) {  // measured cost of shared steps by row count (QE_STEP_COST / QE_CHAIN_COST calibration)
            static double tr[DMAX_CAP + 1] = {}, tch = 0; static long nr_[DMAX_CAP + 1] = {}, nch = 0, nst = 0; static bool seen[DMAX_CAP + 1] = {};
            static auto pend = now(); static bool have = false;
            auto ph4 = now();
            if (r <= DMAX && !seen[r]) seen[r] = true;  // first step of a row count: its graph is being captured
            else if (have && adm.empty() && r <= DMAX) {  // step-to-step time without the draft chains; a step after an admission is skipped
                tr[r] += ms(pend, ph3); nr_[r]++;
                if (Kmax > 1) { tch += ms(ph3, ph4); nch += Kmax - 1; }
                if (++nst % g_rowstat == 0) {
                    std::string o = "rowstat QE_STEP_COST="; char b[64]; bool first = true;
                    for (int i = 1; i <= DMAX; i++) if (nr_[i] >= 20) { snprintf(b, sizeof b, "%s%d:%.2f", first ? "" : ",", i, tr[i] / nr_[i]); o += b; first = false; }
                    o += " steps";
                    for (int i = 1; i <= DMAX; i++) if (nr_[i]) { snprintf(b, sizeof b, " %d:%ld", i, nr_[i]); o += b; }
                    fprintf(stderr, "%s QE_CHAIN_COST=%.2f (%ld levels)\n", o.c_str(), nch ? tch / nch : 0.0, nch);
                }
            }
            pend = ph4; have = run.size() > 1;
        }
        if (g_step_stats) {  // QE_STEP_STATS=N: wall time of the decode steps (target step, selection, commit, draft chain) and of
            // their selection part (logits made exact, argmax or sampling), by head mode and kind of the first sequence
            static double tot[2][2], sel[2][2]; static long ns[2][2], nt[2][2], nr[2][2], all = 0;
            const int a = lazy_rows(r) ? 1 : 0, b = run[0].sp.temperature > 0.f ? 1 : 0;
            tot[a][b] += ms(ph0, now()); sel[a][b] += ms(ph1, ph1n); ns[a][b]++; nr[a][b] += r; for (auto& q : run) nt[a][b] += q.a + 1;
            if (++all % g_step_stats == 0)
                for (int i = 0; i < 4; i++) if (ns[i / 2][i % 2])
                    fprintf(stderr, "rank %d steps %s %s: %ld steps, %.4f ms/step (selection %.4f), %.3f rows/step, %.3f tokens/step\n", g_rank, i / 2 ? "lazy" : "full",
                            i % 2 ? "sampled" : "greedy", ns[i / 2][i % 2], tot[i / 2][i % 2] / ns[i / 2][i % 2], sel[i / 2][i % 2] / ns[i / 2][i % 2],
                            (double)nr[i / 2][i % 2] / ns[i / 2][i % 2], (double)nt[i / 2][i % 2] / ns[i / 2][i % 2]);
            if (all % g_step_stats == 0) moe_stats_print();
        }
        KTS_MARK();
        if (g_prof) {  // where a shared step's time goes (host enqueue + GPU, as seen from the host)
            static double a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, b1 = 0, b2 = 0, b3 = 0; static long ns = 0, nr = 0;
            static auto prev_end = now(); static bool have_prev = false;
            auto ph4 = now();
            if (r >= g_prof_rows && have_prev) {  // full steps only (QE_PROF_ROWS, default 8)
                a0 += ms(prev_end, ph0); a1 += ms(ph0, ph1); a2 += ms(ph1, ph2); a3 += ms(ph2, ph3); a4 += ms(ph3, ph4); b1 += ms(ph2b, ph2c); b2 += ms(ph2c, ph3); b3 += ms(ph1, ph1n); ns++; nr += r;
                if (ns % 100 == 0) {
                    float ss[4]; CK(cudaMemcpyFromSymbol(ss, g_sstat, sizeof ss));
                    if (g_gate_pred > 0) fprintf(stderr, "rank %d gate: predicted accepted drafts %.0f (all steps), drafts per step %.2f\n", g_rank, g_gate_pred, (double)g_dr / std::max(1L, g_nsq));
                    fprintf(stderr, "rank %d acceptance %.3f, %.2f tokens per sequence-step; sampled rows %.0f: mean p(draft) %.3f, mean p(top-1) %.3f, draft = top-1 %.3f\n",
                            g_rank, (double)g_acc / std::max(1L, g_dr), (double)g_tok / std::max(1L, g_nsq), ss[2], ss[0] / std::max(1.f, ss[2]), ss[1] / std::max(1.f, ss[2]), ss[3] / std::max(1.f, ss[2]));
                }
                fprintf(stderr, "rank %d full steps: %ld, %.1f rows/step: between %.2f, forward %.2f, select+commit %.2f (next_tokens %.2f, emit %.2f, commit %.2f), mtp %.2f (gpu %.2f, argmax %.2f), chain %.2f ms/step\n",
                            g_rank, ns, (double)nr / ns, a0 / ns, a1 / ns, a2 / ns, b3 / ns, g_emit_ms / ns, g_commit_ms / ns, a3 / ns, b1 / ns, b2 / ns, a4 / ns);
            }
            prev_end = ph4; have_prev = true;
        }
    }
    intake_line(g_rank, soon);
    if constexpr (Keep) {
        slot_keep::report();
        if (slot_keep::check && slot_keep::checked != slot_keep::resumed + slot_keep::half_checked) slot_keep::fatal("unchecked resume");
        slot_keep::clear();
    }
    g_wd_stop = true;  // orderly end: the watchdog must not take the closing control connection for a lost peer
    if (ctrl >= 0) close(ctrl);
    return 0;
}

template<bool Trace>
static int serve(const Model& m, Scratch& s, cudaStream_t st) {
    if (g_slot_keep) {
        slot_keep::validate();
        return serve_batched<Trace, true>(m, s, st);
    }
    if (NSLOT > 1 || g_sat_rows) return serve_batched<Trace>(m, s, st);
    State state = make_state();
    warm_up(m, state, s, st); if (g_v15_check && check15::run(m, v15_layers, st)) { fprintf(stderr, "FATAL: V15_CHECK failed\n"); fflush(stderr); _exit(3); }
    if constexpr (Trace) pass_trace::log = new pass_trace::Log;
    int ctrl = g_ctrl;
    LineReader in{g_rank == 0 ? 0 : ctrl};
    standby::serving(); if (g_rank == 0) { printf("READY %d\n", MAXLEN); fflush(stdout); }
    fprintf(stderr, "rank %d: serving (context %d tokens)\n", g_rank, MAXLEN);
    std::vector<std::string> pending;  // GEN lines received while a generation was running
    std::string line;
    for (;;) {
        if (!pending.empty()) { line = pending.front(); pending.erase(pending.begin()); }
        else if (!in.next(line, -1)) break;  // EOF: shut down (rank 0's stdin closed, or rank 0 gone)
        std::istringstream is(line); std::string cmd; is >> cmd;
        if (cmd == "PING") { if (g_rank == 0) { printf("PONG\n"); fflush(stdout); } continue; }
        if (cmd == "CANCEL") continue;  // not running: nothing to cancel
        if (cmd != "GEN") { if (g_rank == 0) { printf("ERR - unknown command\n"); fflush(stdout); } continue; }
        std::string id; long max_new = 0, K = 0, n = 0;
        SampleParams sp{0.f, 0, 1.f, 0};
        is >> id >> max_new >> K >> sp.temperature >> sp.top_k >> sp.top_p >> sp.seed >> n;
        std::vector<int> prompt; prompt.reserve(n);
        for (long i = 0; i < n; i++) { long t; if (!(is >> t)) break; prompt.push_back((int)t); }
        std::string err;
        if (n < 1 || (long)prompt.size() != n) err = "bad prompt";
        else if (K < 1 || K + 1 > MAXT) err = "K must be 1.." + std::to_string(MAXT - 1);
        else if (max_new < 1) err = "max_new must be >= 1";
        else if (!(sp.temperature >= 0.f) || !(sp.top_p > 0.f && sp.top_p <= 1.f)) err = "bad sampling parameters";
        else if (n + max_new + MAXT > MAXLEN) err = "context " + std::to_string(n) + " + " + std::to_string(max_new) + " exceeds " + std::to_string(MAXLEN);
        else for (int t : prompt) if (t < 0 || t >= VOCAB) { err = "token id out of range"; break; }
        if (!err.empty()) { if (g_rank == 0) { printf("ERR %s %s\n", id.c_str(), err.c_str()); fflush(stdout); } continue; }
        if constexpr (Trace) {
            if (!g_rank) {
                pass_trace::log->queued = pending.size();
                line += " " + std::to_string(pending.size());
            } else if (!(is >> pass_trace::log->queued)) pass_trace::log->queued = 0;
        }
        if (g_rank == 0 && ctrl >= 0) write_all(ctrl, line + "\n");  // the other rank validates the same way
        bool cancel = false;
        auto emit = [&](const int* t, int k) {
            if (g_rank != 0 || k <= 0) return;
            std::string o = "TOK " + id;
            for (int i = 0; i < k; i++) o += " " + std::to_string(t[i]);
            o += "\n"; write_all(1, o);
        };
        auto stop = [&]() {
            if (g_rank != 0) return false;
            std::string l;
            for (int n = 0; n < 1024 && in.next(l, 0); ++n) {
                std::istringstream ls(l); std::string c, cid; ls >> c >> cid;
                if (c == "CANCEL" && cid == id) cancel = true;
                else if (c == "PING") { printf("PONG\n"); fflush(stdout); }
                else if (c == "GEN") { if (cid == id || std::any_of(pending.begin(), pending.end(), [&](const std::string& p) { return !p.compare(0, cid.size() + 5, "GEN " + cid + " "); })) printf("ERR - request %s refused: this id is in use until its answer ends\n", cid.c_str()), fflush(stdout); else pending.push_back(l); }
            }
            return cancel || in.eof;
        };
        GenStats gs; std::string why;
        std::vector<int> out = generate_spec<Trace>(m, state, s, prompt, (int)max_new, (int)K, st, gs, emit, stop, &why, sp);
        if (g_rank == 0) {
            printf("END %s %s %zu %ld %.1f %.1f 0\n", id.c_str(), why.c_str(), out.size(), n, gs.prefill_ms, gs.decode_ms);
            fflush(stdout);
            draft_stats(id, gs, out.size(), sp.temperature);
        }
        if (in.eof && g_rank == 0) break;
    }
    g_wd_stop = true;  // orderly end: the watchdog must not take the closing control connection for a lost peer
    if (ctrl >= 0) close(ctrl);
    return 0;
}

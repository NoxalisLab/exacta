// ---------------------------------------------------------------------------------------------
// Options changed in a running server. BENCH ONLY, off by default.
//
// Comparing two values of an option with two servers costs a full start per arm (about three minutes) and
// compares two processes: other page placement, other clocks. With QE_HOT_OPTIONS=FILE (same text on both ranks)
// rank 0 reads FILE while the engine is idle, and only then. FILE holds one line, written elsewhere and renamed:
//     SEQ QE_NAME=VALUE QE_NAME=VALUE ... END
// SEQ grows at every request. Options that are not named return to their start-up value, so a line describes the
// whole configuration ("7 END" is the start-up configuration). Nothing is reachable from the HTTP front or from
// the engine's standard input. Rank 0 checks the request, sends it on the control connection instead of a STEP
// line, and both ranks apply it before the same step number, with no sequence running, filling or queued.
// Every change, even one that sets the same values, puts back what a run leaves behind:
//   - captured graphs (they hold the kernels chosen at capture),
//   - exact prompt cache, prefix cache and staged boundary state,
//   - what the row policy learned (row, pass and calibration costs) and which row counts were already timed,
//   - the order of the free slots.
// Both ranks then compare a digest of (request, step, all values) and stop if it differs.
//
// Alternation step by step, in the same load:
//     SEQ QE_NAME=VALUE ... ALT=N ALT:QE_X=V [ALT:QE_Y=W] END
// runs N decode steps per combination, there and back (0 1 1 0, or 0 1 2 3 3 2 1 0 with two levers), so that a slow
// drift weighs the same on all of them. Two servers differ by about 3 %, neighbouring steps by a few tenths of a
// millisecond. Allowed only for an option that changes the launch of decode kernels and none of the bits they
// write (decode = true below), because a sequence goes through all variants. The variant depends on the number of
// decode steps since the change, equal on both ranks and part of their schedule checksum. Each variant has its own
// graphs and its own "row count already timed" flags; the learned row costs are shared, so that every variant is
// offered the same widths. Exception: QE_ROW_PAD, whose values keep their own step and pass costs, because a padded step of
// 48 rows costs what 64 rows cost. Compare its variants on tokens per ms, not on ms. Prompts always run variant 0. ALT:QE_X=(the value already in force) is the A/A test.
// Only options read at launch or capture time are listed. An option that sizes a buffer, lays out weights or sets
// up a connection is fixed at start: it must never be added here. To add one: drop its const, add one line.
// ---------------------------------------------------------------------------------------------
#pragma once
#include <set>

// Why QE_MOE_PLAN (moe_plan.hpp) could not run its launches with the other options of this start. Null: it can.
static const char* moe_plan_blocker() {
    if (g_world != 2) return "needs two ranks";
    if (!g_moe_whole || !g_rx_compact || !g_fuse_moe || !g_balance) return "needs QE_MOE_WHOLE, QE_RX_COMPACT, QE_FUSE_MOE and QE_BALANCE on (their default)";
    if (g_simt_moe != 1 || g_moe_fold) return "replaces the launches of QE_SIMT_MOE=1 without QE_MOE_FOLD (the default)";
    if (g_moe_ilv > 1) return "QE_MOE_ILV=2 and 3 are modes of the launches it replaces: use QE_MOE_PLAN_CHECK=1";
    if (g_down_split != 1) return "its down launch has no QE_DOWN_SPLIT";
    if (getenv("QE_FUSE_AB")) return "QE_FUSE_AB switches QE_FUSE_MOE, which it needs, between requests";
    return nullptr;
}
// The rows of the compact path (moe_rows, engine.cu), all fixed at start.
static moeplan::Reach moe_plan_reach() {
    return {std::min(g_whole_max, g_parity_rows - 1), {{g_whole_gap_lo, g_whole_gap_hi}, {g_fuse_gap_lo, g_fuse_gap_hi}}};
}

// Validate a whole request, including options reset to their startup values.
static const char* block_refused(int store, int all, int epi, int fold, int act, int heavy) {
    if (x12::heavy_fault && heavy != 2) return "QE_PF_HEAVY_FAULT needs QE_PF_HEAVY=2";
    if (heavy && epi != 1) return "QE_PF_HEAVY needs QE_PF_EPI=1";
    if (heavy && store == 2) return "QE_PF_HEAVY supports QE_PF_STORE=0 or 1 only";
    if (x12::store_fault && store != 2) return "QE_PF_STORE_FAULT needs QE_PF_STORE=2";
    if (x12::fold_fault && all != 2) return "QE_PF_FOLD_ALL_FAULT needs QE_PF_FOLD_ALL=2";
    if (store && epi != 1) return "QE_PF_STORE needs QE_PF_EPI=1";
    if (store && (!g_gemm_f2b || x12::g_dense_epi < 1 || g_dense_bf16))
        return "QE_PF_STORE needs QE_GEMM_F2B=1, QE_DENSE_EPI on and QE_DENSE_BF16=0";
    if (all) {
        if (epi != 1 || fold != 1 || x12::g_pf_res || act)
            return "QE_PF_FOLD_ALL needs QE_PF_EPI=1 QE_PF_FOLD=1 QE_PF_RES=0 QE_PF_ACTFUSE=0";
        if (x12::g_fast_grid < 1 || x12::g_fast_rows > x12::max_rows)
            return "QE_PF_FOLD_ALL needs QE_MOE_FAST_GRID>0 and QE_MOE_FAST_ROWS<=32768";
        if (!x12::g_t128 || x12::g_fast < 2 || x12::g_fast_bm != 64 || x12::g_fast_kt != 128)
            return "QE_PF_FOLD_ALL needs QE_MOE_T128=1 QE_MOE_FAST>=2 QE_MOE_FAST_BM=64 QE_MOE_FAST_KT=128";
        if (g_world == 2 && (!g_prompt_xown || g_prompt_own))
            return "QE_PF_FOLD_ALL needs QE_PROMPT_XOWN on and QE_PROMPT_OWN=0 on two ranks";
    }
    if (store && !x12::packet_ready()) return "QE_PF_STORE needs <=128 registers, no local memory and two blocks per SM";
    return nullptr;
}

static void block_config() {
    auto why = [] { return block_refused(x12::g_pf_store, x12::g_pf_fold_all, x12::g_pf_epi, x12::g_pf_fold, g_pf_actfuse, x12::g_pf_heavy); };
    if (x12::g_pf_heavy && why() && defaults::given_up(g_rank, "QE_PF_HEAVY", why())) x12::g_pf_heavy = 0;
    if (x12::g_pf_fold_all && why() && defaults::given_up(g_rank, "QE_PF_FOLD_ALL", why())) x12::g_pf_fold_all = 0;
    if (const char* why = block_refused(x12::g_pf_store, x12::g_pf_fold_all, x12::g_pf_epi,
                                        x12::g_pf_fold, g_pf_actfuse, x12::g_pf_heavy)) {
        fprintf(stderr, "rank %d refused: %s\n", g_rank, why);
        exit(2);
    }
    x12::block_ready();
}

struct HotOpt {
    const char* name; int lo, hi;
    int (*get)(); void (*set)(int);
    bool decode;   // changes decode launches only, same bits: may alternate from step to step
    bool started;  // may be switched on again only if it was on at start (its data or its checks exist only then)
    int base = 0;
};
#define HOT_(N, V, LO, HI, S) {N, LO, HI, [] { return int(V); }, [](int v) { V = decltype(V)(v); }, false, S}
#define DEC_(N, V, LO, HI, S) {N, LO, HI, [] { return int(V); }, [](int v) { V = decltype(V)(v); }, true, S}
static std::vector<HotOpt> g_hot_opts = {
    // decode kernels, chosen at capture
    DEC_("QE_MOE_ILV", g_moe_ilv, 0, 1, false),
    DEC_("QE_MTP_HEAD1", g_mtp_head1, 0, 1, false),
    DEC_("QE_WIDE_FIX", g_wide_fix, 0, 1, false),
    DEC_("QE_ONCE64", g_once64, 0, 1, false),
    DEC_("QE_ONCE_CHUNK", g_once_chunk, 0, 1, false),
    DEC_("QE_ONCE_WIDE", g_once_wide, 0, 1, false),
    DEC_("QE_HC_ONCE", g_hc_once, 0, 1, false),
    DEC_("QE_GEMV_TILE", g_gemv_tile, 0, 1, false),
    DEC_("QE_R48", g_r48, 0, 1, false),
    DEC_("QE_TP_EARLY", g_tp_early, 0, 1, false),
    DEC_("QE_FUSE_MOE", g_fuse_moe, 0, 3, false),
    DEC_("QE_ROUTER_SPLIT", g_router_split, 0, 1, false),
    DEC_("QE_MOE_PLAN", g_moe_plan, 0, 3, false),  // the check is fixed at start
    DEC_("QE_WAVES", g_waves, 0, WAVE_MAX, false),  // its shape (1 to 3) may alternate; 4 and 8 may not, prompts run variant 0
    DEC_("QE_HC_DECODE", g_hc_decode, 0, 1, true),
    DEC_("QE_HC_DECODE_MIN", g_hc_decode_min, 1, DMAX_CAP, false),
    DEC_("QE_HC_PARTS", g_hc_parts, 0, 1, false),  // its table and its check are fixed at start
    DEC_("QE_ROW_PAD", g_row_pad, 0, 32, false),  // 0, 16 or 32. Learned step and pass costs are kept per value
    DEC_("QE_GDN_DEFER", g_gdn_defer, 0, 4, true),  // 0, 2, 3 or 4: either kernel replays the records the other one left
    HOT_("QE_MTP_HOT", g_mtp_hot_on, 0, 1, true),  // changes which drafts are proposed: may not alternate
    DEC_("QE_LAZY_WIDE", g_lw, 0, 2, true),  // same bits, drafts included: may alternate
    // transport only: the choice travels with each exchange (rails.cuh)
    DEC_("QE_RDMA_RAILS", g_rails, 1, 2, false),
    DEC_("QE_RDMA_RAILS_MIN", g_rails_min, 16, 2560, false),
    // selection after a step, launched directly
    DEC_("QE_SEL_FILTER", g_sel_filter, 0, 1, false),
    DEC_("QE_SEL_TWICE", g_sel_twice, 0, 1, false),
    HOT_("QE_HEAD_COUNT", g_head_count, 0, 1 << 20, true),  // adds work to some steps: nothing to alternate
    // prompt kernels, launched directly
    HOT_("QE_CS_PRIO", g_cs_prio, 0, 1, false),
    HOT_("QE_PF_REC_FILL", g_pf_rec_fill, 0, 1, false),
    HOT_("QE_PF_ACTFUSE", g_pf_actfuse, 0, 1, false),
    HOT_("QE_PF_RFUSE", g_pf_rfuse, 0, 1, false),
    HOT_("QE_PF_SUM_FIRST", sf::mode, 0, 1, false),
    HOT_("QE_PF_STRIPES", retile::stripes.mode, 0, 1, false),
    HOT_("QE_PF_TALL", retile::tall.mode, 0, 1, false),
    HOT_("QE_PF_QOUT", retile::wide.mode, 0, 1, false),
    HOT_("QE_PF_TOPK2", topk2::trial.mode, 0, 1, false),
    HOT_("QE_PLE_TILES", ple::tiles.mode, 0, 1, false),
    HOT_("QE_PLE_TIME", ple::timing, 0, 1, false),
    HOT_("QE_PLE_HALF", ple::halves.mode, 0, 1, false),
    HOT_("QE_MTP_HALF", mtp_half::trial.mode, 0, 1, false),
    HOT_("QE_MTP_TIME", mtp_half::timing, 0, 1, false),
    HOT_("QE_PF_GDN2", g_pf_gdn2, 0, 1, false),
    HOT_("QE_PF_SEGS", pf_segs, 0, 1, false),
    HOT_("QE_MTP_KV", g_mtp_kv, 0, 1, false),  // its rows are copied at start with QE_HOT_OPTIONS
    HOT_("QE_PF_FOLD", x12::g_pf_fold, 0, 1, false),
    HOT_("QE_PF_EPI", x12::g_pf_epi, 0, 1, false),
    HOT_("QE_XOWN_BALANCE", xb::mode, 0, 1, false),
    HOT_("QE_PF_HEAVY", x12::g_pf_heavy, 0, 1, false),
    HOT_("QE_PF_STORE", x12::g_pf_store, 0, 2, false),
    HOT_("QE_PF_FOLD_ALL", x12::g_pf_fold_all, 0, 2, false),
    HOT_("QE_PF_ATTN3", pf_attn3, 0, 1, false),
    HOT_("QE_PF_QK16", pf_qk16, 0, 1, false),
    HOT_("QE_PF_ATT_AHEAD", pf_ahead, 0, 1, false),
    HOT_("QE_PF_ATT_PART", pf_part, 1, 3, false),
    HOT_("QE_PF_ATT_ROWS", pf_att_rows, 64, 1024, false),
    HOT_("QE_PF_HC2", pf_hc2, 0, 1, false),
    HOT_("QE_PF_HC_TAIL", g_pf_hc_tail, 0, 2, false),
    HOT_("QE_PF_COMM2", pf_comm2, 0, 1, false),
    HOT_("QE_PF_U_PIPE", g_pf_u_pipe, 0, 1, false),
    HOT_("QE_PF_LATE_WAIT", pf_late, 0, 1, false),
    // host scheduling
    HOT_("QE_PACK_JOIN", g_pack_join, 0, 1, false),
    HOT_("QE_PACK_SHORT", g_pack_short, 0, 1, true),
    HOT_("QE_PACK_SHORT_ROWS", g_short_rows, 160, 512, false),
    HOT_("QE_RX_SPLIT", g_rx_split, 0, 1, false),
    HOT_("QE_COMMON_PASS", g_common_pass, 0, 1, false),
    HOT_("QE_PASS_JOIN_SHORT", g_pass_join_short, 0, 1, false),
    HOT_("QE_PASS_SHORT", g_pass_shorts, 0, 64, false),  // other words for the prompts of 1 to 64 tokens: the caches are dropped here, as for every change
    HOT_("QE_HOLD_MS", g_hold_ms, 0, 5000, false),
    HOT_("QE_JOIN_END", g_join_end, 0, 2, false),
    HOT_("QE_DECIDE_END", g_decide_end, 0, 2, false),
    HOT_("QE_SERIES_MAX", g_series_max, 0, 64, false),
    HOT_("QE_SERIES_AGE", g_series_age, 1, 1000, false),
    HOT_("QE_SERIES_STEP", g_series_step, 0, 64, false), HOT_("QE_SERIES_LIVE", g_series_live, 0, 1024, false), HOT_("QE_SERIES_SPLIT", g_series_split, 0, 1, false),
    HOT_("QE_HOLD_N", g_hold_n, 1, 64, false),
    HOT_("QE_PACK_TAILS", g_pack_tails, 0, 1, false),
    HOT_("QE_TTFT_SCHED", g_ttft_sched, 0, 1, false),
    HOT_("QE_PF_JOIN", g_pf_join, 0, 1, false),
    HOT_("QE_PROMPT_SKIP", g_skip_mid, 0, 1, false),
    HOT_("QE_SHARE_PROMPT", g_share, 0, 1, false),
    HOT_("QE_EARLY_TOKEN", g_early_tok, 0, 1, false),
    HOT_("QE_PREFIX_REPL", g_xc_repl, 0, 1, false),
    HOT_("QE_ROW_SEED", g_row_seed, 0, 1, false),
    HOT_("QE_DRAFT_SWAP", g_swap, 0, 1, false),  // changes which drafts are proposed: may not alternate
    // reading of the requests, rank 0 only: no kernel, no graph
    HOT_("QE_BURST_MS", g_burst_ms, 0, 50, false),
    HOT_("QE_BURST_QUIET_MS", g_quiet_ms, 0, 50, false),
    HOT_("QE_ANNOUNCE_MS", g_announce_ms, 0, 100, true),
    {"QE_PIPE_BYTES", 0, 1 << 20, [] { return g_pipe_bytes; }, [](int v) { pipe_apply(g_rank, v); }, false},
    HOT_("QE_ROW_EXACT", g_row_exact, 0, 1, false),
    HOT_("QE_ROW_SCALE", g_row_scale, 0, 1, false),
    HOT_("QE_ROW_FEW", g_row_few, 0, RowFew::N, false),  // changes which drafts are proposed: may not alternate
    HOT_("QE_ROW_REPEAT", g_row_repeat, 0, 1, false),  // the same; it acts only in the steps of QE_ROW_FEW
    HOT_("QE_DRAW_STATS", g_draw_stats, 0, 1 << 20, false),
    HOT_("QE_ROW_TRACE", g_row_trace, 0, 1 << 20, false),
};
#undef HOT_
#undef DEC_
// Host counters of work that really ran, printed per phase: the proof that a value was in use, not only set.
struct HotCount { const char* name; const unsigned long long* n; unsigned long long last = 0; };
static std::vector<HotCount> g_hot_counts = {
    {"pf_stripes", &retile::stripes.calls}, {"pf_tall", &retile::tall.calls}, {"pf_qout", &retile::wide.calls}, {"pf_topk2", &topk2::trial.calls}, {"pf_topk2_rows", &topk2::rows}, {"ple_tiles", &ple::tiles.calls}, {"ple_half", &ple::halves.calls}, {"mtp_half", &mtp_half::trial.calls}, {"pf_segs", &pf_segs_calls}, {"mtp_kv_chunks", &g_mtp_kv_run.chunks}, {"mtp_kv_rows", &g_mtp_kv_run.rows},
    {"moe_up_serial", &g_ilv_run.n[0][0]}, {"moe_up_ilv", &g_ilv_run.n[0][1]},
    {"lazy_wide", &g_lw_st.steps}, {"lazy_wide_full", &g_lw_st.overflow},
    {"moe_down_serial", &g_ilv_run.n[1][0]}, {"moe_down_ilv", &g_ilv_run.n[1][1]},
    {"rounds", &g_intake.rounds}, {"requests", &g_intake.requests}, {"held_rounds", &g_intake.held}, {"held_us", &g_intake.held_us}, {"quiet_rounds", &g_intake.quiet}, {"quiet_left_us", &g_intake.quiet_us},
    {"pad_dense", &g_pad_run.n[0]}, {"pad_hc", &g_pad_run.n[1]}, {"pad_shared", &g_pad_run.n[2]},
    {"hc_parts", &g_hcp_run.cut}, {"hc_parts_today", &g_hcp_run.n[0]},
    {"pf_hc_tail", &tail_mixers},
    {"ahead_qk", &ahead_q}, {"ahead_pv", &ahead_v},
    {"cs_high_passes", &cs_high_passes}, {"rec_fill_passes", &rec_fill_passes}, {"rec_fill_blocks", &rec_fill_blocks},
    {"sum_first_layers", &sf::layers}, {"sum_first_exchanges", &sf::exchanges}, {"sum_first_words", &sf::words},
    {"swap_steps", &g_swap_run.steps}, {"swap_moved", &g_swap_run.moved},
    {"pad_split", &g_pad_run.splits}, {"few_deep", &g_few_deep}, {"text_drafts", &g_text_run.drafts}, {"text_right", &g_text_run.right}, {"cost_plans", &g_cost_use.plans}, {"cost_changed", &g_cost_use.changed},
    {"router_fused", &g_router_run.fused}, {"router_split", &g_router_run.split}, {"moe_plan_rows", &g_plan_run.rows},
    {"wave_shared", &g_wave_run.up}, {"wave_attention", &g_wave_run.att}, {"wave_hc", &g_wave_run.hc},
    {"select_sort", &g_sel_runs[0]}, {"select_filter", &g_sel_runs[1]}, {"head_count", &g_hq_done},
    {"short_packs", &g_short_run.packs}, {"short_members", &g_short_run.members}, {"short_rows", &g_short_run.rows}, {"short_wide", &g_short_run.wide}, {"rx_split", &g_rx_split_sums}, {"rails", &g_rails_sent},
    {"gdn_deferred", &g_gdn_run.deferred}, {"gdn_compared", &g_gdn_run.compared},
    {"join_held", &g_join_run.held}, {"join_company", &g_join_run.company},
    {"brief_grouped", &g_brief_run.grouped}, {"brief_alone", &g_brief_run.alone}, {"brief_passes", &g_brief_run.passes},
    {"common_pass", &g_common_run.passes}, {"common_members", &g_common_run.members}, {"held_turns", &g_hold_run.turns},
    {"short_joined", &g_common_run.short_joined}, {"short_left", &g_common_run.short_left},
    {"epi_dense", &x12::g_epi_run.n[0]}, {"epi_dense_bf16", &x12::g_epi_run.n[1]}, {"epi_experts", &x12::g_epi_run.n[2]}, {"epi_rest", &x12::g_epi_run.n[3]},
    {"xown_balanced", &xb::balanced}, {"xown_parity", &xb::parity},
    {"xown_gap2_before", &xb::gaps[0]}, {"xown_gap2_after", &xb::gaps[1]},
    {"heavy_launches", &x12::heavy_run.work}, {"heavy_rows", &x12::heavy_rows_done},
    {"store_tiles", &x12::store_run.work}, {"fold_experts", &x12::fold_run.work},
};

static int g_hot_epoch = 0;     // changes applied so far
static long g_hot_step = 0;     // STEP lines run so far, counted alike on both ranks
static long g_hot_seq = 0, g_hot_from = 0;

constexpr int ALT_LEVERS = 2, ALT_WORDS = 1 + 2 * ALT_LEVERS;  // in a request: N, then (option index or -1, value) per lever
static_assert(ALT_VARIANTS == 1 << ALT_LEVERS);
struct AltLever { int opt, a, b; };
static std::vector<AltLever> g_alt_levers;
static int g_alt_every = 0;                    // 0: no alternation
static long g_alt_steps = 0, g_alt_since = 0;  // decode steps since the change, since the start of the block
static long g_alt_captures = 0;                // graphs captured before the current step
static std::vector<unsigned long long> g_alt_counts[ALT_VARIANTS], g_alt_last;
static long g_alt_n[ALT_VARIANTS] = {};
static void alt_enter(int v) {
    if (v == g_alt) return;
    for (size_t k = 0; k < g_alt_levers.size(); k++) g_hot_opts[g_alt_levers[k].opt].set(v >> k & 1 ? g_alt_levers[k].b : g_alt_levers[k].a);
    g_alt = v;
}
static void alt_count(bool keep) {  // launches since the last call: of the variant in force, or (prompts) of none
    for (size_t i = 0; i < g_hot_counts.size(); i++) { if (keep) g_alt_counts[g_alt][i] += *g_hot_counts[i].n - g_alt_last[i]; g_alt_last[i] = *g_hot_counts[i].n; }
}
static bool g_alt_running = false;
static void alt_done() {  // the decode step is over
    if (g_alt_running) alt_count(true);
    g_alt_running = false;
    alt_enter(0);
}
static void alt_step() {  // at the start of a decode step
    if (!g_alt_every) return;
    const int V = 1 << g_alt_levers.size(), p = int(g_alt_steps / g_alt_every % (2 * V)), v = p < V ? p : 2 * V - 1 - p;
    alt_count(false);
    g_alt_captures = g_captures;
    g_alt_since = g_alt_steps++ % g_alt_every;
    g_alt_n[v]++; g_alt_running = true;
    alt_enter(v);
}

static void hot_init() {
    if (!g_hot_path) return;
    for (auto& o : g_hot_opts) o.base = o.get();
    fprintf(stderr, "rank %d HOT bench mode: %zu options can change while idle, requests in %s\n", g_rank, g_hot_opts.size(), g_hot_path);
}
// Rank 0: a new, complete and valid request? A bad one is reported once and changes nothing.
static bool v15_hot(const std::string&); static void idle_options(); static bool hot_request(long& seq, std::vector<int>& v) {
    static long seen = 0;
    FILE* f = fopen(g_hot_path, "r");
    if (!f) return false;
    char b[4096]; const size_t n = fread(b, 1, sizeof b - 1, f); fclose(f); b[n] = 0;
    std::istringstream is(b); std::string w; std::vector<std::string> words;
    if (!(is >> seq) || seq <= seen) return false;
    while (is >> w) words.push_back(w);
    if (words.empty() || words.back() != "END") return false;  // still being written
    seen = seq; words.pop_back();
    v.clear(); for (auto& o : g_hot_opts) v.push_back(o.base);
    const size_t A = v.size(); v.resize(A + ALT_WORDS, 0); for (int k = 0; k < ALT_LEVERS; k++) v[A + 1 + 2 * k] = -1;
    int levers = 0;
    auto refuse = [&](const std::string& x, const char* why) {
        fprintf(stderr, "rank %d HOT seq=%ld REFUSED %s: %s\n", g_rank, seq, x.c_str(), why); return false;
    };
    std::set<std::string> named;
    for (auto& x : words) {
        const size_t e = x.find('=');
        const bool alt = !x.compare(0, 4, "ALT:");
        const std::string name = x.substr(0, e).substr(alt ? 4 : 0);
        if (name == "ALT" && !alt && e != std::string::npos) {
            const int n = atoi(x.c_str() + e + 1);
            if (n < 4 || n > 1000) return refuse(x, "steps per variant must be 4..1000");
            if (getenv("QE_FUSE_AB") || getenv("QE_LAZY_AB")) return refuse(x, "not together with an AB schedule");
            v[A] = n; continue;
        }
        size_t i = 0; while (i < g_hot_opts.size() && name != g_hot_opts[i].name) i++;
        if (e == std::string::npos || i == g_hot_opts.size()) return refuse(x, "not an option that can change in a running server");
        if (!named.insert((alt ? "ALT:" : "") + name).second) return refuse(x, "named twice");
        const HotOpt& o = g_hot_opts[i];
        if (g_v15 && !v15_hot(name)) return refuse(x, "cannot change in a server that reads in v15");
        if (o.base == 2 && (name == "QE_PF_STRIPES" || name == "QE_PF_TOPK2" || name == "QE_PLE_TILES" || name == "QE_PLE_HALF" || name == "QE_MTP_HALF" || name == "QE_PF_TALL" || name == "QE_PF_QOUT" || name == "QE_PF_SEGS"))
            return refuse(x, "check mode fixed at start");
        if (name == "QE_XOWN_BALANCE" && o.base == 2) return refuse(x, "check mode fixed at start");
        if (name == "QE_PF_SUM_FIRST" && o.base == 2) return refuse(x, "check mode fixed at start");
        if (name == "QE_PF_HEAVY" && o.base == 2) return refuse(x, "check mode fixed at start");
        if (name == "QE_MTP_KV" && o.base == 2) return refuse(x, "check mode fixed at start");
        if ((name == "QE_ROUTER_SPLIT" || name == "QE_MTP_HEAD1" || name == "QE_PACK_SHORT") && o.base == 2) return refuse(x, "check mode fixed at start");
        if (name == "QE_JOIN_END" && g_join_fault) return refuse(x, "FAULT needs mode 2");
        if (name == "QE_PF_ATT_AHEAD" && o.base == 2) return refuse(x, "check mode fixed at start");
        char* end; const char* t = x.c_str() + e + 1; const long k = strtol(t, &end, 10);
        if (end == t || *end || k < o.lo || k > o.hi) return refuse(x, "value out of range");
        if (o.started && k && !o.base) return refuse(x, "was off at start");
        if (name == "QE_RDMA_RAILS" && k == 2 && !g_rails_up) return refuse(x, "the second function was not set up at start");
        if (name == "QE_PF_REC_FILL" && rec_fault) return refuse(x, "FAULT needs mode 2");
        if (name == "QE_HC_PARTS" && k && g_hcp_no) return refuse(x, g_hcp_no);
        if (name == "QE_PF_HC_TAIL" && k) {
            if (const char* why = tail_refused()) return refuse(x, why);
        }
        if (name == "QE_ROW_PAD" && k % 16) return refuse(x, "must be 0, 16 or 32");
        if (name == "QE_DRAFT_SWAP" && o.base == 2) return refuse(x, "check mode fixed at start");
        if (name == "QE_DRAFT_SWAP" && k && swap_refused()) return refuse(x, swap_refused());
        if (name == "QE_GDN_DEFER" && k == 1) return refuse(x, "must be 0, 2, 3 or 4");
        if (name == "QE_MOE_PLAN" && !moe_plan_ready(int(k))) return refuse(x, k == 3 && !getenv("QE_MOE_PLAN_TABLE") ? "needs QE_MOE_PLAN_TABLE at start" : "not with the options of this start, or without RDMA");
        if (k && (name == "QE_ROW_EXACT" || name == "QE_ROW_SCALE") && !marginal_rows()) return refuse(x, "not read by this row policy");
        if (k && name == "QE_ROW_FEW" && g_row_policy != 9) return refuse(x, "needs QE_ROW_POLICY=9");
        if (k && name == "QE_ROW_SCALE" && !row_online) return refuse(x, "needs the online learning of row costs");
        if (!alt) { v[i] = (int)k; continue; }
        if (!o.decode) return refuse(x, "does not only change decode launches, cannot alternate");
        if (levers == ALT_LEVERS) return refuse(x, "too many alternating options");
        v[A + 1 + 2 * levers] = (int)i; v[A + 2 + 2 * levers] = (int)k; levers++;
    }
    if ((v[A] > 0) != (levers > 0)) return refuse("ALT", "needs both ALT=N and ALT:QE_NAME=VALUE");
    // A plan replaces launches that QE_FUSE_MOE=0 does not make: refused in any variant, start-up values included.
    for (int a = 0; a < 1 << levers; a++) {
        int plan = 0, fuse = 0;
        for (size_t i = 0; i < A; i++) {
            int x = v[i];
            for (int k = 0; k < levers; k++) if (v[A + 1 + 2 * k] == (int)i && a >> k & 1) x = v[A + 2 + 2 * k];
            if (!strcmp(g_hot_opts[i].name, "QE_MOE_PLAN")) plan = x;
            if (!strcmp(g_hot_opts[i].name, "QE_FUSE_MOE")) fuse = x;
        }
        if (plan && !fuse) return refuse("QE_MOE_PLAN=" + std::to_string(plan), "not with QE_FUSE_MOE=0, in no variant");
    }
    // QE_WAVES depends on other options: judged on the values that will be in force, once every word is read
    const auto value = [&](const char* name) { size_t i = 0; while (strcmp(g_hot_opts[i].name, name)) i++; return v[i]; };
    if (pour && value("QE_COMMON_PASS") < pour) return refuse("QE_COMMON_PASS", "below startup QE_PASS_POUR");
    if (const char* why = pass_short_refused(value("QE_PASS_SHORT"), value("QE_COMMON_PASS"))) return refuse("QE_PASS_SHORT", why);
    if (pour || value("QE_PASS_JOIN_SHORT") || value("QE_PASS_SHORT"))
        if (const char* why = short_refused(value("QE_COMMON_PASS"), value("QE_PROMPT_SKIP"),
                                             value("QE_PF_LATE_WAIT"), value("QE_PF_COMM2")))
            return refuse(pour ? "QE_PASS_POUR" : value("QE_PASS_SHORT") ? "QE_PASS_SHORT" : "QE_PASS_JOIN_SHORT", why);
    if (const char* why = series_refused(value("QE_DECIDE_END"), value("QE_SERIES_MAX"), value("QE_SERIES_STEP"), value("QE_JOIN_END"), value("QE_SERIES_LIVE"), value("QE_SERIES_SPLIT"), value("QE_COMMON_PASS"), value("QE_PROMPT_SKIP"), value("QE_PF_LATE_WAIT"), value("QE_PF_COMM2"))) return refuse(value("QE_SERIES_MAX") ? "QE_SERIES_MAX" : "QE_DECIDE_END", why);
    if (const char* why = ple::refused(value("QE_PLE_TILES"), value("QE_PLE_HALF"), value("QE_PF_LATE_WAIT"))) return refuse("prompt", why);
    if (const char* why = mtp_half::refused(value("QE_MTP_HALF"), value("QE_PF_LATE_WAIT"), value("QE_PF_COMM2"))) return refuse("prompt", why);
    if (const char* why = xb::refused(value("QE_XOWN_BALANCE")))
        return refuse("QE_XOWN_BALANCE", why);
    if (const char* why = sf::refused(value("QE_PF_SUM_FIRST"), value("QE_PF_RFUSE"), value("QE_XOWN_BALANCE")))
        return refuse("QE_PF_SUM_FIRST", why);
    if (const char* why = block_refused(value("QE_PF_STORE"), value("QE_PF_FOLD_ALL"), value("QE_PF_EPI"),
                                        value("QE_PF_FOLD"), value("QE_PF_ACTFUSE"), value("QE_PF_HEAVY")))
        return refuse("prompt", why);
    if (const char* why = short_rows_refused(value("QE_PACK_SHORT"), value("QE_PACK_SHORT_ROWS"))) return refuse("QE_PACK_SHORT_ROWS", why);
    const int waves = value("QE_WAVES"), attn3 = value("QE_PF_ATTN3"), hc2 = value("QE_PF_HC2");
    if (const char* why = wave_refused(waves, attn3, hc2)) return refuse("QE_WAVES=" + std::to_string(waves), why);
    for (int k = 0; k < levers; k++) if (!strcmp(g_hot_opts[v[A + 1 + 2 * k]].name, "QE_WAVES")) {
        const int w = v[A + 2 + 2 * k]; const std::string x = "ALT:QE_WAVES=" + std::to_string(w);
        if ((w ^ waves) & ~3) return refuse(x, "the prompt parts (4 and 8) cannot alternate, prompts run variant 0: keep those of QE_WAVES");
        if (const char* why = wave_refused(w, attn3, hc2)) return refuse(x, why);
    }
    return true;
}
static uint64_t hot_mix(uint64_t h, long long x) {  // same bits on both ranks for the same values
    h = (h ^ (uint64_t)x) * 0x100000001B3ull;
    return h ^ (h >> 29);
}
static void hot_phase() {  // what ran since the last change
    if (!g_rank) { series_ran(); series_lines(); const bool applied = g_series_run.applied; g_series_run = {}; g_series_run.applied = applied; }
    xb::report();
    x12::block_report();
    std::string s;
    for (auto& c : g_hot_counts) { if (!g_quiet_ms && *c.n == c.last && !strncmp(c.name, "quiet_", 6)) continue; s += std::string(" ") + c.name + "=" + std::to_string(*c.n - c.last); c.last = *c.n; }
    fprintf(stderr, "rank %d HOT phase seq=%ld steps=%ld%s\n", g_rank, g_hot_seq, g_hot_step - g_hot_from, s.c_str());
    if (g_alt_every) {
        for (int a = 0; a < 1 << g_alt_levers.size(); a++) {
            s.clear(); for (size_t i = 0; i < g_hot_counts.size(); i++) s += std::string(" ") + g_hot_counts[i].name + "=" + std::to_string(g_alt_counts[a][i]);
            fprintf(stderr, "rank %d HOT phase seq=%ld var=%d decode_steps=%ld%s\n", g_rank, g_hot_seq, a, g_alt_n[a], s.c_str());
        }
    }
    g_hot_from = g_hot_step;
}
static void hot_apply(long seq, const std::vector<int>& v, cudaStream_t st) {
    const auto t0 = std::chrono::steady_clock::now();
    CK(cudaDeviceSynchronize());
    alt_done();
    hot_phase();
    size_t graphs = 0; int entries = 0; mtp_half::blocks.clear();
    for (auto& gv : g_graph_alt) for (auto& gl : gv) for (auto& g : gl) { graphs += !g.empty(); for (auto& x : g) CK(cudaGraphExecDestroy(x.exec)); g.clear(); }
    for (auto& gv : g_mtp_graph_alt) {
        for (auto& kv : gv) { graphs++; for (auto& x : kv.second) CK(cudaGraphExecDestroy(x.exec)); }
        gv.clear();
    }
    for (auto* pool : {&g_pc, &g_xc}) for (auto& e : *pool) { entries += e.used != 0; e.used = 0; e.B = 0; e.row = 0; e.prompt.clear(); }
    g_pc_clock = 0; g_xs_valid = false; g_xs_prompt.clear(); g_xs_B = 0;
    if (g_slot_keep) slot_keep::clear();
    std::string set; uint64_t dig = hot_mix(hot_mix(0x9E3779B97F4A7C15ull, seq), g_hot_step);
    for (size_t i = 0; i < g_hot_opts.size(); i++) {
        auto& o = g_hot_opts[i];
        o.set(v[i]);
        const int now = o.get(); dig = hot_mix(dig, now);
        if (now != o.base) set += std::string(" ") + o.name + "=" + std::to_string(now);
    }
    xown_ready(st);
    block_config(); g_short_most = std::max(g_short_most, g_short_rows); if (!set.empty()) idle_options(); if (g_rx_split && !g_rx) fprintf(stderr, "rank %d QE_RX_SPLIT HAS NO EFFECT: no direct exchange\n", g_rank);  // an option that changes nothing with those now in force is said
    // Idle, after cudaDeviceSynchronize. No old sends or adds can cross the switch.
    if (g_cs) g_cs = g_cs_pool[g_cs_prio];
    const int* alt = v.data() + g_hot_opts.size();
    g_alt_every = alt[0]; g_alt_steps = g_alt_since = 0; g_alt_levers.clear(); g_alt_last.clear();
    for (auto& c : g_hot_counts) g_alt_last.push_back(*c.n);
    for (int a = 0; a < ALT_VARIANTS; a++) { g_alt_counts[a].assign(g_hot_counts.size(), 0); g_alt_n[a] = 0; }
    for (int k = 0; k < ALT_WORDS; k++) dig = hot_mix(dig, alt[k]);
    if (g_alt_every) set += " ALT=" + std::to_string(g_alt_every);
    for (int k = 0; k < ALT_LEVERS; k++) if (alt[1 + 2 * k] >= 0) {
        const auto& o = g_hot_opts[alt[1 + 2 * k]];
        g_alt_levers.push_back({alt[1 + 2 * k], o.get(), alt[2 + 2 * k]});
        set += std::string(" ALT:") + o.name + "=" + std::to_string(alt[2 + 2 * k]);
    }
    if (g_row_policy) {
        std::fill_n(&pass_ewma[0][0][0], sizeof pass_ewma / sizeof(double), 0.);
        for (auto& c : pooled) c = RowCalibration{};
        init_row_policy();
    }
    const unsigned zero = 0;
    CK(cudaMemcpyToSymbol(head1_runs, &zero, sizeof zero)); head1_pending = 0;  // its report is due again
    g_hot_seq = seq; g_hot_epoch++;
    if (g_world == 2) {
        static uint64_t* d = nullptr;
        uint64_t h[2];
        if (!d) CK(cudaMalloc(&d, sizeof h));
        CK(cudaMemcpy(d + g_rank, &dig, sizeof dig, cudaMemcpyHostToDevice));
        NC(ncclAllGather(d + g_rank, d, sizeof dig, ncclUint8, g_comm, st));
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost));
        if (h[0] != h[1]) {
            fprintf(stderr, "rank %d HOT seq=%ld FATAL: mismatch, digest %016llx on rank 0, %016llx on rank 1\n", g_rank, seq,
                    (unsigned long long)h[0], (unsigned long long)h[1]);
            fflush(stderr); _exit(1);
        }
    }
    fprintf(stderr, "rank %d HOT seq=%ld applied before step %ld:%s | %zu graphs and %d cache entries dropped, digest %016llx same on both ranks, %.0f ms\n",
            g_rank, seq, g_hot_step, set.empty() ? " start-up values" : set.c_str(), graphs, entries, (unsigned long long)dig,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

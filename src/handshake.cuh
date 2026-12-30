// ---------------------------------------------------------------------------------------------
// Start-up handshake between the two ranks.
//
// Handshake (hs_check, right after NCCL is up, before anything else is exchanged): each rank sends
// the other one fixed-size record over NCCL with
//   - the exchange protocol number QE_PROTO (bumped by hand whenever a packet format, the placement
//     of experts, the draft schedule or the serving protocol changes in a way no setting describes),
//   - the build identifier of the binary (QE_BUILD_ID: a hash of the sources when built by the
//     Makefile or the Dockerfile, else the compilation date and time; plus the compiler versions),
//   - the EFFECTIVE value (after defaults and clamping) of every setting that must be the same on
//     both ranks: anything that changes an exchange (length, format, order), the placement of
//     experts, the draft schedule, the confidence gate, or the numbers a rank computes,
//   - the size and a hash of the draft-head file, the names and sizes of the checkpoint files, the
//     C library version (host exp/pow take part in schedule decisions, see confident_draft),
//   - every other QE_* / QENGINE_* environment variable not known to be local to a node (a variable
//     added later is compared as raw text until it is listed here).
// Any difference: both ranks print the item with both values and exit; nothing is served.
// Not compared (local to a node, or diagnosis only): see hs_local below.
//
// The record's size and its first 128 bytes (magic, protocol, count, build) never change, so that two
// different builds can still tell each other apart. More settings than it holds: its last item is a hash of
// all the others, and when that hash differs, two ranks of the same build exchange further records, which
// name the settings that differ.
// ---------------------------------------------------------------------------------------------
#pragma once
#include <dirent.h>
#include <fcntl.h>
#include <gnu/libc-version.h>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
extern char** environ;

constexpr uint32_t QE_PROTO = 3;  // 2: self-describing RDMA packets (described by the flag word), schedule checksum in STEP / agree;
                                  // 3: lazy LM head (anchor exchange), multi-sequence draft allocation, single-graph exchanges
#ifndef QE_BUILD_ID
#define QE_BUILD_ID __DATE__ " " __TIME__
#endif
#define QE_STR2(x) #x
#define QE_STR(x) QE_STR2(x)
static const char* qe_build() {
    return QE_BUILD_ID " cuda " QE_STR(__CUDACC_VER_MAJOR__) "." QE_STR(__CUDACC_VER_MINOR__) "." QE_STR(__CUDACC_VER_BUILD__) " cxx " __VERSION__;
}

constexpr int HS_MAX = 127;
constexpr uint32_t HS_MAGIC = 0x53484551u;  // "QEHS"
struct HsItem { char name[40]; char val[88]; };
struct HsBlob { uint32_t magic, proto, n, rank; char build[112]; HsItem it[HS_MAX]; };
static_assert(sizeof(HsBlob) == 16384, "the handshake record is a fixed 16 KiB");

static uint64_t hs_hash(const void* p, size_t n, uint64_t h = 0x9E3779B97F4A7C15ull) {
    const unsigned char* c = (const unsigned char*)p;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, c + i, 8); h = (h ^ w) * 0x100000001B3ull; h ^= h >> 29; }
    for (; i < n; i++) { h = (h ^ c[i]) * 0x100000001B3ull; h ^= h >> 29; }
    return h;
}
static std::string hs_hex(uint64_t h) { char b[20]; snprintf(b, sizeof b, "%016llx", (unsigned long long)h); return b; }
// Size and hash of a whole file ("none" for no file).
static std::string hs_file(const char* path, bool again = false) {
    if (!path || !*path) return "none";
    static std::map<std::string, std::string> seen;  // read once: the weight image asks for the same files
    if (auto i = seen.find(path); i != seen.end() && !again) return i->second;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return std::string("unreadable (") + strerror(errno) + ")";
    struct stat sb; fstat(fd, &sb);
    std::string out = std::to_string((long long)sb.st_size) + " bytes";
    if (sb.st_size > 0) {
        void* m = mmap(nullptr, sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) out += ", unreadable";
        else { out += ", hash " + hs_hex(hs_hash(m, sb.st_size)); munmap(m, sb.st_size); }
    }
    close(fd);
    return again ? out : seen[path] = out;
}
// Names and sizes of the checkpoint's weight files (their content is not read here), and config.json.
static std::string hs_model(const char* dir) {
    std::vector<std::string> v; long long total = 0;
    if (DIR* d = opendir(dir)) {
        while (dirent* e = readdir(d)) {
            std::string n = e->d_name;
            if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") {
                struct stat sb{}; stat((std::string(dir) + "/" + n).c_str(), &sb);
                v.push_back(n + ":" + std::to_string((long long)sb.st_size)); total += sb.st_size;
            }
        }
        closedir(d);
    }
    std::sort(v.begin(), v.end());
    std::string all; for (auto& x : v) all += x + "\n";
    all += hs_file((std::string(dir) + "/config.json").c_str());
    return std::to_string(v.size()) + " weight files, " + std::to_string(total) + " bytes, digest " + hs_hex(hs_hash(all.data(), all.size()));
}

// Variables that may differ between the nodes: addresses, devices, diagnosis, time-outs, the HTTP front.
static const std::set<std::string>& hs_local() {
    static const std::set<std::string> s = {
        "QE_RANK", "QE_NCCL_ID", "QE_CTRL_HOST", "QE_CTRL_PORT", "QE_ROLE", "QE_CPUS", "QE_IMAGE", "QE_MODEL_DIR_HOST",
        "QE_RDMA_DEV", "QE_RDMA_DEV2", "QE_RDMA_PORT", "QE_RDMA_GID", "QE_RDMA_CPU", "QE_RDMA_BLOCKS", "QE_RDMA_TIMEOUT_MS", "QE_RDMA_SELFTEST_FAIL", "QE_RDMA_FAULT_SEQ",
        "QE_PEER_GRACE_MS", "QE_SEGTIME", "QE_PROF", "QE_PROF_ROWS", "QE_PREFETCH_MB",
        // statistics printed by a rank (no exchange, no decision depends on them)
        "QE_LAZY_STATS", "QE_LAZY_WIDE_DUMP", "QE_STEP_STATS", "QE_ROWSTAT", "QE_DRAFT_STATS", "QE_ROW_RATE", "QE_DRAW_TRACE", "QE_ROW_TRACE_FILE",
        // diagnosis build (-DQE_KT): timestamps read back by each rank on its own
        "QE_KT_SERVE", "QE_KT_OUT",
        // Rank 0 alone decides the order and timing of STEP messages.
        "QE_STEP_AHEAD", "QE_SRPT", "QE_BURST_MS", "QE_BURST_QUIET_MS", "QE_HOLD_MS", "QE_HOLD_N", "QE_JOIN_END", "QE_JOIN_END_FAULT", "QE_DECIDE_END", "QE_SERIES_MAX", "QE_SERIES_AGE", "QE_SERIES_STEP", "QE_SERIES_LIVE", "QE_SERIES_SPLIT", "QE_SERIES_FAULT",
        // read by the HTTP front only (rank 0's node)
        "QE_MODEL_DIR", "QE_ENGINE", "QE_HOST", "QE_PORT", "QE_SERVED_NAME", "QE_API_KEY", "QE_MAX_QUEUE", "QE_DEFAULT_MAX_TOKENS",
        "QE_DRAFTS", "QE_STALL_SECONDS", "QE_AUTO_SEED", "QE_LOAD_THREADS", "QE_LOAD_PREFETCH", "QE_LOAD_SUM",
    };
    return s;
}

static int prefill_chunk() { return getenv("QE_PREFILL_CHUNK") ? atoi(getenv("QE_PREFILL_CHUNK")) : 8192; }

// Everything that has to match, as (name, value) pairs in a fixed order.
static std::vector<std::pair<std::string, std::string>> hs_items(int argc, char** argv, bool rdma_requested) {
    std::vector<std::pair<std::string, std::string>> v; std::set<std::string> known;
    auto S = [&](const char* name, const std::string& val) { v.push_back({name, val}); known.insert(name); };
    auto N = [&](const char* name, long long val) { S(name, std::to_string(val)); };
    auto F = [&](const char* name, double val) { char b[40]; snprintf(b, sizeof b, "%.9g", val); S(name, b); };
    auto R = [&](const char* name) { const char* e = getenv(name); S(name, e ? std::string("'") + e + "'" : "unset"); };  // raw text
    const std::string mode = argv[1];
    S("glibc", gnu_get_libc_version());
    S("mode", mode);
    S("checkpoint", hs_model(argv[2]));
    if (mode != "serve") {  // one-shot modes: same token file and arguments
        S("token file", argc > 3 ? hs_file(argv[3]) : "none");
        std::string a; for (int i = 4; i < argc; i++) a += std::string(i > 4 ? " " : "") + argv[i];
        S("arguments", a);
    }
    S("QE_MTP_WEIGHTS", hs_file(getenv("QE_MTP_WEIGHTS")));
    S("QE_MTP_HOT", hs_file(mtp_hot_path().c_str()));  // draft head rows (drafts only; "none" when off)  // the draft head decides the drafts, hence the rows of every step
    // exchanges and placement
    if (mode == "serve" && preempt()) {
        N("QE_PREEMPT_PREFILL", 1);
        N("QE_PREEMPT_BUDGET", active_budget());
    } else {
        known.insert("QE_PREEMPT_PREFILL");
        known.insert("QE_PREEMPT_BUDGET");
    }
    if (mode == "serve" && prefill_chunk() >= 1024 && pack_rows()) N("QE_PACK_PREFILL", pack_rows());
    if (mode == "serve") N("QE_PACK_TAILS", g_pack_tails);
    if (mode == "serve") N("QE_PACK_JOIN", g_pack_join);
    if (mode == "serve") N("QE_COMMON_PASS", g_common_pass);
    N("QE_PASS_POUR", pour);
    N("QE_PASS_POUR_FAULT", pour_fault);
    N("QE_PASS_JOIN_SHORT", g_pass_join_short); N("QE_PASS_SHORT", g_pass_shorts); N("QE_PASS_SHORT_FAULT", brief_fault);
    N("QE_PASS_TRACE", pass_trace::period);
    N("QE_XOWN_BALANCE", xb::mode);
    N("QE_XOWN_BALANCE_MIN", xb::minimum);
    N("QE_XOWN_BALANCE_FAULT", xb::fault);
    N("QE_PF_SUM_FIRST", sf::mode);
    for (auto* a : {&retile::stripes, &retile::tall, &retile::wide, &topk2::trial, &ple::tiles, &ple::halves, &mtp_half::trial}) {
        N(a->name, a->mode);
        N((std::string(a->name)+"_FAULT").c_str(), a->fault);
    }
    N("QE_PLE_TIME", ple::timing); N("QE_MTP_TIME", mtp_half::timing); N("QE_MTP_HALF_LOST", mtp_half::lost); N("QE_MTP_KV", g_mtp_kv); N("QE_MTP_KV_FAULT", g_mtp_kv_fault);
    N("QE_PF_SEGS", pf_segs); N("QE_PF_SEGS_FAULT", pf_segs_fault);
    N("QE_PF_SUM_FIRST_FAULT", sf::fault);
    N("QE_PF_SUM_FIRST limit", sf::limit());
    N("QE_PF_ACTFUSE", g_pf_actfuse);
    N("QE_PF_APART_BLK", pf_apart);
    N("QE_PF_ATTN3", pf_attn3);
    N("QE_PF_QK16", pf_qk16);
    N("QE_PF_ATT_AHEAD", pf_ahead);
    N("QE_PF_ATT_PART", pf_part);
    N("QE_PF_ATT_ROWS", pf_att_rows); N("QE_PF_ATT_ROWS_FAULT", att_rows_fault);
    N("QE_PF_ATT_AHEAD_FAULT", ahead_fault);
    N("QE_ATT_DUMP", att_prefix && *att_prefix);
    N("QE_PF_EPI", x12::g_pf_epi);
    N("QE_PF_HEAVY", x12::g_pf_heavy);
    N("QE_PF_HEAVY_MIN", x12::heavy_min);
    N("QE_PF_HEAVY_FAULT", x12::heavy_fault);
    N("QE_PF_STORE", x12::g_pf_store);
    N("QE_PF_STORE_FAULT", x12::store_fault);
    N("QE_PF_FOLD_ALL", x12::g_pf_fold_all);
    N("QE_PF_FOLD_ALL_FAULT", x12::fold_fault);
    N("QE_PF_FOLD", x12::g_pf_fold);
    N("QE_PF_RES", x12::g_pf_res);
    N("QE_GEMM_F2B", g_gemm_f2b);
    if (mode == "serve") N("QE_TTFT_SCHED", g_ttft_sched);
    if (mode == "serve") { N("QE_PACK_SHORT", g_pack_short); N("QE_PACK_SHORT_ROWS", g_short_rows); N("QE_PACK_SHORT_FAULT", short_fault); }
    N("QE_RX_SPLIT", g_rx_split);
    N("QE_RDMA_RAILS", g_rails); N("QE_RDMA_RAILS_MIN", g_rails_min); N("QE_RDMA_RAILS_CHECK", rails_check); N("QE_RDMA_RAILS_FAULT", rails_fault);
    N("QE_WORLD", g_world); N("QE_NO_COMM", g_no_comm); N("QE_EXCHANGE", g_exchange);
    N("QE_HC_ROWS", g_hc_rows);
    N("QE_PF_HC_TAIL", g_pf_hc_tail); N("QE_PF_HC_TAIL_MIN", tail_min);
    N("QE_PF_HC_TAIL_CHECK", tail_check); N("QE_PF_HC_TAIL_FAULT", tail_fault);
    N("QE_PF_HC_TAIL possible", !tail_refused());
    N("QE_PF_HC2", pf_hc2);
    N("QE_PF_COMM2", pf_comm2);
    N("QE_PF_U_PIPE", g_pf_u_pipe);
    N("QE_PF_SHARED_OWN", pf_own);
    N("QE_PF_S_PIPE", pf_sp);
    N("QE_PF_LATE_WAIT", pf_late);
    N("QE_HC_DECODE", g_hc_decode);
    N("QE_HC_DECODE_MIN", g_hc_decode_min);
    N("QE_HC_PARTS", g_hc_parts); N("QE_HC_PARTS_CHECK", g_hc_parts_check); R("QE_HC_PARTS_TABLE");
    N("QE_R48", g_r48);
    N("QE_PF_RFUSE", g_pf_rfuse);
    N("QE_GEMV_TILE", g_gemv_tile);
    N("QE_ONCE64", g_once64);
    N("QE_ONCE_CHUNK", g_once_chunk);
    N("QE_SIMT", g_simt);
    N("QE_TP_EARLY", g_tp_early);
    N("QE_WIDE_FIX", g_wide_fix);
    N("QE_MTP_LAST", g_mtp_last);
    N("QE_MTP_HEAD1", g_mtp_head1); N("QE_MTP_HEAD1_FAULT", g_head1_fault);
    N("QE_ONCE_WIDE", g_once_wide);
    N("QE_HC_ONCE", g_hc_once);
    N("QE_SIMT_HC", g_simt_hc);
    N("QE_GDN_ROWS", g_gdn_rows);
    N("QE_GDN_REPLAY", g_gdn_replay);
    N("QE_GDN_DEFER", g_gdn_defer); N("QE_GDN_DEFER_CHECK", g_gdnd_check); N("QE_GDN_DEFER_FAULT", g_gdnd_fault);
    N("QE_V15", g_v15); N("QE_V15_INDEX", g_v15_index); N("QE_V15_CHECK", g_v15_check); N("QE_V15_DUMP", g_v15_dump != nullptr);
    N("QE_PF_GDN2", g_pf_gdn2); N("QE_PAST_END", g_past_end);
    N("QE_CS_PRIO", g_cs_prio);
    N("QE_PF_REC_FILL", g_pf_rec_fill);
    N("QE_PF_REC_FILL_FAULT", rec_fault);
    N("QE_PF_REC_FILL limit", rec_limit());
    N("QE_MOE_PAIR", g_moe_pair);
    N("QE_SIMT_MOE", g_simt_moe);
    N("QE_MOE_ILV", g_moe_ilv);
    N("QE_SIMT9_MAX", g_simt9_max);
    N("QE_MOE_FOLD", g_moe_fold);
    N("QE_WIDE_ROWS", g_wide_rows);
    N("QE_MOE_T128", x12::g_t128);
    N("QE_RDMA", rdma_requested);  // requested; whether it is in use is agreed by rx_init
    N("QE_MOE_WHOLE", g_moe_whole); N("QE_WHOLE_MAX", g_whole_max); N("QE_WHOLE_GAP_LO", g_whole_gap_lo); N("QE_WHOLE_GAP_HI", g_whole_gap_hi); N("QE_FUSE_GAP_LO", g_fuse_gap_lo); N("QE_FUSE_GAP_HI", g_fuse_gap_hi); N("QE_MOE_GRID", g_moe_grid); N("QE_MOE_SPEC", g_moe_spec); N("QE_DENSE_SAMPLE", g_dense_sample); N("QE_BALANCE", g_balance);
    N("QE_PARITY_ROWS", g_parity_rows); N("QE_PROMPT_PARITY_ROWS", g_prompt_parity_rows); N("QE_PROMPT_OWN", g_prompt_own); N("QE_PROMPT_XOWN", g_prompt_xown); N("QE_MTP_CACHE_ONLY", g_mtp_cache_only); N("QE_MOE_FAST", x12::g_fast); N("QE_MOE_FAST_ROWS", x12::g_fast_rows); N("QE_MOE_FAST_BM", x12::g_fast_bm); N("QE_MOE_FAST_KT", x12::g_fast_kt); N("QE_MOE_FAST_ORDER", x12::g_fast_order); N("QE_PROMPT_OVERLAP", g_overlap); N("QE_DENSE_EPI", x12::g_dense_epi); N("QE_DENSE_BF16", g_dense_bf16); N("QE_ATT_FUSED", g_att_fused); N("QE_XOWN_OVERLAP", g_xo_ovl); N("QE_GDN_PIPE", g_gdn_pipe); N("QE_HC_FUSED", g_hc_fused); N("QE_GDN_PRIO", g_rs_prio);
    N("QE_GEMV_ROWS", g_gemv_rows); N("QE_GEMM_ROWS", g_gemm_rows);
    N("QE_BALANCE_ROWS", g_balance_rows); N("QE_HC_FUSE_ROWS", g_hc_fuse_rows); N("QE_GRAPH_RX", g_inline_rx); N("QE_RX_ONE_MAX", g_rx_one_max); N("QE_ROWBLOCK_R", g_rowblock_r); N("QE_HC_CHUNK", g_hc_chunk); N("QE_HC_PAIR", g_hc_pair); N("QE_RX_COMPACT", g_rx_compact); N("QE_WHOLE_SORT", g_whole_sort); N("QE_WHOLE_BAL", g_whole_bal); N("QE_DOWN_SPLIT", g_down_split); N("QE_GEMV2", g_gemv2);
    // LM head: the lazy head exchanges its anchors (the exchange exists only when it is on)
    { char b[64]; snprintf(b, sizeof b, "%d (bits %d,%d, kmax %d, max rows %d)", (int)g_lazy_head, g_lazy_b1, g_lazy_bk, g_lazy_kmax, g_lazy_maxrows); S("QE_LAZY_HEAD", b); }
    known.insert("QE_LAZY_KMAX"); known.insert("QE_LAZY_MAXROWS"); N("QE_LAZY_CHECK", g_lazy_check); N("QE_LAZY_WIDE", g_lw); N("QE_LAZY_WIDE_MIN", g_lw_min); N("QE_LAZY_WIDE_CAP", g_lw_cap); N("QE_LAZY_WIDE_FAULT", g_lw_fault); R("QE_LAZY_AB"); R("QE_FUSE_AB"); R("QE_DEPTH_THR_AB");
    N("QE_SPARSE_SAMPLE", sparse_mode); N("QE_SPARSE_BATCH", g_sparse_batch); N("QE_PREFIX_CACHE", g_xc_on); N("QE_PREFIX_CHECK", g_xc_check); N("QE_PROMPT_SKIP", g_skip_mid); N("QE_TRIM", trim_plan); N("QE_DEPTH_GATE", depth_mode14); F("QE_DEPTH_THR", depth_thr14);  // Codex sparse14/trim14/depth14
    N("QE_MOE_PLAN", g_moe_plan); N("QE_MOE_PLAN_CHECK", g_moe_plan_check); N("QE_MOE_PLAN_FAULT", g_moe_plan_fault); R("QE_MOE_PLAN_TABLE");
    N("QE_WAVES", g_waves); N("QE_WAVES_CHECK", g_waves_check); N("QE_WAVES_FAULT", g_waves_fault); N("QE_WAVES_PV", g_waves_pv); S("QE_WAVES_ROWS", wave_rows_text());
    N("QE_ROUTER_SPLIT", g_router_split); N("QE_ROUTER_SPLIT_FAULT", g_rsplit_fault); N("QE_SEL_FILTER", g_sel_filter); N("QE_SEL_TWICE", g_sel_twice);
    N("QE_HEAD_COUNT", g_head_count);  // one exchange per 32 counted rows
    if (g_head_count) { N("QE_HEAD_COUNT_MIN", g_head_count_min); F("QE_HEAD_COUNT_WIDEN", g_head_count_f); }
    // sizes
    N("QE_MAX_CONTEXT", MAXLEN); N("QE_SLOTS", NSLOT); N("QE_SPEC_SLOTS", NSPEC); N("QE_SAT_SEQS", g_sat_seqs); N("QE_PREFILL_CHUNK", prefill_chunk());
    N("QE_SAT_MTP_ROWS", g_sat_rows);
    N("QE_MTP_CHAIN1", g_mtp_chain1);
    N("QE_SAT_MID_ROWS", g_sat_mid_rows);
    N("QE_ROW_POLICY", g_row_ewma ? 6 : g_row_policy);
    N("QE_DRAFT_SWAP", g_swap); N("QE_DRAFT_SWAP_FAULT", g_swap_fault);
    known.insert("QE_ROW_PROMOTE");  // already reflected in the effective policy
    N("QE_ROW_MINSEQ", g_row_minseq);
    for (const char* name : {"QE_ROW_PROMO", "QE_ROW_DEMO", "QE_ROW_MINSTEPS"}) {
        if (g_row_ewma) R(name); else known.insert(name);
    }
    if (g_row_policy) R("QE_ROW_COST"); else known.insert("QE_ROW_COST");
    if (g_row_policy) R("QE_ROW_SEED"); else known.insert("QE_ROW_SEED");
    for (const char* name : {"QE_ROW_P1", "QE_ROW_P2"}) {
        if (g_row_policy == 3 || g_row_policy == 4) R(name); else known.insert(name);
    }
    if (g_row_policy == 3) R("QE_ROW_P3"); else known.insert("QE_ROW_P3");
    if (g_row_policy == 4) N("QE_ROW_WINDOW", g_row_window); else known.insert("QE_ROW_WINDOW");
    N("QE_SAT_MTP", g_sat_mtp);
    N("QE_ROW_PAD", g_row_pad); N("QE_ROW_PAD_CHECK", g_row_pad_check); N("QE_ROW_EXACT", g_row_exact); N("QE_ROW_SCALE", g_row_scale); N("QE_ROW_FEW", g_row_few); N("QE_ROW_REPEAT", g_row_repeat);
    N("QE_DRAW_STATS", g_draw_stats); N("QE_ROW_TRACE", g_row_trace);  // each adds an exchange or an MTP pass on both ranks
    N("QE_SNAP_DYN", g_snap_dyn);
    N("draft depth", g_draft_depth);
    N("QE_SAT_SNAP", g_sat_snap);
    N("QE_PROMPT_CACHE", g_pc_n); N("QE_PROMPT_CACHE_LEN", g_pc_len); N("QE_SHARE_PROMPT", g_share);
    if (g_slot_keep) {
        N("QE_SLOT_KEEP", 1);
        N("QE_KEEP_CHECK", slot_keep::check);
        N("QE_KEEP_FAULT", slot_keep::option);
    }
    N("QE_PREFIX_ENTRIES", xc_n); N("QE_PREFIX_LEN", xc_len()); N("QE_PREFIX_REPL", g_xc_repl);
    N("QE_SAT_NODRAFT_INIT", g_nodraft_init);
    // draft schedule and gate
    N("QE_ADAPTIVE", g_adaptive); { char b[64]; snprintf(b, sizeof b, "%.17g,%.17g", g_kc0, g_kc1); S("QE_KCOST", b); }
    N("QE_BATCH_ROWS", g_batch_rows); N("QE_SAMPLED_DRAFTS", g_qdraft);
    N("QE_PREFIX_GATE", gate_mode); F("QE_GATE_CONT", gate_cont); F("QE_GATE_KEEP", gate_keep); N("QE_GATE_KMAX", gate_kmax); N("QE_GATE_SAMPLED", gate_sampled);
    N("QE_COUPLED_DRAFTS", g_coupled);
    N("QE_NGRAM", g_ngram); N("QE_NGRAM_MIN", g_ng_min); N("QE_NGRAM_MAXM", g_ng_maxm); N("QE_NGRAM_K", g_ng_k); N("QE_NGRAM_WIN", g_ng_win);
    { char b[96]; snprintf(b, sizeof b, "%.17g,%.17g,%.17g", g_ng_c0, g_ng_c1, g_ng_link); S("QE_NGRAM_COST", b); }
    // draft allocation between the sequences of a shared step (host decisions taken by each rank)
    N("QE_ALLOC", g_alloc); F("QE_BGATE_CONT", g_bg_cont); F("QE_BGATE_KEEP", g_bg_keep); N("QE_ALLOC_ROWS", g_alloc_rows);
    { char b[40]; snprintf(b, sizeof b, "%.17g", g_chain_cost); S("QE_CHAIN_COST", b); } R("QE_STEP_COST");
    // kernels and numerics of a rank's own partials (no exchange depends on them, but the result does)
    N("QE_FUSE_UP", g_fuse_up); N("QE_FUSE_NORM", g_fuse_norm); N("QE_HC_W", g_hc_w); N("QE_ATT_EXACT", g_att_exact); N("QE_SPLIT_ATTN", g_split_attn);
    N("QE_FUSE_MOE", g_fuse_moe); N("QE_MOE_STATS", g_moe_stats); N("QE_FUSE_CHECK", g_fuse_check);  // fuse1.cuh
    N("QE_GEMV_MC", g_gemv_mc); N("QE_GEMV_R", g_gemv_r); N("QE_ATT6", g_att6); N("QE_ATT_C2", g_att_c2); N("QE_ATT_SUB", g_att_sub); N("QE_PDL", g_pdl); R("QE_PDL_LINES"); N("graphs (QENGINE_NO_GRAPHS, QE_PROF>=2)", g_use_graphs); known.insert("QENGINE_NO_GRAPHS");
    { char b[40]; snprintf(b, sizeof b, "%d,%d", g_aux_l[0], g_aux_l[1]); S("QE_AUX_LAYERS", b); }
    R("QE_SCORE_CHUNK"); R("QE_GEMM_BENCH"); R("QE_BENCH_T"); R("QE_BENCH_FILL");
    // any other engine variable: compared as raw text (its value is not sent, only a hash)
    std::vector<std::pair<std::string, std::string>> other;
    for (char** e = environ; e && *e; e++) {
        const char* eq = strchr(*e, '=');
        if (!eq || (strncmp(*e, "QE_", 3) && strncmp(*e, "QENGINE_", 8))) continue;
        std::string name(*e, eq - *e);
        if (known.count(name) || hs_local().count(name) || (standby::on && (name == "QE_OWNER" || !name.compare(0, 11, "QE_STANDBY_")))) continue;
        other.push_back({name, "set, hash " + hs_hex(hs_hash(eq + 1, strlen(eq + 1)))});
    }
    std::sort(other.begin(), other.end());
    for (auto& o : other) v.push_back(o);
    return v;
}

static void hs_put(char* dst, size_t cap, const std::string& s) {  // truncated values keep a hash of the whole
    std::string t = s.size() < cap ? s : s.substr(0, cap - 20) + "~" + hs_hex(hs_hash(s.data(), s.size()));
    memset(dst, 0, cap); memcpy(dst, t.data(), std::min(t.size(), cap - 1));
}

static const char* const HS_REST = "other settings";
// Fills the record with the settings from `at` on, and returns the index of the first one that it only holds inside the hash.
static size_t hs_page(HsBlob& me, const std::vector<std::pair<std::string, std::string>>& items, size_t at) {
    memset(me.it, 0, sizeof me.it);
    const size_t left = items.size() - at, n = left > HS_MAX ? HS_MAX - 1 : left;
    auto put = [&](size_t i, const std::string& name, const std::string& val) { hs_put(me.it[i].name, sizeof me.it[i].name, name); hs_put(me.it[i].val, sizeof me.it[i].val, val); };
    for (size_t i = 0; i < n; i++) put(i, items[at + i].first, items[at + i].second);
    me.n = uint32_t(n);
    if (n == left) return items.size();
    std::string rest; for (size_t i = at + n; i < items.size(); i++) rest += items[i].first + "=" + items[i].second + "\n";
    put(n, HS_REST, "hash " + hs_hex(hs_hash(rest.data(), rest.size())));
    me.n++;
    return at + n;
}

// Both ranks call this once NCCL is up. Returns only when everything matches.
static void hs_check(int argc, char** argv, bool rdma_requested) {
    if (g_world != 2) return;
    auto items = hs_items(argc, argv, rdma_requested);
    static HsBlob me, all[2];
    memset(&me, 0, sizeof me);
    me.magic = HS_MAGIC; me.proto = QE_PROTO; me.rank = g_rank;
    hs_put(me.build, sizeof me.build, qe_build());
    char* d; CK(cudaMalloc(&d, 2 * sizeof(HsBlob)));
    int bad = 0;
    auto diff = [&](const std::string& what, const std::string& a, const std::string& b) {
        fprintf(stderr, "rank %d: handshake mismatch: %s: rank 0 has %s, rank 1 has %s\n", g_rank, what.c_str(), a.c_str(), b.c_str()); bad++;
    };
    std::map<std::string, std::string> m[2]; std::vector<std::string> names;
    std::string rest[2], unequal[2];  // the hash that ends the last record of each rank ("": it held every setting), and the last pair that differed
    bool more = true;
    for (size_t at = 0, page = 0; more; page++) {
        at = hs_page(me, items, at);
        CK(cudaMemcpy(d + g_rank * sizeof(HsBlob), &me, sizeof me, cudaMemcpyHostToDevice));
        NC(ncclAllGather(d + g_rank * sizeof(HsBlob), d, sizeof(HsBlob), ncclUint8, g_comm, 0));
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(all, d, sizeof all, cudaMemcpyDeviceToHost));
        for (auto& b : all) { b.build[sizeof b.build - 1] = 0; b.n = std::min<uint32_t>(b.n, HS_MAX); for (auto& it : b.it) { it.name[sizeof it.name - 1] = 0; it.val[sizeof it.val - 1] = 0; } }
        if (all[0].magic != HS_MAGIC || all[1].magic != HS_MAGIC) { diff("handshake record", hs_hex(all[0].magic), hs_hex(all[1].magic)); break; }
        const bool alike = all[0].proto == all[1].proto && !strcmp(all[0].build, all[1].build);  // else the peer may not know about further records
        if (!page) {
            if (all[0].proto != all[1].proto) diff("exchange protocol (QE_PROTO)", std::to_string(all[0].proto), std::to_string(all[1].proto));
            if (strcmp(all[0].build, all[1].build)) diff("build of the Exacta binary (both nodes must run the same build)", std::string("[") + all[0].build + "]", std::string("[") + all[1].build + "]");
        }
        for (int r = 0; r < 2; r++) {
            rest[r].clear();
            for (uint32_t i = 0; i < all[r].n; i++) {
                const char *name = all[r].it[i].name, *val = all[r].it[i].val;
                if (!strcmp(name, HS_REST)) { rest[r] = val; continue; }
                if (!m[0].count(name) && !m[1].count(name)) names.push_back(name);
                m[r][name] = val;
            }
        }
        if (rest[0] != rest[1]) for (int r = 0; r < 2; r++) unequal[r] = rest[r].empty() ? "none" : rest[r];
        more = alike && rest[0] != rest[1];  // the same decision on both ranks, from the same two records
    }
    CK(cudaFree(d));
    for (auto& n : names) {
        const std::string a = m[0].count(n) ? m[0][n] : "(not set)", b = m[1].count(n) ? m[1][n] : "(not set)";
        if (a != b) diff(n, a, b);
    }
    if (unequal[0] != unequal[1] && (!bad || rest[0] != rest[1])) diff(HS_REST, unequal[0], unequal[1]);  // never dropped, even if no name was found
    if (bad) {
        fprintf(stderr, "rank %d: FATAL: the two ranks do not match (%d difference%s above); refusing to start\n", g_rank, bad, bad > 1 ? "s" : "");
        fflush(stderr); _exit(1);
    }
    fprintf(stderr, "rank %d: handshake ok (protocol %u, %u settings and files identical on both ranks, build %s)\n", g_rank, QE_PROTO, (unsigned)items.size(), me.build);
}
#include "v15/refuse15.cuh"

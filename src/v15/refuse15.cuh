#pragma once
// Options that would run another kernel in the place of one of v15, or compare a v15 word with a v14 word. nullptr: none.
// With QE_HOT_OPTIONS, what may change in a server that reads in v15: options whose kernels write the same words and that no line above asks for.
static bool v15_hot(const std::string& name) {
    static const std::set<std::string> ok{"QE_PF_STRIPES", "QE_PF_TOPK2", "QE_PF_SEGS", "QE_PLE_TILES", "QE_PLE_TIME", "QE_PLE_HALF", "QE_MTP_HALF", "QE_MTP_TIME", "QE_MTP_KV",
        "QE_RDMA_RAILS", "QE_RDMA_RAILS_MIN", "QE_JOIN_END", "QE_DECIDE_END", "QE_SERIES_MAX", "QE_SERIES_AGE", "QE_SERIES_STEP", "QE_SERIES_LIVE", "QE_ROW_FEW", "QE_ROW_REPEAT"};
    return ok.count(name) != 0;
}
// An option that is asked for and changes nothing is said at the start. In the run, Trial::end() says it again when nothing was launched.
static void idle_options() {
    auto say = [](const char* name, const char* why) { fprintf(stderr, "rank %d %s HAS NO EFFECT: %s\n", g_rank, name, why); };
    for (auto* a : {&retile::stripes, &retile::tall, &retile::wide, &topk2::trial, &ple::tiles, &ple::halves, &mtp_half::trial}) if (a->mode) a->asked = true;
    if (retile::stripes.mode && !retile::stripes.dflt) {  // on without having been asked for: nothing to say
        if (g_world != 2 || g_no_comm) say("QE_PF_STRIPES", "one rank");
        else if (g_aux_l[0] >= 0) say("QE_PF_STRIPES", "QE_AUX_LAYERS keeps the blocks one after the other");
        else if (!g_overlap) say("QE_PF_STRIPES", "needs QE_PROMPT_OVERLAP=1");
        else if (x12::g_pf_epi == 2) say("QE_PF_STRIPES", "QE_PF_EPI=2 compares every product");
        else if (g_dense_bf16) say("QE_PF_STRIPES", "QE_DENSE_BF16 replaces its products");
        else if (!pf_own || !g_hc_rows) say("QE_PF_STRIPES", "needs QE_PF_SHARED_OWN and QE_HC_ROWS");
    }
    if (topk2::trial.mode) if (const char* why = topk2::idle()) say("QE_PF_TOPK2", why);
    for (auto* a : {&retile::tall, &retile::wide}) if (a->mode) {
        if (x12::g_pf_heavy) say(a->name, "QE_PF_HEAVY takes its products");
        else if (x12::g_pf_epi == 2) say(a->name, "QE_PF_EPI=2 compares every product");
        else if (g_dense_bf16) say(a->name, "QE_DENSE_BF16 replaces its products");
        else if (a == &retile::tall && x12::g_pf_store) say(a->name, "QE_PF_STORE takes its products");
    }
    if (g_v15) {
        std::string v14;
        for (const char* n : {"QE_PF_HEAVY", "QE_PF_STORE", "QE_PF_ATTN3", "QE_PF_QK16", "QE_PF_ATT_AHEAD", "QE_PF_ATT_PART", "QE_PF_ATT_ROWS"})
            if (const char* e = getenv(n)) if (*e && strcmp(e, "0")) v14 += std::string(v14.empty() ? "" : " ") + n;
        if (!v14.empty() && !g_rank) fprintf(stderr, "rank %d QE_V15: no effect in the layers read in v15 (tails of 1 to 64 rows, PLE, last mixer and draft layer only): %s\n", g_rank, v14.c_str());
    }
}
static const char* v15_refused(const std::string& mode) {
    if (!g_v15) return g_v15_index || g_v15_check || g_v15_dump ? "QE_V15=1 with QE_V15_INDEX, QE_V15_CHECK or QE_V15_DUMP" : nullptr;
    const int chunk = getenv("QE_SCORE_CHUNK") ? atoi(getenv("QE_SCORE_CHUNK")) : 0;
    const struct { bool ok; const char* why; } need[] = {
        {mode == "serve" || ((mode == "score" || mode == "dump") && chunk >= 1024 && chunk % 1024 == 0), "the serve mode, or score and dump with QE_SCORE_CHUNK a multiple of 1024"}, {!(g_v15_check && g_v15_dump), "QE_V15_CHECK and QE_V15_DUMP one at a time"}, {g_world == 2 && !g_no_comm, "two ranks"}, {!g_dense_bf16, "QE_DENSE_BF16=0"}, {!g_hot_path || (!g_v15_check && !g_v15_dump), "QE_HOT_OPTIONS without QE_V15_CHECK and QE_V15_DUMP"}, {!preempt(), "no QE_PREEMPT_PREFILL"},
        {prefill_chunk() >= 1024 && prefill_chunk() % 1024 == 0, "QE_PREFILL_CHUNK a multiple of 1024"},
        {g_gemm_rows <= 64 && g_gemv_rows <= 64, "QE_GEMM_ROWS and QE_GEMV_ROWS up to 64"},
        {x12::g_fast >= 2 && x12::g_fast_rows <= 64 && x12::g_t128 && x12::g_fast_bm == 64 && x12::g_fast_kt == 128, "the default QE_MOE_FAST, QE_MOE_FAST_ROWS, QE_MOE_T128, QE_MOE_FAST_BM and QE_MOE_FAST_KT"},
        {x12::g_pf_epi == 1 && x12::g_pf_fold_all == 1 && x12::g_pf_fold == 1 && !x12::g_pf_res && !x12::fold_fault, "QE_PF_EPI=1, QE_PF_FOLD_ALL=1, QE_PF_FOLD=1 and QE_PF_RES=0"}, {g_prompt_xown == 1 && !g_prompt_own, "QE_PROMPT_XOWN=1 and QE_PROMPT_OWN=0"}, {!g_pf_actfuse, "QE_PF_ACTFUSE=0"},
        {!g_pf_gdn2 && g_gdn_prep, "QE_PF_GDN2=0 and QE_GDN_PREP=1"}, {g_hc_fused && g_hc_finish, "the default QE_HC_FUSED and QE_HC_FINISH"},
        {x12::g_pf_heavy < 2 && x12::g_pf_store < 2 && x12::g_pf_fold < 2 && pf_attn3 < 2 && pf_qk16 < 2 && pf_ahead < 2 && pf_idx2 == 1 && pf_apart < 2 && g_pf_rfuse < 2, "no check mode (2) of a v14 prompt kernel, QE_PF_IDX2=1"},
        {!att_prefix || !*att_prefix, "no QE_ATT_DUMP"},
        {!g_hot_path || mode == "serve", "QE_HOT_OPTIONS in the serve mode only: nothing else reads the requests"},
        {!retile::tall.mode && !retile::wide.mode, "QE_PF_TALL=0 and QE_PF_QOUT=0: their tiles are never launched on the weights of v15"},
        {!(g_v15_dump && retile::stripes.mode), "QE_V15_DUMP without QE_PF_STRIPES: the dump would not hold the products of the tiles"},
    };
    for (auto& n : need) if (!n.ok) return n.why;
    return nullptr;
}

// Host side of the wide certified LM head (kernels and contract: lwide.cuh). Included after sample_batch.
#pragma once
static_assert(LW_MAX <= DMAX_CAP);
struct LwStats {
    unsigned long long steps = 0, rows = 0, overflow = 0, uncertified = 0, checked = 0, next = 1;
    double survivors = 0; int most = 0; long above = 0;  // above: rows over 2000 survivors on this rank
};
static LwStats g_lw_st;
static LWide g_lwb;

// Decided before the step, from the sequences only: the same on both ranks. Every row must have a selection rule the
// filter covers; any other step keeps the full head inside its graph, as today.
static bool lw_rule(const SampleParams& p) {
    return p.temperature <= 0.f || (p.top_k >= 1 && p.top_k <= QC && p.temperature >= 0.05f && p.temperature <= 5.f);
}
static bool lw_rows(int r) {
    return g_lw && g_world == 2 && !g_no_comm && r >= g_lw_min && r <= LW_MAX && r > g_lazy_maxrows && lw_blocks(VL()) <= LW_NB && lw_blocks(VL()) >= LW_AM;
}
static void lw_report(bool now = false) {  // the engine is stopped by a signal: print at 1, 2, 4, ... steps
    auto& c = g_lw_st;
    if (!now && c.steps < c.next) return;
    while (c.next <= c.steps) c.next *= 2;
    const double n = std::max<unsigned long long>(1, c.rows);
    fprintf(stderr, "rank %d LAZY_WIDE steps=%llu rows=%llu survivors mean=%.1f max=%d over2000=%.4f fallback overflow=%llu uncertified=%llu checked_rows=%llu\n",
            g_rank, c.steps, c.rows, c.survivors / n, c.most, c.above / n, c.overflow, c.uncertified, c.checked);
}
// The head of run_layers for r rows, outside its graph.
static void lw_full(const Scratch& s, int r, float* out, cudaStream_t st) {
    WideStep step(r > 128 && r <= g_wide_rows ? g_wide_fix : 0);
    gemv(g_model->lm_head, s.u, H, out, VL(), VL(), H, r, st);
}
// QE_LAZY_WIDE=2: full head by gemv, then on both ranks: every kept logit bit for bit, every dropped token below the
// threshold, every logit below its upper value, the anchors bit for bit, at least k full logits at or above the
// threshold over both ranks, and the k selected (value, token) pairs bit for bit. One exchange: both ranks stop.
static void lw_check(const Scratch& s, const LWide& w, int r, int am, const std::vector<SampleParams>& sp, const SampleParams* d_sp, const int* k,
                     int kept, const float* gathered, cudaStream_t st) {
    static float *full = nullptr, *rec = nullptr, *both = nullptr; static SparseKey* keys = nullptr;
    constexpr int most = 8 + 68 * LW_MAX;
    if (!full) { full = dalloc<float>((size_t)LW_MAX * VL()); rec = dalloc<float>(most); both = dalloc<float>(2 * most); keys = dalloc<SparseKey>((size_t)LW_MAX * DENSE_CH * 32); }
    lw_full(s, r, full, st);
    // record of a rank: [8] counts, [r] logits reaching the threshold, [r] thresholds, [r][2] argmax, [r][64] 32 best
    const int n = 8 + 68 * r;
    int* bad = reinterpret_cast<int*>(rec); float *thr = rec + 8 + r, *top1 = thr + r, *top32 = top1 + 2 * r;
    CK(cudaMemsetAsync(rec, 0, (size_t)n * 4, st));
    CK(cudaMemcpyAsync(bad + 7, &kept, 4, cudaMemcpyHostToDevice, st));
    k_lw_check<<<(VL() + 255) / 256, 256, 0, st>>>(s.logits, full, VL(), VL(), r, w.ub, 8 * lw_tiles(r), w.thr, bad, bad + 8);
    k_lw_check_anchor<<<16, 256, 0, st>>>(w.xa + (size_t)g_rank * r * am, w.anch, r * am, am, full, VL(), bad);
    CK(cudaMemcpyAsync(thr, w.thr, (size_t)r * 4, cudaMemcpyDeviceToDevice, st));
    k_argmax_local<<<r, 1024, 0, st>>>(full, VL(), g_rank * VL(), top1);
    dense32_part<<<dim3(DENSE_CH, r), 256, 0, st>>>(full, VL(), g_rank * VL(), d_sp, keys);
    dense32_merge<<<r, 256, 0, st>>>(keys, d_sp, g_rank * VL(), top32);
    NC(ncclAllGather(rec, both, n, ncclFloat, g_comm, st));
    std::vector<float> h((size_t)2 * n), g((size_t)2 * (r + 1) * 64);
    CK(cudaMemcpyAsync(h.data(), both, h.size() * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(g.data(), gathered, g.size() * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    bool ok = true;
    for (int q = 0; q < 2; q++) {
        int b[8]; memcpy(b, &h[(size_t)q * n], 32);
        if (!b[0] && !b[1] && !b[2] && !b[4] && b[3] == b[7]) continue;
        ok = false;
        fprintf(stderr, "rank %d QE_LAZY_WIDE CHECK FAILED on rank %d: %d kept logits with other bits, %d dropped tokens at or above the threshold, "
                "%d logits above their bound, %d anchors with other bits, %d kept of %d listed (e.g. row %d, local token %d)\n",
                g_rank, q, b[0], b[1], b[2], b[4], b[3], b[7], b[5], b[6]);
    }
    int few = 0, unequal = 0, pairs = 0, row = 0;
    for (int t = 0; t < r; t++) {
        const float *a = &h[0], *b = &h[n]; int c[2]; memcpy(c, a + 8 + t, 4); memcpy(c + 1, b + 8 + t, 4);
        const bool greedy = sp[t].temperature <= 0.f;
        float mine[2 * QC], ref[2 * QC];
        lw_merge_pairs(&g[(size_t)t * 64], &g[(size_t)(r + 1 + t) * 64], k[t], greedy, mine);
        const size_t at = greedy ? 8 + 2 * r + 2 * t : 8 + 4 * r + 64 * t;
        lw_merge_pairs(a + at, b + at, k[t], greedy, ref);
        const bool f = c[0] + c[1] < k[t], u = memcmp(a + 8 + r + t, b + 8 + r + t, 4) != 0, p = memcmp(mine, ref, (size_t)k[t] * 8) != 0;
        few += f; unequal += u; pairs += p; if (f || u || p) row = t;
    }
    if (few || unequal || pairs) {
        ok = false;
        fprintf(stderr, "rank %d QE_LAZY_WIDE CHECK FAILED: %d rows whose threshold is above the k-th full logit, %d rows with two thresholds, "
                "%d rows whose k best (value, token) differ from the full head (e.g. row %d of %d, k = %d)\n", g_rank, few, unequal, pairs, row, r, k[row]);
    }
    if (!ok) { fflush(stderr); _exit(3); }
    g_lw_st.checked += r;
    CK(cudaMemcpyAsync(s.logits, full, (size_t)r * VL() * 4, cudaMemcpyDeviceToDevice, st));  // for today's selection
}
// QE_LAZY_WIDE_DUMP=FILE: activations of 768 rows, one wide step in 40 (bf16, 2048 per row), for bench/lwide_bench.cu.
static void lw_dump(const Scratch& s, int r, cudaStream_t st) {
    static const char* path = getenv("QE_LAZY_WIDE_DUMP"); static FILE* f = nullptr; static int left = 768;
    if (!path || !*path || g_rank || left <= 0) return;
    static long steps = 0;
    if (steps++ % 40) return;  // one wide step in 40: the file covers several minutes and both kinds of text
    if (!f && !(f = fopen(path, "wb"))) { fprintf(stderr, "QE_LAZY_WIDE_DUMP: cannot write %s\n", path); left = 0; return; }
    std::vector<uint16_t> h((size_t)r * H);
    CK(cudaMemcpyAsync(h.data(), s.u, h.size() * 2, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
    const int n = std::min(r, left);
    fwrite(h.data(), 2, (size_t)n * H, f); left -= n;
    if (left <= 0) fclose(f); else fflush(f);
}

// Tokens of rows 0 .. r-1 of a step run with s.wide: greedy[t], and drawn[t] = {token, accepted} as sample_batch.
// False: this step is not served by the filter (a full list, or activations out of the certified range, on either
// rank). s.logits then holds the full head on both ranks and the caller runs today's selection.
static bool lw_select(Scratch& s, int r, const std::vector<SampleParams>& sp, const std::vector<int>& drafts, const std::vector<int>& pos,
                      const QD* qd, std::vector<int>& greedy, std::vector<std::pair<int, int>>& drawn, cudaStream_t st) {
    static int *d_int = nullptr, *h_int = nullptr; static SampleParams *d_sp = nullptr, *h_sp = nullptr;
    static float* gathered = nullptr;
    LWide& w = g_lwb; const Model& m = *g_model;
    if (!d_int) {
        CK(cudaMalloc(&d_int, (4 * LW_MAX + 2) * 4)); CK(cudaMallocHost(&h_int, (6 * LW_MAX + 8) * 4));
        CK(cudaMalloc(&d_sp, LW_MAX * sizeof(SampleParams))); CK(cudaMallocHost(&h_sp, LW_MAX * sizeof(SampleParams)));
        gathered = dalloc<float>((size_t)2 * (LW_MAX + 1) * 64);
        lw_alloc(w, VL(), g_lw_cap); w.E = m.lw_E; w.G = m.lw_G;
    }
    // d_int: [2 r + 2] results and statuses, then drafts and positions; h_int: its image, then the ranks k, then counts
    int *h_dr = h_int + 2 * LW_MAX + 2, *h_ps = h_dr + LW_MAX, *h_k = h_ps + LW_MAX, *h_cnt = h_k + LW_MAX;
    int kmax = 1; bool any_drawn = false;
    for (int t = 0; t < r; t++) {
        h_dr[t] = drafts[t]; h_ps[t] = pos[t]; h_sp[t] = sp[t];
        h_k[t] = sp[t].temperature <= 0.f ? 1 : sp[t].top_k; kmax = std::max(kmax, h_k[t]); any_drawn |= sp[t].temperature > 0.f;
    }
    int *d_dr = d_int + 2 * LW_MAX + 2, *d_ps = d_dr + LW_MAX;
    CK(cudaMemcpyAsync(d_dr, h_dr, 2 * LW_MAX * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(w.rk, h_k, r * 4, cudaMemcpyHostToDevice, st));
    if (g_lw == 2 && g_lw_fault == 3) {  // test: the (k-1)-th best anchor as threshold, for the rows with k > 1
        std::vector<int> high(h_k, h_k + r); for (int& k : high) k = std::max(1, k - 1);
        CK(cudaMemcpyAsync(w.rk, high.data(), r * 4, cudaMemcpyHostToDevice, st)); CK(cudaStreamSynchronize(st));
    }
    CK(cudaMemcpyAsync(d_sp, h_sp, r * sizeof(SampleParams), cudaMemcpyHostToDevice, st));
    const bool hq = upload_q(qd, r, st);
    lw_dump(s, r, st);
    if (g_lw == 2) CK(cudaMemsetAsync(s.logits, 0xFF, (size_t)r * VL() * 4, st));

    const int am = 2 * kmax + 2, own = r * am, nx = (2 * own + 7) & ~7;
    CK(cudaMemsetAsync(w.xa, 0, (size_t)nx * 4, st));
    lw_filter(w, m.head6, m.lm_head, s.u, r, am, (size_t)g_rank * own, g_lw == 2 && g_lw_fault == 1 ? 0.02f : 1.f, st);
    sum_peer(w.xa, nx, st);  // each rank's part + zeros
    lw_finish(w, m.lm_head, s.u, r, am, 2, g_rank * VL(), d_sp, s.logits, g_lw == 2 && g_lw_fault == 2, st);
    NC(ncclAllGather(w.pairs, gathered, (size_t)(r + 1) * 64, ncclFloat, g_comm, st));
    // sparse_pick counts the drafts in g_sstat. When today's selection runs after it, its counts are taken back.
    static float *stat = nullptr, *stat0 = nullptr;
    if (!stat) { CK(cudaGetSymbolAddress((void**)&stat, g_sstat)); stat0 = dalloc<float>(4); }
    const bool counted = any_drawn && std::any_of(drafts.begin(), drafts.begin() + r, [](int d) { return d >= 0; });
    auto uncount = [&] { if (counted) CK(cudaMemcpyAsync(stat, stat0, 16, cudaMemcpyDeviceToDevice, st)); };
    if (counted) CK(cudaMemcpyAsync(stat0, stat, 16, cudaMemcpyDeviceToDevice, st));
    if (any_drawn)
        sparse_pick<<<r, 64, 0, st>>>(gathered, r + 1, d_sp, d_dr, d_ps, d_int, hq ? g_qn : nullptr, hq ? g_qt : nullptr, hq ? g_qp : nullptr, g_coupled == 1);
    k_lw_finish<<<1, 256, 0, st>>>(gathered, r, d_sp, d_int);
    CK(cudaMemcpyAsync(h_int, d_int, (2 * r + 2) * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(h_cnt, w.cnt, (r + 2) * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));

    // Both statuses come from the same gathered bytes: both ranks take the same branch.
    const int status = h_int[2 * r] | h_int[2 * r + 1];
    auto& c = g_lw_st;
    c.steps++;
    if (status) {
        c.overflow += (status & LW_OVERFLOW) != 0; c.uncertified += (status & LW_UNCERTIFIED) != 0;
        uncount();
        lw_full(s, r, s.logits, st);
        lw_report();
        return false;
    }
    long kept = 0;
    for (int t = 0; t < r; t++) { const int n = h_cnt[2 + t]; kept += n; c.most = std::max(c.most, n); c.above += n > 2000; }
    c.rows += r; c.survivors += double(kept);
    greedy.assign(r, 0); drawn.resize(r);
    for (int t = 0; t < r; t++) { greedy[t] = h_int[2 * t]; drawn[t] = {h_int[2 * t], h_int[2 * t + 1]}; }
    if (g_lw == 2) {
        lw_check(s, w, r, am, sp, d_sp, h_k, (int)kept, gathered, st);
        uncount();
        std::vector<int> g2; std::vector<std::pair<int, int>> d2;
        if (std::any_of(sp.begin(), sp.end(), [](const SampleParams& p) { return p.temperature <= 0.f; })) g2 = next_tokens(s, 0, r, st);
        if (any_drawn) d2 = sample_batch(s, r, sp, drafts, pos, st, qd, false);
        for (int t = 0; t < r; t++) {
            const bool g = sp[t].temperature <= 0.f;
            if (g ? greedy[t] != g2[t] : drawn[t] != d2[t]) {
                fprintf(stderr, "rank %d QE_LAZY_WIDE CHECK FAILED: row %d of %d (%s) gives %d/%d, full head %d/%d\n", g_rank, t, r, g ? "greedy" : "sampled",
                        drawn[t].first, drawn[t].second, g ? g2[t] : d2[t].first, g ? 0 : d2[t].second);
                fflush(stderr); _exit(3);
            }
        }
    }
    lw_report();
    return true;
}

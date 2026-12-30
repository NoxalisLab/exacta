// ---------------------------------------------------------------------------------------------
// Common prompt pass: engine side of prompt_pass.cuh (included by serve.cuh).
// The first admission of the pass runs the target for all members, then every admission consumes its own rows of S and xn:
// final mixer, head, MTP cache, prefix state, in the order and with the chunks it would have alone.
// ---------------------------------------------------------------------------------------------
#pragma once

static_assert(PASS_SEGMENTS <= BMAX, "a pass holds more sequences than a step"); static int common_room(const Scratch& ps) { return std::min(PASS_ROWS, std::max(ps.T, g_pack_cap) - PASS_RESERVE); }
// Anything that is not the served prompt path keeps one pass per prompt. The reason is printed once.
static const char* common_blocker(const Scratch& ps, int cap, int skip, int late, int comm2) {
    return !g_pack_cap || cap < 2 * PASS_BLOCK ? "PromptPack is off or its scratch is too small"
        : !g_xc_on || !skip || !g_sat_mtp || g_sat_rows < 2 ? "needs QE_PREFIX_CACHE, QE_PROMPT_SKIP and QE_SAT_MTP"
        : !ps.prompt || ps.T < PASS_BLOCK || !pf_overlap(ps, 2 * PASS_BLOCK) || !g_exchange || !g_hc_rows ? "needs the block overlap path"
        : g_gdn_pipe != 1 || !g_gdn_prep || !g_prompt_xown || g_prompt_own ? "needs QE_GDN_PIPE=1, QE_GDN_PREP and QE_PROMPT_XOWN"
        : pf_apart || pf_sp || late || comm2 ? "QE_PF_APART_BLK, S_PIPE, LATE_WAIT and COMM2 are not supported"
        : pf_own == 2 ? "QE_PF_SHARED_OWN=2 compares with a reference that takes every 1024 rows for a full block"
        : nullptr;
}
static const char* short_refused(int common, int skip, int late, int comm2) {
    if (!common || !g_pf) return "needs QE_COMMON_PASS=1 or 2 and prompt scratch in serve mode";
    return common_blocker(*g_pf, common_room(*g_pf), skip, late, comm2);
}
static bool common_ready(const Scratch& ps, int cap) {
    const char* why = common_blocker(ps, cap, g_skip_mid, pf_late, pf_comm2);
    static bool said = false;
    if (why && !said) { said = true; fprintf(stderr, "rank %d COMMON_PASS inactive: %s\n", g_rank, why); }
    return !why;
}

const Seq* PromptPack::line(size_t j) {
    if (seen.size() < lines.size()) seen.resize(lines.size());
    if (!seen[j]) {
        seen[j].reset(new Seq); std::string err;
        if (!parse_gen(lines[j], *seen[j], err)) seen[j]->prompt.clear();
    }
    return seen[j].get();
}

// Both ranks build the table on their own from the same lines and caches. A difference would mix rows of two prompts or
// block the exchanges, so rank 0 sends its digest on the control connection before the first exchange.
static void pass_agree(uint64_t h) {
    if (g_common_fault == 4 && g_common_pass == 2 && g_rank == 1) h ^= 1;
    if (g_ctrl < 0) return;
    char b[40]; snprintf(b, sizeof b, "PASS %016llx", (unsigned long long)h);
    if (g_rank == 0) { write_all(g_ctrl, std::string(b) + "\n"); return; }
    std::string l;
    if (g_ctrl_in && g_ctrl_in->next(l, -1) && l == b) return;
    fprintf(stderr, "rank %d COMMON_PASS FATAL: table '%s' here, '%s' on rank 0\n", g_rank, b, l.c_str());
    fflush(stderr); _exit(1);
}

static void common_report() {
    static unsigned long long next = 1;
    const auto& r = g_common_run;
    if (r.passes < next) return;
    while (next <= r.passes) next *= 2;
    fprintf(stderr, "rank %d COMMON_PASS passes=%llu members=%llu resumed=%llu blocks=%llu tails=%llu shared=%llu rows=%llu checked=%llu\n",
            g_rank, r.passes, r.members, r.resumed, r.blocks, r.tails, r.shared, r.rows, r.checked);
}

// ---- check (QE_COMMON_PASS=2): the rows of the pass, kept before the admissions overwrite them
static struct { bf16 *S = nullptr, *xn = nullptr; PassTable t; } g_cc;
__global__ void k_pass_digest(const unsigned short* a, size_t n, unsigned long long seed, unsigned long long* out) {
    unsigned long long h = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        unsigned long long z = (seed + i) * 0x9e3779b97f4a7c15ull ^ (a[i] + 1ull) * 0xd6e8feb86659fd93ull;
        z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull; z = (z ^ z >> 27) * 0x94d049bb133111ebull;
        h += z ^ z >> 31;
    }
    atomicAdd(out, h);
}
using PassRanges = std::vector<std::pair<const void*, size_t>>;
static void pass_state(PassRanges& v, const PromptBufs& b, int L) {  // everything a slot keeps of L tokens
    v.push_back({b.ple, size_t(9) * HH * 2});
    for (int l = 0; l <= NL; ++l) {
        if (b.kv[l]) {
            v.push_back({b.kv[l], size_t(L) * NKV() * 512 * 2});
            v.push_back({b.kraw[l], size_t(L) * IDX_D * 2});
            if (L >= IDX_R) v.push_back({b.kc[l], size_t(L / IDX_R) * IDX_D * 2});
        }
        if (l < NL && b.gdn[l]) {
            v.push_back({b.gdn[l], size_t(VH()) * 128 * 128 * 4});
            v.push_back({b.gconv[l], size_t(3) * GCH() * 2});
        }
    }
}
// Sequences outside the pass and cache entries: a pass must leave them as they are.
static unsigned long long pass_others(State& state, const std::vector<PassMember>& members, cudaStream_t st) {
    static unsigned long long* sum = nullptr;
    if (!sum) CK(cudaMalloc(&sum, 8));
    PassRanges v;
    for (int k = 0; k < NSLOT; ++k) {
        if (state.tokens[k].empty() || std::any_of(members.begin(), members.end(), [&](const PassMember& g) { return g.slot == k; })) continue;
        pass_state(v, slot_bufs(state, k), (int)state.tokens[k].size());
        // QE_GDN_DEFER: the records of a slot are part of its state, a pass must not touch them either.
        if (g_gdn_defer_on) for (int l = 0; l < NL; ++l) if (state.gdn[l]) for (int j = 0; j < state.pending[k]; ++j) {
            const GdnLog& g = state.updates[l];
            v.push_back({g.data + snap_base(k, g.depth) * g.pitch + size_t(j) * g.step, size_t(VH()) * 4 * GdnLog::words * 4});
        }
    }
    for (auto* pool : {&g_pc, &g_xc}) for (auto& e : *pool) if (e.used) pass_state(v, e.b, e.B ? e.B : (int)e.prompt.size());
    CK(cudaMemsetAsync(sum, 0, 8, st));
    unsigned long long at = 0, h = 0;
    for (const auto& r : v) { k_pass_digest<<<256, 256, 0, st>>>((const unsigned short*)r.first, r.second / 2, at, sum); at += r.second / 2; }
    CK(cudaMemcpyAsync(&h, sum, 8, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    return h;
}
static void fault_applied(int changed, const PassTable& t) {  // a pass without this line tested nothing
    if (changed) fprintf(stderr, "rank %d COMMON_FAULT %d applied, changed=%d blocks=%zu members=%zu\n",
                         g_rank, g_common_fault, changed, t.blocks.size(), t.members.size());
}
static void pass_fatal(const char* what) {
    fprintf(stderr, "rank %d COMMON_PASS FAILED: %s\n", g_rank, what); fflush(stderr); _exit(pour == 2 ? 3 : 1);
}

static void pour_injected() {
    pour_applied = true;
    fprintf(stderr, "rank %d PASS_POUR_FAULT %d applied\n", g_rank, pour_fault);
}

// Tries to start a common pass with the prompt being admitted (tokens [start, end) to compute) and the ones after it.
bool PromptPack::common_pass(const Model& m, State& state, Scratch& ps, const std::vector<int>& p, int start, cudaStream_t st) {
    const int room = common_room(ps);
    if (!common_ready(ps, room) || start % PASS_BLOCK || (int)state.tokens[state.cur].size() != start) return false;
    std::vector<PassMember> who{{state.cur, start, (int)p.size()}};
    std::vector<const std::vector<int>*> text{&p};
    std::vector<PassItem> w{pass_item(start, (int)p.size(), room)};
    const PEntry* from[64] = {};  // prefix of each follower
    const bool resume = parts[i].more;
    if (!w[0].ok && (!pour || w[0].rows <= room)) return false;
    for (size_t j = i + 1; j < lines.size() && j - i <= slots.size() && w.size() < 64; ++j) {
        const auto& b = line(j)->prompt;
        bool ok = !b.empty() && !pc_find(b, false);
        for (const auto* a : text) ok = ok && !pack_conflict(*a, b);  // a copy of an earlier member, or it needs its result
        const PEntry* e = ok && g_xc_on ? xc_find(b, false, slots[slots.size() - (j - i)]) : nullptr;
        w.push_back(ok ? pass_item(e ? e->B : 0, (int)b.size(), room) : PassItem{});
        if (!w.back().ok && (!pour || w.back().rows <= room)) break;
        // A pop per admission: the slot admission j will get if no sequence ends before it.
        from[text.size()] = e;
        who.push_back({slots[slots.size() - (j - i)], e ? e->B : 0, (int)b.size()});
        text.push_back(&b);
        if (!w.back().ok) break;
    }
    const int join_room = g_pass_join_short ? room : 0;
    const int chunk = pour ? ps.T / PASS_BLOCK * PASS_BLOCK : 0;
    const int n = pass_plan(who, w, int(lines.size() / 2 + 1) - int(i), g_ttft_sched, room, join_room, chunk, resume);
    if (!n || (!resume && n == 1 && w[0].entries < 2)) return false;
    who.resize(n);
    const int L = (int)text[n-1]->size();
    const int whole = who.back().len < L ? L : 0;
    PassTable t = pass_build(who, true, join_room, whole);
    if (const char* err = pass_verify(t, join_room, whole)) pass_fatal(err);
    pass_agree(t.digest(g_pass_join_short, whole));

    if (resume && n > 1 && !whole) ++pour_saved;
    // A one-block singleton used to run its short tail separately.
    const int single = resume ? 1 : 0;
    if (pour && n - !!whole == single + 1 && w[single].entries == 1 && who[single].len - who[single].start > PASS_BLOCK &&
        t.row_of(single, who[single].len - 1) >= 0) ++pour_saved;
    const auto begin = std::chrono::steady_clock::now();
    const bool check = g_common_pass == 2;
    for (int k = 1; k < n; ++k) {
        if (g_slot_keep && who[k].start) {
            PEntry* e = xc_find(*text[k], true, who[k].slot);
            if (e != from[k] || e->B != who[k].start) pass_fatal("prefix entry");
            slot_keep::restore(state, who[k].slot, *e, *text[k], st);
            continue;
        }
        reset_slot(state, who[k].slot);
        if (!who[k].start) continue;
        PEntry* e = xc_find(*text[k]);  // same entry, now counted as used
        if (e != from[k] || e->B != who[k].start) pass_fatal("prefix entry");
        copy_prompt(slot_bufs(state, who[k].slot), e->b, e->B, st);
        state.tokens[who[k].slot].assign(text[k]->begin(), text[k]->begin() + e->B);
    }
    // Publish only after every follower has read its source.
    if (g_slot_keep) for (int k = 1; k < n; ++k) if (who[k].start)
        slot_keep::fallback(state, who[k].slot, *text[k], who[k].start, st);
    if (whole && pour_fault && !pour_applied) {
        const auto& a = who.back();
        gdn_settle(state, a.slot, st);
        if (pour_fault == 1) copy_boundary(tail_snapshot(state, a.slot), slot_bufs(state, a.slot), st);
        if (pour_fault == 3) {
            auto short_pass = who;
            if ((short_pass.back().len -= PASS_BLOCK) == a.start) short_pass.pop_back();
            t = pass_build(short_pass, true, join_room);
            pour_injected();
        }
    }
    const unsigned long long before = check ? pass_others(state, who, st) : 0;
    if (check) {  // errors the replay must report
        if (g_common_fault == 1) fault_applied(pass_fault_plan(t), t);
        g_pass_nohist = g_common_fault == 2;
        g_pass_nohist_ids = 0;
        if (g_common_fault == 3) fault_applied(pass_fault_cut(t, pf_can_save), t);
    }
    std::vector<SegIn> segs;
    for (const auto& e : t.entries) segs.push_back({e.slot, text[e.member]->data() + e.pos, e.rows, e.pos});
    Scratch batch = ps;
    batch.T = room;
    batch.S += size_t(PASS_RESERVE) * HH;
    batch.xn += size_t(PASS_RESERVE) * HH;
    batch.no_out = true;       // final mixer and head: at each admission, on the member's rows
    batch.multi_block = true;  // the block path even for tails alone
    batch.pack_cuts = t.cut.data();
    g_pass_seen.clear();
    g_pass = &t;
    ShortPlan narrow(t.rows <= 64 ? PASS_SHORT : 0);  // whole short prompts only: the launches of the whole pass (experts) follow the plan too
    pass_trace::prompt(st, [&] { return pass_trace::common(t); },
        [&] { forward(m, state, batch, segs, st); });
    g_pass = nullptr;
    if (g_pass_nohist) fault_applied(g_pass_nohist_ids, t);
    g_pass_nohist = false;
    uint32_t want = 0;
    for (size_t b = t.full / PASS_BLOCK; b < t.blocks.size(); ++b) want |= 1u << b;
    if (want && g_pass_seen.empty()) pass_fatal("no dense launch of a tail");
    for (const auto& x : g_pass_seen) if (x.second != want) pass_fatal("a tail misses a dense launch");
    if (check) {
        if (whole && int(state.tokens[who.back().slot].size()) != who.back().len)
            pass_fatal("PASS_POUR missing block");
        if (pass_others(state, who, st) != before) pass_fatal("a state outside the pass changed");
        const size_t all = size_t(PASS_ROWS) * HH, used = size_t(t.rows) * HH * 2;
        if (!g_cc.S) { CK(cudaMalloc(&g_cc.S, all * 2)); CK(cudaMalloc(&g_cc.xn, all * 2)); }
        auto damage = [&](const PassEntry& e) { CK(cudaMemsetAsync(batch.S + (size_t(e.row) + e.rows - 1) * HH + 5, 0x3c, 2, st)); fault_applied(1, t); };
        if (g_common_fault == 5) damage(t.entries.back());
        CK(cudaMemcpyAsync(g_cc.S, batch.S, used, cudaMemcpyDeviceToDevice, st)); mtp_half::complete_as(g_cc.S, batch.S, t.full, st);
        CK(cudaMemcpyAsync(g_cc.xn, batch.xn, used, cudaMemcpyDeviceToDevice, st));
        g_cc.t = t;
        // a row of the last member, damaged between the pass and its admission
        if (g_common_fault == 6 && n > 1) for (const auto& e : t.entries) if (e.member == n - 1) { damage(e); break; }
    }
    for (int k = 0; k < n; ++k) {
        auto& a = parts[i + k];
        const PassShape s = pass_shape(who[k].start, who[k].len);
        if (!k && resume) --pour_saved;
        else {
            a = Part{};
            a.origin = who[k].start;
            a.begin = begin;
            if (whole && k == n-1) {
                ++pour_cut;
                pour_saved += pass_alone(whole - a.origin, chunk) - !k;
            }
        }
        a.more = whole && k == n-1;
        a.slot = who[k].slot; a.common = true;
        a.start = who[k].start;
        a.row = s.full ? t.row_of(k, a.start) : 0;
        a.tail_row = t.row_of(k, a.start + s.full);
        a.end = a.tail_row < 0 ? a.start + s.full : who[k].len;
        if (!k && resume && !a.more && a.end < who[k].len) --pour_saved;
        const int tail = who[k].len - a.start - s.full;
        if (join_room && tail > 64 && tail <= PASS_SHORT)
            ++(a.tail_row < 0 ? g_common_run.short_left : g_common_run.short_joined);
        const int Bx = (who[k].len - 1) / PASS_BLOCK * PASS_BLOCK;
        a.cut = !a.more && Bx > a.start && Bx < a.end ? Bx : 0;
        if (k || !resume) g_common_run.resumed += a.start > 0;
    }
    auto& r = g_common_run;
    ++r.passes; r.members += n; r.blocks += t.blocks.size(); r.rows += t.rows;
    if (t.shorts) {
        auto& b = g_brief_run;
        ++b.passes; b.rows = std::max(b.rows, t.short_rows); b.most = std::max(b.most, t.shorts);
        for (const auto& a : who) b.grouped += short_plan(a.start, a.len) != 0;
    }
    r.tails += t.entries.size() - t.full / PASS_BLOCK; r.shared += t.entries.size() - t.blocks.size();
    common_report();
    return true;
}

// QE_PASS_SHORT: the tokens of a short prompt at the front of a prompt of 65 to 128 tokens, read alone with the option off. Nothing of the option
// runs: its rows, caches and logits are the reference of what the option must give. The draft layer is left out: it reads the next token.
static void brief_natural(const Model& m, State& state, Scratch& s, const std::vector<int>& prompt, int member, const unsigned char* saved, const PassRanges& ranges, cudaStream_t st) {
    const int L = (int)prompt.size(), most = g_pass_shorts;
    std::vector<int> longer(prompt);
    for (int i = 0, n = 65 + L * 7 % 64; (int)longer.size() < n; ++i) longer.push_back(prompt[size_t(i * 5 + 3) % L]);
    int row = -1;
    for (const auto& e : g_cc.t.entries) if (e.member == member) row = e.row;
    int seen = 0;
    g_hidden_tap = [&](int pos, int n, const bf16* h) {
        if (pos || n < L) return;
        xc_cmp(h, g_cc.S + size_t(row) * HH, size_t(L) * HH * 2, st); seen += L;
    };
    auto* pack = g_pack; const int skip = g_skip_mid; std::vector<int> d; SampleParams greedy{0.f, 0, 1.f, 0};
    g_pack = nullptr; g_skip_mid = 0; g_pass_shorts = 0;
    prefill_prompt(m, state, s, longer, 0, greedy, d, st, nullptr, [&](int) {  // before the draft layer uses the buffers: the logits of the last token of the short prompt
        Scratch& ps = *g_pf;
        gemv(m.lm_head, ps.u + size_t(L - 1) * H, H, ps.logits, VL(), VL(), H, 1, st);
        xc_cmp(saved, ps.logits, (size_t)VL() * 4, st); ++seen;  // the first range is g_tlog
    });
    g_pack = pack; g_skip_mid = skip; g_pass_shorts = most; g_hidden_tap = nullptr;
    if (seen != L + 1) pass_fatal("PASS_SHORT: nothing compared with the longer prompt");
    const PromptBufs b = slot_bufs(state, state.cur);
    size_t off = 0; int caches = 0;
    for (const auto& r : ranges) {
        for (int l = 0; l < NL; ++l) if (b.kv[l] && (r.first == b.kv[l] || r.first == b.kraw[l] || r.first == b.kc[l])) { xc_cmp(saved + off, r.first, r.second, st); ++caches; }
        off += r.second;
    }
    if (!caches) pass_fatal("PASS_SHORT: no cache compared");
    ++g_brief_run.natural;
}

// The admitted member against the same prompt computed alone from position 0 in the same slot, one chunk after the other,
// without the prefix cache, the packs or the joined tail: caches and recurrent states, state kept for the prefix cache,
// every hidden row the pass produced, last logits, first token, drafts.
static void common_check(const Model& m, State& state, Scratch& s, const Seq& q, int K, cudaStream_t st) {
    const int L = (int)q.prompt.size(), slot = q.slot, Bx = (L - 1) / PASS_BLOCK * PASS_BLOCK, last = L - Bx;
    const auto part = g_pack->parts[g_pack->i];
    int member = -1;
    for (size_t k = 0; k < g_cc.t.members.size(); ++k) if (g_cc.t.members[k].slot == part.slot) member = (int)k;
    if (member < 0) pass_fatal("unknown member");
    gdn_settle(state, slot, st);
    const bool rest = q.pf.pos > q.cached;  // QE_SERIES_SPLIT: it stopped there; the state at Bx is then staged when it starts again
    const bool staged = (Bx > part.origin || (rest && q.pf.pos == Bx)) && pf_can_save(Bx);
    PassRanges ranges;
    ranges.push_back({g_tlog, (size_t)VL() * 4});
    ranges.push_back({g_hbuf, (size_t)last * HH * 2});
    if (s.sat_prompt) ranges.push_back({s.sat_prompt + (size_t)slot * HH, HH * 2});
    if (staged) {
        ranges.push_back({g_xs.ple, size_t(9) * HH * 2});
        for (int l = 0; l < NL; ++l) if (g_xs.gdn[l]) {
            ranges.push_back({g_xs.gdn[l], size_t(VH()) * 128 * 128 * 4});
            ranges.push_back({g_xs.gconv[l], size_t(3) * GCH() * 2});
        }
    }
    pass_state(ranges, slot_bufs(state, slot), L);
    size_t bytes = 0, off = 0;
    for (const auto& r : ranges) bytes += r.second;
    unsigned char* saved = nullptr;
    CK(cudaMalloc(&saved, bytes));
    for (const auto& r : ranges) { CK(cudaMemcpyAsync(saved + off, r.first, r.second, cudaMemcpyDeviceToDevice, st)); off += r.second; }
    auto valid = [&](bool xs) {
        return state.cur == slot && state.src[slot] == -1 && state.tokens[slot] == q.prompt && g_tlog_T == last &&
               g_xs_valid == xs && (!xs || (g_xs_B == Bx && g_xs_prompt.size() == size_t(Bx + 1) &&
               std::equal(g_xs_prompt.begin(), g_xs_prompt.end(), q.prompt.begin())));
    };
    const bool before = valid(staged);
    const int row = g_tlog_row;
    if (!g_xc_bad) CK(cudaMalloc(&g_xc_bad, 8));
    CK(cudaMemsetAsync(g_xc_bad, 0, 8, st));
    // different words, host differences, live rows: summed over the ranks so that both stop
    static unsigned long long* counts = nullptr;
    if (!counts) CK(cudaMalloc(&counts, 32));
    // The rows the next admissions will read must still be those the pass wrote: compared before the replay and before the
    // copy is put back below, or this check would repair what it has to report. With QE_MTP_HALF the rows of a full block that this
    // machine reads are its own 512: the other machine compares the others, the counts are summed.
    mtp_half::Keep_blocks blocks; size_t live_here = 0, live_all = 0;
    for (const auto& e : g_cc.t.entries) if (e.member > member) {
        const size_t at = size_t(e.row) * HH, live = size_t(PASS_RESERVE) * HH + at, n = size_t(e.rows) * HH * 2, own = mtp_half::by_halves(g_pf->S + live) ? size_t(512) * HH : 0;
        live_all += e.rows; live_here += own ? 512 : e.rows; if (own) x12::require(e.rows == PASS_BLOCK && e.row % PASS_BLOCK == 0, "QE_MTP_HALF: an entry of a full block");
        xc_cmp(g_pf->S + live + own * g_rank, g_cc.S + at + own * g_rank, own ? own * 2 : n, st);
        xc_cmp(g_pf->xn + live, g_cc.xn + at, n, st);
    }
    CK(cudaMemcpyAsync(counts + 2, g_xc_bad, 8, cudaMemcpyDeviceToDevice, st));
    if (short_plan(0, L)) brief_natural(m, state, s, q.prompt, member, saved, ranges, st);
    CK(cudaMemcpyAsync(counts + 3, g_xc_bad, 8, cudaMemcpyDeviceToDevice, st));  // live rows and those
    int compared = 0;
    auto* prior = g_pack->prior;
    g_hidden_tap = [&](int pos, int n, const bf16* h) {
        const int lo = std::max(pos, part.origin), hi = std::min(pos + n, part.start);
        if (lo < hi) {
            xc_cmp(h + size_t(lo - pos) * HH, prior + size_t(lo - part.origin) * HH, size_t(hi - lo) * HH * 2, st);
            compared += hi - lo;
        }
        for (const auto& e : g_cc.t.entries) if (e.member == member) {
            const int a = std::max(pos, e.pos), b = std::min(pos + n, e.pos + e.rows);
            if (a >= b) continue;
            xc_cmp(h + size_t(a - pos) * HH, g_cc.S + size_t(e.row + a - e.pos) * HH, size_t(b - a) * HH * 2, st);
            compared += b - a;
        }
    };
    auto* pack = g_pack;
    const int skip = g_skip_mid;
    g_pack = nullptr;
    g_skip_mid = 0;  // every output of every chunk; also turns the joined tail off
    std::vector<int> d;
    const int x = prefill_prompt(m, state, s, q.prompt, K, q.sp, d, st);
    g_skip_mid = skip;
    g_pack = pack;
    g_hidden_tap = nullptr;
    off = 0;
    for (const auto& r : ranges) { xc_cmp(saved + off, r.first, r.second, st); off += r.second; }
    const int covered = part.end - part.origin;
    unsigned long long bad[4] = {0, !before + 2ull * !valid(pf_can_save(Bx) && Bx > 0) + 4ull * (row != g_tlog_row) +
                                    8ull * (x != q.x) + 16ull * (d != q.d) + 32ull * (compared != covered), 0, 0};
    const unsigned long long host = bad[1];
    CK(cudaMemcpyAsync(counts, g_xc_bad, 8, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(counts + 1, &host, 8, cudaMemcpyHostToDevice, st));
    NC(ncclAllReduce(counts, counts, 4, ncclUint64, ncclSum, g_comm, st));
    CK(cudaMemcpyAsync(bad, counts, 32, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    CK(cudaFree(saved));
    g_xs_valid = g_xs_valid && staged;  // as without the replay
    if (bad[0] || bad[1]) {
        if (short_plan(0, L)) fprintf(stderr, "rank %d PASS_SHORT L=%d: %llu words differ from the same tokens at the front of a longer prompt\n", g_rank, L, bad[3] - bad[2]);
        fprintf(stderr, "rank %d COMMON_CHECK FAILED slot=%d L=%d from=%d end=%d words=%llu live=%llu host=%llu (here %llu) token=%d/%d\n",
                g_rank, slot, L, part.start, part.end, bad[0], bad[2], bad[1], host, q.x, x);
        fflush(stderr); _exit(pour == 2 ? 3 : 1);
    }
    if (pack->prior) {
        ++pour_checked;
        pour_words += size_t(part.start - part.origin) * HH;
        CK(cudaFree(pack->prior));
        pack->prior = nullptr;
    }
    // The replay wrote over the rows the next members still need.
    const size_t used = size_t(g_cc.t.rows) * HH * 2;
    CK(cudaMemcpyAsync(g_pf->S + size_t(PASS_RESERVE) * HH, g_cc.S, used, cudaMemcpyDeviceToDevice, st)); blocks.hide_as(g_pf->S + size_t(PASS_RESERVE) * HH, g_cc.t.rows, st);
    CK(cudaMemcpyAsync(g_pf->xn + size_t(PASS_RESERVE) * HH, g_cc.xn, used, cudaMemcpyDeviceToDevice, st));
    ++g_common_run.checked; g_brief_run.compared += short_plan(0, L) != 0;
    if (mtp_half::trial.mode && live_all) fprintf(stderr, "rank %d COMMON_CHECK rows still to be read: %zu compared here, %zu on both machines together\n", g_rank, live_here, live_all); fprintf(stderr, "rank %d COMMON_CHECK ok slot=%d L=%d from=%d rows=%d words compared=%zu\n", g_rank, slot, L, part.origin, compared, bytes / 2 + size_t(compared) * HH);
}

// Which requests a step admits, and when it is decided (rank 0 only). The rules are in series.hpp.
// QE_DECIDE_END=1 (default 0): the next STEP is always decided after the selection of the current one, when the sequences that end have
// ended. Today it is decided right after the launch of the step, unless QE_JOIN_END sees a request: what arrives during a step waits
// one more. The other rank then receives its line later (0.45 ms per step, 13/12). With QE_STEP_AHEAD=0 it is so already.
#pragma once
#include "series.hpp"
// QE_PACK_SHORT_ROWS=N (default 160, up to 512): rows of one launch of whole prompts of 17 to 64 tokens (QE_PACK_SHORT); those of 65 to 128
// tokens take max(256, N). Every member keeps the plan of the first one: same words, compared by QE_PACK_SHORT=2. Above 160 rows the sum of
// the experts is larger than one RDMA packet: it goes by NCCL, or by several packets with QE_RX_SPLIT=1.
static int g_short_rows = tail_option("QE_PACK_SHORT_ROWS", 160, 160, 512), g_short_most = g_short_rows;  // most: the largest value in force since the start
// With QE_PACK_SHORT=2: a launch larger than the default allows takes the plan of the other group of lengths, so other kernels for the experts.
// 1: prompts of 17 to 64 tokens take the plan of 128 rows, 2: those of 65 to 128 (launches above 256 rows only) that of 40. The comparison must stop the engine.
static const int short_fault = tail_option("QE_PACK_SHORT_FAULT", 0, 0, 2);
// wide: launches larger than the default allows (160 rows, 256 for prompts of 65 to 128 tokens). Only their members prove anything about this option.
static int g_served = 0;  // what serve() returned: 2 when it refused its options, which must not end as a success
struct ShortRuns { unsigned long long packs = 0, members = 0, rows = 0, wide = 0, wide_members = 0, compared[2] = {}; int largest = 0, top[2] = {}; bool applied = false; };
static ShortRuns g_short_run;
static const char* short_rows_refused(int mode, int rows) {
    if (short_fault && (mode != 2 || rows <= (short_fault == 1 ? 160 : 256))) return "QE_PACK_SHORT_FAULT needs QE_PACK_SHORT=2 and QE_PACK_SHORT_ROWS above 160 (1) or 256 (2)";
    return rows > 160 && !mode ? "QE_PACK_SHORT_ROWS needs QE_PACK_SHORT (it is off, or its own conditions are not met)" : nullptr;
}
// 2: only while two requests or more are live (answers that run, questions that wait or are half read): one person alone pays nothing.
static int g_decide_end = tail_option("QE_DECIDE_END", 0, 0, 2);
static int g_series_max = tail_option("QE_SERIES_MAX", 0, 0, 64);
static int g_series_age = tail_option("QE_SERIES_AGE", 16, 1, 1000);
// QE_SERIES_STEP=P (default 0: a step after every round). series_again (series.hpp) says when the step is left out. Each cut costs the
// requests that still wait one step of the few answers that run, and the first rounds of a wave have one or two passes only.
// The other rank reads it in the STEP line: 2 in the place of the end of the input (0 or 1). No new message.
static int g_series_step = tail_option("QE_SERIES_STEP", 0, 0, 64);
// QE_SERIES_LIVE=N (default 0: always): QE_SERIES_MAX and QE_DECIDE_END act only while at most N requests are live (answers that run and
// requests that wait). Above N a round takes all that waits, those put off before included, and decisions are made as without the options.
// The count is that of the moment: at the launch of a step for QE_DECIDE_END, once the input is read for QE_SERIES_MAX. A request that
// arrives between the two gives one option without the other for one step, which both allow. No bit depends on it.
static int g_series_live = tail_option("QE_SERIES_LIVE", 0, 0, 1024);
// QE_SERIES_SPLIT=1 (default 0): the N passes of QE_SERIES_MAX=N hold inside a question too. The last question of a round stops after them, between two
// passes that exist today; the answers get their step, the queue is read again, and the next round starts with the rest of that question and fills
// its passes with what has come. Its slot holds the state meanwhile, as after a prefix found in the cache: the next pass starts from it the same way.
// One question at most is half read. A request that is alone is read to its end. The other rank finds the order in the STEP line: 2 + N in the place of the
// end of the input. Without it a question longer than N passes is read at once.
static int g_series_split = tail_option("QE_SERIES_SPLIT", 0, 0, 1);
struct SeriesPause { int after = 0; unsigned long long at = 0; int pos = 0; bool resumed = false; };  // passes to make since `at`; pos: where it stopped, 0 = read to its end
struct SeriesHalf { const std::vector<int>* prompt = nullptr; int pos = 0; };  // the question left half read by the round before
// 1: a request put off QE_SERIES_AGE times goes last instead of first. 2: so does the one that QE_JOIN_END=2 has held. 3: QE_SERIES_STEP leaves the step out after every cut round. 4: QE_SERIES_LIVE is not looked at. 5: one word of the state of a half read question changes while it waits (a comparison of the reads must see it). 6, on rank 1: it reads to its end a question that rank 0 leaves half read. 7: QE_DECIDE_END=2 does not count the requests. Each must stop the engine.
static const int g_series_fault = tail_option("QE_SERIES_FAULT", 0, 0, 7);
struct SeriesRuns {
    unsigned long long late = 0, rounds = 0, cut = 0, put_off = 0, aged = 0, planned = 0, ran = 0, differ = 0;
    int longest = 0;           // rounds that one request has waited
    bool applied = false;
    long long expected = -1;   // passes of the round sent last, -1: none to compare
    bool exact = true;         // false: at most that many (a copy is read only if its source has left)
    unsigned long long at = 0;
    int last = 0, since = 0;   // passes planned for this round, and since the last step
    int silent = 0;            // the same, counted where the step is made or left out
    unsigned long long left_out = 0, early = 0;  // steps left out; answers cancelled between their first word and their first step
    unsigned long long halves = 0, compared = 0;  // questions left half read, once per stop; those read again from the start by QE_COMMON_PASS=2 once finished
    unsigned long long whole = 0; size_t most = 0;  // QE_SERIES_LIVE: rounds above the limit, and the most requests seen live by a round
};
static SeriesRuns g_series_run;
static const char* short_refused(int common, int skip, int late, int comm2);  // common_pass.cuh
static bool pack_conflict(const std::vector<int>& a, const std::vector<int>& b);  // serve.cuh
static bool pf_can_save(int B);
static bool keeps_slots() { const char* k = getenv("QE_SLOT_KEEP"); return k && !strcmp(k, "1"); }  // g_slot_keep (serve.cuh)
static bool keep_checked();
static const char* series_refused(int decide, int max, int step, int join, int live, int split, int common, int skip, int late, int comm2) {
    if (live && !decide && !max) return "QE_SERIES_LIVE needs QE_SERIES_MAX or QE_DECIDE_END=1";
    if ((decide || max) && (g_qdraft || preempt() || (getenv("QE_SRPT") && atoi(getenv("QE_SRPT")) == 1))) return "not with QE_SRPT, QE_PREEMPT_PREFILL or sampled drafts";
    if (decide && g_sat_rows < 2) return "needs QE_SAT_MTP_ROWS above 1";  // the drafts of a step come after the decision: rank 1 would read it late
    if (step && (!max || decide != 1)) return "QE_SERIES_STEP needs QE_SERIES_MAX and QE_DECIDE_END=1";
    if (split && (!max || step)) return "QE_SERIES_SPLIT needs QE_SERIES_MAX, without QE_SERIES_STEP";
    if (g_series_fault == 7 && decide != 2) return "QE_SERIES_FAULT=7 needs QE_DECIDE_END=2";
    if ((g_series_fault == 5 || g_series_fault == 6) && !split) return "QE_SERIES_FAULT=5 and 6 need QE_SERIES_SPLIT=1";
    if (g_series_fault == 5 && !(keeps_slots() ? keep_checked() : common == 2)) return "QE_SERIES_FAULT=5 needs a comparison: QE_COMMON_PASS=2, or QE_KEEP_CHECK=1 with QE_SLOT_KEEP=1";
    if (!max) return g_series_fault && g_series_fault != 7 ? "QE_SERIES_FAULT needs QE_SERIES_MAX" : nullptr;
    if (g_series_fault == 3 && !step) return "QE_SERIES_FAULT=3 needs QE_SERIES_STEP";
    if (g_series_fault == 4 && !live) return "QE_SERIES_FAULT=4 needs QE_SERIES_LIVE";
    if (g_series_fault == 2 && join != 2) return "QE_SERIES_FAULT=2 needs QE_JOIN_END=2";
    return short_refused(common, skip, late, comm2);
}
static bool series_decides(size_t live) { return g_decide_end && (g_decide_end == 1 || live >= 2 || g_series_fault == 7); }
static void series_decided(size_t live) {  // a step decided at its end
    auto& r = g_series_run; ++r.late;
    if (g_decide_end != 2 || live >= 2) return;
    if (g_series_fault == 7) { r.applied = true; fprintf(stderr, "QE_SERIES_FAULT 7 applied\n"); }
    fprintf(stderr, "rank 0 QE_DECIDE_END CHECK FAILED: decided at the end of a step with %zu request live\n", live);
    fflush(stderr); _exit(3);
}
static bool series_within(size_t live) { return !g_series_live || live <= (size_t)g_series_live; }
// Rank 0, before a round with admissions: is it one of those that QE_SERIES_MAX cuts?
static bool series_round(size_t live) {
    auto& r = g_series_run;
    r.most = std::max(r.most, live);
    const bool in = series_within(live);
    r.whole += !in;
    return in || g_series_fault == 4;
}
// Once the round is decided. A round above the limit puts nothing off: what a request waits for is then what it waits for without the options.
static void series_limit(size_t live, size_t later) {
    auto& r = g_series_run;
    if (series_within(live) || !later) return;
    if (g_series_fault == 4 && !r.applied) { r.applied = true; fprintf(stderr, "QE_SERIES_FAULT 4 applied\n"); }
    fprintf(stderr, "rank 0 QE_SERIES_LIVE CHECK FAILED: %zu requests put off with %zu live, %d at most, round=%llu\n", later, live, g_series_live, r.rounds);
    fflush(stderr); _exit(3);
}
// The passes that the last round really made, against those it was planned for. A difference is said and counted, nothing else depends on it.
static void series_ran() {
    auto& r = g_series_run;
    if (r.expected < 0) return;
    const unsigned long long ran = pass_trace::passes - r.at;
    r.planned += r.expected; r.ran += ran;
    if ((r.exact ? (unsigned long long)r.expected != ran : ran > (unsigned long long)r.expected) && r.differ++ < 8) fprintf(stderr, "rank 0 QE_SERIES_MAX round=%llu planned %lld passes, made %llu\n", r.rounds, r.expected, ran);
    r.expected = -1;
}
// Rank 0, when a round has been decided. waiting: what is still in the queue; running: the answers that run once this round is read.
static bool series_leaves_step(bool cut, size_t waiting, size_t running) {
    auto& r = g_series_run;
    r.since = series_since(r.since, r.last);
    bool more = g_series_step && cut && series_again(r.since, g_series_step, waiting, running);
    if (g_series_fault == 3 && cut && !more) { more = true; if (!r.applied) { r.applied = true; fprintf(stderr, "QE_SERIES_FAULT 3 applied\n"); } }
    if (!more) r.since = 0;
    return more;
}
// Rank 0, once the round is read. more: no step now. answers: some run. On the plan: series_ran says when a round makes more passes.
static void series_step(bool more, bool answers) {
    auto& r = g_series_run;
    if (!more) { r.silent = 0; return; }
    r.left_out += answers; r.silent = series_since(r.silent, r.last);
    if (r.silent >= g_series_step) {
        fprintf(stderr, "rank 0 QE_SERIES_STEP CHECK FAILED: %d passes and still no step, round=%llu\n", r.silent, r.rounds);
        fflush(stderr); _exit(3);
    }
}
static bool keep_checked() { return keeps_slots() && getenv("QE_KEEP_CHECK") && atoi(getenv("QE_KEEP_CHECK")) == 1; }
static SeriesRules series_rules(int room) {
    const int T = g_pf ? g_pf->T : PASS_BLOCK;
    return {g_ttft_sched, room, g_pass_join_short ? room : 0, pour ? T / PASS_BLOCK * PASS_BLOCK : 0, T, g_pf_join != 0, g_pack_short != 0, g_short_rows};
}
// wave: the oldest requests, one per free slot, shortest first. Leaves in it what this round admits and returns the rest.
// half: the question that the round before left half read; it goes first and is not in the wave. pause: the passes after which the last one stops, 0 = none.
template<class P, class Left> static std::vector<P> series_cut(std::vector<P>& wave, Left left, int room, const SeriesHalf& half, size_t running, int& pause) {
    auto& r = g_series_run; const int lead = half.prompt != nullptr;
    const auto due = [&](const P& p) { return p.join_deferred || p.put_off >= g_series_age; };
    const auto spared = [&](const P& p) { return g_series_fault == 2 ? p.join_deferred : g_series_fault == 1 && !p.join_deferred; };
    auto end = std::stable_partition(wave.begin(), wave.end(), [&](const P& p) { return due(p) && !spared(p); });
    std::stable_sort(wave.begin(), end, [](const P& a, const P& b) { return a.join_deferred != b.join_deferred ? a.join_deferred : a.at < b.at; });
    if (g_series_fault) std::stable_partition(wave.begin(), wave.end(), [&](const P& p) { return !(due(p) && spared(p)); });
    r.aged += std::count_if(wave.begin(), wave.end(), [&](const P& p) { return p.put_off >= g_series_age; });
    std::vector<SeriesPrompt> v; bool copies = false;
    if (lead) v.push_back({half.pos, (int)half.prompt->size()});
    for (size_t k = 0; k < wave.size(); ++k) {
        const int n = left(wave[k].prompt), len = (int)wave[k].prompt.size();
        SeriesPrompt s{len - n, len, n > 0};
        for (size_t j = 0; s.reads && j < k + lead; ++j) if (const auto& a = j < (size_t)lead ? *half.prompt : wave[j - lead].prompt; pack_conflict(a, wave[k].prompt)) {  // it starts from the state that the earlier one leaves
            const int B = (int)(a.size() - 1) / PASS_BLOCK * PASS_BLOCK;
            s.after = (int)j; if (g_xc_on && pf_can_save(B)) s.start = std::max(s.start, B);
            copies = (s.copy |= a == wave[k].prompt) || copies;
        }
        v.push_back(s);
    }
    SeriesCost cost;
    const bool split = g_series_split && running + v.size() > 1;
    const int take = series_take(v, g_series_max, series_rules(room), &cost, split) - lead;
    pause = split && cost.left ? g_series_max : 0;
    std::vector<P> later(std::make_move_iterator(wave.begin() + take), std::make_move_iterator(wave.end()));
    wave.resize(take);
    ++r.rounds; r.cut += !later.empty(); r.put_off += later.size(); r.last = cost.passes;
    if (g_common_pass == 1 && g_pack_short != 2 && g_pack_join != 2 && !g_xc_check && !keep_checked()) { r.expected = cost.passes; r.exact = !copies; r.at = pass_trace::passes; }  // the checks read prompts again
    // The oldest of those that must leave has left: this is what bounds every wait.
    const auto oldest = [&](const std::vector<P>& q) { const P* o = nullptr; for (const auto& p : q) if (p.put_off >= g_series_age && (!o || p.at < o->at)) o = &p; return o; };
    const P *in = oldest(wave), *out = oldest(later);
    // A fault is applied once it has kept back a request that had to leave now.
    if (g_series_fault && !r.applied && std::any_of(later.begin(), later.end(), [&](const P& p) { return due(p) && spared(p) && (p.join_deferred || (!in && !(lead && wave.empty())) || (in && p.at < in->at)); })) {
        r.applied = true; fprintf(stderr, "QE_SERIES_FAULT %d applied\n", g_series_fault);
    }
    if (out && (in ? out->at < in->at : !(lead && wave.empty()))) {  // behind a half read question none may have room: it ends in a few rounds
        fprintf(stderr, "rank 0 QE_SERIES_MAX CHECK FAILED: a request put off %d times is not admitted before newer ones, round=%llu\n", out->put_off, r.rounds);
        fflush(stderr); _exit(3);
    }
    for (auto& p : later) r.longest = std::max(r.longest, ++p.put_off);
    if (g_round_trace || g_draft_stats)
        fprintf(stderr, "SERIES round=%llu admitted=%zu later=%zu passes=%d rows=%lld%s\n", r.rounds, wave.size(), later.size(), cost.passes, (long long)cost.rows, split ? (" half=" + std::to_string(lead) + " left=" + std::to_string(cost.left)).c_str() : "");
    return later;
}
static void series_lines() {
    const auto& r = g_series_run;
    if (g_decide_end || r.late) fprintf(stderr, "rank 0 QE_DECIDE_END=%d steps=%llu\n", g_decide_end, r.late);
    if (g_series_max || r.rounds) fprintf(stderr, "rank 0 QE_SERIES_MAX=%d QE_SERIES_AGE=%d rounds=%llu cut=%llu put_off=%llu aged=%llu longest=%d passes planned=%llu made=%llu rounds_that_differ=%llu\n",
                                          g_series_max, g_series_age, r.rounds, r.cut, r.put_off, r.aged, r.longest, r.planned, r.ran, r.differ);
    if (g_series_split || r.halves) fprintf(stderr, "rank 0 QE_SERIES_SPLIT=%d half_read=%llu compared=%llu\n", g_series_split, r.halves, r.compared);
    if (g_series_live || r.whole) fprintf(stderr, "rank 0 QE_SERIES_LIVE=%d within=%llu above=%llu most=%zu\n", g_series_live, r.rounds, r.whole, r.most);
    if (g_series_step || r.left_out) fprintf(stderr, "rank 0 QE_SERIES_STEP=%d left_out=%llu cancelled_early=%llu\n", g_series_step, r.left_out, r.early);
}
static int short_report() {
    const auto& r = g_short_run;
    if (g_short_most != 160)
        fprintf(stderr, "rank %d QE_PACK_SHORT_ROWS=%d packs=%llu members=%llu rows=%llu wider=%llu largest=%d compared: 17-64=%llu (launches up to %d rows) 65-128=%llu (up to %d)\n",
                g_rank, g_short_rows, r.packs, r.members, r.rows, r.wide, r.largest, r.compared[0], r.top[0], r.compared[1], r.top[1]);
    // Every group of lengths whose limit was raised, at any time, must have been compared: one of them says nothing about the other.
    std::string idle = r.compared[0] + r.compared[1] == r.wide_members ? "" : "members of the wide launches";
    if (g_pack_short == 2) for (int k : {0, 1}) if (!r.compared[k] && g_short_most > (k ? 256 : 160)) idle += std::string(idle.empty() ? "" : ", ") + "launches wider than today of prompts of " + (k ? "65 to 128" : "17 to 64") + " tokens";
    return check_end(g_rank, "PACK_SHORT_ROWS", g_pack_short == 2 && (g_short_most != 160 || short_fault), r.compared[0] + r.compared[1], idle, short_fault, r.applied);
}
static int series_report() {
    if (g_rank) return 0;
    const auto& r = g_series_run;
    if (r.rounds || r.late || r.whole) series_lines();  // after a hot change, those of the phase have been written
    return check_end(0, "SERIES", g_series_fault != 0, r.rounds, "", g_series_fault, r.applied);
}

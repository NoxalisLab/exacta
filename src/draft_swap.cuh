// QE_DRAFT_SWAP (default 0). In a step of 32 streams and 64 rows every stream carries its first draft, sure or not. 1: a second MTP
// pass computes the second draft of the 12 streams whose first is the surest, and the best seconds take the rows of the least sure
// firsts (rule and numbers: draft_swap.hpp). The step keeps its 64 rows. Every other step is planned as with the option off.
// Drafts choose which positions are verified, never a token: answers are those of the option off.
// Rank 0 chooses, twice per step, in the broadcast of the plan that exists already: the 12 streams (written -2), then the counts.
// What the row policy learns stays that of the option off: the verdict on every first draft (the token drawn first says whether a
// draft left out was right), nothing from the seconds, and no pass cost.
// 2: check. Both ranks compare streams, counts and draft tokens before the target step, and each one the shape of the exchange.
// QE_DRAFT_SWAP_FAULT (with 2): 1 = rank 1 undoes one exchange, 2 = rank 0 keeps a first whose row was given away (65 rows).
#include "draft_swap.hpp"
static int g_swap = tail_option("QE_DRAFT_SWAP", 0, 0, 2);
static const int g_swap_fault = tail_option("QE_DRAFT_SWAP_FAULT", 0, 0, 2);
struct SwapRuns { unsigned long long steps = 0, moved = 0, won = 0, lost = 0, words = 0; bool applied = false; };
static SwapRuns g_swap_run;
static const char* swap_refused() {
    return g_row_policy != 9 ? "needs QE_ROW_POLICY=9" : g_draft_depth < 2 || snap_depth(NSLOT-1) < 2 ? "needs two drafts per stream (QE_SAT_MTP, QE_SAT_SNAP)" : nullptr;
}
static void swap_config() {
    const char* why = g_swap ? swap_refused() : nullptr;
    if (g_swap_fault && g_swap != 2) why = "FAULT needs QE_DRAFT_SWAP=2";
    if (!why) return;
    fprintf(stderr, "rank %d refused: QE_DRAFT_SWAP %s\n", g_rank, why);
    exit(2);
}
static int swap_end() {
    const auto& r = g_swap_run;
    if (!(g_swap || r.steps || g_swap_fault)) return 0;
    fprintf(stderr, "rank %d QE_DRAFT_SWAP=%d steps=%llu moved=%llu", g_rank, g_swap, r.steps, r.moved);
    if (!g_rank) fprintf(stderr, " seconds_right=%llu firsts_lost=%llu", r.won, r.lost);
    fprintf(stderr, " words=%llu\n", r.words);
    return check_end(g_rank, "DRAFT_SWAP", g_swap == 2, r.words, "", g_swap_fault, r.applied);
}

struct SwapStep {  // one call of budget_drafts, then the verdicts of its step
    bool on = false;
    int moved = 0;
    static inline int aside[BMAX];  // by slot, in the last exchange step: first draft left out, or -1

    // Rank 0, instead of the plan of the row policy at the second level, after it at the first
    void choose(std::vector<Seq>& run, const std::vector<Seq*>& who, const float* prob, int level, int* plan) {
        const int n = int(run.size());
        if (level == 1 ? !g_swap || n != draft_swap::STREAMS || int(who.size()) != n : !on) return;
        double first[BMAX], second[BMAX] = {};
        for (int i = 0; i < n; ++i) first[i] = run[i].row.gain[0];
        if (level == 1) {
            if (!std::all_of(plan, plan+n, [](int x) { return x == 1; })) return;
            bool able[BMAX];
            for (int i = 0; i < n; ++i) able[i] = run[i].Kn >= 2 && !ended(run[i].d[0]);
            for (int i : draft_swap::candidates(first, able, n)) plan[i] = -2;
            return;
        }
        std::vector<int> c;
        for (size_t k = 0; k < who.size(); ++k) {
            const int i = int(who[k] - run.data());
            second[i] = run[i].row.gain[1] = draft_swap::worth(first[i], prob[k]);
            c.push_back(i);
        }
        // the order of the choice, not that of the streams, breaks the ties: that of the replay
        std::stable_sort(c.begin(), c.end(), [&](int a, int b) { return first[a] > first[b]; });
        std::fill_n(plan, n, 1);
        const int k = draft_swap::exchange(first, second, n, c, plan);
        if (g_swap_fault == 2 && k) { *std::find(plan, plan+n, 0) = 1; g_swap_run.applied = true; }
    }

    // Both ranks, once the plan is the same everywhere
    void received(const std::vector<Seq>& run, Scratch& s, int level, int* plan, cudaStream_t st) {
        if (!g_swap || (level > 1 && !on)) return;
        const int n = int(run.size());
        if (level == 1) {
            for (int i = 0; i < n; ++i) if (plan[i] < 0) { plan[i] = -plan[i]; on = true; }
            return;
        }
        if (g_swap_fault == 1 && g_rank == 1) {
            int *a = std::find(plan, plan+n, 0), *b = std::find(plan, plan+n, 2);
            if (a != plan+n && b != plan+n) { *a = *b = 1; g_swap_run.applied = true; }
        }
        moved = int(std::count(plan, plan+n, 2));
        std::fill_n(aside, BMAX, -1);
        for (int i = 0; i < n; ++i) if (!plan[i]) aside[run[i].slot] = run[i].d[0];
        ++g_swap_run.steps; g_swap_run.moved += moved;
        if (g_swap == 2) check(run, s, plan, st);
    }
    void check(const std::vector<Seq>& run, Scratch& s, const int* plan, cudaStream_t st) const {
        const int n = int(run.size());
        const char* why = nullptr;
        uint32_t h[2] = {2166136261u, 84696351u};
        int rows = n;
        for (int i = 0; i < n; ++i) {
            const auto& q = run[i];
            rows += plan[i];
            if (plan[i] < 0 || plan[i] > 2 || int(q.d.size()) < plan[i] || (plan[i] == 2 && (ended(q.d[0]) || q.Kn < 2))) { why = "a stream has a draft it cannot carry"; continue; }
            const std::vector<int> d(q.d.begin(), q.d.begin() + plan[i]);
            for (auto& x : h) x = sched_sum(x, q.slot, q.x, d);
        }
        if (rows != draft_swap::ROWS) why = "the step does not have 64 rows";
        if (g_world > 1) {  // s.ids is dead until the target step is prepared
            uint32_t both[4];
            CK(cudaMemcpyAsync(s.ids, h, sizeof h, cudaMemcpyHostToDevice, st));
            NC(ncclAllGather(s.ids, s.ids + 2, 2, ncclInt, g_comm, st));
            CK(cudaMemcpyAsync(both, s.ids + 2, sizeof both, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            if (both[0] != both[2] || both[1] != both[3]) why = "the lists of the two machines differ";
        }
        if (why) {
            fprintf(stderr, "rank %d QE_DRAFT_SWAP CHECK FAILED: %s, exchange step %llu, %d rows, %d moved\n", g_rank, why, g_swap_run.steps, rows, moved);
            fflush(stderr); _exit(3);
        }
        g_swap_run.words += rows;
    }

    // Rank 0, after the target step: was the first draft of this stream right, served or left out?
    static bool first_right(const Seq& q) {
        const int x = aside[q.slot];
        return x >= 0 ? q.g[0] == x : q.a > 0;
    }
    static void account(const std::vector<Seq>& run, int moved, double pass, double elapsed) {
        int won = 0, lost = 0;
        for (auto& q : run) { won += q.d.size() == 2 && q.a == 2; lost += aside[q.slot] >= 0 && first_right(q); }
        g_swap_run.won += won; g_swap_run.lost += lost;
        if (g_sat_stats) fprintf(stderr, "DSWAP moved=%d won=%d lost=%d pass_ms=%.3f ms=%.3f\n", moved, won, lost, pass, elapsed);
    }
};

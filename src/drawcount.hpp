// Counters of QE_DRAW_STATS (drawstats.cuh). Host only: tests/test_drawcount.cpp compiles this file alone.
#pragma once
#include <cstdio>
#include <string>

constexpr int DRAW_K = 32;  // = QC
// What the draft head knew before the token was drawn: its filtered distribution q in the sampler's order (logit
// descending, id ascending) and the very number u the sampler will use at that position.
struct DrawObs {
    float u;            // < 0: greedy request, no draw
    int kept, walk;     // candidates kept in q (0: request outside 1 <= top_k <= 32, not counted), rank reached by the walk of u in q
    int id[DRAW_K]; float p[DRAW_K];
};
struct DrawCount {
    unsigned long long n = 0, head = 0, walk = 0, pair = 0, in = 0, in_head = 0, absent = 0, unverified = 0, greedy = 0, greedy_head = 0, skipped = 0;
    static int rank_of(const DrawObs& o, int token) { for (int k = 0; k < o.kept; ++k) if (o.id[k] == token) return k; return -1; }
    // token: the target's token at the position of this draft, all the drafts before it being right.
    void add(const DrawObs& o, int token, bool verified) {
        if (o.kept <= 0) { ++skipped; return; }
        const int k = rank_of(o, token);
        if (o.u < 0) { ++greedy; greedy_head += k == 0; return; }
        ++n; head += k == 0; walk += k == o.walk; absent += k < 0; unverified += !verified;
        pair += k == (o.walk <= 1 ? o.walk : 0);  // follow the draw between ranks 1 and 2 only
        if (o.walk == 0) { ++in; in_head += k == 0; }
    }
    std::string line() const {
        auto pc = [](unsigned long long a, unsigned long long b) { return b ? 100. * a / b : 0.; };
        char b[400];
        snprintf(b, sizeof b, "n=%llu argmax=%.2f%% walk=%.2f%% pair=%.2f%% | draw inside q1: %.2f%% of rows, argmax right %.2f%% inside, %.2f%% outside | "
                 "token absent from q %.2f%%, draft not verified %.2f%% | greedy n=%llu argmax=%.2f%% | outside top_k 1..32: %llu",
                 n, pc(head, n), pc(walk, n), pc(pair, n), pc(in, n), pc(in_head, in), pc(head-in_head, n-in), pc(absent, n), pc(unverified, n),
                 greedy, pc(greedy_head, greedy), skipped);
        return b;
    }
};

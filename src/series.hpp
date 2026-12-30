// QE_SERIES_MAX=N (rank 0, default 0 = off): a round of admissions takes at most N prompt passes, then the running sequences get a step.
// Without it a round reads everything that waits: a question that arrives just after the decision waits for the whole series.
// QE_SERIES_AGE=M (default 16): a request put off M times goes in front of the next round, in arrival order. The first of a round is always
// admitted, whatever its length, and a round starts with the oldest requests: none waits for ever.
// The other rank follows the STEP lines: no new message. Host only, no CUDA here: tests/series_test.cpp compiles this file.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>
#include "prompt_pass.cuh"

struct SeriesPrompt { int start = 0, len = 0; bool reads = true; int after = -1; bool copy = false; };  // tokens [start, len) to read; reads = false: an exact hit; after: it starts from what this earlier one leaves; copy: of an earlier one, read or not
struct SeriesCost { int passes = 0; int64_t rows = 0; int left = 0; };  // passes of more than 64 rows, and their rows; left: rows of the last question that wait for the next round (stop)
struct SeriesRules { bool median = true; int room = PASS_ROWS, join = 0, pour = 0, chunk = 8192; bool tail = true, shorts = true; int short_rows = 160; };  // pour: rows of QE_PASS_POUR, 0 = off; tail: QE_PF_JOIN; shorts: QE_PACK_SHORT; short_rows: QE_PACK_SHORT_ROWS

static inline int series_band(int n) { return n <= 8 ? 8 : n <= 16 ? 16 : n <= 32 ? 32 : n <= 64 ? 64 : n <= 128 ? 128 : 0; }  // short_band (serve.cuh)
// Rows that one launch of whole short prompts of a band may hold. Up to 16 tokens, the row count itself chooses the kernels: 64 is a limit of the words, whatever is asked.
static inline int short_limit(int band, int rows) { return band <= 16 ? 64 : band <= 64 ? rows : std::max(256, rows); }
// QE_SERIES_SPLIT (series.cuh): once `after` passes are made, the last question of a round stops where its next rows need another pass. Never
// before its first rows, nor for a tail that costs no full pass.
static inline bool series_stops(int after, unsigned long long made, int rest) { return after > 0 && made >= (unsigned long long)after && rest > PASS_SHORT; }
// The passes that PromptPack makes of these admissions, in this order. stop > 0: the last question may be left half read (series_stops).
static inline SeriesCost series_cost(const std::vector<SeriesPrompt>& v, const SeriesRules& r, int stop = 0) {
    SeriesCost c;
    auto pass = [&](int rows) { if (rows > 64) { ++c.passes; c.rows += rows; } };
    const int n = (int)v.size();
    std::vector<int> pos(n);
    auto halts = [&](int i) {
        if (i + 1 < n || pos[i] == v[i].start || !series_stops(stop, c.passes, v[i].len - pos[i])) return false;
        c.left = v[i].len - pos[i]; return true;
    };
    auto alone = [&](int i) {  // prefill_prompt (serve.cuh): chunks that stop at Bx, joined to the rest only when one prompt is admitted
        const int len = v[i].len, Bx = (len - 1) / PASS_BLOCK * PASS_BLOCK; int& q = pos[i];
        while (q < len && !halts(i)) {
            int T = std::min(r.chunk, len - q);
            if (T > PASS_BLOCK && T % PASS_BLOCK && (T < len - q || T % PASS_BLOCK <= 64)) T -= T % PASS_BLOCK;
            if (Bx > q && q + T > Bx) T = Bx - q;
            if (n == 1 && r.tail && q + T == Bx && len - q <= r.chunk && len - Bx > 64) T = len - q;
            pass(T); q += T;
        }
    };
    std::vector<char> placed(n, 0), more(n, 0);
    for (int i = 0; i < n; ++i) pos[i] = v[i].start;
    for (int i = 0; i < n; ++i) {
        if (!v[i].reads) continue;
        while (n > 1 && (!placed[i] || more[i]) && !halts(i)) {
            const bool resume = more[i];
            std::vector<PassMember> who; std::vector<PassItem> w;
            for (int j = i; j < n && w.size() < 64; ++j) {
                const PassItem it = v[j].reads && v[j].after < i ? pass_item(pos[j], v[j].len, r.room) : PassItem{};
                w.push_back(it);
                if (!it.ok && (!r.pour || it.rows <= r.room)) break;
                who.push_back({j, pos[j], v[j].len});
                if (!it.ok) break;
            }
            if (who.empty()) break;
            const int k = pass_plan(who, w, n / 2 + 1 - i, r.median, r.room, r.join, r.pour, resume);
            if (!k || (!resume && k == 1 && w[0].entries < 2)) break;
            who.resize(k);
            const int len = v[i + k - 1].len, whole = who.back().len < len ? len : 0;
            const PassTable t = pass_build(who, true, r.join, whole);
            pass(t.rows);
            for (const auto& e : t.entries) pos[i + e.member] += e.rows;
            for (int j = i; j < i + k; ++j) { placed[j] = 1; more[j] = whole && j == i + k - 1; }
        }
        placed[i] = 1; more[i] = 0;
        if (const int band = r.shorts && n > 1 && !pos[i] && !short_plan(0, v[i].len) ? series_band(v[i].len) : 0) {  // whole short prompts of one band share a launch
            const int limit = short_limit(band, r.short_rows), stop = r.median && i < n / 2 + 1 ? n / 2 + 1 : n;
            int used = pos[i] = v[i].len;
            for (int j = i + 1; j < stop && v[j].reads && !pos[j] && v[j].after < i && series_band(v[j].len) == band && used + v[j].len <= limit; ++j) used += pos[j] = v[j].len;
            pass(used);
        }
        alone(i);
    }
    return c;
}

// A copy is taken from its source if that one still runs. Not known here: the dearer of the two cases, all read or none (a copy that is not read can also part two others that shared a pass).
static inline SeriesCost series_worst(std::vector<SeriesPrompt> v, const SeriesRules& r, int stop = 0) {
    SeriesCost a = series_cost(v, r, stop); bool any = false;
    for (auto& p : v) if (p.copy && p.reads) { p.reads = false; any = true; }
    if (!any) return a;
    const SeriesCost b = series_cost(v, r, stop);
    return b.passes > a.passes ? b : a;
}
// QE_SERIES_STEP=P (series.cuh): another round follows a round that was cut, without a step between them, while fewer than P passes were
// planned since the last step and more than twice as many requests wait as answers run. The next series is then at most N passes: the
// answers that run are silent for P - 1 + N planned passes at most (one request alone can be longer). A round that costs no pass counts
// for one: no more than P rounds follow each other, whatever comes.
static inline int series_since(int since, int passes) { return since + std::max(1, passes); }
static inline bool series_again(int since, int most, size_t waiting, size_t running) { return since < most && waiting > 2 * running; }
// How many admissions this round takes: the first one always, then as many as fit in `most` passes. When the whole wave does not fit,
// stop where the passes are well filled on average: what is left makes its own passes in the next round. The number of passes is a plan:
// if a saved prefix is replaced before its turn, its prompt is read from further back and the round makes more; the engine says it.
// split: the last one may be left half read after these passes, so a question longer than `most` passes no longer keeps the answers waiting.
static inline int series_take(const std::vector<SeriesPrompt>& v, int most, const SeriesRules& r, SeriesCost* cost = nullptr, bool split = false) {
    int best = 0; double filled = 0;
    const int all = (int)v.size();
    for (int k = 0; k <= all; ++k) {
        const int m = k ? k : all;  // the whole wave first: one more prompt can also mean one pass less
        if (!m) break;
        const SeriesCost c = series_worst({v.begin(), v.begin() + m}, r, split ? most : 0);
        if (m > 1 && c.passes > most) continue;
        const double f = c.passes ? double(c.rows) / (double(c.passes) * r.room) : 0.;
        if (k > 1 && f < filled - .02) continue;
        best = m; filled = f;
        if (cost) *cost = c;
        if (!k) break;
    }
    return best;
}

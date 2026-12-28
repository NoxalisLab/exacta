// Drafts of a step of few conversations (QE_ROW_FEW), for row policy 9. Host arithmetic only (no CUDA): tests/test_rowfew.cpp
// compiles this file alone. It decides HOW MANY drafts are verified, never what a row computes: the words are the same.
//
// Policy 9 compares steps of 16, 32, 48... rows. One conversation makes 5 rows at most, so no second draft was ever
// proposed; four conversations had only "three drafts for all", at the price of 4 rows. Here every row counts.
//
// Rule: best long-run rate. Of all the plans, the one with the largest (tokens - rate * time), rate = tokens per ms of
// the last steps with as many conversations. A draft is verified when its chance of being accepted pays for its row,
// another pass of the draft head is made when what it should bring pays for the pass and the rows.
//
// Costs: starting values below, then what this server measures, by number of conversations and of rows. A width not yet
// seen follows the ratio measured / starting value of the others, and one not seen for long goes back to it.
//
// Nothing here is read or written by a step of more conversations: policy 9 keeps its own history and its own costs.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
#include "repeat.hpp"

// How far the word of the draft head can be trusted, read from all the verdicts of this server. Nothing here belongs to a model.
//  table  chance that draft k is right when the head says p, by steps of one in log-odds. Before any verdict: the word of the head.
//  usual  the shifts of past conversations (log-odds, first draft and later drafts): prose, code and reasoning are not judged alike.
struct HeadTrust {
    static constexpr int LINKS = 4, K = 12, S = 9;
    static constexpr double PAST = 1024, FEW = 4;  // verdicts kept in a cell of the table, and what its starting value is worth; steps kept in "usual"
    using Shifts = double[S][S];
    double table[LINKS][K], count[LINKS][K];
    Shifts usual, wide;  // wide: before anything is known, about one unit around the table
    static double odds(double p) { p = std::clamp(p, 1e-4, 1 - 1e-4); return std::log(p / (1-p)); }
    static double chance(double x) { return 1 / (1 + std::exp(-x)); }
    static double shift(int i) { return i - S/2; }  // -4 to 4
    HeadTrust() { reset(); }
    void reset() {
        for (auto& c : count) std::fill_n(c, K, 0.);
        for (auto& t : table) for (int k = 0; k < K; ++k) t[k] = chance(k-3);
        double sum = 0;
        for (int i = 0; i < S; ++i) for (int j = 0; j < S; ++j) sum += wide[i][j] = std::exp(-shift(i)*shift(i) - .5*shift(j)*shift(j));
        for (auto& r : wide) for (double& x : r) x /= sum;
        std::copy_n(&wide[0][0], S*S, &usual[0][0]);
    }
    struct At { int link, k; double f; };
    static At at(int j, double p) { const double x = std::clamp(odds(p) + 3, 0., K - 1.001); return {std::min(j, LINKS-1), int(x), x - int(x)}; }
    double read(At a) const { return table[a.link][a.k] * (1-a.f) + table[a.link][a.k+1] * a.f; }
    void learn(At a, double error) {
        for (int z : {0, 1}) {
            const double w = z ? a.f : 1-a.f;
            double &n = count[a.link][a.k+z], &t = table[a.link][a.k+z];
            n = std::min(n + w, PAST);
            t = std::clamp(t + w * error / (n + FEW), 1e-3, 1 - 1e-4);
        }
    }
};

// Chances of the drafts of one conversation. It starts from what past conversations taught (HeadTrust), then weighs three
// beliefs by its own verdicts: "like one of those before", "anything", and "the head is right as it says".
struct FewChain {
    static constexpr int D = 8;
    static constexpr double WORD = .25, WIDE = .2, FORGET = 1./64;  // first weights of the last two; a text can change on its way
    double miss[D] = {}, said[D] = {}, gain[D] = {}, hits = 0, weight = 0, word = WORD;
    HeadTrust::Shifts belief = {}; bool begun = false;
    int drawn = 0;
    void begin(const HeadTrust& t) {
        if (begun) return;
        begun = true;
        for (int i = 0; i < t.S; ++i) for (int j = 0; j < t.S; ++j) belief[i][j] = (1-WIDE) * t.usual[i][j] + WIDE * t.wide[i][j];
    }
    static constexpr double sure(double p) { return std::clamp(p, .01, .99); }
    double shifted(const HeadTrust& t, int j, double confidence) const {
        const double x = t.odds(t.read(t.at(j, confidence)));
        double p = 0;
        for (int s = 0; s < t.S; ++s) {
            double m = 0;
            for (int o = 0; o < t.S; ++o) m += j ? belief[o][s] : belief[s][o];
            p += m * t.chance(x + t.shift(s));
        }
        return p;
    }
    double seen(const HeadTrust& t, int j, double confidence) const {
        return std::clamp(word * confidence + (1-word) * shifted(t, j, confidence), 0., 1.);
    }
    // Not drawn yet: near the rate of the first drafts, corrected by what was found when such a draft was drawn.
    double unseen(int j) const { return std::clamp(.95 * (hits + (1 - weight)*gain[0]) + miss[j], 0., 1.); }
    double draw(const HeadTrust& t, int j, double confidence) {  // its chance if those before it are right
        if (!(confidence >= 0 && confidence <= 1)) confidence = 0;
        begin(t);
        const double p = seen(t, j, confidence);
        if (j) miss[j] += (p - unseen(j)) / 32;
        said[j] = confidence; gain[j] = (j ? gain[j-1] : 1.) * p; drawn = j+1;
        return p;
    }
    void observe(HeadTrust& t, int drafts, int accepted, bool common = true) {  // common: false when the text itself took over (QE_ROW_REPEAT): easy passages, not for the others
        begin(t);
        if (drafts) { hits += (double(accepted > 0) - hits) / 32; weight += (1 - weight) / 32; }
        for (int j = 0; j < drafts && j <= accepted && j < D; ++j) {
            const bool right = j < accepted;
            const auto a = t.at(j, said[j]);
            const double x = t.odds(t.read(a)), p = shifted(t, j, said[j]), w = sure(said[j]), all = word*w + (1-word)*p;
            word *= right ? w/all : (1-w)/(1-all);
            word += (WORD - std::clamp(word, 0., 1.)) * FORGET;
            double sum = 0;
            for (int s = 0; s < t.S; ++s) {
                const double c = t.chance(x + t.shift(s));
                for (int o = 0; o < t.S; ++o) sum += (j ? belief[o][s] : belief[s][o]) *= right ? c : 1-c;
            }
            for (int i = 0; i < t.S; ++i) for (int o = 0; o < t.S; ++o) belief[i][o] = (1-FORGET) * belief[i][o] / sum + FORGET * t.wide[i][o];
            if (common) t.learn(a, double(right) - p);  // what the shifts of this conversation already explain is not the table's
        }
        if (common) for (int i = 0; i < t.S; ++i) for (int o = 0; o < t.S; ++o) t.usual[i][o] += (belief[i][o] - t.usual[i][o]) / t.PAST;
        for (int j = drawn; j < D; ++j) miss[j] -= miss[j] / 256;  // a draft refused for long is tried again
        drawn = 0;
    }
};

struct RowFew {
    static constexpr int N = 15, DEEP = 4, R = 64;  // conversations, passes of the draft head, rows (above 64 the next stair is 96)
    struct Bid { double gain; int i, depth; };
    double ms[N+1][R+1], scale[N+1], tokens[N+1], spent[N+1], fee[N+1][DEEP+1];
    int seen[N+1][R+1], steps[N+1];
    HeadTrust trust;

    // ms of a step, first draft pass included, later passes excluded. Medians of dcI1 (25/12) for 2, 4, 6, 8, 16 and 32 rows, few
    // steps at 10 to 14; 1, 3 and 5 rows from older logs (15.8, 21.1 and 25.5 ms without the draft pass). 9 rows leave the fused path;
    // above 16, QE_ROW_PAD=32 computes 32 or 64 rows whatever the number asked: a stair, not a slope.
    static double start(int r) {
        static constexpr double p[][2] = {{1,17.3},{2,19.7},{3,22.8},{4,25.9},{5,28.4},{6,30.7},{8,34.9},{9,44},{16,52},{17,70},{32,74},{33,96},{40,98},{64,100}};
        int i = 1;
        while (p[i][0] < r) ++i;
        return p[i-1][1] + (p[i][1]-p[i-1][1]) * (r-p[i-1][0]) / (p[i][0]-p[i-1][0]);
    }
    static double pass(int n, int d) { return d < 2 ? 0 : 1 + .11*n; }  // ms of draft pass d: 1.2 with 4 conversations, 1.9 with 8
    RowFew() { reset(); }
    void reset() {
        trust.reset();
        for (int n = 0; n <= N; ++n) {
            std::fill_n(ms[n], R+1, 0.); std::fill_n(seen[n], R+1, 0);
            scale[n] = 1; steps[n] = 0;
            for (int d = 0; d <= DEEP; ++d) fee[n][d] = pass(n, d);
            tokens[n] = 8 * 1.75*n; spent[n] = 8 * start(std::max(1, 2*n));  // eight steps of one draft each
        }
    }
    double time(int n, int r) const { return seen[n][r] ? ms[n][r] : start(r) * scale[n]; }
    double rate(int n) const { return tokens[n] / spent[n]; }

    // A clean step: no admission, no graph captured. t: without the passes after the first, all: with them.
    void learn(int n, int r, double t, double all, int got) {
        if (n < 1 || n > N || r < n || r > R || !(t > 0)) return;
        const double was = time(n, r), x = std::clamp(t, was/1.5, 1.5*was);  // a pause of the machine is not a cost
        all += x - t;
        ms[n][r] = was + (x - was) / std::min(++seen[n][r] + 3, 16);
        scale[n] += (x/start(r) - scale[n]) / std::min(++steps[n] + 3, 16);
        for (int k = n; k <= R; ++k) if (k != r && seen[n][k]) ms[n][k] += (start(k)*scale[n] - ms[n][k]) / 256;  // an old measure cannot rule a width out for ever,
        for (int d = 2; d <= DEEP; ++d) fee[n][d] += (pass(n, d) - fee[n][d]) / 256;                       // nor a pass
        tokens[n] += got - tokens[n]/32; spent[n] += all - spent[n]/32;
    }

    void learn_pass(int n, int d, double t) {
        if (n < 1 || n > N || d < 2 || d > DEEP || !(t > 0)) return;
        fee[n][d] += (std::clamp(t, fee[n][d]/1.5, 1.5*fee[n][d]) - fee[n][d]) / 16;
    }

    // bids: gain of each draft known or forecast (chance that it and all those before it are accepted). level: passes already
    // made, their price is spent. out: drafts per conversation. Returns the rows of the step.
    int plan(std::vector<Bid> bids, int n, int level, int limit, int* out) const {
        // Gains never increase along a chain. Stable order: a draft comes after the one it follows, even with the same gain.
        std::stable_sort(bids.begin(), bids.end(), [](const Bid& a, const Bid& b) { return a.gain != b.gain ? a.gain > b.gain : a.depth < b.depth; });
        int deepest = level;
        for (const Bid& b : bids) deepest = std::max(deepest, b.depth);
        const double worth = rate(n);
        limit = std::min(limit, R);
        std::fill_n(out, n, 0);
        double best = n - worth*time(n, n);
        int rows = n;
        for (int cap = level; cap <= deepest; ++cap) {  // each depth in turn: a pass that does not pay must not hide a shallower plan
            int count[N] = {}, total = n, paid = level;
            double e = n, fees = 0;
            for (const Bid& b : bids) {
                if (total == limit || !(b.gain > 0)) break;
                if (b.depth > cap) continue;
                ++count[b.i]; ++total; e += b.gain;
                while (paid < b.depth) fees += fee[n][++paid];
                const double v = e - worth*(time(n, total) + fees);
                if (v > best + 1e-9) { best = v; rows = total; std::copy_n(count, n, out); }
            }
        }
        return rows;
    }

    // The same rule when the text gives drafts too (QE_ROW_REPEAT): each conversation takes one chain, of any length. A chain
    // worth more at one length may be worth less at another, so the rows are shared by trying every total, not by the best next
    // draft. from: -1 = drafts of the head only, k = k of them, then the text.
    int choose(const std::vector<const RepeatState*>& c, int level, int limit, int* out, int* from) const {
        const int n = int(c.size());
        const double worth = rate(n);
        limit = std::min(limit, R);
        std::fill_n(out, n, 0); std::fill_n(from, n, -1);
        double best = n - worth*time(n, n), fees = 0;
        int rows = n, deepest = level;
        for (auto* x : c) deepest = std::max(deepest, int(x->gain.size()));
        struct Cell { double e; signed char k, from; };
        static thread_local Cell t[N+1][R+1];
        for (int cap = level; cap <= deepest; ++cap) {
            if (cap > level) fees += fee[n][cap];
            for (auto& row : t) for (Cell& x : row) x.e = -1;
            t[0][n].e = n;
            for (int i = 0; i < n; ++i) {
                double top[RepeatState::D+1] = {}; int src[RepeatState::D+1]; std::fill_n(src, RepeatState::D+1, -1);
                int most = 0;
                double e = 0;
                for (int k = 1; k <= std::min(cap, int(c[i]->gain.size())); ++k) { top[k] = e += c[i]->gain[k-1]; most = k; }
                for (int k = 0; k <= RepeatState::D; ++k) {
                    e = 0;
                    for (int j = 1; j <= int(c[i]->tail[k].size()); ++j) {
                        e += c[i]->tail[k][j-1];
                        if (j <= k) continue;
                        if (j > most) most = j; else if (e <= top[j] + 1e-12) continue;
                        top[j] = e; src[j] = k;
                    }
                }
                for (int r = n; r <= limit; ++r) if (t[i][r].e >= 0)
                    for (int k = 0; k <= most && r+k <= limit; ++k) {
                        Cell& x = t[i+1][r+k];
                        if (t[i][r].e + top[k] > x.e + 1e-12) x = {t[i][r].e + top[k], (signed char)k, (signed char)src[k]};
                    }
            }
            for (int r = n; r <= limit; ++r) {
                if (t[n][r].e < 0) continue;
                const double v = t[n][r].e - worth*(time(n, r) + fees);
                if (!(v > best + 1e-9)) continue;
                best = v; rows = r;
                for (int i = n, q = r; i; --i) { const Cell& x = t[i][q]; out[i-1] = x.k; from[i-1] = x.from; q -= x.k; }
            }
        }
        return rows;
    }
};

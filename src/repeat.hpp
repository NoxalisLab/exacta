// Drafts taken from the text itself (QE_ROW_REPEAT): when the last tokens were already written earlier, what followed them
// then is proposed again. Host arithmetic only (no CUDA): tests/test_repeat.cpp compiles this file alone.
//
// One source of drafts beside the draft head, for the rule of rowfew.hpp: it gives tokens, the chance of each, and costs no
// pass. The tokens come from the text alone, so both machines find the same ones; the chances are used by rank 0 only.
//
// Its chances are measured at every step, even when nothing was proposed: the tokens the model has just chosen say how many
// of the candidate's were right. A conversation that never repeats itself teaches it for free.
#pragma once
#include <algorithm>
#include <utility>
#include <vector>

struct RepeatText {
    static constexpr int MIN = 3, MAX = 32, WIN = 65536, DEPTH = 7;  // tokens in common, tokens read back, drafts
    struct Hit { int at, len; };
    std::vector<Hit> hits;  // earlier places of the last token, latest first, with the length of what they have in common

    // h: the text without its last token x
    void scan(const std::vector<int>& h, int x) {
        hits.clear();
        const int n = int(h.size()), *t = h.data();
        for (int j = n-1, lo = std::max(0, n-WIN); j >= lo; --j) {
            if (t[j] != x) continue;
            int l = 1;
            while (l < MAX && j >= l && t[j-l] == t[n-l]) ++l;
            hits.push_back({j, l});
        }
    }
    // What followed the longest passage equal to the end of the text and the k drafts d, at most cap tokens. Returns its length
    // (the k drafts included), 0 when it is shorter than MIN. A passage that reaches the end of the text goes on with itself.
    int tail(const std::vector<int>& h, int x, const int* d, int k, int cap, std::vector<int>& out) const {
        const int n = int(h.size());
        auto at = [&](int i) { return i < n ? h[i] : i == n ? x : i <= n+k ? d[i-n-1] : out[i-n-1-k]; };
        out.clear();
        const Hit* best = nullptr;
        for (const Hit& p : hits) {
            if (best && p.len <= best->len) continue;
            int i = 0;
            while (i < k && at(p.at+1+i) == d[i]) ++i;
            if (i == k) best = &p;
            if (best && best->len >= MAX) break;
        }
        if (!best || best->len + k < MIN) return 0;
        for (int i = 0; i < cap; ++i) out.push_back(at(best->at+1+k+i));
        return best->len + k;
    }
};

// Chances of these tokens in one conversation, by length of the passage in common: 3-4, 5-7, 8-15, 16 tokens and more.
// Starting values, worth eight verdicts: a little under what real edits of files and texts of agents gave after the first link (METHODES), near what
// ordinary answers gave, so that a text that never repeats itself loses nothing. The split between "the draft head says the same"
// and "it says something else" was not in that study: careful values, soon replaced.
struct RepeatRate {
    static constexpr int C = 4, PRIOR = 8, LAST = 32;
    struct Rate { double p; int n = 0; void add(bool right) { p += (right - p) / std::min(PRIOR + ++n, LAST); } };
    Rate first[C][2] = {{{.05},{.80}}, {{.10},{.85}}, {{.25},{.93}}, {{.50},{.98}}}, next[C] = {{.50},{.62},{.82},{.95}};
    static int kind(int len) { return len < 5 ? 0 : len < 8 ? 1 : len < 16 ? 2 : 3; }
    // link t (from 0) of a candidate whose passage has len tokens. A link accepted makes the passage one longer.
    double chance(int len, int t, bool agree) const { return t ? next[kind(len+t)].p : first[kind(len)][agree].p; }
};

// One conversation in one step (rank 0). A chain = the head's first k drafts, then what the text gives after them, for no pass.
struct RepeatState {
    static constexpr int D = RepeatText::DEPTH;
    RepeatText text;
    RepeatRate rate;
    std::vector<int> head, words[D+1];         // drafts of the head; what the text adds after k of them
    std::vector<double> gain, tail[D+1];       // chance that a draft and all those before it are right: the head's (forecasts at the end), then each chain
    std::vector<int> guess; int len = 0; bool agree = false, on = false;  // what the text gives after no draft, judged at every step

    // h: the text without its last token x. end: a token after which nothing is drafted
    template<class End> void begin(const std::vector<int>& h, int x, End end) {
        head.clear(); gain.clear(); on = true; agree = false;
        for (auto& v : tail) v.clear();
        text.scan(h, x);
        len = text.tail(h, x, nullptr, 0, D, guess);
        cut(guess, end);
        words[0] = guess;
    }
    // One more draft of the head, p: chance that it is right if those before it are. cap: drafts this conversation may have verified.
    template<class End> void add(const std::vector<int>& h, int x, int id, double p, int cap, End end) {
        const int k = int(head.size());
        const double before = k ? gain[k-1] : 1;
        gain.resize(k);
        tail[k].clear();
        if (!words[k].empty()) {  // both have spoken: the same token is surer than the head alone, and one of two different ones is wrong
            const bool same = words[k][0] == id;
            const double q = rate.chance(length(k), 0, same);
            if (!k) agree = same;
            if (same) p = std::max(p, q); else fill(k, before * std::min(q, 1-p), cap);
        }
        head.push_back(id); gain.push_back(before * p);
        words[k+1].clear();
        if (k+1 >= D || end(id)) return;
        span[k+1] = text.tail(h, x, head.data(), k+1, D-k-1, words[k+1]);
        cut(words[k+1], end);
        if (!words[k+1].empty()) fill(k+1, gain[k] * rate.next[RepeatRate::kind(span[k+1])].p, cap);
    }
    int length(int k) const { return k ? span[k] : len; }
    // After the step, g: the a+1 tokens the model has just chosen, drafts: verified, from: as RowFew::choose gives it. Returns the
    // verdicts on the head's drafts: those verified, as without the text, or, when the text took their place, all those g can judge.
    std::pair<int, int> observe(const std::vector<int>& g, int a, int drafts, int from) {
        auto same = [&](const std::vector<int>& d) { int r = 0; while (r <= a && r < int(d.size()) && d[r] == g[r]) ++r; return r; };
        if (len) judge(guess, len, 0, std::min(a+1, int(guess.size())), same(guess));
        if (from > 0 && !(agree && std::equal(head.begin(), head.begin() + from, guess.begin(), guess.begin() + std::min(from, int(guess.size()))))) {
            std::vector<int> chain(head.begin(), head.begin() + from);  // not the candidate judged above: judged when it was verified
            chain.insert(chain.end(), words[from].begin(), words[from].end());
            judge(chain, span[from]-from, from, std::min({a+1, drafts, int(chain.size())}), same(chain));
        }
        on = false;
        if (from < 0) return {drafts, a};
        return {std::min(a+1, int(head.size())), same(head)};
    }
private:
    // Each link is judged where its price came from (add): the head spoke at the same place after the same tokens, for or against; else the text went on alone.
    void judge(const std::vector<int>& chain, int length, int from, int verdicts, int right) {
        int same = 0; while (same < int(std::min(head.size(), chain.size())) && head[same] == chain[same]) ++same;
        for (int t = from; t < verdicts && t <= right; ++t) {
            const int kind = RepeatRate::kind(length + t);
            (t < int(head.size()) && t <= same ? rate.first[kind][head[t] == chain[t]] : rate.next[kind]).add(t < right);
        }
    }
    int span[D+1] = {};  // length of the passage behind words[k], the k drafts of the head included
    template<class End> static void cut(std::vector<int>& w, End end) { for (size_t i = 0; i < w.size(); ++i) if (end(w[i])) { w.resize(i+1); return; } }
    void fill(int k, double g, int cap) {  // g: chance of the first added token and of all those before it
        tail[k].assign(gain.begin(), gain.begin() + k);
        for (int t = 0; t < int(words[k].size()) && k+t < cap; ++t) tail[k].push_back(t ? g *= rate.chance(length(k), t, true) : g);
    }
};

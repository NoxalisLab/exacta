#pragma once
// Rule of QE_DRAFT_SWAP (draft_swap.cuh), host only, no engine type: tests/draft_swap_test.cpp plays it against the replay that decided it.
// Frozen on the trace of dcV8 (24/12), accepted on a trace that had not served (dcTr: +1.73 s of 197 on the fixed load, 1 ms per step counted for the rest).
#include <algorithm>
#include <numeric>
#include <vector>
namespace draft_swap {
constexpr int STREAMS = 32, ROWS = 64, CANDIDATES = 12;
// Share of the second drafts that are right after a right first, by tenth of the confidence of the draft head
constexpr double RIGHT[10] = {.5, .25, .1042, .2045, .2835, .3808, .4167, .4387, .5262, .9216};
inline double worth(double first, double confidence) { return first * RIGHT[std::clamp(int(confidence * 10), 0, 9)]; }
// The streams whose first draft is the surest, best first. able: may carry two drafts.
inline std::vector<int> candidates(const double* first, const bool* able, int n) {
    std::vector<int> c;
    for (int i = 0; i < n; ++i) if (able[i]) c.push_back(i);
    std::stable_sort(c.begin(), c.end(), [&](int a, int b) { return first[a] > first[b]; });
    if (c.size() > CANDIDATES) c.resize(CANDIDATES);
    return c;
}
// plan (1 everywhere): the best second takes the row of the least sure first while it is expected to give more. Returns the exchanges.
// A stream that receives a second never loses its first: worth < first, so the two orders meet before.
inline int exchange(const double* first, const double* second, int n, const std::vector<int>& c, int* plan) {
    std::vector<int> add(c), drop(n);
    std::iota(drop.begin(), drop.end(), 0);
    std::stable_sort(add.begin(), add.end(), [&](int a, int b) { return second[a] > second[b]; });
    std::stable_sort(drop.begin(), drop.end(), [&](int a, int b) { return first[a] < first[b]; });
    int k = 0;
    for (; k < int(add.size()) && k < n; ++k) {
        const int i = drop[k], j = add[k];
        if (i == j || plan[i] != 1 || plan[j] != 1 || second[j] <= first[i]) break;
        plan[i] = 0; plan[j] = 2;
    }
    return k;
}
}

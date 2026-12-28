// Arithmetic of QE_HC_PARTS (hcparts.cuh). Host and device, no CUDA type: tests/test_hcparts.cpp compiles this file alone.
#pragma once
#include <algorithm>
#include <array>
#include <cstdlib>
#include <string>
#include <vector>
#ifdef __CUDACC__
#define HCP_FN __host__ __device__
#else
#define HCP_FN
#endif

constexpr int HCP_TILE = 16;       // rows of one tile: fold16 reduces 16 rows at a time
constexpr int HCP_BLOCK_ROWS = 128;  // rows one block can hold: its shared array of partial sums (8 warps x 4 outputs x 128 floats)
constexpr int HCP_MAX_PARTS = 4;   // the bench never found more than 2 useful (dcBL, 22/12)
constexpr int HCP_MAX_ROWS = 256;  // = DMAX_CAP, asserted in hcparts.cuh
// Fixed cost of one block of the down kernel (its weights, its epilogue), in rows. Measured on Qwen4, dcBL 22/12: down alone,
// 64 rows, 1 / 2 / 4 parts = 66.6 / 59.2 / 66.7 us.
constexpr int HCP_BLOCK_COST = 8;
constexpr int HCP_MODEL_MIN = 32;    // below, no arm was measured: the start-up measure may still choose a row count of 16
constexpr double HCP_MIN_GAIN = .01;  // measured table: a cut must beat today's kernels by this share

// First row and row count of part b of `parts` of a launch of M rows (a multiple of 16). Longest parts first, so that no long
// block starts last. Equal parts are those of the bench.
struct HcPart { int row, rows; };
HCP_FN constexpr HcPart hc_part(int M, int parts, int b) {
    const int n = M / HCP_TILE, q = n / parts, r = n % parts;
    return {HCP_TILE * (b * q + (b < r ? b : r)), HCP_TILE * (q + (b < r))};
}
constexpr bool hc_parts_valid(int M, int parts) {
    return M >= HCP_TILE && M <= HCP_MAX_ROWS && M % HCP_TILE == 0 && parts >= 1 && parts <= HCP_MAX_PARTS && parts * HCP_TILE <= M &&
           hc_part(M, parts, 0).rows <= HCP_BLOCK_ROWS;
}

// Parts for M rows, for M = 16, 32 ... 256. 0: today's kernels.
struct HcPartsTable {
    std::array<int, HCP_MAX_ROWS / HCP_TILE + 1> v{};
    int at(int M) const { return M >= HCP_TILE && M <= HCP_MAX_ROWS && M % HCP_TILE == 0 ? v[M / HCP_TILE] : 0; }
    std::string text() const {
        std::string s;
        for (int i = 1; i < (int)v.size(); ++i) s += (i > 1 ? "," : "") + std::to_string(i * HCP_TILE) + ":" + std::to_string(v[i]);
        return s;
    }
};

// Time of a grid of blocks x parts on sm processors, one block each at a time, taken in launch order (parts are the slow axis).
inline int hc_parts_span(int M, int parts, int blocks, int sm) {
    std::vector<int> busy(std::max(sm, 1), 0);
    for (int b = 0; b < parts; ++b) for (int x = 0; x < blocks; ++x)
        *std::min_element(busy.begin(), busy.end()) += HCP_BLOCK_COST + hc_part(M, parts, b).rows;
    return *std::max_element(busy.begin(), busy.end());
}
// Table without a measure: the shortest span, the fewest parts on a tie. blocks: output rows / 4.
inline HcPartsTable hc_parts_model(int blocks, int sm) {
    HcPartsTable t;
    for (int M = HCP_MODEL_MIN; M <= HCP_MAX_ROWS; M += HCP_TILE) {
        int best = 0, span = 0;
        for (int p = 1; p <= HCP_MAX_PARTS; ++p) if (hc_parts_valid(M, p)) {
            const int s = hc_parts_span(M, p, blocks, sm);
            if (!best || s < span) { best = p; span = s; }
        }
        t.v[M / HCP_TILE] = best;
    }
    return t;
}
// "32:2,64:2,96:0": the rows that are not named keep today's kernels. False: not a table.
inline bool hc_parts_parse(const char* s, HcPartsTable& t) {
    t = {};
    std::array<bool, HCP_MAX_ROWS / HCP_TILE + 1> seen{};
    while (true) {
        if (*s < '0' || *s > '9') return false;
        char* e; const long M = strtol(s, &e, 10);
        if (*e != ':' || e[1] < '0' || e[1] > '9') return false;
        const long p = strtol(e + 1, &e, 10);
        if (M < HCP_TILE || M > HCP_MAX_ROWS || M % HCP_TILE || p > HCP_MAX_PARTS || (p && !hc_parts_valid(int(M), int(p)))) return false;
        if (seen[M / HCP_TILE]) return false;
        seen[M / HCP_TILE] = true; t.v[M / HCP_TILE] = int(p);
        if (!*e) return true;
        if (*e != ',') return false;
        s = e + 1;
    }
}
// Can M rows be one rank's share of a step wider than 128 rows (QE_HC_DECODE; run_layers gives M = (T+31)/32*16 rows to each rank)?
// Such a share takes today's kernels of a wide step, which are not always those of a step of M rows: 80 and 112 rows.
constexpr bool hc_parts_share_of_wide(int M, int wide_rows) {
    const int T = std::max(129, 2 * M - 31);  // smallest such step
    return T <= 2 * M && 2 * M <= HCP_MAX_ROWS && T <= wide_rows;
}
// Choice from measured times: ms[0] = today's kernels, ms[p] = p parts, 0 or less = not measured.
inline int hc_parts_pick(const std::array<double, HCP_MAX_PARTS + 1>& ms) {
    int best = 0;
    for (int p = 1; p <= HCP_MAX_PARTS; ++p) if (ms[p] > 0 && (!best || ms[p] < ms[best])) best = p;
    return best && ms[0] > 0 && ms[best] < ms[0] * (1 - HCP_MIN_GAIN) ? best : 0;
}

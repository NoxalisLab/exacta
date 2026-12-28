// QE_WAVES (0 by default): launches whose blocks all fit on the SMs at once and share them evenly. Host arithmetic only:
// tests/test_waves.cpp compiles this file alone. Kernels: waves.cuh. Inventory: docs/etudes/vagues_blocs.md.
//   QE_WAVES = shape + 4*attention + 8*hc
//   shape 1, 2, 3: shared expert up projection of decode steps (today 65 blocks per 64 rows, 257 warps for 192 sub-cores).
//             The step is cut into pieces, one launch each. A piece takes warps of 2 output rows x 32 tokens, 4 x 16 or
//             2 x 16, whichever fits (wave_fits); the value names the one tried first. Rows no shape fits keep today's launch.
//   4: prompt attention in batches of a whole number of blocks per SM (today 256 rows for 48 SMs: 16 SMs get a sixth block)
//   8: prompt HC down projection in 48 blocks (today 60: twelve blocks hold only the four injection rows)
// QE_WAVES_ROWS=LO-HI[,LO-HI...]: row counts of a step that may take the shapes (one row count: LO). Set it from measured verdicts.
// No sum crosses an output element in any of the three: each keeps its K order, its escapes and its roundings.
// QE_WAVES_CHECK=1: today's launch on every row, every output word inverted, the new launches, then every word compared and,
// for the captured launches, counted against the rows of the step. QE_WAVES_FAULT (with the check only): the new launch of the
// shape (1), the attention (2) or the HC part (3) leaves out its last blocks, or the rows after the new pieces are not computed (4).
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

constexpr int WAVE_ATT = 4, WAVE_HC = 8, WAVE_MAX = 15;
constexpr int WAVE_GRAPHS = 4;       // values of the shape: part of the key of every captured graph
constexpr int WAVE_BLOCK_WARPS = 4;
constexpr int WAVE_MAX_LOAD = 125;   // percent: the fullest SM may hold this much of an even share (today at 64 rows: 150)
struct WaveShape { int rows, toks, per_sm; };  // per_sm: resident blocks per SM, limited by registers (GB10, machine code). The driver's answer replaces it at start
constexpr WaveShape WAVE_SHAPE[WAVE_GRAPHS] = {{2, 64, 2}, {2, 32, 4}, {4, 16, 3}, {2, 16, 7}};  // 0: today

inline int wave_env(const char* key, int dflt, int lo, int hi) {
    const char* v = getenv(key);
    if (!v || !*v) return dflt;
    char* end; const long k = strtol(v, &end, 10);
    if (*end || k < lo || k > hi) { fprintf(stderr, "%s must be %d to %d\n", key, lo, hi); exit(2); }
    return int(k);
}
struct WaveRange { int lo, hi; };
// Empty when the text is not a list of ranges.
inline std::vector<WaveRange> wave_ranges(const char* p) {
    std::vector<WaveRange> r;
    for (;; ++p) {
        char* e; const long lo = strtol(p, &e, 10); long hi = lo;
        if (e == p) return {};
        if (*e == '-') { p = e + 1; hi = strtol(p, &e, 10); if (e == p) return {}; }
        if (lo < 1 || hi < lo || hi > 1 << 20) return {};
        r.push_back({int(lo), int(hi)}); p = e;
        if (!*p) return r;
        if (*p != ',') return {};
    }
}
inline const char* wave_rows_text() { const char* v = getenv("QE_WAVES_ROWS"); return v && *v ? v : "32-256"; }
static int g_waves = wave_env("QE_WAVES", 0, 0, WAVE_MAX);
static const int g_waves_check = wave_env("QE_WAVES_CHECK", 0, 0, 1);
static const int g_waves_fault = wave_env("QE_WAVES_FAULT", 0, 0, 4);
static const int g_waves_pv = wave_env("QE_WAVES_PV", 5, 1, 6);  // k_att3_pv blocks per SM and batch. Nine are resident (measured on GB10)
static const std::vector<WaveRange> g_wave_rows = [] {
    auto r = wave_ranges(wave_rows_text());
    if (r.empty()) { fprintf(stderr, "QE_WAVES_ROWS must be ranges of rows such as 64,96-128\n"); exit(2); }
    return r;
}();
struct WaveGpu { int sms, per_sm[WAVE_GRAPHS]; };  // blocks of each shape resident on one SM
static WaveGpu g_wave_gpu{0, {}};  // read at start
static bool g_wave_hold = false;   // the reference launches of a check are running
inline int wave_shape() { return g_waves & 3; }
inline bool wave_on(int bit) { return (g_waves & bit) && !g_wave_hold; }

// Tiles of a launch over N outputs and M tokens, a multiple of the tokens of the shape. Block b: token tile b % tiles, its four warps take the row groups
// 4*(b/tiles)+w. The blocks of one SM (b, b+48, ...) read the same tokens when tiles divides 48.
// The outputs after the last whole group of four warps (one here, the expert gate) get no block: they are cut in pieces of
// 16 tokens, and the first warps of each token tile compute one piece each after their own rows.
inline int wave_groups(WaveShape s, int N) { return N / (WAVE_BLOCK_WARPS * s.rows); }
inline int wave_tiles(WaveShape s, int M) { return M / s.toks; }
inline int wave_blocks(WaveShape s, int N, int M) { return wave_groups(s, N) * wave_tiles(s, M); }
inline bool wave_tail_held(WaveShape s, int N) {  // a warp for every piece of those outputs
    return N % (WAVE_BLOCK_WARPS * s.rows) * (s.toks / 16) <= WAVE_BLOCK_WARPS * wave_groups(s, N);
}
// One resident round, and no SM far above an even share of the M*N sums.
inline bool wave_fits(int shape, int N, int M, const WaveGpu& g) {
    const WaveShape s = WAVE_SHAPE[shape];
    const int b = wave_blocks(s, N, M);
    if (g.sms < 1 || M % s.toks || !b || !wave_tail_held(s, N) || b > g.sms * g.per_sm[shape]) return false;
    const long long fullest = (long long)((b + g.sms - 1) / g.sms) * WAVE_BLOCK_WARPS * s.rows * s.toks;
    return 100 * fullest * g.sms <= (long long)WAVE_MAX_LOAD * M * N;
}
struct WavePiece { int shape, rows; };
// First piece of `left` rows: the most rows that some shape fits, `first` being tried before the others. Shape 0: today's launch.
inline WavePiece wave_piece(int first, int N, int left, const WaveGpu& g) {
    for (int M = left / 16 * 16; M > 0; M -= 16) {
        if (wave_fits(first, N, M, g)) return {first, M};
        for (int s = 1; s < WAVE_GRAPHS; ++s) if (wave_fits(s, N, M, g)) return {s, M};
    }
    return {0, left};
}
// Launches of today for that many rows (gemv_decode with its default settings: 64 rows, then 48, or 32, 16 and the rest).
inline int wave_today(int rows) {
    const int left = rows % 64;
    return rows / 64 + (left == 48 ? 1 : left / 32 + left % 32 / 16 + (left % 16 > 0));
}
// The pieces of a step of `rows` rows. Never more launches than today. Today's launch as the only piece: the step stays as it is.
inline std::vector<WavePiece> wave_plan(int first, int N, int rows, const WaveGpu& g, const std::vector<WaveRange>& allowed) {
    bool on = false;
    for (auto& r : allowed) on |= rows >= r.lo && rows <= r.hi;
    std::vector<WavePiece> p;
    if (!first || !on || rows < 1) return {{0, rows}};
    for (int left = rows; left > 0; left -= p.back().rows) p.push_back(wave_piece(first, N, left, g));
    if (int(p.size()) - 1 + (p.back().shape ? 1 : wave_today(p.back().rows)) > wave_today(rows)) return {{0, rows}};
    return p;
}
inline std::string wave_plan_text(const std::vector<WavePiece>& plan) {
    std::string t;
    for (auto& p : plan) t += (t.empty() ? "" : "+") + std::to_string(p.rows) + (p.shape ? "(" + std::to_string(WAVE_SHAPE[p.shape].rows) + "x" + std::to_string(WAVE_SHAPE[p.shape].toks) + ")" : "(today)");
    return t;
}

// Next batch of a prompt attention of `left` rows: per_sm blocks on every SM, the last batch takes the remainder and stays
// below 1.5 batches. k_att3_qk works on groups of 4 rows, so a batch that is not the last one is a multiple of 4.
inline int wave_batch(int left, int sms, int per_sm) {
    const int full = sms * per_sm / 4 * 4;
    return full <= 0 || (left + full / 2) / full <= 1 ? left : full;
}

// Launches that really ran: counted at each replay of the graph that holds them (as IlvRuns).
// steps: up projections given to the new launches. rows: rows of these steps, words: their output words under the check.
// up: new launches, rest: rows left to today's launch, faults: injected faults (1 and 4) that changed something.
struct WaveRuns { unsigned long long steps = 0, up = 0, rows = 0, rest = 0, words = 0, faults = 0, att = 0, batches = 0, hc = 0; };
static WaveRuns g_wave_run, g_wave_captured;
inline void wave_replayed(const WaveRuns& r) {
    g_wave_run.steps += r.steps; g_wave_run.up += r.up; g_wave_run.rows += r.rows; g_wave_run.rest += r.rest; g_wave_run.words += r.words; g_wave_run.faults += r.faults;
}
// Parts of `waves` that never ran.
inline std::string wave_idle(int waves, const WaveRuns& r) {
    std::string t;
    const auto part = [&](bool off, const char* name) { if (off) t += (t.empty() ? "" : ", ") + std::string(name); };
    part((waves & 3) && !r.steps, "shared"); part((waves & WAVE_ATT) && !r.att, "attention"); part((waves & WAVE_HC) && !r.hc, "hc");
    return t;
}
// Verdict of the check. d: words compared, words that differ. A requested part that never ran is named: no "check ok" before all ran.
inline std::string wave_check_text(int waves, int fault, const WaveRuns& r, const unsigned long long d[2]) {
    std::string t;
    const std::string idle = wave_idle(waves, r);
    const auto part = [&](unsigned long long n, const char* name) { if (n) t += std::string(", ") + name + " " + std::to_string(n) + " launches equal"; };
    if (r.steps) t = ", shared words " + std::to_string(d[0]) + " expected " + std::to_string(r.words) + " differ " + std::to_string(d[1]);
    part(r.att, "attention"); part(r.hc, "hc");
    const char* verdict = d[1] || d[0] != r.words ? "FAILED" : !idle.empty() ? "incomplete" : "ok";
    if (!idle.empty()) t += ", not run: " + idle;
    if (fault && !r.faults) t += ", fault " + std::to_string(fault) + " not applied yet";
    return std::string("check ") + verdict + (t.empty() ? "" : ":" + t.substr(1));
}

// Why the option cannot run with these settings, or null.
struct WaveNeeds { int simt, pad_check, attn3, att6, hc2, dense, prompt_checks; };
inline const char* wave_refusal(int waves, int check, int fault, const WaveNeeds& n) {
    if (fault && !check) return "QE_WAVES_FAULT needs QE_WAVES_CHECK=1";
    if (fault && !(fault == 1 || fault == 4 ? waves & 3 : waves & (fault == 2 ? WAVE_ATT : WAVE_HC))) return "QE_WAVES_FAULT names a part that is off";
    if ((waves & 3) && n.simt) return "QE_WAVES 1 to 3 does not run with QE_SIMT, which replaces the same launch";
    if ((waves & 3) && n.pad_check) return "QE_WAVES 1 to 3 does not run with QE_ROW_PAD_CHECK: check one option at a time";
    if ((waves & WAVE_ATT) && !(n.attn3 && n.att6)) return "QE_WAVES 4 needs QE_PF_ATTN3 and QE_ATT6";
    if ((waves & WAVE_HC) && !n.hc2) return "QE_WAVES 8 needs QE_PF_HC2";
    if ((waves & WAVE_HC) && n.dense) return "QE_WAVES 8 reads packed weights, not those of QE_DENSE_BF16";
    if (check && (waves & (WAVE_ATT | WAVE_HC)) && n.prompt_checks) return "QE_WAVES_CHECK does not run with QE_PF_ATTN3=2, QE_PF_ATT32=2, QE_PF_QK16=2 or QE_PF_HC2=2: check one option at a time";
    return nullptr;
}

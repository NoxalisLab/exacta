// ---------------------------------------------------------------------------------------------
// Common prompt pass (QE_COMMON_PASS): block table and packing rules. Host only, no CUDA here, so that
// tests/prompt_pass_test.cc can run it on any machine.
//
// One forward carries several prompts. The k ranges of a split-K projection, and the kernel of every
// projection, depend on the number of rows of the launch (gemm_x12.cuh: launch_dense). A prompt therefore
// keeps the row count it would have alone:
//   - its full blocks of 1024 rows first, one table entry each, all members' full blocks before any tail;
//   - then its tail of 129..1023 rows, planned on that tail's own row count.
// QE_PASS_JOIN_SHORT can append 65..128 rows after admission. Up to 64 rows always run outside.
// Tails whose plans give the same launch in every respect (pass_class) may share one launch.
// QE_PASS_SHORT=N: whole prompts of 1 to 128 tokens join too, at most N in a pass. Those of 1 to 64 tokens are then planned on
// 128 rows wherever they are read, alone or not: the kernels and K ranges of a prompt of 65 to 128 tokens. They depend neither on
// the neighbours nor on the number of rows of the launch. Other words than without the option, for these prompts only: the short
// tail of a longer prompt keeps its own.
// ---------------------------------------------------------------------------------------------
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

constexpr int PASS_BLOCK = 1024;     // rows of a full block (IDX_R groups and prefix entries end on it)
constexpr int PASS_SHORT = 128;      // longest tail ignored for admission
constexpr int PASS_ROWS = 7168;      // rows of one pass: 8192 rows of scratch less the reserve
constexpr int PASS_RESERVE = 1024;   // rows of S and xn left free in front, written by each member's MTP rows and short tail
constexpr int PASS_ENTRIES = 16;     // launches of one pass, and pieces of a pass without the whole short prompts
constexpr int PASS_SEGMENTS = 64;    // pieces of a pass, the whole short prompts included: sequences of one step (BMAX, kernels.cuh)
constexpr int PASS_SHORT_FILL = PASS_BLOCK - PASS_SHORT;  // a launch of whole short prompts that is left for another one holds at least this
static int g_pass_shorts = 0;        // QE_PASS_SHORT
static inline bool pass_brief(int start, int len) { return g_pass_shorts && !start && len > 0 && len <= PASS_SHORT; }
// Rows that choose the kernels of a prompt read from its first token, when they are not its own: 0, or 128.
static inline int short_plan(int start, int len) { return pass_brief(start, len) && len <= 64 ? PASS_SHORT : 0; }
static inline int short_blocks(int rows) { return rows ? (rows - 1) / PASS_SHORT_FILL + 1 : 0; }  // launches that whole short prompts of that many rows need at most

// Two row counts above 64 with the same class launch the same kernel with the same K slices for every matrix:
// the grids count tiles of 128 rows. 512 is also a class limit: the fused epilogue starts there for K <= 256.
static inline int pass_class(int n) { return 2 * ((n - 1) / 128) + (n >= 512); }

struct PassMember { int slot = -1, start = 0, len = 0; };  // tokens [start, len) are to compute; start is a multiple of 1024
struct PassEntry {
    int row = 0, rows = 0;   // physical rows in the pass
    int slot = -1;           // state slot of the member
    int member = 0, rank = 0;  // index of the member, index of this piece inside the member
    int pos = 0;             // position of the first token in the member's prompt
    int plan = 0;            // rows this piece has when the member runs alone
};
struct PassBlock { int row = 0, rows = 0, plan = 0, first = 0, count = 0; };  // one launch: entries [first, first + count)

struct PassTable {
    std::vector<PassMember> members;
    std::vector<PassEntry> entries;  // in physical row order, contiguous
    std::vector<PassBlock> blocks;   // full blocks are blocks [0, full / 1024)
    std::vector<int> cut;            // per block: slot whose recurrent state must be copied after it, or -1
    int full = 0, rows = 0;
    int shorts = 0, short_rows = 0;  // whole short prompts (QE_PASS_SHORT)

    int used() const { return (int)entries.size() - shorts + short_blocks(short_rows); }  // of PASS_ENTRIES
    int spare() const { return std::min(PASS_ENTRIES - used(), PASS_SEGMENTS - (int)entries.size()); }  // pieces that can still be added
    bool is_full(int b) const { return blocks[b].row < full; }
    // physical row of token `pos` of a member, -1 if that token is not computed by this pass
    int row_of(int member, int pos) const {
        for (const auto& e : entries) if (e.member == member && pos >= e.pos && pos < e.pos + e.rows) return e.row + pos - e.pos;
        return -1;
    }
    uint64_t digest(bool join_short = false, int whole = 0) const {
        uint64_t h = 0xcbf29ce484222325ull;
        auto mix = [&](uint64_t v) { h = (h ^ v) * 0x100000001b3ull; h ^= h >> 29; };
        if (join_short) mix(1);
        if (whole) mix(whole);
        if (g_pass_shorts) mix(g_pass_shorts + 0x5307);
        for (const auto& m : members) { mix(m.slot); mix(m.start); mix(m.len); }
        for (const auto& e : entries) { mix(e.row); mix(e.rows); mix(e.slot); mix(e.pos); mix(e.plan); }
        for (const auto& b : blocks) { mix(b.row); mix(b.rows); mix(b.plan); }
        for (int c : cut) mix(uint64_t(c + 1));
        return h | 1;  // never 0: 0 stands for "no pass"
    }
};

// What a prompt brings to a pass: its full blocks, and its tail unless that one is short.
struct PassShape { int full = 0, tail = 0; int rows() const { return full + tail; } int entries() const { return full / PASS_BLOCK + (tail > 0); } };
static inline PassShape pass_shape(int start, int len) {
    PassShape s;
    if (start < 0 || start % PASS_BLOCK || len <= start) return s;
    const int n = len - start;
    s.full = n / PASS_BLOCK * PASS_BLOCK;
    s.tail = n % PASS_BLOCK > PASS_SHORT || pass_brief(start, len) ? n % PASS_BLOCK : 0;
    return s;
}

// Members in order. share = false: one launch per tail.
static inline PassTable pass_build(const std::vector<PassMember>& members, bool share = true, int join_room = 0, int whole = 0) {
    PassTable t;
    t.members = members;
    std::vector<PassEntry> tails;
    for (int i = 0; i < (int)members.size(); ++i) {
        const auto& m = members[i];
        const PassShape s = pass_shape(m.start, m.len);
        int k = 0;
        for (int r = 0; r < s.full; r += PASS_BLOCK, ++k)
            t.entries.push_back({t.full + r, PASS_BLOCK, m.slot, i, k, m.start + r, PASS_BLOCK});
        t.full += s.full;
        const int plan = short_plan(m.start, m.len);
        if (s.tail) tails.push_back({0, s.tail, m.slot, i, k, m.start + s.full, plan ? plan : s.tail});
        if (pass_brief(m.start, m.len)) { ++t.shorts; t.short_rows += s.tail; }
    }
    t.rows = t.full;
    // neighbours of one class: the order of the tails is free (each row has its own k chain)
    std::stable_sort(tails.begin(), tails.end(), [](const PassEntry& a, const PassEntry& b) { return pass_class(a.plan) < pass_class(b.plan); });
    for (auto& e : tails) { e.row = t.rows; t.rows += e.rows; t.entries.push_back(e); }
    for (int i = 0; i < (int)t.entries.size(); ++i) {
        const auto& e = t.entries[i];
        // A launch of exactly 1024 rows is a full block everywhere (sharded between the ranks): stay below it.
        if (share && e.row >= t.full && !t.blocks.empty()) {
            auto& b = t.blocks.back();
            if (b.row >= t.full && pass_class(b.plan) == pass_class(e.plan) && b.rows + e.rows < PASS_BLOCK) { b.rows += e.rows; ++b.count; continue; }
        }
        t.blocks.push_back({e.row, e.rows, e.plan, i, 1});
    }
    // Append only after packing. Keep physical T too: sharing class 0 crosses the PF_STORE threshold.
    if (join_room) for (int i = 0; i < (int)members.size() && t.spare() > 0; ++i) {
        const auto& m = members[i];
        const int n = m.len - m.start, tail = n % PASS_BLOCK;
        if (n < PASS_BLOCK || tail <= 64 || tail > PASS_SHORT || t.rows + tail > join_room) continue;
        t.blocks.push_back({t.rows, tail, tail, (int)t.entries.size(), 1});
        t.entries.push_back({t.rows, tail, m.slot, i, n / PASS_BLOCK, m.len - tail, tail});
        t.rows += tail;
    }
    // The prefix cache keeps the state at the last multiple of 1024 before the prompt's last token. If the pass goes past
    // it, the recurrent states are copied after the block that ends there.
    t.cut.assign(t.blocks.size(), -1);
    for (int b = 0; b < t.full / PASS_BLOCK; ++b) {
        const auto& e = t.entries[b];
        const auto& m = members[e.member];
        if (whole && &m == &members.back()) continue;
        if (e.pos + PASS_BLOCK == (m.len - 1) / PASS_BLOCK * PASS_BLOCK && t.row_of(e.member, e.pos + PASS_BLOCK) >= 0) t.cut[b] = m.slot;
    }
    return t;
}

// Checked before every pass, without using the code above: nullptr, or what is wrong.
static inline const char* pass_verify(const PassTable& t, int join_room = 0, int whole = 0) {
    auto brief = [](const PassMember& m) { return g_pass_shorts && m.start == 0 && m.len >= 1 && m.len <= 128; };
    int shorts = 0, launched = 0;
    for (const auto& m : t.members) shorts += brief(m);
    for (const auto& b : t.blocks) launched += (size_t)b.first < t.entries.size() && (size_t)t.entries[b.first].member < t.members.size() && brief(t.members[t.entries[b.first].member]);
    if (t.entries.empty() || t.rows > PASS_ROWS || (int)t.entries.size() - shorts > PASS_ENTRIES || shorts > g_pass_shorts || t.entries.size() > 64 || t.blocks.size() > 16) return "size";
    int row = 0;
    bool tails = false;
    std::vector<int> next(t.members.size()), pieces(t.members.size());
    int left = join_room, base = 0, full = 0, packed = 0;
    for (size_t i = 0; i < t.members.size(); ++i) {
        const auto& m = t.members[i];
        next[i] = m.start;
        const int n = m.len - m.start, r = n % 1024;
        full += n / 1024 * 1024;
        if (brief(m)) { left -= n; packed += n; continue; }
        left -= n - (r <= 128 ? r : 0);
        base += n / 1024 + (r > 128);
    }
    const int spare = packed ? (packed + 895) / 896 : 0;  // launches kept for the whole short prompts
    if (launched > spare) return "launches of short prompts";
    if (full != t.full || t.cut.size() != t.blocks.size() || (join_room && left < 0)) return "capacity";
    for (const auto& e : t.entries) {
        if ((size_t)e.member >= t.members.size()) return "member";
        const auto& m = t.members[e.member];
        if (e.row != row || e.slot != m.slot) return "row or slot of an entry";
        if (e.pos != next[e.member] || e.rank != pieces[e.member]++) return "pieces of a member out of order";
        if (e.rows == 1024) { if (tails) return "full block after a tail"; if (e.plan != 1024 || e.pos % 1024) return "plan of a full block"; }
        else {
            tails = true;
            if (brief(m)) { if (e.pos || e.rows != m.len || e.plan != (m.len <= 64 ? 128 : m.len)) return "whole short prompt"; }
            else if (e.rows <= 64 || e.rows > 1023 || e.pos % 1024 || e.plan != e.rows || e.pos + e.rows != m.len) return "tail";
        }
        row += e.rows; next[e.member] += e.rows;
    }
    for (size_t i = 0; i < t.members.size(); ++i) {
        const auto& m = t.members[i];
        const int n = m.len - m.start, r = n % 1024;
        int outside = r <= 128 && !brief(m) ? r : 0;
        if (n >= 1024 && outside > 64 && outside <= left && base + spare < PASS_ENTRIES && base + shorts < 64) {
            if (base + shorts >= (int)t.entries.size() || t.entries[shorts + base++].member != (int)i) return "short order";
            left -= outside; outside = 0;
        }
        if (whole && i + 1 == t.members.size() && (m.len >= whole || m.len % 1024)) return "split";
        if (next[i] != m.len - outside) return "member coverage";
    }
    if (row != t.rows) return "rows";
    row = 0; int at = 0;
    for (size_t k = 0; k < t.blocks.size(); ++k) {
        const auto& b = t.blocks[k];
        if (b.row != row || b.first != at || b.count < 1 || b.count > (int)t.entries.size() - at) return "blocks";
        const auto& first = t.entries[at];
        const int end = first.pos + 1024;
        const int len = whole && first.member + 1 == (int)t.members.size() ? whole : t.members[first.member].len;
        const bool save = first.rows == 1024 && end == (len - 1) / 1024 * 1024 && next[first.member] > end;
        if (t.cut[k] != (save ? first.slot : -1)) return "boundary copy";
        const bool whole_short = brief(t.members[first.member]);
        if (whole_short && b.rows >= 1024) return "short launch of a full block";
        if (b.plan <= 64) return "small kernels";
        if (first.rows <= 128 && !whole_short && (b.count != 1 || b.plan != first.rows)) return "short launch";
        int n = 0;
        for (int i = 0; i < b.count; ++i) {
            const auto& e = t.entries[at++];
            n += e.rows;
            if ((e.rows == 1024) != (b.rows == 1024)) return "full block merged";
            if (e.rows <= 128 && brief(t.members[e.member]) != whole_short) return "short tail merged with a whole prompt";
            if ((e.plan + 127) / 128 != (b.plan + 127) / 128 || (e.plan >= 512) != (b.plan >= 512)) return "plan of a shared launch";
        }
        if (n != b.rows || n > 1024) return "rows of a block";
        row += n;
    }
    return at == (int)t.entries.size() && row == t.rows ? nullptr : "coverage";
}

// ---------------------------------------------------------------------------------------------
// Which of the waiting prompts go together. w: rows and entries of each prompt still waiting, in admission order (the
// first one leads); ok = false: it cannot join (it ends the run). middle: prompts up to the median request, counted from
// the first one of w. Returns how many consecutive prompts to take.
//   - all that can join fits in one pass: take it all (another pass would only pay the fixed cost again);
//   - before the median request: no more passes than needed, of about equal width in rows, the last one ending on it;
//   - after it: fill to capacity.
// ---------------------------------------------------------------------------------------------
struct PassItem { int rows = 0, entries = 0; bool ok = false, brief = false; };  // brief: a whole short prompt, entries = 0 (it shares launches)
struct PassLoad {
    int rows = 0, entries = 0, shorts = 0, short_rows = 0;
    void add(const PassItem& w) { rows += w.rows; entries += w.entries; if (w.brief) { ++shorts; short_rows += w.rows; } }
    bool fits(int cap, int most) const { return rows <= cap && entries + short_blocks(short_rows) <= most && entries + shorts <= PASS_SEGMENTS && shorts <= g_pass_shorts; }
};
static inline PassItem pass_item(int start, int len, int room) {
    const PassShape s = pass_shape(start, len);
    if (pass_brief(start, len)) return {s.rows(), 0, s.rows() <= room, true};
    return {s.rows(), s.entries(), s.rows() > 0 && s.rows() <= room && s.entries() <= PASS_ENTRIES};
}
static inline int pass_fill(const std::vector<PassItem>& w, int from, int to, int cap, int most) {  // first index not taken
    PassLoad load;
    int j = from;
    for (; j < to && w[j].ok; ++j) { load.add(w[j]); if (!load.fits(cap, most)) break; }
    return j;
}
static inline int pass_count(const std::vector<PassItem>& w, int from, int to, int cap, int most) {
    int k = 0;
    for (int j = from; j < to; ++k) { const int e = pass_fill(w, j, to, cap, most); if (e == j) return 1 << 20; j = e; }
    return k;
}
static inline int pass_take(const std::vector<PassItem>& w, int middle, bool median, int cap = PASS_ROWS, int most = PASS_ENTRIES) {
    int end = 0;
    while (end < (int)w.size() && w[end].ok) ++end;
    const int fill = pass_fill(w, 0, end, cap, most);
    if (!median || fill == end || middle <= 0) return fill;
    const int to = std::min(middle, end), k = pass_count(w, 0, to, cap, most);
    if (k > (1 << 16)) return fill;
    if (k <= 1) return to;
    int64_t left = 0;
    for (int j = 0; j < to; ++j) left += w[j].rows;
    int64_t rows = w[0].rows;
    int j = 1;
    for (const int last = pass_fill(w, 0, to, cap, most); j < last; ++j) {
        // compare |rows * k - left| with and without the next prompt; never leave more than k - 1 passes behind
        const int64_t now = left - rows * k, then = (rows + w[j].rows) * k - left;
        if (then > now && pass_count(w, j, to, cap, most) <= k - 1) break;
        rows += w[j].rows;
    }
    return j;
}

static inline int pass_alone(int left, int chunk) {
    return 1 + ((left - 1) / PASS_BLOCK * PASS_BLOCK + chunk - 1) / chunk;
}

// Leave existing groups intact. Only the last member may spill.
static inline int pass_plan(std::vector<PassMember>& who, const std::vector<PassItem>& w,
                            int middle, bool median, int room, int join, int chunk, bool resume) {
    int n = resume ? int(w[0].ok) : pass_take(w, middle, median, room);
    if (!chunk || n == (int)who.size() || (median && middle > 0 && n >= middle)) return n;
    if (w[n].ok) {
        if (!resume) return n;
        // Bring the following group only if it fits intact.
        const int end = 1 + pass_take({w.begin()+1, w.end()}, middle-1, median, room);
        PassLoad load;
        for (int j = 0; j < end; ++j) {
            const int r = (who[j].len - who[j].start) % PASS_BLOCK;
            const bool extra = join && !w[j].brief && r > 64 && r <= PASS_SHORT;
            load.add(w[j]);
            load.rows += extra ? r : 0;
            load.entries += extra;
        }
        return load.fits(room, PASS_ENTRIES) ? end : n;
    }
    if (w[n].rows <= room) return n;
    int rows = room, entries = PASS_ENTRIES;
    if (n) {
        const auto t = pass_build({who.begin(), who.begin() + n}, true, join);
        rows -= t.rows;
        entries = t.spare();
    }
    const int take = std::min(rows / PASS_BLOCK, entries) * PASS_BLOCK;
    if (!take) return n;
    auto& m = who[n];
    const int left = m.len - m.start;
    // Never add a pass to the serial budget, even with a separate short tail.
    const int outside = left > w[n].rows;
    const int cost = int(!n) + (w[n].rows - take + room - 1) / room + outside;
    if (!(resume && !n) && cost > pass_alone(left, chunk)) return n;
    m.len = m.start + take;
    return n + 1;
}

// Order of one round of admissions: fewest remaining tokens first, arrival order on ties, equal prompts side by side.
template<class Same> static inline std::vector<size_t> pass_order(const std::vector<int>& left, Same same) {
    std::vector<size_t> first(left.size()), order(left.size());
    for (size_t k = 0; k < left.size(); ++k) {
        order[k] = first[k] = k;
        for (size_t j = 0; j < k; ++j) if (first[j] == j && left[j] == left[k] && same(j, k)) { first[k] = j; break; }
    }
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return left[a] != left[b] ? left[a] < left[b] : first[a] < first[b]; });
    return order;
}

// Admission window of the resumed prompts (QE_HOLD_MS, QE_HOLD_N). kind: 0 exact cache hit, or resumed with nothing to
// bring to a pass; 1 resumes a cached prefix and can join a pass; 2 starts from nothing. Only kind 1 ever waits, all of
// them or none: never while nothing decodes, nor once a prompt of kind 2 is there (its pass starts now), nor past the
// delay, nor when enough of them can already leave together.
struct HoldItem { int kind; double ms; };
static inline int hold_kind(int left, int len, int room) {  // left: tokens still to compute
    return left <= 0 ? 0 : left >= len ? 2 : pass_item(len - left, len, room).ok;
}
enum class HoldWhy { none, wait, idle, fresh, late, full };
static inline HoldWhy hold_decide(const std::vector<HoldItem>& w, bool idle, int room, double limit_ms, int limit_n) {
    int n = 0; double oldest = 0; bool fresh = false;
    for (const auto& x : w) { if (x.kind == 1) { ++n; oldest = std::max(oldest, x.ms); } fresh |= x.kind == 2; }
    if (!n) return HoldWhy::none;
    if (idle) return HoldWhy::idle;
    if (fresh) return HoldWhy::fresh;
    if (oldest >= limit_ms) return HoldWhy::late;
    return n >= std::min(limit_n, std::max(1, room)) ? HoldWhy::full : HoldWhy::wait;
}

// Rank 0 only. A single resumed prompt may miss exactly one admission round.
// Never postpone a batch that can already run together, or a request held last round.
static inline bool join_end_wait(int mode, bool completed, bool draining, int running,
                                 int room, int queued, bool deferred, int kind) {
    return mode == 2 && completed && !draining && running > 0 && room >= 2 &&
           queued == 1 && !deferred && kind == 1;
}

// Errors injected by the check (QE_COMMON_FAULT). Each returns how many places really changed: 0 = nothing was tested.
static inline int pass_fault_plan(PassTable& t) {  // every tail launch planned on a row count of another class
    int n = 0;
    for (auto& b : t.blocks) if (b.row >= t.full) { b.plan = b.plan <= 384 ? 1023 : 129; ++n; }
    return n;
}
// One boundary state copied a block too early, or not at all if its member has no earlier block here. saved(B): the prefix
// cache keeps boundary B, so the check reads that copy.
template<class Saved> static inline int pass_fault_cut(PassTable& t, Saved saved) {
    for (size_t b = 0; b < t.cut.size(); ++b) {
        if (t.cut[b] < 0 || !saved(t.entries[b].pos + PASS_BLOCK)) continue;
        if (b && t.cut[b-1] < 0 && t.entries[b-1].member == t.entries[b].member) std::swap(t.cut[b-1], t.cut[b]);
        else t.cut[b] = -1;
        return 1;
    }
    return 0;
}

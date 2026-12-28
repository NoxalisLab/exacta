#pragma once
#include <algorithm>
#include <cstdint>
#include <set>
#include <vector>

namespace slot_keep {
using Tokens = std::vector<int>;
using ClockList = std::vector<long>;

inline uint64_t mix(uint64_t h, uint64_t x) {
    return (h ^ x) * 1099511628211ULL;
}
inline uint64_t hash(const Tokens& p) {
    uint64_t h = 1;
    for (int x : p) h = mix(h, x);
    return h;
}

struct Tag { int slot, B, length; uint64_t sum; };

inline bool staged(int B, const Tokens& head, const Tokens& tokens, int length) {
    return B > 0 && B % 1024 == 0 && B < length && int(head.size()) == B + 1 &&
           int(tokens.size()) >= B && std::equal(head.begin(), head.begin() + B, tokens.begin());
}
inline bool valid(Tag t, int slot, int B, const Tokens& head, const Tokens& tokens) {
    return t.slot == slot && t.B == B && t.sum == hash(head) && staged(B, head, tokens, t.length);
}

// Equal boundaries (after a clone): the entry of an open slot, so that each conversation resumes in place.
template<class Pool>
int lookup(const Pool& pool, const Tokens& p, int fault = 0, const Tokens* open = nullptr, int slot = -1) {
    int best = -1;
    auto near = [&](int i) { return i / 2 == slot || (open && (*open)[i/2]); };
    for (int i = 0; i < int(pool.size()); ++i) {
        const auto& e = pool[i];
        if (!e.used || e.B >= int(p.size()) || (best >= 0 && (pool[best].B > e.B || (pool[best].B == e.B && (near(best) || !near(i)))))) continue;
        int n = e.B + 1 - (fault == 3 ? 1024 : fault == 8 ? 1 : 0);
        if (std::equal(e.prompt.begin(), e.prompt.begin() + n, p.begin())) best = i;
    }
    return best;
}

// Both entries of a live slot are on the same prefix. A pinned entry is the source of an admission to come in this round.
template<class Pool>
int store_index(const Pool& pool, int slot, int B, const Tokens* pins = nullptr) {
    int a = 2 * slot, b = a + 1;
    for (int i : {a, b}) if (pool[i].used && pool[i].B == B) return i;
    if (!pool[a].used || !pool[b].used) return !pool[a].used ? a : b;
    if (pins && !(*pins)[a] != !(*pins)[b]) return (*pins)[a] ? b : a;
    return pool[a].B < pool[b].B ? a : b;
}

struct Pick {
    int slot = -1, source = -1, B = 0;
    bool local() const { return slot >= 0 && slot == source; }
};
struct Plan {
    std::vector<Pick> picks;
    Tokens drop, order;
    int faults = 0, spare = -1;
};

template<class Pool>
Plan plan(const Pool& pool, const ClockList& clocks, const Tokens& free,
          const std::vector<Tokens>& prompts, int low, int fault = 0, int rank = 0, int legacy = 0) {
    Plan r;
    int n = int(clocks.size());
    Tokens open(n), source(n);
    for (int s : free) open[s] = 1;
    bool small = n - free.size() + prompts.size() <= size_t(low);
    for (int s = low; s < n; ++s) if (!open[s]) small = false;
    // The longest state is served first: a fork at the fallback copies it, the main conversation stays in place.
    Tokens turn(prompts.size()), size(prompts.size());
    for (size_t j = 0; j < prompts.size(); ++j) {
        turn[j] = int(j);
        int i = lookup(pool, prompts[j], fault);
        size[j] = i < 0 ? 0 : pool[i].B;
    }
    std::stable_sort(turn.begin(), turn.end(), [&](int a, int b) { return size[a] > size[b]; });
    r.picks.resize(prompts.size());
    for (int j : turn) if (size[j]) {
        Pick& a = r.picks[j];
        int i = lookup(pool, prompts[j], fault, &open);
        a.B = pool[i].B;
        a.source = i / 2;
        source[a.source] = 1;
        if (open[a.source]) open[a.slot = a.source] = 0;
    }
    auto clock = [&](int s) { return pool[2*s].used || pool[2*s+1].used ? clocks[s] : 0; };  // nothing to lose in an empty slot
    auto oldest = [&](bool empty_low) {
        int best = -1;
        for (int s = 0; s < n; ++s) if (open[s]) {
            if (empty_low && (s >= low || pool[2*s].used || pool[2*s+1].used)) continue;
            if (best < 0 || source[s] < source[best] ||
                (source[s] == source[best] && clock(s) < clock(best))) best = s;
        }
        return best;
    };
    for (auto& a : r.picks) if (a.slot < 0) {
        a.slot = oldest(false);
        if (a.slot < 0) return {};
        open[a.slot] = 0;
    }
    if (small) for (auto& a : r.picks) if (a.slot >= low) {
        int s = oldest(true);
        if (s >= 0) { open[a.slot] = 1; open[a.slot = s] = 0; }
    }
    if (fault == 5 && rank == 1 && free.size() > 1 && !r.picks.empty()) {
        auto& a = r.picks.front();
        if (r.picks.size() > 1) std::swap(a.slot, r.picks[1].slot);
        else { int s = oldest(false); open[a.slot] = 1; open[a.slot = s] = 0; }
        ++r.faults;
    }
    for (auto a : r.picks) for (int i : {2*a.slot, 2*a.slot+1}) {
        if (!pool[i].used || (a.local() && pool[i].B <= a.B)) continue;
        if (fault == (a.local() ? 6 : 1)) ++r.faults;
        else r.drop.push_back(i);
    }
    if (legacy && (legacy >= 2 || std::any_of(r.picks.begin(), r.picks.end(), [](Pick a) { return a.B; }))) {
        int s = oldest(false);
        if (s >= 0 && !source[s]) {
            r.spare = s;
            for (int i : {2*s, 2*s+1}) if (pool[i].used) r.drop.push_back(i);
        }
    }
    for (int s : free) if (open[s]) r.order.push_back(s);
    for (auto i = r.picks.rbegin(); i != r.picks.rend(); ++i) r.order.push_back(i->slot);
    return r;
}

template<class Pool>
uint64_t digest(const Pool& pool, const std::vector<Tag>& tags, const ClockList& clocks, const Tokens& free, long tick) {
    uint64_t h = mix(tick, free.size());
    for (int s : free) h = mix(h, s);
    for (long c : clocks) h = mix(h, c);
    for (int i = 0; i < int(pool.size()); ++i) {
        const auto& e = pool[i];
        h = mix(mix(mix(mix(h, i / 2), e.B), e.used), tags[i].sum);  // hashed once, when stored: this runs at every step
    }
    return h;
}
inline uint64_t agreement(uint64_t h, const Plan& r) {
    h = mix(mix(h, r.spare), r.picks.size());
    for (auto a : r.picks) h = mix(mix(mix(mix(h, a.slot), a.B), a.source), a.local());
    h = mix(h, r.drop.size());
    for (int i : r.drop) h = mix(h, i);
    for (int s : r.order) h = mix(h, s);
    return h;
}
inline void release(Tokens& free, int slot) { free.insert(free.begin(), slot); }

#ifdef QE_KEEP_ENGINE
static const bool check = g_slot_keep && getenv("QE_KEEP_CHECK") && atoi(getenv("QE_KEEP_CHECK")) == 1;
static const int option = g_slot_keep && getenv("QE_KEEP_FAULT") ? atoi(getenv("QE_KEEP_FAULT")) : 0;
static const int fault = option % 100;
static ClockList clocks;
static std::vector<Tag> tags;
static std::set<std::pair<int, uint64_t>> lost;
static long resumed, checked, copied, recomputed, applied, half_checked;  // half_checked: compared though nothing was resumed, a new question left half read (QE_SERIES_SPLIT)
static int longest, spare, skipped, missed;
static Tokens origin, pins;

static void report() {
    fprintf(stderr, "rank %d SLOT_KEEP resumed=%ld checked=%ld copied=%ld in_place=%ld "
            "recomputed_after_eviction=%ld longest=%d skipped=%d missed=%d fault=%d applied=%ld\n",
            g_rank, resumed, checked, copied, resumed - copied, recomputed, longest, skipped, missed, option, applied);
}
[[noreturn]] static void fatal(const char* why) {
    report();
    fprintf(stderr, "rank %d SLOT_KEEP FATAL %s\n", g_rank, why);
    fflush(stderr);
    _exit(1);
}
static void inject(int count = 1) {
    applied += count;
    fprintf(stderr, "rank %d QE_KEEP_FAULT=%d applied=%ld\n", g_rank, option, applied);
}
static void validate() {
    const char* why = !g_sat_mtp ? "needs QE_SAT_MTP" :
        g_qdraft ? "needs QE_SAMPLED_DRAFTS=0" :
        g_pc_n != 0 ? "needs QE_PROMPT_CACHE=0" :
        !g_xc_on ? "needs QE_PREFIX_CACHE=1" :
        !xc_n ? "needs positive QE_PREFIX_ENTRIES" :
        preempt() ? "incompatible with QE_PREEMPT_PREFILL" :
        NSLOT <= 1 ? "needs at least two slots" :
        !g_pf ? "needs prompt scratch" :
        prefill_chunk() % 1024 || g_pf->T % 1024 ? "chunk must be a multiple of 1024" :
        option && (!check || option < 1 || option > 108 || fault < 1 || (option > 10 && option < 101)) ?
            "QE_KEEP_FAULT needs QE_KEEP_CHECK=1 and 1..10 or 101..108" : nullptr;
    if (why) fatal(why);
}
static void clear() {
    for (auto& e : g_xc) { e.used = e.B = 0; e.prompt.clear(); }
    tags.assign(g_xc.size(), Tag{});
    clocks.assign(NSLOT, 0);
    origin.assign(NSLOT, -1);
    pins.assign(2 * NSLOT, 0);
    lost.clear();
    g_pc_clock = 0;
    g_xs_valid = false;
    g_xs_prompt.clear();
    g_xs_B = 0;
}

static void allocate(State& state) {
    size_t bytes = 0;
    auto states = [&](PromptBufs& b) {
        auto alloc = [&](auto*& p, size_t n) {
            CK(cudaMalloc(&p, n * sizeof(*p)));
            bytes += n * sizeof(*p);
        };
        for (int l = 0; l < NL; ++l) if (state.gdn[l]) {
            alloc(b.gdn[l], size_t(VH()) * 128 * 128);
            alloc(b.gconv[l], size_t(3) * GCH());
        }
        alloc(b.ple, size_t(9) * HH);
    };
    states(g_xs);
    bytes = 0;
    g_xc.resize(2 * NSLOT);
    for (int i = 0; i < 2 * NSLOT; ++i) {
        auto& b = g_xc[i].b;
        b = slot_bufs(state, i / 2);
        states(b);
    }
    fprintf(stderr, "rank %d SLOT_KEEP stores=%zu bytes=%zu (%.3f GB)\n", g_rank, g_xc.size(), bytes, bytes / 1e9);
}

static void drop(int i) {
    auto& e = g_xc[i];
    if (lost.size() >= 65536) lost.clear();  // a counter only
    if (e.used) lost.emplace(e.B, hash(e.prompt));
    e.used = e.B = 0;
    e.prompt.clear();
    tags[i] = {};
}
static uint64_t schedule(const Tokens& free) {
    return digest(g_xc, tags, clocks, free, g_pc_clock);
}
static void prepare(const std::vector<std::string>& lines, Tokens& free, cudaStream_t st) {
    if (lines.empty()) return;
    std::vector<Tokens> prompts;
    for (const auto& line : lines) {
        Seq q;
        std::string err;
        if (!parse_gen(line, q, err)) fatal("invalid admission");
        prompts.push_back(std::move(q.prompt));
    }
    auto r = plan(g_xc, clocks, free, prompts, NSPEC, fault, g_rank, check ? 0 : g_xc_check);
    if (r.picks.size() != lines.size()) fatal("no slot");
    if (r.faults) inject(r.faults);
    if (g_world > 1) {
        static uint64_t* device = nullptr;
        if (!device) CK(cudaMalloc(&device, 8 * g_world));
        uint64_t h = agreement(schedule(free), r);
        for (const auto& p : prompts) h = mix(h, hash(p));
        std::vector<uint64_t> all(g_world);
        CK(cudaMemcpyAsync(device + g_rank, &h, 8, cudaMemcpyHostToDevice, st));
        NC(ncclAllGather(device + g_rank, device, 1, ncclUint64, g_comm, st));
        CK(cudaMemcpyAsync(all.data(), device, 8 * g_world, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (auto x : all) if (x != h) fatal("round plan mismatch");
    }
    for (int i : r.drop) drop(i);
    std::fill(pins.begin(), pins.end(), 0);
    for (auto a : r.picks) {
        origin[a.slot] = -1;
        if (a.B && !a.local()) for (int i : {2*a.source, 2*a.source+1}) if (g_xc[i].used && g_xc[i].B == a.B) ++pins[i];
    }
    spare = r.spare;
    free.swap(r.order);
}

static PEntry* find_entry(const Tokens& p, bool touch, int slot) {
    int i = lookup(g_xc, p, fault, nullptr, slot);
    if (i < 0) return nullptr;
    auto& e = g_xc[i];
    if (touch) {
        if ((fault == 3 || fault == 8) && !std::equal(e.prompt.begin(), e.prompt.end(), p.begin())) inject();
        e.used = clocks[i/2] = ++g_pc_clock;
    }
    return &e;
}

// Exchange the state and its tag. Cache pointers stay with the slot.
static void exchange(int i, int j) {
    auto& a = g_xc[i].b;
    auto& b = g_xc[j].b;
    std::swap(a.gdn, b.gdn);
    std::swap(a.gconv, b.gconv);
    std::swap(a.ple, b.ple);
    std::swap(tags[i], tags[j]);
    inject();
}
static void verify(int i, const Tokens& tokens) {
    const auto& e = g_xc[i];
    if (option < 100 && !valid(tags[i], i/2, e.B, e.prompt, tokens)) fatal("store provenance");
}
static void restore(State& state, int slot, const PEntry& e, const Tokens& p, cudaStream_t st) {
    int i = int(&e - g_xc.data()), src = i/2;
    if (src != slot && pins[i]) --pins[i];
    if (fault == 2) for (int j = 0; j < int(g_xc.size()); ++j)
        if (j/2 != src && g_xc[j].used && g_xc[j].prompt != e.prompt) { exchange(i, j); break; }
    if (fault == 4 && g_xc[i^1].used && g_xc[i^1].B < e.B) exchange(i, i^1);
    verify(i, state.tokens[src]);
    origin[slot] = src;
    clocks[slot] = e.used;
    reset_slot(state, slot);
    copy_prompt<true>(slot_bufs(state, slot), e.b, e.B, st);
    state.tokens[slot].assign(p.begin(), p.begin() + e.B);
}

// Only a staged boundary or a verified store can reach this function.
static void publish(State& state, int slot, const Tokens& p, int B, const PromptBufs& b, long tick, cudaStream_t st) {
    if (B <= 0 || B >= int(p.size()) || B % 1024) fatal("invalid boundary");
    Tokens head(p.begin(), p.begin() + B + 1);
    if (option < 100 && !staged(B, head, state.tokens[slot], int(p.size()))) fatal("prompt provenance");
    int i = store_index(g_xc, slot, B, &pins);
    auto& e = g_xc[i];
    if ((fault == 1 || fault == 6) && e.used && e.B == B && e.prompt != head) return;
    if (e.used && e.B == B && e.prompt == head) {
        verify(i, state.tokens[slot]);
        e.used = tick;
        return;
    }
    drop(i);
    copy_boundary(e.b, b, st);
    tags[i] = {slot, B, int(p.size()), hash(head)};
    e.prompt.swap(head);
    e.B = B;
    e.used = tick;
    lost.erase({B, tags[i].sum});
}

static void fallback(State& state, int slot, const Tokens& p, int B, cudaStream_t st) {
    if (origin[slot] != slot)
        publish(state, slot, p, B, slot_bufs(state, slot), clocks[slot], st);
}
static void pc_store(State& state, int slot, const Tokens& p, cudaStream_t st) {
    clocks[slot] = ++g_pc_clock;
    if (g_xs_valid) {
        if (g_xs_B != (int(p.size()) - 1) / 1024 * 1024 || g_xs_prompt.size() != size_t(g_xs_B + 1) ||
            !std::equal(g_xs_prompt.begin(), g_xs_prompt.end(), p.begin())) fatal("staging mismatch");
        publish(state, slot, p, g_xs_B, g_xs, clocks[slot], st);
    }
    g_xs_valid = false;
}
static void clone(State& state, int src, int dst, const Tokens& p, cudaStream_t st) {
    origin[dst] = src;
    clocks[dst] = clocks[src] = ++g_pc_clock;
    for (int i : {2*src, 2*src+1}) if (g_xc[i].used) {
        const auto& e = g_xc[i];
        verify(i, state.tokens[src]);
        publish(state, dst, p, e.B, e.b, clocks[dst], st);
    }
}

static void beyond(State& state, const Seq& q) {
    int B = (int(q.prompt.size()) / 1024 + 1) * 1024;
    const auto& p = state.tokens[q.slot];
    if (int(p.size()) <= B) return;
    for (int i : {2*q.slot, 2*q.slot+1}) if (g_xc[i].used) {
        auto& e = g_xc[i];
        e.prompt.assign(p.begin(), p.begin() + B + 1);
        e.B = B;
        inject();
        verify(i, p);
        return;
    }
}

// Faults of a clone: one bit of a recurrent state of the model (9), one bit of the last row of the draft layer (10).
static void spoil(State& state, const Seq& q, cudaStream_t st) {
    const auto b = slot_bufs(state, q.slot);
    int l = 0;
    while (!b.gdn[l]) ++l;
    void* p = fault == 9 ? (void*)b.gdn[l] : b.kv[NL] + (q.prompt.size() - 1) * NKV() * 512;
    unsigned short w;
    CK(cudaMemcpyAsync(&w, p, 2, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    w ^= 1;
    CK(cudaMemcpyAsync(p, &w, 2, cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
    inject();
}
static std::string part(const State& state, const Scratch& s, int slot, const void* p) {
    auto of = [&](const PromptBufs& b, const char* who) -> std::string {
        if (p == b.ple) return std::string(who) + " PLE history";
        for (int l = 0; l <= NL; ++l) {
            const char* what = !p ? nullptr : p == b.kv[l] ? "keys and values" : p == b.kraw[l] ? "indexer rows" : p == b.kc[l] ? "indexer blocks" :
                l < NL && p == b.gdn[l] ? "recurrent state" : l < NL && p == b.gconv[l] ? "convolution state" : nullptr;
            if (what) return std::string(who) + (l < NL ? " layer " + std::to_string(l) : std::string(" draft layer")) + " " + what;
        }
        return "";
    };
    auto name = of(slot_bufs(const_cast<State&>(state), slot), "slot");
    if (name.empty()) name = of(g_xs, "boundary");
    return !name.empty() ? name : p == g_tlog ? "last logits" : s.sat_prompt && p == s.sat_prompt + size_t(slot)*HH ? "input of the first draft" : "last hidden row";
}

// Keep the rows of later members outside the comparison.
static void replay(const Model& m, State& state, Scratch& s, const Seq& q, int K, bool cloned, cudaStream_t st) {
    const int slot = q.slot, L = int(q.prompt.size()), T = g_tlog_T, row = g_tlog_row;
    const bool xs = g_xs_valid;
    auto* pack = g_pack;
    const int skip = g_skip_mid;
    gdn_settle(state, slot, st);
    PassRanges ranges;
    pass_state(ranges, slot_bufs(state, slot), L);
    if (xs) pass_state(ranges, g_xs, 0);
    ranges.emplace_back(g_tlog, size_t(VL()) * 4);
    ranges.emplace_back(g_hbuf + size_t(T-1)*HH, size_t(HH)*2);
    if (s.sat_prompt) ranges.emplace_back(s.sat_prompt + size_t(slot)*HH, size_t(HH)*2);
    const size_t compare = ranges.size();
    if (pack && pack->i + 1 < pack->parts.size() && pack->parts[pack->i+1].slot >= 0) {
        size_t bytes = size_t(std::max(g_pf->T, g_pack_cap)) * HH * 2;
        ranges.emplace_back(g_pf->S, bytes);
        ranges.emplace_back(g_pf->xn, bytes);
        ranges.emplace_back(g_hbuf, g_hbuf_rows * HH * 2);
    }
    size_t bytes = 0, off = 0;
    for (auto r : ranges) bytes += r.second;
    static unsigned char* saved = nullptr;
    static size_t capacity = 0;
    if (bytes > capacity) {
        if (saved) CK(cudaFree(saved));
        CK(cudaMalloc(&saved, bytes));
        capacity = bytes;
    }
    for (auto r : ranges) {
        CK(cudaMemcpyAsync(saved + off, r.first, r.second, cudaMemcpyDeviceToDevice, st));
        off += r.second;
    }
    auto valid_host = [&] {
        return state.cur == slot && state.tokens[slot] == q.prompt && g_tlog_T == T && g_tlog_row == row &&
               (!xs || (g_xs_valid && g_xs_B == (L-1)/1024*1024 &&
                 g_xs_prompt.size() == size_t(g_xs_B+1) && std::equal(g_xs_prompt.begin(), g_xs_prompt.end(), q.prompt.begin())));
    };
    bool ok = valid_host(); mtp_half::Keep_blocks blocks;
    // one count per part, then: the host; for a clone, the words other than in the whole read: in the last row of the draft layer, and elsewhere per part
    static unsigned long long* words = nullptr;
    static size_t parts = 0;
    if (2*compare + 2 > parts) {
        if (words) CK(cudaFree(words));
        parts = 2*compare + 2;
        CK(cudaMalloc(&words, parts * 8));
    }
    CK(cudaMemsetAsync(words, 0, parts * 8, st));
    CK(cudaStreamSynchronize(st));
    g_pack = nullptr;
    g_skip_mid = 0;
    Tokens d;
    std::vector<QD> qd;
    int x = prefill_prompt(m, state, s, q.prompt, K, q.sp, d, st, &qd);
    ok = ok && x == q.x;  // before a clone of the reference: a wrong draw of clone_from would be in both clones
    // A clone computes the last row of the draft layer alone. A chunk of more than QE_GEMM_ROWS rows takes other matrix products
    // for it, and other roundings. So only that row (and its indexer block, if it ends one) may differ from the whole read, unless that read computed it alone too;
    // then the reference is cloned too, from its own outputs, and every word is compared.
    if (cloned) {
        gdn_settle(state, slot, st);
        const auto b = slot_bufs(state, slot);
        off = 0;
        for (size_t i = 0; i < compare; ++i) {
            const auto r = ranges[i];
            const size_t tail = g_tlog_T == 1 ? 0 : r.first == b.kv[NL] ? size_t(NKV()) * 512 * 2 : r.first == b.kraw[NL] || (r.first == b.kc[NL] && L % IDX_R == 0) ? size_t(IDX_D) * 2 : 0;
            if (r.second > tail) xc_cmp(saved + off, r.first, r.second - tail, st, words + compare + 2 + i);
            if (tail) xc_cmp(saved + off + r.second - tail, (const char*)r.first + r.second - tail, tail, st, words + compare + 1);
            off += r.second;
        }
        x = clone_from(m, state, s, q.prompt, K, q.sp, d, g_tlog, g_tlog_row, g_hbuf + size_t(g_tlog_T-1)*HH, st, &qd);
    }
    g_skip_mid = skip;
    g_pack = pack;
    gdn_settle(state, slot, st);
    ok = ok && valid_host() && x == q.x && d == q.d;
    std::vector<unsigned long long> bad(2*compare + 2);
    bad[compare] = !ok;
    CK(cudaMemcpyAsync(words + compare, &bad[compare], 8, cudaMemcpyHostToDevice, st));
    off = 0;
    for (size_t i = 0; i < ranges.size(); ++i) {
        auto r = ranges[i];
        if (i < compare) xc_cmp(saved + off, r.first, r.second, st, words + i);
        CK(cudaMemcpyAsync(const_cast<void*>(r.first), saved + off, r.second, cudaMemcpyDeviceToDevice, st));
        off += r.second;
    }
    if (g_world > 1) NC(ncclAllReduce(words, words, bad.size(), ncclUint64, ncclSum, g_comm, st));
    CK(cudaMemcpyAsync(bad.data(), words, bad.size() * 8, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    g_xs_valid = xs;
    unsigned long long all = 0, elsewhere = 0;
    for (size_t i = 0; i <= compare; ++i) all += bad[i];
    for (size_t i = 0; i < compare; ++i) elsewhere += bad[compare+2+i];
    if (cloned) fprintf(stderr, "rank %d SLOT_KEEP clone slot=%d prompt=%d words other than in a whole read: last_draft_row=%llu elsewhere=%llu\n", g_rank, slot, L, bad[compare+1], elsewhere);
    if (all || elsewhere) {
        fprintf(stderr, "rank %d slot=%d prompt=%d cached=%d cloned=%d words_or_host=%llu host=%llu\n", g_rank, slot, L, q.cached, cloned, all, bad[compare]);
        for (size_t i = 0, said = 0; i < compare; ++i) if (bad[i] && ++said <= 12)
            fprintf(stderr, "rank %d   %s: %llu words\n", g_rank, part(state, s, slot, ranges[i].first).c_str(), bad[i]);
        for (size_t i = 0, said = 0; i < compare; ++i) if (bad[compare+2+i] && ++said <= 12)
            fprintf(stderr, "rank %d   whole read: %s: %llu words\n", g_rank, part(state, s, slot, ranges[i].first).c_str(), bad[compare+2+i]);
        fatal("replay mismatch");
    }
}
static void complete(const Model& m, State& state, Scratch& s, const Seq& q, int K, bool cloned, cudaStream_t st) {
    if (!cloned && g_xs_valid != ((int(q.prompt.size())-1)/1024*1024 > q.cached)) {
        if (check) fatal("missing boundary");
        ++missed;  // the conversation keeps its earlier state
    }
    uint64_t h = 1;
    for (int i = 0; !lost.empty() && i < int(q.prompt.size()); ++i) {
        h = mix(h, q.prompt[i]);
        if (i > q.cached && i % 1024 == 0 && lost.count({i, h})) { ++recomputed; break; }
    }
    if (g_xc_check && !check && !cloned && spare < 0 && (q.cached ||
        (g_xc_check >= 2 && (int(q.prompt.size()) > g_pf->T || (g_pf_join && q.prompt.size() > 1024))))) ++skipped;
    if (q.cached) {
        ++resumed;
        copied += origin[q.slot] != q.slot;
        int B = cloned ? (int(q.prompt.size())-1)/1024*1024 : q.cached;
        longest = std::max(longest, B);
        if (check) {
            if (cloned && (fault == 9 || fault == 10)) spoil(state, q, st);
            replay(m, state, s, q, K, cloned, st);
            ++checked;
        }
        else if (g_xc_check && !cloned && spare >= 0) ++checked;
        if (check || resumed % 32 == 0) report();  // the log of rank 0 may be read before its end
    } else if (check && q.pf.pos) {  // QE_SERIES_SPLIT: a new question that was left half read
        replay(m, state, s, q, K, cloned, st);
        ++checked; ++half_checked; report();
    }
}
#endif
} // namespace slot_keep

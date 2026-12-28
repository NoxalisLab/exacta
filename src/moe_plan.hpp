// QE_MOE_PLAN: number of expert groups per launch and launch order of the routed experts, chosen by row count.
// Host side: options, plans, block order. No CUDA here: tests/moe_plan_test.cpp and tests/host_select.sh compile this file.
//
// Production (QE_MOE_ILV=1, QE_MOE_GRID=16) launches 16 groups: block x computes slice x/16 of experts x%16, x%16+16, ...
// A plan "groups/tier" launches `groups` groups. The `tier` heaviest groups go first, their blocks interleaved slice by
// slice, then the next `tier` groups. tier = groups is the plain interleaved order.
// The order needs no count of the step: place_whole (whole.cuh, compact placement) sorts the experts of a rank by descending
// pair count, so group 0 is the heaviest, then group 1, and so on. The table is computed once, a captured graph keeps it.
// It is only a schedule: were the counts not sorted, the launch would be slower and every bit the same.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace moeplan {
constexpr int MAX_GROUPS = 128;  // experts one rank can hold in a step: half of the 256 routed experts (from the model)
constexpr int MAX_ROWS = 1 << 30;
struct Form { int groups, tier; };
constexpr bool operator==(Form a, Form b) { return a.groups == b.groups && a.tier == b.tier; }
struct Entry { int rows; Form up, down; };  // from `rows` rows of the step on, until the next entry

// First row count of the built-in plans. Measured on Qwen4: 64, 128 and 192 rows only. 56 also takes the 58 to 63 rows of
// a step of 29 to 31 streams with one draft each. Below, nothing was measured: production order.
constexpr int FIRST_ROWS = 56;
// Between the last width where 64/16 won as a whole (128) and the one where 16/16 won (192). Measured on Qwen4; 160 itself was not.
constexpr int SWITCH_ROWS = 160;
// QE_MOE_PLAN=1: the arms that won bench/lot moe_bench --grid as a whole layer (g64_tier16, g16_table).
inline const std::vector<Entry> WHOLE_LAYER = {{FIRST_ROWS, {64, 16}, {64, 16}}, {SWITCH_ROWS, {16, 16}, {16, 16}}};
// QE_MOE_PLAN=2: the best arm of each launch in the same run. Never measured together before moe_bench --plan.
inline const std::vector<Entry> PER_LAUNCH = {{FIRST_ROWS, {64, 16}, {16, 16}}};

// Block x of a launch computes task[x] = slice*groups + group.
inline std::vector<int> tasks(int slices, Form f) {
    std::vector<int> t;
    t.reserve(size_t(slices) * f.groups);
    for (int first = 0; first < f.groups; first += f.tier)
        for (int s = 0; s < slices; ++s)
            for (int g = first; g < f.groups && g < first + f.tier; ++g) t.push_back(s * f.groups + g);
    return t;
}
// Every (slice, group) exactly once: every output word has one writer, whatever the order.
inline bool one_block_per_task(const std::vector<int>& t, int slices, Form f) {
    std::vector<char> seen(size_t(slices) * f.groups);
    if (t.size() != seen.size()) return false;
    for (int v : t) { if (v < 0 || size_t(v) >= seen.size() || seen[v]) return false; seen[v] = 1; }
    return true;
}
inline bool valid(Form f) { return f.groups >= 1 && f.groups <= MAX_GROUPS && f.tier >= 1 && f.tier <= f.groups; }
// "ROWS:UPGROUPS/UPTIER,DOWNGROUPS/DOWNTIER;..." with growing ROWS above 16. Empty result: malformed.
inline std::vector<Entry> parse(const char* text) {
    std::vector<Entry> v;
    for (const char* p = text; p && *p;) {
        Entry e{}; int n = 0;
        if (sscanf(p, "%d:%d/%d,%d/%d%n", &e.rows, &e.up.groups, &e.up.tier, &e.down.groups, &e.down.tier, &n) != 5 || !n) return {};
        if (e.rows < 17 || (!v.empty() && e.rows <= v.back().rows) || !valid(e.up) || !valid(e.down)) return {};
        v.push_back(e); p += n;
        if (*p == ';') { if (!*++p) return {}; } else if (*p) return {};
    }
    return v;
}
inline const Entry* pick(const std::vector<Entry>& v, int rows) {
    const Entry* e = nullptr;
    for (auto& x : v) if (rows >= x.rows) e = &x;
    return e;
}
// Row counts of a decode step that take the compact path, the one a plan changes: up to max, outside the gaps LO..HI.
struct Reach { int max; int gap[2][2]; };
// Why a plan could not run at some of its row counts, or null. Rows above max are left out if the plan starts below them:
// they keep the production path, which moe_plan_report() says once, or refuses under the check.
inline const char* unreachable(const std::vector<Entry>& v, const Reach& r) {
    if (v.empty()) return nullptr;
    if (r.max < v[0].rows) return "the compact path ends below the first row count of the plan (QE_WHOLE_MAX, QE_WIDE_ROWS, QE_SAT_MTP, QE_PARITY_ROWS)";
    for (auto& g : r.gap) if (g[0] <= g[1] && g[1] >= v[0].rows && g[0] <= r.max) return "QE_WHOLE_GAP or QE_FUSE_GAP covers row counts of the plan";
    return nullptr;
}
// Test only (QE_MOE_PLAN_FAULT): the block that owns slice 5 of the heaviest group computes the task of its neighbour instead.
inline void lose_task(std::vector<int>& t, Form f) {
    for (size_t x = 0; x < t.size(); ++x) if (t[x] == 5 * f.groups) { t[x] = t[x ? x - 1 : 1]; return; }
}
inline int option(const char* key, int hi) {
    const char* v = getenv(key);
    if (!v) return 0;
    if (*v >= '0' && *v <= '0' + hi && !v[1]) return *v - '0';
    fprintf(stderr, "%s must be 0..%d\n", key, hi);
    exit(2);
}
}  // namespace moeplan

// 0 (default): production. 1, 2: the built-in plans above. 3: QE_MOE_PLAN_TABLE, in the format of parse().
constexpr int PLAN_GRAPHS = 4;  // values of QE_MOE_PLAN, for the graph keys (router_split.cuh)
static int g_moe_plan = moeplan::option("QE_MOE_PLAN", PLAN_GRAPHS - 1);
// 1: every planned launch is preceded by the serial production launch, whose outputs are the reference (moe_plan.cuh).
static int g_moe_plan_check = moeplan::option("QE_MOE_PLAN_CHECK", 1);
static int g_moe_plan_fault = moeplan::option("QE_MOE_PLAN_FAULT", 2);  // with the check only. 1: up, 2: down
static std::vector<moeplan::Entry> g_moe_plan_table[PLAN_GRAPHS];  // by value of QE_MOE_PLAN, filled at start; empty: not available
static bool moe_plan_ready(int value) { return !value || !g_moe_plan_table[value].empty(); }

// The plan of a decode step (or draft pass) of T MoE rows. Null: production launches.
static const moeplan::Entry* moe_plan_entry(int T) { return g_moe_plan ? moeplan::pick(g_moe_plan_table[g_moe_plan], T) : nullptr; }
static int graph_plan(int T) { return moe_plan_entry(T) ? g_moe_plan : 0; }  // part of both graph keys

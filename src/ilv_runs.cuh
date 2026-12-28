#pragma once
#include <cstdio>

// Launches of the SIMT MoE projections that really ran on this rank, by [up, down][serial, interleaved].
// A launch issued while a graph is being captured is attached to its segment and counted at each replay.
struct IlvRuns { unsigned long long n[2][2] = {}; };
static IlvRuns g_ilv_run, g_ilv_captured;
static bool g_ilv_capturing = false;
static void ilv_launched(bool up, bool interleaved) {
    ++(g_ilv_capturing ? g_ilv_captured : g_ilv_run).n[!up][interleaved];
}
static void ilv_replayed(const IlvRuns& r) {
    for (int i = 0; i < 4; ++i) g_ilv_run.n[i/2][i%2] += r.n[i/2][i%2];
}
// QE_ROW_PAD (rowpad.cuh): padded launches that really ran [dense, HC, shared down], their live and dead rows, and the
// words a check has to compare, and
// the comparisons of HC rows shared between the ranks (k_wide_equal, which traps on a difference). Same accounting: attached to the segment at capture, added at each replay.
struct PadRuns { unsigned long long n[3] = {}, rows = 0, dead = 0, words = 0, splits = 0; };
static PadRuns g_pad_run, g_pad_captured;
static void pad_replayed(const PadRuns& r) {
    for (int i = 0; i < 3; ++i) g_pad_run.n[i] += r.n[i];
    g_pad_run.rows += r.rows; g_pad_run.dead += r.dead; g_pad_run.words += r.words; g_pad_run.splits += r.splits;
}
// The engine is stopped by a signal, so print as the counts grow (first execution, then each doubling).
static void ilv_runs_report(int rank) {
    static unsigned long long next = 1;
    const auto& n = g_ilv_run.n;
    const unsigned long long all = n[0][0] + n[0][1] + n[1][0] + n[1][1];
    if (all < next) return;
    while (next <= all) next *= 2;
    fprintf(stderr, "rank %d MOE_RUNS up serial=%llu ilv=%llu down serial=%llu ilv=%llu\n", rank, n[0][0], n[0][1], n[1][0], n[1][1]);
}

// Recurrences of QE_GDN_DEFER (gdn_defer.cuh), counted the same way: deferred launches, launches compared with the kernel of
// the option off, and the output words of these comparisons.
struct GdnRuns { unsigned long long deferred = 0, compared = 0, words = 0; };
static GdnRuns g_gdn_run, g_gdn_captured;
static void gdn_replayed(const GdnRuns& r) { g_gdn_run.deferred += r.deferred; g_gdn_run.compared += r.compared; g_gdn_run.words += r.words; }

// HC mixers of target decode steps with QE_HC_PARTS=1 (hcparts.cuh): by number of parts (0: today's kernels), cut mixers, their live
// and dead rows, words a check has to compare. Counted the same way.
struct HcPartsRuns { unsigned long long n[5] = {}, cut = 0, rows = 0, dead = 0, words = 0; };
static HcPartsRuns g_hcp_run, g_hcp_captured;
static void hc_parts_replayed(const HcPartsRuns& r) {
    for (int i = 0; i < 5; ++i) g_hcp_run.n[i] += r.n[i];
    g_hcp_run.cut += r.cut; g_hcp_run.rows += r.rows; g_hcp_run.dead += r.dead; g_hcp_run.words += r.words;
}

// Router launches above 16 rows (router_split.cuh), counted the same way.
struct RouterRuns { unsigned long long fused = 0, split = 0, rows = 0, checked = 0; };
static RouterRuns g_router_run, g_router_captured;
static void router_replayed(const RouterRuns& r) {
    g_router_run.fused += r.fused; g_router_run.split += r.split; g_router_run.rows += r.rows; g_router_run.checked += r.checked;
}
static void router_launched(bool split, int T, bool check = false) {
    RouterRuns& r = g_ilv_capturing ? g_router_captured : g_router_run;
    if (!split) { r.fused++; return; }
    r.split++; r.rows += T; if (check) r.checked += T;
}

// Planned MoE launches (moe_plan.cuh), by [up, down][form of the plan], counted the same way. rows: rows of the up launches.
constexpr int PLAN_FORMS = 8;
struct PlanRuns { unsigned long long n[2][PLAN_FORMS] = {}, rows = 0, checked = 0; };
static PlanRuns g_plan_run, g_plan_captured;
static void plan_replayed(const PlanRuns& r) {
    for (int i = 0; i < 2*PLAN_FORMS; ++i) g_plan_run.n[i/PLAN_FORMS][i%PLAN_FORMS] += r.n[i/PLAN_FORMS][i%PLAN_FORMS];
    g_plan_run.rows += r.rows; g_plan_run.checked += r.checked;
}
static void plan_launched(bool up, int form, int T, bool check) {
    PlanRuns& r = g_ilv_capturing ? g_plan_captured : g_plan_run;
    r.n[!up][form]++; if (up) r.rows += T; if (check) r.checked++;
}

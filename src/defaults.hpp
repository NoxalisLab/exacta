// The settings of 0.2.0, and one of 0.2.2, put in the environment of `exacta serve` before anything reads it, each one only where the variable is not there: a
// variable that is there wins, even empty. QE_DEFAULTS=0: none of them, the engine as it was. The value of before of each one is in the README.
// Only where they were measured: Qwen4-35B-A3B (an engine compiled for another model keeps its own starting prices, nothing here touches
// it), two machines, two sequences and more, prompts read in v14 (QE_V15 unset or 0).
// Each option keeps its conditions. Where a value that was asked for is refused at start, the same value from here is given up and said (given_up).
// The values of 0.2.0 change no word of an answer, only the time (docs/METHODES.md 10.128, 10.131, 10.138, 10.139, 10.141). The one of 0.2.2, QE_PASS_SHORT,
// changes the answers to prompts of 1 to 64 tokens (10.140); QE_PASS_SHORT=0 alone gives back the words of before, and so does QE_DEFAULTS=0.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace defaults {
struct Value { const char *name, *value; bool taken = false; };
static Value table[] = {
    // the levers of dcVt
    {"QE_LAZY_WIDE", "1"}, {"QE_ROUTER_SPLIT", "1"}, {"QE_MTP_HEAD1", "1"}, {"QE_PF_STRIPES", "1"}, {"QE_PLE_TILES", "1"}, {"QE_PLE_HALF", "1"},
    {"QE_MTP_HALF", "1"}, {"QE_PF_SEGS", "1"}, {"QE_PF_TOPK2", "1"}, {"QE_PACK_SHORT_ROWS", "512"}, {"QE_RX_SPLIT", "1"},
    // the starting prices of dcPx, measured with them, for the policy that learns (QE_ROW_POLICY=9)
    {"QE_ROW_COST", "16:82.5,32:94.7,48:250,64:119,96:142,112:160,128:166,144:201,192:230"},
    // the two functions of the network card (dcRa, dcRb). A machine that has one keeps one and says so (rails.cuh)
    {"QE_RDMA_RAILS", "2"}, {"QE_RDMA_RAILS_MIN", "64"},
    // a step of the answers after two passes of prompts, even inside a question (dcSp, N=2). It needs the common pass
    {"QE_COMMON_PASS", "1"}, {"QE_SERIES_MAX", "2"}, {"QE_SERIES_SPLIT", "1"}, {"QE_DECIDE_END", "2"},
    // the settings that every measurement of the four groups above had, on both sides (the "v14" of the bench)
    {"QE_PASS_JOIN_SHORT", "1"}, {"QE_PASS_POUR", "1"}, {"QE_PREFIX_REPL", "1"}, {"QE_BURST_MS", "50"}, {"QE_SEL_FILTER", "1"}, {"QE_ROW_PAD", "32"},
    {"QE_GDN_DEFER", "4"}, {"QE_HC_PARTS", "1"}, {"QE_MOE_PLAN", "2"}, {"QE_PF_HC_TAIL", "2"}, {"QE_PF_EPI", "1"}, {"QE_PF_REC_FILL", "1"},
    {"QE_PF_FOLD_ALL", "1"}, {"QE_PF_ATT_AHEAD", "1"}, {"QE_PF_ATT_PART", "2"}, {"QE_PF_HEAVY", "1"}, {"QE_PF_HEAVY_MIN", "1024"},
    // that wait ends 10 ms after the last request, so that a lone request does not wait 50 ms (dcBq)
    {"QE_BURST_QUIET_MS", "10"},
    // the memory of whole prompts sent again word for word: the prefix memory does the same work from the last block of 1,024 (dcJ2, dcP9), and 4 GB per machine come free
    {"QE_PROMPT_CACHE", "0"},
    // what goes with it: 32 states of 14,336 tokens, so that a long conversation goes on from its last one; one full recurrent state for each place pays for part of them (dcEt)
    {"QE_PREFIX_LEN", "14336"}, {"QE_SNAP_ONE", "1"},
    // 0.2.2: prompts of 1 to 64 tokens take the kernels of 65 to 128 and share a pass, up to 64 of them. It needs the common pass (dcPc; quality: dcPq)
    {"QE_PASS_SHORT", "64"},
};
constexpr bool measured_model = NL == 40 && VOCAB == 248320 && H == 2048;
static const char* off(const char* name) { const char* v = getenv(name); return v && *v && strcmp(v, "0") ? v : nullptr; }
static bool serves_two(int argc, char** argv) {
    const char *w = getenv("QE_WORLD"), *s = getenv("QE_SLOTS"), *d = getenv("QE_DEFAULTS");
    return measured_model && argc > 1 && !strcmp(argv[1], "serve") && w && atoi(w) == 2 && s && atoi(s) > 1 && !(d && !strcmp(d, "0")) && !off("QE_V15");
}
// Before the initializers of the options, which read the environment. The C library gives a constructor the arguments of main.
__attribute__((constructor(101))) static void set(int argc, char** argv, char**) {
    if (!serves_two(argc, argv)) return;
    // options that go together: one of them given by the site, and none of the group comes from here
    static const char* const series[] = {"QE_SERIES_MAX", "QE_SERIES_SPLIT", "QE_DECIDE_END", "QE_SERIES_STEP", "QE_SERIES_LIVE", "QE_SERIES_FAULT", "QE_JOIN_END", "QE_SRPT", "QE_PREEMPT_PREFILL"};
    bool own_series = false; for (const char* n : series) own_series |= getenv(n) != nullptr;
    const char* p = getenv("QE_ROW_POLICY"); const bool own_prices = (p && strcmp(p, "9")) || getenv("QE_ROW_SEED");
    for (Value& x : table) {
        if (getenv(x.name)) continue;
        if (own_series && (!strncmp(x.name, "QE_SERIES_", 10) || !strcmp(x.name, "QE_DECIDE_END"))) continue;
        if (own_prices && !strcmp(x.name, "QE_ROW_COST")) continue;
        x.taken = !setenv(x.name, x.value, 0);
    }
}
static bool took(const char* name) { for (const Value& x : table) if (x.taken && !strcmp(x.name, name)) return true; return false; }
// A refusal of `name`: true when its value is from here. The caller then puts it back to the value of before. Both ranks see the same.
static bool given_up(int rank, const char* name, const char* why) {
    if (!took(name)) return false;
    fprintf(stderr, "rank %d %s: the setting of 0.2.2 is not possible here, as before without it: %s\n", rank, name, why); return true;
}
static void say(int rank) {
    int n = 0; std::string own; for (const Value& x : table) if (x.taken) ++n; else if (getenv(x.name)) own += std::string(" ") + x.name;
    if (n) fprintf(stderr, "rank %d settings of 0.2.2: %d of %zu taken%s%s (QE_DEFAULTS=0: none)\n", rank, n, sizeof table / sizeof *table, own.empty() ? "" : ", given by the environment:", own.c_str());
}
}

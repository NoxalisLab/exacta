// QE_MOE_PLAN (moe_plan.hpp has the options and the order): kernels, launches, check and proof line.
//
// Same bits: a block computes, for one group, the two output columns (or gate/up pairs) of one slice of its experts, with
// simt_pass as in k_simt_*<0,...>: the K order, the fold and the rounding are inside simt_pass. A pair reads the step's
// inputs and its expert's weights, never what another block writes. The table is a bijection, so each output word has one
// writer, and which block writes it, and when, changes nothing.
//
// These kernels also need 96 registers against 166 to 168 for k_simt_*<0,...>, whose comparison path (tile_store with
// check) keeps a printf in the served kernel: 5 blocks per SM instead of 3. That, not the table, is what the arm
// g16_table measured on the down projection (moe_bench --grid). Do not add a check argument here.
#pragma once
#include "moe_plan.hpp"
#include "check_end.hpp"

// simt_groups<Up,0,true> with the block-to-task map read from a table.
template<bool Up, class Store>
__device__ __forceinline__ void ordered_groups(const PW& W, const bf16* x, const int* g, int R, const int* perm, Store store) {
    constexpr int out = Up ? 1024 : H, blocks = out/8;
    const int step = gridDim.x/blocks, task = perm[blockIdx.x];
    const int w = task/step*4 + (threadIdx.x >> 5), col = Up ? w : 2*w;
    for (int h = task%step; h < g[0]; h += step) {
        const int row = g[WG_E+h]*out + col, count = g[WG_N+h];
        const int* list = g + wg_p(R) + g[WG_S+h];
        for (int b = 0; b < count; b += 16) {
            const int n = min(count-b, 16);
            if (n == 1)      simt_pass<Up,1>(W, x, list+b, n, row, col, store);
            else if (n == 2) simt_pass<Up,2>(W, x, list+b, n, row, col, store);
            else if (n <= 4) simt_pass<Up,4>(W, x, list+b, n, row, col, store);
            else if (n <= 8) simt_pass<Up,8>(W, x, list+b, n, row, col, store);
            else             simt_pass<Up,16>(W, x, list+b, n, row, col, store);
        }
    }
}
__global__ void __launch_bounds__(128) k_ordered_up(PW W, const bf16* x, const int* g, int R, const int* perm, bf16* act, bf16* ref) {
    KT_SCOPE();
    ordered_groups<true>(W, x, g, R, perm, SimtUp{act, ref, false});
}
__global__ void __launch_bounds__(128) k_ordered_down(PW W, const bf16* x, const int* g, int R, const int* perm, WideDown dst, int pad) {
    KT_SCOPE();
    if (R == WG_BASE && !blockIdx.x && threadIdx.x < 8) dst.packet[pad*H + threadIdx.x] = f2b(0.f);
    ordered_groups<false>(W, x, g, R, perm, SimtDown{g, R, dst, false});
}

struct PlanForm { moeplan::Form f; int *up, *down; };  // device tables of one form
static std::vector<PlanForm> g_plan_forms;
static int plan_form(moeplan::Form f) {
    for (size_t i = 0; i < g_plan_forms.size(); ++i) if (g_plan_forms[i].f == f) return int(i);
    fprintf(stderr, "rank %d: FATAL: QE_MOE_PLAN form %d/%d has no table\n", g_rank, f.groups, f.tier);
    fflush(stderr); _exit(3);
}
static int* plan_upload(int slices, moeplan::Form f, bool fault) {
    auto t = moeplan::tasks(slices, f);
    if (!moeplan::one_block_per_task(t, slices, f)) {
        fprintf(stderr, "rank %d: FATAL: QE_MOE_PLAN order %d/%d is not a bijection\n", g_rank, f.groups, f.tier);
        fflush(stderr); _exit(3);
    }
    if (fault) moeplan::lose_task(t, f);
    int* d;
    CK(cudaMalloc(&d, t.size()*sizeof(int)));
    CK(cudaMemcpy(d, t.data(), t.size()*sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());  // from pageable memory the call may return before the last DMA
    return d;
}
// At start, never during a capture. blocker: why the planned launches could not run with the other options, or null.
// Tables exist when the option is on, or when it may be switched on later (hot). False: do not start.
static bool moe_plan_init(const char* blocker, bool hot, moeplan::Reach reach = {moeplan::MAX_ROWS, {{0, 0}, {0, 0}}}) {
    if (blocker && g_moe_plan && !g_moe_plan_check && defaults::given_up(g_rank, "QE_MOE_PLAN", blocker)) g_moe_plan = 0;
    if ((g_moe_plan_check || g_moe_plan_fault) && !g_moe_plan && !hot) { fprintf(stderr, "QE_MOE_PLAN_CHECK and QE_MOE_PLAN_FAULT need QE_MOE_PLAN\n"); return false; }
    if (g_moe_plan_fault && !g_moe_plan_check) { fprintf(stderr, "QE_MOE_PLAN_FAULT needs QE_MOE_PLAN_CHECK=1\n"); return false; }
    if (!g_moe_plan && !hot) return true;
    if (blocker) {
        if (!g_moe_plan && !g_moe_plan_check) return true;  // a later request is refused (moe_plan_ready)
        fprintf(stderr, "QE_MOE_PLAN=%d%s refused: %s\n", g_moe_plan, g_moe_plan_check ? " QE_MOE_PLAN_CHECK=1" : "", blocker);
        return false;
    }
    g_moe_plan_table[1] = moeplan::WHOLE_LAYER;
    g_moe_plan_table[2] = moeplan::PER_LAUNCH;
    if (const char* t = getenv("QE_MOE_PLAN_TABLE")) {
        g_moe_plan_table[3] = moeplan::parse(t);
        if (g_moe_plan_table[3].empty()) { fprintf(stderr, "QE_MOE_PLAN_TABLE must be ROWS:GROUPS/TIER,GROUPS/TIER;... (up, down), ROWS from 17 and growing, TIER <= GROUPS <= %d\n", moeplan::MAX_GROUPS); return false; }
    }
    if (g_moe_plan == 3 && g_moe_plan_table[3].empty()) { fprintf(stderr, "QE_MOE_PLAN=3 needs QE_MOE_PLAN_TABLE\n"); return false; }
    for (int k = 1; k < PLAN_GRAPHS; ++k) if (const char* why = moeplan::unreachable(g_moe_plan_table[k], reach)) {
        if (g_moe_plan == k && !g_moe_plan_check && defaults::given_up(g_rank, "QE_MOE_PLAN", why)) g_moe_plan = 0;
        if (g_moe_plan == k) { fprintf(stderr, "QE_MOE_PLAN=%d refused: %s\n", k, why); return false; }
        g_moe_plan_table[k].clear();  // a later request is refused (moe_plan_ready)
    }
    for (auto& v : g_moe_plan_table) for (auto& e : v) for (auto f : {e.up, e.down}) {
        bool have = false;
        for (auto& p : g_plan_forms) have = have || p.f == f;
        if (!have) g_plan_forms.push_back({f, plan_upload(1024/8, f, g_moe_plan_fault == 1), plan_upload(H/8, f, g_moe_plan_fault == 2)});
    }
    if (g_plan_forms.size() > size_t(PLAN_FORMS)) { fprintf(stderr, "QE_MOE_PLAN_TABLE: more than %d different forms\n", PLAN_FORMS); return false; }
    if (g_moe_plan_check && !g_ilv_cov.act) ilv_cov_alloc();
    if (g_moe_plan_check) fprintf(stderr, "rank %d TEST: QE_MOE_PLAN_CHECK=1, nothing compared yet: only the text 'check ok' of MOE_PLAN_RUNS is a proof\n", g_rank);
    if (g_moe_plan_fault) fprintf(stderr, "rank %d TEST: QE_MOE_PLAN_FAULT=%d drops one block of work, the check must stop the engine\n", g_rank, g_moe_plan_fault);
    return true;
}

// Once the ranks have agreed on the exchange (rx_init). Without RDMA no step takes the compact path: say so, drop the plans
// (production launches, later requests refused), and refuse the check, which would compare nothing.
static bool moe_plan_exchange(bool rdma) {
    if (rdma || (g_moe_plan_table[1].empty() && g_moe_plan_table[2].empty() && g_moe_plan_table[3].empty())) return true;
    for (auto& v : g_moe_plan_table) v.clear();
    if (g_moe_plan_check) fprintf(stderr, "rank %d QE_MOE_PLAN_CHECK=1 refused: the RDMA exchange is not in use, no planned launch can run\n", g_rank);
    else if (g_moe_plan) fprintf(stderr, "rank %d QE_MOE_PLAN=%d INACTIVE: the RDMA exchange is not in use, production launches run\n", g_rank, g_moe_plan);
    return !g_moe_plan_check;
}

// Reference of the check: the serial production launch (k_simt_*<0,false>), a mapping the plan never uses. Its outputs are
// put aside and replaced by a sentinel, pair by pair from the placement table and not from the tiles (k_ilv_cov). Then the
// planned launch runs, then every pair is compared. A word nobody writes keeps the sentinel and is seen.
constexpr int PLAN_REF_GROUPS = 16;
// Counted as interleaved launches in MOE_RUNS too: the plan replaces those of QE_MOE_ILV=1.
inline void launch_plan_up(const moeplan::Entry& e, int T, PW W, const bf16* x, const int* g, int R, bf16* act, bf16* ref, cudaStream_t st) {
    const int i = plan_form(e.up);
    auto run = [&] {
        k_ordered_up<<<128*e.up.groups,128,0,st>>>(W,x,g,R,g_plan_forms[i].up,act,ref);
        ilv_launched(true, true);
        plan_launched(true, i, T, g_moe_plan_check);
    };
    if (!g_moe_plan_check) { run(); return; }
    launch11_up(128*PLAN_REF_GROUPS,T,W,x,g,R,act,ref,false,nullptr,0,st,0);
    KTL(); k_ilv_cov<true,false><<<8*T,256,0,st>>>(g,R,act,ref,WideDown{},0,g_ilv_cov);
    KTL(); run();
    KTL(); k_ilv_cov<true,true><<<8*T,256,0,st>>>(g,R,act,ref,WideDown{},0,g_ilv_cov);
}
inline void launch_plan_down(const moeplan::Entry& e, int T, PW W, const bf16* x, const int* g, int R, WideDown dst, cudaStream_t st) {
    const int i = plan_form(e.down), pad = rx_moec_cap(T);
    auto run = [&] {
        k_ordered_down<<<256*e.down.groups,128,0,st>>>(W,x,g,R,g_plan_forms[i].down,dst,pad);
        ilv_launched(false, true);
        plan_launched(false, i, T, g_moe_plan_check);
    };
    if (!g_moe_plan_check) { run(); return; }
    launch11_down(dim3(256*PLAN_REF_GROUPS,1),T,W,x,g,R,dst,false,nullptr,0,st,0);
    KTL(); k_ilv_cov<false,false><<<8*T,256,0,st>>>(g,R,nullptr,nullptr,dst,pad,g_ilv_cov);
    KTL(); run();
    KTL(); k_ilv_cov<false,true><<<8*T,256,0,st>>>(g,R,nullptr,nullptr,dst,pad,g_ilv_cov);
}

// Outside capture, after eager execution or replay of a pass of T MoE rows: proof line as the counts double, verdict of the
// check at every step. A pass that has a plan but ran no planned launch is said once; the check does not accept it.
static unsigned long long g_plan_seen[2] = {};  // planned launches at the previous report
static void moe_plan_report(cudaStream_t st, int T) {
    static unsigned long long next = 1;
    const PlanRuns& r = g_plan_run;
    unsigned long long up = 0, down = 0, c[8] = {};
    for (int i = 0; i < PLAN_FORMS; ++i) { up += r.n[0][i]; down += r.n[1][i]; }
    const bool ran = up != g_plan_seen[0] && down != g_plan_seen[1];
    g_plan_seen[0] = up; g_plan_seen[1] = down;
    if (!ran && moe_plan_entry(T)) {
        static bool said = false;
        if (!said) fprintf(stderr, "rank %d QE_MOE_PLAN%s: a pass of %d rows has a plan but ran production launches\n", g_rank, g_moe_plan_check ? "_CHECK FAILED" : "", T);
        said = true;
        if (g_moe_plan_check) { fflush(stderr); _exit(3); }
    }
    if (!up && !down) return;
    if (r.checked) {
        CK(cudaStreamSynchronize(st));
        const bool ok = ilv_cov_read(c) && c[1];
        if (!ok) {
            fprintf(stderr, "rank %d QE_MOE_PLAN_CHECK FAILED: up pairs %llu/%llu bad words %llu unwritten reference %llu, down pairs %llu/%llu bad words %llu unwritten reference %llu\n",
                    g_rank, c[1], c[0], c[2], c[3], c[5], c[4], c[6], c[7]);
            fflush(stderr); _exit(3);
        }
    }
    if (up < next) return;
    while (next <= up) next *= 2;
    std::string s;
    for (int k = 0; k < 2; ++k) {
        s += k ? " | down" : " up";
        for (size_t i = 0; i < g_plan_forms.size(); ++i) if (r.n[k][i])
            s += " " + std::to_string(g_plan_forms[i].f.groups) + "/" + std::to_string(g_plan_forms[i].f.tier) + "=" + std::to_string(r.n[k][i]);
    }
    fprintf(stderr, "rank %d MOE_PLAN_RUNS%s | rows %llu", g_rank, s.c_str(), r.rows);
    if (r.checked) fprintf(stderr, " | check ok: %llu launches, %llu up and %llu down pairs equal to the serial launch", r.checked, c[1], c[5]);
    fprintf(stderr, "\n");
}
// Exit code of a normal end (check_end.hpp): a check that compared nothing is a failure, not a success.
static int moe_plan_end() {
    return check_end(g_rank, "MOE_PLAN", g_moe_plan_check, g_plan_run.checked, "", g_moe_plan_fault, g_plan_run.checked > 0);
}

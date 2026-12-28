// QE_WAVES in the engine: where the new launches replace today's, their check and their proof line.
#pragma once
#include <set>
#include "waves.cuh"
#include "check_end.hpp"

#pragma push_macro("PDL_LINE_OFS")
#undef PDL_LINE_OFS
#define PDL_LINE_OFS 150000
static unsigned short* g_wave_ref = nullptr;
static unsigned long long* g_wave_count = nullptr;
static int g_waves_asked = 0;  // every part requested so far, at start or by a HOT request: the check owes a comparison of each

constexpr int WAVE_REF_WIDTH = 1024;  // widest output of the check. The shared gate, up and expert gate: 2*256+1 per rank (from the model)

// attn3, hc2: the values that will be in force with `waves` (a HOT request may change them together).
static const char* wave_refused(int waves, int attn3, int hc2) {
    const WaveNeeds n{g_simt, g_row_pad_check, attn3, g_att6, hc2, g_dense_bf16,
                      attn3 == 2 || pf_qk16 == 2 || hc2 == 2 || (getenv("QE_PF_ATT32") && atoi(getenv("QE_PF_ATT32")) == 2)};
    return wave_refusal(waves, g_waves_check, waves == g_waves ? g_waves_fault : 0, n);
}
static void wave_init() {
    if (const char* why = wave_refused(g_waves, pf_attn3, pf_hc2)) { fprintf(stderr, "%s\n", why); exit(2); }
    wave_gpu_init();
    g_waves_asked = g_waves;
    if (!g_waves_check) return;
    g_wave_ref = dalloc<unsigned short>(size_t(DMAX_CAP) * WAVE_REF_WIDTH);
    g_wave_count = dalloc<unsigned long long>(2);
}

// Up projection of the shared expert in a decode step, y [T][ldy]. False: nothing launched.
// With QE_ROW_PAD the step has P >= T rows: the rows from T on are computed and never read, as in gemv_pad.
static bool wave_shared_up(const PW& W, const bf16* x, int ldx, bf16* y, int ldy, int T, int cap, cudaStream_t st) {
    if (!wave_shape() || g_wave_hold || g_big_gemm || W.K != 2048) return false;  // K of the kernels (from the model)
    const int P = pad_rows(T, cap), N = W.rows;
    const auto plan = wave_plan(wave_shape(), N, P, g_wave_gpu, g_wave_rows);
    static std::set<std::pair<int, int>> told;
    if (told.insert({wave_shape(), P}).second)
        fprintf(stderr, "rank %d WAVES plan shape %d, %d rows: %s (%d SMs, resident blocks %d %d %d)\n", g_rank, wave_shape(), P, wave_plan_text(plan).c_str(),
                g_wave_gpu.sms, g_wave_gpu.per_sm[1], g_wave_gpu.per_sm[2], g_wave_gpu.per_sm[3]);
    if (!plan[0].shape) return false;
    if (g_waves_check && (N > WAVE_REF_WIDTH || P > DMAX_CAP)) { fprintf(stderr, "QE_WAVES_CHECK: output larger than its reference\n"); exit(2); }
    WaveRuns& r = g_ilv_capturing ? g_wave_captured : g_wave_run;
    if (g_waves_check) {  // every row of the step, those that the plan leaves to today's launch included
        gemv(W, x, ldx, y, ldy, N, W.K, P, st);
        pdl_launch(k_wave_keep, P, 256, 0, st, (unsigned short*)y, ldy, g_wave_ref, N);
        r.words += size_t(P) * N;
    }
    wrec(W.sm, size_t(N) * W.K); wrec(W.nb, size_t(N) * W.K / 2);
    wave_run_plan(plan, W, x, ldx, y, ldy, st, g_waves_fault, r);
    if (g_waves_check) pdl_launch(k_wave_match, P, 256, 0, st, (const unsigned short*)y, ldy, (const unsigned short*)g_wave_ref, N, g_wave_count);
    if (P != T) pad_launched(0, T, P, 0);
    ++r.steps; r.rows += P;
    return true;
}

// A prompt part under the check: a difference ends the rank like one of a decode step, with its line and code 3.
template<class Out, class Run>
static void wave_prompt_checked(const char* part, cudaStream_t st, Out* dst, int count, int width, Run run) {
    if (x12::pf_equal((std::string("QE_WAVES ") + part).c_str(), st, dst, count, width, nullptr, nullptr, 0, run)) return;
    fprintf(stderr, "rank %d WAVES=%d check FAILED: %s differs from today's launch\n", g_rank, g_waves, part);
    fflush(stderr); _exit(3);
}

// Prompt HC down projection, parts [3][512][W.rows].
static bool wave_hc_down(const PW& W, const bf16* x, float* parts, bool inj, cudaStream_t st) {
    if (!wave_on(WAVE_HC) || W.dec) return false;
    ++g_wave_run.hc;
    if (!g_waves_check) { wave_hc2_down(W, x, parts, inj, st); return true; }
    wave_prompt_checked("hc", st, parts, 3 * 512, W.rows, [&](float* out, bool candidate) {
        if (candidate) wave_hc2_down(W, x, out, inj, st, g_waves_fault == 3);
        else pdl_launch(k_pf_hc2_down, dim3(inj ? 5 : 4, 4, 3), 256, 0, st, W, x, out);
    });
    return true;
}

// After a step or a prompt pass, outside capture. One line when the number of launches doubles or when a part runs for the first time.
static void wave_report(cudaStream_t st) {
    static unsigned long long next = 1;
    static int seen = 0;
    const WaveRuns& r = g_wave_run;
    const unsigned long long all = r.up + r.att + r.hc;
    g_waves_asked |= g_waves;
    if (!all) return;
    const int parts = (r.up > 0) + 2 * (r.att > 0) + 4 * (r.hc > 0);
    unsigned long long d[2] = {};
    if (g_waves_check && r.steps) {
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(d, g_wave_count, sizeof d, cudaMemcpyDeviceToHost));
    }
    const bool ok = !g_waves_check || (!d[1] && d[0] == r.words);
    if (ok && all < next && parts == seen) return;
    while (next <= all) next *= 2;
    seen = parts;
    fprintf(stderr, "rank %d WAVES=%d launches shared=%llu (steps %llu rows %llu, %llu by today's launch) attention=%llu (batches %llu) hc=%llu%s%s\n",
            g_rank, g_waves, r.up, r.steps, r.rows, r.rest, r.att, r.batches, r.hc, g_waves_check ? " | " : "",
            g_waves_check ? wave_check_text(g_waves, g_waves_fault, r, d).c_str() : "");
    if (!ok) { fflush(stderr); _exit(3); }
}
// Exit code of a normal end (check_end.hpp).
static int wave_end() {
    const WaveRuns& r = g_wave_run;
    return check_end(g_rank, "WAVES", g_waves_check, r.words + r.att + r.hc, wave_idle(g_waves_asked, r), g_waves_fault,
                     g_waves_fault == 2 ? r.att > 0 : g_waves_fault == 3 ? r.hc > 0 : r.faults > 0);
}
#pragma pop_macro("PDL_LINE_OFS")

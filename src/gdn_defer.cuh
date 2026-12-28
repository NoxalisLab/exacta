// QE_GDN_DEFER=2, 3 or 4 (C7): a decode step writes the recurrent states of a slot once every N steps only.
//
// With the option off, a step replays the drafts accepted at the previous step, writes the full state after its first
// row and logs the other rows (QE_GDN_REPLAY). The write is one state per head and per sequence, whatever the rows:
// half of the traffic of the recurrence. A deferred step writes nothing and logs its first row too, after the records
// already pending. A record is k[128], delta[32] and alpha of one row: replaying it is the multiply and the fma that the
// step itself ran, on the same bits, in the same order over k, so that the state a later step rebuilds is the same.
//
// Slots of one step owe different numbers of records and write at different steps: both are read by each block from the
// segment table (planes 4 and 5), so one launch and one captured graph serve every mix. Values 2, 3 and 4 run the same
// launches; the graph key tells the option on from off.
//
// From then on state.gdn alone is not the state of a slot. The truth is state.gdn plus state.pending records.
// materialize_slot() folds them in; everything outside the decode kernels that reads a slot goes through it (gdn_settle).
//
// QE_GDN_DEFER_CHECK=1: the kernel of the option off runs after every deferred launch, with its own states, its own log
// and its own pending counts, on the same prepared rows. Every output word is compared, the full state of every segment
// that writes, and the full state of a slot when it is folded in or when its sequence ends. Words compared are counted on
// the device and must equal what the host expects. QE_GDN_DEFER_FAULT (with the check only), each applied once:
// 1 a pending record is not replayed, 2 a state is written while its records stay pending, 3 one value of a pending record
// is damaged, 4 a slot is said to be folded in and is not.
#pragma once
#include "check_end.hpp"

// grid (VH, 4, BMAX), 32 threads. k_gdn_recurrent_prep<0, false, true> with the choice of what is stored: same reads, same
// arithmetic, same order. log.step is an eighth of a state on every slot (make_state), so no slot needs packed().
__global__ void __launch_bounds__(32)
k_gdn_deferred(const bf16* __restrict__ xc, const float* __restrict__ qk, const float* __restrict__ ab,
               float* __restrict__ state, bf16* __restrict__ o, int KH, const int* __restrict__ seg, GdnLog log) { pdl_enter();
    const int h = blockIdx.x, lane = threadIdx.x, v = blockIdx.y * 32 + lane, kh = h / 2, VH = gridDim.x, GDN_CH = 4 * KH * 128;
    const int b = blockIdx.z, r0 = seg[3 * b], T = seg[3 * b + 1], sl = seg[3 * b + 2];
    if (T == 0) return;
    const int pending = seg[4 * BMAX + b];
    const bool write = seg[GDN_SEG_WRITE * BMAX + b] != 0;
    const int first = write ? -1 : pending;  // row t goes to record first + t; row 0 of a writing segment to none
    state += (size_t)sl * VH * 128 * 128;
    xc += (size_t)r0 * GDN_CH; qk += (size_t)r0 * 2 * KH * 128; ab += (size_t)r0 * VH * 2; o += (size_t)r0 * VH * 128;
    __shared__ GdnRow rb4[4];
    auto fetch = [&](int t) {
        if (t < T) {
            GdnRow& r = rb4[t & 3];
            gdn_cpa(&r.q[lane], qk + ((size_t)t * 2 * KH + kh) * 128 + 4 * lane, 16);
            gdn_cpa(&r.k[lane], qk + ((size_t)t * 2 * KH + KH + kh) * 128 + 4 * lane, 16);
            if (lane < 4) gdn_cpa(&r.v[8 * lane], xc + (size_t)t * GDN_CH + 2 * KH * 128 + h * 128 + blockIdx.y * 32 + 8 * lane, 16);
            else if (lane == 4) gdn_cpa(&r.ab, ab + ((size_t)t * VH + h) * 2, 8);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float S[128];
    float* st = state + (size_t)h * 128 * 128 + v;
    fetch(0); fetch(1); fetch(2);
#pragma unroll
    for (int i = 0; i < 128; ++i) S[i] = st[i * 128];
    gdn_redo(S, log, sl, pending);
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncwarp();
    float u = 0.f;
    {
        const float a0 = rb4[0].ab.x;
#pragma unroll
        for (int i4 = 0; i4 < 32; ++i4) {
            const float4 kk = rb4[0].k[i4];
            S[4 * i4 + 0] *= a0; u = fmaf(S[4 * i4 + 0], kk.x, u);
            S[4 * i4 + 1] *= a0; u = fmaf(S[4 * i4 + 1], kk.y, u);
            S[4 * i4 + 2] *= a0; u = fmaf(S[4 * i4 + 2], kk.z, u);
            S[4 * i4 + 3] *= a0; u = fmaf(S[4 * i4 + 3], kk.w, u);
        }
    }
    for (int t = 0; t < T; ++t) {
        fetch(t + 3);
        const GdnRow& c = rb4[t & 3];
        const GdnRow& n = rb4[(t + 1) & 3];
        const float delta = c.ab.y * (b2f(c.v[lane]) - u);
        if (first + t >= 0) {
            float* p = log.at(sl, first + t);
            reinterpret_cast<float4*>(p)[lane] = c.k[lane];
            p[128 + lane] = delta;
            if (!lane) p[160] = c.ab.x;
        }
        float out = 0.f, un = 0.f;
        if (t + 1 < T) {
            const float an = n.ab.x;
            auto row = [&](auto store) {
#pragma unroll
                for (int i = 0; i < 128; ++i) {
                    const float k = reinterpret_cast<const float*>(c.k)[i];
                    const float q = reinterpret_cast<const float*>(c.q)[i];
                    const float kn = reinterpret_cast<const float*>(n.k)[i];
                    const float z = fmaf(delta, k, S[i]);
                    out = fmaf(z, q, out);
                    if constexpr (decltype(store)::value) st[i * 128] = z;
                    S[i] = z * an;
                    un = fmaf(S[i], kn, un);
                }
            };
            if (write && !t) row(std::true_type{}); else row(std::false_type{});
        } else {
#pragma unroll
            for (int i4 = 0; i4 < 32; ++i4) {
                const float4 kk = c.k[i4], qq = c.q[i4];
                S[4 * i4 + 0] = fmaf(delta, kk.x, S[4 * i4 + 0]); out = fmaf(S[4 * i4 + 0], qq.x, out);
                S[4 * i4 + 1] = fmaf(delta, kk.y, S[4 * i4 + 1]); out = fmaf(S[4 * i4 + 1], qq.y, out);
                S[4 * i4 + 2] = fmaf(delta, kk.z, S[4 * i4 + 2]); out = fmaf(S[4 * i4 + 2], qq.z, out);
                S[4 * i4 + 3] = fmaf(delta, kk.w, S[4 * i4 + 3]); out = fmaf(S[4 * i4 + 3], qq.w, out);
            }
        }
        o[((size_t)t * VH + h) * 128 + v] = f2b(out);
        u = un;
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncwarp();
    }
    if (write && T == 1) {
#pragma unroll
        for (int i = 0; i < 128; ++i) st[i * 128] = S[i];
    }
}

// ---- check. Every thread counts the words it read. sum: output words compared, state words compared, differences. Allocated, not a __device__ variable: one more
// variable would move the address constants of a hundred kernels that have nothing to do with this option.
// n words per block row. grid (1, rows), 256 threads.
__global__ void k_gdnd_out(const bf16* __restrict__ a, const bf16* __restrict__ b, int n, unsigned long long* sum) { pdl_enter();
    const size_t r = (size_t)blockIdx.y * n;
    unsigned long long bad = 0, read = 0;
    for (int i = threadIdx.x; i < n; i += 256, ++read) bad += tile_bits(a[r + i]) != tile_bits(b[r + i]);
    if (bad) atomicAdd(sum + 2, bad);
    atomicAdd(sum, read);
}
// Full states: of the segments that wrote (seg), or of the one slot `only`. grid (64, segments), 256 threads.
__global__ void k_gdnd_state(const int* __restrict__ seg, int only, const float* __restrict__ a, const float* __restrict__ b, int n, unsigned long long* sum) { pdl_enter();
    const int g = blockIdx.y;
    if (seg && (!seg[3 * g + 1] || !seg[GDN_SEG_WRITE * BMAX + g])) return;
    const size_t base = (size_t)(seg ? seg[3 * g + 2] : only) * n;
    unsigned long long bad = 0, read = 0;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += 64 * 256, ++read) bad += tile_bits(a[base + i]) != tile_bits(b[base + i]);
    if (bad) atomicAdd(sum + 2, bad);
    atomicAdd(sum + 1, read);
}

static struct {
    unsigned long long steps = 0, segments = 0, writes = 0, forced = 0, settled = 0;
    int deepest = 0;
    // check: reference states and logs, outputs of the reference, its pending records
    float *state[NL] = {}, *logs[NL] = {};
    bf16* out = nullptr; int out_rows = 0;
    unsigned long long* sum = nullptr;  // on the device
    int pending[BMAX] = {}, step_writes = 0, layers = 0;
    unsigned long long want[2] = {}, taken = 0, folded = 0;
    bool faulted = false;
} g_gdnd;

static size_t gdn_state_floats() { return (size_t)VH() * 128 * 128; }
static GdnLog gdnd_log(int l) {
    const unsigned step = VH() * 4 * GdnLog::words;
    return {g_gdnd.logs[l], (size_t)step * GDN_RECORDS, -1, step};
}
static bool gdnd_fault(int which) {  // true once, when the fault is due
    if (g_gdnd_fault != which || g_gdnd.faulted) return false;
    g_gdnd.faulted = true;
    fprintf(stderr, "rank %d GDN_DEFER_FAULT %d applied\n", g_rank, which);
    return true;
}
[[noreturn]] static void gdnd_fatal(const char* what, int slot) {
    fprintf(stderr, "rank %d GDN_DEFER FATAL: %s (slot %d)\n", g_rank, what, slot); fflush(stderr); _exit(3);
}

// QE_PDL_LINES: launch sites of this file are its lines + 130000.
#pragma push_macro("PDL_LINE_OFS")
#undef PDL_LINE_OFS
#define PDL_LINE_OFS 130000

// Reference copy of a slot, taken at its first decode step after anything else wrote its states.
static void gdnd_take(State& state, int slot, int rows_cap, cudaStream_t st) {
    const size_t n = gdn_state_floats();
    if (!g_gdnd.out) {
        g_gdnd.out = dalloc<bf16>((size_t)rows_cap * VH() * 128); g_gdnd.out_rows = rows_cap;
        g_gdnd.sum = dalloc<unsigned long long>(3); CK(cudaMemsetAsync(g_gdnd.sum, 0, 24, st));
        for (int l = 0; l < NL; ++l) if (state.gdn[l]) {
            g_gdnd.state[l] = dalloc<float>(NSLOT * n); g_gdnd.logs[l] = dalloc<float>(NSLOT * gdnd_log(l).pitch); ++g_gdnd.layers;
        }
    }
    if (rows_cap > g_gdnd.out_rows) gdnd_fatal("a larger decode scratch than the first one", slot);
    if (state.pending[slot]) gdnd_fatal("a slot starts decoding with records pending", slot);
    for (int l = 0; l < NL; ++l) if (state.gdn[l])
        CK(cudaMemcpyAsync(g_gdnd.state[l] + slot * n, state.gdn[l] + slot * n, n * 4, cudaMemcpyDeviceToDevice, st));
    g_gdnd.pending[slot] = 0; state.gdn_fresh[slot] = false; ++g_gdnd.taken;
}
// Host side of one segment of a target decode step: its planes of the table, and where its records will stand.
// state.pending[slot] is still what the slot owes before the step.
static void gdn_defer_row(State& state, Scratch& s, int b, int slot, int rows, cudaStream_t st) {
    if (!b) { g_gdnd.step_writes = 0; ++g_gdnd.steps; }
    const int owed = state.pending[slot];
    const GdnTurn t = gdn_turn(g_gdn_defer, state.gdn_step, slot, owed, rows);
    state.gdn_base[slot] = t.base;
    s.h_seg[GDN_SEG_WRITE * BMAX + b] = t.write;
    ++g_gdnd.segments; g_gdnd.writes += t.write; g_gdnd.forced += t.forced; g_gdnd.step_writes += t.write;
    g_gdnd.deepest = std::max(g_gdnd.deepest, owed);
    if (!g_gdnd_check) return;
    if (state.gdn_fresh[slot]) gdnd_take(state, slot, s.T, st);
    s.h_seg[(GDN_SEG_REF + 4) * BMAX + b] = g_gdnd.pending[slot];
    g_gdnd.pending[slot] = rows - 1;
    if (owed > 1 && gdnd_fault(1)) --s.h_seg[4 * BMAX + b];
    if (!t.write && gdnd_fault(2)) s.h_seg[GDN_SEG_WRITE * BMAX + b] = 1, ++g_gdnd.step_writes;
    if (owed && gdnd_fault(3)) {  // delta of value row 0, head 0, first recurrent layer
        const GdnLog& g = state.updates[0];
        CK(cudaMemsetAsync(g.data + snap_base(slot, g.depth) * g.pitch + (size_t)(owed - 1) * g.step + 128, 0x3c, 4, st));
    }
}
// The table is complete: the reference takes the same rows with its own pending counts.
static void gdn_defer_table(State& state, Scratch& s) {
    ++state.gdn_step;
    if (g_gdnd_check) memcpy(s.h_seg + GDN_SEG_REF * BMAX, s.h_seg, 4 * BMAX * sizeof(int));
}
// The recurrence of layer l, instead of k_gdn_recurrent_prep (QE_GDN_DEFER on), then the check of either kernel.
static void gdn_defer_launch(State& state, int l, Scratch& s, int ns, const float* qk, const float* ab, cudaStream_t st) {
    pdl_launch(k_gdn_deferred, dim3(VH(), 4, ns), 32, 0, st, s.xc, qk, ab, state.gdn[l], s.o, KH(), s.seg, state.updates[l]);
    ++(g_ilv_capturing ? g_gdn_captured : g_gdn_run).deferred;
}
static void gdn_defer_compare(State& state, int l, Scratch& s, int T, int ns, const float* qk, const float* ab, cudaStream_t st) {
    pdl_launch((k_gdn_recurrent_prep<0, false, true>), dim3(VH(), 4, ns), 32, 0, st, s.xc, qk, ab, g_gdnd.state[l], g_gdnd.out, KH(),
               s.seg + GDN_SEG_REF * BMAX, g_gdnd.logs[l], (const float*)nullptr, gdnd_log(l));
    pdl_launch(k_gdnd_out, dim3(1, T), 256, 0, st, s.o, g_gdnd.out, VH() * 128, g_gdnd.sum);
    pdl_launch(k_gdnd_state, dim3(64, ns), 256, 0, st, s.seg, 0, state.gdn[l], g_gdnd.state[l], int(gdn_state_floats()), g_gdnd.sum);
    GdnRuns& r = g_ilv_capturing ? g_gdn_captured : g_gdn_run;
    ++r.compared; r.words += (unsigned long long)T * VH() * 128;
}
// materialize_slot() has folded `owed` records of the slot in: same thing on the reference, then the full states.
static void gdn_defer_folded(State& state, int slot, cudaStream_t st) {
    if (state.gdn_fresh[slot]) return;  // nothing decoded since the reference would have been taken
    const size_t n = gdn_state_floats();
    for (int l = 0; l < NL; ++l) if (state.gdn[l]) {
        if (g_gdnd.pending[slot]) pdl_launch(k_gdn_flush, dim3(VH(), 4), 32, 0, st, g_gdnd.state[l], gdnd_log(l), slot, g_gdnd.pending[slot]);
        pdl_launch(k_gdnd_state, dim3(64, 1), 256, 0, st, (const int*)nullptr, slot, state.gdn[l], g_gdnd.state[l], int(n), g_gdnd.sum);
        g_gdnd.want[1] += n;
    }
    g_gdnd.pending[slot] = 0; ++g_gdnd.folded;
}
#pragma pop_macro("PDL_LINE_OFS")

// Outside capture, after a decode step ran (step) or a sequence ended: verdict of the check, proof line as the steps double.
static void gdn_defer_report(cudaStream_t st, bool step) {
    static unsigned long long next = 1, seen = 0;
    const GdnRuns& r = g_gdn_run;
    char c[224] = "";
    if (g_gdnd_check) {
        if (step) {
            if (r.compared - seen != (unsigned long long)g_gdnd.layers) gdnd_fatal("a recurrent layer was not compared", -1);
            g_gdnd.want[1] += (r.compared - seen) * g_gdnd.step_writes * gdn_state_floats();
            seen = r.compared;
        }
        g_gdnd.want[0] = r.words;
        unsigned long long d[3] = {};
        if (g_gdnd.sum) CK(cudaMemcpyAsync(d, g_gdnd.sum, sizeof d, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        const bool ok = !d[2] && d[0] == g_gdnd.want[0] && d[1] == g_gdnd.want[1];
        snprintf(c, sizeof c, " | check %s: %llu differences, output words %llu of %llu, state words %llu of %llu, slots taken %llu, folded %llu",
                 ok ? "ok" : "FAILED", d[2], d[0], g_gdnd.want[0], d[1], g_gdnd.want[1], g_gdnd.taken, g_gdnd.folded);
        if (!ok) { fprintf(stderr, "rank %d GDN_DEFER=%d step %llu%s\n", g_rank, g_gdn_defer, g_gdnd.steps, c); fflush(stderr); _exit(3); }
    }
    if (!step || g_gdnd.steps < next) return;
    while (next <= g_gdnd.steps) next *= 2;
    fprintf(stderr, "rank %d GDN_DEFER=%d steps=%llu deferred launches=%llu segments=%llu states written=%llu forced=%llu deepest=%d settled=%llu%s\n",
            g_rank, g_gdn_defer, g_gdnd.steps, r.deferred, g_gdnd.segments, g_gdnd.writes, g_gdnd.forced, g_gdnd.deepest, g_gdnd.settled, c);
}

// Exit code of a normal end (check_end.hpp).
static int gdn_defer_end() { return check_end(g_rank, "GDN_DEFER", g_gdnd_check, g_gdn_run.compared, "", g_gdnd_fault, g_gdnd.faulted); }

// Graphs captured with the option off and on are not the same: a merge that loses this field of the key stops here, whatever
// the size of the table says (another option that doubles it gives the same number of keys).
static_assert(graph_key(KeyPad(0), KeySpill(false), KeyPlain(false), KeyTrim(false), KeyLazy(false), KeyDefer(true), KeyHcParts(false)) !=
              graph_key(KeyPad(0), KeySpill(false), KeyPlain(false), KeyTrim(false), KeyLazy(false), KeyDefer(false), KeyHcParts(false)), "QE_GDN_DEFER is not in the graph key");

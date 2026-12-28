// QE_PLE_TILES (ple_tiles.cuh): the layer with the tiles, alone (1) or after today's launches with a comparison of every word (2).
#pragma once
#include <set>
namespace ple {
static int full_rows(int T) { return !g_hc_active ? 0 : pass_wide() ? g_pass->full : T / PASS_BLOCK * PASS_BLOCK; }
static void once(const Model& m, State& state, int T, Scratch& s, cudaStream_t st, bool ours) {
    static bool inside = false;
    if (inside) { fprintf(stderr, "PLE layer entered twice\n"); fflush(stderr); _exit(3); }
    inside = true; running = ours; busy = true; split = ours && halves.mode ? full_rows(T) : 0;
    ple_layer(m, state, T, s, st);
    inside = running = busy = false; split = 0;
}
static void layer(const Model& m, State& state, int T, Scratch& s, cudaStream_t st) {
    if (tiles.mode != 2 && halves.mode != 2) return once(m, state, T, s, st, true);
    // S before the layer is an input, and so are the kept rows of each sequence. The rest is written by the layer.
    // By halves, S counts on the rows of this machine only: those of the other one are NaN before and after.
    const int cut_rows = halves.mode ? full_rows(T) : 0;
    retile::Trial& a = halves.mode ? halves : tiles;
    auto hide = [&] { for (int t = 512 * (1 - g_rank); t < cut_rows; t += PASS_BLOCK) CK(cudaMemsetAsync(s.S + size_t(t) * HH, 0xff, size_t(512) * HH * 2, st)); };
    struct Range { char* p; size_t off, n; bool input; };
    std::vector<Range> ranges; size_t bytes = 0;
    auto add = [&](void* p, size_t n, bool input) { ranges.push_back({static_cast<char*>(p), bytes, n, input}); bytes += n; };
    const size_t kept = size_t(9) * HH * 2, rows = size_t(T) * HH * 2;
    add(s.S, rows, true);
    std::set<int> slots;
    for (int b = 0; b < BMAX && s.h_seg[3 * b + 1]; ++b) if (slots.insert(s.h_seg[3 * b + 2]).second)
        add(state.ple_hist + size_t(s.h_seg[3 * b + 2]) * 9 * HH, kept, true);
    if (s.pf_save) add(g_xs.ple, kept, false);
    std::set<int> cut;
    if (s.pack_cuts) for (int j = 0; j < (g_pass ? int(g_pass->blocks.size()) : (T + 1023) / 1024); ++j)
        if (s.pack_cuts[j] >= 0 && cut.insert(s.pack_cuts[j]).second) add(tail_snapshot(state, s.pack_cuts[j]).ple, kept, false);
    char* saved; CK(cudaMalloc(&saved, 2 * bytes));  // [inputs][results of today's launches]
    auto copy = [&](void* to, const void* from, size_t n) { CK(cudaMemcpyAsync(to, from, n, cudaMemcpyDeviceToDevice, st)); };
    for (auto& r : ranges) copy(saved + r.off, r.p, r.n);
    const auto before = g_pass_seen;  // each reading launches every tail of a common pass once
    once(m, state, T, s, st, false);
    const auto seen = g_pass_seen;
    g_pass_seen = before;
    for (auto& r : ranges) {
        copy(saved + bytes + r.off, r.p, r.n);
        if (r.input) copy(r.p, saved + r.off, r.n); else CK(cudaMemsetAsync(r.p, 0xff, r.n, st));
    }
    for (bf16* p : {s.pk, s.pgated, s.pcin, s.pout}) CK(cudaMemsetAsync(p, 0xff, rows, st));
    CK(cudaMemsetAsync(s.pv, 0xff, rows / HC, st));
    hide();
    once(m, state, T, s, st, true);
    x12::require(!g_pass || seen == g_pass_seen, "QE_PLE_TILES=2: the two readings launched other tails");
    unsigned long long *bad, count = 0;
    CK(cudaMalloc(&bad, 8)); CK(cudaMemsetAsync(bad, 0, 8, st));
    size_t compared = 0;
    auto compare = [&](const char* old, const char* now, size_t n) {
        if (n) k_xc_cmp<<<256, 256, 0, st>>>(reinterpret_cast<const unsigned short*>(old), reinterpret_cast<const unsigned short*>(now), n / 2, bad);
        compared += n / 2;
    };
    const size_t line = size_t(HH) * 2;  // ranges[0] is S
    for (int t = 512 * g_rank; t < cut_rows; t += PASS_BLOCK) compare(saved + bytes + t * line, ranges[0].p + t * line, 512 * line);
    compare(saved + bytes + cut_rows * line, ranges[0].p + cut_rows * line, rows - cut_rows * line);
    for (size_t i = 1; i < ranges.size(); ++i) compare(saved + bytes + ranges[i].off, ranges[i].p, ranges[i].n);
    hide();
    CK(cudaGetLastError());
    if (g_world > 1 && !g_no_comm) NC(ncclAllReduce(bad, bad, 1, ncclUint64, ncclSum, g_comm, st));
    CK(cudaMemcpyAsync(&count, bad, 8, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    CK(cudaFree(saved)); CK(cudaFree(bad));
    if (tiles.mode == 2) tiles.words += compared;
    if (halves.mode == 2 && cut_rows) halves.words += compared;
    if (count) { fprintf(stderr, "rank %d %s rows=%d DIFFERENT words=%llu fault=%d\n", g_rank, a.name, T, count, tiles.fault + halves.fault); fflush(stderr); _exit(3); }
}
}

// Replay only the prepared target. The caller commits the tokens once.
#pragma once
#include <set>
static void check_rec_fill(const Model& m, State& state, Scratch& s, int T, cudaStream_t st) {
    const int nb = g_pass ? int(g_pass->blocks.size()) : (T + 1023) / 1024;
    struct Range { void* p; size_t off, n; };
    std::vector<Range> ranges;
    size_t bytes = 0;
    auto add = [&](void* p, size_t n) {
        if (n) ranges.push_back({p, bytes, n});
        bytes += n;
    };
    auto histories = [&](const PromptBufs& b) {
        add(b.ple, size_t(9)*HH*2);
        for (int l = 0; l < NL; ++l) if (b.gdn[l]) {
            add(b.gdn[l], size_t(VH())*128*128*4);
            add(b.gconv[l], size_t(3)*GCH()*2);
        }
    };
    // A common pass can have several segments per slot and per block.
    std::set<int> slots;
    for (int i = 0; i < BMAX && s.h_seg[3*i+1]; ++i) {
        const int* seg = s.h_seg + 3*i;
        const auto b = slot_bufs(state, seg[2]);
        if (slots.insert(seg[2]).second) histories(b);
        const size_t p = s.h_pos[seg[0]], n = seg[1], k = size_t(NKV())*512;
        const size_t first = p/IDX_R, end = (p+n)/IDX_R;
        for (int l = 0; l < NL; ++l) if (b.kv[l]) {
            add(b.kv[l]+p*k, n*k*2);
            add(b.kraw[l]+p*IDX_D, n*IDX_D*2);
            add(b.kc[l]+first*IDX_D, (end-first)*IDX_D*2);
        }
    }
    if (s.pf_save) histories(g_xs);
    if (s.pack_cuts) for (int j = 0; j < nb; ++j)
        if (s.pack_cuts[j] >= 0) histories(tail_snapshot(state, s.pack_cuts[j]));
    add(s.S, size_t(T)*HH*2);
    // Restore even untouched halves. This also covers xn gathered by HcTail::expose.
    add(s.xn, size_t(T)*HH*2);
    if (!s.no_out) add(s.logits, size_t(T <= s.logit_rows ? T : 1)*VL()*4);

    unsigned char* saved = nullptr;
    CK(cudaMalloc(&saved, 2*bytes));
    auto copy = [&](void* dst, const void* src, size_t n) {
        CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, st));
    };
    for (auto r : ranges) copy(saved+r.off, r.p, r.n);
    const auto before = rec_fill_blocks;
    run_layers_overlap(m, state, s, T, st);
    for (auto r : ranges) {
        copy(saved+bytes+r.off, r.p, r.n);
        copy(r.p, saved+r.off, r.n);
    }
    decltype(g_pass_seen) seen;
    if (g_pass) seen.swap(g_pass_seen);
    run_layers_overlap(m, state, s, T, st, true);

    auto* bad = reinterpret_cast<unsigned long long*>(s.bad);
    unsigned long long count = g_pass && seen != g_pass_seen;
    CK(cudaMemcpyAsync(bad, &count, sizeof(count), cudaMemcpyHostToDevice, st));
    for (auto r : ranges)
        k_xc_cmp<<<256,256,0,st>>>(reinterpret_cast<const unsigned short*>(saved+bytes+r.off),
                                  static_cast<const unsigned short*>(r.p), r.n/2, bad);
    CK(cudaGetLastError());
    NC(ncclAllReduce(bad, bad, 1, ncclUint64, ncclSum, g_comm, st));
    CK(cudaMemcpyAsync(&count, bad, sizeof(count), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    CK(cudaFree(saved));
    fprintf(stderr, "QE_PF_REC_FILL rank=%d T=%d blocks=%d filled=%llu mismatched=%llu\n",
            g_rank, T, nb, rec_fill_blocks-before, count);
    if (count) { fflush(stderr); _exit(3); }
}

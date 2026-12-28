// QE_MTP_HALF (mtp_half.cuh): the draft layer up to the input of its attention, and the comparisons of mode 2.
#pragma once
namespace mtp_half {
static void same(const bf16* old, const bf16* now, size_t n, const char* what, int T, cudaStream_t st, bool counted = false) {
    unsigned long long *bad, count = 0;
    CK(cudaMallocAsync((void**)&bad, 8, st)); CK(cudaMemsetAsync(bad, 0, 8, st));
    k_xc_cmp<<<256, 256, 0, st>>>(reinterpret_cast<const unsigned short*>(old), reinterpret_cast<const unsigned short*>(now), n, bad);
    CK(cudaGetLastError());
    NC(ncclAllReduce(bad, bad, 1, ncclUint64, ncclSum, g_comm, st));
    CK(cudaMemcpyAsync(&count, bad, 8, cudaMemcpyDeviceToHost, st));
    CK(cudaFreeAsync(bad, st)); CK(cudaStreamSynchronize(st));
    if (counted) trial.words += n;  // the input of the attention alone: what the option computes
    if (count) { fprintf(stderr, "rank %d QE_MTP_HALF rows=%d %s DIFFERENT words=%llu fault=%d\n", g_rank, T, what, count, lost ? 3 : trial.fault); fflush(stderr); _exit(3); }
}
// to = the copy that the draft layer and the prompt cache read. Its last row belongs to rank 1.
static long long last_rows = 0;
static void whole_check(const bf16* h, int T, cudaStream_t st) {
    const size_t n = size_t(T) * HH; bf16* p;
    CK(cudaMallocAsync((void**)&p, 4 * n, st));
    CK(cudaMemcpyAsync(p + g_rank * n, h, 2 * n, cudaMemcpyDeviceToDevice, st));
    NC(ncclGroupStart()); hc_send_recv(p, n, p + n, n, st, g_comm); NC(ncclGroupEnd());
    ++wholes;
    same(p, p + n, n, "rows read as whole", T, st);
    CK(cudaFreeAsync(p, st));
}
static int end() {
    if (trial.mode == 2) fprintf(stderr, "rank %d QE_MTP_HALF chunks read as whole, compared between the machines: %lld\n", g_rank, wholes);
    if (lost) return check_end(g_rank, "MTP_HALF", true, trial.words, "", 3, losses != 0);
    if (trial.fault == 2 && !last_rows) { fprintf(stderr, "rank %d QE_MTP_HALF_FAULT 2 had no last row to leave out: no prompt ended with a full block by halves\n", g_rank); return check_end(g_rank, "MTP_HALF", true, trial.words, "", 2, false); }
    return trial.end();
}
static void last_row(bf16* to, const bf16* hidden, int T, cudaStream_t st) {
    ++last_rows;
    bf16 *row = to + size_t(T - 1) * HH, *ref = nullptr;
    if (trial.mode == 2) {
        CK(cudaMallocAsync((void**)&ref, size_t(PASS_BLOCK) * HH * 2, st));
        CK(cudaMemcpyAsync(ref, hidden + size_t(T - PASS_BLOCK) * HH, size_t(PASS_BLOCK) * HH * 2, cudaMemcpyDeviceToDevice, st));
        complete(ref, PASS_BLOCK, HH, st);
        hide(to, T, HH, st);
    }
    if (trial.fault != 2) {
        if (g_rank) NC(ncclSend(row, size_t(HH) * 2, ncclUint8, 0, g_comm, st));
        else NC(ncclRecv(row, size_t(HH) * 2, ncclUint8, 1, g_comm, st));
    }
    if (ref) { same(ref + size_t(PASS_BLOCK - 1) * HH, row, HH, "last hidden row", T, st); CK(cudaFreeAsync(ref, st)); }
}
static void front(const Model& m, Scratch& s, int T, cudaStream_t st) {
    const MTPW& w = m.mtp;
    constexpr int n = 512;
    for (int t = n * g_rank; t < T; t += PASS_BLOCK) {
        const size_t r = size_t(t) * HH, x = size_t(t) * H;
        k_embed_row<<<n, 256, 0, st>>>(m.embed, s.ids + t, s.me + x);
        k_gemma_norm<<<n, 256, 0, st>>>(s.me + x, w.ne, s.men + x, H, EPS);
        k_gemma_norm<<<n, 1024, 0, st>>>(s.mhin + r, w.nh, s.mhn + r, HH, EPS);  // one RMS over the four streams
        { PfPlan plan; x12_gemm_any(w.fc_e, s.men + x, H, s.mE + x, H, n, st); }
        x12_gemm_any(w.fc_h, s.mhn + r, H, s.S + r, H, 4 * n, st);
        k_add_streams<<<n, 256, 0, st>>>(s.S + r, s.mE + x);
        CK(cudaGetLastError());
        Scratch b = rows_view(s, t, n, s.seg);
        hc_mix_local(w.L.ahc, b, n, st, false, true);
    }
    complete(s.u, T, H, st, trial.fault == 1);
}
static bool layer(const Model& m, State& state, Scratch& s, int T, cudaStream_t st, bool cache_only, bool fast) {
    if (!rows) return false;
    x12::require(rows == T && cache_only && !fast && s.prompt && g_big_gemm && !g_pass && !x12::tail_plan, "QE_MTP_HALF: another chunk than expected");
    ++trial.calls;
    bf16* old = nullptr;
    if (trial.mode == 2) {
        bf16* all = origin;
        x12::require(all != nullptr, "QE_MTP_HALF: no reference");
        for (int t = 512 * g_rank; t < T; t += PASS_BLOCK) same(all + size_t(t) * HH, s.mhin + size_t(t) * HH, size_t(512) * HH, "rows received", T, st);
        CK(cudaMallocAsync((void**)&old, size_t(T) * H * 2, st));
        {   // today's launches, up to the input of the attention
            Scratch v = s; v.mhin = all;
            const MTPW& w = m.mtp;
            k_embed_row<<<T, 256, 0, st>>>(m.embed, v.ids, v.me);
            k_gemma_norm<<<T, 256, 0, st>>>(v.me, w.ne, v.men, H, EPS);
            k_gemma_norm<<<T, 1024, 0, st>>>(v.mhin, w.nh, v.mhn, HH, EPS);
            gemv(w.fc_e, v.men, H, v.mE, H, H, H, T, st);
            gemv(w.fc_h, v.mhn, H, v.S, H, H, H, 4 * T, st);
            k_add_streams<<<T, 256, 0, st>>>(v.S, v.mE);
            CK(cudaGetLastError());
            hc_mix(w.L.ahc, v, T, st);
        }
        CK(cudaMemcpyAsync(old, s.u, size_t(T) * H * 2, cudaMemcpyDeviceToDevice, st));
        for (bf16* p : {s.me, s.men, s.mE, s.u}) CK(cudaMemsetAsync(p, 0xff, size_t(T) * H * 2, st));
        for (bf16* p : {s.mhn, s.S, s.xn}) CK(cudaMemsetAsync(p, 0xff, size_t(T) * HH * 2, st));
        hide(s.mhin, T, HH, st);
    }
    front(m, s, T, st);
    if (old) { same(old, s.u, size_t(T) * H, "attention input", T, st, true); CK(cudaFreeAsync(old, st)); }
    mark(2, s, st);
    if (!mtp_kv(m.mtp, state, s, T, st)) qsa_layer(m.mtp.L, state, NL, s, T, st, true, false, false);
    mark(3, s, st, T);
    return true;
}
}

// QE_MTP_KV (default 1 in v14: dcL7, -0.55 ms per full block, 2.7e9 words compared per machine; default 0 with QE_V15=1, where no GPU has compared it): what a prompt chunk of the draft layer keeps is K, V and the raw index key of its tokens: 640 of the 5,248
// columns of its input projection (two ranks). The 4,608 others, queries, gates and index queries, were computed and never read.
// 1: only the 640 are computed, from a copy of their packed rows: same bytes, same exponent base, same escapes, and the split of K
// that the whole matrix has for that row count, so each output is the same chain of operations. 2: today's launches run as well, and
// the columns, then the cache rows written by both, are compared word by word; a difference stops the rank with code 3.
// QE_MTP_KV_FAULT (with 2): 1 = the split that the 640 rows would choose alone (seen on chunks where it differs); 2 = the last row
// of the copy is its neighbour.
// Included by engine.cu before mtp_layers.
static __global__ void k_mtp_kv_cmp(const bf16* a, int lda, const bf16* b, int ldb, int width, int part, unsigned long long* bad) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        if (tile_bits(a[size_t(t)*lda + i]) != tile_bits(b[size_t(t)*ldb + i]))
            atomicMin(bad, (unsigned long long)part << 48 | ((unsigned long long)t*width + i));
}
static const int g_mtp_kv_fault = [] {
    const int f = pf_mode("QE_MTP_KV_FAULT");
    if (f && g_mtp_kv != 2) { fprintf(stderr, "QE_MTP_KV_FAULT needs QE_MTP_KV=2\n"); exit(2); }
    return f;
}();
struct MtpKvRun { unsigned long long chunks = 0, rows = 0, words = 0; bool applied = false; };
static MtpKvRun g_mtp_kv_run;
static int mtp_kv_end() {
    if (g_mtp_kv || g_mtp_kv_run.chunks)
        fprintf(stderr, "rank %d QE_MTP_KV chunks=%llu rows=%llu words=%llu\n", g_rank, g_mtp_kv_run.chunks, g_mtp_kv_run.rows, g_mtp_kv_run.words);
    return check_end(g_rank, "MTP_KV", g_mtp_kv == 2, g_mtp_kv_run.words, "", g_mtp_kv_fault, g_mtp_kv_run.applied);
}
static int mtp_kv_cols() { return NKV()*512; }  // V then K; the index key follows

// The rows of w that the caches need, read back from the card: nothing is packed again.
static PW mtp_kv_copy(const PW& w) {
    const int kv = mtp_kv_cols(), nq = QH()*512, K = w.K, n = kv + IDX_D;
    x12::require(w.rows == nq + kv + IDX_ROWS, "QE_MTP_KV: rows of the draft projection");
    std::vector<int> from(n), rp(w.rows + 1), rq(n + 1, 0);
    for (int i = 0; i < n; ++i) from[i] = i < kv ? nq + i : w.rows - n + i;
    if (g_mtp_kv_fault == 2) --from[n - 1];
    CK(cudaMemcpy(rp.data(), w.rp, rp.size()*4, cudaMemcpyDeviceToHost));
    std::vector<uint32_t> all(std::max(1, rp[w.rows])), es;
    if (rp[w.rows]) CK(cudaMemcpy(all.data(), w.es, size_t(rp[w.rows])*4, cudaMemcpyDeviceToHost));
    uint8_t *sm, *nb; int* r; uint32_t* e;
    CK(cudaMalloc(&sm, size_t(n)*K)); CK(cudaMalloc(&nb, size_t(n)*K/2));
    for (int i = 0; i < n; ++i) {
        CK(cudaMemcpy(sm + size_t(i)*K, w.sm + size_t(from[i])*K, K, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(nb + size_t(i)*(K/2), w.nb + size_t(from[i])*(K/2), K/2, cudaMemcpyDeviceToDevice));
        es.insert(es.end(), all.begin() + rp[from[i]], all.begin() + rp[from[i]+1]);
        rq[i+1] = int(es.size());
    }
    const int apart = (x12::g_pf_heavy || g_hot_path) ? x12::heavy_index(rq, x12::heavy_min) : 0;
    CK(cudaMalloc(&r, rq.size()*4)); CK(cudaMemcpy(r, rq.data(), rq.size()*4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&e, std::max<size_t>(1, es.size())*4)); if (!es.empty()) CK(cudaMemcpy(e, es.data(), es.size()*4, cudaMemcpyHostToDevice));
    g_dev_bytes += size_t(n)*K*3/2 + rq.size()*4 + es.size()*4;
    PW c = w;
    c.sm = sm; c.nb = nb; c.rp = r; c.es = e; c.rows = n; c.dec = nullptr;
    if (apart) x12::heavy_map.emplace(c.rp, std::pair(n, apart));
    fprintf(stderr, "rank %d QE_MTP_KV=%d copy rows=%d escapes=%zu apart=%d\n", g_rank, g_mtp_kv, n, es.size(), apart);
    return c;
}

// Prompt chunks launched as GEMMs only (more than 64 rows): the short ones keep today's launches. False: nothing was launched.
static bool mtp_kv(const MTPW& w, State& state, Scratch& s, int T, cudaStream_t st) {
    if (!g_mtp_kv || T <= 64 || !w.kv.rows || !s.prompt || !g_big_gemm || g_pass || x12::tail_plan) return false;
    const LayerW& L = w.L;
    const int kv = mtp_kv_cols(), n = w.kv.rows, l = NL;
    const bool check = g_mtp_kv == 2;
    bf16 *y = s.gate, *old = nullptr;
    const int p0 = s.h_pos[0], sl = s.h_slot[0], g0 = p0/IDX_R, groups = (p0+T)/IDX_R - g0;
    const size_t row = size_t(sl)*MAXLEN + p0, grp = size_t(sl)*MAXLEN/IDX_R + g0;
    if (check) {
        x12::require(s.nseg == 1, "QE_MTP_KV=2: one sequence per chunk");
        CK(cudaMallocAsync((void**)&y, size_t(T)*n*2, st));
        CK(cudaMallocAsync((void**)&old, size_t(T)*(kv + IDX_D)*2 + size_t(groups)*IDX_D*2, st));
    }
    pmark(nullptr, st);
    KTP("qsa_in");
    for (int m = 0; m < T; m += 1024) {
        const int t = std::min(1024, T - m), whole = x12::dense_split(L.qvk.rows, L.qvk.K, t), own = x12::dense_split(n, w.kv.K, t);
        x12::plan_slices = g_mtp_kv_fault == 1 ? own : whole;
        g_mtp_kv_run.applied |= g_mtp_kv_fault == 2 || (g_mtp_kv_fault == 1 && own != whole);
        x12_gemm_any(w.kv, s.u + size_t(m)*H, H, y + size_t(m)*n, n, t, st);
        x12::plan_slices = 0;
    }
    pmark("qsa_in", st); KTP("qsa_index");
#line 9701
    pdl_launch((k_norm_rope<256>), dim3(NKV(), T), 128, 0, st, y + kv/2, n, 256, state.kv[l], NKV()*512, 512, L.kn, s.rope, s.pos, EPS, true, s.slot, MAXLEN);
    pdl_launch(k_store_v, T, 256, 0, st, y, n, state.kv[l], s.pos, NKV(), s.slot, MAXLEN);
    // k_idx_store reads the raw key behind the index queries of its row
    pdl_launch(k_idx_store, T, IDX_D, 0, st, y + kv - IDX_HQ*IDX_D, n, state.kraw[l], s.pos, s.slot, MAXLEN);
    pdl_launch(k_idx_compress, T, IDX_D, 0, st, state.kraw[l], state.kc[l], s.pos, L.ikn, s.rope, EPS, s.slot, MAXLEN);
    pmark("qsa_index", st);
    ++g_mtp_kv_run.chunks; g_mtp_kv_run.rows += T;
    if (!check) return true;
    // Keep what these launches wrote, run today's over it, compare.
    bf16 *okv = old, *oraw = old + size_t(T)*kv, *okc = oraw + size_t(T)*IDX_D;
    unsigned long long *bad, first;
    CK(cudaMemcpyAsync(okv, state.kv[l] + row*kv, size_t(T)*kv*2, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(oraw, state.kraw[l] + row*IDX_D, size_t(T)*IDX_D*2, cudaMemcpyDeviceToDevice, st));
    if (groups) CK(cudaMemcpyAsync(okc, state.kc[l] + grp*IDX_D, size_t(groups)*IDX_D*2, cudaMemcpyDeviceToDevice, st));
    CK(cudaMallocAsync((void**)&bad, sizeof *bad, st));
    CK(cudaMemsetAsync(bad, 255, sizeof *bad, st));
    qsa_layer(L, state, l, s, T, st, true);
    const int ld = L.qvk.rows, nq = QH()*512;
    k_mtp_kv_cmp<<<T,256,0,st>>>(s.gate + nq, ld, y, n, kv, 0, bad);
    k_mtp_kv_cmp<<<T,IDX_D,0,st>>>(s.gate + ld - IDX_D, ld, y + kv, n, IDX_D, 1, bad);
    k_mtp_kv_cmp<<<T,256,0,st>>>(state.kv[l] + row*kv, kv, okv, kv, kv, 2, bad);
    k_mtp_kv_cmp<<<T,IDX_D,0,st>>>(state.kraw[l] + row*IDX_D, IDX_D, oraw, IDX_D, IDX_D, 3, bad);
    if (groups) k_mtp_kv_cmp<<<groups,IDX_D,0,st>>>(state.kc[l] + grp*IDX_D, IDX_D, okc, IDX_D, IDX_D, 4, bad);
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(&first, bad, sizeof first, cudaMemcpyDeviceToHost, st));
    CK(cudaFreeAsync(bad, st)); CK(cudaFreeAsync(old, st)); CK(cudaFreeAsync(y, st));
    CK(cudaStreamSynchronize(st));
    if (first != ~0ull) {
        static const char* const part[] = {"projected V and K", "projected index key", "cache V and K", "cache index key", "cache compressed key"};
        const int k = int(first >> 48);
        fprintf(stderr, "rank %d QE_MTP_KV chunk=%llu rows=%d pos=%d %s differ, word=%llu\n", g_rank, g_mtp_kv_run.chunks, T, p0,
                k < 5 ? part[k] : "?", first & ((1ull << 48) - 1));
        fflush(stderr); _exit(3);
    }
    g_mtp_kv_run.words += size_t(T)*(kv + IDX_D)*2 + size_t(groups)*IDX_D;
    return true;
}

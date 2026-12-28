// QE_PF_HC_TAIL (default 0): the HC mixers of a prompt tail (QE_PF_HC_TAIL_MIN..1023 rows) shared between the two ranks, as
// those of a full block already are. Eager TP2 prompts only. One owner per row, including odd and joined tails.
//   1  mixers and combines on the rank's own rows, then u gathered
//   2  and the attention and MoE sums of a tail go to the owner of each row only (block overlap path)
// Same bits: every launch keeps the K plan of the logical row count (x12::tail_plan). Only rows move between the ranks.
#pragma once
#pragma push_macro("PDL_LINE_OFS")
#undef PDL_LINE_OFS
#define PDL_LINE_OFS 170000

static int tail_option(const char* key, int def, int lo, int hi) {
    const char* p = getenv(key);
    if (!p) return def;
    char* end;
    long v = strtol(p, &end, 10);
    if (end != p && !*end && v >= lo && v <= hi) return int(v);
    fprintf(stderr, "%s must be %d..%d\n", key, lo, hi);
    exit(2);
}
static int g_pf_hc_tail = tail_option("QE_PF_HC_TAIL", 0, 0, 2);
static const int tail_min = tail_option("QE_PF_HC_TAIL_MIN", 256, 129, 1023);
static const int tail_check = tail_option("QE_PF_HC_TAIL_CHECK", 0, 0, 1);
static const int tail_fault = tail_option("QE_PF_HC_TAIL_FAULT", 0, 0, 4);
static unsigned long long tail_mixers, tail_words, tail_expected;
static bool tail_applied;
static float* tail_copy[2][PF_BLOCKS];  // check only: this rank's sums of every row, before the exchange

static int prefill_chunk();
static const char* tail_refused() {
    if (g_world != 2 || g_no_comm || !g_exchange || !g_hc_rows)
        return "needs TP2, communication, QE_EXCHANGE=1 and QE_HC_ROWS=1";
    if (prefill_chunk() < tail_min) return "needs QE_PREFILL_CHUNK >= QE_PF_HC_TAIL_MIN";
    if (g_gemm_rows >= tail_min) return "needs QE_GEMM_ROWS below QE_PF_HC_TAIL_MIN";
    if (pf_own == 2) return "does not go with QE_PF_SHARED_OWN=2, which reads the sums of every row";
    const char* p = getenv("NCCL_LAUNCH_ORDER_IMPLICIT");
    if (p && strcmp(p, "1")) return "needs NCCL_LAUNCH_ORDER_IMPLICIT=1";
    return nullptr;
}
static bool tail_config() {
    const char* why = tail_fault && !tail_check ? "FAULT needs QE_PF_HC_TAIL_CHECK=1"
        : tail_check && !g_pf_hc_tail ? "CHECK needs QE_PF_HC_TAIL=1"
        : tail_fault == 4 && g_pf_hc_tail != 2 ? "FAULT 4 needs QE_PF_HC_TAIL=2"
        : g_pf_hc_tail ? tail_refused() : nullptr;
    if (why && !tail_check && !tail_fault && defaults::given_up(g_rank, "QE_PF_HC_TAIL", why)) { g_pf_hc_tail = 0; return true; }
    if (why) fprintf(stderr, "QE_PF_HC_TAIL refused: %s\n", why);
    return !why;
}
static int tail_end() {
    if (tail_mixers) fprintf(stderr, "rank %d PF_HC_TAIL mixers=%llu words=%llu\n", g_rank, tail_mixers, tail_words);
    return check_end(g_rank, "PF_HC_TAIL", tail_check, tail_words,
                     tail_words == tail_expected ? "" : "incomplete mixer", tail_fault, tail_applied);
}

// Check both ranks before either can start the next consumer.
static void tail_match(bf16* a, bf16* b, int rows, int ld, cudaStream_t st, const char* what, bool count = true) {
    using U = unsigned long long;
    static U* d = nullptr;
    if (!d) d = dalloc<U>(4);
    U h[4], *mine = d + 2*g_rank;
    CK(cudaMemsetAsync(mine, 0, 2*sizeof(U), st));
    pdl_launch(k_hcp_match, pad_grid(ld, rows), 256, 0, st, (const unsigned short*)a, ld, (const unsigned short*)b, ld, mine, 1);
    NC(ncclAllGather(mine, d, 2*sizeof(U), ncclUint8, g_comm, st));
    CK(cudaMemcpyAsync(h, d, sizeof h, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    for (int r = 0; r < 2; ++r) if (h[2*r] != U(rows)*ld || h[2*r+1]) {
        fprintf(stderr, "rank %d PF_HC_TAIL check FAILED %s rank=%d rows=%d words=%llu bad=%llu\n",
                g_rank, what, r, rows, h[2*r], h[2*r+1]);
        fflush(stderr); _exit(3);
    }
    if (count) tail_words += h[2*g_rank];
}

// The sums of a tail on g_cs: each rank receives and adds its own rows only.
static void tail_sums(int kind, int j, float* buf, float* r, size_t n, float* sh) {
    const int ld = kind && !sh ? 2*H : H, rows = int(n/ld), cut = tail_half[j];
    x12::require(size_t(rows)*ld == n && cut == rows/2, "HC tail: rows of a sum");
    const size_t own = size_t(g_rank ? rows-cut : cut)*ld, mine = g_rank ? size_t(cut)*ld : 0, other = g_rank ? 0 : own;
    int plane = 0;
    for (float* p : {buf, sh}) {
        if (!p) continue;
        if (float* c = tail_copy[kind][j]) CK(cudaMemcpyAsync(c + plane++*n, p, n*4, cudaMemcpyDeviceToDevice, g_cs));
        NC(ncclGroupStart());
        NC(ncclSend(p + other, n - own, ncclFloat, 1-g_rank, g_comm2, g_cs));
        NC(ncclRecv(r, own, ncclFloat, 1-g_rank, g_comm2, g_cs));
        NC(ncclGroupEnd());
        size_t add = own;
        if (tail_fault == 4 && !tail_applied && p == (sh ? sh : buf)) {  // the last own row keeps this rank's part alone
            add -= ld; tail_applied = true;
            fprintf(stderr, "rank %d PF_HC_TAIL FAULT 4 applied rows=%d kind=%d\n", g_rank, rows, kind);
        }
        k_add_f32<<<unsigned((add+255)/256), 256, 0, g_cs>>>(p + mine, r, add);
        CK(cudaGetLastError());
    }
}

struct HcTail {
    int rows = 0, plan = 0, cut = 0, block = -1;
    bf16* mem = nullptr;
    cudaStream_t st = nullptr;
    bool shadow = false, reset = true, final_mix = false;
    HcTail() = default;
    HcTail(const HcTail&) = delete;
    HcTail& operator=(const HcTail&) = delete;
    // j: block of the overlap path, -1 for a prompt that runs alone.
    bool init(const Scratch& b, int n, cudaStream_t stream, int j = -1) {
        if (!g_pf_hc_tail || !b.prompt || n >= 1024 || x12::plan_rows(n) < tail_min) return false;
        rows = n; plan = x12::plan_rows(n); cut = n/2; st = stream;
        if (plan > n) return rows = 0, false;  // only an injected plan (QE_COMMON_FAULT=1)
        x12::require(g_big_gemm && !g_cap && !g_capture_rx, "HC tail: expected eager dense prompt");
        if (tail_check) {
            const size_t bytes = size_t(n)*(4*HH + HC_DI + HC_R + H)*sizeof(bf16) + size_t(n)*3*H*sizeof(float);
            CK(cudaMallocAsync(reinterpret_cast<void**>(&mem), bytes, st));
        }
        if (j >= 0 && g_pf_hc_tail == 2) {
            block = j; tail_half[j] = cut;
            if (mem) { tail_copy[0][j] = reinterpret_cast<float*>(mem); tail_copy[1][j] = tail_copy[0][j] + size_t(n)*H; }
        }
        return true;
    }
    ~HcTail() {
        if (block >= 0) { tail_half[block] = 0; tail_copy[0][block] = tail_copy[1][block] = nullptr; }
        if (mem) CK(cudaFreeAsync(mem, st));
    }
    int first() const { return g_rank ? cut : 0; }
    int owned() const { return g_rank ? rows-cut : cut; }
    // Check only: S of every row, put together after each combine. S itself keeps the peer's rows stale until expose(), as in production.
    bf16* joined() const { return mem + size_t(rows)*6*H; }
    Scratch reference(const Scratch& b) const {
        Scratch r = b;
        // The two sums of init() come first (fp32). d is last: its stride is not a multiple of 16 bytes.
        r.S = joined() + rows*HH; r.xn = r.S + rows*HH; r.low = r.xn + rows*HH;
        r.g = r.low + rows*HC_R; r.u = r.g + rows*HH; r.d = r.u + rows*H;
        return r;
    }
    void gather(bf16* p, int ld, bool async = false, int omit = 0) const {
        // RX takes equal halves only. Keep its sequence and done counter on st.
        const size_t words = size_t(cut)*ld/2;
        if (!async && !omit && rows == 2*cut && g_rx && words <= RX_SLOT_FLOATS) {
            x12::require(g_defer_kind < 0 && !(words & 3), "HC tail: unsafe RX");
            return allreduce(reinterpret_cast<float*>(p), words, st, GATHER_HC);
        }
        NC(ncclGroupStart());
        hc_send_recv(p, size_t(cut)*ld - omit, p + cut*ld, size_t(rows-cut)*ld,
                     async ? g_cs : st, async ? g_comm2 : g_comm);
        NC(ncclGroupEnd());
    }
    // Same tile and slice rules as launch_dense for the HC down matrix.
    static int slices(int n, int cols) {
        int tiles = ((cols+31)/32)*((n+127)/128);
        return std::min(16, (192+tiles-1)/tiles);
    }
    void start(const HCW& w, Scratch& b, bool ready, int j = -1) {
        int local_plan = plan;
        if (mem) {
            Scratch r = reference(b);
            // At embedding and after PLE both ranks have a new complete S.
            if (reset) CK(cudaMemcpyAsync(r.S, b.S, size_t(rows)*HH*2, cudaMemcpyDeviceToDevice, st));
            reset = false; final_mix = !w.inj;
            TailView view(rows, plan, true);
            hc_mix_ref(w, r, rows, st, ready, false);
            tail_expected += size_t(rows)*(H + HH);
        }
        int n = owned(), omit = 0;
        if (mem && tail_fault && tail_fault < 4 && !tail_applied) {
            if (tail_fault == 2) {
                int k = slices(plan, w.down.rows);
                if ((cut > 64 && slices(cut, w.down.rows) != k) || slices(rows-cut, w.down.rows) != k) {
                    if (n > 64) local_plan = n;
                    tail_applied = true;
                }
            } else {
                // Leave a known wrong word in the missing row or receive block.
                if (tail_fault == 1 && !g_rank) --n;
                if (tail_fault == 3) omit = 256;
                if (g_rank == int(omit != 0)) {
                    int i = cut*H - (omit ? omit : H);
                    CK(cudaMemcpyAsync(b.u+i, reference(b).u+i, 2, cudaMemcpyDeviceToDevice, st));
                    pdl_launch(k_hcp_flip, 1, 1, 0, st, (unsigned short*)(b.u+i));
                }
                tail_applied = true;
            }
            if (tail_applied) fprintf(stderr, "rank %d PF_HC_TAIL FAULT %d applied rows=%d plan=%d local=%d\n",
                                      g_rank, tail_fault, rows, plan, n);
        }
        Scratch h = rows_view(b, first(), n, b.seg);
        {
            TailView view(n, local_plan, false, local_plan != plan);
            hc_mix_local(w, h, n, st, ready, false);
        }
        ++tail_mixers;
        shadow = j >= 0 && g_pf_u_pipe == 2 && !mem;
        if (shadow) CK(cudaMemcpyAsync(h.a, h.u, size_t(n)*H*2, cudaMemcpyDeviceToDevice, st));
        if (j >= 0) {
            pass_event(g_ev_go[2][j]); pass_event(g_ev_rx[2][j]);
            CK(cudaEventRecord(g_ev_go[2][j], st));
            CK(cudaStreamWaitEvent(g_cs, g_ev_go[2][j], 0));
        }
        gather(b.u, H, j >= 0, omit);
        if (j >= 0) CK(cudaEventRecord(g_ev_rx[2][j], g_cs));
        else finish(b);
    }
    void finish(Scratch& b, int j = -1) {
        if (j >= 0) rx_wait(2, j, st);
        if (shadow) {
            gather(b.a, H);
            tail_match(b.u, b.a, rows, H, st, "U_PIPE", false);
        }
        if (mem) {
            Scratch r = reference(b);
            tail_match(b.u, r.u, rows, H, st, "u");
            if (final_mix) tail_match(b.S, r.S, rows, HH, st, "S");
        }
    }
    void combine(Scratch& s, bool expert, const HCW& next, int base = 0, int plane = 0) {
        hc_combine(s, owned(), expert, next, st, base + first(), plane);
        bf16* S = s.S + size_t(base)*HH;
        if (mem) {
            Scratch r = reference(s);
            r.af += size_t(base)*H;
            if (expert) {
                r.ex += size_t(base)*(plane ? H : 2*H);
                r.gam_p += size_t(base)*s.ld_gam;
            }
            if (block >= 0) {  // today's exchange of every row, from the copy
                float* c = tail_copy[expert][block];
                const size_t n = size_t(rows)*(expert ? 2*H : H);
                reserve_xbuf(n, st);
                peer_add(c, g_xbuf, n, false, g_comm, st);
                (expert ? r.ex : r.af) = c;
                if (plane) plane = rows;
            }
            hc_combine(r, rows, expert, next, st, 0, plane);
            const size_t at = size_t(first())*HH;
            CK(cudaMemcpyAsync(joined() + at, S + at, size_t(owned())*HH*2, cudaMemcpyDeviceToDevice, st));
            gather(joined(), HH);
            tail_match(joined(), r.S, rows, HH, st, "S");
        }
    }
    void expose(Scratch& b, bool last) {
        reset = !last;
        gather(b.S, HH);
        if (mem) tail_match(b.S, reference(b).S, rows, HH, st, "S gathered", false);
        if (last && b.no_out && g_fuse_norm) {
            gather(b.xn, HH);
            if (mem) tail_match(b.xn, reference(b).xn, rows, HH, st, "xn", false);
        }
    }
};
#pragma pop_macro("PDL_LINE_OFS")

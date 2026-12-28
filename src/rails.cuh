// QE_RDMA_RAILS=2 (default 1): a packet of the direct exchange of at least QE_RDMA_RAILS_MIN KiB (default 64) crosses on both PCIe
// functions of the network card, half on each. One function carries 109 Gbit/s, the two together 196 (METHODES 9.2).
//
// Only the transport changes: same slots, same flag word, same kernels, same additions, hence the same words.
//   sender     its proxy posts the first half and a flag on the queue pair of the first function, the rest and a flag on that of the
//              second one. The flags go to two words that the GPU never reads.
//   receiver   its proxy waits for both words, then raises the flag that the GPU polls. RDMA orders the writes of one queue pair
//              only: a single flag would say nothing about the other half. The GPU still reads one flag (a second read by every
//              block costs 3 to 9 us per exchange, see the top of rdma.cuh).
// The receiver takes either form at any time, so each rank could choose alone; the choice is made when the exchange is launched
// (RxItem::two), which lets it alternate from one step to the next (QE_HOT_OPTIONS).
// Second function: QE_RDMA_DEV2, else the first entry of NCCL_IB_HCA that is not the first function. When it is missing, cannot be set
// up or fails the self-test, both ranks keep one function and say so. In service its loss is fatal on both ranks, like that of the first one.
// QE_RDMA_RAILS_CHECK=1 (test): the sender adds a digest of the slot. The flag is raised as in production; right after k_rx, on the same stream,
// k_rails_check reads both slots again: the result of k_rx must be what they give, and the peer's slot must have the digest. A half that
// arrives after k_rx breaks the first, a half that is still not there breaks the second. Code 3. Not with QE_GRAPH_RX=1.
// QE_RDMA_RAILS_FAULT (test): 1 the end of the second half is not sent, 2 the flag is raised after the first half alone (both seen by the
// check), 3 rank 1 refuses the self-test with two functions, 4 rank 1 loses its second queue pair at its first exchange in service, 5 to 7 one
// bit of a result is changed between k_rx and the check, as if k_rx had read a word too early (5 a sum, 6 rows of the peer, 7 drained late).
#pragma once
static int rails_setting(const char* name, int dflt, int lo, int hi) {
    const char* p = getenv(name); if (!p) return dflt;
    char* end; const long v = strtol(p, &end, 10);
    if (end == p || *end || v < lo || v > hi) { fprintf(stderr, "%s must be %d to %d\n", name, lo, hi); exit(2); }
    return int(v);
}
static int g_rails = rails_setting("QE_RDMA_RAILS", 1, 1, 2), g_rails_min = rails_setting("QE_RDMA_RAILS_MIN", 64, 16, 2560);
static const int rails_check = rails_setting("QE_RDMA_RAILS_CHECK", 0, 0, 1);
static const int rails_fault = [] {
    const int f = rails_setting("QE_RDMA_RAILS_FAULT", 0, 0, 7);
    if ((f || rails_check) && g_rails != 2) { fprintf(stderr, "QE_RDMA_RAILS_CHECK and QE_RDMA_RAILS_FAULT need QE_RDMA_RAILS=2\n"); exit(2); }
    if (rails_check && (getenv("QE_FUSE_AB") || (getenv("QE_GRAPH_RX") && atoi(getenv("QE_GRAPH_RX"))))) { fprintf(stderr, "QE_RDMA_RAILS_CHECK needs QE_GRAPH_RX=0 and no QE_FUSE_AB\n"); exit(2); }
    if ((f == 1 || f == 2 || f >= 5) && !rails_check) { fprintf(stderr, "QE_RDMA_RAILS_FAULT=1, 2 and 5 to 7 need QE_RDMA_RAILS_CHECK=1\n"); exit(2); }
    return f;
}();
static bool g_rails_up = false;                    // the second function is connected
static unsigned long long g_rails_sent = 0;        // exchanges launched on two functions, self-test left out
// Check, by form: 0 sums and compact blocks, 1 rows of the peer (rx_sum<+-1>), 2 any exchange drained late (Phase 2).
static bool rails_split[RX_SLOTS];                 // the last exchange of the slot was launched on two functions
static unsigned long long rails_due[3], rails_mine[3];  // in service: launches of the check, and those whose exchange this rank sent on two functions
static bool rails_alone = false;                   // tests only: each rank chooses on its own (in the engine both choose the same)
static uint32_t rails_tested[6];                   // st[9..11] and st[15..17] after the self-test
static std::atomic<bool> rails_applied{false};
static bool rx_two(size_t n) {
    if (g_rails != 2 || !g_rails_up || n * 4 < size_t(g_rails_min) * 1024) return false;
    g_rails_sent += g_rx_phase.load(std::memory_order_relaxed) != 1;
    return true;
}

struct Rail2 {
    ibv_context* ctx; ibv_pd* pd; ibv_cq* cq; ibv_qp* qp; ibv_mr *mr_sb, *mr_rb, *mr_fl;
    RxInfo peer; std::string dev; long posted; uint64_t raised[RX_SLOTS];
};
static Rail2 g_rail2{};
// In the page of the flags, one cache line or more apart: the flags of the first and of the second half, then the digests of the check.
constexpr int RAIL_WORDS = 64;
static_assert(RX_SLOTS <= 8 && 4 * RAIL_WORDS * sizeof(uint64_t) <= 4096);
static volatile uint64_t* rails_word(int part, int slot) { return g_rx_fl + (part + 1) * RAIL_WORDS + slot; }
static void rails_fence() {
#ifdef __aarch64__
    asm volatile("dmb osh" ::: "memory");  // the writes of the card are in the outer shareable domain
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}
// Sum over the 64-bit words, each mixed with its place: the same on the host and by any number of threads.
static __host__ __device__ __forceinline__ unsigned long long rails_mix(unsigned long long w, unsigned long long i) {
    w = (w ^ (i + 1) * 0x9E3779B97F4A7C15ull) * 0xBF58476D1CE4E5B9ull; return w ^ w >> 31;
}
static unsigned long long rails_digest(const float* p, size_t n) {
    typedef uint64_t __attribute__((may_alias)) Word;
    const Word* w = reinterpret_cast<const Word*>(p); unsigned long long d = 0;
    for (size_t i = 0; i < n / 2; i++) d += rails_mix(w[i], i);
    return d;
}
// Test only. buf, n, fmt, Parts: as given to k_rx just before; sb, rb: the two slots; fl: the flag of the slot (the words of rails_word follow it).
// st[8]: a difference, st[9..11]: exchanges compared, by form, st[12..14]: seq, float4 that differ in the result, whether the digest differs,
// st[15..17]: exchanges that the peer sent whole, by form (their result is compared too), st[18]: fault 5 to 7 applied, st[19]: form of the difference.
template<int Parts>
__global__ void k_rails_check(float* buf, int n, int fmt, const float* sb, const float* rb, const volatile uint64_t* fl, uint64_t seq, volatile uint32_t* st, int form, bool spoil) {
    __shared__ unsigned long long sum; __shared__ unsigned bad; __shared__ bool split, reused;
    if (!threadIdx.x) { sum = 0; bad = 0; const uint64_t w = fl[RAIL_WORDS]; split = w == RX_WORD(seq, fmt, n); reused = w >> 24 > seq;
        if (split && spoil) { reinterpret_cast<uint4*>(buf)[Parts * (n / 4)].x ^= 1; st[18] = 1; } }  // fault 5 to 7
    __syncthreads();
    const int n4 = n / 4; int nsum4 = fmt == RX_FMT_MOE8 ? (n - 4) / 20 : n4;  // as in k_rx
    if (fmt == RX_FMT_MOEC) { nsum4 = 0; for (int t = 1; t <= 64; t++) if (rx_moec_n(t) == n) nsum4 = t * H / 4; }
    const uint4 *b4 = reinterpret_cast<const uint4*>(buf), *s4 = reinterpret_cast<const uint4*>(sb), *r4 = reinterpret_cast<const uint4*>(rb);
    unsigned long long d = 0; unsigned wrong = 0;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const uint4 c = r4[i]; uint4 x = c; int at = i;
        d += rails_mix((unsigned long long)c.y << 32 | c.x, 2ull * i) + rails_mix((unsigned long long)c.w << 32 | c.z, 2ull * i + 1);
        if constexpr (Parts != 0) at = Parts * n4 + i;
        else if (i >= nsum4 && fmt == RX_FMT_MOEC) at = n4 + (i - nsum4);
        else {
            const uint4 a = s4[i];
            if (i >= nsum4) x = make_uint4(a.x | c.x, a.y | c.y, a.z | c.z, a.w | c.w);
            else { const float4 p = reinterpret_cast<const float4*>(sb)[i], q = reinterpret_cast<const float4*>(rb)[i];
                x = make_uint4(__float_as_uint(p.x + q.x), __float_as_uint(p.y + q.y), __float_as_uint(p.z + q.z), __float_as_uint(p.w + q.w)); }
        }
        const uint4 y = b4[at]; wrong += x.x != y.x || x.y != y.y || x.z != y.z || x.w != y.w;
    }
    atomicAdd(&sum, d); atomicAdd(&bad, wrong);
    __syncthreads();
    if (threadIdx.x) return;
    const int count = (split ? 9 : 15) + form; st[count] = st[count] + 1;
    const bool other = reused || (split && sum != fl[3 * RAIL_WORDS]);  // reused: the peer already writes its next exchange into the slot
    if ((bad || other) && !st[8]) { st[12] = (unsigned)seq; st[13] = bad; st[14] = other; st[19] = form; __threadfence_system(); st[8] = 1; }
    __threadfence_system();
}
static const char* const rails_form[] = {"sums", "rows of the peer", "drained late"};
// Any thread: the difference that k_rails_check has seen, if any.
static void rails_verdict() {
    if (!rails_check || !g_rx_st || !g_rx_st[8]) return;
    if (g_rx_phase.load() == 1) return rx_fail("exchange %u: the two halves are not what the peer sent, or the flag came before them", g_rx_st[12]);
    fprintf(stderr, "rank %d QE_RDMA_RAILS_CHECK FAILED: exchange %u (%s): %u float4 of the result differ, the received slot is %s\n", g_rank, g_rx_st[12], rails_form[g_rx_st[19]], g_rx_st[13],
            g_rx_st[14] ? "not what the peer sent" : "what the peer sent: it was read too early");
    fflush(stderr); _exit(3);
}

// Proxy: raises the flag of every slot whose two halves are there.
static void rails_poll() {
    for (int s = 0; s < RX_SLOTS; s++) {
        const uint64_t a = *rails_word(0, s);
        if (a == g_rail2.raised[s]) continue;
        if (*rails_word(1, s) != a) {
            if (rails_fault != 2 || g_rx_phase.load() != 2) continue;
            rails_applied = true;
        }
        if (g_rx_bad.load(std::memory_order_relaxed)) return;  // the flags hold RX_RELEASE
        rails_fence();
        g_rx_fl[s] = g_rail2.raised[s] = a;
    }
}
// Proxy: one half and its flag. The digest goes before the flag of the first half, on the same queue pair.
static bool rails_post(int part, int slot, size_t from, size_t bytes, uint64_t word, const unsigned long long* digest, bool signal) {
    ibv_qp* qp = part ? g_rail2.qp : g_rx_qp; const RxInfo& to = part ? g_rail2.peer : g_rx_peer;
    const size_t off = size_t(slot) * RX_STRIDE * 4 + from;
    ibv_sge sd{(uint64_t)g_rx_sb + off, (uint32_t)bytes, (part ? g_rail2.mr_sb : g_rx_mr_sb)->lkey}, sc{(uint64_t)digest, 8u, 0}, sf{(uint64_t)&word, 8u, 0};
    ibv_send_wr wd{}, wc{}, wf{}, *bad = nullptr;
    auto set = [&](ibv_send_wr& w, ibv_sge& s, uint64_t addr, uint32_t rkey, ibv_send_wr* next, unsigned flags) {
        w.wr_id = part + 1; w.sg_list = &s; w.num_sge = 1; w.opcode = IBV_WR_RDMA_WRITE; w.next = next; w.send_flags = flags;
        w.wr.rdma.remote_addr = addr; w.wr.rdma.rkey = rkey;
    };
    const auto at = [&](int p) { return to.fl + uint64_t((p + 1) * RAIL_WORDS + slot) * 8; };
    set(wd, sd, to.rb + off, to.rkey_rb, digest ? &wc : &wf, 0);
    set(wc, sc, at(2), to.rkey_fl, &wf, IBV_SEND_INLINE);
    set(wf, sf, at(part), to.rkey_fl, nullptr, IBV_SEND_INLINE | (signal ? IBV_SEND_SIGNALED : 0));
    const int r = ibv_post_send(qp, &wd, &bad);
    if (r) rx_fail("RDMA ibv_post_send failed on function %d (%d)", part + 1, r);
    return !r;
}
// Whole MTUs in the first half. `posted`: exchanges sent by the first queue pair, which asks for one completion in 64.
static bool rails_send(int slot, uint32_t n, uint64_t word, long& posted) {
    const size_t bytes = size_t(n) * 4, cut = bytes / 2 & ~size_t(4095);
    const bool served = g_rx_phase.load(std::memory_order_relaxed) == 2;
    size_t rest = bytes - cut; unsigned long long digest = 0;
    if (rails_check) { rails_fence(); digest = rails_digest(g_rx_sb + size_t(slot) * RX_STRIDE, n); }
    if (served && rails_fault == 1) { rest -= 4096; rails_applied = true; }
    if (served && rails_fault == 4 && g_rank == 1 && !rails_applied.exchange(true)) {
        ibv_qp_attr a{}; a.qp_state = IBV_QPS_ERR;
        fprintf(stderr, "rank %d QE_RDMA_RAILS_FAULT 4: second queue pair in error (rc %d)\n", g_rank, ibv_modify_qp(g_rail2.qp, &a, IBV_QP_STATE));
    }
    if (!rails_post(0, slot, 0, cut, word, rails_check ? &digest : nullptr, ++posted % 64 == 0)) return false;
    if (served && rails_fault == 2) usleep(2000);
    return rails_post(1, slot, cut, rest, word, nullptr, ++g_rail2.posted % 64 == 0);
}
// Proxy: completions of both queue pairs, also while it waits for the GPU: a function that is lost must not go unseen until the time-out.
static bool rails_done() {
    ibv_wc wc[32];
    for (int f = 0; f < 2; f++) {
        const int nc = ibv_poll_cq(f ? g_rail2.cq : g_rx_cq, 32, wc);
        if (nc < 0) { rx_fail("RDMA ibv_poll_cq failed on function %d", f + 1); return false; }
        for (int i = 0; i < nc; i++) if (wc[i].status != IBV_WC_SUCCESS) {
            rx_fail("RDMA completion error on function %d: %s (link down or peer rank gone)", f + 1, ibv_wc_status_str(wc[i].status)); return false;
        }
    }
    return true;
}
// For the time-out message: which half is missing. "" when the exchange was not split.
static const char* rails_missing(int slot, uint64_t seq) {
    if (!g_rails_up) return "";
    const bool a = *rails_word(0, slot) >> 24 == seq, b = *rails_word(1, slot) >> 24 == seq;
    return a == b ? "" : a ? "; its half on the second function is missing" : "; its half on the first function is missing";
}

// Set-up, once the first queue pair is connected on both ranks (rdma.cuh has the shared steps).
static bool rx_queue(const std::string& dev, int port, const char* name, ibv_context*& ctx, ibv_pd*& pd, ibv_cq*& cq, ibv_qp*& qp, uint32_t& mtu, char* why, size_t wn);
static bool rx_gid(ibv_context* ctx, const std::string& dev, int port, int& gidx, ibv_gid& gid, char* why, size_t wn);
static bool rx_connect(ibv_qp* qp, const RxInfo& me, const RxInfo& peer, int gidx, int port, char* why, size_t wn);
static void rx_swap(const RxInfo& me, RxInfo (&all)[2]);
static bool rx_both(bool ok);
static void rails_device(const std::string& first, std::string& dev, int& port) {
    port = 1; dev = "";
    if (const char* d = getenv("QE_RDMA_DEV2")) if (*d) { dev = d; return; }
    const char* h = getenv("NCCL_IB_HCA"); if (!h) return;
    std::string s(h); if (!s.empty() && s[0] == '=') s.erase(0, 1);
    if (s.empty() || s[0] == '^') return;
    for (size_t at = 0; at <= s.size();) {
        const size_t e = std::min(s.find(',', at), s.size()); std::string d = s.substr(at, e - at); at = e + 1;
        const size_t c = d.find(':'); const int p = c == std::string::npos ? 1 : atoi(d.c_str() + c + 1); d = d.substr(0, c);
        if (!d.empty() && d != first) { dev = d; port = p > 0 ? p : 1; return; }
    }
}
static void rails_close() {
    g_rails_up = false; Rail2& r = g_rail2;
    if (r.qp) ibv_destroy_qp(r.qp);
    for (ibv_mr* m : {r.mr_sb, r.mr_rb, r.mr_fl}) if (m) ibv_dereg_mr(m);
    if (r.cq) ibv_destroy_cq(r.cq);
    if (r.pd) ibv_dealloc_pd(r.pd);
    if (r.ctx) ibv_close_device(r.ctx);
    r = Rail2{};
}
static bool rails_local(const std::string& first, RxInfo& me, int& gidx, int& port, char* why, size_t wn) {
    Rail2& r = g_rail2; ibv_gid gid{}; gidx = -1;
    rails_device(first, r.dev, port);
    if (r.dev.empty() || r.dev == first) { snprintf(why, wn, "no second device: set QE_RDMA_DEV2 or name two in NCCL_IB_HCA"); return false; }
    if (!rx_queue(r.dev, port, "QE_RDMA_DEV2", r.ctx, r.pd, r.cq, r.qp, me.mtu, why, wn)) return false;
    const size_t bytes = size_t(RX_SLOTS) * RX_STRIDE * 4; uint64_t* fl = const_cast<uint64_t*>(g_rx_fl);
    r.mr_sb = ibv_reg_mr(r.pd, g_rx_sb, bytes, IBV_ACCESS_LOCAL_WRITE);
    r.mr_rb = ibv_reg_mr(r.pd, g_rx_rb, bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    r.mr_fl = ibv_reg_mr(r.pd, fl, 4096, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (!r.mr_sb || !r.mr_rb || !r.mr_fl) { snprintf(why, wn, "%s: ibv_reg_mr failed (%s; memlock limit?)", r.dev.c_str(), strerror(errno)); return false; }
    if (!rx_gid(r.ctx, r.dev, port, gidx, gid, why, wn)) return false;
    me.qpn = r.qp->qp_num; me.psn = 0x2234 + g_rank; me.rkey_rb = r.mr_rb->rkey; me.rkey_fl = r.mr_fl->rkey;
    me.rb = (uint64_t)g_rx_rb; me.fl = (uint64_t)fl; memcpy(me.gid, gid.raw, 16);
    return true;
}
// Both ranks keep one function. The reason is known to one of them only.
static void rails_give_up(const char* why) {
    rails_close(); g_rails = 1;
    fprintf(stderr, "rank %d QE_RDMA_RAILS HAS NO EFFECT: %s; both ranks keep one function\n", g_rank, why);
}
static void rails_setup(const std::string& first) {
    if (g_rails != 2) return;
    char why[512] = "the other rank could not set it up (see its log)"; int gidx, port; RxInfo me{}, all[2];
    me.ok = rails_local(first, me, gidx, port, why, sizeof why);
    rx_swap(me, all); g_rail2.peer = all[1 - g_rank];
    if (!all[0].ok || !all[1].ok) return rails_give_up(why);
    if (!rx_both(rx_connect(g_rail2.qp, me, g_rail2.peer, gidx, port, why, sizeof why))) return rails_give_up(why);
    g_rails_up = true;
    fprintf(stderr, "rank %d: second function %s port %d, gid %d, path MTU %d\n", g_rank, g_rail2.dev.c_str(), port, gidx,
            128 << std::min<uint32_t>({me.mtu, g_rail2.peer.mtu, (uint32_t)IBV_MTU_4096}));
}
// Fault 3 has no code of its own when the engine then serves on one function. Never on two (or on NCCL): code 4.
static int rails_end() {
    if (rails_check && g_rx_st) { CK(cudaDeviceSynchronize()); rails_verdict(); }
    if (g_rails == 2 || g_rails_sent)
        fprintf(stderr, "rank %d QE_RDMA_RAILS=%d min=%d KiB sent on two functions=%llu%s\n", g_rank, g_rails, g_rails_min, g_rails_sent, g_rails_sent ? "" : " HAS NO EFFECT");
    if (rails_check && g_rx_st && rails_fault >= 5) rails_applied = g_rx_st[18] != 0;
    const bool refused = rails_fault == 3 && rails_applied && g_rx && !g_rails_up;
    unsigned long long compared = 0; std::string idle;  // every launch of the check must have ended, and every exchange sent on two functions must have had one
    if (rails_check && g_rx_st) for (int f = 0; f < 3; f++) {
        const unsigned long long n = g_rx_st[9 + f] - rails_tested[f], whole = g_rx_st[15 + f] - rails_tested[3 + f]; compared += n;
        fprintf(stderr, "rank %d QE_RDMA_RAILS_CHECK %s: %llu compared, %llu sent whole by the peer, of %llu\n", g_rank, rails_form[f], n, whole, rails_due[f]);
        if (n + whole != rails_due[f] || (!rails_alone && n != rails_mine[f])) idle += std::string(idle.empty() ? "" : ", ") + "some " + rails_form[f];
    }
    if (rails_check && rails_mine[0] + rails_mine[1] + rails_mine[2] != g_rails_sent) idle += std::string(idle.empty() ? "" : ", ") + "some exchanges sent on two functions";
    return check_end(g_rank, "RDMA_RAILS", rails_check || (rails_fault && !refused), compared, idle, refused ? 0 : rails_fault, rails_applied);
}

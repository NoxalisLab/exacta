// QE_PASS_TRACE=N (default 0): one line per prompt pass (PASS) and one every N decode steps (NETWAIT; 1 = every 25 steps).
//   gpu_ms   from the first to the last launch of the pass on the compute stream
//   wait_ms  part of it that the compute stream spent waiting for a block exchange (attention, MoE and u of the overlap path)
//   moe0_wait_ms  part of wait_ms spent waiting for MoE block 0
//   host_ms  duration of the call on the host; it returns before the GPU has finished
//   rdma_ms, NETWAIT wait_ms  RDMA exchanges only, seen by the proxy thread: from the word of this GPU to the flag of the peer.
//            The peer's delay counts too. NCCL exchanges are not in it.
#pragma once
#include <memory>

namespace pass_trace {
using U = unsigned long long;
static int period;
static void configure() {
    const char* p = getenv("QE_PASS_TRACE");
    if (!p) return;
    char* end;
    long n = strtol(p, &end, 10);
    if (end == p || *end || n < 0 || n > 1000000) { fprintf(stderr, "QE_PASS_TRACE must be 0 (off), 1 (every 25 steps) or a number of steps\n"); exit(2); }
    period = n == 1 ? 25 : int(n);
}
static U now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// One writer (proxy). Publish cumulative totals by wire sequence.
struct Meter {
    struct Mark { std::atomic<U> tag{0}, ns{0}, bytes{0}; };
    Mark marks[4 * RX_Q];
    U done = 0, sent = 0, ns = 0, bytes = 0;
    U start[RX_SLOTS], size[RX_SLOTS];

    void poll() {
        while (done < sent) {
            U seq = done + 1, slot = seq % RX_SLOTS;
            if ((g_rx_fl[slot] >> 24) < seq) break;
            if (start[slot]) ns += now_ns() - start[slot];
            bytes += size[slot];
            Mark& m = marks[seq % (4 * RX_Q)];
            m.tag = 2 * seq - 1;
            m.ns = ns;
            m.bytes = bytes;
            m.tag = 2 * seq;
            done = seq;
        }
    }
    void mailbox(const RxItem& it) {
        poll();
        int slot = it.seq % RX_SLOTS;
        start[slot] = (g_rx_fl[slot] >> 24) >= it.seq ? 0 : now_ns();
        size[slot] = 4ull * it.n;
        sent = it.seq;
    }
    // Reader only. Reject a slot recycled during the read.
    bool read(U seq, U& t, U& b) {
        Mark& m = marks[seq % (4 * RX_Q)];
        while (m.tag < 2 * seq) usleep(50);
        t = m.ns;
        b = m.bytes;
        return m.tag == 2 * seq;
    }
};
static Meter* meter;  // lives as long as the detached proxy

struct Shape {
    const char* kind;
    int members, blocks, tails, tail_rows, rows;
};
static Shape single(int n) {
    int t = n % PASS_BLOCK;
    return {"single", 1, n / PASS_BLOCK + !!t, !!t, t, n};
}
static Shape common(const PassTable& t) {
    return {"common", int(t.members.size()), int(t.blocks.size()),
            int(t.entries.size()) - t.full / PASS_BLOCK, t.rows - t.full, t.rows};
}
static Shape pack(size_t n, int rows, bool short_pack) {
    return {"pack", int(n), short_pack ? 1 : rows / PASS_BLOCK,
            short_pack ? int(n) : 0, short_pack ? rows : 0, rows};
}
static Shape tails(size_t n, int rows) {
    return {"tail", int(n), 1, int(n), rows, rows};
}

// ADMIT host timestamps use steady_clock. Read is when rank 0 takes a GEN line
// from LineReader. Drafts and store mark host return, not GPU completion.
// Packed members share the host start. Stream intervals cover local work only.
// pass=0 means no launch here, otherwise a PASS serial or an inclusive range.
// The writer keeps this separate until all nested PASS tickets have been published.
struct Admission {
    cudaEvent_t sel, drafts;
    U read, adm, first, out, drafted, store, round, before;
    int len, cached;
    const char* kind;
    Admission() { CK(cudaEventCreate(&sel)); CK(cudaEventCreate(&drafts)); }
    ~Admission() { CK(cudaEventDestroy(sel)); CK(cudaEventDestroy(drafts)); }
};

// Zero rows stop the reader. Neither control ticket counts as a decode step.
static constexpr int ADMIT_ROWS = -1, ROUND_END_ROWS = -2;
struct Ticket {
    Ticket* next;
    std::atomic<bool> ready{false};
    bool replay;  // validation PASS after prompt MTP
    unsigned waits = 0;
    cudaEvent_t a, b;
    Shape shape{};
    U seq, start, wall, lo, hi;
    size_t queued, running;
    std::unique_ptr<Admission> extra;
    struct Wait { cudaEvent_t first, second; bool moe0; };
    std::vector<Wait> wait;
    Ticket() { CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); }
    ~Ticket() { CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b)); for (auto& w : wait) { CK(cudaEventDestroy(w.first)); CK(cudaEventDestroy(w.second)); } }
};

struct Log {
    U serial = 0;
    size_t queued = 0, running = 0;
    Ticket* put = new Ticket;
    std::thread reader;
    std::vector<U> arrivals;
    std::unique_ptr<Admission> cur;
    cudaEvent_t begin = nullptr;
    void start(cudaStream_t st, U round, size_t i) {
        U t = now_ns();
        if (!begin) CK(cudaEventCreate(&begin));
        if (!cur) cur.reset(new Admission);
        CK(cudaEventRecord(begin, st));
        cur->round = round; cur->adm = t; cur->read = g_rank ? 0 : arrivals[i];
        cur->before = serial;
        cur->out = cur->drafted = 0; cur->kind = "single";
    }
    void drafted(cudaStream_t st) {
        cur->drafted = now_ns();
        // Outside draft graph capture. Count stream gaps and only work joined back onto st.
        CK(cudaEventRecord(cur->drafts, st));
    }
    void stored(cudaStream_t st, int len, int cached) {
        cur->store = now_ns();
        CK(cudaEventRecord(put->b, st));
        std::swap(begin, put->a);
        cur->len = len; cur->cached = cached;
        cur.swap(put->extra);
        put->shape = {nullptr, 0, 0, 0, 0, ADMIT_ROWS};
        put->seq = serial == put->extra->before ? 0 : serial; put->lo = put->hi = 0;
        publish();
    }

    void end_round(U round) {
        put->shape = {nullptr, 0, 0, 0, 0, ROUND_END_ROWS};
        put->seq = round; put->start = now_ns();
        put->lo = put->hi = 0;
        publish();
    }

    Log() {
        put->next = put;
        for (int i = 1; i < 16; ++i) grow();
        reader = std::thread(&Log::drain, this, put);
    }
    void grow() {
        Ticket* p = new Ticket;
        p->next = put->next;
        put->next = p;
    }
    void publish() {
        // Keep one free slot. Never wait for the reader.
        if (put->next->ready) grow();
        Ticket* p = put;
        put = p->next;
        p->ready = true;
    }
    ~Log() {
        put->shape = {};
        put->ready = true;
        reader.join();
        if (begin) CK(cudaEventDestroy(begin));
        for (Ticket* p = put->next; p != put;) {
            Ticket* next = p->next;
            delete p;
            p = next;
        }
        delete put;
    }
    void drain(Ticket* p) {
        CK(cudaSetDevice(0));
        U steps = 0, rows = 0, sends = 0, bytes = 0, ns = 0;
        U admissions = 0;
        double targets = 0, checks = 0;  // PASS time nested before selection or after drafts
        bool valid = true;
        for (;;) {
            if (!p->ready) { usleep(100); continue; }
            Shape s = p->shape;
            if (!s.rows) return;
            float gpu = 0, waited = 0, moe0 = 0;
            if (s.kind || s.rows == ADMIT_ROWS) {
                cudaError_t q = cudaEventQuery(p->b);
                if (q == cudaErrorNotReady) { usleep(100); continue; }
                CK(q);
            }
            if (s.kind) {
                CK(cudaEventElapsedTime(&gpu, p->a, p->b));
                (p->replay ? checks : targets) += gpu;
                for (size_t i = 0; i < p->waits; ++i) {
                    const auto& w = p->wait[i];
                    float x;
                    CK(cudaEventElapsedTime(&x, w.first, w.second));
                    waited += x;
                    if (w.moe0) moe0 += x;
                }
            }
            U t0 = 0, t1 = 0, b0 = 0, b1 = 0;
            bool ok = p->hi == p->lo ||
                (meter->read(p->hi, t1, b1) && meter->read(p->lo, t0, b0));
            if (s.rows == ROUND_END_ROWS) {
                fprintf(stderr, "ROUNDEND round=%llu t_us=%llu rows=0 rank=%d\n", p->seq, p->start/1000, g_rank);
            } else if (s.rows == ADMIT_ROWS) {
                const Admission& a = *p->extra;
                float x, y, z;
                CK(cudaEventElapsedTime(&x, p->a, a.sel));
                CK(cudaEventElapsedTime(&y, a.sel, a.drafts));
                CK(cudaEventElapsedTime(&z, a.drafts, p->b));
                std::string passes = std::to_string(p->seq);
                if (p->seq > a.before + 1) passes = std::to_string(a.before + 1) + ".." + passes;
                fprintf(stderr, "ADMIT seq=%llu pass=%s round=%llu kind=%s L=%d start=%d tail=%d "
                        "t_read_us=%llu t_adm_us=%llu t_first_us=%llu t_out_us=%llu t_drafts_us=%llu t_store_us=%llu "
                        "adm_to_sel_ms=%.4f sel_to_drafts_ms=%.4f drafts_to_store_ms=%.4f rank=%d\n",
                        ++admissions, passes.c_str(), a.round, a.kind, a.len, a.cached, a.len % PASS_BLOCK,
                        a.read/1000, a.adm/1000, a.first/1000, a.out/1000, a.drafted/1000, a.store/1000,
                        std::max(0., x-targets), y, std::max(0., z-checks), g_rank);
                targets = checks = 0;
            } else if (s.kind) {
                fprintf(stderr, "PASS seq=%llu t_us=%llu gpu_ms=%.4f wait_ms=%.4f waits=%zu host_ms=%.4f kind=%s members=%d blocks=%d "
                        "tails=%d tail_rows=%d rows=%d queued=%zu running=%zu rdma_ms=%.6f rank=%d "
                        "source=proxy_mb_flag sends=%llu lost=%d moe0_wait_ms=%.4f\n",
                        p->seq, p->start / 1000, gpu, waited, size_t(p->waits), p->wall / 1e6, s.kind, s.members, s.blocks,
                        s.tails, s.tail_rows, s.rows, p->queued, p->running, ok ? (t1-t0)/1e6 : NAN,
                        g_rank, p->hi-p->lo, !ok, moe0);
            } else {
                if (p->start) fprintf(stderr, "ROUNDEND round=%llu t_us=%llu rows=%d rank=%d\n", p->seq, p->start/1000, s.rows, g_rank);
                rows += s.rows;
                sends += p->hi-p->lo;
                valid &= ok;
                if (ok) { ns += t1-t0; bytes += b1-b0; }
                if (++steps == U(period)) {
                    fprintf(stderr, "NETWAIT steps=%llu rows=%llu wait_ms=%.6f sends=%llu bytes=%lld "
                            "rank=%d source=proxy_mb_flag lost=%d\n",
                            steps, rows, valid ? ns/1e6 : NAN, sends, valid ? (long long)bytes : -1LL, g_rank, !valid);
                    steps = rows = sends = bytes = ns = 0;
                    valid = true;
                }
            }
            Ticket* next = p->next;
            p->waits = 0;
            p->ready = false;
            p = next;
        }
    }
};
static Log* log;
static Ticket* pass;  // the prompt pass being launched
static unsigned long long passes;  // prompt passes of more than 64 rows, always counted (series.cuh)
static void wait_event(cudaStream_t st, cudaEvent_t e, bool moe0) {
    if (pass->waits == pass->wait.size()) { cudaEvent_t x, y; CK(cudaEventCreate(&x)); CK(cudaEventCreate(&y)); pass->wait.push_back({x, y, false}); }
    auto& w = pass->wait[pass->waits++];
    w.moe0 = moe0;
    CK(cudaEventRecord(w.first, st)); CK(cudaStreamWaitEvent(st, e, 0)); CK(cudaEventRecord(w.second, st));
}

template<class Describe, class Run>
static inline void prompt(cudaStream_t st, Describe describe, Run run) {
    passes += describe().rows > 64;
    if (!log) return run();
    Ticket& p = *log->put;
    p.shape = describe();
    p.replay = log->cur && log->cur->drafted;
    p.seq = ++log->serial;
    p.queued = log->queued;
    p.running = log->running;
    p.lo = g_rx_seq;
    p.start = now_ns();
    CK(cudaEventRecord(p.a, st));
    pass = &p;
    run();
    pass = nullptr;
    CK(cudaEventRecord(p.b, st));
    p.wall = now_ns() - p.start;
    p.hi = g_rx_seq;
    log->publish();
}

// Include drafts and early exits. Count only target rows.
template<bool On> struct Step { explicit Step(const int&) {} };
template<> struct Step<true> {
    const int& rows;
    U lo = g_rx_seq;
    U round = 0, start = 0;
    explicit Step(const int& n) : rows(n) {}
    ~Step() {
        Ticket& p = *log->put;
        p.shape = {nullptr, 0, 0, 0, 0, rows};
        p.start = start; p.seq = round;
        p.lo = lo;
        p.hi = g_rx_seq;
        log->publish();
    }
};
template<class Run> static inline void decode(Run run) {
    if (!log) return run();
    const int one = 1;
    Step<true> step(one);
    run();
}
}  // namespace pass_trace

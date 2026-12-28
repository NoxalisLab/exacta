// ---------------------------------------------------------------------------------------------
// Weight image (weight_image.hpp): the engine side. Off by default; without these variables nothing here runs.
//   QE_WEIGHTS_IMAGE=FILE        rank 0 reads FILE and sends rank 1 its part; the checkpoint is not mapped.
//   QE_WEIGHTS_CHECK=1           with IMAGE: every tensor is read back from the GPU, through the pointers of the model, and
//                                compared with the digests taken when the image was built.
//   QE_WEIGHTS_CHECK=2           with IMAGE: the checkpoint loader runs, then every byte it put on the GPU is compared with the
//                                image; the engine ends there (0: identical).
//   QE_WEIGHTS_BUILD=FILE        the checkpoint loader runs, then FILE is written from the GPU memory of both ranks; ends there.
//   QE_WEIGHTS_LANES (8)         threads, buffers of 32 MiB and connections.
//   QE_WEIGHTS_AHEAD=1           with IMAGE: the memory of the weights is made in pieces while the file is read, just ahead of the threads,
//                                instead of whole before the first byte. Same addresses in one area, same bytes. Off by default.
//   QE_WEIGHTS_PIECE_MB (1024)   size of a piece. For the tests: it changes nothing else.
//   QE_WEIGHTS_MAX_USE (88.5)    BUILD refuses to fill the file system above this percentage. The backups on the head fail as soon as df
//                                shows 90 %, that is above 89.0 %: df rounds up.
//   QE_WEIGHTS_FAULT=1..8        with IMAGE: injected errors, see `fault`. 9: with BUILD, two wrong lengths that cancel out in the list of weights.
//                                10..12: with AHEAD.
// Same values on both ranks (the handshake compares them). Only rank 0 opens FILE. Not named QE_IMAGE: that is the container's.
//
// visit_weights() is the only list of what the loader puts on the GPU. Collect reads a loaded model with it (build, checks),
// Attach fills an empty one. What a new loader version adds to Model must be added there: the build compares the bytes it
// collected with the loader's own count and refuses when they differ.
// ---------------------------------------------------------------------------------------------
#pragma once
#include "bulk_link.hpp"
#include <condition_variable>
#include <cuda.h>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>

namespace wl {
using wimg::Digest; using wimg::Tensor;
// To change when the same options and the same pack() give another arrangement (which rows go in which matrix).
constexpr const char* ARRANGEMENT = "1";
static const char* text(const char* name) { const char* e = getenv(name); return e && *e ? e : nullptr; }
static int number(const char* name, int dflt, int lo, int hi) {
    const char* e = text(name); if (!e) return dflt;
    char* end; const long v = strtol(e, &end, 10);
    if (*end || v < lo || v > hi) { fprintf(stderr, "%s must be %d..%d\n", name, lo, hi); exit(2); }
    return (int)v;
}
struct Options { const char *image = nullptr, *build = nullptr; int check = 0, lanes = 8, fault = 0, ahead = 0, piece_mb = 1024; double max_use = 88.5; bool on() const { return image || build || check || fault || ahead; } bool from_image() const { return image && check != 2; } };
static Options options() {
    Options o; o.image = text("QE_WEIGHTS_IMAGE"); o.build = text("QE_WEIGHTS_BUILD");
    o.check = number("QE_WEIGHTS_CHECK", 0, 0, 2); o.lanes = number("QE_WEIGHTS_LANES", 8, 1, 32); o.ahead = number("QE_WEIGHTS_AHEAD", 0, 0, 1); o.piece_mb = number("QE_WEIGHTS_PIECE_MB", 1024, 2, 65536);
    if (const char* e = text("QE_WEIGHTS_MAX_USE")) { char* end; o.max_use = strtod(e, &end); if (*end || !(o.max_use >= 1 && o.max_use <= 100)) { fprintf(stderr, "QE_WEIGHTS_MAX_USE must be 1..100\n"); exit(2); } }
    // 1: a byte changes on the way to rank 1. 2: a chunk is not sent. 3: rank 0 dies during the transfer. 4: rank 1 does.
    // 5: a byte is wrong on the GPU after a good transfer (rank 1). 6: two matrices of rank 1 are swapped in the model.
    // Slow, not broken, must load: 7: rank 1 gets its memory 35 s late. 8: 1 s per chunk that rank 1 does not need, with lanes that give up after 3 s.
    // 10: every piece of memory is 0.3 s late (slow, must load). 11: rank 1 gets no third piece. 12: 10, and the threads of rank 1 do not wait for a piece.
    o.fault = number("QE_WEIGHTS_FAULT", 0, 0, 12);
    if (o.on() && getenv("QE_NCCL_ID") && !text("QE_CTRL_HOST")) { fprintf(stderr, "QE_WEIGHTS_* with QE_NCCL_ID: give QE_CTRL_HOST (address of rank 0) to both ranks\n"); exit(2); }
    return o;
}
// Our unfinished file: removed by every way out of the process but kill -9 (stop, the watchdog, exit, signals).
static char partial[4096]; static std::atomic<bool> partial_there{false};
static void drop_partial() { if (partial_there.exchange(false)) unlink(partial); }
static std::atomic<int> creating{0};  // 1 while the file exists and its name is not noted yet; a signal then waits in `creating`
static void on_signal(int s) { int one = 1; if (creating.compare_exchange_strong(one, s + 1)) return; drop_partial(); _exit(128 + s); }
[[noreturn]] static void stop(const std::string& s) {  // NCCL is up: leaving main could wait for the peer
    static std::mutex one; one.lock();
    fprintf(stderr, "rank %d: FATAL: weight image: %s\n", g_rank, s.c_str()); fflush(stderr);
    drop_partial(); _exit(2);
}
// CUDA errors end here too: CK would run the destructors of a process whose other threads still copy.
#define WK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) wl::stop(std::string("CUDA: ") + cudaGetErrorString(e_) + " in " #x); } while (0)
static void tell(int fd, const std::string& s) { write_all(fd, s); }
static void hear(int fd, void* p, size_t n) { read_exact(fd, p, n); }
static void tell_text(const std::string& s) { const uint64_t n = s.size(); tell(g_ctrl, std::string((const char*)&n, 8) + s); }
static std::string hear_text() {
    uint64_t n; hear(g_ctrl, &n, 8);
    if (n > (1u << 30)) stop("the other rank does not follow the same exchange");
    std::string s(n, '\0'); if (n) hear(g_ctrl, &s[0], n); return s;
}
// Both ranks say why they cannot go on (empty: they can). One reason stops both.
static void agree_or_stop(const std::string& mine) {
    tell_text(mine); const std::string peer = hear_text();
    if (!mine.empty()) stop(mine);
    if (!peer.empty()) stop("refused by rank " + std::to_string(1 - g_rank) + ": " + peer);
}
template<class F> static std::string caught(F f) { try { f(); } catch (const std::exception& e) { const std::string s = e.what(); return s.empty() ? "unknown error" : s; } return ""; }

// ---------------------------------------------------------------- what is on the GPU
template<class V> static void visit_weights(Model& m, V& v) {
    auto hc = [&](const std::string& p, HCW& h, bool inj) { v.fixed(h.inj, inj); v.raw(p + ".norm", h.norm, HH * 2); v.pw(p + ".up", h.up); v.pw(p + ".down", h.down); };
    auto layer = [&](const std::string& p, LayerW& w, bool full, bool target) {
        v.fixed(w.full, full);
        hc(p + ".ahc", w.ahc, true); hc(p + ".mhc", w.mhc, true);
        if (full) {
            v.pw(p + ".qvk", w.qvk); v.pw(p + ".o", w.o);
            v.raw(p + ".qn", w.qn, 256 * 2); v.raw(p + ".kn", w.kn, 256 * 2); v.raw(p + ".iqn", w.iqn, IDX_D * 2); v.raw(p + ".ikn", w.ikn, IDX_D * 2);
        } else {
            v.pw(p + ".gin", w.gin); v.pw(p + ".out", w.out);
            v.raw(p + ".conv", w.conv, size_t(GCH()) * 4 * 2); v.raw(p + ".gnorm", w.gnorm, 128 * 2);
            v.raw(p + ".A_log", w.A_log, VH() * 4, false); v.raw(p + ".dt_bias", w.dt_bias, VH() * 4, false);
        }
        v.pw(p + ".router", w.router); v.pw(p + ".gu", w.gu); v.pw(p + ".down", w.down); v.pw(p + ".sgu", w.sgu); v.pw(p + ".sdown", w.sdown);
        if (target && v.want(pf_own && g_world == 2, w.peer_gu.sm != nullptr, "QE_PF_SHARED_OWN")) { v.pw(p + ".peer_gu", w.peer_gu); v.pw(p + ".peer_down", w.peer_down); }
    };
    v.raw("embed", m.embed, size_t(VOCAB) * H * 2); v.pw("lm_head", m.lm_head); hc("final_hc", m.final_hc, false);
    for (int l = 0; l < NL; ++l) layer("L" + std::to_string(l), m.L[l], l % 4 == 3, true);
    MTPW& t = m.mtp;
    layer("mtp", t.L, true, false); hc("mtp.final_hc", t.final_hc, false);
    v.pw("mtp.fc_e", t.fc_e); v.pw("mtp.fc_h", t.fc_h); v.raw("mtp.ne", t.ne, H * 2); v.raw("mtp.nh", t.nh, HH * 2);
    v.q4("mtp.head", t.head);
    if (v.want(!mtp_hot_path().empty(), t.hot.q != nullptr, "QE_MTP_HOT")) {
        v.q4("mtp.hot", t.hot); v.raw("mtp.hot_map", t.hot_map, size_t(t.hot.rows) * 4, false);
        if (v.want(g_mtp_last && g_world == 2, g_mtp_last && g_world == 2, "QE_MTP_LAST")) {
            v.value("mtp.donor", &t.donor, 4); v.value("mtp.moved", &t.moved, 4);
            if (t.moved && g_rank != t.donor) v.q4("mtp.extra", t.extra);
        }
    }
    const bool six = g_lazy_head && (g_lazy_b1 == 6 || g_lazy_bk == 6);
    if (v.want(g_lazy_head, m.lm_rn != nullptr, "QE_LAZY_HEAD")) v.raw("lm_rn", m.lm_rn, size_t(VL()) * 4);
    if (v.want(six || g_lw, m.head6.q != nullptr, "QE_LAZY_HEAD (6 bits)")) v.q6("head6", m.head6);
    if (v.want(six, m.lm_rn6 != nullptr, "QE_LAZY_HEAD (6 bits)")) v.raw("lm_rn6", m.lm_rn6, size_t(VL()) * 4);
    if (v.want(six && g_head_count, m.lm_wh6 != nullptr, "QE_HEAD_COUNT")) v.raw("lm_wh6", m.lm_wh6, size_t(VL()) * 4);
    if (v.want(g_lw != 0, m.lw_E != nullptr, "QE_LAZY_WIDE")) { v.raw("lw_E", m.lw_E, size_t(VL()) * 4); v.raw("lw_G", m.lw_G, size_t(VL()) * 4); }
    PLEW& e = m.ple;
    v.pw("ple.key", e.key); v.pw("ple.val", e.val);
    v.raw("ple.nk", e.nk, HH * 2); v.raw("ple.nq", e.nq, HH * 2); v.raw("ple.nc", e.nc, HH * 2); v.raw("ple.conv", e.conv, HH * 4 * 2);
    v.value("ple.mult", e.mult, sizeof e.mult); v.value("ple.sizes", e.sizes, sizeof e.sizes); v.value("ple.offs", e.offs, sizeof e.offs);
    v.value("ple.hbase", e.hbase, sizeof e.hbase); v.value("ple.h0", &e.h0, 4); v.value("ple.NHL", &e.NHL, 4);
    const bool mine = e.NHL == 16 / g_world && e.h0 == g_rank * e.NHL; v.own(mine);
    int64_t rows = 0; for (int h = e.h0; mine && h < e.h0 + e.NHL; ++h) rows += e.sizes[h];
    v.raw("ple.table", e.dtab, size_t(rows) * 256);
}

struct Run { uint64_t off; char* dev; uint64_t bytes; };  // bytes of a blob (or of the file) and their place on the GPU
struct Item { Tensor t; std::vector<Run> runs; };
struct Collect {  // the weights of a loaded model
    std::vector<Item> items; std::vector<wimg::Value> values; size_t counted = 0, escapes = 0; std::string drift;
    bool want(bool expected, bool present, const char* option) { if (expected != present && drift.empty()) drift = std::string("the list of weights no longer follows the loader (") + option + ")"; return present; }
    template<class T> void fixed(T& x, T v) { if (x != v && drift.empty()) drift = "a layer is not of the expected kind"; }
    void own(bool mine) { if (!mine && drift.empty()) drift = "the n-gram heads are not those of this rank"; }
    const std::map<std::string, const Tensor*>* known = nullptr;  // checks: lengths come from the image, never from memory that may be damaged
    void add(const std::string& name, uint32_t kind, const wimg::Parts& p, std::initializer_list<const void*> at, uint64_t bytes, bool count) {
        Item i; i.t.name = name; i.t.rank = g_rank; i.t.kind = kind; i.t.bytes = bytes; int k = 0;
        for (const void* d : at) { if (p.len[k]) i.runs.push_back({p.off[k], (char*)d, p.len[k]}); if (count) counted += p.len[k]; ++k; }
        items.push_back(std::move(i));
    }
    template<class T> void raw(const std::string& name, T*& p, size_t bytes, bool count = true) { wimg::Parts q; q.add(bytes); add(name, wimg::RAW, q, {p}, bytes, count); }
    template<class W> void shape(const W& w, int base, size_t nes) { Tensor& t = items.back().t; t.base = base; t.rows = w.rows; t.K = w.K; t.escapes = nes; }
    void pw(const std::string& name, PW& w) {
        int n = 0; WK(cudaMemcpy(&n, w.rp + w.rows, 4, cudaMemcpyDeviceToHost));
        if (known) if (auto k = known->find(name); k != known->end() && k->second->escapes != (uint64_t)n) { if (drift.empty()) drift = "matrix " + name + ": the last escape index is " + std::to_string(n) + ", " + std::to_string(k->second->escapes) + " expected"; n = (int)k->second->escapes; }
        const auto p = wimg::parts(wimg::PACKED, w.rows, w.K, n); add(name, wimg::PACKED, p, {w.sm, w.nb, w.rp, w.es}, p.total, true); shape(w, w.base, n); escapes += n;
    }
    void q4(const std::string& name, Q4W& w) { const auto p = wimg::parts(wimg::FOUR_BIT, w.rows, w.K, 0); add(name, wimg::FOUR_BIT, p, {w.q, w.sc}, p.total, true); shape(w, 0, 0); }
    void q6(const std::string& name, Q6W& w) { const auto p = wimg::parts(wimg::SIX_BIT, w.rows, w.K, 0); add(name, wimg::SIX_BIT, p, {w.q, w.sc}, p.total, true); shape(w, 0, 0); }
    void value(const char* name, const void* p, size_t n) { values.push_back({name, (uint32_t)g_rank, std::string((const char*)p, n)}); }
};
struct Attach {  // gives an empty model its pointers. First pass (arena null): what this rank needs. Second pass: the addresses.
    const wimg::Image& img; char* arena = nullptr; size_t bytes = 0, escapes = 0, weights = 0;
    std::map<std::string, const Tensor*> have; std::map<std::string, const std::string*> val;
    std::vector<const Tensor*> need; std::map<const Tensor*, size_t> at; std::string option;
    explicit Attach(const wimg::Image& i) : img(i) { for (const auto& t : i.tensors) if ((int)t.rank == g_rank) have[t.name] = &t; for (const auto& v : i.values) if ((int)v.rank == g_rank) val[v.name] = &v.bytes; }
    bool want(bool expected, bool, const char* o) { if (expected) option = o; return expected; }
    template<class T> void fixed(T& x, T v) { x = v; }
    void own(bool mine) { if (!mine) wimg::fail("the part of rank " + std::to_string(g_rank) + " was made for another rank"); }
    const Tensor& find(const std::string& name, uint32_t kind) {
        auto i = have.find(name);
        if (i == have.end()) wimg::fail("no tensor " + name + " in it" + (option.empty() ? "" : ": built without " + option + "?"));
        if (i->second->kind != kind) wimg::fail("tensor " + name + " is of another kind");
        if (!arena) need.push_back(i->second);
        return *i->second;
    }
    char* place(const Tensor& t) const { return arena ? arena + at.at(&t) : nullptr; }
    template<class T> void raw(const std::string& name, T*& p, size_t n, bool = true) {
        const Tensor& t = find(name, wimg::RAW); if (t.bytes != n) wimg::fail("tensor " + name + " holds " + std::to_string(t.bytes) + " bytes, " + std::to_string(n) + " expected");
        p = (T*)place(t);
    }
    void pw(const std::string& name, PW& w) {
        const Tensor& t = find(name, wimg::PACKED); w.base = t.base; w.rows = t.rows; w.K = t.K;
        if (!arena) return;
        const auto p = wimg::parts(t.kind, t.rows, t.K, t.escapes); const char* b = place(t);
        w.sm = (const uint8_t*)b; w.nb = (const uint8_t*)(b + p.off[1]); w.rp = (const int*)(b + p.off[2]); w.es = (const uint32_t*)(b + (t.escapes ? p.off[3] : p.off[2]));
        escapes += t.escapes; weights += size_t(t.rows) * t.K;
    }
    template<class W> void low(const std::string& name, W& w, uint32_t kind) {
        const Tensor& t = find(name, kind); w.rows = t.rows; w.K = t.K; const char* b = place(t);
        w.q = (decltype(w.q))b; w.sc = b ? (const bf16*)(b + wimg::parts(kind, t.rows, t.K, 0).off[1]) : nullptr;
    }
    void q4(const std::string& n, Q4W& w) { low(n, w, wimg::FOUR_BIT); }
    void q6(const std::string& n, Q6W& w) { low(n, w, wimg::SIX_BIT); }
    void value(const char* name, void* p, size_t n) { auto i = val.find(name); if (i == val.end() || i->second->size() != n) wimg::fail(std::string("no value ") + name + " in it" + (option.empty() ? "" : ": built without " + option + "?")); memcpy(p, i->second->data(), n); }
    // One allocation for all the weights of this rank, in the order of the file: a chunk lands in one or a few copies.
    void plan() {
        std::sort(need.begin(), need.end(), [](const Tensor* a, const Tensor* b) { return a->off < b->off; });
        for (const Tensor* t : need) { at[t] = bytes; bytes += wimg::up(t->bytes); }
    }
    std::vector<Run> runs() const {  // file offsets; neighbours in the file and on the GPU are joined
        std::vector<Run> r;
        for (const Tensor* t : need) {
            char* d = arena + at.at(t); const uint64_t n = wimg::up(t->bytes);
            if (!r.empty() && r.back().off + r.back().bytes == t->off && r.back().dev + r.back().bytes == d) r.back().bytes += n; else r.push_back({t->off, d, n});
        }
        return r;
    }
};
// f(place in the piece, GPU address, bytes) for the parts of `runs` (sorted) inside [a, a + n)
template<class F> static void overlap(const std::vector<Run>& runs, uint64_t a, uint64_t n, F f) {
    auto i = std::upper_bound(runs.begin(), runs.end(), a, [](uint64_t x, const Run& r) { return x < r.off + r.bytes; });
    for (; i != runs.end() && i->off < a + n; ++i) { const uint64_t lo = std::max(a, i->off), hi = std::min(a + n, i->off + i->bytes); f(lo - a, i->dev + (lo - i->off), hi - lo); }
}

// Buffer on whole pages, pinned for the GPU when the driver accepts it (O_DIRECT needs ordinary pages: not cudaHostAlloc).
struct Buffer {
    char* p; size_t n; bool pinned;
    explicit Buffer(size_t bytes) : n(bytes) {
        p = (char*)mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
        if (p == MAP_FAILED) stop("no memory for the transfer buffers");
        pinned = cudaHostRegister(p, n, cudaHostRegisterDefault) == cudaSuccess;
        if (!pinned) cudaGetLastError();
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { if (pinned) cudaHostUnregister(p); munmap(p, n); }
};
// Each thread on its own stream: on the common one the copies of all threads would queue behind each other.
static void copy(void* d, const void* s, size_t n, cudaMemcpyKind k) { WK(cudaMemcpyAsync(d, s, n, k, cudaStreamPerThread)); WK(cudaStreamSynchronize(cudaStreamPerThread)); }
template<class F> static void threads(int n, F f) { std::vector<std::thread> t; for (int i = 1; i < n; ++i) t.emplace_back([&, i] { WK(cudaSetDevice(0)); f(i); }); f(0); for (auto& x : t) x.join(); }

// QE_WEIGHTS_AHEAD: one range of addresses, whose memory a thread of its own makes piece by piece from the bottom up. The chunks are read in the
// order of the file, which is the order of the addresses: a thread waits in need() only when it is faster than the pieces.
// Never given back: a process that has loaded its weights keeps them until it ends. The functions come from the driver: no other library to link.
struct Ahead {
    size_t piece = 0, total = 0; int fault = 0; char* base = nullptr; double made_s = 0; boot::Acc waited;
    std::mutex mu; std::condition_variable cv; size_t ready = 0; std::once_flag once; std::thread maker; std::function<void()> work;
    static void* driver(const char* name) {
        void* f = nullptr; cudaDriverEntryPointQueryResult r{};
        WK(cudaGetDriverEntryPointByVersion(name, &f, CUDA_VERSION, cudaEnableDefault, &r));
        if (r != cudaDriverEntryPointSuccess || !f) stop(std::string("QE_WEIGHTS_AHEAD: the driver has no ") + name);
        return f;
    }
    static void done(CUresult r, const char* what) { if (r != CUDA_SUCCESS) stop(std::string("QE_WEIGHTS_AHEAD: ") + what + ": CUDA error " + std::to_string((int)r)); }
    char* start(size_t bytes, size_t piece_bytes, int f) {
        fault = f; CUmemAllocationProp kind{}; kind.type = CU_MEM_ALLOCATION_TYPE_PINNED; kind.location.type = CU_MEM_LOCATION_TYPE_DEVICE; kind.location.id = 0;
        size_t step = 0; done(((decltype(&cuMemGetAllocationGranularity))driver("cuMemGetAllocationGranularity"))(&step, &kind, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "granularity");
        if (!step) stop("QE_WEIGHTS_AHEAD: the driver gives no granularity");
        total = (bytes + step - 1) / step * step; piece = (piece_bytes + step - 1) / step * step;
        const auto create = (decltype(&cuMemCreate))driver("cuMemCreate"); const auto map = (decltype(&cuMemMap))driver("cuMemMap"); const auto open = (decltype(&cuMemSetAccess))driver("cuMemSetAccess"); const auto release = (decltype(&cuMemRelease))driver("cuMemRelease");
        CUdeviceptr va = 0; done(((decltype(&cuMemAddressReserve))driver("cuMemAddressReserve"))(&va, total, 0, 0, 0), "addresses"); base = (char*)va;
        work = [this, va, kind, create, map, open, release] {
            WK(cudaSetDevice(0)); const double t0 = boot::clock_s(CLOCK_BOOTTIME); CUmemAccessDesc rw{}; rw.location = kind.location; rw.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            for (size_t at = 0; at < total; at += piece) {
                const size_t n = std::min(piece, total - at); CUmemGenericAllocationHandle h;
                if (fault == 10 || fault == 12) usleep(300000);
                if (fault == 11 && g_rank && at / piece == 2) { fprintf(stderr, "rank 1: QE_WEIGHTS_FAULT 11 applied\n"); done(CUDA_ERROR_OUT_OF_MEMORY, "piece 3"); }
                done(create(&h, n, &kind, 0), "memory of a piece"); done(map(va + at, n, 0, h, 0), "address of a piece"); done(release(h), "handle of a piece");  // the mapping keeps the memory
                done(open(va + at, n, &rw, 1), "access to a piece");
                { std::lock_guard<std::mutex> l(mu); ready = at + n; } cv.notify_all();
            }
            made_s = boot::clock_s(CLOCK_BOOTTIME) - t0;
        };
        return base;
    }
    void need(const char* end, boot::Acc& a) {  // before anything is written below `end`
        if (!base) return;
        const bool blind = fault == 12 && g_rank;
        // Started by the first thread that writes, not before: until then what goes wrong can end the program by exit(), whose destructors must not
        // run while a thread is inside the driver. From here on every error ends it by _exit().
        std::call_once(once, [&] { maker = std::thread(work); });
        std::unique_lock<std::mutex> l(mu); if (blind || ready >= size_t(end - base)) return;
        boot::Span s(a); cv.wait(l, [&] { return ready >= size_t(end - base); });
    }
    void finish() {  // every chunk is in place, so every piece is there
        if (!base) return;
        maker.join(); fprintf(stderr, "rank %d: weight memory: %.2f GB in %zu pieces, made in %.2f s while the image was read; the threads waited %ld times for one, %.2f s in all\n", g_rank, total / 1e9, (total + piece - 1) / piece, made_s, waited.n, waited.s);
    }
};

// Digests of GPU contents, shared between threads by blocks of CHUNK bytes.
static void digest_items(std::vector<Item>& items, int lanes) {
    struct Block { size_t item; uint64_t k; };
    std::vector<Block> todo; std::vector<std::vector<Digest>> d(items.size());
    for (size_t i = 0; i < items.size(); ++i) { const uint64_t n = (items[i].t.bytes + wimg::CHUNK - 1) / wimg::CHUNK; d[i].resize(n); for (uint64_t k = 0; k < n; ++k) todo.push_back({i, k}); }
    std::atomic<size_t> next{0};
    threads(lanes, [&](int) {
        Buffer b(wimg::CHUNK);
        for (size_t j; (j = next++) < todo.size();) {
            const Item& it = items[todo[j].item]; const uint64_t a = todo[j].k * wimg::CHUNK, n = std::min(wimg::CHUNK, it.t.bytes - a);
            uint64_t full = 0; overlap(it.runs, a, n, [&](uint64_t, char*, uint64_t len) { full += len; });
            if (full != n) memset(b.p, 0, n);
            overlap(it.runs, a, n, [&](uint64_t o, char* dev, uint64_t len) { copy(b.p + o, dev, len, cudaMemcpyDeviceToHost); });
            d[todo[j].item][todo[j].k] = wimg::digest(b.p, n);
        }
    });
    for (size_t i = 0; i < items.size(); ++i) items[i].t.dig = wimg::tensor_digest(d[i]);
}

// ---------------------------------------------------------------- what the image was made from
// The packing code of this binary, by what it gives for a fixed matrix: a change in pack(), quant4(), quant6() or the bounds
// makes older images unusable without anybody having to remember it.
static std::string packing_id() {
    const auto keep = std::make_tuple(g_dev_bytes, g_x12_escapes, g_x12_weights, g_ld_copy, g_ld_pack, g_ld_dev, g_load_sum, x12::heavy_left, boot::pack, boot::quant);
    const auto selected = x12::heavy_selected; const bool audit = x12_audit.on; g_load_sum = x12_audit.on = false;
    HostMat h; h.rows = 64; h.K = H; h.d.resize(size_t(h.rows) * h.K);
    uint64_t s = 88172645463325252ull;
    for (size_t i = 0; i < h.d.size(); ++i) {  // ordinary values, a few far exponents, both zeros, subnormals, a denser row
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        const uint32_t e = i / h.K == 7 && s % 3 == 0 ? 90 : s % 97 == 0 ? (s >> 20) % 140 : 112 + (s >> 20) % 13;
        h.d[i] = s % 211 == 0 ? (s >> 40 & 1) << 15 : uint16_t((s >> 40 & 1) << 15 | e << 7 | (s >> 50 & 127));
    }
    std::vector<float> r4, r6, E(h.rows), G(h.rows); std::vector<double> wn(h.rows);
    for (int r = 0; r < h.rows; ++r) wn[r] = 1 + r * .37;
    PW w = pack(h); Q4W q = quant4(h, &r4); Q6W x = quant6(h, &r6); float *b = lazy_bound(r4, wn), *c = copy_norms(r6, wn);
    for (int r = 0; r < h.rows; ++r) lw_factors(r6[r], wn[r], E[r], G[r]);
    Collect k; k.pw("w", w); k.q4("q", q); k.q6("x", x); k.raw("b", b, h.rows * 4); k.raw("c", c, h.rows * 4);
    wimg::Out o; std::string part;
    for (const Item& i : k.items) {
        o.u32(i.t.base); o.u64(i.t.escapes);
        for (const Run& u : i.runs) { part.resize(u.bytes); WK(cudaMemcpy(&part[0], u.dev, u.bytes, cudaMemcpyDeviceToHost)); o.dig(wimg::digest(part)); }
    }
    o.raw(E.data(), E.size() * 4); o.raw(G.data(), G.size() * 4);
    x12::heavy_map.erase(w.rp); x12::heavy_selected = selected; x12_audit.on = audit;
    for (const void* p : {(const void*)w.sm, (const void*)w.nb, (const void*)w.rp, (const void*)w.es, (const void*)q.q, (const void*)q.sc, (const void*)x.q, (const void*)x.sc, (const void*)b, (const void*)c}) WK(cudaFree((void*)p));
    std::tie(g_dev_bytes, g_x12_escapes, g_x12_weights, g_ld_copy, g_ld_pack, g_ld_dev, g_load_sum, x12::heavy_left, boot::pack, boot::quant) = keep;
    return wimg::digest(o.s).hex();
}
static std::vector<std::string> sources(const char* dir) {
    std::vector<std::string> files;
    if (DIR* d = opendir(dir)) { while (dirent* e = readdir(d)) { const std::string n = e->d_name; if (n == "config.json" || (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors")) files.push_back(n); } closedir(d); }
    if (files.empty()) wimg::fail(std::string("no checkpoint in ") + dir);
    return files;
}
static std::string stamp_at_start, checkpoint_at_start;
static std::string sources_stamp(const char* dir) {  // build: everything the loader reads, before and after it reads
    auto f = sources(dir); if (text("QE_MTP_WEIGHTS")) f.push_back(getenv("QE_MTP_WEIGHTS")); if (!mtp_hot_path().empty()) f.push_back(mtp_hot_path());
    for (auto& x : f) if (x.find('/') != std::string::npos && x[0] != '/') if (char* p = realpath(x.c_str(), nullptr)) { x = p; free(p); }
    return wimg::source_stamp(dir, f);
}
// Keys both ranks compute. The checkpoint is looked at apart: both ranks when the image is built, then rank 0 alone.
static std::map<std::string, std::string> keys() {
    char b[160]; snprintf(b, sizeof b, "arrangement %s, layers %d, vocabulary %d, width %d, streams %d, ranks %d", ARRANGEMENT, NL, VOCAB, H, HC, g_world);
    return {{"model", b}, {"packing code", packing_id()}, {"draft head", hs_file(getenv("QE_MTP_WEIGHTS"))}, {"hot vocabulary", hs_file(mtp_hot_path().c_str())}};
}
// The handshake read these two files a while ago: still the same?
static void unchanged_files() {
    for (const std::string& p : {std::string(getenv("QE_MTP_WEIGHTS") ? getenv("QE_MTP_WEIGHTS") : ""), mtp_hot_path()}) if (hs_file(p.c_str()) != hs_file(p.c_str(), true)) wimg::fail(p + " changed since the start");
}
static void compare_keys(const wimg::Image& m, std::map<std::string, std::string> mine) {
    if (mtp_hot_path().empty()) mine.erase("hot vocabulary");  // not used: the copy in the image is left out
    for (const auto& k : mine) {
        auto i = m.keys.find(k.first); const std::string was = i == m.keys.end() ? "nothing" : i->second;
        if (was != k.second) wimg::fail("out of date, " + k.first + " differs: the image has [" + was + "], this start has [" + k.second + "]; build it again or unset QE_WEIGHTS_IMAGE");
    }
}

static void compare_checkpoint(const wimg::Image& m, const char* dir) {
    const auto f = sources(dir); auto s = m.keys.find("checkpoint stamp"), c = m.keys.find("checkpoint");
    if (s == m.keys.end() || c == m.keys.end()) wimg::fail("it does not say what checkpoint it was made from");
    if (s->second == wimg::source_stamp(dir, f)) return;
    fprintf(stderr, "rank 0: weight image: the checkpoint files have other dates than when it was built, reading them whole\n");
    const std::string now = wimg::source_contents(dir, f, 8);
    if (now != c->second) wimg::fail("out of date, checkpoint differs: the image has [" + c->second + "], this start has [" + now + "]; build it again or unset QE_WEIGHTS_IMAGE");
    fprintf(stderr, "rank 0: weight image: same contents, accepted (build it again to avoid this reading at each start)\n");
}

static wimg::File file;       // rank 0
static wimg::Image image;     // both ranks: the same header and table
// Right after the handshake, before anything is loaded: both ranks hold the same table, accept it or stop.
static void negotiate(const Options& o, const char* dir) {
    if (g_world != 2) { fprintf(stderr, "QE_WEIGHTS_IMAGE and QE_WEIGHTS_BUILD need two ranks\n"); exit(2); }
    if (o.image && o.build) stop("QE_WEIGHTS_IMAGE and QE_WEIGHTS_BUILD together");
    if ((o.fault == 9) != (o.fault && o.build)) stop("QE_WEIGHTS_FAULT 9 goes with QE_WEIGHTS_BUILD, the others with QE_WEIGHTS_IMAGE");
    if (o.ahead && !o.from_image()) stop("QE_WEIGHTS_AHEAD goes with QE_WEIGHTS_IMAGE, and not with QE_WEIGHTS_CHECK=2");
    if (o.fault >= 10 && !o.ahead) stop("QE_WEIGHTS_FAULT 10 to 12 need QE_WEIGHTS_AHEAD=1");
    if ((o.check || (o.fault && o.fault != 9)) && !o.image) stop("QE_WEIGHTS_CHECK and QE_WEIGHTS_FAULT need QE_WEIGHTS_IMAGE");
    if ((o.fault == 5 || o.fault == 6) && o.check != 1) stop("QE_WEIGHTS_FAULT 5 and 6 need QE_WEIGHTS_CHECK=1: nothing else looks at the GPU");
    if (o.from_image() && g_lw == 2) stop("QE_LAZY_WIDE=2 measures the checkpoint again: it needs the checkpoint loader");
    if (g_ctrl < 0) g_ctrl = control_connect();
    ctrl_keepalive(g_ctrl);  // the watchdog starts later: a node that vanishes meanwhile ends the wait
    if (o.build) {
        agree_or_stop(caught([&] {
            struct stat sb; if (!g_rank && !lstat(o.build, &sb)) wimg::fail(std::string(o.build) + " already exists: nothing is replaced");
            if (x12::g_pf_heavy || g_hot_path) wimg::fail("build it without QE_PF_HEAVY and QE_HOT_OPTIONS (the image serves both)");
            stamp_at_start = sources_stamp(dir); checkpoint_at_start = wimg::source_stamp(dir, sources(dir));
            unchanged_files();
        }));
        return;
    }
    std::string mine, head(wimg::PAGE, '\0'), table;
    if (!g_rank) {
        mine = caught([&] { file.open(o.image); });
        tell_text(mine);
        if (!mine.empty()) stop(std::string(o.image) + ": " + mine);
        tell_text(file.head); tell_text(file.table); image = file.image;
    } else {
        const std::string peer = hear_text();
        if (!peer.empty()) stop("refused by rank 0: " + std::string(o.image) + ": " + peer);
        head = hear_text(); table = hear_text();
        mine = caught([&] { image = wimg::Image::parse(head, table); });
    }
    if (mine.empty()) mine = caught([&] {
        compare_keys(image, keys()); if (!g_rank) compare_checkpoint(image, dir);
        if (!o.from_image()) return;
        std::unique_ptr<Model> m(new Model{}); Attach a(image); visit_weights(*m, a);  // everything this configuration needs is there

    });
    agree_or_stop(mine);
    if (const auto by = image.keys.find("note: built by"); by == image.keys.end() || by->second != qe_build())
        fprintf(stderr, "rank %d: WARNING: weight image built by another binary [%s], this one is [%s]: if the loader changed in between, start once with QE_WEIGHTS_CHECK=2\n", g_rank, by == image.keys.end() ? "unknown" : by->second.c_str(), qe_build());
    if (!g_rank && !file.direct) fprintf(stderr, "rank 0: weight image: no direct reads on this file system, through the page cache\n");
    fprintf(stderr, "rank %d: weight image %s accepted: format %u, %zu tensors, %llu chunks, %.2f GB (common %.2f, rank 0 %.2f, rank 1 %.2f)\n", g_rank, image.id.hex().c_str(), wimg::VERSION,
            image.tensors.size(), (unsigned long long)image.chunk_count(), image.file_bytes / 1e9, image.section[0].bytes / 1e9, image.section[1].bytes / 1e9, image.section[2].bytes / 1e9);
}

// ---------------------------------------------------------------- transfer
// Every chunk this rank needs goes once through use(buffer, chunk, second buffer) after its digest was found right.
template<class F> static void transfer(const Options& o, bool second, F use) {
    const uint64_t N = image.chunk_count(); const unsigned me = 1u << g_rank;
    if (o.fault == 8) bulk::stall_s = 3;
    bulk::Lanes lanes; const std::string e = caught([&] { lanes = bulk::tcp_lanes(o.lanes, g_rank, g_ctrl, tell, hear); });
    if (!e.empty()) stop(e);
    std::vector<std::atomic<uint8_t>> got(N); std::atomic<uint64_t> next{0}, bytes{0}; std::atomic<int> unpinned{0};
    boot::Acc sum[4]; std::mutex mu;  // read or receive, digest, use, send
    const double t0 = boot::clock_s(CLOCK_BOOTTIME);
    threads(o.lanes, [&](int i) {
        Buffer b(image.chunk); std::unique_ptr<Buffer> b2(second ? new Buffer(image.chunk) : nullptr);
        if (!b.pinned) ++unpinned;
        bulk::Lane& lane = *lanes[i]; boot::Acc a[4]; uint64_t n = 0;
        const std::string err = caught([&] {
            lane.attach(b.p, b.n);
            if (!g_rank) {
                for (uint64_t c; (c = next++) < N;) {
                    const uint64_t len = image.chunk_len(c); const unsigned who = image.chunk_ranks(c);
                    { boot::Span s(a[0]); file.read_raw(c, b.p); }
                    { boot::Span s(a[1]); if (wimg::digest(b.p, len) != image.chunks[c]) wimg::fail(std::string(o.image) + ": chunk " + std::to_string(c) + " of " + std::to_string(N) + " is damaged (digest)"); }
                    if (o.fault == 3 && c == N / 2) { fprintf(stderr, "rank 0: QE_WEIGHTS_FAULT 3 applied\n"); fflush(stderr); _exit(9); }
                    if (who & me) { boot::Span s(a[2]); use(b.p, c, b2 ? b2->p : nullptr); n += len; got[c] = 1; }
                    if (!(who & 2)) {  // say so: silence would look like a lost link
                        if (o.fault == 8) sleep(1);
                        lane.put({bulk::ALIVE, 0, {}}, nullptr);
                    } else {
                        boot::Span s(a[3]); const bool last = c + 1 == N;  // the last chunk always belongs to rank 1
                        if (o.fault == 2 && last) { fprintf(stderr, "rank 0: QE_WEIGHTS_FAULT 2 applied: chunk %llu not sent\n", (unsigned long long)c); continue; }
                        if (o.fault == 1 && last) { b.p[len / 2] ^= 1; fprintf(stderr, "rank 0: QE_WEIGHTS_FAULT 1 applied: chunk %llu\n", (unsigned long long)c); }
                        lane.put({c, len, image.chunks[c]}, b.p);
                    }
                }
                lane.put({}, nullptr);
            } else for (;;) {
                bulk::Frame f; { boot::Span s(a[0]); f = lane.get(b.p, b.n); }
                if (f.index == bulk::END) break;
                if (f.index == bulk::ALIVE) continue;
                if (f.index >= N || !(image.chunk_ranks(f.index) & me) || f.bytes != image.chunk_len(f.index)) wimg::fail("a chunk that is not expected was received");
                if (got[f.index].exchange(1)) wimg::fail("chunk " + std::to_string(f.index) + " received twice");
                { boot::Span s(a[1]); if (wimg::digest(b.p, f.bytes) != image.chunks[f.index]) wimg::fail("chunk " + std::to_string(f.index) + " was damaged on the way (digest)"); }
                if (o.fault == 4 && next++ == 2) { fprintf(stderr, "rank 1: QE_WEIGHTS_FAULT 4 applied\n"); fflush(stderr); _exit(9); }
                { boot::Span s(a[2]); use(b.p, f.index, b2 ? b2->p : nullptr); }
                n += f.bytes;
            }
        });
        if (!err.empty()) stop(err + (err.find("closed the transfer") != std::string::npos ? "; rank " + std::to_string(1 - g_rank) + " stopped, its log says why" : ""));
        bytes += n; std::lock_guard<std::mutex> l(mu); for (int k = 0; k < 4; ++k) sum[k].s += a[k].s;
    });
    std::string missing;
    for (uint64_t c = 0; c < N && missing.empty(); ++c) if ((image.chunk_ranks(c) & me) && !got[c]) missing = "chunk " + std::to_string(c) + " of " + std::to_string(N) + " never arrived";
    WK(cudaDeviceSynchronize());
    agree_or_stop(missing);
    const double s = boot::clock_s(CLOCK_BOOTTIME) - t0;
    char rate[48] = ""; if (!g_rank) snprintf(rate, sizeof rate, ", file %.2f GB/s", (image.data_end - wimg::PAGE) / 1e9 / s);
    fprintf(stderr, "rank %d: weight image: %.2f GB in %.2f s (%.2f GB/s%s), %d threads, seconds per thread: %s %.2f, digest %.2f, GPU %.2f, send %.2f%s%s\n", g_rank, bytes / 1e9, s, bytes / 1e9 / s,
            rate, o.lanes, g_rank ? "receive" : "read", sum[0].s / o.lanes, sum[1].s / o.lanes, sum[2].s / o.lanes, sum[3].s / o.lanes, unpinned ? ", buffers not pinned" : "", !g_rank && !file.direct ? ", through the page cache (direct reads refused)" : "");
}

// Rows kept apart (QE_PF_HEAVY, QE_HOT_OPTIONS): pack() appends their list to rp. The image holds rp without it; a matrix that has
// such rows gets its own longer rp here.
struct HeavyRows {
    WeightArena& arena; bool check;
    template<class T> void raw(const std::string&, T*&, size_t, bool = true) {}
    template<class T> void fixed(T&, T) {} void own(bool) {}
    void q4(const std::string&, Q4W&) {} void q6(const std::string&, Q6W&) {} void value(const char*, void*, size_t) {}
    bool want(bool expected, bool, const char*) { return expected; }
    void pw(const std::string&, PW& w) {
        std::vector<int> rp(w.rows + 1); WK(cudaMemcpy(rp.data(), w.rp, rp.size() * 4, cudaMemcpyDeviceToHost));
        const int apart = x12::heavy_index(rp, x12::heavy_min); if (!apart) return;
        void* p; WK(cudaMalloc(&p, rp.size() * 4)); WK(cudaMemcpy(p, rp.data(), rp.size() * 4, cudaMemcpyHostToDevice));
        g_dev_bytes += rp.size() * 4; if (check) { std::vector<int> back(rp.size()); WK(cudaMemcpy(back.data(), p, back.size() * 4, cudaMemcpyDeviceToHost)); if (back != rp) stop("QE_WEIGHTS_CHECK: the index of the rows kept apart is wrong on the GPU"); }
        arena.more.push_back(p); w.rp = (const int*)p; x12::heavy_map.emplace(w.rp, std::pair(w.rows, apart));
    }
};
static void heavy_rows(Model& m, bool check) {
    if (!x12::g_pf_heavy && !g_hot_path) return;
    HeavyRows v{m.arena, check};
    visit_weights(m, v);
}
static void check_gpu(Model& m, const Options& o) {
    const Attach a(image); Collect c; c.known = &a.have; visit_weights(m, c); digest_items(c.items, o.lanes);
    std::string bad; int n = 0; size_t bytes = 0;
    if (!c.drift.empty()) bad = c.drift;
    for (const Item& i : c.items) {
        const Tensor& t = *a.have.at(i.t.name); bytes += t.bytes;
        if (t.dig == i.t.dig && t.bytes == i.t.bytes && t.base == i.t.base && t.rows == i.t.rows && t.K == i.t.K && t.escapes == i.t.escapes) continue;
        if (++n <= 10) fprintf(stderr, "rank %d: QE_WEIGHTS_CHECK: tensor %s on the GPU is not the one of the image\n", g_rank, t.name.c_str());
    }
    if (n && bad.empty()) bad = std::to_string(n) + " tensors on the GPU differ from the image";
    agree_or_stop(bad);
    fprintf(stderr, "rank %d: QE_WEIGHTS_CHECK ok: %zu tensors, %.2f GB read back from the GPU, all as in the image\n", g_rank, c.items.size(), bytes / 1e9);
}
static Model load(const Options& o) {
    Model m{}; Attach a(image);
    visit_weights(m, a); a.plan();
    Ahead ahead;
    if (o.ahead) a.arena = ahead.start(a.bytes, size_t(o.piece_mb) << 20, o.fault);
    else { char* p; WK(cudaMalloc(&p, a.bytes)); a.arena = p; }
    m.arena.base = a.arena; m.arena.bytes = a.bytes; a.need.shrink_to_fit(); const auto runs = a.runs();
    visit_weights(m, a);  // find() adds nothing now
    if (o.fault == 7 && g_rank) { fprintf(stderr, "rank 1: QE_WEIGHTS_FAULT 7 applied\n"); sleep(35); }
    agree_or_stop("");  // both have their memory, or its addresses: the time limits of the transfer start here
    boot::mark("weights allocated");
    transfer(o, false, [&](const char* b, uint64_t c, char*) { overlap(runs, image.chunk_off(c), image.chunk_len(c), [&](uint64_t at, char* dev, uint64_t n) {
        { boot::Acc w; ahead.need(dev + n, w); if (w.n) { std::lock_guard<std::mutex> l(ahead.mu); ahead.waited.s += w.s; ahead.waited.n += w.n; } }
        copy(dev, b + at, n, cudaMemcpyHostToDevice); }); });
    ahead.finish();
    g_dev_bytes += a.bytes; g_x12_escapes += a.escapes; g_x12_weights += a.weights;
    if (!g_rank) file.close_file();
    boot::mark("weights read");
    if (o.fault == 5 && g_rank) { char* p = (char*)m.L[NL / 2].out.nb + 12345; char x; WK(cudaMemcpy(&x, p, 1, cudaMemcpyDeviceToHost)); x ^= 16; WK(cudaMemcpy(p, &x, 1, cudaMemcpyHostToDevice)); fprintf(stderr, "rank 1: QE_WEIGHTS_FAULT 5 applied\n"); }
    if (o.fault == 6 && g_rank) { std::swap(m.L[4].gu.sm, m.L[5].gu.sm); fprintf(stderr, "rank 1: QE_WEIGHTS_FAULT 6 applied\n"); }
    if (o.check == 1) { check_gpu(m, o); boot::mark("weights checked"); }
    heavy_rows(m, o.check == 1);
    if (g_load_sum) fprintf(stderr, "rank %d: QE_LOAD_SUM covers the checkpoint loader only: use QE_WEIGHTS_CHECK=1\n", g_rank);
    fprintf(stderr, "rank %d: %zu weights from the image in one area of %.2f GB, %zu ranges\n", g_rank, a.need.size(), a.bytes / 1e9, runs.size());
    return m;
}

// ---------------------------------------------------------------- after the checkpoint loader
static Collect collect(Model& m, const Options& o) {
    Collect c; visit_weights(m, c);
    if (o.fault == 9 && g_rank) { for (Item& i : c.items) { if (i.t.name == "ple.nk") i.t.bytes += 512; if (i.t.name == "ple.nq") i.t.bytes -= 512; } fprintf(stderr, "rank 1: QE_WEIGHTS_FAULT 9 applied\n"); }
    // Each plain array against what the loader put at that address: a sum alone hides errors that cancel out (dcI1, 25/12: +98304 and -12288).
    std::string wrong; for (const Item& i : c.items) if (i.t.kind == wimg::RAW) {
        const auto l = i.runs.empty() ? g_raw_len.end() : g_raw_len.find(i.runs[0].dev);
        if (l == g_raw_len.end() || l->second != i.t.bytes) wrong += (wrong.empty() ? "" : ", ") + i.t.name + " " + std::to_string(i.t.bytes) + " bytes in the list, " + (l == g_raw_len.end() ? "nothing" : std::to_string(l->second)) + " loaded";
    }
    if (c.drift.empty() && !wrong.empty()) c.drift = "the list of weights does not follow the loader: " + wrong;
    if (c.drift.empty() && !x12::g_pf_heavy && !g_hot_path && c.counted != g_dev_bytes) c.drift = "the list of weights holds " + std::to_string(c.counted) + " bytes, the loader counted " + std::to_string(g_dev_bytes);
    agree_or_stop(c.drift);
    return c;
}
static int compare(Model& m, const Options& o) {  // QE_WEIGHTS_CHECK=2
    Collect c = collect(m, o); const Attach a(image); std::vector<Run> runs; std::map<uint64_t, std::string> names; std::string bad; size_t bytes = 0;
    for (const Item& i : c.items) {
        auto h = a.have.find(i.t.name); const Tensor* t = h == a.have.end() ? nullptr : h->second;
        if (!t || t->bytes != i.t.bytes || t->base != i.t.base || t->rows != i.t.rows || t->K != i.t.K || t->escapes != i.t.escapes) { if (bad.empty()) bad = "tensor " + i.t.name + (t ? " has another shape in the image" : " is not in the image"); continue; }
        names[t->off] = t->name;
        for (const Run& r : i.runs) { runs.push_back({t->off + r.off, r.dev, r.bytes}); bytes += r.bytes; }
    }
    for (const auto& v : c.values) if (auto h = a.val.find(v.name); h == a.val.end() || *h->second != v.bytes) bad = "value " + v.name + " differs";
    agree_or_stop(bad);
    std::sort(runs.begin(), runs.end(), [](const Run& x, const Run& y) { return x.off < y.off; });
    std::mutex mu; std::map<std::string, uint64_t> wrong; std::atomic<uint64_t> seen{0};
    transfer(o, true, [&](const char* b, uint64_t k, char* back) {
        const uint64_t off = image.chunk_off(k);
        overlap(runs, off, image.chunk_len(k), [&](uint64_t at, char* dev, uint64_t n) {
            copy(back, dev, n, cudaMemcpyDeviceToHost); seen += n;
            if (!memcmp(back, b + at, n)) return;
            uint64_t d = 0; for (uint64_t i = 0; i < n; ++i) d += back[i] != b[at + i];
            std::lock_guard<std::mutex> l(mu); wrong[std::prev(names.upper_bound(off + at))->second] += d;
        });
    });
    int shown = 0; for (const auto& w : wrong) if (++shown <= 10) fprintf(stderr, "rank %d: QE_WEIGHTS_CHECK=2: tensor %s: %llu bytes differ\n", g_rank, w.first.c_str(), (unsigned long long)w.second);
    agree_or_stop(!wrong.empty() ? std::to_string(wrong.size()) + " tensors differ between the checkpoint loader and the image" : seen != bytes ? "only " + std::to_string(seen) + " of " + std::to_string(bytes) + " bytes were compared" : "");
    fprintf(stderr, "rank %d: QE_WEIGHTS_CHECK=2 ok: %zu tensors, %llu bytes from the checkpoint loader identical to the image\n", g_rank, c.items.size(), (unsigned long long)seen);
    return 0;
}
static std::string pack_items(const Collect& c) { wimg::Image m; for (const Item& i : c.items) m.tensors.push_back(i.t); m.values = c.values; return m.table(); }
static int build(Model& m, const Options& o, const char* dir) {
    Collect c = collect(m, o); digest_items(c.items, o.lanes);
    const auto mine = keys(); wimg::Image img; std::string plan; wimg::Writer out;
    char z[160]; snprintf(z, sizeof z, "%llu negative zeros of packed matrices became +0, %llu words of %llu compared are otherwise wrong", x12_audit.zeros, x12_audit.wrong, x12_audit.words);
    fprintf(stderr, "rank %d: x12 against the checkpoint: %s\n", g_rank, z);
    agree_or_stop(x12_audit.wrong || x12_audit.words != g_x12_weights ? std::string("packing does not give the checkpoint back: ") + z : "");
    // the same checkpoint on both ranks, and the one that was loaded
    std::string whole; const double t1 = boot::clock_s(CLOCK_BOOTTIME);
    agree_or_stop(caught([&] { whole = wimg::source_contents(dir, sources(dir), o.lanes); unchanged_files(); if (sources_stamp(dir) != stamp_at_start || wimg::source_stamp(dir, sources(dir)) != checkpoint_at_start) wimg::fail("the checkpoint, the draft head or the hot vocabulary changed while it was loaded"); }));
    tell_text(whole); const std::string other = hear_text();
    if (other != whole) stop("the two ranks have different checkpoints: [" + whole + "] here, [" + other + "] on rank " + std::to_string(1 - g_rank));
    fprintf(stderr, "rank %d: checkpoint read whole in %.1f s, the same on both ranks: %s\n", g_rank, boot::clock_s(CLOCK_BOOTTIME) - t1, whole.c_str());
    if (g_rank) tell_text(pack_items(c));
    else {
        const std::string t = hear_text(), e = caught([&] {
            std::vector<Tensor> list[2]; for (const Item& i : c.items) list[0].push_back(i.t);
            // the same reader as a file's table: keys, values, tensors, no chunk yet
            wimg::In in{t}; if (in.u64()) wimg::fail("list of rank 1");
            img.values = c.values;
            for (uint64_t n = in.count(12); n; --n) { wimg::Value v; v.name = in.str(); v.rank = in.u32(); v.bytes = in.str(); img.values.push_back(v); }
            for (uint64_t n = in.count(68); n; --n) { Tensor x; x.name = in.str(); x.rank = in.u32(); x.kind = in.u32(); x.off = in.u64(); x.bytes = in.u64(); x.base = in.u32(); x.rows = in.u32(); x.K = in.u32(); x.escapes = in.u64(); x.dig = in.dig(); list[1].push_back(x); }
            wimg::place(img, list);
            img.keys = mine; img.keys["checkpoint"] = whole; img.keys["checkpoint stamp"] = checkpoint_at_start; img.keys["note: negative zeros, rank 0"] = z; img.keys["note: built by"] = qe_build();
            img.chunks.resize(img.chunk_count()); img.header(img.table()); img.check();
            fprintf(stderr, "rank 0: weight image: %llu bytes: common %llu, rank 0 %llu, rank 1 %llu, table %llu\n", (unsigned long long)img.file_bytes, (unsigned long long)img.section[0].bytes,
                    (unsigned long long)img.section[1].bytes, (unsigned long long)img.section[2].bytes, (unsigned long long)(img.file_bytes - img.data_end));
            wimg::Writer::room(o.build, img.file_bytes, o.max_use);
            if (strlen(o.build) + 16 > sizeof partial) wimg::fail("path too long");
            atexit(drop_partial); for (int g : {SIGTERM, SIGINT, SIGHUP}) signal(g, on_signal);
            creating = 1;
            const std::string bad = caught([&] { out.open(o.build); strcpy(partial, out.partial.c_str()); partial_there = true; });
            if (const int g = creating.exchange(0); g > 1) on_signal(g - 1);
            if (!bad.empty()) wimg::fail(bad);
            out.reserve(img.file_bytes);
        });
        plan = img.table(); tell_text(e); if (!e.empty()) stop(e);
        tell_text(img.header(plan)); tell_text(plan);
    }
    if (g_rank) {
        const std::string e = hear_text(); if (!e.empty()) stop("refused by rank 0: " + e);
        const std::string head = hear_text(), table = hear_text(), bad = caught([&] { img = wimg::Image::parse(head, table); });
        if (!bad.empty()) stop(bad);
    }
    // where the bytes of this rank lie in the file: the common blobs come from rank 0
    std::map<std::string, const Item*> by; for (const Item& i : c.items) by[i.t.name] = &i;
    std::vector<Run> runs;
    for (const Tensor& t : img.tensors) if ((int)t.rank == g_rank && (!g_rank || t.off >= img.section[wimg::RANK1].off)) for (const Run& r : by.at(t.name)->runs) runs.push_back({t.off + r.off, r.dev, r.bytes});
    std::sort(runs.begin(), runs.end(), [](const Run& a, const Run& b) { return a.off < b.off; });
    bulk::Lanes lane; std::string e = caught([&] { lane = bulk::tcp_lanes(1, g_rank, g_ctrl, tell, hear); }); if (!e.empty()) stop(e);
    const wimg::Section& far = img.section[wimg::RANK1]; const double t0 = boot::clock_s(CLOCK_BOOTTIME);
    Buffer b(img.chunk), b2(img.chunk); const uint64_t N = img.chunk_count();
    if (g_rank) hear_text();  // rank 0 has written everything else: nothing waits on the lane before that
    bool told = false;
    e = caught([&] {
        for (uint64_t k = 0; k < N; ++k) {
            const uint64_t off = img.chunk_off(k), len = img.chunk_len(k), lo = std::max(off, far.off), hi = off + len;  // [lo, hi): bytes of rank 1
            if (g_rank && lo >= hi) continue;
            memset(b.p, 0, len);
            overlap(runs, off, len, [&](uint64_t at, char* dev, uint64_t n) { WK(cudaMemcpy(b.p + at, dev, n, cudaMemcpyDeviceToHost)); });
            if (g_rank) { lane[0]->put({k, hi - lo, wimg::digest(b.p + (lo - off), hi - lo)}, b.p + (lo - off)); continue; }
            if (lo < hi) {
                if (!told) { tell_text(""); told = true; }
                const bulk::Frame f = lane[0]->get(b2.p, b2.n);
                if (f.index != k || f.bytes != hi - lo || wimg::digest(b2.p, f.bytes) != f.dig) wimg::fail("chunk " + std::to_string(k) + " of rank 1 was damaged on the way");
                memcpy(b.p + (lo - off), b2.p, f.bytes);
            }
            img.chunks[k] = wimg::digest(b.p, len); out.append(b.p, len);
            if (k % 64 == 63) fprintf(stderr, "rank 0: weight image: %.1f of %.1f GB written\n", (off + len) / 1e9, img.file_bytes / 1e9);
        }
        if (!g_rank && !told) tell_text("");
    });
    if (!e.empty()) stop(e);  // at once: the other rank may be blocked on the lane
    agree_or_stop("");        // nothing gets the final name before rank 1 has ended well
    if (!g_rank) e = caught([&] {
        const std::string t = img.table(), h = img.header(t); const uint64_t n = wimg::up(t.size());
        Buffer tb(n), hb(wimg::PAGE); memcpy(tb.p, t.data(), t.size()); memcpy(hb.p, h.data(), wimg::PAGE);
        out.commit(tb.p, n, hb.p); partial_there = false;
    });
    agree_or_stop(e);
    if (!g_rank) fprintf(stderr, "rank 0: weight image %s written: %s, %llu bytes, %.1f s\n", img.id.hex().c_str(), o.build, (unsigned long long)img.file_bytes, boot::clock_s(CLOCK_BOOTTIME) - t0);
    return 0;
}
}  // namespace wl

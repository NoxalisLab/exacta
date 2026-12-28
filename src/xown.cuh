#pragma once
#include "xown.hpp"
#include <ctime>

namespace xb {
static int mode = tile_mode("QE_XOWN_BALANCE");
static int minimum, cap, fault;
static U balanced, parity, gaps[2], words;
static bool applied;
struct Status {
    int cnt[2], bad, injected;
    U gap[2];
};
struct Device {
    Status status;
    int owner[256];
    U tag, check[4];
};
static Device* d;
static Status* h;
static int* labels;
static float* ref;
static U* result;
static int checking;

static const char* refused(int m) {
    if (fault && (!m || (fault == 2 && m != 2)))
        return "FAULT needs balance enabled (FAULT=2 needs mode 2)";
    if (!m) return nullptr;
    if (g_world != 2 || g_no_comm || !g_prompt_xown || g_prompt_own)
        return "needs two communicating ranks, QE_PROMPT_XOWN on and QE_PROMPT_OWN=0";
    if (cap <= g_gemv_rows || cap < minimum || cap <= 0 || cap > x12::max_rows)
        return "needs grouped prompt scratch reaching QE_XOWN_BALANCE_MIN";
    return nullptr;
}

static bool option(const char* key, int& value, int lo, int hi) {
    const char* p = getenv(key);
    if (!p) return true;
    char* end;
    long n = strtol(p, &end, 10);
    if (end == p || *end || n < lo || n > hi) {
        fprintf(stderr, "%s must be %d..%d\n", key, lo, hi);
        return false;
    }
    value = int(n);
    return true;
}

// Two tables that differ can ask for unequal message sizes, and NCCL may then never end. Same guard as every RDMA exchange
// of the pass: the watchdog thread and QE_RDMA_TIMEOUT_MS (0: no limit). mark[0] is written by the GPU just before the
// exchange and mark[1] just after it, so the time of the layers around it does not count.
static volatile unsigned* mark;
static unsigned sent;
static std::atomic<long long> longest{0};  // ms, seen by the watchdog every 20 ms
static long long now_ms() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec*1000LL + t.tv_nsec/1000000;
}
[[noreturn]] static void fail(const char* why) {
    char msg[256];
    int n = snprintf(msg, sizeof msg,
        "rank %d QE_XOWN_BALANCE_CHECK FAILED: %s; owner tables may differ between ranks\n", g_rank, why);
    if (n > 0) (void)write(2, msg, std::min(n, 255));
    rx_release();
    _exit(3);
}
static void call(ncclResult_t r) {
    if (r == ncclSuccess) return;
    if (mode) fail(ncclGetErrorString(r));
    fprintf(stderr, "NCCL %s in the compact exchange\n", ncclGetErrorString(r));
    exit(1);
}
static bool waiting() { return mark && mark[0] != mark[1]; }
static void tick() {  // watchdog thread: neither CUDA nor NCCL is called
    static unsigned seen;
    static long long since;
    if (!waiting()) { seen = 0; return; }
    const unsigned n = mark[0];
    if (seen != n) { seen = n; since = now_ms(); return; }
    const long long ms = now_ms() - since;
    if (ms > longest.load()) longest.store(ms);
    if (g_rx_timeout_ms > 0 && ms > g_rx_timeout_ms) fail("no end of the compact exchange within QE_RDMA_TIMEOUT_MS");
}
static void ready() {
    CK(cudaMalloc(&d, sizeof(Device)));
    CK(cudaMemset(d, 0, sizeof(Device)));
    CK(cudaMallocHost(&h, sizeof(Status)));
    unsigned* m;
    CK(cudaMallocHost(&m, 2*sizeof(unsigned)));
    m[0] = m[1] = 0;
    mark = m;
    CK(cudaMalloc(&labels, size_t(cap)*8*sizeof(int)));
    if (mode == 2) {
        CK(cudaMalloc(&ref, size_t(cap)*H*sizeof(float)));
        CK(cudaMallocHost(&result, sizeof(d->check)));
    }
}

static void inspect() {
    if (h->bad) fail("owner fingerprint mismatch");
    applied |= h->injected != 0;
    if (checking) {
        if (result[3]) fail("peer owner fingerprint mismatch");
        if (result[0]) fail("routed partial sum mismatch");
        if (result[1] != 2ULL*checking*H) fail("not every word was compared");
        words += result[1]/2;
        applied |= result[2] != 0;
        checking = 0;
    }
}

// Use the prompt staging-buffer wait at the tail instead of the head.
// No subsequent prepare can overwrite these pinned inputs until it returns.
static void finish(cudaStream_t st) {
    CK(cudaMemcpyAsync(h, &d->status, sizeof(Status), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    inspect();
    gaps[0] = h->gap[0];
    gaps[1] = h->gap[1];
}
static void report() {
    if (d) fprintf(stderr, "rank %d QE_XOWN_BALANCE balanced=%llu parity=%llu gap_before=%.1f gap_after=%.1f words=%llu exchange_max_ms=%lld\n",
                   g_rank, balanced, parity, gaps[0]*.5, gaps[1]*.5, words, longest.load());
}

static __global__ void plan(int* hist, int tiles, Device* a, bool balance, int inject,
                            int rank, const int* ids, int T) {
    pdl_enter();
    __shared__ int c[256], order[256], owner[256], counts[256], left[256];
    __shared__ U tags[256];
    int e = threadIdx.x, n = 0;
    for (int j = 0; j < tiles; ++j) n += hist[j*256+e];
    counts[e] = n;
    c[e] = cost(n);
    if (inject == 3) {
        int l = 0;
        for (int i = 0; i < 4*T; ++i) l += ids[8*(i/4)+i%4] == e;
        left[e] = l;
    }
    __syncthreads();
    if (balance) order[position(c,e)] = e;
    __syncthreads();
    if (!e) {
        Gap g = assign(c, order, owner, balance);
        a->status.gap[0] += g.before;
        a->status.gap[1] += g.after;
        if (inject == 1) {
            owner[order[0]] ^= 1;
            a->status.injected = 1;
        }
        if (inject == 3 && swap_equal(counts, left, owner)) a->status.injected = 1;
    }
    __syncthreads();
    int r = owner[e];
    a->owner[e] = r;
    tags[e] = term(e, n, r);
    // Removing whole bins preserves all ranks within the surviving bins.
    if (r != rank)
        for (int j = 0; j < tiles; ++j) hist[j*256+e] = 0;
    for (int stride = 128; stride; stride >>= 1) {
        __syncthreads();
        if (e < stride) tags[e] ^= tags[e+stride];
    }
    if (!e) a->tag = tags[0];
}

static __global__ void mask(const int* ids, int* own, int* side, int pairs, Device* a, int rank) {
    pdl_enter();
    int p = blockIdx.x*256 + threadIdx.x;
    if (p < pairs) {
        unsigned e = ids[p];
        if (e >= 256) { atomicExch(&a->status.bad, 1); e = 0; }
        int r = a->owner[e];
        side[p] = r;
        own[p] = r == rank ? int(e) : 256;
    }
}

static const int* roles(const int* ids) { return mode ? labels : ids; }

static __global__ void seal(Device* a, U* tx, U* rx, volatile unsigned* mark, unsigned n) {
    pdl_enter();
    *tx = a->tag;
    *rx = ~a->tag;  // A short transfer must not validate a stale trailer.
    mark[0] = n;
}

static __global__ void verify(Device* a, const U* rx, int* ridx, int n, volatile unsigned* mark, unsigned id) {
    pdl_enter();
    if (!threadIdx.x) mark[1] = id;
    if (!threadIdx.x && *rx != a->tag) a->status.bad = 1;
    if (ridx)
        for (int i = threadIdx.x; i < n; i += 256)
            if (!ridx[i]) { ridx[i] = 1; a->check[2] = 1; }
}

static __global__ void compare(Device* a, const float* y, int ld, const float* base) {
    pdl_enter();
    int t = blockIdx.x;
    unsigned bad = 0;
    for (int i = threadIdx.x; i < H; i += 256)
        bad += __float_as_uint(y[t*ld+i]) != __float_as_uint(base[t*H+i]);
    if (bad) atomicAdd(a->check, (U)bad);
    if (!threadIdx.x) atomicAdd(a->check+1, (U)H);
    if (!threadIdx.x && !t) a->check[3] = a->status.bad;
}

static void check(const float* ex, int T, int ld, cudaStream_t st) {
    compare<<<T,256,0,st>>>(d, ex, ld, ref);
    CK(cudaGetLastError());
    NC(ncclAllReduce(d->check, d->check, 4, ncclUint64, ncclSum, g_comm, st));
    CK(cudaMemcpyAsync(result, d->check, sizeof(d->check), cudaMemcpyDeviceToHost, st));
    checking = T;
}
}

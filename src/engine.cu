// Exacta: a dedicated inference engine for Qwen4-35B-A3B (BF16), written from scratch.
// Runs on one GPU or tensor-parallel over two DGX Sparks (NCCL over ConnectX). Validation target: the
// reference BF16 model (engine/spec).
//
// Tensor-parallel split (W = 2): attention by head, every routed expert and the shared expert along their
// intermediate dimension, LM head by vocabulary; hyper-connections, router and PLE are replicated. Partial
// outputs are summed in fp32 and rounded once, as the single-GPU arithmetic does.
//
//   exacta score    MODEL_DIR TOKENS_FILE      -> per position: next-token logprob and top-2 (for validation)
//   exacta generate MODEL_DIR TOKENS_FILE N    -> greedy decode of N tokens, prints ids and tok/s
#include <chrono>
#include <csignal>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <atomic>
#include <thread>
#include <sys/mman.h>

#include <nccl.h>
#include <unistd.h>

#include <cooperative_groups.h>
#include "blocks.cuh"
#undef PDL_LINE_OFS
#define PDL_LINE_OFS 0
#include "gemm_x12.cuh"
#include "safetensors.hpp"
#include "boot.hpp"
#include "x12_audit.hpp"
#line 35
#include "ilv_runs.cuh"
#include "waves_plan.hpp"
#include "lwide_math.hpp"
#include "prompt_pass.cuh"
#include "gdn_defer_plan.hpp"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

constexpr int NL = 40, VOCAB = 248320, MAXT = 8, EOS = 248044; static const bool g_past_end = getenv("QE_PAST_END") && atoi(getenv("QE_PAST_END")) == 1; static bool ended(int x) { return x == EOS && !g_past_end; }  // bench only: answers of a fixed length
#include "defaults.hpp"
#line 44
static long g_captures = 0;       // graphs captured so far, target and drafts
static int MAXLEN = 262144;  // context capacity per sequence (env QE_MAX_CONTEXT); caches are sized for it
static int NSLOT = 1;        // sequences decoded together (env QE_SLOTS, 1..BMAX); each has its own caches and states
static int g_seg_grid = 1;   // segment rows of the per-sequence launch grids (= NSLOT: a step never has more segments)
// Full-depth slots, then QE_SAT_MTP snapshots per remaining slot (none by default).
static const int g_sat_mtp = [] {
    const char* v = getenv("QE_SAT_MTP");
    if (!v) return 3;  // default 3 with QE_ROW_POLICY=9 (dc87: never below depth-1 by more than 0.6 %, code/reason +5..8 % at 64 streams)
    if (*v >= '0' && *v <= '7' && !v[1]) return *v - '0';
    fprintf(stderr, "QE_SAT_MTP must be 0..7\n"); exit(2);
}();
static bool g_snap_dyn = false;
static int g_draft_depth = g_sat_mtp;  // scheduler cap, independent of allocated capacity
static int g_row_policy = 0;
static bool marginal_rows() { return g_row_policy == 7 || g_row_policy == 8 || g_row_policy == 9; }
static bool g_row_ewma = false;  // policy 6 uses scheduler 5 with a different promotion rule
static int g_sat_snap = [] {
    const char* v = getenv("QE_SAT_SNAP");
    if (!v) return g_sat_mtp >= 3 ? g_sat_mtp : 0;
    if (g_sat_mtp && *v >= '1' && *v <= '7' && !v[1] && *v - '0' >= g_sat_mtp)
        return *v - '0';
    fprintf(stderr, "Require 1 <= QE_SAT_MTP <= QE_SAT_SNAP <= 7\n"); exit(2);
}();
static int g_sat_rows = 0;
static int g_snap_layout = g_sat_snap ? -g_sat_snap : g_sat_mtp;
static int g_row_repeat = 0;  // QE_ROW_REPEAT, repeat.hpp
static bool split_snaps() { return g_snap_dyn || g_row_policy == 5; }
#define SNAP_KERNEL(k) (s.spill ? k<1, true> : \
    split_snaps() ? (s.plain_decode && !g_gdn_replay ? k<0> : k<1>) : \
    g_sat_snap == 1 ? k<-1> : g_sat_snap == 2 ? k<-2> : \
    g_sat_snap == 3 ? k<-3> : g_sat_snap == 4 ? k<-4> : g_sat_snap == 5 ? k<-5> : \
    g_sat_snap == 6 ? k<-6> : g_sat_snap == 7 ? k<-7> : \
    s.plain_decode && !g_gdn_replay ? k<0> : g_sat_mtp == 1 ? k<1> : g_sat_mtp == 2 ? k<2> : k<0>)
static int NSPEC = 1;
static int snap_depth(int slot) {
    static const bool asked = getenv("QE_SAT_SNAP");  // an explicit limit is kept
    if (g_row_repeat && !asked && split_snaps() && slot < 8) return SNAPS;  // the first eight slots always own seven entries in this layout
    return g_sat_snap ? g_sat_snap : (slot < NSPEC ? SNAPS : g_sat_mtp);
}
constexpr float EPS = 1e-6f;
constexpr int HC_DI = HC_R + HC;  // packed down + injection outputs per token

static size_t g_dev_bytes = 0;
static int g_rank = 0, g_world = 1;
static ncclComm_t g_comm;
#define NC(x) do { ncclResult_t r_ = (x); if (r_ != ncclSuccess) { fprintf(stderr, "NCCL %s at %s:%d\n", ncclGetErrorString(r_), __FILE__, __LINE__); exit(1); } } while (0)

// Local (per-GPU) sizes
static int KH() { return 16 / g_world; }          // GDN key heads
static int VH() { return 32 / g_world; }          // GDN value heads
static int GCH() { return 4 * KH() * 128; }       // GDN conv channels
static int QH() { return 16 / g_world; }          // attention query heads
static int NKV() { return 2 / g_world; }          // attention KV heads
static int IL() { return 512 / g_world; }         // shared-expert intermediate size (split)
static int KL() { return 8 / g_world; }           // routed experts per token computed here (each GPU holds all experts)
static int VL() { return VOCAB / g_world; }       // vocabulary rows of the LM head

static int g_att_exact = 0;  // QE_ATT_EXACT=1: fp32 probabilities in attention (measurement)
// Short prompt chunks (<= QE_GEMV_ROWS rows) use the decode kernels (GEMV, grouped experts): reading each
// weight a few times beats the tensor-core GEMM at this size.
static int g_gemv_rows = 64;
static int g_parity_rows = 1 << 30;  // QE_PARITY_ROWS: steps of at least this many rows use parity placement
static int g_prompt_parity_rows = 6;  // QE_PROMPT_PARITY_ROWS
// QE_BALANCE_ROWS (default 16, 8 = as before): decode steps of 9..N rows also swap token groups between the GPUs (k_balance_groups16)
static int g_balance_rows = getenv("QE_BALANCE_ROWS") ? std::max(8, std::min(16, atoi(getenv("QE_BALANCE_ROWS")))) : 16;
static bool g_prompt_own = false;     // QE_PROMPT_OWN=1: prompt experts given to GPUs by load instead of parity
// QE_PROMPT_XOWN (default 1; compact exchange since 16/12, the full [T][4][H] exchange measured no faster): prompt chunks above QE_GEMV_ROWS compute each routed expert on one rank (k_own_ids, blocks.cuh),
// same partial sums bit for bit; 2 = also run the previous split (each rank its 4 slots) and compare the partial sums (test)
static int g_prompt_xown = 1;
static int g_gemm_rows = 16;  // QE_GEMM_ROWS: prompt chunks above this many rows use the tensor-core GEMM for dense matrices
static bool g_balance = true;
static bool g_fuse_up = !getenv("QE_FUSE_UP") || atoi(getenv("QE_FUSE_UP")) != 0;  // HC silu + up + gate mix in one kernel
static bool g_fuse_norm = !getenv("QE_FUSE_NORM") || atoi(getenv("QE_FUSE_NORM")) != 0;  // combine + next HC norm in one kernel  // QE_BALANCE=0: no per-step group swaps (k_balance_groups)
// QE_TRIM=1 (default on since 14/12/2026, QE_TRIM=0 turns it off; Codex trim14): a step of one non-prompt segment launches the GDN/PLE state kernels
// with one grid row instead of BMAX (the other rows only returned), and with whole experts the shared SiLU
// activation and the BF16 pack share one launch (k_shared_pack8). Same arithmetic per element.
static bool trim_plan=(getenv("QE_TRIM") ? atoi(getenv("QE_TRIM")) : 1)!=0, trim_active=false;
static bool g_lazy_head = true;   // QE_LAZY_HEAD (default 1 in serve mode, 0 elsewhere): LM head through a low-precision pre-pass and an anchored threshold (blocks.cuh), exact top-k
static int g_lazy_b1 = 4, g_lazy_bk = 6;  // pre-pass bits for k = 1 and for 1 < k <= g_lazy_kmax (QE_LAZY_HEAD=1: 4 and 6, 4: 4 and 4, 6: 6 and 6)
static int g_lazy_kmax = 63;      // QE_LAZY_KMAX (<= 63): a larger top_k, and top-p without top-k, use the full head
static int g_lazy_check = 0;      // QE_LAZY_CHECK=1: also run the full head, abort on any difference (kept values, dropped tokens, selected tokens)
static long g_lazy_stats = 0;     // QE_LAZY_STATS=N: survivor statistics on stderr every N rows
static bool g_lazy_on = false;    // lazy head in use (= g_lazy_head, unless a QE_LAZY_AB schedule switches it between requests)
static float g_lazy_fault = 1.f;  // test only (QE_LAZY_AB mode 2): scales the error bound; < 1 makes the pre-pass unsound, which QE_LAZY_CHECK must catch
// QE_LAZY_MAXROWS (default 8): the lazy head serves only target steps of at most this many rows; larger steps
// (several sequences, measured slower with the lazy head at ~10 rows) take the full head. Both paths give the
// same logits for every token a selection can keep, so the choice changes the speed only. Same on both ranks
// (handshake): the lazy head exchanges its anchors.
static int g_lazy_maxrows = 8;
static bool lazy_rows(int T) { return g_lazy_on && T <= g_lazy_maxrows; }
// QE_LAZY_WIDE (default 0): steps of QE_LAZY_WIDE_MIN (64) to 192 rows take a certified filter in front of the BF16 head
// (lwide.cuh, docs/TETE-LARGE-BORNE.md). 2: also the full head, computed apart, and exit on any difference (test).
// QE_LAZY_WIDE_CAP: survivors kept per row and rank, more = full head for the step. QE_LAZY_WIDE_FAULT, with 2 only:
// 1 = bound too small, 2 = one wrong bit in a recomputed logit, 3 = threshold too high; the check must stop the engine.
static int g_lw = 0, g_lw_min = 64, g_lw_cap = 16384, g_lw_fault = 0;
static int g_head_count = 0;        // QE_HEAD_COUNT=N: every N-th wide sampled step counts the survivors of a filtered head (head_count.cuh), serves nothing from it
static int g_head_count_min = 64;   // QE_HEAD_COUNT_MIN: rows from which a step counts
static float g_head_count_f = 2.f;  // QE_HEAD_COUNT_WIDEN: factor of the widened bounds, at least 1
#line 126
static int g_att_fused = getenv("QE_ATT_FUSED") ? atoi(getenv("QE_ATT_FUSED")) : 0;  // prompt chunks: k_attn_fused (same bits)
static int g_att6 = getenv("QE_ATT6") ? atoi(getenv("QE_ATT6")) : 1;    // split attention: k_attn_split6<4> (4 heads per warp for the scores, 2 heads x 4 dims for P.V; same bits)
static int g_att_c2 = getenv("QE_ATT_C2") ? atoi(getenv("QE_ATT_C2")) : 1;  // k_attn_combine2 (piece maxima and scales staged once; same bits)
static int g_att_sub = getenv("QE_ATT_SUB") ? atoi(getenv("QE_ATT_SUB")) : 32;  // > 0: attention of a step in sub-batches of this many rows (partials stay in L2; same bits)
static bool g_split_attn = true;  // QE_SPLIT_ATTN=0: one block per (head, row) (previous kernel)
static bool g_no_comm = false;  // timing experiment only: skips the exchanges (wrong results)

// A step is replayed as CUDA graph segments separated by exchanges issued directly on the stream:
// NCCL collectives captured inside a graph measured 2-2.5x slower (43 vs 18 us for 8 KB).
struct PfRange { const char* p; size_t n; };
static bool g_inline_rx = getenv("QE_GRAPH_RX") && atoi(getenv("QE_GRAPH_RX"))==1;
static const int g_rx_one_max = getenv("QE_RX_ONE_MAX") ? std::max(5, std::min(64, atoi(getenv("QE_RX_ONE_MAX")))) : 5;  // QE_GRAPH_RX=1: one graph per step up to this many rows (<= DMAX)
static std::vector<uint32_t>* g_capture_rx=nullptr;
struct Segment {
    cudaGraphExec_t exec; float* buf; size_t n;
    std::vector<std::pair<const void*, size_t>> w;  // weights this segment reads (capture time)
    std::vector<uint32_t> packets;
    PfRange* pf = nullptr; int npf = 0;             // device list: the next segment's weights, prefetched during the exchange
    int fmt = 0;                                    // packet format of the exchange (RX_FMT_*)
    IlvRuns ilv; PadRuns pad; RouterRuns rtr; GdnRuns gdn; HcPartsRuns hcp; PlanRuns plan; WaveRuns wav;  // SIMT MoE, padded, router, recurrence, cut HC, planned MoE and QE_WAVES launches captured in this segment
};
static std::vector<Segment>* g_cap = nullptr;  // non-null while capturing a segmented step
static std::vector<std::pair<const void*, size_t>> g_segw;
static size_t g_pf_bytes = 0;  // QE_PREFETCH_MB (default off: measured no gain on GB10)
static cudaStream_t g_pfs = nullptr; static cudaEvent_t g_pfe = nullptr;

// L2 prefetch of weight ranges (a cache hint only: results do not change).
__global__ void k_l2_prefetch(const PfRange* __restrict__ r, int n) { pdl_enter();
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x, nt = (size_t)gridDim.x * blockDim.x;
    for (int i = 0; i < n; i++) {
        const char* p = r[i].p; const size_t lines = (r[i].n + 127) / 128;
        for (size_t l = tid; l < lines; l += nt) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(p + l * 128));
    }
}

static int g_segtime = getenv("QE_SEGTIME") ? atoi(getenv("QE_SEGTIME")) : 0;  // diagnosis: per-segment graph and exchange times
static void end_segment(cudaStream_t st, float* buf, size_t n, int fmt = 0) {
    cudaGraph_t g; CK(cudaStreamEndCapture(st, &g));
    if (g_lw && !buf && !g_cap->empty()) {  // QE_LAZY_WIDE with the split HC: nothing follows the step's last exchange
        size_t nn = 0; CK(cudaGraphGetNodes(g, nullptr, &nn));
        if (!nn) { CK(cudaGraphDestroy(g)); g_segw.clear(); return; }
    }
    if (g_segtime) { size_t nn = 0; CK(cudaGraphGetNodes(g, nullptr, &nn)); fprintf(stderr, "rank %d segment %zu: %zu kernels, exchange %zu floats\n", g_rank, g_cap->size(), nn, buf ? n : 0); }
    cudaGraphExec_t e; CK(cudaGraphInstantiate(&e, g, 0)); CK(cudaGraphDestroy(g));
    g_cap->push_back({e, buf, n, std::move(g_segw)});
    g_cap->back().fmt = fmt;
    g_cap->back().ilv = g_ilv_captured; g_ilv_captured = IlvRuns{}; g_cap->back().pad = g_pad_captured; g_pad_captured = PadRuns{}; g_cap->back().rtr = g_router_captured; g_router_captured = RouterRuns{}; g_cap->back().gdn = g_gdn_captured; g_gdn_captured = GdnRuns{}; g_cap->back().hcp = g_hcp_captured; g_hcp_captured = HcPartsRuns{}; g_cap->back().plan = g_plan_captured; g_plan_captured = PlanRuns{}; g_cap->back().wav = g_wave_captured; g_wave_captured = WaveRuns{};
    g_segw.clear();
}
__global__ void k_add_f32(float* __restrict__ a, const float* __restrict__ b, size_t n) { pdl_enter();
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}
// Sum of the two GPUs' fp32 partials. Default: one exchange with the peer and a local add (one network
// hop instead of the ring's two; measured 25 vs 33 us for 16384 floats). a + b == b + a in fp32, so both
// GPUs hold the same bits, equal to the allreduce's. QE_EXCHANGE=0: ncclAllReduce.
static bool g_exchange = true; static float* g_xbuf = nullptr; static size_t g_xcap = 0;
static bool g_hc_decode = !getenv("QE_HC_DECODE") || !strcmp(getenv("QE_HC_DECODE"), "1");  // default on (validated dc30)
#include "rdma.cuh"
static const bool g_hc_rows = !getenv("QE_HC_ROWS") || atoi(getenv("QE_HC_ROWS")) == 1;  // default on (validated dc21)
static bool g_hc_active = false;  // eager TP2 target prompt only, never MTP

// A scatter sends the peer's rows and adds into ours. A replicated block exchanges all rows.
static void peer_add(float* p, float* tmp, size_t n, bool scatter, ncclComm_t cm, cudaStream_t st,
                     bool defer_add = false) {
    if (scatter) n /= 2;
    NC(ncclGroupStart());
    NC(ncclSend(p + (scatter ? (1 - g_rank) * n : 0), n, ncclFloat, 1 - g_rank, cm, st));
    NC(ncclRecv(tmp, n, ncclFloat, 1 - g_rank, cm, st));
    NC(ncclGroupEnd());
    if (defer_add) return;
    k_add_f32<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(p + (scatter ? g_rank * n : 0), tmp, n);
    CK(cudaGetLastError());
}
static void reserve_xbuf(size_t n, cudaStream_t st) {
    if (n > g_xcap) { CK(cudaStreamSynchronize(st)); if (g_xbuf) CK(cudaFree(g_xbuf)); g_xcap = std::max(n, (size_t)1 << 20); CK(cudaMalloc(&g_xbuf, g_xcap * 4)); }
}
// fmt: RX_FMT_SUM, or a packed format that only the RDMA exchange carries (whole-expert MoE packets).
constexpr int SPLIT_MOEC = -2;  // segment length = shared prefix in floats
constexpr int SPLIT_SUM = -1;  // host-only segment tag, never sent on the wire
constexpr int GATHER_HC = -3;  // host-only, n is one rank's half in 32-bit words
static bool g_tp_early = !getenv("QE_TP_EARLY") || !strcmp(getenv("QE_TP_EARLY"), "1");  // default on
static int g_wide_fix = tile_mode("QE_WIDE_FIX", 1);  // default on (dc84: +3.9 % at 192 rows, +4.8 % at 256, neutral at 128)
static const int g_mtp_last = tile_mode("QE_MTP_LAST");
static int g_mtp_head1 = tile_mode("QE_MTP_HEAD1"), g_mtp_kv = tile_mode("QE_MTP_KV", !getenv("QE_V15") || !strcmp(getenv("QE_V15"), "0"));  // mtp_kv.cuh; default on in v14 (dcL7), off with QE_V15=1 until its words are compared there
static unsigned* head1_save;
static int head1_pending;
// QE_RX_SPLIT=1 (default 0): a sum larger than one RDMA packet (prompt rows only) goes by packets of 160 rows of 2 H floats, one after the
// other, instead of NCCL. Same words: each float is still own + peer.
static int g_rx_split = [] { const int v = tile_mode("QE_RX_SPLIT"); if (v > 1) { fprintf(stderr, "QE_RX_SPLIT must be 0 or 1\n"); exit(2); } return v; }();
static unsigned long long g_rx_split_sums, g_rx_split_packets;
static bool sum_packets(float* buf, size_t n, cudaStream_t st) {
    constexpr size_t most = size_t(160) * 2 * H;
    static_assert(most <= RX_SLOT_FLOATS && most % 4 == 0);
    if (!g_rx_split || !g_rx || n <= RX_SLOT_FLOATS || (n & 3)) return false;
    ++g_rx_split_sums;
    for (size_t m; n; n -= m, buf += m) { m = std::min(n, most); if (!rx_sum(buf, m, st)) abort(); ++g_rx_split_packets; }
    return true;
}
#line 206
constexpr int EARLY_ROWS = -4, AFTER_ROWS = -5;
constexpr int EARLY_PAIR = -6, AFTER_PAIR = -7;  // buf = ex, n = T*H in both segments
static void sum_peer(float* buf, size_t n, cudaStream_t st, int fmt = RX_FMT_SUM) {
    if (fmt == EARLY_PAIR || fmt == AFTER_PAIR) {
        const size_t h = rx_moec_cap(int(n/H)) * (H/4);
        float* a = buf + n;
        // Two unpadded halves. Parts=2 puts each receive one full row plane later.
        if (fmt == EARLY_PAIR) {
            if (!rx_sum<2,1>(a, h, st, RX_FMT_ROWS) ||
                !rx_sum<2,1>(a+h, h, st, RX_FMT_ROWS)) abort();
        } else {
            // No intervening exchange. Post the prefix, then drain in wire order.
            // The fourth slot is for the next blocking exchange, before reuse.
            const uint64_t b = g_rx_seq;
            if (!rx_sum<0,1>(buf, n, st) ||
                !rx_sum<2,2>(a, h, st, RX_FMT_ROWS, b-1) ||
                !rx_sum<2,2>(a+h, h, st, RX_FMT_ROWS, b) ||
                !rx_sum<0,2>(buf, n, st, RX_FMT_SUM, b+1)) abort();
        }
        return;
    }
    // Adjacent boundaries, including on segmented replay. The proxy posts
    // both writes in sequence. Check both flags before unpacking.
    if (fmt == EARLY_ROWS) {
        if (!rx_sum<1,1>(buf, n, st, RX_FMT_ROWS)) abort();
        return;
    }
    if (fmt == AFTER_ROWS) {
        const uint64_t rows_seq = g_rx_seq;
        const int T = int(n/H);
        const int words = rx_moec_n(T) - int(n) - (T > WG_BASE ? 4 : 0);
        if (!rx_sum(buf, n, st)) abort();
        if (!rx_sum<1,2>(buf+n, words, st, RX_FMT_ROWS, rows_seq)) abort();
        return;
    }
    if (fmt == GATHER_HC) {
        rx_hc_gather(buf, n, st);
        return;
    }
    if (fmt == SPLIT_MOEC) {
        // One graph boundary. Each physical packet gets its own sequence and flag.
        const int T = int(n / H);
        static_assert(WG_ROWS * H <= RX_SLOT_FLOATS && H % 16 == 0);
        static_assert(rx_moec_cap(128)*(H/2) <= RX_SLOT_FLOATS);
        static_assert(rx_moec_cap(WG_ROWS)*(H/4) <= RX_SLOT_FLOATS);
        const size_t rows = rx_moec_cap(T) * (H/2);
        if (!rx_sum(buf, n, st)) abort();
        buf += n;
        if (T <= 128) {
            if (!rx_sum<1>(buf, rows, st, RX_FMT_ROWS)) abort();
        } else {
            if (!rx_sum<2>(buf, rows/2, st, RX_FMT_ROWS) ||
                !rx_sum<2>(buf + rows/2, rows/2, st, RX_FMT_ROWS)) abort();
        }
        return;
    }
    if (fmt == SPLIT_SUM) {
        // Two disjoint, float4-aligned halves, one own + peer add per element.
        if (!rx_sum(buf, n / 2, st) || !rx_sum(buf + n / 2, n / 2, st)) abort();
        return;
    }
    if (g_rx && (rx_sum(buf, n, st, fmt) || (fmt == RX_FMT_SUM && sum_packets(buf, n, st)))) return;
    if (fmt != RX_FMT_SUM) { fprintf(stderr, "rank %d: FATAL: packed exchange (format %d, %zu floats) without the RDMA path\n", g_rank, fmt, n); _exit(1); }
    if (!g_exchange || g_world != 2) { NC(ncclAllReduce(buf, buf, n, ncclFloat, ncclSum, g_comm, st)); return; }
    reserve_xbuf(n, st);
    NC(ncclGroupStart());
    NC(ncclSend(buf, n, ncclFloat, 1 - g_rank, g_comm, st)); NC(ncclRecv(g_xbuf, n, ncclFloat, 1 - g_rank, g_comm, st));
    NC(ncclGroupEnd());
    pdl_launch(k_add_f32, (unsigned)((n + 255) / 256), 256, 0, st, buf, g_xbuf, n);
}
// QE_PROMPT_OVERLAP (prompt chunks of several 1024-row blocks): the exchange of a block's attention output and of its
// MoE sums runs on a second stream (own communicator, split from g_comm) while the next blocks are computed; each
// block's combine waits for its exchange. Same send / recv and the same local fp32 add (k_add_f32) as sum_peer.
static int g_overlap = getenv("QE_PROMPT_OVERLAP") ? atoi(getenv("QE_PROMPT_OVERLAP")) : 1;
static cudaStream_t g_cs = nullptr; static ncclComm_t g_comm2;
constexpr int PF_BLOCKS = x12::max_rows / 1024;
static cudaEvent_t g_ev_go[3][PF_BLOCKS], g_ev_rx[3][PF_BLOCKS];
static float* g_rbuf[2] = {};
static int g_pf_u_pipe = [] {
    const char* p = getenv("QE_PF_U_PIPE");
    if (!p || !*p) return 1;  // default on
    if (*p >= '0' && *p <= '3' && !p[1]) return *p - '0';
    fprintf(stderr, "QE_PF_U_PIPE must be 0, 1, 2 or 3\n"); exit(2);
}();
static int pf_mode(const char* name, int dflt = 0) {
    const char* p = getenv(name);
    if (!p || !*p) return dflt;
    if (*p >= '0' && *p <= '2' && !p[1]) return *p - '0';
    fprintf(stderr, "%s must be 0, 1 or 2\n", name); exit(2);
}
static int pf_hc2 = pf_mode("QE_PF_HC2", 1);  // default on (dc69/dc71)
static const int pf_apart = pf_mode("QE_PF_APART_BLK");
static int pf_attn3 = pf_mode("QE_PF_ATTN3", 1);  // default on (dc69/dc71)
static int pf_qk16 = pf_mode("QE_PF_QK16", 1);  // default on (dc81: 4k +5.5..6.6 %, dumps identical); ATTN3 only, 2 checks every piece
static int pf_ahead = pf_mode("QE_PF_ATT_AHEAD");
static int pf_part = wave_env("QE_PF_ATT_PART", 3, 1, 3);
static unsigned long long att_rows_batches = 0, att_rows_words = 0;
static const int att_rows_fault = pf_mode("QE_PF_ATT_ROWS_FAULT");  // with QE_PF_ATTN3=2: the last four rows of a pass are left out
static int pf_att_rows = wave_env("QE_PF_ATT_ROWS", 256, 64, 1024);  // rows per batch of the prompt attention: a row never reads another one, only the size of the buffer between the two kernels changes
static const int ahead_fault = wave_env("QE_PF_ATT_AHEAD_FAULT", 0, 0, 3);
static unsigned long long ahead_q, ahead_v, ahead_words;
static bool ahead_applied;
static const int pf_idx2 = pf_mode("QE_PF_IDX2", 1);  // default on (dc86: 8k +1.9 %, 16k +3.0 %, dumps identical); eager prefill only, 2 checks scores and ids
static const int pf_blocks = pf_apart ? PF_BLOCKS : 8;
static const int pf_own = pf_mode("QE_PF_SHARED_OWN", 1);
static const int pf_sp = pf_mode("QE_PF_S_PIPE");
static int pf_late = pf_mode("QE_PF_LATE_WAIT");
static int pf_comm2 = pf_mode("QE_PF_COMM2");
static int g_cs_prio;
static cudaStream_t g_cs_pool[2];
static unsigned long long cs_high_passes, rec_fill_passes, rec_fill_blocks;
static int g_pf_rec_fill = pf_mode("QE_PF_REC_FILL");
static const int rec_fault = pf_mode("QE_PF_REC_FILL_FAULT");
static int rec_limit() { return rec_fault == 2 && g_rank == 1 ? 1 : 2; }
static const char* g_hot_path = getenv("QE_HOT_OPTIONS") && *getenv("QE_HOT_OPTIONS") ? getenv("QE_HOT_OPTIONS") : nullptr;
namespace sf {
using U = unsigned long long;
static int mode = pf_mode("QE_PF_SUM_FIRST"), fault;
static int limit() { return fault == 5 && g_rank == 1 ? 4097 : 4096; }
static U layers, exchanges, words;
static int next = -1;  // next MoE block to submit, -1 outside a split layer

[[noreturn]] static void fail(const char* why, int block, bool state = false) {
    fprintf(stderr, "rank %d QE_PF_SUM_FIRST%s: %s block=%d next=%d\n",
            g_rank, state ? " state" : "_CHECK FAILED", why, block, next);
    fflush(stderr);
    _exit(3);
}
}
#line 306
// Set for each block by run_layers_overlap only. Unlike g_rbuf in APART mode,
// these slots remain live until the compute stream consumes the corresponding sum.
static float* pf_peer[2][PF_BLOCKS] = {};
static cudaEvent_t pf_go, pf_done;  // ordered embedding, PLE S, final S
#line 217
static int g_defer_kind = -1, g_defer_j = 0;  // set: allreduce() of this block runs on g_cs
// QE_COMMON_PASS: the block table of the running prompt pass (prompt_pass.cuh), null for every other forward. Code that
// covers the whole pass (g_pass_block < 0) walks the table. Code that covers one launch block runs inside a PassScope,
// which gives the dense launches the row count the member would have alone.
static const PassTable* g_pass = nullptr;
static int g_pass_block = -1;
struct PassScope {
    int block = g_pass_block, plan = x12::tail_plan;
    explicit PassScope(int j) {
        if (!g_pass) return;
        g_pass_block = j;
        x12::tail_plan = g_pass->is_full(j) ? 0 : g_pass->blocks[j].plan;
    }
    PassScope(const PassScope&) = delete;
    ~PassScope() { g_pass_block = block; x12::tail_plan = plan; }
};
static bool pass_wide() { return g_pass && g_pass_block < 0; }
// Tail blocks launched so far for each weight of the pass: every tail must go exactly once through every matrix.
static std::map<const void*, uint32_t> g_pass_seen;
// Only a tail mixer may narrow a dense launch. Its shadow is not a second production launch.
struct TailView;
static const TailView* g_tail_view = nullptr;
struct TailView {
    int saved = x12::tail_plan, rows;
    bool shadow, fault;
    TailView(int n, int plan, bool ref, bool bad = false) : rows(n), shadow(ref), fault(bad) {
        x12::require(!g_tail_view, "nested HC tail");
        g_tail_view = this; x12::tail_plan = plan;
    }
    ~TailView() { g_tail_view = nullptr; x12::tail_plan = saved; }
};
static void pass_guard(const PW& W, int M) {
    const PassBlock& b = g_pass->blocks[g_pass_block];
    if (g_pass->is_full(g_pass_block)) {  // whole, or one half planned as the whole
        x12::require((M == 1024 && (!x12::tail_plan || x12::tail_plan == 1024)) || (M == 512 && x12::tail_plan == 1024), "common pass: rows of a full block");
        return;
    }
    const auto* v = g_tail_view;
    x12::require(M == (v ? v->rows : b.rows) && x12::tail_plan == (v && v->fault ? M : b.plan),
                 "common pass: rows or plan of a tail");
    if (v && v->shadow) { x12::require(M == b.rows, "HC shadow rows"); return; }
    uint32_t& seen = g_pass_seen[W.sm];
    const uint32_t bit = 1u << g_pass_block;
    x12::require(!(seen & bit), "common pass: tail launched twice");
    seen |= bit;
}
static bool g_pass_nohist = false; static int g_pass_nohist_ids = 0;  // fault injected by the check (QE_COMMON_FAULT=2), n-gram ids it changed
static void pass_event(cudaEvent_t& e) { if (!e) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); }
static void ov_init() {
    if (g_cs) return;
    CK(cudaStreamCreateWithFlags(&g_cs_pool[0], cudaStreamNonBlocking));
    if (g_cs_prio || g_hot_path) {
        int lo, hi;
        CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
        CK(cudaStreamCreateWithPriority(&g_cs_pool[1], cudaStreamNonBlocking, hi));
    }
    g_cs = g_cs_pool[g_cs_prio];
#line 268
    NC(ncclCommSplit(g_comm, 0, g_rank, &g_comm2, nullptr));
    if (pf_sp) {
        CK(cudaEventCreateWithFlags(&pf_go, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&pf_done, cudaEventDisableTiming));
    }
    for (int k = 0; k < 2; k++) {
        for (int j = 0; j < pf_blocks; j++) { CK(cudaEventCreateWithFlags(&g_ev_go[k][j], cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&g_ev_rx[k][j], cudaEventDisableTiming)); }
        CK(cudaMalloc(&g_rbuf[k], size_t(pf_apart ? 1 : 8) * 1024 * (k + 1) * H * 4));
    }
}
static void tail_sums(int kind, int j, float* buf, float* r, size_t n, float* sh);  // hc_tail.cuh
static int tail_half[PF_BLOCKS];  // rows of rank 0 in a tail whose sums go to the owner of each row only, else 0
static void rx_async(int kind, int j, float* buf, size_t n, cudaStream_t st, float* sh = nullptr) {
    if (kind == 1 && sf::next >= 0) {
        if (j != sf::next) sf::fail("out-of-order exchange", j, true);
        ++sf::next;
    }
    // Only the immediate-add path can recycle r on g_cs.
    float* r = g_rbuf[kind] + (g_pass ? size_t(g_pass->blocks[j].row) : size_t(pf_apart ? 0 : j) * 1024) * (kind + 1) * H;
    CK(cudaEventRecord(g_ev_go[kind][j], st)); CK(cudaStreamWaitEvent(g_cs, g_ev_go[kind][j], 0));
    if (tail_half[j]) tail_sums(kind, j, buf, r, n, sh);
    else if (float* peer = pf_peer[kind][j]) {
        x12::require(n == size_t(1024)*H && (kind == 0 || sh), "COMM2 scatter shape");
        peer_add(buf, peer, n, true, g_comm2, g_cs, true);
    } else if (sh) {
        const bool full = n == size_t(1024)*H;
        peer_add(buf, r, n, full, g_comm2, g_cs);
        if (!full) peer_add(sh, r, n, false, g_comm2, g_cs);
    } else peer_add(buf, r, n, g_hc_active && n == (size_t)1024 * (kind + 1) * H, g_comm2, g_cs);
    CK(cudaEventRecord(g_ev_rx[kind][j], g_cs));
#line 232
}
static void rx_wait(int kind, int j, cudaStream_t st) { if (pass_trace::pass) return pass_trace::wait_event(st, g_ev_rx[kind][j], kind == 1 && j == 0); CK(cudaStreamWaitEvent(st, g_ev_rx[kind][j], 0)); }
static void allreduce(float* buf, size_t n, cudaStream_t st, int fmt = RX_FMT_SUM, int ld = H) {
    if (g_world == 1 || g_no_comm) return;
    if (g_defer_kind >= 0) { rx_async(g_defer_kind, g_defer_j, buf, n, st); return; }
    if (g_capture_rx) { capture_rx(buf, n, st, *g_capture_rx, fmt); return; }
    if (g_cap) { KTP("rx"); KTL(); end_segment(st, buf, n, fmt); CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed)); return; }
    if (g_hc_active && fmt == RX_FMT_SUM) {
        const size_t block = (size_t)1024 * ld;
        reserve_xbuf(block / 2, st);
        for (; n >= block; n -= block, buf += block)
            peer_add(buf, g_xbuf, block, true, g_comm, st);
        if (!n) return;
    }
    sum_peer(buf, n, st, fmt);
}
template <class F> static void capture_segments(std::vector<Segment>& segs, cudaStream_t st, F body, bool one=false) {
    g_captures++;
    std::vector<uint32_t> packets;
    if(one) g_capture_rx=&packets;
    g_cap = &segs; g_segw.clear(); g_wrec = &g_segw;
    g_ilv_capturing = true; g_ilv_captured = IlvRuns{}; g_pad_captured = PadRuns{}; g_router_captured = RouterRuns{}; g_gdn_captured = GdnRuns{}; g_hcp_captured = HcPartsRuns{}; g_plan_captured = PlanRuns{}; g_wave_captured = WaveRuns{};
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    body();
    end_segment(st, nullptr, 0);
    g_cap = nullptr; g_wrec = nullptr; g_ilv_capturing = false;
    if(one) {
        g_capture_rx=nullptr;
        if(segs.size()!=1 || packets.empty() || packets.size()>256) abort();
        segs[0].packets=std::move(packets);
        return;
    }
    // each exchange prefetches the first g_pf_bytes of weights the next segment reads
    for (size_t i = 0; i + 1 < segs.size(); i++) {
        std::vector<PfRange> r; size_t left = g_pf_bytes;
        for (auto& w : segs[i + 1].w) { if (!left) break; size_t b = std::min(left, w.second); r.push_back({(const char*)w.first, b}); left -= b; }
        if (r.empty() || !segs[i].buf) continue;
        CK(cudaMalloc(&segs[i].pf, r.size() * sizeof(PfRange)));
        CK(cudaMemcpy(segs[i].pf, r.data(), r.size() * sizeof(PfRange), cudaMemcpyHostToDevice));
        segs[i].npf = (int)r.size();
    }
}
static void replay(const std::vector<Segment>& segs, cudaStream_t st) {
    for (const Segment& sg : segs) { ilv_replayed(sg.ilv); pad_replayed(sg.pad); router_replayed(sg.rtr); gdn_replayed(sg.gdn); hc_parts_replayed(sg.hcp); plan_replayed(sg.plan); wave_replayed(sg.wav); }
    if (g_pf_bytes && !g_pfs) { CK(cudaStreamCreateWithFlags(&g_pfs, cudaStreamNonBlocking)); CK(cudaEventCreateWithFlags(&g_pfe, cudaEventDisableTiming)); }
    if (g_segtime) {  // graph and exchange of each segment timed with events (synchronises at the end)
        static std::vector<cudaEvent_t> ev; static std::map<const void*, std::vector<double>> acc; static std::map<const void*, int> nrep;
        const int K = (int)segs.size();
        while (ev.size() < (size_t)(2 * K + 1)) { cudaEvent_t e; CK(cudaEventCreate(&e)); ev.push_back(e); }
        CK(cudaEventRecord(ev[0], st));
        for (int i = 0; i < K; i++) {
            CK(cudaGraphLaunch(segs[i].exec, st)); CK(cudaEventRecord(ev[2 * i + 1], st));
            if (segs[i].buf) sum_peer(segs[i].buf, segs[i].n, st, segs[i].fmt);
            CK(cudaEventRecord(ev[2 * i + 2], st));
        }
        CK(cudaEventSynchronize(ev[2 * K]));
        auto& a = acc[&segs]; a.resize(2 * K, 0.0);
        for (int i = 0; i < 2 * K; i++) { float t; CK(cudaEventElapsedTime(&t, ev[i], ev[i + 1])); a[i] += t; }
        if (++nrep[&segs] == g_segtime) {
            double gs = 0, xs = 0;
            for (int i = 0; i < K; i++) { gs += a[2 * i]; xs += a[2 * i + 1]; fprintf(stderr, "rank %d seg %d/%d: graph %.3f ms, exchange %.3f ms\n", g_rank, i, K, a[2 * i] / g_segtime, a[2 * i + 1] / g_segtime); }
            fprintf(stderr, "rank %d segments %d: graphs %.3f ms, exchanges %.3f ms per replay\n", g_rank, K, gs / g_segtime, xs / g_segtime);
        }
        return;
    }
    for (const Segment& sg : segs) {
        if(!sg.packets.empty()) submit_rx(sg.packets,st);
        CK(cudaGraphLaunch(sg.exec, st));
        if (sg.npf) CK(cudaEventRecord(g_pfe, st));
        if (sg.buf) sum_peer(sg.buf, sg.n, st, sg.fmt);
        if (sg.npf) { CK(cudaStreamWaitEvent(g_pfs, g_pfe, 0)); k_l2_prefetch<<<24, 256, 0, g_pfs>>>(sg.pf, sg.npf); }
    }
}

// ------------------------------------------------------------------------------------------------
// Weights
// ------------------------------------------------------------------------------------------------
// Load-time accounting (seconds): copies out of the mapped checkpoint (page faults: disk or NFS reads),
// x12 packing on the host, device allocation and copies. Printed once the model is loaded.
static double g_ld_copy = 0, g_ld_pack = 0, g_ld_dev = 0, g_ld_ple = 0;
struct LdTimer { double& acc; std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    ~LdTimer() { acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); } };
// QE_LOAD_THREADS (default 4): host threads packing one matrix (rows split in contiguous ranges; the result,
// escape order included, is the one of the single-threaded loop).
static int g_load_threads = 4;
// QE_LOAD_PREFETCH (default 1): a helper thread reads the next layers' tensors into the page cache
// while the current layer is packed (overlaps NFS or disk reads with packing). Reads only.
struct Prefetch {
    std::thread t; std::atomic<int> cur{-1}; std::atomic<bool> stop{false}; double bytes = 0;
    void start(const st::Checkpoint& ck, const std::string& P, int nl, int ahead) {
        t = std::thread([this, &ck, P, nl, ahead] {
            volatile uint8_t sink = 0;
            for (int l = 0; l < nl && !stop; l++) {
                while (!stop && cur.load() < l - ahead) std::this_thread::sleep_for(std::chrono::milliseconds(5));
                const std::string pre = P + "layers." + std::to_string(l) + ".";
                for (auto it = ck.all().lower_bound(pre); it != ck.all().end() && it->first.compare(0, pre.size(), pre) == 0 && !stop; ++it) {
                    if (it->first.find("ple_embedding") != std::string::npos) continue;  // n-gram tables: only local heads, read later
                    const uintptr_t a = (uintptr_t)it->second.data & ~(uintptr_t)4095, e = (uintptr_t)it->second.data + it->second.nbytes;
                    madvise((void*)a, e - a, MADV_WILLNEED);
                    for (uintptr_t q = a; q < e && !stop; q += 4096) sink += *(const volatile uint8_t*)q;
                    bytes += (double)(e - a);
                }
            }
            (void)sink;
        });
    }
    void finish() { stop = true; if (t.joinable()) t.join(); }
};
// Every plain array that the checkpoint loader puts on the GPU, by address: weight_load.cuh compares each length with its own list.
static std::map<const void*, size_t> g_raw_len;
static bf16* upload(const st::Tensor& t) { boot::Span span(boot::upload);
    if (t.dtype != "BF16") { fprintf(stderr, "expected BF16\n"); exit(1); }
    void* p; CK(cudaMalloc(&p, t.nbytes)); CK(cudaMemcpy(p, t.data, t.nbytes, cudaMemcpyHostToDevice));
    g_dev_bytes += t.nbytes; g_raw_len[p] = t.nbytes;
    return (bf16*)p;
}
// A host copy of a (sliced) bf16 matrix [rows][K], packed to the x12 format on upload.
struct HostMat { std::vector<uint16_t> d; int64_t rows = 0, K = 0; };

static HostMat host_mat(const st::Tensor& t) { boot::Span span(boot::slices);
    if (t.dtype != "BF16") { fprintf(stderr, "expected BF16\n"); exit(1); }
    LdTimer lt{g_ld_copy};
    HostMat m; m.K = t.shape.back(); m.rows = t.numel() / m.K;
    m.d.resize((size_t)m.rows * m.K); memcpy(m.d.data(), t.data, t.nbytes);
    return m;
}
// Rows [a, a+n) of every range of the leading dimension (the tensor viewed as [rows][row_elems]).
static HostMat host_rows(const st::Tensor& t, const std::vector<std::pair<int64_t, int64_t>>& ranges, int64_t rows) { boot::Span span(boot::slices);
    if (t.dtype != "BF16") { fprintf(stderr, "expected BF16\n"); exit(1); }
    LdTimer lt{g_ld_copy};
    int64_t row_elems = t.numel() / rows, total = 0;
    for (auto& r : ranges) total += r.second;
    HostMat m; m.K = t.shape.back(); m.rows = total * row_elems / m.K;
    m.d.resize((size_t)total * row_elems);
    size_t o = 0;
    for (auto& r : ranges) { memcpy(m.d.data() + o, (const uint16_t*)t.data + r.first * row_elems, r.second * row_elems * 2); o += r.second * row_elems; }
    return m;
}
static HostMat host_rows(const st::Tensor& t, int64_t a, int64_t n) { return host_rows(t, {{a, n}}, t.shape[0]); }
// Columns [c0, c0+nc) of the last dimension (all leading dimensions flattened into rows).
static HostMat host_cols(const st::Tensor& t, int64_t c0, int64_t nc) { boot::Span span(boot::slices);
    LdTimer lt{g_ld_copy};
    int64_t K = t.shape.back(), rows = t.numel() / K;
    HostMat m; m.K = nc; m.rows = rows; m.d.resize((size_t)rows * nc);
    const uint16_t* src = (const uint16_t*)t.data;
    for (int64_t r = 0; r < rows; r++) memcpy(&m.d[(size_t)r * nc], src + r * K + c0, nc * 2);
    return m;
}
static HostMat vcat(HostMat a, const HostMat& b) { boot::Span span(boot::slices);  // stack rows
    if (a.K != b.K) { fprintf(stderr, "vcat: K mismatch\n"); exit(1); }
    a.d.insert(a.d.end(), b.d.begin(), b.d.end()); a.rows += b.rows; return a;
}
static bf16* dev(const HostMat& m) { boot::Span span(boot::upload);
    void* p; CK(cudaMalloc(&p, m.d.size() * 2)); CK(cudaMemcpy(p, m.d.data(), m.d.size() * 2, cudaMemcpyHostToDevice));
    g_dev_bytes += m.d.size() * 2; g_raw_len[p] = m.d.size() * 2;
    return (bf16*)p;
}

// Draft-only 4-bit copy of a matrix: symmetric per 32 columns, nibble = round(w / scale) + 8, scale = max|w| / 7.
static Q4W quant4(const HostMat& m, std::vector<float>* resid = nullptr) { boot::Span span(boot::quant);
    const int64_t R = m.rows, K = m.K;
    std::vector<uint8_t> q((size_t)R * K / 2);
    if (resid) resid->assign(R, 0.f);
    std::vector<uint16_t> sc((size_t)R * K / 32);
    auto f = [](uint16_t b) { uint32_t u = (uint32_t)b << 16; float x; memcpy(&x, &u, 4); return x; };
    auto tob = [](float x) { uint32_t u; memcpy(&u, &x, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); };
    for (int64_t r = 0; r < R; r++) {
        double e2 = 0;
        for (int64_t g = 0; g < K / 32; g++) {
            const uint16_t* w = &m.d[(size_t)r * K + g * 32];
            float mx = 0.f; for (int j = 0; j < 32; j++) mx = std::max(mx, std::fabs(f(w[j])));
            uint16_t sb = tob(mx / 7.f); float s = f(sb);
            sc[(size_t)r * (K / 32) + g] = sb;
            for (int j = 0; j < 32; j++) {
                int n = s > 0 ? (int)std::lrint(f(w[j]) / s) : 0; n = std::min(7, std::max(-8, n)) + 8;
                double e = (double)f(w[j]) - (double)s * (n - 8); e2 += e * e;
                size_t i = (size_t)r * K + g * 32 + j;
                q[i / 2] |= (uint8_t)(n << (4 * (i & 1)));
            }
        }
        if (resid) (*resid)[r] = (float)std::sqrt(e2);
    }
    Q4W w{};
    void *a, *b;
    CK(cudaMalloc(&a, q.size())); CK(cudaMemcpy(a, q.data(), q.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&b, sc.size() * 2)); CK(cudaMemcpy(b, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
    g_dev_bytes += q.size() + sc.size() * 2;
    w.q = (const uint8_t*)a; w.sc = (const bf16*)b; w.rows = (int)R; w.K = (int)K;
    if (resid) for (auto& v : *resid) v = std::nextafter(v * 1.0001f, INFINITY);  // residual L2 norm, rounded up
    return w;
}
// 6-bit copy of a matrix (pre-pass of the lazy LM head; layout: Q6W in blocks.cuh). resid as quant4.
static Q6W quant6(const HostMat& m, std::vector<float>* resid) { boot::Span span(boot::quant);
    const int64_t R = m.rows, K = m.K, G = K / 32;
    std::vector<uint64_t> q((size_t)R * G * 3, 0);
    std::vector<uint16_t> sc((size_t)R * G);
    resid->assign(R, 0.f);
    auto f = [](uint16_t b) { uint32_t u = (uint32_t)b << 16; float x; memcpy(&x, &u, 4); return x; };
    auto tob = [](float x) { uint32_t u; memcpy(&u, &x, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); };
    for (int64_t r = 0; r < R; r++) {
        double e2 = 0;
        for (int64_t g = 0; g < G; g++) {
            const uint16_t* w = &m.d[(size_t)r * K + g * 32];
            float mx = 0.f; for (int j = 0; j < 32; j++) mx = std::max(mx, std::fabs(f(w[j])));
            uint16_t sb = tob(mx / 31.f); float s = f(sb);
            sc[(size_t)r * G + g] = sb;
            uint64_t* o = &q[((size_t)r * G + g) * 3];
            for (int j = 0; j < 32; j++) {
                int n = s > 0 ? (int)std::lrint(f(w[j]) / s) : 0; n = std::min(31, std::max(-32, n));
                double e = (double)f(w[j]) - (double)s * n; e2 += e * e;
                const uint64_t u = (uint64_t)(n + 32);
                if (j < 30) o[j / 10] |= u << (6 * (j % 10));
                else { const uint64_t v = u << (6 * (j - 30)); o[0] |= (v & 15) << 60; o[1] |= ((v >> 4) & 15) << 60; o[2] |= ((v >> 8) & 15) << 60; }
            }
        }
        (*resid)[r] = std::nextafter((float)std::sqrt(e2) * 1.0001f, INFINITY);
    }
    Q6W w{};
    void *a, *b;
    CK(cudaMalloc(&a, q.size() * 8)); CK(cudaMemcpy(a, q.data(), q.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&b, sc.size() * 2)); CK(cudaMemcpy(b, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
    g_dev_bytes += q.size() * 8 + sc.size() * 2;
    w.q = (const unsigned long long*)a; w.sc = (const bf16*)b; w.rows = (int)R; w.K = (int)K;
    return w;
}
// e[r] of the lazy head's survivor test (k_head_survive): |full - approx| <= e[r] * |x| for the fp32 values the
// kernels compute, x being the bf16 input row, w the head row, w^ its low-precision copy (u = 2^-24, g(n) = n u / (1 - n u)):
//   in exact arithmetic |w.x - w^.x| <= |w - w^| |x| (Cauchy-Schwarz; resid = |w - w^| rounded up);
//   k_pgemv / k_head_exact: per lane an fma chain of at most 64 + 64 terms (64 weights; escapes: a row has at most
//   K = 2048, 64 per lane), then 5 additions of the warp reduction: |full - w.x| <= g(133) sum |w_i x_i| <= g(133) |w| |x|;
//   k_q4_rows / k_q6_rows: 32 fma per group of columns, 2 groups per lane, 5 additions: |approx - w^.x| <= g(39) |w^| |x|,
//   with |w^| <= |w| + resid;
//   the test fl(e * fl(xn * 1.0001) + approx): two roundings, at most 3 u (|w^| + e) |x|; xn (k_rownorm, fp32) is within
//   2e-6 of |x| in relative terms, which its factor 1.0001 covers.
// e = resid + 2^-15 (2 |w| + resid) (2^-15 = 512 u) covers the sum of these terms more than twice; 1e-30 for underflows.
static float* lazy_bound(const std::vector<float>& resid, const std::vector<double>& wn) {
    std::vector<float> e(resid.size());
    for (size_t i = 0; i < e.size(); i++) {
        const double v = (double)resid[i] + std::ldexp(1.0, -15) * (2 * wn[i] + resid[i]) + 1e-30;
        e[i] = std::nextafter((float)v, INFINITY);
    }
    float* d; CK(cudaMalloc(&d, e.size() * 4)); CK(cudaMemcpy(d, e.data(), e.size() * 4, cudaMemcpyHostToDevice));
    g_dev_bytes += e.size() * 4; g_raw_len[d] = e.size() * 4;
    return d;
}
// QE_HEAD_COUNT: |w^[r]| <= |w[r]| + resid[r], rounded up.
static float* copy_norms(const std::vector<float>& resid, const std::vector<double>& wn) {
    std::vector<float> e(resid.size());
    for (size_t i = 0; i < e.size(); i++) e[i] = std::nextafter((float)(wn[i] + resid[i]), INFINITY);
    float* d; CK(cudaMalloc(&d, e.size() * 4)); CK(cudaMemcpy(d, e.data(), e.size() * 4, cudaMemcpyHostToDevice));
    g_dev_bytes += e.size() * 4; g_raw_len[d] = e.size() * 4;
    return d;
}
#line 475
static size_t g_x12_escapes = 0, g_x12_weights = 0;
static bool g_load_sum = false; static uint64_t g_load_hash = 14695981039346656037ull; static uint64_t g_ple_hash = 14695981039346656037ull;
static PW pack(const HostMat& m) { boot::Span span(boot::pack);
    if (m.K % 8 || m.K > 65535) { fprintf(stderr, "pack: unsupported K %lld\n", (long long)m.K); exit(1); }
    const size_t n = m.d.size();
    std::vector<uint8_t> sm(n), nb(n / 2, 0);
    std::vector<int> rp(m.rows + 1, 0);
    std::vector<uint32_t> es;
    int base = 0;
    {
    LdTimer lt{g_ld_pack};
    // rows split in P contiguous ranges (K is even: a row never shares an nb byte with the next one)
    const int P = (int)std::max<int64_t>(1, std::min<int64_t>({(int64_t)g_load_threads, m.rows, (int64_t)(n >> 20) + 1}));
    auto range = [&](int p) { return std::make_pair(m.rows * p / P, m.rows * (p + 1) / P); };
    auto par = [&](auto f) { std::vector<std::thread> th; for (int p = 1; p < P; p++) th.emplace_back(f, p); f(0); for (auto& x : th) x.join(); };
    // exponent window of 15 values holding the most weights
    std::vector<std::vector<size_t>> hp(P, std::vector<size_t>(256, 0));
    par([&](int p) { auto [r0, r1] = range(p); auto& h = hp[p]; for (size_t i = (size_t)r0 * m.K; i < (size_t)r1 * m.K; i++) h[(m.d[i] >> 7) & 0xFF]++; });
    std::vector<size_t> hist(256, 0);
    for (auto& h : hp) for (int b = 0; b < 256; b++) hist[b] += h[b];
    size_t best = 0;
    for (int b = 0; b + 15 <= 256; b++) { size_t c = 0; for (int j = 0; j < 15; j++) c += hist[b + j]; if (c > best) { best = c; base = b; } }
    std::vector<std::vector<uint32_t>> ep(P);
    par([&](int p) {
        auto [r0, r1] = range(p); auto& el = ep[p];
        for (int64_t r = r0; r < r1; r++) {
            rp[r] = (int)el.size();  // local offset, made global below
            for (int64_t c = 0; c < m.K; c++) {
                size_t i = (size_t)r * m.K + c;
                uint16_t v = m.d[i];
                int e = (v >> 7) & 0xFF;
                uint32_t code;
                if (e >= base && e < base + 15) { code = e - base; sm[i] = (uint8_t)(((v >> 8) & 0x80) | (v & 0x7F)); }
                else { code = 15; sm[i] = 0; if ((v & 0x7FFF) != 0) el.push_back((uint32_t)c << 16 | v); }  // +-0 needs no correction
                nb[i / 2] |= (uint8_t)(code << (4 * (i & 1)));
            }
        }
    });
    size_t off = 0;
    for (int p = 0; p < P; p++) {
        auto [r0, r1] = range(p);
        for (int64_t r = r0; r < r1; r++) rp[r] += (int)off;
        es.insert(es.end(), ep[p].begin(), ep[p].end()); off += ep[p].size();
    }
    rp[m.rows] = (int)es.size();
    g_x12_escapes += es.size(); g_x12_weights += n; if (x12_audit.on) x12_audit.run(m.d.data(), m.rows, m.K, sm.data(), nb.data(), rp.data(), es.data(), base, g_load_threads);
    // QE_LOAD_SUM=1: checksum of the packed bytes (to compare loads with different thread counts)
    if (g_load_sum) {
        auto mix = [](uint64_t h, const void* p, size_t b) { const uint8_t* q = (const uint8_t*)p; for (size_t i = 0; i < b; i++) h = (h ^ q[i]) * 1099511628211ull; return h; };
        uint64_t h = g_load_hash; h = mix(h, sm.data(), n); h = mix(h, nb.data(), n / 2); h = mix(h, rp.data(), rp.size() * 4); h = mix(h, es.data(), es.size() * 4); h = mix(h, &base, 4);
        g_load_hash = h;
    }
    }
    LdTimer lt2{g_ld_dev};
    PW w{};
    void *a, *b, *c, *d;
    CK(cudaMalloc(&a, n)); CK(cudaMemcpy(a, sm.data(), n, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&b, n / 2)); CK(cudaMemcpy(b, nb.data(), n / 2, cudaMemcpyHostToDevice));
    const int apart = (x12::g_pf_heavy || g_hot_path) ? x12::heavy_index(rp, x12::heavy_min) : 0;
    CK(cudaMalloc(&c, rp.size() * 4)); CK(cudaMemcpy(c, rp.data(), rp.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d, std::max<size_t>(es.size(), 1) * 4)); if (!es.empty()) CK(cudaMemcpy(d, es.data(), es.size() * 4, cudaMemcpyHostToDevice));
    g_dev_bytes += n + n / 2 + rp.size() * 4 + es.size() * 4;
    w.sm = (const uint8_t*)a; w.nb = (const uint8_t*)b; w.rp = (const int*)c; w.es = (const uint32_t*)d;
    w.base = base; w.rows = (int)m.rows; w.K = (int)m.K;
    if (apart) x12::heavy_map.emplace(w.rp, std::pair(w.rows, apart));
    return w;
}

static float* upload_f32(const st::Tensor& t, int64_t a = 0, int64_t n = -1) {  // bf16 or f32 vector slice -> f32
    if (n < 0) n = t.numel();
    std::vector<float> h(n);
    if (t.dtype == "BF16") {
        const uint16_t* s = (const uint16_t*)t.data;
        for (size_t i = 0; i < h.size(); i++) { uint32_t u = (uint32_t)s[a + i] << 16; memcpy(&h[i], &u, 4); }
    } else if (t.dtype == "F32") memcpy(h.data(), (const float*)t.data + a, h.size() * 4);
    else { fprintf(stderr, "unexpected dtype %s\n", t.dtype.c_str()); exit(1); }
    float* p; CK(cudaMalloc(&p, h.size() * 4)); CK(cudaMemcpy(p, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); g_raw_len[p] = h.size() * 4;
    return p;
}

// down = [W_down (256 rows); W_inj (4 rows)] packed when the module has an injection (one GEMV).
struct HCW { bf16* norm; PW down, up; bool inj; };
struct LayerW {
    bool full;
    HCW ahc, mhc;
    // GDN
    PW gin, out; bf16 *conv, *gnorm; float *A_log, *dt_bias;  // gin = [qkv; z; a; b] (one GEMV)
    // QSA
    PW qvk, o; bf16 *qn, *kn;  // qvk = [q; v; k; indexer q (4 heads) and key] (one GEMV; every GPU holds the whole indexer)
    bf16 *iqn, *ikn;           // indexer q/k norms
    // MoE
    PW router, gu, down, sgu, sdown;  // sgu = [shared gate; shared up; shared-expert gate (1 row)]
    PW peer_gu{}, peer_down{};
#line 563
};
struct PLEW {
    PW key, val; bf16 *nk, *nq, *nc, *conv;
    int64_t mult[3], sizes[16], offs[16];
    std::vector<const uint16_t*> shards;  // host mmap, 128 x [1250028][128]
    int64_t shard_rows;
    // This GPU's n-gram heads [h0, h0+NHL), resident on the device: rows of head h at dtab + hbase[h]*128.
    bf16* dtab = nullptr; int h0 = 0, NHL = 16; int64_t hbase[16] = {};
};
struct MTPW { PW fc_e, fc_h; bf16 *ne, *nh; LayerW L; HCW final_hc; Q4W head;
    Q4W hot{}; int* hot_map = nullptr;  // QE_MTP_HOT: the head's rows of the hot vocabulary (same 4-bit values) and their local row ids
    int donor = 0, moved = 0;
    Q4W extra{}; PW kv{};  // kv: QE_MTP_KV
};
// QE_MTP_HOT (default: data/mtp_hot64.txt next to the binary, when present; QE_MTP_HOT=0 turns it off; QE_MTP_HOT=FILE
// another list): the MTP draft head computes only the logits of the listed token ids (one id per line, the 65.6k most
// frequent ids of a public corpus, tools/mtp_hot_list.py); every other draft logit is -inf. Drafts only: the target
// and its sampling are unchanged, so outputs are exactly the same; only acceptance and speed change (14/12/2026: +2-3%
// on French and English prose and on code). g_mtp_hot_on can be switched by QE_FUSE_AB (bit 3, test only).
static std::string mtp_hot_path() {
    if (const char* e = getenv("QE_MTP_HOT")) return (!*e || !strcmp(e, "0")) ? std::string() : std::string(e);
    char b[4096]; const ssize_t n = readlink("/proc/self/exe", b, sizeof b - 1);
    if (n <= 0) return std::string();
    b[n] = 0; std::string d(b); d = d.substr(0, d.rfind('/'));
    const std::string p = d + "/data/mtp_hot64.txt";
    return access(p.c_str(), R_OK) == 0 ? p : std::string();
}
static bool g_mtp_hot_on = !mtp_hot_path().empty();
// Weights read from an image (weight_load.cuh): one allocation, plus the few arrays that replace a part of it. Empty with the checkpoint loader.
struct WeightArena { char* base = nullptr; size_t bytes = 0; std::vector<void*> more; };
#line 591
struct Model {
    bf16* embed; PW lm_head;
    float* lm_rn = nullptr;  // per local vocabulary row: error bound of the 4-bit copy mtp.head (lazy_bound)
    Q6W head6{}; float *lm_rn6 = nullptr, *lm_wh6 = nullptr;  // 6-bit copy and its bound (lazy head, top-k requests); norm of its rows (QE_HEAD_COUNT)
    float *lw_E = nullptr, *lw_G = nullptr;  // QE_LAZY_WIDE: factors of |x| and |x - x^| per local vocabulary row
    HCW final_hc;
    LayerW L[NL];
    MTPW mtp;
    PLEW ple; WeightArena arena;
};

static HCW load_hc(const st::Checkpoint& ck, const std::string& p, bool inj) {
    HCW h{};
    h.norm = upload(ck.get(p + ".hc_norm.weight"));
    h.up = pack(host_mat(ck.get(p + ".input_mix_weight_up.weight")));
    h.inj = inj;
    HostMat d = host_mat(ck.get(p + ".input_mix_weight_down.weight"));
    h.down = pack(inj ? vcat(d, host_mat(ck.get(p + ".block_inject_weight.weight"))) : d);
    return h;
}

static void load_i64(const st::Tensor& t, int64_t* dst, int n) {
    if (t.dtype != "I64" || t.numel() != n) { fprintf(stderr, "bad int64 tensor\n"); exit(1); }
    memcpy(dst, t.data, n * 8);
}

static LayerW load_layer(const st::Checkpoint& ck, const std::string& p, bool full, bool target = true) {
        LayerW w{};
        w.full = full;
        w.ahc = load_hc(ck, p + "attn_hyper_connection", true);
        w.mhc = load_hc(ck, p + "mlp_hyper_connection", true);
        const int r = g_rank;
        if (w.full) {
            // q_proj rows are [q0 g0 q1 g1 ...] (512 per head); this GPU takes heads [r*QH, (r+1)*QH)
            w.qvk = pack(vcat(vcat(vcat(host_rows(ck.get(p + "self_attn.q_proj.weight"), (int64_t)r * QH() * 512, QH() * 512),
                                   host_rows(ck.get(p + "self_attn.v_proj.weight"), (int64_t)r * NKV() * 256, NKV() * 256)),
                              host_rows(ck.get(p + "self_attn.k_proj.weight"), (int64_t)r * NKV() * 256, NKV() * 256)),
                         host_mat(ck.get(p + "self_attn.indexer.index_qk_proj.weight"))));
            w.o = pack(host_cols(ck.get(p + "self_attn.o_proj.weight"), (int64_t)r * QH() * 256, QH() * 256));
            w.qn = upload(ck.get(p + "self_attn.q_norm.weight"));
            w.iqn = upload(ck.get(p + "self_attn.indexer.q_layernorm.weight"));
            w.ikn = upload(ck.get(p + "self_attn.indexer.k_layernorm.weight"));
            w.kn = upload(ck.get(p + "self_attn.k_norm.weight"));
        } else {
            // qkv rows: q (16x128) | k (16x128) | v (32x128); this GPU takes key heads [r*KH, ..) and
            // value heads [r*VH, ..), which keeps every value head with its key head (h -> h/2).
            const int64_t kq = (int64_t)r * KH() * 128, nk = KH() * 128, vq = (int64_t)r * VH() * 128, nv = VH() * 128;
            std::vector<std::pair<int64_t, int64_t>> qkv_rows = {{kq, nk}, {2048 + kq, nk}, {4096 + vq, nv}};
            HostMat gin = host_rows(ck.get(p + "linear_attn.in_proj_qkv.weight"), qkv_rows, 8192);
            w.conv = dev(host_rows(ck.get(p + "linear_attn.conv1d.weight"), qkv_rows, 8192));
            gin = vcat(gin, host_rows(ck.get(p + "linear_attn.in_proj_z.weight"), vq, nv));
            gin = vcat(gin, host_rows(ck.get(p + "linear_attn.in_proj_a.weight"), (int64_t)r * VH(), VH()));
            gin = vcat(gin, host_rows(ck.get(p + "linear_attn.in_proj_b.weight"), (int64_t)r * VH(), VH()));
            w.gin = pack(gin);
            w.gnorm = upload(ck.get(p + "linear_attn.norm.weight"));
            w.out = pack(host_cols(ck.get(p + "linear_attn.out_proj.weight"), vq, nv));
            w.A_log = upload_f32(ck.get(p + "linear_attn.A_log"), (int64_t)r * VH(), VH());
            w.dt_bias = upload_f32(ck.get(p + "linear_attn.dt_bias"), (int64_t)r * VH(), VH());
        }
        w.router = pack(host_mat(ck.get(p + "mlp.gate.weight")));
        // routed experts: every GPU holds all of them and computes KL of each token's 8 (whole experts),
        // so the exchange carries one partial sum per token instead of one vector per expert
        w.gu = pack(host_mat(ck.get(p + "mlp.experts.gate_up_proj")));
        w.down = pack(host_mat(ck.get(p + "mlp.experts.down_proj")));
        auto shared = [&](int q, PW& gu, PW& down) {
            const int64_t a = int64_t(q) * IL();
            gu = pack(vcat(vcat(host_rows(ck.get(p + "mlp.shared_expert.gate_proj.weight"), a, IL()),
                                host_rows(ck.get(p + "mlp.shared_expert.up_proj.weight"), a, IL())),
                           host_mat(ck.get(p + "mlp.shared_expert_gate.weight"))));
            down = pack(host_cols(ck.get(p + "mlp.shared_expert.down_proj.weight"), a, IL()));
        };
        shared(r, w.sgu, w.sdown);
        if (target && pf_own && g_world == 2) shared(1-r, w.peer_gu, w.peer_down);
#line 656
        return w;
}

// QE_DENSE_BF16=1: the target's dense prompt matrices also kept decoded (bf16, escapes zero as unpack_vector); the
// prompt panel GEMMs stage them like their inputs instead of unpacking x12 per tile (same values, same mma chain).
static int g_dense_bf16 = getenv("QE_DENSE_BF16") ? atoi(getenv("QE_DENSE_BF16")) : 0;
__global__ void k_x12_decode(PW W, uint4* out) {
    const size_t v = (size_t)blockIdx.x * blockDim.x + threadIdx.x, n = (size_t)W.rows * W.K / 8;
    if (v >= n) return;
    const size_t pos = v * 8; x12::Packed8 p; p.signs = *reinterpret_cast<const uint2*>(W.sm + pos); p.nibbles = *reinterpret_cast<const unsigned*>(W.nb + pos / 2);
    out[v] = x12::unpack_vector(p, W.base);
}
struct Model;
static void predecode(Model& m);
// QE_LAZY_WIDE: factors E and G of every local vocabulary row (lwide_math.hpp), from the BF16 rows and the 6-bit copy.
static void lw_load_bounds(Model& m, const HostMat& hm) {
    std::vector<float> resid, E(hm.rows), G(hm.rows);
    const Q6W q = quant6(hm, &resid);  // the copy is deterministic: one instance is kept
    if (m.head6.q) {
        CK(cudaFree((void*)q.q)); CK(cudaFree((void*)q.sc));
        g_dev_bytes -= (size_t)q.rows * (q.K / 32) * 26;
    } else m.head6 = q;
    std::vector<unsigned long long> w; std::vector<uint16_t> sc;
    if (g_lw == 2) {  // test: residuals measured again from the copy the GPU holds, through the sweep's own decoding
        w.resize((size_t)hm.rows * LW_G * 3); sc.resize((size_t)hm.rows * LW_G);
        CK(cudaMemcpy(w.data(), m.head6.q, w.size() * 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(sc.data(), m.head6.sc, sc.size() * 2, cudaMemcpyDeviceToHost));
    }
    auto f = [](uint16_t b) { uint32_t u = (uint32_t)b << 16; float x; memcpy(&x, &u, 4); return x; };
    long bad = 0;
    for (int64_t r = 0; r < hm.rows; r++) {
        const uint16_t* row = &hm.d[(size_t)r * hm.K];
        double a = 0, e2 = 0;
        for (int64_t j = 0; j < hm.K; j++) { const double v = f(row[j]); a += v * v; }
        bool ok = lw_factors(resid[r], std::sqrt(a) * 1.000001, E[r], G[r]);
        if (g_lw == 2) {
            for (int g = 0; g < LW_G; g++) for (int o = 0; o < 8; o++) {
                const unsigned long long* p = &w[((size_t)r * LW_G + g) * 3];
                const uint32_t b = lw_quad(p[0], p[1], p[2], o);
                for (int j = 0; j < 4; j++) {
                    const double d = (double)f(row[g * 32 + 4 * o + j]) - (double)f(sc[(size_t)r * LW_G + g]) * (int8_t)(b >> (8 * j));
                    e2 += d * d;
                }
            }
            ok = ok && std::sqrt(e2) <= resid[r];
        }
        bad += !ok;
    }
    if (bad) { fprintf(stderr, "rank %d: QE_LAZY_WIDE: %ld head rows cannot be certified, refusing to start\n", g_rank, bad); exit(2); }
    auto up = [](const std::vector<float>& v) { float* d; CK(cudaMalloc(&d, v.size() * 4)); CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); g_dev_bytes += v.size() * 4; g_raw_len[d] = v.size() * 4; return d; };
    m.lw_E = up(E); m.lw_G = up(G);
    fprintf(stderr, "rank %d: QE_LAZY_WIDE=%d: steps of %d to 192 rows, %d survivors per row%s\n", g_rank, g_lw, g_lw_min, g_lw_cap, g_lw == 2 ? ", residuals verified" : "");
}
static Model load_model(const st::Checkpoint& ck) {
    Model m{};
    const std::string P = "model.language_model.";
    m.embed = upload(ck.get(P + "embed_tokens.weight")); boot::mark("embedding");
    m.lm_head = pack(host_rows(ck.get("lm_head.weight"), (int64_t)g_rank * VL(), VL()));
    m.final_hc = load_hc(ck, P + "hyper_connection_mixer", false); boot::mark("LM head");
    Prefetch pf;
    if (!getenv("QE_LOAD_PREFETCH") || atoi(getenv("QE_LOAD_PREFETCH")) != 0) pf.start(ck, P, NL, 2);
    for (int l = 0; l < NL; l++) {
        pf.cur = l;
        m.L[l] = load_layer(ck, P + "layers." + std::to_string(l) + ".", l % 4 == 3);
        fprintf(stderr, "\rlayer %d loaded (%.1f GB)", l, g_dev_bytes / 1e9);
    }
    pf.finish(); boot::mark("layers");
    if (pf.bytes > 0) fprintf(stderr, "rank %d: prefetched %.1f GB of layer tensors\n", g_rank, pf.bytes / 1e9);
    // MTP head: one full-attention layer (no PLE), its own final mixer, the main embedding and LM head
    m.mtp.L = load_layer(ck, "mtp.layers.0.", true, false);
    m.mtp.final_hc = load_hc(ck, "mtp.hyper_connection_mixer", false);
    m.mtp.fc_e = pack(host_mat(ck.get("mtp.fc_embedding.weight")));
    m.mtp.fc_h = pack(host_mat(ck.get("mtp.fc_hidden.weight")));
    m.mtp.ne = upload(ck.get("mtp.pre_fc_norm_embedding.weight"));
    m.mtp.nh = upload(ck.get("mtp.pre_fc_norm_hidden.weight")); boot::mark("draft layer");
    {
        const HostMat hm = host_rows(ck.get("lm_head.weight"), (int64_t)g_rank * VL(), VL());
        std::vector<float> rn;
        m.mtp.head = quant4(hm, &rn); boot::mark("head 4 bits");
        const std::string hps = mtp_hot_path();
        if (!hps.empty()) { const char* hp = hps.c_str();
            std::vector<std::vector<int>> part(g_world);
            std::ifstream hf(hp); long id;
            while (hf >> id) if (id >= 0 && id < long(g_world)*VL())
                part[id / VL()].push_back(int(id % VL()));
            for (int r = 0; r < g_world; ++r) {
                auto& v = part[r];
                std::sort(v.begin(), v.end());
                v.erase(std::unique(v.begin(), v.end()), v.end());
                if (v.empty()) v.push_back(0);
            }
            auto& loc = part[g_rank];
            if (g_mtp_last && g_world == 2) {
                auto& w = m.mtp;
                w.donor = part[1].size() > part[0].size();
                auto& big = part[w.donor];
                w.moved = int(big.size() - part[1-w.donor].size()) / 2;
                if (w.moved && g_rank != w.donor) {
                    std::vector<std::pair<int64_t,int64_t>> ranges;
                    for (int i = int(big.size()) - w.moved; i < int(big.size()); ++i)
                        ranges.emplace_back(w.donor * VL() + big[i], 1);
                    w.extra = quant4(host_rows(ck.get("lm_head.weight"), ranges, VOCAB));
                }
            }
            HostMat sub; sub.rows = (int64_t)loc.size(); sub.K = hm.K; sub.d.resize((size_t)sub.rows * sub.K);
            for (size_t i = 0; i < loc.size(); i++) memcpy(&sub.d[i * sub.K], &hm.d[(size_t)loc[i] * hm.K], sub.K * 2);
            m.mtp.hot = quant4(sub);  // per-row quantisation: the same 4-bit rows as the full copy
            CK(cudaMalloc(&m.mtp.hot_map, loc.size() * 4)); CK(cudaMemcpy(m.mtp.hot_map, loc.data(), loc.size() * 4, cudaMemcpyHostToDevice)); g_raw_len[m.mtp.hot_map] = loc.size() * 4;
            fprintf(stderr, "rank %d: QE_MTP_HOT %s: %zu of %d local head rows\n", g_rank, hp, loc.size(), VL());
        }
        if (g_lazy_head) { boot::mark("hot vocabulary");
            std::vector<double> wn(hm.rows);
            auto f = [](uint16_t b) { uint32_t u = (uint32_t)b << 16; float x; memcpy(&x, &u, 4); return x; };
            for (int64_t r = 0; r < hm.rows; r++) { double a = 0; for (int64_t j = 0; j < hm.K; j++) { double v = f(hm.d[(size_t)r * hm.K + j]); a += v * v; } wn[r] = std::sqrt(a) * 1.000001; }
            m.lm_rn = lazy_bound(rn, wn);
            if (g_lazy_b1 == 6 || g_lazy_bk == 6) { std::vector<float> r6; m.head6 = quant6(hm, &r6); m.lm_rn6 = lazy_bound(r6, wn); if (g_head_count) m.lm_wh6 = copy_norms(r6, wn); }
        }
        if (g_lw) lw_load_bounds(m, hm); boot::mark("head 6 bits and bounds");
    }
    fprintf(stderr, "\n");
    std::string pp = P + "layers.1.ple.";
    PLEW& e = m.ple;
    e.key = pack(host_mat(ck.get(pp + "key_proj.weight")));
    e.val = pack(host_mat(ck.get(pp + "value_proj.weight")));
    e.nk = upload(ck.get(pp + "norm_key.weight"));
    e.nq = upload(ck.get(pp + "norm_query.weight"));
    e.nc = upload(ck.get(pp + "norm_conv.weight"));
    e.conv = upload(ck.get(pp + "conv1d.weight"));
    load_i64(ck.get(pp + "ple_embedding.layer_multipliers"), e.mult, 3);
    load_i64(ck.get(pp + "ple_embedding.ngram_heads_vocab_sizes"), e.sizes, 16);
    load_i64(ck.get(pp + "ple_embedding.ngram_heads_offsets"), e.offs, 16);
    for (int i = 0; i < 128; i++) {
        const st::Tensor& t = ck.get(pp + "ple_embedding.ngram_embedding.shard_" + std::to_string(i) + ".weight");
        e.shards.push_back((const uint16_t*)t.data);
        e.shard_rows = t.shape[0];
    }
    // local heads to device memory (the worker reads the model over NFS: no table access while decoding)
    e.NHL = 16 / g_world; e.h0 = g_rank * e.NHL;
    int64_t rows = 0;
    for (int h = e.h0; h < e.h0 + e.NHL; h++) { e.hbase[h] = rows; rows += e.sizes[h]; }
    CK(cudaMalloc(&e.dtab, (size_t)rows * 256)); g_dev_bytes += (size_t)rows * 256; g_raw_len[e.dtab] = (size_t)rows * 256; boot::mark("n-gram allocation");
    {
        LdTimer lt{g_ld_ple};
        const int64_t CH = 1 << 20;  // rows per staging copy (256 MB)
        std::vector<uint16_t> stage((size_t)CH * 128);
        for (int h = e.h0; h < e.h0 + e.NHL; h++)
            for (int64_t r0 = 0; r0 < e.sizes[h]; r0 += CH) {
                int64_t n = std::min(CH, e.sizes[h] - r0);
                // rows split between QE_LOAD_THREADS threads (parallel reads: NFS on the worker)
                const int P = std::max(1, g_load_threads);
                std::vector<std::thread> th;
                auto part = [&](int p) {
                    for (int64_t i = n * p / P, i1 = n * (p + 1) / P; i < i1; ) {  // contiguous runs inside one shard
                        int64_t id = e.offs[h] + r0 + i, sh = id / e.shard_rows, off = id % e.shard_rows;
                        int64_t run = std::min(i1 - i, e.shard_rows - off);
                        memcpy(&stage[(size_t)i * 128], e.shards[sh] + off * 128, run * 256);
                        i += run;
                    }
                };
                for (int p = 1; p < P; p++) th.emplace_back(part, p);
                part(0); for (auto& x : th) x.join();
                if (g_load_sum) { const uint64_t* q = (const uint64_t*)stage.data(); for (size_t i = 0; i < (size_t)n * 32; i++) g_ple_hash = (g_ple_hash ^ q[i]) * 1099511628211ull; }
                CK(cudaMemcpy(e.dtab + (size_t)(e.hbase[h] + r0) * 128, stage.data(), n * 256, cudaMemcpyHostToDevice));
            }
        fprintf(stderr, "rank %d: PLE heads %d-%d on device (%.1f GB)\n", g_rank, e.h0, e.h0 + e.NHL - 1, rows * 256 / 1e9); boot::mark("n-gram table");
    }
    return m;
}

// ------------------------------------------------------------------------------------------------
// Per-sequence state and scratch buffers
// ------------------------------------------------------------------------------------------------
struct State {
    bf16* kv[NL + 1] = {};        // full-attention layers (and the MTP layer at index NL): [MAXLEN][local KV heads][K|V 512]
    bf16* kraw[NL + 1] = {};      // indexer raw keys [MAXLEN][128]
    bf16* kc[NL + 1] = {};        // indexer compressed keys [MAXLEN/4][128]
    float* gdn[NL] = {};          // [VH][128][128]
    bf16* gconv[NL] = {};         // [3][C]
    bf16* ple_hist = nullptr;     // [9][8192]
    // snapshots after each token t < T-1 of a step, to roll back rejected speculative tokens
    float* gdn_snap[NL] = {};     // [SNAPS][VH][128][128]
    GdnLog updates[NL] = {};
    int pending[BMAX] = {};  // records to replay on gdn: accepted drafts, and with QE_GDN_DEFER every row since the last write
    int gdn_base[BMAX] = {};  // QE_GDN_DEFER: records that stand before the drafts of the last step (0: that step wrote gdn)
    bool gdn_fresh[BMAX];     // QE_GDN_DEFER_CHECK: gdn was written outside the decode steps, the reference must copy it
    long gdn_step = 0;        // target decode steps run
    State() { std::fill_n(gdn_fresh, BMAX, true); }
    bf16* gconv_snap[NL] = {};    // [SNAPS][3][C]
    bf16* ple_snap = nullptr;     // [SNAPS][9][8192]
    // every buffer above holds NSLOT sequences (slot-major; caches: NSLOT*MAXLEN rows)
    std::vector<std::vector<int>> tokens;  // committed tokens per slot
    int cur = 0;                  // slot used by the single-sequence entry points
    std::vector<int> src;         // per slot: -1 = recurrent states in the main buffers, k = in snapshot k (after a rollback)
};
// One sequence's rows in a step: slot, tokens, and their first position (-1: after the slot's committed tokens).
struct SegIn { int slot; const int* toks; int n; int pos0 = -1; };
static const int g_simt_hc = tile_mode("QE_SIMT_HC");
static const int g_gdn_rows = tile_mode("QE_GDN_ROWS");
static const int g_gdn_replay = tile_mode("QE_GDN_REPLAY", 1);
static const bool g_rec_check = g_gdn_rows == 2 || g_gdn_replay == 2;
static int g_pf_gdn2 = tile_mode("QE_PF_GDN2");
// QE_GDN_DEFER (default 0; 2, 3 or 4): decode writes the recurrent states of a slot every that many steps (gdn_defer.cuh).
static int gdn_defer_env(const char* key, int lo, int hi) {
    const char* v = getenv(key);
    if (!v || !*v || !strcmp(v, "0")) return 0;
    if (!v[1] && *v >= '0' + lo && *v <= '0' + hi) return *v - '0';
    fprintf(stderr, "%s must be 0 or %d..%d\n", key, lo, hi); exit(2);
}
static int g_gdn_defer = gdn_defer_env("QE_GDN_DEFER", 2, 4);
static bool g_gdn_defer_on = g_gdn_defer != 0;  // at start, false again if serve gives the option up: the segment table has its planes, the slots their records
static const int g_gdnd_check = gdn_defer_env("QE_GDN_DEFER_CHECK", 1, 1), g_gdnd_fault = gdn_defer_env("QE_GDN_DEFER_FAULT", 1, 4);
static int gdn_seg_planes() { return !g_gdn_defer_on ? 5 : g_gdnd_check ? GDN_SEG_REF_END : GDN_SEG_WRITE + 1; }  // QE_SNAP_ONE=1 (default 0): with the replay records a slot never uses more than its first full recurrent state in the snapshot pool, and the first eight slots own seven of them. One for every slot. The histories (gconv_snap, ple_snap) keep their layout
struct Scratch {
    float *rec_qk = nullptr, *rec_saved = nullptr;
    bf16 *S, *xn, *d, *inj, *low, *g, *u, *a, *qkv, *xc, *z, *ab, *bb, *o, *y, *gate, *qbuf, *attn, *zs, *act, *shared, *gam, *routed;
    bf16* gam_p = nullptr; int ld_gam = 1;
    float* ex = nullptr;  // MoE sums [t][2][H] (routed, shared) of the last moe() call  // shared-expert gate logit (inside the merged shared GEMV output)
    bf16 *pk, *pv, *pgated, *pcin, *pemb, *pout;
    bf16 *me, *men, *mhn, *mE, *mhin;  // MTP: embedding, its norm, hidden norm, fc_embedding output, hidden input
    int64_t *h_pid, *pid;  // PLE local row ids (pinned host staging, device)
    bf16 *pemb_loc, *pemb_all;
    float *rlog, *wts, *ybuf, *logits, *glog, *af, *amax, *gmax;
    int *ids, *eids, *pos, *h_ids, *h_pos;  // h_*: pinned host staging
    bf16* rope;
    bf16 *iq, *iqr;   // indexer projection [T][640], roped queries [T][4][128]
    float* isc;       // indexer scores [T][MAXLEN/4]
    int* isel;        // selected blocks [T][512]
    int T = MAXT;     // rows this scratch holds
    int logit_rows = MAXT;  // logits rows held (a prompt chunk usually needs only its last row)
    bool no_out = false;    // prompt chunk before the last: no final mixer, logits or MTP outputs (QE_PROMPT_SKIP)
    bool v15 = false;  // this forward reads in v15 (v15.cuh); set and cleared by forward()
    bool prompt = false, multi_block = false;  // multi_block refers to the unsliced target chunk
    bool pf_projected = false;  // set only on block views in run_layers_overlap
#line 805
    int pf_cut = 0;  // local prefix length in a joined, single-slot target
    bool pf_save = false;  // the cache can hold this boundary
    const int* pack_cuts = nullptr;  // host only: slot after each physical block, -1 if no cut
    int *seg, *h_seg;       // [BMAX][3]: first row, rows, slot, then [BMAX] state source (device, pinned host)
    int* cseg;              // MTP after compaction: segment b = row b (one row each)
    int nseg = 1;           // segments of the current MTP call
    int segs = 0;           // host: rows of `seg` in use, 0 = not known (QE_PF_SEGS)
    bool plain_decode = false;  // no speculative rows, use the original D=0 target kernels
    bool spill = false;  // target needs policy 5 extra snapshots or pending replay
    bf16* sat_prompt = nullptr; // last target hidden row per admitted slot
    int *slot, *h_slot;     // per row: state slot
    int* mgrp;              // expert groups of a step (k_moe_group)
    float* apart;  // [work rows][QH][ATT_MAXP][258]
    bool blocked = false, gdn_pair = false;
    int pf_block = -1;
    // lazy LM head: final-norm row norms; list of (token, mask of rows) and its count; anchors' exact logits of
    // every rank [W][rows][m]; threshold and survivors per row (device, pinned host); full-head rows (QE_LAZY_CHECK)
    float *xnorm, *xa, *thr, *chk = nullptr; int *uidx, *ucount, *nsurv, *h_nsurv, *bad; unsigned* umask;
    bool lazy = false;                // logits rows are not computed until refine()
    std::vector<char> refined;        // per row (host)
    bool wide = false;                // QE_LAZY_WIDE: this step leaves its logits to lw_select() (set by the serving loop for one step)
    bf16* aux = nullptr;              // block inputs of the QE_AUX_LAYERS layers [2][T][H] (draft-head features)
};
static int g_aux_l[2] = {-1, -1};  // QE_AUX_LAYERS=a,b: keep the input of layers a and b's attention blocks

// fp32 GEMM output -> bf16 (rounded once, as the GEMV kernels do), with output stride
__global__ void k_f2b_rows(const float* __restrict__ in, int n, bf16* __restrict__ out, int ldo) { pdl_enter();
    int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        out[(size_t)t * ldo + i] = f2b(in[(size_t)t * n + i]);
}
static float* g_gemm_tmp = nullptr; static size_t g_gemm_tmp_n = 0;
// QE_GEMM_F2B=0: bf16-output prompt GEMMs add the escapes and round in two passes (finish_dense, k_f2b_rows) as before
static bool g_gemm_f2b = !getenv("QE_GEMM_F2B") || atoi(getenv("QE_GEMM_F2B")) != 0;
template <typename OutT> void x12_gemm_any(const PW& W, const bf16* x, int ldx, OutT* y, int ldy, int M, cudaStream_t s) {
    if (pass_wide()) {
        x12::require(M == g_pass->rows && (!x12::tail_plan || (M <= 64 && x12::tail_plan == PASS_SHORT)), "common pass: rows of a dense launch");
        for (int j = 0; j < (int)g_pass->blocks.size(); ++j) {
            PassScope p(j);
            const size_t r = g_pass->blocks[j].row;
            x12_gemm_any(W, x + r * ldx, ldx, y + r * ldy, ldy, g_pass->blocks[j].rows, s);
        }
        return;
    }
    if (g_pass) pass_guard(W, M);
#line 838
    for (int m0 = 0; m0 < M; m0 += 1024) {
        int Mc = std::min(1024, M - m0);
        if constexpr (sizeof(OutT) == 4) x12_gemm(W, x + (size_t)m0 * ldx, ldx, Mc, (float*)y + (size_t)m0 * ldy, ldy, s);
        else {
            size_t need = (size_t)Mc * W.rows;
            if (need > g_gemm_tmp_n) { if (g_gemm_tmp) CK(cudaFree(g_gemm_tmp)); CK(cudaMalloc(&g_gemm_tmp, need * 4)); g_gemm_tmp_n = need; }
            if (g_gemm_f2b && x12_gemm_bf16(W, x + (size_t)m0 * ldx, ldx, Mc, g_gemm_tmp, (bf16*)y + (size_t)m0 * ldy, ldy, s)) continue;
            x12_gemm(W, x + (size_t)m0 * ldx, ldx, Mc, g_gemm_tmp, W.rows, s);
            k_f2b_rows<<<dim3((W.rows + 255) / 256 < 64 ? (W.rows + 255) / 256 : 64, Mc), 256, 0, s>>>(g_gemm_tmp, W.rows, (bf16*)y + (size_t)m0 * ldy, ldy);
        }
    }
}

template <class T> static T* dalloc(size_t n) { void* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return (T*)p; }

constexpr int DMAX_CAP = 256;
static const int DMAX = g_sat_mtp ? DMAX_CAP : BMAX;  // preserve allocation and transfer sizes when off
// QE_RX_COMPACT=1 (whole-expert steps): experts placed in descending pair count, each rank sends only its own
// pairs' BF16 rows (RX_FMT_MOEC, about 30 % fewer bytes at 64 rows); same values read per slot: same bits.
// QE_WHOLE_SORT=1: the sorted placement alone.
static int g_rx_compact = getenv("QE_RX_COMPACT") ? atoi(getenv("QE_RX_COMPACT")) : 1;
static int g_whole_sort = getenv("QE_WHOLE_SORT") ? atoi(getenv("QE_WHOLE_SORT")) : 0;
// QE_WHOLE_BAL=1 (with the sorted placement): pairs of experts balanced by work between ranks; QE_DOWN_SPLIT=2: the
// routed down projection's passes of 8 pairs spread over 2 blocks per output tile above 16 rows (same dot products)
static int g_whole_bal = getenv("QE_WHOLE_BAL") ? atoi(getenv("QE_WHOLE_BAL")) : 0;
static int g_down_split = getenv("QE_DOWN_SPLIT") ? std::max(1, std::min(4, atoi(getenv("QE_DOWN_SPLIT")))) : 1;
static const int g_wide_rows = [] {
    const char* v = getenv("QE_WIDE_ROWS");
    if (!v) return 256;  // default with QE_ROW_POLICY=9 (dc87)
    char* end;
    const long r = strtol(v, &end, 10);
    if (*v && !*end && (r == 0 || (r >= WG_BASE && r <= WG_ROWS))) return r ? int(r) : WG_BASE;
    fprintf(stderr, "QE_WIDE_ROWS must be 0 or 64..256\n"); exit(2);
}();
static size_t group_ints(int T) {
    const int R = wg_capacity(std::min({T, DMAX, g_wide_rows}));
    return std::max<size_t>(MOE_G + (size_t)T * 8 + 256, wg_c(R) + 8 * R);
}
static bool pf_overlap(const Scratch&, int);
static Scratch make_scratch(int T = DMAX, int logit_rows = DMAX, bool prompt = false) {
    Scratch s{};
    s.T = T; s.logit_rows = logit_rows; s.prompt = prompt;
    if ((!prompt && (g_gdn_rows || g_gdn_replay)) || (prompt && g_pf_gdn2 == 2)) {
        s.rec_qk = dalloc<float>(size_t(T)*(2*KH()*128 + 2*VH()));
        if (prompt || g_rec_check) s.rec_saved = dalloc<float>(size_t(NSLOT)*VH()*128*128);
    }
    const int meta = (g_gdn_replay ? gdn_seg_planes() : 4) * BMAX;
    s.seg = dalloc<int>(meta); s.cseg = dalloc<int>(3 * BMAX); CK(cudaMallocHost(&s.h_seg, meta * 4));
    s.slot = dalloc<int>(T); CK(cudaMallocHost(&s.h_slot, T * 4));
    s.mgrp = dalloc<int>(group_ints(T));  // + expert owners (k_moe_group, prompt chunks)
    s.blocked = prompt && pf_apart;
    const int work = s.blocked ? std::min(T, 1024) : T;
    s.apart = dalloc<float>(size_t(work) * QH() * ATT_MAXP * 258);
    s.xnorm = dalloc<float>(T); s.thr = dalloc<float>(T); s.nsurv = dalloc<int>(T); CK(cudaMallocHost(&s.h_nsurv, T * 4));
    s.uidx = dalloc<int>(VL()); s.umask = dalloc<unsigned>(VL()); s.ucount = dalloc<int>(1); s.bad = dalloc<int>(4);
    s.xa = dalloc<float>((size_t)g_world * HEAD_ROWS * HEAD_AM + 8);
    if (g_lazy_check && !prompt) s.chk = dalloc<float>((size_t)logit_rows * VL());
    s.S = dalloc<bf16>(T * HH); s.xn = dalloc<bf16>(T * HH); s.d = dalloc<bf16>(T * HC_DI); s.inj = nullptr;
    s.low = dalloc<bf16>(T * HC_R); s.g = dalloc<bf16>(T * HH); s.u = dalloc<bf16>(T * H); s.a = dalloc<bf16>(T * H);
    if (g_aux_l[0] >= 0) s.aux = dalloc<bf16>((size_t)2 * T * H);
    s.gdn_pair = s.blocked && pf_overlap(s, T);
    const int gd = s.gdn_pair ? std::min(T, 2048) : T;
    s.qkv = dalloc<bf16>(gd * (8192 + 4096 + 64)); s.xc = dalloc<bf16>(gd * 8192);
    s.o = dalloc<bf16>(gd * 4096); s.y = dalloc<bf16>((s.gdn_pair ? work : T) * 4096);
    s.gate = dalloc<bf16>(T * (8192 + 1024 + IDX_ROWS)); s.qbuf = dalloc<bf16>(T * 16 * 256); s.attn = dalloc<bf16>(T * 4096);
    // The shared projection after the eight expert slots has 1025 columns on TP1.
    const int pad = s.blocked && g_world == 1 ? std::max(T, 64) : 64;
    s.zs = dalloc<bf16>(T * 9 * 1024 + pad);
    s.act = dalloc<bf16>(T * 9 * 512); s.shared = dalloc<bf16>(T * H);
    if (!s.blocked) {  // unused by prompt kernels
        s.z = dalloc<bf16>(T * 4096); s.ab = dalloc<bf16>(T * 32); s.bb = dalloc<bf16>(T * 32);
        s.gam = dalloc<bf16>(T); s.routed = dalloc<bf16>(T * H); s.iq = dalloc<bf16>(T * IDX_ROWS);
    }
    s.pk = dalloc<bf16>(T * HH); s.pv = dalloc<bf16>(T * H); s.pgated = dalloc<bf16>(T * HH); s.pcin = dalloc<bf16>(T * HH);
    s.pemb = dalloc<bf16>(T * H); s.pout = dalloc<bf16>(T * HH);
    s.me = dalloc<bf16>(T * H); s.men = dalloc<bf16>(T * H); s.mhn = dalloc<bf16>(T * HH); s.mE = dalloc<bf16>(T * H); s.mhin = dalloc<bf16>(T * HH);
    CK(cudaMallocHost(&s.h_pid, T * 16 * 8)); s.pid = dalloc<int64_t>(T * 16);
    s.pemb_loc = dalloc<bf16>(T * H); s.pemb_all = dalloc<bf16>(T * H);
    s.rlog = dalloc<float>(T * 256); s.wts = dalloc<float>(T * 8); s.ybuf = dalloc<float>(T * 13 * H + T * H / 2 + 16 * H + 16); { const int wm = (g_rx_compact ? 3 : g_whole_sort ? 1 : 0) | (g_whole_bal ? 5 : 0); CK(cudaMemcpyToSymbol(d_whole_mode, &wm, sizeof wm)); }  // 8 expert outputs + exchange (whole-expert packet: 5 * T * H + 4 floats; compact: own + peer rows, <= 4.5 * T * H + H + 8 more)
    s.logits = dalloc<float>((size_t)logit_rows * VOCAB); s.glog = dalloc<float>((size_t)logit_rows * VOCAB); s.af = dalloc<float>(T * H);
    s.amax = dalloc<float>(3 * T); s.gmax = dalloc<float>(3 * T * 8);
    s.ids = dalloc<int>(T); s.eids = dalloc<int>(T * 8); s.pos = dalloc<int>(T);
    CK(cudaMallocHost(&s.h_ids, T * 4)); CK(cudaMallocHost(&s.h_pos, T * 4));
    s.iqr = dalloc<bf16>(T * IDX_HQ * IDX_D);
    s.isc = dalloc<float>(size_t(work) * (MAXLEN / IDX_R)); s.isel = dalloc<int>(T * IDX_KBLK);
    s.rope = dalloc<bf16>((size_t)MAXLEN * 64);
    k_rope_table<<<MAXLEN, 32>>>(s.rope, MAXLEN);
    return s;
}

// Four replay records fit inside one full state. Keep a full state per
// slot for prompt packing, without allocating four full GDN states for it.
static const int g_snap_one = gdn_defer_env("QE_SNAP_ONE", 1, 1); static int gdn_snap_layout() { return g_snap_one && split_snaps() && (g_snap_dyn || g_gdn_defer_on) && g_gdn_replay && !g_rec_check ? -1 : g_snap_layout; } static size_t gdn_snap_pitch() {
    static_assert(4 * GdnLog::words * 4 <= 128 * 128);
    const size_t full = size_t(VH()) * 128 * 128;
    return g_row_policy && g_snap_layout == -4 && g_gdn_replay && !g_rec_check ? full / 4 : full;
}

static State make_state() {
    State st;
    const size_t NS = NSLOT, ML = (size_t)NSLOT * MAXLEN;
    const size_t snaps = snap_base(g_sat_mtp ? NSLOT : NSPEC, g_snap_layout);
    // The D=1 pool is also the prompt packing area. Replay needs no
    // extra full states. Its additional records fit inside snapshot zero.
    static_assert(SNAPS <= 8 && 8 * 4 * GdnLog::words <= 128 * 128);
    const bool split = split_snaps();
    const size_t planes = split && NSLOT > 8 ? (snap_depth(8) - 1) * (BMAX - 8) : 0;
    const size_t histories = snaps + planes;
    for (int l = 0; l <= NL; l++) {
        if (l == NL || l % 4 == 3) {
            st.kv[l] = dalloc<bf16>(ML * NKV() * 512);
            st.kraw[l] = dalloc<bf16>(ML * IDX_D); st.kc[l] = dalloc<bf16>(ML / IDX_R * IDX_D);
        } else {
            st.gdn[l] = dalloc<float>(NS * VH() * 128 * 128); st.gconv[l] = dalloc<bf16>(NS * 3 * GCH());
            const size_t states = g_gdn_replay && !g_rec_check ? snap_base(g_sat_mtp ? NSLOT : NSPEC, gdn_snap_layout()) : histories; if (!l && g_snap_one) fprintf(stderr, "rank %d: QE_SNAP_ONE: %zu full recurrent states kept for the rows, %zu without it\n", g_rank, states, g_gdn_replay && !g_rec_check ? snaps : histories);
            st.gdn_snap[l] = dalloc<float>(states * gdn_snap_pitch());
            st.gconv_snap[l] = dalloc<bf16>(histories * 3 * GCH());
            // Reuse each slot's own snapshot space. Check mode keeps full reference snapshots.
            const bool separate = g_gdn_replay && g_rec_check;
            const size_t p = separate ? size_t(VH())*4*GdnLog::words*(split ? 8 : 1) : gdn_snap_pitch();
            float* logs = separate ? dalloc<float>(snaps*p) : st.gdn_snap[l];
            st.updates[l] = {logs, p, gdn_snap_layout(), unsigned(g_snap_dyn ? p/8 : p)};
            // Every slot holds GDN_RECORDS records, also in the layouts that give a draft a whole snapshot entry.
            if (g_gdn_defer_on) st.updates[l].step = unsigned(size_t(VH())*128*128/GDN_RECORDS);
        }
    }
    st.ple_hist = dalloc<bf16>(NS * 9 * HH);
    st.ple_snap = dalloc<bf16>(histories * 9 * HH);
    st.tokens.resize(NSLOT); st.src.assign(NSLOT, -1);
    return st;
}

// New sequence in a slot: zero its recurrent states (graphs keep the buffers, so they are reset in place).
static void reset_slot(State& st, int slot) {
    // Attention and indexer caches need no reset: a position is always written before it is read.
    const size_t ns = (size_t)VH() * 128 * 128, nc = (size_t)3 * GCH();
    for (int l = 0; l < NL; l++) {
        if (st.gdn[l]) CK(cudaMemset(st.gdn[l] + slot * ns, 0, ns * 4));
        if (st.gconv[l]) CK(cudaMemset(st.gconv[l] + slot * nc, 0, nc * 2));
    }
    CK(cudaMemset(st.ple_hist + (size_t)slot * 9 * HH, 0, 9 * HH * 2));
    st.tokens[slot].clear();
    st.pending[slot] = 0; st.gdn_fresh[slot] = true;
    if ((int)st.src.size() > slot) st.src[slot] = -1;
}
static void reset_state(State& st) { reset_slot(st, st.cur); }

// ------------------------------------------------------------------------------------------------
// Forward pieces
// ------------------------------------------------------------------------------------------------
// QE_PROF=1: wall time per part of prompt chunks (synchronises the stream at each mark; diagnosis only)
#include <map>
static int g_prof = 0;  // 1: prompt chunks, 2: also decode steps (graphs off)
static std::map<std::string, double> g_prof_ms;
static std::chrono::steady_clock::time_point g_prof_t;
// QE_PROF=3: prompt phases timed with CUDA events (no synchronisation inside the chunk)
static bool g_pon = false; static std::vector<std::pair<const char*, cudaEvent_t>> g_pev; static std::vector<cudaEvent_t> g_epool;
static void pmark(const char* name, cudaStream_t st) {
    if (g_prof == 3) {
        if (!g_pon) return;
        cudaEvent_t e;
        if (g_epool.empty()) CK(cudaEventCreate(&e)); else { e = g_epool.back(); g_epool.pop_back(); }
        CK(cudaEventRecord(e, st)); g_pev.push_back({name, e});
        return;
    }
    if (!g_prof || (!g_big_gemm && g_prof < 2)) return;
    CK(cudaStreamSynchronize(st));
    auto t = std::chrono::steady_clock::now();
    if (name) g_prof_ms[name] += std::chrono::duration<double, std::milli>(t - g_prof_t).count();
    g_prof_t = t;
}
static void pdump() {
    if (!g_prof) return;
    if (g_prof == 3 && !g_pev.empty()) {
        CK(cudaDeviceSynchronize());
        for (size_t i = 1; i < g_pev.size(); i++) {
            float ms = 0; CK(cudaEventElapsedTime(&ms, g_pev[i - 1].second, g_pev[i].second));
            g_prof_ms[g_pev[i].first ? g_pev[i].first : "(between)"] += ms;
        }
        for (auto& p : g_pev) g_epool.push_back(p.second);
        g_pev.clear();
    }
    double tot = 0; for (auto& kv : g_prof_ms) tot += kv.second;
    for (auto& kv : g_prof_ms) fprintf(stderr, "rank %d prof %-12s %9.1f ms %5.1f %%\n", g_rank, kv.first.c_str(), kv.second, 100 * kv.second / tot);
    g_prof_ms.clear();
}

// HC mix: S -> block input s.u [T][H]; injection logits into s.inj [T][4] (when the module has them).
// normed: s.xn already holds the norm of S (computed by k_hc_combine_norm).
static bool g_hc_w = !getenv("QE_HC_W") || atoi(getenv("QE_HC_W")) != 0;  // k_hc_up_mix_w (same bits, fewer blocks)
static int g_hc_chunk = getenv("QE_HC_CHUNK") ? atoi(getenv("QE_HC_CHUNK")) : 0;  // HC up + gate mix by chunks of 16 or 32 rows above QE_HC_FUSE_ROWS
// QE_HC_FUSE_ROWS (default 16, 8 = as before): steps of up to this many rows use the fused kernel. Each row's
// arithmetic in k_hc_up_mix_w<M> does not depend on M (its own accumulator, same order), so the bits are the same.
static int g_hc_pair = getenv("QE_HC_PAIR") ? atoi(getenv("QE_HC_PAIR")) : 4;  // k_hc_up_mix_pair<2|4> for 16-row tiles (same bits)
static int g_hc_fuse_rows = getenv("QE_HC_FUSE_ROWS") ? std::max(8, std::min(16, atoi(getenv("QE_HC_FUSE_ROWS")))) : 16;
// QE_HC_FINISH=0: prompt chunks round the HC up projection to bf16 g, then mix (previous path, same bits)
static bool g_hc_finish = !getenv("QE_HC_FINISH") || atoi(getenv("QE_HC_FINISH")) != 0;
// QE_HC_FUSED=1 (prompt chunks): the HC up projection and k_hc_finish_gate in one kernel. A tile = 128 tokens x
// (16 channels x 4 streams): weight rows q*H + c0 + i, the same 32-wide k panels, the same mma chain per element;
// epilogue: the row's escapes in order (fmaf), bf16 rounding, sigmoid, then per (token, channel) the four streams
// mixed in order with k_hc_finish_gate's expressions. Same bits, without the [T][HH] fp32 temporary.
static int g_hc_fused = getenv("QE_HC_FUSED") ? atoi(getenv("QE_HC_FUSED")) : 1;
__global__ void __launch_bounds__(128) k_hc_up_fused(PW W, const bf16* __restrict__ low, int T, const bf16* __restrict__ xn, bf16* __restrict__ u) { pdl_enter();
    using namespace x12;
    constexpr int M = 128, N = 64, WM = 64, WN = 32, NT = 128;
    __shared__ uint4 a[2][M * 4], b[2][N * 4];
    const int c0 = blockIdx.x * 16, t0 = blockIdx.y * M;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int wt = warp / (N / WN) * WM, wr = warp % (N / WN) * WN;
    Acc acc[WM / 16][WN / 8] = {};
    Packed8 next[N * 4 / NT];
    auto fetch = [&](int k0) {
#pragma unroll
        for (int i = 0; i < N * 4 / NT; ++i) {
            const int j = i * NT + threadIdx.x, lr = j / 4, row = (lr / 16) * H + c0 + lr % 16, k = k0 + (j % 4) * 8;
            const size_t pos = size_t(row) * W.K + k;
            next[i].signs = *reinterpret_cast<const uint2*>(W.sm + pos);
            next[i].nibbles = *reinterpret_cast<const unsigned*>(W.nb + pos / 2);
        }
    };
    auto body = [&](auto fullc) {
        constexpr bool full = decltype(fullc)::value;
        int k0 = 0, stage = 0; const int end = W.K;
        stage_x<M,NT,full>(a[0], low, HC_R, t0, T, k0, W.K);
        fetch(k0); stage_weights<N,NT>(b[0], W.base, next);
        for (;;) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            k0 += 32;
            if (k0 < end) { stage_x<M,NT,full>(a[stage ^ 1], low, HC_R, t0, T, k0, W.K); fetch(k0); }
            compute_panel<WM,WN>(a[stage], b[stage], wt, wr, acc);
            if (k0 >= end) break;
            stage ^= 1;
            stage_weights<N,NT>(b[stage], W.base, next);
        }
    };
    if (T - t0 >= M) body(std::true_type{}); else body(std::false_type{});
    __syncthreads();
    float* sg = reinterpret_cast<float*>(&a[0][0]);  // [64 tokens][64 rows]: 16 KB = a
    for (int half = 0; half < 2; ++half) {
        if (wt == half * 64) {
#pragma unroll
            for (int m = 0; m < WM / 16; ++m)
#pragma unroll
                for (int n = 0; n < WN / 8; ++n)
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int lr = wr + 8*n + 2*(lane%4) + c, r = (lr / 16) * H + c0 + lr % 16;
                        const int begin = W.rp[r], fin = W.rp[size_t(r)+1];
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int tl = 16*m + lane/4 + 8*h, t = t0 + wt + tl;
                            if (t >= T) continue;
                            float v = acc[m][n].v[2*h + c];
                            for (int e = begin; e < fin; ++e) {
                                const uint32_t es = W.es[e];
                                v = fmaf(x12_escape_value(es), b2f(low[(size_t)t * HC_R + (es >> 16)]), v);
                            }
                            sg[tl * 64 + lr] = sigmoidf_(b2f(f2b(v)));
                        }
                    }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < 64 * 16; i += NT) {
            const int tl = i / 16, jj = i % 16, t = t0 + half * 64 + tl, j = c0 + jj;
            if (t < T) {
                float ac = 0.f;
#pragma unroll
                for (int q = 0; q < HC; q++) ac += sg[tl * 64 + q * 16 + jj] * b2f(xn[(size_t)t * HH + q * H + j]);
                u[(size_t)t * H + j] = f2b(ac / HC);
            }
        }
        __syncthreads();
    }
}
#include "v15/hc15.cuh"
static void v15_dump_mix(const HCW&, const Scratch&, int T, int L); static bool v15_mixer(const HCW& w, const Scratch& s);
#include "rowpad.cuh"
#include "hcparts.cuh"
#line 1111
static void hc_mix_ref(const HCW& w, Scratch& s, int T, cudaStream_t st, bool normed, bool shard) {
    if (g_row_pad && !shard && hc_mix_pad(w, s, T, st, normed)) return; pmark(nullptr, st);
    KTP("hc_norm");
    if (!normed) pdl_launch(k_hc_norm, dim3(HC, T), 256, 0, st, s.S, w.norm, s.xn, EPS);
    KTP("hc_down");
    if (shard && g_big_gemm) {
        // Same split-K plan as x12_gemm on 1024 rows. This view's af is dead until the next TP output.
        const int n = w.down.rows;
        x12::require(n == (w.inj ? HC_DI : HC_R) && w.down.K == HH, "HC down shape");
        x12::launch_dense<128,32,32,32>(w.down, s.xn, HH, T, s.af, n, st, 1024);
        k_f2b_rows<<<dim3((n + 255) / 256, T), 256, 0, st>>>(s.af, n, s.d, HC_DI);
        CK(cudaGetLastError());
    } else gemv(w.down, s.xn, HH, s.d, HC_DI, w.inj ? HC_DI : HC_R, HH, T, st);
    KTP("hc_up");
    if ((g_hc_pair == 2 || g_hc_pair == 4) && g_fuse_up && !g_big_gemm && T >= 16 && (T <= 64 || (!s.prompt && T <= g_wide_rows)) && T % 16 == 0 && w.up.K == HC_R && w.up.rows == HH) {
        wrec(w.up.sm, (size_t)HH * HC_R); wrec(w.up.nb, (size_t)HH * HC_R / 2);
        if (g_hc_pair == 4)
            pdl_launch(((g_fold16 & 1) ? k_hc_up_mix_pair<4, true> : k_hc_up_mix_pair<4>),
                       H / 8, 256, 0, st, w.up, s.d, HC_DI, s.xn, s.u, T);
        else pdl_launch((k_hc_up_mix_pair<2>), H / 8, 256, 0, st, w.up, s.d, HC_DI, s.xn, s.u, T);
        pmark("hc_mix", st);
        return;
    }
    if (g_fuse_up && T <= (g_hc_w ? g_hc_fuse_rows : 8) && !((T > 8 || x12::tail_plan > 64) && g_big_gemm) && w.up.K == HC_R) {
        wrec(w.up.sm, (size_t)HH * HC_R); wrec(w.up.nb, (size_t)HH * HC_R / 2);
        if (g_hc_w) switch (T) {
#define CASE(k) case k: pdl_launch((k_hc_up_mix_w<k>), H / 8, 256, 0, st, w.up, s.d, HC_DI, s.xn, s.u); break;
            CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
            CASE(9) CASE(10) CASE(11) CASE(12) CASE(13) CASE(14) CASE(15) CASE(16)  // shared steps (QE_HC_FUSE_ROWS)
#undef CASE
        } else switch (T) {
#define CASE(k) case k: pdl_launch((k_hc_up_mix<k>), H / 2, 256, 0, st, w.up, s.d, HC_DI, s.xn, s.u); break;
            CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
        }
    } else if (g_hc_chunk && g_fuse_up && g_hc_w && !g_big_gemm && w.up.K == HC_R) {
        // QE_HC_CHUNK=16|32: steps above QE_HC_FUSE_ROWS rows run k_hc_up_mix_w on chunks of rows (rows are
        // independent: same bits as k_hc_silu + the up GEMV + k_hc_gate_mix)
        wrec(w.up.sm, (size_t)HH * HC_R); wrec(w.up.nb, (size_t)HH * HC_R / 2);
        for (int m0 = 0; m0 < T;) {
            const int c = T - m0 >= 32 && g_hc_chunk >= 32 ? 32 : std::min(T - m0, 16);
            const bf16* dd = s.d + (size_t)m0 * HC_DI; const bf16* xx = s.xn + (size_t)m0 * HH; bf16* uu = s.u + (size_t)m0 * H;
            switch (c) {
#define CASE(k) case k: pdl_launch((k_hc_up_mix_w<k>), H / 8, 256, 0, st, w.up, dd, HC_DI, xx, uu); break;
                CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
                CASE(9) CASE(10) CASE(11) CASE(12) CASE(13) CASE(14) CASE(15) CASE(16) CASE(32)
#undef CASE
            }
            m0 += c;
        }
    } else {
        pdl_launch(k_hc_silu, T, HC_R, 0, st, s.d, HC_DI, s.low);
        // prompt chunks: x12_gemm would take launch_dense<128,64,64,32> with one slice here (128 row tiles);
        // the same panels, then escapes + bf16 rounding + gate mix in one kernel (same bits)
        // prompt chunks above 1024 rows (QE_PREFILL_CHUNK > 1024: 1024-row blocks, maybe a last block above 64 rows): per block
        if (g_hc_finish && g_big_gemm && x12::plan_rows(T) > 64 && (T <= 1024 || T % 1024 == 0 || T % 1024 > 64) && w.up.K == HC_R && w.up.rows == HH) {
            wrec(w.up.sm, (size_t)HH * HC_R); wrec(w.up.nb, (size_t)HH * HC_R / 2);
            if (g_hc_fused) {
                for (int m0 = 0; m0 < T; m0 += 1024) {
                    const int tb = std::min(1024, T - m0);
                    if (v15_mixer(w, s)) { k15_hc_up_fused<<<dim3(H / 16, (tb + 127) / 128), 128, 0, st>>>(w.up, s.low + (size_t)m0 * HC_R, tb, s.xn + (size_t)m0 * HH, s.u + (size_t)m0 * H); CK(cudaGetLastError()); } else pdl_launch(k_hc_up_fused, dim3(H / 16, (tb + 127) / 128), 128, 0, st, w.up, (const bf16*)(s.low + (size_t)m0 * HC_R), tb, (const bf16*)(s.xn + (size_t)m0 * HH), s.u + (size_t)m0 * H);
                }
                if (v15_mixer(w, s)) v15_dump_mix(w, s, T, 0); pmark("hc_mix", st);
                return;
            }
            const int TB = std::min(T, 1024);
            const size_t need = (size_t)TB * HH;
            if (need > g_gemm_tmp_n) { if (g_gemm_tmp) CK(cudaFree(g_gemm_tmp)); CK(cudaMalloc(&g_gemm_tmp, need * 4)); g_gemm_tmp_n = need; }
            for (int m0 = 0; m0 < T; m0 += TB) {
                const int tb = std::min(TB, T - m0);
                x12::panel_gemm<128, 64, 64, 32><<<dim3((HH - 1) / 64 + 1, (tb - 1) / 128 + 1, 1), 128, 0, st>>>(w.up, s.low + (size_t)m0 * HC_R, HC_R, tb, g_gemm_tmp, HH);
                CK(cudaGetLastError());
                k_hc_finish_gate<<<dim3(H / 256, tb), 256, 0, st>>>(w.up, g_gemm_tmp, s.low + (size_t)m0 * HC_R, s.xn + (size_t)m0 * HH, s.u + (size_t)m0 * H);
                CK(cudaGetLastError());
            }
        } else {
            gemv(w.up, s.low, HC_R, s.g, HH, HH, HC_R, T, st);
            pdl_launch(k_hc_gate_mix, dim3(H / 256, T), 256, 0, st, s.g, s.xn, s.u);
        }
    }
    pmark("hc_mix", st);
}

// A cooperative grid publishes all 256 rounded activations before up.
// Each CTA completes a channel tile over T. Overlap the last input
// tile if needed, but give each destination exactly one writer.
__global__ void __launch_bounds__(256) k_simt_hc(PW down, PW up, const bf16* x,
        bf16* d, bf16* low, bf16* u, int T, bool check) {
    KT_SCOPE();
    const int id = threadIdx.x, lane = id & 31, warp = id >> 5;
    __shared__ float part[8][2*DMAX_CAP];
    for (int j = 2*blockIdx.x; j < down.rows; j += 2*gridDim.x) {
        float w[4][2][8];
#pragma unroll
        for (int p = 0; p < 4; ++p)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int i = (j+r)*(HH/8) + id + p*256;
                x12_unpack8(reinterpret_cast<const uint2*>(down.sm)[i],
                    reinterpret_cast<const unsigned*>(down.nb)[i], down.base, w[p][r]);
            }
#pragma unroll 1
        for (int t = 0; t < T; t += 16) {
            const bf16* a = x + min(t,T-16)*HH;
            float acc[2][16] = {};
#pragma unroll
            for (int p = 0; p < 4; ++p) once_fma(a, HH, id+p*256, w[p], acc);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                for (int e = down.rp[j+r]+id; e < down.rp[j+r+1]; e += 256)
                    once_escape(down.es[e], a, HH, acc[r]);
                float v = fold16(acc[r], lane);
                if (!(lane&1)) part[warp][2*t + 16*r + lane/2] = v;
            }
        }
        __syncthreads();
        for (int i = id; i < 2*T; i += 256) {
            int t = i/2, c = j + (i&1), base = t & ~15;
            int k = 2*base + (i&1)*16 + t - min(base,T-16);
            float sum = 0.f;
#pragma unroll
            for (int p = 0; p < 8; ++p) sum += part[p][k];
            bf16 b = f2b(sum);
            if (check || c >= HC_R) tile_store(d + t*HC_DI + c, b, check);
            if (c < HC_R) {
                float z = b2f(b) * (1.f/HC);
                tile_store(low + t*HC_R+c, f2b(z * sigmoidf_(z)), check);
            }
        }
        __syncthreads();
    }
    cooperative_groups::this_grid().sync();
    __shared__ __align__(16) bf16 a[16*HC_R];
    __shared__ float g[HC][16][8];
    for (int j = 8*blockIdx.x; j < H; j += 8*gridDim.x) {
        float w[HC][8];
#pragma unroll
        for (int q = 0; q < HC; ++q) {
            int i = (q*H+j+warp)*32 + lane;
            x12_unpack8(reinterpret_cast<const uint2*>(up.sm)[i],
                reinterpret_cast<const unsigned*>(up.nb)[i], up.base, w[q]);
        }
#pragma unroll 1
        for (int t = 0; t < T; t += 16) {
            int base = min(t,T-16);
#pragma unroll
            for (int i = id; i < 16*HC_R/8; i += 256)
                reinterpret_cast<uint4*>(a)[i] =
                    reinterpret_cast<const uint4*>(low + base*HC_R)[i];
            __syncthreads();
            float acc[HC][16] = {};
            once_fma(a, HC_R, lane, w, acc);
#pragma unroll
            for (int q = 0; q < HC; ++q) {
                int row = q*H+j+warp;
                for (int e = up.rp[row]+lane; e < up.rp[row+1]; e += 32)
                    once_escape(up.es[e], a, HC_R, acc[q]);
                float v = fold16(acc[q], lane);
                int m = lane/2;
                if (!(lane&1)) g[q][m][warp^(m>>2)] = rb(v);
            }
            __syncthreads();
            int m = id/8, r = base+m, c = j+(id&7);
            if (m < 16 && r >= t) {
                float v = 0.f;
#pragma unroll
                for (int q = 0; q < HC; ++q)
                    v += sigmoidf_(g[q][m][(id&7)^(m>>2)]) * b2f(x[r*HH+q*H+c]);
                tile_store(u+r*H+c, f2b(v/HC), check);
            }
        }
    }
}

static int hc_grid = 0;
static void init_simt_hc() {
    int ok, sm, blocks;
    CK(cudaDeviceGetAttribute(&ok, cudaDevAttrCooperativeLaunch, 0));
    if (!ok) {
        fprintf(stderr, "QE_SIMT_HC: cooperative launch unavailable\n");
        if (g_simt_hc == 2) exit(2);
        return;
    }
    CK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0));
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k_simt_hc, 256, 0));
    hc_grid = std::min(sm*blocks, H/8);
    if (!hc_grid) { fprintf(stderr, "No resident HC grid\n"); exit(2); }
}

static bool use_simt_hc(const Scratch& s, int T) {
    return hc_grid && !s.prompt && !g_big_gemm && T >= 48 && T <= DMAX_CAP;
}

// Full TP2 prompt shards only. 1024/128 * ceil(rows/32) is 72 or 64,
// so launch_dense's logical plan has three slices in BOTH cases.
static bool use_pf_hc2(const Scratch& s, int n, bool shard) {
    return pf_hc2 && shard && n == 512 && s.prompt && g_hc_active &&
           g_big_gemm && !x12::tail_plan && g_hc_finish && g_hc_fused;
}

static __global__ void k_pf_hc2_down(PW w, const bf16* x, float* parts) {
    pdl_enter();
    __shared__ uint4 a[2][128*4];
    union Panels { uint4 wide[2][64*4], edge[2][16*4]; };
    __shared__ Panels b;
    int t = blockIdx.y * 128, r = blockIdx.x * 64;
    if (r < HC_R)
        x12::panel_body<128,64,32,32,true>(w,x,HH,512,parts,w.rows,r,t,a,b.wide);
    else
        x12::panel_body<128,16,16,16,false>(w,x,HH,512,parts,w.rows,r,t,a,b.edge);
}

// finish_dense<true> + k_f2b_rows + k_hc_silu. The last four
// columns are injection logits and never participate in SiLU.
static __global__ void k_pf_hc2_finish(PW w, const bf16* x, const float* parts,
                                       bf16* d, bf16* low, bool check) {
    pdl_enter();
    int r = blockIdx.x*32 + threadIdx.x%32;
    if (r >= w.rows) return;
    int t = blockIdx.y*32 + threadIdx.x/32, stride = 512*w.rows;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float* p = parts + (t+8*i)*w.rows + r;
        v[i] = p[0];
        v[i] += p[stride];
        v[i] += p[2*stride];
    }
    for (int e = w.rp[r]; e < w.rp[r+1]; ++e) {
        unsigned a = w.es[e];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            v[i] = fmaf(x12_escape_value(a), b2f(x[(t+8*i)*HH + (a>>16)]), v[i]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int row = t+8*i;
        bf16 b = f2b(v[i]);
        if (check || r >= HC_R) tile_store(d + row*HC_DI + r, b, check);
        if (r < HC_R) {
            float z = b2f(b) * (1.f / HC);
            tile_store(low + row*HC_R + r, f2b(z * sigmoidf_(z)), check);
        }
    }
}

// 128 tokens x 32 channels x 4 streams. Each warp has all four
// stream fragments for its eight channels, in stream order.
static __global__ void __launch_bounds__(256) k_pf_hc2_up(PW w, const bf16* low,
        const bf16* xn, bf16* u, bool verify) {
    pdl_enter();
    using namespace x12;
    __shared__ uint4 a[2][512], b[2][512];
    int id = threadIdx.x, warp = id/32, lane = id%32;
    int c0 = blockIdx.x*32, t0 = blockIdx.y*128;
    int wt = warp/4*64, wr = warp%4*32;
    Acc acc[4][4] = {};
    Packed8 next[2];
    auto fetch = [&](int k) {
        stage_x<128,256,true>(a[(k/32)&1],low,HC_R,t0,512,k,HC_R);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            int l = id/4 + 64*i;
            int r = ((l/8)%4)*H + c0 + (l/32)*8 + l%8;
            int p = r*HC_R + k + (id%4)*8;
            next[i].signs = *reinterpret_cast<const uint2*>(w.sm+p);
            next[i].nibbles = *reinterpret_cast<const unsigned*>(w.nb+p/2);
        }
    };
    fetch(0);
    stage_weights<128,256>(b[0],w.base,next);
#pragma unroll 1
    for (int k = 0; k < HC_R; k += 32) {
        int s = (k/32)&1;
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (k+32 < HC_R) fetch(k+32);
        compute_panel<64,32>(a[s],b[s],wt,wr,acc);
        if (k+32 < HC_R) stage_weights<128,256>(b[s^1],w.base,next);
    }
    int t = t0 + wt + lane/4, j = c0 + (warp%4)*8 + 2*(lane%4);
    float2 sum[8] = {};
#pragma unroll
    for (int q = 0; q < HC; ++q) {
        int r = q*H + j;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            for (int e = w.rp[r+c]; e < w.rp[r+c+1]; ++e) {
                unsigned es = w.es[e];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float& v = acc[i/2][q].v[2*(i%2)+c];
                    v = fmaf(x12_escape_value(es), b2f(low[(t+8*i)*HC_R+(es>>16)]), v);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float* v = acc[i/2][q].v + 2*(i%2);
            float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xn+(t+8*i)*HH+r));
            sum[i].x += sigmoidf_(b2f(f2b(v[0]))) * x.x;
            sum[i].y += sigmoidf_(b2f(f2b(v[1]))) * x.y;
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        bf16* dst = u + (t+8*i)*H + j;
        bf16 x = f2b(sum[i].x / HC), y = f2b(sum[i].y / HC);
        if (verify) {
            tile_store(dst,x,true);
            tile_store(dst+1,y,true);
        } else *reinterpret_cast<__nv_bfloat162*>(dst) = __halves2bfloat162(x,y);
    }
}

#include "waves_run.cuh"
#line 1426
static void pf_hc2_mix(const HCW& w, Scratch& s, cudaStream_t st, bool normed) {
    bool check = pf_hc2 == 2;
    if (check) hc_mix_ref(w,s,512,st,normed,true);
    pmark(nullptr,st);
    KTP("hc_norm");
    if (!normed && !check)
        pdl_launch(k_hc_norm, dim3(HC,512), 256, 0, st, s.S,w.norm,s.xn,EPS);
    // af is dead here, as in hc_mix_ref. Use it for all three planes.
    static_assert(3*HC_DI <= H);
    KTP("hc_down");
    if (!wave_hc_down(w.down, s.xn, s.af, w.inj, st))
#line 1436
    pdl_launch(k_pf_hc2_down, dim3(w.inj ? 5 : 4,4,3), 256, 0, st, w.down,s.xn,s.af);
    pdl_launch(k_pf_hc2_finish, dim3(w.inj ? 9 : 8,16), 256, 0, st,
               w.down,s.xn,s.af,s.d,s.low,check);
    KTP("hc_up");
    wrec(w.up.sm, size_t(HH)*HC_R);
    wrec(w.up.nb, size_t(HH)*HC_R/2);
    if (v15_mixer(w, s)) { k15_pf_hc2_up<<<dim3(H/32,4), 256, 0, st>>>(w.up,s.low,s.xn,s.u,check); CK(cudaGetLastError()); v15_dump_mix(w, s, 512, 1024); } else pdl_launch(k_pf_hc2_up, dim3(H/32,4), 256, 0, st, w.up,s.low,s.xn,s.u,check);
    pmark("hc_mix",st);
}

static void hc_mix_local(const HCW& w, Scratch& s, int T, cudaStream_t st, bool normed, bool shard) {
    if (use_pf_hc2(s,T,shard) && w.down.K == HH && w.down.rows == (w.inj ? HC_DI : HC_R)
            && w.up.K == HC_R && w.up.rows == HH)
        return pf_hc2_mix(w,s,st,normed);
#line 1288
    if (shard || !use_simt_hc(s,T) || w.down.K != HH || w.down.rows != (w.inj ? HC_DI : HC_R)
            || w.up.K != HC_R || w.up.rows != HH)
        return hc_mix_ref(w,s,T,st,normed,shard);
    bool check = g_simt_hc == 2;
    if (check) {
        hc_mix_ref(w,s,T,st,normed,false);
        pdl_launch(k_hc_silu, T, HC_R, 0, st, s.d, HC_DI, s.low);
    } else {
        pmark(nullptr,st);
        KTP("hc_norm");
        if (!normed) pdl_launch(k_hc_norm, dim3(HC,T), 256, 0, st, s.S, w.norm, s.xn, EPS);
        for (auto p : {w.down,w.up}) {
            wrec(p.sm, size_t(p.rows)*p.K);
            wrec(p.nb, size_t(p.rows)*p.K/2);
        }
    }
    KTP("hc_simt");
    KTL();
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeCooperative;
    attr.val.cooperative = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(hc_grid);
    cfg.blockDim = dim3(256);
    cfg.stream = st;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    CK(cudaLaunchKernelEx(&cfg, k_simt_hc, w.down, w.up, s.xn, s.d, s.low, s.u, T, check));
    pmark("hc_mix",st);
}

// Keep the eight rounded residuals per thread across the RMS reduction.
__global__ void k_simt_combine(bf16* S, const float* B, int ld, const float* sh,
        const bf16* gam, const bf16* inj, int lg, const bf16* nw, bf16* xn, const bf16* saved) {
    pdl_enter();
    int q = blockIdx.x, t = blockIdx.y, off = t*HH+q*H;
    float a = 2.f * sigmoidf_(b2f(inj[t*HC_DI+q])/HC);
    float sg = sh ? sigmoidf_(b2f(gam[t*lg])) : 0.f;
    float v[8], ss = 0.f;
    __shared__ float tmp[32];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int j = threadIdx.x + 256*i;
        float b = rb(B[t*ld+j]);
        if (sh) b = b + sg * rb(sh[t*ld+j]);
        bf16 o = f2b(b2f((saved ? saved : S)[off+j]) + b*a);
        tile_store(S+off+j, o, saved != nullptr);
        v[i] = b2f(o);
        ss += v[i]*v[i];
    }
    float r = rsqrtf(block_sum(ss,tmp)/H + EPS);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int j = threadIdx.x + 256*i;
        float y = v[i]*r;
        tile_store(xn+off+j, f2b(fmaf(y,b2f(nw[q*H+j]),y)), saved != nullptr);
    }
}

// Two output channels, 32 tokens per warp. Warps 0 and 1
// unpack the complete weight tile once for all consumer warps.
template<int K, class Y>
__global__ void __launch_bounds__(256) k_gdn_proj(PW W, const bf16* x, Y* y, int T, bool check) {
    pdl_enter();
    int row = blockIdx.x*2, lane = threadIdx.x&31, t = threadIdx.x&~31;
    float a[2][32] = {};
    paired_dot<K>(W, x, K, row, a, T);
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int b = 0; b < 32; b += 16) {
            float v[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = a[r][b+i];
            float z = fold16(v,lane);
            int m = min(t,T-32)+b+lane/2;
            if (!(lane&1) && m >= t) {
                Y* dst = y + m*W.rows + row+r;
                if constexpr (sizeof(Y)==2) tile_store(dst,f2b(z),check);
                else tile_store(dst,z,check);
            }
        }
}

template<class Y>
static void gdn_proj(const PW& W, const bf16* x, Y* y, int N, int K, int T, bool rows, cudaStream_t st, int cap) {
    if (!rows || T < 64 || T > 256 || N != W.rows || K != W.K || N%2 || (K != H && K != 4096))
        return gemv_pad(W,x,K,y,N,N,K,T,cap,st);
    bool check = g_gdn_rows == 2;
    if (check) gemv(W,x,K,y,N,N,K,T,st);
    else { wrec(W.sm,size_t(N)*K); wrec(W.nb,size_t(N)*K/2); }
    auto kernel = K == H ? k_gdn_proj<H,Y> : k_gdn_proj<4096,Y>;
    pdl_launch(kernel, N/2, 32*((T+31)/32), 2*K*sizeof(float), st, W,x,y,T,check);
}

// Copy the actual source before the reference can overwrite a rollback slot.
__global__ void k_save_gdn(const int* seg, const float* state, const float* snap,
                           float* saved, int stride, int depth, bool replay) {
    pdl_enter();
    int b = blockIdx.y, i = blockIdx.x*256 + threadIdx.x;
    if (!seg[3*b+1]) return;
    int sl = seg[3*b+2], src = seg[3*BMAX+b];
    // The reference leaves row zero in snap[0] on a multirow step,
    // including full acceptance. Save it before the reference overwrites it.
    if (replay && (src >= 0 || seg[4*BMAX+b])) src = 0;
    saved[b*stride+i] = src < 0 ? state[sl*stride+i] : snap[(snap_base(sl,depth)+src)*stride+i];
}

// QE_GDN_PREP=0: prompt chunks use the decode GDN kernels (k_gdn_conv, k_gdn_recurrent) as before
static bool g_gdn_prep = !getenv("QE_GDN_PREP") || atoi(getenv("QE_GDN_PREP")) != 0;
static float* g_gdn_qk = nullptr; static size_t g_gdn_qk_n = 0;  // prompt: prepared q, k [T][2][KH][128] then alpha, beta [T][VH][2]
// QE_PF_SEGS: the prompt kernels with one grid layer per segment (convolution, recurrence) are launched for the segments in use,
// not for every slot: the blocks of the other layers read a row count of zero and return, 64,512 of 65,536 for one prompt with 64 slots.
// 2 = the rows left out are read on the device and must be empty. QE_PF_SEGS_FAULT=1 (with 2): one segment too few.
static int pf_segs = pf_mode("QE_PF_SEGS");
static const int pf_segs_fault = pf_mode("QE_PF_SEGS_FAULT");
static unsigned long long pf_segs_calls = 0, pf_segs_words = 0;
static __global__ void k_seg_used(const int* seg, int from, int* first) {
    int b = threadIdx.x;
    if (b >= from && b < BMAX && seg[3*b+1]) atomicMin(first, b);
}
static int pf_segs_end() {
    if (pf_segs || pf_segs_calls) fprintf(stderr, "rank %d QE_PF_SEGS groups=%llu words=%llu\n", g_rank, pf_segs_calls, pf_segs_words);
    return check_end(g_rank, "PF_SEGS", pf_segs == 2, pf_segs_words, "", pf_segs_fault, pf_segs_calls != 0);
}
static int gdn_grid_segments(const Scratch& s, cudaStream_t st) {
    if (trim_active) return 1;
    if (!pf_segs || !s.prompt || !s.segs) return g_seg_grid;
    const int n = s.segs - (pf_segs_fault == 1);
    ++pf_segs_calls;
    if (pf_segs == 2) {
        int *d, h = -1;
        CK(cudaMallocAsync((void**)&d, sizeof(int), st));
        CK(cudaMemsetAsync(d, 0x7f, sizeof(int), st));
        k_seg_used<<<1,BMAX,0,st>>>(s.seg, n, d);
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(&h, d, sizeof(int), cudaMemcpyDeviceToHost, st));
        CK(cudaFreeAsync(d, st)); CK(cudaStreamSynchronize(st));
        if (h != 0x7f7f7f7f) {
            fprintf(stderr, "rank %d QE_PF_SEGS group=%llu view=%d word=%d\n", g_rank, pf_segs_calls, n, h);
            fflush(stderr); _exit(3);
        }
        pf_segs_words += BMAX - n;
    }
    return std::max(n, 1);
}
static int pf_gdn_segments(const Scratch& s) {
    // run_layers_overlap builds exactly one segment with k_seg_block.
    return (s.pf_block >= 0 || trim_active) ? 1 : g_seg_grid;
}
static void pf_gdn_conv(const LayerW& w, State& state, int l, Scratch& s, int T, cudaStream_t st) {
    const int c = GCH(), ld = c + 128*VH() + 2*VH();
    dim3 grid((c+255)/256, (T+GDN_CT-1)/GDN_CT, pf_gdn_segments(s));
    pdl_launch(k_gdn_conv_tiled, grid, 256, 0, st, s.qkv, state.gconv[l], w.conv, s.xc, c, ld, s.seg);
}
// s.o is ping-ponged. s.y is single-buffered in pair mode, so only
// the reference uses it, always on the recurrence stream for piped calls.
static void pf_gdn2(const LayerW& w, float* state, Scratch& s, int T, cudaStream_t st) {
    const int ns = pf_gdn_segments(s);
    const int nv = VH()*128, ld = 3*nv + 2*VH();
    const bf16* z = s.qkv + GCH();
    const bool check = g_pf_gdn2 == 2;
    if (check) {
        CK(cudaMemcpyAsync(s.rec_saved, state, size_t(NSLOT)*nv*128*sizeof(float),
                           cudaMemcpyDeviceToDevice, st));
        float *qk = s.rec_qk, *ab = qk + size_t(T)*nv;
        pdl_launch(k_gdn_prep, dim3(T,KH()), 32, 0, st, s.xc, z+nv, z+nv+VH(),
                   w.A_log, w.dt_bias, qk, ab, ld);
        pdl_launch(k_gdn_recurrent_prep<-1>, dim3(VH(),4,ns), 32, 0, st,
                   s.xc, qk, ab, state, s.o, KH(), s.seg, (float*)nullptr,
                   (const float*)nullptr, GdnLog{});
        pdl_launch(k_gdn_norm_gate, dim3(VH(),T), 128, 0, st, s.o,z,w.gnorm,s.y,EPS,ld);
    }
    pdl_launch(k_pf_gdn2, dim3(VH(),ns), 192, 0, st, s.xc,z,w.A_log,w.dt_bias,
               w.gnorm,EPS,s.seg,state,s.o,check ? s.rec_saved : nullptr,check ? s.y : nullptr);
}
#include "gdn_defer.cuh"
#include "v15.cuh"
#line 1399
static void gdn_layer(const LayerW& w, State& state, int l, Scratch& s, int T, cudaStream_t st) {
    const int C = GCH(), NV = VH() * 128, LD = C + NV + 2 * VH();  // per token: qkv | z | a | b
    pmark(nullptr, st);
    KTP("gdn_in");
    const bool prepared = !s.prompt && s.rec_qk && !g_big_gemm;
    const bool rows = prepared && g_gdn_rows;
    if (!s.pf_projected) gdn_proj(w.gin,s.u,s.qkv,LD,H,T,rows,st,pad_cap(s));
    pmark("gdn_in", st); KTP("gdn_rec");
    const bf16 *zp = s.qkv + C, *ap = zp + NV, *bp = ap + VH();
    const bool snap = !s.prompt;  // prompt chunks are never rolled back
    const bool fused = !snap && g_gdn_prep && g_pf_gdn2;
    if (fused) {
        pf_gdn_conv(w, state, l, s, T, st);
        pf_gdn2(w, state.gdn[l], s, T, st);
    } else if (!snap && g_gdn_prep) {
#line 1410
        const size_t nqk = (size_t)T * 2 * KH() * 128, need = nqk + (size_t)T * VH() * 2;
        if (need > g_gdn_qk_n) { if (g_gdn_qk) CK(cudaFree(g_gdn_qk)); CK(cudaMalloc(&g_gdn_qk, need * 4)); g_gdn_qk_n = need; }
        float *qk = g_gdn_qk, *abf = g_gdn_qk + nqk;
        pdl_launch(k_gdn_conv_tiled, dim3((C + 255) / 256, (T + GDN_CT - 1) / GDN_CT, gdn_grid_segments(s, st)), 256, 0, st, s.qkv, state.gconv[l], w.conv, s.xc, C, LD, s.seg);
        pdl_launch(k_gdn_prep, dim3(T, KH()), 32, 0, st, s.xc, ap, bp, w.A_log, w.dt_bias, qk, abf, LD);
        if (s.v15) v15_recurrence(l, state, s, qk, abf, T, st); else pdl_launch(k_gdn_recurrent_prep<-1>, dim3(VH(), 4, gdn_grid_segments(s, st)), 32, 0, st, s.xc, qk, abf, state.gdn[l], s.o, KH(), s.seg, (float*)nullptr, (const float*)nullptr, GdnLog{});
    } else {
    pdl_launch(SNAP_KERNEL(k_gdn_conv), dim3((C + 255) / 256, trim_active ? 1 : g_seg_grid), 256, 0, st, s.qkv, state.gconv[l], w.conv, s.xc, C, snap ? state.gconv_snap[l] : nullptr, LD, s.seg);
    const int ns = trim_active ? 1 : g_seg_grid;
    const bool check = prepared && g_rec_check;
    if (check) {
        int stride = VH()*128*128;
        pdl_launch(k_save_gdn, dim3(stride/256,ns), 256, 0, st, s.seg, state.gdn[l],
                   state.gdn_snap[l], s.rec_saved, stride, g_snap_layout, bool(g_gdn_replay));
    }
    if (!prepared || check)
        pdl_launch(SNAP_KERNEL(k_gdn_recurrent), dim3(VH(),4,ns), 32, 0, st, s.xc, ap, bp,
                   w.A_log, w.dt_bias, state.gdn[l], s.o, KH(), snap ? state.gdn_snap[l] : nullptr, LD, s.seg);
    if (prepared) {
        float* qk = s.rec_qk;
        float* ab = qk + size_t(T)*2*KH()*128;
        pdl_launch(k_gdn_prep, dim3(T,KH()), 32, 0, st, s.xc, ap, bp, w.A_log, w.dt_bias, qk, ab, LD);
        auto kernel = g_gdn_replay
            ? (check ? k_gdn_recurrent_prep<0,true,true> : k_gdn_recurrent_prep<0,false,true>)
            : (check ? k_gdn_recurrent_prep<0,true> : k_gdn_recurrent_prep<0,false>);
        if (s.spill) kernel = g_gdn_replay
            ? (check ? k_gdn_recurrent_prep<1,true,true> : k_gdn_recurrent_prep<1,false,true>)
            : (check ? k_gdn_recurrent_prep<1,true> : k_gdn_recurrent_prep<1,false>);
        if (g_gdn_defer) gdn_defer_launch(state, l, s, ns, qk, ab, st);
        else
#line 1438
        pdl_launch(kernel, dim3(VH(),4,ns), 32, 0, st, s.xc, qk, ab, state.gdn[l],
                   s.o, KH(), s.seg, state.gdn_snap[l], s.rec_saved, state.updates[l]);
        if (g_gdnd_check) gdn_defer_compare(state, l, s, T, ns, qk, ab, st);
    }
    }
#line 1442
    if (!fused) pdl_launch(k_gdn_norm_gate, dim3(VH(), T), 128, 0, st, s.o, zp, w.gnorm, s.y, EPS, LD);
    pmark("gdn_rec", st);
    KTP("gdn_out");
    gdn_proj(w.out,fused ? s.o : s.y,s.af,H,NV,T,rows,st,pad_cap(s));
    pmark("gdn_out", st);
    allreduce(s.af, (size_t)T * H, st);
    pmark("allreduce", st);
    // rounded to bf16 inside k_hc_combine_f
}

// QE_GDN_PIPE=1 (prompt chunks of several 1024-row blocks, with QE_PROMPT_OVERLAP): the GDN recurrence of block j
// runs on its own stream while the main stream computes the HC mix, input projection and convolution of block j+1;
// the norm/gate and output projection of block j follow on the main stream. Same kernels, same arguments, the
// recurrence of the blocks in order (one stream), so the same bits.
static int g_gdn_pipe = getenv("QE_GDN_PIPE") ? atoi(getenv("QE_GDN_PIPE")) : 1;
static int g_rs_prio = getenv("QE_GDN_PRIO") ? atoi(getenv("QE_GDN_PRIO")) : 1;  // recurrence stream at the highest priority
static cudaStream_t g_rs = nullptr; static cudaEvent_t g_ev_gf[PF_BLOCKS], g_ev_gr[PF_BLOCKS];
static float* g_gqk[2] = {}; static size_t g_gqk_n = 0;
namespace retile { static int pf_flag(const char* n) { const int v = pf_mode(n); if (v > 1) { fprintf(stderr, "%s must be 0 or 1\n", n); exit(2); } return v; }
using U = unsigned long long;
static int lone_blocks = 0;  // full blocks of a single-segment target forward only
struct Trial {
    const char* name;
    int mode, fault;
    U calls = 0, words = 0, lone = 0; bool asked = false, dflt;  // asked: once in this run, at the start or later. dflt: on without having been asked for
    explicit Trial(const char* n, int d = 0) : name(n), mode(pf_mode(n, d)), fault(pf_mode((std::string(n)+"_FAULT").c_str())), dflt(d && !(getenv(n) && *getenv(n))) {
        if (fault && mode != 2) { fprintf(stderr, "%s_FAULT needs mode 2\n", n); exit(2); }
    }
    int end() const {
        if (mode || calls || asked) fprintf(stderr, "rank %d %s groups=%llu words=%llu lone=%llu%s\n", g_rank, name, calls, words, lone, calls ? "" : dflt ? " on by default, never launched" : " ASKED FOR AND NEVER LAUNCHED");
        return check_end(g_rank, name+3, mode == 2, words, "", fault, calls != 0);
    }
};
static Trial stripes("QE_PF_STRIPES", g_v15 && !g_v15_dump), tall("QE_PF_TALL"), wide("QE_PF_QOUT");

// Compare each stage before its consumer. Each view starts one logical block after the last.
template<class Y, class Old, class New>
static void run(Trial& a, cudaStream_t st, Y* y, int n, int width, int blocks, Old old, New launch) {
    ++a.calls;
    if (!g_pass) ++a.lone;
    if (a.mode == 1) { launch(); CK(cudaGetLastError()); return; }
    Y* ref;
    U *bad, first[PF_BLOCKS];
    size_t count = size_t(n)*width, pitch = size_t(PASS_BLOCK)*width;
    CK(cudaMallocAsync((void**)&ref, blocks*count*sizeof(Y), st));
    CK(cudaMallocAsync((void**)&bad, blocks*sizeof(U), st));
    CK(cudaMemsetAsync(bad, 255, blocks*sizeof(U), st));
    for (int j = 0; j < blocks; ++j) {
        old(j, ref+j*count);
        x12::k_epi_words<<<n,256,0,st>>>(y+j*pitch,width,ref+j*count,width,(U*)nullptr);
    }
    if (a.fault != 1) launch(); // Fault 1 skips the producer.
    if (a.fault == 2) { // Restore the poison in the final word.
        x12::k_epi_words<<<1,1,0,st>>>(y+(blocks-1)*pitch+count-1,1,ref+blocks*count-1,1,(U*)nullptr);
    }
    for (int j = 0; j < blocks; ++j)
        x12::k_epi_words<<<n,256,0,st>>>(y+j*pitch,width,ref+j*count,width,bad+j);
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(first,bad,blocks*sizeof(U),cudaMemcpyDeviceToHost,st));
    CK(cudaFreeAsync(bad,st)); CK(cudaFreeAsync(ref,st)); CK(cudaStreamSynchronize(st));
    for (int j = 0; j < blocks; ++j) if (first[j] != ~0ull) {
        fprintf(stderr,"rank %d %s group=%llu view=%d word=%llu fault=%d\n",g_rank,a.name,a.calls,j,first[j],a.fault);
        fflush(stderr); _exit(3);
    }
    a.words += blocks*count;
}
// Mirror the original large-row split decision, including the logical plan for each half.
static bool single(const PW& w, bool grouped = false) {  // grouped: whole weights of v15 (escapes in place), read by the same tiles
    int tile = w.rows <= 1024 ? 32 : (w.rows <= 2048 || w.K <= 256 ? 64 : 128);
    return (!w.dec || (grouped && g_v15)) && (w.K/256 <= 1 || ((w.rows-1)/tile+1)*((PASS_BLOCK-1)/128+1) >= 96);
}
template<class Y>
static bool project(const PW& w, const bf16* x, Y* y, int t, cudaStream_t st) {
    constexpr bool in = sizeof(Y) == 2;
    Trial& a = in ? tall : wide;
    if (!a.mode || (g_pass ? g_pass_block < 0 : !lone_blocks) || t != PASS_BLOCK ||
        !g_big_gemm || x12::tail_plan || !single(w) ||
        x12::g_pf_heavy || x12::g_pf_epi == 2 || (in && x12::g_pf_store)) return false;
    if (g_pass) pass_guard(w,t);
    run(a,st,y,t,w.rows,1,[&](int,Y* r) { x12_gemm_any(w,x,w.K,r,w.rows,t,st); },[&] {
        if constexpr (in) {
            dim3 grid((w.rows+63)/64,(t+255)/256);
            x12::panel_gemm_c<256,64,64,32,2><<<grid,256,0,st>>>(w,x,w.K,t,y,w.rows);
        } else {
            dim3 grid((w.rows+127)/128,(t+127)/128);
            x12::panel_gemm<128,128,64,32><<<grid,256,0,st>>>(w,x,w.K,t,y,w.rows);
            x12::finish_dense<false><<<dim3((w.rows+31)/32,(t+31)/32),256,0,st>>>(w,x,w.K,t,nullptr,1,y,w.rows);
        }
    });
    return true;
}
}
static void gdn_front(const LayerW& w, State& state, int l, Scratch& s, int T, int par, cudaStream_t st) {
    const int C = GCH(), NV = VH() * 128, LD = C + NV + 2 * VH();
    KTP("gdn_in");
    if (!s.pf_projected && !retile::project(w.gin,s.u,s.qkv,T,st)) gemv(w.gin, s.u, H, s.qkv, LD, LD, H, T, st);
    KTP("gdn_rec");
    if (g_pf_gdn2) return pf_gdn_conv(w, state, l, s, T, st);
#line 1462
    const bf16 *zp = s.qkv + C, *ap = zp + NV, *bp = ap + VH();
    const size_t nqk = (size_t)T * 2 * KH() * 128, need = nqk + (size_t)T * VH() * 2;
    if (need > g_gqk_n) { CK(cudaStreamSynchronize(st)); CK(cudaStreamSynchronize(g_rs)); for (auto& p : g_gqk) { if (p) CK(cudaFree(p)); CK(cudaMalloc(&p, need * 4)); } g_gqk_n = need; }
    float *qk = g_gqk[par], *abf = qk + nqk;
    pdl_launch(k_gdn_conv_tiled, dim3((C + 255) / 256, (T + GDN_CT - 1) / GDN_CT, gdn_grid_segments(s, st)), 256, 0, st, s.qkv, state.gconv[l], w.conv, s.xc, C, LD, s.seg);
    pdl_launch(k_gdn_prep, dim3(T, KH()), 32, 0, st, s.xc, ap, bp, w.A_log, w.dt_bias, qk, abf, LD);
}
static void gdn_rec(const LayerW& w, State& state, int l, Scratch& s, int T, int par, cudaStream_t rs) {
    if (g_pf_gdn2) return pf_gdn2(w, state.gdn[l], s, T, rs);
#line 1470
    const size_t nqk = (size_t)T * 2 * KH() * 128;
    float *qk = g_gqk[par], *abf = qk + nqk;
    if (s.v15) return v15_recurrence(l, state, s, qk, abf, T, rs); pdl_launch(k_gdn_recurrent_prep<-1>, dim3(VH(), 4, gdn_grid_segments(s, rs)), 32, 0, rs, s.xc, qk, abf, state.gdn[l], s.o, KH(), s.seg, (float*)nullptr, (const float*)nullptr, GdnLog{});
}
static const char* att_prefix = getenv("QE_ATT_DUMP");
static const int *att_base, *att_slots;
static int att_last, att_files;
static void att_dump(State& state, int l, Scratch& s, int T, int ld, cudaStream_t st, bool after) {
    if (att_files == 10*std::min(4, att_last+1)) return;
    for (int r = 0; r+1024 <= T; r += 1024) {
        int a = int(s.h_pos-att_base)+r, b = a/1024;
        if (b > att_last || (b > 2 && b != att_last)) continue;
        AttDump h{0x41545431, g_rank, l, b, 1024, NKV(), MAXLEN, ld, g_att_exact,
                  QH()*256, NKV()*512, IDX_KBLK, {}};
        for (int j = a; j < a+1024; ++j) {
            int& n = h.len[att_slots[j]];
            n = std::max(n, att_base[j]+1);
        }
        static size_t bytes;
        std::string path = std::string(att_prefix)+".r"+std::to_string(g_rank)+".l"+std::to_string(l)+".b"+std::to_string(b);
        std::ofstream f;
        f.exceptions(std::ios::failbit | std::ios::badbit);
        f.open(path, std::ios::binary | (after ? std::ios::app : std::ios::trunc));
        auto save = [&](const void* p, size_t n) {
            std::vector<char> v(n);
            CK(cudaMemcpyAsync(v.data(), p, n, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            f.write(v.data(), n);
        };
        if (after) {
            save(s.attn+r*h.qstride, 2048*h.qstride);
            ++att_files;
        } else {
            bytes += sizeof h + 1024*(8+4*h.istride+4*h.qstride+2*ld);
            for (int n : h.len) bytes += size_t(n)*h.kvstride*2;
            x12::require(bytes <= 1000000000, "QE_ATT_DUMP exceeds 1 GB per rank");
            f.write((char*)&h, sizeof h);
            save(s.pos+r, 4096);
            save(s.slot+r, 4096);
            save(s.isel+r*h.istride, 4096*h.istride);
            save(s.qbuf+r*h.qstride, 2048*h.qstride);
            save(s.gate+r*ld, 2048*ld);
            for (int j = 0; j < BMAX; ++j) if (h.len[j])
                save(state.kv[l]+size_t(j)*MAXLEN*h.kvstride, size_t(h.len[j])*h.kvstride*2);
        }
        f.close();
    }
}

// split attention of T rows (QE_ATT6 / QE_ATT_C2 / QE_ATT_SUB select kernels and sub-batches; every row's arithmetic is the same)
static void attn_split(State& state, int l, Scratch& s, int T, int LD, cudaStream_t st, bool reference = false) {
    static const int att32 = getenv("QE_PF_ATT32") ? atoi(getenv("QE_PF_ATT32")) : 1;  // default on
    if (s.v15) return v15_attention(l, state, s, T, LD, st); if (s.prompt && g_att6 && pf_attn3 && !reference) {
        auto run3 = [&](bf16* out, bool candidate) {
            if (!candidate) {
                Scratch ref = s;
                ref.attn = out;
                return attn_split(state, l, ref, T, LD, st, true);
            }
            // The smaller intermediate permits more rows in flight for PV.
            // Both launches finish using apart before the next batch on st.
            auto* buf = reinterpret_cast<Att3Piece*>(s.apart);
            const bool waves = wave_on(WAVE_ATT);  // QE_WAVES: batches of whole blocks per SM instead of 256 rows
            if (waves && g_waves_fault == 2) T -= 4;
            if (waves) ++g_wave_run.att;
            if (att_rows_fault && !waves && pf_att_rows != 256) T -= 4;
            for (int r = 0, B; r < T; r += B) {
                B = waves ? wave_batch(T-r, g_wave_gpu.sms, g_waves_pv) : std::min(T-r, pf_att_rows & ~3);
                if (waves) ++g_wave_run.batches; else if (pf_att_rows != 256) ++att_rows_batches;
                const int* pos = s.pos + r;
                const int* slot = s.slot ? s.slot + r : nullptr;
                const int* sel = s.isel + size_t(r)*IDX_KBLK;
                const size_t off = size_t(r)*QH()*256;
                const int pieces = B*NKV()*ATT_MAXP;
                if (pf_ahead) {
                    const bool check = pf_ahead == 2;
                    const int C = pf_part & 1 ? 4 : 0;
                    const bool v = pf_part & 2;
                    ahead_q += C != 0;
                    ahead_v += v;
                    auto score = [&](Att3Piece* dst, bool test) {
                        if (check) CK(cudaMemsetAsync(dst, 0xff, size_t(pieces)*sizeof(*dst), st));
                        int c = test ? C : 0;
                        dim3 grid(NKV(), (B+3)/4, att_grid(s.h_pos+r, B, c));
                        pdl_launch_(8800, att_qkernel(c, ahead_fault), grid, 128, 0, st,
                                    s.qbuf+off, state.kv[l], pos, sel, slot, MAXLEN, B, dst, g_att_exact);
                    };
                    auto value = [&](bf16* dst, bool test) {
                        pdl_launch_(8802, att_vkernel(test && v, ahead_fault), dim3(NKV(), B), 128, 0, st,
                                    buf, state.kv[l], pos, sel, slot, MAXLEN, s.gate+size_t(r)*LD+256, LD, dst);
                    };
                    if (check) {
                        if (ahead_fault) for (int j = r; j < r+B; ++j) {
                            int n = qsa_count(s.h_pos[j]+1);
                            ahead_applied |= ahead_fault == 1 ? n >= 3 : ahead_fault == 2 ? n%32 && n%32 <= 3 : n > 32;
                        }
                        // only the half under test is compared and counted; live pieces only, in 32-bit words
                        if (C) {
                            x12::pf_checked("QE_PF_ATT_AHEAD qk", st, buf, pieces, 1, nullptr, nullptr, 0, score);
                            for (int j = r; j < r+B; ++j) ahead_words += size_t(qsa_count(s.h_pos[j]+1)+31)/32*NKV()*272;
                        } else score(buf, false);
                        if (v) {
                            x12::pf_checked("QE_PF_ATT_AHEAD pv", st, out+off, B*QH(), 256, nullptr, nullptr, 0, value);
                            ahead_words += size_t(B)*QH()*128;
                        } else value(out+off, false);
                    } else {
                        score(buf, true);
                        value(out+off, true);
                    }
                    continue;
                }
                auto qk = [&](Att3Piece* dst, bool pair) {
                    // Mode 2 compares whole records. Give unused pieces and
                    // inactive weights identical, non-finite padding in both.
                    if (pf_qk16 == 2)
                        CK(cudaMemsetAsync(dst, 0xff, size_t(pieces)*sizeof(Att3Piece), st));
                    auto kernel = pair ? k_att3_qk<true> : k_att3_qk<false>;
#line 8800
                    pdl_launch(kernel, dim3(NKV(), (B+3)/4, ATT_MAXP), 128, 0, st,
                               s.qbuf + off, state.kv[l], pos, sel, slot, MAXLEN, B, dst, g_att_exact);
                };
                if (pf_qk16 == 2)
                    x12::pf_checked("QE_PF_QK16", st, buf, pieces, 1, nullptr, nullptr, 0, qk);
                else qk(buf, pf_qk16 != 0);
#line 8802
                pdl_launch(k_att3_pv, dim3(NKV(), B), 128, 0, st, buf, state.kv[l],
                           pos, sel, slot, MAXLEN, s.gate + size_t(r)*LD + 256, LD, out + off);
            }
        };
        if (wave_on(WAVE_ATT) && g_waves_check) {  // reference: today's batches
            const int rows = T;
            wave_prompt_checked("attention", st, s.attn, rows*QH(), 256, [&](bf16* out, bool candidate) {
                T = rows; g_wave_hold = !candidate; run3(out, true); g_wave_hold = false; T = rows;
            });
        } else if (pf_attn3 == 2 || att32 == 2)
        {
            const int rows = T;  // run3 may shorten T (faults)
            if (pf_att_rows != 256 && pf_attn3 == 2) att_rows_words += size_t(rows)*QH()*128;
            x12::pf_checked("QE_PF_ATTN3", st, s.attn, rows*QH(), 256, nullptr, nullptr, 0, [&](bf16* out, bool candidate) { T = rows; run3(out, candidate); T = rows; });
        }
        else run3(s.attn, true);
        return;
    }
#line 1477
    const int sub = !s.prompt && T > 64 ? 32 : (g_att_sub > 0 ? std::min(T, g_att_sub) : T);
    const int S = s.blocked ? std::min(sub, 1024) : sub;
    for (int r0 = 0; r0 < T; r0 += S) {
        const int B = std::min(S, T - r0);
        const bf16* q = s.qbuf + (size_t)r0 * QH() * 256; const int* pos = s.pos + r0;
        const int* sel = s.isel + (size_t)r0 * IDX_KBLK; const int* slot = s.slot ? s.slot + r0 : nullptr;
        if (g_att6) {
            auto run = [&](float* out, bool fast) {
                auto split = k_attn_split6<4>;
                if (fast) split = k_attn_split6<4,true>;
                pdl_launch(split, dim3(NKV(), B, ATT_MAXP), 256, 0, st, q, state.kv[l], pos, sel, slot, MAXLEN, QH(), out, g_att_exact);
            };
            if (s.prompt && att32 == 2)
                x12::pf_checked("QE_PF_ATT32", st, s.apart, B*QH(), ATT_MAXP*258, pos, nullptr, QH(), run);
            else run(s.apart, s.prompt && att32 == 1);
        }
        else pdl_launch(k_attn_split, dim3(NKV(), B, ATT_MAXP), 256, 0, st, q, state.kv[l], pos, sel, slot, MAXLEN, QH(), s.apart, g_att_exact);
        if (g_att_c2) pdl_launch(k_attn_combine2, dim3(QH(), B), 256, 0, st, s.apart, s.gate + 256 + (size_t)r0 * LD, LD, pos, s.attn + (size_t)r0 * QH() * 256);
        else pdl_launch(k_attn_combine, dim3(QH(), B), 256, 0, st, s.apart, s.gate + 256 + (size_t)r0 * LD, LD, pos, s.attn + (size_t)r0 * QH() * 256);
    }
}
#include "topk2_run.cuh"
#line 1498
static void pf_match(Scratch&, cudaStream_t, const char*, int, int, int,
                     const void*, int, const void*, int, int);

static void qsa_select(State& state, int l, Scratch& s, int T, cudaStream_t st, bool reference = false) {
    const int maxV = MAXLEN / IDX_R;
    const bool fast = s.prompt && pf_idx2 && !reference;
    const bool check = fast && pf_idx2 == 2;
    const int step = (s.blocked || fast) ? 1024 : T;
    for (int r = 0; r < T; r += step) {
        const int n = std::min(step, T - r);
        // Packed positions may restart at any segment boundary. Decode graphs
        // never consult host positions. maxV remains the cache and score stride.
        const int np = fast ? 1 + *std::max_element(s.h_pos+r, s.h_pos+r+n) : 0;
        const bf16* q = s.iqr + size_t(r)*IDX_HQ*IDX_D;
        const int* pos = s.pos + r;
        const int* slot = s.slot ? s.slot + r : nullptr;
        int* sel = s.isel + size_t(r)*IDX_KBLK;
        const int ds = maxV * sizeof(float), di = IDX_KBLK * sizeof(int);
        auto run = [&](float* scores, int* ids, bool candidate) {
            if (check) {  // identical padding for dense rows and invisible groups
                CK(cudaMemsetAsync(scores, 0xff, size_t(n)*ds, st));
                CK(cudaMemsetAsync(ids, 0xff, size_t(n)*di, st));
            }
            if (candidate) {
                // Both original kernels return for these rows. Attention uses
                // qsa_row(nullptr, np, j) == j, including the incomplete tail.
                if (np <= IDX_DENSE_MAX) return; if (s.v15 && g_v15_index) return v15_index(q, state.kc[l], pos, s.h_pos + r, s.h_slot + r, scores, ids, maxV, n, st);
                const int vmax = np / IDX_R;
                dim3 grid((vmax+7)/8, (n+IDX2_ROWS-1)/IDX2_ROWS);
#line 8810
                pdl_launch(k_idx_score2, grid, dim3(8, IDX2_ROWS), 0, st,
                           q, state.kc[l], pos, scores, maxV, slot, n);
            } else {
#line 1506
                pdl_launch(k_idx_score, dim3(IDX_SCORE_BLOCKS, n), 256, 0, st,
                           q, state.kc[l], pos, scores, maxV, slot);
            }
            if (candidate && topk2::takes(n, maxV)) topk2::choose(scores, pos, ids, maxV, n, l, st); else pdl_launch(k_idx_topk, n, 1024, 0, st, scores, pos, ids, maxV);
        };
        if (!check) {
            run(s.isc, sel, fast);
            continue;
        }
        float* ref;
        int* ids;
        CK(cudaMallocAsync((void**)&ref, size_t(n)*ds, st));
        CK(cudaMallocAsync((void**)&ids, size_t(n)*di, st));
        run(ref, ids, false);
        run(s.isc, sel, true);
        pf_match(s, st, "QE_PF_IDX2 scores", l, s.pf_block, n, s.isc, ds, ref, ds, ds);
        pf_match(s, st, "QE_PF_IDX2 indices", l, s.pf_block, n, sel, di, ids, di, di);
        CK(cudaFreeAsync(ids, st));
        CK(cudaFreeAsync(ref, st));
    }
}
#line 1513

static void qsa_attn(State& state, int l, Scratch& s, int T, cudaStream_t st, bool pipe = true) {
    const int LD = QH()*512 + NKV()*512 + IDX_ROWS;
    const bool fused = !pipe && g_att_fused && s.prompt && !s.v15 && x12::plan_rows(T) > 8;
    if (s.prompt && (pf_ahead || ahead_fault || att_base))
        x12::require(g_att6 && pf_attn3 == 1 && pf_qk16 == 1 && !fused && (pipe || g_split_attn)
                     && (!ahead_fault || (pf_ahead == 2 && (pf_part & (ahead_fault == 3 ? 2 : 1)))),
                     "attention experiment needs split ATTN3/QK16 and faults need mode 2 with matching part");
#line 1517
    auto run = [&](Scratch& b) {
        if (fused) {
            static bool attr = [] { CK(cudaFuncSetAttribute(k_attn_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ATT_FUSED_SMEM)); return true; }(); (void)attr;
            pdl_launch(k_attn_fused, dim3(NKV(), T), 256, ATT_FUSED_SMEM, st, b.qbuf, state.kv[l], b.pos, b.isel, b.slot, MAXLEN, QH(), b.gate + 256, LD, b.attn, g_att_exact);
        } else if (pipe || g_split_attn || s.v15) {
            if (att_base && &b == &s) att_dump(state, l, b, T, LD, st, false);
            attn_split(state, l, b, T, LD, st);
            if (att_base && &b == &s) att_dump(state, l, b, T, LD, st, true);
#line 1523
        } else
            pdl_launch(k_attn_decode, dim3(QH(), T), 256, 0, st, b.qbuf, b.gate + 256, LD, state.kv[l], b.pos, b.attn, b.isel, b.slot, MAXLEN);
    };
    if (!s.blocked || pf_apart != 2) return run(s);

    // Independent full call on the same stream. Never store KV or advance state twice.
    Scratch ref = s;
    ref.blocked = false;
    const int bytes = QH()*256*sizeof(bf16);
    CK(cudaMallocAsync((void**)&ref.isc, size_t(T)*(MAXLEN/IDX_R)*sizeof(float), st));
    CK(cudaMallocAsync((void**)&ref.isel, size_t(T)*IDX_KBLK*sizeof(int), st));
    CK(cudaMallocAsync((void**)&ref.apart, size_t(T)*QH()*ATT_MAXP*258*sizeof(float), st));
    CK(cudaMallocAsync((void**)&ref.attn, size_t(T)*bytes, st));
    qsa_select(state, l, ref, T, st, true);
    run(ref);
    run(s);
    pf_match(s, st, "QE_PF_APART_BLK", l, s.pf_block, T,
             s.attn, bytes, ref.attn, bytes, bytes);
    CK(cudaFreeAsync(ref.attn, st));
    CK(cudaFreeAsync(ref.apart, st));
    CK(cudaFreeAsync(ref.isel, st));
    CK(cudaFreeAsync(ref.isc, st));
    static bool reported = false;
    if (!reported) fprintf(stderr, "QE_PF_APART_BLK rank %d first check passed T=%d\n", g_rank, T);
    reported = true;
}
static void qsa_back(const LayerW& w, Scratch& s, int T, cudaStream_t st) {
    gemv(w.o, s.attn, QH() * 256, s.af, H, H, QH() * 256, T, st);
    allreduce(s.af, (size_t)T * H, st);
}
static void gdn_back(const LayerW& w, Scratch& s, int T, cudaStream_t st) {
    const int C = GCH(), NV = VH() * 128, LD = C + NV + 2 * VH();
    const bf16 *zp = s.qkv + C;
    if (!g_pf_gdn2) pdl_launch(k_gdn_norm_gate, dim3(VH(), T), 128, 0, st, s.o, zp, w.gnorm, s.y, EPS, LD);
    KTP("gdn_out");
    gemv(w.out, g_pf_gdn2 ? s.o : s.y, NV, s.af, H, H, NV, T, st);
    allreduce(s.af, (size_t)T * H, st);
}

// QE_MTP_CACHE_ONLY (default 1): for an intermediate prompt chunk the MTP layer keeps only its caches (K, V, raw and
// compressed index keys); the queries, index scores, attention, output projection, exchange and combine of those rows
// were computed and dropped. Same cache contents (same kernels), nothing else is read later.
static int g_mtp_cache_only = !getenv("QE_MTP_CACHE_ONLY") || atoi(getenv("QE_MTP_CACHE_ONLY")) != 0;
// split_mtp is decode-only. Pass 1 writes all cache rows and the indexer
// projection. Pass 2 takes compact inputs with the indexer already present.
static void qsa_layer(const LayerW& w, State& state, int l, Scratch& s, int T, cudaStream_t st,
                      bool cache_only = false, bool front_only = false, bool split_mtp = false) {
    const int NQ = QH() * 512, NKVD = NKV() * 256, LD = NQ + 2 * NKVD + IDX_ROWS;  // per token: [q0 g0 q1 g1 ...] | v | k | indexer
    pmark(nullptr, st);
    KTP("qsa_in");
    if (!s.pf_projected) {
        PW mat = w.qvk;
        const int first = split_mtp && cache_only ? NQ : 0;
        if (split_mtp) {
            mat.sm += size_t(first)*H;
            mat.nb += size_t(first)*H/2;
            mat.rp += first;  // absolute offsets into the original es
            mat.rows = cache_only ? LD-NQ : NQ;
        }
        if (!retile::project(mat,s.u,s.gate,T,st)) gemv_pad(mat, s.u, H, s.gate + first, LD, mat.rows, H, T, pad_cap(s), st);
    }
    pmark("qsa_in", st); KTP("qsa_index");
    // q: norm + rope -> qbuf [T][QH][256]
    if (!cache_only) pdl_launch((k_norm_rope<256>), dim3(QH(), T), 128, 0, st, s.gate, LD, 512, s.qbuf, QH() * 256, 256, w.qn, s.rope, s.pos, EPS, false, (const int*)nullptr, 0);
    // k: norm + rope -> cache K slots at the tokens' positions; v -> cache V slots
    if (!split_mtp || cache_only) {
        pdl_launch((k_norm_rope<256>), dim3(NKV(), T), 128, 0, st, s.gate + NQ + NKVD, LD, 256, state.kv[l], NKV() * 512, 512, w.kn, s.rope, s.pos, EPS, true, s.slot, MAXLEN);
        pdl_launch(k_store_v, T, 256, 0, st, s.gate + NQ, LD, state.kv[l], s.pos, NKV(), s.slot, MAXLEN);
    }
    // indexer (spec qsa section 4): caches every step, block selection past the dense limit
    const bf16* iq = s.gate + NQ + 2 * NKVD;
    if (!cache_only) pdl_launch((k_norm_rope<IDX_D>), dim3(IDX_HQ, T), 128, 0, st, iq, LD, IDX_D, s.iqr, IDX_HQ * IDX_D, IDX_D, w.iqn, s.rope, s.pos, EPS, false, (const int*)nullptr, 0);
    if (!split_mtp || cache_only) {
        pdl_launch(k_idx_store, T, IDX_D, 0, st, iq, LD, state.kraw[l], s.pos, s.slot, MAXLEN);
        pdl_launch(k_idx_compress, T, IDX_D, 0, st, state.kraw[l], state.kc[l], s.pos, w.ikn, s.rope, EPS, s.slot, MAXLEN);
    }
    if (cache_only) { pmark("qsa_index", st); return; }
    qsa_select(state, l, s, T, st);
    pmark("qsa_index", st); KTP("qsa_attn");
    if (front_only) return;  // QE_GDN_PIPE: qsa_attn() and qsa_back() follow
    qsa_attn(state, l, s, T, st, false);
    pmark("qsa_attn", st); KTP("qsa_out");
    if (!retile::project(w.o,s.attn,s.af,T,st)) gemv_pad(w.o, s.attn, QH() * 256, s.af, H, H, QH() * 256, T, pad_cap(s), st);
    pmark("qsa_out", st);
    allreduce(s.af, (size_t)T * H, st);
    pmark("allreduce", st);
    // rounded to bf16 inside k_hc_combine_f
}

#include "whole.cuh"
#include "fuse1.cuh"
#include "simt_moe.cuh"
#include "router_split.cuh"
#line 1615
// TP2 whole experts only. Share one launch between the independent activation
// and packing grids. The following shared down projection writes ex[0:T*H],
// leaving the packed suffix and its four padding words intact.
__global__ void k_shared_pack8(const bf16* z, bf16* act, const float* y,
                               bf16* out, const int* groups, int T) {
    pdl_enter();
    static_assert(H == 2048);
    int row = blockIdx.x;
    int j = threadIdx.x;
    if (row < T) {
        const bf16* x = z + row * 513 + j;
        act[row * 256 + j] = f2b(siluf_(b2f(x[0])) * b2f(x[256]));
    } else {
        int i = (row - T) * 256 + j;
        out[i] = groups[WG_T + i/H] >= 0 ? f2b(y[i]) : f2b(0.f);
        if (i < 8) out[T*8*H + i] = f2b(0.f);
    }
}
static const bool g_moe_whole = !getenv("QE_MOE_WHOLE") || atoi(getenv("QE_MOE_WHOLE")) == 1;  // default on (needs the RDMA exchange)
// A lower explicit QE_WHOLE_MAX still wins. Only compact decode can exceed 64.
static const int g_whole_limit = std::min(DMAX, g_rx_compact ? g_wide_rows : WG_BASE);
static const int g_whole_max = std::max(5, std::min(g_whole_limit,
    getenv("QE_WHOLE_MAX") ? atoi(getenv("QE_WHOLE_MAX")) : g_whole_limit));
// QE_WHOLE_GAP=LO-HI: steps of LO..HI rows keep the per-token placement even under QE_WHOLE_MAX (both paths give
// the same bits; the whole-expert packet of 5*T*H floats and its passes of 8 pairs lose at 9..16 rows, measured 16/12).
// Since 17/12 (service, 16 sampled sequences: whole placement with unfused kernels 68.9 ms per 16-row step against 72.6 for the
// per-token placement and 80.0 for whole with fused kernels): no gap by default; QE_WHOLE_GAP=9-16 restores it.
static int g_whole_gap_lo = 0, g_whole_gap_hi = 0;  // QE_WHOLE_GAP=0-0: no gap
// QE_FUSE_GAP=LO-HI (default 9-16): whole-expert steps of LO..HI rows use the unfused routed kernels (k_gemv8, as
// QE_FUSE_MOE=0; same bits), steps outside keep QE_FUSE_MOE. QE_FUSE_GAP=0-0: QE_FUSE_MOE everywhere.
static int g_fuse_gap_lo = 9, g_fuse_gap_hi = 16;
static bool g_fuse_gap_init = [] { if (const char* e = getenv("QE_FUSE_GAP")) sscanf(e, "%d-%d", &g_fuse_gap_lo, &g_fuse_gap_hi); return true; }();
static int g_moe_grid = getenv("QE_MOE_GRID") ? atoi(getenv("QE_MOE_GRID")) : 16;  // routed groups per launch above 16 rows (0: min(4T, 128)); 16 measured 16/12 (8-24 equal)
static bool g_whole_gap_init = [] { if (const char* e = getenv("QE_WHOLE_GAP")) sscanf(e, "%d-%d", &g_whole_gap_lo, &g_whole_gap_hi); return true; }();
// QE_PROMPT_XOWN: ids of the pairs this rank computes, exchange of the bf16 outputs of the peer's slot half, partial sums
static int* g_xo_ids = nullptr; static bf16 *g_xo_send = nullptr, *g_xo_recv = nullptr;
static long g_xo_checked = 0; static unsigned long long* g_xo_bad = nullptr;
static bf16 *g_xo_z = nullptr, *g_xo_act = nullptr; static float *g_xo_y = nullptr, *g_xo_part = nullptr;
// compact exchange: only the pairs the peer needs (counts read back early, after the routing; the routed GEMMs are
// queued before the host waits for them)
static int *g_xo_sidx = nullptr, *g_xo_ridx = nullptr, *g_xo_cnt_d = nullptr, *g_xo_cnt_h = nullptr; static cudaEvent_t g_xo_ev;
static int g_xo_cap = 0;  // rows the exchange buffers hold (prompt chunks up to QE_PREFILL_CHUNK)
#include "xown.cuh"
static void xown_reserve(int T, cudaStream_t st) {
    if (!g_xo_cnt_d) { CK(cudaMalloc(&g_xo_cnt_d, 8)); CK(cudaMallocHost(&g_xo_cnt_h, 8)); CK(cudaEventCreateWithFlags(&g_xo_ev, cudaEventDisableTiming)); }
    if (T > g_xo_cap) {
        if (!xb::mode) CK(cudaStreamSynchronize(st));  // balance reserves at startup or idle
        if (g_xo_ids) { CK(cudaFree(g_xo_ids)); CK(cudaFree(g_xo_send)); CK(cudaFree(g_xo_recv)); CK(cudaFree(g_xo_sidx)); CK(cudaFree(g_xo_ridx)); }
        g_xo_cap = std::max(T, 1024);
        CK(cudaMalloc(&g_xo_ids, (size_t)g_xo_cap * 8 * 4)); CK(cudaMalloc(&g_xo_send, (size_t)g_xo_cap * 4 * H * 2)); CK(cudaMalloc(&g_xo_recv, (size_t)g_xo_cap * 4 * H * 2));
        CK(cudaMalloc(&g_xo_sidx, (size_t)g_xo_cap * 4 * 4)); CK(cudaMalloc(&g_xo_ridx, (size_t)g_xo_cap * 4 * 4));
    }
}

static void xown_ready(cudaStream_t st) {
    if (!xb::mode || xb::d) return;
    xb::ready();
    // One extra row holds the trailer even after a hot switch from parity.
    xown_reserve(xb::cap+1, st);
    x12_workspace(st).ensure(xb::cap, st);
}

static void xown_ids(const int* eids, int T, cudaStream_t st, bool use) {
    if (!xb::mode) xown_reserve(T, st);
    else x12::require(xb::d && T <= xb::cap && T < g_xo_cap, "XOWN capacity");
    if (!use) {
#line 1666
        pdl_launch(k_own_ids, (T * 8 + 255) / 256, 256, 0, st, eids, g_xo_ids, T * 8, g_rank);
    } else {
        bool on = T >= xb::minimum;
        ++(on ? xb::balanced : xb::parity);
        int* hist = x12_workspace(st).prepare(eids, g_xo_ids, T, st);
        int tiles = (T*8+255)/256;
        xb::plan<<<1,256,0,st>>>(hist, tiles, xb::d, on, on && !g_rank ? xb::fault : 0, g_rank, eids, T);
        xb::mask<<<tiles,256,0,st>>>(eids, g_xo_ids, xb::labels, T*8, xb::d, g_rank);
        CK(cudaGetLastError());
        eids = xb::labels;
    }
    int* cnt = xb::mode ? xb::d->status.cnt : g_xo_cnt_d;
#line 1667
    pdl_launch(k_own_cidx, 1, 1024, 0, st, eids, T * 4, g_rank, g_xo_sidx, g_xo_ridx, cnt);
    if (xb::mode) CK(cudaMemcpyAsync(xb::h, &xb::d->status, 4*sizeof(int), cudaMemcpyDeviceToHost, st));
    else CK(cudaMemcpyAsync(g_xo_cnt_h, g_xo_cnt_d, 8, cudaMemcpyDeviceToHost, st));
#line 1669
    CK(cudaEventRecord(g_xo_ev, st));
}
static int g_pf_actfuse = tile_mode("QE_PF_ACTFUSE");
static int g_pf_rfuse = [] {
    const char* v = getenv("QE_PF_RFUSE");
    return !v || !strcmp(v, "1") ? 1 : !strcmp(v, "2") ? 2 : 0;  // default on
}();

// XOWN only. Keep the up GEMM's expert ranges and list order. Rename each
// owned pair once, for both the down input and output. Rows [0,4T) are
// local slots (holes allowed), followed by the dense NCCL send packet.
static __global__ void k_rf_act(const bf16* z, bf16* act, int* list,
        const int* start, const int* sidx, int T, int rank) {
    pdl_enter();
    const int b = blockIdx.x;
    if (b >= start[x12::experts]) return;
    const int p = list[b], j = (p / 8) * 4 + p % 4;
    const int q = (p / 4) % 2 == rank ? j : 4*T + sidx[j];
    __syncthreads();  // every warp has read list[b] before it changes
    if (!threadIdx.x) list[b] = q;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        float g = b2f(z[p*1024+i]), v = b2f(z[p*1024+512+i]);
        act[q*512+i] = f2b(siluf_(g) * v);
    }
}

// After scatter, rank can hold all 8T original indices. No panel mutates
// another panel's input, even when full and residual launches are separate.
static __global__ void k_act_map(int* list, int* original, const int* start,
        const int* sidx, int T, int rank, const int* ref) {
    pdl_enter();
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= start[x12::experts]) return;
    const int p = list[b], j = (p/8)*4 + p%4;
    const int q = (p/4)%2 == rank ? j : 4*T + sidx[j];
    if (ref && q != ref[b]) asm volatile("trap;");
    original[b] = p;
    list[b] = q;
}

static void routed_act(const PW& W, Scratch& s, int T, bool xown, int kl, int koff, cudaStream_t st) {
    auto& ws = x12_workspace(st);
    ws.ensure(T, st);
    const int* ids = xown ? g_xo_ids : s.eids;
    const bool rf = xown && g_pf_rfuse;
    // The RFUSE checker also needs the unfused zs. Keep FOLD's up check.
    const bool compare = g_pf_actfuse == 2 || (rf && g_pf_rfuse == 2) || x12::g_pf_fold == 2;
    auto run = [&](bf16* out, bool fused) {
        if (!fused) {
            x12_moe_up(W, s.u, ids, s.zs, T, 1024, kl, koff, st, ws);
            if (rf) {
                pdl_launch(k_rf_act, 8*T, 256, 0, st, s.zs, out, ws.list, ws.start, g_xo_sidx, T, g_rank);
                CK(cudaMemcpyAsync(s.mgrp, ws.list, size_t(8)*T*sizeof(int), cudaMemcpyDeviceToDevice, st));
            } else pdl_launch(k_silu_mul, T*kl, 256, 0, st, s.zs, out, 512, 0);
            return;
        }
        ws.group(ids, T, kl, koff, st);
        if (rf) {
            k_act_map<<<(8*T+255)/256,256,0,st>>>(ws.list, ws.tail_offsets(), ws.start,
                g_xo_sidx, T, g_rank, compare ? s.mgrp : nullptr);
            CK(cudaGetLastError());
        }
        x12::act_up(W, s.u, out, kl, st, ws, rf ? ws.tail_offsets() : ws.list);
    };
    if (compare)
        x12::pf_checked("QE_PF_ACTFUSE", st, s.act, T*kl, 512, ws.list, ws.start, 0, run);
    else run(s.act, true);
}

static __global__ void k_rf_partial(const bf16* y, const float* w, float* ex,
        const bf16* recv, const int* ridx, int rank, int ld) {
    pdl_enter();
    const int t = blockIdx.x;
    for (int n = threadIdx.x; n < H; n += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < 4; ++k) {
            const int j = t*4+k, r = ridx[j];
            const float v = r < 0 ? b2f(y[j*H+n]) : b2f(recv[r*H+n]);
            acc += w[t*8+4*rank+k] * v;
        }
        ex[t*ld+n] = acc;
    }
}

// Check by original slot, independently of the rewritten list.
static __global__ void k_rf_compare(const int* ids, const int* sidx, int rank, int T,
        const bf16* act, const bf16* a0, const bf16* y, const float* y0,
        const bf16* packet, unsigned long long* bad) {
    pdl_enter();
    const int p = blockIdx.x;
    if ((ids[p] & 1) != rank) return;
    const bool local = (p % 8) / 4 == rank;
    const int j = (p / 8) * 4 + p % 4, r = local ? j : sidx[j];
    const int q = local ? r : 4*T+r;
    for (int i = threadIdx.x; i < 512; i += blockDim.x)
        if (__bfloat16_as_ushort(act[q*512+i]) != __bfloat16_as_ushort(a0[p*512+i]))
            atomicAdd(bad, 1ull);
    for (int n = threadIdx.x; n < H; n += blockDim.x) {
        const bf16 ref = local ? f2b(y0[p*H+n]) : packet[r*H+n];
        if (__bfloat16_as_ushort(y[q*H+n]) != __bfloat16_as_ushort(ref))
            atomicAdd(bad + (local ? 1 : 2), 1ull);
    }
}

// After the send/recv dependency. Both ranks check every transmitted word,
// so the original partial can reuse the same receive without a second exchange.
static void rf_check(const LayerW& w, Scratch& s, int T, float* ex, cudaStream_t st, int ld) {
    const size_t m = size_t(T)*H;
    // Candidate occupies 4m floats. Shadow act and partial each take m more.
    bf16* a0 = (bf16*)(s.ybuf + 4*m);
    float* part = s.ybuf + 5*m;
    auto bad = (unsigned long long*)(s.ybuf + 6*m);
    float* y0;
    CK(cudaMallocAsync((void**)&y0, 8*m*sizeof(float), st));
    CK(cudaMemsetAsync(bad, 0, 4*sizeof(*bad), st));
    pdl_launch(k_silu_mul, T*8, 256, 0, st, s.zs, a0, 512, 0);
    x12_moe_down(w.down, a0, g_xo_ids, y0, T, 512, 8, 0, st);
    pdl_launch(k_own_pack_c, 4*T, 256, 0, st, y0, g_xo_sidx, g_xo_send, g_rank);
    pdl_launch(k_rf_compare, 8*T, 256, 0, st, xb::roles(s.eids), g_xo_sidx, g_rank, T,
               s.act, a0, (const bf16*)s.ybuf, y0, g_xo_send, bad);
    pdl_launch(k_moe_partial_own_c, T, 256, 0, st, y0, s.wts, part, H,
               g_xo_recv, g_xo_ridx, xb::roles(s.eids), g_rank);
    pdl_launch(k_cmp_rows, T, 256, 0, st, ex, ld, part, H, H, bad+3);
    unsigned long long h[4];
    CK(cudaMemcpyAsync(h, bad, sizeof(h), cudaMemcpyDeviceToHost, st));
    CK(cudaFreeAsync(y0, st));
    CK(cudaStreamSynchronize(st));
    if (h[0] || h[1] || h[2] || h[3]) {
        fprintf(stderr, "QE_PF_RFUSE rank %d T=%d mismatches act=%llu local=%llu send=%llu partial=%llu\n",
                g_rank, T, h[0], h[1], h[2], h[3]);
        fflush(stderr);
        abort();
    }
    static bool reported = false;
    if (!reported) fprintf(stderr, "QE_PF_RFUSE rank %d first check passed T=%d\n", g_rank, T);
    reported = true;
}

// QE_XOWN_OVERLAP=1 (prompt chunks with QE_PROMPT_OVERLAP's second stream): the compact exchange runs on that
// stream (second communicator) while the shared expert computes; the routed partial sums wait for it. The two
// halves of the exchange buffer are disjoint, so the order of the two does not matter for the bits.
static int g_xo_ovl = getenv("QE_XOWN_OVERLAP") ? atoi(getenv("QE_XOWN_OVERLAP")) : 1;
static cudaEvent_t g_xo_go = nullptr, g_xo_rx = nullptr;
namespace sf {
static const char* refused(int m, int rf, int balance) {
    if (fault && m != 2) return "QE_PF_SUM_FIRST_FAULT needs mode 2";
    if (!m) return nullptr;
    if (balance == 2) return "incompatible with QE_XOWN_BALANCE=2";
    if (rf != 1 || pf_own != 1 || g_prompt_xown != 1 || g_prompt_own)
        return "needs QE_PF_RFUSE=1 QE_PF_SHARED_OWN=1 QE_PROMPT_XOWN=1 QE_PROMPT_OWN=0";
    return nullptr;
}

// Reference in ybuf[10m,11m), then word count, differences, sampled and live RX flags.
static U* status(Scratch& s, int T) {
    return reinterpret_cast<U*>(s.ybuf + size_t(11)*T*H);
}

static void head(Scratch& s, int T, float* ex, cudaStream_t st) {
    if (mode == 2) {
        U* d = status(s, T);
        CK(cudaMemcpyAsync(d+2, d+3, sizeof(U), cudaMemcpyDeviceToDevice, st));
    }
    k_rf_partial<<<1024,256,0,st>>>((bf16*)s.ybuf, s.wts, ex, g_xo_recv, g_xo_ridx, g_rank, H);
    CK(cudaGetLastError());
}

static void compare(U* d, float* ex, float* ref, int n, cudaStream_t st) {
    auto* a = reinterpret_cast<unsigned*>(ex);
    auto* b = reinterpret_cast<unsigned*>(ref);
    if (fault == 1 && n == 1024)
        x12::block_words<unsigned><<<1,256,0,st>>>(a,H,b,1,nullptr,nullptr,nullptr);
    x12::block_words<unsigned><<<n,256,0,st>>>(a,H,b,H,nullptr,nullptr,d);
    CK(cudaGetLastError());
}

static void replay(Scratch& s, int T, cudaStream_t st) {
    constexpr size_t n = size_t(512)*H;
    float* ref = s.ybuf + size_t(10)*T*H;
    float* recv = s.ybuf + size_t(12)*T*H;
    float* peer = pf_peer[1][0];
    peer_add(ref, recv, 2*n, true, g_comm, st, peer != nullptr);
    U* d = status(s, T);
    compare(d, peer ? peer : s.ex + g_rank*n, peer ? recv : ref + g_rank*n, 512, st);
    NC(ncclAllReduce(d+1, d+1, 2, ncclUint64, ncclMax, g_comm, st));
    U h[3];
    CK(cudaMemcpyAsync(h, d, sizeof h, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    if (h[2]) fail("sum before compact receive", 0);
    if (h[1]) fail("wrong word", 0);
    if (h[0] != U(T)*H+n) fail(h[0] ? "incomplete comparison" : "nothing compared", 0);
    words += h[0];
}

static void split(Scratch& s, int T, float* ex, cudaStream_t st, int ld) {
    constexpr int t = 1024;
    float* ref = ex + size_t(2)*T*H;
    if (mode == 2) {
        k_rf_partial<<<T,256,0,st>>>((bf16*)s.ybuf, s.wts, ref, g_xo_recv, g_xo_ridx, g_rank, H);
        CK(cudaGetLastError());
        CK(cudaMemsetAsync(status(s,T), 0, 2*sizeof(U), st));
    }
    auto sum = [&](float* p) {
        if (fault != 2) head(s, T, p, st);
        if (mode == 2) compare(status(s,T), p, ref, t, st);
    };
    if (fault == 6) {
        // Post stale rows and keep the late head clear of the exchange.
        CK(cudaMemcpyAsync(ex, ref, size_t(t)*H*sizeof(float), cudaMemcpyDeviceToDevice, st));
        for (int r : {0, 512}) CK(cudaMemsetAsync(ex + r*H, 0xff, sizeof(float), st));
    } else sum(ex);
    rx_async(1, 0, ex, size_t(t)*H, st, ex + size_t(T)*H);
    ++exchanges;
    if (fault == 6) sum(s.ybuf + size_t(12)*T*H);
    const int* ridx = g_xo_ridx + (fault == 3 ? 0 : 4*t);
    k_rf_partial<<<T-t,256,0,st>>>((bf16*)s.ybuf + 4*t*H, s.wts + 8*t, ex + t*ld,
                                  g_xo_recv, ridx, g_rank, ld);
    CK(cudaGetLastError());
    if (mode == 2) compare(status(s,T), ex + t*H, ref + t*H, T-t, st);
    ++layers;
}
}
static void xown_send(Scratch& s, int T, cudaStream_t st, bool ovl, bool replay = false) {
    // At ns=4T the RFUSE suffix starts at ybuf + 4*T*H floats.
    // make_scratch allocates >13*T*H floats. rf_check reuses it only after RX.
    bf16* send = g_pf_rfuse ? (bf16*)s.ybuf + size_t(4)*T*H : g_xo_send;
#line 1814
    if (!g_pf_rfuse)
        pdl_launch(k_own_pack_c, 4 * T, 256, 0, st, (const float*)s.ybuf, (const int*)g_xo_sidx, g_xo_send, g_rank);
    CK(cudaEventSynchronize(g_xo_ev));
    if (xb::mode) xb::inspect();
    const int* cnt = xb::mode ? xb::h->cnt : g_xo_cnt_h;
    size_t ns = size_t(cnt[0]), nr = size_t(cnt[1]);
    if (xb::mode && (ns > size_t(4)*T || nr > size_t(4)*T)) xb::fail("pair count exceeds capacity");
    const bool tagged = xb::mode && !replay;
    const size_t extra = tagged ? sizeof(xb::U)/sizeof(bf16) : 0;
    const size_t tx = ns*H + extra, rx = nr*H + extra;
    if (g_pf_u_pipe == 2)
        fprintf(stderr, "rank %d XOWN T=%d send=%zu recv=%zu bytes\n", g_rank, T, tx*2, rx*2);
#line 1452
    cudaStream_t cs = st; ncclComm_t cm = g_comm;
    if (ovl) {
        if (!g_xo_go) { CK(cudaEventCreateWithFlags(&g_xo_go, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&g_xo_rx, cudaEventDisableTiming)); }
        CK(cudaEventRecord(g_xo_go, st)); CK(cudaStreamWaitEvent(g_cs, g_xo_go, 0)); cs = g_cs; cm = g_comm2;
    }
    auto* pending = sf::next == 0 && sf::mode == 2 ? sf::status(s,T)+3 : nullptr;
    if (pending) CK(cudaMemsetAsync(pending, 1, sizeof(*pending), cs));
    if (pending && sf::fault == 2) {
        // Read a stale packet before posting the receive, without a race.
        CK(cudaMemsetAsync(g_xo_recv, 0xff, nr*H*sizeof(bf16), cs));
        sf::head(s, T, s.ybuf + size_t(8)*T*H, cs);
    }
    auto* tail = reinterpret_cast<xb::U*>(g_xo_recv+nr*H);
    if (tagged) {
        xb::seal<<<1,1,0,cs>>>(xb::d, reinterpret_cast<xb::U*>(send+ns*H), tail, xb::mark, ++xb::sent);
        CK(cudaGetLastError());
    }
    // NCCL requires matching counts. Never assume truncation or progress.
    xb::call(ncclGroupStart());
    if (tx) xb::call(ncclSend(send, tx, ncclBfloat16, 1 - g_rank, cm, cs));
    if (rx) xb::call(ncclRecv(g_xo_recv, rx, ncclBfloat16, 1 - g_rank, cm, cs));
    xb::call(ncclGroupEnd());
    if (tagged) {
        if (xb::mode == 2) CK(cudaMemsetAsync(xb::d->check, 0, sizeof(xb::d->check), cs));
        bool corrupt = xb::fault == 2 && T >= xb::minimum && nr >= 2;
        xb::verify<<<1,256,0,cs>>>(xb::d, tail, corrupt ? g_xo_ridx : nullptr, 4*T, xb::mark, xb::sent);
        CK(cudaGetLastError());
    }
    if (pending) CK(cudaMemsetAsync(pending, 0, sizeof(*pending), cs));
#line 1461
    if (ovl) CK(cudaEventRecord(g_xo_rx, g_cs));
}
static void xown_partial(const LayerW& w, Scratch& s, int T, float* ex, cudaStream_t st, int ld, bool sent = false) {
    if (!sent) xown_send(s, T, st, false);
    else CK(cudaStreamWaitEvent(st, g_xo_rx, 0));
    if (sf::next == 0) return sf::split(s, T, ex, st, ld);
#line 1466
    if (g_pf_rfuse) {
        pdl_launch(k_rf_partial, T, 256, 0, st, (const bf16*)s.ybuf, s.wts, ex,
                   g_xo_recv, g_xo_ridx, g_rank, ld);
        if (g_pf_rfuse == 2) rf_check(w, s, T, ex, st, ld);
    } else pdl_launch(k_moe_partial_own_c, T, 256, 0, st, (const float*)s.ybuf, (const float*)s.wts, ex, ld, (const bf16*)g_xo_recv, (const int*)g_xo_ridx, xb::roles(s.eids), g_rank);
    if (xb::mode == 2) xb::check(ex, T, ld, st);
#line 1471
    if (g_prompt_xown >= 2) {  // the previous split on shadow buffers: each rank its 4 slots, k_moe_partial; partial sums compared bit for bit
        static int zcap = 0;
        if (T > zcap) { CK(cudaStreamSynchronize(st)); if (zcap) { CK(cudaFree(g_xo_z)); CK(cudaFree(g_xo_act)); CK(cudaFree(g_xo_y)); CK(cudaFree(g_xo_part)); }
                        zcap = std::max(T, 1024);
                        CK(cudaMalloc(&g_xo_z, (size_t)zcap * 4 * 1024 * 2)); CK(cudaMalloc(&g_xo_act, (size_t)zcap * 4 * 512 * 2));
                        CK(cudaMalloc(&g_xo_y, (size_t)zcap * 4 * H * 4)); CK(cudaMalloc(&g_xo_part, (size_t)zcap * H * 4)); }
        if (!g_xo_bad) { CK(cudaMalloc(&g_xo_bad, 8)); CK(cudaMemset(g_xo_bad, 0, 8)); }
        const int koff = 4 * g_rank;
        x12_moe_up(w.gu, s.u, s.eids, g_xo_z, T, 1024, 4, koff, st);
        pdl_launch(k_silu_mul, T * 4, 256, 0, st, (const bf16*)g_xo_z, g_xo_act, 512, 0);
        x12_moe_down(w.down, g_xo_act, s.eids, g_xo_y, T, 512, 4, koff, st);
        pdl_launch(k_moe_partial, T, 256, 0, st, (const float*)g_xo_y, (const float*)s.wts, g_xo_part, 4, koff, H, (const int*)s.eids, -1, (const int*)nullptr);
        pdl_launch(k_cmp_rows, T, 256, 0, st, (const float*)ex, ld, (const float*)g_xo_part, H, H, g_xo_bad);
        unsigned long long bad = 0; CK(cudaMemcpyAsync(&bad, g_xo_bad, 8, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
        if (xb::mode && bad) xb::fail("slot reference mismatch");
#line 1485
        if (bad) { fprintf(stderr, "rank %d: PROMPT_XOWN CHECK FAILED: %llu partial-sum words differ (chunk of %d rows)\n", g_rank, bad, T); fflush(stderr); _exit(1); }
        if (++g_xo_checked % 400 == 0) fprintf(stderr, "rank %d: PROMPT_XOWN check ok, %ld layer chunks\n", g_rank, g_xo_checked);
    }
}
// Only check mode runs the original parity exchange. The reference
// consumes its receive before the candidate overwrites any compact buffer.
static void xown_reference(const LayerW& w, Scratch& s, int T, bool fused, cudaStream_t st) {
    xown_ids(s.eids, T, st, false);
    auto& ws = x12_workspace(st);
    if (fused) routed_act(w.gu, s, T, true, 8, 0, st);
    else {
        x12_moe_up(w.gu, s.u, g_xo_ids, s.zs, T, 1024, 8, 0, st);
        if (g_pf_rfuse)
            k_rf_act<<<8*T,256,0,st>>>(s.zs, s.act, ws.list, ws.start, g_xo_sidx, T, g_rank);
        else k_silu_mul<<<8*T,256,0,st>>>(s.zs, s.act, 512, 0);
    }
    if (g_pf_rfuse)
        x12::grouped<x12::down>(w.down, s.act, nullptr, (bf16*)s.ybuf, T, H, 8, 0, st, ws);
    else x12_moe_down(w.down, s.act, g_xo_ids, s.ybuf, T, 512, 8, 0, st);
    xown_send(s, T, st, false, true);
    if (g_pf_rfuse)
        k_rf_partial<<<T,256,0,st>>>((bf16*)s.ybuf, s.wts, xb::ref, g_xo_recv, g_xo_ridx, g_rank, H);
    else k_moe_partial_own_c<<<T,256,0,st>>>(s.ybuf, s.wts, xb::ref, H, g_xo_recv, g_xo_ridx, s.eids, g_rank);
    CK(cudaGetLastError());
}
#line 1489
static bool g_defer_ex = false;  // QE_PROMPT_OVERLAP: run_layers exchanges the MoE sums block by block
// Check arbitrary strides in bytes, including the odd 513-bf16 gate stride.
static __global__ void k_pf_diff(const unsigned char* a, int da, const unsigned char* b,
                                int db, int bytes, unsigned long long* bad) {
    const int t = blockIdx.x;
    unsigned n = 0;
    for (int j = threadIdx.x; j < bytes; j += blockDim.x)
        n += a[size_t(t)*da+j] != b[size_t(t)*db+j];
    if (n) atomicAdd(bad, (unsigned long long)n);
}
static void pf_match(Scratch& s, cudaStream_t st, const char* what, int layer, int block,
                     int rows, const void* a, int da, const void* b, int db, int bytes) {
    auto* d = (unsigned long long*)s.bad;
    unsigned long long bad = 0;
    CK(cudaMemsetAsync(d, 0, sizeof(bad), st));
    k_pf_diff<<<rows,256,0,st>>>((const unsigned char*)a, da, (const unsigned char*)b, db, bytes, d);
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(&bad, d, sizeof(bad), cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    if (bad) {
        fprintf(stderr, "rank %d %s layer=%d block=%d mismatched bytes=%llu\n",
                g_rank, what, layer, block, bad);
        _exit(1);
    }
}
struct PfPlan {
    int saved = x12::tail_plan;
    PfPlan() { x12::tail_plan = 1024; }
    ~PfPlan() { x12::tail_plan = saved; }
};
namespace retile {
static __global__ void activate(const bf16* z, bf16* act, int i, int ld) {
    pdl_enter();
    size_t r = blockIdx.x + blockIdx.y*PASS_BLOCK;
    for (int j = threadIdx.x; j < i; j += blockDim.x)
        act[r*i+j] = f2b(siluf_(b2f(z[r*ld+j])) * b2f(z[r*ld+i+j]));
}
static __global__ void add(float* y, const float* local, const float* peer) {
    pdl_enter();
    size_t r = blockIdx.x + blockIdx.y*PASS_BLOCK;
    for (size_t j = threadIdx.x; j < H; j += blockDim.x)
        y[r*H+j] = local[r*H+j] + peer[r*H+j];
}
static int grouped(const LayerW& w, Scratch& s, bf16* z, bf16* act, float* sh, cudaStream_t st) {
    if (!stripes.mode || g_world != 2 || x12::g_pf_epi == 2) return 0;
    for (const PW* m : {&w.sgu, &w.sdown, &w.peer_gu, &w.peer_down})
        if (x12::heavy_count(*m)) return 0;  // rows full of exceptions: QE_PF_HEAVY takes this layer
    const int b = pass_wide() ? g_pass->full/PASS_BLOCK : lone_blocks;
    const int n = PASS_BLOCK/g_world, i = IL(), ld = 2*i+1;
    if (b < 2 || !single(w.sgu,true) || !single(w.sdown,true) || !single(w.peer_gu,true) || !single(w.peer_down,true)) return 0;
    const size_t base = n*g_rank;
    z += base*ld;
    sh += base*H;
    // The two halves of each idle af block hold separate FP32 products.
    float *peer = s.af, *local = peer + size_t(n)*H;
    auto half = [&](const PW& up, const PW& down, float* out) {
        run(stripes,st,z,n,ld,b,[&](int j,bf16* r) {
            PassScope p(j); PfPlan logical;
            const size_t row = g_pass ? g_pass->blocks[j].row : j*PASS_BLOCK;
            x12_gemm_any(up,s.u+(row+base)*H,H,r,ld,n,st);
        },[&] {
            dim3 grid((ld+63)/64,(n+127)/128,b);
            x12::panel_gemm_c<128,64,64,32,2,4><<<grid,128,0,st>>>(up,s.u+base*H,H,n,z,ld);
        });
        run(stripes,st,act,n,i,b,[&](int j,bf16* r) {
            k_silu_mul<<<n,256,0,st>>>(z+j*PASS_BLOCK*ld,r,i,ld);
        },[&] { activate<<<dim3(n,b),256,0,st>>>(z,act,i,ld); });
        run(stripes,st,out,n,H,b,[&](int j,float* r) {
            PassScope p(j); PfPlan logical;
            x12_gemm_any(down,act+j*PASS_BLOCK*i,i,r,H,n,st);
        },[&] {
            dim3 grid((H+63)/64,(n+127)/128,b);
            x12::panel_gemm_e<128,64,64,32,3><<<grid,128,0,st>>>(down,act,i,n,out,H);
        });
    };
    half(w.peer_gu,w.peer_down,peer);
    half(w.sgu,w.sdown,local);
    run(stripes,st,sh,n,H,b,[&](int j,float* r) {
        size_t off = size_t(j)*PASS_BLOCK*H, len = size_t(n)*H;
        CK(cudaMemcpyAsync(r,local+off,len*sizeof(float),cudaMemcpyDeviceToDevice,st));
        k_add_f32<<<(len+255)/256,256,0,st>>>(r,peer+off,len);
    },[&] { add<<<dim3(n,b),256,0,st>>>(sh,local,peer); });
    return b*PASS_BLOCK;
}
}
#line 1519
static bool pf_planes() { return pf_own && g_hc_active && g_big_gemm && !x12::tail_plan; }

// Routed and shared planes are contiguous. af is dead after the attention combines.
// Peer first, local last so zsh retains this rank's gate. Keep x12 even for a 1..8 tail.
static void pf_shared(const LayerW& w, Scratch& s, int T, bf16* z, bf16* act, float* sh, cudaStream_t st) {
    auto project = [&](int t, int n, const PW& gu, const PW& down, float* out) {
        bf16* p = z + size_t(t)*513;
        x12_gemm_any(gu, s.u + size_t(t)*H, H, p, 513, n, st);
        pdl_launch(k_silu_mul, n, 256, 0, st, p, act, 256, 513);
        x12_gemm_any(down, act, 256, out, H, n, st);
    };
    int t = retile::grouped(w,s,z,act,sh,st);
    const int full = g_pass ? g_pass->full : T;
    for (; t+1024 <= full; t += 1024) {
        PassScope pass(t/1024);
#line 1532
        PfPlan plan;
        const int row = t + 512*g_rank;
        float* local = sh + size_t(row)*H;
        project(row, 512, w.peer_gu, w.peer_down, s.af);
        project(row, 512, w.sgu, w.sdown, local);
        k_add_f32<<<512*H/256,256,0,st>>>(local, s.af, size_t(512)*H);
        CK(cudaGetLastError());
    }
    if (g_pass) {
        for (int j = full/1024; j < (int)g_pass->blocks.size(); ++j) {
            PassScope pass(j);
            const PassBlock& b = g_pass->blocks[j];
            project(b.row, b.rows, w.sgu, w.sdown, sh + size_t(b.row)*H);
        }
        return;
#line 1539
    }
    if (t < T) project(t, T-t, w.sgu, w.sdown, sh + size_t(t)*H);
}

// Reference lives in ybuf[10m,12m), receive in [12m,13m), m=T*H.
// A replicated tail uses 2*(T%1024) <= T rows of receive space.
static void pf_reference(const LayerW& w, Scratch& s, int T, cudaStream_t st) {
    const size_t m = size_t(T)*H;
    float* ref = s.ex + 2*m;
    CK(cudaMemcpy2DAsync(ref, 8*H, s.ex, 4*H, 4*H, T, cudaMemcpyDeviceToDevice, st));
    gemv(w.sgu, s.u, H, s.shared, 513, 513, H, T, st);
    pdl_launch(k_silu_mul, T, 256, 0, st, s.shared, s.act, 256, 513);
    gemv(w.sdown, s.act, 256, ref+H, 2*H, H, 256, T, st);
    for (int t = 0; t < T; t += 1024) {
        const int n = std::min(T-t, 1024);
        peer_add(ref + size_t(t)*2*H, ref+2*m, size_t(n)*2*H, n == 1024, g_comm, st);
    }
}
static bool pf_route_early(int T) {
    return (pf_late || pf_comm2) && g_pf_u_pipe && g_hc_active && T >= 2048 && g_big_gemm && !x12::tail_plan;
}
#include "simt3.cuh"

__global__ void k_wide_equal(const void* got, const void* ref, int words) {
    pdl_enter();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words && static_cast<const unsigned*>(got)[i] != static_cast<const unsigned*>(ref)[i]) {
        printf("QE_WIDE_FIX %p[%d] got %08x expected %08x\n", got, i,
               static_cast<const unsigned*>(got)[i], static_cast<const unsigned*>(ref)[i]);
        asm volatile("trap;");
    }
}

#line 1490
template<int R>
static void moe_rows(const LayerW& w, Scratch& s, int T, cudaStream_t st, int layer) {
    pmark(nullptr, st);
    KTP("moe_router");
    if (!(g_defer_ex && pf_route_early(T))) gemv(w.router, s.u, H, s.rlog, 256, 256, H, T, st); KTP("moe_topk");
    // Steps of many rows (QE_PARITY_ROWS): plain parity placement, each GPU computes the experts of its
    // parity, so each expert is read by one GPU only (per-token 4/4 balancing reads moved experts twice).
    // Prompt chunks (no batch to stay invariant to) use it from QE_PROMPT_PARITY_ROWS rows.
    // Tiny packs invoke moe() separately for each segment. For larger
    // packs all segments have the same placement and projection method.
    const int P = x12::tail_plan > 16 ? x12::tail_plan : T;
    const bool grouped = s.prompt && P > g_gemv_rows;
    const bool par = g_world == 2 && !grouped && P >= (s.prompt ? g_prompt_parity_rows : g_parity_rows);
    // routed groups launched for T > 16 rows: at most min(4T, 128) local experts per rank (place_whole gives
    // g[0] = ceil(distinct / 2) <= min(8T, 256) / 2); QE_MOE_GRID=G launches G groups that loop over the rest
    auto moe_groups = [](int T) { const int m = std::min(4 * T, 128); return g_moe_grid > 0 ? std::min(g_moe_grid, m) : m; };
    const bool whole = g_moe_whole && g_rx && !s.prompt && !par && g_balance && g_world==2 && T>=2 && T<=g_whole_max &&
                       !(T >= g_whole_gap_lo && T <= g_whole_gap_hi);
    const bool fmoe = whole && g_fuse_moe && !(T >= g_fuse_gap_lo && T <= g_fuse_gap_hi);  // QE_FUSE_MOE (fuse1.cuh): top-k + placement, up projection + activation
    const bool compact = fmoe && g_rx_compact && T > 16;
    const bool simt7 = compact && g_simt_moe >= 7;
    const bool hybrid = compact && (g_simt_moe == 11 || g_simt_moe == 12);
    const bool check7 = simt7 && (g_simt_moe == 8 || g_simt_moe == 12);
    const bool simt3 = compact && !simt7 && g_simt_moe >= 3;
    const bool fold = !simt7 && !simt3 && compact && T >= 32 && g_moe_fold;
    const int mode = fold ? g_moe_fold : (g_simt_moe ? g_simt_moe : g_moe_pair);
    const bool paired = fmoe && g_rx_compact && T > 16 && mode;
    const bool check_pair = paired && (mode == 2 || mode == 4);
    const bool simt = paired && !fold && !simt3 && g_simt_moe;
    const bool base_simt = simt && (!simt7 || check7);
    const int ilv = simt && (mode == 1 || mode == 11) ? g_moe_ilv : 0; const moeplan::Entry* plan = simt && mode == 1 && !check_pair ? moe_plan_entry(T) : nullptr; const bool plan_check = plan && g_moe_plan_check;  // QE_MOE_PLAN
    // In SIMT check mode also verify the configured paired implementation.
    const bool old_pair = paired && !fold && !simt3 && (!simt || (check_pair && g_moe_pair));
#line 1511
    const bool fsh = fmoe && g_fuse_moe >= 2 && T <= 16;  // QE_FUSE_MOE=2: + the shared expert's up projection (k_pgemv<T> body, T <= 16)
    const bool fsd = fsh && g_fuse_moe >= 3 && IL() == 256;  // QE_FUSE_MOE=3: + its activation and down projection
    const bool rsplit = fmoe && router_split(T);
    if (rsplit) router_split_launch<R>(s.rlog, s.eids, s.wts, g_rank^(layer>0 ? layer%2:0), s.mgrp, T, st);
    else if (fmoe && T >= ROUTER_SPLIT_MIN) router_launched(false, T);
#line 1513
    if (fmoe) {
        if (!rsplit) pdl_launch(k_topk_place8<R>, 1, 256, 0, st, s.rlog, s.eids, s.wts, g_rank^(layer>0 ? layer%2:0), s.mgrp, T);
        if (g_fuse_check) {
            if (rsplit) pdl_launch(k_topk_place8<R>, 1, 256, 0, st, s.rlog, g_fc.ids, g_fc.wts, g_rank^(layer>0 ? layer%2:0), g_fc.g, T); else
#line 1516
            pdl_launch(k_router_topk, T, 32, 0, st, s.rlog, g_fc.ids, g_fc.wts, 0);
            if (!rsplit) k_place8<R><<<1,256,0,st>>>(g_fc.ids,g_rank^(layer>0 ? layer%2:0),g_fc.g,T);
            pdl_launch(k_fc_cmp_moe, 1, 256, 0, st, (const int*)s.mgrp, (const int*)g_fc.g, (const int*)s.eids, (const int*)g_fc.ids, (const float*)s.wts, (const float*)g_fc.wts, (const bf16*)nullptr, (const bf16*)nullptr, T, g_fc.bad, 0);
        }
    } else
    pdl_launch(k_router_topk, T, 32, 0, st, s.rlog, s.eids, s.wts, par ? 1 : 0);
    // Identical configuration required on both ranks (checked by the start-up handshake; g_rx is agreed
    // by rx_init). Wide compact steps split the exchange in sum_peer.
    static_assert(5*WG_BASE*H+4 <= RX_SLOT_FLOATS);
    if (whole && g_moe_stats) pdl_launch(k_moe_count, 1, 256, 0, st, (const int*)s.eids, T);
    KTP("moe_place"); if (whole && !fmoe) KTL();
    if (fmoe) {}
    else if (whole) k_place8<R><<<1,256,0,st>>>(s.eids,g_rank^(layer>0 ? layer%2:0),s.mgrp,T);
    else if (!par && !grouped && g_balance && g_world == 2 && T >= 2 && T <= 8) pdl_launch(k_balance_groups, 1, 128, 0, st, s.eids, s.wts, T);
    else if (!par && g_balance && g_world == 2 && !s.prompt && T > 8 && T <= g_balance_rows) pdl_launch(k_balance_groups16, 1, 256, 0, st, s.eids, s.wts, T);
    if (whole && g_moe_stats) pdl_launch(k_moe_hist, 1, 256, 0, st, (const int*)s.mgrp, T);
    const int KLn = par ? 8 : KL(), koff = par ? 0 : g_rank * KLn, I = IL();
    const bool xown = g_prompt_xown && grouped && g_world == 2 && !par && !whole && !g_prompt_own && KLn == 4;
    if (xown && xb::mode != 2) xown_ids(s.eids, T, st, xb::mode != 0);
    const int pp = !par ? -1 : (s.prompt && g_prompt_own ? 2 + g_rank : g_rank);  // prompt: experts given to GPUs by load
    KTP("moe_up"); if (whole && !simt3) KTL();
    bf16* zsh = s.zs + (size_t)T * 8 * 1024;  // per token: gate(I) | up(I) | shared-expert gate logit
    const int LDS = 2 * I + 1;
    const bool actfuse = g_pf_actfuse && grouped && x12::g_fast >= 2 &&
        T >= std::max(128, x12::g_fast_rows) && x12::g_t128 && x12::g_fast_bm == 64 &&
        x12::g_fast_kt == 128 && !x12::g_pf_res && w.gu.K == H && w.gu.rows == x12::experts*1024;
    if (xown && xb::mode == 2) {
        xown_reference(w, s, T, actfuse, st);
        xown_ids(s.eids, T, st, true);
    }
#line 1542
    if (fmoe) {
        const int nsb = fsh ? (LDS * 32 + 255) / 256 : 0;  // the blocks k_pgemv would launch for the shared rows
        if (fsh) { wrec(w.sgu.sm, (size_t)LDS * H); wrec(w.sgu.nb, (size_t)LDS * H / 2); }
        switch (T) {
#define CASE(k) case k: k_gemv8_upact<k><<<nsb+512*T,256,0,st>>>(w.gu,s.u,s.mgrp,s.act,w.sgu,zsh,LDS,nsb); break;
            CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
            CASE(9) CASE(10) CASE(11) CASE(12) CASE(13) CASE(14) CASE(15) CASE(16)
#undef CASE
            default: {
                const int blocks = 128 * moe_groups(T);
                bf16* ref = (check_pair || check7 || ilv == 2 || plan_check) ? s.zs : nullptr;
                if (check_pair) KTL();
                if (!paired || check_pair)
                    k_gemv8_upact<1,R><<<blocks,256,0,st>>>(w.gu,s.u,s.mgrp,s.act,w.sgu,zsh,LDS,0,ref);
                if (fold) {
                    if (check_pair)
                        k_moe_fold<true,true><<<blocks,128,0,st>>>(w.gu,s.u,s.mgrp,T,s.act,ref,WideDown{});
                    else
                        k_moe_fold<true,false><<<blocks,128,0,st>>>(w.gu,s.u,s.mgrp,T,s.act,nullptr,WideDown{});
                }
                if (old_pair)
                    k_gemv8_upact<1,R,true><<<blocks,256,0,st>>>(w.gu,s.u,s.mgrp,s.act,w.sgu,zsh,LDS,0,ref);
                if (base_simt) {
                    if (old_pair) KTL();
                    if (plan) launch_plan_up(*plan,T,w.gu,s.u,s.mgrp,R,s.act,ref,st); else launch11_up(blocks,T,w.gu,s.u,s.mgrp,R,s.act,ref,check_pair,nullptr,0,st,ilv);
                }
                if (hybrid) {
                    if (check7) KTL();
                    launch11_up(blocks,T,w.gu,s.u,s.mgrp,R,s.act,ref,check7,
                                reinterpret_cast<float2*>(s.ybuf),g_simt9_max,st,ilv);
                } else if (simt7) {
                    // The down buffer is idle until both up launches finish.
                    auto* u = reinterpret_cast<float2*>(s.ybuf);
                    if (check7) KTL();
                    k_simt_copy<H><<<T,H/8,0,st>>>(s.u,u,nullptr);
                    KTL();
                    k_simt_up<16><<<blocks/2,128,0,st>>>(w.gu,s.u,s.mgrp,R,s.act,ref,false,u);
                    KTL();
                    k_simt_up<8><<<blocks/2,128,0,st>>>(w.gu,s.u,s.mgrp,R,s.act,ref,false,u);
                }
#line 1558
                break;
            }
        }
        // The fused result is checked by the full per-slot tests after down.
        if (g_fuse_check && !simt3) {
            k_gemv8<true,true,R><<<512*T,256,0,st>>>(w.gu,s.u,s.mgrp,g_fc.z);
            k_act8<<<T*8,256,0,st>>>(g_fc.z,g_fc.act,s.mgrp);
            pdl_launch(k_fc_cmp_moe, 1, 256, 0, st, (const int*)s.mgrp, (const int*)s.mgrp, (const int*)nullptr, (const int*)nullptr, (const float*)nullptr, (const float*)nullptr, (const bf16*)s.act, (const bf16*)g_fc.act, T, g_fc.bad, 1);
            if (fsh) {
                gemv(w.sgu, s.u, H, g_fc.zsh, LDS, LDS, H, T, st);
                pdl_launch(k_fc_cmp_moe, 1, 256, 0, st, (const int*)nullptr, (const int*)nullptr, (const int*)nullptr, (const int*)nullptr, (const float*)nullptr, (const float*)nullptr, (const bf16*)zsh, (const bf16*)g_fc.zsh, T, g_fc.bad, 2);
            }
        }
    }
    else if (whole) k_gemv8<true,true,R><<<512*T,256,0,st>>>(w.gu,s.u,s.mgrp,s.zs);
    else if (actfuse) routed_act(w.gu, s, T, xown, xown ? 8 : KLn, xown ? 0 : koff, st);
    else if (xown) x12_moe_up(w.gu, s.u, g_xo_ids, s.zs, T, 1024, 8, 0, st);  // prompt chunk, QE_PROMPT_XOWN: the experts this rank owns, all 8 slots
    else if (grouped) x12_moe_up(w.gu, s.u, s.eids, s.zs, T, 1024, KLn, koff, st);  // prompt chunk: grouped GEMM per expert
    else if (T > 1) {  // several tokens: each expert's weights read once (bit-identical to the per-pair kernel)
        // plain launches: with PDL on these two, greedy batched output departed from solo (bisected 11/12/2026)
        KTL(); KTL();
        k_moe_group<<<1, 256, 0, st>>>(s.eids, T, KLn, koff, s.mgrp, pp, s.mgrp + MOE_G + (size_t)T * 8);
        k_moe_up_g<<<(std::min(256, T * KLn) * 1024 * 32 + 255) / 256, 256, 0, st>>>(w.gu, s.u, s.mgrp, s.zs, 1024, KLn);
    }
    else pdl_launch(k_moe_up, (T * KLn * 1024 * 32 + 255) / 256, 256, 0, st, w.gu, s.u, s.eids, s.zs, T, 1024, KLn, koff);
    pmark("moe_up", st);
    KTP("moe_act"); if (whole && !fmoe) KTL();
    if (fmoe || actfuse) {}
    else if(whole) k_act8<<<T*8,256,0,st>>>(s.zs,s.act,s.mgrp);
    else if (xown && g_pf_rfuse) {
        auto& ws = x12_workspace(st);
        pdl_launch(k_rf_act, 8*T, 256, 0, st, s.zs, s.act, ws.list, ws.start, g_xo_sidx, T, g_rank);
    }
    else pdl_launch(k_silu_mul, T * (xown ? 8 : KLn), 256, 0, st, s.zs, s.act, 512, 0);
    KTP(simt3 && !check_pair ? "moe_fused" : "moe_down"); if (whole) KTL();
    if (fsd) {
        const int nsd = (H * 32 + 255) / 256;  // the blocks k_pgemv would launch for the shared down rows
        wrec(w.sdown.sm, (size_t)H * 256); wrec(w.sdown.nb, (size_t)H * 256 / 2);
        float* exs = s.ybuf + (size_t)T * 8 * H;
        switch (T) {
#define CASE(k) case k: k_gemv8_downsh<k><<<nsd+1024*T,256,0,st>>>(w.down,s.act,s.mgrp,s.ybuf,w.sdown,zsh,exs,nsd); break;
            CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
            CASE(9) CASE(10) CASE(11) CASE(12) CASE(13) CASE(14) CASE(15) CASE(16)
#undef CASE
        }
        if (g_fuse_check) {
            k_gemv8<false,true><<<1024*T,256,0,st>>>(w.down,s.act,s.mgrp,g_fc.y);
            pdl_launch(k_fc_cmp_f, 1, 256, 0, st, (const float*)s.ybuf, (const float*)g_fc.y, (const int*)s.mgrp, T, 0, g_fc.bad);
            pdl_launch(k_silu_mul, T, 256, 0, st, (const bf16*)zsh, g_fc.ash, 256, LDS);
            gemv(w.sdown, g_fc.ash, 256, g_fc.exs, H, H, 256, T, st);
            pdl_launch(k_fc_cmp_f, 1, 256, 0, st, (const float*)exs, (const float*)g_fc.exs, (const int*)nullptr, T, T * H, g_fc.bad);
        }
    }
    else if (whole) {
        const dim3 grid(256*moe_groups(T), g_down_split);
        WideDown dst{(bf16*)(s.ybuf + (size_t)9*T*H), (g_fuse_check || check_pair || check7 || ilv == 2 || plan_check) ? s.ybuf : nullptr};
        if (!paired || check_pair) {
            if constexpr (R > WG_BASE)
                k_gemv8<false,true,R><<<grid,256,0,st>>>(w.down,s.act,s.mgrp,dst);
            else {
                k_gemv8<false,true><<<grid,256,0,st>>>(w.down,s.act,s.mgrp,s.ybuf);
                if (check_pair) {
                    KTL();
                    k_pack8c<<<8*T,256,0,st>>>(s.ybuf,dst.packet,s.mgrp,T);
                }
            }
        }
        if (fold) {
            if (check_pair) {
                KTL();
                k_moe_fold<false,true><<<grid,128,0,st>>>(w.down,s.act,s.mgrp,T,nullptr,nullptr,dst);
            } else
                k_moe_fold<false,false><<<grid,128,0,st>>>(w.down,s.act,s.mgrp,T,nullptr,nullptr,dst);
        }
        if (old_pair) {
            if (check_pair) KTL();
            k_gemv8<false,true,R,true><<<grid,256,0,st>>>(w.down,s.act,s.mgrp,dst,check_pair,rx_moec_cap(T));
        }
        if (base_simt) {
            if (check_pair) KTL();
            if (plan) launch_plan_down(*plan,T,w.down,s.act,s.mgrp,R,dst,st); else launch11_down(grid,T,w.down,s.act,s.mgrp,R,dst,check_pair,nullptr,0,st,ilv);
        }
        if (hybrid) {
            if (check7) KTL();
            launch11_down(grid,T,w.down,s.act,s.mgrp,R,dst,check7,
                          reinterpret_cast<float2*>(s.zs),g_simt9_max,st,ilv);
        } else if (simt7) {
            // Gate/up comparison is complete. 8*T*512 floats end exactly at zsh.
            auto* act = reinterpret_cast<float2*>(s.zs);
            const dim3 half_grid(grid.x/2, grid.y);
            const int pad = rx_moec_cap(T);
            if (check7) KTL();
            k_simt_copy<512><<<8*T,64,0,st>>>(s.act,act,s.mgrp);
            KTL();
            k_simt_down<16><<<half_grid,128,0,st>>>(w.down,s.act,s.mgrp,R,dst,check7,pad,act);
            KTL();
            k_simt_down<8><<<half_grid,128,0,st>>>(w.down,s.act,s.mgrp,R,dst,check7,pad,act);
        }
        if (simt3) {
            if (check_pair) { KTP("moe_fused"); KTL(); }
            k_simt3<<<128+rx_moec_cap(T)/16,512,0,st>>>(w.gu,w.down,s.u,s.mgrp,T,
                s.act,check_pair ? s.zs : nullptr,dst);
        }
#line 1628
    }
    else if (xown && g_pf_rfuse)
        x12::grouped<x12::down>(w.down, s.act, nullptr, (bf16*)s.ybuf, T, H, 8, 0, st, x12_workspace(st));
    else if (xown) x12_moe_down(w.down, s.act, g_xo_ids, s.ybuf, T, 512, 8, 0, st);
    else if (grouped) x12_moe_down(w.down, s.act, s.eids, s.ybuf, T, 512, KLn, koff, st);
    else if (T > 1) pdl_launch(k_moe_down_g, (std::min(256, T * KLn) * H * 32 + 255) / 256, 256, 0, st, w.down, s.act, s.mgrp, s.ybuf, 512);
    else pdl_launch(k_moe_down, (T * KLn * H * 32 + 255) / 256, 256, 0, st, w.down, s.act, s.eids, s.ybuf, T, 512, KLn, koff);
    // exchange buffer [t][2][H]: partial routed sum, partial shared expert
    // QE_FUSE_CHECK, whole-expert steps of any row count: the per-pair kernels of the per-token path (k_moe_up,
    // k_moe_down, one warp per pair and output, independent of the placement table and of moe_group_rows) recompute
    // every slot of every token; the local pairs' activations and down outputs must have the same bits.
    if (whole && g_fuse_check) {
        k_place8<R><<<1,256,0,st>>>(s.eids,g_rank^(layer>0 ? layer%2:0)^1,g_fc.g2,T);  // the other rank's table
        pdl_launch(k_fc_owner<R>, 1, 256, 0, st, (const int*)s.mgrp, (const int*)g_fc.g2, (const int*)s.eids, T, g_fc.bad);
        pdl_launch(k_moe_up, (T * 8 * 1024 * 32 + 255) / 256, 256, 0, st, w.gu, s.u, s.eids, g_fc.z, T, 1024, 8, 0);
        pdl_launch(k_fc_cmp_z, T * 8, 256, 0, st, (const bf16*)(fmoe ? g_fc.zw : s.zs), (const bf16*)g_fc.z, (const int*)s.mgrp, g_fc.bad);
        pdl_launch(k_silu_mul, T * 8, 256, 0, st, (const bf16*)g_fc.z, g_fc.act, 512, 0);
        pdl_launch(k_fc_cmp_act, T * 8, 256, 0, st, (const bf16*)s.act, (const bf16*)g_fc.act, (const int*)s.mgrp, g_fc.bad);
        pdl_launch(k_moe_down, (T * 8 * H * 32 + 255) / 256, 256, 0, st, w.down, (const bf16*)g_fc.act, s.eids, g_fc.y, T, 512, 8, 0);
        pdl_launch(k_fc_cmp_f, 1, 256, 0, st, (const float*)s.ybuf, (const float*)g_fc.y, (const int*)s.mgrp, T, 0, g_fc.bad);
    }
    float* ex = s.ybuf + (size_t)T * 8 * H;
    pmark("moe_down", st);
    const bool fused = whole && trim_active && I==256 && !fsd && !g_rx_compact;
    KTP("moe_pack");
    if (whole && R == WG_BASE && !fused && !paired) {
        KTL();
        if (g_rx_compact) k_pack8c<<<8*T,256,0,st>>>(s.ybuf,(bf16*)(ex+T*H),s.mgrp,T);
        else k_pack8<<<64*T,256,0,st>>>(s.ybuf,(bf16*)(ex+T*H),s.mgrp,T);
    }
    // The shared GEMVs touch the prefix only. Include the four pad words
    // at <=64 so rx_sum<1> deposits the peer rows exactly at ex + nc.
    const bool early = g_tp_early && whole && g_rx_compact && layer >= 0 &&
                       T >= 32 && (T <= 128 || g_wide_step) && !g_capture_rx && !g_no_comm &&
                       g_defer_kind < 0;
    const bool pair = early && T > 128;
    if (pair) {
        if (g_cap) { KTP("rx"); KTL(); }
        allreduce(ex, size_t(T)*H, st, EARLY_PAIR);
    } else if (early) allreduce(ex + T*H, rx_moec_n(T) - T*H - (R > WG_BASE ? 4 : 0),
                                st, EARLY_ROWS);
    const bool own = g_defer_ex && pf_planes();
    const int ld = own ? H : 2*H;
#line 1654
    const bool xovl = xown && g_xo_ovl && g_cs;
    // A short prompt can reuse the stream after an overlap pass.
    if (xovl && g_cs_prio && !g_defer_ex && layer == 0) ++cs_high_passes;
    if (sf::mode && xovl && own && T >= sf::limit() && (!g_pass || g_pass->is_full(0)))
        sf::next = 0;
#line 1655
    if (xovl) xown_send(s, T, st, true);  // the routed partial sums after the shared expert
    else if (xown) xown_partial(w, s, T, ex, st, ld);
    else if(!whole) pdl_launch(k_moe_partial, T, 256, 0, st, s.ybuf, s.wts, ex, KLn, koff, ld, s.eids, pp, s.mgrp + MOE_G + (size_t)T * 8);
    // shared expert (split along its intermediate dimension): z = [gate(I) | up(I)] per token
    bf16* ash = s.act + (size_t)T * 8 * 512;
    if (own) {
        pf_shared(w, s, T, zsh, ash, ex + size_t(T)*H, st);
    } else {
#line 1660
    KTP("moe_sh_up");
    if (!fsh && !wave_shared_up(w.sgu, s.u, H, zsh, LDS, T, pad_cap(s), st)) gemv_pad(w.sgu, s.u, H, zsh, LDS, LDS, H, T, pad_cap(s), st); KTP("moe_sh_act");
    if (fsd) {}
    else if(fused) pdl_launch(k_shared_pack8,65*T,256,0,st,zsh,ash,s.ybuf,(bf16*)(ex+T*H),s.mgrp,T);
    else pdl_launch(k_silu_mul, T, 256, 0, st, zsh, ash, I, LDS); KTP("moe_sh_down");
    if (!fsd && g_row_pad && whole && I == 256) shared_down_pad(w.sdown, ash, ex, H, H, T, pad_cap(s), st); else if (!fsd) gemv(w.sdown, ash, I, whole?ex:ex+H, whole?H:2*H, H, I, T, st);
    }
    if (xovl) xown_partial(w, s, T, ex, st, ld, true);
#line 1667
    pmark("moe_shared", st);
    if(whole) {
        const int nc = rx_moec_n(T) - (R > WG_BASE ? 4 : 0);
        if (pair) {
            // Before unpack, the first 8*T*H words are dead. The complete
            // reference (prefix and two row planes) fits in 6*T*H.
            const bool check = g_wide_step == 2;
            if (check) CK(cudaMemcpyAsync(s.ybuf, ex, size_t(nc)*4, cudaMemcpyDeviceToDevice, st));
            if (g_cap) { KTP("rx"); KTL(); KTL(); KTL(); }
            allreduce(ex, size_t(T)*H, st, AFTER_PAIR);
            if (check) {
                if (g_cap) { KTP("rx"); KTL(); KTL(); }
                allreduce(s.ybuf, size_t(T)*H, st, SPLIT_MOEC);
                const int words = 2*nc - T*H;
                pdl_launch(k_wide_equal, (words+255)/256, 256, 0, st, ex, s.ybuf, words);
            }
        } else if (early) {
            if (g_cap) { KTP("rx"); KTL(); }
            allreduce(ex, size_t(T)*H, st, AFTER_ROWS);
        } else if constexpr (R > WG_BASE) {
            // Inline graphs are capped at 64. One label per k_rx on segmented replay.
            if (g_capture_rx) abort();
            if (g_cap && !g_no_comm) { KTP("rx"); KTL(); if (T > 128) KTL(); }
            allreduce(ex, (size_t)T*H, st, SPLIT_MOEC);
        } else if (g_rx_compact) allreduce(ex,(size_t)nc,st,RX_FMT_MOEC);
        else allreduce(ex,(size_t)T*5*H+4,st,RX_FMT_MOE8);
        KTP("moe_unpack"); KTL();
        if (g_rx_compact) {
            k_unpack8c<R><<<8*T,256,0,st>>>(ex,s.wts,s.ybuf,T,s.mgrp,nc);
            if (g_fuse_check) pdl_launch(k_fc_cmp_packet_c, 64 * T, 256, 0, st, (const float*)g_fc.y, (const float*)ex, nc, (const int*)s.mgrp, T, g_fc.bad);
        } else
        k_unpack8<<<8*T,256,0,st>>>(ex,s.wts,s.ybuf,T);
        const bool cpk = !g_rx_compact;
        ex=s.ybuf;
        // QE_FUSE_CHECK: the routed sums after packing, RDMA and unpacking against the same two ordered four-term
        // sums of the local per-pair reference over all 8 slots (g_fc.y, written above)
        if (g_fuse_check && cpk) pdl_launch(k_fc_cmp_packet, 64 * T, 256, 0, st, (const float*)g_fc.y, (const bf16*)(s.ybuf + (size_t)T * 8 * H + (size_t)T * H), T, g_fc.bad);
        if (g_fuse_check) pdl_launch(k_fc_cmp_unpack, 8 * T, 256, 0, st, (const float*)g_fc.y, (const float*)s.wts, (const float*)s.ybuf, T, g_fc.bad);
        if constexpr (R > WG_BASE) {
            if (g_fuse_check) {
                // Reuse dead shadow buffers. Rebuild both halves with the grouped
                // decode kernels, including their original k_moe_partial loop.
                for (int off : {0, 4}) {
                    KTL(); KTL();
                    k_moe_group<<<1,256,0,st>>>(s.eids,T,4,off,g_fc.g);
                    k_moe_up_g<<<256*128,256,0,st>>>(w.gu,s.u,g_fc.g,g_fc.z,1024,4);
                    pdl_launch(k_silu_mul, T*4, 256, 0, st, g_fc.z, g_fc.act, 512, 0);
                    pdl_launch(k_moe_down_g, 256*256, 256, 0, st, w.down, g_fc.act, g_fc.g, g_fc.y, 512);
                    pdl_launch(k_moe_partial, T, 256, 0, st, g_fc.y, s.wts, g_fc.exs + (off/4)*T*H,
                               4, off, H, s.eids, -1, (const int*)nullptr);
                }
                pdl_launch(k_fc_grouped, 8*T, 256, 0, st, g_fc.exs, ex, T*H, g_fc.bad);
            }
        }
    } else if (!s.prompt && g_rx && (size_t)T * 2 * H > RX_SLOT_FLOATS) {
        static_assert(DMAX_CAP * H <= RX_SLOT_FLOATS && H % 4 == 0);
        if (g_cap && !g_no_comm) { KTP("rx"); KTL(); }  // second k_rx
        allreduce(ex, (size_t)T * 2 * H, st, SPLIT_SUM);
    } else if (!g_defer_ex) allreduce(ex, (size_t)T * 2 * H, st, RX_FMT_SUM, 2 * H);
    pmark("allreduce", st);
    s.ex = ex;  // routed and shared sums, rounded inside k_hc_combine_f
    s.gam_p = zsh + 2 * I; s.ld_gam = LDS;
}
static void moe(const LayerW& w, Scratch& s, int T, cudaStream_t st, int layer=-1) {
    if (T > WG_BASE && T <= g_whole_max && !s.prompt) {
        if (T <= 128) return moe_rows<128>(w, s, T, st, layer);
        if (T <= 192) return moe_rows<192>(w, s, T, st, layer);
        return moe_rows<WG_ROWS>(w, s, T, st, layer);
    }
    moe_rows<WG_BASE>(w, s, T, st, layer);
}

// PLE n-gram ids and embedding gather on the host (the 41 GB table stays memory-mapped).
static double g_ple_ms = 0; static long g_ple_calls = 0;
// n-gram row ids of n new tokens following hist, written to pid[n][NHL]
static void ple_rows(const PLEW& e, const std::vector<int>& hist, const int* chunk, int n, int64_t* pid) {
    auto t0 = std::chrono::steady_clock::now();
    int p0 = (int)hist.size();
    auto tok = [&](int p) -> int64_t { return p >= p0 ? chunk[p - p0] : (p >= 0 ? hist[p] : EOS); };
    for (int j = 0; j < n; j++) {
        int p = p0 + j;
        int64_t c0 = tok(p), c1 = tok(p - 1), c2 = tok(p - 2);
        if (c1 == EOS) c2 = EOS;
        for (int hl = 0; hl < e.NHL; hl++) {
            int h = e.h0 + hl;
            uint64_t mixed = (uint64_t)c0 * (uint64_t)e.mult[0];
            mixed ^= (uint64_t)c1 * (uint64_t)e.mult[1];
            if (h >= 8) mixed ^= (uint64_t)c2 * (uint64_t)e.mult[2];
            int64_t r = (int64_t)mixed % e.sizes[h];
            if (r < 0) r += e.sizes[h];
            pid[j * e.NHL + hl] = e.hbase[h] + r;  // local row of the device table
        }
    }
    g_ple_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); g_ple_calls++;
}
static bool pf_overlap(const Scratch& s, int T) {
    return g_overlap && s.prompt && (T > 1024 || s.multi_block) && g_world == 2 && !g_no_comm && !s.aux && !g_cap && !g_capture_rx;
}
static void pf_fork(cudaStream_t st) {
    CK(cudaEventRecord(pf_go, st));
    CK(cudaStreamWaitEvent(g_cs, pf_go, 0));
}
#line 1744
// gather the T rows staged in s.h_pid
static void ple_gather(const PLEW& e, int T, Scratch& s, cudaStream_t st, ncclComm_t cm = g_comm) {
    CK(cudaMemcpyAsync(s.pid, s.h_pid, (size_t)T * e.NHL * 8, cudaMemcpyHostToDevice, st));
    // local heads -> [T][NHL*128]; gathered over GPUs -> [W][T][NHL*128]; reordered into pemb [T][2048]
    pdl_launch(k_ple_gather, dim3(e.NHL, T), 128, 0, st, e.dtab, s.pid, g_world > 1 ? s.pemb_loc : s.pemb, e.NHL);
    if (g_world > 1) {
        NC(ncclAllGather(s.pemb_loc, s.pemb_all, (size_t)T * e.NHL * 128, ncclBfloat16, cm, st));
        pdl_launch(k_ple_place, T, 256, 0, st, s.pemb_all, s.pemb, T, e.NHL * 128);
    }
}

// Inside an NCCL group. Counts are BF16 elements.
static void hc_send_recv(bf16* a, size_t na, bf16* b, size_t nb, cudaStream_t st, ncclComm_t cm) {
    NC(ncclSend(g_rank ? b : a, (g_rank ? nb : na)*sizeof(bf16), ncclUint8, 1-g_rank, cm, st));
    NC(ncclRecv(g_rank ? a : b, (g_rank ? na : nb)*sizeof(bf16), ncclUint8, 1-g_rank, cm, st));
}
static void hc_gather(bf16* p, int T, int ld, cudaStream_t st, ncclComm_t cm = g_comm) {
    if (pass_wide()) T = g_pass->full;  // tails gather separately
    if (!g_hc_active || T < 1024) return;
    const size_t half = (size_t)512 * ld;
    NC(ncclGroupStart());
    for (int j = 0; j < T / 1024; ++j) {
        bf16* b = p + 2 * j * half;
        hc_send_recv(b, half, b + half, half, st, cm);
    }
    NC(ncclGroupEnd());
}
// One ordered stream. Wait on the latest record to drain all preceding S slices.
static void pf_start_s(Scratch& s, int t, int n, cudaStream_t st) {
    if (pf_sp == 2) {
        const size_t a = size_t(t+512*g_rank)*HH;
        CK(cudaMemcpy2DAsync(s.pout+a, 2048*HH, s.S+a, 2048*HH, 1024*HH,
                             n/1024, cudaMemcpyDeviceToDevice, st));
    }
    pf_fork(st);
    hc_gather(s.S+size_t(t)*HH, n, HH, g_cs, g_comm2);
    CK(cudaEventRecord(pf_done, g_cs));
}
static void pf_end_s(Scratch& s, int T, int l, cudaStream_t st) {
    CK(cudaStreamWaitEvent(st, pf_done, 0));
    if (pf_sp == 2) {
        hc_gather(s.pout, T, HH, st);
        pf_match(s, st, "hidden", l, -1, T/1024*1024, s.S, 2*HH, s.pout, 2*HH, 2*HH);
    }
}
#line 1766
static void pf_ple_cut(const PLEW&, State&, Scratch&, int, cudaStream_t);
template<class F> static void hc_ranges(int T, F f);
#include "ple_tiles.cuh"
#include "mtp_half.cuh"
#line 1767
static void pf_gdn_cut(State&, int, cudaStream_t, cudaStream_t);
static void pack_gdn_cut(State&, int, int, cudaStream_t, cudaStream_t);
static void ple_layer(const Model& m, State& state, int T, Scratch& s, cudaStream_t st, bool sp = false, int pre = 0) {
    if (ple::tiles.mode && s.prompt && !ple::busy) return ple::layer(m, state, T, s, st); ple::mark(3, s, T, st); if (ple::split) return ple::half(m.ple, state, s, T, st); if (sp) pf_start_s(s, 0, T/1024*1024, st);
    else hc_gather(s.S, T, HH, st);
    const PLEW& e = m.ple;
    if (pre) {
        if (pre < T) x12_gemm_any(e.key, s.pemb+size_t(pre)*H, H, s.pk+size_t(pre)*HH, HH, T-pre, st);
    } else gemv_pad(e.key, s.pemb, H, s.pk, HH, HH, H, T, pad_cap(s), st);
    gemv_pad(e.val, s.pemb, H, s.pv, H, H, H, T, pad_cap(s), st);
    if (sp) pf_end_s(s, T, 1, st);
    if (pre && pf_late == 2) {
        gemv(e.key, s.pemb, H, s.pout, HH, HH, H, T, st);
        pf_match(s, st, "PLE key", 1, -1, T, s.pk, 2*HH, s.pout, 2*HH, 2*HH);
    }
#line 1773
    pdl_launch(k_ple_gate, dim3(HC, T), 256, 0, st, s.pk, s.pv, s.S, e.nk, e.nq, e.nc, s.pgated, s.pcin, EPS);
    ple::mark(0, s, T, st); if (ple::running) { ple::parts(e, state, s, T, st); ple::mark(1, s, T, st); return ple::mark(2, s, T, st); } if (s.pf_cut || s.pack_cuts) pf_ple_cut(e, state, s, T, st);
    else pdl_launch(SNAP_KERNEL(k_ple_conv), dim3(HH / 256, trim_active ? 1 : g_seg_grid), 256, 0, st, s.pcin, s.pgated, s.S, e.conv, state.ple_hist, s.pout, s.prompt ? nullptr : state.ple_snap, s.seg);
    ple::mark(1, s, T, st); CK(cudaMemcpyAsync(s.S, s.pout, (size_t)T * HH * 2, cudaMemcpyDeviceToDevice, st)); ple::mark(2, s, T, st);
}

// Host preparation of a step: token ids, positions, slots, segments and (target steps) the PLE n-gram rows
// (the 41 GB table stays memory-mapped on the host), copied asynchronously before the GPU part. Returns T.
static void materialize_slot(State& state, int slot, cudaStream_t st);
// QE_MTP_HEAD1=2: every logit of the old head is kept, its place is overwritten, the new head runs again and each place is
// compared. QE_MTP_HEAD1_FAULT (test, with =2 only): one damage per pass. 1: the last bit of one logit. 2: the last block
// of the new head does not run. 3: the comparison is not launched. After the comparison the step takes its real logits back.
static int g_head1_fault = moeplan::option("QE_MTP_HEAD1_FAULT", 3);
static Head1Cmp head1_counts() {  // the stream is idle
    Head1Cmp c{};
    if (g_mtp_head1 != 2) return c;
    CK(cudaMemcpyFromSymbol(&c, d_head1, sizeof c));
    if (c.bad || c.compared != c.kept) {
        fprintf(stderr, "rank %d QE_MTP_HEAD1=2 FAILED: %llu differences from the old head, %llu logits compared, %llu expected\n", g_rank, c.bad, c.compared, c.kept);
        fflush(stderr); _exit(3);
    }
    return c;
}
static int head1_end() {
    if (g_mtp_head1 == 2) CK(cudaDeviceSynchronize());
    const unsigned long long n = head1_counts().compared;
    return check_end(g_rank, "MTP_HEAD1", g_mtp_head1 == 2, n, "", g_head1_fault, n > 0);
}
static void completed_head() {
    const Head1Cmp c = head1_counts();
    if (head1_pending > 0) {  // first completed launch, including graph replay
        unsigned runs;
        CK(cudaMemcpyFromSymbol(&runs, head1_runs, sizeof(runs)));
        if (!runs) abort();
        fprintf(stderr, "rank %d QE_MTP_HEAD1=%d B=%d grids=%u",
                g_rank, g_mtp_head1, head1_pending, runs);
        if (g_mtp_head1 == 2) fprintf(stderr, " | check ok: %llu logits equal to the old head", c.compared);
        fprintf(stderr, "\n");
        head1_pending = -head1_pending;
    }
}

static int prepare(const Model& m, State& state, Scratch& s, const std::vector<SegIn>& segs, bool ple, cudaStream_t st) {
    // Prompt scratch has its own pinned buffers. With balance enabled both
    // target and MTP return them synchronously at the end of each pass.
    if (!s.prompt || !xb::mode) {
        CK(cudaStreamSynchronize(st));
        completed_head();
    }
#line 1794
    if ((int)segs.size() > BMAX) { fprintf(stderr, "more than %d sequences in a step\n", BMAX); exit(1); }
    s.segs = (int)segs.size();
    int r = 0;
    if (ple) s.spill = false;
    for (int b = 0; b < BMAX; b++) {
        s.h_seg[3 * b] = r; s.h_seg[3 * b + 1] = 0; s.h_seg[3 * b + 2] = 0; s.h_seg[3 * BMAX + b] = -1;
        if (b >= (int)segs.size()) continue;
        const SegIn& g = segs[b];
        if (ple) {  // target step: recurrent states read from their current place, written to the main buffers
            // Dynamic log stride is invariant, even on the first step after a deep acceptance.
            if (g_snap_dyn) s.spill |= !s.prompt && g.n > 2;
            else if (g_row_policy == 5 && !s.prompt && g.slot >= 8 &&
                     (g.n > 2 || state.pending[g.slot] > 1)) s.spill = true;
            // D=0 cannot read a compact rollback above slot 8. Only the transition can owe a copy.
            if (s.prompt || (!g_gdn_replay && g_snap_layout >= 0 && s.plain_decode && g.slot > 8))
                materialize_slot(state, g.slot, st);
            if (s.prompt) state.gdn_fresh[g.slot] = true;
            if (g_gdn_replay && !s.prompt) {
                s.h_seg[4*BMAX+b] = state.pending[g.slot];
                if (g_gdn_defer_on) gdn_defer_row(state, s, b, g.slot, g.n, st);
                state.pending[g.slot] = state.gdn_base[g.slot] + g.n - 1;  // assume full acceptance until commit_slot
            }
            s.h_seg[3 * BMAX + b] = state.src[g.slot];
            state.src[g.slot] = -1;
        }
        const int p0 = g.pos0 >= 0 ? g.pos0 : (int)state.tokens[g.slot].size();
        if (p0 + g.n > MAXLEN) { fprintf(stderr, "context longer than %d tokens (QE_MAX_CONTEXT)\n", MAXLEN); exit(1); }
        if (r + g.n > s.T) { fprintf(stderr, "step of more than %d rows\n", s.T); exit(1); }
        for (int t = 0; t < g.n; t++) { s.h_ids[r + t] = g.toks[t]; s.h_pos[r + t] = p0 + t; s.h_slot[r + t] = g.slot; }
        s.h_seg[3 * b + 1] = g.n; s.h_seg[3 * b + 2] = g.slot;
        if (ple && g_pass && g.pos0 > 0) {  // a later piece of a member: its two preceding tokens are not committed yet
            int64_t* pid = s.h_pid + (size_t)r * m.ple.NHL;
            ple_rows(m.ple, {g.toks[-2], g.toks[-1]}, g.toks, g.n, pid);
            if (g_pass_nohist) {
                const std::vector<int64_t> right(pid, pid + (size_t)g.n * m.ple.NHL);
                ple_rows(m.ple, {}, g.toks, g.n, pid);
                for (size_t k = 0; k < right.size(); ++k) g_pass_nohist_ids += pid[k] != right[k];
            }
        } else if (ple) ple_rows(m.ple, state.tokens[g.slot], g.toks, g.n, s.h_pid + (size_t)r * m.ple.NHL);
        r += g.n;
    }
    CK(cudaMemcpyAsync(s.ids, s.h_ids, r * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(s.pos, s.h_pos, r * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(s.slot, s.h_slot, r * 4, cudaMemcpyHostToDevice, st));
    const bool target = g_gdn_replay && ple && !s.prompt;
    if (target && g_gdn_defer_on) gdn_defer_table(state, s);
    const int meta = (target ? gdn_seg_planes() : 4) * BMAX;
    CK(cudaMemcpyAsync(s.seg, s.h_seg, meta * 4, cudaMemcpyHostToDevice, st));
    if (ple && pf_sp && g_hc_rows && r >= 1024 && pf_overlap(s, r)) {
        ov_init();
        pf_fork(st);
        ple_gather(m.ple, r, s, g_cs, g_comm2);
        CK(cudaEventRecord(pf_done, g_cs));
    } else if (ple) ple_gather(m.ple, r, s, st);
#line 1811
    return r;
}

// GPU part of a step for T tokens; position-independent launch sequence, so it can be captured once
// per T as a CUDA graph. Leaves fp32 logits in s.logits [T][VOCAB].
__global__ void k_seg_block(const int* slot, int* dst, int n, int total) {
    for (int i = threadIdx.x; i < total; i += blockDim.x) dst[i] = i == 1 ? n : i == 2 ? *slot : i >= 3 * BMAX ? -1 : 0;
}
// Segments [first, first + count) of a pass as the segments of one launch block that starts at physical row `row`.
__global__ void k_seg_slice(const int* __restrict__ src, int first, int count, int row, int* __restrict__ dst, int total) {
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        const int b = i / 3, f = i % 3;
        dst[i] = i >= 3 * BMAX ? -1 : b >= count ? 0 : src[3 * (first + b) + f] - (f ? 0 : row);
    }
#line 1818
}
// rows [m0, m0 + n) of a prompt scratch as a scratch of n rows (row buffers offset by their allocation strides, so
// blocks never overlap; one segment of n rows from row 0 in the slot of the chunk)
static Scratch rows_view(const Scratch& s, int m0, int n, int* seg) {
    Scratch v = s;
    v.T = n; v.seg = seg;
#define OFF(f, stride) v.f = s.f ? s.f + (size_t)m0 * (stride) : nullptr
    OFF(S, HH); OFF(xn, HH); OFF(d, HC_DI); OFF(low, HC_R); OFF(g, HH); OFF(u, H); OFF(a, H);
    if (!s.gdn_pair) {
        OFF(qkv, 8192 + 4096 + 64); OFF(xc, 8192); OFF(o, 4096); OFF(y, 4096);
    }
    OFF(z, 4096); OFF(ab, 32); OFF(bb, 32);
    OFF(gate, 8192 + 1024 + IDX_ROWS); OFF(qbuf, 16 * 256); OFF(attn, 4096); OFF(af, H);
    OFF(ids, 1); OFF(pos, 1); OFF(h_pos, 1); OFF(slot, 1); OFF(h_slot, 1); OFF(eids, 8);
    OFF(iq, IDX_ROWS); OFF(iqr, IDX_HQ * IDX_D); OFF(isel, IDX_KBLK);
    // Score/topk runs on st. Split/combine runs entirely on st or entirely on g_rs.
    if (!s.blocked) {
        OFF(isc, MAXLEN / IDX_R); OFF(apart, (size_t)QH() * ATT_MAXP * 258);
    }
#undef OFF
    return v;
}
// Offsets are relative to the supplied chunk or block. A 512-row tail is never a shard.
template<class F> static void hc_ranges(int T, F f) {
    if (pass_wide()) {
        for (int j = 0; j < (int)g_pass->blocks.size(); ++j) {
            PassScope p(j);
            const PassBlock& b = g_pass->blocks[j];
            if (g_hc_active && g_pass->is_full(j)) f(b.row + 512 * g_rank, 512, true);
            else f(b.row, b.rows, false);
        }
        return;
    }
#line 1842
    int t = 0;
    if (g_hc_active)
        for (; t + 1024 <= T; t += 1024) f(t + 512 * g_rank, 512, true);
    if (t < T) f(t, T - t, false);
}
static void hc_embed(const Model& m, Scratch& s, int T, cudaStream_t st) {
    hc_ranges(T, [&](int t, int n, bool) {
        pdl_launch(k_embed, n, 256, 0, st, m.embed, s.ids + t, s.S + (size_t)t * HH);
    });
}
static void hc_mix(const HCW& w, Scratch& s, int T, cudaStream_t st, bool normed = false) {
    if (!pass_wide() && (!g_hc_active || T < 1024)) return hc_mix_local(w, s, T, st, normed, false);
    hc_ranges(T, [&](int t, int n, bool shard) {
        Scratch b = rows_view(s, t, n, s.seg);
        hc_mix_local(w, b, n, st, normed, shard);
    });
    hc_gather(s.u, T, H, st);
}
// One CTA per owned row. Reuse the rounded branch across all four streams.
// Each RMS still has the same 256 lanes, eight elements per lane and reduction tree.
template<bool Check>
static __global__ void k_pf_comm2(bf16* S, const float* local, const float* peer,
        const float* sh, const bf16* gam, int lg, const bf16* inj, const bf16* nw,
        bf16* xn, const bf16* saved, const float* ref) {
    pdl_enter();
    const int t = blockIdx.x;
    const float sg = sh ? sigmoidf_(b2f(gam[t*lg])) : 0.f;
    float b[8];
    __shared__ float tmp[32];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int k = t*H + threadIdx.x + 256*i;
        const float sum = __fadd_rn(local[k], peer[k]);
        if constexpr (Check) {
            if (tile_bits(sum) != tile_bits(ref[k])) {
                printf("COMM2 sum[%d] old=%08x new=%08x\n", k, tile_bits(ref[k]), tile_bits(sum));
                asm volatile("trap;");
            }
        }
        b[i] = rb(sum);
        if (sh) b[i] = b[i] + sg * rb(sh[k]);
    }
#pragma unroll 1
    for (int q = 0; q < HC; ++q) {
        const float a = 2.f * sigmoidf_(b2f(inj[t*HC_DI+q])/HC);
        float v[8], ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int k = t*HH + q*H + threadIdx.x + 256*i;
            bf16 o = f2b(b2f((Check ? saved : S)[k]) + b[i]*a);
            tile_store(S+k, o, Check);
            v[i] = b2f(o);
            ss += v[i]*v[i];
        }
        float r = rsqrtf(block_sum(ss,tmp)/H + EPS);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int k = q*H + threadIdx.x + 256*i;
            float y = v[i]*r;
            tile_store(xn+t*HH+k, f2b(fmaf(y,b2f(nw[k]),y)), Check);
        }
    }
}

// Use the parent scratch: ex and gam_p are set by the chunk-wide moe() after block views are built.
static void hc_combine(Scratch& s, int T, bool expert, const HCW& next, cudaStream_t st, int base = 0, int plane = 0) {
    hc_ranges(T, [&](int t, int n, bool shard) {
        const size_t r = base + t;
        const int ld = expert && !plane ? 2 * H : H, lg = expert ? s.ld_gam : 1;
        const float* p = (expert ? s.ex : s.af) + r * ld;
        const float* sh = expert ? p + (plane ? size_t(plane)*H : H) : nullptr;
        const bf16* gam = expert ? s.gam_p + r * lg : nullptr;
        const bf16* inj = s.d + r * HC_DI + HC_R;
        bf16* S = s.S + r * HH;
        const bool hc2 = use_pf_hc2(s,n,shard);
        const bool keep = g_fuse_norm && (hc2 || use_simt_hc(s,n));
        bf16* saved = keep && (hc2 ? pf_hc2 : g_simt_hc) == 2 ? s.g + r*HH : nullptr;
#line 1872
        if (saved) CK(cudaMemcpyAsync(saved,S,size_t(n)*HH*sizeof(bf16),cudaMemcpyDeviceToDevice,st));
        if (g_fuse_norm && (!keep || saved))
            pdl_launch(k_hc_combine_norm, dim3(HC,n), 256, 0, st, S,p,ld,sh,gam,inj,HC_DI,lg,next.norm,s.xn+r*HH,EPS);
        if (keep)
            pdl_launch(k_simt_combine, dim3(HC,n), 256, 0, st, S,p,ld,sh,gam,inj,lg,next.norm,s.xn+r*HH,saved);
        else if (!g_fuse_norm)
            pdl_launch(k_hc_combine_f, n, 256, 0, st, S,p,ld,sh,gam,inj,HC_DI,lg);
    });
}
#include "hc_tail.cuh"
static void check_rec_fill(const Model&, State&, Scratch&, int, cudaStream_t);
static void run_layers_overlap(const Model& m, State& state, Scratch& s, int T, cudaStream_t st,
                               bool replay = false) {
    ov_init();
    if (g_cs_prio) ++cs_high_passes;
#line 1884
    const int nb = g_pass ? (int)g_pass->blocks.size() : (T + 1023) / 1024;
    x12::require(nb <= (g_pass ? PASS_ENTRIES : pf_blocks), "too many prompt blocks");
    auto at = [](int j) { return g_pass ? g_pass->blocks[j].row : 1024 * j; };  // first row of a block
    if (g_pass) {
        x12::require(T == g_pass->rows && s.no_out && !pf_apart && !pf_sp && !pf_late && !pf_comm2, "common pass: unsupported prompt settings");
        for (int k = 0; k < 2; ++k) for (int j = 0; j < nb; ++j) { pass_event(g_ev_go[k][j]); pass_event(g_ev_rx[k][j]); }
    }
#line 1885
    static int* bseg[PF_BLOCKS] = {};
    std::vector<Scratch> v;
    for (int j = 0; j < nb; j++) {
        if (!bseg[j]) CK(cudaMalloc(&bseg[j], 4 * BMAX * 4));
        const int n = g_pass ? g_pass->blocks[j].rows : std::min(1024, T - 1024 * j);
        const bool joined = g_pass && g_pass->blocks[j].count > 1;
        if (joined) k_seg_slice<<<1, 256, 0, st>>>(s.seg, g_pass->blocks[j].first, g_pass->blocks[j].count, at(j), bseg[j], 4 * BMAX);
        else k_seg_block<<<1, 256, 0, st>>>(s.slot + at(j), bseg[j], n, 4 * BMAX);  // one local segment, slot of this block
        v.push_back(rows_view(s, at(j), n, bseg[j]));
#line 1892
        auto& b = v.back();
        b.pf_block = joined ? -1 : j;
        b.segs = joined ? g_pass->blocks[j].count : 1;
        if (s.gdn_pair) {
            // back(j-2) has joined g_rs before input(j). y lives only during back on st.
            const size_t r = (j & 1) * 1024;
            b.qkv += r * (8192 + 4096 + 64);
            b.xc += r * 8192;
            b.o += r * 4096;
        }
    }
    static_assert(PASS_ENTRIES <= PF_BLOCKS);
    HcTail tails[PF_BLOCKS];
    bool sharing = false;
    if (g_pf_hc_tail) for (int j = 0; j < nb; ++j) {
        PassScope pass(j);
        sharing |= tails[j].init(v[j], v[j].T, st, j);
    }
    KTLAYER(-1); KTP("embed");
    hc_embed(m, s, T, st);
    bool normed = false, pend = false;
    const bool own = pf_planes(), route = pf_route_early(T), early = route && pf_late;
    // mhn is MTP-only, idle throughout target prefill. Per complete block:
    // [attention peer, saved local, routed peer, saved local], each 512*H floats.
    constexpr size_t words = size_t(512)*H;
    static_assert(1024*HH*sizeof(bf16) == 4*words*sizeof(float));
    const bool fuse = pf_comm2 && g_fuse_norm && use_pf_hc2(s,512,true) &&
                      (pf_hc2 == 1 || pf_comm2 == 2);
    for (int j = 0; j < nb; ++j) {
        float* slot = fuse && v[j].T == 1024 ? reinterpret_cast<float*>(s.mhn) + j*4*words : nullptr;
        pf_peer[0][j] = slot;
        // SHARED_OWN=2 inspects the materialized routed sum before combine.
        pf_peer[1][j] = slot && own && pf_own == 1 ? slot + 2*words : nullptr;
    }
    auto combine = [&](int j, bool expert, const HCW& nx, int layer) {
        PassScope pass(j);
#line 1919
        float* peer = pf_peer[expert][j];
        const int base = at(j), plane = expert && own ? T : 0;
        if (tails[j].rows) return tails[j].combine(s, expert, nx, base, plane);
#line 1921
        if (!peer) return hc_combine(s, v[j].T, expert, nx, st, base, plane);
        const size_t row = base + 512*g_rank;
        float* buf = (expert ? s.ex : s.af) + size_t(base)*H;
        float* p = buf + g_rank*words;
        const float* local = p;
        bf16* S = s.S + row*HH;
        bf16* saved = nullptr;
        if (pf_comm2 == 2) {
            // rx_wait has drained both send and receive. Replay the old exchange
            // on st, retaining the original local operand and pre-combine S.
            reserve_xbuf(words, st);
            CK(cudaMemcpyAsync(peer+words, p, words*sizeof(float), cudaMemcpyDeviceToDevice, st));
            local = peer+words;
            peer_add(buf, g_xbuf, 2*words, true, g_comm, st);
            pf_match(s, st, expert ? "routed peer" : "attention peer", layer, j,
                     512, peer, 4*H, g_xbuf, 4*H, 4*H);
            saved = s.g + row*HH;
            CK(cudaMemcpyAsync(saved, S, 512*HH*sizeof(bf16), cudaMemcpyDeviceToDevice, st));
            hc_combine(s, 1024, expert, nx, st, base, plane);
        }
        const float* sh = expert ? p + size_t(T)*H : nullptr;
        const bf16* gam = expert ? s.gam_p + row*s.ld_gam : nullptr;
        auto kernel = pf_comm2 == 2 ? k_pf_comm2<true> : k_pf_comm2<false>;
        pdl_launch(kernel, 512, 256, 0, st, S, local, peer, sh, gam, expert ? s.ld_gam : 1,
                   s.d + row*HC_DI + HC_R, nx.norm, s.xn + row*HH, saved, p);
    };
    const bool sp = pf_sp && g_hc_active;
    int producing = -1;
    auto comb_m = [&](int j, const HCW& nx) {  // block j: MoE sums of the previous layer into S (+ next norm)
        if (sf::next >= 0) {
            if (j >= sf::next) sf::fail("missing exchange", j, true);
            if (j + 1 == nb) {
                if (sf::next != nb) sf::fail("extra exchange", j, true);
                sf::next = -1;
            }
        }
        rx_wait(1, j, st);
        if (!j && sf::next > 0 && sf::mode == 2) sf::replay(s, T, st);
        if (own && pf_own == 2) {
            const int n = v[j].T == 1024 ? 512 : v[j].T;
            const size_t t = at(j) + (v[j].T == 1024 ? 512*g_rank : 0);
            float* ref = s.ex + (size_t(T)+t)*2*H;
            pf_match(s, st, "shared gate", producing, j, n, s.gam_p+t*513, 1026,
                     s.shared+t*513+512, 1026, 2);
            pf_match(s, st, "routed sum", producing, j, n, s.ex+t*H, 4*H, ref, 8*H, 4*H);
            pf_match(s, st, "shared sum", producing, j, n, s.ex+(T+t)*H, 4*H, ref+H, 8*H, 4*H);
        }
        combine(j, true, nx, producing);
    };
    // 1 both mixers, 2 both + shadow gather, 3 MoE input only.
    const bool pipe = g_pf_u_pipe && ((g_hc_active && T >= 2048) || (sharing && nb > 1));
    const bool ahead = pipe && g_pf_u_pipe != 3;
    int prefix = 0;
    if (g_pf_rec_fill && !replay && pipe && g_gdn_pipe && g_gdn_prep) {
        while (prefix < std::min(rec_limit(), nb - 2) && v[prefix].T == 1024 && !tails[prefix].rows)
            ++prefix;
        if (prefix) ++rec_fill_passes;
    }
    bool skip = !replay && rec_fault == 1;
    auto send_m = [&](int j) {
        if (own) {
            float* p = s.ex + size_t(at(j))*H;
            return rx_async(1, j, p, size_t(v[j].T)*H, st, p + size_t(T)*H);
        }
        rx_async(1, j, s.ex + (size_t)at(j) * 2 * H, (size_t)v[j].T * 2 * H, st);
    };
    auto start_u = [&](int j, const HCW& hw, bool ready) {
        PassScope pass(j);
        Scratch& b = v[j];
        if (tails[j].rows) return tails[j].start(hw, b, ready, j);
        if (b.T != 1024) return hc_mix(hw, b, b.T, st, ready);
        auto& go = g_ev_go[2][j];
        auto& done = g_ev_rx[2][j];
        if (!go) {
            CK(cudaEventCreateWithFlags(&go, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
        }
        Scratch h = rows_view(b, 512 * g_rank, 512, b.seg);
        hc_mix_local(hw, h, 512, st, ready, true);
        if (pf_comm2 == 2 || g_pf_u_pipe == 2 || (sp && pf_sp == 2 && &hw == &m.final_hc))
            CK(cudaMemcpyAsync(h.a, h.u, size_t(512)*H*sizeof(bf16), cudaMemcpyDeviceToDevice, st));
        CK(cudaEventRecord(go, st));
        CK(cudaStreamWaitEvent(g_cs, go, 0));
        hc_gather(b.u, 1024, H, g_cs, g_comm2);
        CK(cudaEventRecord(done, g_cs));
    };
    auto finish_u = [&](int j, int l, bool expert) {
        Scratch& b = v[j];
        if (tails[j].rows) return tails[j].finish(b, j);
        if (b.T != 1024) return;
        rx_wait(2, j, st);
        if (pf_comm2 != 2 && g_pf_u_pipe != 2 && !(sp && pf_sp == 2 && l == NL)) return;
        hc_gather(b.a, 1024, H, st);
        unsigned long long bad = 0;
        auto* d = reinterpret_cast<unsigned long long*>(s.bad);
        CK(cudaMemsetAsync(d, 0, sizeof(bad), st));
        k_cmp_rows<<<1024, 256, 0, st>>>((const float*)b.u, H/2, (const float*)b.a, H/2, H/2, d);
        CK(cudaGetLastError());
        CK(cudaMemcpyAsync(&bad, d, sizeof(bad), cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        if (bad) {
            fprintf(stderr, "rank %d U_PIPE layer=%d block=%d moe=%d mismatched words=%llu\n",
                    g_rank, l, j, int(expert), bad);
            _exit(1);
        }
    };
    auto mix_block = [&](int j, const HCW& hw, bool ready) {
        PassScope pass(j);
        if (tails[j].rows) return tails[j].start(hw, v[j], ready);
        hc_mix(hw, v[j], v[j].T, st, ready);
    };
    auto mix_all = [&](const HCW& hw, bool ready) {
        if (!sharing) return hc_mix(hw, s, T, st, ready);
        for (int j = 0; j < nb; ++j) mix_block(j, hw, ready);
    };
    for (int l = 0; l < NL; l++) {
        const LayerW& w = v15_layer(m, l, s, T);
        KTLAYER(l);
        if (l == 1) {
            if (sp) {
                CK(cudaStreamWaitEvent(st, pf_done, 0));  // embedding, before re-recording for S
                if (pf_sp == 2) {
                    NC(ncclAllGather(s.pemb_loc, s.pemb_all, size_t(T)*m.ple.NHL*128, ncclBfloat16, g_comm, st));
                    k_ple_place<<<T,256,0,st>>>(s.pemb_all, s.pout, T, m.ple.NHL*128);
                    CK(cudaGetLastError());
                    pf_match(s, st, "PLE embedding", l, -1, T, s.pemb, 2*H, s.pout, 2*H, 2*H);
                }
            }
            const int pre = early ? 1024 : 0;
            if (pre) gemv(m.ple.key, s.pemb, H, s.pk, HH, HH, H, pre, st);
            if (pend) for (int j = 0; j < nb; j++) comb_m(j, w.ahc);
            if (sharing) for (int j = 0; j < nb; ++j)
                if (tails[j].rows) tails[j].expose(v[j], false);
            pend = false;
            pmark(nullptr, st); KTP("ple"); ple_layer(m, state, T, s, st, sp, pre); pmark("ple", st); normed = false;
        }
        auto prep = [&](int j) {
            PassScope pass(j);
            if (pend) comb_m(j, w.ahc);
            if (!ahead) return mix_block(j, w.ahc, normed);
            start_u(j, w.ahc, normed);
            // Put u[j] before the remaining previous-layer sums on g_cs.
            if (pend && j + 2 < nb) send_m(j + 2);
        };
        auto input = [&](int j) {
            if (!ahead) return prep(j);
            Scratch& b = v[j];
            // Only the first gather lacks a preceding block's compute to hide it.
            // Keep the 1024-row plan, including split-K, in both half projections.
            b.pf_projected = (early || (route && j == 0)) && b.T == 1024;
            const PW& proj = w.full ? w.qvk : w.gin;
            bf16* out = w.full ? b.gate : b.qkv;
            const int ld = proj.rows;
            auto half = [&](int rank) {
                PfPlan plan;
                const int t = 512*rank;
                gemv(proj, b.u+t*H, H, out+t*ld, ld, ld, H, 512, st);
            };
            // Only read the immutable send half while g_cs fills the other half.
            if (b.pf_projected) half(g_rank);
            if (j + 1 < nb) prep(j + 1);
            finish_u(j, l, false);
            if (b.pf_projected) {
                half(1-g_rank);
                if (pf_late == 2 || pf_comm2 == 2) {
                    gemv(proj, b.u, H, s.pout, ld, ld, H, 1024, st);
                    pf_match(s, st, "attention input", l, j, 1024, out, 2*ld, s.pout, 2*ld, 2*ld);
                }
            }
        };
        auto router = [&](int j, int rank) {
            const int t = j*1024 + rank*512;
            x12::launch_dense<128,32,32,32>(w.router, s.u+size_t(t)*H, H, 512,
                                           s.rlog+size_t(t)*256, 256, st, 1024); if (s.v15 && x12::tap_dense) { PfPlan plan; x12::tap_dense(w.router, s.u+size_t(t)*H, H, s.rlog+size_t(t)*256, 256, 512, 4, st); }
        };
        int fill = 0;
        auto combine_a = [&](int j) {
            rx_wait(0, j, st);
            if (skip && j < fill) skip = false;  // fault 1: omit one combine only
            else combine(j, false, w.mhc, l);
            if (pipe) start_u(j, w.mhc, g_fuse_norm);
            if (early && v[j].T == 1024) router(j, g_rank);
        };
        if (ahead) prep(0);
        if (g_gdn_pipe && g_gdn_prep && (!w.full || (g_gdn_pipe >= 2 && g_split_attn))) {
            if (!g_rs) { int lo = 0, hi = 0; CK(cudaDeviceGetStreamPriorityRange(&lo, &hi)); CK(cudaStreamCreateWithPriority(&g_rs, cudaStreamNonBlocking, g_rs_prio ? hi : 0)); for (int j = 0; j < pf_blocks; j++) { CK(cudaEventCreateWithFlags(&g_ev_gf[j], cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&g_ev_gr[j], cudaEventDisableTiming)); } }
            if (g_pass) for (int j = 0; j < nb; ++j) { pass_event(g_ev_gf[j]); pass_event(g_ev_gr[j]); }
            auto back = [&](int j) {
                PassScope pass(j);
                CK(cudaStreamWaitEvent(st, g_ev_gr[j], 0));
                g_defer_kind = 0; g_defer_j = j;
                if (w.full) qsa_back(w, v[j], v[j].T, st); else gdn_back(w, v[j], v[j].T, st);
                g_defer_kind = -1;
            };
            for (int j = 0; j < nb; j++) {
                PassScope pass(j);
                input(j);
                if (w.full) qsa_layer(w, state, l, v[j], v[j].T, st, false, true); else gdn_front(w, state, l, v[j], v[j].T, j & 1, st);
                CK(cudaEventRecord(g_ev_gf[j], st)); CK(cudaStreamWaitEvent(g_rs, g_ev_gf[j], 0));
                if (w.full) qsa_attn(state, l, v[j], v[j].T, g_rs); else gdn_rec(w, state, l, v[j], v[j].T, j & 1, g_rs);
                if (s.pf_save && !w.full && s.pf_cut == (j + 1) * 1024)
                    pf_gdn_cut(state, l, st, g_rs);
                if (!w.full && s.pack_cuts && s.pack_cuts[j] >= 0)
                    pack_gdn_cut(state, l, s.pack_cuts[j], st, g_rs);
                CK(cudaEventRecord(g_ev_gr[j], g_rs));
                if (j > 0) back(j - 1);
            }
            // All fronts have consumed u. Only the last recurrence may still run.
            if (!w.full && prefix) {
                fill = prefix;
                rec_fill_blocks += fill;
                KTP("combine_a");
                for (int j = 0; j < fill; ++j) combine_a(j);
            }
            back(nb - 1);
        } else
        for (int j = 0; j < nb; j++) {
            PassScope pass(j);
            input(j);
            g_defer_kind = 0; g_defer_j = j;
            if (w.full) qsa_layer(w, state, l, v[j], v[j].T, st);
            else gdn_layer(w, state, l, v[j], v[j].T, st);
            g_defer_kind = -1;
        }
        pend = false;
        KTP("combine_a");
        for (int j = fill; j < nb; ++j) combine_a(j);
        if (pipe) {
            for (int j = 0; j < nb; ++j) {
                finish_u(j, l, true);
                if (!route) continue;
                // The normal router already iterates in 1024-row tiles. Issue
                // each ready tile while later U gathers are still in flight.
                if (early && v[j].T == 1024) router(j, 1-g_rank);
                else x12_gemm_any(w.router, v[j].u, H, s.rlog+size_t(j)*1024*256, 256, v[j].T, st);
            }
            if (route && (pf_late == 2 || pf_comm2 == 2)) {
                gemv(w.router, s.u, H, s.af, 256, 256, H, T, st);
                pf_match(s, st, "router", l, -1, T, s.rlog, 1024, s.af, 1024, 1024);
            }
        } else mix_all(w.mhc, g_fuse_norm);
        g_defer_ex = true;
        moe(w, s, T, st, l);
        g_defer_ex = false;
        producing = l;
        if (own && pf_own == 2) pf_reference(w, s, T, st);
        // PLE and final hidden consume every block before another attention mixer.
        const int initial = ahead && l != 0 && l + 1 < NL ? 2 : nb;
        const int first = sf::next > 0 && sf::fault != 4 ? 1 : 0;
        for (int j = first; j < initial; ++j) send_m(j);
        pend = true; normed = g_fuse_norm;
    }
    const int last = T/1024 - 1;
    for (int j = 0; j < nb; j++) {
        comb_m(j, m.final_hc);
        if (tails[j].rows) tails[j].expose(v[j], true);
        if (sp && (j < last || (s.no_out && j == last)))
            pf_start_s(s, j*1024, 1024, st);
    }
    if (!sp && !mtp_half::keep(s, T, st)) hc_gather(s.S, T, HH, st);
    KTLAYER(NL);
    if (s.no_out) {
        if (sp) pf_end_s(s, T, NL, st);
        return;
    }
    if (sp) {
        for (int j = 0; j < nb; ++j) start_u(j, m.final_hc, normed);
        // Keep the last hidden transfer behind all logit inputs, under the head.
        pf_start_s(s, last*1024, 1024, st);
        for (int j = 0; j < nb; ++j) finish_u(j, NL, false);
    } else mix_all(m.final_hc, normed);
    pmark(nullptr, st); KTP("lm_head");
    if (T <= s.logit_rows) gemv(m.lm_head, s.u, H, s.logits, VL(), VL(), H, T, st);
    else gemv(m.lm_head, s.u + (size_t)(T - 1) * H, H, s.logits, VL(), VL(), H, 1, st);
    if (sp) pf_end_s(s, T, NL, st);
    pmark("lm_head", st);
}

#line 1946
static int g_hc_decode_min = [] {
    const char* v = getenv("QE_HC_DECODE_MIN");
    if (!v || !strcmp(v, "0")) return 96;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (!*end && n >= 1 && n <= DMAX_CAP) return int(n);
    fprintf(stderr, "QE_HC_DECODE_MIN must be 0 (default) or 1..256\n");
    exit(2);
}();

static bool hc_decode_split(const Scratch& s, int T) {
    static_assert(DMAX_CAP / 2 * (HH / 2) <= RX_SLOT_FLOATS);
    return g_hc_decode && !s.prompt && g_world == 2 && g_rx && !g_no_comm &&
           pad_rows(T, s.T) >= g_hc_decode_min && T <= DMAX_CAP && T <= g_wide_rows &&
           (T % 32 == 0 || (g_wide_fix && T > 128) || (g_row_pad && T > 16 && pad_rows(T, s.T) % 16 == 0)) &&
           g_fuse_up && (g_hc_pair == 2 || g_hc_pair == 4);
}

static void run_layers(const Model& m, State& state, Scratch& s, int T, cudaStream_t st) {
    if (pf_overlap(s, T)) {
        if (g_pf_rec_fill == 2) return check_rec_fill(m, state, s, T, st);
        return run_layers_overlap(m, state, s, T, st);
    }
#line 1966
    x12::require(!s.gdn_pair || T <= 1024, "large GDN pair requires overlap");
    KTLAYER(-1); KTP("embed");
    hc_embed(m, s, T, st);
    // Host dispatch only, including during segmented capture. Leave MTP and prompts alone.
    WideStep step(!s.prompt && T > 128 && T <= g_wide_rows ? g_wide_fix : 0);
    // Round each view inward from its outer edge. The middle tiles may overlap.
    // Both ranks maintain S and xn there. Gather exactly half the original
    // words, even when the midpoint falls inside a row.
    const bool split = hc_decode_split(s, T);
    const int n = split ? ((T+31)/32)*16 : T, base = g_rank * (T-n);
    Scratch local{}, ref{};
    if (split) local = rows_view(s, base, n, s.seg);
    const bool check = split && (g_wide_step == 2 || (g_row_pad && g_row_pad_check && T % 32));
    if (check) {
        // Independent, replicated HC state in idle MTP buffers. Attention,
        // recurrence, PLE and routing still run exactly once.
        ref = s;
        ref.S = s.mhin; ref.xn = s.mhn; ref.d = s.men; ref.u = s.mE;
    }
    // Preserve the tiny HC kernels and batch-dependent expert balancing.
    // Views offset S, xn, d and u. MoE temporaries are reused only after
    // the previous view's combine. QSA, GDN and PLE stay batched.
    std::vector<Scratch> tiny;
    if (x12::tail_plan && x12::tail_plan <= 16)
        for (int b = 0; b < BMAX && s.h_seg[3*b+1]; ++b)
            tiny.push_back(rows_view(s, s.h_seg[3*b], s.h_seg[3*b+1], s.seg));
    HcTail tail;
    tail.init(s, T, st);
    auto mix = [&](const HCW& w, bool ready) {
        if (tail.rows) return tail.start(w, s, ready);
#line 1993
        if (!tiny.empty()) {
            for (auto& v : tiny) hc_mix(w, v, v.T, st, ready);
            return;
        }
        if (check) {
            WideStep baseline(0); g_pad_hold = true;
            hc_mix_ref(w, ref, T, st, ready, false); g_pad_hold = false;
        }
        if (!g_hc_parts || !hc_parts_mix(w, split ? local : s, n, st, ready)) hc_mix(w, split ? local : s, n, st, ready);
        if (split) allreduce(reinterpret_cast<float*>(s.u), size_t(T)*H/4, st, GATHER_HC);
        if (check) pad_split_compared(ref.u, true, st), pdl_launch(k_wide_equal, T*H/512, 256, 0, st, s.u, ref.u, T*H/2);
    };
    auto combine = [&](bool expert, const HCW& next) {
        if (tail.rows) return tail.combine(s, expert, next);
#line 2006
        hc_combine(s, n, expert, next, st, base);
        if (check) {
            ref.ex = s.ex; ref.gam_p = s.gam_p; ref.ld_gam = s.ld_gam;
            hc_combine(ref, T, expert, next, st); pad_split_compared(ref.S, false, st);
            pdl_launch(k_wide_equal, n*HH/512, 256, 0, st, local.S, ref.S + base*HH, n*HH/2);
        }
    };
    bool normed = false;  // s.xn holds the next mixer's norm (fused into the previous combine)
    for (int l = 0; l < NL; l++) {
        const LayerW& w = v15_layer(m, l, s, T);
        KTLAYER(l);
        if (l == 1) { pmark(nullptr, st); KTP("ple"); ple_layer(m, state, T, s, st); pmark("ple", st); normed = false; }  // PLE changes S
        if (check && l <= 1)
            CK(cudaMemcpyAsync(ref.S, s.S, size_t(T)*HH*2, cudaMemcpyDeviceToDevice, st));
        mix(w.ahc, normed);
        if (s.aux && (l == g_aux_l[0] || l == g_aux_l[1]))
            CK(cudaMemcpyAsync(s.aux + (size_t)(l == g_aux_l[0] ? 0 : 1) * s.T * H, s.u, (size_t)T * H * 2, cudaMemcpyDeviceToDevice, st));
        if (w.full) qsa_layer(w, state, l, s, T, st);
        else gdn_layer(w, state, l, s, T, st);
        KTP("combine_a");
        combine(false, w.mhc);
        mix(w.mhc, g_fuse_norm);
        const HCW& nx = l + 1 < NL ? m.L[l + 1].ahc : m.final_hc;
        if (!tiny.empty()) {
            for (auto& v : tiny) {
                moe(w, v, v.T, st, l);
                hc_combine(v, v.T, true, nx, st);
            }
            normed = g_fuse_norm;
            continue;
        }
        moe(w, s, T, st, l);
        KTP("combine_m");
        combine(true, nx);
        if (tail.rows && (l == 0 || l == NL-1)) tail.expose(s, l == NL-1);
#line 2040
        // PLE at entry to layer 1 and consumers of the final hidden state need both halves.
        if (split && (l == 0 || l == NL - 1)) {
            allreduce(reinterpret_cast<float*>(s.S), size_t(T)*HH/4, st, GATHER_HC);
            if (check) pad_split_compared(ref.S, false, st), pdl_launch(k_wide_equal, T*HH/512, 256, 0, st, s.S, ref.S, T*HH/2);
        }
        normed = g_fuse_norm;
    }
    if (!mtp_half::keep(s, T, st)) hc_gather(s.S, T, HH, st);  // MTP, prefix checks and hidden-state dumps
    KTLAYER(NL);
    if (s.prompt && s.no_out) return;  // intermediate prompt chunk: its logits are never read
    mix(m.final_hc, normed); struct HeadRows { int plan = x12::tail_plan; HeadRows() { x12::tail_plan = 0; } ~HeadRows() { x12::tail_plan = plan; } } head_rows;  // the head reads one row, or eight at most: no plan
    pmark(nullptr, st); KTP("lm_head");
    if (T <= s.logit_rows && lazy_rows(T) && !s.prompt)  // logits: refine(), once the selection rule of each row is known
        pdl_launch(k_rownorm, T, 256, 0, st, s.u, s.xnorm);
    else if (s.wide && !s.prompt) {}  // logits: lw_select()
    else if (T <= s.logit_rows) gemv_pad(m.lm_head, s.u, H, s.logits, VL(), VL(), H, T, std::min(pad_cap(s), s.logit_rows), st);  // local vocabulary rows: [T][VL]
    else gemv(m.lm_head, s.u + (size_t)(T - 1) * H, H, s.logits, VL(), VL(), H, 1, st);  // prompt chunk: last row only, as row 0
    pmark("lm_head", st);
}

static bool g_use_graphs = true;
// A running server may alternate variants of its decode launches from step to step (hotopt.cuh, bench only):
// graphs hold the kernels chosen at capture, so each variant keeps its own. Without alternation only variant 0 exists.
constexpr int ALT_VARIANTS = 4;
#include <memory>
static int g_alt = 0;             // variant in force
#define g_graph g_graph_alt[g_alt]
// The graphs of one key, by rows of the step. Allocated at the first use of the key: a vector in place for every key and row
// was 227 MB that the start-up loop of their constructors wrote, resident in each rank before its first step.
class GraphRows {
    std::unique_ptr<std::vector<Segment>[]> v;
public:
    std::vector<Segment>& operator[](int T) {
        if (T < 0 || T > DMAX_CAP) { fprintf(stderr, "graph key out of range: %d rows\n", T); exit(2); }
        if (!v) v.reset(new std::vector<Segment>[DMAX_CAP + 1]);
        return v[T];
    }
    std::vector<Segment>* begin() { return v.get(); }
    std::vector<Segment>* end() { return v ? v.get() + DMAX_CAP + 1 : nullptr; }
};
static GraphRows g_graph_alt[ALT_VARIANTS][GRAPH_KEYS * ROUTER_GRAPHS * PLAN_GRAPHS * WAVE_GRAPHS];  // [variant][target_graph(): QE_WAVES, QE_MOE_PLAN, QE_ROUTER_SPLIT, then graph_key(): QE_HC_PARTS, QE_GDN_DEFER, QE_ROW_PAD, spill, plain, trim, lazy][rows]
static_assert(std::extent_v<decltype(g_graph_alt), 0> == ALT_VARIANTS && std::extent_v<decltype(g_graph_alt), 1> == GRAPH_KEYS * ROUTER_GRAPHS * PLAN_GRAPHS * WAVE_GRAPHS && GRAPH_KEYS == 192 && sizeof g_graph_alt <= 1 << 20);
#ifdef QE_KT
static std::vector<KtLab> g_kt_labv[DMAX_CAP + 1]; static double g_kt_prep = 0, g_kt_replay = 0; static bool g_kt_rec = false;
#endif

// Target step over several sequences (one segment each); logits rows follow the segments' rows.
static void head_stats_collect();
static int forward(const Model& m, State& state, Scratch& s, const std::vector<SegIn>& segs, cudaStream_t st) {
    auto t0 = std::chrono::steady_clock::now();
    head_stats_collect();
    s.plain_decode = g_sat_rows && !s.prompt && (int)segs.size() == g_sat_rows &&
                     std::all_of(segs.begin(), segs.end(), [](const SegIn& g) { return g.n == 1; });
    const int T = prepare(m, state, s, segs, true, st);
    if (!s.prompt) for (const SegIn& g : segs)
        if (g.n > 1 + snap_depth(g.slot)) {
            fprintf(stderr, "rank %d: decode segment of %d rows exceeds snapshot capacity in slot %d\n", g_rank, g.n, g.slot);
            exit(2);
        }
#ifdef QE_KT
    auto kt1 = std::chrono::steady_clock::now(); g_kt_prep += std::chrono::duration<double, std::milli>(kt1 - t0).count();
#endif
    if (g_prof && s.prompt) {
        CK(cudaStreamSynchronize(st));
        g_prof_ms["prepare"] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    if (!g_use_graphs || s.prompt) {  // prompt scratch: eager (graphs hold the decode scratch's pointers)
        g_big_gemm = s.prompt && x12::plan_rows(T) > g_gemm_rows;
        g_hc_active = g_hc_rows && s.prompt && g_world == 2 && !g_no_comm && (g_pass ? g_pass->full > 0 : T >= 1024);
        if (s.prompt && att_prefix && *att_prefix && !att_files && (g_pass ? g_pass->full : T) >= 1024) {
            att_base = s.h_pos;
            att_slots = s.h_slot;
            att_last = std::min(7, (g_pass ? g_pass->full : T)/1024-1);
        }
        struct AttEnd { ~AttEnd() { att_base = nullptr; } } att_end;  // also when a layer throws
        retile::lone_blocks = s.prompt && !g_pass && segs.size() == 1 && g_big_gemm && !x12::tail_plan
                            ? T / PASS_BLOCK : 0;
        s.v15 = v15_reads(s, T); run_layers(m, state, s, T, st); s.v15 = false;
        retile::lone_blocks = 0;
        if (att_base) {
            fprintf(stderr, "rank %d QE_ATT_DUMP files=%d\n", g_rank, att_files);
            x12::require(att_files == 10*std::min(4, att_last+1), "QE_ATT_DUMP incomplete");
            att_base = nullptr;
        }
        if (s.prompt && xb::mode) { xb::finish(st); completed_head(); }
#line 2110
        g_hc_active = false;
        g_big_gemm = false;
        if (s.prompt) { x12::epi_report(g_rank); wave_report(st); }
        if (s.prompt && (x12::g_pf_heavy == 2 || x12::g_pf_store == 2 || x12::g_pf_fold_all == 2)) x12::block_report();
        if (!s.prompt) fuse_check_step(st);
    }
    else {
        trim_active = trim_plan && segs.size()==1 && !s.prompt;
        std::vector<Segment>& gr = g_graph[target_graph(T, graph_key(KeyPad(g_row_pad), KeySpill(s.spill), KeyPlain(s.plain_decode), KeyTrim(trim_active), KeyLazy(lazy_rows(T) || s.wide), KeyDefer(g_gdn_defer != 0), KeyHcParts(g_hc_parts != 0)))][T];
        if (gr.empty()) {
            const bool one = g_inline_rx && g_rx && !g_no_comm && g_world==2 &&
                             !g_segtime && !g_pf_bytes && T>=2 && T<=g_rx_one_max &&
                             !hc_decode_split(s, T);  // GATHER_HC needs segmented replay
#ifdef QE_KT
            if (g_kt_rec) { g_kt_labv[T].clear(); g_kt_lab = &g_kt_labv[T]; }
#endif
            capture_segments(gr, st, [&] { run_layers(m,state,s,T,st); }, one);
#ifdef QE_KT
            g_kt_lab = nullptr;
#endif
        }
        trim_active=false;
        replay(gr, st);
        fuse_check_step(st);
        if (g_moe_stats > 1) { static long nst = 0; if (++nst % g_moe_stats == 0) moe_stats_print(); }  // QE_MOE_STATS=N: every N steps, both ranks
#ifdef QE_KT
        g_kt_replay += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - kt1).count();
#endif
    }
    if (!s.prompt) moe_fold_report(st, T);
    if (!s.prompt) { moe_ilv_report(st); pad_report(st); router_report(st); if (g_gdn_defer_on) gdn_defer_report(st, true); hc_parts_report(st); moe_plan_report(st, T); wave_report(st); }
#line 2088
    for (const SegIn& g : segs) state.tokens[g.slot].insert(state.tokens[g.slot].end(), g.toks, g.toks + g.n);
    s.lazy = lazy_rows(T) && !s.prompt && T <= s.logit_rows; s.refined.assign(T, 0);
    return T;
}
static void forward(const Model& m, State& state, Scratch& s, const int* chunk, int T, cudaStream_t st) {
    forward(m, state, s, std::vector<SegIn>{{state.cur, chunk, T}}, st);
}

// Keep only the first a+1 tokens of the last step (T tokens): restore the recurrent states saved after
// token a and forget the rest. Attention caches need nothing: later steps overwrite those positions
// before reading them.
// Recurrent states after a rollback stay in snapshot a: the next target step of the slot reads them from
// there (seg source index) and writes its results to the main buffers, so no copy is made.
static void materialize_slot(State& state, int slot, cudaStream_t st) {
    const int a = state.src[slot];
    if (int n = state.pending[slot]) {
        if (!g_rec_check && !gdnd_fault(4))
            for (int l = 0; l < NL; ++l) if (state.gdn[l]) {
                GdnLog log = state.updates[l];
                if (g_row_policy == 5 && slot >= 8 && n > 1) log = log.packed();
                pdl_launch(k_gdn_flush, dim3(VH(),4), 32, 0, st, state.gdn[l], log, slot, n);
            }
        state.pending[slot] = 0;
    }
    if (g_gdnd_check) gdn_defer_folded(state, slot, st);
    if (a < 0) return;
    const size_t idx = snap_base(slot, g_snap_layout) + a;
    const size_t ns = (size_t)VH() * 128 * 128, nc = (size_t)3 * GCH(), np = (size_t)9 * HH;
    for (int l = 0; l < NL; l++) {
        if (!state.gdn[l]) continue;
        if (!g_gdn_replay || g_rec_check)
            CK(cudaMemcpyAsync(state.gdn[l] + slot * ns, state.gdn_snap[l] + idx * ns, ns * 4, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(state.gconv[l] + slot * nc, state.gconv_snap[l] + idx * nc, nc * 2, cudaMemcpyDeviceToDevice, st));
    }
    CK(cudaMemcpyAsync(state.ple_hist + slot * np, state.ple_snap + idx * np, np * 2, cudaMemcpyDeviceToDevice, st));
    state.src[slot] = -1;
}
// QE_GDN_DEFER: a slot about to be read (copied, kept in a cache, compared) by anything but a decode step.
static void gdn_settle(State& state, int slot, cudaStream_t st) {
    if (!g_gdn_defer_on || (!state.pending[slot] && state.src[slot] < 0)) return;
    materialize_slot(state, slot, st); ++g_gdnd.settled;
}
static void commit_slot(State& state, int slot, int a, int T, cudaStream_t st) {
    if (a >= T - 1) return;
    if (g_gdn_replay) state.pending[slot] = state.gdn_base[slot] + a;
    if (g_gdnd_check) g_gdnd.pending[slot] = a;
    state.src[slot] = split_snaps() ? snap_offset<true>(slot, a) : a;
    state.tokens[slot].resize(state.tokens[slot].size() - (T - 1 - a));
}
#line 2130
static void commit(State& state, int a, int T, cudaStream_t st) { commit_slot(state, state.cur, a, T, st); }

// MTP head over T rows: hidden input s.mhin [T][4H] (the target's pre-final-mixer state), token ids
// (the token that follows each target position) and positions. Leaves the draft logits in s.logits
// and the MTP's own pre-mixer state in s.S (the hidden input of the next draft step).
// Row b of S <- last row of segment b (dst: B*HH scratch); cseg: segment b = row b, one row.
__global__ void k_last_rows(const bf16* __restrict__ S, const int* __restrict__ seg, bf16* __restrict__ dst, int* __restrict__ cseg, int HHn) { pdl_enter();
    const int b = blockIdx.x, n = seg[3 * b + 1];
    if (threadIdx.x == 0) { cseg[3 * b] = b; cseg[3 * b + 1] = n > 0 ? 1 : 0; cseg[3 * b + 2] = seg[3 * b + 2]; }
    if (n <= 0) return;
    const uint4* src = (const uint4*)(S + (size_t)(seg[3 * b] + n - 1) * HHn);
    uint4* d = (uint4*)(dst + (size_t)b * HHn);
    for (int i = threadIdx.x; i < HHn / 8; i += blockDim.x) d[i] = src[i];
}
__global__ void k_mtp_gather(const int* seg, const int* pos, int* meta,
        const bf16* S, const bf16* u, const bf16* d, const bf16* gate,
        bf16* out, bf16* x, bf16* inj, bf16* q, int ld) {
    const int b = blockIdx.x, t = seg[3*b] + seg[3*b+1] - 1;
    if (!threadIdx.x) {
        meta[b] = pos[t];
        meta[BMAX+b] = seg[3*b+2];
    }
    for (int j = threadIdx.x; j < HH; j += blockDim.x)
        out[b*HH+j] = S[t*HH+j];
    for (int j = threadIdx.x; j < H; j += blockDim.x)
        x[b*H+j] = u[t*H+j];
    if (threadIdx.x < HC)
        inj[b*HC_DI+HC_R+threadIdx.x] = d[t*HC_DI+HC_R+threadIdx.x];
    for (int j = ld-IDX_ROWS+threadIdx.x; j < ld; j += blockDim.x)
        q[b*ld+j] = gate[t*ld+j];
}

__global__ void k_mtp_scatter(const float* in, const int* ids, float* out, int n, int ld) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) out[blockIdx.y*ld+ids[i]] = in[blockIdx.y*n+i];
}

#include "mtp_kv.cuh"
#line 2167
static void mtp_layers(const Model& m, State& state, Scratch& s, int T, cudaStream_t st,
                       bool cache_only, bool fast = false) {
    const MTPW& w = m.mtp; mtp_half::mark(1, s, st); if (mtp_half::layer(m, state, s, T, st, cache_only, fast)) return;
    pdl_launch(k_embed_row, T, 256, 0, st, m.embed, s.ids, s.me);
    pdl_launch(k_gemma_norm, T, 256, 0, st, s.me, w.ne, s.men, H, EPS);
    pdl_launch(k_gemma_norm, T, 1024, 0, st, s.mhin, w.nh, s.mhn, HH, EPS);  // one RMS over the four streams
    gemv_pad(w.fc_e, s.men, H, s.mE, H, H, H, T, pad_cap(s), st);
    gemv_pad(w.fc_h, s.mhn, H, s.S, H, H, H, 4 * T, 4 * pad_cap(s), st);  // F[t][s] for each stream
    pdl_launch(k_add_streams, T, 256, 0, st, s.S, s.mE);                      // S0 = bf16(F + E)
    const LayerW& L = w.L;
    hc_mix(L.ahc, s, T, st);
    if (cache_only || (s.prompt && s.no_out && g_mtp_cache_only)) {
        mtp_half::mark(2, s, st); if (!mtp_kv(w, state, s, T, st)) qsa_layer(L, state, NL, s, T, st, true, false, fast);
        return mtp_half::mark(3, s, st, T);
    }
    if (fast && s.nseg < T) {
        qsa_layer(L, state, NL, s, T, st, true, false, true);
        T = s.nseg;
        Scratch v = s;
        v.pos = s.cseg; v.slot = s.cseg + BMAX;
        v.S = s.mhin; v.u = s.men; v.d = s.mhn; v.gate = s.qkv;
        k_mtp_gather<<<T,256,0,st>>>(s.seg, s.pos, s.cseg, s.S, s.u, s.d, s.gate,
                                     v.S, v.u, v.d, v.gate, L.qvk.rows);
        qsa_layer(L, state, NL, v, T, st, false, false, true);
        pdl_launch(k_hc_combine_f, T, 256, 0, st, v.S, v.af, H, (const float*)nullptr,
                   (const bf16*)nullptr, v.d + HC_R, HC_DI, 1);
        CK(cudaMemcpyAsync(s.S, v.S, size_t(T)*HH*2, cudaMemcpyDeviceToDevice, st));
    } else {
        qsa_layer(L, state, NL, s, T, st);
        pdl_launch(k_hc_combine_f, T, 256, 0, st, s.S, s.af, H, (const float*)nullptr,
                   (const bf16*)nullptr, s.d + HC_R, HC_DI, 1);
    }
    if (s.prompt && s.no_out) return;  // intermediate prompt chunk: only the MTP attention cache (written above) is kept
    // Only each segment's last row goes on (the other rows only fill the MTP's attention cache, written
    // above): those rows are compacted to rows 0..B-1 for the MoE, the mixers and the draft logits.
    const int B = s.nseg;
    const int* hseg = s.seg;
    if (B < T) {
        pdl_launch(k_last_rows, g_seg_grid, 256, 0, st, s.S, s.seg, s.mhin, s.cseg, HH);
        CK(cudaMemcpyAsync(s.S, s.mhin, (size_t)B * HH * 2, cudaMemcpyDeviceToDevice, st));
        T = B; hseg = s.cseg;
    }
    hc_mix(L.mhc, s, T, st);
    moe(L, s, T, st);
    pdl_launch(k_hc_combine_f, T, 256, 0, st, s.S, s.ex, 2 * H, s.ex + H, s.gam_p, s.d + HC_R, HC_DI, s.ld_gam);
    hc_mix(w.final_hc, s, T, st);
    const bool one = g_mtp_head1 && !s.prompt;
    (void)hseg;
    {
        const bool hot = g_mtp_hot_on && w.hot_map;
        if (hot) pdl_launch(k_fill_f, (B * VL() + 255) / 256, 256, 0, st, s.logits, B * VL(), -INFINITY);
        Q4W local = w.hot;
        const int move = hot && fast ? w.moved : 0;
        if (g_rank == w.donor) local.rows -= move;
        const int blocks = ((hot ? local.rows : w.head.rows) + 7) / 8;
        float* send = s.logits + size_t(B)*VL();  // TP2 logits allocation has B*VOCAB floats
        if (!one || g_mtp_head1 == 2) for (int b = 0; b < B; b += 8) {
            const bf16* x = s.u + (size_t)b * H;
            float* y = s.logits + (size_t)b * VL();
            switch (std::min(8, B - b)) {
#define CASE(k) case k: \
    if (hot) pdl_launch((k_q4_rows_map<k>), blocks, 256, 0, st, local, x, y, VL(), (const int*)w.hot_map); \
    else pdl_launch((k_q4_rows<k>), blocks, 256, 0, st, w.head, x, y, VL()); \
    if (move && g_rank != w.donor) pdl_launch((k_q4_rows<k>), (move+7)/8, 256, 0, st, w.extra, x, send+b*move, move); \
    break;
                CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
            }
        }
        if (one) {
            const Q4W a = hot ? local : w.head;
            const Q4W e = move && g_rank != w.donor ? w.extra : Q4W{};
            const int* map = hot ? w.hot_map : nullptr;
            const int grid = (a.rows+15)/16 + (e.rows+15)/16;
            auto run = [&](bool check, int lost = 0) {
                if (grid > lost) pdl_launch(k_head1, grid - lost, 256, 0, st, a, e, map, s.u, s.logits, VL(), B, check);
            };
            auto coverage = [&](bool cmp) {
                pdl_launch(k_head1_cov, dim3((a.rows+255)/256,B), 256, 0, st,
                           s.logits, VL(), map, a.rows, head1_save, cmp);
                if (e.rows) pdl_launch(k_head1_cov, dim3((move+255)/256,B), 256, 0, st,
                           send, move, (const int*)nullptr, move, head1_save + size_t(B)*a.rows, cmp);
            };
            if (g_mtp_head1 == 2) {
                run(true);
                coverage(false);
                run(false, g_head1_fault == 2); if (g_head1_fault == 1) pdl_launch(k_head1_fault, 1, 32, 0, st, s.logits + size_t(B-1)*VL(), map, a.rows-1);
                if (g_head1_fault != 3) coverage(true); if (g_head1_fault) run(false);
            } else run(false);
            if (!head1_pending || (B == BMAX && head1_pending != -BMAX)) head1_pending = B;
        }
    }
}

#define g_mtp_graph g_mtp_graph_alt[g_alt]
static std::map<std::pair<int, int>, std::vector<Segment>> g_mtp_graph_alt[ALT_VARIANTS]; static_assert(DMAX_CAP < 1 << 12);  // the MoE runs on the B compacted rows: QE_ROUTER_SPLIT, QE_MOE_PLAN and QE_WAVES from bit 12, draft_graph()
__global__ void k_mtp_check(const bf16* gate, const bf16* ref_gate, int ld, int nq,
        const bf16* S, const bf16* ref_S, const float* y, const float* ref_y, int B, int vl) {
    const int t = blockIdx.x;
    for (int j = nq+threadIdx.x; j < ld; j += blockDim.x)
        if (tile_bits(gate[t*ld+j]) != tile_bits(ref_gate[t*ld+j])) asm volatile("trap;");
    if (t >= B) return;
    for (int j = threadIdx.x; j < HH; j += blockDim.x)
        if (tile_bits(S[t*HH+j]) != tile_bits(ref_S[t*HH+j])) asm volatile("trap;");
    for (int j = threadIdx.x; j < vl; j += blockDim.x)
        if (tile_bits(y[t*vl+j]) != tile_bits(ref_y[t*vl+j])) asm volatile("trap;");
}


// MTP head over several sequences: hidden rows (in segment order), tokens and explicit positions per segment.
static void mtp_prepared(const Model& m, State& state, Scratch& s, const bf16* hidden,
                         int T, int nseg, cudaStream_t st, bool cache_only) {
    s.lazy = false; s.nseg = nseg;
    if (hidden != s.mhin && !mtp_half::copy(s.mhin, hidden, T, st)) CK(cudaMemcpyAsync(s.mhin, hidden, (size_t)T * HH * 2, cudaMemcpyDeviceToDevice, st));
    const int B = cache_only ? 0 : s.nseg;
    const bool fast = g_mtp_last && !s.prompt && g_world == 2 && !g_no_comm;
    const bool check = fast && g_mtp_last == 2;
    if (check) {
        // Original pass writes the same cache positions. No append counters.
        Scratch ref = s;
        ref.mhin = s.pk; ref.S = s.pgated; ref.logits = s.glog; ref.gate = s.xc;
        CK(cudaMemcpyAsync(ref.mhin, s.mhin, size_t(T)*HH*2, cudaMemcpyDeviceToDevice, st));
        mtp_layers(m, state, ref, T, st, cache_only);
    }
    auto layers = [&] { mtp_layers(m, state, s, T, st, cache_only, fast); };
    if (!g_use_graphs || s.prompt) {
        g_big_gemm = s.prompt && T > g_gemm_rows;
        layers();
        g_big_gemm = false;
    } else {
        static_assert(3*(DMAX_CAP+1) <= 1 << 12);
        auto& gr = g_mtp_graph[{draft_graph(T, B) + (DMAX_CAP+1)*pad_slot(), fast ? -1-B : B}];
        if (gr.empty()) capture_segments(gr, st, layers);
        replay(gr, st);
    }
    // Outside capture. Restore the original shard before any reduction.
    const auto& w = m.mtp;
    if (fast && B && g_mtp_hot_on && w.hot_map && w.moved) {
        float* tmp = s.logits + size_t(B)*VL();
        const int n = w.moved;
        if (g_rank == w.donor) {
            NC(ncclRecv(tmp, B*n, ncclFloat, 1-g_rank, g_comm, st));
            k_mtp_scatter<<<dim3((n+255)/256,B),256,0,st>>>(
                tmp, w.hot_map + w.hot.rows-n, s.logits, n, VL());
        } else NC(ncclSend(tmp, B*n, ncclFloat, w.donor, g_comm, st));
    }
    if (check) k_mtp_check<<<T,256,0,st>>>(s.gate, s.xc, w.L.qvk.rows, QH()*512,
        s.S, s.pgated, s.logits, s.glog, B, VL());
    if (!s.prompt) moe_fold_report(st, B);
    if (!s.prompt) { moe_ilv_report(st); pad_report(st); router_report(st); moe_plan_report(st, B); wave_report(st); }
#line 2280
}
static void mtp_forward(const Model& m, State& state, Scratch& s, const bf16* hidden, const std::vector<SegIn>& segs, cudaStream_t st, bool cache_only = false) {
    const int T = prepare(m, state, s, segs, false, st);
    mtp_prepared(m, state, s, hidden, T, int(segs.size()), st, cache_only);
    if (s.prompt && xb::mode) { xb::finish(st); completed_head(); }
}
#line 2281
static void mtp_forward(const Model& m, State& state, Scratch& s, const bf16* hidden, const int* toks, int pos0, int T, cudaStream_t st) {
    mtp_forward(m, state, s, hidden, std::vector<SegIn>{{state.cur, toks, T, pos0}}, st);
}

// Logits gathered from all GPUs are laid out [W][T][VL]; element i of row t is at seg i/VL.
__device__ __forceinline__ float glogit(const float* g, int t, int T, int VLn, int i) {
    return g[((size_t)(i / VLn) * T + t) * VLn + i % VLn];
}

// Draft-head training data: top-20 of one target logits row (bf16-rounded, as the sampler sees them) and
// its log-sum-exp. out: ids [20] int32, logits [20] fp32, lse fp32 (164 bytes per row). One block per row.
constexpr int DK = 20;
__global__ void k_top20(const float* __restrict__ g, int T, int VLn, char* __restrict__ out) {
    const int t = blockIdx.x;
    __shared__ float sv[256 * DK]; __shared__ int si[256 * DK]; __shared__ float sh[32];
    float v[DK]; int id[DK];
#pragma unroll
    for (int k = 0; k < DK; k++) { v[k] = -INFINITY; id[k] = -1; }
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < VOCAB; i += blockDim.x) {
        float x = rb(glogit(g, t, T, VLn, i)); mx = fmaxf(mx, x);
        if (x > v[DK - 1]) {
            int k = DK - 1;
            while (k > 0 && v[k - 1] < x) { v[k] = v[k - 1]; id[k] = id[k - 1]; k--; }
            v[k] = x; id[k] = i;
        }
    }
    float m = warp_max(mx);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = m;
    __syncthreads();
    m = sh[0]; for (int w = 1; w < (int)blockDim.x / 32; w++) m = fmaxf(m, sh[w]);
    __syncthreads();
    float se = 0.f;
    for (int i = threadIdx.x; i < VOCAB; i += blockDim.x) se += __expf(rb(glogit(g, t, T, VLn, i)) - m);
    se = block_sum(se, sh);
#pragma unroll
    for (int k = 0; k < DK; k++) { sv[threadIdx.x * DK + k] = v[k]; si[threadIdx.x * DK + k] = id[k]; }
    __syncthreads();
    if (threadIdx.x == 0) {
        int* oi = (int*)(out + (size_t)t * 164); float* ov = (float*)(oi + DK);
        int ptr[256]; for (int j = 0; j < (int)blockDim.x; j++) ptr[j] = 0;  // per-thread lists are sorted
        for (int k = 0; k < DK; k++) {
            int bj = -1; float bv = -INFINITY; int bi = 0x7fffffff;
            for (int j = 0; j < (int)blockDim.x; j++) {
                if (ptr[j] >= DK) continue;
                float x = sv[j * DK + ptr[j]]; int xi = si[j * DK + ptr[j]];
                if (xi >= 0 && (x > bv || (x == bv && xi < bi))) { bv = x; bi = xi; bj = j; }
            }
            if (bj < 0) { oi[k] = -1; ov[k] = -INFINITY; continue; }
            oi[k] = bi; ov[k] = bv; ptr[bj]++;
        }
        ov[DK] = m + logf(se);
    }
}

// logprob statistics of one logits row (bf16-rounded logits, fp32 softmax)
__global__ void k_row_stats(const float* __restrict__ g, int t, int T, int VLn, int target, float* out /*[5]: lp_target, id1, lp1, id2, lp2*/) { pdl_enter();
    __shared__ float sv[256]; __shared__ int si[256]; __shared__ float sh[32];
    float mx = -INFINITY, b1 = -INFINITY, b2 = -INFINITY; int i1 = -1, i2 = -1;
    for (int i = threadIdx.x; i < VOCAB; i += blockDim.x) {
        float v = rb(glogit(g, t, T, VLn, i)); mx = fmaxf(mx, v);
        if (v > b1 || (v == b1 && i < i1)) { b2 = b1; i2 = i1; b1 = v; i1 = i; }
        else if (v > b2 || (v == b2 && i < i2)) { b2 = v; i2 = i; }
    }
    float m = warp_max(mx);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = m;
    __syncthreads();
    m = sh[0]; for (int w = 1; w < (int)blockDim.x / 32; w++) m = fmaxf(m, sh[w]);
    __syncthreads();
    float se = 0.f;
    for (int i = threadIdx.x; i < VOCAB; i += blockDim.x) se += __expf(rb(glogit(g, t, T, VLn, i)) - m);
    se = block_sum(se, sh);
    float lse = m + logf(se);
    __shared__ int win;
    sv[threadIdx.x] = b1; si[threadIdx.x] = i1;
    __syncthreads();
    if (threadIdx.x == 0) {
        float v1 = -INFINITY; int j1 = -1;
        for (int k = 0; k < (int)blockDim.x; k++) if (sv[k] > v1 || (sv[k] == v1 && si[k] < j1)) { v1 = sv[k]; j1 = si[k]; }
        win = j1; out[1] = j1; out[2] = v1 - lse;
        out[0] = target >= 0 ? rb(glogit(g, t, T, VLn, target)) - lse : 0.f;
    }
    __syncthreads();
    // second best: the winner's thread contributes its own second best
    bool is_win = (i1 == win);
    sv[threadIdx.x] = is_win ? b2 : b1; si[threadIdx.x] = is_win ? i2 : i1;
    __syncthreads();
    if (threadIdx.x == 0) {
        float v2 = -INFINITY; int j2 = -1;
        for (int k = 0; k < (int)blockDim.x; k++) if (sv[k] > v2 || (sv[k] == v2 && si[k] < j2)) { v2 = sv[k]; j2 = si[k]; }
        out[3] = j2; out[4] = v2 - lse;
    }
}

// Argmax of local logits rows (bf16-rounded values, lower index wins ties), one block per row:
// out[row] = {value, global index}.
__global__ void k_argmax_local(const float* __restrict__ logits, int VLn, int base, float* out) { pdl_enter();
    __shared__ float sv[1024]; __shared__ int si[1024];
    logits += (size_t)blockIdx.x * VLn; out += 2 * blockIdx.x;
    float b = -INFINITY; int bi = 0;
    for (int i = threadIdx.x; i < VLn; i += blockDim.x) { float v = rb(logits[i]); if (v > b) { b = v; bi = i; } }
    sv[threadIdx.x] = b; si[threadIdx.x] = bi;
    __syncthreads();
    for (int o = blockDim.x / 2; o; o >>= 1) {
        if (threadIdx.x < o) { float v = sv[threadIdx.x + o]; int i = si[threadIdx.x + o];
            if (v > sv[threadIdx.x] || (v == sv[threadIdx.x] && i < si[threadIdx.x])) { sv[threadIdx.x] = v; si[threadIdx.x] = i; } }
        __syncthreads();
    }
    if (threadIdx.x == 0) { out[0] = sv[0]; out[1] = (float)(si[0] + base); }
}

// Make logits rows t0 .. t0+n-1 exact where it matters: k = 1 (argmax), k = top_k (top-k sampling),
// k = 0 (whole row, e.g. top-p over the full vocabulary).
static const Model* g_model = nullptr;
// Survivor statistics (QE_LAZY_STATS): per-row counts of the previous step's passes, read at the next forward()
// (their device-to-host copies completed with that step's host synchronisation). Class 0: k = 1, class 1: k > 1.
struct HeadPend { const int* h; int c, cls; };
static std::vector<HeadPend> g_hpend; static std::vector<int> g_hsv[2];
static long g_hs_rows[2] = {0, 0}, g_hs_next = 0, g_chk_rows = 0, g_chk_tokens = 0; static double g_hs_sum[2] = {0, 0};
static void head_stats_collect() {
    if (g_hpend.empty()) return;
    for (auto& p : g_hpend)
        for (int i = 0; i < p.c; i++) { g_hs_rows[p.cls]++; g_hs_sum[p.cls] += p.h[i]; if (g_hsv[p.cls].size() < ((size_t)1 << 22)) g_hsv[p.cls].push_back(p.h[i]); }
    g_hpend.clear();
    if (g_hs_rows[0] + g_hs_rows[1] < g_hs_next) return;
    g_hs_next = g_hs_rows[0] + g_hs_rows[1] + g_lazy_stats;
    for (int c = 0; c < 2; c++) {
        if (g_hsv[c].empty()) continue;
        std::vector<int> v = g_hsv[c]; std::sort(v.begin(), v.end());
        auto q = [&](double f) { return v[std::min(v.size() - 1, (size_t)(f * v.size()))]; };
        fprintf(stderr, "rank %d lazy head %s (%d bits): rows %ld, survivors of %d: mean %.1f, median %d, p90 %d, p99 %d, max %d\n", g_rank, c ? "k>1" : "k=1",
                c ? g_lazy_bk : g_lazy_b1, g_hs_rows[c], VL(), g_hs_sum[c] / g_hs_rows[c], q(0.5), q(0.9), q(0.99), v.back());
    }
    if (g_lazy_check) fprintf(stderr, "rank %d QE_LAZY_CHECK: %ld rows and %ld selected tokens compared with the full head, no difference\n", g_rank, g_chk_rows, g_chk_tokens);
}
// Approximate logits of c rows from the 4- or 6-bit copy.
static void head_prepass(const Model& m, int bits, const bf16* x, float* y, int c, cudaStream_t st) {
    const int blocks = (VL() * 32 + 255) / 256;
    for (int m0 = 0; m0 < c; m0 += 8) {
        const int M = std::min(8, c - m0);
        const bf16* xm = x + (size_t)m0 * H; float* ym = y + (size_t)m0 * VL();
        switch (M) {
#define CASE(k) case k: if (bits == 6) pdl_launch((k_q6_rows<k>), blocks, 256, 0, st, m.head6, xm, ym, VL()); \
                        else pdl_launch((k_q4_rows<k>), blocks, 256, 0, st, m.mtp.head, xm, ym, VL()); break;
            CASE(1) CASE(2) CASE(3) CASE(4) CASE(5) CASE(6) CASE(7) CASE(8)
#undef CASE
        }
    }
}
// QE_LAZY_CHECK: rows a .. a+c-1 (final) against the full head, kept in s.chk for the selected-token checks.
static void head_check(Scratch& s, int a, int c, cudaStream_t st) {
    float* lg = s.logits + (size_t)a * VL(); float* full = s.chk + (size_t)a * VL();
    gemv(g_model->lm_head, s.u + (size_t)a * H, H, full, VL(), VL(), H, c, st);
    CK(cudaMemsetAsync(s.bad, 0, 16, st));
    k_head_check<<<(VL() + 255) / 256, 256, 0, st>>>(lg, full, VL(), VL(), c, s.thr + a, s.bad);
    int h[4]; CK(cudaMemcpyAsync(h, s.bad, 16, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
    g_chk_rows += c;
    if (h[0] || h[1]) {
        fprintf(stderr, "rank %d QE_LAZY_CHECK FAILED: %d kept logits differ from the full head, %d dropped tokens reach the threshold (e.g. row %d, local token %d)\n",
                g_rank, h[0], h[1], a + h[2], h[3]);
        exit(3);
    }
}
static void refine(Scratch& s, int t0, int n, int k, cudaStream_t st) {
    if (!s.lazy) return;
    const Model& m = *g_model;
    const int bits = k <= 0 || k > g_lazy_kmax ? 0 : (k == 1 ? g_lazy_b1 : g_lazy_bk);
    for (int i = 0; i < n;) {
        if (s.refined[t0 + i]) { i++; continue; }
        int j = i; while (j < n && !s.refined[t0 + j] && j - i < HEAD_ROWS) j++;
        const int a = t0 + i, c = j - i;
        const bf16* x = s.u + (size_t)a * H; float* lg = s.logits + (size_t)a * VL();
        if (!bits) {
            gemv(m.lm_head, x, H, lg, VL(), VL(), H, c, st);
            if (s.chk) CK(cudaMemcpyAsync(s.chk + (size_t)a * VL(), lg, (size_t)c * VL() * 4, cudaMemcpyDeviceToDevice, st));
        } else {
            const int am = 2 * k + 2, own = c * am;                       // anchors per row and rank
            const bool comm = g_world > 1 && !g_no_comm;
            const int W = comm ? g_world : 1, nx = (W * own + 7) & ~7;   // exchanged floats (multiple of 8: rx_sum)
            head_prepass(m, bits, x, lg, c, st);
            k_head_anchor<<<c, 1024, 0, st>>>(lg, VL(), VL(), am, s.uidx, s.umask, s.ucount);
            if (comm) CK(cudaMemsetAsync(s.xa, 0, (size_t)nx * 4, st));
            k_head_exact<<<std::min(64, (own + 7) / 8), 256, 0, st>>>(m.lm_head, x, s.uidx, s.umask, s.ucount, s.xa + (comm ? (size_t)g_rank * own : 0), 0, true);
            if (comm) sum_peer(s.xa, nx, st);  // each rank's part + zeros: both ranks hold every anchor
            k_head_thr<<<c, 256, 0, st>>>(s.xa, W, c, am, k, s.thr + a, s.nsurv + a, s.ucount);
            k_head_survive<<<(VL() + 255) / 256, 256, 0, st>>>(lg, VL(), VL(), c, bits == 6 ? m.lm_rn6 : m.lm_rn, s.xnorm + a, s.thr + a,
                                                               g_lazy_fault, s.uidx, s.umask, s.ucount, s.nsurv + a);
            k_head_exact<<<64, 256, 0, st>>>(m.lm_head, x, s.uidx, s.umask, s.ucount, lg, VL(), false);
            if (g_lazy_stats) {
                CK(cudaMemcpyAsync(s.h_nsurv + a, s.nsurv + a, c * 4, cudaMemcpyDeviceToHost, st));
                g_hpend.push_back({s.h_nsurv + a, c, k == 1 ? 0 : 1});
            }
            if (s.chk) head_check(s, a, c, st);
        }
        for (int q = i; q < j; q++) s.refined[t0 + q] = 1;
        i = j;
    }
}

// Mass of a draft row relative to its maximum, at temperature 1 / inv_t: the draft head's own probability
// of its argmax is 1 / mass. Only used for a single argmax draft; argmax and tie breaking are unchanged.
__global__ void k_draft_mass(const float* logits, int width, float* pair, float inv_t) {
    __shared__ float sums[256];
    float sum = 0.f;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        sum += __expf((rb(logits[i]) - pair[0]) * inv_t);
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (threadIdx.x < stride) sums[threadIdx.x] += sums[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) pair[2] = sums[0];
}

// The confidence, and the gate decisions taken from it in serve_batched (continue the chain or not, keep a
// draft or not), are computed by each rank on its own, in host arithmetic, from host[]: values that are
// bit-identical on both ranks (one ncclAllGather). The decisions are therefore the same on both ranks
// under one remaining assumption: the same host code computes them on both nodes, i.e. the same
// compiled binary (same order of operations, same contraction), the same libm (std::exp here, std::pow
// in DraftRate::best) and CPUs for which that libm takes the same path. The start-up handshake checks
// the build identifier and the glibc version; the CPUs are the two GB10 of the pair. A decision taken
// by one rank and sent to the other would cost an exchange per draft. Instead a divergence is
// detected: before every step rank 0 sends a checksum of its sequences, last tokens and drafts
// (sched_sum, serve.cuh) and the other rank stops with an error if its own differs.
static int confident_draft(Scratch& s, float& confidence, cudaStream_t st, float inv_t = 1.f) {
    refine(s, 0, 1, 1, st);
    pdl_launch(k_argmax_local, 1, 1024, 0, st, s.logits, VL(), g_rank * VL(), s.amax);
    k_draft_mass<<<1, 256, 0, st>>>(s.logits, VL(), s.amax, inv_t);
    if (g_world > 1) NC(ncclAllGather(s.amax, s.gmax, 3, ncclFloat, g_comm, st));
    float host[3 * 8];
    CK(cudaMemcpyAsync(host, g_world > 1 ? s.gmax : s.amax, 3 * sizeof(float) * g_world, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    int best = 0;
    for (int i = 3; i < 3 * g_world; i += 3)
        if (host[i] > host[best] || (host[i] == host[best] && host[i+1] < host[best+1])) best = i;
    double mass = 0;
    for (int i = 0; i < 3 * g_world; i += 3)
        mass += host[i+2] * std::exp((double(host[i]) - host[best]) * inv_t);
    confidence = mass >= 1 ? float(1 / mass) : 0.f;
    return int(host[best+1]);
}

// Greedy next tokens of rows t0 .. t0+n-1, agreed by every GPU (one exchange, one host sync).
template<bool Trace = false>
static std::vector<int> argmax_rows(Scratch& s, const float* lg, int n, cudaStream_t st);
template<bool Trace = false>
static std::vector<int> next_tokens(Scratch& s, int t0, int n, cudaStream_t st) {
    refine(s, t0, n, 1, st);
    std::vector<int> out = argmax_rows<Trace>(s, s.logits + (size_t)t0 * VL(), n, st);
    if (s.chk && s.lazy) {  // QE_LAZY_CHECK: the same selection on the full head's rows
        const std::vector<int> full = argmax_rows(s, s.chk + (size_t)t0 * VL(), n, st);
        for (int t = 0; t < n; t++)
            if (full[t] != out[t]) { fprintf(stderr, "rank %d QE_LAZY_CHECK FAILED: row %d argmax %d, full head %d\n", g_rank, t0 + t, out[t], full[t]); exit(3); }
        g_chk_tokens += n;
    }
    return out;
}
template<bool Trace>
#line 2537
static std::vector<int> argmax_rows(Scratch& s, const float* lg, int n, cudaStream_t st) {
    pdl_launch(k_argmax_local, n, 1024, 0, st, lg, VL(), g_rank * VL(), s.amax);
    if (g_world > 1) NC(ncclAllGather(s.amax, s.gmax, 2 * n, ncclFloat, g_comm, st));
    else CK(cudaMemcpyAsync(s.gmax, s.amax, 8 * n, cudaMemcpyDeviceToDevice, st));
    float h[2 * DMAX_CAP * 8]; CK(cudaMemcpyAsync(h, s.gmax, 8 * n * g_world, cudaMemcpyDeviceToHost, st));
    if constexpr (Trace) if (pass_trace::log->cur) CK(cudaEventRecord(pass_trace::log->cur->sel, st));
    CK(cudaStreamSynchronize(st));
#line 2542
    std::vector<int> out(n);
    for (int t = 0; t < n; t++) {
        float bv = h[2 * t]; int bi = (int)h[2 * t + 1];
        for (int r = 1; r < g_world; r++) {
            float v = h[(r * n + t) * 2]; int i = (int)h[(r * n + t) * 2 + 1];
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        out[t] = bi;
    }
    return out;
}
template<bool Trace = false> static int next_token(Scratch& s, int t, cudaStream_t st) { return next_tokens<Trace>(s, t, 1, st)[0]; }

#include "serve.cuh"
#include "handshake.cuh"
#include "watchdog.cuh"
#include "weight_load.cuh"
#line 2558

static std::vector<SegIn> bench_setup(const Model& m, State& state, Scratch& s, cudaStream_t st,
        const std::vector<int>& prompt, const std::vector<int>& toks, int T) {
    const int chunk = 1 + snap_depth(0);
    const int B = T <= chunk ? 1 : std::min(T, NSLOT);
    std::vector<SegIn> segs;
    if (T < 1 || T > s.T || prompt.size() + IDX_R > size_t(MAXLEN)) exit(2);
    for (int b = 0, r = 0; b < B; ++b) {
        const int n = T/B + (b < T%B);
        if (n > 1 + snap_depth(b)) {
            fprintf(stderr, "bench T=%d needs more slots or snapshots (slot %d needs %d)\n", T, b, n-1);
            exit(2);
        }
        reset_slot(state, b);
        segs.push_back({b, toks.data()+r, n});
        r += n;
    }
    for (size_t p = 0; p < prompt.size(); p += chunk)
        forward(m, state, s, prompt.data()+p, int(std::min<size_t>(chunk, prompt.size()-p)), st);
    if (g_gdn_replay) materialize_slot(state, 0, st);
    if (getenv("QE_BENCH_FILL") && atoi(getenv("QE_BENCH_FILL")))
        for (int b = 1; b < B; ++b) {
            copy_prompt(slot_bufs(state,b), slot_bufs(state,0), int(prompt.size()), st);
            state.tokens[b] = prompt;
        }
    return segs;
}

#ifdef QE_KT
// QE_BENCH_VAR="base,kt,kt+grx,kt+nocomm,...": target step cost per variant and T in one process (both ranks
// must get the same list). kt: device timestamps on, dumped per step to QE_KT_OUT/kt_r<rank>_<i><var>_T<T>.bin
// (per step: n, n x {start, end}, n x {rx publish, rx flag seen}) with the labels in .lab.
// grx: QE_GRAPH_RX=1; nocomm: QE_NO_COMM (wrong results, timing only); nopdl: QE_PDL=0; rxb1: one k_rx block.
static void kt_bench(const Model& m, State& state, Scratch& s, cudaStream_t st, const std::vector<int>& prompt,
                     const std::vector<int>& toks, const std::vector<int>& Ts, int reps) {
    std::stringstream vs(getenv("QE_BENCH_VAR")); std::string v; int vi = 0;
    const std::string dir = getenv("QE_KT_OUT") ? getenv("QE_KT_OUT") : ".";
    const bool pdl0 = g_pdl; const int rxb0 = g_rx_blocks;
    std::vector<unsigned long long> ts(2 * KT_MAX), rx(2 * KT_MAX);
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto msd = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    while (std::getline(vs, v, ',')) {
        auto has = [&](const char* k) { return v.find(k) != std::string::npos; };
        const unsigned on = has("kt") ? 1 : 0, zero = 0;
        g_fuse_moe = has("fsd") ? 3 : has("fsh") ? 2 : has("fmoe") ? 1 : 0; trim_plan = has("trim");
        g_inline_rx = has("grx"); g_no_comm = has("nocomm"); g_pdl = pdl0 && !has("nopdl"); g_rx_blocks = has("rxb1") ? 1 : rxb0;
        CK(cudaStreamSynchronize(st));
        for (auto& gl : g_graph) for (auto& g : gl) g.clear();
        CK(cudaMemcpyToSymbol(kt_on, &on, 4));
        g_kt_rec = on != 0;
        for (int T : Ts) {
            auto bs = bench_setup(m, state, s, st, prompt, toks, T);
            for (int w = 0; w < 10; w++) { forward(m, state, s, bs, st); next_tokens(s, 0, T, st); }
            if (has("chain")) {  // draft chain of T links as served (greedy picks, host round trip per link), and one MTP link on the GPU alone
                const int pos = (int)prompt.size() + 16; std::vector<int> d;
                cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
                for (int w = 0; w < 5; w++) { forward(m, state, s, toks.data(), 1, st); draft_chain(m, state, s, 0, pos, T, d, st); }
                double tc = 0, tg = 0; float g1 = 0;
                for (int r = 0; r < reps; r++) {
                    forward(m, state, s, toks.data(), 1, st); next_tokens(s, 0, 1, st);
                    auto a = now(); draft_chain(m, state, s, 0, pos, T, d, st); auto b = now(); tc += msd(a, b);
                    CK(cudaEventRecord(e0, st)); mtp_forward(m, state, s, s.mhin, &d.back(), pos, 1, st); CK(cudaEventRecord(e1, st));
                    CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&g1, e0, e1)); tg += g1;
                    next_token(s, 0, st);
                }
                double th = 0;  // the MTP's 4-bit head alone (one row), as launched at the end of mtp_layers
                for (int r = 0; r < reps; r++) {
                    const int blocks = (m.mtp.head.rows * 32 + 255) / 256;
                    CK(cudaEventRecord(e0, st)); pdl_launch((k_q4_rows<1>), blocks, 256, 0, st, m.mtp.head, s.u, s.logits, VL()); CK(cudaEventRecord(e1, st));
                    CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&g1, e0, e1)); th += g1;
                }
                fprintf(stderr, "rank %d var %d %s K=%d: chain %.3f ms (first pick + K-1 links), one MTP link on the GPU %.3f ms, its 4-bit head alone %.3f ms\n",
                        g_rank, vi, v.c_str(), T, tc / reps, tg / reps, th / reps);
                CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
                continue;
            }
            FILE* f = nullptr;
            if (on) {
                char p[512]; snprintf(p, sizeof p, "%s/kt_r%d_%d%s_T%d.bin", dir.c_str(), g_rank, vi, v.c_str(), T); f = fopen(p, "wb");
                snprintf(p, sizeof p, "%s/kt_r%d_%d%s_T%d.lab", dir.c_str(), g_rank, vi, v.c_str(), T);
                if (FILE* l = fopen(p, "w")) { for (auto& x : g_kt_labv[T]) fprintf(l, "%s %d\n", x.name, x.layer); fclose(l); }
            }
            double tf = 0, tn = 0, tmin = 1e9; unsigned n = 0; g_kt_prep = g_kt_replay = 0;
            for (int r = 0; r < reps; r++) {
                if (on) CK(cudaMemcpyToSymbol(kt_n, &zero, 4));
                auto a = now(); forward(m, state, s, bs, st); auto b = now(); next_tokens(s, 0, T, st); auto c = now();
                tf += msd(a, b); tn += msd(b, c); tmin = std::min(tmin, msd(a, c));
                if (on && f) {
                    CK(cudaMemcpyFromSymbol(&n, kt_n, 4)); n = std::min(n, KT_MAX);
                    CK(cudaMemcpyFromSymbol(ts.data(), kt_ts, (size_t)n * 16)); CK(cudaMemcpyFromSymbol(rx.data(), kt_rx, (size_t)n * 16));
                    fwrite(&n, 4, 1, f); fwrite(ts.data(), 16, n, f); fwrite(rx.data(), 16, n, f);
                }
            }
            if (f) fclose(f);
            fprintf(stderr, "rank %d var %d %s T=%d: %.3f ms/step (min %.3f; enqueue %.3f = prepare %.3f + replay %.3f; wait+select %.3f), kernels %u, labels %zu, segments %zu\n",
                    g_rank, vi, v.c_str(), T, (tf + tn) / reps, tmin, tf / reps, g_kt_prep / reps, g_kt_replay / reps, tn / reps, n, g_kt_labv[T].size(), g_graph[target_graph(T, lazy_rows(T) ? 1 : 0)][T].size());
        }
        vi++;
    }
}
#endif

static std::vector<int> read_tokens(const char* path) {
    std::vector<int> v; std::ifstream f(path); int x; while (f >> x) v.push_back(x); return v;
}

static void predecode(Model& m) {
    if (!g_dense_bf16) return;
    size_t bytes = 0;
    auto dec = [&](PW& W) {
        if (!W.rows || W.dec) return;
        const size_t n = (size_t)W.rows * W.K; bf16* p; CK(cudaMalloc(&p, n * 2)); bytes += n * 2;
        k_x12_decode<<<(unsigned)((n / 8 + 255) / 256), 256>>>(W, reinterpret_cast<uint4*>(p)); CK(cudaGetLastError());
        W.dec = p;
    };
    for (int l = 0; l < NL; l++) {
        LayerW& w = m.L[l];
        dec(w.ahc.down); dec(w.ahc.up); dec(w.mhc.down); dec(w.mhc.up);
        if (w.full) { dec(w.qvk); dec(w.o); } else { dec(w.gin); dec(w.out); }
        dec(w.router); dec(w.sgu); dec(w.sdown);
        if (pf_own && g_world == 2) { dec(w.peer_gu); dec(w.peer_down); }
    }
    dec(m.final_hc.down); dec(m.final_hc.up); dec(m.ple.key); dec(m.ple.val);
    CK(cudaDeviceSynchronize());
    fprintf(stderr, "rank %d: dense prompt matrices decoded to bf16: %.2f GB\n", g_rank, bytes / 1e9);
}
int main(int argc, char** argv) {
    if (argc >= 3 && std::string(argv[1]) == "ncclid") {  // exacta ncclid FILE
        ncclUniqueId id; NC(ncclGetUniqueId(&id));
        FILE* f = fopen(argv[2], "wb"); fwrite(&id, sizeof(id), 1, f); fclose(f);
        return 0;
    }
    std::string mode = argc > 1 ? argv[1] : ""; boot::mark("before main"); if (standby::on && (mode != "serve" || !getenv("QE_WORLD") || atoi(getenv("QE_WORLD")) != 2 || getenv("QE_NCCL_ID"))) { fprintf(stderr, "QE_STANDBY=1 needs serve, two ranks and the control connection (no QE_NCCL_ID)\n"); return 2; }
    if (argc < 3 || (mode != "serve" && argc < 4)) {
        fprintf(stderr, "usage: exacta serve MODEL_DIR | score|bench|spec|generate MODEL_DIR TOKENS [N] [K]\n"
                        "serve: QE_PASS_POUR=0|1|2 (off, pack long prompts, check), QE_PASS_POUR_FAULT=0..3\n"
                        "env: QE_WORLD, QE_RANK, QE_NCCL_ID, QE_CTRL_HOST, QE_CTRL_PORT, QE_MAX_CONTEXT\n");
        return 1;
    }
    if (mode == "serve" || mode == "spec" || mode == "generate") pass_trace::configure();
#line 2696
    signal(SIGPIPE, SIG_IGN);  // a peer or a front that went away: write() fails with a message instead of a silent kill
    if (getenv("QENGINE_NO_GRAPHS")) g_use_graphs = false;
    if (getenv("QE_WORLD")) g_world = atoi(getenv("QE_WORLD"));
    if (getenv("QE_RANK")) g_rank = atoi(getenv("QE_RANK"));
    if (getenv("QE_NO_COMM")) g_no_comm = true;
    if (getenv("QE_GEMV_ROWS")) g_gemv_rows = atoi(getenv("QE_GEMV_ROWS"));
    if (getenv("QE_PARITY_ROWS")) g_parity_rows = atoi(getenv("QE_PARITY_ROWS"));
    if (getenv("QE_BALANCE")) g_balance = atoi(getenv("QE_BALANCE")) != 0;
    if (getenv("QE_PROMPT_PARITY_ROWS")) g_prompt_parity_rows = atoi(getenv("QE_PROMPT_PARITY_ROWS"));
    if (getenv("QE_GEMM_ROWS")) g_gemm_rows = atoi(getenv("QE_GEMM_ROWS"));
    if (getenv("QE_PROMPT_OWN")) g_prompt_own = atoi(getenv("QE_PROMPT_OWN")) != 0;
    if (getenv("QE_PROMPT_XOWN")) g_prompt_xown = atoi(getenv("QE_PROMPT_XOWN"));
    if (getenv("QE_EXCHANGE")) g_exchange = atoi(getenv("QE_EXCHANGE")) != 0;
    if (getenv("QE_PREFETCH_MB")) g_pf_bytes = (size_t)atof(getenv("QE_PREFETCH_MB")) * (1u << 20);
    g_lazy_head = mode == "serve";  // default on when serving (measured and checked there), off in the offline modes
    if (getenv("QE_LAZY_HEAD")) {
        const int v = atoi(getenv("QE_LAZY_HEAD"));
        g_lazy_head = v != 0; if (v == 4) g_lazy_bk = 4; if (v == 6) g_lazy_b1 = 6;
    }
    if (mode == "score") g_lazy_head = false;  // scoring needs every logit
    if (getenv("QE_LAZY_MAXROWS")) g_lazy_maxrows = std::max(0, atoi(getenv("QE_LAZY_MAXROWS")));
    if (getenv("QE_LAZY_KMAX")) g_lazy_kmax = std::max(1, std::min((HEAD_AM - 2) / 2, atoi(getenv("QE_LAZY_KMAX"))));
    if (getenv("QE_LAZY_CHECK")) g_lazy_check = g_lazy_head ? atoi(getenv("QE_LAZY_CHECK")) : 0;
    if (getenv("QE_LAZY_STATS")) g_lazy_stats = g_lazy_head ? atol(getenv("QE_LAZY_STATS")) : 0;
    g_lazy_on = g_lazy_head;
    {
        auto num = [](const char* key, int dflt, int lo, int hi) {
            const char* e = getenv(key); if (!e || !*e) return dflt;
            char* end; const long v = strtol(e, &end, 10);
            if (*end || v < lo || v > hi) { fprintf(stderr, "%s must be %d..%d\n", key, lo, hi); exit(2); }
            return int(v);
        };
        g_lw = num("QE_LAZY_WIDE", 0, 0, 2); g_lw_min = num("QE_LAZY_WIDE_MIN", 64, 33, LW_MAX);
        g_lw_cap = num("QE_LAZY_WIDE_CAP", 16384, 1, 124160); g_lw_fault = num("QE_LAZY_WIDE_FAULT", 0, 0, 3);
        if (g_lw_fault && g_lw != 2) { fprintf(stderr, "QE_LAZY_WIDE_FAULT needs QE_LAZY_WIDE=2\n"); exit(2); }
        if (mode != "serve") g_lw = 0;
    }
    if (getenv("QE_HEAD_COUNT")) {
        g_head_count = std::max(0, atoi(getenv("QE_HEAD_COUNT")));
        if (getenv("QE_HEAD_COUNT_MIN")) g_head_count_min = std::max(1, atoi(getenv("QE_HEAD_COUNT_MIN")));
        if (getenv("QE_HEAD_COUNT_WIDEN")) g_head_count_f = (float)atof(getenv("QE_HEAD_COUNT_WIDEN"));
        if (g_head_count && (!g_lazy_head || g_lazy_bk != 6 || !(g_head_count_f >= 1.f))) {
            fprintf(stderr, "QE_HEAD_COUNT needs the 6-bit copy of the head (QE_LAZY_HEAD=1 or 6) and QE_HEAD_COUNT_WIDEN >= 1\n"); return 2;
        }
    }
#line 2721
    if (getenv("QE_ADAPTIVE")) g_adaptive = atoi(getenv("QE_ADAPTIVE")) != 0;
    if (getenv("QE_KCOST")) sscanf(getenv("QE_KCOST"), "%lf,%lf", &g_kc0, &g_kc1);
    if (getenv("QE_ATT_EXACT")) g_att_exact = atoi(getenv("QE_ATT_EXACT"));
    if (getenv("QE_SPLIT_ATTN")) g_split_attn = atoi(getenv("QE_SPLIT_ATTN")) != 0;
    if (getenv("QE_AUX_LAYERS")) sscanf(getenv("QE_AUX_LAYERS"), "%d,%d", &g_aux_l[0], &g_aux_l[1]);
    if (getenv("QE_MAX_CONTEXT")) MAXLEN = (atoi(getenv("QE_MAX_CONTEXT")) + 1023) / 1024 * 1024;
    g_prof = getenv("QE_PROF") ? atoi(getenv("QE_PROF")) : 0;
    if (g_prof >= 2) g_use_graphs = false;
    if (getenv("QE_SLOTS")) NSLOT = std::max(1, std::min(BMAX, atoi(getenv("QE_SLOTS"))));
    if (mode == "serve") {
        if (const char* d = getenv("QE_SNAP_DYN")) {
            if (strcmp(d, "0") && strcmp(d, "1")) {
                fprintf(stderr, "QE_SNAP_DYN must be 0 or 1\n"); return 2;
            }
            g_snap_dyn = g_sat_mtp && *d == '1';
        }
        const char* v = getenv("QE_ROW_POLICY");
        if (v && strcmp(v, "0") && strcmp(v, "1") && strcmp(v, "3") &&
            strcmp(v, "4") && strcmp(v, "5") && strcmp(v, "6") && strcmp(v, "7") &&
            strcmp(v, "8") && strcmp(v, "9")) {
            fprintf(stderr, "QE_ROW_POLICY must be 0, 1, 3, 4, 5, 6, 7, 8 or 9\n"); return 2;
        }
        g_row_policy = v ? *v - '0' : 9;  // default 9: marginal-throughput rows (dc87)
        if (marginal_rows() && !getenv("QE_SNAP_DYN")) g_snap_dyn = true;
        // Default 4 (dcY6), only where it was measured: this policy, three drafts, prompts read in v14. QE_ROW_FEW=0: the rule of before.
        if (!getenv("QE_ROW_FEW")) g_row_few = g_row_policy == 9 && g_sat_mtp == 3 && g_draft_depth == 3 && !g_v15 ? 4 : 0;
        if (g_row_policy == 6) {
            const char* p = getenv("QE_ROW_PROMOTE");
            if (p && strcmp(p, "0") && strcmp(p, "1")) {
                fprintf(stderr, "QE_ROW_PROMOTE must be 0 or 1\n"); return 2;
            }
            // Legacy PROMOTE=0 inherits policy 0's configured draft depth.
            // In dynamic mode retain its selector but cap proposals at one.
            if (g_snap_dyn && p && *p == '0') g_draft_depth = 1;
            g_row_ewma = !p || *p == '1';
            g_row_policy = g_row_ewma ? 5 : 0;
        }
        // A sole survivor can occupy any slot. Respect explicit snapshot limits.
        if ((g_row_policy || g_draft_depth != g_sat_mtp) && g_sat_mtp == 3 && !getenv("QE_SAT_SNAP")) {
            g_sat_snap = 4;
            g_snap_layout = -g_sat_snap;
        }
        if (split_snaps()) g_snap_layout = 1;  // g_sat_snap remains the logical cap
    }
    if (g_sat_mtp && (mode == "serve" || mode == "spec")) {
        // With the policy on, reserve for the largest candidate. An explicit limit still wins.
        g_sat_rows = g_row_policy ? 192 : 96;
        if (const char* v = getenv("QE_SAT_MTP_ROWS")) {
            char* end;
            const long r = strtol(v, &end, 10);
            if (!*v || *end || r < 0 || r > DMAX_CAP) {
                fprintf(stderr, "QE_SAT_MTP_ROWS must be 0..%d\n", DMAX_CAP); return 2;
            }
            g_sat_rows = (int)r;
        }
        if (g_sat_rows) {
            NSLOT = std::min(NSLOT, g_sat_rows);  // reserve one target row per admitted slot
            if (g_parity_rows > 1 && g_parity_rows <= g_sat_rows) {
                fprintf(stderr, "Unset QE_PARITY_ROWS for row-invariant decode\n"); return 2;
            }
        }
    }
    if (g_row_policy) {
        if (!g_sat_rows) {
            fprintf(stderr, "QE_ROW_POLICY requires positive QE_SAT_MTP and QE_SAT_MTP_ROWS\n"); return 2;
        }
        init_row_policy();
    }
    if (mode == "serve") swap_config();
    if (g_row_few && g_row_policy != 9 && mode == "serve") { fprintf(stderr, "QE_ROW_FEW needs QE_ROW_POLICY=9\n"); return 2; }
    if (mode == "serve") {
        const char* v = getenv("QE_ROW_REPEAT");
        if (v && strcmp(v, "0") && strcmp(v, "1")) { fprintf(stderr, "QE_ROW_REPEAT must be 0 or 1\n"); return 2; }
        g_row_repeat = v && *v == '1';
        if (g_row_repeat && !g_row_few) { fprintf(stderr, "QE_ROW_REPEAT=1 needs QE_ROW_FEW above 0: that rule chooses its drafts\n"); return 2; }
    }
    if ((g_row_exact || g_row_scale) && !marginal_rows())
        fprintf(stderr, "rank %d warning QE_ROW_EXACT and QE_ROW_SCALE inactive: only row policies 7, 8 and 9 read these costs\n", g_rank);
    if (mode == "serve" && !g_sat_rows && g_sat_mtp && NSLOT * (1 + g_draft_depth) > DMAX) {
        fprintf(stderr, "Set QE_SAT_MTP_ROWS=256 to bound this batch\n"); return 2;
    }
    if (g_mtp_chain1 && (mode != "serve" || !chain1_enabled()))
        fprintf(stderr, "rank %d warning QE_MTP_CHAIN1 inactive: need serve TP2 with communication, "
                "QE_ROW_POLICY=0, SAT_MTP and effective depth 3, SAT_MTP_ROWS>1\n", g_rank);
    g_seg_grid = NSLOT;
    NSPEC = std::max(1, std::min(NSLOT, getenv("QE_SPEC_SLOTS") ? atoi(getenv("QE_SPEC_SLOTS")) : 8));
    if (g_sat_mtp) {
        NSPEC = std::min(NSLOT, 8);
        if (g_qdraft || g_coupled) {
            fprintf(stderr, "QE_SAT_MTP requires QE_SAMPLED_DRAFTS=0 QE_COUPLED_DRAFTS=0\n"); return 2;
        }
    }
    {
        const int entries = g_snap_layout < 0 ? -g_snap_layout : g_snap_layout && NSLOT > 8 ? g_snap_layout : SNAPS;
        const char* why = gdn_defer_refused(g_gdn_defer, g_gdn_replay != 0, g_rec_check, g_gdnd_fault, g_gdnd_check != 0,
                                            g_sat_mtp || NSLOT <= NSPEC, entries, gdn_snap_pitch(), size_t(VH())*128*128);
        if (why && defaults::given_up(g_rank, "QE_GDN_DEFER", why)) { g_gdn_defer = 0; g_gdn_defer_on = false; }
        else if (why) { fprintf(stderr, "QE_GDN_DEFER=%d refused: %s\n", g_gdn_defer, why); return 2; }
    }
    g_cs_prio = tail_option("QE_CS_PRIO", 0, 0, 1);
    if (rec_fault && g_pf_rec_fill != 2) {
        fprintf(stderr, "QE_PF_REC_FILL_FAULT needs QE_PF_REC_FILL=2\n");
        return 2;
    }
#line 2809
    if (!tail_config()) return 2; defaults::say(g_rank); if (const char* why = ple::refused()) { if (defaults::given_up(g_rank, "QE_PLE_HALF", why)) ple::halves.mode = 0; if (ple::refused() && defaults::given_up(g_rank, "QE_PLE_TILES", why)) ple::tiles.mode = ple::halves.mode = 0; } if (const char* why = mtp_half::refused()) if (defaults::given_up(g_rank, "QE_MTP_HALF", why)) mtp_half::trial.mode = 0; if (const char* why = ple::refused() ? ple::refused() : mtp_half::refused()) { fprintf(stderr, "rank %d refused: %s\n", g_rank, why); return 2; } idle_options(); if (const char* why = v15_refused(mode)) { fprintf(stderr, "rank %d refused: QE_V15 needs %s\n", g_rank, why); return 2; }
    boot::mark("settings"); CK(cudaSetDevice(0)); boot::mark("CUDA"); const wl::Options wo = wl::options(); x12_audit.on = wo.build; if (wo.on() && g_world != 2) { fprintf(stderr, "QE_WEIGHTS_IMAGE and QE_WEIGHTS_BUILD need two ranks\n"); return 2; }
    x12::block_rank = g_rank;
    if (!xb::option("QE_XOWN_BALANCE_MIN", xb::minimum, 0, x12::max_rows) ||
        !xb::option("QE_XOWN_BALANCE_FAULT", xb::fault, 0, 3)) return 2;
    if (mode == "serve" || mode == "spec") {
        int n = prefill_chunk();
        if (n > MAXT) xb::cap = std::max(std::min(n, pf_apart ? x12::max_rows : 8192),
                                         mode == "serve" && n >= 1024 ? pack_rows() : 0);
    } else if (mode == "score" || mode == "dump") {
        int n = getenv("QE_SCORE_CHUNK") ? atoi(getenv("QE_SCORE_CHUNK")) : mode == "dump" ? 512 : MAXT;
        if (mode == "dump" || n > MAXT) xb::cap = n;
    }
    if (const char* why = xb::refused(xb::mode)) {
        fprintf(stderr, "rank %d refused: QE_XOWN_BALANCE %s\n", g_rank, why); return 2;
    }
    if (!xb::option("QE_PF_SUM_FIRST_FAULT", sf::fault, 0, 6)) return 2;
    if (const char* why = sf::refused(sf::mode, g_pf_rfuse, xb::mode)) {
        fprintf(stderr, "rank %d refused: QE_PF_SUM_FIRST %s\n", g_rank, why); return 2;
    }
#line 2812
    block_config();
    if (g_moe_ilv == 3 && g_simt_moe != 11) {
        fprintf(stderr,"QE_MOE_ILV=3 requires QE_SIMT_MOE=11\n");
        return 2;
    }
    hc_parts_config(); wave_init(); router_split_init(); if (g_moe_ilv) moe_ilv_init(g_moe_ilv); if (!moe_plan_init(moe_plan_blocker(), g_hot_path, moe_plan_reach())) return 2;
    if (g_simt_hc) init_simt_hc();
    if (g_wide_rows > WG_BASE && g_fuse_up && (g_hc_pair == 2 || g_hc_pair == 4)) {
        cudaFuncAttributes a{};
        auto pair4 = (g_fold16 & 1) ? k_hc_up_mix_pair<4, true> : k_hc_up_mix_pair<4>;
        CK(cudaFuncGetAttributes(&a, g_hc_pair == 4 ? pair4 : k_hc_up_mix_pair<2>));
        fprintf(stderr, "rank %d: HC pair %d, %d registers/thread, %zu local bytes/thread\n",
                g_rank, g_hc_pair, a.numRegs, a.localSizeBytes);
    }
    if (g_world > 1) {
        // QE_HC_ROWS uses g_comm and g_comm2 on different streams: implicit launch order avoids a cross-comm deadlock
        // (NCCL >= 2.26). Set before any NCCL call; an explicit NCCL_LAUNCH_ORDER_IMPLICIT in the environment wins.
        if (g_hc_rows) setenv("NCCL_LAUNCH_ORDER_IMPLICIT", "1", 0);
        // Rank 0 creates the id (its process hosts the NCCL bootstrap root) and writes it to QE_NCCL_ID;
        // the other ranks wait for that file (the launcher copies it to them).
        ncclUniqueId id;
        const char* path = getenv("QE_NCCL_ID");
        if (!path) {  // no shared file: exchange the id over the control connection (services on each node)
            boot::mark("kernel tables"); if (standby::on) standby::arm(g_rank); g_ctrl = control_connect(); if (standby::on) { ctrl_keepalive(g_ctrl); standby::connected(g_ctrl); }
            if (g_rank == 0) { NC(ncclGetUniqueId(&id)); write_all(g_ctrl, std::string((const char*)&id, sizeof(id))); }
            else read_exact(g_ctrl, &id, sizeof(id));
        } else if (g_rank == 0) {
            NC(ncclGetUniqueId(&id));
            std::string tmp = std::string(path) + ".tmp";
            FILE* f = fopen(tmp.c_str(), "wb"); fwrite(&id, sizeof(id), 1, f); fclose(f);
            rename(tmp.c_str(), path);
        } else {
            FILE* f = nullptr;
            for (int i = 0; i < 600 && !f; i++) { f = fopen(path, "rb"); if (!f) usleep(100000); }
            if (!f || fread(&id, sizeof(id), 1, f) != 1) { fprintf(stderr, "cannot read QE_NCCL_ID\n"); return 1; }
            fclose(f);
        }
        boot::mark("wait for the other rank"); NC(ncclCommInitRank(&g_comm, g_world, id, g_rank)); boot::mark("NCCL");
        fprintf(stderr, "rank %d/%d: NCCL ready\n", g_rank, g_world);
        // QE_RDMA (default on; 0: NCCL exchanges only). rx_init never exits: when either rank cannot set the
        // exchange up or its self-test fails, both ranks agree to stay on NCCL (g_rx false on both).
        const bool rdma_requested = g_world == 2 && (!getenv("QE_RDMA") || atoi(getenv("QE_RDMA")) != 0);
        // Before anything else is exchanged: same build, same protocol, same settings on both ranks, or no start.
        hs_check(argc, argv, rdma_requested); boot::mark("handshake"); if (wo.on()) { wl::negotiate(wo, argv[2]); boot::mark("weight image accepted"); } if (standby::on) { standby_link_check(); standby::wait(); boot::mark("standby"); }
        if (rdma_requested) rx_init(); if (g_rails == 2 && !g_rx) fprintf(stderr, "rank %d QE_RDMA_RAILS HAS NO EFFECT: no direct exchange\n", g_rank); if (!moe_plan_exchange(g_rx)) { fflush(stderr); _exit(2); } boot::mark("RDMA");
        // From here on a rank whose peer disappears exits instead of waiting for ever (watchdog.cuh).
        watchdog_start();
    }
    if (mode == "comm") {  // exchange latency only: exacta comm X X [reps]
        cudaStream_t cs; CK(cudaStreamCreate(&cs));
        int reps = argc > 4 ? atoi(argv[4]) : 2000;
        float* buf; CK(cudaMalloc(&buf, 1 << 22)); CK(cudaMemset(buf, 0, 1 << 22));
        if (g_rx) {  // RDMA exchange: correctness (own + peer) then latency
            for (size_t n : {2048ul, 6144ul, 16384ul, 65536ul}) {
                std::vector<float> h(n), r(n);
                for (int it = 0; it < 20; it++) {
                    for (size_t i = 0; i < n; i++) h[i] = (float)((i * 7 + it * 13 + g_rank * 1000003) % 9973) * 0.37f;
                    CK(cudaMemcpy(buf, h.data(), n * 4, cudaMemcpyHostToDevice));
                    rx_sum(buf, n, cs); CK(cudaStreamSynchronize(cs));
                    CK(cudaMemcpy(r.data(), buf, n * 4, cudaMemcpyDeviceToHost));
                    size_t bad = 0;
                    for (size_t i = 0; i < n; i++) {  // volatile: no host fma contraction of the expected sum
                        volatile float o = (float)((i * 7 + it * 13 + (1 - g_rank) * 1000003) % 9973) * 0.37f;
                        volatile float ex = h[i] + o;
                        if (r[i] != ex) bad++;
                    }
                    if (bad) { rails_verdict();
                        fprintf(stderr, "rank %d rdma check n=%zu it=%d: %zu wrong\n", g_rank, n, it, bad);
                        int shown = 0;
                        for (size_t i = 0; i < n && shown < 6; i++) {
                            float o = (float)((i * 7 + it * 13 + (1 - g_rank) * 1000003) % 9973) * 0.37f;
                            if (r[i] != h[i] + o) { fprintf(stderr, "  i=%zu got %g own %g peer %g (got-own %g)\n", i, r[i], h[i], o, r[i] - h[i]); shown++; }
                        }
                        float* rbh = g_rx_rb + (size_t)(g_rx_seq % RX_SLOTS) * RX_SLOT_FLOATS;
                        size_t bad2 = 0;
                        for (size_t i = 0; i < n; i++) { float o = (float)((i * 7 + it * 13 + (1 - g_rank) * 1000003) % 9973) * 0.37f; if (rbh[i] != o) bad2++; }
                        fprintf(stderr, "  host view of the receive slot now: %zu wrong\n", bad2);
                        _exit(1);
                    }
                }
                for (int w = 0; w < 50; w++) rx_sum(buf, n, cs);
                CK(cudaStreamSynchronize(cs));
                auto c0 = std::chrono::steady_clock::now();
                for (int rr = 0; rr < reps; rr++) rx_sum(buf, n, cs);
                CK(cudaStreamSynchronize(cs));
                double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - c0).count() / reps;
                fprintf(stderr, "rank %d rdma exchange %zu floats: correct, %.1f us%s\n", g_rank, n, us, rails_check ? " (with QE_RDMA_RAILS_CHECK=1: not a measurement)" : "");
            } rails_bench(buf, cs, reps);
        } if (const int bad = rails_end()) { fflush(stderr); _exit(bad); }
        for (size_t n : {2048ul, 4096ul, 8192ul, 16384ul, 32768ul, 65536ul}) {
            for (int graph = 0; graph < 3; graph++) {
                if (graph == 2) {  // one exchange with the peer + local sum (one network hop)
                    float* rb = buf + (1 << 19);
                    auto ex = [&] {
                        NC(ncclGroupStart());
                        NC(ncclSend(buf, n, ncclFloat, 1 - g_rank, g_comm, cs)); NC(ncclRecv(rb, n, ncclFloat, 1 - g_rank, g_comm, cs));
                        NC(ncclGroupEnd());
                        k_add_f32<<<(n + 255) / 256, 256, 0, cs>>>(buf, rb, n);
                    };
                    for (int w = 0; w < 50; w++) ex();
                    CK(cudaStreamSynchronize(cs));
                    auto c0 = std::chrono::steady_clock::now();
                    for (int r = 0; r < reps; r++) ex();
                    CK(cudaStreamSynchronize(cs));
                    double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - c0).count() / reps;
                    if (g_rank == 0) fprintf(stderr, "exchange %zu floats (send/recv + add): %.1f us\n", n, us);
                    continue;
                }
                cudaGraphExec_t ge = nullptr;
                if (graph) {  // 40 exchanges captured in one graph, as in a decoding step
                    cudaGraph_t g; CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeRelaxed));
                    for (int i = 0; i < 40; i++) NC(ncclAllReduce(buf, buf, n, ncclFloat, ncclSum, g_comm, cs));
                    CK(cudaStreamEndCapture(cs, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
                }
                for (int w = 0; w < 50; w++) NC(ncclAllReduce(buf, buf, n, ncclFloat, ncclSum, g_comm, cs));
                CK(cudaStreamSynchronize(cs));
                auto c0 = std::chrono::steady_clock::now();
                int count = 0;
                for (int r = 0; r < reps / 40; r++) {
                    if (graph) { CK(cudaGraphLaunch(ge, cs)); count += 40; }
                    else for (int i = 0; i < 40; i++) { NC(ncclAllReduce(buf, buf, n, ncclFloat, ncclSum, g_comm, cs)); count++; }
                }
                CK(cudaStreamSynchronize(cs));
                double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - c0).count() / count;
                if (g_rank == 0) fprintf(stderr, "allreduce %zu floats (%s): %.1f us\n", n, graph ? "graph" : "stream", us);
            }
        }
        fflush(stderr); _exit(0);
    }
    auto t0 = std::chrono::steady_clock::now();
    if (getenv("QE_LOAD_THREADS")) g_load_threads = std::max(1, std::min(16, atoi(getenv("QE_LOAD_THREADS"))));
    g_load_sum = getenv("QE_LOAD_SUM") && atoi(getenv("QE_LOAD_SUM")) == 1;
    std::optional<st::Checkpoint> ck; if (!wo.from_image()) ck.emplace(argv[2]);
    if (const char* mw = ck ? getenv("QE_MTP_WEIGHTS") : nullptr) {  // draft head only: drafts are verified, the output is the target's
        ck->overlay(mw, "mtp.");
        fprintf(stderr, "draft head weights from %s\n", mw);
    }
    boot::mark("checkpoint opened"); Model m = ck ? load_model(*ck) : wl::load(wo); if (wo.build || wo.check == 2) { x12_audit.on = false; const int rc = wo.build ? wl::build(m, wo, argv[2]) : wl::compare(m, wo); g_wd_stop = true; boot::mark(wo.build ? "image written" : "image compared"); boot::report(g_rank); fflush(stderr); _exit(rc); }
    g_model = &m;
    if (x12::g_pf_heavy || g_hot_path) {
        fprintf(stderr, "rank %d QE_PF_HEAVY min=%d matrices=%zu rows=%llu max_left=%d\n",
                g_rank, x12::heavy_min, x12::heavy_map.size(), x12::heavy_selected, x12::heavy_left);
        // Rows kept apart, per kind of matrix: total, most in one matrix. More than a few rows per layer: the limit is too low.
        // Experts and HC are listed too, but only the dense prompt launches use the rows (heavy_dense).
        struct Kind { const char* name; unsigned long long rows = 0; int most = 0, in = 0; };
        Kind k[] = {{"gdn_in"},{"gdn_out"},{"att_in"},{"att_out"},{"router"},{"shared_up"},{"shared_down"},{"experts_up"},{"experts_down"},{"hc_down"},{"hc_up"}};
        auto count = [&](Kind& q, const PW& w) {
            auto it = w.rp ? x12::heavy_map.find(w.rp) : x12::heavy_map.end();
            if (it != x12::heavy_map.end()) { q.rows += it->second.second; q.most = std::max(q.most, it->second.second); ++q.in; }
        };
        for (int l = 0; l < NL; ++l) {
            const LayerW& w = m.L[l];
            if (w.full) { count(k[2], w.qvk); count(k[3], w.o); } else { count(k[0], w.gin); count(k[1], w.out); }
            count(k[4], w.router); count(k[5], w.sgu); count(k[6], w.sdown); count(k[7], w.gu); count(k[8], w.down);
            for (const HCW* h : {&w.ahc, &w.mhc}) { count(k[9], h->down); count(k[10], h->up); }
        }
        std::string line;
        for (const Kind& q : k) { char b[96]; snprintf(b, sizeof b, " %s=%llu/%d/%d", q.name, q.rows, q.in, q.most); line += b; }
        fprintf(stderr, "rank %d QE_PF_HEAVY rows/matrices/most:%s\n", g_rank, line.c_str());
    }
#line 2954
    // Identify attention inputs by packed weights, including copies of PW in common passes.
    if (x12::g_pf_store || g_hot_path) {
        for (int l = 0; l < NL; ++l) {
            const auto& w = m.L[l];
            const PW& in = w.full ? w.qvk : w.gin;
            x12::store_inputs.emplace(in.sm);
        }
        x12::store_inputs.emplace(m.mtp.L.qvk.sm);
    }
    predecode(m); if (g_mtp_kv || g_hot_path) m.mtp.kv = mtp_kv_copy(m.mtp.L.qvk); v15_prepare(m); boot::mark("weights ready");
    Scratch s = make_scratch();
    if (g_mtp_head1 && ((mode == "serve" && g_sat_rows == 1) ||
            (mode != "serve" && mode != "spec" && !(mode == "bench" && !getenv("QE_GEMM_BENCH")))))
        fprintf(stderr, "rank %d warning QE_MTP_HEAD1 inactive without decode draft logits\n", g_rank);
    if (g_head1_fault && g_mtp_head1 != 2) { fprintf(stderr, "QE_MTP_HEAD1_FAULT needs QE_MTP_HEAD1=2\n"); return 2; } if (g_mtp_head1 == 2) head1_save = dalloc<unsigned>(size_t(BMAX)*VOCAB);
    fuse_check_alloc(); pad_init(s); hc_parts_start(m, s);
    CK(cudaDeviceSynchronize());
    fprintf(stderr, "rank %d: x12 packed %.2f G weights, %zu escapes (%.4f %%)\n", g_rank, g_x12_weights / 1e9, g_x12_escapes, 100.0 * g_x12_escapes / std::max<size_t>(g_x12_weights, 1));
    if (ck) fprintf(stderr, "rank %d: load: copies from the checkpoint %.1f s, x12 packing %.1f s (%d threads), device copies %.1f s, PLE heads %.1f s\n", g_rank, g_ld_copy, g_ld_pack, g_load_threads, g_ld_dev, g_ld_ple);
    if (g_load_sum && ck) fprintf(stderr, "rank %d: packed weights checksum %016llx, PLE heads %016llx\n", g_rank, (unsigned long long)g_load_hash, (unsigned long long)g_ple_hash);
    fprintf(stderr, "rank %d: loaded in %.1f s, %.1f GB on device\n", g_rank,
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), g_dev_bytes / 1e9);
    cudaStream_t st; CK(cudaStreamCreate(&st));
    boot::mark("decode memory"); agree(true, st); boot::mark("wait for the other rank's weights");  // every rank loaded (rank 1 reads the checkpoint over the network and can finish later)
    if (g_hc_decode && g_world == 2 && g_rx && !g_no_comm) {
        // The last sgu row is replicated, but pack() chooses a window per shard.
        // Same checkpoint + same escape positions imply the same ordered gate dot.
        constexpr int N = NL * (H / 2);
        uint8_t* d;
        CK(cudaMalloc(&d, 2 * N));
        uint8_t* mine = d + g_rank * N;
        for (int l = 0; l < NL; ++l) {
            const PW& w = m.L[l].sgu;
            CK(cudaMemcpyAsync(mine + l * (H / 2), w.nb + (w.rows - 1) * (H / 2),
                               H / 2, cudaMemcpyDeviceToDevice, st));
        }
        NC(ncclAllGather(mine, d, N, ncclUint8, g_comm, st));
        std::vector<uint8_t> h(2 * N);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(h.data(), d, 2 * N, cudaMemcpyDeviceToHost));
        CK(cudaFree(d));
        for (int i = 0; i < N; ++i) for (int mask : {15, 240})
            if (((h[i] & mask) == mask) != ((h[i + N] & mask) == mask)) g_hc_decode = false;
        fprintf(stderr, "rank %d: QE_HC_DECODE %s\n", g_rank, g_hc_decode ? "ready" : "off (gate escapes differ)");
    }
    if (g_world > 1) fprintf(stderr, "rank %d: all %d ranks loaded\n", g_rank, g_world);
    // Prompt chunks of QE_PREFILL_CHUNK tokens (default 8192) through the tensor-core GEMMs; 0 or <= 8 keeps
    // the decode kernels for prompts too.
    const int PC = prefill_chunk();
    Scratch pf;
    if ((mode == "serve" || mode == "spec") && PC > MAXT) {
        if (mode == "serve" && PC >= 1024) g_pack_cap = pack_rows();
        const int chunk = std::min(PC, pf_apart ? x12::max_rows : 8192);
        pf = make_scratch(std::max(chunk, g_pack_cap), MAXT, true);
        pf.T = chunk;  // only PromptPack's view can use the extra capacity
        g_pf = &pf;
    }

    if (pour_fault && pour != 2) { fprintf(stderr, "QE_PASS_POUR_FAULT needs QE_PASS_POUR=2\n"); _exit(2); }
    if (!g_rank && g_join_fault && g_join_end != 2) { fprintf(stderr, "QE_JOIN_END_FAULT needs QE_JOIN_END=2\n"); _exit(2); } if (!g_rank) if (const char* why = series_refused(g_decide_end, g_series_max, g_series_step, g_join_end, g_series_live, g_series_split, g_common_pass, g_skip_mid, pf_late, pf_comm2)) if (defaults::given_up(0, "QE_SERIES_MAX", why)) g_decide_end = g_series_max = g_series_split = 0; else { fprintf(stderr, "rank 0 refused: %s %s\n", g_series_max ? "QE_SERIES_MAX" : "QE_DECIDE_END", why); fflush(stderr); _exit(2); }
    if (g_pass_shorts) if (const char* why = pass_short_refused(g_pass_shorts, g_common_pass)) if (defaults::given_up(g_rank, "QE_PASS_SHORT", why)) g_pass_shorts = 0;
    if (g_pass_join_short || pour || g_pass_shorts) if (const char* why = pour && g_ctrl < 0 ? "needs rank control" : short_refused(g_common_pass, g_skip_mid, pf_late, pf_comm2)) {
        if (g_pass_shorts && defaults::given_up(g_rank, "QE_PASS_SHORT", why)) g_pass_shorts = 0;
        if (pour && defaults::given_up(g_rank, "QE_PASS_POUR", why)) pour = 0;
        if (g_pass_join_short && defaults::given_up(g_rank, "QE_PASS_JOIN_SHORT", why)) g_pass_join_short = 0;
    }
    if (pour && g_ctrl < 0) { fprintf(stderr, "QE_PASS_POUR needs rank control\n"); _exit(2); }
    if (const char* why = pass_short_refused(g_pass_shorts, g_common_pass)) { fprintf(stderr, "rank %d refused: %s\n", g_rank, why); fflush(stderr); _exit(2); }
    if (g_pass_join_short || pour || (g_pass_shorts && mode == "serve")) if (const char* why = short_refused(g_common_pass, g_skip_mid, pf_late, pf_comm2)) {
        fprintf(stderr, "rank %d refused: %s %s\n", g_rank, pour ? "QE_PASS_POUR" : g_pass_shorts ? "QE_PASS_SHORT" : "QE_PASS_JOIN_SHORT", why); fflush(stderr);
        if (g_world > 1) _exit(2);  // NCCL is up: leaving main could wait for the peer
        return 2;
    }
    xown_ready(st); boot::mark("prompt memory");
    if (mode == "serve") {
        if (pass_trace::period) g_served = serve<true>(m, s, st);
        else g_served = serve<false>(m, s, st);
#line 2999
    } else if (mode == "score") {
        // file: one sequence per line ("name id id id ..."); output (rank 0): name pos target lp id1 lp1 id2 lp2
        std::ifstream f(argv[3]); std::string line;
        float* dout; CK(cudaMalloc(&dout, 5 * 4));
        // QE_SCORE_CHUNK > 8 scores through the prompt (tensor-core GEMM) path
        const int SC = getenv("QE_SCORE_CHUNK") ? atoi(getenv("QE_SCORE_CHUNK")) : MAXT;
        Scratch sc = SC > MAXT ? make_scratch(SC, SC, true) : s;
        State state = make_state();
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            std::vector<int> toks; std::string name; { std::istringstream is(line); is >> name; int x; while (is >> x) toks.push_back(x); }
            reset_state(state);
            for (size_t p0 = 0, Tn = 0; p0 < toks.size(); p0 += Tn) {
                int T = prompt_rows((int)(toks.size() - p0), SC); Tn = T;
                forward(m, state, sc, toks.data() + p0, T, st);
                const float* g = sc.logits;
                if (g_world > 1) { NC(ncclAllGather(sc.logits, sc.glog, (size_t)T * VL(), ncclFloat, g_comm, st)); g = sc.glog; }
                if (g_rank != 0) continue;
                for (int t = 0; t < T; t++) {
                    size_t p = p0 + t;
                    int target = p + 1 < toks.size() ? toks[p + 1] : -1;
                    if (target < 0) continue;
                    k_row_stats<<<1, 256, 0, st>>>(g, t, T, VL(), target, dout);
                    float o[5]; CK(cudaMemcpyAsync(o, dout, 20, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st));
                    printf("%s %zu %d %.5f %d %.5f %d %.5f\n", name.c_str(), p + 1, target, o[0], (int)o[1], o[2], (int)o[3], o[4]);
                }
            }
            CK(cudaStreamSynchronize(st));
            fflush(stdout);
        }
    } else if (mode == "dump") {
        // Draft-head training data. file: one sequence per line ("name id id ..."); argv[4]: output prefix.
        // rank 0 writes PREFIX.hid (target hidden state rows fed to the MTP head, bf16 [rows][4*2048]),
        // PREFIX.top (k_top20 of the target's logits at each row) and PREFIX.idx ("name first_row rows").
        std::ifstream f(argv[3]); std::string line, pre = argc > 4 ? argv[4] : "dump";
        const int SC = getenv("QE_SCORE_CHUNK") ? atoi(getenv("QE_SCORE_CHUNK")) : 512;
        Scratch sc = make_scratch(SC, SC, true);
        State state = make_state();
        FILE *fh = nullptr, *ft = nullptr, *fi = nullptr, *fa = nullptr;
        std::vector<uint16_t> ha(sc.aux ? (size_t)2 * SC * H : 0), hai(ha.size());
        if (g_rank == 0 && sc.aux) fa = fopen((pre + ".aux").c_str(), "wb");  // [rows][2][H] bf16
        if (g_rank == 0) { fh = fopen((pre + ".hid").c_str(), "wb"); ft = fopen((pre + ".top").c_str(), "wb"); fi = fopen((pre + ".idx").c_str(), "w"); }
        char* dtop; CK(cudaMalloc(&dtop, (size_t)SC * 164));
        std::vector<char> htop((size_t)SC * 164); std::vector<uint16_t> hh((size_t)SC * HH);
        long rows = 0; int nseq = 0; auto t0 = std::chrono::steady_clock::now();
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            std::vector<int> toks; std::string name; { std::istringstream is(line); is >> name; int x; while (is >> x) toks.push_back(x); }
            if ((int)toks.size() > MAXLEN) toks.resize(MAXLEN);
            reset_state(state);
            for (size_t p0 = 0, Tn = 0; p0 < toks.size(); p0 += Tn) {
                int T = prompt_rows((int)(toks.size() - p0), SC); Tn = T;
                forward(m, state, sc, toks.data() + p0, T, st);
                const float* g = sc.logits;
                if (g_world > 1) { NC(ncclAllGather(sc.logits, sc.glog, (size_t)T * VL(), ncclFloat, g_comm, st)); g = sc.glog; }
                if (g_rank != 0) continue;
                k_top20<<<T, 256, 0, st>>>(g, T, VL(), dtop);
                CK(cudaMemcpyAsync(htop.data(), dtop, (size_t)T * 164, cudaMemcpyDeviceToHost, st));
                CK(cudaMemcpyAsync(hh.data(), sc.S, (size_t)T * HH * 2, cudaMemcpyDeviceToHost, st));
                if (fa) CK(cudaMemcpyAsync(ha.data(), sc.aux, (size_t)2 * SC * H * 2, cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                fwrite(hh.data(), 2, (size_t)T * HH, fh); fwrite(htop.data(), 1, (size_t)T * 164, ft);
                if (fa) {
                    for (int t = 0; t < T; t++) for (int a = 0; a < 2; a++)
                        memcpy(&hai[((size_t)t * 2 + a) * H], &ha[((size_t)a * SC + t) * H], H * 2);
                    fwrite(hai.data(), 2, (size_t)T * 2 * H, fa);
                }
            }
            CK(cudaStreamSynchronize(st));
            if (g_rank == 0) {
                fprintf(fi, "%s %ld %zu\n", name.c_str(), rows, toks.size()); rows += toks.size(); nseq++;
                if (nseq % 100 == 0) {
                    fflush(fh); fflush(ft); fflush(fi); if (fa) fflush(fa);
                    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    fprintf(stderr, "dump: %d sequences, %ld rows, %.0f rows/s\n", nseq, rows, rows / sec);
                }
            }
        }
        if (g_rank == 0) { fclose(fh); fclose(ft); fclose(fi); if (fa) fclose(fa); fprintf(stderr, "dump done: %d sequences, %ld rows\n", nseq, rows); }
    } else if (mode == "bench" && getenv("QE_GEMM_BENCH")) {
        // Dense matrices of a prompt chunk: tensor-core GEMM against GEMV, T rows (local, no exchange)
        const int T = atoi(getenv("QE_GEMM_BENCH"));
        bf16* xb = dalloc<bf16>((size_t)T * 8192); float* yb = dalloc<float>((size_t)T * 16384);
        k_rope_table<<<1, 32>>>(xb, 1);  // any non-zero input
        {  // pseudo-random bf16 activations in [-1, 1) (deterministic), so the bit comparison below sees real sums
            std::vector<uint16_t> hx((size_t)T * 8192); uint32_t r = 12345;
            for (auto& v : hx) { r = r * 1664525u + 1013904223u; float f = ((r >> 8) * (1.f / 16777216.f)) * 2.f - 1.f; uint32_t u; memcpy(&u, &f, 4); v = (uint16_t)(u >> 16); }
            CK(cudaMemcpy(xb, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        }
        // each matrix type over every layer that has it (cold: the set is far larger than L2)
        using Get = const PW& (*)(const LayerW&);
        struct MT { const char* n; Get g; int kind; };  // kind 0: every layer, 1: GDN, 2: QSA
        std::vector<MT> mats = {{"hc.down", [](const LayerW& w) -> const PW& { return w.ahc.down; }, 0},
            {"hc.up", [](const LayerW& w) -> const PW& { return w.ahc.up; }, 0},
            {"gdn.in", [](const LayerW& w) -> const PW& { return w.gin; }, 1}, {"gdn.out", [](const LayerW& w) -> const PW& { return w.out; }, 1},
            {"qsa.in", [](const LayerW& w) -> const PW& { return w.qvk; }, 2}, {"qsa.o", [](const LayerW& w) -> const PW& { return w.o; }, 2},
            {"sh.gu", [](const LayerW& w) -> const PW& { return w.sgu; }, 0}, {"sh.down", [](const LayerW& w) -> const PW& { return w.sdown; }, 0},
            {"router", [](const LayerW& w) -> const PW& { return w.router; }, 0}};
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        for (auto& mt : mats) {
            std::vector<const PW*> ws;
            for (int l = 0; l < NL; l++) { const bool full = l % 4 == 3; if (mt.kind == 0 || (mt.kind == 1) != full) ws.push_back(&mt.g(m.L[l])); }
            double bytes = 0; for (auto* W : ws) bytes += (double)W->rows * W->K * 1.5;
            float us[3];
            for (int big = 0; big < 3; big++) {  // 0: GEMV, 1: GEMM, 2: GEMV with QE_GEMV_MC=2
                g_big_gemm = big == 1; const int mc0 = g_gemv_mc; if (big == 2) g_gemv_mc = 2;
                for (auto* W : ws) gemv(*W, xb, W->K, yb, W->rows, W->rows, W->K, T, st);
                CK(cudaEventRecord(a, st));
                for (int r = 0; r < 10; r++) for (auto* W : ws) gemv(*W, xb, W->K, yb, W->rows, W->rows, W->K, T, st);
                CK(cudaEventRecord(b, st)); CK(cudaEventSynchronize(b));
                float ms; CK(cudaEventElapsedTime(&ms, a, b)); us[big] = ms * 1000 / 10 / ws.size();
                g_gemv_mc = mc0;
            }
            g_big_gemm = false;
            long ndiff = 0;  // GEMV outputs with QE_GEMV_MC 1 and 2 compared bit for bit (every matrix of the type)
            for (auto* W : ws) {
                const size_t n = (size_t)T * W->rows; std::vector<float> h1(n), h2(n);
                const int mc0 = g_gemv_mc;
                g_gemv_mc = 1; gemv(*W, xb, W->K, yb, W->rows, W->rows, W->K, T, st); CK(cudaMemcpyAsync(h1.data(), yb, n * 4, cudaMemcpyDeviceToHost, st));
                CK(cudaMemsetAsync(yb, 0xFF, n * 4, st));
                g_gemv_mc = 2; gemv(*W, xb, W->K, yb, W->rows, W->rows, W->K, T, st); CK(cudaMemcpyAsync(h2.data(), yb, n * 4, cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st)); g_gemv_mc = mc0;
                for (size_t i = 0; i < n; i++) ndiff += memcmp(&h1[i], &h2[i], 4) != 0;
            }
            const PW& W = *ws[0];
            fprintf(stderr, "rank %d T=%d %-8s %6d x %5d (x%2zu): gemv %7.1f us (%5.0f GB/s), gemm %7.1f us (%5.0f GB/s), gemv mc2 %7.1f us (%5.0f GB/s), mc2 words differing %ld\n", g_rank, T, mt.n, W.rows, W.K, ws.size(),
                    us[0], bytes / ws.size() / us[0] / 1e3, us[1], bytes / ws.size() / us[1] / 1e3, us[2], bytes / ws.size() / us[2] / 1e3, ndiff);
        }
        CK(cudaDeviceSynchronize()); x12::block_report();
        int rc = x12::heavy_end(); fflush(stderr); exit(rc);
    } else if (mode == "bench") {
        // Step cost of the target for T = 1..MAXT tokens and of one MTP row, after the prompt.
        std::vector<int> prompt = read_tokens(argv[3]);
        State state = make_state();
        int reps = argc > 4 ? atoi(argv[4]) : 30;
        std::vector<int> toks(prompt.begin(), prompt.begin() + std::min<size_t>(DMAX, prompt.size()));  // distinct tokens (distinct experts)
        while ((int)toks.size() < DMAX) toks.push_back(1000 + 37 * (int)toks.size());
        std::vector<int> Ts;  // QE_BENCH_T="1,2,8,16" or a single value; default 1..MAXT
        if (getenv("QE_BENCH_T")) { std::stringstream ss(getenv("QE_BENCH_T")); std::string x; while (std::getline(ss, x, ',')) Ts.push_back(std::min(DMAX, atoi(x.c_str()))); }
        else for (int T = 1; T <= MAXT; T++) Ts.push_back(T);
#ifdef QE_KT
        if (getenv("QE_BENCH_VAR")) {
            kt_bench(m, state, s, st, prompt, toks, Ts, reps);
            if (g_world > 1 || x12::g_pf_fold_all) CK(cudaStreamSynchronize(st));
            x12::block_report();
            int rc = x12::heavy_end(); fflush(stderr);
            if (g_world > 1) _exit(rc);
            return rc;
        }
#endif
        for (int T : Ts) {
            auto bsegs = bench_setup(m, state, s, st, prompt, toks, T);
            auto bstep = [&] { forward(m, state, s, bsegs, st); next_tokens(s, 0, T, st); };
            for (int w = 0; w < 3; w++) bstep();
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; r++) bstep();
            double msv = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
            fprintf(stderr, "rank %d target T=%d: %.2f ms/step\n", g_rank, T, msv);
        }
        for (int w = 0; w < 3; w++) { mtp_forward(m, state, s, s.S, toks.data(), 100, 1, st); next_tokens(s, 0, 1, st); }
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; r++) { mtp_forward(m, state, s, s.S, toks.data(), 100, 1, st); next_tokens(s, 0, 1, st); }
        fprintf(stderr, "rank %d MTP T=1: %.2f ms/step\n", g_rank, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps);
    } else if (mode == "spec") {
        // Greedy decoding with MTP drafts verified by the target (output = the target's greedy sequence).
        std::vector<int> prompt = read_tokens(argv[3]);
        int N = argc > 4 ? atoi(argv[4]) : 128;
        int K = argc > 5 ? atoi(argv[5]) : 2;
        if (K < 1 || K + 1 > MAXT) { fprintf(stderr, "drafts per step must be 1..%d\n", MAXT - 1); return 1; }
        State state = make_state();
        GenStats gs;
        auto gen = &generate_spec<false>;
        if (pass_trace::period) {
            pass_trace::log = new pass_trace::Log;
            gen = &generate_spec<true>;
        }
        std::vector<int> out = gen(m, state, s, prompt, N, K, st, gs, [](const int*, int) {},
                                   [] { return false; }, nullptr, SampleParams{0.f, 0, 1.f, 0});
        double sec = gs.decode_ms / 1000;
        if (g_rank == 0) { for (int t : out) printf("%d ", t); printf("\n"); }
        long steps = std::max(1L, gs.steps);
        fprintf(stderr, "rank %d spec K=%d: %zu tokens in %.3f s = %.2f tok/s, %ld steps, %.3f tokens/step, acceptance %.1f %%\n",
                g_rank, K, out.size() - 1, sec, (out.size() - 1) / sec, gs.steps, (double)(out.size() - 1) / steps,
                100.0 * gs.accepted / (steps * K));
        fprintf(stderr, "rank %d prefill %zu tokens: %.1f ms\n", g_rank, prompt.size(), gs.prefill_ms);
        fprintf(stderr, "rank %d per step: verify %.2f ms, MTP on accepted rows %.2f ms, draft chain %.2f ms\n", g_rank, gs.tv / steps, gs.tm / steps, gs.tc / steps);
    } else if (mode == "generate") {
        std::vector<int> prompt = read_tokens(argv[3]);
        int N = argc > 4 ? atoi(argv[4]) : 128;
        State state = make_state();
        if (pass_trace::period) pass_trace::log = new pass_trace::Log;
        int last = 0;
        for (size_t p0 = 0; p0 < prompt.size(); p0 += MAXT) {
            int T = (int)std::min<size_t>(MAXT, prompt.size() - p0);
            pass_trace::prompt(st, [&] { return pass_trace::single(T); },
                [&] { forward(m, state, s, prompt.data() + p0, T, st); });
            last = T - 1;
        }
        int next = next_token(s, last, st);
        std::vector<int> out{next};
        auto g0 = std::chrono::steady_clock::now();
        std::vector<double> stamp;
        for (int i = 1; i < N; i++) {
            pass_trace::decode([&] {
                forward(m, state, s, &next, 1, st);
                next = next_token(s, 0, st);
            });
            out.push_back(next);
            stamp.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - g0).count());
        }
        for (size_t i = 49; i < stamp.size(); i += 50)
            fprintf(stderr, "rank %d tokens %zu-%zu: %.2f ms/token\n", g_rank, i - 49, i, 1000 * (stamp[i] - (i >= 50 ? stamp[i - 50] : 0)) / 50);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - g0).count();
        if (g_rank == 0) { for (int x : out) printf("%d ", x); printf("\n"); }
        fprintf(stderr, "rank %d decode: %d tokens in %.3f s = %.2f tok/s (%.2f ms/token)\n", g_rank, N - 1, sec, (N - 1) / sec, 1000 * sec / (N - 1));
    }
    g_wd_stop = true;  // the work is done: the peer may leave first
    delete pass_trace::log;
    fflush(stdout);
    if (x12::g_pf_heavy || x12::g_pf_store || x12::g_pf_fold_all) CK(cudaDeviceSynchronize());
    if (g_hot_path && mode == "serve") hot_phase();
    else { x12::block_report(); xb::report(); }
    if (sf::mode || sf::layers)
        fprintf(stderr, "rank %d QE_PF_SUM_FIRST layers=%llu exchanges=%llu words=%llu\n",
                g_rank, sf::layers, sf::exchanges, sf::words);
    if (g_pass_join_short || g_common_run.short_joined || g_common_run.short_left)
        fprintf(stderr, "rank %d PASS_JOIN_SHORT short_joined=%llu short_left=%llu\n",
                g_rank, g_common_run.short_joined, g_common_run.short_left);
    if (att_rows_batches) fprintf(stderr, "rank %d QE_PF_ATT_ROWS batches=%llu words=%llu\n", g_rank, att_rows_batches, att_rows_words);
    if (g_rx_split || g_rx_split_sums) fprintf(stderr, "rank %d QE_RX_SPLIT=%d sums=%llu packets=%llu\n", g_rank, g_rx_split, g_rx_split_sums, g_rx_split_packets);
    if (pour) fprintf(stderr, "rank %d PASS_POUR prompts_cut=%llu passes_saved=%lld\n", g_rank, pour_cut, pour_saved);
    if (pf_ahead || ahead_q || ahead_v)
        fprintf(stderr, "rank %d QE_PF_ATT_AHEAD qk=%llu pv=%llu words=%llu\n", g_rank, ahead_q, ahead_v, ahead_words);
    const int verdict = std::max({g_served, v15_report() ? 3 : 0, gdn_defer_end(), hc_parts_end(), moe_plan_end(), wave_end(), tail_end(), x12::block_end(),
        retile::stripes.end(), retile::tall.end(), retile::wide.end(), topk2::end(), ple::tiles.end(), ple::halves.end(), mtp_half::end(), pf_segs_end(), mtp_kv_end(), join_end_report(), series_report(), short_report(), pass_short_end(), rails_end(),
        check_end(g_rank, "PASS_POUR", pour == 2, pour_words, pour_checked == pour_cut ? "" : "split prompts", pour_fault, pour_applied),
        check_end(g_rank, "PF_ATT_AHEAD", pf_ahead == 2 || ahead_fault, ahead_words, "", ahead_fault, ahead_applied),
        check_end(g_rank, "PF_ATT_ROWS", pf_attn3 == 2 && pf_att_rows != 256, att_rows_words, "", att_rows_fault, att_rows_batches != 0),
        check_end(g_rank, "PF_SUM_FIRST", sf::mode == 2, sf::words, "", sf::fault, sf::layers != 0),
        check_end(g_rank, "XOWN_BALANCE", xb::ref || xb::fault, xb::words,
                  xb::balanced ? "" : "balanced layers", xb::fault, xb::applied), swap_end(), router_end(), head1_end()});  // a check that proved nothing is not a success
    if (g_world > 1) { CK(cudaStreamSynchronize(st)); sparse_counts.flush(); fflush(stderr); _exit(verdict); }  // NCCL teardown can block on the peer
    return verdict;
}

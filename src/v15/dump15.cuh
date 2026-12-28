// QE_V15_DUMP=folder: inputs and outputs of the v15 operations of a few layers, for a reference written from the contract alone.
// <folder>/r<rank>.idx, one line per array:  call operation layer field plan rows width bytes offset r0,r1,...   (rows kept of the operation)
// <folder>/r<rank>.bin: the arrays, raw, one after the other. plan: rows of the piece as the contract counts them (L of 3.2).
// The weights are not written: the reference reads the checkpoint. Meaning of each operation: spec/v15/releves.md.
#pragma once
__global__ void k15_sigma14(float* out) { const int i = blockIdx.x * 256 + threadIdx.x; out[i] = sigmoidf_(b2f(__ushort_as_bfloat16(static_cast<unsigned short>(i)))); }
namespace dump15 {
static FILE *idx, *bin; static size_t at, arrays; static int call, last, calls;  // calls: those with arrays
static void counted() { arrays++; if (call != last) { last = call; calls++; } }
static std::map<const void*, std::pair<std::string, int>> names;  // packed weights -> matrix, layer
static std::map<std::string, int> seen;
static bool layer(int l) { return l == 0 || l == 3 || l == NL / 2 - 1 || l == NL / 2 || l == NL - 1 || l == NL - 2; }
static int plan(int T) { return x12::tail_plan ? x12::tail_plan : T; }
static bool open(const std::string& op, int l, int T, int most) {  // a few times per operation, layer and plan
    if (!idx || !layer(l)) return false;
    if (++seen[op + "." + std::to_string(l) + "." + std::to_string(plan(T))] > most) return false;
    if ((op == "recurrence" || op == "attention") && ++seen[op + "." + std::to_string(l)] > 8) return false;  // whole states and caches: 20 MB each at 1,024 rows
    CK(cudaDeviceSynchronize()); ++call; return true;
}
static std::vector<int> sample(int n, int most) {
    std::vector<int> r; if (n <= most) { for (int i = 0; i < n; i++) r.push_back(i); return r; }
    for (int i = 0; i < most; i++) { const int v = i + 1 == most ? n - 1 : int((long long)i * n / most) + (i ? (i * 7) % std::max(1, n / most) : 0); if (r.empty() || v > r.back()) r.push_back(v); }
    return r;
}
template <class P> static void put(const char* op, int l, const char* field, const P* p, int T, size_t ld, size_t width, const std::vector<int>& rows) {
    std::vector<char> h(width * sizeof(P));
    fprintf(idx, "%d %s %d %s %d %zu %zu %zu %zu ", call, op, l, field, plan(T), rows.size(), width, sizeof(P), at);
    for (size_t i = 0; i < rows.size(); i++) fprintf(idx, "%s%d", i ? "," : "", rows[i]);
    fprintf(idx, "\n"); counted();
    for (int r : rows) { CK(cudaMemcpy(h.data(), p + size_t(r) * ld, h.size(), cudaMemcpyDeviceToHost)); if (fwrite(h.data(), 1, h.size(), bin) != h.size()) { fprintf(stderr, "QE_V15_DUMP: write failed\n"); _exit(3); } at += h.size(); }
    fflush(idx); fflush(bin);
}
static void host_ints(const char* op, int l, const char* field, int T, const std::vector<int>& v) {
    fprintf(idx, "%d %s %d %s %d 1 %zu 4 %zu 0\n", call, op, l, field, plan(T), v.size(), at); counted();
    if (fwrite(v.data(), 4, v.size(), bin) != v.size()) { fprintf(stderr, "QE_V15_DUMP: write failed\n"); _exit(3); } at += v.size() * 4; fflush(idx); fflush(bin);
}
static void dense(const PW& W, const bf16* x, int ldx, const void* y, int ldy, int T, int elem, cudaStream_t) {
    const auto it = names.find(W.sm); if (it == names.end()) return;
    const char* op = it->second.first.c_str(); const int l = it->second.second;
    if (!open(op, l, T, 3)) return;
    const auto r = sample(T, 12); put(op, l, "x", x, T, ldx, W.K, r);
    if (elem == 2) put(op, l, "y", static_cast<const bf16*>(y), T, ldy, W.rows, r); else put(op, l, "y", static_cast<const float*>(y), T, ldy, W.rows, r);
}
static void experts(const PW& W, const bf16* X, const void* Y, int rows, int kl, bool down, const int* start, const int* list, int elem, int T) {
    const auto it = names.find(W.sm); if (it == names.end()) return;
    const char* op = it->second.first.c_str(); const int l = it->second.second;
    if (!open(op, l, T, 2)) return;
    std::vector<int> s(257); CK(cudaMemcpy(s.data(), start, 257 * 4, cudaMemcpyDeviceToHost));
    std::vector<int> all(s[256]); if (all.empty()) return; CK(cudaMemcpy(all.data(), list, all.size() * 4, cudaMemcpyDeviceToHost));
    std::vector<int> e, n, xr, yr;
    for (int b : sample(int(all.size()), 40)) { const int k = int(std::upper_bound(s.begin(), s.end(), b) - s.begin()) - 1; e.push_back(k); n.push_back(s[k + 1] - s[k]); xr.push_back(down ? all[b] : all[b] / kl); yr.push_back(all[b]); }
    host_ints(op, l, "expert", T, e); host_ints(op, l, "count", T, n); put(op, l, "x", X, T, W.K, W.K, xr);
    if (elem == 2) put(op, l, "y", static_cast<const bf16*>(Y), T, rows, rows, yr); else put(op, l, "y", static_cast<const float*>(Y), T, rows, rows, yr);
}
static bool end() {  // the end of the server: what the files must hold
    if (!idx) return false;
    const bool bad = ferror(idx) || ferror(bin) || fclose(idx) || fclose(bin); idx = nullptr;
    fprintf(stderr, "rank %d V15_DUMP END calls=%d arrays=%zu bytes=%zu%s\n", g_rank, calls, arrays, at, bad ? " write FAILED" : ""); return bad;
}
}  // namespace dump15
static void v15_dump_mix(const HCW& w, const Scratch& s, int T, int L) {  // end of the mixer: w.up on low, then the mix of v14. L: rows of the whole piece, 0 = as launched
    if (!g_v15_dump) return;
    struct Plan { int saved = x12::tail_plan; ~Plan() { x12::tail_plan = saved; } } plan; if (L) x12::tail_plan = L;
    const auto it = dump15::names.find(w.up.sm); if (it == dump15::names.end() || !dump15::open(it->second.first, it->second.second, T, 3)) return;
    const auto r = dump15::sample(T, 12); const char* op = it->second.first.c_str(); const int l = it->second.second;
    dump15::put(op, l, "low", s.low, T, HC_R, HC_R, r); dump15::put(op, l, "xn", s.xn, T, HH, HH, r); dump15::put(op, l, "u", s.u, T, H, H, r);
}
static bool g_v15_dump_rec = false;
static void v15_dump_state(int l, const char* when, State& state, Scratch& s, int T, cudaStream_t) {
    if (!g_v15_dump) return;
    const bool before = when[1] == '0';
    if (before) g_v15_dump_rec = dump15::open("recurrence", l, T, 2);
    if (!g_v15_dump_rec) return;
    CK(cudaDeviceSynchronize());
    std::vector<int> seg(3 * BMAX), use; CK(cudaMemcpy(seg.data(), s.seg, seg.size() * 4, cudaMemcpyDeviceToHost));
    for (int b = 0; b < BMAX; b++) if (seg[3 * b + 1] > 0) use.insert(use.end(), &seg[3 * b], &seg[3 * b] + 3);
    if (before) dump15::host_ints("recurrence", l, "segments", T, use);  // first row, rows, slot
    std::vector<int> slots; for (size_t i = 0; i < use.size(); i += 3) slots.push_back(use[i + 2]);
    const size_t n = size_t(VH()) * 128 * 128; dump15::put("recurrence", l, when, state.gdn[l], T, n, n, slots);
}
template <class P> static void v15_dump_rows(int l, const char* field, const P* p, int T, size_t width) {
    if (!g_v15_dump || !g_v15_dump_rec) return;
    std::vector<int> all(T); for (int i = 0; i < T; i++) all[i] = i;
    dump15::put("recurrence", l, field, p, T, width, width, all);
}
static void v15_dump_attention(int l, State& state, Scratch& s, int T, int LD, int maxV) {  // rows of the first row's sequence only
    if (!g_v15_dump || !dump15::open("attention", l, T, 2)) return;
    std::vector<int> pos(T), slot(T, 0), r, p, all; CK(cudaMemcpy(pos.data(), s.pos, T * 4, cudaMemcpyDeviceToHost)); if (s.slot) CK(cudaMemcpy(slot.data(), s.slot, T * 4, cudaMemcpyDeviceToHost));
    int most = 0; for (int t : dump15::sample(T, 6)) if (slot[t] == slot[0]) { r.push_back(t); p.push_back(pos[t]); most = std::max(most, pos[t]); }
    dump15::host_ints("attention", l, "position", T, p);
    dump15::put("attention", l, "q", s.qbuf, T, QH() * 256, QH() * 256, r); dump15::put("attention", l, "gate", s.gate, T, LD, QH() * 512, r);
    dump15::put("attention", l, "groups", s.isel, T, IDX_KBLK, IDX_KBLK, r); dump15::put("attention", l, "scores", s.isc, T, maxV, (most + 1) / IDX_R, r);
    dump15::put("attention", l, "out", s.attn, T, QH() * 256, QH() * 256, r);
    const size_t row = size_t(NKV()) * 512; dump15::put("attention", l, "kv", state.kv[l] + size_t(slot[0]) * MAXLEN * row, T, 0, (most + 1) * row, {0});
}
static void v15_dump_start(const Model& m) {
    if (!g_v15_dump) return;
    const std::string at = std::string(g_v15_dump) + "/r" + std::to_string(g_rank);
    dump15::idx = fopen((at + ".idx").c_str(), "w"); dump15::bin = fopen((at + ".bin").c_str(), "wb");
    if (!dump15::idx || !dump15::bin) { fprintf(stderr, "QE_V15_DUMP: cannot write in %s\n", g_v15_dump); exit(2); }
    for (int l = 0; l < NL; l++) {
        const LayerW& w = v15_layers[l]; auto n = [&](const PW& p, const char* k) { if (p.rows) dump15::names[p.sm] = {k, l}; };
        n(w.ahc.down, "attn_hc_down"); n(w.ahc.up, "attn_hc_up"); n(w.mhc.down, "mlp_hc_down"); n(w.mhc.up, "mlp_hc_up"); n(w.router, "router"); n(w.sgu, "shared_up"); n(w.sdown, "shared_down");
        n(w.peer_gu, "peer_shared_up"); n(w.peer_down, "peer_shared_down"); n(w.gu, "experts_up"); n(w.down, "experts_down");
        if (w.full) { n(w.qvk, "qsa_in"); n(w.o, "qsa_out"); } else { n(w.gin, "gdn_in"); n(w.out, "gdn_out"); }
    }
    std::vector<float> t(65536);  // sigma of v14 for the 65,536 BF16 words
    float* d; CK(cudaMalloc(&d, t.size() * 4)); k15_sigma14<<<256, 256>>>(d); CK(cudaGetLastError()); CK(cudaMemcpy(t.data(), d, t.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaFree(d));
    if (FILE* f = fopen((at + ".sigma14").c_str(), "wb")) { fwrite(t.data(), 4, t.size(), f); fclose(f); }
    x12::tap_dense = dump15::dense; x12::tap_experts = dump15::experts;
}

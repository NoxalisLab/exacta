// QE_V15_CHECK=1: after the warm-up, every kernel that puts escaped weights in their place, the indexer, the attention and the recurrence, against the CPU reference
// ref/dots.hpp, with the real weights of all the layers and inputs drawn at random. Nothing of the kernels is used on the CPU side: a
// row of weights is rebuilt from the v14 format. "seen": the same words computed without their escapes that come out different.
#pragma once
#include "ref/attention.hpp"
#include "ref/gdn.hpp"

namespace check15 {
using W16 = uint16_t;
using ULL = unsigned long long;
struct Sum { ULL words = 0, wrong = 0, seen = 0, escapes = 0; };
static std::map<std::string, Sum> sums;
static std::vector<W16> X;  // 1,024 x 8,192 inputs, read with any width
static bf16* dX;
static char* dY;
constexpr size_t YB = size_t(1024) * 8 * 2048 * 4;
static unsigned rnd() { static unsigned long long s = 20261224; s = s * 6364136223846793005ull + 1442695040888963407ull; return unsigned(s >> 33); }
static float normal() { float a = 0; for (int i = 0; i < 6; i++) a += float(rnd() % 65536) / 65536 - .5f; return a * 1.4f; }

template <class T> static std::vector<T> host(const T* p, size_t n) { std::vector<T> v(n); if (n) CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
struct Row { std::vector<W16> w, bare; int escapes; };
static Row weights(const PW& W, const std::vector<int>& rp, int r) {
    auto sm = host(W.sm + size_t(r) * W.K, W.K); auto nb = host(W.nb + size_t(r) * W.K / 2, W.K / 2); auto es = host(W.es + rp[r], rp[r + 1] - rp[r]);
    Row o{std::vector<W16>(W.K), {}, int(es.size())};
    for (int k = 0; k < W.K; k++) { const int n = nb[k / 2] >> (4 * (k & 1)) & 15; o.w[k] = n == 15 ? 0 : W16((sm[k] & 128) << 8 | (sm[k] & 127) | (W.base + n) << 7); }
    o.bare = o.w;
    for (uint32_t e : es) o.w[e >> 16] = W16(e);
    return o;
}
static std::vector<int> pick(const std::vector<int>& rp, int from, int rows, int most, int any) {  // rows with the most escapes, then others
    std::vector<int> r(rows), o; for (int i = 0; i < rows; i++) r[i] = from + i;
    std::partial_sort(r.begin(), r.begin() + most, r.end(), [&](int a, int b) { return rp[a + 1] - rp[a] > rp[b + 1] - rp[b]; });
    o.assign(r.begin(), r.begin() + most); for (int i = 0; i < any; i++) o.push_back(from + int(rnd() % rows));
    return o;
}
static float product(const W16* x, const W16* w, int K, int slices) {  // slices as the launch plan of v14 cuts them
    const int panels = K / 32; float a = 0;
    for (int z = 0; z < slices; z++) { const int k = z * panels / slices * 32, e = (z + 1) * panels / slices * 32; const float v = v15::chaine(x + k, w + k, e - k); a = z ? a + v : v; }
    return a;
}
template <class Out> static void compare(Sum& s, const Row& w, const W16* x, int K, int slices, Out got) {
    const float v = product(x, w.w.data(), K, slices), u = w.escapes ? product(x, w.bare.data(), K, slices) : v;
    bool same, seen;
    if constexpr (sizeof(Out) == 2) { const W16 g = __bfloat16_as_ushort(got); same = v15::r16(v) == g; seen = v15::r16(u) != v15::r16(v); }
    else { same = v15::bits(v) == v15::bits(got); seen = v15::bits(u) != v15::bits(v); }
    s.words++; s.wrong += !same; s.seen += seen; s.escapes += w.escapes;
}
template <class Out> static void dense(const char* name, const PW& today, const PW& placed, cudaStream_t st) {
    if (!placed.dec) { sums[name].wrong++; return; }
    const auto rp = host(today.rp, today.rows + 1); const auto rows = pick(rp, 0, today.rows, 8, 8);
    std::vector<Row> w; for (int r : rows) w.push_back(weights(today, rp, r));
    for (auto [T, L] : {std::pair{1024, 1024}, {512, 1024}, {400, 400}, {100, 100}, {33, 65}}) {  // rows launched, rows of the piece
        struct Plan { int saved = x12::tail_plan; Plan(int n) { x12::tail_plan = n; } ~Plan() { x12::tail_plan = saved; } } plan(L);
        CK(cudaMemsetAsync(dY, 0xff, size_t(T) * today.rows * sizeof(Out), st));
        x12_gemm_any(placed, dX, placed.K, reinterpret_cast<Out*>(dY), placed.rows, T, st); CK(cudaStreamSynchronize(st));
        const int N = today.rows <= 1024 ? 32 : today.rows <= 2048 || today.K <= 256 ? 64 : 128, M = 128;
        const int tiles = std::min(192, ((today.rows - 1) / N + 1) * ((L - 1) / M + 1)), slices = tiles >= 96 ? 1 : std::min({(192 + tiles - 1) / tiles, 16, std::max(1, today.K / 256)});
        for (int i = 0; i < (T == 1024 ? 4 : 3); i++) {
            const int t = i ? int(rnd() % T) : T - 1; const auto y = host(reinterpret_cast<const Out*>(dY) + size_t(t) * today.rows, today.rows);
            for (size_t j = 0; j < rows.size(); j++) compare(sums[name], w[j], &X[size_t(t) * today.K], today.K, slices, y[rows[j]]);
        }
    }
}
// Twelve experts share the pairs: full tiles, folded tails and short tails all appear. Up then down on the same list, as the engine.
static void experts(const PW& up0, const PW& up, const PW& down0, const PW& down, cudaStream_t st) {
    const auto ru = host(up0.rp, up0.rows + 1), rd = host(down0.rp, down0.rows + 1);
    auto& ws = x12_workspace(st);
    for (int T : {1024, 100}) {
        std::vector<int> e(256), ids(size_t(T) * 8); for (int i = 0; i < 256; i++) e[i] = i;
        std::sort(e.begin(), e.end(), [&](int a, int b) { return ru[(a + 1) * 1024] - ru[a * 1024] > ru[(b + 1) * 1024] - ru[b * 1024]; });
        for (int i = 4; i < 12; i++) std::swap(e[i], e[i + rnd() % (256 - i)]);
        for (auto& p : ids) { const int a = rnd() % 12, b = rnd() % 12; p = e[std::min(a, b)]; }  // uneven lists
        int* d; CK(cudaMalloc(&d, ids.size() * 4)); CK(cudaMemcpy(d, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
        ws.ensure(T, st);
        auto look = [&](const char* name, const PW& today, const std::vector<int>& rp, int R, bool pairs) {
            CK(cudaStreamSynchronize(st));
            for (int i = 0; i < 12; i++) {
                std::vector<int> list; for (size_t p = 0; p < ids.size(); p++) if (ids[p] == e[i]) list.push_back(int(p));
                if (list.empty()) continue;
                const auto rows = pick(rp, e[i] * R, R, 3, 3); std::vector<Row> w; for (int r : rows) w.push_back(weights(today, rp, r));
                for (int j = 0; j < 4; j++) {
                    const int p = j == 0 ? list.back() : j == 1 ? list[0] : list[rnd() % list.size()];
                    const auto y = host(reinterpret_cast<const bf16*>(dY) + size_t(p) * R, R);
                    for (size_t q = 0; q < rows.size(); q++) compare(sums[name], w[q], &X[size_t(pairs ? p : p / 8) * today.K], today.K, 1, y[rows[q] - e[i] * R]);
                }
            }
        };
        CK(cudaMemsetAsync(dY, 0xff, YB, st)); x12_moe_up(up, dX, d, reinterpret_cast<bf16*>(dY), T, 1024, 8, 0, st, ws); look("experts_up", up0, ru, 1024, false);
        CK(cudaMemsetAsync(dY, 0xff, YB, st)); x12::grouped<x12::down>(down, dX, nullptr, reinterpret_cast<bf16*>(dY), T, H, 8, 0, st, ws); look("experts_down", down0, rd, 2048, true);
        CK(cudaFree(d));
    }
}
static void mixer(const PW& up, cudaStream_t st) {  // the two one-kernel forms against the product (checked above) and the mix of v14
    constexpr int n = 512;
    bf16 *g = reinterpret_cast<bf16*>(dY), *u = g + size_t(n) * HH, *v = u + size_t(n) * H, *xn = dX;
    const bf16* low = dX + 4096;
    x12_gemm_any(up, low, HC_R, g, HH, n, st);
    k_hc_gate_mix<<<dim3(H / 256, n), 256, 0, st>>>(g, xn, u);
    for (int form = 0; form < 2; form++) {
        CK(cudaMemsetAsync(v, 0xff, size_t(n) * H * 2, st));
        if (form) k15_pf_hc2_up<<<dim3(H / 32, 4), 256, 0, st>>>(up, low, xn, v, false); else k15_hc_up_fused<<<dim3(H / 16, n / 128), 128, 0, st>>>(up, low, n, xn, v);
        CK(cudaGetLastError()); CK(cudaStreamSynchronize(st));
        const auto a = host(u, size_t(n) * H), b = host(v, size_t(n) * H); auto& s = sums[form ? "mixer_512" : "mixer"];
        for (size_t i = 0; i < a.size(); i++) { s.words++; s.wrong += __bfloat16_as_ushort(a[i]) != __bfloat16_as_ushort(b[i]); }
    }
}
static void mixer_down(const PW& today, const PW& placed, cudaStream_t st) {  // the form for 512 rows: three slices, added by the kernel after it
    float* parts = reinterpret_cast<float*>(dY); const int R = today.rows, n = 512 * R;
    CK(cudaMemsetAsync(dY, 0xff, size_t(3) * n * 4, st));
    k_pf_hc2_down<<<dim3(R > HC_R ? 5 : 4, 4, 3), 256, 0, st>>>(placed, dX, parts); CK(cudaGetLastError()); CK(cudaStreamSynchronize(st));
    const auto p = host(parts, size_t(3) * n); const auto rp = host(today.rp, R + 1);
    for (int r : pick(rp, 0, R, 8, 4)) {
        const Row w = weights(today, rp, r);
        for (int i = 0; i < 6; i++) { const size_t t = i ? rnd() % 512 : 511, at = t * R + r; float v = p[at]; v += p[n + at]; v += p[2 * n + at]; compare(sums["mixer_down_512"], w, &X[t * HH], HH, 3, v); }
    }
}
static void indexer(cudaStream_t st) {
    constexpr int n = 1000, G = 1900, V = 2048;
    std::vector<int> pos(n); for (int t = 0; t < n; t++) pos[t] = t < 9 ? 2045 + t : 2052 + int(rnd() % (4 * G - 2052));
    const W16 *q = X.data(), *kc = q + size_t(n) * 512; const bf16 *dq = dX, *dk = dX + size_t(n) * 512;
    float* score = reinterpret_cast<float*>(dY); int *sel = reinterpret_cast<int*>(score + size_t(n) * V), *dp = sel + size_t(n) * IDX_KBLK;
    CK(cudaMemsetAsync(dY, 0xff, size_t(n) * (V + IDX_KBLK) * 4, st)); CK(cudaMemcpy(dp, pos.data(), n * 4, cudaMemcpyHostToDevice));
    v15::k15_idx_score<<<dim3((G + 127) / 128, (n + 15) / 16), 128, 0, st>>>(dq, dk, score, V, G, n); CK(cudaGetLastError());
    v15::k15_idx_topk<<<n, 1024, 0, st>>>(score, dp, sel, V); CK(cudaGetLastError()); CK(cudaStreamSynchronize(st));
    for (int i = 0; i < 60; i++) {
        const int t = i < 10 ? i : i == 10 ? n - 1 : int(rnd() % n), vis = (pos[t] + 1) / IDX_R;
        const auto got = host(score + size_t(t) * V, G); const auto ids = host(sel + size_t(t) * IDX_KBLK, IDX_KBLK);
        std::vector<std::pair<float, int>> all; auto &a = sums["index_scores"], &b = sums["index_choice"];
        for (int g = 0; g < G; g++) {
            float s = 0; for (int h = 0; h < 4; h++) s = s + v15::larger(v15::chaine(q + (size_t(t) * 4 + h) * 128, kc + size_t(g) * 128, 128), 0.f);
            a.words++; a.wrong += v15::bits(s) != v15::bits(got[g]); if (g < vis) all.push_back({-s, g});
        }
        if (pos[t] + 1 <= IDX_DENSE_MAX) continue;
        std::sort(all.begin(), all.end()); std::vector<int> want; for (int j = 0; j < IDX_KBLK; j++) want.push_back(all[j].second);
        const auto best = want; std::sort(want.begin(), want.end());
        for (int j = 0; j < IDX_KBLK; j++) { b.words++; b.wrong += want[j] != ids[j]; b.seen += best[j] != want[j]; }
    }
}
// One sequence and one KV head of random keys and values; rows whose lists end at every place of a piece, dense and chosen.
static void attention(cudaStream_t st) {
    constexpr int n = 45, P = 3000, LD = 8 * 512; const int G = NKV();
    std::vector<int> pos(n), sel(size_t(n) * IDX_KBLK);
    for (int t = 0; t < n; t++) {
        pos[t] = t < 5 ? t * 16 : t < 12 ? 2040 + t * 2 : t < 20 ? 32 * t + t : 2051 + int(rnd() % (P - 2051));
        std::vector<int> g((pos[t] + 1) / IDX_R); for (size_t i = 0; i < g.size(); i++) g[i] = int(i);
        for (size_t i = 0; i + 1 < g.size(); i++) std::swap(g[i], g[i + rnd() % (g.size() - i)]);
        for (int i = 0; i < IDX_KBLK; i++) sel[size_t(t) * IDX_KBLK + i] = i < int(g.size()) ? g[i] : 0;
    }
    // q, gate, kv: slices of the random inputs
    const size_t row = size_t(G) * 512, need = size_t(P) * row; std::vector<W16> kv(need); for (auto& v : kv) v = X[rnd() % X.size()];
    bf16 *dkv, *out = reinterpret_cast<bf16*>(dY); CK(cudaMalloc(&dkv, need * 2)); CK(cudaMemcpy(dkv, kv.data(), need * 2, cudaMemcpyHostToDevice));
    int* dp; CK(cudaMalloc(&dp, (n + sel.size()) * 4)); CK(cudaMemcpy(dp, pos.data(), n * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dp + n, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice));
    const size_t at = size_t(n) * G * 8 * 256; const bf16 *dq = dX, *dg = dX + at;  // gate of head h at 512 h
    CK(cudaMemsetAsync(dY, 0xff, at * 2, st));
    v15::k15_att<2, false, 16><<<dim3(G, (n + 1) / 2), 256, 0, st>>>(dq, dkv, dp, dp + n, nullptr, MAXLEN, dg, G * LD, out, nullptr, n, 0); CK(cudaGetLastError()); CK(cudaStreamSynchronize(st));
    const auto got = host(out, at); auto& s = sums["attention"];
    for (int t = 0; t < n; t++) for (int h = 0; h < 8 * G; h += 5) {
        const int np = pos[t] + 1, L = qsa_count(np); const W16 *q = &X[(size_t(t) * 8 * G + h) * 256], *z = &X[at + size_t(t) * G * LD + h * 512]; W16 want[256], other[256];
        auto place = [&](int j) { return np <= IDX_DENSE_MAX ? j : j < IDX_KBLK * IDX_R ? sel[size_t(t) * IDX_KBLK + j / IDX_R] * IDX_R + j % IDX_R : np / IDX_R * IDX_R + j - IDX_KBLK * IDX_R; };
        auto key = [&](int j) { return &kv[size_t(place(j)) * row + h / 8 * 512]; };
        v15::attention(q, z, L, key, [&](int j) { return key(j) + 256; }, want);
        v15::attention(q, z, std::max(1, L - 1), key, [&](int j) { return key(j) + 256; }, other);  // the last key forgotten must show
        for (int d = 0; d < 256; d++) { s.words++; s.wrong += want[d] != __bfloat16_as_ushort(got[(size_t(t) * 8 * G + h) * 256 + d]); s.seen += want[d] != other[d]; }
    }
    CK(cudaFree(dkv)); CK(cudaFree(dp));
}
// Two sequences in one launch, state not zero at the start.
static void recurrence(cudaStream_t st) {
    constexpr int n = 40; const int K = KH(), V = VH(), C = 4 * K * 128;
    const int cut[] = {0, 27, 1, 27, 13, 0};
    std::vector<int> seg(3 * BMAX); std::copy(cut, cut + 6, seg.begin());
    std::vector<float> qk(size_t(n) * 2 * K * 128), ab(size_t(n) * V * 2), S(size_t(2) * V * 128 * 128);
    for (auto& v : qk) v = normal() * .09f; for (size_t i = 0; i < ab.size(); i++) ab[i] = i % 2 ? .3f + normal() * .02f : .97f + normal() * .002f; for (auto& v : S) v = normal() * .1f;
    float *d = reinterpret_cast<float*>(dY), *dqk = d + S.size(), *dab = dqk + qk.size(); int* ds = reinterpret_cast<int*>(dab + ab.size()); bf16* o = reinterpret_cast<bf16*>(ds + seg.size());
    CK(cudaMemcpy(d, S.data(), S.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dqk, qk.data(), qk.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dab, ab.data(), ab.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(ds, seg.data(), seg.size() * 4, cudaMemcpyHostToDevice));
    v15::k15_gdn_rec<2><<<dim3(V, 4, BMAX), 64, 0, st>>>(dX, dqk, dab, d, o, K, ds, 0); CK(cudaGetLastError()); CK(cudaStreamSynchronize(st));
    const auto got = host(o, size_t(n) * V * 128); const auto end = host(d, S.size()); auto& s = sums["recurrence"];
    for (int g = 0; g < 2; g++) for (int h = 0; h < V; h += 3) {
        float* x = &S[(size_t(cut[3 * g + 2]) * V + h) * 128 * 128]; const auto start = std::vector<float>(x, x + 128 * 128);
        for (int t = cut[3 * g]; t < cut[3 * g] + cut[3 * g + 1]; t++) {
            W16 want[128]; const float *q = &qk[(size_t(t) * 2 * K + h / 2) * 128], *k = q + K * 128, *c = &ab[(size_t(t) * V + h) * 2];
            v15::recurrence(x, q, k, &X[size_t(t) * C + 2 * K * 128 + h * 128], c[0], c[1], want);
            for (int j = 0; j < 128; j++) { s.words++; s.wrong += want[j] != __bfloat16_as_ushort(got[(size_t(t) * V + h) * 128 + j]); }
        }
        for (int i = 0; i < 128 * 128; i++) { s.words++; s.wrong += v15::bits(x[i]) != v15::bits(end[(size_t(cut[3 * g + 2]) * V + h) * 128 * 128 + i]); s.seen += v15::bits(x[i]) != v15::bits(start[i]); }
    }
}
static int run(const Model& m, const LayerW* placed, cudaStream_t st) {
    X.resize(size_t(1024) * 8192); for (auto& x : X) x = v15::r16(normal() * float(1 << rnd() % 4));
    CK(cudaMalloc(&dX, X.size() * 2)); CK(cudaMemcpy(dX, X.data(), X.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMalloc(&dY, YB));
    const auto epi = x12::g_epi_run; const auto before0 = x12::placed15[0], before1 = x12::placed15[1];
    for (int l = 0; l < NL; l++) {
        const LayerW &a = m.L[l], &b = placed[l];
        if (a.full) { dense<bf16>("attention_in", a.qvk, b.qvk, st); dense<float>("attention_out", a.o, b.o, st); }
        else { dense<bf16>("recurrence_in", a.gin, b.gin, st); dense<float>("recurrence_out", a.out, b.out, st); }
        dense<float>("router", a.router, b.router, st); dense<bf16>("shared_up", a.sgu, b.sgu, st); dense<float>("shared_down", a.sdown, b.sdown, st);
        dense<float>("mixer_down", a.ahc.down, b.ahc.down, st); dense<float>("mixer_down", a.mhc.down, b.mhc.down, st);
        dense<bf16>("mixer_up", a.ahc.up, b.ahc.up, st); dense<bf16>("mixer_up", a.mhc.up, b.mhc.up, st); mixer(b.ahc.up, st); mixer(b.mhc.up, st); mixer_down(a.ahc.down, b.ahc.down, st); mixer_down(a.mhc.down, b.mhc.down, st);
        if (a.peer_gu.rows) { dense<bf16>("shared_up", a.peer_gu, b.peer_gu, st); dense<float>("shared_down", a.peer_down, b.peer_down, st); }
        experts(a.gu, b.gu, a.down, b.down, st);
    }
    indexer(st); attention(st); recurrence(st);
    CK(cudaFree(dX)); CK(cudaFree(dY)); X = {};
    ULL wrong = 0;
    bool blind = x12::placed15[0] == before0 || x12::placed15[1] == before1;  // something not compared, or an escape forgotten that nothing would show
    for (auto& [name, s] : sums) { wrong += s.wrong; blind |= !s.words || (!s.seen && name != "mixer" && name != "mixer_512" && name != "index_scores"); fprintf(stderr, "rank %d V15_CHECK %s words=%llu wrong=%llu seen=%llu escapes=%llu\n", g_rank, name.c_str(), s.words, s.wrong, s.seen, s.escapes); }
    fprintf(stderr, "rank %d V15_CHECK END kinds=%zu wrong=%llu full_launches=%llu tail_launches=%llu\n", g_rank, sums.size(), wrong, x12::placed15[0] - before0, x12::placed15[1] - before1);
    x12::placed15[0] = before0; x12::placed15[1] = before1; x12::g_epi_run = epi;  // the reports of the end count the prompts only
    return wrong != 0 || blind || sums.size() != 18;
}
}  // namespace check15

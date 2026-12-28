// spec/v15/arithmetic.md, sections 2.2 to 2.4: the matrix-unit step (F25), chains, sliced products, 8-lane FP32 trees.
// tests/v15/units_test.cpp compares the step with an independent model and with 640 results of a GB10.
#pragma once
#include <stdexcept>
#include <algorithm>
#include "functions.hpp"

namespace v15 {
// A sum of terms cut to multiples of 2^e, cut to FP32 towards zero. A zero total is +0.
inline float cut32(int64_t s, int e) {
    if (!s) return 0.f;
    const bool neg = s < 0;
    const uint64_t m = neg ? uint64_t(-s) : uint64_t(s);
    const int top = 63 - __builtin_clzll(m) + e, q = std::max(top - 23, -149);  // weight of the last bit kept
    const uint64_t v = q <= e ? m << (e - q) : q - e > 63 ? 0 : m >> (q - e);
    if (!v) return 0.f;
    const uint64_t u = v < (1u << 23) ? v : (uint64_t(q + 149) << 23) + v;
    if (u >= 0x7f800000u) refuse("step of a product");
    return f32(uint32_t(u) | (neg ? 0x80000000u : 0));
}
// a, x and w are BF16 words. The loops are written to be vectorised.
inline float pas(float a, const uint16_t* __restrict__ x, const uint16_t* __restrict__ w, int sx = 1, int sw = 1) {
    int32_t m[16], e[16], g[16];
    uint16_t xx[16], ww[16];
    if (sx != 1) { for (int i = 0; i < 16; i++) xx[i] = x[i * sx]; x = xx; }
    if (sw != 1) { for (int i = 0; i < 16; i++) ww[i] = w[i * sw]; w = ww; }
    int32_t E = -100000, wild = 0;
    for (int i = 0; i < 16; i++) {
        const int32_t p = x[i], q = w[i], ep = (p >> 7) & 255, eq = (q >> 7) & 255;
        const int32_t mp = (p & 127) | (ep ? 128 : 0), mq = (q & 127) | (eq ? 128 : 0);
        wild |= (ep == 255) | (eq == 255);
        m[i] = mp * mq;
        e[i] = m[i] ? (ep ? ep : 1) + (eq ? eq : 1) - 254 : -133;
        g[i] = (p ^ q) & 0x8000 ? -1 : 0;
        E = std::max(E, e[i]);
    }
    if (wild) refuse("factor of a product");
    const uint32_t u = bits(ok(a, "accumulator"));
    const int ea = (u >> 23) & 255;
    const int64_t ma = (u & 0x7fffff) | (ea ? 0x800000 : 0);
    const int xa = ma ? (ea ? ea : 1) - 127 : -133;
    E = std::max(E, xa);
    int32_t lo = 0, hi = 0;
    for (int i = 0; i < 16; i++) {
        const int32_t d = std::min(E - e[i], 31);
        const int32_t t = (((m[i] << 11) >> d) ^ g[i]) - g[i];  // below 2^27
        lo += t & 0xffff; hi += t >> 16;
    }
    const int d = E - xa;
    const int64_t c = d > 40 ? 0 : (ma << 2) >> d;
    return cut32(int64_t(hi) * 65536 + lo + ((u >> 31) ? -c : c), E - 25);
}
inline float chaine(const uint16_t* x, const uint16_t* w, int n, int sx = 1, int sw = 1) {
    float a = 0.f;
    for (int k = 0; k < n; k += 16) a = pas(a, x + size_t(k) * sx, w + size_t(k) * sw, sx, sw);
    return a;
}
inline float dot(const uint16_t* x, const uint16_t* w, int K) { return chaine(x, w, K); }
inline float dot2(const uint16_t* x, const uint16_t* w, int K) { return ok(chaine(x, w, K / 2) + chaine(x + K / 2, w + K / 2, K / 2), "halves"); }
template <int T> inline float dot_tranches(const uint16_t* x, const uint16_t* w, int K) {
    if (K % T) throw std::invalid_argument("dot_tranches: K must be a multiple of the slice");
    float a = chaine(x, w, T);
    for (int k = T; k < K; k += T) a = a + chaine(x + k, w + k, T);
    return ok(a, "slices");
}

// Eight lanes, packets of four. f(k) and g(k) give the FP32 factors.
template <class F, class G> inline float arbre(int n, F f, G g) {
    float a[8] = {};
    for (int k = 0; k < n; k += 32) for (int l = 0; l < 8; l++) for (int j = 0; j < 4; j++) a[l] = std::fmaf(f(k + 4 * l + j), g(k + 4 * l + j), a[l]);
    for (int d = 4; d; d >>= 1) for (int l = 0; l < d; l++) a[l] = a[l] + a[l + d];
    return ok(a[0], "sum");
}
template <class F> inline float carres(int n, F f) { return arbre(n, f, f); }
template <class F> inline float somme(int n, F f) {
    float a[8] = {};
    for (int k = 0; k < n; k += 32) for (int l = 0; l < 8; l++) for (int j = 0; j < 4; j++) a[l] = a[l] + f(k + 4 * l + j);
    for (int d = 4; d; d >>= 1) for (int l = 0; l < d; l++) a[l] = a[l] + a[l + d];
    return ok(a[0], "sum");
}
}  // namespace v15

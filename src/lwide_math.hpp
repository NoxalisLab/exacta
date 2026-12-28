// Wide certified LM head (QE_LAZY_WIDE): the arithmetic that its bound depends on, shared by the kernels
// (lwide.cuh) and by the CPU test that tries to break it (tests/lwide_bound_test.cpp).
// Derivation of every term and rounding direction: docs/TETE-LARGE-BORNE.md. Plain C++17, no CUDA header.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef __CUDACC__
#define LW_HD __host__ __device__ __forceinline__
#else
#define LW_HD inline
#endif

constexpr int LW_K = 2048, LW_GC = 32, LW_G = LW_K / LW_GC;  // columns, columns per scale, groups per row
constexpr int LW_BLOCK = 128;           // vocabulary rows per block of the sweep (one anchor candidate each)
constexpr float LW_FLOOR = 1e-12f;      // absolute part of every bound factor: covers underflows
constexpr float LW_LIMIT = 1099511627776.f;  // 2^40: larger factors (or NaN) are not certified, full head
constexpr int LW_OVERFLOW = 1, LW_UNCERTIFIED = 2;  // status bits of a rank

// Four consecutive columns 4q .. 4q+3 (q = 0..7) of a 32-column group of the 6-bit copy (Q6W: three 64-bit words,
// value n - 32) as four signed bytes, column 4q in the low byte.
LW_HD uint32_t lw_quad(unsigned long long w0, unsigned long long w1, unsigned long long w2, int q) {
    uint32_t f;  // 4 x 6 bits
    if (q < 4) f = q == 0 ? (uint32_t)w0 : q == 1 ? (uint32_t)(w0 >> 24)
                 : q == 2 ? (((uint32_t)(w0 >> 48) & 0xFFFu) | ((uint32_t)w1 << 12)) : (uint32_t)(w1 >> 12);
    else f = q == 4 ? (uint32_t)(w1 >> 36) : q == 5 ? (uint32_t)w2 : q == 6 ? (uint32_t)(w2 >> 24)
           : (((uint32_t)(w2 >> 48) & 0xFFFu) | ((uint32_t)(w0 >> 60) << 12) | ((uint32_t)(w1 >> 60) << 16) | ((uint32_t)(w2 >> 60) << 20));
    const uint32_t b = ((f & 0x3Fu) | ((f & 0xFC0u) << 2) | ((f & 0x3F000u) << 4) | ((f & 0xFC0000u) << 6)) ^ 0x20202020u;
    const uint32_t s = b & 0x20202020u;
    return b | (s << 1) | (s << 2);
}
// Byte of the quantised activations holding (token m, group g, column c): fragments of the 32 x 8 operand B of
// mma.sync.m16n8k32 with s8 elements, one uint2 per lane; n8 = tokens / 8.
LW_HD int lw_x_byte(int m, int g, int c, int n8) {
    return ((g * n8 + (m >> 3)) * 32 + (m & 7) * 4 + ((c & 15) >> 2)) * 8 + (c >> 4) * 4 + (c & 3);
}
LW_HD int lw_x_scale(int m, int g, int n8) { return (g * n8 + (m >> 3)) * 8 + (m & 7); }

// Activation group: scale and integer. Any values are valid, the residual is measured afterwards.
LW_HD float lw_xscale(float mx) { return mx / 127.f; }
LW_HD int lw_xint(float v, float s) {
    if (!(s > 0.f)) return 0;
    const float q = rintf(v / s);
    return q >= 127.f ? 127 : q <= -127.f ? -127 : q == q ? (int)q : 0;
}
LW_HD float lw_xres(float v, float s, int n) { return fmaf(-(float)n, s, v); }
// Sum of squares and upper bound of a norm. Every fma is written: nvcc fuses a * b + c by itself, the CPU test must
// run the same operations.
LW_HD float lw_square(float acc, float v) { return fmaf(v, v, acc); }
LW_HD float lw_norm_up(float ss) { return fmaf(sqrtf(ss), 1.0001f, LW_FLOOR); }

// One group: d = exact integer product (|d| <= 32 * 32 * 127 < 2^24, so its conversion is exact).
LW_HD float lw_step(int d, float sw, float sx, float acc) { return fmaf((float)d * sw, sx, acc); }
// Value above the reference logit: X >= |x|, D >= |x - x^|, factors E and G from lw_factors.
LW_HD float lw_upper(float acc, float E, float X, float G, float D) { return fmaf(E, X, fmaf(G, D, acc)); }
LW_HD bool lw_certified(float X, float D) { return X <= LW_LIMIT && D <= LW_LIMIT; }  // false on NaN
// A token is dropped only if its bf16 upper value is below the bf16 threshold (ties and NaN are kept).
LW_HD bool lw_keep(float ub, float thr) { return !(ub < thr); }

// Factors of one vocabulary row: resid >= |w - w^|, wn >= |w| (both rounded up). False: not certifiable.
inline bool lw_factors(double resid, double wn, float& E, float& G) {
    const double r = resid, w = wn;
    E = std::nextafter((float)(r + std::ldexp(1.0, -14) * (w + r) + 1e-12), INFINITY);
    G = std::nextafter((float)((w + r) * (1 + std::ldexp(1.0, -14)) + 1e-12), INFINITY);
    return E <= LW_LIMIT && G <= LW_LIMIT;
}
// Order-preserving code of a bf16 pattern (for the anchor candidates only).
LW_HD uint32_t lw_code16(uint32_t b) { return (b & 0x8000u) ? (~b & 0xFFFFu) : (b | 0x8000u); }

// Checks (host): the first k (value, token) pairs of two ranks' lists of 32, in sparse_pick's order: fkey of the value
// (+0 above -0), then the lowest token. Greedy rows: pair 0 of each rank, as argmax_rows (+0 equal to -0).
inline uint32_t lw_fkey(float f) { uint32_t b; std::memcpy(&b, &f, 4); return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
inline void lw_merge_pairs(const float* a, const float* b, int k, bool greedy, float* out) {
    if (greedy) { const float* p = b[0] > a[0] || (b[0] == a[0] && b[1] < a[1]) ? b : a; out[0] = p[0]; out[1] = p[1]; return; }
    for (int i = 0, j = 0, n = 0; n < k; n++) {  // k <= 32: neither list is exhausted
        const uint32_t ka = lw_fkey(a[2 * i]), kb = lw_fkey(b[2 * j]);
        const float* p = ka > kb || (ka == kb && a[2 * i + 1] < b[2 * j + 1]) ? a + 2 * i++ : b + 2 * j++;
        out[2 * n] = p[0]; out[2 * n + 1] = p[1];
    }
}

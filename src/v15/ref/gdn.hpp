// spec/v15/arithmetic.md, section 5.4: the recurrence of one value head, token after token.
#pragma once
#include "dots.hpp"

namespace v15 {
// S[i * 128 + j] FP32. Per token: q[128], k[128] FP32, v[128] BF16, alpha, beta; o[128] BF16.
inline void recurrence(float* S, const float* q, const float* k, const uint16_t* v, float alpha, float beta, uint16_t* o) {
    float a[8][128] = {}, d[128];
    auto tree = [&](const float* w) {                         // 8 lanes over i, for the 128 values j at once
        for (auto& l : a) std::fill(l, l + 128, 0.f);
        for (int i = 0; i < 128; i++) { float* l = a[i % 32 / 4]; for (int j = 0; j < 128; j++) l[j] = std::fmaf(S[i * 128 + j], w[i], l[j]); }
        for (int e = 4; e; e /= 2) for (int l = 0; l < e; l++) for (int j = 0; j < 128; j++) a[l][j] = a[l][j] + a[l + e][j];
    };
    for (int x = 0; x < 128 * 128; x++) S[x] = S[x] * alpha;
    tree(k);
    for (int j = 0; j < 128; j++) d[j] = beta * (widen(v[j]) - a[0][j]);
    for (int i = 0; i < 128; i++) for (int j = 0; j < 128; j++) S[i * 128 + j] = std::fmaf(d[j], k[i], S[i * 128 + j]);
    tree(q);
    for (int j = 0; j < 128; j++) o[j] = r16(a[0][j]);
}
}  // namespace v15

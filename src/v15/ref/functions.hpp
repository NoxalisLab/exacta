// spec/v15/arithmetic.md, sections 2.1 and 2.5: BF16 rounding and FP32 functions. Same formulas as the Nano reference.
// Compile with -ffp-contract=off.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace v15 {
inline float f32(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }
inline uint32_t bits(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
inline float widen(uint16_t h) { return f32(uint32_t(h) << 16); }

// An infinity or a NaN is an error of the computation, never a value of the contract.
[[noreturn]] inline void refuse(const char* what) { throw std::runtime_error(std::string("v15: not finite: ") + what); }
inline float ok(float x, const char* what) { if (!std::isfinite(x)) refuse(what); return x; }

inline uint16_t r16(float x) {  // nearest, ties to even
    const uint32_t u = bits(ok(x, "value to round"));
    const uint16_t h = uint16_t((u + 0x7fff + (u >> 16 & 1)) >> 16);
    if ((h & 0x7f80) == 0x7f80) refuse("BF16 rounding");
    return h;
}
inline float R16(float x) { return widen(r16(x)); }
inline float larger(float a, float b) { return a > b ? a : b > a ? b : std::signbit(a) ? b : a; }  // max(+0, -0) = +0
inline float inv(float x) { return 1.f / std::sqrt(ok(x, "inverse root")); }

inline float exp32(float x) {
    if (!(ok(x, "exp input") < f32(0x42b17218))) refuse("exp");
    if (x < -104.f) return 0.f;
    static const float c[8] = {1.f, 1.f, .5f, 1.f / 6, 1.f / 24, 1.f / 120, 1.f / 720, 1.f / 5040};
    const float n = std::nearbyintf(x * 1.44269504f);
    float r = std::fmaf(n, -0.693145752f, x);
    r = std::fmaf(n, -1.42860677e-6f, r);
    float p = c[7];
    for (int i = 6; i >= 0; i--) p = std::fmaf(p, r, c[i]);
    return std::scalbnf(p, int(n));
}
inline float log1p32(float z) {
    const float t = z / (2.f + z), u = t * t;
    float p = 1.f / 13;
    for (int i = 11; i >= 3; i -= 2) p = std::fmaf(p, u, 1.f / float(i));
    return std::fmaf(2.f * t, u * p, 2.f * t);
}
inline float sigma32(float x) { const float z = exp32(-std::fabs(x)); return x >= 0 ? 1.f / (1.f + z) : z / (1.f + z); }
inline float softplus32(float x) { return larger(x, 0.f) + log1p32(exp32(-std::fabs(x))); }
inline float silu32(float x) { return x * sigma32(x); }
}  // namespace v15

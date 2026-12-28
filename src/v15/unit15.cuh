// v15 reference (spec/v15/arithmetic.md): matrix-unit step and FP32 functions shared by the v15 kernels.
// Included after kernels.cuh. Uses nothing that changes a v14 kernel.
#pragma once

namespace v15 {
struct Acc { float v[4]; };
#ifndef V15_EMU
__device__ __forceinline__ void mma(Acc& d, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d.v[0]), "+f"(d.v[1]), "+f"(d.v[2]), "+f"(d.v[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned pack16(float lo, float hi) {  // two BF16, nearest even, in one instruction
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&v);
}
#endif
__device__ __forceinline__ unsigned lows(unsigned x, unsigned y) { return (x & 0xffffu) | y << 16; }
__device__ __forceinline__ unsigned highs(unsigned x, unsigned y) { return x >> 16 | (y & 0xffff0000u); }

// exp of section 2.5 for x <= 0. The scale 2^n is applied in two factors: the first product is exact, the second rounds once.
__device__ __forceinline__ float exp_neg(float x) {
    const bool gone = x < -104.f;
    x = fmaxf(x, -104.f);                                     // keeps int(n) in range for any gate
    const float n = rintf(__fmul_rn(x, 1.44269504f));
    float r = __fmaf_rn(n, -0.693145752f, x);
    r = __fmaf_rn(n, -1.42860677e-6f, r);
    float p = 1.f / 5040;
    p = __fmaf_rn(p, r, 1.f / 720);
    p = __fmaf_rn(p, r, 1.f / 120);
    p = __fmaf_rn(p, r, 1.f / 24);
    p = __fmaf_rn(p, r, 1.f / 6);
    p = __fmaf_rn(p, r, .5f);
    p = __fmaf_rn(p, r, 1.f);
    p = __fmaf_rn(p, r, 1.f);
    const float s = __uint_as_float(unsigned(int(n) + 191) << 23);
    return gone ? 0.f : __fmul_rn(__fmul_rn(p, s), 0x1p-64f);  // named operations: the compiler may not fuse them
}
__device__ __forceinline__ float sigma15(float x) {
    const float z = exp_neg(-fabsf(x));
    return (x >= 0.f ? 1.f : z) / __fadd_rn(1.f, z);
}
}  // namespace v15

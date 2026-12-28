#pragma once
#ifdef __CUDACC__
#define XO_HD __host__ __device__
#else
#define XO_HD
#endif

namespace xb {
using U = unsigned long long;
static_assert(sizeof(U) == 8);
XO_HD inline int cost(int n) {
    int q = n / 128, r = n % 128;
    return q*237 + (!r ? 0 : r > 64 ? 237 : q ? 124 : 247);
}

XO_HD inline int position(const int* c, int e) {
    int p = 0;
    for (int j = 0; j < 256; ++j)
        p += c[j] > c[e] || (c[j] == c[e] && j < e);
    return p;
}

struct Gap { int before, after; };
XO_HD inline Gap assign(const int* c, const int* order, int* owner, bool balance) {
    int old = 0, delta = 0;
    for (int i = 0; i < 256; ++i) {
        int e = balance ? order[i] : i, w = c[e], r = e & 1;
        old += r ? -w : w;
        if (balance && w && delta) r = delta > 0;
        owner[e] = r;
        delta += r ? -w : w;
    }
    return {old < 0 ? -old : old, delta < 0 ? -delta : delta};
}

// Equal totals alone do not preserve either endpoint. Prefer active experts.
XO_HD inline bool swap_equal(const int* n, const int* left, int* owner) {
    int first[2] = {-1,-1};
    for (int i = 0; i < 256; ++i) {
        if (!n[i]) { first[owner[i]] = i; continue; }
        for (int j = 0; j < i; ++j)
            if (n[i] == n[j] && left[i] == left[j] && owner[i] != owner[j]) {
                owner[i] ^= 1;
                owner[j] ^= 1;
                return true;
            }
    }
    if (first[0] < 0 || first[1] < 0) return false;
    owner[first[0]] = 1;
    owner[first[1]] = 0;
    return true;
}

// SplitMix64 finalizer. Distinct nonzero owner salts make a single flip
// and a swap observable without relying on count changes.
XO_HD inline U mix(U x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
XO_HD inline U term(int e, int n, int owner) {
    return mix((U(e+1)<<32) | unsigned(n)) ^ (owner ? mix(e+1) : 0);
}
}
#undef XO_HD

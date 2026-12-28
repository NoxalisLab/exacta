// spec/v15/arithmetic.md, section 6.6: attention of one row, one query head, over its list of keys.
#pragma once
#include <vector>
#include "dots.hpp"

namespace v15 {
constexpr int PIECE = 32, HEAD = 256;

struct Piece { float n[HEAD], d, m; };

// One piece alone: `count` keys (1 to 32). key(j) and value(j) point to 256 BF16 words.
template <class K, class V> inline void piece(const uint16_t* q, int count, K key, V value, Piece& r) {
    float s[PIECE], e[PIECE] = {};
    uint16_t p[PIECE] = {}, column[PIECE] = {};
    for (int j = 0; j < count; j++) s[j] = chaine(q, key(j), HEAD) * 0.0625f;
    r.m = s[0];
    for (int j = 1; j < count; j++) r.m = larger(r.m, s[j]);
    for (int j = 0; j < count; j++) { e[j] = exp32(s[j] - r.m); p[j] = r16(e[j]); }
    for (int d = 0; d < HEAD; d++) {
        for (int j = 0; j < count; j++) column[j] = value(j)[d];
        r.n[d] = chaine(p, column, PIECE);
    }
    for (int d = 16; d; d >>= 1) for (int j = 0; j < d; j++) e[j] = e[j] + e[j + d];
    r.d = e[0];
}
// Pieces enter in order.
struct Fold {
    float n[HEAD], d, m;
    bool first = true;
    void add(const Piece& p) {
        if (first) { std::copy(p.n, p.n + HEAD, n); d = p.d; m = p.m; first = false; return; }
        if (p.m > m) {
            const float c = exp32(m - p.m);
            for (int i = 0; i < HEAD; i++) n[i] = ok(std::fmaf(n[i], c, p.n[i]), "attention");
            d = std::fmaf(d, c, p.d); m = p.m;
        } else {
            const float c = exp32(p.m - m);
            for (int i = 0; i < HEAD; i++) n[i] = ok(std::fmaf(p.n[i], c, n[i]), "attention");
            d = std::fmaf(p.d, c, d);
        }
    }
};
template <class K, class V> inline void attention(const uint16_t* q, const uint16_t* gate, int keys, K key, V value, uint16_t* out) {
    Fold f; Piece p;
    for (int j = 0; j < keys; j += PIECE) {
        piece(q, std::min(PIECE, keys - j), [&](int i) { return key(j + i); }, [&](int i) { return value(j + i); }, p);
        f.add(p);
    }
    for (int i = 0; i < HEAD; i++) out[i] = r16(R16(f.n[i] / f.d) * sigma32(widen(gate[i])));
}
}  // namespace v15

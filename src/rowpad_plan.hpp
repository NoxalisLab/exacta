// Arithmetic of QE_ROW_PAD (rowpad.cuh). Host only: tests/test_rowpad.cpp compiles this file alone.
#pragma once

// Captured target graphs: one per value of QE_HC_PARTS and of QE_GDN_DEFER (off or on), per padding value and per form of the step.
// Two different steps must never share a key.
constexpr int PAD_SLOTS = 3, GRAPH_FORMS = 16*PAD_SLOTS, GRAPH_KEYS = 2*2*GRAPH_FORMS;
constexpr int pad_slot_of(int pad) { return pad / 16; }  // 0, 16, 32 -> 0, 1, 2
// Every field of the key is a type of its own: a call written for another list of fields, or in another order, does not
// compile. Two branches can both add a field; a row of int and bool would accept the call of one with the definition of the other.
struct KeyPad { int rows; explicit constexpr KeyPad(int r) : rows(r) {} };  // QE_ROW_PAD: 0, 16 or 32
template<char Name> struct KeyBit { bool on; explicit constexpr KeyBit(bool b) : on(b) {} };
using KeySpill = KeyBit<'s'>; using KeyPlain = KeyBit<'p'>; using KeyTrim = KeyBit<'t'>; using KeyLazy = KeyBit<'l'>;
using KeyDefer = KeyBit<'d'>;  // QE_GDN_DEFER is on. Values 2, 3 and 4 capture the same launches: the period is in the segment table
using KeyHcParts = KeyBit<'h'>;  // QE_HC_PARTS. Its table of parts and its check are fixed at start
constexpr int graph_key(KeyPad pad, KeySpill spill, KeyPlain plain, KeyTrim trim, KeyLazy lazy, KeyDefer defer, KeyHcParts parts) {
    return GRAPH_FORMS*(2*parts.on + defer.on) + 16*pad_slot_of(pad.rows) + 8*spill.on + 4*plain.on + 2*trim.on + lazy.on;
}
static_assert(graph_key(KeyPad(32), KeySpill(true), KeyPlain(true), KeyTrim(true), KeyLazy(true), KeyDefer(true), KeyHcParts(true)) == GRAPH_KEYS - 1);

// Row count of a padded launch. pad: 0, 16 or 32. cap: rows the buffers hold.
inline int pad_round(int T, int pad, int cap) {
    if (!pad || T <= 16) return T;
    const int P = (T + pad - 1) / pad * pad;
    return P <= cap ? P : T;
}
// Pieces of a padded launch whose rows from T on must not be stored: piece(first row, rows computed, rows stored).
template<class F> inline void pad_pieces(int T, int P, F piece) {
    for (int m = 0; m < T;) {
        const int c = P - m >= 64 ? 64 : P - m >= 32 ? 32 : 16;
        piece(m, c, c < T - m ? c : T - m);
        m += c;
    }
}

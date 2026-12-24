// Line patterns for the whole board at once, and the search for wins by continuous fours.
#pragma once
#include "board.hpp"
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace gp {

// ---------- 16-bit lanes ----------
// The pattern code below is written once for a lane type T: plain uint16_t, whose loops GCC and Clang turn into SIMD
// code by themselves, or a block of 16 lanes with AVX2 instructions for compilers that do not (MSVC).
template <int K> inline uint16_t up(uint16_t x) { return (uint16_t)(x >> K); }
template <int K> inline uint16_t down(uint16_t x) { return (uint16_t)(x << K); }
template <class T> inline T get(const uint16_t* p);
template <> inline uint16_t get<uint16_t>(const uint16_t* p) { return *p; }
inline void put(uint16_t* p, uint16_t x) { *p = x; }

#if defined(__AVX2__) && (defined(_MSC_VER) || defined(GP_AVX2))
struct Lanes16 {
    __m256i x;
    friend Lanes16 operator&(Lanes16 a, Lanes16 b) { return {_mm256_and_si256(a.x, b.x)}; }
    friend Lanes16 operator|(Lanes16 a, Lanes16 b) { return {_mm256_or_si256(a.x, b.x)}; }
    friend Lanes16 operator^(Lanes16 a, Lanes16 b) { return {_mm256_xor_si256(a.x, b.x)}; }
    friend Lanes16 operator~(Lanes16 a) { return {_mm256_xor_si256(a.x, _mm256_set1_epi16(-1))}; }
};
template <int K> inline Lanes16 up(Lanes16 a) { return {_mm256_srli_epi16(a.x, K)}; }
template <int K> inline Lanes16 down(Lanes16 a) { return {_mm256_slli_epi16(a.x, K)}; }
template <> inline Lanes16 get<Lanes16>(const uint16_t* p) { return {_mm256_loadu_si256((const __m256i*)p)}; }
inline void put(uint16_t* p, Lanes16 a) { _mm256_storeu_si256((__m256i*)p, a.x); }
using LaneT = Lanes16; constexpr int STEP = 16;
#else
using LaneT = uint16_t; constexpr int STEP = 1;
#endif

// ---------- patterns ----------
// Everything below is derived from one rule: a 5-cell window without an enemy stone can still become a five.
//   five   empty cells that complete five or more
//   four   empty cells after which a completing cell exists   (valid when `five` is empty)
//   multi  empty cells after which two or more completing cells exist
struct Pat { Lane five, four, multi, foe; };         // foe = completing cells of the other side

// up<k>(own): the stone k cells further along the line, moved onto this cell; down<k>(own): the one k cells before.
template <class T> inline T fivesOf(T e, T o) {
    T u1 = up<1>(o), u2 = up<2>(o), u3 = up<3>(o), u4 = up<4>(o), d1 = down<1>(o), d2 = down<2>(o), d3 = down<3>(o), d4 = down<4>(o);
    return T(e & ((u1 & u2 & u3 & u4) | (d1 & u1 & u2 & u3) | (d2 & d1 & u1 & u2) | (d3 & d2 & d1 & u1) | (d4 & d3 & d2 & d1)));
}
template <int S> inline void patterns(const Pos& p, Pat& q) {
    const uint16_t* own = p.b[S].v; const uint16_t* opp = p.b[S ^ 1].v; const uint16_t* all = G.mask.v;
    using T = LaneT;
    for (int l = 0; l < LANES; l += STEP) {
        T o = get<T>(own + l), x = get<T>(opp + l), e = T(get<T>(all + l) & ~T(o | x));
        T u1 = up<1>(o), u2 = up<2>(o), u3 = up<3>(o), u4 = up<4>(o), d1 = down<1>(o), d2 = down<2>(o), d3 = down<3>(o);
        // pk: this cell and the one k further are the two empty cells of a window with three own stones
        T p1 = T(e & up<1>(e) & ((u2 & u3 & u4) | (d1 & u2 & u3) | (d2 & d1 & u2) | (d3 & d2 & d1)));
        T p2 = T(e & up<2>(e) & u1 & ((u3 & u4) | (d1 & u3) | (d2 & d1)));
        T p3 = T(e & up<3>(e) & u1 & u2 & (u4 | d1));
        T p4 = T(e & up<4>(e) & u1 & u2 & u3);
        T q1 = down<1>(p1), q2 = down<2>(p2), q3 = down<3>(p3), q4 = down<4>(p4);   // the same pairs seen from the other cell
        T a = T(p1 | p2), b = T(p3 | p4), c = T(q1 | q2), d = T(q3 | q4), ab = T(a | b), cd = T(c | d);
        put(q.five.v + l, fivesOf<T>(e, o));
        put(q.four.v + l, T(ab | cd));
        put(q.multi.v + l, T((p1 & p2) | (p3 & p4) | (q1 & q2) | (q3 & q4) | (a & b) | (c & d) | (ab & cd)));   // two partners
        put(q.foe.v + l, fivesOf<T>(e, x));
    }
}
// Windows without enemy stones, by first cell, that hold at least 1, 2, 3 stones: adds up the five cells bit by bit.
template <class T> inline void countWindows(T o, T f, T& w1, T& w2, T& w3) {
    T w = T(f & up<1>(f) & up<2>(f) & up<3>(f) & up<4>(f));
    T b = up<1>(o), c = up<2>(o), d = up<3>(o), g = up<4>(o);
    T s1 = T(o ^ b ^ c), c1 = T((o & b) | (o & c) | (b & c)), s2 = T(s1 ^ d ^ g), c2 = T((s1 & d) | (s1 & g) | (d & g));
    w1 = T(w & (s2 | c1 | c2)); w2 = T(w & (c1 | c2)); w3 = T(w & ((c1 & c2) | ((c1 ^ c2) & s2)));
}
template <class T> inline T cellsOf(T w) { return T(w | down<1>(w) | down<2>(w) | down<3>(w) | down<4>(w)); }
// Empty cells of windows without enemy stones that hold >= 1, 2, 3 stones of side S (z[1], z[2], z[3]).
template <int S> inline void liveWindows(const Pos& p, Lane z[4]) {
    const uint16_t* own = p.b[S].v; const uint16_t* opp = p.b[S ^ 1].v; const uint16_t* all = G.mask.v;
    using T = LaneT;
    for (int l = 0; l < LANES; l += STEP) {
        T o = get<T>(own + l), f = T(get<T>(all + l) & ~get<T>(opp + l)), e = T(f & ~o), w1, w2, w3;
        countWindows<T>(o, f, w1, w2, w3);
        put(z[1].v + l, T(e & cellsOf<T>(w1))); put(z[2].v + l, T(e & cellsOf<T>(w2))); put(z[3].v + l, T(e & cellsOf<T>(w3)));
    }
}
// Calls f(line, position) for every set bit until f returns false; returns whether it ran to the end.
template <class F> inline bool eachBit(const Lane& a, F&& f) {
    for (int i = 0; i < (NL + 3) / 4; i++) {
        uint64_t w; std::memcpy(&w, a.v + 4 * i, 8);
        for (; w; w &= w - 1) { int b = std::countr_zero(w); if (!f(4 * i + (b >> 4), b & 15)) return false; }
    }
    return true;
}
inline void addCells(const Lane& a, Cells& out) { eachBit(a, [&](int l, int b) { out.set(G.lineCell[l][b]); return true; }); }
template <int S> inline Cells fives(const Pos& p) { Pat q; patterns<S>(p, q); Cells c; addCells(q.five, c); return c; }

// ---------- zones ----------
// If the attacker wins when the defender passes, a real reply can only matter if it touches the winning line. The
// "zone" of a line is the set of cells that can matter:
//   - every cell the line uses (attacker moves, forced replies, completing cells), and
//   - every empty cell of a window without attacker stones that already holds 3 defender stones at some point of the
//     line where the attacker is to move (one more stone there makes a four and breaks the forcing order).
// A stone outside the zone leaves the line intact, so such replies lose to the same line.
//
// Zones of higher order handle several extra stones at once: z[k] uses windows with >= 4-k defender stones. If extra
// stones s1..sk are on the board and sj is outside z[j] for every j, the line still works. Reason: a window that
// becomes a four holds c old stones and m extra ones, c + m >= 4. The largest index j among those m is >= m, and
// sj outside z[j] means c < 4 - j <= 4 - m. Contradiction.
struct Zone {
    Cells z[4];                                      // z[0] unused
    void add(int c) { for (int k = 1; k < 4; k++) z[k].set(c); }
    void add(const Cells& s) { for (int k = 1; k < 4; k++) z[k] |= s; }
    Zone& operator|=(const Zone& o) { for (int k = 1; k < 4; k++) z[k] |= o.z[k]; return *this; }
};
// What a position with side S to move adds to the zone of a line or tree that passes through it.
template <int S> inline void addWindows(const Pos& p, Zone& out) {
    Lane w[4]; liveWindows<S ^ 1>(p, w);
    for (int k = 1; k < 4; k++) addCells(w[4 - k], out.z[k]);
}

// ---------- continuous fours ----------
// Every move of side S makes a four, so every reply is forced: the tree has no choices for the other side.
struct Fours {
    std::vector<uint64_t> dead;                      // positions (with side) searched to the end without a win
    uint64_t mask;
    uint64_t nodes = 0, stop = 0;
    bool aborted = false;                            // the node limit stopped the last search
    uint8_t a[NC], d[NC];                            // the line found: moves of S and forced replies
    int len = 0;                                     // a[len-1] completes a five or leaves two completing cells

    explicit Fours(int bits = 18) : dead(1ull << bits), mask((1ull << bits) - 1) {}

    template <int S> bool run(Pos& p, uint64_t limit) { aborted = false; stop = nodes + limit; return dfs<S>(p, 0); }

    template <int S> bool dfs(Pos& p, int depth) {
        const uint64_t key = p.key[0] ^ (S ? DEF_TO_MOVE : 0);
        if (dead[key & mask] == key) return false;
        Pat q; patterns<S>(p, q);
        if (!eachBit(q.five, [&](int l, int b) { a[depth] = G.lineCell[l][b]; len = depth + 1; return false; })) return true;
        int must = -1;                               // the other side threatens a five: only this cell stops it
        if (!eachBit(q.foe, [&](int l, int b) { int c = G.lineCell[l][b]; if (must >= 0 && must != c) return false; must = c; return true; })) return false;
        struct M { uint8_t a, f; } mv[NC];
        int k = 0;
        Cells seen;
        if (!eachBit(q.four, [&](int l, int b) {
                int c = G.lineCell[l][b];
                if (must >= 0 && c != must) return true;
                if ((q.multi.v[l] >> b & 1) || seen.has(c)) { a[depth] = (uint8_t)c; len = depth + 1; return false; }
                seen.set(c);
                unsigned o = p.b[S].v[l] | 1u << b, e = G.mask.v[l] & ~(o | p.b[S ^ 1].v[l]);
                unsigned f = fivesOf<uint16_t>((uint16_t)e, (uint16_t)o);
                mv[k++] = {(uint8_t)c, G.lineCell[l][std::countr_zero(f)]};
                return true;
            })) return true;
        if (k && nodes >= stop) { aborted = true; return false; }
        nodes += k > 0;
        for (int i = 0; i < k; i++) {
            p.flipLight(mv[i].a, S); p.flipLight(mv[i].f, S ^ 1);
            bool ok = dfs<S>(p, depth + 1);
            p.flipLight(mv[i].f, S ^ 1); p.flipLight(mv[i].a, S);
            if (ok) { a[depth] = mv[i].a; d[depth] = mv[i].f; return true; }
            if (aborted) return false;
        }
        dead[key & mask] = key;
        return false;
    }

    // First-order zone only (used inside the search); p is the position the search started from.
    template <int S> Cells zone1(Pos& p) {
        Cells out;
        Lane acc;
        const uint16_t* own = p.b[S ^ 1].v; const uint16_t* opp = p.b[S].v; const uint16_t* all = G.mask.v;
        for (int i = 0; i < len; i++) {
            for (int l = 0; l < LANES; l += STEP) {
                using T = LaneT;
                T o = get<T>(own + l), f = T(get<T>(all + l) & ~get<T>(opp + l)), w1, w2, w3;
                countWindows<T>(o, f, w1, w2, w3);
                put(acc.v + l, T(get<T>(acc.v + l) | (f & ~o & cellsOf<T>(w3))));
            }
            out.set(a[i]);
            if (i + 1 < len) { out.set(d[i]); p.flipLight(a[i], S); p.flipLight(d[i], S ^ 1); }
        }
        if (!fives<S>(p).has(a[len - 1])) { p.flipLight(a[len - 1], S); out |= fives<S>(p); p.flipLight(a[len - 1], S); }
        for (int i = len - 2; i >= 0; i--) { p.flipLight(d[i], S ^ 1); p.flipLight(a[i], S); }
        addCells(acc, out);
        return out;
    }
    // All orders; p is the position the search started from.
    template <int S> void zone(Pos& p, Zone& out) {
        Lane acc[4], w[4];
        for (int i = 0; i < len; i++) {
            liveWindows<S ^ 1>(p, w);
            for (int k = 1; k < 4; k++) for (int l = 0; l < LANES; l++) acc[k].v[l] |= w[k].v[l];
            out.add(a[i]);
            if (i + 1 < len) { out.add(d[i]); p.flip(a[i], S); p.flip(d[i], S ^ 1); }
        }
        if (!fives<S>(p).has(a[len - 1])) { p.flip(a[len - 1], S); out.add(fives<S>(p)); p.flip(a[len - 1], S); }
        for (int i = len - 2; i >= 0; i--) { p.flip(d[i], S ^ 1); p.flip(a[i], S); }
        for (int k = 1; k < 4; k++) addCells(acc[4 - k], out.z[k]);
    }
};

}  // namespace gp

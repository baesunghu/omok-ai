// Line patterns for the whole board at once, and the search for wins by continuous fours.
#pragma once
#include "board.hpp"

namespace gp {

// Everything below is derived from one rule: a 5-cell window without an enemy stone can still become a five.
//   five   empty cells that complete five or more
//   four   empty cells after which a completing cell exists   (valid when `five` is empty)
//   multi  empty cells after which two or more completing cells exist
struct Pat { Lane five, four, multi, foe; };         // foe = completing cells of the other side

// own >> k moves the stone k cells further along the line onto this cell, own << k the one k cells before.
#define GP_FIVES(e, u1, u2, u3, u4, d1, d2, d3, d4) \
    ((e) & (((u1) & (u2) & (u3) & (u4)) | ((d1) & (u1) & (u2) & (u3)) | ((d2) & (d1) & (u1) & (u2)) | ((d3) & (d2) & (d1) & (u1)) | ((d4) & (d3) & (d2) & (d1))))

template <int S> inline void patterns(const Pos& p, Pat& q) {
    const uint16_t* own = p.b[S].v; const uint16_t* opp = p.b[S ^ 1].v; const uint16_t* all = G.mask.v;
    for (int l = 0; l < LANES; l++) {
        uint16_t o = own[l], x = opp[l], e = all[l] & ~(o | x);
        uint16_t u1 = o >> 1, u2 = o >> 2, u3 = o >> 3, u4 = o >> 4, d1 = o << 1, d2 = o << 2, d3 = o << 3, d4 = o << 4;
        q.five.v[l] = GP_FIVES(e, u1, u2, u3, u4, d1, d2, d3, d4);
        // pk: this cell and the one k further are the two empty cells of a window with three own stones
        uint16_t p1 = e & (e >> 1) & ((u2 & u3 & u4) | (d1 & u2 & u3) | (d2 & d1 & u2) | (d3 & d2 & d1));
        uint16_t p2 = e & (e >> 2) & u1 & ((u3 & u4) | (d1 & u3) | (d2 & d1));
        uint16_t p3 = e & (e >> 3) & u1 & u2 & (u4 | d1);
        uint16_t p4 = e & (e >> 4) & u1 & u2 & u3;
        uint16_t q1 = p1 << 1, q2 = p2 << 2, q3 = p3 << 3, q4 = p4 << 4;   // the same pairs seen from the other cell
        uint16_t a = p1 | p2, b = p3 | p4, c = q1 | q2, d = q3 | q4, ab = a | b, cd = c | d;
        q.four.v[l] = ab | cd;
        q.multi.v[l] = (p1 & p2) | (p3 & p4) | (q1 & q2) | (q3 & q4) | (a & b) | (c & d) | (ab & cd);   // two partners
        uint16_t U1 = x >> 1, U2 = x >> 2, U3 = x >> 3, U4 = x >> 4, D1 = x << 1, D2 = x << 2, D3 = x << 3, D4 = x << 4;
        q.foe.v[l] = GP_FIVES(e, U1, U2, U3, U4, D1, D2, D3, D4);
    }
}
// Empty cells of windows without enemy stones that hold >= 1, 2, 3 stones of side S (z[1], z[2], z[3]).
template <int S> inline void liveWindows(const Pos& p, Lane z[4]) {
    const uint16_t* own = p.b[S].v; const uint16_t* opp = p.b[S ^ 1].v; const uint16_t* all = G.mask.v;
    uint16_t* z1 = z[1].v; uint16_t* z2 = z[2].v; uint16_t* z3 = z[3].v;
    for (int l = 0; l < LANES; l++) {
        uint16_t o = own[l], f = all[l] & ~opp[l], e = f & ~o;
        uint16_t w = f & (f >> 1) & (f >> 2) & (f >> 3) & (f >> 4);          // windows by first cell
        uint16_t a = o, b = o >> 1, c = o >> 2, d = o >> 3, g = o >> 4;      // add up the five cells bit by bit
        uint16_t s1 = a ^ b ^ c, c1 = (a & b) | (a & c) | (b & c), s2 = s1 ^ d ^ g, c2 = (s1 & d) | (s1 & g) | (d & g);
        uint16_t w1 = w & (s2 | c1 | c2), w2 = w & (c1 | c2), w3 = w & ((c1 & c2) | ((c1 ^ c2) & s2));
        z1[l] = e & (w1 | w1 << 1 | w1 << 2 | w1 << 3 | w1 << 4);
        z2[l] = e & (w2 | w2 << 1 | w2 << 2 | w2 << 3 | w2 << 4);
        z3[l] = e & (w3 | w3 << 1 | w3 << 2 | w3 << 3 | w3 << 4);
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
                unsigned f = GP_FIVES(e, o >> 1, o >> 2, o >> 3, o >> 4, o << 1, o << 2, o << 3, o << 4);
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
            for (int l = 0; l < LANES; l++) {        // windows with >= 3 stones, as in liveWindows
                uint16_t o = own[l], f = all[l] & ~opp[l], w = f & (f >> 1) & (f >> 2) & (f >> 3) & (f >> 4);
                uint16_t a1 = o, b1 = o >> 1, c1 = o >> 2, d1 = o >> 3, g1 = o >> 4;
                uint16_t s1 = a1 ^ b1 ^ c1, k1 = (a1 & b1) | (a1 & c1) | (b1 & c1), s2 = s1 ^ d1 ^ g1, k2 = (s1 & d1) | (s1 & g1) | (d1 & g1);
                w &= (k1 & k2) | ((k1 ^ k2) & s2);
                acc.v[l] |= f & ~o & (w | w << 1 | w << 2 | w << 3 | w << 4);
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

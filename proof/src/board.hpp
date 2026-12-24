// Board geometry and position for the prover.
//
// Rules: freestyle gomoku on an N x N board (five OR MORE in a row wins). N is a compile-time constant (-DBN=11).
//
// A position is stored by line: every row, column and diagonal of length >= 5 has one 16-bit word per side. All
// pattern questions (which cells complete a five, make a four, ...) are answered for all lines at once with bit
// operations on those words (patterns.hpp); compilers turn the loops into SIMD code. Nothing is cached in the
// position, so placing and removing a stone is just flipping a few bits.
#pragma once
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef BN
#define BN 11
#endif

namespace gp {

constexpr int N = BN, NC = N * N;
static_assert(N >= 5 && N <= 15, "board size 5..15");
constexpr int NL = 2 * N + 2 * (2 * (N - 5) + 1);   // lines of length >= 5
constexpr int LANES = (NL + 15) / 16 * 16;          // rounded up for SIMD
constexpr uint8_t NOLINE = 255, NONE = 255;
enum : int { ATT = 0, DEF = 1 };                    // the side the prover wants to win with, and the other one

struct Cells {                                      // a set of cells
    static constexpr int W = (NC + 63) / 64;
    uint64_t w[W]{};
    void set(int c) { w[c >> 6] |= 1ull << (c & 63); }
    void clr(int c) { w[c >> 6] &= ~(1ull << (c & 63)); }
    void flip(int c) { w[c >> 6] ^= 1ull << (c & 63); }
    bool has(int c) const { return w[c >> 6] >> (c & 63) & 1; }
    bool any() const { uint64_t x = 0; for (int i = 0; i < W; i++) x |= w[i]; return x != 0; }
    int count() const { int n = 0; for (int i = 0; i < W; i++) n += std::popcount(w[i]); return n; }
    int first() const { for (int i = 0; i < W; i++) if (w[i]) return i * 64 + std::countr_zero(w[i]); return -1; }
    Cells& operator|=(const Cells& o) { for (int i = 0; i < W; i++) w[i] |= o.w[i]; return *this; }
    Cells& operator&=(const Cells& o) { for (int i = 0; i < W; i++) w[i] &= o.w[i]; return *this; }
    Cells& remove(const Cells& o) { for (int i = 0; i < W; i++) w[i] &= ~o.w[i]; return *this; }
    friend Cells operator|(Cells a, const Cells& b) { return a |= b; }
    friend Cells operator&(Cells a, const Cells& b) { return a &= b; }
    bool operator==(const Cells& o) const { return std::memcmp(w, o.w, sizeof w) == 0; }
    template <class F> void each(F&& f) const {
        for (int i = 0; i < W; i++) for (uint64_t x = w[i]; x; x &= x - 1) f(i * 64 + std::countr_zero(x));
    }
};

struct alignas(32) Lane { uint16_t v[LANES]{}; };   // one 16-bit word per line

inline uint64_t splitmix(uint64_t x) {              // public-domain mixing function, used for the hash numbers
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ x >> 27) * 0x94D049BB133111EBull;
    return x ^ x >> 31;
}

struct Geometry {
    int lineLen[NL];
    Lane mask;                                      // the cells that exist on each line
    uint8_t lineCell[LANES][16];
    uint8_t cellLine[NC][4], cellPos[NC][4];        // direction 0 row, 1 column, 2 diagonal, 3 anti-diagonal
    uint8_t lineDir[NL];
    uint8_t sym[8][NC], symInv[8];                  // the 8 board symmetries as cell maps
    uint64_t zob[2][NC][8];                         // hash of side s on cell c under symmetry k
    Cells full;
    uint8_t dist[NC][NC];                           // king-move distance

    Geometry() {
        std::memset(cellLine, NOLINE, sizeof cellLine);
        std::memset(cellPos, 0, sizeof cellPos);
        std::memset(lineCell, 0, sizeof lineCell);
        int nl = 0;
        const int DR[4] = {0, 1, 1, 1}, DC[4] = {1, 0, 1, -1};
        for (int d = 0; d < 4; d++)
            for (int r = 0; r < N; r++)
                for (int c = 0; c < N; c++) {
                    int pr = r - DR[d], pc = c - DC[d];
                    if (pr >= 0 && pr < N && pc >= 0 && pc < N) continue;   // not the start of a line
                    int len = 0;
                    for (int rr = r, cc = c; rr >= 0 && rr < N && cc >= 0 && cc < N; rr += DR[d], cc += DC[d]) len++;
                    if (len < 5) continue;
                    lineLen[nl] = len; lineDir[nl] = (uint8_t)d; mask.v[nl] = (uint16_t)((1u << len) - 1);
                    for (int k = 0; k < len; k++) {
                        int cell = (r + k * DR[d]) * N + c + k * DC[d];
                        lineCell[nl][k] = (uint8_t)cell;
                        cellLine[cell][d] = (uint8_t)nl;
                        cellPos[cell][d] = (uint8_t)k;
                    }
                    nl++;
                }
        if (nl != NL) { std::fprintf(stderr, "line count %d != %d\n", nl, NL); std::abort(); }
        for (int k = 0; k < 8; k++)                 // mirror columns if k & 4, then k & 3 quarter turns
            for (int r = 0; r < N; r++)
                for (int c = 0; c < N; c++) {
                    int rr = r, cc = c;
                    if (k & 4) cc = N - 1 - cc;
                    for (int t = 0; t < (k & 3); t++) { int nr = cc, nc = N - 1 - rr; rr = nr; cc = nc; }
                    sym[k][r * N + c] = (uint8_t)(rr * N + cc);
                }
        for (int k = 0; k < 8; k++)
            for (int j = 0; j < 8; j++) {
                bool ok = true;
                for (int c = 0; c < NC && ok; c++) ok = sym[j][sym[k][c]] == c;
                if (ok) symInv[k] = (uint8_t)j;
            }
        for (int s = 0; s < 2; s++) for (int c = 0; c < NC; c++) for (int k = 0; k < 8; k++)
            zob[s][c][k] = splitmix((uint64_t)(N * 1000 + 2 * sym[k][c] + s));
        for (int c = 0; c < NC; c++) full.set(c);
        for (int a = 0; a < NC; a++) for (int b = 0; b < NC; b++)
            dist[a][b] = (uint8_t)std::max(std::abs(a / N - b / N), std::abs(a % N - b % N));
    }
};
inline const Geometry G;
constexpr uint64_t DEF_TO_MOVE = 0xD1B54A32D192ED03ull;   // xor-ed into a key when the defender is to move

struct Pos {
    Lane b[2];                                      // stones of each side by line
    Cells st[2];                                    // stones of each side by cell
    uint64_t key[8]{};                              // hash under the 8 symmetries (key[0] = as is)
    int n = 0;                                      // number of stones

    void flip(int c, int s) {
        for (int d = 0; d < 4; d++) { int l = G.cellLine[c][d]; if (l != NOLINE) b[s].v[l] ^= (uint16_t)(1u << G.cellPos[c][d]); }
        for (int k = 0; k < 8; k++) key[k] ^= G.zob[s][c][k];
        st[s].flip(c);
    }
    void flipLight(int c, int s) {                  // lines and key[0] only: enough for a search that undoes it
        for (int d = 0; d < 4; d++) { int l = G.cellLine[c][d]; if (l != NOLINE) b[s].v[l] ^= (uint16_t)(1u << G.cellPos[c][d]); }
        key[0] ^= G.zob[s][c][0];
    }
    void put(int c, int s) { flip(c, s); n++; }
    void del(int c, int s) { flip(c, s); n--; }
    bool empty(int c) const { return !st[0].has(c) && !st[1].has(c); }
    int at(int c) const { return st[0].has(c) ? 0 : st[1].has(c) ? 1 : -1; }
    Cells empties() const { Cells e = G.full; e.remove(st[0]); e.remove(st[1]); return e; }
    // Smallest of the 8 hashes: equal for symmetric positions. `which` receives the symmetry that gives it.
    uint64_t canonKey(int* which = nullptr) const {
        uint64_t m = key[0]; int w = 0;
        for (int k = 1; k < 8; k++) if (key[k] < m) { m = key[k]; w = k; }
        if (which) *which = w;
        return m;
    }
    Pos swapped() const {                           // the same position with the sides exchanged
        Pos q;
        for (int s = 0; s < 2; s++) st[s].each([&](int c) { q.put(c, s ^ 1); });
        return q;
    }
};

// ---------- text ----------
inline std::string cellName(int c) { return std::string(1, (char)('a' + c % N)) + std::to_string(c / N + 1); }
inline int parseCell(const std::string& s) {        // "f6" = column f, row 6 (row 1 is index 0)
    if (s.size() < 2 || s[0] < 'a' || s[0] >= 'a' + N) return -1;
    int r = std::atoi(s.c_str() + 1);
    return r < 1 || r > N ? -1 : (r - 1) * N + (s[0] - 'a');
}
inline std::string boardText(const Pos& p, char a = 'X', char d = 'O') {
    std::string o = "   ";
    for (int c = 0; c < N; c++) { o += (char)('a' + c); o += ' '; }
    o += '\n';
    for (int r = 0; r < N; r++) {
        char b[8]; std::snprintf(b, sizeof b, "%2d ", r + 1); o += b;
        for (int c = 0; c < N; c++) { int v = p.at(r * N + c); o += v == 0 ? a : v == 1 ? d : '.'; o += ' '; }
        o += '\n';
    }
    return o;
}

}  // namespace gp

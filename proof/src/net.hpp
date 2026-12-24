// A tiny learned "intuition" for the threat search. It only decides what to look at first; proofs never depend on it.
//
// Every empty cell gets one code per side: the best shape that side could make there in each of the 4 directions
// (0 dead .. 7 five, order of directions ignored -> 330 codes). Three tables indexed by (attacker code, defender code):
//   value   summed over all empty cells, plus
//   reply   for the cell the defender is about to take -> log-odds that the attacker still wins by threats after it
//   attack  for a cell the attacker may take           -> score, higher for the threat that is likely to win
// Trained by train.cpp on positions the prover itself has solved.
#pragma once
#include "fours.hpp"
#include <cmath>
#include <fstream>

namespace gp {

constexpr int NCODE = 330;

struct Shapes {
    std::vector<uint64_t> seg[16];                  // seg[len][own bits]: 4 bits per cell, segment without enemy stones
    uint16_t code[4096];                            // 4 x 3 bits -> code
    Shapes() {
        for (int L = 5; L <= N; L++) build(L);
        int seen[4096], n = 0;
        std::fill(seen, seen + 4096, -1);
        for (int x = 0; x < 4096; x++) {
            int d[4] = {x & 7, x >> 3 & 7, x >> 6 & 7, x >> 9};
            std::sort(d, d + 4);
            int k = d[0] | d[1] << 3 | d[2] << 6 | d[3] << 9;
            if (seen[k] < 0) seen[k] = n++;
            code[x] = (uint16_t)seen[k];
        }
    }
    void build(int L) {
        const uint32_t S = 1u << L;
        std::vector<uint16_t> five(S), four(S), multi(S), three(S), b3(S), two(S);
        for (uint32_t o = 0; o < S; o++) for (int i = 0; i + 5 <= L; i++) if (std::popcount((31u << i) & o) == 4) five[o] |= (uint16_t)((31u << i) & ~o);
        auto each = [&](auto&& f) { for (uint32_t o = 0; o < S; o++) for (uint32_t e = (S - 1) & ~o; e; e &= e - 1) f(o, o | (e & -e), (uint16_t)(e & -e)); };
        each([&](uint32_t o, uint32_t t, uint16_t b) { if (five[o] & b) return; int k = std::popcount((unsigned)five[t]); if (k) four[o] |= b; if (k > 1) multi[o] |= b; });
        each([&](uint32_t o, uint32_t t, uint16_t b) { if ((five[o] | four[o]) & b) return; if (multi[t] & ~multi[o]) three[o] |= b; else if (four[t] & ~four[o]) b3[o] |= b; });
        each([&](uint32_t o, uint32_t t, uint16_t b) { if (!((five[o] | four[o] | three[o]) & b) && (three[t] & ~three[o])) two[o] |= b; });
        seg[L].assign(S, 0);
        each([&](uint32_t o, uint32_t, uint16_t b) {
            uint64_t k = five[o] & b ? 7 : multi[o] & b ? 6 : four[o] & b ? 5 : three[o] & b ? 4 : b3[o] & b ? 3 : two[o] & b ? 2 : 1;
            seg[L][o] |= k << (4 * std::countr_zero((unsigned)b));
        });
    }
    // Shapes side `own` could make on each cell of line l (4 bits per cell).
    uint64_t line(int l, uint32_t own, uint32_t opp) const {
        uint32_t open = G.mask.v[l] & ~opp;
        uint64_t r = 0;
        while (open) {
            int i = std::countr_zero(open), len = std::countr_one(open >> i);
            if (len >= 5) r |= seg[len][own >> i & ((1u << len) - 1)] << (4 * i);
            open &= ~(((1u << len) - 1) << i);
        }
        return r;
    }
};
inline const Shapes SH;

struct Net {
    int bias = 0;                                   // fixed point, 1/256
    std::vector<int16_t> value, reply, attack;      // [attacker code * NCODE + defender code]
    // Before training: no opinion about the outcome, simple shape scores for the attacker's moves.
    Net() : value(NCODE * NCODE), reply(NCODE * NCODE), attack(NCODE * NCODE) {
        static const int A[8] = {0, 1, 5, 8, 20, 12, 40, 50}, D[8] = {0, 1, 4, 4, 10, 8, 20, 0};
        int own[NCODE], foe[NCODE];
        for (int x = 0; x < 4096; x++) {
            own[SH.code[x]] = foe[SH.code[x]] = 0;
            for (int d = 0; d < 12; d += 3) { own[SH.code[x]] += A[x >> d & 7]; foe[SH.code[x]] += D[x >> d & 7]; }
        }
        for (int x = 0; x < NCODE; x++) for (int y = 0; y < NCODE; y++) attack[x * NCODE + y] = (int16_t)(32 * (own[x] + foe[y]));
    }
    bool load(std::istream& in) {
        Net t; int32_t b = 0;
        in.read((char*)&b, 4); t.bias = b;
        for (auto* v : {&t.value, &t.reply, &t.attack}) in.read((char*)v->data(), (std::streamsize)(v->size() * 2));
        if (!in) return false;
        *this = t;
        return true;
    }
#ifndef __wasi__                                     // no files in the browser
    bool load(const std::string& file) { std::ifstream in(file, std::ios::binary); return load(in); }
    void save(const std::string& file) const {
        std::ofstream o(file, std::ios::binary);
        int32_t b = bias;
        o.write((const char*)&b, 4);
        for (auto* v : {&value, &reply, &attack}) o.write((const char*)v->data(), (std::streamsize)(v->size() * 2));
    }
#endif
};

// Codes and value sum of a position, kept up to date while stones are placed and taken back.
struct Eval {
    uint64_t word[2][NL];                           // shapes by line
    uint16_t raw[2][NC];                            // shapes by cell, 3 bits per direction
    int16_t val[NC];                                // value table entry of each empty cell, 0 for stones
    int sum = 0;                                    // bias + value over the empty cells
    const Net* net = nullptr;
    struct Old { uint16_t r0, r1; int16_t val; uint8_t cell; };
    struct Frame { uint64_t w[2][4]; Old old[4 * N]; int sum, changed; uint8_t cell; };
    std::vector<Frame> frame{std::vector<Frame>(NC + 1)};
    int depth = 0;

    static int index(int a, int d) { return SH.code[a] * NCODE + SH.code[d]; }
    int at(int c) const { return index(raw[0][c], raw[1][c]); }
    int attack(int c) const { return net->attack[at(c)]; }
    int afterReply(int c) const { return sum + net->reply[at(c)]; }   // defender takes c

    void set(const Pos& p, const Net& n) {
        net = &n; depth = 0;
        std::memset(raw, 0, sizeof raw);
        for (int l = 0; l < NL; l++)
            for (int s = 0; s < 2; s++) {
                uint64_t w = word[s][l] = SH.line(l, p.b[s].v[l], p.b[s ^ 1].v[l]);
                for (int i = 0; w; i++, w >>= 4) raw[s][G.lineCell[l][i]] |= (uint16_t)((w & 7) << (3 * G.lineDir[l]));
            }
        sum = n.bias;
        std::memset(val, 0, sizeof val);
        p.empties().each([&](int c) { sum += val[c] = n.value[at(c)]; });
    }
    // Call right after a stone was put on c.
    void push(const Pos& p, int c) {
        Frame& f = frame[(size_t)depth++];
        const int16_t* v = net->value.data();
        int now = sum - val[c], k = 0;
        f.sum = sum; f.cell = (uint8_t)c;
        f.old[k++] = {raw[0][c], raw[1][c], val[c], (uint8_t)c};
        val[c] = 0;
        for (int d = 0; d < 4; d++) {
            int l = G.cellLine[c][d], sh = 3 * d;
            if (l == NOLINE) continue;
            uint32_t a = p.b[0].v[l], b = p.b[1].v[l];
            uint64_t x = SH.line(l, a, b), y = SH.line(l, b, a), diff = (x ^ word[0][l]) | (y ^ word[1][l]);
            f.w[0][d] = word[0][l]; f.w[1][d] = word[1][l];
            word[0][l] = x; word[1][l] = y;
            while (diff) {
                int i = std::countr_zero(diff) >> 2, t = G.lineCell[l][i];
                diff &= ~(15ull << (4 * i));
                if ((a | b) >> i & 1) continue;      // a stone: its shapes are never read
                f.old[k++] = {raw[0][t], raw[1][t], val[t], (uint8_t)t};
                raw[0][t] = (uint16_t)((raw[0][t] & ~(7 << sh)) | (int)(x >> (4 * i) & 7) << sh);
                raw[1][t] = (uint16_t)((raw[1][t] & ~(7 << sh)) | (int)(y >> (4 * i) & 7) << sh);
                int16_t w = v[at(t)];
                now += w - val[t]; val[t] = w;
            }
        }
        sum = now; f.changed = k;
    }
    void pop() {
        const Frame& f = frame[(size_t)--depth];
        for (int i = f.changed; i-- > 0; ) { const Old& o = f.old[i]; raw[0][o.cell] = o.r0; raw[1][o.cell] = o.r1; val[o.cell] = o.val; }
        for (int d = 0; d < 4; d++) { int l = G.cellLine[f.cell][d]; if (l != NOLINE) { word[0][l] = f.w[0][d]; word[1][l] = f.w[1][d]; } }
        sum = f.sum;
    }
};

}  // namespace gp

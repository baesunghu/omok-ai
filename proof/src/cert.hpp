// Certificates: what a finished proof leaves behind, and what check.cpp verifies.
//
// A certificate maps positions (attacker to move) to one attacker move. Positions already won by continuous fours are
// not listed. File layout:
//   text header:  gomoku-certificate 1 / size N / attacker black|white / start <moves> / lines <count> / data
//   per line:     attacker bitset, defender bitset (bit i of byte i/8 = cell i = row * N + column), move (1 byte)
// Each position is stored once, as the smallest byte string among its 8 symmetric images.
#pragma once
#include "fours.hpp"
#include <algorithm>
#include <fstream>
#include <unordered_map>

namespace gp {

constexpr int BYTES = (NC + 7) / 8;

struct Certificate {
    // Every position has exactly one move and one zone. If two proofs reach the same position, the later one reuses
    // the entry of the earlier one; otherwise a zone could belong to a strategy that is no longer in the table.
    struct Entry { uint8_t move; Zone zone; };       // in the orientation of the key
    std::unordered_map<std::string, Entry> lines;

    static std::string bytes(const Pos& p, int k) {
        std::string s((size_t)(2 * BYTES), '\0');
        for (int side = 0; side < 2; side++) p.st[side].each([&](int c) { int t = G.sym[k][c]; char& x = s[(size_t)(side * BYTES + t / 8)]; x = (char)(x | 1 << (t % 8)); });
        return s;
    }
    static std::string key(const Pos& p, int& sym) {
        std::string best;
        for (int k = 0; k < 8; k++) { std::string s = bytes(p, k); if (!k || s < best) { best = s; sym = k; } }
        return best;
    }
    static Cells turn(const Cells& c, const uint8_t* map) { Cells o; c.each([&](int x) { o.set(map[x]); }); return o; }

    const Entry* find(const Pos& p, Zone* zone) const {
        int k = 0;
        auto it = lines.find(key(p, k));
        if (it == lines.end()) return nullptr;
        if (zone) for (int j = 1; j < 4; j++) zone->z[j] = turn(it->second.zone.z[j], G.sym[G.symInv[k]]);
        return &it->second;
    }
    void add(const Pos& p, int move, const Zone& zone) {
        int k = 0;
        std::string s = key(p, k);
        Entry e{G.sym[k][move], {}};
        for (int j = 1; j < 4; j++) e.zone.z[j] = turn(zone.z[j], G.sym[k]);
        lines.try_emplace(s, e);
    }
    void write(const std::string& file, const std::string& attacker, const std::string& start) const {
        std::vector<const std::pair<const std::string, Entry>*> v;
        for (auto& x : lines) v.push_back(&x);
        std::sort(v.begin(), v.end(), [](auto* a, auto* b) { return a->first < b->first; });
        std::ofstream o(file, std::ios::binary);
        o << "gomoku-certificate 1\nsize " << N << "\nattacker " << attacker << "\nstart " << start << "\nlines " << v.size() << "\ndata\n";
        for (auto* x : v) { o.write(x->first.data(), (std::streamsize)x->first.size()); o.write((const char*)&x->second.move, 1); }
    }
};

}  // namespace gp

// Independent checker for proof certificates. Shares no code and no theory with the prover: it knows the rules of
// freestyle gomoku, tries EVERY defender reply, and never prunes.
//
//   check <file.cert> [threads]
//
// A certificate is a list of lines "in this position (attacker to move) the attacker plays m". A line is correct if
// after m every legal defender reply leaves a position in which the attacker
//   (1) wins by continuous fours (searched here exhaustively), or
//   (2) finds the new position in the certificate again, or
//   (3) can keep following the strategy the certificate gives for "the defender passed": the reply is treated as an
//       extra stone the strategy does not know about, and the whole strategy is played out with that stone on the
//       board, again against every defender reply.
// Case (2) always refers to a position with more stones, so if all lines are correct, all positions are won.
// Finally the claimed starting position must itself be a line (attacker to move) or every reply in it must satisfy
// (1), (2) or (3) (defender to move). A certificate can leave out some replies to the starting position ("except" in
// its header); then the claim says so.
//
// Data structure (different from the prover on purpose): every 5-cell window keeps a counter
// attacker stones + 6 * defender stones, so 4 means "attacker completes a five here", 24 the same for the defender.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static int N, NC, BYTES;                                     // board size, cells, bytes per bitset
static std::vector<std::vector<int>> windowCells, windowsOf; // 5 cells of each window; windows through each cell
static std::vector<std::vector<int>> symmetry;               // 8 maps cell -> cell

static void geometry(int n) {
    N = n; NC = n * n; BYTES = (NC + 7) / 8;
    windowsOf.assign((size_t)NC, {});
    const int dir[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};
    for (int r = 0; r < N; r++) for (int c = 0; c < N; c++) for (auto& d : dir) {
        int er = r + 4 * d[0], ec = c + 4 * d[1];
        if (er < 0 || er >= N || ec < 0 || ec >= N) continue;
        std::vector<int> w;
        for (int k = 0; k < 5; k++) w.push_back((r + k * d[0]) * N + c + k * d[1]);
        for (int x : w) windowsOf[(size_t)x].push_back((int)windowCells.size());
        windowCells.push_back(w);
    }
    for (int k = 0; k < 8; k++) {
        std::vector<int> m;
        for (int r = 0; r < N; r++) for (int c = 0; c < N; c++) {
            int a = k & 1 ? N - 1 - r : r, b = k & 2 ? N - 1 - c : c;
            m.push_back(k & 4 ? b * N + a : a * N + b);
        }
        symmetry.push_back(m);
    }
}

// ---------- certificate: canonical position -> move ----------
// A position is written as attacker bitset followed by defender bitset (bit i of byte i/8 = cell i = row * N + column).
// Of the 8 symmetric images the one whose byte string is smallest is stored.
static std::unordered_map<std::string, uint8_t> table;

struct Rng { uint64_t s; uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; } };
struct Key { uint64_t a, b; bool operator==(const Key& o) const { return a == o.a && b == o.b; } };
struct KeyHash { size_t operator()(const Key& k) const { return (size_t)(k.a ^ k.b * 0x9E3779B97F4A7C15ull); } };
static std::vector<Key> stoneKey[3];                         // attacker stone, defender stone, extra-stone marker

struct Board {
    std::vector<uint8_t> code;                               // per window
    std::vector<int8_t> at;                                  // -1 empty, 0 attacker, 1 defender
    Key key{0, 0};
    long fourNodes = 0;
    std::unordered_set<uint64_t> noFours;                    // positions without a win by fours (attacker to move)

    Board() : code(windowCells.size(), 0), at((size_t)NC, -1) {}
    void put(int c, int s) { at[(size_t)c] = (int8_t)s; for (int w : windowsOf[(size_t)c]) code[(size_t)w] = (uint8_t)(code[(size_t)w] + (s ? 6 : 1)); toggle(c, s); }
    void del(int c, int s) { at[(size_t)c] = -1; for (int w : windowsOf[(size_t)c]) code[(size_t)w] = (uint8_t)(code[(size_t)w] - (s ? 6 : 1)); toggle(c, s); }
    void toggle(int c, int kind) { key.a ^= stoneKey[kind][(size_t)c].a; key.b ^= stoneKey[kind][(size_t)c].b; }
    bool madeFive(int c, int s) const { for (int w : windowsOf[(size_t)c]) if (code[(size_t)w] == (s ? 30 : 5)) return true; return false; }
    template <class F> bool windowsWith(int value, F&& f) const {   // f(window) until it returns false
        const uint8_t* b = code.data(); const uint8_t* e = b + code.size();
        for (const uint8_t* p = b; (p = (const uint8_t*)std::memchr(p, value, (size_t)(e - p))); p++) if (!f((size_t)(p - b))) return false;
        return true;
    }
    int hole(size_t w) const { for (int c : windowCells[w]) if (at[(size_t)c] < 0) return c; return -1; }

    // Attacker to move: does he win with fours only? Exhaustive.
    bool fours() {
        if (!windowsWith(4, [](size_t) { return false; })) return true;                     // completes a five
        int must = -1;
        if (!windowsWith(24, [&](size_t w) { int c = hole(w); if (must >= 0 && must != c) return false; must = c; return true; })) return false;
        if (noFours.count(key.a)) return false;
        fourNodes++;
        std::vector<std::pair<int, int>> pairs;              // (move, completing cell)
        windowsWith(3, [&](size_t w) {
            int e[2], k = 0;
            for (int c : windowCells[w]) if (at[(size_t)c] < 0) e[k++] = c;
            if (must < 0 || must == e[0]) pairs.push_back({e[0], e[1]});
            if (must < 0 || must == e[1]) pairs.push_back({e[1], e[0]});
            return true;
        });
        std::sort(pairs.begin(), pairs.end());
        pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
        for (size_t i = 0; i + 1 < pairs.size(); i++) if (pairs[i].first == pairs[i + 1].first) return true;   // two completing cells
        for (auto [a, d] : pairs) {
            put(a, 0); put(d, 1);
            bool ok = fours();
            del(d, 1); del(a, 0);
            if (ok) return true;
        }
        noFours.insert(key.a);
        return false;
    }

    // Move of the certificate for this position without the stones in `extra`; -1 if the position is not listed.
    int lookup(const std::vector<int>& extra) const {
        std::string best; int bestSym = -1;
        for (int k = 0; k < 8; k++) {
            std::string s((size_t)(2 * BYTES), '\0');
            for (int c = 0; c < NC; c++) if (at[(size_t)c] >= 0) { int t = symmetry[(size_t)k][(size_t)c]; char& x = s[(size_t)(at[(size_t)c] * BYTES + t / 8)]; x = (char)(x | 1 << (t % 8)); }
            for (int c : extra) { int t = symmetry[(size_t)k][(size_t)c]; char& x = s[(size_t)(BYTES + t / 8)]; x = (char)(x & ~(1 << (t % 8))); }
            if (bestSym < 0 || s < best) { best = s; bestSym = k; }
        }
        auto it = table.find(best);
        if (it == table.end()) return -1;
        for (int c = 0; c < NC; c++) if (symmetry[(size_t)bestSym][(size_t)c] == it->second) return c;
        return -1;
    }

    // ---------- the check ----------
    std::unordered_set<Key, KeyHash> done;                   // (position, extra stones) already verified in this line
    std::string why;
    bool fail(const char* what, int c) { if (why.empty()) { why = what; why += " at "; why += (char)('a' + c % N); why += std::to_string(c / N + 1); } return false; }

    // Attacker to move, following the certificate's strategy for the position without `extra`.
    bool follow(std::vector<int>& extra) {
        if (fours()) return true;
        if (done.count(key)) return true;
        int m = lookup(extra);
        if (m < 0) return fail("no line for this position", 0);
        if (at[(size_t)m] >= 0) return fail("strategy move is occupied", m);
        put(m, 0);
        bool ok = madeFive(m, 0) || replies(extra);
        del(m, 0);
        if (ok) done.insert(key);
        return ok;
    }
    // Defender to move: every legal reply must lose. leftOut: only for the first move of the claim, never further down.
    bool replies(std::vector<int>& extra, const std::vector<int>& leftOut = {}) {
        int five = -1; bool two = false;                     // cells where the attacker completes a five next
        windowsWith(4, [&](size_t w) { int c = hole(w); if (five >= 0 && five != c) two = true; five = c; return !two; });
        if (std::find(at.begin(), at.end(), -1) == at.end()) return fail("the board is full: a draw", 0);
        for (int c = 0; c < NC; c++) {
            if (at[(size_t)c] >= 0 || std::find(leftOut.begin(), leftOut.end(), c) != leftOut.end()) continue;
            put(c, 1);
            bool ok;
            if (madeFive(c, 1)) ok = fail("defender completes five", c);
            else if (two || (five >= 0 && five != c)) ok = true;       // the attacker completes a five
            else if (fours()) ok = true;                                // (1)
            else {
                ok = false;
                if (lookup(extra) >= 0) ok = extra.empty() || follow(extra);                    // (2)
                if (!ok) {                                                                      // (3)
                    extra.push_back(c); toggle(c, 2);
                    if (lookup(extra) >= 0) ok = follow(extra);
                    extra.pop_back(); toggle(c, 2);
                }
                if (!ok) fail("reply without an answer", c);
            }
            del(c, 1);
            if (!ok) return false;
        }
        return true;
    }
};

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: check <file.cert> [threads]\n"); return 2; }
    std::ifstream in(argv[1], std::ios::binary);
    std::string line, start, attacker, except; int size = 0; size_t count = 0;
    std::getline(in, line);
    if (line != "gomoku-certificate 1") { std::printf("not a certificate\n"); return 2; }
    while (std::getline(in, line) && line != "data") {
        std::istringstream s(line); std::string k; s >> k;
        if (k == "size") s >> size;
        else if (k == "attacker") s >> attacker;
        else if (k == "start") std::getline(s, start);
        else if (k == "except") std::getline(s >> std::ws, except);
        else if (k == "lines") s >> count;
    }
    if (size < 5 || size > 15 || (attacker != "black" && attacker != "white")) { std::printf("bad header\n"); return 2; }
    geometry(size);
    std::vector<std::string> pos(count);
    std::vector<uint8_t> move(count);
    for (size_t i = 0; i < count; i++) {
        pos[i].resize((size_t)(2 * BYTES));
        in.read(pos[i].data(), 2 * BYTES); in.read((char*)&move[i], 1);
        if (!in) { std::printf("file is cut off\n"); return 2; }
        table[pos[i]] = move[i];
    }
    Rng rng{0x2545F4914F6CDD1Dull};
    for (auto& v : stoneKey) for (int c = 0; c < NC; c++) { uint64_t a = rng.next(), b = rng.next(); v.push_back({a, b}); }

    auto t0 = std::chrono::steady_clock::now();
    auto seconds = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    std::atomic<size_t> next{0}, bad{0}; std::atomic<long> nodes{0};
    std::mutex mu;
    int threads = argc > 2 ? std::max(1, std::atoi(argv[2])) : (int)std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++) pool.emplace_back([&] {
        Board b;
        for (size_t i; (i = next++) < count; ) {
            std::vector<std::pair<int, int>> on;
            bool ok = move[i] < NC;
            for (int s = 0; s < 2; s++) for (int c = 0; c < NC; c++) if (pos[i][(size_t)(s * BYTES + c / 8)] >> (c % 8) & 1) { if (b.at[(size_t)c] >= 0) ok = false; else { b.put(c, s); on.push_back({c, s}); } }
            for (uint8_t w : b.code) if (w == 5 || w == 30) ok = false;         // the game would be over
            if (!ok) b.why = "malformed line";
            if (ok) {
                int m = move[i];
                std::vector<int> extra;
                if (b.at[(size_t)m] >= 0) { ok = b.fail("move is occupied", m); }
                else { b.put(m, 0); ok = b.madeFive(m, 0) || b.replies(extra); b.del(m, 0); }
            }
            if (!ok) { bad++; std::lock_guard<std::mutex> l(mu); if (bad <= 5) { std::printf("line %zu is wrong: %s\n", i, b.why.c_str()); for (int r = 0; r < N; r++) { for (int c = 0; c < N; c++) std::printf("%c ", ".AD"[b.at[(size_t)(r * N + c)] + 1]); std::printf("\n"); } } }
            b.why.clear(); b.done.clear();
            if (b.noFours.size() > 4000000) b.noFours.clear();
            while (!on.empty()) { b.del(on.back().first, on.back().second); on.pop_back(); }
            if (t == 0 && i % 64 == 0 && seconds() > 5) { static double last = 0; if (seconds() - last > 10) { last = seconds(); std::fprintf(stderr, "  %zu / %zu lines, %.0fs\n", i, count, last); } }
        }
        nodes += b.fourNodes;
    });
    for (auto& t : pool) t.join();

    // the claim itself: "start" lists the moves from the empty board, black first
    Board b; std::istringstream s(start); std::string mv; int n = 0; bool ok = true;
    int att = attacker == "black" ? 0 : 1;
    while (s >> mv) {
        int c = (std::atoi(mv.c_str() + 1) - 1) * N + (mv[0] - 'a'), side = (n++ & 1) == att ? 0 : 1;
        if (c < 0 || c >= NC || b.at[(size_t)c] >= 0) { ok = false; break; }
        b.put(c, side);
    }
    bool attackerToMove = (n & 1) == att;
    std::vector<int> none, leftOut;
    std::istringstream e(except);
    while (e >> mv) { leftOut.push_back((std::atoi(mv.c_str() + 1) - 1) * N + (mv[0] - 'a')); ok = ok && !attackerToMove; }
    if (ok) ok = attackerToMove ? b.fours() || b.lookup(none) >= 0 : b.replies(none, leftOut);
    bool all = ok && bad == 0;
    std::printf("%s: %zu lines, %zu wrong; start position %s; %.1fs, %ld fours nodes\n", all ? "VERIFIED" : "REJECTED", count, bad.load(), ok ? "covered" : "NOT covered", seconds(), nodes.load());
    if (all) std::printf("claim: %dx%d freestyle,%s%s, %s to move: %s wins%s\n", N, N, start.empty() ? " empty board" : "", start.c_str(), (n & 1) ? "white" : "black", attacker.c_str(),
                         except.empty() ? "" : (" after every reply except " + except).c_str());
    return all ? 0 : 1;
}

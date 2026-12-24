// Cross-checks of the fast code against a deliberately naive re-implementation that only knows
// "five or more in a row wins". Everything is random but seeded; exits non-zero on a mismatch.
#include "../src/threat.hpp"
#include <chrono>
#include <random>
using namespace gp;

static int fails = 0;
#define CHECK(x, ...) do { if (!(x)) { if (fails++ < 5) { std::printf("FAILED line %d %s  ", __LINE__, #x); std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

// ---------- naive board: a character array and loops ----------
struct Naive {
    signed char b[N][N];
    explicit Naive(const Pos& p) { for (int c = 0; c < NC; c++) b[c / N][c % N] = (signed char)p.at(c); }
    signed char& at(int c) { return b[c / N][c % N]; }
    int run(int r, int c, int dr, int dc, int s) const {   // stones of s through (r,c) in one direction, (r,c) counted as s
        int k = 1;
        for (int g = -1; g <= 1; g += 2)
            for (int i = 1;; i++) { int y = r + g * i * dr, x = c + g * i * dc; if (y < 0 || y >= N || x < 0 || x >= N || b[y][x] != s) break; k++; }
        return k;
    }
    bool makesFive(int c, int s) const {
        return run(c / N, c % N, 0, 1, s) >= 5 || run(c / N, c % N, 1, 0, s) >= 5 || run(c / N, c % N, 1, 1, s) >= 5 || run(c / N, c % N, 1, -1, s) >= 5;
    }
    std::vector<int> fives(int s) const { std::vector<int> v; for (int c = 0; c < NC; c++) if (b[c / N][c % N] < 0 && makesFive(c, s)) v.push_back(c); return v; }
    // Side s to move wins with fours only (plain exhaustive search, no tables).
    bool vcf(int s, int& budget) {
        if (!fives(s).empty()) return true;
        std::vector<int> t = fives(1 - s);
        if (t.size() > 1 || budget-- <= 0) return false;
        for (int c = 0; c < NC; c++) {
            if (at(c) >= 0 || (t.size() == 1 && t[0] != c)) continue;
            at(c) = (signed char)s;
            std::vector<int> f = fives(s);
            bool win = f.size() >= 2;
            if (f.size() == 1) { at(f[0]) = (signed char)(1 - s); win = vcf(s, budget); at(f[0]) = -1; }
            at(c) = -1;
            if (win) return true;
        }
        return false;
    }
};

static Pos randomPos(std::mt19937& rng, int stones, int spread) {   // clustered random stones, no five on the board
    Pos p; int s = 0, guard = 0;
    std::vector<int> on;
    while (p.n < stones && guard++ < 2000) {
        int c = (int)(rng() % NC);
        if (!on.empty()) { int o = on[rng() % on.size()]; int r = o / N + (int)(rng() % (2 * (unsigned)spread + 1)) - spread, k = o % N + (int)(rng() % (2 * (unsigned)spread + 1)) - spread; if (r < 0 || r >= N || k < 0 || k >= N) continue; c = r * N + k; }
        if (!p.empty(c) || Naive(p).makesFive(c, s)) continue;
        p.put(c, s); on.push_back(c); s ^= 1;
    }
    return p;
}

template <int S> static long patternsOf(const Pos& p) {
    Naive q(p); Pat a; Lane z[4];
    patterns<S>(p, a); liveWindows<S>(p, z);
    const int DR[4] = {0, 1, 1, 1}, DC[4] = {1, 0, 1, -1};
    long cells = 0;
    for (int l = 0; l < NL; l++) {
        int d = G.lineDir[l], len = G.lineLen[l];
        auto cell = [&](int i) { return (int)G.lineCell[l][i]; };
        auto five = [&](int i, int s) { int x = cell(i); return q.at(x) < 0 && q.run(x / N, x % N, DR[d], DC[d], s) >= 5; };
        auto completions = [&] { std::vector<int> v; for (int i = 0; i < len; i++) if (five(i, S)) v.push_back(i); return v; };
        bool offered = !completions().empty();
        for (int i = 0; i < len; i++) {
            auto bit = [&](const Lane& x) { return (bool)(x.v[l] >> i & 1); };
            bool open = q.at(cell(i)) < 0;
            CHECK(bit(a.five) == five(i, S), "five");
            CHECK(bit(a.foe) == five(i, 1 - S), "foe five");
            for (int need = 1; need <= 3; need++) {      // live windows through this cell with >= need own stones
                bool in = false;
                for (int b = std::max(0, i - 4); open && b <= i && b + 5 <= len; b++) {
                    int own = 0, foe = 0;
                    for (int k = b; k < b + 5; k++) { int v = q.at(cell(k)); own += v == S; foe += v == 1 - S; }
                    in |= !foe && own >= need;
                }
                CHECK(in == bit(z[need]), "live window %d", need);
            }
            cells++;
            if (offered) continue;                       // `four` and `multi` are only used when no five is on offer
            std::vector<int> v;
            if (open) { q.at(cell(i)) = S; v = completions(); q.at(cell(i)) = -1; }
            CHECK(bit(a.four) == (v.size() >= 1), "four");
            CHECK(bit(a.multi) == (v.size() >= 2), "multi");
        }
    }
    return cells;
}

static void testPatterns(std::mt19937& rng) {
    long cells = 0;
    Net net; for (auto& x : net.value) x = (int16_t)(rng() % 2000 - 1000);
    for (int it = 0; it < 60000 / NC; it++) {
        Pos p = randomPos(rng, 4 + (int)(rng() % (NC * 2 / 3)), 2);
        cells += patternsOf<0>(p) + patternsOf<1>(p);
        // evaluation updated move by move = evaluation from scratch; undoing restores everything
        Eval e, f; e.set(p, net); Eval start = e; Pos q = p; std::vector<std::pair<int, int>> mv;
        for (int k = 0; k < 12; k++) {
            int c = (int)(rng() % NC), s = (int)(rng() & 1);
            if (!q.empty(c)) continue;
            q.put(c, s); e.push(q, c); mv.push_back({c, s}); f.set(q, net);
            CHECK(e.sum == f.sum, "value sum %d %d", e.sum, f.sum);
            q.empties().each([&](int x) { CHECK(e.at(x) == f.at(x), "code at %d", x); });
        }
        for (; !mv.empty(); mv.pop_back()) { q.del(mv.back().first, mv.back().second); e.pop(); }
        CHECK(e.sum == start.sum && !std::memcmp(e.word, start.word, sizeof e.word) && !std::memcmp(q.key, p.key, sizeof p.key) && !std::memcmp(q.b, p.b, sizeof p.b) && q.st[0] == p.st[0] && q.n == p.n, "undo");
        p.empties().each([&](int x) { CHECK(e.at(x) == start.at(x), "undo code"); });
        int k = (int)(rng() % 8); Pos im;                // symmetric images share the canonical key
        for (int c = 0; c < NC; c++) if (p.at(c) >= 0) im.put(G.sym[k][c], p.at(c));
        CHECK(im.canonKey() == p.canonKey(), "symmetry");
        int w; uint64_t key = p.canonKey(&w); Pos can;
        for (int c = 0; c < NC; c++) if (p.at(c) >= 0) can.put(G.sym[w][c], p.at(c));
        CHECK(can.key[0] == key, "canonical orientation");
    }
    std::printf("patterns   %ld line cells agree, evaluation updates and symmetry too\n", cells);
}

// The line found by Fours, with extra defender stones, played out by the naive rules.
static bool lineHolds(const Pos& p, const Fours& v, const std::vector<int>& extra) {
    Naive q(p);
    for (int x : extra) q.at(x) = 1;
    for (int i = 0; i < v.len; i++) {
        std::vector<int> foe = q.fives(1), own = q.fives(0);
        int a = v.a[i];
        if (q.at(a) >= 0) return false;
        if (std::find(own.begin(), own.end(), a) != own.end()) return true;
        if (foe.size() > 1 || (foe.size() == 1 && foe[0] != a)) return false;
        q.at(a) = 0;
        std::vector<int> f = q.fives(0);
        if (f.empty()) return false;
        if (i + 1 == v.len) return f.size() >= 2;
        if (f.size() > 1) return true;                   // an extra completing cell appeared: wins at once
        if (f[0] != v.d[i]) return false;
        q.at(f[0]) = 1;
    }
    return false;
}

static void testFours(std::mt19937& rng) {
    Fours v; int wins = 0, losses = 0, skipped = 0; long one = 0, more = 0;
    for (int it = 0; it < 240000 / NC; it++) {
        Pos p = randomPos(rng, 8 + (int)(rng() % 30), 2);
        int budget = 400;
        bool a = Naive(p).vcf(0, budget), b = v.run<0>(p, 1u << 30);
        if (!a && budget <= 0) { skipped++; continue; }
        CHECK(a == b, "naive %d fast %d", a, b);
        if (!b) { losses++; continue; }
        wins++;
        CHECK(lineHolds(p, v, {}), "line");
        Zone z; v.zone<0>(p, z);
        CHECK(v.zone1<0>(p) == z.z[1], "zone1");
        for (int c = 0; c < NC; c++) if (p.empty(c) && !z.z[1].has(c)) { one++; CHECK(lineHolds(p, v, {c}), "one extra stone at %s", cellName(c).c_str()); }
        for (int k = 0; k < 30; k++) {
            int c = (int)(rng() % NC), e = (int)(rng() % NC), f = (int)(rng() % NC);
            if (c == e || e == f || c == f || !p.empty(c) || !p.empty(e) || !p.empty(f) || z.z[1].has(c) || z.z[2].has(e)) continue;
            more++; CHECK(lineHolds(p, v, {c, e}), "two extra stones");
            if (!z.z[3].has(f)) CHECK(lineHolds(p, v, {c, e, f}), "three extra stones");
        }
    }
    std::printf("fours      %d wins and %d non-wins agree (%d skipped); lines survive %ld single and %ld multiple stones outside the zone\n", wins, losses, skipped, one, more);
}

int main() {
    std::mt19937 rng(20261224);
    auto t0 = std::chrono::steady_clock::now();
    testPatterns(rng);
    testFours(rng);
    std::printf("board %d: %s in %.1fs\n", N, fails ? "FAILED" : "all good", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return fails != 0;
}

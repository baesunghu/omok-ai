// Threat search: does the attacker (side ATT, to move) win by an unbroken series of threats?
//
// Two layers.
//   Vcf     continuous fours: every attacker move makes a four, so every defender reply is forced.
//   Threat  every attacker move threatens a Vcf ("if you pass, I win with fours"); the defender may answer anything.
//           Solved with depth-first proof-number search on an explicit graph.
//
// Which defender replies have to be searched? If the attacker has a winning line when the defender passes, a real
// reply can only matter if it touches that line. The set of cells that can matter is the "zone" of the line:
//   - every cell the line uses (attacker moves, forced replies, completing cells), and
//   - every empty cell of a window without attacker stones that already holds 3 defender stones at some point of the
//     line where the attacker is to move (an extra stone there would make a four and break the forcing order).
// A stone outside the zone leaves the line intact, so those replies lose to the same line.
//
// Zones of higher order handle several extra stones at once. For a line, zone[k] uses windows with >= 4-k defender
// stones. If extra stones s1..sk are on the board and sj is outside zone[j] for every j, the line still works: a
// window that becomes a four would hold c old stones and m of the extra ones, c + m >= 4; the largest index j of
// those m is >= m, and sj outside zone[j] means c < 4 - j <= 4 - m. Contradiction.
// For a tree: zone[j](defender node) = replies searched + zone[j] of every child + zone[j+1] of the passing line,
// because a reply outside the searched set is itself one extra stone for the passing line.
#pragma once
#include "board.hpp"
#include <unordered_map>

namespace gp {

constexpr uint8_t NONE = 255;
constexpr uint32_t INF = 1u << 28;

struct Zone {                       // z[1..3]; z[0] unused
    Cells z[4];
    void add(int c) { for (int k = 1; k < 4; k++) z[k].set(c); }
    void add(const Cells& s) { for (int k = 1; k < 4; k++) z[k] |= s; }
    Zone& operator|=(const Zone& o) { for (int k = 1; k < 4; k++) z[k] |= o.z[k]; return *this; }
};

// Zone contribution of a position where the attacker (side S) is to move: cells of the defender's live windows.
template <int S> inline void addWindows(const Pos& p, Zone& z) {
    constexpr int D = S ^ 1;
    for (int l = 0; l < NL; l++) {
        if (!p.bits[D][l]) continue;
        const Rec& r = p.rec[D][l];
        const uint8_t* cell = G.lineCell[l];
        for (unsigned x = r.z3; x; x &= x - 1) z.z[1].set(cell[std::countr_zero(x)]);
        for (unsigned x = r.z2; x; x &= x - 1) z.z[2].set(cell[std::countr_zero(x)]);
        for (unsigned x = r.z1; x; x &= x - 1) z.z[3].set(cell[std::countr_zero(x)]);
    }
}

// ---------- continuous fours ----------
struct Vcf {
    std::vector<uint64_t> dead;      // positions (with side) from which the search ran to the end without a win
    uint64_t mask;
    uint64_t nodes = 0, stop = 0;
    bool aborted = false;
    uint8_t a[NC], d[NC];            // the line found: attacker moves and forced replies
    int len = 0;                     // a[len-1] completes a five or makes a double four

    explicit Vcf(int bits = 18) : dead(1ull << bits), mask((1ull << bits) - 1) {}

    // Side S to move: can it win with fours only? Sets `aborted` when the node limit stopped the search.
    template <int S> bool run(Pos& p, uint64_t limit) {
        aborted = false; stop = nodes + limit;
        return dfs<S>(p, 0);
    }

    template <int S> bool dfs(Pos& p, int depth) {
        constexpr int D = S ^ 1;
        if (p.has5[S].any()) {
            int l = p.has5[S].first();
            a[depth] = G.lineCell[l][std::countr_zero((unsigned)p.rec[S][l].five)]; d[depth] = NONE; len = depth + 1;
            return true;
        }
        int must = -1;
        if (p.has5[D].any()) {
            Cells f = p.fives(D);
            if (f.count() > 1) return false;
            must = f.first();
        }
        struct M { uint8_t a, f; } mv[NC];
        int k = 0;
        Cells seen;
        for (int i = 0; i < Lines::W; i++)
            for (uint64_t m = p.has4[S].w[i]; m; m &= m - 1) {
                int l = i * 64 + std::countr_zero(m);
                const Rec& r = p.rec[S][l];
                for (unsigned x = r.four; x; x &= x - 1) {
                    int b = std::countr_zero(x), c = G.lineCell[l][b];
                    if (must >= 0 && c != must) continue;
                    if ((r.multi >> b & 1) || seen.has(c)) { a[depth] = (uint8_t)c; d[depth] = NONE; len = depth + 1; return true; }
                    seen.set(c);
                    mv[k++] = {(uint8_t)c, G.lineCell[l][b + (int)(r.block >> (4 * b) & 15) - 8]};
                }
            }
        if (!k) return false;
        if (nodes >= stop) { aborted = true; return false; }
        nodes++;
        uint64_t key = p.key[0] ^ (S ? 0xA5A5F00DDEADBEEFull : 0);
        if (dead[key & mask] == key) return false;
        for (int i = 0; i < k; i++) {
            p.put(mv[i].a, S); p.put(mv[i].f, D);
            bool ok = dfs<S>(p, depth + 1);
            p.del(mv[i].f, D); p.del(mv[i].a, S);
            if (ok) { a[depth] = mv[i].a; d[depth] = mv[i].f; return true; }
            if (aborted) return false;
        }
        dead[key & mask] = key;
        return false;
    }

    // Zone of the line just found, starting from the position it was found in.
    template <int S> void zone(Pos& p, Zone& z) {
        for (int i = 0; i < len; i++) {
            addWindows<S>(p, z);
            z.add(a[i]);
            if (i + 1 < len) { z.add(d[i]); p.put(a[i], S); p.put(d[i], S ^ 1); }
            else if (!p.fives(S).has(a[i])) { p.put(a[i], S); z.add(p.fives(S)); p.del(a[i], S); }
        }
        for (int i = len - 2; i >= 0; i--) { p.del(d[i], S ^ 1); p.del(a[i], S); }
    }
    // Order 1 only (used in the inner loop).
    template <int S> Cells zone1(Pos& p) {
        constexpr int D = S ^ 1;
        Cells z;
        for (int i = 0; i < len; i++) {
            p.has4[D].each([&](int l) { for (unsigned x = p.rec[D][l].z3; x; x &= x - 1) z.set(G.lineCell[l][std::countr_zero(x)]); });
            p.has5[D].each([&](int l) { for (unsigned x = p.rec[D][l].z3; x; x &= x - 1) z.set(G.lineCell[l][std::countr_zero(x)]); });
            z.set(a[i]);
            if (i + 1 < len) { z.set(d[i]); p.put(a[i], S); p.put(d[i], D); }
            else if (!p.fives(S).has(a[i])) { p.put(a[i], S); z |= p.fives(S); p.del(a[i], S); }
        }
        for (int i = len - 2; i >= 0; i--) { p.del(d[i], D); p.del(a[i], S); }
        return z;
    }
};

// ---------- threats ----------
struct CertEntry { uint64_t key; uint8_t move; };   // canonical position with the attacker to move -> attacker move

struct Threat {
    struct Node { uint64_t key; uint32_t pn, dn, ch; uint16_t nch; uint8_t state, isAnd; };   // state 0 new, 1 expanded
    struct Child { uint32_t node; uint8_t move, prior; uint16_t pad; };                       // node 0 = not created yet
    Vcf vcf;
    std::vector<Node> node;
    std::vector<Child> child;
    std::vector<uint32_t> slot;
    uint64_t slotMask = 0;
    uint64_t work = 0, workStop = 0;     // one unit = one Vcf call or one Vcf node
    uint64_t vcfLimit = 2000;
    bool out = false;

    void reset(uint64_t budget) {
        node.clear(); child.clear(); node.push_back({}); child.push_back({});
        int b = 12; while (b < 24 && (1ull << b) < budget / 4) b++;
        slot.assign(1ull << b, 0); slotMask = (1ull << b) - 1;
        out = false;
    }
    template <int S> bool four(Pos& p, uint64_t limit = 0) {
        uint64_t n0 = vcf.nodes;
        bool ok = vcf.run<S>(p, limit ? limit : vcfLimit);
        work += 1 + vcf.nodes - n0;
        return ok;
    }
    uint32_t find(uint64_t key, bool create, bool isAnd) {
        uint64_t i = key & slotMask;
        while (slot[i]) { if (node[slot[i]].key == key) return slot[i]; i = (i + 1) & slotMask; }
        if (!create) return 0;
        if (node.size() * 2 > slot.size()) { grow(); return find(key, create, isAnd); }
        node.push_back({key, 1, 1, 0, 0, 0, (uint8_t)isAnd});
        return slot[i] = (uint32_t)node.size() - 1;
    }
    void grow() {
        slot.assign(slot.size() * 2, 0); slotMask = slot.size() - 1;
        for (uint32_t k = 1; k < node.size(); k++) { uint64_t i = node[k].key & slotMask; while (slot[i]) i = (i + 1) & slotMask; slot[i] = k; }
    }

    // Defender to move. +1: attacker wins against every reply; -1: no threat here, or the defender wins; 0: replies in r[].
    int replies(Pos& p, uint8_t* r, int& n) {
        n = 0;
        if (p.has5[DEF].any()) return -1;
        if (p.has5[ATT].any()) {
            Cells f = p.fives(ATT);
            if (f.count() > 1) return 1;
            int c = f.first();
            p.put(c, DEF); bool w = four<ATT>(p); p.del(c, DEF);
            if (w) return 1;
            r[n++] = (uint8_t)c;
            return 0;
        }
        if (!four<ATT>(p)) return -1;
        Cells todo = vcf.zone1<ATT>(p), open;
        if (four<DEF>(p)) return -1;
        while (todo.any()) {
            int c = todo.first(); todo.clr(c);
            p.put(c, DEF);
            if (four<ATT>(p)) { Cells z = vcf.zone1<ATT>(p); todo &= z; open &= z; } else open.set(c);
            p.del(c, DEF);
        }
        open.each([&](int c) { r[n++] = (uint8_t)c; });
        return n ? 0 : 1;
    }

    // Attacker to move, no Vcf: candidate threats, best first.
    int threats(Pos& p, Child* o) {
        int n = 0;
        if (p.has5[DEF].any()) {
            Cells f = p.fives(DEF);
            if (f.count() > 1) return 0;
            o[0] = {0, (uint8_t)f.first(), 1, 0};
            return 1;
        }
        static const int WA[8] = {0, 1, 5, 8, 20, 16, 40, 50}, WD[8] = {0, 1, 4, 4, 10, 8, 20, 0};
        struct S { int s; Child c; } v[NC];
        p.empties().each([&](int c) {
            int top = 0, s = 0;
            for (int d = 0; d < 4; d++) { int k = p.cls(c, ATT, d); top = std::max(top, k); s += WA[k] + WD[p.cls(c, DEF, d)]; }
            if (top >= 3) v[n++] = {s, {0, (uint8_t)c, (uint8_t)(top == 3 ? 3 : top == 4 ? 2 : 1), 0}};
        });
        std::stable_sort(v, v + n, [](const S& a, const S& b) { return a.s > b.s; });
        for (int i = 0; i < n; i++) o[i] = v[i].c;
        return n;
    }

    void expand(uint32_t id, Pos& p) {
        Child buf[NC]; int n = 0;
        bool isAnd = node[id].isAnd;
        if (isAnd) {
            uint8_t r[NC];
            int v = replies(p, r, n);
            if (v) { node[id].state = 1; node[id].pn = v > 0 ? 0 : INF; node[id].dn = v > 0 ? INF : 0; return; }
            for (int i = 0; i < n; i++) buf[i] = {0, r[i], 1, 0};
        } else {
            n = threats(p, buf);
            if (!n) { node[id].state = 1; node[id].pn = INF; node[id].dn = 0; return; }
        }
        for (int i = 0; i < n; i++) buf[i].node = find(childKey(p, buf[i].move, isAnd), false, false);
        node[id].state = 1; node[id].ch = (uint32_t)child.size(); node[id].nch = (uint16_t)n;
        child.insert(child.end(), buf, buf + n);
    }
    static uint64_t childKey(const Pos& p, int c, bool isAnd) { return p.key[0] ^ G.zob[isAnd ? DEF : ATT][c][0] ^ (isAnd ? 0 : G.zobSide); }

    struct Pick { int best = -1; uint32_t second = INF; int open = 0; };
    Pick update(uint32_t id) {
        Node& x = node[id];
        Pick k;
        uint32_t lo = INF, hi = 0;    // lo: smallest pn (attacker) / dn (defender); hi: largest of the other number
        const Child* c = &child[x.ch];
        for (int i = 0; i < x.nch; i++) {
            uint32_t pn = c[i].prior, dn = 1;
            if (c[i].node) { pn = node[c[i].node].pn; dn = node[c[i].node].dn; }
            uint32_t u = x.isAnd ? dn : pn, v = x.isAnd ? pn : dn;
            if (v == 0) continue;     // solved against the side to move here
            k.open++;
            hi = std::max(hi, v);
            if (u < lo || k.best < 0) { k.second = lo; lo = u; k.best = i; } else k.second = std::min(k.second, u);
        }
        if (k.best < 0) { lo = INF; hi = 0; }
        else if (lo == 0) hi = INF;
        else hi = std::min(INF, hi + k.open - 1);
        if (x.isAnd) { x.dn = lo; x.pn = hi; } else { x.pn = lo; x.dn = hi; }
        return k;
    }

    void mid(uint32_t id, Pos& p, uint32_t pt, uint32_t dt) {
        if (!node[id].state) expand(id, p);
        if (!node[id].nch) return;
        const bool isAnd = node[id].isAnd;
        for (;;) {
            Pick k = update(id);
            if (node[id].pn >= pt || node[id].dn >= dt) return;
            if (work >= workStop) { out = true; return; }
            uint32_t ci = node[id].ch + k.best;
            int mv = child[ci].move;
            if (!child[ci].node) { uint32_t t = find(childKey(p, mv, isAnd), true, !isAnd); child[ci].node = t; if (!node[t].state && !isAnd) node[t].pn = child[ci].prior; }
            uint32_t t = child[ci].node;
            uint32_t near = std::min(INF, std::max(k.second + 1, k.second + k.second / 4)), rest = k.open - 1;
            p.put(mv, isAnd ? DEF : ATT);
            if (isAnd) mid(t, p, pt >= INF ? INF : pt - rest, std::min(dt, near));
            else       mid(t, p, std::min(pt, near), dt >= INF ? INF : dt - rest);
            p.del(mv, isAnd ? DEF : ATT);
            if (out) { update(id); return; }
        }
    }

    // Attacker to move. +1 win proven, -1 no win by threats, 0 budget used up.
    uint32_t root = 0;
    bool rootFours = false;
    int solve(Pos& p, uint64_t budget) {
        reset(budget);
        workStop = work + budget;
        root = 0; rootFours = false;
        if (four<ATT>(p)) { rootFours = true; return 1; }
        root = find(p.key[0], true, false);
        mid(root, p, INF, INF);
        return node[root].pn == 0 ? 1 : node[root].dn == 0 ? -1 : 0;
    }

    // ---------- reading a finished proof ----------
    // Walks the proof of an attacker node; returns its zone and appends (position, move) pairs.
    std::unordered_map<uint32_t, Zone> memo;
    Zone proof(Pos& p, std::vector<CertEntry>* cert) {
        memo.clear();
        if (rootFours) { Zone z; four<ATT>(p, 1u << 30); vcf.zone<ATT>(p, z); return z; }
        return walk(root, p, cert);
    }
    Zone walk(uint32_t id, Pos& p, std::vector<CertEntry>* cert) {
        auto it = memo.find(id);
        if (it != memo.end()) return it->second;
        Zone z;
        const Node x = node[id];
        if (x.pn) { std::fprintf(stderr, "walk: node is not proven\n"); std::abort(); }
        if (!x.isAnd) {
            addWindows<ATT>(p, z);
            for (int i = 0; i < x.nch; i++) {
                Child c = child[x.ch + i];
                if (!c.node || node[c.node].pn) continue;
                if (cert) { int w; uint64_t k = p.canonKey(&w); cert->push_back({k, G.sym[w][c.move]}); }
                z.add(c.move);
                p.put(c.move, ATT); z |= walk(c.node, p, cert); p.del(c.move, ATT);
                break;
            }
        } else {
            Cells open;
            for (int i = 0; i < x.nch; i++) open.set(child[x.ch + i].move);
            Cells all = open;                             // replies that get their own answer
            if (p.has5[ATT].any()) {                      // the attacker threatens a five: only blocking matters
                Cells f = p.fives(ATT);
                z.add(f);
                if (f.count() == 1) all |= f; else all = Cells{};
            } else {
                four<ATT>(p, 1u << 30);
                Zone pass; vcf.zone<ATT>(p, pass);
                z.z[1] |= pass.z[2]; z.z[2] |= pass.z[3]; z.z[3] = G.full;
                all |= pass.z[1];
            }
            z.add(all);
            all.each([&](int c) {
                p.put(c, DEF);
                if (open.has(c)) { uint32_t t = 0; for (int i = 0; i < x.nch; i++) if (child[x.ch + i].move == c) t = child[x.ch + i].node; z |= walk(t, p, cert); }
                else { if (!four<ATT>(p, 1u << 30)) { std::fprintf(stderr, "walk: reply without an answer\n"); std::abort(); } vcf.zone<ATT>(p, z); }
                p.del(c, DEF);
            });
        }
        memo.emplace(id, z);
        return z;
    }
};

}  // namespace gp

// Threat search: does the attacker, to move, win by an unbroken series of threats?
//
// Attacker nodes: every move considered makes a four or threatens to win by continuous fours ("if you pass, I win").
// Defender nodes: the threat is a concrete winning line; only replies inside the zone of that line are searched
// (see fours.hpp), all others lose to the same line.
// The tree is explored by depth-first proof-number search on an explicit graph: pn estimates the effort left to
// prove the win, dn the effort left to refute it. Only a win is a mathematical statement; "no win by threats" just
// ends the search.
#pragma once
#include "cert.hpp"
#include "net.hpp"

namespace gp {

constexpr uint32_t INF = 1u << 28;

struct Tune {                                        // search effort only; none of these can make a proof wrong
    int passNodes = 50, replyNodes = 20, foeNodes = 20;          // limits of the fours searches
    float pnScale = 4, pnSlope = 0.004f, policySlope = 0.004f;   // per 1/256 unit of the tables
    int widen = 10;                                  // cost per additional open child, in tenths
    int eps = 16;
};
inline Tune tune;

struct Threat {
    struct Node { uint64_t key; uint32_t pn, dn, ch; uint16_t nch; uint8_t expanded, isAnd; };
    struct Child { uint32_t node, pn, dn; uint8_t move; };   // node 0: not created; pn, dn: estimate until then
    Fours fours;
    Eval ev;
    const Net* net;
    std::vector<Node> node;
    std::vector<Child> child;
    std::vector<uint32_t> slot;
    uint64_t slotMask = 0, work = 0, workStop = 0;   // work = fours nodes + node expansions
    int patience = 1;                                // multiplies the limits of the fours searches
    bool out = false, fresh = false;
    Cells freshZone;                                 // zone of the fours win that has just solved an attacker node
    std::vector<uint8_t>* tape = nullptr;            // training samples (train.cpp)
    uint8_t lastReply = NONE;
    uint32_t root = 0;

    explicit Threat(const Net* n, int bits = 18) : fours(bits), net(n) {}

    template <int S> bool four(Pos& p, uint64_t limit) {
        uint64_t n0 = fours.nodes;
        bool ok = fours.run<S>(p, limit * (uint64_t)patience);
        work += 1 + fours.nodes - n0;
        return ok;
    }
    uint32_t find(uint64_t key) const {
        for (uint64_t i = key & slotMask; slot[i]; i = (i + 1) & slotMask) if (node[slot[i]].key == key) return slot[i];
        return 0;
    }
    uint32_t create(uint64_t key, uint32_t pn, uint32_t dn, bool isAnd) {
        if (node.size() * 2 > slot.size()) {
            slot.assign(slot.size() * 2, 0); slotMask = slot.size() - 1;
            for (uint32_t k = 1; k < node.size(); k++) insert(k);
        }
        node.push_back({key, pn, dn, 0, 0, 0, (uint8_t)isAnd});
        insert((uint32_t)node.size() - 1);
        return (uint32_t)node.size() - 1;
    }
    void insert(uint32_t k) { uint64_t i = node[k].key & slotMask; while (slot[i]) i = (i + 1) & slotMask; slot[i] = k; }
    static uint64_t childKey(const Pos& p, int c, bool isAnd) { return p.key[0] ^ G.zob[isAnd ? DEF : ATT][c][0] ^ (isAnd ? 0 : DEF_TO_MOVE); }

    static uint32_t scaled(int v) { return 1 + (uint32_t)(tune.pnScale * std::exp(std::clamp(tune.pnSlope * (float)v, -12.f, 12.f))); }
    static uint32_t pnOf(int v) { return scaled(-v); }
    static uint32_t dnOf(int v) { return scaled(v); }

    void settle(uint32_t id, bool win) { node[id].pn = win ? 0 : INF; node[id].dn = win ? INF : 0; }
    void link(uint32_t id, const Pos& p, Child* buf, int n) {
        for (int i = 0; i < n; i++) buf[i].node = find(childKey(p, buf[i].move, node[id].isAnd));
        node[id].ch = (uint32_t)child.size(); node[id].nch = (uint16_t)n;
        child.insert(child.end(), buf, buf + n);
    }

    // Attacker to move.
    void expandOr(uint32_t id, Pos& p) {
        node[id].expanded = 1; work++;
        if (four<ATT>(p, tune.replyNodes)) { settle(id, true); fresh = true; freshZone = fours.zone1<ATT>(p); return; }
        Pat q; patterns<ATT>(p, q);
        Cells foe; addCells(q.foe, foe);
        Child buf[NC]; int n = 0;
        uint32_t pn0 = node[id].pn, dn0 = node[id].dn;
        if (foe.any()) {                             // must stop a five
            if (foe.count() > 1) return settle(id, false);
            buf[n++] = {0, pn0, dn0, (uint8_t)foe.first()};
        } else {                                     // cells that turn a live two into a three, or a three into a four
            Lane w[4]; liveWindows<ATT>(p, w);
            Cells c; addCells(w[2], c);
            if (!c.any()) return settle(id, false);
            int score[NC], top = -1 << 30;
            c.each([&](int x) { score[n] = ev.attack(x); top = std::max(top, score[n]); buf[n++] = {0, 0, dn0, (uint8_t)x}; });
            for (int i = 0; i < n; i++) buf[i].pn = (uint32_t)std::min(1e6f, (float)pn0 * std::exp(tune.policySlope * (float)(top - score[i])));
            std::sort(buf, buf + n, [](const Child& a, const Child& b) { return a.pn != b.pn ? a.pn < b.pn : a.move < b.move; });
        }
        link(id, p, buf, n);
    }
    // Defender to move.
    void expandAnd(uint32_t id, Pos& p) {
        node[id].expanded = 1; work++;
        Pat q; patterns<ATT>(p, q);
        if (!eachBit(q.foe, [](int, int) { return false; })) return settle(id, false);   // defender completes a five
        Cells c; addCells(q.five, c);
        if (c.any()) { if (c.count() > 1) return settle(id, true); }                      // two completing cells, or one forced block
        else {
            if (!four<ATT>(p, tune.passNodes)) return settle(id, false);                  // not a threat
            c = fours.zone1<ATT>(p);
            if (four<DEF>(p, tune.foeNodes)) return settle(id, false);                    // defender wins first
        }
        Child buf[NC]; int n = 0;
        c.each([&](int x) { int v = ev.afterReply(x); buf[n++] = {0, pnOf(v), dnOf(v), (uint8_t)x}; });
        link(id, p, buf, n);
    }

    struct Pick { int best = -1; uint32_t second = INF; int open = 0; };
    // Recomputes pn, dn of a node from its children. Children may share subtrees, so the harder number takes the
    // largest child value plus a little for every other open child instead of the sum.
    Pick update(uint32_t id) {
        Node& x = node[id];
        Pick k;
        if (!x.nch) return k;                        // settled when it was expanded
        uint32_t lo = INF, hi = 0;
        const Child* c = &child[x.ch];
        for (int i = 0; i < x.nch; i++) {
            uint32_t pn = c[i].pn, dn = c[i].dn;
            if (c[i].node && pn) { pn = node[c[i].node].pn; dn = node[c[i].node].dn; }
            uint32_t u = x.isAnd ? dn : pn, v = x.isAnd ? pn : dn;
            if (v == 0) continue;                    // settled in favour of the other side
            k.open++;
            hi = std::max(hi, v);
            if (k.best < 0 || u < lo) { k.second = lo; lo = u; k.best = i; } else k.second = std::min(k.second, u);
        }
        if (k.best < 0) lo = INF;
        else if (lo == 0) hi = INF;
        else hi = std::min(INF, hi + (uint32_t)((k.open - 1) * tune.widen / 10));
        if (x.isAnd) { x.dn = lo; x.pn = hi; } else { x.pn = lo; x.dn = hi; }
        return k;
    }

    void mid(uint32_t id, Pos& p, uint32_t pt, uint32_t dt) {
        const bool isAnd = node[id].isAnd;
        const uint8_t came = lastReply;
        if (!node[id].expanded) { if (isAnd) expandAnd(id, p); else expandOr(id, p); }
        if (!node[id].nch) { if (tape && !isAnd) record(p, id, came); return; }
        for (;;) {
            Pick k = update(id);
            if (tape && !isAnd && (!node[id].pn || !node[id].dn)) record(p, id, came);
            if (node[id].pn >= pt || node[id].dn >= dt) return;
            if (work >= workStop) { out = true; return; }
            uint32_t ci = node[id].ch + (uint32_t)k.best;
            int mv = child[ci].move;
            if (!child[ci].node) {
                uint64_t key = childKey(p, mv, isAnd);
                uint32_t t = find(key);
                child[ci].node = t ? t : create(key, child[ci].pn, child[ci].dn, !isAnd);
                if (t) continue;
            }
            uint32_t t = child[ci].node, rest = (uint32_t)((k.open - 1) * tune.widen / 10);
            uint32_t near = std::min(INF, k.second + 1 + k.second / (uint32_t)tune.eps);
            fresh = false;
            p.put(mv, isAnd ? DEF : ATT); ev.push(p, mv);
            if (isAnd) { lastReply = (uint8_t)mv; mid(t, p, pt >= INF ? INF : pt - rest, std::min(dt, near)); }
            else       mid(t, p, std::min(pt, near), dt >= INF ? INF : dt - rest);
            ev.pop(); p.del(mv, isAnd ? DEF : ATT);
            if (isAnd && fresh) {                    // the same fours refute every reply outside their zone
                for (int i = 0; i < node[id].nch; i++) { Child& c = child[node[id].ch + (uint32_t)i]; if (!freshZone.has(c.move) && c.move != mv) { c.pn = 0; c.dn = INF; } }
            }
            fresh = false;
            if (out) { update(id); return; }
        }
    }

    // +1 win proven, -1 no win by threats found, 0 budget used up.
    int solve(Pos& p, uint64_t budget) {
        node.assign(1, {}); child.assign(1, {});
        int b = 12; while (b < 24 && (1ull << b) < budget / 8) b++;
        slot.assign(1ull << b, 0); slotMask = (1ull << b) - 1;
        out = false; workStop = work + budget;
        root = create(p.key[0], 1, 1, false);
        ev.set(p, *net); lastReply = NONE;
        mid(root, p, INF, INF);
        return node[root].pn == 0 ? 1 : node[root].dn == 0 ? -1 : 0;
    }

    static constexpr size_t RECORD = 3 + 2 * sizeof(Cells);   // attacker won, winning threat, last reply, stones
    void record(const Pos& p, uint32_t id, uint8_t came) {
        uint8_t win = node[id].pn == 0, mv = NONE;
        if (win) for (int i = 0; i < node[id].nch; i++) { const Child& c = child[node[id].ch + (uint32_t)i]; if (c.node && node[c.node].pn == 0) { mv = c.move; break; } }
        tape->push_back(win); tape->push_back(mv); tape->push_back(came);
        for (int s = 0; s < 2; s++) { const uint8_t* a = (const uint8_t*)&p.st[s]; tape->insert(tape->end(), a, a + sizeof(Cells)); }
    }

    // ---------- reading a finished proof ----------
    // Walks the proof of the root, adds its positions to `cert` (if given) and returns the zone of the whole tree.
    // For a tree: z[j](defender node) = searched replies + z[j] of every child + z[j+1] of the passing line, because a
    // reply outside the searched set is itself one extra stone for the passing line.
    std::unordered_map<uint32_t, Zone> memo;
    Zone proof(Pos& p, Certificate* cert) { memo.clear(); return walk(root, p, cert); }
    void need(bool ok, const char* what) { if (!ok) { std::fprintf(stderr, "proof walk: %s\n", what); std::abort(); } }

    Zone walk(uint32_t id, Pos& p, Certificate* cert) {
        auto it = memo.find(id);
        if (it != memo.end()) return it->second;
        const Node x = node[id];
        need(x.pn == 0, "node is not proven");
        Zone z;
        if (!x.isAnd && !x.nch) {                    // won by fours
            need(fours.run<ATT>(p, ~0ull >> 1), "fours not found again");
            fours.zone<ATT>(p, z);
        } else if (!x.isAnd) {
            if (cert && cert->find(p, &z)) return z;
            addWindows<ATT>(p, z);
            uint32_t i = x.ch;
            while (!child[i].node || node[child[i].node].pn) i++;
            int mv = child[i].move;
            z.add(mv);
            p.put(mv, ATT); z |= walk(child[i].node, p, cert); p.del(mv, ATT);
            // In a symmetric position the reader of the certificate may pick the mirror image of this strategy.
            const Zone one = z;
            for (int k = 1; k < 8; k++) if (p.key[k] == p.key[0]) for (int j = 1; j < 4; j++) z.z[j] |= Certificate::turn(one.z[j], G.sym[k]);
            if (cert) cert->add(p, mv, z);
        } else {
            Cells replies = fives<ATT>(p);
            if (replies.any()) {
                z.add(replies);
                if (replies.count() > 1) replies = Cells{};
            } else {
                need(fours.run<ATT>(p, ~0ull >> 1), "passing line not found again");
                Zone pass; fours.zone<ATT>(p, pass);
                z.z[1] |= pass.z[2]; z.z[2] |= pass.z[3]; z.z[3] = G.full;
                replies = pass.z[1];
            }
            z.add(replies);
            replies.each([&](int c) {
                uint32_t t = 0;
                for (uint32_t i = x.ch; i < x.ch + x.nch; i++) if (child[i].move == c && child[i].node && node[child[i].node].pn == 0) t = child[i].node;
                p.put(c, DEF);
                if (t) z |= walk(t, p, cert);
                else { need(fours.run<ATT>(p, ~0ull >> 1), "reply without an answer"); fours.zone<ATT>(p, z); }
                p.del(c, DEF);
            });
        }
        memo.emplace(id, z);
        return z;
    }
};

}  // namespace gp

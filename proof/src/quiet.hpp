// Proof search over quiet moves.
//
// Threat search (threat.hpp) only finds wins made of uninterrupted threats. Real openings need quiet moves too:
// moves after which the attacker merely *would* win by threats if the defender passed. This layer searches them.
//
// Attacker node: first ask the threat search. If it finds no win, consider quiet moves, best guess first. Leaving
//   moves out can only hide a win, never invent one.
// Defender node: ask the threat search what happens if the defender passes. If that wins, only replies inside the
//   zone of that proof tree have to be searched. If not, every empty cell has to be.
// The graph is explored best-first by proof numbers; several threads evaluate leaves at the same time.
#pragma once
#include "threat.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

namespace gp {

struct QuietTune {                                   // effort only
    uint64_t winWork = 60000;                        // threat search at an attacker node
    uint64_t passWork = 60000;                       // threat search after a pass
    uint64_t foeWork = 3000;                         // does the defender win by threats?
    int maxMoves = 14;                               // quiet moves considered at an attacker node
    int reach = 3;                                   // ... within this distance of a stone
};
inline QuietTune qt;

struct Quiet {
    enum How : uint8_t { OPEN, BY_THREATS, BY_MOVES };
    struct Node { uint64_t key; uint32_t pn, dn, ch; uint16_t nch; uint8_t expanded, isAnd, busy, how, passWins; uint32_t visits; };
    struct Child { uint32_t node, pn, dn; uint8_t move; };
    std::vector<Node> node{1};
    std::vector<Child> child{1};
    std::unordered_map<uint64_t, uint32_t> index;
    std::mutex mu;
    std::condition_variable cv;
    const Net* net;
    uint32_t root = 0;
    Pos rootPos;
    bool rootAnd = false;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> work{0}, jobs{0};

    explicit Quiet(const Net* n) : net(n) {}

    // Positions are always held in canonical orientation, so moves stored in a node fit every symmetric visit.
    static Pos canonical(const Pos& p) {
        int w; p.canonKey(&w);
        if (!w) return p;
        Pos q;
        for (int s = 0; s < 2; s++) p.st[s].each([&](int c) { q.put(G.sym[w][c], s); });
        return q;
    }
    static uint64_t keyOf(const Pos& canon, bool isAnd) { return canon.key[0] ^ (isAnd ? DEF_TO_MOVE : 0); }
    uint32_t get(uint64_t key, bool isAnd, uint32_t pn, uint32_t dn) {
        auto [it, neu] = index.try_emplace(key, (uint32_t)node.size());
        if (neu) node.push_back({key, pn, dn, 0, 0, 0, (uint8_t)isAnd, 0, OPEN, 0, 0});
        return it->second;
    }

    // ---------- leaf evaluation (runs without the lock) ----------
    struct Leaf {
        int verdict = 0;                             // +1 attacker wins, -1 refuted, 0 open
        How how = OPEN;
        bool passWins = false;
        std::vector<Child> kids;
        Cells zone; bool hasZone = false;            // attacker node won by threats: replies outside it lose as well
    };
    // Worst case over the defender's replies of the learned "attacker still wins by threats" estimate.
    static int worstReply(const Eval& ev, const Pos& p) {
        int lo = 1 << 30;
        p.empties().each([&](int c) { lo = std::min(lo, ev.afterReply(c)); });
        return lo;
    }
    void evalOr(Threat& t, Pos& p, Leaf& r) {
        Pat q; patterns<ATT>(p, q);
        Cells foe; addCells(q.foe, foe);
        if (t.solve(p, qt.winWork) > 0) {
            r.verdict = 1; r.how = BY_THREATS;
            r.zone = t.proof(p, nullptr).z[1]; r.hasZone = true;
            return;
        }
        if (foe.count() > 1) { r.verdict = -1; return; }
        Cells cand = foe;
        if (!foe.any()) {
            Cells occ = p.st[0] | p.st[1];
            p.empties().each([&](int c) { bool near = false; occ.each([&](int s) { near |= G.dist[c][s] <= qt.reach; }); if (near) cand.set(c); });
        }
        t.ev.set(p, *net);
        cand.each([&](int c) {
            p.put(c, ATT); t.ev.push(p, c);
            int v = worstReply(t.ev, p);
            t.ev.pop(); p.del(c, ATT);
            r.kids.push_back({0, Threat::pnOf(v), Threat::dnOf(v), (uint8_t)c});
        });
        std::sort(r.kids.begin(), r.kids.end(), [](const Child& a, const Child& b) { return a.pn != b.pn ? a.pn < b.pn : a.move < b.move; });
        if ((int)r.kids.size() > qt.maxMoves) r.kids.resize((size_t)qt.maxMoves);
        if (r.kids.empty()) r.verdict = -1;
    }
    void evalAnd(Threat& t, Pos& p, Leaf& r) {
        Pat q; patterns<ATT>(p, q);
        if (!eachBit(q.foe, [](int, int) { return false; })) { r.verdict = -1; return; }
        Cells reply; addCells(q.five, reply);
        if (reply.count() > 1) { r.verdict = 1; r.how = BY_THREATS; return; }
        if (!reply.any()) {
            if (t.solve(p, qt.passWork) > 0) { r.passWins = true; reply = t.proof(p, nullptr).z[1]; }
            else reply = p.empties();
            Pos s = p.swapped();
            if (t.solve(s, qt.foeWork) > 0) { r.verdict = -1; return; }
        }
        t.ev.set(p, *net);
        reply.each([&](int c) { int v = t.ev.afterReply(c); r.kids.push_back({0, Threat::pnOf(v), Threat::dnOf(v), (uint8_t)c}); });
        if (r.kids.empty()) { r.verdict = r.passWins ? 1 : -1; r.how = BY_MOVES; }
    }

    // ---------- graph (under the lock) ----------
    struct Pick { int best = -1; int open = 0; };
    Pick update(uint32_t id) {
        Node& x = node[id];
        Pick k;
        if (!x.nch) return k;                        // settled by its own evaluation: nothing to recompute
        uint32_t lo = INF, hi = 0; uint64_t bestU = ~0ull;
        for (int i = 0; i < x.nch; i++) {
            const Child& c = child[x.ch + (uint32_t)i];
            uint32_t pn = c.pn, dn = c.dn; uint64_t busy = 0;
            if (c.node && pn) { const Node& y = node[c.node]; pn = y.pn; dn = y.dn; busy = y.busy; }
            uint32_t u = x.isAnd ? dn : pn, v = x.isAnd ? pn : dn;
            if (v == 0) continue;
            k.open++; hi = std::max(hi, v); lo = std::min(lo, u);
            uint64_t eff = (uint64_t)u * (1 + busy) + busy * 4;   // other threads look elsewhere first
            if (eff < bestU) { bestU = eff; k.best = i; }
        }
        if (k.best < 0) lo = INF;
        else if (lo == 0) hi = INF;
        else hi = std::min(INF, hi + (uint32_t)(k.open - 1));
        if (x.isAnd) { x.dn = lo; x.pn = hi; } else { x.pn = lo; x.dn = hi; }
        if (x.pn == 0 && x.how == OPEN) x.how = BY_MOVES;
        return k;
    }
    bool done() const { return node[root].pn == 0 || node[root].dn == 0; }

    void worker() {
        Threat t(net);
        std::unique_lock<std::mutex> lk(mu);
        while (!stop && !done()) {
            std::vector<uint32_t> path{root}; std::vector<uint32_t> via{0};
            Pos p = rootPos;
            uint32_t id = root;
            bool blocked = false;
            while (node[id].expanded) {
                Pick k = update(id);
                if (k.best < 0 || node[id].pn == 0 || node[id].dn == 0) { blocked = true; break; }
                uint32_t ci = node[id].ch + (uint32_t)k.best;
                bool isAnd = node[id].isAnd;
                p.put(child[ci].move, isAnd ? DEF : ATT);
                p = canonical(p);
                if (!child[ci].node) { uint32_t n = get(keyOf(p, !isAnd), !isAnd, child[ci].pn, child[ci].dn); child[ci].node = n; }
                id = child[ci].node;
                path.push_back(id); via.push_back(ci);
            }
            if (blocked) { for (size_t i = path.size(); i-- > 0; ) if (node[path[i]].expanded) update(path[i]); continue; }
            if (node[id].busy) { cv.wait_for(lk, std::chrono::milliseconds(2)); continue; }
            for (uint32_t x : path) { node[x].busy++; node[x].visits++; }
            const bool isAnd = node[id].isAnd;
            lk.unlock();
            Leaf r; uint64_t w0 = t.work;
            if (isAnd) evalAnd(t, p, r); else evalOr(t, p, r);
            work += t.work - w0; jobs++;
            lk.lock();
            Node& x = node[id];
            x.expanded = 1; x.passWins = r.passWins;
            if (r.verdict) { x.pn = r.verdict > 0 ? 0 : INF; x.dn = r.verdict > 0 ? INF : 0; x.how = r.how; }
            else { x.ch = (uint32_t)child.size(); x.nch = (uint16_t)r.kids.size(); child.insert(child.end(), r.kids.begin(), r.kids.end()); }
            if (r.hasZone && path.size() > 1) {      // the same proof refutes the replies it does not depend on
                // the parent's moves are in the parent's orientation; map the zone back
                uint32_t par = path[path.size() - 2], ci = via.back();
                Pos pp = rootPos;                    // replay to find the orientation change of the last step
                for (size_t i = 1; i + 1 < path.size(); i++) { pp.put(child[via[i]].move, node[path[i - 1]].isAnd ? DEF : ATT); pp = canonical(pp); }
                pp.put(child[ci].move, DEF);
                int w; pp.canonKey(&w);
                for (int i = 0; i < node[par].nch; i++) { Child& c = child[node[par].ch + (uint32_t)i]; if (c.move != child[ci].move && !r.zone.has(G.sym[w][c.move])) { c.pn = 0; c.dn = INF; } }
            }
            for (size_t i = path.size(); i-- > 0; ) { node[path[i]].busy--; if (node[path[i]].nch) update(path[i]); }
            cv.notify_all();
        }
        stop = stop || done();
        cv.notify_all();
    }

    // ---------- certificate of a finished proof ----------
    // Threat proofs are not stored in the graph; they are found again here (with more patience if necessary).
    struct Certifier {
        Quiet& q; Threat t; Certificate cert; std::vector<char> seen; size_t quietNodes = 0, threatProofs = 0; std::string error;
        explicit Certifier(Quiet& a) : q(a), t(a.net), seen(a.node.size(), 0) {}
        bool threats(Pos& p, Cells* zone) {
            Zone z;
            if (cert.find(p, &z)) { if (zone) *zone = z.z[1]; return true; }
            uint64_t b = 4 * std::max(qt.winWork, qt.passWork);
            for (t.patience = 1; t.patience <= 4096; t.patience *= 8, b *= 8) {
                if (t.solve(p, b) <= 0) continue;
                z = t.proof(p, &cert);
                if (zone) *zone = z.z[1];
                threatProofs++;
                return true;
            }
            error = "threat proof not found again:\n" + boardText(p);
            return false;
        }
        bool walk(uint32_t id, Pos p) {              // p canonical, node proven
            if (seen[id]) return true;
            seen[id] = 1; quietNodes++;
            const Node x = q.node[id];
            if (!x.isAnd) {
                if (x.how == BY_THREATS) return threats(p, nullptr);
                for (uint32_t i = x.ch; i < x.ch + x.nch; i++) {
                    const Child c = q.child[i];
                    if (!c.node || q.node[c.node].pn) continue;
                    Zone all; for (int j = 1; j < 4; j++) all.z[j] = G.full;
                    cert.add(p, c.move, all);
                    p.put(c.move, ATT);
                    return walk(c.node, canonical(p));
                }
                error = "attacker node without a winning move"; return false;
            }
            Cells need = fives<ATT>(p);
            if (need.count() > 1) return true;
            if (!need.any()) { if (x.passWins) { if (!threats(p, &need)) return false; } else need = p.empties(); }
            for (int c = 0; c < NC; c++) {
                if (!need.has(c)) continue;
                uint32_t next = 0;
                for (uint32_t i = x.ch; i < x.ch + x.nch; i++) if (q.child[i].move == c && q.child[i].node && q.node[q.child[i].node].pn == 0) next = q.child[i].node;
                Pos r = p; r.put(c, DEF);
                if (!(next ? walk(next, canonical(r)) : threats(r, nullptr))) return false;
            }
            return true;
        }
    };

    // p: attacker to move unless defToMove. Returns +1 proven, -1 given up (nothing left to try), 0 stopped.
    int run(const Pos& p, bool defToMove, int threads, double seconds, const std::function<void()>& tick = {}) {
        rootPos = canonical(p); rootAnd = defToMove; stop = false;
        root = get(keyOf(rootPos, defToMove), defToMove, 1, 1);
        std::vector<std::thread> pool;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < threads; i++) pool.emplace_back([this] { worker(); });
        while (!stop) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() > seconds) stop = true;
            if (tick) tick();
        }
        for (auto& x : pool) x.join();
        return node[root].pn == 0 ? 1 : node[root].dn == 0 ? -1 : 0;
    }
};

}  // namespace gp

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
#include "guide.hpp"
#include "threat.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

namespace gp {

struct QuietTune {                                   // effort only
    uint64_t winWork = 30000;                        // threat search at an attacker node
    uint64_t passWork = 60000;                       // threat search after a pass
    uint64_t foeWork = 1000;                         // does the defender win by threats?
    float sure = 0.5f, least = 0.02f;                // with a guide: only the part chance / sure of these limits, at least `least`
    int maxMoves = 14;                               // quiet moves considered at an attacker node
    int reach = 3;                                   // ... within this distance of a stone
    // With a guide network, L = predicted log2(work): pn = 2^(L - unit), dn = 2^(dnOr - L) or 2^(dnAnd - L)
    float unit = 10, dnOr = 16, dnAnd = 17;
    float score = 0.25f;                             // how much the score map changes L at attacker nodes
    float sum = 1;                                   // 0: a defender node costs its hardest reply + the number of others, 1: the sum
    // An attacker node that has resisted w work is expected to need at least doubt * w more, whatever its estimates
    // say. Without this the search pours everything into one line whose estimates stay too optimistic.
    float doubt = 1;
};
inline QuietTune qt;

struct Quiet {
    enum How : uint8_t { OPEN, BY_THREATS, BY_MOVES };
    struct Node { uint64_t key; uint32_t pn, dn, ch; uint16_t nch; uint8_t expanded, isAnd, busy, how, passWins; uint32_t visits; float spent; };   // spent: work below it
    struct Child { uint32_t node, pn, dn; uint8_t move; };
    std::vector<Node> node{1};
    std::vector<Child> child{1};
    std::unordered_map<uint64_t, uint32_t> index;
    std::mutex mu;
    std::condition_variable cv;
    const Net* net;
    const Guide* guide = nullptr;                    // optional
    const Certificate* known = nullptr;              // quiet moves proven earlier (optional)
    std::vector<uint8_t>* tape = nullptr;            // records the threat searches (one thread only, see Threat::tape)
    uint32_t root = 0;
    Pos rootPos;
    bool rootAnd = false;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> work{0}, jobs{0};
    uint64_t workLimit = ~0ull;                      // stop after this much work (reproducible with one thread)
    std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::time_point::max();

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
        if (neu) node.push_back({key, pn, dn, 0, 0, 0, (uint8_t)isAnd, 0, OPEN, 0, 0, 0});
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
    static uint32_t power(float x) { return (uint32_t)std::max(1.f, std::exp2(std::min(x, 20.f))); }
    // In a symmetric position mirror images of a move are the same move: keep the first of each kind.
    static void distinct(const Pos& p, Cells& c) {
        for (int k = 1; k < 8; k++) if (p.key[k] == p.key[0]) { Cells rest = c; rest.each([&](int x) { int y = G.sym[k][x]; if (y != x && c.has(y) && c.has(x)) c.clr(std::max(x, y)); }); }
    }
    // Worst case over the defender's replies of the learned "attacker still wins by threats" estimate.
    static int worstReply(const Eval& ev, const Pos& p) {
        int lo = 1 << 30;
        p.empties().each([&](int c) { lo = std::min(lo, ev.afterReply(c)); });
        return lo;
    }
    uint64_t limit(uint64_t work, const Guide::Out& o) const { return guide ? (uint64_t)((float)work * std::clamp(o.threats / qt.sure, qt.least, 1.f)) : work; }
    void evalOr(Threat& t, Pos& p, Leaf& r) {
        if (known && known->find(p, nullptr)) { r.verdict = 1; r.how = BY_MOVES; return; }
        Pat q; patterns<ATT>(p, q);
        Cells foe; addCells(q.foe, foe);
        Guide::Out o;
        if (guide) { t.ev.set(p, *net); guide->run(p, t.ev, false, o); }
        if (t.solve(p, limit(qt.winWork, o)) > 0) {
            r.verdict = 1; r.how = BY_THREATS;
            r.zone = t.proof(p, nullptr).z[1]; r.hasZone = true;
            return;
        }
        if (foe.count() > 1) { r.verdict = -1; return; }
        Cells cand = foe;
        if (!foe.any()) {
            Cells occ = p.st[0] | p.st[1];
            p.empties().each([&](int c) { bool near = false; occ.each([&](int s) { near |= G.dist[c][s] <= qt.reach; }); if (near) cand.set(c); });
            if (!occ.any()) cand.set(N / 2 * N + N / 2);     // the first move goes to the centre
            distinct(p, cand);
        }
        if (guide) {
            float top = -1e9f; cand.each([&](int c) { top = std::max(top, o.map[0][c]); });
            cand.each([&](int c) { float L = o.map[1][c] + qt.score * (top - o.map[0][c]); r.kids.push_back({0, power(L - qt.unit), power(qt.dnOr - L), (uint8_t)c}); });
        } else t.ev.set(p, *net), cand.each([&](int c) {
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
        Guide::Out o;
        if (guide) { t.ev.set(p, *net); guide->run(p, t.ev, true, o); }
        if (!reply.any()) {
            if (t.solve(p, limit(qt.passWork, o)) > 0) { r.passWins = true; reply = t.proof(p, nullptr).z[1]; }
            else reply = p.empties();
            Pos s = p.swapped();
            if (t.solve(s, qt.foeWork) > 0) { r.verdict = -1; return; }
            distinct(p, reply);
        }
        if (guide) {
            reply.each([&](int c) { float L = o.map[2][c]; r.kids.push_back({0, power(L - qt.unit), power(qt.dnAnd - L), (uint8_t)c}); });
        } else t.ev.set(p, *net), reply.each([&](int c) { int v = t.ev.afterReply(c); r.kids.push_back({0, Threat::pnOf(v), Threat::dnOf(v), (uint8_t)c}); });
        if (r.kids.empty()) { r.verdict = r.passWins ? 1 : -1; r.how = BY_MOVES; }
    }

    // ---------- graph (under the lock) ----------
    struct Pick { int best = -1; int open = 0; };
    Pick update(uint32_t id) {
        Node& x = node[id];
        Pick k;
        if (!x.nch) return k;                        // settled by its own evaluation: nothing to recompute
        uint32_t lo = INF, hi = 0; uint64_t bestU = ~0ull, all = 0;
        for (int i = 0; i < x.nch; i++) {
            const Child& c = child[x.ch + (uint32_t)i];
            uint32_t pn = c.pn, dn = c.dn; uint64_t busy = 0;
            if (c.node && pn) { const Node& y = node[c.node]; pn = y.pn; dn = y.dn; busy = y.busy; }
            uint32_t u = x.isAnd ? dn : pn, v = x.isAnd ? pn : dn;
            if (v == 0) continue;
            k.open++; hi = std::max(hi, v); lo = std::min(lo, u); all += v;
            // Moves: the one expected to win with the least work. Replies: the one most likely to refute the move.
            // Other threads (busy) look elsewhere first.
            uint64_t eff = (uint64_t)u * (1 + busy) + busy * 4;
            if (eff < bestU) { bestU = eff; k.best = i; }
        }
        if (k.best < 0) lo = INF;
        else if (lo == 0) hi = INF;
        else if (x.isAnd && qt.sum > 0) hi = (uint32_t)std::min((float)INF - 1, (float)hi + qt.sum * (float)(all - hi));
        else hi = std::min(INF, hi + (uint32_t)(k.open - 1));
        if (!x.isAnd && lo && lo < INF) lo = std::max(lo, (uint32_t)std::min((float)INF - 1, qt.doubt * std::exp2(-qt.unit) * x.spent));
        if (x.isAnd) { x.dn = lo; x.pn = hi; } else { x.pn = lo; x.dn = hi; }
        if (x.pn == 0 && x.how == OPEN) x.how = BY_MOVES;
        return k;
    }
    bool done() const { return node[root].pn == 0 || node[root].dn == 0; }

    void worker() {
        Threat t(net);
        t.tape = tape;
        std::unique_lock<std::mutex> lk(mu);
        while (!stop && !done()) {
            std::vector<uint32_t> path{root}; std::vector<uint32_t> via{0};
            std::vector<Pos> at{rootPos};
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
                path.push_back(id); via.push_back(ci); at.push_back(p);
            }
            if (blocked) { for (size_t i = path.size(); i-- > 0; ) if (node[path[i]].expanded) update(path[i]); continue; }
            if (node[id].busy) { cv.wait_for(lk, std::chrono::milliseconds(2)); continue; }
            for (uint32_t x : path) { node[x].busy++; node[x].visits++; }
            const bool isAnd = node[id].isAnd;
            lk.unlock();
            Leaf r; uint64_t w0 = t.work;
            if (isAnd) evalAnd(t, p, r); else evalOr(t, p, r);
            const uint64_t used = t.work - w0;
            work += used; jobs++;
            if (work >= workLimit || std::chrono::steady_clock::now() > deadline) stop = true;
            lk.lock();
            Node& x = node[id];
            x.expanded = 1; x.passWins = r.passWins;
            if (r.verdict) { x.pn = r.verdict > 0 ? 0 : INF; x.dn = r.verdict > 0 ? INF : 0; x.how = r.how; }
            else { x.ch = (uint32_t)child.size(); x.nch = (uint16_t)r.kids.size(); child.insert(child.end(), r.kids.begin(), r.kids.end()); }
            if (r.hasZone && path.size() > 1) {      // the same proof refutes the replies it does not depend on
                // the parent's moves are in the parent's orientation; map the zone back
                uint32_t par = path[path.size() - 2], ci = via.back();
                Pos pp = at[path.size() - 2];        // for the orientation change of the last step
                pp.put(child[ci].move, DEF);
                int w; pp.canonKey(&w);
                for (int i = 0; i < node[par].nch; i++) { Child& c = child[node[par].ch + (uint32_t)i]; if (c.move != child[ci].move && !r.zone.has(G.sym[w][c.move])) { c.pn = 0; c.dn = INF; } }
            }
            for (size_t i = path.size(); i-- > 0; ) {
                Node& y = node[path[i]];
                y.busy--; y.spent += (float)used;
                if (y.nch) update(path[i]);
            }
            cv.notify_all();
        }
        stop = stop || done();
        cv.notify_all();
    }

    // Writes the quiet moves of all finished proofs below the root into `book` (position -> move). Together with the
    // threat search this is the whole proof; certify.hpp turns it into a full certificate.
    void collect(Certificate& book, bool withKnown = true) const {
        std::vector<char> seen(node.size(), 0);
        std::vector<std::pair<uint32_t, Pos>> todo{{root, rootPos}};
        while (!todo.empty()) {
            auto [id, p] = todo.back(); todo.pop_back();
            if (seen[id]) continue;
            seen[id] = 1;
            const Node& x = node[id];
            for (uint32_t i = x.ch; i < x.ch + x.nch; i++) {
                const Child& c = child[i];
                if (!c.node) continue;
                const bool win = !x.isAnd && x.pn == 0 && node[c.node].pn == 0;
                if (win) book.add(p, c.move, {});
                Pos q = p; q.put(c.move, x.isAnd ? DEF : ATT);
                todo.push_back({c.node, canonical(q)});
                if (win) break;                      // one winning move is enough
            }
        }
        if (known && withKnown) for (auto& l : known->lines) book.lines.insert(l);
    }

    // Prints where the effort went: for every node the children with the most work, down to `depth`.
    void show(int depth) const { std::printf("\n"); show(root, rootPos, depth, 0, "start"); }
    void show(uint32_t id, const Pos& p, int depth, int level, const std::string& name) const {
        const Node& x = node[id];
        std::vector<std::pair<float, uint32_t>> k; int won = 0, lost = 0;
        for (uint32_t i = x.ch; i < x.ch + x.nch; i++) {
            const Child& c = child[i]; const uint32_t pn = c.node ? node[c.node].pn : c.pn, dn = c.node ? node[c.node].dn : c.dn;
            won += pn == 0; lost += dn == 0;
            if (c.node) k.push_back({node[c.node].spent, i});
        }
        std::printf("%*s%s: %s, %.1fM work", level * 2, "", name.c_str(), x.pn == 0 ? "won" : x.dn == 0 ? "given up" : "open", x.spent / 1e6);
        if (x.nch) std::printf(", %s %d won %d given up %d open", x.isAnd ? "replies" : "moves", won, lost, x.nch - won - lost);
        std::printf("\n");
        if (level >= depth || x.pn == 0) return;
        std::sort(k.rbegin(), k.rend());
        for (size_t i = 0; i < k.size() && i < 5; i++) {
            const Child& c = child[k[i].second];
            if (k[i].first < 0.02f * node[root].spent) break;
            Pos q = p; q.put(c.move, x.isAnd ? DEF : ATT);
            show(c.node, canonical(q), depth, level + 1, (x.isAnd ? "reply " : "move ") + cellName(c.move));
        }
    }

    // p: attacker to move unless defToMove. Returns +1 proven, -1 given up (nothing left to try), 0 stopped.
    int run(const Pos& p, bool defToMove, int threads, double seconds, const std::function<void()>& tick = {}) {
        rootPos = canonical(p); rootAnd = defToMove; stop = false;
        root = get(keyOf(rootPos, defToMove), defToMove, 1, 1);
        if (threads == 1 && !tick) {                 // no second thread to watch the clock: many short searches in a row
            deadline = std::chrono::steady_clock::now() + std::chrono::microseconds((int64_t)(seconds * 1e6));
            worker();
            return node[root].pn == 0 ? 1 : node[root].dn == 0 ? -1 : 0;
        }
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

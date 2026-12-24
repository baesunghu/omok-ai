// Makes training data for the guide network: solves many random opening positions with the prover and writes down,
// for every examined position, how much work each move cost.
//
//   lessons <threat.net> <out> <seed> <seconds> <work per position> [guide.net] [threat.tape]
//
// The optional tape collects one in 30 positions of the threat searches, as input for "train fit".
//
// Record (fixed size): side to move (0 attacker, 1 defender), solved, cell[NC] (0 empty, 1 attacker, 2 defender),
// shape codes u16[2][NC], then per cell: status (0 no information, 1 attacker wins after this move, 2 still open)
// and log2 of the work spent on it, times 8.
#include "quiet.hpp"
#include <iostream>
#include <random>
using namespace gp;

static void write(std::ofstream& out, Quiet& q, Eval& ev, uint32_t id, const Pos& p, long& count) {
    auto& x = q.node[id];
    uint8_t status[NC]{}, cost[NC]{}; int seen = 0, won = 0;
    for (uint32_t i = x.ch; i < x.ch + x.nch; i++) {
        const auto& c = q.child[i];
        if (!c.node || !q.node[c.node].expanded) continue;
        const auto& y = q.node[c.node];
        if (y.dn == 0) continue;
        status[c.move] = y.pn == 0 ? 1 : 2;
        cost[c.move] = (uint8_t)std::min(255.f, 8 * std::log2(1 + y.spent));
        seen++; won += y.pn == 0;
    }
    if (x.isAnd ? !won : seen < 2 && !won) return;
    ev.set(p, *q.net);
    uint8_t head[2] = {x.isAnd, (uint8_t)(x.pn == 0)}, cell[NC];
    for (int c = 0; c < NC; c++) cell[c] = (uint8_t)(p.at(c) + 1);
    out.write((char*)head, 2); out.write((char*)cell, NC); out.write((char*)ev.raw, sizeof ev.raw);
    out.write((char*)status, NC); out.write((char*)cost, NC);
    count++;
}

int main(int argc, char** argv) {
    if (argc < 6) { std::printf("usage: lessons <threat.net> <out> <seed> <seconds> <work per position> [guide.net] [threat.tape]\n"); return 2; }
    Net net;
    if (!net.load(argv[1])) { std::printf("cannot read %s\n", argv[1]); return 1; }
    Guide guide;
    if (argc > 6 && !guide.load(argv[6])) { std::printf("cannot read %s\n", argv[6]); return 1; }
    std::ofstream out(argv[2], std::ios::binary), tapeOut;
    if (argc > 7) tapeOut.open(argv[7], std::ios::binary);
    std::vector<uint8_t> tape;
    std::mt19937_64 rng((uint64_t)std::atoll(argv[3]));
    auto t0 = std::chrono::steady_clock::now();
    auto seconds = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    Threat t(&net); Eval ev;
    const int mid = N / 2 * N + N / 2;
    long count = 0, positions = 0, solved = 0;
    auto near = [&](const Pos& p, int d) {           // random empty cell within distance d of a stone
        for (;;) { int c = (int)(rng() % NC); if (!p.empty(c)) continue; bool ok = false; (p.st[0] | p.st[1]).each([&](int s) { ok |= G.dist[c][s] <= d; }); if (ok) return c; }
    };
    while (seconds() < std::atof(argv[4])) {
        // attacker in the centre, then alternating: defender anywhere (mostly near), attacker one of the prover's favourites
        Pos p; p.put(mid, ATT);
        int stones = 3 + (int)(rng() % 4);
        for (int s = DEF; p.n < stones; s ^= 1) {
            if (s == DEF) { p.put(rng() % 4 ? near(p, 1 + (int)(rng() % 3)) : near(p, N), DEF); continue; }
            Quiet q(&net); if (guide.ready()) q.guide = &guide;
            Quiet::Leaf r; q.evalOr(t, p, r);
            if (r.verdict || r.kids.empty()) break;
            size_t k = rng() % std::min<size_t>(r.kids.size(), 6);
            p.put(r.kids[k].move, ATT);
        }
        if (p.n < stones) continue;
        Quiet q(&net);
        if (guide.ready()) q.guide = &guide;
        if (argc > 7) q.tape = &tape;
        q.workLimit = (uint64_t)std::atof(argv[5]) * (p.n % 2 && p.n == 3 ? 5 : 1);
        q.rootPos = Quiet::canonical(p); q.rootAnd = p.n % 2; q.root = q.get(Quiet::keyOf(q.rootPos, q.rootAnd), q.rootAnd, 1, 1);
        q.worker();
        positions++; solved += q.node[q.root].pn == 0;
        for (size_t i = 0; i + Threat::RECORD <= tape.size(); i += Threat::RECORD) if (rng() % 30 == 0) tapeOut.write((char*)&tape[i], Threat::RECORD);
        tape.clear();
        std::vector<char> seen(q.node.size(), 0); std::vector<std::pair<uint32_t, Pos>> todo{{q.root, q.rootPos}};
        while (!todo.empty()) {
            auto [id, c] = todo.back(); todo.pop_back();
            if (seen[id]) continue;
            seen[id] = 1;
            const auto x = q.node[id];
            if (!x.nch) continue;
            write(out, q, ev, id, c, count);
            for (uint32_t i = x.ch; i < x.ch + x.nch; i++) if (q.child[i].node) { Pos d = c; d.put(q.child[i].move, x.isAnd ? DEF : ATT); todo.push_back({q.child[i].node, Quiet::canonical(d)}); }
        }
    }
    std::printf("%ld positions, %ld solved, %ld records\n", positions, solved, count);
}

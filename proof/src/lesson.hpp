// Training records for the guide network: for every examined position, how much work each move cost and whether the
// threat search decided it.
//
// Record (fixed size): flags, result, cell[NC] (0 empty, 1 attacker, 2 defender), shape codes u16[2][NC], then per
// cell: status (0 no information, 1 attacker wins after this move, 2 still open) and log2 of the work spent on it,
// times 8.
//   flags   1: defender to move, 64: one of three such positions was kept (weight 3), 128: "result & 2" is valid
//   result  1: won, 2: the threat search won (defender to move: it won after a pass)
#pragma once
#include "quiet.hpp"

namespace gp {

inline bool writeLesson(std::ofstream& out, const Quiet& q, Eval& ev, uint32_t id, const Pos& p) {
    const auto& x = q.node[id];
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
    const bool moves = x.isAnd ? won > 0 : seen > 1 || won;
    // no label if the search did not run: result taken from a book, or a five to stop
    const bool ran = x.isAnd ? !fives<ATT>(p).any() : x.nch || x.how == Quiet::BY_THREATS;
    const bool sampled = !moves && p.key[0] % 3 == 0;
    if (!moves && !(ran && sampled)) return false;
    ev.set(p, *q.net);
    const uint8_t head[2] = {(uint8_t)(x.isAnd | (sampled ? 64 : 0) | (ran ? 128 : 0)), (uint8_t)((x.pn == 0) | ((x.isAnd ? x.passWins : x.how == Quiet::BY_THREATS) ? 2 : 0))};
    uint8_t cell[NC];
    for (int c = 0; c < NC; c++) cell[c] = (uint8_t)(p.at(c) + 1);
    out.write((char*)head, 2); out.write((char*)cell, NC); out.write((char*)ev.raw, sizeof ev.raw);
    out.write((char*)status, NC); out.write((char*)cost, NC);
    return true;
}
// All positions of a finished or stopped search.
inline size_t writeLessons(std::ofstream& out, const Quiet& q) {
    std::vector<char> seen(q.node.size(), 0);
    std::vector<std::pair<uint32_t, Pos>> todo{{q.root, q.rootPos}};
    Eval ev; size_t count = 0;
    while (!todo.empty()) {
        auto [id, p] = todo.back(); todo.pop_back();
        const auto& x = q.node[id];
        if (seen[id] || !x.expanded) continue;
        seen[id] = 1;
        count += writeLesson(out, q, ev, id, p);
        for (uint32_t i = x.ch; i < x.ch + x.nch; i++) if (q.child[i].node) { Pos d = p; d.put(q.child[i].move, x.isAnd ? DEF : ATT); todo.push_back({q.child[i].node, Quiet::canonical(d)}); }
    }
    return count;
}

}  // namespace gp

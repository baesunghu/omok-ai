// Training records for the guide network: for every examined position, how much work each move cost.
//
// Record (fixed size): side to move (0 attacker, 1 defender), solved, cell[NC] (0 empty, 1 attacker, 2 defender),
// shape codes u16[2][NC], then per cell: status (0 no information, 1 attacker wins after this move, 2 still open)
// and log2 of the work spent on it, times 8. Read by tools/train_guide.py.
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
    if (x.isAnd ? !won : seen < 2 && !won) return false;
    ev.set(p, *q.net);
    uint8_t head[2] = {x.isAnd, (uint8_t)(x.pn == 0)}, cell[NC];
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
        if (seen[id]) continue;
        seen[id] = 1;
        const auto& x = q.node[id];
        if (!x.nch) continue;
        count += writeLesson(out, q, ev, id, p);
        for (uint32_t i = x.ch; i < x.ch + x.nch; i++) if (q.child[i].node) { Pos d = p; d.put(q.child[i].move, x.isAnd ? DEF : ATT); todo.push_back({q.child[i].node, Quiet::canonical(d)}); }
    }
    return count;
}

}  // namespace gp

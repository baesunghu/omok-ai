// From a book of quiet moves to a full certificate.
//
// The book only says which quiet move wins in the positions where threats alone do not. Everything else is found again
// here: which replies matter after each quiet move, and the threat proof against each of them. If this time a
// different set of replies matters and one of them is not in the book, a small search fills the gap.
#pragma once
#include "quiet.hpp"

namespace gp {

struct Certifier {
    Certificate& book;
    const Net* net; const Guide* guide;
    Threat t;
    Certificate cert, used;                          // used: the lines of the book that the certificate needs
    size_t quiet = 0, threats = 0, gaps = 0;
    uint64_t gapWork = 300000000;                    // effort allowed for one gap
    std::string error;

    Certifier(Certificate& b, const Net* n, const Guide* g = nullptr) : book(b), net(n), guide(g), t(n) {}

    // Attacker to move; `zone` receives the first-order zone if the win is by threats.
    bool byThreats(Pos& p, uint64_t budget, int patience, Cells* zone) {
        Zone z;
        if (!zone && cert.find(p, nullptr)) return true;
        if (zone && !book.find(p, nullptr) && cert.find(p, &z)) { *zone = z.z[1]; return true; }
        for (t.patience = 1; t.patience <= patience; t.patience *= 8, budget *= 8) {
            if (t.solve(p, budget) <= 0) continue;
            z = t.proof(p, &cert);
            if (zone) *zone = z.z[1];
            threats++;
            return true;
        }
        return false;
    }
    bool attacker(Pos p) {
        int m = book.move(p);
        if (m == NONE) {
            if (byThreats(p, 1000000, 8, nullptr)) return true;
            Quiet q(net); q.guide = guide; q.known = &book; q.workLimit = gapWork;
            q.rootPos = Quiet::canonical(p); q.root = q.get(Quiet::keyOf(q.rootPos, false), false, 1, 1);
            q.worker();
            if (q.node[q.root].pn) { error = "no win found again:\n" + boardText(p); return false; }
            gaps++;
            Certificate more; q.collect(more);
            for (auto& l : more.lines) book.lines.insert(l);
            m = book.move(p);
            if (m == NONE) return byThreats(p, 100000000, 512, nullptr);
        }
        if (cert.find(p, nullptr)) return true;
        Zone all; for (int j = 1; j < 4; j++) all.z[j] = G.full;
        cert.add(p, m, all); used.add(p, m, all); quiet++;
        p.put(m, ATT);
        return defender(p);
    }
    bool defender(Pos p, const Cells& except = {}) { // except: replies that nothing is claimed about
        Cells need = fives<ATT>(p);
        if (need.count() > 1) return true;
        if (!need.any() && !byThreats(p, 1000000, 1, &need)) need = p.empties();
        bool ok = true;
        need.each([&](int c) { if (ok && !except.has(c)) { p.put(c, DEF); ok = attacker(p); p.del(c, DEF); } });
        return ok;
    }
};

}  // namespace gp

// batch: solves many continuations of one position, one after the other; each one can use what the earlier ones found.
//
//   batch --net net/threat.net --guide net/guide11.net [--seconds 1] [--known pool.book ...] [--book new.book]
//         [--enough 12] f6 e5 h7 : d5 f5 g5 ...         or   f6 e5 h7 : all
//
// The moves before the colon are the stones on the board (black first), each move after it is tried on its own. Black,
// the attacker, has to win. "pass" is a move without a stone: with it White can be the attacker as well, for example after
// 1.f6 e5 2.g5 e7 3.a1 as e5 f6 e7 g5 pass : a1. "all" stands for white's replies that matter: if black wins by threats after a pass, only
// the zone of that proof does (see quiet.hpp), and of symmetric replies one is enough. The replies that look hardest
// come first, and the rest is left alone once --enough of them have resisted.
// Prints one line per move: "d5 won 0.12", "d5 open 1.00 pn dn" or "d5 skipped", and "done" at the end. The book gets
// only the quiet moves that the known books do not have. This is the working horse of tools/deep.py.
#include "guide.hpp"
#include "quiet.hpp"
#include <iostream>

using namespace gp;

int main(int argc, char** argv) {
    std::string netFile = "net/threat.net", guideFile, bookFile;
    std::vector<int> moves, tries; bool after = false, all = false; double limit = 1; int enough = 1000;
    Certificate known, fresh;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto value = [&] { if (i + 1 >= argc) { std::printf("%s needs a value\n", a.c_str()); std::exit(2); } return std::string(argv[++i]); };
        if (a == "--net") netFile = value(); else if (a == "--guide") guideFile = value(); else if (a == "--book") bookFile = value();
        else if (a == "--seconds") limit = std::atof(value().c_str()); else if (a == "--enough") enough = std::atoi(value().c_str());
        else if (a == "--known") { std::string f = value(); if (!known.read(f)) { std::printf("cannot read %s\n", f.c_str()); return 2; } }
        else if (a == ":") after = true;
        else if (after && a == "all") all = true;
        else if (!after && a == "pass") moves.push_back(-1);
        else { int c = parseCell(a); if (c < 0) { std::printf("not a move: %s\n", a.c_str()); return 2; } (after ? tries : moves).push_back(c); }
    }
    Net net; Guide guide;
    if (!net.load(netFile)) { std::printf("cannot read %s\n", netFile.c_str()); return 2; }
    if (!guideFile.empty() && !guide.load(guideFile)) { std::printf("cannot read %s\n", guideFile.c_str()); return 2; }
    Pos p;
    for (size_t i = 0; i < moves.size(); i++) if (moves[i] >= 0) { if (!p.empty(moves[i])) { std::printf("cell used twice\n"); return 2; } p.put(moves[i], (int)(i & 1)); }
    if (all) {
        if (!(moves.size() & 1)) { std::printf("\"all\" needs white to move\n"); return 2; }
        Quiet s(&net); if (guide.ready()) s.guide = &guide;
        Threat t(&net); Quiet::Leaf r;
        s.evalAnd(t, p, r);
        if (r.verdict < 0) { std::printf("lost\ndone\n"); return 0; }        // white has a four that black cannot meet, or wins first
        std::sort(r.kids.begin(), r.kids.end(), [](const Quiet::Child& a, const Quiet::Child& b) { return a.pn > b.pn; });
        for (auto& c : r.kids) tries.push_back(c.move);
    }
    int resisted = 0;
    for (int c : tries) {
        if (!p.empty(c)) { std::printf("cell used twice\n"); return 2; }
        if (resisted >= enough) { std::printf("%s skipped\n", cellName(c).c_str()); continue; }
        Pos q = p; q.put(c, (int)(moves.size() & 1));
        const bool defToMove = (moves.size() + 1) & 1;
        if (!defToMove && known.find(q, nullptr)) { std::printf("%s won 0 0 0\n", cellName(c).c_str()); continue; }
        Quiet s(&net);
        if (guide.ready()) s.guide = &guide;
        s.known = &known;
        auto t0 = std::chrono::steady_clock::now();
        const int r = s.run(q, defToMove, 1, limit);
        const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("%s %s %.3f %u %u\n", cellName(c).c_str(), r > 0 ? "won" : "open", t, s.node[s.root].pn, s.node[s.root].dn); std::fflush(stdout);
        resisted += r <= 0;
        Certificate got; s.collect(got, false);
        for (auto& l : got.lines) if (known.lines.insert(l).second) fresh.lines.insert(l);
    }
    if (!bookFile.empty()) {
        std::string start; for (int c : moves) start += (start.empty() ? "" : " ") + (c < 0 ? "pass" : cellName(c));
        fresh.write(bookFile, "black", start);
    }
    std::printf("done\n");
}

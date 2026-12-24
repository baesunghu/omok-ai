// batch: solves many continuations of one position, one after the other; each one can use what the earlier ones found.
//
//   batch --net net/threat.net --guide net/guide11.net [--seconds 1] [--known pool.book ...] [--book new.book]
//         f6 e5 h7 : d5 f5 g5 ...
//
// The moves before the colon are the stones on the board (black first), each move after it is tried on its own. Black,
// the attacker, has to win. Prints one line per move: "d5 won 0.12" or "d5 open 1.00 pn dn". The book gets only the
// quiet moves that the known books do not have. This is the working horse of tools/deep.py.
#include "guide.hpp"
#include "quiet.hpp"
#include <iostream>

using namespace gp;

int main(int argc, char** argv) {
    std::string netFile = "net/threat.net", guideFile, bookFile;
    std::vector<int> moves, tries; bool after = false; double limit = 1;
    Certificate known, fresh;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto value = [&] { if (i + 1 >= argc) { std::printf("%s needs a value\n", a.c_str()); std::exit(2); } return std::string(argv[++i]); };
        if (a == "--net") netFile = value(); else if (a == "--guide") guideFile = value(); else if (a == "--book") bookFile = value();
        else if (a == "--seconds") limit = std::atof(value().c_str());
        else if (a == "--known") { std::string f = value(); if (!known.read(f)) { std::printf("cannot read %s\n", f.c_str()); return 2; } }
        else if (a == ":") after = true;
        else { int c = parseCell(a); if (c < 0) { std::printf("not a move: %s\n", a.c_str()); return 2; } (after ? tries : moves).push_back(c); }
    }
    Net net; Guide guide;
    if (!net.load(netFile)) { std::printf("cannot read %s\n", netFile.c_str()); return 2; }
    if (!guideFile.empty() && !guide.load(guideFile)) { std::printf("cannot read %s\n", guideFile.c_str()); return 2; }
    Pos p;
    for (size_t i = 0; i < moves.size(); i++) { if (!p.empty(moves[i])) { std::printf("cell used twice\n"); return 2; } p.put(moves[i], (int)(i & 1)); }
    for (int c : tries) {
        if (!p.empty(c)) { std::printf("cell used twice\n"); return 2; }
        Pos q = p; q.put(c, (int)(moves.size() & 1));
        const bool defToMove = (moves.size() + 1) & 1;
        Quiet s(&net);
        if (guide.ready()) s.guide = &guide;
        s.known = &known;
        auto t0 = std::chrono::steady_clock::now();
        const int r = s.run(q, defToMove, 1, limit);
        const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("%s %s %.2f %u %u\n", cellName(c).c_str(), r > 0 ? "won" : "open", t, s.node[s.root].pn, s.node[s.root].dn); std::fflush(stdout);
        Certificate got; s.collect(got, false);
        for (auto& l : got.lines) if (known.lines.insert(l).second) fresh.lines.insert(l);
    }
    if (!bookFile.empty()) {
        std::string start; for (int c : moves) start += (start.empty() ? "" : " ") + cellName(c);
        fresh.write(bookFile, "black", start);
    }
}

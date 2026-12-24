// Makes training data for the guide network (see lesson.hpp) by solving many random opening positions.
//
//   lessons <threat.net> <out> <seed> <seconds> <work per position> [guide.net] [threat.tape]
//
// The optional tape collects one in 30 positions of the threat searches, as input for "train fit".
#include "lesson.hpp"
#include <iostream>
#include <random>
using namespace gp;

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
    Threat t(&net);
    const int mid = N / 2 * N + N / 2;
    long count = 0, positions = 0, solved = 0;
    auto near = [&](const Pos& p, int d) {           // random empty cell within distance d of a stone
        for (;;) { int c = (int)(rng() % NC); if (!p.empty(c)) continue; bool ok = false; (p.st[0] | p.st[1]).each([&](int s) { ok |= G.dist[c][s] <= d; }); if (ok) return c; }
    };
    while (seconds() < std::atof(argv[4])) {
        // Attacker in the centre, then alternating. Attacker: one of the prover's favourites. Defender: a random cell,
        // mostly near other stones, or (with a guide) one of the replies the guide expects to be hardest.
        Pos p; p.put(mid, ATT);
        int stones = 3 + (int)(rng() % 4);
        const bool hard = guide.ready() && rng() % 3;
        for (int s = DEF; p.n < stones; s ^= 1) {
            if (s == DEF) {
                Quiet q(&net); q.guide = &guide;
                Quiet::Leaf r;
                if (hard && p.n > 1) q.evalAnd(t, p, r);
                if (r.kids.size() < 8) { p.put(rng() % 4 ? near(p, 1 + (int)(rng() % 3)) : near(p, N), DEF); continue; }
                std::sort(r.kids.begin(), r.kids.end(), [](auto& a, auto& b) { return a.pn != b.pn ? a.pn > b.pn : a.move < b.move; });
                p.put(r.kids[rng() % 8].move, DEF);
                continue;
            }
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
        count += (long)writeLessons(out, q);
    }
    std::printf("%ld positions, %ld solved, %ld records\n", positions, solved, count);
}

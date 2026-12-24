// prove: searches for a forced win and writes down what it found.
//
//   prove --net net/threat.net [--guide net/guide11.net] [--seconds 60] [--threads 4] [--white]
//         [--known old.book ...] [--book out.book] [--cert out.cert] [--lessons out.bin] [--tree depth] [--nocert] moves...
//
// "moves" are the stones on the board from the first one on, black first, e.g.  f6 e5.  The attacker is black (or
// white with --white). The book holds only the quiet moves (small); the certificate holds a move for every position
// of the proof and is what check.cpp verifies. Lessons are training data for the guide network. --tree prints where the
// effort went (positions are turned into a standard orientation on the way, so the names of the moves can be mirrored).
// The output says "found", not "proven": only the checker decides that.
#include "certify.hpp"
#include "lesson.hpp"
#include <iostream>
using namespace gp;

int main(int argc, char** argv) {
    std::string netFile = "net/threat.net", guideFile, bookFile, certFile, lessonFile, start;
    std::vector<std::string> knownFiles; std::vector<int> moves;
    double limit = 60; bool certify = true; int tree = 0, threads = (int)std::max(1u, std::thread::hardware_concurrency()); bool white = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto value = [&] { if (i + 1 >= argc) { std::printf("%s needs a value\n", a.c_str()); std::exit(2); } return std::string(argv[++i]); };
        if (a == "--net") netFile = value(); else if (a == "--guide") guideFile = value();
        else if (a == "--seconds") limit = std::atof(value().c_str()); else if (a == "--threads") threads = std::atoi(value().c_str());
        else if (a == "--known") knownFiles.push_back(value()); else if (a == "--book") bookFile = value(); else if (a == "--cert") certFile = value();
        else if (a == "--lessons") lessonFile = value(); else if (a == "--tree") tree = std::atoi(value().c_str());
        else if (a == "--white") white = true;
        else if (a == "--nocert") certify = false;
        else { int c = parseCell(a); if (c < 0) { std::printf("not a move: %s\n", a.c_str()); return 2; } moves.push_back(c); start += (start.empty() ? "" : " ") + a; }
    }
    Net net; Guide guide; Certificate known;
    if (!net.load(netFile)) { std::printf("cannot read %s\n", netFile.c_str()); return 2; }
    if (!guideFile.empty() && !guide.load(guideFile)) { std::printf("cannot read %s\n", guideFile.c_str()); return 2; }
    for (auto& f : knownFiles) if (!known.read(f)) { std::printf("cannot read %s\n", f.c_str()); return 2; }
    Pos p;
    for (size_t i = 0; i < moves.size(); i++) { if (!p.empty(moves[i])) { std::printf("cell used twice\n"); return 2; } p.put(moves[i], (int)(i & 1) ^ white); }
    const bool defToMove = (moves.size() & 1) ^ white;
    std::cout << boardText(p, white ? 'O' : 'X', white ? 'X' : 'O') << (moves.size() & 1 ? "white" : "black") << " to move, looking for a win of " << (white ? "white" : "black") << "\n";

    Quiet q(&net);
    if (guide.ready()) q.guide = &guide;
    if (!known.lines.empty()) q.known = &known;
    auto t0 = std::chrono::steady_clock::now(); double last = 0;
    auto seconds = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    int r = q.run(p, defToMove, threads, limit, [&] {
        if (seconds() - last < std::max(10., last / 10)) return;
        last = seconds(); std::lock_guard<std::mutex> l(q.mu);
        std::printf("  %.0fs  %llu jobs  pn %u  dn %u\n", last, (unsigned long long)q.jobs, q.node[q.root].pn, q.node[q.root].dn); std::fflush(stdout);
    });
    std::printf("%s after %.1fs, %llu jobs, %.1fM work\n", r > 0 ? "win found" : r < 0 ? "gave up: no candidate move left" : "time is up", seconds(), (unsigned long long)q.jobs, (double)q.work / 1e6);
    if (tree) q.show(tree);
    if (!lessonFile.empty()) { std::ofstream f(lessonFile, std::ios::binary); std::printf("lessons: %zu records\n", writeLessons(f, q)); }
    if (r <= 0 && bookFile.empty()) return 1;
    Certificate book; q.collect(book);
    std::printf("book: %zu quiet moves\n", book.lines.size());
    if (r > 0 && certify) {
        t0 = std::chrono::steady_clock::now();
        Certifier c(book, &net, guide.ready() ? &guide : nullptr);
        if (!(defToMove ? c.defender(p) : c.attacker(p))) { std::printf("certificate failed: %s\n", c.error.c_str()); r = 0; }
        else {
            std::printf("certificate: %zu lines (%zu quiet, %zu threat proofs, %zu gaps filled) in %.1fs\n", c.cert.lines.size(), c.quiet, c.threats, c.gaps, seconds());
            if (!certFile.empty()) c.cert.write(certFile, white ? "white" : "black", start);
        }
    }
    if (!bookFile.empty()) book.write(bookFile, white ? "white" : "black", start);
    return r > 0 ? 0 : 1;
}

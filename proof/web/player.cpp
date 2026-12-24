// The proven side as an opponent in the browser (WebAssembly, see build_web.sh).
//
// The books hold the quiet moves of the proof. Every other position of the proof is won by threats alone, so the
// threat search finds the move again while playing. If neither gives a move, the position is not part of the proof.
#include "../src/threat.hpp"
#include <sstream>
using namespace gp;

#define EXPORT(name) extern "C" __attribute__((export_name(#name)))
extern "C" void* __cxa_allocate_exception(size_t) { std::abort(); }      // nothing here throws
extern "C" void __cxa_throw(void*, void*, void*) { std::abort(); }

static Net net;
static Certificate book;
static Threat* threat;
static Pos pos;
static std::string input;
static uint64_t used;                                                    // work of the last threat search

EXPORT(input) char* inputBuffer(int bytes) { input.assign((size_t)bytes, '\0'); return input.data(); }
EXPORT(loadNet) int loadNet() { std::istringstream in(input); threat = new Threat(&net); return net.load(in); }
EXPORT(loadBook) int loadBook() { std::istringstream in(input); book.read(in); return (int)book.lines.size(); }
EXPORT(size) int size() { return N; }
EXPORT(clear) void clear() { pos = Pos(); }
EXPORT(put) void put(int cell, int side) { pos.put(cell, side); }        // side 0: the proven side
EXPORT(del) void del(int cell, int side) { pos.del(cell, side); }

EXPORT(quiet) int quiet() { const int m = book.move(pos); return m == NONE ? -1 : m; }   // the book's move alone, without any search
EXPORT(effort) double effort() { return (double)used; }

enum { FIVE = 0, FOURS = 1, THREATS = 2, QUIET = 3 };
// The proven side's move: cell + 256 * how; -1 if none is known. `work`: effort allowed for the threat search.
EXPORT(answer) int answer(int work) {
    used = 0;
    Cells five = fives<ATT>(pos);
    if (five.any()) return five.first() + 256 * FIVE;
    if (threat->fours.run<ATT>(pos, 1000000)) return threat->fours.a[0] + 256 * FOURS;
    int m = book.move(pos);
    if (m != NONE) return m + 256 * QUIET;
    const uint64_t before = threat->work;
    const int won = threat->solve(pos, (uint64_t)work);
    used = threat->work - before;
    if (won <= 0) return -1;
    const auto& x = threat->node[threat->root];
    for (uint32_t i = x.ch; i < x.ch + x.nch; i++) { const auto& c = threat->child[i]; if (c.node && threat->node[c.node].pn == 0) return c.move + 256 * THREATS; }
    return -1;
}

"""Engine against engine from one position, with more time for Black: does White hold?

  python tools/match.py --engine DIR [--black 2] [--white 0.2] [--games 14] [--jobs 2] [--out FILE] f6 e5 g5 e7

Plays `games` games. Each starts with another next move (the engine's best ones); after that the engine plays both sides,
with the given seconds for each move. A game ends with five in a row or as soon as White can rest: the empty cells can be
grouped into pairs so that every row of five that Black could still fill contains a pair. From then on White answers in the
same pair and Black never gets five, so this end is certain (freestyle: a longer row contains five as well).

The moves before the end are only what the engine likes. So a match is evidence about the first position, not a proof.
"""
import argparse, os, queue, random, sys, threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rapfi import Board, Engine

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def rows_of_five(n):
    return [[(r + k * dr) * n + c + k * dc for k in range(5)] for r in range(n) for c in range(n) for dr, dc in DIRECTIONS
            if r + 4 * dr < n and 0 <= c + 4 * dc < n]


def five(n, stones, c):                           # does the stone on c complete five or more?
    for dr, dc in DIRECTIONS:
        run = 1
        for g in (1, -1):
            r, q = c // n + g * dr, c % n + g * dc
            while 0 <= r < n and 0 <= q < n and r * n + q in stones: run += 1; r += g * dr; q += g * dc
        if run >= 5: return True
    return False


def rest(rows, black, white, tries=6000, rnd=random.Random(1)):
    """Pairs of empty cells, no cell in two of them, so that every row without a white stone contains one. None: none found."""
    live = {frozenset(c for c in w if c not in black) for w in rows if not any(c in white for c in w)}
    if any(len(w) < 2 for w in live): return None
    live = [sorted(w) for w in live if not any(v < w for v in live)]          # a row that contains another one is covered with it
    pairs = [[(a, b) for i, a in enumerate(w) for b in w[i + 1:]] for w in live]
    covers = {}
    for i, l in enumerate(pairs):
        for p in l: covers.setdefault(p, []).append(i)
    owner, count, bare, late = {}, [0] * len(live), set(range(len(live))), {}

    def change(p, by):
        for c in p:
            if by > 0: owner[c] = p
            else: del owner[c]
        for i in covers[p]:
            count[i] += by
            (bare.discard if count[i] else bare.add)(i)
    for t in range(tries):                        # take a row without a pair, put the best pair into it, drop the pairs in its way
        if not bare: return sorted(set(owner.values()))
        best = None
        for p in pairs[rnd.choice(tuple(bare))]:
            out = {owner[c] for c in p if c in owner}
            lost = {}
            for q in out:
                for i in covers[q]: lost[i] = lost.get(i, 0) + 1
            loss = sum(count[i] == k for i, k in lost.items()) + sum(3 for q in out if t - late.get(q, -9) < 6)
            gain = sum(count[i] == lost.get(i, 0) for i in covers[p]) - loss
            if rnd.random() < .04: gain += rnd.randrange(8)
            if best is None or (gain, rnd.random()) > best[0]: best = (gain, rnd.random()), p, out
        for q in best[2]: change(q, -1)
        change(best[1], 1); late[best[1]] = t
    return None


def play(engine, board, rows, moves, seconds):
    n, ms = board.N, list(moves)
    while True:
        black, white = set(ms[::2]), set(ms[1::2])
        if len(ms) % 2 == 0:
            pairs = rest(rows, black, white)
            if pairs is not None: return "White can rest", ms
        if len(ms) == n * n: return "draw", ms
        says = engine.ask(ms, seconds[len(ms) % 2], 1)
        if not says: return "the engine gave no move", ms
        ms.append(says[0][0])
        if five(n, set(ms[(len(ms) - 1) % 2::2]), ms[-1]): return ("White", "Black")[len(ms) % 2] + " wins", ms


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("moves", nargs="+")
    a.add_argument("--engine", required=True, help="folder with pbrain-rapfi, its config and its networks")
    a.add_argument("--black", type=float, default=2); a.add_argument("--white", type=float, default=.2)
    a.add_argument("--games", type=int, default=14); a.add_argument("--jobs", type=int, default=2)
    a.add_argument("--size", type=int, default=11); a.add_argument("--out", help="append the games to this file")
    a = a.parse_args()
    board = Board(a.size); rows = rows_of_five(a.size); start = [board.cell(m) for m in a.moves]
    first = Engine(a.engine, board); nexts = first.ask(start, 5, a.games); first.close()
    todo, lock, results = queue.Queue(), threading.Lock(), {}
    for c, _ in nexts[:a.games]: todo.put(c)

    def work():
        e = Engine(a.engine, board)
        while True:
            try: c = todo.get_nowait()
            except queue.Empty: break
            end, ms = play(e, board, rows, start + [c], (a.black, a.white))
            line = f"{end} after {len(ms)} stones: {' '.join(map(board.name, ms))}"
            with lock:
                results[end] = results.get(end, 0) + 1; print(line, flush=True)
                if a.out: open(a.out, "a").write(line + "\n")
        e.close()
    workers = [threading.Thread(target=work) for _ in range(a.jobs)]
    for w in workers: w.start()
    for w in workers: w.join()
    print(f"{' '.join(a.moves)}, Black {a.black:g} s and White {a.white:g} s a move: " + ", ".join(f"{k} {v}" for k, v in sorted(results.items())))


if __name__ == "__main__": main()

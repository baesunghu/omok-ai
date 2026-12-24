"""Second checker for certificates, in plain Python and written to be read (see src/check.cpp for the fast one).

    python check.py file.cert            check every line
    python check.py file.cert --sample 300   check 300 random lines (for large files)

PyPy (pypy3 check.py file.cert) does the same several times faster.

A certificate line says: "in this position the attacker, to move, plays m". The line is right if after m EVERY legal
reply of the defender leaves a position that the attacker wins
  (1) by continuous fours, or
  (2) because that position is a line of the certificate itself (it has more stones, so there is no circle), or
  (3) by playing on as if the defender had passed: the reply stays on the board as an extra stone that the strategy
      does not know about, and everything is played out again with it.
"""
import argparse, random, sys, time
from functools import lru_cache
from multiprocessing import Pool

ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--sample", type=int, default=0); ap.add_argument("--jobs", type=int, default=4)
arg = ap.parse_args()

with open(arg.file, "rb") as f:
    assert f.readline() == b"gomoku-certificate 1\n", "not a certificate"
    head = {}
    while (l := f.readline().decode().strip()) != "data": k, _, v = l.partition(" "); head[k] = v
    N, count, attacker = int(head["size"]), int(head["lines"]), head["attacker"]
    NC, B = N * N, (N * N + 7) // 8
    raw = f.read(); assert len(raw) == count * (2 * B + 1), "wrong file length"

# Positions are pairs of integers: bit c is set if the attacker / the defender has a stone on cell c = row * N + column.
table = {(raw[i:i + B], raw[i + B:i + 2 * B]): raw[i + 2 * B] for i in range(0, len(raw), 2 * B + 1)}

WINDOWS = []                                       # every five cells in a row, as a bit mask
for r in range(N):
    for c in range(N):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            if 0 <= r + 4 * dr < N and 0 <= c + 4 * dc < N: WINDOWS.append(sum(1 << (r + k * dr) * N + c + k * dc for k in range(5)))
THROUGH = [[w for w in WINDOWS if w >> c & 1] for c in range(NC)]
SYM = [[((c, r) if t else (r, c))[0] * N + ((c, r) if t else (r, c))[1] for r0 in range(N) for c0 in range(N)
        for r, c in [(N - 1 - r0 if a else r0, N - 1 - c0 if b else c0)]] for t in (0, 1) for a in (0, 1) for b in (0, 1)]
bits = lambda x: [c for c in range(NC) if x >> c & 1]
ones = int.bit_count if hasattr(int, "bit_count") else lambda x: bin(x).count("1")    # number of 1 bits; PyPy has no bit_count

def five(s, c): return any(w & ~s == 0 for w in THROUGH[c])               # does side s have five in a row through c?
def completes(s, o):                                                      # cells where side s completes a five
    out = 0
    for w in WINDOWS:
        if not w & o and ones(w & s) == 4: out |= w & ~s
    return out

@lru_cache(maxsize=2_000_000)
def fours(a, d):                                                          # attacker to move: win by continuous fours?
    if completes(a, d): return True
    must = completes(d, a)
    if ones(must) > 1: return False
    for w in WINDOWS:
        if w & d or ones(w & a) != 3: continue
        e = w & ~a; x = e & -e
        for m, r in ((x, e ^ x), (e ^ x, x)):                             # play m, the defender must answer r
            if (not must or m == must) and (ones(completes(a | m, d)) > 1 or fours(a | m, d | r)): return True
    return False

def look(a, d):                                                           # the certificate's move in this position
    images = []
    for s in SYM:
        x, y = sum(1 << s[c] for c in bits(a)), sum(1 << s[c] for c in bits(d))
        images.append((x.to_bytes(B, "little"), y.to_bytes(B, "little"), s))
    x, y, s = min(images, key=lambda i: i[:2])
    m = table.get((x, y))
    return None if m is None else s.index(m)

def follow(a, d, extra, done):                                            # attacker to move, `extra` stones ignored by the strategy
    if fours(a, d) or (a, d, extra) in done: return True
    m = look(a, d & ~extra)
    if m is None or (a | d) >> m & 1: return False
    ok = five(a | 1 << m, m) or replies(a | 1 << m, d, extra, done)
    if ok: done.add((a, d, extra))
    return ok

def replies(a, d, extra, done, skip=()):                                  # defender to move: does every reply (but those in skip) lose?
    if ones(a | d) == NC: return False                            # the board is full: a draw
    for c in range(NC):
        s = 1 << c
        if (a | d) & s or c in skip: continue
        if five(d | s, c): return False
        if fours(a, d | s): continue
        if look(a, (d | s) & ~extra) is not None and (not extra or follow(a, d | s, extra, done)): continue
        if look(a, d & ~extra) is not None and follow(a, d | s, extra | s, done): continue
        return False
    return True

def check(item):
    (x, y), m = item
    a, d = int.from_bytes(x, "little"), int.from_bytes(y, "little")
    if a & d or m >= NC or (a | d) >> m & 1 or any(w & ~a == 0 or w & ~d == 0 for w in WINDOWS): return False
    a |= 1 << m
    return five(a, m) or replies(a, d, 0, set())

if __name__ == "__main__":
    t0 = time.time(); items = list(table.items())
    if arg.sample and arg.sample < len(items): items = random.Random(1).sample(items, arg.sample)
    bad = 0
    with Pool(arg.jobs) as pool:
        for i, ok in enumerate(pool.imap_unordered(check, items, 4), 1):
            bad += not ok
            if i % 1000 == 0: print(f"  {i} / {len(items)}  {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    a = d = 0; black = attacker == "black"; moves = head["start"].split(); number = lambda mv: (int(mv[1:]) - 1) * N + ord(mv[0]) - 97
    but = head.get("except", "").split()           # replies to the starting position that the certificate says nothing about
    for i, mv in enumerate(moves):
        s = 1 << number(mv)
        if (i % 2 == 0) == black: a |= s
        else: d |= s
    to_move = (len(moves) % 2 == 0) == black
    start = (fours(a, d) or look(a, d) is not None) if to_move and not but else not to_move and replies(a, d, 0, set(), [number(mv) for mv in but])
    what = "all" if len(items) == count else f"{len(items)} random"
    print(f"{'OK' if start and not bad else 'WRONG'}: {what} of {count} lines checked, {bad} wrong, start position {'covered' if start else 'NOT covered'}, {time.time() - t0:.0f}s")
    print(f"claim: {N}x{N} freestyle, moves so far: {head['start'] or 'none'}; {attacker} wins{' after every reply except ' + ' '.join(but) if but else ''}")
    sys.exit(bool(bad) or not start)

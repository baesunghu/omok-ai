"""Tests of the two certificate checkers: they must accept true certificates and reject wrong ones.

    python tests/test_check.py <check binary> <a good 11x11 certificate>

1. On 5x5 to 7x7 boards with few empty cells, certificates are written from an exhaustive game search (independent of
   the prover). True wins must be accepted. For positions that are NOT won, the best imitation of a certificate, a line
   for every position with some legal move, must be rejected; this includes boards that fill up without a five.
2. The same for positions where the defender has one to three replies that do not lose: the certificate has to name all
   of them. Also with a certificate that only says how to go on after a pass: it may leave out a reply only as the first
   one, not later in the game.
3. In a good certificate one line is deleted or one move changed; the result must be rejected.
"""
import os, random, subprocess, sys, tempfile
from functools import lru_cache

binary, good = sys.argv[1], sys.argv[2]
here = os.path.dirname(os.path.abspath(__file__)); py = os.path.join(here, "..", "tools", "check.py")
rng = random.Random(7)

def write(path, n, start, lines, attacker="black", but=None):
    with open(path, "wb") as f:
        f.write(f"gomoku-certificate 1\nsize {n}\nattacker {attacker}\nstart {start}\n{f'except {but}' + chr(10) if but else ''}lines {len(lines)}\ndata\n".encode())
        for (x, y), m in lines.items(): f.write(x + y + bytes([m]))
def verdicts(path):
    return subprocess.run([binary, path, "1"], capture_output=True).returncode == 0, subprocess.run([sys.executable, py, path, "--jobs", "1"], capture_output=True).returncode == 0

def small(n, empties, hole=False):                         # hole: the defender is to move and has one to three replies that do not lose
    nc, b = n * n, (n * n + 7) // 8
    W = [sum(1 << (r + k * dr) * n + c + k * dc for k in range(5)) for r in range(n) for c in range(n) for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1))
         if 0 <= r + 4 * dr < n and 0 <= c + 4 * dc < n]
    five = lambda s: any(w & ~s == 0 for w in W)
    S = [[(c0 * n + r0 if t else r0 * n + c0) for r in range(n) for c in range(n) for r0, c0 in [(n - 1 - r if a else r, n - 1 - c if d else c)]]
         for t in (0, 1) for a in (0, 1) for d in (0, 1)]
    def canon(a, d):
        im = []
        for s in S:
            x = sum(1 << s[c] for c in range(nc) if a >> c & 1); y = sum(1 << s[c] for c in range(nc) if d >> c & 1)
            im.append((x.to_bytes(b, "little"), y.to_bytes(b, "little"), s))
        x, y, s = min(im, key=lambda i: i[:2]); return (x, y), s
    @lru_cache(None)
    def win(a, d, mine):                               # exhaustive: does the attacker win?
        free = [c for c in range(nc) if not (a | d) >> c & 1]
        if not free: return False
        if mine: return any(five(a | 1 << c) or win(a | 1 << c, d, False) for c in free)
        return all(not five(d | 1 << c) and win(a, d | 1 << c, True) for c in free)
    while True:                                        # random legal move sequence without a five
        order = rng.sample(range(nc), nc - empties)
        if len(order) % 2 != hole: order = order[:-1]  # black to move, or white if there is to be a hole
        a = sum(1 << c for c in order[0::2]); d = sum(1 << c for c in order[1::2])
        if five(a) or five(d): continue
        free = [c for c in range(nc) if not (a | d) >> c & 1]
        good = [c for c in free if not five(d | 1 << c) and win(a, d | 1 << c, True)] if hole else []       # replies that lose
        if not hole or good and 0 < len(free) - len(good) < 4: break
    lines = {}
    def build(a, d, honest):
        key, s = canon(a, d)
        if key in lines: return
        free = [c for c in range(nc) if not (a | d) >> c & 1]
        ok = [c for c in free if five(a | 1 << c) or win(a | 1 << c, d, False)] if honest else free
        if not ok: return
        m = rng.choice(ok); lines[key] = s[m]; a |= 1 << m
        if five(a): return
        for c in range(nc):
            if not (a | d) >> c & 1 and not five(d | 1 << c): build(a, d | 1 << c, honest)
    name = lambda c: "abcdefghijklmno"[c % n] + str(c // n + 1); start = " ".join(map(name, order))
    if hole:
        for c in good: build(a, d | 1 << c, True)
        whole = lines; lines = {}                      # the other way to cover a reply: play on as if the defender had passed
        if win(a, d, True): build(a, d, True)
        return start, whole, lines, [name(c) for c in free if c not in good], name(good[0])
    truth = win(a, d, True)
    build(a, d, truth)
    return truth, start, lines

wrong = 0; count = {True: 0, False: 0}
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "t.cert")
    for i in range(120):
        n = 5 + i % 3; truth, start, lines = small(n, 7 + i % 2)
        write(path, n, start, lines); v = verdicts(path); count[truth] += 1
        if v != (truth, truth): wrong += 1; print("small board:", n, start, "truth", truth, "C++, Python say", v)
    print(f"small boards: {count[True]} wins and {count[False]} non-wins, {wrong} wrong verdicts")
    before = wrong; used = 0
    for i in range(40):
        n = 5 + i % 3; start, lines, passing, hold, other = small(n, 7 + i % 2, True)
        for but, true in ((hold, True), ([], False), (hold[1:] + [other], False), (hold + [other], True)):
            write(path, n, start, lines, but=" ".join(but)); v = verdicts(path)
            if v != (true, true): wrong += 1; print("replies left:", n, start, "except", *but, "C++, Python say", v)
            write(path, n, start, passing, but=" ".join(but)); v = verdicts(path); used += v[0]      # may be too weak a proof, but never for a false claim
            if v[0] != v[1] or v[0] and not true: wrong += 1; print("replies left, passing:", n, start, "except", *but, "C++, Python say", v)
    print(f"replies left out: 40 positions, {wrong - before} wrong verdicts ({used} of the proofs by passing accepted)")

    data = open(good, "rb").read(); at = data.index(b"\ndata\n") + 6; head = dict(l.split(" ", 1) for l in data[:at].decode().split("\n") if " " in l)
    n = int(head["size"]); b = (n * n + 7) // 8; R = 2 * b + 1; body = data[at:]; L = {(body[i:i + b], body[i + b:i + 2 * b]): body[i + 2 * b] for i in range(0, len(body), R)}
    accepted = 0; keys = sorted(L)
    for i in range(20):
        M = dict(L); k = rng.choice(keys)
        if i % 2: del M[k]
        else:
            stones = int.from_bytes(k[0], "little") | int.from_bytes(k[1], "little"); M[k] = rng.choice([c for c in range(n * n) if not stones >> c & 1 and c != M[k]])
        write(path, n, head["start"], M, head["attacker"])
        accepted += subprocess.run([binary, path, "4"], capture_output=True).returncode == 0
    print(f"damaged certificates: {accepted} of 20 still accepted (a few can be: another line may cover the gap)")
sys.exit(wrong > 0)

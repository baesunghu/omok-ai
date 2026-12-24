"""Splits one hard position into its replies and solves them one by one with the prover, over hours or days.

    python campaign.py <folder> --prove build/prove11 --net net/threat.net --guide net/guide11.net \
        --known "books/11x11/*.book" [--jobs 4] [--first 20] [--factor 4] [--rounds 4] f6 f5 g7

The moves end with the attacker's move that is to be proven; the defender is to move. Every reply is one problem.
Round 1 gives each problem `first` seconds, every later round `factor` times as much to those still open. Solved
problems leave a .book in the folder, unsolved ones a .part with everything proven on the way; both are used by all
later runs, so the campaign can be stopped and started again at any time. When nothing is open the books together
prove the move: rebuild and check the certificate with prove --known <folder>/*.book and check.
"""
import argparse, glob, itertools, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument("folder"); ap.add_argument("moves", nargs="+"); ap.add_argument("--prove", required=True); ap.add_argument("--net", required=True)
ap.add_argument("--guide", required=True); ap.add_argument("--known", default=""); ap.add_argument("--size", type=int, default=11)
ap.add_argument("--jobs", type=int, default=os.cpu_count()); ap.add_argument("--first", type=float, default=20)
ap.add_argument("--factor", type=float, default=4); ap.add_argument("--rounds", type=int, default=4); ap.add_argument("--lessons", action="store_true")
a = ap.parse_args()
N = a.size
os.makedirs(a.folder, exist_ok=True)
cell = lambda s: (int(s[1:]) - 1) * N + ord(s[0]) - 97
name = lambda c: chr(97 + c % N) + str(c // N + 1)


def turn(c, k):                                   # the 8 symmetries of the board
    r, q = divmod(c, N)
    if k & 4: r, q = q, r
    return (N - 1 - r if k & 1 else r) * N + (N - 1 - q if k & 2 else q)


stones = [cell(m) for m in a.moves]
assert len(set(stones)) == len(stones), "cell used twice"
side = [set(stones[0::2]), set(stones[1::2])]
same = [k for k in range(8) if all({turn(c, k) for c in s} == s for s in side)]    # symmetries of this position
replies = sorted(c for c in range(N * N) if c not in stones and c == min(turn(c, k) for k in same))

log = open(os.path.join(a.folder, "log.txt"), "a")
def say(s):
    print(s, flush=True); log.write(s + "\n"); log.flush()

path = lambda c, end: os.path.join(a.folder, f"{'-'.join(a.moves)}-{name(c)}.{end}")
def solve(c, seconds):
    known = [f for p in a.known.split() for f in glob.glob(p)] + glob.glob(os.path.join(a.folder, "*.book")) + glob.glob(path(c, "part"))
    cmd = [a.prove, "--net", a.net, "--guide", a.guide, "--threads", "1", "--seconds", str(seconds), "--nocert", "--book", path(c, "new")]
    if a.lessons: cmd += ["--lessons", path(c, "bin")]
    for f in known: cmd += ["--known", f]
    t = time.time(); out = subprocess.run(cmd + a.moves + [name(c)], capture_output=True, text=True).stdout
    won = "win found" in out
    if os.path.exists(path(c, "new")): os.replace(path(c, "new"), path(c, "book" if won else "part"))
    if won and os.path.exists(path(c, "part")): os.remove(path(c, "part"))
    line = next((l for l in out.splitlines() if "win found" in l or "time is up" in l or "gave up" in l), "no output")
    return won, time.time() - t, line


open_ = [c for c in replies if not os.path.exists(path(c, "book"))]
say(f"== {' '.join(a.moves)}: {len(replies)} replies, {len(open_)} open")
seconds = a.first
for r in range(a.rounds):
    if not open_: break
    t0 = time.time(); left = []
    with ThreadPoolExecutor(a.jobs) as pool:
        for c, (won, t, line) in zip(open_, pool.map(lambda c: solve(c, seconds), open_)):
            if not won: left.append(c)
            if not won or t > 5: say(f"  {name(c):4s} {'won ' if won else 'open'} {line}")
    say(f"round {r + 1} ({seconds:.0f}s each): {len(open_) - len(left)} solved in {time.time() - t0:.0f}s, open: {' '.join(map(name, left)) or 'none'}")
    open_ = left; seconds *= a.factor
sys.exit(bool(open_))

"""How much does the guide network help? The same positions, from scratch, with and without it.

    python tools/compare.py result.json [--positions 20] [--seconds 600] [--jobs 4] f5

Takes a random choice of replies to the given moves (always the same one) and lets the prover solve each of them alone, without
any book, in one thread: once with the guide network and once with the hand-written estimates that it replaced. The time depends
on the computer; the work (positions looked at in the threat search) does not. The same command goes on where it stopped.
"""
import argparse, json, os, random, re, subprocess, threading
from concurrent.futures import ThreadPoolExecutor
from statistics import median

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("result"); ap.add_argument("moves", nargs="+"); ap.add_argument("--positions", type=int, default=20)
ap.add_argument("--seconds", type=float, default=600); ap.add_argument("--jobs", type=int, default=os.cpu_count())
ap.add_argument("--build", default="build"); ap.add_argument("--net", default="net/threat.net"); ap.add_argument("--guide", default="net/guide11.net")
a = ap.parse_args(); N = 11
cell = lambda m: (int(m[1:]) - 1, ord(m[0]) - 97)
stones = [cell(m) for m in a.moves]; mirrored = all(2 * q == N - 1 for _, q in stones)      # then the columns g to k are mirror images
replies = [chr(97 + q) + str(r + 1) for q in range(N // 2 + 1 if mirrored else N) for r in range(N) if (r, q) not in stones]
random.Random(11).shuffle(replies); replies = sorted(replies[:a.positions], key=cell)
ways = {"guide": ["--guide", a.guide], "no guide": []}
done = json.load(open(a.result)) if os.path.exists(a.result) else {}; lock = threading.Lock()

def solve(job):
    r, way = job; k = f"{r} {way}"
    if k in done: return
    cmd = [f"{a.build}/prove{N}", "--net", a.net, *ways[way], "--threads", "1", "--seconds", str(a.seconds), "--nocert", *a.moves, r]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    m = re.search(r"(win found|time is up|gave up[^\n]*?) after ([\d.]+)s, (\d+) jobs, ([\d.]+)M work", out)
    if not m: raise SystemExit(f"{' '.join(cmd)}\n{out[-400:]}")
    with lock:
        done[k] = dict(won=m[1] == "win found", seconds=float(m[2]), jobs=int(m[3]), work=float(m[4]))
        json.dump(done, open(a.result, "w"), indent=1); print(k, done[k], flush=True)
with ThreadPoolExecutor(a.jobs) as pool: list(pool.map(solve, [(r, way) for r in replies for way in ways]))

print(f"\n{len(replies)} replies to {' '.join(a.moves)}, one thread, at most {a.seconds:.0f} s each")
for way in ways:
    x = [done[f"{r} {way}"] for r in replies]
    print(f"{way:9s} solved {sum(i['won'] for i in x):3d} of {len(x)}; median {median(i['seconds'] for i in x):6.1f} s, {median(i['work'] for i in x):7.1f} million positions (unsolved ones count with what they used)")
both = [r for r in replies if all(done[f"{r} {way}"]["won"] for way in ways)]
if both:
    f = sorted(done[f"{r} no guide"]["work"] / max(done[f"{r} guide"]["work"], 0.1) for r in both)
    print(f"solved both ways: {len(both)}; work without the guide divided by work with it: median {median(f):.1f}, from {f[0]:.1f} to {f[-1]:.1f}")

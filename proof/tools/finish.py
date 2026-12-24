"""From the books of a solved first move to checked certificates, one for each reply of the other side.

    python tools/finish.py <folder> --known "state/f5.book" [--jobs 4] [--sample 200] [--only e5,f4] f5

For every reply (of each pair of mirrored ones only the one in the columns a to f) four steps, each by another program:
  1. build/prove11    finds the threat proofs again and writes the certificate and a book with the quiet moves that it needs
                      (if there is no win in the known books it looks for one, for --seconds, and leaves a .part if it finds none);
  2. build/check      checks every line of the certificate;
  3. tools/check.py   checks lines picked at random (it is slow; --sample 0 leaves it out);
  4. build/export     writes the list of moves for the Coq checker (formal/export.cpp; this step only if it is there).
The results are kept in <folder>/table.json, one entry for each reply; the same command goes on where it stopped.
"""
import argparse, glob, json, os, re, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("folder"); ap.add_argument("moves", nargs="+"); ap.add_argument("--known", required=True); ap.add_argument("--only", default="")
ap.add_argument("--jobs", type=int, default=os.cpu_count()); ap.add_argument("--sample", type=int, default=200); ap.add_argument("--seconds", type=float, default=600)
ap.add_argument("--build", default="build"); ap.add_argument("--net", default="net/threat.net"); ap.add_argument("--guide", default="net/guide11.net")
a = ap.parse_args()
N = 11
cell = lambda m: (int(m[1:]) - 1, ord(m[0]) - 97)
stones = [cell(m) for m in a.moves]
mirrored = all(2 * q == N - 1 for _, q in stones)                                  # all stones in the middle column
replies = [chr(97 + q) + str(r + 1) for q in range(N // 2 + 1 if mirrored else N) for r in range(N) if (r, q) not in stones]
if a.only: replies = [r for r in replies if r in a.only.split(",")]
os.makedirs(a.folder, exist_ok=True); lock = threading.Lock(); state = os.path.join(a.folder, "table.json")
table = json.load(open(state)) if os.path.exists(state) else {}
def note(r, **k):
    with lock:
        table.setdefault(r, {}).update(k)
        json.dump(table, open(state + ".tmp", "w"), indent=1); os.replace(state + ".tmp", state)
def run(*cmd):
    t = time.time(); p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True); return p.returncode, p.stdout + p.stderr, round(time.time() - t, 1)

def finish(r):
    have = table.get(r, {}); path = lambda end: os.path.join(a.folder, "-".join(a.moves + [r]) + "." + end)
    if not (have.get("lines") and os.path.exists(path("cert"))):
        have = {}; known = [x for p in a.known.split() for f in sorted(glob.glob(p)) for x in ("--known", f)]
        code, out, t = run(f"{a.build}/prove{N}", "--net", a.net, "--guide", a.guide, "--threads", 1, "--seconds", a.seconds, *known, "--cert", path("cert"), "--book", path("new"), *a.moves, r)
        m = re.search(r"certificate: (\d+) lines \((\d+) quiet", out); solved = code == 0 and m
        if os.path.exists(path("new")): os.replace(path("new"), path("book" if solved else "part"))
        if not solved: return r, "not solved yet"
        note(r, lines=int(m[1]), quiet=int(m[2]), made=t)
    if not have.get("cpp"):
        code, out, t = run(f"{a.build}/check", path("cert"), 1)
        if code or "VERIFIED" not in out: return r, "check: " + out.strip()
        note(r, cpp=True, cpp_seconds=t)
    if a.sample and have.get("python", 0) < a.sample:
        code, out, t = run(sys.executable, "tools/check.py", path("cert"), "--sample", a.sample, "--jobs", 1)
        if code: return r, "check.py: " + out.strip()
        note(r, python=a.sample, python_seconds=t)
    if os.path.exists(f"{a.build}/export") and not have.get("moves"):
        code, out, t = run(f"{a.build}/export", path("cert"), path("moves")); m = re.search(r"-> (\d+) moves", out)
        if code or not m: return r, "export: " + out.strip()
        note(r, moves=int(m[1]), export_seconds=t)
    return r, None

t0 = time.time(); bad = 0
order = sorted(replies, key=lambda r: -max(abs(x - y) for x, y in zip(cell(r), stones[-1])))      # the far ones are quick
with ThreadPoolExecutor(a.jobs) as pool:
    for r, trouble in pool.map(finish, order):
        x = table.get(r, {}); bad += trouble is not None
        print(f"{' '.join(a.moves)} {r:4s}" + (f" {trouble}" if trouble else f" {x['quiet']:6d} quiet moves {x['lines']:8d} lines, all correct (check.cpp), {x.get('python', 0)} of them seen by check.py, {x.get('moves', 0)} moves for Coq"), flush=True)
print(f"{len(order) - bad} of {len(order)} replies done, {time.time() - t0:.0f}s")
sys.exit(bad > 0)
